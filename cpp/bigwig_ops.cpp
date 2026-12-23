// Native backend for bigWigOperationsR: one transform engine (merge, scale
// and compare are chains of its steps) and info. bigWig-only, so it links
// libBigWig + libdeflate + zlib but NOT htslib. Shares the streaming writer
// machinery with the coverage tool via streaming.hpp.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <optional>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "libBigWig/bigWig.h"
#include "parallel.hpp"
#include "numeric.hpp"
#include "bigwig_reader.hpp"
#include <memory>
#include "streaming.hpp"
#include "writer_common.hpp"
#include "handles.hpp"

namespace py = pybind11;

namespace {
using dtp::OutFmt;
using dtp::StreamWriter;
using dtp::Window;
using dtp::run_windows;
using dtp::validate_writer_options;
using dtp::BigWigPtr;

using Intervals = std::vector<std::pair<int64_t, int64_t>>;
using Chain = std::vector<std::pair<std::string, std::vector<double>>>;
using MaskMap = std::unordered_map<std::string, Intervals>;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

void merge_intervals(Intervals &set) {
    std::sort(set.begin(), set.end());
    Intervals merged;
    for (const auto &interval : set) {
        if (interval.second <= interval.first) continue;
        if (!merged.empty() && interval.first <= merged.back().second)
            merged.back().second = std::max(merged.back().second, interval.second);
        else
            merged.push_back(interval);
    }
    set.swap(merged);
}

// One transform step. Binary covers difference/ratio/log2fc/reciprocal_ratio;
// first/second keep one of two tracks (compare's internal operations).
enum class Op { Add, Subtract, Scale, Log2, Smooth, Sum, Mean, Binary, First, Second };
struct Step {
    Op op;
    std::vector<double> values;
    dtp::BinaryOp binary = dtp::BinaryOp::Difference;
    int64_t left = 0, right = 0;  // --smooth window: [i - left, i + right)
};

std::vector<Step> parse_chain(const Chain &chain, std::size_t tracks) {
    static const std::pair<const char *, Op> ops[] = {
        {"add", Op::Add}, {"subtract_value", Op::Subtract}, {"scale", Op::Scale},
        {"log2", Op::Log2}, {"smooth", Op::Smooth}, {"sum", Op::Sum}, {"mean", Op::Mean},
        {"difference", Op::Binary}, {"ratio", Op::Binary}, {"log2fc", Op::Binary},
        {"reciprocal_ratio", Op::Binary}, {"first", Op::First}, {"second", Op::Second}};
    std::vector<Step> steps;
    for (const auto &entry : chain) {
        const std::string &name = entry.first;
        const std::vector<double> &values = entry.second;
        const auto *found = std::find_if(std::begin(ops), std::end(ops),
                                         [&](const auto &op) { return name == op.first; });
        if (found == std::end(ops)) throw std::runtime_error("unknown transform step: " + name);
        Step step{found->second, values};
        for (double value : values)
            if (!std::isfinite(value)) throw std::runtime_error(name + " values must be finite");
        const bool per_track = step.op == Op::Add || step.op == Op::Subtract || step.op == Op::Scale;
        if (per_track && values.size() != 1 && values.size() != tracks)
            throw std::runtime_error(name + " needs one value or one per track");
        if (step.op == Op::Binary)
            step.binary = name == "difference" ? dtp::BinaryOp::Difference
                : name == "ratio" ? dtp::BinaryOp::Ratio
                : name == "log2fc" ? dtp::BinaryOp::Log2FC : dtp::BinaryOp::ReciprocalRatio;
        if (step.op == Op::Smooth) {
            if (values.size() != 1 || values[0] < 2 || values[0] != std::floor(values[0]))
                throw std::runtime_error("smooth needs a window of at least two bins");
            const auto n = static_cast<int64_t>(values[0]);
            step.left = n / 2;
            step.right = (n - 1) / 2 + 1;
        }
        if (step.op == Op::Sum || step.op == Op::Mean) tracks = 1;
        if (step.op == Op::Binary || step.op == Op::First || step.op == Op::Second) {
            if (tracks != 2) throw std::runtime_error(name + " needs exactly two tracks");
            tracks = 1;
        }
        steps.push_back(std::move(step));
    }
    if (tracks != 1) throw std::runtime_error("the transform must end with one track");
    return steps;
}

struct Settings {
    uint32_t bin_size;
    std::string average;
    bool missing_as_zero, zero_as_missing;
    int zero_mode;  // at a two-track difference/ratio step: 0 keep, 1 either 0, 2 both 0
    double pseudocount1, pseudocount2;
    bool zero_every_pair;  // internal (compare): zero_mode at every two-track step
};

// Per-thread worker: its own read handle per input bigWig.
struct InputHandles {
    std::vector<BigWigPtr> h;
};

// One window's tracks over absolute bins [lo, lo + size); only [vlo, vhi)
// holds valid values (each --smooth step narrows it by its halo, except at
// chromosome ends) and [b0, b1) are the window's own bins. NaN = missing;
// `open` = bases of each bin outside the masks (0 = masked bin). In run mode
// (`edges` not empty, lo = 0) bin i is the run of bases [edges[i], edges[i + 1])
// over which no input value nor mask changes, evaluated as one of its bases.
struct Values {
    int64_t lo = 0, vlo = 0, vhi = 0, b0 = 0, b1 = 0;
    std::vector<int64_t> open, edges;
    std::vector<char> made_nonfinite;  // a step's result was not finite
    std::vector<std::vector<double>> tracks;
    int64_t weight(int64_t i) const {  // bases (bin size 1) behind bin i
        return edges.empty() ? 1 : edges[i + 1] - edges[i];
    }
};

// One finite input interval, clipped to a read range.
struct Piece { double value; int64_t start, end; };

// The transform engine: union chromosomes of the inputs (first-appearance
// order, natural not lexical -- avoids the reader chr10-inaccessibility bug;
// shared chroms must agree on length), the masks, the bin windows, and the
// per-window evaluation of the steps. Each window reads the summed halo of
// every --smooth step, so results depend on neither tiling nor threads.
struct Transform {
    std::vector<std::string> paths;
    std::vector<Step> steps;
    Settings settings;
    dtp::Statistic average;
    int threads;
    std::vector<std::string> names_s;
    std::vector<const char *> names;
    std::vector<uint32_t> lengths;
    std::vector<Intervals> masks;
    std::vector<std::atomic<bool>> omitted_nonfinite;
    std::atomic<uint64_t> nonfinite{0};
    std::vector<Window> windows;
    int64_t halo_left = 0, halo_right = 0;
    bool runs = false;  // -bs 1 without --smooth: evaluate runs, not bases

    Transform(std::vector<std::string> in_paths, const Chain &chain, Settings s,
              const MaskMap &blacklist, const std::optional<MaskMap> &whitelist, int nthreads)
        : paths(std::move(in_paths)), steps(parse_chain(chain, paths.size())),
          settings(std::move(s)), average(dtp::parse_statistic(settings.average, "bin")),
          threads(nthreads), omitted_nonfinite(paths.size()) {
        if (settings.bin_size == 0) throw std::runtime_error("binSize must be > 0");
        if (threads < 0) throw std::runtime_error("threads must be >= 0");
        for (double pc : {settings.pseudocount1, settings.pseudocount2})
            if (!std::isfinite(pc)) throw std::runtime_error("pseudocount must be finite");
        for (auto &flag : omitted_nonfinite) flag.store(false, std::memory_order_relaxed);
        for (const auto &step : steps) { halo_left += step.left; halo_right += std::max<int64_t>(step.right - 1, 0); }
        // Tiles of at least 4 summed halos (a multiple of 2^18 bins, whatever
        // the thread count), so re-reading the halo costs at most ~1/4 more.
        constexpr uint64_t base_tile = uint64_t{1} << 18;
        const uint64_t tile = base_tile * std::min<uint64_t>(uint64_t{1} << 13,
            (4 * static_cast<uint64_t>(halo_left + halo_right) + base_tile - 1) / base_tile + 1);
        runs = settings.bin_size == 1 && std::none_of(steps.begin(), steps.end(),
            [](const Step &step) { return step.op == Op::Smooth; });

        std::unordered_map<std::string, int> idx;
        for (const auto &p : paths) {
            BigWigPtr f = dtp::open_bigwig(p);
            for (int64_t i = 0; i < f->cl->nKeys; ++i) {
                const std::string nm = f->cl->chrom[i];
                const uint32_t ln = f->cl->len[i];
                auto it = idx.find(nm);
                if (it == idx.end()) {
                    idx[nm] = static_cast<int>(names_s.size());
                    names_s.push_back(nm); lengths.push_back(ln);
                } else if (lengths[it->second] != ln) {
                    throw std::runtime_error("chromosome '" + nm + "' has different lengths "
                                             "across inputs (" +
                                             std::to_string(lengths[it->second]) + " vs " +
                                             std::to_string(ln) + ")");
                }
            }
        }
        for (std::size_t t = 0; t < names_s.size(); ++t) {
            names.push_back(names_s[t].c_str());
            // Masked = blacklisted, or outside the whitelist.
            auto found = blacklist.find(names_s[t]);
            Intervals mask = found == blacklist.end() ? Intervals() : found->second;
            if (whitelist) {
                auto allowed = whitelist->find(names_s[t]);
                Intervals keep = allowed == whitelist->end() ? Intervals() : allowed->second;
                merge_intervals(keep);
                int64_t at = 0;
                for (const auto &[start, end] : keep) { mask.emplace_back(at, start); at = std::max(at, end); }
                mask.emplace_back(at, lengths[t]);
            }
            for (auto &interval : mask) {
                interval.first = std::max<int64_t>(interval.first, 0);
                interval.second = std::min<int64_t>(interval.second, lengths[t]);
            }
            merge_intervals(mask);
            masks.push_back(std::move(mask));
            const uint32_t nb = chrom_bins(static_cast<int>(t));
            for (uint32_t b = 0; b < nb;) {
                const uint32_t end = static_cast<uint32_t>(
                    std::min<uint64_t>(static_cast<uint64_t>(b) + tile, nb));
                windows.push_back({static_cast<int>(t), b, end});
                b = end;
            }
        }
    }

    uint32_t chrom_bins(int tid) const {
        return static_cast<uint32_t>(
            (static_cast<uint64_t>(lengths[tid]) + settings.bin_size - 1) / settings.bin_size);
    }

    // Calls fn(value, start, end) for each finite interval of input `input`
    // in bases [ws, we), read per 256 kb chunk at absolute offsets and clipped
    // to the chunk.
    template <class Fn>
    void each_interval(InputHandles &w, std::size_t input, int tid, int64_t ws, int64_t we,
                       Fn &&fn) {
        constexpr int64_t chunk = 262144;
        for (int64_t cs = ws / chunk * chunk; cs < we; cs += chunk) {
            const int64_t s0 = std::max(cs, ws), e0 = std::min(cs + chunk, we);
            auto iv = dtp::read_bigwig_intervals(w.h[input].get(), paths[input], names[tid],
                static_cast<uint32_t>(s0), static_cast<uint32_t>(e0));
            if (!iv) continue;
            for (uint32_t j = 0; j < iv->l; ++j) {
                const double value = iv->value[j];
                if (!std::isfinite(value)) {
                    omitted_nonfinite[input].store(true, std::memory_order_relaxed);
                    continue;
                }
                const int64_t s = std::max<int64_t>(iv->start[j], s0);
                const int64_t e = std::min<int64_t>(iv->end[j], e0);
                if (e > s) fn(value, s, e);
            }
        }
    }

    // Input `input`'s bins of `v` (--averageTypeBins over the bases with data
    // outside the masks; with --missingDataAsZero, the other unmasked bases
    // count as 0), from `pieces` in run mode, else read and spread over the
    // bins in one linear pass. A run gets the value of each of its bases.
    void read(InputHandles &w, std::size_t input, int tid, const Values &v,
              const std::vector<Piece> &pieces, std::vector<double> &out) {
        const int64_t bs = settings.bin_size, lo = v.lo, len = lengths[tid];
        const std::size_t nb = v.open.size();
        const int64_t ws = lo * bs, we = std::min<int64_t>((lo + nb) * bs, len);
        const bool median = average == dtp::Statistic::Median;
        const bool extreme = average == dtp::Statistic::Min || average == dtp::Statistic::Max;
        std::vector<dtp::CompensatedSum> sum(nb);
        std::vector<int64_t> covered(nb, 0);
        std::vector<double> low(extreme ? nb : 0, INFINITY), high(extreme ? nb : 0, -INFINITY);
        std::vector<std::vector<std::pair<double, int64_t>>> parts(median ? nb : 0);
        auto put = [&](std::size_t i, double value, int64_t width) {
            sum[i].add(value * width);
            covered[i] += width;
            if (extreme) { low[i] = std::min(low[i], value); high[i] = std::max(high[i], value); }
            if (median) parts[i].emplace_back(value, width);
        };
        auto add = [&](double value, int64_t s, int64_t e) {
            if (!v.edges.empty()) {  // every run in [s, e), as one base each
                auto i = static_cast<std::size_t>(
                    std::upper_bound(v.edges.begin(), v.edges.end(), s) - v.edges.begin());
                for (i = i ? i - 1 : 0; i < nb && v.edges[i] < e; ++i) put(i, value, 1);
                return;
            }
            for (int64_t b = s / bs; b <= (e - 1) / bs; ++b)
                put(static_cast<std::size_t>(b - lo), value,
                    std::min(e, (b + 1) * bs) - std::max(s, b * bs));
        };
        const Intervals &mask = masks[tid];
        auto visit = [&](double value, int64_t s, int64_t e) {
            int64_t at = s;
            auto m = std::upper_bound(mask.begin(), mask.end(), s,
                [](int64_t x, const auto &interval) { return x < interval.second; });
            for (; m != mask.end() && m->first < e; ++m) {
                if (m->first > at) add(value, at, m->first);
                at = std::max(at, m->second);
            }
            if (at < e) add(value, at, e);
        };
        if (v.edges.empty()) each_interval(w, input, tid, ws, we, visit);
        for (const Piece &piece : pieces) visit(piece.value, piece.start, piece.end);
        out.assign(nb, NaN);
        for (std::size_t i = 0; i < nb; ++i) {
            const int64_t zeros = settings.missing_as_zero ? std::max<int64_t>(v.open[i] - covered[i], 0) : 0;
            const int64_t n = covered[i] + zeros;
            if (v.open[i] == 0 || n == 0) continue;
            switch (average) {
                case dtp::Statistic::Mean: {
                    const double total = sum[i].value();
                    out[i] = total == 0 ? 0.0 : total / static_cast<double>(n);
                    break;
                }
                case dtp::Statistic::Sum: out[i] = sum[i].value(); break;
                case dtp::Statistic::Min: out[i] = zeros ? std::min(low[i], 0.0) : low[i]; break;
                case dtp::Statistic::Max: out[i] = zeros ? std::max(high[i], 0.0) : high[i]; break;
                default: {  // median over the bases
                    auto &p = parts[i];
                    if (zeros) p.emplace_back(0.0, zeros);
                    std::sort(p.begin(), p.end());
                    auto kth = [&](int64_t k) {
                        for (const auto &[value, width] : p) { if (k < width) return value; k -= width; }
                        return p.back().first;
                    };
                    const double upper = kth(n / 2);
                    out[i] = n % 2 ? upper : dtp::midpoint(kth(n / 2 - 1), upper);
                }
            }
        }
    }

    // Read window `win` (plus halo) and apply steps [0, stop). Non-finite
    // results become NaN; those in the window's own bins add to `bad`.
    void evaluate(InputHandles &w, const Window &win, std::size_t stop, Values &v,
                  uint64_t &bad) {
        const int64_t bs = settings.bin_size, nbc = chrom_bins(win.tid);
        const int64_t len = lengths[win.tid];
        const Intervals &mask = masks[win.tid];
        auto first_mask = [&](int64_t at) {  // first mask interval ending after `at`
            return std::upper_bound(mask.begin(), mask.end(), at,
                [](int64_t x, const auto &interval) { return x < interval.second; });
        };
        std::vector<std::vector<Piece>> pieces(paths.size());
        v.edges.clear();
        if (runs) {
            // Bases = bins; cut [bin0, bin1) wherever an input interval or a
            // mask starts or ends.
            const int64_t ws = win.bin0, we = std::min<int64_t>(win.bin1, len);
            auto cut = [&](int64_t at) { if (at > ws && at < we) v.edges.push_back(at); };
            v.edges = {ws, we};
            for (auto m = first_mask(ws); m != mask.end() && m->first < we; ++m) {
                cut(m->first);
                cut(m->second);
            }
            for (std::size_t input = 0; input < paths.size(); ++input)
                each_interval(w, input, win.tid, ws, we, [&](double value, int64_t s, int64_t e) {
                    pieces[input].push_back({value, s, e});
                    cut(s);
                    cut(e);
                });
            std::sort(v.edges.begin(), v.edges.end());
            v.edges.erase(std::unique(v.edges.begin(), v.edges.end()), v.edges.end());
            const int64_t n = static_cast<int64_t>(v.edges.size()) - 1;
            v.lo = v.vlo = v.b0 = 0;
            v.vhi = v.b1 = n;
            v.open.assign(n, 1);
            for (auto m = first_mask(ws); m != mask.end() && m->first < we; ++m)
                for (int64_t i = std::max<int64_t>(0, std::upper_bound(v.edges.begin(),
                         v.edges.end(), m->first) - v.edges.begin() - 1);
                     i < n && v.edges[i] < m->second; ++i)
                    v.open[i] = 0;
        } else {
            v.b0 = win.bin0;
            v.b1 = win.bin1;
            v.lo = v.vlo = std::max<int64_t>(0, v.b0 - halo_left);
            v.vhi = std::min<int64_t>(nbc, v.b1 + halo_right);
            const int64_t lo = v.lo;
            v.open.assign(v.vhi - lo, 0);
            for (int64_t b = lo; b < v.vhi; ++b) v.open[b - lo] = std::min((b + 1) * bs, len) - b * bs;
            for (auto m = first_mask(lo * bs); m != mask.end() && m->first < v.vhi * bs; ++m)
                for (int64_t b = std::max(m->first / bs, lo); b < v.vhi && b * bs < m->second; ++b)
                    v.open[b - lo] -= std::min(m->second, (b + 1) * bs) - std::max(m->first, b * bs);
        }
        v.tracks.resize(paths.size());
        for (std::size_t input = 0; input < paths.size(); ++input)
            read(w, input, win.tid, v, pieces[input], v.tracks[input]);

        const int64_t lo = v.lo;
        v.made_nonfinite.assign(v.open.size(), 0);
        auto checked = [&](double r, int64_t i) {
            if (std::isfinite(r)) return r;
            v.made_nonfinite[static_cast<std::size_t>(i - lo)] = 1;
            return NaN;
        };
        for (std::size_t k = 0; k < stop; ++k) {
            const Step &step = steps[k];
            auto &tracks = v.tracks;
            switch (step.op) {
                case Op::Add: case Op::Subtract: case Op::Scale:
                    for (std::size_t t = 0; t < tracks.size(); ++t) {
                        const double x = step.values[step.values.size() == 1 ? 0 : t];
                        for (int64_t i = v.vlo; i < v.vhi; ++i) {
                            double &y = tracks[t][i - lo];
                            if (!std::isnan(y))
                                y = checked(step.op == Op::Add ? y + x
                                            : step.op == Op::Subtract ? y - x : y * x, i);
                        }
                    }
                    break;
                case Op::Log2:
                    for (auto &track : tracks)
                        for (int64_t i = v.vlo; i < v.vhi; ++i) {
                            double &y = track[i - lo];
                            if (!std::isnan(y)) y = checked(y > 0 ? std::log2(y) : NaN, i);
                        }
                    break;
                case Op::Smooth: {
                    const int64_t vlo = v.vlo == 0 ? 0 : v.vlo + step.left;
                    const int64_t vhi = v.vhi == nbc ? nbc : v.vhi - step.right + 1;
                    for (auto &track : tracks) smooth(track, v, step, nbc, vlo, vhi, checked);
                    v.vlo = vlo;
                    v.vhi = vhi;
                    break;
                }
                default: {  // n tracks -> 1
                    std::vector<double> out(tracks[0].size(), NaN);
                    const bool pair = tracks.size() == 2;
                    for (int64_t i = v.vlo; i < v.vhi; ++i) {
                        const double a = tracks[0][i - lo], b = pair ? tracks[1][i - lo] : NaN;
                        if (pair && (step.op == Op::Binary || settings.zero_every_pair) &&
                            ((settings.zero_mode == 1 && (a == 0 || b == 0)) ||
                             (settings.zero_mode == 2 && a == 0 && b == 0)))
                            continue;
                        double &r = out[i - lo];
                        if (step.op == Op::First) r = a;
                        else if (step.op == Op::Second) r = b;
                        else if (step.op == Op::Binary) {
                            if (!std::isnan(a) && !std::isnan(b))
                                r = checked(dtp::binary_value(step.binary, a, b, settings.pseudocount1,
                                                              settings.pseudocount2), i);
                        } else {
                            const auto reduced = dtp::finite_reduction(tracks.size(),
                                [&](std::size_t t) { return tracks[t][i - lo]; },
                                step.op == Op::Mean ? dtp::Statistic::Mean : dtp::Statistic::Sum);
                            if (reduced.finite.count) r = checked(reduced.value, i);
                        }
                    }
                    tracks.assign(1, std::move(out));
                }
            }
        }
        for (int64_t b = v.b0; b < v.b1; ++b)  // left out at the end because of a step
            if (v.made_nonfinite[static_cast<std::size_t>(b - lo)] &&
                std::isnan(v.tracks[0][static_cast<std::size_t>(b - lo)]))
                bad += static_cast<uint64_t>(v.weight(b));
    }

    // Sliding mean over [i - left, i + right) clipped at chromosome ends, of
    // the bins with a value; a masked bin stays missing. Sums run over the
    // window's single bins and whole blocks aligned at absolute multiples of
    // the block size, so every bin's sum is formed in the same order whatever
    // the tiling.
    template <class Checked>
    void smooth(std::vector<double> &y, const Values &v, const Step &step, int64_t nbc,
                int64_t vlo, int64_t vhi, Checked &checked) {
        const int64_t lo = v.lo;
        const int64_t block = std::max<int64_t>(
            1, static_cast<int64_t>(std::sqrt(static_cast<double>(step.left + step.right))));
        const int64_t first_block = (v.vlo + block - 1) / block;
        std::vector<std::pair<double, int64_t>> blocks;
        for (int64_t k = first_block; (k + 1) * block <= v.vhi; ++k) {
            dtp::CompensatedSum total;
            int64_t count = 0;
            for (int64_t j = k * block; j < (k + 1) * block; ++j)
                if (std::isfinite(y[j - lo])) { total.add(y[j - lo]); ++count; }
            blocks.emplace_back(total.value(), count);
        }
        std::vector<double> out(y.size(), NaN);
        for (int64_t i = vlo; i < vhi; ++i) {
            if (v.open[i - lo] == 0) continue;
            const int64_t a = std::max<int64_t>(0, i - step.left);
            const int64_t b = std::min<int64_t>(nbc, i + step.right);
            dtp::CompensatedSum total;
            int64_t count = 0;
            for (int64_t j = a; j < b;) {
                if (j % block == 0 && j + block <= b) {
                    const auto &part = blocks[j / block - first_block];
                    total.add(part.first);
                    count += part.second;
                    j += block;
                } else {
                    if (std::isfinite(y[j - lo])) { total.add(y[j - lo]); ++count; }
                    ++j;
                }
            }
            if (count) out[i - lo] = checked(total.value() / static_cast<double>(count), i);
        }
        y.swap(out);
    }

    InputHandles open_inputs() const {
        InputHandles w;
        for (const auto &p : paths) w.h.push_back(dtp::open_bigwig(p));
        return w;
    }

    std::size_t nthreads() const {
        return dtp::thread_count(threads, std::max<std::size_t>(windows.size(), 1));
    }

    void warn() const {
        for (std::size_t input = 0; input < paths.size(); ++input)
            if (omitted_nonfinite[input].load(std::memory_order_relaxed))
                std::fprintf(stderr,
                    "Warning: omitted non-finite values from input bigWig '%s'.\n",
                    paths[input].c_str());
        if (const uint64_t bad = nonfinite.load())
            std::fprintf(stderr,
                "Warning: left out %llu bin values that are not finite (division by zero, "
                "log2 of a value <= 0, or outside the float32 range).\n",
                static_cast<unsigned long long>(bad));
    }
};

std::vector<std::string> path_list(py::list in_paths) {
    std::vector<std::string> paths;
    for (auto p : in_paths) paths.push_back(p.cast<std::string>());
    if (paths.empty()) throw std::runtime_error("at least one input is needed");
    return paths;
}

// Run the chain and write the one resulting track.
void bigwig_transform(py::list in_paths, const std::string &out_path,
                      const std::string &out_format, const Chain &chain, const Settings &settings,
                      const MaskMap &blacklist, const std::optional<MaskMap> &whitelist,
                      int threads, int max_zooms, int compression_level) {
    validate_writer_options(max_zooms, compression_level);
    OutFmt fmt;
    if (out_format == "bigwig") fmt = OutFmt::BigWig;
    else if (out_format == "bedgraph") fmt = OutFmt::BedGraph;
    else if (out_format == "bedgraph.gz") fmt = OutFmt::BedGraphGz;
    else throw std::runtime_error("out_format must be bigwig|bedgraph|bedgraph.gz");
    dtp::BigWigLibraryScope library;  // also for reads
    Transform job(path_list(in_paths), chain, settings, blacklist, whitelist, threads);
    std::unique_ptr<dtp::BigWigOutput> bw;
    dtp::FilePtr fh;
    if (fmt == OutFmt::BigWig) {
        bw = std::make_unique<dtp::BigWigOutput>(out_path, job.names, job.lengths, max_zooms,
                                                 compression_level, threads);
    } else {
        fh.reset(std::fopen(out_path.c_str(), "wb"));
        if (!fh) throw std::runtime_error("could not open output: " + dtp::display_path(out_path));
    }
    std::vector<StreamWriter> writers;
    writers.push_back(StreamWriter{fmt, bw.get(), fh.get(), compression_level, job.names,
                                   job.lengths, settings.bin_size, out_path});
    run_windows(job.windows, job.nthreads(), 1, writers, [&] { return job.open_inputs(); },
        [&](InputHandles &w, const Window &win, std::vector<std::vector<float>> &o,
            std::vector<int64_t> &edges) {
            Values v;
            uint64_t bad = 0;
            job.evaluate(w, win, job.steps.size(), v, bad);
            o.assign(1, std::vector<float>(static_cast<std::size_t>(v.b1 - v.b0), dtp::gap_value));
            for (int64_t b = v.b0; b < v.b1; ++b) {
                const double y = v.tracks[0][b - v.lo];
                if (std::isnan(y)) continue;
                if (std::abs(y) > std::numeric_limits<float>::max()) {
                    bad += static_cast<uint64_t>(v.weight(b));
                    continue;
                }
                const float stored = static_cast<float>(y);
                if (!(settings.zero_as_missing && stored == 0)) o[0][b - v.b0] = stored;
            }
            edges.swap(v.edges);
            job.nonfinite.fetch_add(bad, std::memory_order_relaxed);
        });
    writers[0].finish();
    job.warn();
    bool failed = false;
    if (bw) failed |= bw->close();
    if (fh) failed |= std::fclose(fh.release()) != 0;
    if (failed) throw dtp::write_error("failed finalizing output", out_path);
}

// The data terms of a --pseudocount: the smallest and largest non-zero finite
// values of both inputs of the chain's binary step (numerator, denominator),
// genome-wide; NaN where a track has none.
std::vector<double> bigwig_transform_extremes(py::list in_paths, const Chain &chain,
                                              const Settings &settings, const MaskMap &blacklist,
                                              const std::optional<MaskMap> &whitelist, int threads) {
    dtp::BigWigLibraryScope library;
    Transform job(path_list(in_paths), chain, settings, blacklist, whitelist, threads);
    const auto binary = std::find_if(job.steps.begin(), job.steps.end(),
                                     [](const Step &step) { return step.op == Op::Binary; });
    if (binary == job.steps.end()) throw std::runtime_error("the chain has no binary step");
    const std::size_t stop = static_cast<std::size_t>(binary - job.steps.begin());
    std::vector<std::array<double, 4>> found(job.windows.size(), {INFINITY, -INFINITY, INFINITY, -INFINITY});
    std::vector<StreamWriter> no_writers;
    run_windows(job.windows, job.nthreads(), 0, no_writers, [&] { return job.open_inputs(); },
        [&](InputHandles &w, const Window &win, std::vector<std::vector<float>> &) {
            Values v;
            uint64_t bad = 0;
            job.evaluate(w, win, stop, v, bad);
            auto &extremes = found[static_cast<std::size_t>(&win - job.windows.data())];
            for (std::size_t t = 0; t < 2; ++t)
                for (int64_t b = v.b0; b < v.b1; ++b) {
                    const double y = v.tracks[t][b - v.lo];
                    if (!std::isfinite(y) || y == 0) continue;
                    extremes[2 * t] = std::min(extremes[2 * t], y);
                    extremes[2 * t + 1] = std::max(extremes[2 * t + 1], y);
                }
        });
    std::vector<double> result{INFINITY, -INFINITY, INFINITY, -INFINITY};
    for (const auto &extremes : found)
        for (std::size_t k = 0; k < 4; ++k)
            result[k] = k % 2 ? std::max(result[k], extremes[k]) : std::min(result[k], extremes[k]);
    for (double &x : result) if (!std::isfinite(x)) x = NaN;
    return result;
}

py::dict bigwig_info(const std::string &path, bool statistics) {
    dtp::BigWigLibraryScope library;
    BigWigPtr file = dtp::open_bigwig(path);
    py::dict chroms, result;
    for (int64_t c = 0; c < file->cl->nKeys; ++c) chroms[py::str(file->cl->chrom[c])] = file->cl->len[c];
    result["chroms"] = chroms;
    result["version"] = file->hdr->version; result["nLevels"] = file->hdr->nLevels;
    if (!statistics) return result;
    std::uint64_t count = 0;
    double low = std::numeric_limits<double>::infinity(), high = -low;
    double mean = dtp::missing_value(), std = dtp::missing_value();
    {
        py::gil_scoped_release release;
        dtp::CompensatedSum total, squares;
        for (int pass = 0; pass < 2; ++pass) {
            for (int64_t c = 0; c < file->cl->nKeys; ++c) {
                const auto length = file->cl->len[c];
                for (std::uint64_t start = 0; start < length; start += 262144) {
                    dtp::check_python_signals();
                    const auto end = std::min<std::uint64_t>(length, start + 262144);
                    auto iv = dtp::read_bigwig_intervals(
                        file.get(), path, file->cl->chrom[c], start, end);
                    if (!iv) continue;
                    for (std::uint32_t i = 0; i < iv->l; ++i) {
                        const double value = iv->value[i];
                        if (!std::isfinite(value)) continue;
                        const auto first = std::max<std::uint64_t>(start, iv->start[i]);
                        const auto last = std::min<std::uint64_t>(end, iv->end[i]);
                        if (last <= first) continue;
                        const auto width = last - first;
                        if (pass == 0) {
                            count += width; total.add(value * width);
                            low = std::min(low, value); high = std::max(high, value);
                        } else { const double delta = value - mean; squares.add(delta * delta * width); }
                    }
                }
            }
            if (pass == 0 && count) mean = total.value() / count;
        }
        if (count) std = std::sqrt(squares.value() / count);
    }
    result["nBasesCovered"] = count; result["mean"] = mean; result["std"] = std;
    result["minVal"] = count ? low : dtp::missing_value();
    result["maxVal"] = count ? high : dtp::missing_value();
    return result;
}

}  // namespace

PYBIND11_MODULE(_bigwig, m) {
    m.def("bigwig_info", &bigwig_info, py::arg("path"), py::arg("statistics") = true);
    m.doc() = "Native bigWigOperationsR backend (transform engine, info).";
    py::class_<Settings>(m, "TransformSettings")
        .def(py::init<uint32_t, std::string, bool, bool, int, double, double, bool>(),
             py::arg("bin_size"), py::arg("average"), py::arg("missing_as_zero"),
             py::arg("zero_as_missing"), py::arg("zero_mode"), py::arg("pseudocount1"),
             py::arg("pseudocount2"), py::arg("zero_every_pair") = false);
    m.def("bigwig_transform", &bigwig_transform, py::arg("in_paths"), py::arg("out_path"),
          py::arg("out_format"), py::arg("chain"), py::arg("settings"), py::arg("blacklist"),
          py::arg("whitelist"), py::arg("threads"), py::arg("max_zooms"),
          py::arg("compression_level"),
          "Run a transform chain over bigWigs and write the one resulting track.");
    m.def("bigwig_transform_extremes", &bigwig_transform_extremes, py::arg("in_paths"),
          py::arg("chain"), py::arg("settings"), py::arg("blacklist"), py::arg("whitelist"),
          py::arg("threads"),
          "[min, max] non-zero values of the binary step's numerator, then denominator.");
}
