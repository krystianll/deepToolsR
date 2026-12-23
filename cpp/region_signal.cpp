// Native core of deeptoolsr.region_signal: the sum, maximum and covered bases
// of bigWig and bedGraph signal over many BED-style regions.
//
// bigWig regions are sorted and merged into spans of at most 2 Mb; each span's
// intervals are read once (one handle set per worker thread) into the same
// query structure as a bedGraph chromosome. A bedGraph file is read once per call into
// sorted per-chromosome interval arrays with prefix sums (sum, covered bases)
// and a blocked sparse table (range maximum), so each region costs two binary
// searches. The three result arrays are allocated once here and handed to
// NumPy without a copy; region coordinates are read in place from the
// caller's int32/int64 buffers.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bigwig_reader.hpp"
#include "chromosome_names.hpp"
#include "display_path.hpp"
#include "handles.hpp"
#include "line_reader.hpp"
#include "parallel.hpp"
#include "region_signal.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

constexpr double NAN_VALUE = std::numeric_limits<double>::quiet_NaN();
constexpr double NO_VALUE = -std::numeric_limits<double>::infinity();
// Regions between two calls of the caller's check hook.
constexpr std::size_t CHECK_CHUNK = 4096;
// Largest bigWig stretch read at once for a group of neighbouring regions.
constexpr int64_t MAX_SPAN = 2'000'000;
// bedGraph regions per unit of parallel work.
constexpr std::size_t BEDGRAPH_ITEM = 256;

// One cell of the result: sum of value x bases, largest value, covered bases.
struct Cell {
    double sum = 0.0;
    double max = NO_VALUE;
    int64_t covered = 0;
    bool omitted = false;  // a non-finite stored value was skipped
};

// ---------------------------------------------------------------- bedGraph

// Intervals of one chromosome, sorted and disjoint, with the per-interval
// prefix sums and a range-maximum structure over them.
class Track {
public:
    struct Interval {
        int64_t start, end;
        double value;
    };

    void add(int64_t start, int64_t end, double value) { pending_.push_back({start, end, value}); }

    void build(const std::string &path, const std::string &chrom, bool absolute) {
        std::sort(pending_.begin(), pending_.end(),
                  [](const Interval &a, const Interval &b) { return a.start < b.start; });
        const std::size_t n = pending_.size();
        starts_.resize(n);
        ends_.resize(n);
        values_.resize(n);
        sum_.assign(n + 1, 0.0);
        compensation_.assign(n + 1, 0.0);
        covered_.assign(n + 1, 0);
        omitted_.assign(n + 1, 0);
        double sum = 0.0, compensation = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const Interval &interval = pending_[i];
            if (i && interval.start < pending_[i - 1].end)
                throw std::invalid_argument(
                    "bedGraph '" + dtp::display_path(path) + "' has overlapping intervals: " +
                    chrom + ":" + std::to_string(pending_[i - 1].start) + "-" +
                    std::to_string(pending_[i - 1].end) + " and " + chrom + ":" +
                    std::to_string(interval.start) + "-" + std::to_string(interval.end));
            starts_[i] = interval.start;
            ends_[i] = interval.end;
            const bool finite = std::isfinite(interval.value);
            const double value = absolute ? std::fabs(interval.value) : interval.value;
            values_[i] = finite ? value : NO_VALUE;
            const int64_t width = finite ? interval.end - interval.start : 0;
            // Neumaier-compensated prefix sums keep a short range's sum exact
            // to rounding of that range, however large the chromosome total.
            const double add = finite ? value * static_cast<double>(width) : 0.0;
            const double next = sum + add;
            compensation += std::fabs(sum) >= std::fabs(add) ? (sum - next) + add
                                                              : (add - next) + sum;
            sum = next;
            sum_[i + 1] = sum;
            compensation_[i + 1] = compensation;
            covered_[i + 1] = covered_[i] + width;
            omitted_[i + 1] = omitted_[i] + (finite ? 0 : 1);
        }
        std::vector<Interval>().swap(pending_);
        build_maxima();
    }

    // Add the signal over [start, end) to `cell`.
    void query(int64_t start, int64_t end, Cell &cell) const {
        const std::size_t lo = static_cast<std::size_t>(
            std::upper_bound(ends_.begin(), ends_.end(), start) - ends_.begin());
        const std::size_t hi = static_cast<std::size_t>(
            std::lower_bound(starts_.begin(), starts_.end(), end) - starts_.begin());
        if (lo >= hi) return;
        double sum = (sum_[hi] - sum_[lo]) + (compensation_[hi] - compensation_[lo]);
        int64_t covered = covered_[hi] - covered_[lo];
        // Trim the parts of the first and last interval outside the region.
        if (starts_[lo] < start && values_[lo] != NO_VALUE) {
            const int64_t cut = start - starts_[lo];
            sum -= values_[lo] * static_cast<double>(cut);
            covered -= cut;
        }
        if (ends_[hi - 1] > end && values_[hi - 1] != NO_VALUE) {
            const int64_t cut = ends_[hi - 1] - end;
            sum -= values_[hi - 1] * static_cast<double>(cut);
            covered -= cut;
        }
        cell.sum += sum;
        cell.covered += covered;
        cell.max = std::max(cell.max, range_max(lo, hi));
        if (omitted_[hi] != omitted_[lo]) cell.omitted = true;
    }

private:
    static constexpr std::size_t BLOCK = 32;

    void build_maxima() {
        const std::size_t blocks = (values_.size() + BLOCK - 1) / BLOCK;
        levels_.assign(1, std::vector<double>(blocks, NO_VALUE));
        for (std::size_t i = 0; i < values_.size(); ++i)
            levels_[0][i / BLOCK] = std::max(levels_[0][i / BLOCK], values_[i]);
        for (std::size_t width = 2; width <= blocks; width *= 2) {
            const auto &previous = levels_.back();
            std::vector<double> level(blocks - width + 1);
            for (std::size_t j = 0; j < level.size(); ++j)
                level[j] = std::max(previous[j], previous[j + width / 2]);
            levels_.push_back(std::move(level));
        }
    }

    double scan(std::size_t lo, std::size_t hi) const {
        double result = NO_VALUE;
        for (std::size_t i = lo; i < hi; ++i) result = std::max(result, values_[i]);
        return result;
    }

    double range_max(std::size_t lo, std::size_t hi) const {
        const std::size_t first = lo / BLOCK, last = (hi - 1) / BLOCK;
        if (first == last) return scan(lo, hi);
        double result = std::max(scan(lo, (first + 1) * BLOCK), scan(last * BLOCK, hi));
        if (first + 1 < last) {
            const std::size_t count = last - first - 1;
            std::size_t level = 0;
            while ((std::size_t{2} << level) <= count) ++level;
            const auto &table = levels_[level];
            result = std::max({result, table[first + 1], table[last - (std::size_t{1} << level)]});
        }
        return result;
    }

    std::vector<Interval> pending_;
    std::vector<int64_t> starts_, ends_;
    std::vector<double> values_;  // NO_VALUE for a non-finite stored value
    std::vector<double> sum_, compensation_;
    std::vector<int64_t> covered_, omitted_;
    std::vector<std::vector<double>> levels_;  // levels_[k][j]: max of blocks j..j+2^k-1
};

std::vector<std::string_view> fields(std::string_view line) {
    std::vector<std::string_view> result;
    std::size_t pos = 0;
    while (pos < line.size()) {
        while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
        const std::size_t begin = pos;
        while (pos < line.size() && line[pos] != ' ' && line[pos] != '\t') ++pos;
        if (pos > begin) result.push_back(line.substr(begin, pos - begin));
    }
    return result;
}

bool parse_integer(std::string_view text, int64_t &value) {
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    return parsed.ec == std::errc() && parsed.ptr == text.data() + text.size();
}

bool parse_value(std::string_view text, double &value) {
    char buffer[128];
    if (text.size() >= sizeof(buffer)) return false;
    std::copy(text.begin(), text.end(), buffer);
    buffer[text.size()] = '\0';
    char *end = nullptr;
    value = std::strtod(buffer, &end);
    return end == buffer + text.size();
}

class BedGraph {
public:
    BedGraph(const std::string &path, bool absolute) {
        std::unordered_map<std::string, std::size_t> index;
        std::size_t number = 0;
        dtp::read_gzip(path, [&](dtp::LineReader lines) {
            std::string_view line;
            while (lines.next(line)) {
                ++number;
                const auto parts = fields(line);
                if (parts.empty() || parts[0][0] == '#' || parts[0] == "track" ||
                    parts[0] == "browser")
                    continue;
                int64_t start = 0, end = 0;
                double value = 0.0;
                if (parts.size() < 4 || !parse_integer(parts[1], start) ||
                    !parse_integer(parts[2], end) || !parse_value(parts[3], value) ||
                    start < 0 || end <= start)
                    throw std::invalid_argument(
                        "bedGraph '" + dtp::display_path(path) + "' line " + std::to_string(number) +
                        " is malformed: expected chromosome, start, end (start < end) and value");
                const std::string chrom(parts[0]);
                auto found = index.find(chrom);
                if (found == index.end()) {
                    found = index.emplace(chrom, tracks_.size()).first;
                    tracks_.emplace_back();
                    names_.push_back(chrom);
                }
                tracks_[found->second].add(start, end, value);
            }
        });
        for (std::size_t i = 0; i < tracks_.size(); ++i) {
            tracks_[i].build(path, names_[i], absolute);
            index_.emplace(names_[i], i);
        }
    }

    // The track for `chrom` (exact name, else its alias), or null.
    const Track *find(const std::string &chrom) const {
        auto found = index_.find(chrom);
        if (found == index_.end()) found = index_.find(dtp::chromosome_alias(chrom));
        return found == index_.end() ? nullptr : &tracks_[found->second];
    }

private:
    std::vector<Track> tracks_;
    std::vector<std::string> names_;
    std::unordered_map<std::string, std::size_t> index_;
};

// ---------------------------------------------------------------- bigWig

// A chromosome as one bigWig names it, or `found == false`.
struct BigWigChrom {
    std::string name;
    uint32_t size = 0;
    bool found = false;
};

// The intervals of [start, end) of one bigWig chromosome, read once, as a Track.
Track read_span(bigWigFile_t *file, const std::string &path, const BigWigChrom &chrom,
                int64_t start, int64_t end, bool absolute) {
    Track track;
    auto intervals = dtp::read_bigwig_intervals(file, path, chrom.name.c_str(),
                                                static_cast<uint32_t>(start),
                                                static_cast<uint32_t>(end));
    if (intervals)
        for (uint32_t i = 0; i < intervals->l; ++i)
            track.add(intervals->start[i], intervals->end[i], intervals->value[i]);
    track.build(path, chrom.name, absolute);
    return track;
}

// A unit of work: regions [first, last) of one file (indices into `sorted` for a bigWig). For a bigWig they
// lie on one chromosome, sorted by start, and are answered from one read of
// [span_start, span_end).
struct WorkItem {
    std::size_t file, first, last;
    int64_t span_start = 0, span_end = 0;
};

// ---------------------------------------------------------------- coordinates

// A one-dimensional C-contiguous int32/int64 buffer, read in place.
class Coordinates {
public:
    Coordinates(const py::buffer &buffer, const char *name) : info_(buffer.request()) {
        const std::string format = info_.format;
        const bool integer = format.size() == 1 && std::string("ilq").find(format[0]) != std::string::npos;
        if (info_.ndim != 1 || !integer || (info_.itemsize != 4 && info_.itemsize != 8) ||
            (info_.shape[0] > 1 && info_.strides[0] != info_.itemsize))
            throw std::invalid_argument(std::string(name) +
                                        " must be a contiguous int32 or int64 array");
        wide_ = info_.itemsize == 8;
    }
    std::size_t size() const { return static_cast<std::size_t>(info_.shape[0]); }
    int64_t operator[](std::size_t i) const {
        return wide_ ? static_cast<const int64_t *>(info_.ptr)[i]
                     : static_cast<const int32_t *>(info_.ptr)[i];
    }

private:
    py::buffer_info info_;
    bool wide_ = false;
};

template <class T>
py::array hand_off(std::unique_ptr<std::vector<T>> values, std::size_t rows, std::size_t columns) {
    std::vector<T> *raw = values.release();
    py::capsule owner(raw, [](void *pointer) { delete static_cast<std::vector<T> *>(pointer); });
    return py::array(py::dtype::of<T>(),
                     {static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(columns)},
                     {static_cast<py::ssize_t>(columns * sizeof(T)), static_cast<py::ssize_t>(sizeof(T))},
                     raw->data(), owner);
}

std::vector<dtp::BigWigPtr> open_bigwigs(const std::vector<std::string> &paths,
                                         const std::vector<bool> &is_bigwig) {
    std::vector<dtp::BigWigPtr> files(paths.size());
    for (std::size_t f = 0; f < paths.size(); ++f)
        if (is_bigwig[f]) files[f] = dtp::open_bigwig(paths[f]);
    return files;
}

py::tuple region_signal(const std::vector<std::string> &paths, const py::sequence &chroms,
                        const py::buffer &starts_buffer, const py::buffer &ends_buffer,
                        const std::vector<bool> &absolute, int threads, const py::object &check) {
    const Coordinates starts(starts_buffer, "starts"), ends(ends_buffer, "ends");
    const std::size_t regions = starts.size(), nfiles = paths.size();
    if (ends.size() != regions || static_cast<std::size_t>(py::len(chroms)) != regions)
        throw std::invalid_argument("chroms, starts and ends must have the same length");
    if (absolute.size() != nfiles)
        throw std::invalid_argument("absolute must have one value per file");
    for (std::size_t i = 0; i < regions; ++i) {
        if (starts[i] < 0)
            throw std::invalid_argument("region " + std::to_string(i) + ": start " +
                                        std::to_string(starts[i]) + " is negative");
        if (ends[i] <= starts[i])
            throw std::invalid_argument("region " + std::to_string(i) + ": end " +
                                        std::to_string(ends[i]) + " is not after start " +
                                        std::to_string(starts[i]));
    }
    // Intern the chromosome names: each file resolves every distinct name once.
    std::vector<std::string> names;
    std::vector<uint32_t> region_chrom(regions);
    {
        std::unordered_map<std::string, uint32_t> ids;
        for (std::size_t i = 0; i < regions; ++i) {
            auto name = py::cast<std::string>(chroms[i]);
            auto found = ids.emplace(name, static_cast<uint32_t>(names.size()));
            if (found.second) names.push_back(std::move(name));
            region_chrom[i] = found.first->second;
        }
    }

    std::vector<bool> is_bigwig(nfiles);
    for (std::size_t f = 0; f < nfiles; ++f)
        is_bigwig[f] = bwIsBigWig(paths[f].c_str(), nullptr) == 1;
    const std::size_t workers = dtp::thread_count(std::max(1, threads), std::max<std::size_t>(regions, 1));
    std::vector<std::vector<dtp::BigWigPtr>> handles(workers);
    std::vector<std::unique_ptr<BedGraph>> bedgraphs(nfiles);
    // bigwig_chroms[f][c] / tracks[f][c]: chromosome `c` as file `f` names it.
    std::vector<std::vector<BigWigChrom>> bigwig_chroms(nfiles);
    std::vector<std::vector<const Track *>> tracks(nfiles);
    {
        py::gil_scoped_release release;
        handles[0] = open_bigwigs(paths, is_bigwig);
        std::vector<std::size_t> bedgraph_files;
        for (std::size_t f = 0; f < nfiles; ++f)
            if (!is_bigwig[f]) bedgraph_files.push_back(f);
        dtp::parallel_rows(bedgraph_files.size(), threads, [&](std::size_t k) {
            const std::size_t f = bedgraph_files[k];
            bedgraphs[f] = std::make_unique<BedGraph>(paths[f], absolute[f]);
        });
        for (std::size_t f = 0; f < nfiles; ++f) {
            if (is_bigwig[f]) {
                bigwig_chroms[f].resize(names.size());
                for (std::size_t c = 0; c < names.size(); ++c) {
                    auto &chrom = bigwig_chroms[f][c];
                    chrom.name = names[c];
                    chrom.found = dtp::chromosome_size(handles[0][f].get(), chrom.name, chrom.size);
                }
            } else {
                tracks[f].resize(names.size());
                for (std::size_t c = 0; c < names.size(); ++c)
                    tracks[f][c] = bedgraphs[f]->find(names[c]);
            }
        }
    }

    auto sums = std::make_unique<std::vector<double>>(regions * nfiles, 0.0);
    auto maxima = std::make_unique<std::vector<double>>(regions * nfiles, NAN_VALUE);
    auto covered = std::make_unique<std::vector<int64_t>>(regions * nfiles, 0);
    double *sum_data = sums->data();
    double *max_data = maxima->data();
    int64_t *covered_data = covered->data();
    std::vector<std::atomic<bool>> omitted(nfiles);
    for (auto &flag : omitted) flag.store(false, std::memory_order_relaxed);

    // bigWig regions sorted by (chromosome, start) and merged into spans of at
    // most MAX_SPAN bases: neighbouring and overlapping regions share one read
    // of the file's compressed blocks. bedGraph regions go in input order.
    std::vector<std::size_t> sorted(regions);
    std::iota(sorted.begin(), sorted.end(), std::size_t{0});
    std::sort(sorted.begin(), sorted.end(), [&](std::size_t x, std::size_t y) {
        return region_chrom[x] != region_chrom[y] ? region_chrom[x] < region_chrom[y]
                                                  : starts[x] < starts[y];
    });
    std::vector<WorkItem> items;
    for (std::size_t f = 0; f < nfiles; ++f) {
        if (!is_bigwig[f]) {
            for (std::size_t i = 0; i < regions; i += BEDGRAPH_ITEM)
                items.push_back({f, i, std::min(regions, i + BEDGRAPH_ITEM)});
            continue;
        }
        for (std::size_t k = 0; k < regions;) {
            const BigWigChrom &chrom = bigwig_chroms[f][region_chrom[sorted[k]]];
            WorkItem item{f, k, k};
            item.span_start = starts[sorted[k]];
            item.span_end = item.span_start;
            while (k < regions && region_chrom[sorted[k]] == region_chrom[sorted[item.first]] &&
                   (k == item.first || std::max(item.span_end, ends[sorted[k]]) - item.span_start <= MAX_SPAN)) {
                item.span_end = std::max(item.span_end, ends[sorted[k]]);
                ++k;
            }
            item.last = k;
            item.span_end = std::min<int64_t>(item.span_end, chrom.size);
            if (chrom.found && item.span_start < item.span_end) items.push_back(item);
        }
    }

    auto store = [&](std::size_t i, std::size_t f, const Cell &cell) {
        const std::size_t at = i * nfiles + f;
        sum_data[at] = cell.sum;
        covered_data[at] = cell.covered;
        if (cell.covered > 0) max_data[at] = cell.max;
        if (cell.omitted) omitted[f].store(true, std::memory_order_relaxed);
    };
    auto compute = [&](const WorkItem &item, const std::vector<dtp::BigWigPtr> &files) {
        const std::size_t f = item.file;
        if (is_bigwig[f]) {
            const BigWigChrom &chrom = bigwig_chroms[f][region_chrom[sorted[item.first]]];
            const Track track = read_span(files[f].get(), paths[f], chrom, item.span_start,
                                          item.span_end, absolute[f]);
            for (std::size_t k = item.first; k < item.last; ++k) {
                Cell cell;
                track.query(starts[sorted[k]], ends[sorted[k]], cell);
                store(sorted[k], f, cell);
            }
        } else {
            for (std::size_t i = item.first; i < item.last; ++i) {
                Cell cell;
                if (const Track *track = tracks[f][region_chrom[i]])
                    track->query(starts[i], ends[i], cell);
                store(i, f, cell);
            }
        }
    };

    // Between chunks of about CHECK_CHUNK regions, call the caller's check hook.
    for (std::size_t chunk = 0; chunk < items.size();) {
        std::size_t chunk_end = chunk, chunk_regions = 0;
        while (chunk_end < items.size() && chunk_regions < CHECK_CHUNK)
            chunk_regions += items[chunk_end].last - items[chunk_end].first, ++chunk_end;
        std::atomic<std::size_t> next{chunk};
        {
            py::gil_scoped_release release;
            dtp::parallel_rows(std::min(workers, chunk_end - chunk), static_cast<int>(workers),
                               [&](std::size_t worker) {
                auto &files = handles[worker];
                if (files.empty()) files = open_bigwigs(paths, is_bigwig);
                while (!dtp::interruption_requested()) {
                    const std::size_t i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= chunk_end) break;
                    compute(items[i], files);
                }
            });
        }
        chunk = chunk_end;
        if (!check.is_none()) check();
    }
    for (std::size_t f = 0; f < nfiles; ++f)
        if (omitted[f].load(std::memory_order_relaxed))
            std::fprintf(stderr, "Warning: omitted non-finite values from input %s '%s'.\n",
                         is_bigwig[f] ? "bigWig" : "bedGraph", paths[f].c_str());
    return py::make_tuple(hand_off(std::move(sums), regions, nfiles),
                          hand_off(std::move(maxima), regions, nfiles),
                          hand_off(std::move(covered), regions, nfiles));
}

}  // namespace

namespace dtp {
void register_region_signal(py::module_ &module) {
    module.def("region_signal", &region_signal, py::arg("paths"), py::arg("chroms"),
               py::arg("starts"), py::arg("ends"), py::arg("absolute"), py::arg("threads"),
               py::arg("check"),
               "Sum, maximum and covered bases of each file's signal over each region "
               "(the native core of deeptoolsr.region_signal).");
}
}  // namespace dtp
