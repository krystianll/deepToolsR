#pragma once

// Shared streaming-output machinery for the bigWig-writing tools (bamCoverage,
// bigWig merge, ...): genomic-window tiling, the three output backends behind a
// single run-length-merging StreamWriter, and a parallel producer / single-writer
// driver with a bounded ring reorder buffer. Nothing here depends on htslib, so
// bigWig-only tools can use it without pulling in the BAM reader.

#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <algorithm>
#include <vector>

#include <libdeflate.h>

#include "bigwig_writer.hpp"
#include "parallel.hpp"

namespace dtp {

enum class OutFmt { BigWig, BedGraph, BedGraphGz };

// One-shot gzip of a buffer via libdeflate. Concatenated members form a valid
// multi-member gzip stream, so callers can flush chunk-by-chunk (bounded memory).
inline std::string gzip_chunk(const std::string &in, int level) {
    const int lvl = level < 0 ? 6 : (level > 12 ? 12 : level);
    libdeflate_compressor *c = libdeflate_alloc_compressor(lvl);
    if (!c) throw std::runtime_error("libdeflate_alloc_compressor failed");
    std::string out;
    out.resize(libdeflate_gzip_compress_bound(c, in.size()));
    const size_t n = libdeflate_gzip_compress(c, in.data(), in.size(),
                                              &out[0], out.size());
    libdeflate_free_compressor(c);
    if (n == 0) throw std::runtime_error("gzip compression failed");
    out.resize(n);
    return out;
}

// A bin value that is not written (a gap in the output).
constexpr float gap_value = std::numeric_limits<float>::quiet_NaN();

// A tile of bins [bin0, bin1) on reference `tid`.
struct Window { int tid; uint32_t bin0; uint32_t bin1; };

// Emits windows in genomic order, run-length-merging across window boundaries so
// the output matches whole-chromosome RLE. Backends: bigWig (libBigWig), plain
// bedGraph, or gzipped bedGraph (chunked libdeflate members).
struct StreamWriter {
    OutFmt fmt;
    BigWigOutput *bw = nullptr;   // BigWig
    std::FILE *fh = nullptr;      // BedGraph / BedGraphGz
    int gz_level = -1;            // BedGraphGz
    const std::vector<const char *> &names;
    const std::vector<uint32_t> &lengths;
    uint32_t bin_size;
    std::string path;             // for error messages
    int cur_tid = -1;
    bool have = false;
    uint32_t ps = 0, pe = 0;
    float pv = 0.0f;
    std::vector<uint32_t> starts, ends;   // bigWig batch
    std::vector<float> vals;
    std::string textbuf;                  // bedGraph line buffer

    void bw_flush(int tid) {
        bw->add(static_cast<uint32_t>(tid), starts.data(), ends.data(), vals.data(), starts.size());
        starts.clear(); ends.clear(); vals.clear();
    }
    void text_flush(bool force) {
        if (textbuf.empty()) return;
        if (!force && textbuf.size() < (1u << 20)) return;  // ~1 MB chunks
        if (fmt == OutFmt::BedGraphGz) {
            const std::string z = gzip_chunk(textbuf, gz_level);
            errno = 0;
            if (std::fwrite(z.data(), 1, z.size(), fh) != z.size())
                throw write_error("failed writing bedGraph", path);
        } else {
            errno = 0;
            if (std::fwrite(textbuf.data(), 1, textbuf.size(), fh) != textbuf.size())
                throw write_error("failed writing bedGraph", path);
        }
        textbuf.clear();
    }
    void emit_run(uint32_t s, uint32_t e, float v) {
        if (fmt == OutFmt::BigWig) {
            starts.push_back(s); ends.push_back(e); vals.push_back(v);
        } else {
            char buf[64];
            const int n = std::snprintf(buf, sizeof(buf), "%s\t%u\t%u\t%g\n",
                                        names[cur_tid], s, e, static_cast<double>(v));
            if (n < 0)
                throw std::runtime_error("bedGraph row formatting failed");
            if (static_cast<std::size_t>(n) < sizeof(buf)) {
                textbuf.append(buf, static_cast<std::size_t>(n));
            } else {
                // snprintf() reports the required payload length when the stack
                // buffer is too small. Retry with room for that payload and its
                // terminating NUL; append only the payload to the output buffer.
                std::vector<char> line(static_cast<std::size_t>(n) + 1);
                const int written = std::snprintf(
                    line.data(), line.size(), "%s\t%u\t%u\t%g\n",
                    names[cur_tid], s, e, static_cast<double>(v));
                if (written != n)
                    throw std::runtime_error("bedGraph row formatting failed");
                textbuf.append(line.data(), static_cast<std::size_t>(written));
            }
        }
    }

    // Bin i of `v` covers bins [bin0 + i, bin0 + i + 1); with `edges`, it
    // covers bases [edges[i], edges[i + 1]) instead (run-shaped output).
    void emit_window(int tid, uint32_t bin0, const std::vector<float> &v,
                     const std::vector<int64_t> &edges = {}) {
        if (!edges.empty() && edges.size() != v.size() + 1)
            throw std::runtime_error("run edges do not match the run values");
        if (tid != cur_tid) {
            if (have) { emit_run(ps, pe, pv); have = false; }
            if (fmt == OutFmt::BigWig) bw_flush(cur_tid);
            cur_tid = tid;
        }
        const uint32_t nb = static_cast<uint32_t>(v.size());
        uint32_t i = 0;
        while (i < nb) {
            if (std::isnan(v[i])) {  // gap_value: close the current run
                if (have) { emit_run(ps, pe, pv); have = false; }
                ++i;
                continue;
            }
            uint32_t j = i + 1;
            while (j < nb && v[j] == v[i]) ++j;
            auto base = [&](uint32_t k) {
                const int64_t at = edges.empty()
                    ? static_cast<int64_t>(static_cast<uint64_t>(bin0) + k) * bin_size
                    : edges[k];
                return static_cast<uint32_t>(
                    std::clamp<int64_t>(at, 0, static_cast<int64_t>(lengths[tid])));
            };
            const uint32_t s = base(i), e = base(j);
            if (have && pe == s && pv == v[i]) { pe = e; }
            else { if (have) emit_run(ps, pe, pv); ps = s; pe = e; pv = v[i]; have = true; }
            i = j;
        }
        if (fmt == OutFmt::BigWig) bw_flush(tid);
        else text_flush(false);
    }
    void finish() {
        if (have) { emit_run(ps, pe, pv); have = false; }
        if (fmt == OutFmt::BigWig) bw_flush(cur_tid);
        else text_flush(true);
    }
};

// How many windows run_windows keeps in flight past the next one it writes:
// with each window's working memory given (`window_bytes`), as many as fit
// in 32 MB (at most 128), so one slow window does not idle the others.
inline std::size_t window_lookahead(std::size_t nthreads, std::size_t window_bytes = 0) {
    const std::size_t base = std::min<std::size_t>(std::max<std::size_t>(nthreads + 4, 4), 16);
    if (!window_bytes) return base;
    return std::max(base, std::min<std::size_t>(128, (std::size_t(32) << 20) / window_bytes));
}

// Run `compute` over `windows` and emit results to `writers` in genomic order.
// `make_worker()` builds a per-thread state (its destructor releases resources);
// `compute(worker, window, out)` fills `out[stream][bin]`; a compute that
// also takes `edges` may fill them to make each value a run of bases
// [edges[i], edges[i + 1]) (StreamWriter::emit_window). Serial when
// nthreads<=1; otherwise a producer pool feeds a single writer through a bounded
// ring reorder buffer (memory O(C windows), deterministic output; C from
// window_lookahead).
template <class MakeWorker, class Compute>
inline void run_windows(const std::vector<Window> &windows, std::size_t nthreads,
                        int nstreams, std::vector<StreamWriter> &writers,
                        MakeWorker make_worker, Compute compute,
                        std::size_t window_bytes = 0) {
    const std::size_t nwin = windows.size();
    auto call = [&](auto &ws, const Window &w, std::vector<std::vector<float>> &vals,
                    std::vector<int64_t> &edges) {
        edges.clear();
        if constexpr (std::is_invocable_v<Compute &, decltype(ws), const Window &,
                                          std::vector<std::vector<float>> &,
                                          std::vector<int64_t> &>)
            compute(ws, w, vals, edges);
        else
            compute(ws, w, vals);
    };
    if (nthreads <= 1) {
        auto ws = make_worker();
        std::vector<std::vector<float>> vals;
        std::vector<int64_t> edges;
        for (const Window &w : windows) {
            check_python_signals();
            call(ws, w, vals, edges);
            for (int s = 0; s < nstreams; ++s)
                writers[s].emit_window(w.tid, w.bin0, vals[s], edges);
        }
        return;
    }

    const std::size_t C = window_lookahead(nthreads, window_bytes);
    struct Slot { bool ready = false; std::size_t gidx = SIZE_MAX;
                  std::vector<std::vector<float>> values; std::vector<int64_t> edges; };
    std::vector<Slot> ring(C);
    std::mutex m;
    std::condition_variable cv_ready, cv_free;
    std::atomic<std::size_t> next_win{0};
    std::atomic<bool> cancelled{false};
    std::size_t writer_cursor = 0;  // guarded by m
    std::exception_ptr err;

    auto producer = [&]() {
        parallel_cancel_flag = &cancelled;
        try {
            auto ws = make_worker();
            std::vector<std::vector<float>> vals;
            std::vector<int64_t> edges;
            while (!cancelled.load(std::memory_order_relaxed)) {
                const std::size_t w = next_win.fetch_add(1, std::memory_order_relaxed);
                if (w >= nwin) break;
                call(ws, windows[w], vals, edges);
                std::unique_lock<std::mutex> lk(m);
                cv_free.wait(lk, [&] { return err || w < writer_cursor + C; });
                if (err) break;
                Slot &s = ring[w % C];
                s.gidx = w; s.values.swap(vals); s.edges.swap(edges); s.ready = true;
                cv_ready.notify_all();
            }
        } catch (...) {
            std::unique_lock<std::mutex> lk(m);
            if (!err) err = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
            cv_ready.notify_all(); cv_free.notify_all();
        }
        parallel_cancel_flag = nullptr;
    };

    std::vector<WorkerThread> pool;
    pool.reserve(nthreads);
    try {
        for (std::size_t i = 0; i < nthreads; ++i) pool.emplace_back(producer);
    } catch (...) {
        // Do not unwind across joinable threads if the OS refuses to create the
        // complete pool. Wake any producers already waiting on the ring buffer.
        {
            std::lock_guard<std::mutex> lk(m);
            if (!err) err = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
        }
        cv_ready.notify_all();
        cv_free.notify_all();
        for (auto &th : pool) th.join();
        std::rethrow_exception(err);
    }

    // Return the preceding window's storage through the ring to a producer.
    // This retains bounded ownership while avoiding fresh output allocations.
    std::vector<std::vector<float>> vals;
    std::vector<int64_t> edges;
    for (std::size_t wc = 0; wc < nwin; ++wc) {
        {
            std::unique_lock<std::mutex> lk(m);
            while (!err) {
                Slot &s = ring[wc % C];
                if (s.ready && s.gidx == wc) break;
                cv_ready.wait_for(lk, std::chrono::milliseconds(50));
                if (err) break;
                lk.unlock();
                try {
                    check_python_signals();
                } catch (...) {
                    lk.lock();
                    if (!err) err = std::current_exception();
                    cancelled.store(true, std::memory_order_relaxed);
                    cv_free.notify_all();
                    break;
                }
                lk.lock();
            }
            if (err) break;
            Slot &s = ring[wc % C];
            vals.swap(s.values);
            edges.swap(s.edges);
            s.ready = false; s.gidx = SIZE_MAX;
            writer_cursor = wc + 1;
        }
        cv_free.notify_all();
        try {
            for (int s = 0; s < nstreams; ++s)
                writers[s].emit_window(windows[wc].tid, windows[wc].bin0, vals[s], edges);
        } catch (...) {
            std::unique_lock<std::mutex> lk(m);
            if (!err) err = std::current_exception();
            cancelled.store(true, std::memory_order_relaxed);
            cv_free.notify_all();
            break;
        }
    }
    for (auto &th : pool) th.join();
    if (err) std::rethrow_exception(err);
}

}  // namespace dtp
