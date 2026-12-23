// Native BAM coverage, filtering, normalization and bounded-window output.
// The production writer is shared by all coverage operations.

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "parallel.hpp"
#include "numeric.hpp"

#include <cstdio>
#include <cerrno>
#include <fcntl.h>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif

#include <htslib/bgzf.h>
#include <htslib/cram.h>
#include <htslib/hfile.h>
#include <htslib/hts.h>
#include <htslib/sam.h>
#include <libdeflate.h>

#include "libBigWig/bigWig.h"
#define DTP_HTSLIB_HANDLES
#include "handles.hpp"
#include "display_path.hpp"
#include "streaming.hpp"
#include "writer_common.hpp"

namespace py = pybind11;

// htslib is built with 64-bit file offsets and takes off_t pointers.
static_assert(sizeof(off_t) == 8, "compile with the off_t width of the vendored htslib");

namespace {

using dtp::OutFmt;
using dtp::StreamWriter;
using dtp::Window;
using dtp::validate_writer_options;
using dtp::checked_float;
using dtp::HtsFilePtr;
using dtp::open_alignments;
using dtp::HdrPtr;
using dtp::IdxPtr;
using dtp::BamRecordPtr;
using dtp::IteratorPtr;
using dtp::BigWigOutput;
using dtp::FilePtr;

constexpr uint32_t MAX_WINDOW_BINS = 1u << 18;
constexpr uint64_t TARGET_WINDOW_BP = 1u << 20;

inline void poll_coverage_work(uint64_t count) {
    if ((count & 4095u) != 0) return;
    if (dtp::running_in_parallel_worker()) {
        if (dtp::interruption_requested())
            throw std::runtime_error("coverage computation cancelled");
    } else {
        dtp::check_python_signals();
    }
}

inline uint64_t splitmix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

inline uint64_t fnv1a(const char *data, std::size_t size, uint64_t hash = 1469598103934665603ULL) {
    for (std::size_t i = 0; i < size; ++i) hash = (hash ^ static_cast<unsigned char>(data[i])) * 1099511628211ULL;
    return hash;
}

uint32_t coverage_window_bins(uint32_t bin_size, int requested = 0) {
    if (bin_size == 0)
        throw std::runtime_error("binSize must be > 0");
    if (requested < 0)
        throw std::runtime_error("window_size must be >= 0");
    const uint64_t bp_limited = std::max<uint64_t>(
        1, TARGET_WINDOW_BP / static_cast<uint64_t>(bin_size));
    const uint64_t requested_limit = requested > 0
        ? static_cast<uint64_t>(requested) : MAX_WINDOW_BINS;
    return static_cast<uint32_t>(std::max<uint64_t>(
        1, std::min<uint64_t>({MAX_WINDOW_BINS, bp_limited,
                               requested_limit})));
}

// Version string of the vendored htslib -- a trivial proof the library is
// actually linked and callable.
std::string htslib_version() {
    return std::string(hts_version());
}

inline bool readable_file(const std::string &path) {
    std::FILE *handle = std::fopen(path.c_str(), "rb");
    if (!handle) return false;
    std::fclose(handle);
    return true;
}

// htslib's own local index finder (hts_internal.h), the one sam_index_load
// uses for a local file.
extern "C" int hts_idx_check_local(const char *fn, int fmt, char **fnidx);

// The index file the loader would open, chosen by the detected format (not
// the file name) and found by htslib's own rules. The CLI includes this exact
// file in its input/output alias check before any writer is opened.
std::string resolve_bam_index_path(const std::string &bam_path) {
    const std::size_t delim = bam_path.find(HTS_IDX_DELIM);
    if (delim != std::string::npos)
        return bam_path.substr(delim + std::strlen(HTS_IDX_DELIM));
    const HtsFilePtr file(readable_file(bam_path) ? hts_open(bam_path.c_str(), "r") : nullptr);
    const int fmt = file && hts_get_format(file.get())->format == cram ? HTS_FMT_CRAI : HTS_FMT_BAI;
    char *found = nullptr;
    if (hts_idx_check_local(bam_path.c_str(), fmt, &found) != 1 || !found) {
        std::free(found);
        return "";
    }
    std::string index(found);
    std::free(found);
    return index;
}

using dtp::display_path;

// An open BAM/CRAM/SAM(.gz) with its header and, when `indexed`, its index.
// Every handle that iterates loads its own index: a CRAM index sets the
// region on the handle that loaded it, so one index cannot serve two handles.
// `reference` is the indexed FASTA a CRAM decodes against ("" lets htslib
// resolve it from the header UR/M5 tags, REF_PATH and REF_CACHE).
// What a .bai/.csi walk learns before htslib loads the index: whether every
// reference with bins carries its statistics bin and the file ends with the
// unplaced count (both optional), and each reference's record span from its
// statistics bin, as virtual offsets [begin, end).
struct IndexLayout {
    bool complete_stats = true;
    struct Span { int tid; uint64_t begin, end; };
    std::vector<Span> spans;
};

struct Alignments {
    HtsFilePtr file;
    HdrPtr hdr;
    IdxPtr idx;
    std::string path, reference;
    IndexLayout layout;
};

IndexLayout check_index_bins(const std::string &path);

Alignments open_reads(const std::string &path, const std::string &reference, bool indexed) {
    Alignments a{{}, {}, {}, path, reference, {}};
    a.file = open_alignments(path, "could not open BAM/CRAM: " + display_path(path));
    if (a.file.get()->format.category != sequence_data)
        throw std::runtime_error("not a sequence (BAM/SAM/CRAM) file: " + display_path(path));
    if (a.file.get()->format.format == cram) {
        // Decode only the fields coverage reads: without SEQ/QUAL htslib needs
        // no reference except for multi-reference slices (TLEN decoding). The
        // tags are decoded whole (the mate's end comes from MC); MD/NM, which
        // would need the reference and SEQ, are not rebuilt.
        hts_set_opt(a.file.get(), CRAM_OPT_REQUIRED_FIELDS,
                    SAM_QNAME | SAM_FLAG | SAM_RNAME | SAM_POS | SAM_MAPQ | SAM_CIGAR |
                    SAM_RNEXT | SAM_PNEXT | SAM_TLEN | SAM_AUX);
        hts_set_opt(a.file.get(), CRAM_OPT_DECODE_MD, 0);
        if (!reference.empty() && hts_set_fai_filename(a.file.get(), reference.c_str()) != 0)
            throw std::runtime_error("could not load the reference FASTA: " + display_path(reference));
    }
    a.hdr.reset(sam_hdr_read(a.file.get()));
    if (!a.hdr.get()) throw std::runtime_error("could not read header: " + display_path(path));
    if (indexed) {
        a.layout = check_index_bins(path);  // before htslib reads it
        a.idx.reset(sam_index_load(a.file.get(), path.c_str()));
        if (!a.idx.get())
            throw std::runtime_error(
                "no usable index for '" + display_path(path) +
                "'. Coordinate-sort and index the file (samtools index).");
    }
    return a;
}

// A read status below -1 is a decoding failure.
int checked_read(int status) {
    if (status >= -1) return status;
    throw std::runtime_error(
        "error reading BAM/CRAM data (truncated or corrupt input, or a CRAM whose "
        "reference is needed but not found: pass --referenceFasta FILE)");
}

// References a .bai/.csi lists statistics for (htslib reads past the index
// for a target it does not list); 0 for CRAI, which stores none.
int indexed_references(const Alignments &a) {
    return hts_idx_fmt(a.idx.get()) == HTS_FMT_CRAI ? 0 : hts_idx_nseq(a.idx.get());
}

// A damaged or foreign index can load and still return no reads where the
// file has them (htslib then yields an empty track). Probe each reference the
// index counts reads on, and the reference of the file's first placed record
// (CRAI has no counts), and require the index to find a read there.
std::runtime_error index_mismatch(const std::string &path, const std::string &why) {
    return std::runtime_error("the index of '" + display_path(path) +
                              "' does not match the file (" + why +
                              "); re-index it (samtools index)");
}

// Walk a .bai/.csi before htslib loads it: htslib loops forever querying a bin
// id it cannot place (one above INT_MAX), and before 1.24.1 its loader freed an
// unset pointer when the file ended inside a bin; a cut index also gets a
// clearer message here than htslib's. Reject bin ids the format cannot hold,
// CSI geometry htslib's arithmetic cannot represent (it computes the bin count
// in an int, and coordinate shifts up to min_shift + 3 * depth in 64 bits) and
// counts that run past the end. CRAI has no bins.
IndexLayout check_index_bins(const std::string &path) {
    IndexLayout layout;
    const std::size_t delim = path.find(HTS_IDX_DELIM);
    const std::string index = delim == std::string::npos
        ? resolve_bam_index_path(path) : path.substr(delim + std::strlen(HTS_IDX_DELIM));
    BGZF *opened = index.empty() ? nullptr : bgzf_open(index.c_str(), "r");
    if (!opened) return layout;
    std::unique_ptr<BGZF, int (*)(BGZF *)> fp(opened, bgzf_close);
    uint8_t buffer[4096];
    const auto skip = [&](uint64_t n) {
        while (n) {
            const std::size_t step = std::min<uint64_t>(n, sizeof buffer);
            if (bgzf_read(fp.get(), buffer, step) != static_cast<ssize_t>(step))
                throw index_mismatch(path, "it ends early");
            n -= step;
        }
    };
    const auto u32 = [&] {
        skip(4);
        return uint32_t(buffer[0]) | uint32_t(buffer[1]) << 8 |
               uint32_t(buffer[2]) << 16 | uint32_t(buffer[3]) << 24;
    };
    const auto u64 = [&] { const uint64_t low = u32(); return low | uint64_t(u32()) << 32; };
    // An index with no content at all (the CRAI of a CRAM without reads) has
    // no bins to check; htslib judges whether it is usable.
    const ssize_t magic = bgzf_read(fp.get(), buffer, 4);
    if (magic == 0) return layout;
    if (magic != 4) throw index_mismatch(path, "it ends early");
    const bool csi = std::memcmp(buffer, "CSI\1", 4) == 0;
    if (!csi && std::memcmp(buffer, "BAI\1", 4) != 0) return layout;
    uint64_t max_bin = 37449;
    if (csi) {
        const uint32_t min_shift = u32();
        const uint32_t depth = u32();
        if (depth > 9 || min_shift > 62 || min_shift + 3 * depth > 62)
            throw index_mismatch(path, "its depth or minimum shift is impossible");
        max_bin = ((uint64_t(1) << ((depth + 1) * 3)) - 1) / 7;
        skip(u32());  // aux
    }
    const uint32_t refs = u32();
    for (uint32_t tid = 0; tid < refs; ++tid) {
        const uint32_t bins = u32();
        bool stats = false;
        for (uint32_t i = 0; i < bins; ++i) {
            const uint32_t bin = u32();
            if (bin > max_bin + 1)
                throw index_mismatch(path, "bin id " + std::to_string(bin) + " is impossible");
            if (csi) skip(8);  // loffset
            const uint32_t chunks = u32();
            if (bin == max_bin + 1 && chunks == 2) {
                // Statistics bin: the record span, then mapped/unmapped counts.
                stats = true;
                const uint64_t begin = u64(), end = u64();
                skip(16);
                layout.spans.push_back({static_cast<int>(tid), begin, end});
            } else {
                skip(uint64_t(chunks) * 16);
            }
        }
        if (bins && !stats) layout.complete_stats = false;
        if (!csi) skip(uint64_t(u32()) * 8);
    }
    // The optional unplaced-record count closes the file.
    if (bgzf_read(fp.get(), buffer, 8) != 8) layout.complete_stats = false;
    return layout;
}

void check_index(Alignments &a, const std::string &path) {
    const int n = sam_hdr_nref(a.hdr.get());
    const auto mismatch = [&](const std::string &why) { return index_mismatch(path, why); };
    const int listed = indexed_references(a);
    if (listed > n) throw mismatch("it lists more references than the header");
    std::vector<int> probes;
    for (int tid = 0; tid < listed; ++tid) {
        uint64_t mapped = 0, unmapped = 0;
        if (hts_idx_get_stat(a.idx.get(), tid, &mapped, &unmapped) >= 0 && mapped + unmapped)
            probes.push_back(tid);
    }
    BamRecordPtr record(bam_init1());
    if (!record.get()) throw std::runtime_error("could not allocate a BAM record");
    // Only placement is needed: a CRAM then skips sequence and reference decoding.
    hts_set_opt(a.file.get(), CRAM_OPT_REQUIRED_FIELDS, SAM_FLAG | SAM_RNAME | SAM_POS);
    if (checked_read(sam_read1(a.file.get(), a.hdr.get(), record.get())) >= 0 &&
        record.get()->core.tid >= 0 && record.get()->core.tid < n)
        probes.push_back(record.get()->core.tid);
    std::sort(probes.begin(), probes.end());
    probes.erase(std::unique(probes.begin(), probes.end()), probes.end());
    for (int tid : probes) {
        IteratorPtr it(sam_itr_queryi(a.idx.get(), tid, 0, sam_hdr_tid2len(a.hdr.get(), tid)));
        if (!it.get() || sam_itr_next(a.file.get(), it.get(), record.get()) < 0)
            throw mismatch(std::string("it finds no reads on ") +
                           sam_hdr_tid2name(a.hdr.get(), tid));
    }
    // A BAM index's statistics bin records where each reference's records
    // begin and end: the first must be on that reference and the next after
    // the end must not be (an index of another file with the same header
    // passes the probes above but ends elsewhere).
    if (a.file.get()->format.format == bam) {
        BGZF *bgzf = a.file.get()->fp.bgzf;
        const auto tid_at = [&](uint64_t offset) {
            if (bgzf_seek(bgzf, static_cast<int64_t>(offset), SEEK_SET) < 0) return -3;
            const int status = sam_read1(a.file.get(), a.hdr.get(), record.get());
            return status < -1 ? -3 : status == -1 ? -2 : record.get()->core.tid;
        };
        for (const auto &span : a.layout.spans) {
            if (span.tid >= n) continue;
            const std::string name = sam_hdr_tid2name(a.hdr.get(), span.tid);
            if (span.end > span.begin && tid_at(span.begin) != span.tid)
                throw mismatch("its records of " + name + " start elsewhere");
            const int next = tid_at(span.end);
            if (next == -3 || next == span.tid)
                throw mismatch("its records of " + name + " end elsewhere");
        }
    }
    hts_set_opt(a.file.get(), CRAM_OPT_REQUIRED_FIELDS, INT_MAX);
}

// Mapped and unmapped records per reference plus the unplaced count, from the
// index statistics (.bai/.csi). CRAI stores none, and a .bai/.csi may omit
// them, so such a file is counted by one pass that decodes only the flag and
// reference fields.
struct ReadCounts {
    std::vector<uint64_t> mapped, unmapped;
    uint64_t no_coor = 0;
};

ReadCounts read_counts(Alignments &a, const std::string &path, int threads = 1) {
    const int n = sam_hdr_nref(a.hdr.get());
    ReadCounts counts{std::vector<uint64_t>(n), std::vector<uint64_t>(n)};
    // A .bai/.csi without the optional statistics is counted like a CRAM.
    if (hts_idx_fmt(a.idx.get()) != HTS_FMT_CRAI && a.layout.complete_stats) {
        for (int tid = 0; tid < std::min(n, indexed_references(a)); ++tid)
            // -1: no index metadata for a target without reads
            if (hts_idx_get_stat(a.idx.get(), tid, &counts.mapped[tid], &counts.unmapped[tid]) < 0)
                counts.mapped[tid] = counts.unmapped[tid] = 0;
        counts.no_coor = hts_idx_get_n_no_coor(a.idx.get());
        return counts;
    }
    Alignments scan = open_reads(a.path, a.reference, false);
    hts_set_opt(scan.file.get(), CRAM_OPT_REQUIRED_FIELDS, SAM_FLAG | SAM_RNAME);
    if (threads > 1) hts_set_threads(scan.file.get(), threads);
    BamRecordPtr record(bam_init1());
    if (!record.get()) throw std::runtime_error("could not allocate a BAM record");
    while (checked_read(sam_read1(scan.file.get(), scan.hdr.get(), record.get())) >= 0) {
        const int tid = record.get()->core.tid;
        if (tid < 0 || tid >= n) ++counts.no_coor;
        else if (record.get()->core.flag & BAM_FUNMAP) ++counts.unmapped[tid];
        else ++counts.mapped[tid];
    }
    return counts;
}

// Per-reference read counts (see read_counts). Returns one dict per target plus
// the count of unplaced reads. This is the data the corrected normalization
// denominator is built from (mapped-alignment count per target, honoring
// --ignoreForNormalization by dropping chromosomes here).
// With counts=false only names and lengths are returned, from the header, so a
// CRAM or a stats-less index needs no counting pass.
py::dict bam_index_stats(const std::string &path, const std::string &reference_fasta, bool with_counts) {
    Alignments a = open_reads(path, reference_fasta, true);
    check_index(a, path);
    const int n = sam_hdr_nref(a.hdr.get());
    if (!with_counts) {
        py::list targets;
        for (int tid = 0; tid < n; ++tid)
            targets.append(py::dict(py::arg("name") = std::string(sam_hdr_tid2name(a.hdr.get(), tid)),
                                    py::arg("length") = static_cast<uint64_t>(sam_hdr_tid2len(a.hdr.get(), tid))));
        return py::dict(py::arg("targets") = targets, py::arg("n_targets") = n);
    }
    const ReadCounts counts = read_counts(a, path);
    py::list targets;
    uint64_t total_mapped = 0;
    uint64_t total_unmapped = 0;
    for (int tid = 0; tid < n; ++tid) {
        total_mapped += counts.mapped[tid];
        total_unmapped += counts.unmapped[tid];
        py::dict t;
        t["name"] = std::string(sam_hdr_tid2name(a.hdr.get(), tid));
        t["length"] = static_cast<uint64_t>(sam_hdr_tid2len(a.hdr.get(), tid));
        t["mapped"] = counts.mapped[tid];
        t["unmapped"] = counts.unmapped[tid];
        targets.append(std::move(t));
    }

    py::dict out;
    out["targets"] = targets;
    out["n_targets"] = n;
    out["total_mapped"] = total_mapped;      // NB: includes secondary/supplementary
    out["total_unmapped"] = total_unmapped;
    out["n_no_coor"] = counts.no_coor;
    return out;
}

// --- P1: single-thread binned coverage -------------------------------------
//
// Coverage is built genomecov-style: a difference-array sweep over each read's
// *aligned blocks* (CIGAR M/=/X; D and N gap the block, matching pysam
// get_blocks and Bioconductor coverage()), giving true per-base depth. Bins
// aggregate that depth:
//   mean  = sum(depth over bin) / bin_width   (Bioconductor binnedAverage /
//           tileGenome; == deeptools at binSize 1)   [default]
//   sum   = sum(depth over bin)               (total coverage in the bin)
//   count = #reads overlapping the bin, deduped per read (bamCoverage parity)
//
// mean/sum use the O(1)-per-block bin-resolution accumulator below (no per-base
// array): edge bins get their partial overlap, fully-covered interior bins get
// binSize via a bin-level range delta. count uses a per-read bin-dedup delta.

enum class Agg { Mean, Sum, Count };

// SAM FLAG bits, named per the SAM spec / Picard "explain flags"
// (broadinstitute.github.io/picard/explain-flags.html). Own constants rather
// than htslib's BAM_F* so the filtering code reads self-documenting.
constexpr uint16_t SAM_READ_PAIRED    = 0x001;  // read paired
constexpr uint16_t SAM_PROPER_PAIR    = 0x002;  // read mapped in proper pair
constexpr uint16_t SAM_READ_UNMAPPED  = 0x004;  // read unmapped
constexpr uint16_t SAM_MATE_UNMAPPED  = 0x008;  // mate unmapped
constexpr uint16_t SAM_READ_REVERSE   = 0x010;  // read reverse strand
constexpr uint16_t SAM_MATE_REVERSE   = 0x020;  // mate reverse strand
constexpr uint16_t SAM_FIRST_IN_PAIR  = 0x040;  // first in pair (read1)
constexpr uint16_t SAM_SECOND_IN_PAIR = 0x080;  // second in pair (read2)
constexpr uint16_t SAM_SECONDARY      = 0x100;  // not primary alignment
constexpr uint16_t SAM_QC_FAIL        = 0x200;  // fails platform/vendor QC
constexpr uint16_t SAM_DUPLICATE      = 0x400;  // PCR or optical duplicate
constexpr uint16_t SAM_SUPPLEMENTARY  = 0x800;  // supplementary alignment

// --samFlagInclude: (bits that must be set, bits that must be unset) patterns.
// A read passes when the list is empty or it matches any pattern.
using FlagPatterns = std::vector<std::pair<uint16_t, uint16_t>>;
inline bool flag_included(uint16_t flag, const FlagPatterns &patterns) {
    if (patterns.empty()) return true;
    for (const auto &[set, unset] : patterns)
        if ((flag & set) == set && !(flag & unset)) return true;
    return false;
}

// Library strandedness: which read of a pair is sense to the transcript.
//   Forward = second/fr/secondstrand: read1 sense.
//   Reverse = first/rf/firststrand (dUTP): read2 sense.
enum class Strand { None, Forward, Reverse };
// Which transcript strand to output.
enum class StrandFilter { None, Forward, Reverse };
// Default flag policy: Primary excludes secondary+supplementary; Deeptools keeps
// stock behaviour (skip only unmapped).
enum class FilterMode { Primary, Deeptools };
// Collapse a fragment to one end / its centre (single base by default).
enum class Collapse { None, FivePrime, ThreePrime, Center };
// Orient the fragment-touch test (P8) by strand (needs strandedness).
enum class TouchStrand { Ignore, Sense, Antisense };

// Transcript strand of a read (+1 forward / -1 reverse) given library type.
inline int transcript_strand(const bam1_t *b, Strand s) {
    const uint16_t f = b->core.flag;
    const int read_sign = (f & SAM_READ_REVERSE) ? -1 : +1;
    const bool is_read2 = (f & SAM_READ_PAIRED) && (f & SAM_SECOND_IN_PAIR);
    if (s == Strand::Forward)  // read1 sense
        return is_read2 ? -read_sign : read_sign;
    // Strand::Reverse -- read2 sense (dUTP)
    return is_read2 ? read_sign : -read_sign;
}

// Extract aligned blocks [start,end) from a BAM record's CIGAR. D/N gap the
// block; query-only ops (I/S/H/P) do not advance the reference.
inline void extract_blocks(const bam1_t *b,
                           std::vector<std::pair<int64_t, int64_t>> &out) {
    out.clear();
    const uint32_t *cig = bam_get_cigar(b);
    const int n = b->core.n_cigar;
    int64_t pos = b->core.pos;
    int64_t bstart = 0, bend = 0;
    bool open = false;
    for (int k = 0; k < n; ++k) {
        const int op = bam_cigar_op(cig[k]);
        const int64_t len = bam_cigar_oplen(cig[k]);
        if (op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF) {
            if (len == 0) continue;  // `0M` aligns nothing
            if (!open) { bstart = pos; open = true; }
            bend = pos + len;
            pos += len;
        } else if (op == BAM_CDEL || op == BAM_CREF_SKIP) {
            if (open) { out.emplace_back(bstart, bend); open = false; }
            pos += len;
        }
        // BAM_CINS / BAM_CSOFT_CLIP / BAM_CHARD_CLIP / BAM_CPAD: no ref advance.
    }
    if (open) out.emplace_back(bstart, bend);
}

// A read's introns: its CIGAR N gaps (deletions are not introns).
inline void extract_introns(const bam1_t *b,
                            std::vector<std::pair<int64_t, int64_t>> &out) {
    out.clear();
    const uint32_t *cig = bam_get_cigar(b);
    int64_t pos = b->core.pos;
    for (uint32_t k = 0; k < b->core.n_cigar; ++k) {
        const int op = bam_cigar_op(cig[k]);
        const int64_t len = bam_cigar_oplen(cig[k]);
        if (op == BAM_CREF_SKIP) out.emplace_back(pos, pos + len);
        if (bam_cigar_type(op) & 2) pos += len;
    }
}

// Removes the start-sorted `gaps` from the start-sorted, disjoint `iv`.
inline void subtract_gaps(std::vector<std::pair<int64_t, int64_t>> &iv,
                          const std::vector<std::pair<int64_t, int64_t>> &gaps) {
    if (gaps.empty()) return;
    std::vector<std::pair<int64_t, int64_t>> out;
    std::size_t g = 0;
    for (auto [s, e] : iv) {
        while (g < gaps.size() && gaps[g].second <= s) ++g;
        for (std::size_t k = g; k < gaps.size() && gaps[k].first < e; ++k) {
            if (gaps[k].first > s) out.emplace_back(s, gaps[k].first);
            s = std::max(s, gaps[k].second);
        }
        if (e > s) out.emplace_back(s, e);
    }
    iv.swap(out);
}

// Joins the start-sorted `other` into the start-sorted, disjoint `iv`, so an
// overlap of the two is covered once.
inline void join_blocks(std::vector<std::pair<int64_t, int64_t>> &iv,
                        const std::vector<std::pair<int64_t, int64_t>> &other) {
    std::vector<std::pair<int64_t, int64_t>> all(iv.size() + other.size());
    std::merge(iv.begin(), iv.end(), other.begin(), other.end(), all.begin());
    iv.clear();
    for (const auto &block : all) {
        if (!iv.empty() && block.first <= iv.back().second)
            iv.back().second = std::max(iv.back().second, block.second);
        else iv.push_back(block);
    }
}

// All parsed coverage options, shared by the serial and parallel drivers so the
// per-read logic has a single source of truth.
struct CovParams {
    std::string reference;  // indexed FASTA for CRAM decoding, or ""
    uint32_t bin_size;
    Agg agg;
    int min_mapq;
    FlagPatterns include;
    uint16_t exclude;
    int min_frag;
    int max_frag;
    bool extend;
    int extend_len;
    bool skip_introns;  // with extend: never fill an alignment's own introns
    Strand strand;
    StrandFilter sfilter;
    Collapse collapse;
    int collapsed_len;
    bool fragments;  // --countUnit fragment: each template counts once
    // --edgeGaps deeptools: |TLEN| or M+D+=+X as the length, aligned ends to
    // collapse (deepTools 3.5.6). include: a read spans POS .. reference end.
    bool deeptools_edges = false;
    uint32_t window_bins;
    // Counting passes only: alignments on these references count nothing,
    // so their mates are lone mates.
    const std::vector<char> *ignore_tid = nullptr;
    double scale;        // normalization x scaleFactor (stream 0 / plus)
    double scale_minus;  // normalization x scaleFactor x scaleFactorMinus (minus)
    bool rpkm;           // divide read-count output by each bin's actual width
    int nstreams;  // 1, or 2 for --filterRNAstrand split
    bool split;    // route reads to stream 0 (+)/1 (-) by transcript strand
    // Accumulate one stream in two lanes by transcript strand, for a
    // strand-aware black/whitelist mask; the masked lanes are then summed.
    bool strand_lanes;
    bool overlap_filter;  // whitelist/blacklist are touch filters, not masks
    bool has_blacklist;
    bool has_whitelist;
    TouchStrand touch_strand;  // orient the touch test by strand
};

// Reference length of the aligned bases (M, D, =, X; introns excluded).
inline uint64_t aligned_reference_length(const bam1_t *rec) {
    uint64_t length = 0;
    const uint32_t *cigar = bam_get_cigar(rec);
    for (uint32_t i = 0; i < rec->core.n_cigar; ++i) {
        const int op = bam_cigar_op(cigar[i]);
        if (op == BAM_CMATCH || op == BAM_CDEL || op == BAM_CEQUAL || op == BAM_CDIFF)
            length += bam_cigar_oplen(cigar[i]);
    }
    return length;
}

inline uint64_t absolute_tlen(int64_t tlen) {
    return tlen < 0 ? static_cast<uint64_t>(-(tlen + 1)) + 1 : static_cast<uint64_t>(tlen);
}

// What the flags and mate fields of one record allow: a mate of a proper pair
// (both mates must say so; the mates must also face each other, which needs
// their aligned positions). TLEN is needed (`tlen`) only where it is the sole
// evidence of the partner's end: a lone mate without an MC tag.
inline bool proper_metadata(const bam1_t *rec, bool tlen) {
    const uint16_t flag = rec->core.flag;
    return (flag & SAM_READ_PAIRED) && (flag & SAM_PROPER_PAIR) &&
           !(flag & SAM_MATE_UNMAPPED) && (!tlen || rec->core.isize != 0) &&
           rec->core.mtid == rec->core.tid && rec->core.mpos >= 0 &&
           bool(flag & SAM_READ_REVERSE) != bool(flag & SAM_MATE_REVERSE);
}

// The reference span from a record's first to its last aligned base
// (M/=/X), [first, last); first == last when nothing aligns.
inline void aligned_span(const bam1_t *rec, int64_t &first, int64_t &last) {
    const uint32_t *cigar = bam_get_cigar(rec);
    int64_t at = rec->core.pos;
    first = last = at;
    bool seen = false;
    for (uint32_t i = 0; i < rec->core.n_cigar; ++i) {
        const int op = bam_cigar_op(cigar[i]);
        const int64_t len = bam_cigar_oplen(cigar[i]);
        if ((op == BAM_CMATCH || op == BAM_CEQUAL || op == BAM_CDIFF) && len > 0) {
            if (!seen) first = at;
            seen = true;
            last = at + len;
        }
        if (bam_cigar_type(op) & 2) at += len;
    }
    if (!seen) last = first;
}

using Extent = std::pair<int64_t, int64_t>;

// The fragment of a proper-pair mate seen without its partner, the partner's
// end taken from its MC tag (its CIGAR at the mate position), else from TLEN:
// `span` from the forward mate's POS to the reverse mate's reference end,
// `aligned` from the forward mate's first to the reverse mate's last aligned
// base (the deeptools --collapse ends). Each is empty (start >= end) when the
// record says no such fragment exists. `first`/`last` are the record's own
// aligned ends, `end` its reference end.
struct LoneSpans {
    Extent span{0, 0}, aligned{0, 0};
    bool valid() const { return span.first < span.second; }
};

inline LoneSpans lone_bounds(const bam1_t *rec, int64_t first, int64_t last, int64_t end,
                             const uint8_t *mc) {
    LoneSpans out;
    if (first == last) return out;
    const bool reverse = rec->core.flag & SAM_READ_REVERSE;
    const int64_t here = rec->core.pos, there = rec->core.mpos;
    int64_t mate_first, mate_last, mate_end;
    const char *cigar = mc ? bam_aux2Z(mc) : nullptr;
    if (cigar) {
        int64_t at = there;
        bool seen = false;
        mate_first = mate_last = there;
        for (const char *c = cigar; *c;) {
            char *stop = nullptr;
            const long long n = std::strtoll(c, &stop, 10);
            if (stop == c || !*stop || n < 0) return out;
            const char op = *stop;
            c = stop + 1;
            if (op == 'M' || op == '=' || op == 'X') {
                if (!seen) mate_first = at;
                seen = true;
                mate_last = at + n;
            }
            if (op == 'M' || op == 'D' || op == 'N' || op == '=' || op == 'X') at += n;
        }
        if (!seen) return out;
        mate_end = at;
    } else {
        if (rec->core.isize == 0) return out;
        mate_first = there;
        mate_last = mate_end =
            std::min(here, there) + static_cast<int64_t>(absolute_tlen(rec->core.isize));
        if (!reverse && mate_last <= there) return out;
    }
    if (reverse) {
        out.span = {there, end};
        out.aligned = {mate_first, last};
    } else {
        out.span = {here, mate_end};
        out.aligned = {first, mate_last};
    }
    return out;
}

// The aux fields the mate join reads, found in one walk: the first RG and MC.
// MC:Z:* (mate CIGAR unknown) counts as no MC tag.
struct AuxTags {
    const uint8_t *rg = nullptr, *mc = nullptr;
    explicit AuxTags(const bam1_t *rec) {
        if (!rec) return;
        for (const uint8_t *s = bam_aux_first(rec); s && !(rg && mc); s = bam_aux_next(rec, s)) {
            const char *tag = bam_aux_tag(s);
            if (!rg && tag[0] == 'R' && tag[1] == 'G') rg = s;
            else if (!mc && tag[0] == 'M' && tag[1] == 'C') {
                const char *cigar = bam_aux2Z(s);
                if (cigar && std::strcmp(cigar, "*")) mc = s;
            }
        }
    }
    const char *group() const { return rg ? bam_aux2Z(rg) : nullptr; }
};

// Whether a lone proper-pair mate has a fragment between its aligned ends
// (the strand probe and the --extendReads length estimate).
inline bool lone_span(const bam1_t *rec) {
    if (!proper_metadata(rec, false)) return false;
    int64_t first, last;
    aligned_span(rec, first, last);
    const Extent aligned = lone_bounds(rec, first, last, bam_endpos(rec),
                                       AuxTags(rec).mc).aligned;
    return aligned.first < aligned.second;
}

// pysam.AlignedSegment.infer_query_length(always=False): query-consuming CIGAR
// operations, excluding hard clips: the read length behind the estimated
// --extendReads value.
inline int64_t inferred_query_length(const bam1_t *rec) {
    if (rec->core.l_qseq > 0) return rec->core.l_qseq;
    int64_t length = 0;
    const uint32_t *cigar = bam_get_cigar(rec);
    for (uint32_t i = 0; i < rec->core.n_cigar; ++i) {
        const int op = bam_cigar_op(cigar[i]);
        if (op == BAM_CMATCH || op == BAM_CINS || op == BAM_CSOFT_CLIP ||
            op == BAM_CEQUAL || op == BAM_CDIFF)
            length += bam_cigar_oplen(cigar[i]);
    }
    return length;
}

// Strand-split region set: `all` (strand-agnostic, for masking / touch_strand=ignore)
// plus per-strand merged sets for strand-aware touch. An unstranded feature (strand 0)
// goes into all three, so it matches either fragment orientation.
struct RegionSet {
    std::vector<std::pair<uint32_t, uint32_t>> all, plus, minus;
    bool empty() const { return all.empty(); }
};

// The per-alignment read filters (all but the fragment length, which is
// judged with the mate; see MateResolver::emit).
inline bool passes_filters(const bam1_t *rec, const CovParams &P) {
    const uint16_t flag = rec->core.flag;
    if (flag & P.exclude) return false;
    if (!flag_included(flag, P.include)) return false;
    if (rec->core.qual < P.min_mapq) return false;
    if (P.sfilter != StrandFilter::None) {
        const int ts = transcript_strand(rec, P.strand);
        if (P.sfilter == StrandFilter::Forward && ts != +1) return false;
        if (P.sfilter == StrandFilter::Reverse && ts != -1) return false;
    }
    return true;
}

// Collapses [fs, fe) to its 5'/3' end (by `sign`) or centre, clamped to the
// span and to [0, limit).
inline void collapse_span(int64_t fs, int64_t fe, int sign, const CovParams &P,
                          int64_t limit, std::vector<std::pair<int64_t, int64_t>> &iv) {
    const int64_t L = P.collapsed_len;
    int64_t a, b;
    if (P.collapse == Collapse::Center) {
        a = (fs + fe) / 2 - L / 2;
        b = a + L;
    } else {
        const bool five_at_left = (sign >= 0);
        const bool anchor_left =
            (P.collapse == Collapse::FivePrime) ? five_at_left : !five_at_left;
        if (anchor_left) { a = fs; b = fs + L; }
        else { a = fe - L; b = fe; }
    }
    a = std::max<int64_t>({a, fs, 0});
    b = std::min({b, fe, limit});
    if (b > a) iv.emplace_back(a, b);
}

// Does any aligned block overlap the (merged, disjoint, start-sorted) region set?
// O(log n) per block. Splice-aware: caller passes CIGAR-derived blocks.
inline bool touches(const std::vector<std::pair<int64_t, int64_t>> &blocks,
                    const std::vector<std::pair<uint32_t, uint32_t>> &regions) {
    if (regions.empty()) return false;
    for (const auto &b : blocks) {
        // First region with start >= block.end; the candidate (strictly start <
        // block.end) is the one before it. Half-open, so a region touching at the
        // block boundary does not overlap.
        auto it = std::lower_bound(
            regions.begin(), regions.end(), static_cast<uint32_t>(b.second),
            [](const std::pair<uint32_t, uint32_t> &r, uint32_t v) { return r.first < v; });
        if (it != regions.begin()) {
            --it;
            if (static_cast<int64_t>(it->second) > b.first) return true;  // overlap
        }
    }
    return false;
}

// Merge overlapping/adjacent intervals into a disjoint, start-sorted set.
inline void merge_intervals(std::vector<std::pair<uint32_t, uint32_t>> &v) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    std::vector<std::pair<uint32_t, uint32_t>> out;
    out.push_back(v[0]);
    for (size_t i = 1; i < v.size(); ++i) {
        if (v[i].first <= out.back().second) {
            if (v[i].second > out.back().second) out.back().second = v[i].second;
        } else {
            out.push_back(v[i]);
        }
    }
    v.swap(out);
}

int resolve_header_tid(sam_hdr_t *header, const std::string &chromosome) {
    const int exact = sam_hdr_name2tid(header, chromosome.c_str());
    if (exact >= 0) return exact;
    std::string alternate;
    if (chromosome.compare(0, 3, "chr") == 0) {
        alternate = chromosome.substr(3);
        if (alternate == "M") alternate = "MT";
    } else {
        alternate = chromosome == "MT" ? "chrM" : "chr" + chromosome;
    }
    return sam_hdr_name2tid(header, alternate.c_str());
}

// Parse a {chrom: [(start,end[,strand]), ...]} dict into per-tid strand-split,
// merged RegionSets clipped to the chromosome. strand: +1 -> {all,plus}; -1 -> {all,minus}; 0/absent ->
// {all,plus,minus} (unstranded feature matches either orientation).
inline std::vector<RegionSet> parse_region_sets(py::object obj, sam_hdr_t *hdr,
                                                int n_targets) {
    std::vector<RegionSet> sets(n_targets);
    if (obj.is_none()) return sets;
    for (auto item : obj.cast<py::dict>()) {
        const std::string chrom = py::str(item.first).cast<std::string>();
        const int tid = resolve_header_tid(hdr, chrom);
        if (tid < 0) continue;
        for (auto iv : item.second.cast<py::list>()) {
            auto t = iv.cast<py::tuple>();
            // Clipped to the chromosome: a feature past its end covers no base
            // and must neither mask the last partial bin nor touch a read.
            const uint32_t s = t[0].cast<uint32_t>();
            const uint32_t e = static_cast<uint32_t>(std::min<uint64_t>(
                t[1].cast<uint32_t>(), static_cast<uint64_t>(sam_hdr_tid2len(hdr, tid))));
            const int strand = t.size() >= 3 ? t[2].cast<int>() : 0;
            if (e <= s) continue;
            sets[tid].all.emplace_back(s, e);
            if (strand >= 0) sets[tid].plus.emplace_back(s, e);
            if (strand <= 0) sets[tid].minus.emplace_back(s, e);
        }
    }
    for (auto &rs : sets) {
        merge_intervals(rs.all); merge_intervals(rs.plus); merge_intervals(rs.minus);
    }
    return sets;
}

// Choose which region vector to test a fragment against, given the touch-strand
// mode and the fragment's transcript strand (+1/-1).
inline const std::vector<std::pair<uint32_t, uint32_t>> &
pick_regions(const RegionSet &rs, TouchStrand ts, int fstrand) {
    if (ts == TouchStrand::Ignore) return rs.all;
    const bool sense = (ts == TouchStrand::Sense);
    const bool want_plus = sense ? (fstrand > 0) : (fstrand <= 0);
    return want_plus ? rs.plus : rs.minus;
}

// Whether shaped intervals put at least one base on a masked track: some bin
// they touch overlaps no blacklist region and (with a whitelist) some
// whitelist region, the mask compute_window applies to `lane`.
inline bool reaches_track(const std::vector<std::pair<int64_t, int64_t>> &iv, int lane,
                          const CovParams &P, uint32_t chrom_len,
                          const RegionSet &black, const RegionSet &white) {
    const int64_t bs = P.bin_size;
    const auto &blacks = pick_regions(black, P.touch_strand, lane == 0 ? +1 : -1);
    const auto &whites = pick_regions(white, P.touch_strand, lane == 0 ? +1 : -1);
    auto overlapping = [](const std::vector<std::pair<uint32_t, uint32_t>> &set, int64_t a) {
        // First region ending after a (sets are sorted and merged).
        return std::upper_bound(set.begin(), set.end(), a,
                                [](int64_t v, const std::pair<uint32_t, uint32_t> &r) {
                                    return v < static_cast<int64_t>(r.second);
                                });
    };
    for (const auto &[a, b] : iv) {
        if (b <= a) continue;
        // The bins the interval touches, then the gaps between bin-widened
        // blacklist regions; a gap holding whitelist reaches the track.
        int64_t cursor = (a / bs) * bs;
        const int64_t stop = std::min<int64_t>(((b - 1) / bs + 1) * bs, chrom_len);
        auto gap_reaches = [&](int64_t g0, int64_t g1) {
            if (g1 <= g0) return false;
            if (!P.has_whitelist) return true;
            const auto w = overlapping(whites, g0);
            return w != whites.end() && static_cast<int64_t>(w->first) < g1;
        };
        if (P.has_blacklist)
            for (auto r = overlapping(blacks, cursor);
                 r != blacks.end() && static_cast<int64_t>(r->first) < stop; ++r) {
                const int64_t r0 = (static_cast<int64_t>(r->first) / bs) * bs;
                if (gap_reaches(cursor, std::min(r0, stop))) return true;
                cursor = std::max(cursor, ((static_cast<int64_t>(r->second) - 1) / bs + 1) * bs);
            }
        if (gap_reaches(cursor, stop)) return true;
    }
    return false;
}

// A CRAM region query decodes every whole container it touches, and the
// windows next to each other (and each window's mate prefetch) touch the same
// containers, so per-query decoding repeats the work several times. All
// workers share these decoded containers instead: each one is decoded once,
// kept while in use plus a small byte budget of recently used ones, and
// queries walk them with htslib's own CRAM range rules (cram_first_slice,
// cram_next_slice and cram_get_seq in cram_decode.c), so a query visits
// exactly the records sam_itr_queryi returns, in the same order.
class CramContainers {
    struct Block {
        int ref = -2;
        hts_pos_t start = 0, span = 0;  // container header coordinates
        bool empty = false;             // zero-length container
        bool end = false;               // no container at this offset (EOF)
        int64_t next = -1;              // offset of the following container
        std::vector<bam1_core_t> core;
        // Record i's data: [offset[i], offset[i] + length[i]). Each record
        // starts 8-byte aligned, as in a bam1_t, so htslib can read its CIGAR
        // as uint32_t.
        std::vector<std::size_t> offset;
        std::vector<uint32_t> length;
        std::vector<uint8_t> data;
        std::size_t bytes() const {
            return sizeof(Block) + core.capacity() * sizeof(bam1_core_t) +
                   offset.capacity() * sizeof(std::size_t) +
                   length.capacity() * sizeof(uint32_t) + data.capacity();
        }
    };
    struct Entry { std::shared_ptr<const Block> block; uint64_t used = 0; };

    const std::string path_, reference_;
    const std::size_t budget_;
    Alignments index_;  // finds a query's first container, like cram_seek_to_refpos
    std::mutex index_mutex_, mutex_;
    std::condition_variable loaded_;
    std::unordered_map<int64_t, Entry> blocks_;  // a null block is being decoded
    std::vector<Alignments> decoders_;           // idle range-free handles
    std::size_t bytes_ = 0;
    uint64_t clock_ = 0;
    std::atomic<uint64_t> decodes_{0};

    std::shared_ptr<const Block> decode(int64_t offset) {
        Alignments reads;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!decoders_.empty()) { reads = std::move(decoders_.back()); decoders_.pop_back(); }
        }
        if (!reads.file.get()) reads = open_reads(path_, reference_, false);
        auto block = std::make_shared<Block>();
        cram_fd *fd = reads.file.get()->fp.cram;
        const auto fail = [&] { return std::runtime_error("could not read a CRAM container of " + display_path(path_)); };
        if (cram_seek(fd, offset, SEEK_SET) != 0) throw fail();
        cram_container *header = cram_read_container(fd);
        if (!header) {
            if (!cram_eof(fd)) throw fail();
            block->end = true;
        } else {
            const int32_t records = cram_container_get_num_records(header);
            const int32_t length = cram_container_get_length(header);
            cram_container_get_coords(header, &block->ref, &block->start, &block->span);
            cram_free_container(header);
            block->next = htell(cram_fd_get_fp(fd)) + length;
            block->empty = length == 0;
            // The handle has no range, so it reads the container's records in
            // order; reading all of them leaves it ready for any next seek.
            if (!block->empty && records > 0) {
                if (cram_seek(fd, offset, SEEK_SET) != 0) throw fail();
                BamRecordPtr record(bam_init1());
                if (!record.get()) throw std::runtime_error("could not allocate a BAM record");
                block->core.reserve(records);
                block->offset.reserve(records);
                block->length.reserve(records);
                for (int32_t i = 0; i < records; ++i) {
                    if (checked_read(sam_read1(reads.file.get(), reads.hdr.get(), record.get())) < 0)
                        throw fail();
                    const bam1_t *r = record.get();
                    block->core.push_back(r->core);
                    block->data.resize((block->data.size() + 7) & ~std::size_t(7));
                    block->offset.push_back(block->data.size());
                    block->length.push_back(static_cast<uint32_t>(r->l_data));
                    block->data.insert(block->data.end(), r->data, r->data + r->l_data);
                }
                block->data.shrink_to_fit();
            }
        }
        decodes_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lock(mutex_);
        decoders_.push_back(std::move(reads));
        return block;
    }

    // The decoded container at `offset`, decoding it once for all callers.
    std::shared_ptr<const Block> get(int64_t offset) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            auto found = blocks_.find(offset);
            if (found == blocks_.end()) break;
            if (found->second.block) {
                found->second.used = ++clock_;
                return found->second.block;
            }
            loaded_.wait(lock);
        }
        blocks_.emplace(offset, Entry{});
        lock.unlock();
        std::shared_ptr<const Block> block;
        try {
            block = decode(offset);
        } catch (...) {
            lock.lock();
            blocks_.erase(offset);
            loaded_.notify_all();
            throw;
        }
        lock.lock();
        blocks_[offset] = Entry{block, ++clock_};
        bytes_ += block->bytes();
        // Evict the least recently used containers no query holds.
        while (bytes_ > budget_) {
            auto victim = blocks_.end();
            for (auto it = blocks_.begin(); it != blocks_.end(); ++it)
                if (it->second.block && it->second.block.use_count() == 1 &&
                    (victim == blocks_.end() || it->second.used < victim->second.used))
                    victim = it;
            if (victim == blocks_.end()) break;
            bytes_ -= victim->second.block->bytes();
            blocks_.erase(victim);
        }
        loaded_.notify_all();
        return block;
    }

public:
    CramContainers(const std::string &path, const std::string &reference, std::size_t budget)
        : path_(path), reference_(reference), budget_(budget),
          index_(open_reads(path, reference, true)) {}

    uint64_t decodes() const { return decodes_.load(); }

    // Visit the records sam_itr_queryi(tid, beg, end) returns, in file order,
    // until `visit` returns false.
    template <class Visit>
    void query(int tid, int64_t beg, int64_t end, Visit &&visit) {
        const hts_pos_t start = beg + 1;  // CRAM ranges are 1-based, inclusive
        off_t first = 0;
        {
            std::lock_guard<std::mutex> lock(index_mutex_);
            if (cram_index_extents(index_.file.get()->fp.cram, tid, start, end, &first, nullptr) != 0)
                return;  // no index entry: htslib reports no data
        }
        bam1_t view{};
        view.mempolicy = BAM_USER_OWNS_DATA;
        bool at_first = true;
        for (int64_t offset = first;;) {
            const std::shared_ptr<const Block> block = get(offset);
            if (block->end) return;
            offset = block->next;
            if (block->empty) continue;
            if (block->ref != -2) {
                const bool before = block->start + block->span - 1 < start;
                if (at_first) {
                    if (block->ref < tid || (block->ref == tid && before)) continue;
                    if (block->ref != tid) return;
                } else {
                    if (block->ref != tid || block->start > end) return;
                    if (before) continue;
                }
            }
            at_first = false;
            for (std::size_t i = 0; i < block->core.size(); ++i) {
                const bam1_core_t &core = block->core[i];
                if (core.tid < tid && core.tid != -1) continue;
                if (core.tid != tid || core.pos + 1 > end) return;
                view.core = core;
                view.data = const_cast<uint8_t *>(block->data.data() + block->offset[i]);
                view.l_data = view.m_data = block->length[i];
                // htslib's CRAM record end: the last reference base, at least POS.
                const hts_pos_t aend = (!(core.flag & BAM_FUNMAP) && core.n_cigar)
                    ? std::max<hts_pos_t>(core.pos + 1, core.pos + bam_cigar2rlen(core.n_cigar, bam_get_cigar(&view)))
                    : core.pos + 1;
                if (aend < start) continue;
                if (!visit(&view)) return;
            }
        }
    }
};

// Visit the records of sam_itr_queryi(tid, beg, end) on `reads`, or, for a CRAM,
// the same records from the shared decoded containers, until `visit` returns false.
template <class Visit>
void for_each_record(CramContainers *cram, htsFile *file, const hts_idx_t *index, bam1_t *record,
                     int tid, int64_t beg, int64_t end, const char *error, Visit &&visit) {
    if (cram) {
        cram->query(tid, beg, end, visit);
        return;
    }
    IteratorPtr iterator(sam_itr_queryi(index, tid, beg, end));
    if (!iterator.get()) throw std::runtime_error(error);
    while (checked_read(sam_itr_next(file, iterator.get(), record)) >= 0 && visit(record)) {}
}

struct ScanWork {
    std::atomic<uint64_t> visits{0}, starts{0}, queries{0};

    void add(uint64_t visited, uint64_t started, uint64_t queried) {
        visits += visited;
        starts += started;
        queries += queried;
    }

    py::dict report() const {
        return py::dict(py::arg("visits") = visits.load(),
                        py::arg("starts") = starts.load(),
                        py::arg("queries") = queries.load());
    }
};

struct MateBudget {
    std::size_t bytes, entries = SIZE_MAX;
    // A reference's cross-tile runs are charged by the worker that filled them
    // and released by the worker that joins the reference.
    std::atomic<std::size_t> mate_bytes{0}, peak_mate_bytes{0};
    uint64_t spill_rows = 0, spill_writes = 0, cross_tile_rows = 0, peak_mate_scratch_bytes = 0;
    uint64_t peak_tile_scratch_bytes = 0, window_records = 0;
    uint64_t boundary_visits = 0;
    // Drawn proper pairs whose placed fragment end is a read in the file, or
    // only inferred from a mate that never appeared (MC tag or TLEN).
    uint64_t ends_observed = 0, ends_inferred = 0;
    // Proper records reaching the mate table, and those that met their mate there.
    uint64_t proper_rows = 0, mates_joined = 0;
    // Owned starts on each reference's busiest worker, summed over references,
    // and the most starts owned by one input tile: the scan's critical path.
    uint64_t critical_starts = 0, max_tile_starts = 0;
    int64_t max_window_span = 0;
    double scan_seconds = 0, join_seconds = 0, replay_seconds = 0;
    ScanWork placement;

    void replace_charge(std::size_t previous, std::size_t current) {
        const std::size_t now = (mate_bytes += current - previous);
        for (std::size_t peak = peak_mate_bytes.load(); now > peak &&
             !peak_mate_bytes.compare_exchange_weak(peak, now);) {}
    }

};

using Intervals = std::vector<std::pair<int64_t, int64_t>>;

// One alignment as its mate needs it.
struct MateFields {
    bool eligible = false;  // the read filters, all but the fragment length
    bool proper = false;    // proper_metadata
    bool lone = false;      // a lone-mate fragment exists (LoneSpans::valid)
    uint16_t flag = 0, end = 0;  // end: which end of the template (read_end)
    int sign = 1;           // transcript strand; unstranded, the orientation
    int32_t tid = -1;
    int64_t pos = 0, ref_end = 0, mpos = 0;  // ref_end: POS + M/=/X/D/N
    LoneSpans lone_spans;   // empty unless `lone`
    uint64_t length = 0;    // the length --min/maxFragmentLength judge
    bool operator==(const MateFields &o) const {
        return eligible == o.eligible && proper == o.proper && lone == o.lone &&
               flag == o.flag && end == o.end && sign == o.sign && tid == o.tid &&
               pos == o.pos && ref_end == o.ref_end && mpos == o.mpos &&
               lone_spans.span == o.lone_spans.span &&
               lone_spans.aligned == o.lone_spans.aligned && length == o.length;
    }
};

struct MateInfo : MateFields {
    Intervals blocks, introns;
    bool reverse() const { return flag & SAM_READ_REVERSE; }
    Extent extent() const { return {pos, ref_end}; }
    bool operator==(const MateInfo &o) const {
        return static_cast<const MateFields &>(*this) == o && blocks == o.blocks &&
               introns == o.introns;
    }
};

// What one alignment adds: units, each a set of pieces. A piece is drawn on
// the track (`draw`) and/or judged for the filtered count (`judge`); a unit
// that is `counted` counts once in each output stream one of its judged
// pieces reaches.
struct Emission {
    struct Piece { int tid = 0, lane = 0, weight = 1; bool draw = false, judge = false; Intervals iv; };
    struct Unit { std::size_t first, last; bool counted; };
    std::vector<Piece> pieces;
    std::size_t used = 0;
    std::vector<Unit> units;
    int tid = 0;
    void clear() { used = 0; units.clear(); }
    void unit(bool counted) { units.push_back({used, used, counted}); }
    Intervals &piece(int tid, int lane, bool draw, bool judge, int weight = 1) {
        if (used == pieces.size()) pieces.emplace_back();
        Piece &p = pieces[used++];
        p.tid = tid; p.lane = lane; p.weight = weight; p.draw = draw; p.judge = judge;
        p.iv.clear();
        units.back().last = used;
        return p.iv;
    }
};

class MateResolver {
    const CovParams &P_;
    const std::vector<RegionSet> &black_, &white_;
    const std::vector<uint32_t> &lengths_;
    const bool counting_;
    Intervals scratch_[4];
    Intervals observed_, introns_, bases_;
    Emission emission_;
    MateBudget *tally_ = nullptr;

public:
    MateResolver(const CovParams &p, const std::vector<RegionSet> &black,
                 const std::vector<RegionSet> &white,
                 const std::vector<uint32_t> &lengths, bool counting = false)
        : P_(p), black_(black), white_(white), lengths_(lengths), counting_(counting) {}
    bool fragments() const { return P_.fragments; }
    // Tallies, for the drawing resolver, whether each proper pair's placed end
    // is observed. Each fragment end is one mate's 5' end; centre and
    // extension need both. Without its mate, a read sits at the left fragment
    // end when forward, so a collapse anchored on the other side is inferred.
    void tally_mates(MateBudget &budget) { tally_ = &budget; }
    void note_mate(const MateInfo &own, bool found) {
        if (!tally_) return;
        bool inferred = !found && (P_.extend || P_.collapse == Collapse::Center);
        if (!found && (P_.collapse == Collapse::FivePrime || P_.collapse == Collapse::ThreePrime))
            inferred = ((P_.collapse == Collapse::FivePrime) == (own.sign >= 0)) == own.reverse();
        ++(inferred ? tally_->ends_inferred : tally_->ends_observed);
    }
    void note_row(bool joined) {
        if (!tally_) return;
        ++tally_->proper_rows;
        tally_->mates_joined += joined;
    }

    // Which end of the template a record (or its mate) is: its read 1/2 bits,
    // or without them its orientation, so the two ends of a reciprocal pair
    // that carries neither bit (flags 35/19) stay apart.
    static uint16_t read_end(const bam1_t *rec, bool mate) {
        const uint16_t flag = rec->core.flag;
        uint16_t end = flag & (SAM_FIRST_IN_PAIR | SAM_SECOND_IN_PAIR);
        if (!end) {
            const bool reverse = flag & (mate ? SAM_MATE_REVERSE : SAM_READ_REVERSE);
            return reverse ? 0x200 : 0x100;
        }
        if (mate) end = ((end & SAM_FIRST_IN_PAIR) << 1) |
                        ((end & SAM_SECOND_IN_PAIR) >> 1);
        return end;
    }
    // Fills `info` in place, so its vectors keep their capacity.
    void summarize(const bam1_t *rec, const AuxTags &tags, MateInfo &info) const {
        const uint16_t flag = rec->core.flag;
        info.flag = flag;
        info.end = read_end(rec, false);
        info.tid = rec->core.tid;
        info.pos = rec->core.pos;
        info.ref_end = bam_endpos(rec);
        info.mpos = rec->core.mpos;
        info.eligible = passes_filters(rec, P_) &&
                        !(P_.ignore_tid && (*P_.ignore_tid)[rec->core.tid]);
        if (info.eligible) extract_blocks(rec, info.blocks); else info.blocks.clear();
        info.proper = proper_metadata(rec, false);
        const uint8_t *mc = nullptr;
        info.lone = false;
        if (info.proper) {
            int64_t first = info.pos, last = info.pos;
            if (!info.eligible) aligned_span(rec, first, last);
            else if (!info.blocks.empty()) {
                first = info.blocks.front().first;
                last = info.blocks.back().second;
            }
            mc = tags.mc;
            info.lone_spans = lone_bounds(rec, first, last, info.ref_end, mc);
            info.lone = info.lone_spans.valid();
        }
        if (!info.lone) info.lone_spans = LoneSpans{};
        info.sign = P_.strand != Strand::None ? transcript_strand(rec, P_.strand)
                                              : (flag & SAM_READ_REVERSE ? -1 : +1);
        info.length = 0;
        if (info.eligible) {
            // include: a lone mate's MC span, else |TLEN|, else the read's
            // span; deeptools (getTLen): |TLEN|, else M+D+=+X.
            if (mc && info.lone && !P_.deeptools_edges)
                info.length = info.lone_spans.span.second - info.lone_spans.span.first;
            else if (rec->core.isize) info.length = absolute_tlen(rec->core.isize);
            else if (P_.deeptools_edges) info.length = aligned_reference_length(rec);
            else info.length = info.ref_end - info.pos;
        }
        info.introns.clear();
        if (info.eligible && P_.extend && P_.skip_introns) extract_introns(rec, info.introns);
    }
    int lane(int sign) const { return (P_.split || P_.strand_lanes) && sign < 0; }
    bool primary(const MateInfo &a) const { return !(a.flag & (SAM_SECONDARY | SAM_SUPPLEMENTARY)); }
    // Whether `a` comes before its mate `b` (coordinate order, then template end).
    static bool earlier(const MateInfo &a, const MateInfo &b) {
        return std::tie(a.tid, a.pos, a.end) < std::tie(b.tid, b.pos, b.end);
    }
    bool length_ok(uint64_t length) const {
        return (P_.min_frag <= 0 || length >= static_cast<uint64_t>(P_.min_frag)) &&
               (P_.max_frag <= 0 || length <= static_cast<uint64_t>(P_.max_frag));
    }
    // Whether the black/whitelist admits a unit whose sequenced bases are
    // `observed`: masking, some base in an unmasked bin; filtering by
    // overlap, touching the whitelist and not the blacklist.
    bool admitted(const Intervals &observed, int tid, int sign) const {
        if (!P_.has_blacklist && !P_.has_whitelist) return true;
        if (!P_.overlap_filter)
            return reaches_track(observed, sign < 0, P_, lengths_[tid], black_[tid], white_[tid]);
        if (P_.has_whitelist && !touches(observed, pick_regions(white_[tid], P_.touch_strand, sign)))
            return false;
        return !(P_.has_blacklist && touches(observed, pick_regions(black_[tid], P_.touch_strand, sign)));
    }
    static void clip(const Intervals &blocks, int64_t fs, int64_t fe, Intervals &out) {
        out.clear();
        for (const auto &[a, b] : blocks)
            if (a < fe && fs < b) out.emplace_back(std::max(a, fs), std::min(b, fe));
    }
    // A unit's covered bases from its (clipped) aligned bases, its fragment
    // `span` (a proper pair or lone mate, else null) with its `aligned` ends
    // (null: none), the extent of its read (POS .. reference end), strand and
    // introns.
    void shape(const Intervals &bases, const Extent *span, const Extent *aligned,
               const Extent &read, int sign, bool reverse, bool paired,
               const Intervals &introns, Intervals &out) const {
        out.clear();
        if (bases.empty()) return;
        int64_t start = bases.front().first, end = bases.back().second;
        if (P_.collapse != Collapse::None) {
            const bool fragment = P_.fragments && span;
            if (!P_.deeptools_edges) {
                // The read's extent, clipped to its fragment; or the fragment.
                std::tie(start, end) = read;
                if (fragment) std::tie(start, end) = *span;
                else if (span) {
                    start = std::max(start, span->first);
                    end = std::min(end, span->second);
                }
            } else if (fragment && aligned) {
                std::tie(start, end) = *aligned;
            }
            collapse_span(start, end, sign, P_, std::numeric_limits<int64_t>::max(), out);
            return;
        }
        if (!P_.extend || (!span && paired)) { out = bases; return; }
        if (span) std::tie(start, end) = *span;
        else if (reverse) {
            end = read.second;
            start = std::min<int64_t>(read.first, end - P_.extend_len);
        } else {
            start = read.first;
            end = std::max<int64_t>(read.second, start + P_.extend_len);
        }
        out.assign(1, {std::max<int64_t>(start, 0), end});
        if (P_.skip_introns) subtract_gaps(out, introns);
    }
    // Leaves in `iv`, a shape of `info`, only its bases in unmasked bins.
    void keep_unmasked(Intervals &iv, const MateInfo &info) const {
        Intervals out, piece(1);
        for (auto [a, b] : iv)
            for (int64_t end; a < b; a = end) {
                end = std::min<int64_t>(b, (a / P_.bin_size + 1) * P_.bin_size);
                piece[0] = {a, end};
                if (reaches_track(piece, lane(info.sign), P_, lengths_[info.tid], black_[info.tid],
                                  white_[info.tid])) out.push_back(piece[0]);
            }
        iv.swap(out);
    }
    // Leaves out of `iv` what `other` covers: bases, or whole bins counting
    // reads per bin, so a template's two pieces never count a bin twice.
    void subtract(Intervals &iv, const Intervals &other) {
        if (P_.agg != Agg::Count) { subtract_gaps(iv, other); return; }
        Intervals &bins = scratch_[3];
        bins.clear();
        const int64_t bs = P_.bin_size;
        for (const auto &[a, b] : other) {
            const int64_t a0 = (a / bs) * bs, b0 = ((b - 1) / bs + 1) * bs;
            if (!bins.empty() && a0 <= bins.back().second) bins.back().second = std::max(bins.back().second, b0);
            else bins.emplace_back(a0, b0);
        }
        subtract_gaps(iv, bins);
    }
    // Counting plain reads with no fragment-length or black/whitelist
    // filter, a proper mate is its clipped bases (or, alone, its lone-span
    // clipped bases): nothing else of the mate reaches the output.
    bool plain_reads() const {
        return !P_.fragments && !P_.extend && P_.min_frag <= 0 && P_.max_frag <= 0 &&
               !P_.has_blacklist && !P_.has_whitelist;
    }
    // Whether no clip can cut a proper mate's bases, so it is the same with
    // its mate, alone or as a lone mate: the forward mate ends at or before
    // the reverse mate's start (MPOS), the reverse one starts at or after the
    // forward mate's (its MPOS, the mate's first aligned base), and both lie
    // within the lone span.
    static bool unclipped(const MateInfo &own) {
        if (own.blocks.empty()) return true;
        const int64_t first = own.blocks.front().first, last = own.blocks.back().second;
        if (own.reverse() ? first < own.mpos : last > own.mpos) return false;
        return !own.lone || (own.lone_spans.span.first <= first && last <= own.lone_spans.span.second);
    }
    // Whether this alignment's contribution depends on its primary mate.
    // Drawing, an improper pair's mate matters only to the earlier mate,
    // whose bases the later one may overlap (counting fragments: the union;
    // counting reads per bin, a bin both touch, so the template counts once).
    bool needs_mate(const bam1_t *rec, const MateInfo &own) const {
        if (!primary(own) || !own.eligible) return false;
        const uint16_t flag = rec->core.flag;
        if (!(flag & SAM_READ_PAIRED) || (flag & SAM_MATE_UNMAPPED) ||
            rec->core.mtid < 0 || rec->core.mpos < 0) return false;
        if (own.proper) return !(plain_reads() && unclipped(own));
        if (!P_.fragments) return false;
        if (counting_) return true;
        if (own.blocks.empty()) return false;
        int64_t reach = own.blocks.back().second;
        if (P_.agg == Agg::Count) reach = ((reach - 1) / P_.bin_size + 1) * P_.bin_size;
        return rec->core.mtid == rec->core.tid && rec->core.mpos < reach &&
               std::make_pair(rec->core.pos, own.end) <
                   std::make_pair(int64_t(rec->core.mpos), read_end(rec, true));
    }
public:
    // The units of `own`, given its primary mate (null: none found).
    const Emission &emit(const MateInfo &own, const MateInfo *mate) {
        Emission &e = emission_;
        e.clear();
        e.tid = own.tid;
        if (!own.eligible) return e;
        const MateInfo *m = primary(own) && mate && mate->eligible ? mate : nullptr;
        Intervals &own_view = scratch_[0], &mate_view = scratch_[1], &shaped = scratch_[2];
        if (P_.deeptools_edges) {
            // Each mate is judged by its own length (deepTools getTLen).
            if (m && !length_ok(m->length)) m = nullptr;
            if (!length_ok(own.length)) return e;
        }
        Extent span, aligned;
        bool pair = false;
        if (m && own.proper && m->proper && !own.blocks.empty() && !m->blocks.empty()) {
            const MateInfo &f = own.reverse() ? *m : own, &r = own.reverse() ? own : *m;
            span = {f.pos, r.ref_end};
            aligned = {f.blocks.front().first, r.blocks.back().second};
            pair = span.first < span.second;
        }
        if (pair) {
            if (!P_.deeptools_edges &&
                !length_ok(static_cast<uint64_t>(span.second - span.first))) return e;
            const Extent *ends = aligned.first < aligned.second ? &aligned : nullptr;
            const MateInfo &f = own.reverse() ? *m : own, &r = own.reverse() ? own : *m;
            const MateInfo &left = (f.pos <= r.pos) ? f : r;
            const bool whole = P_.extend || (P_.fragments && P_.collapse != Collapse::None);
            if (whole && !earlier(own, *m)) return e;
            const bool lists = P_.has_blacklist || P_.has_whitelist;
            if (!P_.fragments && !P_.extend && P_.collapse == Collapse::None && !lists) {
                e.unit(true);
                clip(own.blocks, span.first, span.second,
                     e.piece(own.tid, lane(own.sign), true, true));
                return e;
            }
            if (whole && P_.fragments && !P_.skip_introns && !lists) {
                // The forward mate starts inside the valid span, so the
                // clipped union is nonempty and the span determines the shape.
                e.unit(true);
                shape(f.blocks, &span, ends, f.extent(), left.sign, false, true, own.introns,
                      e.piece(own.tid, lane(left.sign), true, true));
                return e;
            }
            // Each mate is clipped at its partner's 5' end (Picard's rule):
            // bases outside the span are adapter read-through, whatever the
            // start order (dovetails and protruding mates).
            clip(own.blocks, span.first, span.second, own_view);
            clip(m->blocks, span.first, span.second, mate_view);
            if (lists) {
                // Judge the template once on the leftmost mate's strand.
                if (P_.overlap_filter) {
                    observed_ = own_view;
                    join_blocks(observed_, mate_view);
                } else {
                    observed_.assign(1, span);
                }
                if (!admitted(observed_, own.tid, left.sign)) return e;
            }
            if (whole) {
                introns_ = own.introns;
                if (!m->introns.empty()) join_blocks(introns_, m->introns);
                if (P_.fragments) {
                    bases_ = own_view;
                    join_blocks(bases_, mate_view);
                    e.unit(true);
                    shape(bases_, &span, ends, f.extent(), left.sign, false, true, introns_,
                          e.piece(own.tid, lane(left.sign), true, true));
                } else {
                    for (const MateInfo *x : {&own, m}) {
                        const Intervals &bases = x == &own ? own_view : mate_view;
                        e.unit(true);
                        shape(bases, &span, ends, x->extent(), x->sign, x->reverse(), true, introns_,
                              e.piece(own.tid, lane(x->sign), true, true));
                    }
                }
                return e;
            }
            if (!P_.fragments) {
                e.unit(true);
                shape(own_view, &span, ends, own.extent(), own.sign, own.reverse(), true, own.introns,
                      e.piece(own.tid, lane(own.sign), true, true));
                return e;
            }
            // Counting fragments, plain: the union of the mates' bases. Each
            // mate draws its own; the earlier leaves out what the later one
            // covers. The reverse mate counts the template.
            const int l = lane(left.sign);
            e.unit(own.reverse());
            Intervals &drawn = e.piece(own.tid, l, true, false);
            drawn = own_view;
            if (earlier(own, *m)) subtract(drawn, mate_view);
            if (own.reverse()) {
                Intervals &all = e.piece(own.tid, l, false, true);
                all = own_view;
                join_blocks(all, mate_view);
            }
            return e;
        }
        if (m && !length_ok(m->length)) m = nullptr;  // the mate is filtered out
        if (!length_ok(own.length)) return e;  // (deeptools: judged above)
        if (m) {
            // An improper pair: each mate is judged and shaped on its own;
            // counting fragments, the template counts once (at its earlier
            // mate) and covers, on each track, the union of the mates' shapes
            // that their strands' masks leave there.
            const bool own_in = admitted(own.blocks, own.tid, own.sign);
            if (!P_.fragments) {
                if (!own_in) return e;
                e.unit(true);
                shape(own.blocks, nullptr, nullptr, own.extent(), own.sign, own.reverse(), true, own.introns,
                      e.piece(own.tid, lane(own.sign), true, true));
                return e;
            }
            const bool first = earlier(own, *m);
            const bool mate_in = first && admitted(m->blocks, m->tid, m->sign);
            if (first && mate_in)
                shape(m->blocks, nullptr, nullptr, m->extent(), m->sign, m->reverse(), true,
                      m->introns, mate_view);
            e.unit(first);
            if (own_in) {
                Intervals &drawn = e.piece(own.tid, lane(own.sign), true, true);
                shape(own.blocks, nullptr, nullptr, own.extent(), own.sign, own.reverse(), true,
                      own.introns, drawn);
                const bool same_lane = lane(own.sign) == lane(m->sign);
                if (mate_in && m->tid == own.tid && !counting_ && (same_lane || !P_.split)) {
                    if (!same_lane) keep_unmasked(mate_view, *m);
                    subtract(drawn, mate_view);
                }
            }
            if (mate_in) e.piece(m->tid, lane(m->sign), false, true) = mate_view;
            return e;
        }
        // No mate: a single-end read, a lone mate (its partner missing or
        // filtered out) or, never paired, a secondary/supplementary alignment.
        const bool lone = own.lone && !own.blocks.empty();
        span = own.lone_spans.span;
        aligned = own.lone_spans.aligned;
        if (lone && primary(own)) clip(own.blocks, span.first, span.second, own_view);
        else own_view = own.blocks;
        if (!admitted(own_view, own.tid, own.sign)) return e;
        // A secondary/supplementary mate fills the fragment its mate fields
        // show with -e, but, never paired, collapses to its own read's ends.
        const bool fills = lone && (primary(own) || P_.collapse == Collapse::None);
        e.unit(true);
        shape(own_view, fills ? &span : nullptr,
              fills && aligned.first < aligned.second ? &aligned : nullptr, own.extent(),
              own.sign, own.reverse(),
              own.flag & SAM_READ_PAIRED, own.introns, e.piece(own.tid, lane(own.sign), true, true));
        return e;
    }
};

// A scratch file in the system temporary directory that the system removes
// when it is closed, so on success, error and cancellation alike.
// std::tmpfile can target the drive root under MinGW's C runtime.
std::FILE *open_scratch_file() {
    static std::atomic<uint64_t> serial{0};
    for (int attempt = 0; attempt < 64; ++attempt) {
        const std::string leaf = "deeptoolsr-" + std::to_string(dtp::current_process_id()) + "-" +
                                 std::to_string(serial++) + ".tmp";
#ifdef _WIN32
        wchar_t folder[MAX_PATH + 1];
        const DWORD size = GetTempPathW(MAX_PATH + 1, folder);
        if (!size || size > MAX_PATH) return nullptr;
        std::wstring path(folder, size);
        path.append(leaf.begin(), leaf.end());
        const int fd = _wopen(path.c_str(), _O_CREAT | _O_EXCL | _O_RDWR | _O_BINARY | _O_TEMPORARY,
                              _S_IREAD | _S_IWRITE);
        if (fd < 0 && errno == EEXIST) continue;
        if (fd < 0) return nullptr;
        std::FILE *file = _fdopen(fd, "w+b");
        if (!file) _close(fd);
#else
        const char *folder = std::getenv("TMPDIR");
        std::string path = folder && *folder ? folder : "/tmp";
        if (path.back() != '/') path += '/';
        path += leaf;
        const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0 && errno == EEXIST) continue;
        if (fd < 0) return nullptr;
        ::unlink(path.c_str());
        std::FILE *file = ::fdopen(fd, "w+b");
        if (!file) ::close(fd);
#endif
        return file;
    }
    return nullptr;
}

// Appended bytes, in memory while small and then in a scratch file: a BAM can
// have many thousand short references, each with its own spool. A worker holds
// a few spools at a time, so `kept` is a small part of its memory.
class CoverageSpool {
    static constexpr std::size_t kept = 1u << 16;
    std::vector<uint8_t> memory_;
    FilePtr file_;
    uint64_t size_ = 0, position_ = 0;
    bool writing_ = true;
    void write(const void *data, std::size_t bytes) {
        if (std::fwrite(data, 1, bytes, file_.get()) != bytes)
            throw std::runtime_error("could not write coverage scratch");
    }
public:
    uint64_t size() const { return size_; }
    void append(const void *data, std::size_t bytes) {
        if (!file_) {
            const auto *first = static_cast<const uint8_t *>(data);
            memory_.insert(memory_.end(), first, first + bytes);
            size_ += bytes;
            if (size_ <= kept) return;
            file_.reset(open_scratch_file());
            if (!file_) throw std::runtime_error("could not open coverage scratch");
            write(memory_.data(), memory_.size());
            std::vector<uint8_t>().swap(memory_);
        } else {
            if (!writing_) seek(size_);
            write(data, bytes);
            size_ += bytes;
        }
        writing_ = true;
        position_ = size_;
    }
    void seek(uint64_t offset) {
        if (!file_) { position_ = offset; return; }
        if (!writing_ && position_ == offset) return;
#ifdef _WIN32
        const int status = _fseeki64(file_.get(), offset, SEEK_SET);
#else
        const int status = fseeko(file_.get(), offset, SEEK_SET);
#endif
        if (status != 0) throw std::runtime_error("could not seek coverage scratch");
        position_ = offset;
        writing_ = false;
    }
    void read(void *data, std::size_t bytes) {
        if (!file_ && bytes <= size_ - position_)
            std::copy_n(memory_.data() + position_, bytes, static_cast<uint8_t *>(data));
        else if (!file_ || std::fread(data, 1, bytes, file_.get()) != bytes)
            throw std::runtime_error("could not read coverage scratch");
        position_ += bytes;
    }
};

// A live key closes after both complete start-coordinate cohorts have passed.
// Only an overflowing stream is sorted on disk; no alignment lookup is needed.
struct MateRow {
    MateInfo info;
    uint64_t copies = 1;
    uint8_t side = 0, partner = 0;
    bool waits = false;

    bool same(const MateRow &other) const {
        return side == other.side && partner == other.partner && waits == other.waits &&
               info == other.info;
    }
    std::size_t block_bytes() const {
        return (info.blocks.size() + info.introns.size()) * sizeof(Intervals::value_type);
    }
};

struct MateGroup {
    struct Side {
        const MateInfo *first = nullptr;
        bool ambiguous = false;
        void add(const MateInfo &info) {
            if (!first) first = &info;
            else if (!ambiguous && !(*first == info)) ambiguous = true;
        }
        const MateInfo *value() const { return ambiguous ? nullptr : first; }
    };
    Side sides[2];

    template<class Keep>
    void emit(const MateRow &row, MateResolver &resolver, Keep &keep) const {
        if (!row.waits) return;
        if (row.info.proper) resolver.note_mate(row.info, sides[row.partner].first != nullptr);
        const bool ambiguous = row.side != row.partner && sides[row.side].ambiguous;
        if (ambiguous && resolver.fragments()) return;
        const Emission &e = resolver.emit(row.info, ambiguous ? nullptr : sides[row.partner].value());
        if (e.units.empty()) return;
        for (uint64_t i = 0; i < row.copies; ++i) keep(e);
    }
};

// Each run is sorted by the full key. Binary compaction retains at most one
// run per size class, and closes every input as soon as its merge completes.
class MateRuns {
    struct Header {
        MateFields fields;
        uint64_t copies;
        uint32_t key_size, blocks, introns;
        uint8_t side, partner;
        bool waits;
    };
    struct Entry {
        std::string key;
        MateRow row;
    };
    struct Cursor {
        CoverageSpool &file;
        uint64_t at = 0, next = 0;
        Entry current;
        bool advance() {
            at = next;
            if (at == file.size()) return false;
            file.seek(at);
            Header h;
            file.read(&h, sizeof(h));
            auto &row = current.row;
            static_cast<MateFields &>(row.info) = h.fields;
            row.copies = h.copies;
            row.side = h.side;
            row.partner = h.partner;
            row.waits = h.waits;
            current.key.resize(h.key_size);
            file.read(current.key.data(), h.key_size);
            row.info.blocks.resize(h.blocks);
            row.info.introns.resize(h.introns);
            auto read = [&](Intervals &v) {
                if (!v.empty()) file.read(v.data(), v.size() * sizeof(v[0]));
            };
            read(row.info.blocks);
            read(row.info.introns);
            next += sizeof(h) + h.key_size + row.block_bytes();
            return true;
        }
    };
    using Run = std::unique_ptr<CoverageSpool>;
    MateBudget &budget_;
    std::vector<Run> levels_;
    std::vector<Entry> batch_;
    std::size_t batch_bytes_ = 0;
    std::size_t max_bytes_, max_entries_;
    uint64_t live_bytes_ = 0, high_bytes_ = 0, rows_ = 0, writes_ = 0;

    void put(CoverageSpool &file, const std::string &key, const MateRow &row) {
        const Header h{row.info, row.copies, static_cast<uint32_t>(key.size()),
                       static_cast<uint32_t>(row.info.blocks.size()),
                       static_cast<uint32_t>(row.info.introns.size()),
                       row.side, row.partner, row.waits};
        file.append(&h, sizeof(h));
        file.append(key.data(), key.size());
        for (const Intervals *iv : {&row.info.blocks, &row.info.introns})
            if (!iv->empty()) file.append(iv->data(), iv->size() * sizeof((*iv)[0]));
        poll_coverage_work(++writes_);
    }
    Run merge(Run lhs, Run rhs) {
        auto result = std::make_unique<CoverageSpool>();
        Cursor a{*lhs}, b{*rhs};
        bool have_a = a.advance(), have_b = b.advance();
        while (have_a || have_b) {
            const bool left = !have_b || (have_a && a.current.key <= b.current.key);
            Cursor &take = left ? a : b;
            put(*result, take.current.key, take.current.row);
            (left ? have_a : have_b) = take.advance();
        }
        high_bytes_ = std::max(high_bytes_, live_bytes_ + result->size());
        return result;
    }
    void push(Run run) {
        live_bytes_ += run->size();
        high_bytes_ = std::max(high_bytes_, live_bytes_);
        for (auto &level : levels_) {
            if (!level) { level = std::move(run); return; }
            run = merge(std::move(level), std::move(run));
        }
        levels_.push_back(std::move(run));
    }
    void flush() {
        if (batch_.empty()) return;
        sort_batch();
        auto run = std::make_unique<CoverageSpool>();
        for (const auto &entry : batch_) put(*run, entry.key, entry.row);
        release_batch();
        push(std::move(run));
    }

    void release_batch() {
        std::vector<Entry>().swap(batch_);
        budget_.replace_charge(batch_bytes_, 0);
        batch_bytes_ = 0;
    }

    void sort_batch() {
        std::sort(batch_.begin(), batch_.end(), [](const Entry &a, const Entry &b) {
            return a.key < b.key;
        });
    }

public:
    MateRuns(MateBudget &budget, std::size_t bytes)
        : budget_(budget), max_bytes_(bytes), max_entries_(budget.entries) {}
    ~MateRuns() { budget_.replace_charge(batch_bytes_, 0); }
    uint64_t peak() const { return high_bytes_; }
    uint64_t rows() const { return rows_; }
    uint64_t writes() const { return writes_; }

    void absorb(MateRuns &other) {
        other.flush();
        rows_ += other.rows_;
        writes_ += other.writes_;
        for (auto &level : other.levels_)
            if (level) push(std::move(level));
        other.levels_.clear();
        other.live_bytes_ = 0;
    }

    void add(const std::string &key, const MateRow &row) {
        ++rows_;
        const std::size_t bytes = 2 * sizeof(Entry) + row.block_bytes() + key.size() + 64;
        if (bytes > max_bytes_ - batch_bytes_ || batch_.size() == max_entries_) flush();
        if (bytes > max_bytes_) {
            auto run = std::make_unique<CoverageSpool>();
            put(*run, key, row);
            push(std::move(run));
        } else {
            batch_.push_back({key, row});
            budget_.replace_charge(batch_bytes_, batch_bytes_ + bytes);
            batch_bytes_ += bytes;
        }
    }

    // Small joins across tile edges can use the workers' sorted buffers in
    // place. Only budget pressure requires turning those buffers into files.
    template<class Keep>
    static void finish_all(const std::vector<MateRuns *> &sources, MateBudget &budget,
                           MateResolver &resolver, Keep &keep, uint64_t &scratch) {
        if (std::any_of(sources.begin(), sources.end(), [](const MateRuns *s) {
                return !s->levels_.empty();
            })) {
            MateRuns joined(budget, 0);
            uint64_t source_peak = 0;
            for (auto *source : sources) {
                joined.absorb(*source);
                source_peak += source->peak();
            }
            joined.finish(resolver, keep);
            budget.spill_rows += joined.rows();
            budget.spill_writes += joined.writes();
            scratch += source_peak + joined.peak();
            return;
        }
        std::vector<std::size_t> first(sources.size()), last(sources.size());
        for (auto *source : sources) source->sort_batch();
        uint64_t visited = 0;
        for (;;) {
            const std::string *key = nullptr;
            for (std::size_t i = 0; i < sources.size(); ++i) {
                const auto &batch = sources[i]->batch_;
                if (first[i] < batch.size() && (!key || batch[first[i]].key < *key))
                    key = &batch[first[i]].key;
            }
            if (!key) break;
            MateGroup group;
            for (std::size_t i = 0; i < sources.size(); ++i) {
                const auto &batch = sources[i]->batch_;
                while (last[i] < batch.size() && batch[last[i]].key == *key) {
                    const auto &row = batch[last[i]++].row;
                    group.sides[row.side].add(row.info);
                    poll_coverage_work(++visited);
                }
            }
            for (std::size_t i = 0; i < sources.size(); ++i) {
                const auto &batch = sources[i]->batch_;
                while (first[i] < last[i]) {
                    group.emit(batch[first[i]++].row, resolver, keep);
                    poll_coverage_work(++visited);
                }
            }
        }
        for (auto *source : sources) source->release_batch();
    }

    template<class Keep>
    void finish(MateResolver &resolver, Keep &keep) {
        flush();
        Run run;
        for (auto &level : levels_) {
            if (!level) continue;
            run = run ? merge(std::move(level), std::move(run)) : std::move(level);
        }
        if (!run) return;
        Cursor cursor{*run};
        bool have = cursor.advance();
        uint64_t visited = 0;
        MateInfo candidates[2];
        while (have) {
            const uint64_t first = cursor.at;
            const std::string key = cursor.current.key;
            MateGroup group;
            do {
                const auto &row = cursor.current.row;
                auto &side = group.sides[row.side];
                if (side.first) side.add(row.info);
                else {
                    candidates[row.side] = row.info;
                    side.add(candidates[row.side]);
                }
                poll_coverage_work(++visited);
                have = cursor.advance();
            } while (have && cursor.current.key == key);
            const uint64_t last = cursor.at;
            cursor.next = first;
            while (cursor.next < last) {
                cursor.advance();
                group.emit(cursor.current.row, resolver, keep);
                poll_coverage_work(++visited);
            }
            have = cursor.advance();
        }
        live_bytes_ = 0;
        levels_.clear();
    }
};

// One worker's pending mate rows, kept across tiles and references so that
// its containers stop growing: groups (one per exact key) in a flat
// open-addressing table, rows in a pool, names and blocks in arenas.
struct MateStore {
    static constexpr uint32_t none = UINT32_MAX;
    struct End {
        int32_t tid;
        uint16_t end;
        int64_t pos;
        bool operator==(const End &o) const { return tid == o.tid && end == o.end && pos == o.pos; }
        bool operator<(const End &o) const {
            return std::tie(tid, pos, end) < std::tie(o.tid, o.pos, o.end);
        }
    };
    struct Group {
        uint64_t hash = 0, name = 0;
        int64_t exit = 0;
        End ends[2];
        uint32_t name_size = 0, head = none, tail = none, first[2] = {none, none};
    };
    struct Row {
        MateFields fields;
        uint64_t copies = 1, spans = 0;
        uint32_t blocks = 0, introns = 0, next = none;
        uint8_t side = 0, partner = 0;
        bool waits = false;
    };
    std::vector<Group> groups;
    std::vector<Row> rows;
    std::vector<uint32_t> free_groups, free_rows, slots;
    std::vector<std::pair<int64_t, uint32_t>> exits;  // min-heap on the exit coordinate
    std::vector<char> names, spare_names;
    Intervals spans, spare_spans;
    std::size_t live = 0, live_names = 0, live_spans = 0;

    static uint64_t hash(const std::string &name, const End (&ends)[2]) {
        uint64_t h = 1469598103934665603ULL;
        for (const unsigned char c : name) {
            h ^= c;
            h *= 1099511628211ULL;
        }
        for (const End &e : ends) {
            h = splitmix64(h ^ splitmix64(uint32_t(e.tid) | uint64_t(e.end) << 32));
            h = splitmix64(h ^ splitmix64(uint64_t(e.pos)));
        }
        return h;
    }
    bool matches(const Group &g, uint64_t h, const std::string &name, const End (&ends)[2]) const {
        return g.hash == h && g.ends[0] == ends[0] && g.ends[1] == ends[1] &&
               g.name_size == name.size() &&
               std::equal(name.begin(), name.end(), names.begin() + g.name);
    }
    uint32_t find(uint64_t h, const std::string &name, const End (&ends)[2]) const {
        if (slots.empty()) return none;
        const std::size_t mask = slots.size() - 1;
        for (std::size_t i = h & mask; slots[i] != none; i = (i + 1) & mask)
            if (matches(groups[slots[i]], h, name, ends)) return slots[i];
        return none;
    }
    void place(uint32_t g) {
        const std::size_t mask = slots.size() - 1;
        std::size_t i = groups[g].hash & mask;
        while (slots[i] != none) i = (i + 1) & mask;
        slots[i] = g;
    }
    uint32_t insert(uint64_t h, const std::string &name, const End (&ends)[2], int64_t exit) {
        if ((live + 1) * 2 > slots.size()) {
            slots.assign(std::max<std::size_t>(64, slots.size() * 2), none);
            for (uint32_t g = 0; g < groups.size(); ++g)
                if (groups[g].head != none) place(g);
        }
        uint32_t g;
        if (free_groups.empty()) {
            g = static_cast<uint32_t>(groups.size());
            groups.emplace_back();
        } else {
            g = free_groups.back();
            free_groups.pop_back();
        }
        Group &group = groups[g];
        group = Group{};
        group.hash = h;
        group.ends[0] = ends[0];
        group.ends[1] = ends[1];
        group.exit = exit;
        group.name = names.size();
        group.name_size = static_cast<uint32_t>(name.size());
        names.insert(names.end(), name.begin(), name.end());
        live_names += name.size();
        place(g);
        ++live;
        exits.emplace_back(exit, g);
        std::push_heap(exits.begin(), exits.end(), std::greater<>());
        return g;
    }
    void append(uint32_t g, const MateRow &row) {
        uint32_t r;
        if (free_rows.empty()) {
            r = static_cast<uint32_t>(rows.size());
            rows.emplace_back();
        } else {
            r = free_rows.back();
            free_rows.pop_back();
        }
        Row &out = rows[r];
        out.fields = row.info;
        out.copies = row.copies;
        out.side = row.side;
        out.partner = row.partner;
        out.waits = row.waits;
        out.next = none;
        out.spans = spans.size();
        out.blocks = static_cast<uint32_t>(row.info.blocks.size());
        out.introns = static_cast<uint32_t>(row.info.introns.size());
        spans.insert(spans.end(), row.info.blocks.begin(), row.info.blocks.end());
        spans.insert(spans.end(), row.info.introns.begin(), row.info.introns.end());
        live_spans += out.blocks + out.introns;
        Group &group = groups[g];
        if (group.tail == none) group.head = r;
        else rows[group.tail].next = r;
        group.tail = r;
        if (group.first[row.side] == none) group.first[row.side] = r;
    }
    bool same(uint32_t r, const MateRow &row) const {
        const Row &a = rows[r];
        const auto &info = row.info;
        if (!(a.side == row.side && a.partner == row.partner && a.waits == row.waits &&
              a.fields == info && a.blocks == info.blocks.size() &&
              a.introns == info.introns.size()))
            return false;
        const auto at = spans.begin() + a.spans;
        return std::equal(info.blocks.begin(), info.blocks.end(), at) &&
               std::equal(info.introns.begin(), info.introns.end(), at + a.blocks);
    }
    void load(uint32_t r, MateRow &row) const {
        const Row &a = rows[r];
        static_cast<MateFields &>(row.info) = a.fields;
        const auto at = spans.begin() + a.spans;
        row.info.blocks.assign(at, at + a.blocks);
        row.info.introns.assign(at + a.blocks, at + a.blocks + a.introns);
        row.copies = a.copies;
        row.side = a.side;
        row.partner = a.partner;
        row.waits = a.waits;
    }
    // The key MateRuns sorts by: QNAME, read group and both canonical ends.
    void runs_key(uint32_t g, std::string &key) const {
        const Group &group = groups[g];
        key.assign(names.begin() + group.name, names.begin() + group.name + group.name_size);
        for (const End &e : group.ends) {
            key.append(reinterpret_cast<const char *>(&e.tid), sizeof(e.tid));
            key.append(reinterpret_cast<const char *>(&e.pos), sizeof(e.pos));
            key.append(reinterpret_cast<const char *>(&e.end), sizeof(e.end));
        }
    }
    void remove(uint32_t g) {
        Group &group = groups[g];
        for (uint32_t r = group.head; r != none; r = rows[r].next) {
            live_spans -= rows[r].blocks + rows[r].introns;
            free_rows.push_back(r);
        }
        live_names -= group.name_size;
        const std::size_t mask = slots.size() - 1;
        std::size_t i = group.hash & mask;
        while (slots[i] != g) i = (i + 1) & mask;
        // Backward-shift deletion keeps every probe chain unbroken.
        for (std::size_t j = (i + 1) & mask; slots[j] != none; j = (j + 1) & mask) {
            const std::size_t home = groups[slots[j]].hash & mask;
            if (((j - home) & mask) >= ((j - i) & mask)) {
                slots[i] = slots[j];
                i = j;
            }
        }
        slots[i] = none;
        group.head = group.tail = none;
        free_groups.push_back(g);
        --live;
        compact();
    }
    // Arenas hold at most about twice their live bytes.
    void compact() {
        if (names.size() > 2 * live_names + 65536) {
            spare_names.clear();
            for (auto &group : groups) {
                if (group.head == none) continue;
                const auto at = names.begin() + group.name;
                group.name = spare_names.size();
                spare_names.insert(spare_names.end(), at, at + group.name_size);
            }
            names.swap(spare_names);
        }
        if (spans.size() > 2 * live_spans + 4096) {
            spare_spans.clear();
            for (const auto &group : groups) {
                if (group.head == none) continue;
                for (uint32_t r = group.head; r != none; r = rows[r].next) {
                    Row &row = rows[r];
                    const auto at = spans.begin() + row.spans;
                    row.spans = spare_spans.size();
                    spare_spans.insert(spare_spans.end(), at, at + row.blocks + row.introns);
                }
            }
            spans.swap(spare_spans);
        }
    }
    void clear() {
        for (uint32_t g = 0; g < groups.size(); ++g)
            if (groups[g].head != none) remove(g);
        exits.clear();
    }
};

class TileMateJoin {
    MateResolver &resolver_;
    MateBudget &budget_;
    const std::size_t limit_, entries_;
    MateStore &store_;
    MateRuns &runs_;
    std::string name_, key_;
    MateStore::End ends_[2];
    MateRow row_, firsts_[2], other_;
    int64_t pos_ = -1, overflow_at_ = -1;
    std::size_t charged_ = 0, registered_ = 0;
    uint64_t completed_ = 0;

    void register_charge(std::size_t bytes) {
        budget_.replace_charge(registered_, bytes);
        registered_ = bytes;
    }
    std::size_t retained() const { return store_.slots.size() * sizeof(uint32_t); }
    static std::size_t charge(const MateStore::Row &row) {
        return sizeof(row) + (row.blocks + row.introns) * sizeof(Intervals::value_type);
    }
    static std::size_t group_charge(std::size_t name) {
        return sizeof(MateStore::Group) + name + sizeof(std::pair<int64_t, uint32_t>);
    }
    void key(const bam1_t *rec, const AuxTags &tags) {
        const MateStore::End own{rec->core.tid, MateResolver::read_end(rec, false), rec->core.pos};
        const MateStore::End mate{rec->core.mtid, MateResolver::read_end(rec, true), rec->core.mpos};
        row_.side = mate < own;
        row_.partner = !(own == mate) && !row_.side;
        ends_[0] = row_.side ? mate : own;
        ends_[1] = row_.side ? own : mate;
        name_.assign(bam_get_qname(rec));
        name_.push_back('\0');
        if (const char *group = tags.group()) name_.append(group);
        name_.push_back('\0');
    }
    void runs_key() {
        key_ = name_;
        for (const auto &e : ends_) {
            key_.append(reinterpret_cast<const char *>(&e.tid), sizeof(e.tid));
            key_.append(reinterpret_cast<const char *>(&e.pos), sizeof(e.pos));
            key_.append(reinterpret_cast<const char *>(&e.end), sizeof(e.end));
        }
    }
    void to_runs(MateRuns &runs) {
        runs_key();
        runs.add(key_, row_);
    }

    template<class Keep>
    void close(uint32_t g, Keep &keep) {
        const auto &group = store_.groups[g];
        MateGroup sides;
        for (uint32_t r = group.head; r != MateStore::none; r = store_.rows[r].next) {
            const uint8_t side = store_.rows[r].side;
            if (group.first[side] == r) {
                store_.load(r, firsts_[side]);
                sides.sides[side].add(firsts_[side].info);
            } else if (!sides.sides[side].ambiguous) {
                store_.load(r, other_);
                sides.sides[side].add(other_.info);
            }
        }
        for (uint32_t r = group.head; r != MateStore::none; r = store_.rows[r].next) {
            const auto &row = store_.rows[r];
            if (!row.waits) continue;
            if (group.first[row.side] == r) {
                sides.emit(firsts_[row.side], resolver_, keep);
            } else {
                store_.load(r, other_);
                sides.emit(other_, resolver_, keep);
            }
        }
        for (uint32_t r = group.head; r != MateStore::none; r = store_.rows[r].next)
            charged_ -= charge(store_.rows[r]);
        charged_ -= group_charge(group.name_size);
        store_.remove(g);
        poll_coverage_work(++completed_);
    }

    template<class Keep>
    void advance(int64_t pos, Keep &keep) {
        auto &exits = store_.exits;
        if (exits.empty() || exits.front().first >= pos) return;
        do {
            const uint32_t g = exits.front().second;
            std::pop_heap(exits.begin(), exits.end(), std::greater<>());
            exits.pop_back();
            close(g, keep);
        } while (!exits.empty() && exits.front().first < pos);
        register_charge(charged_ + retained());
    }

    void spill_open() {
        for (uint32_t g = 0; g < store_.groups.size(); ++g) {
            const auto &group = store_.groups[g];
            if (group.head == MateStore::none) continue;
            store_.runs_key(g, key_);
            for (uint32_t r = group.head; r != MateStore::none; r = store_.rows[r].next) {
                store_.load(r, other_);
                runs_.add(key_, other_);
            }
        }
        overflow_at_ = pos_;
        store_.clear();
        charged_ = 0;
        register_charge(0);
    }

public:
    TileMateJoin(MateResolver &resolver, MateBudget &budget, std::size_t bytes, MateStore &store,
                 MateRuns &runs)
        : resolver_(resolver), budget_(budget), limit_(bytes), entries_(budget.entries),
          store_(store), runs_(runs) {
        store_.clear();
    }
    ~TileMateJoin() { register_charge(0); }

    template<class Keep>
    void observe(const bam1_t *rec, const AuxTags &tags, Keep &keep, bool owns, int64_t begin,
                 int64_t end, MateRuns *cross_reference = nullptr) {
        if (pos_ != rec->core.pos) {
            pos_ = rec->core.pos;
            advance(pos_, keep);
        }
        auto &info = row_.info;
        resolver_.summarize(rec, tags, info);
        row_.waits = owns && resolver_.needs_mate(rec, info);
        const bool candidate = (info.flag & SAM_READ_PAIRED) &&
            !(info.flag & (SAM_SECONDARY | SAM_SUPPLEMENTARY)) &&
            rec->core.mtid >= 0 && rec->core.mpos >= 0;
        if (owns && (!candidate || !row_.waits)) {
            const Emission &e = resolver_.emit(info, nullptr);
            if (!e.units.empty()) keep(e);
        }
        if (!candidate) return;
        if (rec->core.mtid != rec->core.tid) {
            if (cross_reference) {
                key(rec, tags);
                to_runs(*cross_reference);
            }
            return;
        }
        key(rec, tags);
        if (rec->core.mpos < begin || rec->core.mpos >= end) {
            ++budget_.cross_tile_rows;
            to_runs(runs_);
            return;
        }
        // Every open key straddled the last overflow coordinate. Future
        // starts after it can join locally, even with distant keys on disk.
        if (std::min<int64_t>(pos_, rec->core.mpos) <= overflow_at_) {
            to_runs(runs_);
            return;
        }
        const uint64_t h = MateStore::hash(name_, ends_);
        uint32_t g = store_.find(h, name_, ends_);
        const uint32_t first = g == MateStore::none ? MateStore::none : store_.groups[g].first[row_.side];
        if (info.proper)
            resolver_.note_row(g != MateStore::none && row_.partner != row_.side &&
                               store_.groups[g].first[row_.partner] != MateStore::none);
        if (first != MateStore::none && store_.same(first, row_)) {
            ++store_.rows[first].copies;
            return;
        }
        const std::size_t bytes = (g == MateStore::none ? group_charge(name_.size()) : 0) +
            sizeof(MateStore::Row) + (info.blocks.size() + info.introns.size()) *
            sizeof(Intervals::value_type);
        if (bytes >= limit_ || charged_ + retained() > limit_ - bytes ||
            (g == MateStore::none && store_.live + 1 > entries_)) {
            spill_open();
            to_runs(runs_);
            return;
        }
        if (g == MateStore::none)
            g = store_.insert(h, name_, ends_, std::max<int64_t>(pos_, rec->core.mpos));
        store_.append(g, row_);
        charged_ += bytes;
        register_charge(charged_ + retained());
    }

    template<class Keep>
    void finish_tile(Keep &keep) {
        advance(std::numeric_limits<int64_t>::max(), keep);
    }
};

// Each scan worker owns one dense destination tile. Contributions to other
// tiles are bounded batches of bin differences, linked by destination on disk.
class TileSink {
public:
    struct Delta { uint64_t index; int64_t value; };
    struct Tile { uint64_t offset = 0; std::size_t bytes = 0, entries = 0; };

private:
    struct Segment { uint64_t next, count; };
    static constexpr std::size_t batch_size = 1 << 15;
    static constexpr uint64_t missing = UINT64_MAX;
    const CovParams &p_;
    uint32_t length_;
    uint64_t stride_, limit_, begin_ = 0, end_ = 0;
    bool changed_ = false;
    std::vector<Delta> updates_;
    std::vector<Delta> sparse_;
    std::vector<int32_t> local_;
    std::vector<uint8_t> dirty_;
    std::vector<uint8_t> packed_;
    std::vector<uint64_t> heads_;
    std::unique_ptr<libdeflate_compressor, decltype(&libdeflate_free_compressor)>
        compressor_{nullptr, libdeflate_free_compressor};
    CoverageSpool spool_;

    void spill() {
        std::sort(updates_.begin(), updates_.end(),
                  [](const Delta &a, const Delta &b) { return a.index < b.index; });
        auto first = updates_.begin();
        while (first != updates_.end()) {
            const uint64_t tile = first->index / stride_;
            const auto last = std::lower_bound(first, updates_.end(), (tile + 1) * stride_,
                [](const Delta &a, uint64_t index) { return a.index < index; });
            auto kept = first;
            for (auto row = first; row != last; ++row) {
                if (kept != first && (kept - 1)->index == row->index) (kept - 1)->value += row->value;
                else *kept++ = *row;
            }
            const Segment segment{heads_[tile], static_cast<uint64_t>(kept - first)};
            heads_[tile] = spool_.size();
            spool_.append(&segment, sizeof(segment));
            spool_.append(&*first, segment.count * sizeof(Delta));
            first = last;
        }
        updates_.clear();
    }
    void add(uint64_t bin, int lane, int64_t value) {
        if (!value) return;
        const uint64_t index = bin * lanes() + lane;
        if (index >= limit_) return;
        if (index >= begin_ && index < end_) {
            const auto at = index - begin_;
            const int64_t combined = local_[at] + value;
            if (combined >= INT32_MIN && combined <= INT32_MAX) {
                local_[at] = static_cast<int32_t>(combined);
                dirty_[at / 64] = true;
                changed_ = true;
                return;
            }
        }
        // An update that cannot fit in the compact local tile uses the same
        // 64-bit destination stream as an update from another input tile.
        updates_.push_back({index, value});
        if (updates_.size() == batch_size) spill();
    }

public:
    TileSink(const CovParams &p, uint32_t length, std::size_t count)
        : p_(p), length_(length), stride_(uint64_t(p.window_bins) * lanes()),
          limit_(((uint64_t(length) + p.bin_size - 1) / p.bin_size) * lanes()),
          heads_(count, missing) {}
    int lanes() const { return p_.strand_lanes ? 2 : p_.nstreams; }
    uint64_t bytes() const { return spool_.size(); }
    void begin(const Window &w) {
        begin_ = uint64_t(w.bin0) * lanes();
        end_ = uint64_t(w.bin1) * lanes();
        local_.assign(end_ - begin_, 0);
        dirty_.assign((local_.size() + 63) / 64, 0);
        changed_ = false;
    }
    void draw(const Emission &e) {
        for (std::size_t i = 0; i < e.used; ++i) {
            const auto &piece = e.pieces[i];
            if (!piece.draw || piece.tid != e.tid) continue;
            int64_t previous = 0;
            for (const auto &[a, b] : piece.iv) {
                const int64_t s = std::max<int64_t>(a, 0), end = std::min<int64_t>(b, length_);
                if (end <= s) continue;
                const int64_t first = s / p_.bin_size, last = (end - 1) / p_.bin_size;
                const int lane = piece.lane, weight = piece.weight;
                if (p_.agg == Agg::Count) {
                    const int64_t bin = std::max(first, previous);
                    if (bin > last) continue;
                    add(bin, lane, weight);
                    add(last + 1, lane, -weight);
                    previous = last + 1;
                } else if (p_.bin_size == 1 || first == last) {
                    const int64_t value = (p_.bin_size == 1 ? 1 : end - s) * weight;
                    add(first, lane, value);
                    add(last + 1, lane, -value);
                } else {
                    const int64_t whole = p_.bin_size;
                    const int64_t left = whole - s % whole, right = end - last * whole;
                    add(first, lane, left * weight);
                    add(first + 1, lane, (whole - left) * weight);
                    add(last, lane, (right - whole) * weight);
                    add(last + 1, lane, -right * weight);
                }
            }
        }
    }
    void seal(Tile &tile) {
        if (!changed_) return;
        sparse_.clear();
        const auto cap = local_.size() / 8;
        for (std::size_t block = 0; block < dirty_.size() && sparse_.size() <= cap; ++block) {
            if (!dirty_[block]) continue;
            const auto end = std::min(local_.size(), (block + 1) * 64);
            for (auto i = block * 64; i < end; ++i)
                if (local_[i]) sparse_.push_back({i, local_[i]});
        }
        const bool sparse = sparse_.size() <= cap;
        if (sparse && sparse_.empty()) return;
        const void *data = sparse ? static_cast<const void *>(sparse_.data()) : local_.data();
        const std::size_t bytes = sparse ? sparse_.size() * sizeof(Delta) : local_.size() * sizeof(local_[0]);
        if (!compressor_) compressor_.reset(libdeflate_alloc_compressor(1));
        if (!compressor_) throw std::runtime_error("could not allocate coverage scratch compressor");
        packed_.resize(libdeflate_deflate_compress_bound(compressor_.get(), bytes));
        tile = {spool_.size(), libdeflate_deflate_compress(compressor_.get(), data, bytes,
                                                          packed_.data(), packed_.size()),
                sparse ? sparse_.size() : 0};
        if (!tile.bytes) throw std::runtime_error("could not compress coverage scratch");
        spool_.append(packed_.data(), tile.bytes);
    }
    void finish() {
        spill();
        compressor_.reset();
        std::vector<int32_t>().swap(local_);
        std::vector<uint8_t>().swap(dirty_);
        std::vector<Delta>().swap(sparse_);
        std::vector<uint8_t>().swap(packed_);
        std::vector<Delta>().swap(updates_);
    }
    template<class Entry>
    void load(const Tile &tile, std::vector<Entry> &data, std::vector<uint8_t> &packed,
              libdeflate_decompressor *decoder) {
        packed.resize(tile.bytes);
        spool_.seek(tile.offset);
        spool_.read(packed.data(), packed.size());
        if (libdeflate_deflate_decompress(decoder, packed.data(), packed.size(), data.data(),
                                        data.size() * sizeof(Entry), nullptr) != LIBDEFLATE_SUCCESS)
            throw std::runtime_error("could not decompress coverage scratch");
    }
    void merge(std::size_t tile, std::vector<int64_t> &bins, std::vector<Delta> &rows) {
        const uint64_t base = tile * stride_;
        for (uint64_t pos = heads_[tile]; pos != missing;) {
            spool_.seek(pos);
            Segment segment;
            spool_.read(&segment, sizeof(segment));
            rows.resize(segment.count);
            spool_.read(rows.data(), rows.size() * sizeof(Delta));
            for (const Delta &row : rows) bins[row.index - base] += row.value;
            pos = segment.next;
        }
    }
    template<class Visit>
    static void replay(const std::vector<Window> &windows, const std::vector<Tile> &tiles,
                       const std::vector<std::size_t> &owners, const std::vector<TileSink *> &sinks,
                       Visit visit) {
        std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)>
            decoder(libdeflate_alloc_decompressor(), libdeflate_free_decompressor);
        if (!decoder) throw std::runtime_error("could not allocate coverage scratch decompressor");
        std::vector<int64_t> bins;
        std::vector<int32_t> compact;
        std::vector<uint8_t> packed;
        std::vector<Delta> rows;
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            poll_coverage_work(0);  // the writer role may run on any scan worker
            const Window &w = windows[i];
            const Tile &tile = tiles[i];
            rows.resize(tile.entries);
            if (tile.entries) sinks[owners[i]]->load(tile, rows, packed, decoder.get());
            const bool remote = std::any_of(sinks.begin(), sinks.end(), [&](const TileSink *sink) {
                return sink->heads_[i] != missing;
            });
            if (!remote && (!tile.bytes || tile.entries)) {
                bins.clear();
                visit(w, bins, rows);
            } else {
                bins.assign(std::size_t(w.bin1 - w.bin0) * sinks.front()->lanes(), 0);
                if (tile.entries) {
                    for (const Delta &row : rows) bins[row.index] = row.value;
                } else if (tile.bytes) {
                    compact.resize(bins.size());
                    sinks[owners[i]]->load(tile, compact, packed, decoder.get());
                    std::copy(compact.begin(), compact.end(), bins.begin());
                }
                if (remote)
                    for (auto *sink : sinks) sink->merge(i, bins, rows);
                rows.clear();
                visit(w, bins, rows);
            }
        }
    }
};

// Reused while replaying the destination tiles.
struct CoverageScratch {
    std::vector<std::vector<float>> values;   // per stream
    std::vector<std::vector<uint32_t>> flips;  // per lane: bins where its mask toggles
    std::vector<std::array<uint32_t, 3>> events;  // bin, white change, black change
    bool signal = false;  // the last window had a non-zero unmasked bin (before scaling)
};

inline float scaled_bin(int64_t total, uint32_t width, double scale, const CovParams &p) {
    if (p.agg == Agg::Mean)
        return checked_float(static_cast<double>(total) / width * scale, "coverage value");
    return checked_float(total * (p.rpkm ? scale / width : scale), "coverage value");
}

// The window's bins (local) where lane `lane`'s mask toggles, starting from the
// mask of bin 0 before any region: on with a whitelist. A bin is masked when it
// lies outside every whitelist region or overlaps a blacklist region.
inline void mask_flips(const RegionSet &whiteset, const RegionSet &blackset, const CovParams &P,
                       int lane, const Window &w, CoverageScratch &scratch) {
    auto &flips = scratch.flips[lane];
    auto &events = scratch.events;
    flips.clear();
    events.clear();
    const int64_t nbins = w.bin1 - w.bin0;
    auto add = [&](const RegionSet &set, bool white) {
        for (const auto &region : pick_regions(set, P.touch_strand, lane == 0 ? +1 : -1)) {
            int64_t b0 = static_cast<int64_t>(region.first) / P.bin_size - w.bin0;
            int64_t b1 = static_cast<int64_t>(region.second - 1) / P.bin_size - w.bin0;
            if (b0 < 0) b0 = 0;
            if (b1 >= nbins) b1 = nbins - 1;
            if (b1 < b0) continue;
            events.push_back({uint32_t(b0), white ? 1u : 0u, white ? 0u : 1u});
            events.push_back({uint32_t(b1 + 1), white ? ~0u : 0u, white ? 0u : ~0u});
        }
    };
    if (P.has_whitelist) add(whiteset, true);
    if (P.has_blacklist) add(blackset, false);
    std::sort(events.begin(), events.end(),
              [](const auto &a, const auto &b) { return a[0] < b[0]; });
    uint32_t whites = 0, blacks = 0;
    bool masked = P.has_whitelist;
    for (std::size_t i = 0; i < events.size();) {
        const uint32_t at = events[i][0];
        for (; i < events.size() && events[i][0] == at; ++i) {
            whites += events[i][1];  // unsigned wrap: ~0u subtracts one
            blacks += events[i][2];
        }
        const bool now = (P.has_whitelist && !whites) || blacks;
        if (now != masked && at < nbins) flips.push_back(at);
        masked = now;
    }
}

// Walk the changes of one window's lanes (and of their masks) and emit runs of
// scaled values. `bins` holds per-bin differences (bin-major, one per lane), or
// is empty and `deltas` lists the nonzero ones in order. A bin masked in every
// lane of a stream is 0. The final partial bin can have a different divisor,
// and the writer still flushes at its original windows.
void finish_runs(const Window &w, const std::vector<int64_t> &bins,
                 const std::vector<TileSink::Delta> &deltas, int64_t *running,
                 const CovParams &p, uint32_t length, const RegionSet &blackset,
                 const RegionSet &whiteset, CoverageScratch &scratch,
                 std::vector<int64_t> &edges) {
    const uint32_t count = w.bin1 - w.bin0;
    const uint32_t tail = length % p.bin_size;
    const bool partial = (p.agg == Agg::Mean || p.rpkm) && tail &&
        uint64_t(w.bin1) * p.bin_size > length;
    const int streams = p.nstreams;
    const int lanes = p.strand_lanes ? 2 : streams;
    const bool masking = !p.overlap_filter && (p.has_whitelist || p.has_blacklist);
    bool masked[2] = {false, false};
    std::size_t next_flip[2] = {0, 0};
    scratch.flips.resize(lanes);
    for (int l = 0; l < lanes; ++l) {
        scratch.flips[l].clear();
        if (!masking) continue;
        masked[l] = p.has_whitelist;
        mask_flips(whiteset, blackset, p, l, w, scratch);
    }
    scratch.values.resize(streams);
    for (auto &track : scratch.values) track.clear();
    scratch.signal = false;
    edges.clear();
    uint32_t start = 0;
    auto emit = [&](uint32_t at, uint32_t width) {
        edges.push_back(uint64_t(w.bin0 + at) * p.bin_size);
        for (int s = 0; s < streams; ++s) {
            const int first = p.strand_lanes ? 0 : s, last = p.strand_lanes ? 1 : s;
            int64_t a = 0;
            bool zero = masking;
            for (int l = first; l <= last; ++l) {
                if (masked[l]) continue;
                a += running[l];
                zero = false;
            }
            scratch.values[s].push_back(
                zero ? 0.0f : scaled_bin(a, width, s == 0 ? p.scale : p.scale_minus, p));
            scratch.signal |= !zero && a != 0;
        }
    };
    auto move_to = [&](uint32_t at) {
        if (start < at) emit(start, p.bin_size);
        start = at;
    };
    // Apply every mask toggle at or before bin `at` (count: all of them), in bin order.
    auto toggle_until = [&](uint32_t at) {
        for (;;) {
            int lane = -1;
            for (int l = 0; l < lanes; ++l) {
                const auto &flips = scratch.flips[l];
                if (next_flip[l] < flips.size() && flips[next_flip[l]] <= at &&
                    (lane < 0 || flips[next_flip[l]] < scratch.flips[lane][next_flip[lane]]))
                    lane = l;
            }
            if (lane < 0) return;
            move_to(scratch.flips[lane][next_flip[lane]++]);
            masked[lane] = !masked[lane];
        }
    };
    auto change = [&](uint32_t at, int lane, int64_t value) {
        if (masking) toggle_until(at);
        move_to(at);
        running[lane] += value;
    };
    if (bins.empty()) {
        for (const auto &delta : deltas)
            change(delta.index / lanes, delta.index % lanes, delta.value);
    } else {
        for (uint32_t i = 0; i < count; ++i)
            for (int l = 0; l < lanes; ++l) {
                const int64_t value = bins[std::size_t(i) * lanes + l];
                if (value) change(i, l, value);
            }
    }
    if (masking) toggle_until(count);
    if (partial && start + 1 < count) {
        emit(start, p.bin_size);
        start = count - 1;
    }
    emit(start, partial ? tail : p.bin_size);
    edges.push_back(std::min<uint64_t>(uint64_t(w.bin1) * p.bin_size, length));
}

// Global normalization needs the integer coverage after a reference is sealed.
// Keep each window's nonzero differences (compressed) and its boundaries.
class TileArchive {
    using Delta = TileSink::Delta;
    struct Header { Window window; uint64_t count, bytes; };
    CoverageSpool spool_;
    std::vector<Delta> rows_;
    std::vector<uint8_t> packed_;
    std::unique_ptr<libdeflate_compressor, decltype(&libdeflate_free_compressor)>
        compressor_{nullptr, libdeflate_free_compressor};
public:
    uint64_t size() const { return spool_.size(); }
    // `bins` holds every bin's difference, or is empty and `deltas` the nonzero ones.
    void save(const Window &w, const std::vector<int64_t> &bins, const std::vector<Delta> &deltas) {
        const std::vector<Delta> *rows = &deltas;
        if (!bins.empty()) {
            rows_.clear();
            for (std::size_t i = 0; i < bins.size(); ++i)
                if (bins[i]) rows_.push_back({i, bins[i]});
            rows = &rows_;
        }
        Header header{w, rows->size(), 0};
        if (header.count) {
            if (!compressor_) compressor_.reset(libdeflate_alloc_compressor(1));
            if (!compressor_) throw std::runtime_error("could not allocate coverage archive compressor");
            const auto bytes = rows->size() * sizeof(Delta);
            packed_.resize(libdeflate_deflate_compress_bound(compressor_.get(), bytes));
            header.bytes = libdeflate_deflate_compress(compressor_.get(), rows->data(), bytes,
                                                       packed_.data(), packed_.size());
            if (!header.bytes) throw std::runtime_error("could not compress coverage archive");
        }
        spool_.append(&header, sizeof(header));
        if (header.bytes) spool_.append(packed_.data(), header.bytes);
    }
    template<class Visit>
    void replay(Visit visit) {
        if (!size()) return;
        compressor_.reset();
        std::unique_ptr<libdeflate_decompressor, decltype(&libdeflate_free_decompressor)>
            decoder(libdeflate_alloc_decompressor(), libdeflate_free_decompressor);
        if (!decoder) throw std::runtime_error("could not allocate coverage archive decompressor");
        spool_.seek(0);
        for (uint64_t at = 0; at < size();) {
            dtp::check_python_signals();
            Header header;
            spool_.read(&header, sizeof(header));
            rows_.resize(header.count);
            if (header.bytes) {
                packed_.resize(header.bytes);
                spool_.read(packed_.data(), header.bytes);
                if (libdeflate_deflate_decompress(decoder.get(), packed_.data(), packed_.size(),
                                                  rows_.data(), rows_.size() * sizeof(Delta),
                                                  nullptr) != LIBDEFLATE_SUCCESS)
                    throw std::runtime_error("could not decompress coverage archive");
            }
            visit(header.window, rows_);
            at += sizeof(header) + header.bytes;
        }
    }
};

using Denominator = std::array<uint64_t, 2>;

struct CoverageWorker {
    MateBudget budget;
    Alignments reads;
    BamRecordPtr record{bam_init1()};
    MateRuns cross_reference;
    MateStore stores[3];  // drawing, counting and the list probe
    Denominator denominator{};
    uint64_t visits = 0, starts = 0, queries = 0, overlaps = 0;
    bool duplicate = false;
    CoverageWorker(const MateBudget &settings, std::size_t cross_bytes)
        : budget{settings.bytes, settings.entries}, cross_reference(budget, cross_bytes) {
        if (!record) throw std::runtime_error("could not allocate a BAM record");
    }
};

struct ReferenceScan {
    TileSink sink;
    MateRuns draw_runs, count_runs, probe_runs;

    ReferenceScan(const CovParams &p, uint32_t length, std::size_t windows,
                  MateBudget &budget, std::size_t run_bytes)
        : sink(p, length, windows), draw_runs(budget, run_bytes),
          count_runs(budget, run_bytes), probe_runs(budget, run_bytes) {}
};

// One reference from its first scanned tile until its output is written.
struct ReferenceWork {
    std::vector<Window> windows;
    std::vector<TileSink::Tile> tiles;
    std::vector<std::size_t> owners;
    std::vector<std::unique_ptr<ReferenceScan>> scans;  // one per worker
    std::unique_ptr<TileSink> joined;
    std::size_t first_job = 0, njobs = 0, table_bytes = 0;
    std::atomic<std::size_t> remaining{0};
};

// All references' input tiles form one job queue in coordinate order, so no
// worker idles at a reference boundary. The worker that finishes a
// reference's last tile joins its cross-tile mates; whichever worker then
// holds the writer role replays finished references strictly in order,
// overlapping output with the scan of later tiles. Scanning runs at most a
// few references (or a few tiles per worker) ahead of the output.
template<class CountRead, class CountEmission, class Visit>
void scan_coverage(Alignments &reads, CramContainers *cram, const CovParams &P,
                   const std::vector<uint32_t> &lengths, const std::vector<RegionSet> &black,
                   const std::vector<RegionSet> &white, const CovParams *counted, int threads,
                   MateBudget &budget, bool &duplicate, bool &unlisted_signal,
                   Denominator &denominator, CountRead count_read, CountEmission count_emission,
                   Visit visit) {
    using Clock = std::chrono::steady_clock;
    auto elapsed = [](Clock::time_point since) {
        return std::chrono::duration<double>(Clock::now() - since).count();
    };
    CovParams unlisted = P;
    unlisted.has_whitelist = unlisted.has_blacklist = unlisted.overlap_filter = false;
    std::atomic<bool> probe_needed{P.has_whitelist || P.has_blacklist};
    const bool cross_count = counted && P.fragments;
    const std::size_t cross_bytes = cross_count ? budget.bytes / 8 : 0;
    const uint64_t window_bp = uint64_t(P.window_bins) * P.bin_size;
    // Group small writer windows into input jobs without changing flush points.
    const std::size_t windows_per_tile = std::max<uint64_t>(1, (1u << 18) / window_bp);
    const std::size_t nrefs = lengths.size();
    // Declared before refs: their scans charge the workers' budgets until destroyed.
    std::vector<std::unique_ptr<CoverageWorker>> workers;
    std::vector<ReferenceWork> refs(nrefs);
    std::vector<std::size_t> job_refs;
    for (std::size_t tid = 0; tid < nrefs; ++tid) {
        const uint64_t nbins = (uint64_t(lengths[tid]) + P.bin_size - 1) / P.bin_size;
        const uint64_t nwindows = (nbins + P.window_bins - 1) / P.window_bins;
        refs[tid].first_job = job_refs.size();
        refs[tid].njobs = std::max<std::size_t>(1, (nwindows + windows_per_tile - 1) / windows_per_tile);
        refs[tid].remaining = refs[tid].njobs;
        job_refs.insert(job_refs.end(), refs[tid].njobs, tid);
    }
    const std::size_t nworkers = dtp::thread_count(threads, job_refs.size());
    while (workers.size() < nworkers) {
        auto worker = std::make_unique<CoverageWorker>(budget, cross_bytes);
        // BAM iterators share the read-only index, but each handle owns its seek position.
        if (!cram && !workers.empty()) worker->reads = open_reads(reads.path, P.reference, false);
        workers.push_back(std::move(worker));
    }
    std::vector<uint64_t> tile_starts(job_refs.size());
    std::mutex mutex;
    std::condition_variable progress;
    std::size_t next_job = 0, written = 0;
    std::vector<char> ready(nrefs, 0);
    bool writing = false;
    auto probe_for = [&](uint32_t length) {
        return [&probe_needed, length](const Emission &e) {
            if (!probe_needed.load(std::memory_order_relaxed)) return;
            for (std::size_t i = 0; i < e.used; ++i) {
                if (!e.pieces[i].draw) continue;
                for (const auto &[a, b] : e.pieces[i].iv)
                    if (std::max<int64_t>(a, 0) < std::min<int64_t>(b, length)) {
                        probe_needed.store(false, std::memory_order_relaxed);
                        return;
                    }
            }
        };
    };
    // Called with the lock held, by the worker claiming a reference's first job.
    auto open_reference = [&](std::size_t tid) {
        auto &ref = refs[tid];
        const uint64_t nbins = (uint64_t(lengths[tid]) + P.bin_size - 1) / P.bin_size;
        for (uint64_t b = 0; b < nbins; b += P.window_bins)
            ref.windows.push_back({static_cast<int>(tid), static_cast<uint32_t>(b),
                                   static_cast<uint32_t>(std::min(b + P.window_bins, nbins))});
        ref.tiles.resize(ref.windows.size());
        ref.owners.resize(ref.windows.size());
        const auto mate_bytes = (budget.bytes - cross_bytes) /
            (1 + bool(counted) + probe_needed.load(std::memory_order_relaxed));
        const auto run_bytes = mate_bytes / 4;
        ref.table_bytes = mate_bytes - run_bytes - mate_bytes / 4;
        for (auto &worker : workers)
            ref.scans.push_back(std::make_unique<ReferenceScan>(P, lengths[tid], ref.windows.size(),
                                                                worker->budget, run_bytes));
    };
    // All drawing evidence is confined to this reference. Cross-reference
    // rows affect only the library denominator, which has its own join.
    auto join_reference = [&](std::size_t tid, CoverageWorker &worker) {
        const auto join_start = Clock::now();
        auto &ref = refs[tid];
        ref.joined = std::make_unique<TileSink>(P, lengths[tid], ref.windows.size());
        auto draw = [&](const Emission &e) { ref.joined->draw(e); };
        auto count = [&](const Emission &e) { count_emission(e, worker.denominator); };
        auto check_unlisted = probe_for(lengths[tid]);
        MateResolver resolver(P, black, white, lengths);
        resolver.tally_mates(worker.budget);
        MateResolver counter(counted ? *counted : P, black, white, lengths, true);
        MateResolver probe(unlisted, black, white, lengths);
        uint64_t mate_scratch = 0;
        auto merge = [&](auto member, MateResolver &resolve, auto &keep) {
            std::vector<MateRuns *> sources;
            for (auto &scan : ref.scans) sources.push_back(&((*scan).*member));
            MateRuns::finish_all(sources, worker.budget, resolve, keep, mate_scratch);
        };
        merge(&ReferenceScan::draw_runs, resolver, draw);
        if (counted) merge(&ReferenceScan::count_runs, counter, count);
        if (P.has_blacklist || P.has_whitelist) merge(&ReferenceScan::probe_runs, probe, check_unlisted);
        worker.budget.peak_mate_scratch_bytes = std::max(worker.budget.peak_mate_scratch_bytes,
                                                         mate_scratch);
        worker.budget.join_seconds += elapsed(join_start);
    };
    // Only the worker holding the writer role calls this.
    auto write_reference = [&](std::size_t tid) {
        const auto replay_start = Clock::now();
        auto &ref = refs[tid];
        std::vector<TileSink *> sinks;
        uint64_t tile_bytes = 0;
        for (auto &scan : ref.scans) sinks.push_back(&scan->sink);
        sinks.push_back(ref.joined.get());
        for (auto *sink : sinks) {
            sink->finish();
            tile_bytes += sink->bytes();
        }
        budget.peak_tile_scratch_bytes = std::max(budget.peak_tile_scratch_bytes, tile_bytes);
        budget.max_window_span = std::max<int64_t>(budget.max_window_span,
            std::min<uint64_t>(lengths[tid], windows_per_tile * window_bp));
        TileSink::replay(ref.windows, ref.tiles, ref.owners, sinks, visit);
        ReferenceWork released;
        std::swap(ref.windows, released.windows);
        std::swap(ref.tiles, released.tiles);
        std::swap(ref.owners, released.owners);
        std::swap(ref.scans, released.scans);
        std::swap(ref.joined, released.joined);
        budget.replay_seconds += elapsed(replay_start);
    };
    auto drain = [&] {
        std::unique_lock<std::mutex> lock(mutex);
        if (writing) return;
        writing = true;
        while (written < nrefs && ready[written]) {
            lock.unlock();
            // A failure keeps the writer role, so no worker resumes a half-written output.
            write_reference(written);
            lock.lock();
            ++written;
            progress.notify_all();
        }
        writing = false;
    };
    // The next job, once the output is close enough behind it; SIZE_MAX when none is left.
    auto claim = [&]() -> std::size_t {
        std::unique_lock<std::mutex> lock(mutex);
        const std::size_t ahead = 4 * nworkers;
        for (;;) {
            if (next_job == job_refs.size()) return SIZE_MAX;
            const std::size_t tid = job_refs[next_job];
            if (tid <= written + 2 || next_job < refs[written].first_job + ahead) break;
            progress.wait_for(lock, std::chrono::milliseconds(50));
            if (dtp::interruption_requested())
                throw std::runtime_error("coverage computation cancelled");
        }
        const std::size_t job = next_job++;
        const std::size_t tid = job_refs[job];
        if (job == refs[tid].first_job) open_reference(tid);
        return job;
    };

    const auto scan_start = Clock::now();
    dtp::parallel_rows(nworkers, static_cast<int>(nworkers), [&](std::size_t id) {
        auto &worker = *workers[id];
        MateResolver resolver(P, black, white, lengths);
        resolver.tally_mates(worker.budget);
        MateResolver counter(counted ? *counted : P, black, white, lengths, true);
        MateResolver probe(unlisted, black, white, lengths);
        auto count = [&](const Emission &e) { count_emission(e, worker.denominator); };
        htsFile *file = id == 0 ? reads.file.get() : worker.reads.file.get();
        for (std::size_t job; (job = claim()) != SIZE_MAX;) {
            const std::size_t tid = job_refs[job];
            auto &ref = refs[tid];
            auto &scan = *ref.scans[id];
            const uint32_t length = lengths[tid];
            auto draw = [&](const Emission &e) { scan.sink.draw(e); };
            auto check_unlisted = probe_for(length);
            const auto local = job - ref.first_job;
            const auto first = local * windows_per_tile;
            const auto last = std::min(first + windows_per_tile, ref.windows.size());
            const int64_t begin = first * window_bp;
            const int64_t end = local + 1 == ref.njobs ? HTS_POS_MAX : last * window_bp;
            TileMateJoin mates(resolver, worker.budget, ref.table_bytes, worker.stores[0], scan.draw_runs);
            TileMateJoin counting(counter, worker.budget, ref.table_bytes, worker.stores[1],
                                  scan.count_runs);
            TileMateJoin examine(probe, worker.budget, ref.table_bytes, worker.stores[2], scan.probe_runs);
            std::size_t active = SIZE_MAX;
            auto seal = [&] {
                if (active != SIZE_MAX) {
                    scan.sink.seal(ref.tiles[active]);
                    ref.owners[active] = id;
                }
            };
            ++worker.queries;
            for_each_record(cram, file, reads.idx.get(), worker.record.get(), static_cast<int>(tid),
                            begin, end, "could not query BAM/CRAM tile", [&](const bam1_t *rec) {
                poll_coverage_work(++worker.visits);
                const auto pos = rec->core.pos;
                if (pos < begin) { ++worker.overlaps; return true; }
                const bool owns = pos < length;
                if (owns) {
                    ++worker.starts;
                    ++tile_starts[job];
                    worker.duplicate |= bool(rec->core.flag & SAM_DUPLICATE);
                    const auto tile = pos / window_bp;
                    if (tile != active) {
                        seal();
                        active = tile;
                        scan.sink.begin(ref.windows[tile]);
                    }
                }
                count_read(rec, worker.denominator);
                const AuxTags tags(rec->core.flag & SAM_READ_PAIRED ? rec : nullptr);
                mates.observe(rec, tags, draw, owns, begin, end);
                if (counted) counting.observe(rec, tags, count, true, begin, end,
                                              cross_count ? &worker.cross_reference : nullptr);
                if (probe_needed.load(std::memory_order_relaxed))
                    examine.observe(rec, tags, check_unlisted, owns, begin, end);
                return true;
            });
            mates.finish_tile(draw);
            if (counted) counting.finish_tile(count);
            if (probe_needed.load(std::memory_order_relaxed)) examine.finish_tile(check_unlisted);
            seal();
            if (ref.remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) continue;
            join_reference(tid, worker);
            {
                std::lock_guard<std::mutex> lock(mutex);
                ready[tid] = 1;
            }
            drain();
        }
    });
    budget.scan_seconds += elapsed(scan_start);
    if (!job_refs.empty())
        budget.max_tile_starts = *std::max_element(tile_starts.begin(), tile_starts.end());

    const auto join_start = Clock::now();
    std::vector<MateRuns *> cross;
    for (auto &worker : workers) {
        cross.push_back(&worker->cross_reference);
        budget.critical_starts = std::max<uint64_t>(budget.critical_starts, worker->starts);
        budget.peak_mate_bytes = std::max(budget.peak_mate_bytes.load(), worker->budget.peak_mate_bytes.load());
        budget.peak_mate_scratch_bytes = std::max(budget.peak_mate_scratch_bytes,
                                                  worker->budget.peak_mate_scratch_bytes);
        budget.cross_tile_rows += worker->budget.cross_tile_rows;
        budget.spill_rows += worker->budget.spill_rows;
        budget.spill_writes += worker->budget.spill_writes;
        budget.join_seconds += worker->budget.join_seconds;
        budget.placement.add(worker->visits, worker->starts, worker->queries);
        budget.window_records += worker->visits;
        budget.boundary_visits += worker->overlaps;
        budget.ends_observed += worker->budget.ends_observed;
        budget.ends_inferred += worker->budget.ends_inferred;
        budget.proper_rows += worker->budget.proper_rows;
        budget.mates_joined += worker->budget.mates_joined;
        duplicate |= worker->duplicate;
        for (std::size_t lane = 0; lane < denominator.size(); ++lane)
            denominator[lane] += worker->denominator[lane];
    }
    if (cross_count) {
        MateResolver counter(*counted, black, white, lengths, true);
        auto count = [&](const Emission &e) { count_emission(e, denominator); };
        uint64_t cross_scratch = 0;
        MateRuns::finish_all(cross, budget, counter, count, cross_scratch);
        budget.peak_mate_scratch_bytes += cross_scratch;
    }
    budget.join_seconds += elapsed(join_start);
    unlisted_signal = (P.has_whitelist || P.has_blacklist) &&
                      !probe_needed.load(std::memory_order_relaxed);
}

// Returns lists_emptied (a black/whitelist removed all coverage: the output has
// no non-zero bin, yet the same run without the lists would have had one) and
// paired: whether most proper records met their mate in the file.
py::dict bam_coverage_bigwig(const std::string &bam_path,
                         const std::string &out_path,
                         const std::string &out_path_reverse,
                         const std::string &out_format,
                         uint32_t bin_size,
                         const std::string &aggregation,
                         int min_mapping_quality,
                         const FlagPatterns &sam_flag_include,
                         uint16_t sam_flag_exclude,
                         const std::string &filter_mode,
                         bool ignore_duplicates,
                         int min_fragment_length,
                         int max_fragment_length,
                         int extend_reads,
                         bool skip_introns,
                         const std::string &strandedness,
                         const std::string &filter_rna_strand,
                         const std::string &collapse_str,
                         int collapsed_length,
                         const std::string &edge_gaps,
                         const std::string &count_unit,
                         py::object blacklist,
                         py::object whitelist,
                         int threads,
                         int window_size,
                         const std::string &normalization,
                         const std::string &normalization_denominator,
                         bool exact_scaling,
                         double scale_factor,
                         double scale_factor_minus,
                         py::object ignore_for_normalization,
                         int max_zooms,
                         int compression_level,
                         bool filter_by_overlap,
                         const std::string &feature_touch_strand,
                         py::object mate_budget_knob,
                         const std::string &reference_fasta,
                         std::size_t memory_per_thread) {
    if (!memory_per_thread) throw std::runtime_error("memory_per_thread must be positive");
    if (bin_size == 0) throw std::runtime_error("binSize must be > 0");
    if (min_mapping_quality < 0 || min_mapping_quality > 255)
        throw std::runtime_error("min_mapping_quality must be in 0..255");
    if (min_fragment_length < 0 || max_fragment_length < 0)
        throw std::runtime_error("fragment lengths must be >= 0");
    if (max_fragment_length > 0 && min_fragment_length > max_fragment_length)
        throw std::runtime_error(
            "min_fragment_length must be <= max_fragment_length");
    if (extend_reads < 0)
        throw std::runtime_error("extend_reads must be >= 0");
    if (skip_introns && extend_reads == 0)
        throw std::runtime_error("skip_introns requires extend_reads");
    if (collapsed_length < 1)
        throw std::runtime_error("collapsed_length must be >= 1");
    if (threads < 0) throw std::runtime_error("threads must be >= 0");
    if (window_size < 0) throw std::runtime_error("window_size must be >= 0");
    if (!std::isfinite(scale_factor) || !std::isfinite(scale_factor_minus))
        throw std::runtime_error("scale factors must be finite");
    validate_writer_options(max_zooms, compression_level);
    Agg agg;
    if (aggregation == "mean") agg = Agg::Mean;
    else if (aggregation == "sum") agg = Agg::Sum;
    else if (aggregation == "count") agg = Agg::Count;
    else throw std::runtime_error("aggregation must be mean|sum|count");
    if (normalization != "none" && normalization != "cpm" &&
        normalization != "rpkm" && normalization != "bpm")
        throw std::runtime_error(
            "normalization must be none|cpm|rpkm|bpm");
    if (normalization != "none" && agg != Agg::Count)
        throw std::runtime_error(
            "normalized metrics require read-count aggregation");

    FilterMode fmode;
    if (filter_mode == "primary") fmode = FilterMode::Primary;
    else if (filter_mode == "deeptools") fmode = FilterMode::Deeptools;
    else throw std::runtime_error("filter_mode must be primary|deeptools");

    Strand strand;
    if (strandedness == "none") strand = Strand::None;
    else if (strandedness == "forward") strand = Strand::Forward;
    else if (strandedness == "reverse") strand = Strand::Reverse;
    else throw std::runtime_error("strandedness must be none|forward|reverse");

    const bool split = (filter_rna_strand == "split");
    StrandFilter sfilter = StrandFilter::None;
    if (!split) {
        if (filter_rna_strand == "none") sfilter = StrandFilter::None;
        else if (filter_rna_strand == "forward") sfilter = StrandFilter::Forward;
        else if (filter_rna_strand == "reverse") sfilter = StrandFilter::Reverse;
        else throw std::runtime_error(
            "filter_rna_strand must be none|forward|reverse|split");
    }
    if ((sfilter != StrandFilter::None || split) && strand == Strand::None)
        throw std::runtime_error(
            "filter_rna_strand needs strandedness (forward|reverse) to be set");
    if (split && out_path_reverse.empty())
        throw std::runtime_error(
            "filter_rna_strand split needs a second output (out_path_reverse)");

    TouchStrand touch_strand;
    if (feature_touch_strand == "ignore") touch_strand = TouchStrand::Ignore;
    else if (feature_touch_strand == "sense") touch_strand = TouchStrand::Sense;
    else if (feature_touch_strand == "antisense") touch_strand = TouchStrand::Antisense;
    else throw std::runtime_error("feature_touch_strand must be ignore|sense|antisense");
    if (touch_strand != TouchStrand::Ignore && strand == Strand::None)
        throw std::runtime_error(
            "feature_touch_strand needs strandedness (forward|reverse) to be set");

    Collapse collapse;
    if (collapse_str == "none") collapse = Collapse::None;
    else if (collapse_str == "5prime") collapse = Collapse::FivePrime;
    else if (collapse_str == "3prime") collapse = Collapse::ThreePrime;
    else if (collapse_str == "center") collapse = Collapse::Center;
    else throw std::runtime_error("collapse must be none|5prime|3prime|center");
    if (collapse != Collapse::None && extend_reads > 0)
        throw std::runtime_error(
            "extend_reads and collapse cannot be used together");
    if (count_unit != "read" && count_unit != "fragment")
        throw std::runtime_error("count_unit must be read|fragment");
    if (count_unit == "fragment" && fmode == FilterMode::Deeptools)
        throw std::runtime_error(
            "filter_mode deeptools counts reads: count_unit fragment uses primary "
            "alignments only");
    if (edge_gaps != "include" && edge_gaps != "deeptools")
        throw std::runtime_error("edge_gaps must be include|deeptools");
    if (collapse != Collapse::None && collapsed_length < 1)
        throw std::runtime_error("collapsed_length must be >= 1");

    // Effective exclude mask: always drop unmapped; primary mode drops
    // secondary+supplementary; add the caller's exclude bits and, optionally,
    // the duplicate bit.
    uint16_t exclude = sam_flag_exclude | SAM_READ_UNMAPPED;
    if (fmode == FilterMode::Primary) exclude |= (SAM_SECONDARY | SAM_SUPPLEMENTARY);
    if (ignore_duplicates) exclude |= SAM_DUPLICATE;
    const bool extend = extend_reads > 0 && collapse == Collapse::None;

    Alignments reads = open_reads(bam_path, reference_fasta, true);
    check_index(reads, bam_path);
    sam_hdr_t *hdr = reads.hdr.get();
    const int n_targets = sam_hdr_nref(hdr);
    if (n_targets <= 0) throw std::runtime_error("no references in header");

    std::vector<uint32_t> lengths(n_targets);
    std::vector<const char *> names(n_targets);
    for (int t = 0; t < n_targets; ++t) {
        lengths[t] = sam_hdr_tid2len(hdr, t);
        names[t] = sam_hdr_tid2name(hdr, t);
    }

    // Blacklist / whitelist: {chrom: [(start,end[,strand]), ...]}. Strand-split,
    // merged RegionSets used either as bin-masks (default) or fragment-touch filters
    // (--filterByOverlap), optionally strand-oriented (--featureTouchStrand).
    std::vector<RegionSet> blacklist_by_tid = parse_region_sets(blacklist, hdr, n_targets);
    std::vector<RegionSet> whitelist_by_tid = parse_region_sets(whitelist, hdr, n_targets);

    OutFmt fmt;
    if (out_format == "bigwig") fmt = OutFmt::BigWig;
    else if (out_format == "bedgraph") fmt = OutFmt::BedGraph;
    else if (out_format == "bedgraph.gz") fmt = OutFmt::BedGraphGz;
    else throw std::runtime_error("out_format must be bigwig|bedgraph|bedgraph.gz");

    // Pack parsed options.
    CovParams P;
    P.reference = reference_fasta;
    P.bin_size = bin_size; P.agg = agg; P.min_mapq = min_mapping_quality;
    P.include = sam_flag_include; P.exclude = exclude;
    P.min_frag = min_fragment_length; P.max_frag = max_fragment_length;
    P.extend = extend; P.extend_len = extend_reads; P.skip_introns = skip_introns;
    P.strand = strand; P.sfilter = sfilter;
    P.split = split; P.nstreams = split ? 2 : 1;
    P.strand_lanes = !split && !filter_by_overlap && touch_strand != TouchStrand::Ignore &&
                     !(blacklist.is_none() && whitelist.is_none());
    P.overlap_filter = filter_by_overlap;
    P.has_blacklist = !blacklist.is_none();
    P.has_whitelist = !whitelist.is_none();
    P.touch_strand = touch_strand;
    P.collapse = collapse; P.collapsed_len = collapsed_length;
    P.deeptools_edges = edge_gaps == "deeptools";
    P.fragments = count_unit == "fragment";
    // Unstranded, a fragment has two ends and no 5'/3' end (each read has its own).
    if (P.fragments && strand == Strand::None &&
        (collapse == Collapse::FivePrime || collapse == Collapse::ThreePrime))
        throw std::runtime_error("collapsing fragments to a 5'/3' end needs strandedness");
    P.scale = scale_factor;         // refined below (× normalization factor)
    P.scale_minus = scale_factor * scale_factor_minus;
    P.rpkm = false;
    P.window_bins = coverage_window_bins(bin_size, window_size);
    MateBudget mate_budget{memory_per_thread};
    if (!mate_budget_knob.is_none()) {
        const auto knob = mate_budget_knob.cast<py::dict>();
        if (knob.contains("entries")) mate_budget.entries = knob["entries"].cast<std::size_t>();
        if (knob.contains("bytes")) mate_budget.bytes = knob["bytes"].cast<std::size_t>();
        if (!mate_budget.entries || !mate_budget.bytes)
            throw std::runtime_error("mate budgets must be positive");
    }
    // A CRAM decodes each container once for all workers (CramContainers).
    // Idle decoded containers are kept up to a budget that scales with the
    // number of windows in flight; the knob's "cram_cache_bytes" shrinks it.
    std::unique_ptr<CramContainers> containers;
    if (reads.file.get()->format.format == cram) {
        std::size_t cache_bytes = (dtp::thread_count(threads, SIZE_MAX) + 2) * (1u << 20);
        if (!mate_budget_knob.is_none() && mate_budget_knob.cast<py::dict>().contains("cram_cache_bytes"))
            cache_bytes = mate_budget_knob.cast<py::dict>()["cram_cache_bytes"].cast<std::size_t>();
        containers = std::make_unique<CramContainers>(bam_path, reference_fasta, cache_bytes);
    }

    // Chromosome exclusions have one meaning in read-count and BPM denominators.
    std::vector<char> ignore(n_targets, 0);
    if (normalization != "none" && !ignore_for_normalization.is_none()) {
        for (auto o : ignore_for_normalization.cast<py::list>()) {
            const int tid = resolve_header_tid(hdr, py::str(o).cast<std::string>());
            if (tid >= 0) ignore[tid] = 1;
        }
    }
    enum { N_NONE, N_CPM, N_RPKM, N_BPM } norm;
    if (normalization == "none") norm = N_NONE;
    else if (normalization == "cpm") norm = N_CPM;
    else if (normalization == "rpkm") norm = N_RPKM;
    else norm = N_BPM;
    const bool read_normalization = norm == N_CPM || norm == N_RPKM;
    const bool filtered = normalization_denominator == "filtered";
    if (read_normalization && !filtered && normalization_denominator != "library")
        throw std::runtime_error("normalization_denominator must be library|filtered");
    const bool count_reads = read_normalization && (filtered || exact_scaling || P.fragments);
    // The library denominator comes before the scan (index statistics, or a
    // flag-only pass), so output streams during the scan.
    const bool index_counts = read_normalization && !count_reads;
    // Names what can empty a zero normalization denominator in this run:
    // `lists` when the black/whitelist acts on it, `reads` for the read filters.
    auto empty_after = [&](bool lists, bool reads) {
        std::string causes;
        auto add = [&](const std::string &cause) {
            causes += (causes.empty() ? "" : ", ") + cause;
        };
        if (std::find(ignore.begin(), ignore.end(), 1) != ignore.end())
            add("--ignoreForNormalization");
        // The black/whitelist masks also leave units out of the filtered count.
        if ((lists || (reads && filtered)) && P.has_blacklist) add("--blackListFileName");
        if ((lists || (reads && filtered)) && P.has_whitelist) add("--whiteListFileName");
        if (reads) add("read filters");
        return causes.empty() ? std::string("(no mapped reads)")
                              : "(nothing left after filtering: " + causes + ")";
    };
    // [0] all counted reads, or (filtered split) forward; [1] filtered split reverse.
    // A filtered split run divides each output by its own strand's count, as a
    // separate --filterRNAstrand forward|reverse run would.
    const bool per_strand = filtered && P.split;
    Denominator counted_denominator{};
    CovParams counted = P;
    counted.ignore_tid = &ignore;
    if (!filtered) {
        counted.include.clear();
        counted.exclude = SAM_READ_UNMAPPED | SAM_SECONDARY | SAM_SUPPLEMENTARY;
        counted.min_mapq = 0;
        counted.min_frag = counted.max_frag = 0;
        counted.sfilter = StrandFilter::None;
        counted.overlap_filter = false;
        counted.has_blacklist = counted.has_whitelist = false;
    }
    const bool paired_count = count_reads && (filtered || P.fragments);
    const bool masking = !P.overlap_filter && (P.has_blacklist || P.has_whitelist);
    auto count_emission = [&](const Emission &e, Denominator &tally) {
        for (const auto &unit : e.units) {
            if (!unit.counted) continue;
            if (!filtered) { ++tally[0]; continue; }
            bool reached[2] = {false, false};
            for (std::size_t i = unit.first; i < unit.last; ++i) {
                const auto &piece = e.pieces[i];
                if (!piece.judge || ignore[piece.tid]) continue;
                const uint32_t length = lengths[piece.tid];
                bool on_track = false;
                if (masking)
                    on_track = reaches_track(piece.iv, piece.lane, P, length,
                                             blacklist_by_tid[piece.tid],
                                             whitelist_by_tid[piece.tid]);
                else
                    for (const auto &[a, b] : piece.iv)
                        if (std::max<int64_t>(a, 0) < std::min<int64_t>(b, length)) on_track = true;
                if (on_track) reached[per_strand ? piece.lane : 0] = true;
            }
            tally[0] += reached[0];
            tally[1] += reached[1];
        }
    };
    const bool direct_count = read_normalization && !index_counts && !paired_count;
    auto count_read = [&](const bam1_t *record, Denominator &tally) {
        const uint16_t exclude = count_reads ? SAM_READ_UNMAPPED | SAM_SECONDARY | SAM_SUPPLEMENTARY
                                             : SAM_READ_UNMAPPED;
        if (direct_count && !(record->core.flag & exclude) && !ignore[record->core.tid])
            ++tally[0];
    };
    if (index_counts) {
        const ReadCounts library = read_counts(reads, bam_path, threads);
        for (int t = 0; t < n_targets; ++t)
            if (!ignore[t]) counted_denominator[0] += library.mapped[t];
    }
    auto apply_read_scale = [&]() {
        const double D = counted_denominator[0] + (per_strand ? 0 : counted_denominator[1]);
        const double D_minus = per_strand ? counted_denominator[1] : D;
        for (const double d : {D, D_minus})
            if (d <= 0.0)
                throw std::runtime_error(
                    std::string(per_strand ? (d == D ? "forward-strand " : "reverse-strand ")
                                           : "") +
                    "normalization denominator is zero " +
                    empty_after(filtered && P.overlap_filter, filtered));
        P.rpkm = norm == N_RPKM;
        const double unit = P.rpkm ? 1e9 : 1e6;
        P.scale = scale_factor * unit / D;
        P.scale_minus = scale_factor * scale_factor_minus * unit / D_minus;
    };
    if (index_counts) apply_read_scale();
    auto check_scale = [&] {
        if (!std::isfinite(P.scale) || !std::isfinite(P.scale_minus))
            throw std::runtime_error("normalization produced a non-finite scale factor");
    };
    check_scale();

    // Open one output per stream (2 for --filterRNAstrand split).
    std::vector<std::string> out_paths = {out_path};
    if (P.split) out_paths.push_back(out_path_reverse);
    const bool is_bw = (fmt == OutFmt::BigWig);
    dtp::BigWigLibraryScope library(is_bw);
    std::vector<std::unique_ptr<BigWigOutput>> bws(P.nstreams);
    std::vector<FilePtr> fhs(P.nstreams);
    auto finalize = [&]() {
        for (int s = 0; s < P.nstreams; ++s) {
            errno = 0;
            if ((bws[s] && bws[s]->close()) || (fhs[s] && std::fclose(fhs[s].release()) != 0))
                throw dtp::write_error("failed finalizing coverage output", out_paths[s]);
        }
    };
    for (int s = 0; s < P.nstreams; ++s) {
        if (is_bw) {
            bws[s] = std::make_unique<BigWigOutput>(out_paths[s], names, lengths, max_zooms,
                                                    compression_level, threads);
        } else {
            fhs[s].reset(std::fopen(out_paths[s].c_str(), "wb"));
            if (!fhs[s]) throw std::runtime_error("could not open output: " + dtp::display_path(out_paths[s]));
        }
    }
    std::vector<StreamWriter> writers;
    writers.reserve(P.nstreams);
    for (int s = 0; s < P.nstreams; ++s)
        writers.push_back(StreamWriter{fmt, bws[s].get(), fhs[s].get(), compression_level,
                                       names, lengths, bin_size, out_paths[s]});

    bool signal = false, duplicate = false, unlisted_signal = false;
    const bool archive = (read_normalization && !index_counts) || norm == N_BPM;
    CoverageScratch scratch;
    std::vector<int64_t> edges;
    TileArchive saved;
    int previous = -1;
    int64_t running[2] = {};
    auto values = [&](const Window &w, const std::vector<int64_t> &bins,
                      const std::vector<TileSink::Delta> &deltas, const CovParams &p) {
        if (previous != w.tid) {
            previous = w.tid;
            running[0] = running[1] = 0;
        }
        finish_runs(w, bins, deltas, running, p, lengths[w.tid], blacklist_by_tid[w.tid],
                    whitelist_by_tid[w.tid], scratch, edges);
    };
    auto write = [&](const Window &w, const std::vector<int64_t> &bins,
                     const std::vector<TileSink::Delta> &deltas) {
        values(w, bins, deltas, P);
        signal = signal || scratch.signal;
        for (int s = 0; s < P.nstreams; ++s)
            writers[s].emit_window(w.tid, w.bin0, scratch.values[s], edges);
    };
    CovParams unit_scale = P;
    unit_scale.scale = unit_scale.scale_minus = 1.0;
    dtp::CompensatedSum sum;
    scan_coverage(reads, containers.get(), P, lengths, blacklist_by_tid, whitelist_by_tid,
                  paired_count ? &counted : nullptr, threads, mate_budget, duplicate, unlisted_signal,
                  counted_denominator, count_read, count_emission,
                  [&](const Window &w, const std::vector<int64_t> &bins,
                      const std::vector<TileSink::Delta> &deltas) {
        if (!archive) { write(w, bins, deltas); return; }
        saved.save(w, bins, deltas);
        if (norm == N_BPM && !ignore[w.tid]) {
            values(w, bins, deltas, unit_scale);
            // Add each run's value once per bin it covers, in bin order.
            for (const auto &track : scratch.values)
                for (std::size_t i = 0; i < track.size(); ++i)
                    for (int64_t n = (edges[i + 1] - edges[i] + bin_size - 1) / bin_size; n > 0; --n)
                        sum.add(track[i]);
        }
    });
    if (archive) {
        if (norm == N_BPM) {
            if (sum.value() <= 0.0)
                throw std::runtime_error("BPM denominator is zero " + empty_after(true, true));
            const double factor = 1e6 / sum.value();
            P.scale = scale_factor * factor;
            P.scale_minus = scale_factor * scale_factor_minus * factor;
        } else {
            apply_read_scale();
        }
        check_scale();
        previous = -1;
        saved.replay([&](const Window &w, const std::vector<TileSink::Delta> &deltas) {
            write(w, {}, deltas);
        });
    }
    for (auto &writer : writers) writer.finish();
    finalize();
    const bool lists_emptied = !signal && unlisted_signal;
    if (ignore_duplicates && !duplicate)
        py::module_::import("sys").attr("stderr").attr("write")(
            "WARNING: --ignoreDuplicates leaves out reads carrying the BAM duplicate flag "
            "(0x400), but no read is marked as a duplicate; mark duplicates first "
            "(e.g. samtools markdup)\n");
    if (P.fragments && (P.extend || P.collapse != Collapse::None) &&
        mate_budget.ends_inferred > mate_budget.ends_observed)
        py::module_::import("sys").attr("stderr").attr("write")(
            "WARNING: most proper pairs have only one mate in the BAM (was it filtered to one "
            "mate?), and the fragment ends placed come from the missing mates' positions (MC "
            "tag or TLEN), not from reads in the file. Use --countUnit read to place each "
            "read at its own end\n");
    if (!mate_budget_knob.is_none()) {
        auto knob = mate_budget_knob.cast<py::dict>();
        knob["peak_mate_bytes"] = mate_budget.peak_mate_bytes.load();
        knob["spill_rows"] = mate_budget.spill_rows;
        knob["spill_writes"] = mate_budget.spill_writes;
        knob["cross_tile_rows"] = mate_budget.cross_tile_rows;
        knob["boundary_visits"] = mate_budget.boundary_visits;
        knob["critical_starts"] = mate_budget.critical_starts;
        knob["max_tile_starts"] = mate_budget.max_tile_starts;
        knob["scan_seconds"] = mate_budget.scan_seconds;
        knob["join_seconds"] = mate_budget.join_seconds;
        knob["replay_seconds"] = mate_budget.replay_seconds;
        knob["peak_mate_scratch_bytes"] = mate_budget.peak_mate_scratch_bytes;
        knob["peak_tile_scratch_bytes"] = mate_budget.peak_tile_scratch_bytes;
        knob["archive_bytes"] = saved.size();
        knob["window_records"] = mate_budget.window_records;
        knob["lookup_records"] = 0;
        knob["lookup_queries"] = 0;
        knob["max_window_span"] = mate_budget.max_window_span;
        knob["placement"] = mate_budget.placement.report();
        knob["preparation"] = ScanWork{}.report();
        knob["bpm"] = ScanWork{}.report();
        knob["probe"] = ScanWork{}.report();
        if (containers) knob["cram_container_decodes"] = containers->decodes();
    }
    // Each joined pair is counted once, at its second record.
    const bool paired = 4 * mate_budget.mates_joined > mate_budget.proper_rows &&
                        mate_budget.proper_rows > 0;
    return py::dict(py::arg("lists_emptied") = lists_emptied, py::arg("paired") = paired);
}

// --- P9: library-strandedness inference (RSeQC infer_experiment analogue) ------
//
// For reads over each user-supplied known-strand probe gene, tally how often the
// read's read1-implied transcript strand (under the "forward" = read1-sense
// hypothesis) matches the gene strand. A high fraction => forward/secondstrand
// library; low => reverse/firststrand (dUTP); ~0.5 => unstranded. Index-
// accelerated: only the probe regions are read.
std::string strand_record_key(const bam1_t *rec, bool canonical_template) {
    std::string result(bam_get_qname(rec));
    result.push_back('\0');
    const uint8_t *rg = bam_aux_get(rec, "RG");
    const char *group = rg ? bam_aux2Z(rg) : nullptr;
    if (group) result.append(group);
    result.push_back('\0');

    int64_t coordinates[4];
    if (canonical_template && (rec->core.flag & SAM_SECOND_IN_PAIR) &&
        !(rec->core.flag & SAM_FIRST_IN_PAIR)) {
        coordinates[0] = rec->core.mtid;
        coordinates[1] = rec->core.mpos;
        coordinates[2] = rec->core.tid;
        coordinates[3] = rec->core.pos;
    } else {
        coordinates[0] = rec->core.tid;
        coordinates[1] = rec->core.pos;
        coordinates[2] = rec->core.mtid;
        coordinates[3] = rec->core.mpos;
    }
    result.append(reinterpret_cast<const char *>(coordinates), sizeof(coordinates));
    if (!canonical_template) {
        const uint16_t identity_flags = rec->core.flag &
            (SAM_READ_PAIRED | SAM_FIRST_IN_PAIR | SAM_SECOND_IN_PAIR |
             SAM_READ_REVERSE | SAM_MATE_REVERSE);
        result.append(reinterpret_cast<const char *>(&identity_flags),
                      sizeof(identity_flags));
        // The CIGAR's hash, with M for = and X as in CRAM, neighbours joined.
        const uint32_t *cigar = bam_get_cigar(rec);
        uint64_t hash = fnv1a(nullptr, 0);
        for (uint32_t i = 0; i < rec->core.n_cigar;) {
            const auto op = [&](uint32_t at) {
                const uint32_t code = bam_cigar_op(cigar[at]);
                return code == BAM_CEQUAL || code == BAM_CDIFF ? uint32_t{BAM_CMATCH} : code;
            };
            uint64_t run[2] = {op(i), 0};
            for (; i < rec->core.n_cigar && op(i) == run[0]; ++i) run[1] += bam_cigar_oplen(cigar[i]);
            hash = fnv1a(reinterpret_cast<const char *>(run), sizeof(run), hash);
        }
        result.append(reinterpret_cast<const char *>(&hash), sizeof(hash));
    }
    return result;
}

void record_strand_evidence(std::unordered_map<std::string, int8_t> &evidence,
                            std::string key, int8_t observation) {
    auto found = evidence.find(key);
    if (found == evidence.end()) {
        evidence.emplace(std::move(key), observation);
    } else if (found->second != observation) {
        found->second = 0;  // one template/read supports conflicting probe strands
    }
}

py::dict infer_strandedness(const std::string &bam_path, py::object regions,
                            int min_mapping_quality, bool require_proper_pair,
                            bool ignore_duplicates, const FlagPatterns &sam_flag_include,
                            uint16_t sam_flag_exclude, std::size_t sample_size,
                            const std::string &reference_fasta) {
    if (!sample_size || sample_size > 1000000)
        throw std::invalid_argument("strandedness sample_size must be in 1..1000000");
    if (min_mapping_quality < 0 || min_mapping_quality > 255)
        throw std::runtime_error("min_mapping_quality must be in 0..255");
    Alignments reads = open_reads(bam_path, reference_fasta, true);
    check_index(reads, bam_path);
    const auto &file = reads.file;
    const auto &hdr = reads.hdr;
    const auto &idx = reads.idx;

    struct Probe { int tid; int64_t start, end; int gene; };
    std::vector<Probe> probes;
    for (auto r : regions.cast<py::list>()) {
        auto t = r.cast<py::tuple>();
        const int tid = resolve_header_tid(hdr.get(), t[0].cast<std::string>());
        const int64_t start = t[1].cast<int64_t>(), end = t[2].cast<int64_t>();
        const int gene = t[3].cast<int>();
        if (tid >= 0 && start >= 0 && end > start && (gene == 1 || gene == -1))
            probes.push_back({tid, start, end, gene});
    }
    auto order = [](const Probe &a, const Probe &b) {
        return std::tie(a.tid, a.start, a.end, a.gene) < std::tie(b.tid, b.start, b.end, b.gene);
    };
    std::sort(probes.begin(), probes.end(), order);
    probes.erase(std::unique(probes.begin(), probes.end(), [&](const Probe &a, const Probe &b) {
        return !order(a, b) && !order(b, a);
    }), probes.end());

    // This is library-type inference, not a population census: at most
    // `sample_size` observations, from about 50 times as many records. Each
    // sweep over the genome takes up to a quota per probe: the first about 128
    // probes, each later one those halfway between. While the sample is not
    // full, the probes cut short are then read again with twice the quota, so a
    // small input gives every observation it has. A probe is cut only between
    // two start positions and keeps the observations whose keys hash lowest, so
    // the order of reads sharing a start does not matter.
    const std::size_t strata = std::min<std::size_t>({probes.size(), sample_size, 128});
    std::size_t stride = 1;
    while (strata && probes.size() / (2 * stride) >= strata) stride *= 2;
    std::vector<std::size_t> selection;
    for (std::size_t i = 0; i < probes.size(); i += stride) selection.push_back(i);
    for (; stride > 1; stride /= 2)
        for (std::size_t i = stride / 2; i < probes.size(); i += stride) selection.push_back(i);
    std::size_t sweep_end = selection.size();
    // Neighbouring probes often share a CRAM container; keep up to 128 MiB decoded.
    std::unique_ptr<CramContainers> containers;
    if (file.get()->format.format == cram)
        containers = std::make_unique<CramContainers>(bam_path, reference_fasta, 1u << 27);
    std::unordered_map<std::string, int8_t> evidence;
    BamRecordPtr record(bam_init1());
    if (!record.get()) throw std::runtime_error("could not allocate a BAM record");
    uint64_t scanned = 0;
    std::unordered_set<std::size_t> sampled_probes;
    std::map<std::pair<uint64_t, std::string>, int8_t> sample;  // one probe's, by key hash
    std::vector<std::pair<int64_t, int64_t>> aligned_blocks;
    {
    py::gil_scoped_release release;
    std::size_t quota = strata ? (sample_size + strata - 1) / strata : 0;
    for (std::size_t next = 0; next < selection.size(); ++next) {
        if (evidence.size() >= sample_size || scanned >= 50 * sample_size) break;
        if (next == sweep_end) {
            quota *= 2;
            sweep_end = selection.size();
        }
        const std::size_t selected = selection[next];
        dtp::check_python_signals();
        const auto &probe = probes[selected];
        sampled_probes.insert(selected);
        sample.clear();
        std::size_t examined = 0;
        bool cut = false;
        int64_t start = -1;
        for_each_record(containers.get(), file.get(), idx.get(), record.get(), probe.tid, probe.start,
                        probe.end, "could not query BAM region", [&](const bam1_t *rec) {
            if (rec->core.pos != start &&
                (sample.size() >= quota || examined >= 50 * quota || scanned >= 50 * sample_size)) {
                cut = true;
                return false;
            }
            start = rec->core.pos;
            ++examined;
            if ((++scanned & 4095u) == 0) dtp::check_python_signals();
            const uint16_t flag = rec->core.flag;
            if (flag & (SAM_READ_UNMAPPED | SAM_SECONDARY | SAM_SUPPLEMENTARY | SAM_QC_FAIL)) return true;
            if (rec->core.qual < min_mapping_quality) return true;
            if (ignore_duplicates && (flag & SAM_DUPLICATE)) return true;
            if (flag & sam_flag_exclude) return true;
            if (!flag_included(flag, sam_flag_include)) return true;
            // The query retrieves reference spans, including skipped
            // introns. Only aligned bases can supply probe-strand evidence.
            extract_blocks(rec, aligned_blocks);
            if (std::none_of(aligned_blocks.begin(), aligned_blocks.end(),
                    [&](const auto &block) {
                        return block.first < probe.end && probe.start < block.second;
                    })) return true;
            const int8_t observation = transcript_strand(rec, Strand::Forward) == probe.gene ? 1 : -1;
            // A proper pair is one observation, and so is a single-end read.
            const bool canonical = require_proper_pair && (flag & SAM_READ_PAIRED);
            if (canonical && !lone_span(rec)) return true;
            std::string key = strand_record_key(rec, canonical);
            const uint64_t hash = fnv1a(key.data(), key.size());
            const auto [seen, added] = sample.try_emplace({hash, std::move(key)}, observation);
            if (!added && seen->second != observation) seen->second = 0;
            if (sample.size() > quota) {
                sample.erase(std::prev(sample.end()));
                cut = true;
            }
            return true;
        });
        if (cut) selection.push_back(selected);
        for (const auto &[key, observation] : sample) {
            if (evidence.size() >= sample_size) break;
            record_strand_evidence(evidence, key.second, observation);
        }
    }
    }

    uint64_t fwd = 0, rev = 0;
    for (const auto &item : evidence) {
        if (item.second > 0) ++fwd;
        else if (item.second < 0) ++rev;
    }
    const uint64_t total = fwd + rev;

    py::dict out;
    out["forward"] = fwd;
    out["reverse"] = rev;
    out["total"] = total;
    out["sample_limit"] = sample_size;
    out["sampled_probes"] = sampled_probes.size();
    out["alignments_examined"] = scanned;
    out["forward_fraction"] = total ? static_cast<double>(fwd) / total : 0.0;
    return out;
}

// QNAME and read group, shared by both of a record's priorities.
uint64_t sampling_name_hash(const bam1_t *rec) {
    const uint64_t hash = fnv1a(bam_get_qname(rec), std::strlen(bam_get_qname(rec)));
    const uint8_t *rg_tag = bam_aux_get(rec, "RG");
    const char *group = rg_tag ? bam_aux2Z(rg_tag) : nullptr;
    return group ? fnv1a(group, std::strlen(group), hash) : hash;
}

uint64_t sampling_priority(const bam1_t *rec, uint64_t name_hash, uint64_t ordinal, uint64_t salt) {
    const uint64_t fields[] = {
        static_cast<uint32_t>(rec->core.tid),
        static_cast<uint32_t>(rec->core.pos),
        static_cast<uint32_t>(rec->core.mtid),
        static_cast<uint32_t>(rec->core.mpos),
        static_cast<uint16_t>(rec->core.flag), ordinal, salt,
    };
    uint64_t hash = name_hash;
    for (const uint64_t field : fields)
        hash = splitmix64(hash ^ splitmix64(field));
    return hash;
}

using LengthSample = std::priority_queue<std::pair<uint64_t, int64_t>>;

void offer_length(LengthSample &values, std::size_t capacity,
                  uint64_t priority, int64_t value) {
    const std::pair<uint64_t, int64_t> candidate{priority, value};
    if (values.size() < capacity) {
        values.push(candidate);
    } else if (candidate < values.top()) {
        values.pop();
        values.push(candidate);
    }
}

// The bottom-k samples of one stretch of the file. Read lengths matter only
// while no fragment length has been offered anywhere (`fragments`).
struct LengthSamples {
    LengthSample tlens, rlens;
    void offer(const bam1_t *rec, uint64_t ordinal, std::size_t capacity, bool prefer_fragment,
               std::atomic<bool> &fragments) {
        if (rec->core.flag & (SAM_READ_UNMAPPED | SAM_SECONDARY | SAM_SUPPLEMENTARY)) return;
        // One |TLEN| per proper pair (the mate with positive TLEN; mates
        // facing each other, dovetailed pairs included), as deepTools 3.5.6
        // samples every proper pair.
        const bool tlen = prefer_fragment && rec->core.isize > 0 && lone_span(rec);
        const bool reads = !fragments.load(std::memory_order_relaxed);
        if (!tlen && !reads) return;
        const int64_t rl = reads ? inferred_query_length(rec) : 0;
        if (!tlen && rl <= 0) return;
        const uint64_t name = sampling_name_hash(rec);
        if (rl > 0)
            offer_length(rlens, capacity, sampling_priority(rec, name, ordinal, 0x72656164ULL), rl);
        if (tlen) {
            fragments.store(true, std::memory_order_relaxed);
            offer_length(tlens, capacity, sampling_priority(rec, name, ordinal, 0x66726167ULL),
                         rec->core.isize);
        }
    }
    void absorb(LengthSamples &other, std::size_t capacity) {
        auto merge = [capacity](LengthSample &into, LengthSample &from) {
            for (; !from.empty(); from.pop())
                offer_length(into, capacity, from.top().first, from.top().second);
        };
        merge(tlens, other.tlens);
        merge(rlens, other.rlens);
    }
};

// Each reference's records in parallel, numbered as a whole-file scan would:
// a reference starts after every earlier reference's mapped and placed
// unmapped records. False when the index lacks statistics or a reference's
// record count disagrees with them; the caller then scans the file serially.
bool sample_references(const std::string &bam_path, const std::string &reference_fasta,
                       int threads, std::size_t capacity, bool prefer_fragment,
                       std::atomic<bool> &fragments, LengthSamples &out) {
    Alignments reads = open_reads(bam_path, reference_fasta, false);
    if (reads.file.get()->format.format == cram) return false;
    const int ntargets = sam_hdr_nref(reads.hdr.get());
    if (dtp::thread_count(threads, std::max(ntargets, 1)) <= 1) return false;
    reads.idx.reset(sam_index_load(reads.file.get(), bam_path.c_str()));
    if (!reads.idx.get()) return false;
    std::vector<uint64_t> offsets(ntargets + 1, 0);
    for (int tid = 0; tid < ntargets; ++tid) {
        // A reference without statistics (no records) is still scanned, so
        // that records it does hold fail the count check below.
        uint64_t mapped = 0, unmapped = 0;
        if (hts_idx_get_stat(reads.idx.get(), tid, &mapped, &unmapped) < 0) mapped = unmapped = 0;
        offsets[tid + 1] = offsets[tid] + mapped + unmapped;
    }
    std::vector<LengthSamples> samples(ntargets);
    std::vector<Alignments> handles;
    std::mutex handles_mutex;
    std::atomic<bool> consistent{true};
    dtp::parallel_rows(ntargets, threads, [&](std::size_t tid) {
        if (!consistent.load()) return;
        Alignments handle;
        {
            std::lock_guard<std::mutex> lock(handles_mutex);
            if (!handles.empty()) {
                handle = std::move(handles.back());
                handles.pop_back();
            }
        }
        if (!handle.file) handle = open_reads(bam_path, reference_fasta, false);
        BamRecordPtr record(bam_init1());
        if (!record.get()) throw std::runtime_error("could not allocate a BAM record");
        uint64_t ordinal = offsets[tid];
        for_each_record(nullptr, handle.file.get(), reads.idx.get(), record.get(),
                        static_cast<int>(tid), 0, HTS_POS_MAX, "could not query BAM reference",
                        [&](const bam1_t *rec) {
            poll_coverage_work(++ordinal);
            if (rec->core.tid == static_cast<int>(tid))
                samples[tid].offer(rec, ordinal, capacity, prefer_fragment, fragments);
            return true;
        });
        if (ordinal != offsets[tid + 1]) consistent = false;
        std::lock_guard<std::mutex> lock(handles_mutex);
        handles.push_back(std::move(handle));
    });
    if (!consistent) return false;
    for (auto &sample : samples) out.absorb(sample, capacity);
    return true;
}

// Median fragment/read length from a deterministic bounded sample distributed
// over the complete BAM.  Coordinate-sorted prefixes can be chromosome- or
// library-component-biased, so stopping after the first N alignments is not a
// representative estimator.  A stable hash-priority reservoir remains O(sample)
// memory and produces byte-identical choices across supported platforms and
// thread counts.
double estimate_length(const std::string &bam_path, int sample, bool prefer_fragment,
                       const std::string &reference_fasta, int threads) {
    if (sample <= 0) throw std::runtime_error("sample must be > 0");
    const auto capacity = static_cast<std::size_t>(sample);
    LengthSamples sampled;
    std::atomic<bool> fragments{false};
    if (!sample_references(bam_path, reference_fasta, threads, capacity, prefer_fragment,
                           fragments, sampled)) {
        sampled = LengthSamples{};
        fragments = false;
        Alignments reads = open_reads(bam_path, reference_fasta, false);
        BamRecordPtr record(bam_init1());
        if (!record.get()) throw std::runtime_error("could not allocate a BAM record");
        uint64_t scanned = 0;
        while (checked_read(sam_read1(reads.file.get(), reads.hdr.get(), record.get())) >= 0) {
            if ((++scanned & 4095u) == 0)
                dtp::check_python_signals();
            sampled.offer(record.get(), scanned, capacity, prefer_fragment, fragments);
        }
    }

    auto median = [](LengthSample &values) -> double {
        std::vector<int64_t> v;
        v.reserve(values.size());
        for (; !values.empty(); values.pop()) v.push_back(values.top().second);
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        const size_t n = v.size(), m = n / 2;
        return (n & 1) ? static_cast<double>(v[m]) :
            static_cast<double>(v[m - 1]) / 2 + static_cast<double>(v[m]) / 2;
    };
    if (!sampled.tlens.empty()) return median(sampled.tlens);
    return median(sampled.rlens);
}

}  // namespace

PYBIND11_MODULE(_coverage, m) {
    m.doc() = "Native bamCoverage backend.";
    m.def("htslib_version", &htslib_version,
          "Version string of the vendored htslib.");
    m.def("bam_index_stats", &bam_index_stats, py::arg("path"),
          py::arg("reference_fasta") = "", py::arg("counts") = true,
          "Per-reference mapped/unmapped counts (index statistics, or one flag-only pass "
          "for a CRAM or stats-less index); counts=False gives only names and lengths.");
    m.def("resolve_bam_index_path",
          [](const std::string &path) { return py::bytes(resolve_bam_index_path(path)); },
          py::arg("path"),
          "Path of the local BAM index the selected backend will load, or ''.");
    m.def("coverage_window_bins", &coverage_window_bins,
          py::arg("bin_size"), py::arg("requested") = 0,
          "Production-window bin count after the 262144-bin and 1-Mbp caps.");
    m.def("estimate_fragment_length",
          [](const std::string &path, int sample, const std::string &reference_fasta, int threads) {
              return estimate_length(path, sample, true, reference_fasta, threads);
          },
          py::arg("bam_path"), py::arg("sample") = 10000, py::arg("reference_fasta") = "",
          py::arg("threads") = 1,
          "Median fragment length (proper-pair |TLEN|, else read length) from "
          "a representative bounded sample across the BAM.");
    m.def("infer_strandedness", &infer_strandedness, py::arg("bam_path"),
          py::arg("regions"), py::arg("min_mapping_quality") = 0,
          py::arg("require_proper_pair") = false,
          py::arg("ignore_duplicates") = false,
          py::arg("sam_flag_include") = FlagPatterns{},
          py::arg("sam_flag_exclude") = 0,
          py::arg("sample_size") = 20000,
          py::arg("reference_fasta") = "",
          "Sample independent read/template sense vs antisense evidence over "
          "known-strand probe genes (regions: list of (chrom, start, end, "
          "strand +1/-1)). A proper pair and a single-end read are one "
          "observation each. At most sample_size identities "
          "are retained across up to 128 index-weighted genomic probe strata.");
    m.def("bam_coverage_bigwig", &bam_coverage_bigwig,
          py::arg("bam_path"), py::arg("out_path"),
          py::arg("out_path_reverse") = "",
          py::arg("out_format") = "bigwig",
          py::arg("bin_size") = 50,
          py::arg("aggregation") = "mean",
          py::arg("min_mapping_quality") = 0,
          py::arg("sam_flag_include") = FlagPatterns{},
          py::arg("sam_flag_exclude") = 0,
          py::arg("filter_mode") = "primary",
          py::arg("ignore_duplicates") = false,
          py::arg("min_fragment_length") = 0,
          py::arg("max_fragment_length") = 0,
          py::arg("extend_reads") = 0,
          py::arg("skip_introns") = false,
          py::arg("strandedness") = "none",
          py::arg("filter_rna_strand") = "none",
          py::arg("collapse") = "none",
          py::arg("collapsed_length") = 1,
          py::arg("edge_gaps") = "include",
          py::arg("count_unit") = "read",
          py::arg("blacklist") = py::none(),
          py::arg("whitelist") = py::none(),
          py::arg("threads") = 1,
          py::arg("window_size") = 0,
          py::arg("normalization") = "none",
          py::arg("normalization_denominator") = "library",
          py::arg("exact_scaling") = false,
          py::arg("scale_factor") = 1.0,
          py::arg("scale_factor_minus") = 1.0,
          py::arg("ignore_for_normalization") = py::none(),
          py::arg("max_zooms") = 10,
          py::arg("compression_level") = -1,
          py::arg("filter_by_overlap") = false,
          py::arg("feature_touch_strand") = "ignore",
          py::arg("mate_budget") = py::none(),
          py::arg("reference_fasta") = "",
          py::arg("memory_per_thread") = 256u << 20,
          "Binned coverage -> bigWig with inline filters, read extension/collapse, "
          "and strand selection. Multicore via a producer/single-writer streaming "
          "model (threads<=0 = all cores). aggregation: mean|sum|count. "
          "scale_factor_minus is an additional multiplier on scale_factor for the "
          "minus stream. Returns True when a black/whitelist removed all coverage "
          "that the run would have had without the lists.");
}
