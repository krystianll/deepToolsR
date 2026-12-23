#pragma once

#include "libBigWig/bigWig.h"
#include "display_path.hpp"
#include "handles.hpp"
#include <memory>
#include <stdexcept>
#include <string>

namespace dtp {
// Open a bigWig for reading. A damaged chromosome table (missing, or a name
// that is not valid UTF-8) is an error rather than a broken output.
inline BigWigPtr open_bigwig(const std::string &path) {
    BigWigPtr file(bwOpen(path.c_str(), nullptr, "r"));
    if (!file || !file->cl || !file->hdr)
        throw std::runtime_error("could not open bigWig: " + display_path(path));
    for (int64_t c = 0; c < file->cl->nKeys; ++c) {
        const std::string name = file->cl->chrom[c];
        if (valid_utf8(name) != name)
            throw std::runtime_error("bigWig '" + display_path(path) + "' has a chromosome name that "
                                     "is not valid UTF-8 (" + valid_utf8(name) + "); the file is damaged");
    }
    return file;
}

using BigWigIntervals = std::unique_ptr<bwOverlappingIntervals_t,
                                      decltype(&bwDestroyOverlappingIntervals)>;

inline BigWigIntervals read_bigwig_intervals(bigWigFile_t *file,
                                            const std::string &path,
                                            const char *chrom,
                                            uint32_t start, uint32_t end) {
    bwOverlappingIntervals_t *raw = nullptr;
    bwIntervalFault_t fault{};
    const int status = bwGetOverlappingIntervalsChecked(file, chrom, start, end, &raw, &fault);
    BigWigIntervals result(raw, bwDestroyOverlappingIntervals);
    if (status && fault.reason != BW_INTERVAL_OK) {
        // Same wording as the bedGraph reader (region_signal.cpp).
        const std::string name(chrom);
        const auto span = [&](uint32_t s, uint32_t e) {
            return name + ":" + std::to_string(s) + "-" + std::to_string(e);
        };
        const std::string file_name = "bigWig '" + dtp::display_path(path) + "' ";
        const std::string here = span(fault.start, fault.end);
        const std::string before = span(fault.prevStart, fault.prevEnd);
        if (fault.reason == BW_INTERVAL_EMPTY)
            throw std::runtime_error(file_name + "has an empty interval: " + here);
        if (fault.reason == BW_INTERVAL_UNSORTED)
            throw std::runtime_error(file_name + "is not sorted: " + before + " before " + here);
        throw std::runtime_error(file_name + "has overlapping intervals: " + before + " and " + here);
    }
    if (status)
        throw std::runtime_error("Failed reading bigWig '" + dtp::display_path(path) + "' at " +
            chrom + ":" + std::to_string(start) + "-" + std::to_string(end) +
            ": I/O, truncated/corrupt data, or allocation error");
    return result;
}
} // namespace dtp
