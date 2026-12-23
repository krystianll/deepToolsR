#pragma once

#include "libBigWig/bigWig.h"

#include <cstdint>
#include <string>

namespace dtp {

// The alternate chromosome name tried after an exact lookup fails:
// chr1 <-> 1, chrM <-> MT (as stock deepTools resolves names per source).
inline std::string chromosome_alias(const std::string& chrom) {
    if (chrom.compare(0, 3, "chr") == 0) {
        const auto suffix = chrom.substr(3);
        return suffix == "M" ? "MT" : suffix;
    }
    return chrom == "MT" ? "chrM" : "chr" + chrom;
}

inline bool chromosome_size(bigWigFile_t* file, std::string& chrom,
                     uint32_t& size) {
    if (!file || !file->cl) return false;
    for (int32_t i = 0; i < file->cl->nKeys; ++i) {
        if (chrom == file->cl->chrom[i]) {
            size = file->cl->len[i];
            return true;
        }
    }
    // Resolve aliases separately for every source, as stock deepTools does.
    const auto alternate = chromosome_alias(chrom);
    for (int32_t i = 0; i < file->cl->nKeys; ++i) {
        if (alternate == file->cl->chrom[i]) {
            chrom = alternate;
            size = file->cl->len[i];
            return true;
        }
    }
    return false;
}

}  // namespace dtp
