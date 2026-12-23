#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bamCoverageR -- fast native BAM -> bigWig coverage.

A multicore htslib/libBigWig backend. Coverage is provided solely by the
native ``_coverage`` extension; there is no pure-Python fallback for this tool.
"""

import argparse
import bz2
import gzip
import os
import re
import sys
import zlib

from deeptoolsr import _coverage, parserCommon, options as run_options
from deeptoolsr.cli_errors import concise_cli_errors
from deeptoolsr.native_path import from_native_path, native_path
from deeptoolsr.path_validation import OutputSet, validate_input_output_paths
from deeptoolsr.regions import load_blacklist
from deeptoolsr.numeric_validation import (
    CompatibilityRule,
    compression_level,
    extend_reads as extend_reads_value,
    float32_finite,
    min_max_error,
    nonnegative_int,
    positive_int,
    positive_uint32,
    option_was_supplied,
    specified_options,
    uint8_int,
    validate_compatibility_rules,
)


# --- helpers ---------------------------------------------------------------

_SAM_FLAG_NAMES = {
    "PAIRED": 0x1, "PROPER_PAIR": 0x2, "UNMAP": 0x4, "MUNMAP": 0x8,
    "REVERSE": 0x10, "MREVERSE": 0x20, "READ1": 0x40, "READ2": 0x80,
    "SECONDARY": 0x100, "QCFAIL": 0x200, "DUP": 0x400, "SUPPLEMENTARY": 0x800}


def _sam_flag_terms(value):
    """Yield (negated, bits) for each comma-separated term of a flag value."""
    for term in value.split(","):
        term = term.strip()
        negated = term.startswith("^")
        body = term[1:].strip() if negated else term
        if body.upper() in _SAM_FLAG_NAMES:
            bits = _SAM_FLAG_NAMES[body.upper()]
        elif re.fullmatch(r"0[xX][0-9a-fA-F]+|[0-9]+", body):
            bits = int(body, 0 if body[:2].lower() == "0x" else 10)
            if bits > 0xFFFF:
                raise argparse.ArgumentTypeError(
                    "%r: flag number %s is out of range 0..65535" % (value, body))
        elif not body:
            raise argparse.ArgumentTypeError("%r: empty flag term" % value)
        else:
            raise argparse.ArgumentTypeError(
                "%r: unknown flag %r (use a number or one of %s)"
                % (value, body, ", ".join(_SAM_FLAG_NAMES)))
        yield negated, bits


def sam_flag_pattern(value):
    """--samFlagInclude value -> (bits that must be set, bits that must be unset)."""
    set_bits = unset_bits = 0
    for negated, bits in _sam_flag_terms(value):
        if negated:
            unset_bits |= bits
        else:
            set_bits |= bits
    if set_bits & unset_bits:
        raise argparse.ArgumentTypeError(
            "%r requires flag bits %d both set and unset" % (value, set_bits & unset_bits))
    return set_bits, unset_bits


def sam_flag_mask(value):
    """--samFlagExclude value -> the bitwise OR of its terms."""
    mask = 0
    for negated, bits in _sam_flag_terms(value):
        if negated:
            raise argparse.ArgumentTypeError(
                "%r: '^' is not allowed in --samFlagExclude" % value)
        mask |= bits
    return mask


def _insert_suffix(path, suffix):
    """Insert ``suffix`` before the extension (``a.bw`` + ``.plus`` -> ``a.plus.bw``;
    ``a.bedgraph.gz`` -> ``a.plus.bedgraph.gz``)."""
    gz = path.endswith(".gz")
    base = path[:-3] if gz else path
    root, ext = os.path.splitext(base)
    return root + suffix + ext + (".gz" if gz else "")


def _resolve_bam_chromosome(chrom, chroms):
    """Resolve stock-deepTools chr/no-chr aliases, preferring an exact name."""
    if chrom in chroms:
        return chrom
    if chrom.startswith("chr"):
        alternate = chrom[3:]
        if alternate == "M":
            alternate = "MT"
    else:
        alternate = "chrM" if chrom == "MT" else "chr" + chrom
    return alternate if alternate in chroms else None


def _warn_unresolved_chromosomes(source, names):
    names = sorted(set(names))
    if names:
        preview = ", ".join(names[:8])
        if len(names) > 8:
            preview += " (+{} more)".format(len(names) - 8)
        sys.stderr.write(
            "WARNING: omitted unresolved chromosome name{} from {}: {}\n".format(
                "s" if len(names) != 1 else "", source,
                preview))


def _parse_blacklist(path, chroms):
    """Read a BED into ``{chrom: [(start, end, strand), ...]}`` (strand +1/-1),
    merged per strand by the region loader; an entry without a +/- strand is
    listed for both strands."""
    blacklist = load_blacklist(path)
    regions = {}
    unresolved = []
    for original_chrom in blacklist.chroms:
        chrom = _resolve_bam_chromosome(original_chrom, chroms)
        if chrom is None:
            unresolved.append(original_chrom)
            continue
        regions.setdefault(chrom, []).extend(
            (start, end, sign)
            for strand, sign in (('+', 1), ('-', -1))
            for start, end in blacklist.intervals(original_chrom, strand))
    _warn_unresolved_chromosomes(path, unresolved)
    return regions


def _is_cram(path):
    try:
        with open(path.split('##idx##')[0], 'rb') as handle:
            return handle.read(4) == b'CRAM'
    except OSError:
        return True  # reported when the alignments are opened


def _estimate_fragment_length(bam_path, cov, reference, threads=1, sample=10000):
    """Median fragment length: proper-pair |TLEN| if paired, else median read
    length. Delegates to the native coverage backend (`cov`) so no pysam (and
    thus no htslib) is required."""
    return cov.estimate_fragment_length(native_path(bam_path), sample, reference, threads)


def _merge_intervals(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _subtract_intervals(intervals, excluded):
    """Subtract sorted, merged half-open intervals from another merged set."""
    result = []
    j = 0
    for start, end in intervals:
        cursor = start
        while j < len(excluded) and excluded[j][1] <= cursor:
            j += 1
        k = j
        while k < len(excluded) and excluded[k][0] < end:
            ex_start, ex_end = excluded[k]
            if ex_start > cursor:
                result.append((cursor, min(ex_start, end)))
            cursor = max(cursor, ex_end)
            if cursor >= end:
                break
            k += 1
        if cursor < end:
            result.append((cursor, end))
    return result


def _open_bed_text(path):
    """Open a plain, gzip or bzip2 BED as text, like the other region inputs."""
    with open(path, 'rb') as handle:
        magic = handle.read(3)
    opener = (bz2.open if magic == b'BZh' else
              gzip.open if magic[:2] == b'\x1f\x8b' else open)
    return opener(path, 'rt', encoding='utf-8', errors='replace')


def _parse_probe_bed(path, chroms=None):
    """Read a stranded BED (>=6 columns) into [(chrom, start, end, +1/-1), ...]."""
    by_chromosome = {}
    unresolved = []
    try:
        with _open_bed_text(path) as handle:
            for line in handle:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                f = line.split("\t") if "\t" in line else line.split()
                if len(f) < 6:
                    continue
                strand = {"+": 1, "-": -1}.get(f[5].strip())
                if strand is None:
                    continue
                chrom = f[0]
                if chroms is not None:
                    original_chrom = chrom
                    chrom = _resolve_bam_chromosome(original_chrom, chroms)
                    if chrom is None:
                        unresolved.append(original_chrom)
                        continue
                start, end = int(f[1]), int(f[2])
                if start < 0 or end <= start:
                    continue
                by_chromosome.setdefault(chrom, {1: [], -1: []})[strand].append(
                    (start, end))
    except (ValueError, EOFError, zlib.error, OSError) as error:
        if isinstance(error, OSError) and error.filename is not None:
            raise
        raise ValueError('{}: {}'.format(path, error)) from error

    _warn_unresolved_chromosomes(path, unresolved)
    # Duplicate/overlapping same-strand genes must not multiply the evidence.
    # Bases annotated on both strands are ambiguous and contribute to neither.
    regions = []
    for chrom, strands in by_chromosome.items():
        plus = _merge_intervals(strands[1])
        minus = _merge_intervals(strands[-1])
        regions.extend((chrom, start, end, 1)
                       for start, end in _subtract_intervals(plus, minus))
        regions.extend((chrom, start, end, -1)
                       for start, end in _subtract_intervals(minus, plus))
    regions.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    return regions


def _infer_strandedness(bam, bed, min_mapq, coverage_module, reference,
                        ignore_duplicates=False, sam_flag_include=0,
                        sam_flag_exclude=0):
    """Infer library strandedness from known-strand probe genes (RSeQC-style)."""
    targets = coverage_module.bam_index_stats(native_path(bam), reference, counts=False)["targets"]
    chroms = {target["name"] for target in targets}
    regions = _parse_probe_bed(bed, chroms)
    if not regions:
        sys.exit("--strandedness file=%s has no stranded (>=6-column) entries." % bed)
    r = coverage_module.infer_strandedness(
        native_path(bam), regions, min_mapq, True, ignore_duplicates,
        sam_flag_include, sam_flag_exclude, reference_fasta=reference)
    frac, total = r["forward_fraction"], r["total"]
    if total < 200:
        sys.stderr.write("WARNING: only %d independent probe observations; "
                         "strandedness call may be "
                         "unreliable.\n" % total)
    if total == 0:
        call = "none"
    elif frac >= 0.8:
        call = "forward"
    elif frac <= 0.2:
        call = "reverse"
    else:
        call = "none"
    sys.stderr.write("Inferred strandedness: %s (forward-fraction %.3f over %d "
                     "sampled independent observations in %d non-ambiguous probe "
                     "intervals).\n" % (call, frac, total, r.get("sampled_probes", len(regions))))
    return call


_STRANDEDNESS = {
    "none": "none", "unstranded": "none",
    "forward": "forward", "second": "forward", "fr": "forward",
    "reverse": "reverse", "first": "reverse", "rf": "reverse",
}
_COVERAGE_MODES = {
    "coverage-mean": ("mean", "none"),
    "coverage-sum": ("sum", "none"),
    "read-count": ("count", "none"),
    "cpm": ("count", "cpm"),
    "rpkm": ("count", "rpkm"),
    "bpm": ("count", "bpm"),
}
_COLLAPSE = {"none": "none", "5prime": "5prime", "5": "5prime",
             "3prime": "3prime", "3": "3prime", "center": "center"}


def _normalization_metric(value):
    """Validate case-insensitively while retaining the user's spelling."""
    if value.lower() not in _COVERAGE_MODES:
        raise argparse.ArgumentTypeError(
            "choose coverage-mean, coverage-sum, read-count, CPM, RPKM, or BPM")
    return value


def parse_arguments():
    p = argparse.ArgumentParser(
        prog="bamCoverageR",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Native (htslib) BAM -> bigWig coverage.")
    parserCommon.add_version(p, 'bamCoverageR')
    run_options.add_config_option(p)

    req = p.add_argument_group("Required")
    req.add_argument("--bam", "-b", required=True, help="Coordinate-sorted, indexed BAM.")
    req.add_argument("--outFileName", "-o", required=True, help="Output bigWig.")
    p.add_argument_group("Input").add_argument(
        "--referenceFasta", metavar="FILE", default=None,
        help="Reference FASTA for a CRAM, indexed (FILE.fai must exist; "
             "samtools faidx). Coverage decodes no read bases, so a CRAM normally "
             "needs no reference; htslib only needs it for slices that mix "
             "several chromosomes, and otherwise finds it from the CRAM header "
             "(UR/M5 tags, REF_PATH, REF_CACHE). Ignored for BAM/SAM.")

    cov = p.add_argument_group("Coverage")
    cov.add_argument("--binSize", "-bs", type=positive_uint32, default=50,
                     help="Bin size in bp (default 50).")
    run_options.add_processor_option(cov)
    cov.add_argument("--outFileFormat", "-of", choices=["bigwig", "bedgraph"],
                     default="bigwig",
                     help="Output format (default bigwig). For bedgraph, a .gz output "
                          "filename produces gzipped bedGraph.")
    cov.add_argument("--compressionLevel", type=compression_level, default=-1,
                     help="libdeflate level for bigWig blocks: 1 (fast) .. 12 (small, "
                          "slow); -1 = default (6). Lower speeds up the writer; "
                          "decompression/analysis is unaffected.")
    cov.add_argument("--zoomLevels", type=nonnegative_int, default=10,
                     help="bigWig zoom levels for genome-browser overviews (default "
                          "10). Set 0 for analysis-only tracks (e.g. fed to "
                          "computeMatrix): much faster to write and far less memory at "
                          "small bin sizes, since zoom construction re-reads the whole "
                          "track. Browsers show no zoomed-out overview with 0.")

    shape = p.add_argument_group("Read model")
    shape.add_argument("--extendReads", "-e", nargs="?", const=-1,
                       type=extend_reads_value, default=0,
                       help="Extend to the whole fragment, filled solidly. A proper pair "
                            "(or a mate whose partner is missing or filtered out): from "
                            "the forward mate's start to the reverse mate's end, taken "
                            "from the mates' aligned positions (a lone mate: from the MC "
                            "tag, else TLEN); with --countUnit read each mate covers it "
                            "(2), with fragment it counts once. A single-end read: from "
                            "its 5' end by this length (or the inferred median with no "
                            "value), never shorter than its own aligned span. Reads of an "
                            "improper pair (including a pair across the origin of a "
                            "circular chromosome) keep their own aligned bases. There is "
                            "no pair-length limit beyond --maxFragmentLength.")
    shape.add_argument("--skipIntrons", action="store_true",
                       help="With --extendReads: leave each read's own introns (CIGAR "
                            "N) empty, for single reads and both mates of a pair. The "
                            "gap between mates and the extension past a single read's "
                            "end were not observed, so they stay filled.")
    shape.add_argument("--collapse", choices=list(_COLLAPSE), default="none",
                       help="Collapse to a 5'/3' end or centre, taken from the read's "
                            "ends as --edgeGaps sets them. Strandedness-aware: with --strandedness, "
                            "5prime/3prime refer to the transcript, so a read on the "
                            "strand opposite the RNA (e.g. read 1 of a reverse-stranded "
                            "library) uses its own 3' end for 5prime. Without "
                            "--strandedness, each read uses its own 5'/3' end (as "
                            "deepTools --Offset), so a proper pair gives two marks: "
                            "5prime the two fragment ends, 3prime the inner ends of its "
                            "two reads; a fragment then has no 5'/3' end, so --countUnit "
                            "fragment takes only center. With --countUnit read, each "
                            "alignment collapses within its own span (a "
                            "proper-pair mate clipped to its fragment); with "
                            "fragment, a proper pair collapses within its fragment, once, "
                            "and a mate whose partner is missing at its inferred fragment "
                            "end.")
    shape.add_argument("--countUnit", choices=["auto", "read", "fragment"], default=None,
                       help="What counts once. auto (default): fragment with "
                            "--extendReads, --collapse center, or --collapse "
                            "5prime/3prime with --strandedness; otherwise read; always "
                            "read with --filterMode deeptools. read (deepTools behaviour): "
                            "each retained alignment, so the overlap of two mates counts "
                            "2. fragment: each template once, from its primary "
                            "alignments: a proper pair (plain coverage is the union of "
                            "its mates' blocks), an improper pair (its mates' own bases) "
                            "or a single read; CPM/RPKM divide by fragments. In a proper "
                            "pair each mate is clipped at its partner's 5' end (adapter "
                            "read-through of dovetailed or protruding mates, as Picard "
                            "MergeBamAlignment does). A pair with both mates present "
                            "needs no TLEN; a lone mate needs its MC tag or a TLEN. "
                            "Single-end data is the same in both units. The default can "
                            "be set with 'deeptoolsr options --countUnit'.")
    shape.add_argument("--collapsedLength", type=positive_int, default=1,
                       help="Width of the collapsed feature (default 1; only with --collapse).")
    shape.add_argument("--edgeGaps", choices=["include", "deeptools"], default="include",
                       help="Where a read starts and ends when its CIGAR begins or ends "
                            "with a deletion (D) or intron (N): its span, the fragment "
                            "length for --minFragmentLength/--maxFragmentLength and the "
                            "--collapse ends. include (default): from POS to the "
                            "reference end, gaps included, as htslib, bedtools, STAR "
                            "and MACS3. deeptools: as deepTools 3.5.6: |TLEN| as a "
                            "pair's length, M+D+=+X as a single read's, and the first "
                            "and last aligned bases for --collapse. Coverage always "
                            "draws aligned bases only.")

    filt = p.add_argument_group("Filters")
    filt.add_argument("--minMappingQuality", type=uint8_int, default=0)
    filt.add_argument(
        "--samFlagInclude", type=sam_flag_pattern, nargs="+", default=[],
        metavar="FLAGS",
        help="Keep a read only if it matches at least one of the given values. "
             "A value is a comma-separated list of terms that must all hold. A "
             "term is a SAM flag name (PAIRED, PROPER_PAIR, UNMAP, MUNMAP, REVERSE, "
             "MREVERSE, READ1, READ2, SECONDARY, QCFAIL, DUP, SUPPLEMENTARY; any "
             "case) or a number (decimal or 0x hex), meaning all of its bits are "
             "set; prefix a term with ^ to require its bits unset. A single number "
             "works as samtools -f: '--samFlagInclude 3' = 'PAIRED,PROPER_PAIR' = "
             "samtools -f 3. '--samFlagInclude READ1 REVERSE' = samtools --rf 80 "
             "(either bit); '--samFlagInclude ^READ2 ^REVERSE' = samtools -G 144. "
             "'--samFlagInclude READ1,REVERSE READ2,^REVERSE' keeps flags 83 and "
             "163 among proper pairs: the forward-transcript reads of deepTools "
             "--filterRNAstrand forward on a dUTP library. Default: no include filter.")
    filt.add_argument(
        "--samFlagExclude", type=sam_flag_mask, default=0, metavar="FLAGS",
        help="Drop a read that has any of these flag bits (samtools -F). One value: "
             "a number (decimal or 0x hex) or a comma-separated list of flag names "
             "and numbers, combined by bitwise OR: '--samFlagExclude DUP,SECONDARY' "
             "= '--samFlagExclude 0x500' = samtools -F 1280. Default 0.")
    filt.add_argument("--ignoreDuplicates", action="store_true",
                      help="Drop reads with the BAM duplicate flag (0x400), as set by "
                           "samtools markdup or Picard MarkDuplicates; warns when no "
                           "read is marked.")
    filt.add_argument("--minFragmentLength", type=nonnegative_int, default=0,
                      help="Minimum fragment length, inclusive, measured on what the "
                           "file shows: a pair with both mates present, its observed "
                           "length from the forward mate's start to the reverse mate's "
                           "end (after clipping); a mate alone, from its own position, "
                           "its mate's position and the MC tag; otherwise |TLEN|; a "
                           "single-end read, from its position to its reference end "
                           "(deletions and introns included; with --edgeGaps deeptools, "
                           "its M+D+=+X length).")
    filt.add_argument("--maxFragmentLength", type=nonnegative_int, default=0,
                      help="Maximum length by the same rule as --minFragmentLength; "
                           "0 means no upper limit. This is the only pair-length "
                           "limit.")
    filt.add_argument("--filterMode", choices=["primary", "deeptools"], default="primary",
                      help="'primary' (default) excludes secondary+supplementary; "
                           "'deeptools' skips only unmapped (stock behaviour). "
                           "Secondary and supplementary alignments are never paired: "
                           "each is a read of its own. 'deeptools' counts reads "
                           "(--countUnit fragment is an error), because fragments are "
                           "counted from primary alignments only.")
    filt.add_argument("--blackListFileName", "-bl", default=None,
                      help="BED or GTF (plain, gzip or bzip2) of regions whose bins are set to "
                           "zero (coverage-mask), or whose reads or fragments are dropped with "
                           "--filterByOverlap. Strand (column 6): see --featureTouchStrand.")
    filt.add_argument("--whiteListFileName", "-wl", default=None,
                      help="BED or GTF (plain, gzip or bzip2) of regions to keep; coverage "
                           "elsewhere is zeroed (coverage-mask), or only reads or fragments "
                           "touching them are kept with --filterByOverlap.")
    filt.add_argument("--featureTouchStrand", choices=["ignore", "sense", "antisense"],
                      default=None,
                      help="Which black/whitelist entries apply to a fragment, by strand: "
                           "'sense' = entries on the fragment's transcript strand (e.g. a "
                           "+ intron only masks or touches + fragments, removing antisense "
                           "contamination); 'antisense' = entries on the opposite strand; "
                           "'ignore' = position only. Entries without a +/- strand apply "
                           "to both strands. Applies to the bin mask and to "
                           "--filterByOverlap. Default: 'sense' with --strandedness "
                           "forward|reverse, otherwise 'ignore' ('sense'/'antisense' "
                           "need --strandedness).")
    filt.add_argument("--filterByOverlap", action="store_true",
                      help="Keep or drop whole units by whether they *touch* the region "
                           "sets (splice-aware, on aligned blocks, even by one base) "
                           "instead of masking bins: keep only those touching "
                           "--whiteListFileName and/or drop those touching "
                           "--blackListFileName. A proper pair is kept or dropped as a "
                           "whole, by the union of both mates' aligned blocks; every "
                           "other alignment (improper pairs, lone mates, single reads, "
                           "secondary and supplementary alignments) by its own blocks. "
                           "The same in both --countUnit values. E.g. intron BED + "
                           "--whiteListFileName --filterByOverlap = nascent-RNA "
                           "coverage. To filter each read on its own, use samtools "
                           "view -L first.")

    strand = p.add_argument_group("Strand")
    strand.add_argument("--strandedness", default="none",
                        help="Library type: none | forward (=second/fr) | reverse "
                             "(=first/rf, dUTP; Illumina TruSeq Stranded default). "
                             "forward: read1 is sense (featureCounts -s1, salmon ISF, "
                             "HISAT FR). reverse: read2 is sense (featureCounts -s2, "
                             "salmon ISR, HISAT RF). file=BED infers the library "
                             "type from user-supplied stranded genes, from reads "
                             "with MAPQ of at least 10 (or --minMappingQuality).")
    strand.add_argument("--filterRNAstrand", choices=["none", "forward", "reverse", "split"],
                        default="none",
                        help="Output the forward/reverse transcript strand, or 'split' "
                             "to write both in one pass (needs --strandedness).")
    strand.add_argument("--suffix", nargs=2, default=[".plus", ".minus"],
                        metavar=("PLUS", "MINUS"),
                        help="Suffixes for the two --filterRNAstrand split outputs "
                             "(default .plus .minus).")

    norm = p.add_argument_group("Normalization")
    norm.add_argument(
        "--normalizeUsing", default="coverage-mean", type=_normalization_metric,
        help="Output metric: coverage-mean (default; mean per-base depth), "
             "coverage-sum (depth-bases per bin), read-count (reads overlapping "
             "each bin), CPM, RPKM, or BPM. Normalized metrics always use "
             "read counts, in the --countUnit: each retained alignment, or each "
             "fragment.")
    norm.add_argument("--normalizationDenominator", choices=["library", "filtered"],
                      default="library",
                      help="For CPM and RPKM, 'library' (default) uses library size "
                           "from the BAM index (with --countUnit fragment, an exact "
                           "count of fragments: a primary pair with both mates mapped "
                           "counts once), "
                           "independent of filters and shared across strand outputs "
                           "(the correct, comparable normalization). 'filtered': "
                           "post-filter read (or fragment) count, counting only those "
                           "that put at least one base on the track after the "
                           "blacklist and whitelist masks (legacy, strand-dependent). "
                           "BPM instead uses its pooled placed-bin sum.")
    norm.add_argument("--exactScaling", action="store_true",
                      help="For CPM and RPKM with the library denominator, count the "
                           "library exactly (primary reads) instead of using index stats.")
    norm.add_argument("--scaleFactor", type=float32_finite, default=1.0)
    norm.add_argument("--scaleFactorMinus", type=float32_finite, default=1.0,
                      help="With --filterRNAstrand split, apply this additional scale "
                           "factor to the minus (reverse) track on top of --scaleFactor "
                           "(e.g. -1 to flip it below the axis; default 1).")
    norm.add_argument("--ignoreForNormalization", "-ignore", nargs="+", default=None,
                      metavar="CHROM", help="For CPM, RPKM, and BPM, chromosomes to "
                      "exclude from the denominator.")
    return p


@concise_cli_errors("bamCoverageR")
def main(args=None):
    parser = parse_arguments()
    raw_args = list(args) if args is not None else sys.argv[1:]
    args = parser.parse_args(raw_args)
    supplied = specified_options(raw_args)

    validate_compatibility_rules(parser, args, supplied, [
        CompatibilityRule(
            lambda ns, _opts: ns.extendReads != 0 and ns.collapse != 'none',
            '--extendReads and --collapse cannot be used together'),
        CompatibilityRule(
            lambda ns, _opts: ns.skipIntrons and ns.extendReads == 0,
            '--skipIntrons requires --extendReads'),
        CompatibilityRule(
            lambda ns, opts: ns.collapse == 'none' and
            option_was_supplied(opts, '--collapsedLength'),
            '--collapsedLength is unused without --collapse', 'warning'),
        CompatibilityRule(
            lambda ns, opts: ns.filterRNAstrand != 'split' and
            option_was_supplied(opts, '--scaleFactorMinus'),
            '--scaleFactorMinus is unused unless --filterRNAstrand split',
            'warning'),
        CompatibilityRule(
            lambda ns, opts: ns.filterRNAstrand != 'split' and
            option_was_supplied(opts, '--suffix'),
            '--suffix is unused unless --filterRNAstrand split', 'warning'),
        CompatibilityRule(
            lambda ns, opts: ns.normalizeUsing.lower() not in ('cpm', 'rpkm') and
            option_was_supplied(opts, '--normalizationDenominator'),
            '--normalizationDenominator is unused unless --normalizeUsing is CPM or RPKM',
            'warning'),
        CompatibilityRule(
            lambda ns, opts: ns.normalizeUsing.lower() not in ('cpm', 'rpkm') and
            option_was_supplied(opts, '--exactScaling'),
            '--exactScaling is unused unless --normalizeUsing is CPM or RPKM',
            'warning'),
        CompatibilityRule(
            lambda ns, opts: ns.normalizeUsing.lower() in ('cpm', 'rpkm') and
            ns.normalizationDenominator == 'filtered' and
            option_was_supplied(opts, '--exactScaling'),
            '--exactScaling is redundant with --normalizationDenominator filtered',
            'warning'),
        CompatibilityRule(
            lambda ns, opts: ns.normalizeUsing.lower() not in ('cpm', 'rpkm', 'bpm') and
            option_was_supplied(opts, '--ignoreForNormalization', '-ignore'),
            '--ignoreForNormalization is unused for unnormalized coverage metrics',
            'warning'),
        CompatibilityRule(
            lambda ns, opts: option_was_supplied(opts, '--referenceFasta') and
            not _is_cram(ns.bam),
            '--referenceFasta is unused for BAM/SAM input', 'warning'),
    ])
    if not _is_cram(args.bam):
        args.referenceFasta = None
    reference = native_path(args.referenceFasta) if args.referenceFasta else ''
    if args.referenceFasta and not os.path.isfile(args.referenceFasta + '.fai'):
        parser.error('--referenceFasta needs an index: %s.fai not found '
                     '(samtools faidx)' % args.referenceFasta)

    range_error = min_max_error(
        args.minFragmentLength,
        args.maxFragmentLength if args.maxFragmentLength > 0 else None,
        "--minFragmentLength", "--maxFragmentLength")
    if range_error:
        parser.error(range_error)

    # Resolve every output before reading data or loading the native backend.
    out_forward = args.outFileName
    out_reverse = ""
    if args.filterRNAstrand == "split":
        if any(not suffix.strip() for suffix in args.suffix):
            parser.error("--suffix values must not be empty")
        out_forward = _insert_suffix(args.outFileName, args.suffix[0])
        out_reverse = _insert_suffix(args.outFileName, args.suffix[1])
    annotation_inputs = [args.blackListFileName, args.whiteListFileName,
                         from_native_path(_coverage.resolve_bam_index_path(
                             native_path(args.bam)))]
    if args.referenceFasta:
        annotation_inputs += [args.referenceFasta, args.referenceFasta + '.fai']
    if args.strandedness.lower().startswith("file="):
        annotation_inputs.append(args.strandedness[5:])
    try:
        validate_input_output_paths(args.bam.split('##idx##') + annotation_inputs,
                                    [out_forward, out_reverse])
    except ValueError as error:
        parser.error(str(error))

    # --- translate options ---
    if args.strandedness.lower().startswith("file="):
        # Multimappers (MAPQ < 10, e.g. rRNA reads on ORFs inside a repeat)
        # never decide the library type; the tracks still count them.
        strandedness = _infer_strandedness(args.bam, args.strandedness[5:],
                                           max(args.minMappingQuality, 10), _coverage, reference,
                                           args.ignoreDuplicates,
                                           args.samFlagInclude,
                                           args.samFlagExclude)
    else:
        strandedness = _STRANDEDNESS.get(args.strandedness.lower())
    if strandedness is None:
        sys.exit("--strandedness must be none|forward|reverse|file=BED "
                 "(aliases first/second/fr/rf).")

    coverage_mode = _COVERAGE_MODES.get(args.normalizeUsing.lower())
    if coverage_mode is None:  # parser validation is repeated for programmatic safety
        sys.exit("--normalizeUsing must be coverage-mean|coverage-sum|read-count|"
                 "CPM|RPKM|BPM.")
    aggregation, normalization = coverage_mode

    if args.filterRNAstrand in ("forward", "reverse", "split") and strandedness == "none":
        sys.exit("--filterRNAstrand %s needs --strandedness forward|reverse."
                 % args.filterRNAstrand)

    if args.filterByOverlap and not (args.blackListFileName or args.whiteListFileName):
        sys.exit("--filterByOverlap needs --whiteListFileName and/or --blackListFileName.")
    touch_strand = args.featureTouchStrand
    if touch_strand is None:
        touch_strand = "ignore" if strandedness == "none" else "sense"
    elif touch_strand != "ignore" and strandedness == "none":
        sys.exit("--featureTouchStrand needs --strandedness forward|reverse.")

    resolved_options = run_options.resolve_run_options(args)
    threads = resolved_options.threads

    count_unit = resolved_options.count_unit
    two_ends = False
    collapse = _COLLAPSE[args.collapse]
    # Unstranded, a fragment has two ends and no 5'/3' end; each read has its own.
    end_needs_reads = collapse in ('5prime', '3prime') and strandedness == 'none'
    if args.filterMode == 'deeptools':
        if count_unit == 'fragment':
            sys.exit("--filterMode deeptools counts reads: use --countUnit read or auto "
                     "(fragments are counted from primary alignments only).")
        count_unit = 'read'
    elif count_unit == 'auto':
        # Counting reads for an unstranded end gives a paired BAM two marks per fragment.
        two_ends = end_needs_reads
        count_unit = ('fragment' if (args.extendReads or collapse != 'none')
                      and not end_needs_reads else 'read')
    elif count_unit == 'fragment' and end_needs_reads:
        given = ("--countUnit fragment" if args.countUnit else
                 "the stored default 'deeptoolsr options --countUnit fragment'")
        sys.exit("--collapse %s with %s needs --strandedness forward|reverse: an "
                 "unstranded fragment has no %s end. Use --countUnit read (each read's "
                 "own end) or --collapse center." % (collapse, given, collapse[0] + "'"))

    # extendReads: -1 sentinel (flag with no value) -> infer median fragment length.
    extend_reads = args.extendReads
    if extend_reads == -1:
        extend_reads = int(_estimate_fragment_length(args.bam, _coverage, reference, threads))

    blacklist = whitelist = None
    resolved_ignore = args.ignoreForNormalization
    if (args.blackListFileName or args.whiteListFileName or
            args.ignoreForNormalization):
        chroms = {t["name"] for t in
                  _coverage.bam_index_stats(native_path(args.bam), reference,
                                            counts=False)["targets"]}
        if args.blackListFileName:
            blacklist = _parse_blacklist(args.blackListFileName, chroms)
        if args.whiteListFileName:
            whitelist = _parse_blacklist(args.whiteListFileName, chroms)
            if not whitelist:
                sys.exit("whitelist {} has no intervals".format(
                    args.whiteListFileName))
        if args.ignoreForNormalization:
            resolved_ignore = []
            unresolved = []
            for name in args.ignoreForNormalization:
                resolved = _resolve_bam_chromosome(name, chroms)
                if resolved is None:
                    unresolved.append(name)
                elif resolved not in resolved_ignore:
                    resolved_ignore.append(resolved)
            _warn_unresolved_chromosomes(
                '--ignoreForNormalization', unresolved)

    out_format = args.outFileFormat
    if out_format == "bedgraph" and args.outFileName.endswith(".gz"):
        out_format = "bedgraph.gz"

    # Produce every split artifact successfully before replacing any destination.
    with OutputSet() as outputs:
        temp_forward = outputs.stage(out_forward, '.coverage.tmp')
        temp_reverse = ''
        if args.filterRNAstrand == "split":
            temp_reverse = outputs.stage(out_reverse, '.coverage.tmp')
        result = _coverage.bam_coverage_bigwig(
            native_path(args.bam), native_path(temp_forward),
            native_path(temp_reverse) if temp_reverse else '', out_format,
            bin_size=args.binSize,
            aggregation=aggregation,
            min_mapping_quality=args.minMappingQuality,
            sam_flag_include=args.samFlagInclude,
            sam_flag_exclude=args.samFlagExclude,
            filter_mode=args.filterMode,
            ignore_duplicates=args.ignoreDuplicates,
            min_fragment_length=args.minFragmentLength,
            max_fragment_length=args.maxFragmentLength,
            extend_reads=extend_reads,
            skip_introns=args.skipIntrons,
            strandedness=strandedness,
            filter_rna_strand=args.filterRNAstrand,
            collapse=collapse,
            collapsed_length=args.collapsedLength,
            edge_gaps=args.edgeGaps,
            count_unit=count_unit,
            blacklist=blacklist,
            whitelist=whitelist,
            threads=threads,
            normalization=normalization,
            normalization_denominator=args.normalizationDenominator,
            exact_scaling=args.exactScaling,
            scale_factor=args.scaleFactor,
            scale_factor_minus=args.scaleFactorMinus,
            ignore_for_normalization=resolved_ignore,
            max_zooms=args.zoomLevels,
            compression_level=args.compressionLevel,
            filter_by_overlap=args.filterByOverlap,
            feature_touch_strand=touch_strand,
            reference_fasta=reference)

    if two_ends and result["paired"]:
        sys.stderr.write(
            "WARNING: --collapse {0} without --strandedness counts reads: each read marks "
            "its own {1} end, as deepTools --Offset. A pair gives two marks (5prime: both "
            "ends of its fragment; 3prime: the inner ends of its two reads), and CPM and "
            "RPKM count both reads. Set --strandedness to mark one "
            "end per fragment, or choose --countUnit read\n".format(collapse, collapse[0] + "'"))
    if result["lists_emptied"]:
        lists = " and ".join(
            "{} {}".format(option, path) for option, path in (
                ("--blackListFileName", args.blackListFileName),
                ("--whiteListFileName", args.whiteListFileName)) if path)
        sys.stderr.write(
            "WARNING: the output is all zero: {} removed all coverage; "
            "check chromosome names and coordinates\n".format(lists))
    if args.filterRNAstrand == "split":
        sys.stderr.write("Wrote %s and %s\n" % (out_forward, out_reverse))
    else:
        sys.stderr.write("Wrote %s\n" % out_forward)


if __name__ == "__main__":
    main()
