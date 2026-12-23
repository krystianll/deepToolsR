"""Per-base interpretation of the bamCoverageR guide for tiny synthetic BAMs."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import product
import re
from statistics import median

import numpy as np

from tests.helpers.coverage import record


LENGTHS = (323, 151)
IGNORED_TID = 1  # chr2, the chromosome the command line gives to --ignoreForNormalization


def mate_cigar(read):
    """The MC tag; None when absent or "*" (the mate's CIGAR is unknown)."""
    return read.get_tag("MC") if read.has_tag("MC") and read.get_tag("MC") != "*" else None


def single(name, start, flag=0, **kwargs):
    return record(name, start, -1, flag, 0, mtid=-1, **kwargs)


def pair(name, left=20, right=44, *, flags=(99, 147), cigars=(((0, 9),), ((0, 9),)),
         tlen=None, extra=0, mapq=60, tid=0, cross_chrom=False, group=None):
    if tlen is None:
        tlen = right + sum(n for op, n in cigars[1] if op in (0, 2, 3, 7, 8)) - left
    return [
        record(name, left, right, flags[0] | extra, tlen, tid=tid,
               mtid=tid + int(cross_chrom), mapq=mapq, cigar=cigars[0], group=group),
        record(name, right, left, flags[1], -tlen, tid=tid + int(cross_chrom),
               mtid=tid, cigar=cigars[1], group=group),
    ]


def read_types():
    """Each type is isolated from the others, with common list coordinates."""
    mixed = ((5, 2), (4, 3), (0, 5), (1, 2), (7, 3), (6, 1), (8, 2),
             (2, 4), (0, 5), (3, 10), (0, 6), (4, 2), (5, 1))
    kinds = {
        "single-forward": [single("s", 20, cigar=((0, 9),))],
        "single-reverse": [single("s", 44, 16, cigar=((0, 9),))],
        "fr-read1-left": pair("p"),
        "fr-read2-left": pair("p", flags=(163, 83)),
        "overlapping": pair("p", right=26),
        "equal-pos": pair("p", right=20),
        "contained": pair("p", right=34, cigars=(((0, 43),), ((0, 9),))),
        "dovetail-reverse-left": pair("p", 24, 14, tlen=-33,
                                      cigars=(((0, 13),), ((0, 33),))),
        "dovetail-five-to-five-tlen": pair("p", 24, 14, tlen=23,
                                           cigars=(((0, 13),), ((0, 33),))),
        "dovetail-beyond-4x": pair("p", 34, 12, tlen=97,
                                   cigars=(((0, 105),), ((0, 119),))),
        "inward-beyond-4x": pair("p", right=138),
        "inward-beyond-max": pair("p", right=194),
        "improper-ff": pair("p", flags=(67, 131)),
        "improper-rr": pair("p", flags=(115, 179)),
        "improper-outward": pair("p", 44, 20, tlen=-33),
        "improper-bit-clear": pair("p", flags=(97, 145)),
        "improper-zero-tlen": pair("p", tlen=0),
        "improper-cross-chrom": pair("p", cross_chrom=True),
        "missing-forward-mate": pair("p")[1:],
        "missing-reverse-mate": pair("p")[:1],
        "mate-unmapped": [record("p", 20, 20, 73, 0, cigar=((0, 9),)),
                          record("p", 20, 20, 133, 0, cigar=())],
        "one-duplicate": pair("p", extra=1024),
        "one-qcfail": pair("p", extra=512),
        "one-low-mapq": pair("p", mapq=5),
        "mixed-cigar-forward": [single("s", 20, cigar=mixed)],
        "mixed-cigar-reverse": [single("s", 44, 16, cigar=mixed)],
        "terminal-intron": [single("s", 20, cigar=((0, 9), (3, 8))),
                            single("r", 65, 16, cigar=((3, 8), (0, 9)))],
        "terminal-deletion": [single("s", 20, cigar=((0, 9), (2, 5))),
                              single("r", 65, 16, cigar=((2, 5), (0, 9)))],
        "spliced-pair": pair("p", right=58, cigars=(((0, 5), (3, 12), (0, 6)), ((0, 9),))),
        "chromosome-edges": [single("first", 0, 16, cigar=((0, 9),)),
                             single("last", LENGTHS[0] - 9, cigar=((0, 9),)),
                             single("second", LENGTHS[1] - 9, tid=1, cigar=((0, 9),))],
    }
    for kind, flag in (("secondary", 256), ("supplementary", 2048)):
        kinds[f"{kind}-with-mate-fields"] = pair("p") + [
            record("p", 22, 44, 99 | flag, 33, cigar=((0, 9),))]
    # Read filters can hide either mate. For reverse-left records, the outer
    # TLEN alone need not distinguish an outward pair from a dovetail.
    for kind in ("dovetail-reverse-left", "dovetail-five-to-five-tlen",
                 "dovetail-beyond-4x", "improper-outward"):
        forward, reverse = kinds[kind]
        forward.set_tag("MC", reverse.cigarstring)
        reverse.set_tag("MC", forward.cigarstring)
    return kinds


def controls():
    """Both transcript strands survive every grid filter on both chromosomes."""
    cigar = ((0, 17),)
    return (pair("plus", 208, 230, cigars=(cigar, cigar))
            + pair("minus", 260, 282, flags=(163, 83), cigars=(cigar, cigar))
            + pair("c2plus", 80, 90, tid=1, cigars=(cigar, cigar))
            + pair("c2minus", 110, 120, tid=1, flags=(163, 83), cigars=(cigar, cigar)))


def edge_gap_types():
    """Reads whose CIGAR begins or ends with D or N (--edgeGaps).

    A gap at a read's outer end is part of its span (POS .. reference end):
    the pair spans 20..57 (37), its aligned bases 23..53 (30), and its written
    TLEN (33) differs from both, as deepTools's length uses it."""
    edges = ((2, 3), (0, 9)), ((0, 9), (2, 4))
    deletion_pair = pair("p", cigars=edges, tlen=33)
    deletion_pair[0].set_tag("MC", "9M4D")
    deletion_pair[1].set_tag("MC", "3D9M")
    return {
        "edge-deletion-pair": deletion_pair,
        "edge-deletion-lone-reverse": deletion_pair[1:],
        "edge-deletion-singles": [single("f", 20, cigar=edges[0]),
                                  single("r", 44, 16, cigar=edges[1])],
        "edge-intron-singles": [single("f", 20, cigar=((3, 3), (0, 9))),
                                single("r", 44, 16, cigar=((0, 9), (3, 4)))],
    }


def boundary_types():
    nine = ((0, 9),)
    empty = ((1, 9),)
    terminal = pair("p", cigars=(((2, 2), (0, 7)), ((0, 9), (2, 4))), tlen=37)
    overstated = pair("p", tlen=43)
    zero = pair("p")
    zero[1].template_length = 0
    grouped = (pair("p", right=26, cigars=(((0, 15),), nine), group="A", mapq=5)
               + pair("p", right=26, cigars=(((0, 15),), nine), group="B"))
    grouped[3].mapping_quality = 5
    low_reverse = pair("p")
    low_reverse[1].mapping_quality = 5
    mc_reverse = pair("p", tlen=43)[1]
    mc_forward = pair("p", tlen=43)[0]
    mc_forward.set_tag("MC", "7M4N2M")
    mc_reverse.set_tag("MC", "2D7M")
    no_mc_forward = pair("p", tlen=43)[0]
    mc_filtered = pair("p", cigars=(nine, ((4, 3), (0, 9), (4, 5))), tlen=41)
    mc_filtered[0].set_tag("MC", "3S9M5S")
    mc_filtered[1].mapping_quality = 5
    zero_with_mc = pair("p", tlen=0)[0]
    zero_with_mc.set_tag("MC", "9M")
    unknown_mc = pair("p", 0, 12, tlen=21)[0]
    unknown_mc.set_tag("MC", "*")
    alternatives = pair("p") + [record("p", 24, 44, 99 | 2048, 33, cigar=nine),
                                record("p", 64, 44, 99 | 256, 33, cigar=nine)]
    dovetail = pair("p", 24, 14, tlen=16, cigars=(((0, 23),), ((0, 26),)))
    return edge_gap_types() | {
        "unnumbered-mates": pair("p", flags=(35, 19)),
        "reused-name-read-groups": grouped,
        "one-proper-bit": pair("p", flags=(99, 145)),
        "one-nonzero-tlen": zero,
        "empty-alignment": [single("empty", 44, cigar=empty), single("control", 100)],
        "empty-inward-mate": pair("p", cigars=(nine, empty), tlen=33),
        "empty-dovetail-mate": pair("p", 24, 14, cigars=(nine, empty), tlen=23),
        "intron-with-aligned-mate": (
            pair("p", right=30,
                 cigars=(((0, 5), (3, 15), (0, 5)), ((0, 8), (3, 4), (0, 3))))
            + [single("control", 100)]),
        "dovetail-terminal-intron": pair(
            "p", 24, 14, tlen=23, cigars=(((0, 13),), ((0, 17), (3, 16)))),
        "pair-at-max-length": pair("p", right=91),
        "pair-above-max-length": pair("p", right=92),
        "rna-long-gap": pair("p", right=188, cigars=(((0, 8), (3, 30), (0, 8)), nine)),
        "mapq-at-limit": pair("p", mapq=30),
        "one-low-mapq-reverse": low_reverse,
        "isolated-secondary": pair("p") + [record("p", 34, 44, 99 | 256, 33, cigar=nine)],
        "isolated-supplementary": pair("p") + [record("p", 34, 44, 99 | 2048, 33, cigar=nine)],
        "nonprimary-template": alternatives + [single("s", 100)],
        "nonprimary-only-bin": alternatives[:3],
        "lone-forward-mc": [mc_forward],
        "lone-forward-tlen": [no_mc_forward],
        "lone-reverse-mc": [mc_reverse],
        "read-filtered-mate-mc": mc_filtered,
        "zero-tlen-with-mc": [zero_with_mc],
        "lone-forward-unknown-mc": [unknown_mc],
        "dovetail-both-overhangs": dovetail + [single("s", 100)],
        # The same mates as secondary alignments: never paired, so never clipped.
        "nonprimary-dovetail": pair("p", 24, 14, tlen=16, flags=(99 | 256, 147 | 256),
                                    cigars=(((0, 23),), ((0, 26),))) + [single("s", 100)],
        "dovetail-spliced-touch": pair(
            "p", 24, 14, tlen=16, cigars=(((0, 23),), ((0, 12), (3, 8), (0, 6)))),
        "contained-bwa-tlen": pair("p", right=34, cigars=(((0, 43),), nine), tlen=23),
        "protruding-bowtie2-tlen": pair(
            "p", right=34, tlen=29, cigars=(((4, 3), (0, 26)), ((0, 9), (4, 3)))),
        "zero-tlen-length-at-limits": [
            single("s", 20, cigar=((0, 5), (2, 4), (3, 12), (1, 2), (0, 3)))],
        "bare-unpaired": [single("short", 20, cigar=nine), single("long", 100, cigar=((0, 19),))],
        # The dovetail moves the two-template median from 33 to 28, visible on chr2.
        "bare-dovetail-median": (
            pair("p", 24, 14, tlen=23, cigars=(((0, 13),), ((0, 33),)))
            + pair("control") + [single("short", 20, tid=1, cigar=nine)]),
        "terminal-pair-deletions": terminal,
        "leading-deletion-lone-forward": terminal[:1],
        "trailing-deletion-lone-reverse": terminal[1:],
        "observed-lone-dovetail": pair("p", 24, 14, tlen=-33,
                                       cigars=(((0, 13),), ((0, 33),)))[1:],
        "overstated-tlen": overstated,
        "overstated-tlen-lone": overstated[:1],
        "both-touch-strands": pair("plus") + pair("minus", flags=(163, 83)),
        "even-center": [single("s", 20), single("control", 100, cigar=nine)],
        "last-partial-bin": [single("last", LENGTHS[0] - 9, cigar=nine)],
        "multiple-blocks-one-bin": [single("s", 21, cigar=((0, 2), (3, 1), (0, 2)))],
        "one-transcript-strand": pair("p"),
        "inferred-reverse-strand": pair("p"),
        "circular-origin": pair("p", LENGTHS[0] - 9, 0, tlen=18),
        "cross-chrom-zero-tlen": pair("p", flags=(97, 145), tlen=0, cross_chrom=True),
        "improper-overlapping-with-control": (
            pair("p", right=24, flags=(67, 131)) + [single("control", 100)]),
        "improper-cross-chrom-with-control": (
            pair("p", cross_chrom=True) + [single("control", 100)]),
        "mate-in-blacklist": pair("p") + [single("control", 100)],
    }


@dataclass(frozen=True)
class Options:
    count_unit: str = "auto"
    extend: int | str = 0
    skip_introns: bool = False
    collapse: str = "none"
    collapsed_length: int = 1
    edge_gaps: str = "include"
    filter_mode: str = "primary"
    mapq: int = 0
    include: tuple = ()
    exclude: int = 0
    duplicates: bool = False
    min_length: int = 0
    max_length: int = 0
    lists: str = "none"
    overlap: bool = False
    touch: str | None = None
    strandedness: str = "none"
    rna: str = "none"
    bin_size: int = 1
    metric: str = "coverage-mean"
    denominator: str = "library"
    exact: bool = False
    ignore: bool = False
    scale: float = 1
    minus_scale: float = 1

    @property
    def fragments(self):
        if self.filter_mode == "deeptools":
            if self.count_unit == "fragment":
                raise ValueError("deeptools filter mode requires read counting")
            return False
        # Unstranded, a fragment has two ends and no 5'/3' end; each read has its own.
        end_needs_reads = self.collapse in ("5prime", "3prime") and self.library_strand == "none"
        if self.count_unit == "fragment" and end_needs_reads:
            raise ValueError("an unstranded fragment has no 5'/3' end")
        return self.count_unit == "fragment" or (
            self.count_unit == "auto" and (bool(self.extend) or self.collapse != "none")
            and not end_needs_reads)

    @property
    def library_strand(self):
        return {"first": "reverse", "rf": "reverse", "second": "forward",
                "fr": "forward"}.get(self.strandedness.lower(), self.strandedness.lower())

    @property
    def touch_mode(self):
        return self.touch or ("ignore" if self.library_strand == "none" else "sense")


@dataclass(frozen=True)
class NormalizationError:
    metric: str


# BED intervals, by chromosome index. A dot denotes a feature on either strand.
BLACK = {0: [(0, 31, "+"), (60, 67, "-"), (146, 150, ".")], 1: [(49, 56, ".")]}
WHITE = {0: [(23, 26, "+"), (44, 55, "-"), (68, 93, "."), (200, LENGTHS[0], ".")],
         1: [(42, 47, "."), (75, LENGTHS[1], ".")]}
LISTS = {
    "none": (None, None),
    "black": (BLACK, None),
    "white": (None, WHITE),
    "both": (BLACK, WHITE),
    "gap-white": (None, {0: [(34, 39, "."), (200, LENGTHS[0], ".")], 1: WHITE[1]}),
    "collapse-black": ({0: [(20, 21, ".")]}, None),
    "center-black": ({0: [(25, 26, ".")]}, None),
    "one-mate-white": (None, {0: [(24, 25, ".")]}),
    "alternative-only-white": (None, {0: [(34, 43, ".")]}),
    "primary-only-white": (None, {0: [(44, 53, ".")]}),
    "dovetail-overhang-white": (None, {0: [(17, 18, "."), (43, 44, "."), (100, 110, ".")]}),
    "dovetail-overhang-black": ({0: [(17, 18, "."), (43, 44, ".")]}, None),
    "dovetail-one-mate-white": (None, {0: [(29, 30, ".")]}),
    "intron-white": (None, {0: [(31, 32, "."), (100, 110, ".")]}),
    "opposite-black": ({0: [(20, 29, "-")]}, None),
    "bed3-black": ({0: [(20, 29, ".")]}, None),
    "unstranded-bed6-black": ({0: [(20, 29, "?")]}, None),
    "last-bin-black": ({0: [(LENGTHS[0], LENGTHS[0] + 7, ".")]}, None),
    "last-base-black": ({0: [(LENGTHS[0] - 1, LENGTHS[0] + 7, ".")]}, None),
    "all-black": ({0: [(0, LENGTHS[0], ".")]}, None),
}


@dataclass(eq=False)
class Alignment:
    read: object
    bases: set
    introns: set
    length: int
    query_length: int

    @classmethod
    def from_sam(cls, read):
        pos = read.reference_start
        bases, introns, length, query_length = set(), set(), 0, 0
        for op, n in read.cigartuples or ():
            if op in (0, 1, 4, 7, 8):
                query_length += n
            if op in (0, 7, 8):
                bases.update(range(pos, pos + n))
            if op == 3:
                introns.update(range(pos, pos + n))
                pos += n
            elif op in (0, 2, 7, 8):
                pos += n
                length += n
        return cls(read, bases, introns, length, query_length)

    @property
    def primary(self):
        return not (self.read.is_secondary or self.read.is_supplementary)

    def strand(self, library):
        reverse = self.read.is_reverse
        if library != "none":
            reverse ^= self.read.is_read2  # read 2 flips, also without its mate
            reverse ^= library == "reverse"
        return "-" if reverse else "+"


def passes(aln, options):
    """Step-1 record filters; the fragment-length limits come later (fits_length)."""
    r = aln.read
    return (
        not r.is_unmapped
        and (aln.primary or options.filter_mode == "deeptools")
        and not (r.flag & options.exclude)
        and not (options.duplicates and r.is_duplicate)
        and (not options.include or any(
            r.flag & yes == yes and not r.flag & no for yes, no in options.include))
        and r.mapping_quality >= options.mapq
    )


def evidence_length(aln, mate, options):
    """Fragment length for --min/maxFragmentLength.

    include: a proper pair's span (forward POS .. reverse reference end), a
    lone mate's MC-based span, else |TLEN|, else the read's own span (internal
    and edge D/N count). deeptools (getTLen): |TLEN|, else M+D+=+X."""
    if options.edge_gaps == "deeptools":
        return abs(aln.read.template_length) or aln.length
    span = pair_shape(aln, mate)
    if span is not None and (mate is not None or mate_cigar(aln.read)):
        return span[1] - span[0]
    read = aln.read
    return abs(read.template_length) or read.reference_end - read.reference_start


def fits_length(length, options):
    return length >= options.min_length and (not options.max_length or length <= options.max_length)


def proper_metadata(aln, *, needs_tlen):
    # TLEN only matters when it is the sole evidence of the partner's end: a
    # lone mate without MC. Observed mates (or MC) give the geometry.
    r = aln.read
    return (r.is_paired and r.is_proper_pair and not r.mate_is_unmapped
            and (not needs_tlen or r.template_length != 0)
            and r.reference_id == r.next_reference_id
            and r.is_reverse != r.mate_is_reverse)


def pair_shape(aln, mate, *, aligned=False):
    """The half-open fragment span, or None for an alignment treated on its own.

    A read spans POS .. reference end (POS plus every M/=/X/D/N length), so a
    fragment runs from the forward mate's POS to the reverse mate's reference
    end. With ``aligned`` the ends are the forward mate's first and the reverse
    mate's last aligned base instead (the --collapse ends)."""
    r = aln.read
    lone_without_mc = mate is None and mate_cigar(r) is None
    if not proper_metadata(aln, needs_tlen=lone_without_mc) or not aln.bases:
        return None

    def ends(a):
        if aligned:
            return min(a.bases), max(a.bases) + 1
        return a.read.reference_start, a.read.reference_end

    if mate is not None:
        if not proper_metadata(mate, needs_tlen=False) or not mate.bases:
            return None
        fwd, rev = (mate, aln) if r.is_reverse else (aln, mate)
        span = ends(fwd)[0], ends(rev)[1]
    else:
        here, there = r.reference_start, r.next_reference_start
        if mate_cigar(r):
            pos, first, last = there, None, None
            for length, op in re.findall(r"(\d+)([MIDNSHP=X])", mate_cigar(r)):
                end = pos + int(length)
                if op in "M=X":
                    first = pos if first is None else first
                    last = end
                if op in "MDN=X":
                    pos = end
            if first is None:
                return None
            if not aligned:
                first, last = there, pos
        else:
            # Mate POS gives the forward end. For an absent reverse mate
            # without MC, treat |TLEN| as the outer reference span.
            first, last = there, min(here, there) + abs(r.template_length)
            if not r.is_reverse and last <= there:
                return None
        span = (first, ends(aln)[1]) if r.is_reverse else (ends(aln)[0], last)
    return span if span[0] < span[1] else None


def template_key(read):
    return read.query_name, read.get_tag("RG") if read.has_tag("RG") else None


def primary_mates(alignments):
    """Find reciprocal primary mates, including present mates of improper pairs."""
    def reciprocal(read, mate):
        ends = read.flag & 192, mate.flag & 192
        return (read.is_paired and mate.is_paired
                and ends in ((64, 128), (128, 64), (0, 0))
                and read.is_reverse == mate.mate_is_reverse
                and mate.is_reverse == read.mate_is_reverse
                and (mate.reference_id, mate.reference_start)
                == (read.next_reference_id, read.next_reference_start)
                and (mate.next_reference_id, mate.next_reference_start)
                == (read.reference_id, read.reference_start))

    by_name = defaultdict(list)
    for aln in alignments:
        if aln.primary:
            by_name[template_key(aln.read)].append(aln)
    return {a: m for a in alignments
            for m in by_name.get(template_key(a.read), ())
            if a is not m and not a.read.mate_is_unmapped and reciprocal(a.read, m.read)}


def templates(alignments, mates):
    seen = set()
    for aln in alignments:
        if aln in seen or not aln.primary:
            continue
        mate = mates.get(aln)
        span = pair_shape(aln, mate)
        if mate is not None:
            seen.add(mate)
            yield (aln, mate), span
        else:
            yield (aln,), span


def clipped(aln, span):
    """Clip each mate of a proper pair at its partner's 5' end (Picard's rule):
    bases outside the fragment span are adapter read-through, whatever the
    start order (dovetails and protruding mates alike)."""
    if span is not None:
        return replace(aln, bases={pos for pos in aln.bases if span[0] <= pos < span[1]})
    return aln


def union(alignments, field="bases"):
    return set().union(*(getattr(aln, field) for aln in alignments))


def shape(unit, span, strand, options, introns, aligned_span=None):
    bases = union(unit)
    if not bases:
        return bases
    start, end = min(bases), max(bases) + 1
    if options.collapse != "none":
        use_fragment = options.fragments and span is not None
        if options.edge_gaps == "include":
            # A read spans POS .. reference end, clipped to its fragment.
            read = unit[0].read
            start, end = read.reference_start, read.reference_end
            if span is not None:
                start, end = (span if use_fragment
                              else (max(start, span[0]), min(end, span[1])))
        elif use_fragment and aligned_span is not None:
            start, end = aligned_span
        width = options.collapsed_length
        if options.collapse == "center":
            start_at = (start + end) // 2 - width // 2
        elif (options.collapse == "5prime") == (strand == "+"):
            start_at = start
        else:
            start_at = end - width
        return set(range(max(start, start_at), min(end, start_at + width)))
    if not options.extend or (span is None and unit[0].read.is_paired):
        return bases
    read = unit[0].read
    if span is not None:
        start, end = span
    elif read.is_reverse:
        end = read.reference_end
        start = min(read.reference_start, end - options.extend)
    else:
        start = read.reference_start
        end = max(read.reference_end, start + options.extend)
    extended = set(range(start, end))
    return extended - introns if options.skip_introns else extended


def listed(regions, tid, length, strand, options, *, mask):
    if regions is None:
        return None
    opposite = {"+": "-", "-": "+"}[strand]
    wanted = opposite if options.touch_mode == "antisense" else strand
    return {
        pos // (options.bin_size if mask else 1)
        for start, end, feature in regions.get(tid, ())
        if feature not in ("+", "-") or options.touch_mode == "ignore" or feature == wanted
        for pos in range(start, min(end, length))
    }


def placed_units(alignments, options, lengths, *, fragments):
    """Yield one mapping of (chromosome, strand) to covered bases per unit."""
    mask = not options.overlap
    library = options.library_strand
    masks = {}
    for tid, strand in product(range(len(lengths)), ("+", "-")):
        masks[tid, strand] = [
            listed(regions, tid, lengths[tid], strand, options, mask=mask)
            for regions in LISTS[options.lists]
        ]

    def keep(key, positions):
        black, white = masks[key]
        return ((white is None or bool(positions & white))
                and (black is None or not positions & black))

    def retained_bins(key, positions):
        bins = {p // options.bin_size for p in positions if 0 <= p < lengths[key[0]]}
        black, white = masks[key]
        return (bins if white is None else bins & white) - (black or set())

    def admitted(key, bases):
        return retained_bins(key, bases) if mask else keep(key, bases)

    def on_track(key, covered):
        bins = retained_bins(key, covered) if mask else None
        return {p for p in covered if 0 <= p < lengths[key[0]]
                and (bins is None or p // options.bin_size in bins)}

    eligible = [a for a in alignments if passes(a, options)]
    mates = primary_mates(eligible)
    eligible = [a for a in eligible if fits_length(evidence_length(a, mates.get(a), options), options)]
    mates = primary_mates(eligible)
    strands = {a: a.strand(library) for a in eligible}
    if options.rna in ("forward", "reverse"):
        wanted = "+" if options.rna == "forward" else "-"
        eligible = [a for a in eligible if strands[a] == wanted]
        mates = primary_mates(eligible)
    for group, span in templates(eligible, mates):
        keys = {a: (a.read.reference_id, strands[a]) for a in group}
        views = {a: clipped(a, span) for a in group}
        proper_pair = span is not None and len(group) == 2
        if proper_pair:
            observed = set(range(*span)) if mask else union(views.values())
            if not admitted(keys[group[0]], observed):
                continue
        else:
            group = tuple(a for a in group if admitted(keys[a], views[a].bases))
        units = (group,) if fragments and proper_pair else ((a,) for a in group)
        template = defaultdict(set)
        for unit in units:
            key = keys[unit[0]]
            clipped_unit = tuple(views[a] for a in unit)
            introns = union(group if proper_pair else unit, "introns")
            aligned = pair_shape(group[0], group[1] if proper_pair else None, aligned=True)
            covered = on_track(key, shape(clipped_unit, span, key[1], options, introns,
                                          aligned if span is not None else None))
            if fragments:
                template[key].update(covered)
            else:
                yield {key: covered}
        if fragments:
            yield template

    for aln in eligible:
        if aln.primary:
            continue
        key = aln.read.reference_id, strands[aln]
        if admitted(key, aln.bases):
            # Never paired: its mate fields give a fragment to fill with -e,
            # but its collapsed end is its own read's.
            span = pair_shape(aln, None) if options.collapse == "none" else None
            covered = shape((aln,), span, key[1], options, aln.introns,
                            pair_shape(aln, None, aligned=True))
            yield {key: on_track(key, covered)}


def expected_tracks(reads, options, lengths=LENGTHS):
    """Per-base tracks or an error outcome when a normalizing divisor is zero."""
    fragments = options.fragments
    alignments = [Alignment.from_sam(r) for r in reads if not r.is_unmapped]
    if options.extend == "median":
        primaries = [a for a in alignments if a.primary]
        samples = [abs(group[0].read.template_length)
                   for group, span in templates(primaries, primary_mates(primaries))
                   if len(group) == 2 and span is not None]
        if not samples:
            samples = [a.query_length for a in primaries if a.query_length]
        options = replace(options, extend=int(median(samples)) if samples else 0)
    split = options.rna == "split"
    tracks = 2 if split else 1
    size = options.bin_size
    result = [[np.zeros((n + size - 1) // size) for n in lengths] for _ in range(tracks)]
    filtered = [0] * tracks
    for unit in placed_units(alignments, options, lengths, fragments=fragments):
        by_track = defaultdict(set)
        for (tid, strand), bases in unit.items():
            by_track[int(split and strand == "-"), tid].update(bases)
        normalized_tracks = set()
        for (track, tid), bases in by_track.items():
            if bases and (not options.ignore or tid != IGNORED_TID):
                normalized_tracks.add(track)
            bins = [p // size for p in sorted(bases)]
            if not options.metric.startswith("coverage-"):
                bins = sorted(set(bins))
            np.add.at(result[track][tid], bins, 1)
        for track in normalized_tracks:
            filtered[track] += 1

    included = [a for a in alignments if (not options.ignore or a.read.reference_id != IGNORED_TID)
                and (a.primary or not (options.exact or fragments))]
    library = (sum(1 for _ in templates(included, primary_mates(included)))
               if fragments else len(included))
    pooled = sum(bins.sum() for row in result
                 for tid, bins in enumerate(row) if not options.ignore or tid != IGNORED_TID)
    divisors = filtered if options.denominator == "filtered" else [library] * tracks
    if ((options.metric in ("CPM", "RPKM") and not all(divisors))
            or (options.metric == "BPM" and not pooled)):
        return NormalizationError(options.metric)
    for track, row in enumerate(result):
        for tid, counts in enumerate(row):
            widths = np.minimum(size, lengths[tid] - np.arange(len(counts)) * size)
            if options.metric in ("CPM", "RPKM"):
                counts *= 1e6 / divisors[track]
                if options.metric == "RPKM":
                    counts *= 1000 / widths
            elif options.metric == "BPM":
                counts *= 1e6 / pooled
            elif options.metric == "coverage-mean":
                counts /= widths
            row[tid] = np.repeat(counts * options.scale * (options.minus_scale if track else 1),
                                 widths)
    return result
