"""Compare the BAM coverage contract with a small, independent per-base model."""

from collections import defaultdict
from dataclasses import fields, replace
from itertools import combinations, product
from random import Random

import numpy as np
import pytest

from deeptoolsr import bamCoverage
from tests.helpers import coverage as coverage_helpers
from tests.helpers.coverage import every_alignment_format, pysam, read_values, write_bam  # noqa: F401 (BAM and CRAM)
from tests.helpers.coverage_oracle import (
    LENGTHS,
    LISTS,
    NormalizationError,
    Options,
    boundary_types,
    controls,
    expected_tracks,
    pair,
    read_types,
    single,
)
from tests.helpers.parity import original
from tests.helpers.zoom import read_zoom_levels


DEFAULT = Options()
INCLUDE = ((64, 512), (0, 1))  # READ1,^QCFAIL or ^PAIRED
LEVELS = {
    "count_unit": ("auto", "read", "fragment"),
    "extend": (0, 20, 60),
    "skip_introns": (False, True),
    "collapse": ("none", "5prime", "3prime", "center"),
    "collapsed_length": (1, 5),
    "filter_mode": ("primary", "deeptools"),
    "mapq": (0, 30),
    "include": ((), INCLUDE),
    "exclude": (0, 512),
    "duplicates": (False, True),
    "min_length": (0, 12),
    "max_length": (0, 160),
    "lists": ("none", "black", "white", "both"),
    "overlap": (False, True),
    "touch": ("ignore", "sense", "antisense"),
    "strandedness": ("none", "forward", "reverse"),
    "rna": ("none", "forward", "reverse", "split"),
    "bin_size": (1, 7),
    "metric": ("coverage-mean", "coverage-sum", "read-count", "CPM", "RPKM", "BPM"),
    "denominator": ("library", "filtered"),
    "exact": (False, True),
    "ignore": (False, True),
    "scale": (1, 1.5),
    "minus_scale": (1, -2),
}

# The CLI rejects conflicting shape/strand requests. Modifiers that need
# another option are exercised only where the modifier has a meaning.
INCOMPATIBLE = [
    *[(("extend", n), ("collapse", mode))
      for n, mode in product((20, 60), ("5prime", "3prime", "center"))],
    (("extend", 0), ("skip_introns", True)),
    (("collapse", "none"), ("collapsed_length", 5)),
    *[(("strandedness", "none"), ("rna", mode)) for mode in ("forward", "reverse", "split")],
    *[(("strandedness", "none"), ("touch", mode)) for mode in ("sense", "antisense")],
    *[(("rna", mode), ("minus_scale", -2)) for mode in ("none", "forward", "reverse")],
    (("lists", "none"), ("overlap", True)),
    (("count_unit", "fragment"), ("filter_mode", "deeptools")),
]


def pairs(row):
    return {frozenset(p) for p in combinations(row.items(), 2)}


def covering_rows(existing=()):
    """Keep admissible rows and fill each remaining feasible pair."""
    rng = Random(814)
    blocked = defaultdict(set)
    for first, second in INCOMPATIBLE:
        blocked[first].add(second)
        blocked[second].add(first)

    def fits(row, name, value):
        return blocked[name, value].isdisjoint(row.items())

    def complete(row, remaining):
        if not remaining:
            return row
        name, *rest = remaining
        values = list(LEVELS[name])
        rng.shuffle(values)
        for value in values:
            if fits(row, name, value):
                result = complete({**row, name: value}, rest)
                if result is not None:
                    return result
        return None

    covered = set().union(*(pairs(vars(row)) for row in existing))
    uncovered = set()
    candidates = []
    for first, second in combinations(LEVELS, 2):
        remaining = [name for name in LEVELS if name not in (first, second)]
        for a, b in product(LEVELS[first], LEVELS[second]):
            seed = {first: a, second: b}
            seed_pair = frozenset(seed.items())
            if fits({first: a}, second, b):
                example = complete(seed, remaining)
                if example is not None:
                    uncovered.add(seed_pair)
                    candidates.append((pairs(example), example))
    uncovered -= covered
    while uncovered:
        coverage, row = max(candidates, key=lambda candidate: len(candidate[0] & uncovered))
        uncovered -= coverage
        candidates.remove((coverage, row))
        yield Options(**row)


def option_id(options):
    labels = []
    for field in fields(options):
        value = getattr(options, field.name)
        if value != getattr(DEFAULT, field.name):
            if field.name == "include":
                value = "READ1-noQC-or-unpaired"
            labels.append(field.name if value is True else f"{field.name}={value}")
    return "-".join(labels) or "unfiltered-bin-1"


TRIPLES = {
    "gap-whitelist-extended-fragments": Options(
        lists="gap-white", extend=20, count_unit="fragment"),
    "blacklist-extended-reads": Options(
        lists="black", overlap=True, extend=20, count_unit="read"),
    "blacklist-extended-fragments": Options(
        lists="black", overlap=True, extend=20, count_unit="fragment"),
    "collapse-masked-filtered-count": Options(
        lists="collapse-black", collapse="5prime", count_unit="read",
        metric="CPM", denominator="filtered"),
    "split-sense-mask": Options(
        strandedness="forward", rna="split", lists="both", touch="sense"),
    "split-antisense-overlap": Options(
        strandedness="reverse", rna="split", lists="both", touch="antisense",
        overlap=True, metric="BPM", ignore=True, minus_scale=-2),
}


def with_fragment_ends(options):
    """Unstranded, a fragment has no 5'/3' end (refused); place it on read 1's strand."""
    if (options.count_unit == "fragment" and options.collapse in ("5prime", "3prime")
            and options.strandedness == "none"):
        return replace(options, strandedness="forward")
    return options


BASE = replace(DEFAULT, touch="ignore")
GRID = {option_id(row): row for row in map(with_fragment_ends, (BASE, *covering_rows((BASE,))))}
GRID.update({f"{name}-{option_id(row)}": row for name, row in TRIPLES.items()})
READ_TYPES = read_types()
BOUNDARIES = boundary_types()


def grid_cases():
    for kind, (name, row) in product(READ_TYPES, GRID.items()):
        yield pytest.param(kind, row, id=f"{kind}-{name}")


def boundary_cases():
    def case(kind, **values):
        options = with_fragment_ends(Options(**values))
        return pytest.param(kind, options, id=f"{kind}-{option_id(options)}")

    for kind in ("one-low-mapq", "one-low-mapq-reverse"):
        for lists, overlap in (("gap-white", False), ("none", False), ("gap-white", True)):
            yield case(kind, extend=20, count_unit="fragment", lists=lists, overlap=overlap, mapq=30)
    for kind in ("unnumbered-mates", "one-proper-bit", "one-nonzero-tlen",
                 "pair-at-max-length", "pair-above-max-length", "mapq-at-limit"):
        yield case(kind, count_unit="fragment", extend=20, lists="one-mate-white",
                   overlap=True, mapq=30)
    yield case("reused-name-read-groups", count_unit="fragment", mapq=30)
    yield case("unnumbered-mates", count_unit="fragment", metric="CPM", exact=True)
    for kind in ("one-proper-bit", "one-nonzero-tlen"):
        yield case(kind, count_unit="fragment", lists="one-mate-white", overlap=True)
    for kind in ("isolated-secondary", "isolated-supplementary"):
        for lists in ("alternative-only-white", "primary-only-white"):
            yield case(kind, count_unit="read", filter_mode="deeptools", overlap=True,
                       lists=lists, metric="read-count")
            yield case(kind, count_unit="fragment", overlap=True, lists=lists)
    for exact in (False, True):
        yield case("nonprimary-template", count_unit="fragment", metric="CPM", exact=exact)
        yield case("nonprimary-template", count_unit="read", filter_mode="deeptools",
                   metric="CPM", exact=exact, exclude=256 | 2048)
    for unit, mode in (("read", "deeptools"), ("fragment", "primary")):
        for metric in ("coverage-sum", "read-count", "CPM"):
            yield case("nonprimary-only-bin", count_unit=unit, filter_mode=mode,
                       metric=metric, bin_size=7, denominator="filtered")
    for model in ({}, {"extend": 20}, {"collapse": "5prime"}):
        yield case("nonprimary-template", filter_mode="deeptools", metric="CPM",
                   denominator="filtered", **model)
    for collapse in ("5prime", "3prime", "center"):
        yield case("nonprimary-dovetail", filter_mode="deeptools", collapse=collapse)
    for kind, unit, max_length in product(
            ("pair-at-max-length", "pair-above-max-length"), ("read", "fragment"), (0, 80)):
        yield case(kind, count_unit=unit, extend=20, max_length=max_length)
    for unit in ("read", "fragment"):
        yield case("rna-long-gap", count_unit=unit, extend=20)
        yield case("rna-long-gap", count_unit=unit, extend=20, skip_introns=True)
        yield case("rna-long-gap", count_unit=unit, extend=20, max_length=160)
        for kind in ("dovetail-beyond-4x", "inward-beyond-4x"):
            for max_length in (0, 160):
                yield case(kind, count_unit=unit, extend=20, max_length=max_length)
        for kind in ("improper-ff", "improper-rr", "improper-outward", "improper-bit-clear",
                     "improper-zero-tlen", "improper-cross-chrom", "one-proper-bit",
                     "one-nonzero-tlen", "circular-origin"):
            yield case(kind, count_unit=unit, extend=20)
        for extend in (0, 20):
            yield case("mate-in-blacklist", count_unit=unit, extend=extend, lists="bed3-black",
                       metric="CPM", denominator="filtered")
            yield case("mate-in-blacklist", count_unit=unit, extend=extend, lists="bed3-black",
                       overlap=True, metric="CPM", denominator="filtered")
        yield case("improper-bit-clear", count_unit=unit, extend=20, lists="one-mate-white",
                   overlap=True, metric="CPM", denominator="filtered")
        yield case("fr-read1-left", count_unit=unit, extend=20, lists="gap-white",
                   metric="CPM", denominator="filtered")
        yield case("fr-read1-left", count_unit=unit, extend=20, lists="one-mate-white",
                   overlap=True)
    # The mates (20-29, 44-53) share no base but share bin 0 at bin size 50:
    # the template still counts once in it.
    for kind in ("improper-ff", "improper-rr", "improper-outward", "improper-bit-clear"):
        yield case(kind, count_unit="fragment", bin_size=50, metric="read-count")
    # Mates on different output strands count on both split tracks, and
    # once on the combined one, whether they share a bin or bases.
    for (kind, size), rna in product((("improper-ff", 50), ("improper-rr", 50),
                                      ("improper-overlapping-with-control", 1)),
                                     ("split", "none")):
        yield case(kind, count_unit="fragment", bin_size=size, metric="read-count",
                   strandedness="forward", rna=rna)
    # Bases that a minus-strand blacklist takes from one mate stay the other's.
    yield case("improper-overlapping-with-control", count_unit="fragment",
               strandedness="forward", lists="opposite-black")
    for kind in ("improper-overlapping-with-control", "improper-cross-chrom-with-control"):
        yield case(kind, count_unit="fragment", bin_size=7, metric="read-count")
        for denominator in ("filtered", "library"):
            yield case(kind, count_unit="fragment", extend=20, bin_size=7, metric="CPM",
                       denominator=denominator)
            yield case(kind, count_unit="fragment", bin_size=7, metric="CPM",
                       denominator=denominator)
    yield case("zero-tlen-length-at-limits", min_length=12, max_length=12)
    yield case("empty-alignment", overlap=True, lists="bed3-black",
               metric="CPM", denominator="filtered")
    for kind in ("empty-inward-mate", "empty-dovetail-mate"):
        yield case(kind, count_unit="fragment")
        yield case(kind, count_unit="fragment", collapse="5prime")
    for kind in ("spliced-pair", "intron-with-aligned-mate"):
        for unit in ("read", "fragment"):
            yield case(kind, extend=20, skip_introns=True, count_unit=unit,
                       metric="CPM", denominator="filtered")
    yield case("intron-with-aligned-mate", extend=20, skip_introns=True, count_unit="read",
               lists="intron-white", metric="CPM", denominator="filtered")
    yield case("dovetail-terminal-intron", extend=20, skip_introns=True, count_unit="fragment")
    for kind in ("overstated-tlen", "overstated-tlen-lone"):
        yield case(kind, count_unit="read", extend=20, lists="one-mate-white", overlap=True)
    for kind in ("lone-forward-mc", "lone-forward-tlen", "lone-reverse-mc", "read-filtered-mate-mc",
                 "zero-tlen-with-mc", "lone-forward-unknown-mc",
                 "contained-bwa-tlen", "protruding-bowtie2-tlen", "equal-pos"):
        for unit in ("read", "fragment"):
            yield case(kind, count_unit=unit, extend=20, mapq=30)
        for collapse in ("5prime", "3prime"):
            yield case(kind, count_unit="fragment", collapse=collapse, mapq=30)
    for unit in ("read", "fragment"):
        yield case("dovetail-both-overhangs", count_unit=unit)
        for collapse in ("5prime", "3prime", "center"):
            yield case("dovetail-both-overhangs", count_unit=unit, collapse=collapse,
                       metric="CPM", denominator="filtered")
        yield case("dovetail-both-overhangs", count_unit=unit, extend=20)
        for lists, overlap in product(("dovetail-overhang-white", "dovetail-overhang-black"),
                                      (False, True)):
            yield case("dovetail-both-overhangs", count_unit=unit, extend=20, lists=lists,
                       overlap=overlap, metric="CPM", denominator="filtered")
        yield case("dovetail-spliced-touch", count_unit=unit, extend=20, overlap=True,
                   lists="dovetail-one-mate-white", metric="CPM", denominator="filtered")
    for kind in ("single-forward", "single-reverse", "fr-read1-left", "fr-read2-left",
                 "missing-forward-mate", "missing-reverse-mate", "one-low-mapq"):
        for strand in ("forward", "reverse"):
            yield case(kind, count_unit="read", strandedness=strand, rna="split", mapq=30)
    for kind in ("bare-unpaired", "bare-dovetail-median"):
        yield case(kind, extend="median")
    for collapse in ("5prime", "3prime"):
        for kind in ("terminal-pair-deletions", "leading-deletion-lone-forward",
                     "trailing-deletion-lone-reverse"):
            yield case(kind, collapse=collapse, count_unit="fragment")
    # Edge D/N reads: span 37 (POS .. reference end), TLEN 33, aligned 30.
    for mode in ("include", "deeptools"):
        for kind, unit in (("edge-deletion-pair", "fragment"),
                           ("edge-deletion-lone-reverse", "fragment"),
                           ("edge-deletion-singles", "read")):
            yield case(kind, count_unit=unit, extend=20, edge_gaps=mode)
        # 34 separates the span from TLEN and aligned; 32 TLEN from aligned.
        for limits in ({"min_length": 34}, {"max_length": 34}, {"min_length": 32}):
            yield case("edge-deletion-pair", count_unit="fragment", extend=20,
                       edge_gaps=mode, **limits)
        # 3N9M: span 12, M+D+=+X 9.
        yield case("edge-intron-singles", count_unit="read", min_length=12, edge_gaps=mode)
        for collapse in ("5prime", "3prime"):
            yield case("edge-deletion-pair", count_unit="fragment", collapse=collapse,
                       edge_gaps=mode)
        yield case("edge-deletion-singles", count_unit="read", collapse="5prime",
                   edge_gaps=mode)
        # The extended span reaches the blacklisted POS 20; the aligned bases do not.
        yield case("edge-deletion-pair", count_unit="fragment", extend=20, lists="collapse-black",
                   overlap=True, edge_gaps=mode)
    yield case("observed-lone-dovetail", extend=60, count_unit="fragment")
    yield case("even-center", collapse="center", lists="center-black", metric="CPM",
               denominator="filtered")
    for overlap in (False, True):
        for touch in (None, "sense", "ignore"):
            yield case("both-touch-strands", strandedness="forward", rna="split",
                       lists="opposite-black", overlap=overlap, touch=touch)
        for lists in ("bed3-black", "unstranded-bed6-black"):
            yield case("both-touch-strands", strandedness="forward", rna="split",
                       lists=lists, overlap=overlap)
    yield case("one-transcript-strand", strandedness="rf", rna="split", lists="opposite-black")
    yield case("inferred-reverse-strand", strandedness="reverse", rna="split")
    for lists in ("last-bin-black", "last-base-black"):
        yield case("last-partial-bin", bin_size=7, lists=lists)
    yield case("multiple-blocks-one-bin", bin_size=7, metric="read-count")
    for metric in ("CPM", "RPKM", "BPM"):
        yield case("one-transcript-strand", lists="all-black", metric=metric,
                   denominator="filtered")
        yield case("one-transcript-strand", strandedness="forward", rna="split",
                   metric=metric, denominator="filtered")
    yield case("chromosome-edges", bin_size=50)
    yield case("cross-chrom-zero-tlen", count_unit="fragment", lists="one-mate-white",
               overlap=True)


MAGIC = {"bam": b"\x1f\x8b", "cram": b"CRAM"}


@pytest.fixture(scope="session")
def alignment_files(tmp_path_factory):
    """Every read type written once as a BAM and once as a CRAM: {format: {kind: (path, reads)}}."""
    root = tmp_path_factory.mktemp("coverage-oracle")
    library = {}
    for fmt in MAGIC:
        library[fmt] = {}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(coverage_helpers, "_format", fmt)
            for name, reads in ({name: sample + controls() for name, sample in READ_TYPES.items()}
                                | BOUNDARIES).items():
                path = root / f"{name}.{fmt}"
                write_bam(path, reads, LENGTHS)
                assert path.read_bytes()[:len(MAGIC[fmt])] == MAGIC[fmt], (fmt, name)
                library[fmt][name] = path, reads
    return library


@pytest.fixture
def alignment_library(alignment_files, every_alignment_format):  # noqa: F811
    return alignment_files[every_alignment_format]


@pytest.fixture(scope="session")
def bed_lists(tmp_path_factory):
    root = tmp_path_factory.mktemp("coverage-lists")
    result = {}
    for name, (black, white) in LISTS.items():
        args = []
        for flag, regions in (("-bl", black), ("-wl", white)):
            if regions is not None:
                path = root / f"{name}-{flag[1:]}.bed"
                lines = [
                    f"chr{tid + 1}\t{a}\t{b}" + (
                        "" if name == "bed3-black" else f"\tfeature\t0\t{strand}")
                    for tid, intervals in regions.items() for a, b, strand in intervals
                ]
                path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
                args += [flag, str(path)]
        result[name] = args
    return result


def cli_args(options, bed_lists, *, threads=1, zooms=0, strand_bed=None):
    args = [
        "-p", str(threads), "--zoomLevels", str(zooms),
        "--countUnit", options.count_unit, "--filterMode", options.filter_mode,
        "--normalizeUsing", options.metric, "--strandedness",
        f"file={strand_bed}" if strand_bed else options.strandedness,
        "--filterRNAstrand", options.rna,
        *bed_lists[options.lists],
    ]
    if options.bin_size != 50:
        args += ["-bs", str(options.bin_size)]
    if options.touch is not None:
        args += ["--featureTouchStrand", options.touch]
    values = {
        "--minMappingQuality": options.mapq,
        "--samFlagExclude": options.exclude,
        "--minFragmentLength": options.min_length,
        "--maxFragmentLength": options.max_length,
    }
    for flag, value in values.items():
        if value:
            args += [flag, str(value)]
    if options.extend:
        args += ["--extendReads"]
        if options.extend != "median":
            args += [str(options.extend)]
    if options.overlap:
        args += ["--filterByOverlap"]
    if options.include:
        args += ["--samFlagInclude", "READ1,^QCFAIL", "^PAIRED"]
    if options.collapse != "none":
        args += ["--collapse", options.collapse, "--collapsedLength", str(options.collapsed_length)]
    if options.skip_introns:
        args += ["--skipIntrons"]
    if options.edge_gaps != "include":
        args += ["--edgeGaps", options.edge_gaps]
    if options.duplicates:
        args += ["--ignoreDuplicates"]
    if options.denominator != "library" or options.metric in ("CPM", "RPKM"):
        args += ["--normalizationDenominator", options.denominator]
    if options.exact:
        args += ["--exactScaling"]
    if options.ignore:
        args += ["--ignoreForNormalization", "chr2"]
    if options.scale != 1:
        args += ["--scaleFactor", str(options.scale)]
    if options.minus_scale != 1:
        args += ["--scaleFactorMinus", str(options.minus_scale)]
    return args


def compare_tracks(actual, expected):
    for track, (observed, predicted) in enumerate(zip(actual, expected, strict=True)):
        for tid, (got, want) in enumerate(zip(observed, predicted, strict=True)):
            mismatch = np.flatnonzero(~np.isclose(got, want, rtol=1e-6, atol=0))
            if mismatch.size:
                pos = mismatch[0]
                pytest.fail(f"track {track}, chr{tid + 1}:{pos}: engine={got[pos]:.12g}, "
                            f"oracle={want[pos]:.12g} ({mismatch.size} differing bases)", pytrace=False)


def bigwig_values(path):
    return [read_values(path, f"chr{tid + 1}") for tid in range(len(LENGTHS))]


def cli_tracks(bam, output, options, bed_lists, **execution):
    bamCoverage.main(["-b", str(bam), "-o", str(output),
                      *cli_args(options, bed_lists, **execution)])
    return ([output.with_suffix(f".{strand}{output.suffix}") for strand in ("plus", "minus")]
            if options.rna == "split" else [output])


@pytest.mark.parametrize("kind,options", [*grid_cases(), *boundary_cases()])
def test_coverage_tracks_against_oracle(tmp_path, alignment_library, bed_lists, kind, options):
    bam, reads = alignment_library[kind]
    expected = expected_tracks(reads, options)
    strand_bed = None
    if kind == "inferred-reverse-strand":
        strand_bed = tmp_path / "strand.bed"
        strand_bed.write_bytes(b"chr1\t20\t29\tfeature\t0\t-\n")
    output = tmp_path / "out.bw"
    if isinstance(expected, NormalizationError):
        divisor = "BPM denominator" if expected.metric == "BPM" else "normalization denominator"
        reason = "--blackListFileName" if options.lists == "all-black" else "reverse-strand"
        with pytest.raises(SystemExit, match=rf"(?=.*{divisor}.*zero)(?=.*{reason})"):
            cli_tracks(bam, output, options, bed_lists)
        assert not list(tmp_path.glob("*.bw"))
        return
    paths = cli_tracks(bam, output, options, bed_lists, strand_bed=strand_bed)
    compare_tracks([bigwig_values(p) for p in paths], expected)


def test_unknown_mate_cigar_is_the_same_as_none(tmp_path, alignment_library, bed_lists):
    """A lone proper mate with MC:Z:* is extended by its TLEN (21 bases), as if it had no MC tag."""
    bam, _ = alignment_library["lone-forward-unknown-mc"]
    output = tmp_path / "out.bw"
    cli_tracks(bam, output, Options(count_unit="fragment", extend=10, metric="coverage-sum"), bed_lists)
    assert read_values(output)[:30].tolist() == [1.0] * 21 + [0.0] * 9


def test_coverage_deeptools_rejects_explicit_fragment(tmp_path, alignment_library, bed_lists, capsys):
    bam, _ = alignment_library["nonprimary-template"]
    output = tmp_path / "out.bw"
    options = Options(count_unit="fragment", filter_mode="deeptools")
    with pytest.raises(SystemExit) as error:
        cli_tracks(bam, output, options, bed_lists)
    message = str(error.value) + capsys.readouterr().err
    assert "deeptools" in message and "fragment" in message
    assert not output.exists()


def as_cram(bam, cram):
    with pysam.AlignmentFile(str(bam), "rb") as source, pysam.AlignmentFile(
        str(cram), "wc", template=source, format_options=[b"no_ref=1"]
    ) as target:
        for read in source:
            target.write(read)
    pysam.index(str(cram))


def assert_zoom_values(path, values, min_levels):
    levels = read_zoom_levels(path)
    assert len(levels) >= min_levels
    for reduction, blocks in levels:
        seen = [np.zeros(len(row), dtype=bool) for row in values]
        for _, records in blocks:
            for tid, start, end, count, lo, hi, total, squares in records:
                assert 0 <= tid < len(values) and 0 <= start < end <= len(values[tid]), (
                    reduction, tid, start, end)
                bases = values[tid][start:end]
                assert not seen[tid][start:end].any(), (reduction, tid, start, end)
                seen[tid][start:end] = True
                assert count == len(bases)
                assert (lo, hi, total, squares) == pytest.approx(
                    (bases.min(), bases.max(), bases.sum(), np.square(bases).sum()),
                    rel=1e-6, abs=0,
                )
        assert all(row.all() for row in seen), reduction


@pytest.mark.parametrize("kind,options", [
    pytest.param("spliced-pair", TRIPLES["blacklist-extended-reads"],
                 id="spliced-read-extension"),
    pytest.param("fr-read2-left", TRIPLES["gap-whitelist-extended-fragments"],
                 id="fragment-whitelist"),
    pytest.param("fr-read1-left", TRIPLES["split-antisense-overlap"], id="stranded-split-bpm"),
    pytest.param("dovetail-five-to-five-tlen",
                 Options(extend=20, count_unit="fragment", bin_size=7),
                 id="dovetail-crossing-windows-with-partial-bin"),
    *[
        pytest.param("dense-split", Options(
            bin_size=size, strandedness="forward", rna="split", lists="black",
            denominator="filtered", metric=metric, minus_scale=-2, ignore=True, scale=1.5),
            id=f"asymmetric-split-filtered-{metric}-bin-{size}")
        for metric, size in (("CPM", 1), ("RPKM", 7))
    ],
])
def test_coverage_execution_invariance(tmp_path, alignment_library, bed_lists, kind, options):
    multi = kind == "dense-split" and options.bin_size == 1
    lengths = (35001, LENGTHS[1]) if multi else LENGTHS
    if kind == "dense-split":
        cigar = ((0, 1),)
        reads = [
            read
            for tid, length in enumerate(lengths)
            for start in range(0, length - 2, 3)
            for strand, flags in (("plus", (99, 147)), ("minus", (163, 83)))
            if strand == "minus" or start % 9
            for read in pair(f"p{tid}-{start}-{strand}", start, start + 1, tid=tid,
                             flags=flags, cigars=(cigar, cigar))
        ]
        # The last partial bin has signal on both tracks.
        end = lengths[0] - 1
        reads += pair("edge-plus", end - 1, end, cigars=(cigar, cigar))
        reads += pair("edge-minus", end - 1, end, flags=(163, 83), cigars=(cigar, cigar))
        bam = tmp_path / "reads.bam"
        write_bam(bam, reads, lengths)
    else:
        bam, reads = alignment_library[kind]
    cram = tmp_path / "reads.cram"
    as_cram(bam, cram)
    reference = cli_tracks(bam, tmp_path / "default.bw", options, bed_lists)
    expected = [bigwig_values(p) for p in reference]
    assert all(not read_zoom_levels(p) for p in reference)
    if kind == "dense-split":
        for strand, row, scale in zip(("forward", "reverse"), expected,
                                      (options.scale, options.scale * options.minus_scale),
                                      strict=True):
            separate = replace(options, rna=strand, scale=scale, minus_scale=1)
            paths = cli_tracks(bam, tmp_path / f"{strand}.bw", separate, bed_lists)
            for got, want in zip(bigwig_values(paths[0]), row, strict=True):
                np.testing.assert_array_equal(got, want, err_msg=strand)
    for name, source, execution in [
        ("four-threads", bam, {"threads": 4}),
        ("cram", cram, {}),
        ("zoom", bam, {"zooms": 10}),
    ]:
        paths = cli_tracks(source, tmp_path / f"{name}.bw", options, bed_lists, **execution)
        for path, row in zip(paths, expected, strict=True):
            for got, want in zip(bigwig_values(path), row, strict=True):
                np.testing.assert_array_equal(got, want, err_msg=name)
            if execution.get("zooms"):
                assert_zoom_values(path, row, min_levels=2 if multi else 1)
    compare_tracks(expected, expected_tracks(reads, options, lengths))


@pytest.mark.parametrize("metric,extend", [
    ("read-count", 0), ("read-count", 20), ("CPM", 20), ("RPKM", 0), ("BPM", 20),
], ids=["plain-count", "extended-count", "extended-cpm", "plain-rpkm", "upstream-bpm-via-cpm"])
def test_coverage_oracle_upstream_parity(tmp_path, bed_lists, metric, extend):
    # Short inward pairs and unspliced single reads, with no blacklisting,
    # duplicate filtering or alignment crossing an upstream counting window.
    reads = pair("p") + pair("q", 78, 100, flags=(163, 83)) + [
        single("s", 130), single("secondary", 160, 256), single("supplementary", 180, 2048),
        single("ctrl", 30, tid=1),
    ]
    bam, upstream = tmp_path / "reads.bam", tmp_path / "upstream.bw"
    write_bam(bam, reads, LENGTHS)
    options = Options(count_unit="read", filter_mode="deeptools", extend=extend,
                      metric="CPM" if metric == "BPM" else metric, denominator="filtered")
    theirs = "None" if metric == "read-count" else metric
    original("bamCoverage", ["-b", str(bam), "-o", str(upstream), "-bs", "1", "-p", "1",
                             "--normalizeUsing", theirs, "--exactScaling",
                             *(["--extendReads", str(extend)] if extend else [])])
    ours = cli_tracks(bam, tmp_path / "ours.bw", options, bed_lists)[0]
    expected = expected_tracks(reads, options)
    compare_tracks([bigwig_values(ours)], expected)
    compare_tracks([bigwig_values(upstream)], expected)
