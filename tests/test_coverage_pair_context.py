"""Independent pair/filter/window oracles; no original deepTools dependency."""
from tests.helpers.parity import original
import math
from tests.helpers.bigwig import pyBigWig

import numpy as np
import pytest

from tests.helpers.coverage import every_alignment_format, record, write_bam, read_values  # noqa: F401 (BAM and CRAM)
from tests.helpers.coverage import coverage_cli, inferred_strandedness
from deeptoolsr import bamCoverage

pysam = pytest.importorskip("pysam")


@pytest.mark.parametrize("start", [150, 250])
@pytest.mark.parametrize("overlap_filter", [False, True])
@pytest.mark.parametrize("redundant_regions", [False, True])
def test_multiple_whitelist_regions_never_multiply_read_counts(
    tmp_path, start, overlap_filter, redundant_regions
):
    bam, output = tmp_path / "read.bam", tmp_path / "out.bw"
    write_bam(
        bam, [record("read", start, -1, 0, 0, mtid=-1,
                     cigar=((0, 350 - start),))], (500,),
    )
    regions = [(100, 200), (300, 400)]
    if redundant_regions:
        regions += [(100, 200), (150, 200), (300, 350)]
    coverage_cli(
        str(bam), str(output), bin_size=1, aggregation="count",
        whitelist={"chr1": regions}, filter_by_overlap=overlap_filter, threads=2,
        max_zooms=0,
    )
    expected = np.zeros(500)
    expected[start:350] = 1
    if not overlap_filter:
        # Ordinary whitelist mode masks output; overlap mode retains the read.
        expected[:100] = expected[200:300] = expected[400:] = 0
    np.testing.assert_array_equal(read_values(output), expected)


def test_two_whitelisted_exons_in_one_bin_count_as_one_read(tmp_path):
    bam, output = tmp_path / "spliced.bam", tmp_path / "out.bw"
    write_bam(
        bam, [record("read", 150, -1, 0, 0, mtid=-1,
                     cigar=((0, 50), (3, 100), (0, 50)))], (500,),
    )
    coverage_cli(
        str(bam), str(output), bin_size=500, aggregation="count",
        whitelist={"chr1": [(100, 200), (300, 400)]},
        filter_by_overlap=True, max_zooms=0,
    )
    np.testing.assert_array_equal(read_values(output), np.ones(500))


SHAPES = {
    "extend": (10, 60),
    "5prime": (10, 15),
    "3prime": (55, 60),
    "center": (33, 38),
}
# A fragment's 5'/3' end needs a strand (read 1 forward here, so ends are unchanged).
STRAND = {shape: ["--strandedness", "forward"] if shape in ("5prime", "3prime") else []
          for shape in SHAPES}
FILTERS = [
    ("both", [], (60, 60), (99, 147), 1),
    ("include-left", ["--samFlagInclude", "64"], (60, 60), (99, 147), 1),
    ("include-right", ["--samFlagInclude", "128"], (60, 60), (99, 147), 1),
    ("exclude-left", ["--samFlagExclude", "64"], (60, 60), (99, 147), 1),
    ("exclude-right", ["--samFlagExclude", "128"], (60, 60), (99, 147), 1),
    ("mapq-left", ["--minMappingQuality", "30"], (60, 0), (99, 147), 1),
    ("mapq-right", ["--minMappingQuality", "30"], (0, 60), (99, 147), 1),
    ("duplicate-left", ["--ignoreDuplicates"], (60, 60), (99 | 1024, 147), 1),
    ("duplicate-right", ["--ignoreDuplicates"], (60, 60), (99, 147 | 1024), 1),
]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("metric", ["coverage-mean", "coverage-sum", "read-count"])
@pytest.mark.parametrize(
    "name,extra,mapqs,flags,kept", FILTERS, ids=[row[0] for row in FILTERS]
)
def test_pair_shapes_respect_each_filter(
    tmp_path, shape, metric, name, extra, mapqs, flags, kept
):
    bam, output = tmp_path / "pair.bam", tmp_path / "out.bw"
    write_bam(
        bam,
        [
            record("pair", 10, 50, flags[0], 50, mapq=mapqs[0]),
            record("pair", 50, 10, flags[1], -50, mapq=mapqs[1]),
        ],
    )
    shape_args = (
        ["--extendReads", "50"]
        if shape == "extend"
        else ["--collapse", shape, "--collapsedLength", "5"]
    ) + STRAND[shape]
    bamCoverage.main(
        [
            "-b",
            str(bam),
            "-o",
            str(output),
            "--binSize",
            "1",
            "--normalizeUsing",
            metric,
            "--zoomLevels",
            "0",
            "--countUnit",
            "fragment",
        ]
        + shape_args
        + extra
    )
    expected = np.zeros(200)
    begin, end = SHAPES[shape]
    expected[begin:end] = kept if metric == "read-count" else 1
    np.testing.assert_array_equal(read_values(output), expected)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("aggregation", ["mean", "sum", "count"])
def test_missing_mate_contributes_only_the_observed_alignment(
    tmp_path, shape, side, aggregation
):
    bam, output = tmp_path / "orphan.bam", tmp_path / "out.bw"
    read = (
        record("pair", 10, 50, 99, 50)
        if side == "left"
        else record("pair", 50, 10, 147, -50)
    )
    write_bam(bam, [read])
    kwargs = (
        {"extend_reads": 50}
        if shape == "extend"
        else {"collapse": shape, "collapsed_length": 5}
    )
    if STRAND[shape]:
        kwargs["strandedness"] = "forward"
    coverage_cli(
        str(bam),
        str(output),
        bin_size=1,
        aggregation=aggregation,
        threads=2,
        max_zooms=0,
        count_unit="fragment",
        **kwargs,
    )
    expected = np.zeros(200)
    begin, end = SHAPES[shape]
    expected[begin:end] = 1
    np.testing.assert_array_equal(read_values(output), expected)
    if aggregation != "count":
        return
    # The orphaned mate is one counted fragment, so both CPM denominators
    # (the whole library and the retained units) hold exactly that one.
    for denominator in ("library", "filtered"):
        coverage_cli(
            str(bam), str(output), bin_size=1, aggregation="count",
            normalization="cpm", normalization_denominator=denominator, threads=2, max_zooms=0, count_unit="fragment",
            **kwargs,
        )
        np.testing.assert_allclose(
            read_values(output), expected * 1e6, rtol=1e-6,
            err_msg=f"{denominator} CPM denominator",
        )


ONE_MATE = [record("a", 10, 50, 99, 50), record("b", 150, 110, 83, -50)]
MATES = [record("a", 50, 10, 147, -50), record("b", 110, 150, 163, 50)]
FILTERED_MATES = [record("a", 50, 10, 147, -50, mapq=0), record("b", 110, 150, 163, 50, mapq=0)]
MISSING, BOTH = "only one mate", "both ends of its fragment"


@pytest.mark.parametrize("reads,options,warning", [
    # Read 1 kept: with a forward library the RNA 5' end is read 1's own 5' end;
    # the 3' end (or a reverse library's 5' end) is the missing read 2's.
    pytest.param(ONE_MATE, dict(collapse="5prime", strandedness="forward"), None,
                 id="kept-read-5-prime-end"),
    pytest.param(ONE_MATE, dict(collapse="3prime", strandedness="forward"), MISSING,
                 id="missing-mate-3-prime-end"),
    pytest.param(ONE_MATE, dict(collapse="5prime", strandedness="reverse"), MISSING,
                 id="missing-mate-5-prime-end"),
    pytest.param(ONE_MATE, dict(collapse="center"), MISSING, id="one-mate-center-needs-both-ends"),
    pytest.param(ONE_MATE, dict(extend_reads=50), MISSING, id="one-mate-extend-needs-both-ends"),
    pytest.param(ONE_MATE, dict(collapse="5prime"), None, id="one-mate-unstranded-end"),
    pytest.param(ONE_MATE, dict(count_unit="fragment"), None, id="one-mate-plain-fragments"),
    pytest.param(ONE_MATE + FILTERED_MATES, dict(collapse="5prime", strandedness="forward",
                                                 min_mapping_quality=30), None,
                 id="mates-present-but-filtered"),
    # Both mates, no strandedness: auto counts reads, two marks per fragment.
    pytest.param(ONE_MATE + MATES, dict(collapse="5prime"), BOTH, id="pairs-unstranded-end"),
    pytest.param(ONE_MATE + MATES, dict(collapse="3prime"), BOTH, id="pairs-unstranded-3-prime"),
    pytest.param(ONE_MATE + MATES, dict(collapse="5prime", count_unit="read"), None,
                 id="pairs-reads-chosen"),
    pytest.param(ONE_MATE + MATES, dict(collapse="5prime", strandedness="forward"), None,
                 id="pairs-stranded-end"),
    pytest.param(ONE_MATE + MATES, dict(collapse="center"), None, id="pairs-center"),
])
def test_warns_about_suspicious_fragment_ends(tmp_path, capsys, reads, options, warning):
    """Warn when the fragment ends placed come from mates missing from the BAM (MC/TLEN),
    or when auto marks both ends of each pair; not for the kept reads' own 5' ends."""
    bam = tmp_path / "pairs.bam"
    write_bam(bam, reads)
    options = {"count_unit": "auto", **options}
    coverage_cli(str(bam), str(tmp_path / "out.bw"), bin_size=1, max_zooms=0, **options)
    err = capsys.readouterr().err
    assert [text for text in (MISSING, BOTH) if text in err] == ([warning] if warning else [])


@pytest.mark.parametrize("shape", ["extend", "5prime", "3prime", "center"])
@pytest.mark.parametrize("aggregation", ["sum", "count"])
def test_long_pair_entire_placement_is_window_independent(
    tmp_path, shape, aggregation
):
    bam, output = tmp_path / "long.bam", tmp_path / "out.bw"
    start, end, length = 130, 2080090, 2100000
    write_bam(
        bam,
        [
            record("pair", start, end - 10, 99, end - start),
            record("pair", end - 10, start, 147, start - end),
        ],
        (length,),
    )
    kwargs = (
        # The limit raised to the span, so the pair stays one fragment.
        {"extend_reads": 100, "max_fragment_length": end - start}
        if shape == "extend"
        else {"collapse": shape, "collapsed_length": 20}
    )
    if STRAND[shape]:
        kwargs["strandedness"] = "forward"
    coverage_cli(
        str(bam),
        str(output),
        bin_size=100,
        aggregation=aggregation,
        threads=2,
        max_zooms=0,
        count_unit="fragment",
        **kwargs,
    )
    begin, stop = {
        "extend": (start, end),
        "5prime": (start, start + 20),
        "3prime": (end - 20, end),
        "center": ((start + end) // 2 - 10, (start + end) // 2 + 10),
    }[shape]
    expected_bins = np.zeros(length // 100)
    for i in range(begin // 100, (stop - 1) // 100 + 1):
        expected_bins[i] = (
            1
            if aggregation == "count"
            else min(stop, (i + 1) * 100) - max(begin, i * 100)
        )
    np.testing.assert_array_equal(read_values(output), np.repeat(expected_bins, 100))


@pytest.mark.parametrize("threads", [1, 2])
def test_reverse_single_end_extension_reaches_previous_windows(tmp_path, threads):
    bam, output = tmp_path / "reverse.bam", tmp_path / "out.bw"
    write_bam(bam, [record("single", 1200000, -1, 16, 0)], (1500000,))
    coverage_cli(
        str(bam),
        str(output),
        bin_size=10,
        aggregation="count",
        extend_reads=400000,
        threads=threads,
        max_zooms=0,
    )
    expected = np.zeros(1500000)
    expected[800010:1200010] = 1
    np.testing.assert_array_equal(read_values(output), expected)


# A single read's length: its span POS..reference end with --edgeGaps include
# (the default, as samtools rlen), M+D+=+X with --edgeGaps deeptools (deepTools
# getTLen: introns never count).
@pytest.mark.parametrize(
    "cigar,lengths",
    [
        (((0, 10),), {"include": 10, "deeptools": 10}),
        (((0, 5), (3, 100), (0, 5)), {"include": 110, "deeptools": 10}),
        (((0, 5), (2, 5), (0, 5)), {"include": 15, "deeptools": 15}),
        (((0, 5), (1, 5), (0, 5)), {"include": 10, "deeptools": 10}),
        (((4, 5), (7, 5), (8, 5)), {"include": 10, "deeptools": 10}),
    ],
)
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("which", ["min", "max"])
def test_zero_tlen_cigar_length_filter_boundaries(
    tmp_path, cigar, lengths, offset, which
):
    bam, output = tmp_path / "single.bam", tmp_path / "out.bw"
    read = record("single", 10, -1, 0, 0, cigar=cigar)
    write_bam(bam, [read])
    for mode, length in lengths.items():
        threshold = length + offset
        coverage_cli(
            str(bam),
            str(output),
            bin_size=1,
            aggregation="count",
            max_zooms=0,
            **({} if mode == "include" else {"edge_gaps": mode}),
            **{which + "_fragment_length": threshold},
        )
        expected = np.zeros(200)
        retained = length >= threshold if which == "min" else length <= threshold
        if retained:
            for begin, end in read.get_blocks():
                expected[begin:end] = 1
        np.testing.assert_array_equal(read_values(output), expected, err_msg=mode)


@pytest.mark.parametrize("region_kind", ["whitelist", "blacklist"])
def test_overlap_judges_mates_on_two_chromosomes_alone(tmp_path, region_kind):
    # Not a proper pair: each mate is kept or dropped by its own blocks.
    bam, output = tmp_path / "interchrom.bam", tmp_path / "out.bw"
    write_bam(
        bam,
        [
            record("pair", 10, 90, 97, 0, tid=0, mtid=1),
            record("pair", 90, 10, 145, 0, tid=1, mtid=0),
        ],
        (200, 200),
    )
    coverage_cli(
        str(bam),
        str(output),
        bin_size=10,
        aggregation="count",
        filter_by_overlap=True,
        max_zooms=0,
        threads=2,
        **{region_kind: {"chr1": [(10, 20)]}},
    )
    for chrom, start in [("chr1", 10), ("chr2", 90)]:
        expected = np.zeros(200)
        if (region_kind == "whitelist") == (chrom == "chr1"):
            expected[start: start + 10] = 1
        np.testing.assert_array_equal(read_values(output, chrom), expected)


def test_overlap_does_not_mix_read_groups_or_failed_mate_filters(tmp_path):
    bam, output = tmp_path / "groups.bam", tmp_path / "out.bw"
    write_bam(
        bam,
        [
            record("same", 10, 90, 99, 90, group="A"),
            record("same", 10, 90, 99, 90, group="B", mapq=0),
            record("same", 90, 10, 147, -90, group="A"),
            record("same", 90, 10, 147, -90, group="B"),
        ],
    )
    coverage_cli(
        str(bam),
        str(output),
        bin_size=10,
        aggregation="count",
        min_mapping_quality=30,
        filter_by_overlap=True,
        whitelist={"chr1": [(10, 20)]},
        threads=2,
        normalization="cpm",
        normalization_denominator="filtered",
        max_zooms=0,
    )
    expected = np.zeros(200)
    expected[10:20] = expected[90:100] = 500000
    np.testing.assert_array_equal(read_values(output), expected)


@pytest.mark.parametrize("extra_flag", [256, 2048])
@pytest.mark.parametrize("model", ["aligned", "extended", "depth"])
def test_filtered_alignment_class_cannot_overwrite_primary_mate(
    tmp_path, extra_flag, model
):
    bam, output = tmp_path / "classes.bam", tmp_path / "out.bw"
    write_bam(
        bam,
        [
            record("pair", 10, 90, 99, 90),
            record("pair", 10, 90, 99 | extra_flag, 90),
            record("pair", 90, 10, 147, -90),
        ],
    )
    coverage_cli(
        str(bam),
        str(output),
        bin_size=1,
        aggregation="sum" if model == "depth" else "count",
        extend_reads=0 if model == "aligned" else 90,
        filter_by_overlap=True,
        whitelist={"chr1": [(10, 20)]},
        max_zooms=0,
        count_unit="fragment",
    )
    expected = np.zeros(200)
    if model == "aligned":
        expected[10:20] = expected[90:100] = 1
    else:
        expected[10:100] = 1
    np.testing.assert_array_equal(read_values(output), expected)


@pytest.mark.parametrize("threads", [1, 2])
def test_overlap_cache_eviction_preserves_exact_mate_decisions(tmp_path, threads):
    bam, output = tmp_path / "many.bam", tmp_path / "out.bw"
    reads = []
    for i in range(2100):
        left, right = 10 * i, 2000000 + 10 * i
        reads += [
            record(str(i), left, right, 99, right - left + 10),
            record(str(i), right, left, 147, left - right - 10),
        ]
    write_bam(bam, reads, (2100000,))
    coverage_cli(
        str(bam),
        str(output),
        bin_size=10,
        aggregation="count",
        filter_by_overlap=True,
        whitelist={"chr1": [(0, 21000)]},
        threads=threads,
        max_zooms=0,
    )
    expected = np.zeros(2100000)
    expected[:21000] = expected[2000000:2021000] = 1
    np.testing.assert_array_equal(read_values(output), expected)


def test_reciprocal_same_start_mates_without_read_bits_are_one_fragment(tmp_path):
    bam, output = tmp_path / "ambiguous.bam", tmp_path / "out.bw"
    write_bam(bam, [record("s", 20, 20, 35, 10), record("s", 20, 20, 19, -10)], (200,))
    coverage_cli(str(bam), str(output), bin_size=1, aggregation="count",
                 max_zooms=0, count_unit="fragment")
    expected = np.zeros(200)
    expected[20:30] += 1
    np.testing.assert_array_equal(read_values(output), expected)


def test_short_extension_fills_a_singletons_whole_span(tmp_path):
    bam, output = tmp_path / "short-extension.bam", tmp_path / "out.bw"
    reads = [
        record("forward", 10, -1, 0, 0),
        record("reverse", 30, -1, 16, 0),
        record("spliced", 50, -1, 0, 0,
               cigar=((0, 5), (3, 10), (0, 5))),
        record("discordant", 80, 120, 65, 0),
    ]
    write_bam(bam, reads)
    coverage_cli(
        str(bam), str(output), bin_size=1, aggregation="count",
        extend_reads=3, filter_mode="deeptools", max_zooms=0,
    )
    expected = np.zeros(200)
    for read in reads:
        expected[read.reference_start:read.reference_end] += 1
    np.testing.assert_array_equal(read_values(output), expected)


def test_false_proper_pair_flag_uses_singleton_model(tmp_path):
    bam, output = tmp_path / "false-proper.bam", tmp_path / "out.bw"
    write_bam(
        bam,
        [record("bad", 10, 50, 67, 50), record("bad", 50, 10, 131, -50)],
    )
    coverage_cli(
        str(bam), str(output), bin_size=1, aggregation="count",
        extend_reads=20, filter_mode="deeptools", max_zooms=0,
    )
    expected = np.zeros(200)
    expected[10:20] += 1
    expected[50:60] += 1
    np.testing.assert_array_equal(read_values(output), expected)


def test_auto_fragment_length_samples_beyond_coordinate_prefix(tmp_path):
    bam = tmp_path / "lengths.bam"
    reads = []
    for tid, (count, span) in enumerate(((60, 50), (200, 200))):
        for i in range(count):
            left = 10 + i * (span + 10)
            right = left + span - 10
            reads.extend([
                record(f"p{tid}-{i}", left, right, 99, span, tid=tid, mtid=tid),
                record(f"p{tid}-{i}", right, left, 147, -span, tid=tid, mtid=tid),
            ])
    write_bam(bam, reads, (10000, 50000))
    # The first records hold only 50 bp chr1 fragments; the sampled median
    # reflects the much larger chr2 group, so bare -e extends by 200.
    outputs = {}
    for name, extend in (("auto", []), ("explicit", ["200"])):
        outputs[name] = tmp_path / f"{name}.bw"
        bamCoverage.main(["-b", str(bam), "-o", str(outputs[name]), "-bs", "1",
                          "-p", "1", "--zoomLevels", "0", "--countUnit", "read",
                          "--normalizeUsing", "read-count", "--extendReads", *extend])
    assert outputs["auto"].read_bytes() == outputs["explicit"].read_bytes()


def test_strandedness_deduplicates_probe_queries_and_pair_mates(tmp_path):
    single = tmp_path / "single.bam"
    write_bam(single, [record("single", 20, -1, 0, 0)])
    assert inferred_strandedness(
        tmp_path, single, [("chr1", 15, 35, 1), ("chr1", 10, 40, 1)]) == "forward"
    # A base annotated on both strands is no evidence.
    assert inferred_strandedness(
        tmp_path, single, [("chr1", 15, 35, 1), ("chr1", 10, 40, -1)]) == "none"

    paired = tmp_path / "paired.bam"
    write_bam(
        paired,
        [record("pair", 20, 40, 99, 30), record("pair", 40, 20, 147, -30)],
    )
    assert inferred_strandedness(tmp_path, paired, [("chr1", 0, 100, 1)]) == "forward"


def test_strandedness_strict_pair_mode_ignores_discordant_evidence(tmp_path):
    bam = tmp_path / "mixed.bam"
    write_bam(
        bam,
        [
            record("good", 20, 40, 99, 30),
            record("good", 40, 20, 147, -30),
            record("bad", 80, 100, 81, 30),
            record("bad", 100, 80, 129, -30),
        ],
    )
    # Counting the discordant pair would make the evidence 50 % forward.
    assert inferred_strandedness(tmp_path, bam, [("chr1", 0, 150, 1)]) == "forward"


def test_strandedness_sample_bounds_dense_and_filtered_probes(tmp_path):
    bam = tmp_path / 'dense-probes.bam'
    reads = [record(f'read-{i}', 20 + i % 100, -1, 0, 0, mapq=10)
             for i in range(5000)]
    write_bam(bam, reads)
    probes = [('chr1', 0, 180, 1)] * 30
    assert inferred_strandedness(tmp_path, bam, probes) == 'forward'
    assert inferred_strandedness(
        tmp_path, bam, probes, '--minMappingQuality', '20') == 'none'


def test_strandedness_sample_visits_separated_probes_and_is_reproducible(tmp_path):
    bam = tmp_path / 'distributed-probes.bam'
    reads = [record(f'forward-{i}', 20 + i % 30, -1, 0, 0)
             for i in range(1000)]
    reads += [record(f'reverse-{i}', 20 + i % 30, -1, 16, 0, tid=1)
              for i in range(1000)]
    write_bam(bam, reads, (200, 200))
    probes = [('chr1', 0, 100, 1), ('chr2', 0, 100, 1)]
    # Half the evidence is antisense: no call, whichever probe comes first.
    assert inferred_strandedness(tmp_path, bam, probes) == 'none'
    assert inferred_strandedness(tmp_path, bam, probes[::-1]) == 'none'


@pytest.mark.parametrize('region_kind', ['whitelist', 'blacklist'])
@pytest.mark.parametrize('touch_exon', [False, True])
def test_overlap_spliced_distant_mate_is_exact(
    tmp_path, region_kind, touch_exon
):
    bam, out = tmp_path / 'spliced-distant.bam', tmp_path / 'out.bw'
    # Only the separate, distant mate touches the feature. Its intron must
    # never count as a touch, even though indexed queries retrieve the read.
    write_bam(bam, [record('pair', 10, 120000, 99, 140010),
                    record('pair', 120000, 10, 147, -140010,
                           cigar=((0, 10), (3, 20000), (0, 10)))], (150000,))
    region = (140010, 140020) if touch_exon else (120100, 120110)
    coverage_cli(
        str(bam), str(out), bin_size=1, aggregation='count',
        filter_by_overlap=True, threads=2, max_zooms=0,
        **{region_kind: {'chr1': [region]}},
    )
    expected = np.zeros(150000)
    if touch_exon == (region_kind == 'whitelist'):
        expected[10:20] = expected[120000:120010] = expected[140010:140020] = 1
    np.testing.assert_array_equal(read_values(out), expected)


def test_overlap_prefetch_capacity_preserves_exact_fallback(tmp_path):
    bam, out = tmp_path / 'dense-mates.bam', tmp_path / 'dense-mates.bw'
    # More useful identities than the bounded cache can hold. Only one omitted
    # identity needs a mate query, keeping this regression small and fast.
    reads = [record(f'filler-{i}', 10, 90, 99, 90) for i in range(33000)]
    reads += [record('target', 10, 50, 99, 50), record('target', 50, 10, 147, -50)]
    write_bam(bam, reads)
    coverage_cli(str(bam), str(out), bin_size=1,
                 aggregation='count', filter_by_overlap=True,
                 whitelist={'chr1': [(10, 11)]}, max_zooms=0)
    expected = np.zeros(200)
    expected[10:20] = 33001
    expected[50:60] = 1
    np.testing.assert_array_equal(read_values(out), expected)


@pytest.mark.parametrize("group", [None, "G" * 4096], ids=["no-read-group", "long-read-group"])
@pytest.mark.parametrize("region_kind", ["whitelist", "blacklist"])
def test_nonprimary_touch_is_independent_of_complete_template(tmp_path, region_kind, group):
    # The supplementary is judged on its own in both read-group cases.
    bam, output = tmp_path / "supplementary.bam", tmp_path / "out.bw"
    write_bam(
        bam,
        [
            record("pair", 10, 50, 99, 50, group=group),
            record("pair", 50, 10, 147, -50, group=group),
            record("pair", 100, 50, (99 & ~2) | 2048, 0, group=group),
        ],
        read_groups=("A", "B") if group is None else ("A", group),
    )
    coverage_cli(
        str(bam), str(output), bin_size=1, aggregation="count",
        filter_mode="deeptools", filter_by_overlap=True, max_zooms=0,
        **{region_kind: {"chr1": [(100, 110)]}},
    )
    expected = np.zeros(200)
    if region_kind == "whitelist":
        expected[100:110] = 1
    else:
        expected[10:20] = expected[50:60] = 1
    np.testing.assert_array_equal(read_values(output), expected)


@pytest.mark.parametrize("metric", ["CPM", "RPKM"])
@pytest.mark.parametrize("split", [False, True])
def test_empty_filtered_overlap_denominator_preserves_outputs(tmp_path, metric, split):
    bam, output, bed = tmp_path / "pair.bam", tmp_path / "out.bw", tmp_path / "keep.bed"
    write_bam(bam, [record("pair", 10, 50, 99, 50), record("pair", 50, 10, 147, -50)])
    # The fragment spans the BED interval, but neither aligned mate touches it.
    bed.write_text("chr1\t30\t40\n")
    outputs = (
        [tmp_path / "out.plus.bw", tmp_path / "out.minus.bw"] if split else [output]
    )
    for path in outputs:
        path.write_bytes(b"previous successful output")
    args = [
        "-b",
        str(bam),
        "-o",
        str(output),
        "--normalizeUsing",
        metric,
        "--normalizationDenominator",
        "filtered",
        "--whiteListFileName",
        str(bed),
        "--filterByOverlap",
    ]
    if split:
        args += ["--strandedness", "forward", "--filterRNAstrand", "split"]
    with pytest.raises(SystemExit, match="denominator is zero"):
        bamCoverage.main(args)
    for path in outputs:
        assert path.read_bytes() == b"previous successful output"


# From audit followup 2026 09 12.

@pytest.fixture()
def coverage_isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path / 'config'))


@pytest.mark.usefixtures('coverage_isolated_config')
@pytest.mark.parametrize('include_exon', [False, True])
@pytest.mark.parametrize('paired', [False, True])
@pytest.mark.parametrize('gap_op', [2, 3])
def test_skipped_intron_is_not_strandedness_evidence(tmp_path, include_exon, paired, gap_op):
    bam = tmp_path / 'spliced.bam'
    reads = [record('r', 10, 140 if paired else -1, 99 if paired else 0, 140 if paired else 0, mtid=0 if paired else -1, cigar=((0, 10), (gap_op, 100), (0, 10)))]
    if paired:
        reads.append(record('r', 140, 10, 147, -140))
    write_bam(bam, reads)
    probes = [('chr1', 50, 60, -1)]
    if include_exon:
        probes += [('chr1', 10, 20, 1)]
        if paired:
            probes += [('chr1', 140, 150, 1)]
    # Read in the antisense gap alone, the template would call reverse.
    expected = 'forward' if include_exon else 'none'
    assert inferred_strandedness(tmp_path, bam, probes) == expected


@pytest.fixture
def coverage_mixed_bam(tmp_path):
    path = tmp_path / 'mixed.bam'
    reads = []
    cigars = [((0, 23),), ((0, 10), (3, 35), (0, 10)), ((4, 3), (0, 8), (1, 2), (0, 9)), ((0, 8), (2, 4), (0, 13))]
    for tid in range(2):
        for i in range(24):
            flag = (16 if i % 2 else 0) | (1024 if i % 7 == 0 else 0)
            reads.append(record(f'r{tid}-{i}', i * 9, -1, flag, 0, mtid=-1, tid=tid, mapq=20 if i % 3 == 0 else 60, cigar=cigars[i % len(cigars)]))
    write_bam(path, reads, (300, 400))
    return (path, reads)


coverage_FILTERS = [[], ['--minMappingQuality', '30'], ['--samFlagInclude', '16'], ['--samFlagExclude', '1024'], ['--minFragmentLength', '22'], ['--maxFragmentLength', '22']]


def eligible(read, args):
    if not args:
        return True
    option, value = (args[0], int(args[1]))
    length = sum((n for op, n in read.cigartuples if op in (0, 2, 7, 8)))
    return {'--minMappingQuality': read.mapping_quality >= value, '--samFlagInclude': read.flag & value == value, '--samFlagExclude': not read.flag & value, '--minFragmentLength': length >= value, '--maxFragmentLength': length <= value}[option]


@pytest.mark.usefixtures('coverage_isolated_config')
@pytest.mark.parametrize('filter_args', coverage_FILTERS)
@pytest.mark.parametrize('metric', ['read-count', 'CPM', 'RPKM'])
@pytest.mark.parametrize('bin_size', [1, 10])
def test_mixed_cigar_filtered_normalization_matches_oracle_and_upstream(tmp_path, coverage_mixed_bam, filter_args, metric, bin_size):
    bam, reads = coverage_mixed_bam
    kept = [read for read in reads if eligible(read, filter_args)]
    expected = [np.zeros(300), np.zeros(400)]
    factor = {'read-count': 1, 'CPM': 1000000.0 / len(kept), 'RPKM': 1000000000.0 / (len(kept) * bin_size)}[metric]
    for read in kept:
        touched = set()
        position = read.reference_start
        for op, length in read.cigartuples:
            if op in (0, 7, 8):
                touched.update(range(position // bin_size, (position + length - 1) // bin_size + 1))
            if op in (0, 2, 3, 7, 8):
                position += length
        for b in touched:
            expected[read.reference_id][b * bin_size:(b + 1) * bin_size] += factor
    plus, upstream = (tmp_path / 'plus.bw', tmp_path / 'original.bw')
    common = ['-b', str(bam), '-bs', str(bin_size), '-p', '1', *filter_args]
    # The length filters measure single reads as deepTools does (M+D+=+X):
    # --edgeGaps deeptools keeps this upstream comparison exact.
    edge_gaps = ['--edgeGaps', 'deeptools'] if 'FragmentLength' in ' '.join(filter_args) else []
    bamCoverage.main(common + edge_gaps + ['-o', str(plus), '--normalizeUsing', metric, '--normalizationDenominator', 'filtered', '--zoomLevels', '0'])
    original('bamCoverage', common + ['-o', str(upstream), '--normalizeUsing', 'None' if metric == 'read-count' else metric, '--exactScaling'])
    for tid, oracle in enumerate(expected):
        actual, reference = (read_values(plus, f'chr{tid + 1}'), read_values(upstream, f'chr{tid + 1}'))
        np.testing.assert_allclose(actual, oracle, rtol=1.3e-07, atol=0)
        np.testing.assert_allclose(actual, reference, rtol=5.2e-06, atol=1e-06)


def _upstream_scenario_bam(path, kind):
    """Tiny one-chromosome BAMs (3 kb, below upstream's 50 kb sampling window)
    of plain 30 bp alignments, so no read is longer than any extension."""
    reads = []
    if kind == 'single':
        # Two reads lie wholly inside the blacklist 1000-1200, two cross its edges.
        starts = [50, 200, 350, 500, 650, 800, 990, 1050, 1100, 1180, 1400, 1700, 2000, 2300]
        reads = [record(f's{i}', s, -1, 16 if i % 3 else 0, 0, mtid=-1, cigar=((0, 30),)) for i, s in enumerate(starts)]
    else:
        # dUTP pairs, unbalanced between transcript strands: six forward
        # (flags 163/83) and three reverse (99/147) transcripts.
        tlens = [100] * 7 + [300, 600] if kind == 'long' else [100] * 9
        for i, tlen in enumerate(tlens):
            start = 60 + i * 290
            first, second = (163, 83) if i % 3 else (99, 147)
            reads += [record(f'p{i}', start, start + tlen - 30, first, tlen, cigar=((0, 30),)),
                      record(f'p{i}', start + tlen - 30, start, second, -tlen, cigar=((0, 30),))]
        if kind == 'blackpair':
            # Read 1 lies wholly inside the blacklist 1000-1200, its mate outside.
            reads += _pair('b', 1150, 1300)
        if kind == 'flagged':
            # Secondary, supplementary and duplicate-flagged alignments.
            reads += [record('p1', 700, 350, 163 | 256, 100, mapq=0, cigar=((0, 30),)),
                      record('p2', 1500, 640, 83 | 2048, 0, cigar=((0, 30),)),
                      record('d0', 60, 130, 99 | 1024, 100, cigar=((0, 30),)),
                      record('d0', 130, 60, 147 | 1024, -100, cigar=((0, 30),)),
                      record('d1', 940, 870, 83 | 1024, -100, cigar=((0, 30),))]
    write_bam(path, reads, (3000,))
    return reads


READ_CPM = ['--countUnit', 'read', '--normalizeUsing', 'CPM', '--normalizationDenominator', 'filtered']
UPSTREAM_CPM = ['--normalizeUsing', 'CPM', '--exactScaling']
LONG_PAIR = ['--countUnit', 'read', '--filterMode', 'deeptools', '--normalizeUsing', 'read-count']


@pytest.mark.usefixtures('coverage_isolated_config')
@pytest.mark.parametrize('kind,ours,theirs,ratio', [
    pytest.param('single', ['--normalizeUsing', 'CPM', '--normalizationDenominator', 'filtered', '-bl', 'BED'], UPSTREAM_CPM + ['-bl', 'BED'], 1, id='filtered_denominator_leaves_out_reads_inside_blacklist'),
    pytest.param('single', ['--normalizeUsing', 'CPM', '-bl', 'BED'], UPSTREAM_CPM + ['-bl', 'BED'], 12 / 14, id='library_denominator_still_counts_reads_inside_blacklist'),
    pytest.param('long', LONG_PAIR + ['--extendReads'], None, 1, id='pair_beyond_4x_inferred_length_fills_observed_span'),
    pytest.param('long', LONG_PAIR + ['--extendReads', '60'], None, 1, id='pair_beyond_4x_given_length_fills_observed_span'),
    pytest.param('long', LONG_PAIR + ['--extendReads', '60', '--maxFragmentLength', '400'], ['--normalizeUsing', 'None', '--extendReads', '60', '--maxFragmentLength', '400'], 1, id='maxFragmentLength_replaces_pair_limit'),
    pytest.param('pairs', ['--collapse', '5prime', '--countUnit', 'read', '--strandedness', 'none', '--samFlagInclude', 'READ1,REVERSE', 'READ2,^REVERSE', '--normalizeUsing', 'read-count'], ['--Offset', '1', '--filterRNAstrand', 'forward', '--normalizeUsing', 'None'], 1, id='readme_5prime_recipe_equals_offset_1'),
    pytest.param('flagged', ['--filterMode', 'deeptools', '--countUnit', 'read', '--normalizeUsing', 'read-count'], ['--normalizeUsing', 'None'], 1, id='deeptools_filter_mode_counts_flagged_alignments'),
    pytest.param('flagged', ['--filterMode', 'deeptools'] + READ_CPM, UPSTREAM_CPM, 1, id='deeptools_filter_mode_filtered_cpm'),
    pytest.param('pairs', ['--strandedness', 'reverse', '--filterRNAstrand', 'forward'] + READ_CPM, UPSTREAM_CPM + ['--filterRNAstrand', 'forward'], 1, id='reverse_strandedness_forward_filtered_cpm'),
    pytest.param('pairs', ['--strandedness', 'reverse', '--filterRNAstrand', 'reverse'] + READ_CPM, UPSTREAM_CPM + ['--filterRNAstrand', 'reverse'], 1, id='reverse_strandedness_reverse_filtered_cpm'),
    pytest.param('pairs', ['--strandedness', 'reverse', '--filterRNAstrand', 'split'] + READ_CPM, UPSTREAM_CPM, 1, id='reverse_strandedness_split_filtered_cpm'),
    pytest.param('blackpair', ['--filterMode', 'deeptools', '--extendReads', '100', '-bl', 'BED'] + READ_CPM, None, 1, id='extended_pair_survives_blacklist_mask_and_counts_both_reads'),
])
def test_synthetic_scenarios_match_upstream(tmp_path, kind, ours, theirs, ratio):
    # One function for several upstream scenarios: test_mixed_cigar_filtered_normalization_matches_oracle_and_upstream
    # is single-end on a fixed BAM and could not hold pairs, blacklists or strand runs.
    bam, bed = tmp_path / 'reads.bam', tmp_path / 'black.bed'
    reads = _upstream_scenario_bam(bam, kind)
    bed.write_bytes(b'chr1\t1000\t1200\n')
    ours = [str(bed) if a == 'BED' else a for a in ours]
    common = ['-b', str(bam), '-bs', '1', '-p', '1']
    bamCoverage.main(common + ours + ['-o', str(tmp_path / 'ours.bw'), '--zoomLevels', '0'])
    if theirs is None:
        expected = np.zeros(3000)
        for forward, reverse in zip(reads[::2], reads[1::2]):
            expected[forward.reference_start:reverse.reference_end] += 2
        if kind == 'blackpair':
            # Every pair reaches an unmasked bin, so each mate counts in CPM.
            expected[1000:1200] = 0
            expected *= 1e6 / len(reads)
        np.testing.assert_allclose(read_values(tmp_path / 'ours.bw'), expected, rtol=1.3e-07, atol=0)
        return
    theirs = [str(bed) if a == 'BED' else a for a in theirs]
    split = 'split' in ours
    pairs = [('ours.plus.bw', 'forward'), ('ours.minus.bw', 'reverse')] if split else [('ours.bw', None)]
    for name, strand in pairs:
        upstream = tmp_path / f'upstream_{strand}.bw'
        original('bamCoverage', common + theirs + (['--filterRNAstrand', strand] if strand else []) + ['-o', str(upstream)])
        # Upstream leaves blacklisted bases without data; bamCoverageR writes 0 there.
        actual, reference = read_values(tmp_path / name), np.nan_to_num(read_values(upstream))
        assert reference.any()
        np.testing.assert_allclose(actual, reference * ratio, rtol=5.2e-06, atol=1e-06, err_msg=name)


def _pair(name, left, right, tlen=None, length=30):
    tlen = tlen or right + length - left
    return [record(name, left, right, 99, tlen, cigar=((0, length),)),
            record(name, right, left, 147, -tlen, cigar=((0, length),))]


SPLICED = ((0, 30), (3, 100), (0, 30))
BL = [(1000, 1200)]
DOVETAIL = [record('d', 30, 40, 147, -30, cigar=((0, 20),)), record('d', 40, 30, 99, 30, cigar=((0, 20),))]


@pytest.mark.usefixtures('coverage_isolated_config')
@pytest.mark.parametrize('reads,options,black,white,counted,probe', [
    pytest.param([record('s', 1150, -1, 0, 0, mtid=-1, cigar=SPLICED)], [], BL, None, 1, None, id='spliced_read_with_one_block_outside_blacklist_counts'),
    pytest.param([record('a', 1170, -1, 0, 0, mtid=-1, cigar=((0, 30),)), record('b', 1171, -1, 0, 0, mtid=-1, cigar=((0, 30),))], [], BL, None, 1, None, id='read_ending_at_blacklist_end_left_out_one_base_beyond_counts'),
    pytest.param([record('a', 1085, -1, 0, 0, mtid=-1, cigar=((0, 30),))], [], [(1000, 1100), (1100, 1200)], None, 0, None, id='read_covered_by_adjacent_blacklist_intervals_left_out'),
    pytest.param([record('a', 500, -1, 0, 0, mtid=-1, cigar=((0, 30),)), record('b', 1090, -1, 0, 0, mtid=-1, cigar=((0, 30),))], [], None, [(1000, 1100), (2400, 2600)], 1, None, id='read_outside_whitelist_left_out_partly_inside_counts'),
    pytest.param([record('a', 1150, -1, 0, 0, mtid=-1, cigar=((0, 30),))], ['--extendReads', '100'], BL, None, 0, (1220, 0), id='read_inside_blacklist_left_out_although_extension_leaves_it'),
    pytest.param(_pair('a', 1150, 1300), ['--extendReads', '100'], BL, None, 2, (1250, 2), id='read_unit_pair_survives_blacklist_mask_both_mates_fill'),
    pytest.param(_pair('a', 1150, 1300), ['--countUnit', 'fragment', '--extendReads', '100'], BL, None, 1, (1250, 1), id='fragment_reaching_out_of_blacklist_counts_once_cropped'),
    pytest.param([record('a', 1150, -1, 0, 0, mtid=-1, cigar=((0, 30),))], ['--countUnit', 'fragment', '--extendReads', '100'], BL, None, 0, (1220, 0), id='fragment_unit_single_read_inside_blacklist_left_out_although_extension_leaves_it'),
    pytest.param([record('a', 900, -1, 0, 0, mtid=-1, cigar=((0, 30),))], ['--extendReads', '150'], None, [(1000, 1100), (2400, 2600)], 0, (1040, 0), id='read_outside_whitelist_left_out_although_extension_reaches_it'),
    pytest.param(_pair('a', 1100, 1300) + _pair('b', 1020, 1150), ['--countUnit', 'fragment'], BL, None, 1, None, id='fragment_with_one_mate_outside_counts_once_inside_left_out'),
    pytest.param(_pair('a', 1070, 1200), ['--countUnit', 'fragment'], [(1000, 1100), (1200, 1300)], None, 0, None, id='fragment_mates_inside_blacklist_left_out'),
    pytest.param(_pair('a', 1070, 1200), ['--countUnit', 'fragment', '--extendReads'], [(1000, 1100), (1200, 1300)], None, 1, None, id='filled_fragment_leaving_blacklist_counts'),
    pytest.param(_pair('a', 1170, 1250), ['--countUnit', 'fragment', '--collapse', '5prime', '--strandedness', 'forward'], BL, None, 0, None, id='collapsed_position_in_blacklist_left_out'),
    pytest.param([record('a', 1190, -1, 0, 0, mtid=-1, cigar=((0, 30),))], ['--filterByOverlap'], BL, None, 0, None, id='filter_by_overlap_drops_touching_read'),
    pytest.param(_pair('a', 1150, 1350), ['--filterByOverlap', '--extendReads', '100'], BL, None, 0, ((1160, 0), (1300, 0)), id='overlap_drops_pair_with_touching_mate_in_read_unit'),
    pytest.param(_pair('a', 1150, 1350), ['--countUnit', 'fragment', '--extendReads', '100', '--filterByOverlap'], BL, None, 0, ((1160, 0), (1300, 0)), id='overlap_drops_pair_with_touching_mate_in_fragment_unit'),
    pytest.param(_pair('a', 1050, 1250), ['--filterByOverlap'], None, [(1100, 1200), (2400, 2600)], 0, ((1060, 0), (1260, 0)), id='overlap_intron_whitelist_ignores_gap_without_sequenced_base'),
    pytest.param(_pair('a', 1150, 1350), ['--filterByOverlap'], None, [(1100, 1200), (2400, 2600)], 2, ((1160, 1), (1360, 1)), id='overlap_intron_whitelist_keeps_whole_pair_with_mate_in_intron'),
    pytest.param(_pair('a', 1150, 1350), ['--filterByOverlap', '--strandedness', 'forward', '--featureTouchStrand', 'antisense'], [(1000, 1200, '-')], None, 0, ((1160, 0), (1360, 0)), id='overlap_antisense_blacklist_drops_both_mates'),
    pytest.param(_pair('a', 1150, 1350), ['--filterByOverlap', '--strandedness', 'forward', '--featureTouchStrand', 'sense'], [(1000, 1200, '-')], None, 2, ((1160, 1), (1360, 1)), id='overlap_opposite_strand_blacklist_keeps_both_mates'),
    pytest.param([record('a', 1150, -1, 0, 0, mtid=-1, cigar=((0, 30),)), record('b', 1190, -1, 0, 0, mtid=-1, cigar=((0, 30),))], [], BL, None, 1, ((1160, 0), (1210, 1)), id='without_overlap_flag_blacklist_masks_touching_read'),
    # Extension length does not limit a proper pair. With overlap filtering
    # the whitelist touches only the first mate, so both placements fill the gap.
    pytest.param(_pair('p', 10, 110, length=10), ['--filterByOverlap', '--extendReads', '26'], None, [(10, 20), (2400, 2600)], 2, ((25, 2), (105, 2)), id='overlap_keeps_proper_pair_beyond_four_times_extension'),
    pytest.param(_pair('p', 10, 110, length=10), ['--filterByOverlap', '--extendReads', '20', '--maxFragmentLength', '200'], None, [(10, 20), (2400, 2600)], 2, ((25, 2), (105, 2)), id='overlap_pair_within_max_fragment_length_kept_together'),
    pytest.param([record('p', 10, 110, 97, 110), record('p', 110, 10, 145, -110)], ['--filterByOverlap'], None, [(10, 20), (2400, 2600)], 1, ((15, 1), (115, 0)), id='overlap_proper_bit_clear_judged_per_mate'),
    pytest.param([record('p', 10, 110, 67, 110), record('p', 110, 10, 131, -110)], ['--filterByOverlap'], None, [(10, 20), (2400, 2600)], 1, ((15, 1), (115, 0)), id='overlap_ff_pair_judged_per_mate'),
    # Dovetail: the reverse mate ends at 50 and the forward mate starts at 40.
    # Only [40,50) was sequenced; neither adapter overhang can admit a fragment.
    pytest.param(DOVETAIL, ['--countUnit', 'fragment'], None, [(32, 33), (2400, 2600)], 0, ((32, 0), (40, 0)), id='dovetailed_fragment_ignores_whitelist_touching_only_adapter'),
    pytest.param(DOVETAIL, ['--countUnit', 'fragment', '--extendReads', '40'], None, [(32, 33), (2400, 2600)], 0, ((32, 0), (40, 0)), id='extended_dovetailed_fragment_ignores_whitelist_touching_only_adapter'),
    pytest.param(DOVETAIL, ['--countUnit', 'fragment'], None, [(42, 43), (2400, 2600)], 1, ((32, 0), (40, 0), (42, 1)), id='dovetailed_fragment_kept_by_whitelist_inside_clipped_span'),
    pytest.param(DOVETAIL, ['--countUnit', 'fragment', '--extendReads', '40'], None, [(42, 43), (2400, 2600)], 1, ((32, 0), (40, 0), (42, 1)), id='extended_dovetailed_fragment_kept_by_whitelist_inside_clipped_span'),
    pytest.param([record('d', 80, 100, 147, -70, cigar=((0, 50),)), record('d', 100, 80, 99, 70, cigar=((0, 50),))], ['--countUnit', 'fragment'], [(100, 150)], None, 0, ((90, 0), (120, 0)), id='dovetailed_fragment_wholly_masked_after_adapter_clipping'),
    # Read unit, --extendReads --skipIntrons: neither mate's completed shape puts a base
    # inside the whitelist, so the filtered count leaves both out.
    pytest.param([record('p', 10, 20, 99, 40, cigar=((0, 5), (3, 20), (0, 5))), record('p', 20, 10, 147, -40, cigar=((0, 5), (3, 20), (0, 5)))], ['--extendReads', '40', '--skipIntrons'], None, [(20, 25), (35, 40), (2400, 2600)], 0, ((22, 0), (37, 0)), id='read_unit_completed_shape_outside_whitelist_left_out'),
    # Read-unit collapse emits only the position of a read the mask kept.
    pytest.param([record('s', 10, -1, 0, 0, mtid=-1, cigar=((0, 10), (3, 80), (0, 10)))], ['--collapse', 'center'], None, [(60, 61), (2400, 2600)], 0, (60, 0), id='read_unit_collapse_of_read_outside_whitelist_left_out'),
    pytest.param([record('s', 100, -1, 0, 0, mtid=-1, cigar=((0, 10), (3, 80), (0, 10)))], ['--collapse', 'center'], [(100, 110), (190, 200)], None, 0, (150, 0), id='read_unit_collapse_of_read_inside_blacklist_left_out'),
    # Only the supplementary touches the whitelist. Neither primary mate nor
    # the mate-unmapped read sharing its QNAME inherits that overlap.
    pytest.param(_pair('t', 10, 50, tlen=50, length=10) + [record('t', 100, 50, 99 | 2048, 50), record('t', 50, 50, 73, 0)], ['--filterMode', 'deeptools', '--filterByOverlap'], None, [(100, 110), (2400, 2600)], 1, ((15, 0), (55, 0), (105, 1)), id='only_touching_supplementary_reaches_whitelist'),
])
def test_filtered_denominator_counts_units_that_reach_the_track(tmp_path, reads, options, black, white, counted, probe):
    # The filtered denominator counts a read or fragment only if it puts at least
    # one base on the track after the blacklist and whitelist masks. A control
    # pair at 2500 gives 1e6 / D wherever it alone covers the track.
    bam, out = tmp_path / 'reads.bam', tmp_path / 'out.bw'
    write_bam(bam, reads + _pair('control', 2500, 2570), (3000,))
    args = ['-b', str(bam), '-o', str(out), '-bs', '1', '--normalizeUsing', 'CPM',
            '--normalizationDenominator', 'filtered', '--countUnit', 'read', *options]
    for flag, regions in (('-bl', black), ('-wl', white)):
        if regions:
            path = tmp_path / f'{flag[1:]}.bed'
            path.write_text(''.join('\t'.join(['chr1', str(r[0]), str(r[1])] + (['.', '0', r[2]] if len(r) > 2 else [])) + '\n' for r in regions))
            args += [flag, str(path)]
    bamCoverage.main(args)
    fragments = 'fragment' in options
    units = 1 if fragments else 2  # the control pair in its unit
    depth = 2 if '--extendReads' in options and not fragments else 1  # both mates cover the fragment
    values = read_values(out)
    assert np.nanmax(values[2400:2700]) == pytest.approx(depth * 1e6 / (units + counted), rel=1e-6)
    probes = [probe] if probe and isinstance(probe[0], int) else probe or []
    for position, units_there in probes:  # track depth at bases only the case's units reach
        assert values[position] == pytest.approx(units_there * 1e6 / (units + counted), rel=1e-6, abs=1e-9), position


def _paired_split_bin_oracle(tmp_path, metric, touch_mode, extend, count_unit):
    """Counting fragments, each retained fragment counts once per bin over the
    union of its retained mates' blocks (once over its span with -e), and the
    filtered CPM/RPKM denominator counts fragments. Counting reads, each
    retained mate counts (with -e, each over the fragment span). Each split
    output divides by its own strand's filtered count. Mask admission uses
    the observed span of a proper pair and the aligned blocks of a lone
    mate. The filtered count requires a completed placement in a kept bin."""
    fragments = count_unit == 'fragment'
    length, bin_size = (997, 13)
    bam, plus, minus = (tmp_path / name for name in ('pairs.bam', 'plus.bw', 'minus.bw'))
    white = [(40, 300, 1), (340, 650, -1), (700, 990, 0)]
    black = [(135, 145, 0), (515, 555, 1), (835, 845, -1)]
    pairs = []
    for i, start in enumerate(range(10, 900, 30)):
        flags = (99, 147) if i % 2 == 0 else (163, 83)
        pair = [record(f'pair{i}', start, start + 60, flags[0], 80, mapq=20 if i % 3 == 0 else 60, cigar=((0, 10), (3, 30), (0, 10))), record(f'pair{i}', start + 60, start, flags[1] | (1024 if i % 7 == 0 else 0), -80, cigar=((0, 20),))]
        pairs.append((start, pair))
    write_bam(bam, [read for _, pair in pairs for read in pair], (length,))

    def touches(reads, features, strand):
        for read in reads:
            for begin, end in read.get_blocks():
                for first, last, orientation in features:
                    strand_ok = orientation == 0 or touch_mode == 'ignore' or (orientation == strand if touch_mode == 'sense' else orientation != strand)
                    if strand_ok and begin < last and (first < end):
                        return True
        return False
    widths = np.array([min(bin_size, length - b) for b in range(0, length, bin_size)])
    # Masking: a bin is kept when it overlaps the whitelist and no blacklist interval.
    unmasked = [touch_mode != 'mask' or (
        any(first < b * bin_size + width and b * bin_size < last for first, last, _ in white) and
        not any(first < b * bin_size + width and b * bin_size < last for first, last, _ in black))
        for b, width in enumerate(widths)]

    def reaches(blocks):
        """The blocks put at least one base in a kept bin."""
        return any(unmasked[b] and first < b * bin_size + width and b * bin_size < last
                   for first, last in blocks for b, width in enumerate(widths))
    expected = np.zeros((2, len(widths)))
    read_count = metric not in ('coverage-mean', 'coverage-sum')
    denominator = np.zeros(2)
    for start, pair in pairs:
        retained = [r for r in pair if r.mapping_quality >= 30 and not r.is_duplicate]
        if not retained:
            continue
        read = retained[0]
        strand = -1 if read.is_reverse != read.is_read2 else 1
        span = [(start, start + 80)]
        by_read = [r.get_blocks() for r in retained]
        observed = span if len(retained) == 2 else by_read[0]
        if touch_mode == 'mask':
            if not reaches(observed):
                continue
        elif not touches(retained, white, strand) or touches(retained, black, strand):
            continue
        stream = 0 if strand == 1 else 1
        if extend:
            units = [span] * (1 if fragments else len(retained))
        elif fragments:
            units = [[block for blocks in by_read for block in blocks]]
        else:
            units = by_read
        # The filtered count takes the units that put a base on the track.
        denominator[stream] += sum(map(reaches, units))
        for blocks in units:
            for b, width in enumerate(widths):
                begin, end = (b * bin_size, b * bin_size + width)
                overlaps = [max(0, min(end, last) - max(begin, first)) for first, last in blocks]
                expected[stream, b] += int(any(overlaps)) if read_count else sum(overlaps)
    if touch_mode == 'mask':
        for b, width in enumerate(widths):
            begin, end = (b * bin_size, b * bin_size + width)
            has_white = any((first < end and begin < last for first, last, _ in white))
            has_black = any((first < end and begin < last for first, last, _ in black))
            if not has_white or has_black:
                expected[:, b] = 0
    if metric == 'coverage-mean':
        expected /= widths
    elif metric == 'CPM':
        expected *= 1000000.0 / denominator[:, None]
    elif metric == 'RPKM':
        expected *= 1000000000.0 / denominator[:, None] / widths
    elif metric == 'BPM':
        expected *= 1000000.0 / expected.sum()
    expected[0] *= 3
    expected[1] *= -6
    normalization = metric.lower() if metric in ('CPM', 'RPKM', 'BPM') else 'none'
    aggregation = 'count' if read_count else 'mean' if metric == 'coverage-mean' else 'sum'
    coverage_cli(str(bam), str(plus), str(minus), bin_size=bin_size, aggregation=aggregation, min_mapping_quality=30, ignore_duplicates=True, strandedness='forward', filter_rna_strand='split', whitelist={'chr1': white}, blacklist={'chr1': black}, filter_by_overlap=touch_mode != 'mask', feature_touch_strand='ignore' if touch_mode == 'mask' else touch_mode, normalization=normalization, normalization_denominator='filtered', scale_factor=3, scale_factor_minus=-2, extend_reads=100 if extend else 0, threads=3, max_zooms=0, count_unit=count_unit)
    for output, oracle in zip((plus, minus), expected):
        np.testing.assert_allclose(read_values(output), np.repeat(oracle, widths), rtol=1.4e-07, atol=0)


@pytest.mark.usefixtures('coverage_isolated_config')
@pytest.mark.parametrize('metric', ['coverage-mean', 'coverage-sum', 'read-count', 'CPM', 'RPKM', 'BPM'])
@pytest.mark.parametrize('touch_mode', ['mask', 'ignore', 'sense', 'antisense'])
@pytest.mark.parametrize('extend', [False, True])
def test_paired_split_overlap_metrics_against_independent_bin_oracle(tmp_path, metric, touch_mode, extend):
    _paired_split_bin_oracle(tmp_path, metric, touch_mode, extend, 'fragment')


@pytest.mark.usefixtures('coverage_isolated_config')
@pytest.mark.parametrize('metric', ['coverage-mean', 'coverage-sum', 'read-count', 'CPM', 'RPKM', 'BPM'])
@pytest.mark.parametrize('touch_mode', ['mask', 'ignore', 'sense', 'antisense'])
@pytest.mark.parametrize('extend', [False, True])
def test_read_mode_paired_split_metrics_count_each_mate(tmp_path, metric, touch_mode, extend):
    _paired_split_bin_oracle(tmp_path, metric, touch_mode, extend, 'read')


# From equivalence regressions.

@pytest.mark.parametrize('metric', ['count', 'mean', 'sum', 'cpm', 'rpkm'])
@pytest.mark.parametrize('strand', ['forward', 'reverse'])
@pytest.mark.parametrize('touch', ['ignore', 'sense', 'antisense'])
def test_overlap_union_cigar_strand_filters_and_normalizations(tmp_path, metric, strand, touch):
    bam, output = (tmp_path / 'reads.bam', tmp_path / 'plus.bw')
    reads = []
    for i in range(18):
        start = 8 + i * 18
        flags = (99, 147) if i % 2 == 0 else (163, 83)
        for side in [0, 1]:
            reads.append(record(f'r{i}', start + side * 28, start + (1 - side) * 28, flags[side] | (1024 if (i + side) % 11 == 0 else 0), 38 if side == 0 else -38, mapq=0 if (i + side) % 7 == 0 else 60, cigar=((0, 3), (3 if i % 2 else 2, 4), (0, 3))))
    write_bam(bam, reads, lengths=(401,))
    whitelist = [(a, a + 6, s) for a, s in [(12, 1), (47, -1), (84, 0), (119, 1), (163, -1), (208, 0), (271, 1), (307, -1)]]
    blacklist = [(55, 59, 0), (192, 196, 1), (311, 314, -1)]
    eligible = [r for r in reads if r.mapping_quality >= 30 and (not r.flag & 1024)]

    def transcript(r):
        sign = -1 if r.is_reverse else 1
        if r.is_read2:
            sign *= -1
        return sign if strand == 'forward' else -sign

    def touching(r, features):
        return any((a < end and b > start and (touch == 'ignore' or s == 0 or s == transcript(r) * (1 if touch == 'sense' else -1)) for a, b in r.get_blocks() for start, end, s in features))
    by_name = {}
    for r in eligible:
        by_name.setdefault(r.query_name, []).append(r)
    kept = [r for pair in by_name.values() if any((touching(x, whitelist) for x in pair)) and (not any((touching(x, blacklist) for x in pair))) for r in pair]
    assert kept
    normalized = metric in ['cpm', 'rpkm']
    coverage_cli(str(bam), str(output), bin_size=7, aggregation='count' if normalized else metric, min_mapping_quality=30, ignore_duplicates=True, strandedness=strand, filter_by_overlap=True, feature_touch_strand=touch, whitelist={'chr1': whitelist}, blacklist={'chr1': blacklist}, threads=2, normalization=metric if normalized else 'none', normalization_denominator='filtered')
    bins = np.zeros(math.ceil(401 / 7))
    for r in kept:
        if metric in ['count', 'cpm', 'rpkm']:
            touched = {i for a, b in r.get_blocks() for i in range(a // 7, (b - 1) // 7 + 1)}
            bins[list(touched)] += 1
        else:
            for a, b in r.get_blocks():
                for pos in range(a, b):
                    bins[pos // 7] += 1
    widths = np.minimum(7, 401 - 7 * np.arange(len(bins)))
    if metric == 'mean':
        bins /= widths
    if metric == 'cpm':
        bins *= 1000000.0 / len(kept)
    if metric == 'rpkm':
        bins *= 1000000000.0 / (len(kept) * widths)
    np.testing.assert_allclose(read_values(output), np.repeat(bins, widths), rtol=2e-07, atol=1e-07)


@pytest.mark.parametrize('region_kind', ['whitelist', 'blacklist'])
@pytest.mark.parametrize('normalization', ['none', 'cpm'])
def test_e07_supplementary_read_does_not_inherit_primary_mates_overlap(tmp_path, region_kind, normalization):
    bam, output = (tmp_path / 'reads.bam', tmp_path / 'out.bw')
    write_bam(bam, [record('pair', 10, 50, 99, 50), record('pair', 50, 10, 147, -50), record('pair', 100, 50, 99 & ~2 | 2048, 0), record('control', 160, -1, 0, 0)])
    coverage_cli(str(bam), str(output), bin_size=1, aggregation='count', filter_mode='deeptools', filter_by_overlap=True, normalization=normalization, normalization_denominator='filtered', **{region_kind: {'chr1': [(50, 60)]}})
    expected = np.zeros(200)
    if region_kind == 'whitelist':
        expected[10:20] = expected[50:60] = 1
    else:
        expected[100:110] = expected[160:170] = 1
    kept = 2
    if normalization == 'cpm':
        expected *= 1000000.0 / kept
    np.testing.assert_allclose(read_values(output), expected, rtol=2e-07)


# From parity audit regressions.

def make_bam(path, records, lengths=(200,)):
    """Records: tid, start, flag, mapq, TLEN, mate position, CIGAR tuples."""
    with pysam.AlignmentFile(str(path), 'wb', header={'HD': {'SO': 'coordinate'}, 'SQ': [{'SN': f'chr{i + 1}', 'LN': length} for i, length in enumerate(lengths)]}) as handle:
        for i, (tid, start, flag, mapq, tlen, mate, cigar) in enumerate(records):
            read = pysam.AlignedSegment()
            read.query_name = 'pair' if flag & 1 else f'r{i}'
            read.query_sequence = 'A' * sum((n for op, n in cigar if op in (0, 1, 4, 7, 8)))
            read.reference_id, read.reference_start = (tid, start)
            read.flag, read.mapping_quality, read.cigartuples = (flag, mapq, cigar)
            if flag & 1:
                read.template_length = tlen
                read.next_reference_id, read.next_reference_start = (tid, mate)
            handle.write(read)
    pysam.index(str(path))


def values(path, chrom='chr1'):
    with pyBigWig.open(str(path)) as bw:
        return np.asarray(bw.values(chrom, 0, bw.chroms(chrom)))


@pytest.mark.parametrize('filter_args', [[], ['--samFlagInclude', '64'], ['--samFlagInclude', '128'], ['--minMappingQuality', '30']])
@pytest.mark.parametrize('metric', ['read-count', 'CPM', 'RPKM'])
@pytest.mark.parametrize('implementation', ['plus', 'original'])
def test_p01_extended_pairs_honor_each_mates_filters(tmp_path, filter_args, metric, implementation):
    bam, upstream, plus = [tmp_path / name for name in ('pair.bam', 'original.bw', 'plus.bw')]
    make_bam(bam, [(0, 10, 99, 60, 50, 50, [(0, 10)]), (0, 50, 147, 0, -50, 10, [(0, 10)])])
    args = ['-b', str(bam), '--binSize', '10', '--extendReads', '50', '-p', '1'] + filter_args
    if implementation == 'original':
        original('bamCoverage', args + ['-o', str(upstream), '--normalizeUsing', 'None' if metric == 'read-count' else metric])
        result = upstream
    else:
        bamCoverage.main(args + ['-o', str(plus), '--countUnit', 'read', '--normalizeUsing', metric, '--normalizationDenominator', 'filtered', '--filterMode', 'deeptools'])
        result = plus
    kept = 1 if filter_args else 2
    scale = {'read-count': 1.0, 'CPM': 1000000.0 / kept, 'RPKM': 1000000000.0 / (kept * 10)}[metric]
    expected = np.zeros(200)
    expected[10:60] = kept * scale
    np.testing.assert_allclose(values(result), expected, rtol=5.2e-06 if implementation == 'original' else 2e-07, atol=1e-06)


@pytest.mark.parametrize('threshold,kept', [('--minFragmentLength', 1), ('--maxFragmentLength', 0)])
@pytest.mark.parametrize('implementation', ['plus', 'original'])
def test_p02_single_end_length_filters_use_observed_cigar_length(tmp_path, threshold, kept, implementation):
    bam, upstream, plus = [tmp_path / name for name in ('single.bam', 'original.bw', 'plus.bw')]
    make_bam(bam, [(0, 10, 0, 60, 0, 0, [(0, 10)]), (0, 70, 0, 60, 0, 0, [(0, 20)])])
    args = ['-b', str(bam), '--binSize', '10', threshold, '15', '-p', '1']
    if implementation == 'original':
        original('bamCoverage', args + ['-o', str(upstream)])
        result = upstream
    else:
        bamCoverage.main(args + ['-o', str(plus), '--normalizeUsing', 'read-count', '--filterMode', 'deeptools'])
        result = plus
    expected = np.zeros(200)
    expected[70:90] = 1 if kept else 0
    expected[10:20] = 0 if kept else 1
    np.testing.assert_array_equal(values(result), expected)


@pytest.mark.parametrize('region_filter', ['--whiteListFileName', '--blackListFileName'])
@pytest.mark.parametrize('denominator', ['library', 'filtered'])
@pytest.mark.parametrize('metric', ['CPM', 'RPKM'])
def test_p03_filtered_denominator_counts_region_filtered_reads(tmp_path, region_filter, denominator, metric):
    bam, bed, output = (tmp_path / 'single.bam', tmp_path / 'filter.bed', tmp_path / 'plus.bw')
    make_bam(bam, [(0, 10, 0, 60, 0, 0, [(0, 10)]), (0, 70, 0, 60, 0, 0, [(0, 10)])])
    bed.write_text('chr1\t0\t30\n' if region_filter == '--whiteListFileName' else 'chr1\t60\t90\n')
    args = ['-b', str(bam), '-o', str(output), '--binSize', '10', '-p', '2', '--normalizeUsing', metric, '--normalizationDenominator', denominator, region_filter, str(bed), '--filterByOverlap']
    bamCoverage.main(args)
    count = 2 if denominator == 'library' else 1
    expected = np.zeros(200)
    expected[10:20] = {'CPM': 1000000.0 / count, 'RPKM': 1000000000.0 / (count * 10)}[metric]
    np.testing.assert_allclose(values(output), expected, rtol=2e-07, atol=1e-06)


@pytest.mark.parametrize('threads', [1, 2])
@pytest.mark.parametrize('reverse_start,reverse_length,tlen', [
    pytest.param(1079990, 10, 50000, id='inward'),
    pytest.param(1029990, 50010, -50010, id='dovetail-with-outer-tlen'),
    pytest.param(1029990, 50010, 0, id='dovetail-with-zero-tlen'),
])
def test_p04_long_pair_placement_survives_production_window_boundary(
    tmp_path, threads, reverse_start, reverse_length, tlen
):
    bam = tmp_path / 'long.bam'
    start = 1030000
    records = [(0, start, 99, 60, tlen, reverse_start, [(0, 10)]),
               (0, reverse_start, 147, 60, -tlen, start, [(0, reverse_length)])]
    make_bam(bam, sorted(records, key=lambda read: read[1]), lengths=(1200000,))
    # Both observed fragments run from 1,030,000 to 1,080,000, including the
    # dovetail after adapter clipping. A short -e leaves that span intact.
    cases = [
        ([], 2), (['--maxFragmentLength', '100000'], 2),
        (['--maxFragmentLength', '50000'], 2), (['--maxFragmentLength', '49999'], 0),
        (['--minFragmentLength', '50000'], 2), (['--minFragmentLength', '50001'], 0),
    ]
    for index, (options, depth) in enumerate(cases):
        output = tmp_path / f'out-{index}.bw'
        args = ['-b', str(bam), '-o', str(output), '--binSize', '10', '-p', str(threads), '--extendReads', '100', '--countUnit', 'read', '--normalizeUsing', 'read-count']
        bamCoverage.main(args + options)
        with pyBigWig.open(str(output)) as bw:
            np.testing.assert_array_equal(bw.values('chr1', 1060000, 1060010),
                                          np.full(10, depth), err_msg=str(options))


@pytest.mark.parametrize('metric', ['coverage-mean', 'coverage-sum', 'read-count', 'CPM', 'RPKM', 'BPM'])
@pytest.mark.parametrize('scenario', ['plain', 'mapq', 'filtered', 'ignore', 'exact'])
def test_all_normalizations_against_independent_bin_oracle(tmp_path, metric, scenario):
    bam, output = (tmp_path / 'library.bam', tmp_path / 'plus.bw')
    records = [(0, 0, 0, 60, 0, 0, [(0, 10)]), (0, 20, 0, 10, 0, 0, [(0, 10)]), (0, 50, 256, 60, 0, 0, [(0, 10)]), (0, 98, 0, 60, 0, 0, [(0, 5)]), (1, 30, 0, 60, 0, 0, [(0, 10)])]
    lengths = [103, 100]
    make_bam(bam, records, lengths)
    args = ['-b', str(bam), '-o', str(output), '--binSize', '10', '-p', '2', '--normalizeUsing', metric, '--scaleFactor', '2']
    if scenario in ('mapq', 'filtered'):
        args += ['--minMappingQuality', '30']
    if scenario == 'filtered':
        args += ['--normalizationDenominator', 'filtered']
    if scenario == 'ignore':
        args += ['--ignoreForNormalization', 'chr2']
    if scenario == 'exact':
        args += ['--exactScaling']
    bamCoverage.main(args)
    counts, depths = ([np.zeros(math.ceil(n / 10)) for n in lengths], [np.zeros(n) for n in lengths])
    eligible = []
    for i, (tid, start, flag, mapq, _, _, cigar) in enumerate(records):
        keep = not flag & 256 and (scenario not in ('mapq', 'filtered') or mapq >= 30)
        if keep:
            eligible.append(i)
            end = start + cigar[0][1]
            depths[tid][start:end] += 1
            counts[tid][start // 10:(end - 1) // 10 + 1] += 1
    included = [i for i, record in enumerate(records) if scenario != 'ignore' or record[0] != 1]
    if scenario == 'filtered':
        included = [i for i in included if i in eligible]
    if scenario == 'exact':
        included = [i for i in included if not records[i][2] & 256]
    denominator = len(included)
    bpm_total = sum((math.fsum(row) for tid, row in enumerate(counts) if scenario != 'ignore' or tid != 1))
    for tid, length in enumerate(lengths):
        expected = np.zeros(length)
        for bin_index, count in enumerate(counts[tid]):
            start, end = (10 * bin_index, min(length, 10 * (bin_index + 1)))
            width = end - start
            value = {'coverage-mean': math.fsum(depths[tid][start:end]) / width, 'coverage-sum': math.fsum(depths[tid][start:end]), 'read-count': count, 'CPM': count * 1000000.0 / denominator, 'RPKM': count * 1000000000.0 / (denominator * width), 'BPM': count * 1000000.0 / bpm_total}[metric]
            expected[start:end] = 2 * value
        np.testing.assert_allclose(values(output, f'chr{tid + 1}'), expected, rtol=2e-07, atol=1e-06)


def _mate_matrix_bam(path):
    """Pairs near, far, on another chromosome, stacked, and non-primary."""
    rng = np.random.default_rng(7)
    reads = []
    for i in range(500):
        kind, name = i % 6, f't{i}'
        group = 'AB'[i % 2] if i % 7 == 0 else None
        a = int(rng.integers(0, 9500))
        b = a + int(rng.integers(0, 400))
        left, right = (99, 147) if rng.random() < 0.5 else (163, 83)
        if kind == 1:
            b = a + int(rng.integers(20000, 25000))
        elif kind == 4:
            name, a, b = f'stack{i % 9}', 30000, 30000 + int(rng.integers(0, 60))
        if kind == 2:
            reads += [record(name, a, b, 97, 0, mtid=1, group=group),
                      record(name, b, a, 145, 0, tid=1, mtid=0, group=group)]
            continue
        if kind == 5:
            reads.append(record(name, a, 0, 73, 0, group=group))
            continue
        tlen = b + 10 - a
        reads += [record(name, a, b, left, tlen, group=group),
                  record(name, b, a, right, -tlen, group=group)]
        if kind == 3:
            elsewhere = int(rng.integers(0, 39000))
            reads += [record(name, elsewhere, b, left | 256, 0, group=group),
                      record(name, elsewhere + 7, b, left | 2048, 0, group=group)]
    write_bam(path, reads, (40000, 12000))


def test_spill_scratch_lives_in_the_temporary_folder_and_is_removed(tmp_path):
    # Any scratch the run writes goes to the system temporary folder, and no
    # file is left there after the run.
    import os
    import subprocess
    import sys
    bam = tmp_path / 'matrix.bam'
    _mate_matrix_bam(bam)
    scratch = tmp_path / 'tmp'
    scratch.mkdir()
    env = dict(os.environ, TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    done = subprocess.run(
        [sys.executable, '-m', 'deeptoolsr.bamCoverage', '-b', str(bam),
         '-o', str(tmp_path / 'out.bw'), '-bs', '7', '-p', '4', '--countUnit', 'fragment',
         '--extendReads', '80'],
        capture_output=True, timeout=600, env=env)
    assert done.returncode == 0, done.stderr.decode(errors='replace')
    assert (tmp_path / 'out.bw').stat().st_size > 0
    assert list(scratch.iterdir()) == []


def test_parallel_tiles_own_starts_and_join_mates_across_boundaries(tmp_path):
    tile = 1 << 18
    bam = tmp_path / 'boundaries.bam'
    reads = [
        record('pair', tile - 4, tile + 3, 99, 28, group='A'),
        record('pair', tile + 3, tile - 4, 147, -28, group='A'),
        record('pair', tile - 4, tile + 3, 99, 28, group='B', mapq=0),
        record('pair', tile + 3, tile - 4, 147, -28, group='B'),
        record('long', 35, 3 * tile + 5, 99, 0,
               cigar=((0, 8), (3, 3 * tile), (0, 9))),
        record('long', 3 * tile + 5, 35, 147, 0),
        record('cross', 72, 22, 97, 0, mtid=1),
        record('cross', 22, 72, 145, 0, tid=1),
        record('local', 100, 120, 99, 42),
        record('local', 120, 100, 147, -42),
    ]
    write_bam(bam, reads, (4 * tile + 100, tile + 20))
    outputs = []
    for threads in (1, 2, 4, 8):
        plus = tmp_path / 'plus.bw'
        minus = tmp_path / 'minus.bw'
        coverage_cli(
            str(bam), str(plus), str(minus), bin_size=1, aggregation='count',
            count_unit='fragment', normalization='cpm', normalization_denominator='library',
            min_mapping_quality=20, extend_reads=80, skip_introns=True,
            strandedness='forward', filter_rna_strand='split', max_zooms=0, threads=threads)
        outputs.append((plus.read_bytes(), minus.read_bytes()))
    assert outputs[1:] == outputs[:1] * 3


def test_many_references_give_the_same_file_for_every_worker_count(tmp_path):
    references = 70
    reads = []
    for tid in range(references):
        for i in range(6):
            start = 10 + 37 * i + tid
            reads += [record(f'p{i}', start, start + 15, 99, 40, tid=tid, mtid=tid),
                      record(f'p{i}', start + 15, start, 147, -40, tid=tid, mtid=tid)]
    bam = tmp_path / 'many.bam'
    write_bam(bam, reads, (400,) * references)
    outputs = []
    for threads in (1, 2, 4, 8):
        output = tmp_path / f'many{threads}.bw'
        coverage_cli(bam, output, bin_size=1, aggregation='count',
                     count_unit='fragment', threads=threads, max_zooms=0, in_child=True)
        outputs.append(output.read_bytes())
    assert outputs[1:] == outputs[:1] * 3


# A 200-Mb CIGAR operation cannot be written to CRAM.
@pytest.mark.parametrize("every_alignment_format", ["bam"], indirect=True)
def test_tile_differences_accumulate_past_int32(tmp_path):
    bam, output = tmp_path / 'wide.bam', tmp_path / 'wide.bw'
    reads = [record(f'wide-{i}', 0, -1, 0, 0, mtid=-1, cigar=()) for i in range(6)]
    for read in reads:
        read.cigartuples = [(0, 200_000_000), (0, 200_000_000)]
    write_bam(bam, reads, (450_000_000,))

    coverage_cli(str(bam), str(output), bin_size=400_000_000,
                 aggregation='sum', threads=2, max_zooms=0)
    with pyBigWig.open(str(output)) as track:
        assert track.intervals('chr1') == ((0, 400_000_000, 2_400_000_000.0),
                                           (400_000_000, 450_000_000, 0.0))


def _clipped_pair_reads(only=None):
    """STAR-like pairs: TLEN spans soft clips, so its sign can point either way.

    Each entry: name, forward (start, cigar, flag), reverse (start, cigar, flag),
    forward TLEN, and the MAPQ of (forward, reverse).
    """
    M, S = 0, 4
    pairs = [
        # chr21 example: the reverse mate carries the positive, clip-inflated TLEN.
        ('star', (30, ((S, 1), (M, 44), (S, 1)), 99), (33, ((S, 6), (M, 41), (S, 1)), 147), -48, (60, 60)),
        ('same_pos', (100, ((M, 10),), 99), (100, ((M, 10),), 147), 10, (60, 60)),
        ('same_neg', (100, ((M, 10),), 99), (100, ((M, 12),), 147), -12, (60, 60)),
        ('normal', (150, ((M, 10),), 163), (180, ((M, 10),), 83), 40, (60, 60)),
        ('dovetail', (210, ((M, 20),), 99), (210, ((M, 15),), 147), 20, (60, 60)),
        ('outward', (232, ((M, 10),), 99), (228, ((M, 10),), 147), -14, (60, 60)),
        ('fwd_only', (240, ((M, 10),), 99), (260, ((S, 1), (M, 10), (S, 1)), 147), 32, (60, 0)),
        ('rev_only', (275, ((S, 2), (M, 10),), 163), (280, ((M, 10), (S, 3)), 83), 18, (0, 60)),
        ('long', (5, ((M, 10),), 99), (285, ((M, 10),), 147), 290, (60, 60)),
    ]
    return [entry for entry in pairs if only is None or entry[0] in only]


def _write_clipped_pairs(path, only=None):
    reads = []
    for name, (fpos, fcig, fflag), (rpos, rcig, rflag), tlen, (fq, rq) in _clipped_pair_reads(only):
        for pos, cig, flag, mpos, t, q in ((fpos, fcig, fflag, rpos, tlen, fq),
                                           (rpos, rcig, rflag, fpos, -tlen, rq)):
            reads.append(record(name, pos, mpos, flag, t, mapq=q, cigar=cig))
    write_bam(path, reads, (300,))


def _aligned_end(pos, cigar):
    return pos + sum(n for op, n in cigar if op in (0, 2, 3, 7, 8))


def _expected_clipped(collapse, strandedness, rna_filter, extend, only=None, fragments=True):
    """Use observed ends for complete pairs and inferred ends for lone mates."""
    out = [np.zeros(300), np.zeros(300)]
    for _, (fpos, fcig, fflag), (rpos, rcig, rflag), tlen, (fq, rq) in _clipped_pair_reads(only):
        fend, rend = _aligned_end(fpos, fcig), _aligned_end(rpos, rcig)
        if fq >= 10 and rq >= 10:
            if fragments:
                pieces = [(fpos, rend, fflag, False)]
            elif extend:
                pieces = [(fpos, rend, fflag, False), (fpos, rend, rflag, True)]
            elif rpos < fpos:  # clip both mates to the fragment
                pieces = [(fpos, min(fend, rend), fflag, False), (fpos, rend, rflag, True)]
            else:
                pieces = [(fpos, fend, fflag, False), (rpos, rend, rflag, True)]
        elif rq >= 10:
            pieces = [(fpos, rend, rflag, False)]
        elif fq >= 10:
            pieces = [(fpos, fpos + abs(tlen), fflag, False)]
        else:
            pieces = []
        for start, end, flag, reverse in pieces:
            read_sign = -1 if flag & 16 else 1
            ts = -read_sign if flag & 128 else read_sign
            if strandedness == 'reverse':
                ts = -ts
            if rna_filter == 'forward' and ts != 1:
                continue
            stream = 1 if rna_filter == 'split' and ts != 1 else 0
            sign = ts if strandedness != 'none' else (-1 if reverse else 1)
            if extend:
                out[stream][start:end] += 1
            elif collapse == 'center':
                out[stream][(start + end) // 2] += 1
            else:
                left = (sign > 0) == (collapse == '5prime')
                out[stream][start if left else end - 1] += 1
    return out


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('mode', [
    ('5prime', 'forward', 'none'), ('3prime', 'forward', 'none'), ('center', 'none', 'none'),
    ('5prime', 'forward', 'forward'), ('3prime', 'reverse', 'none'),
    ('5prime', 'forward', 'split'), ('center', 'reverse', 'split'),
    ('extend', 'none', 'none'), ('extend', 'forward', 'split')])
def test_proper_fragment_spans_forward_start_to_reverse_end(tmp_path, mode, threads):
    collapse, strandedness, rna_filter = mode
    bam = tmp_path / 'clipped.bam'
    _write_clipped_pairs(bam)
    out, rev = tmp_path / 'out.bw', tmp_path / 'rev.bw'
    # All observed fragment lengths are below the configured maximum.
    options = (dict(extend_reads=5, max_fragment_length=10000) if collapse == 'extend'
               else dict(collapse=collapse))
    coverage_cli(
        str(bam), str(out), rev if rna_filter == 'split' else None, bin_size=1,
        min_mapping_quality=10,
        strandedness=strandedness, filter_rna_strand=rna_filter, threads=threads,
        max_zooms=0, count_unit='fragment', **options)
    expected = _expected_clipped(collapse, strandedness, rna_filter, collapse == 'extend')
    for stream, path in enumerate([out, rev] if rna_filter == 'split' else [out]):
        np.testing.assert_array_equal(np.nan_to_num(read_values(path)), expected[stream])


@pytest.mark.parametrize('threads', [1, 4])
@pytest.mark.parametrize('mode', [
    ('5prime', 'none', 'none'), ('3prime', 'none', 'none'), ('center', 'none', 'none'),
    ('5prime', 'forward', 'split'), ('3prime', 'reverse', 'none'),
    ('extend', 'none', 'none'), ('extend', 'forward', 'split')])
def test_read_mode_places_each_clipped_dovetailed_mate(tmp_path, mode, threads):
    """Each clipped mate contributes one read, filling the shared span with extension."""
    collapse, strandedness, rna_filter = mode
    bam = tmp_path / 'outward.bam'
    _write_clipped_pairs(bam, only={'outward'})
    out, rev = tmp_path / 'out.bw', tmp_path / 'rev.bw'
    options = dict(extend_reads=5) if collapse == 'extend' else dict(collapse=collapse)
    coverage_cli(
        str(bam), str(out), rev if rna_filter == 'split' else None, bin_size=1,
        min_mapping_quality=10,
        strandedness=strandedness, filter_rna_strand=rna_filter, threads=threads,
        max_zooms=0, count_unit='read', **options)
    expected = _expected_clipped(collapse, strandedness, rna_filter, collapse == 'extend',
                                 only={'outward'}, fragments=False)
    for stream, path in enumerate([out, rev] if rna_filter == 'split' else [out]):
        np.testing.assert_array_equal(np.nan_to_num(read_values(path)), expected[stream])


# A dovetailed pair whose |TLEN| follows the 5'-to-5' convention (BWA-style) is
# shorter than its aligned span: the completed fragment reaches past what the
# placing mate alone suggests, so every window that receives it must fetch it.
DOVETAIL_REVERSE_CIGARS = {
    'reverse-mate-longer': ((0, 50),),
    'reverse-mate-spliced': ((0, 10), (3, 30), (0, 10)),
    'reverse-mate-soft-clipped': ((0, 50), (4, 20)),
}


@pytest.mark.parametrize('cigar', DOVETAIL_REVERSE_CIGARS.values(), ids=DOVETAIL_REVERSE_CIGARS)
def test_dovetail_3prime_end_reaches_every_window_boundary(tmp_path, cigar):
    bam, output = tmp_path / 'dovetail.bam', tmp_path / 'out.bw'
    observed, expected = [], []
    # Slide the fragment so a boundary at 100 cuts it after each base.
    for start in range(51, 100):
        write_bam(bam, [record('d', start, start + 20, 147, -30, cigar=cigar),
                        record('d', start + 20, start, 99, 30)], (300,))
        # Fragment = leftmost to rightmost aligned base; 3' end = its last base.
        end = start + sum(n for op, n in cigar if op in (0, 3))
        track = np.zeros(300)
        track[end - 1] = 1
        coverage_cli(
            str(bam), str(output), bin_size=1, aggregation='count', threads=1, max_zooms=0,
            count_unit='fragment', collapse='3prime', strandedness='forward',
        )
        observed.append(read_values(output))
        expected.append(track)
    np.testing.assert_array_equal(observed, expected)


@pytest.mark.parametrize('normalization', ['read-count', 'BPM'])
def test_dovetail_3prime_end_survives_production_window_boundary(tmp_path, normalization):
    bam, output = tmp_path / 'dovetail.bam', tmp_path / 'out.bedgraph'
    write_bam(bam, [record('d', 262104, 262124, 147, -30, cigar=((0, 50),)),
                    record('d', 262124, 262104, 99, 30)], (600000,))
    bamCoverage.main(['-b', str(bam), '-o', str(output), '-of', 'bedgraph', '-bs', '1',
                      '-p', '1', '--countUnit', 'fragment', '--collapse', '3prime',
                      '--strandedness', 'forward', '--normalizeUsing', normalization])
    rows = [line.split('\t') for line in output.read_text().splitlines()]
    # One fragment: its 3' end (base 262153) holds the whole signal.
    value = 1.0 if normalization == 'read-count' else 1e6
    assert [(int(b), int(e), float(v)) for _, b, e, v in rows if float(v)] == [(262153, 262154, value)]


SUPPLEMENTARY_PAIR = [record("t", 10, 50, 99, 50), record("t", 50, 10, 147, -50)]


@pytest.mark.parametrize(
    "reads,options,covered",
    [
        pytest.param(
            SUPPLEMENTARY_PAIR + [record("t", 100, 50, 2147, 50)],
            {"filter_mode": "deeptools", "count_unit": "read"},
            [(10, 20), (50, 60), (100, 110)],
            id="supplementary-with-mate-fields-is-its-own-alignment",
        ),
        pytest.param(
            SUPPLEMENTARY_PAIR
            + [record("t", 100, 50, 2147, 50, cigar=((0, 5), (3, 5), (0, 0)))],
            {"filter_mode": "deeptools", "count_unit": "read"},
            [(10, 20), (50, 60), (100, 105)],
            id="supplementary-ending-in-empty-block",
        ),
        pytest.param(
            [record("d", 30, 40, 147, -30, cigar=((4, 10), (2, 25))),
             record("d", 40, 30, 99, 30)],
            {}, [(40, 50)], id="dovetail-mate-soft-clip-and-deletion-only",
        ),
        pytest.param(
            [record("d", 10, 20, 147, -20, cigar=((2, 30), (1, 10))),
             record("d", 20, 10, 99, 20)],
            {}, [(20, 30)], id="dovetail-mate-deletion-and-insertion-only",
        ),
        pytest.param(
            [record("d", 80, 100, 147, -50, cigar=((1, 5), (3, 50))),
             record("d", 100, 80, 99, 50)],
            {}, [(100, 110)], id="dovetail-mate-insertion-and-skip-only",
        ),
    ],
)
def test_mates_without_usable_fragment_shape_count_their_own_blocks(
    tmp_path, reads, options, covered
):
    bam, output = tmp_path / "mates.bam", tmp_path / "out.bw"
    write_bam(bam, reads)
    native_options = {"count_unit": "fragment", **options}
    coverage_cli(bam, output, bin_size=1, max_zooms=0, in_child=True, **native_options)
    expected = np.zeros(200)
    for begin, end in covered:
        expected[begin:end] = 1
    np.testing.assert_array_equal(read_values(output), expected)


@pytest.mark.parametrize("supplementary,depths", [
    pytest.param(record("t", 30, 50, 2147, 50), [(10, 30, 2), (30, 60, 3), (60, 80, 1)],
                 id="forward-supplementary-extends-by-pair-fields"),
    pytest.param(record("t", 55, 10, 2195, -50), [(10, 60, 3), (60, 65, 1)],
                 id="reverse-supplementary-extends-by-pair-fields"),
])
def test_deeptools_filter_mode_extends_admitted_supplementary_like_deeptools(
    tmp_path, supplementary, depths
):
    # --filterMode deeptools admits a supplementary alignment; with read unit
    # and -e 20 each proper mate fills the fragment 10-60, and the proper-flagged
    # supplementary is extended by its pair fields, not by 20 (forward: 30 + TLEN;
    # reverse: mate start 10 to its own end 65). deepTools 3.5.6 gives the same
    # whole track. Guard: the native writer once crashed on these reads.
    bam, output = tmp_path / "supplementary.bam", tmp_path / "out.bw"
    write_bam(bam, SUPPLEMENTARY_PAIR + [supplementary])
    coverage_cli(bam, output, bin_size=1, max_zooms=0, filter_mode="deeptools",
                 count_unit="read", extend_reads=20, aggregation="count", in_child=True)
    expected = np.zeros(200)
    for begin, end, depth in depths:
        expected[begin:end] = depth
    np.testing.assert_array_equal(read_values(output), expected)
