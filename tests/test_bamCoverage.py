"""Tests for the native bamCoverageR backend (deeptoolsr._coverage).

Ground truth is computed independently with pysam (per-base depth from aligned
blocks), so these do not depend on stock bamCoverage being installed. Skipped
when the native extension is unavailable.
"""
from deeptoolsr import bamCoverage
import struct
from deeptoolsr import _coverage as numerical__coverage
from tests.helpers.bigwig import pyBigWig
from tests.helpers import coverage as synthetic
from pathlib import Path

import gzip
import os
import re

import numpy as np
import pytest

pysam = pytest.importorskip("pysam")
_coverage = pytest.importorskip("deeptoolsr._coverage")

ROOT = os.path.dirname(os.path.abspath(__file__)) + "/test_data/"
PAIRED = ROOT + "test_paired.bam"
SINGLE = ROOT + "test1.bam"
CIGAR = ROOT + "testA.bam"  # 3R + chr_cigar (has an N-spliced, soft-clipped read)

BAM_FUNMAP = 0x4
BAM_FSECONDARY = 0x100
BAM_FSUPPLEMENTARY = 0x800


def test_split_suffixes_must_be_nonempty_and_unique(tmp_path, capsys):
    base = str(tmp_path / "split.bw")
    with pytest.raises(SystemExit):
        from deeptoolsr import bamCoverage
        bamCoverage.main(["-b", PAIRED, "-o", base,
                          "--filterRNAstrand", "split",
                          "--strandedness", "forward",
                          "--suffix", "", ".minus"])
    assert "must not be empty" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", PAIRED, "-o", base,
                          "--filterRNAstrand", "split",
                          "--strandedness", "forward",
                          "--suffix", ".same", ".same"])
    assert "same file" in capsys.readouterr().err


@pytest.mark.parametrize("content", ["", "# only a comment\n",
                                     "track name=empty\n"])
def test_whitelist_without_intervals_is_an_error(tmp_path, content):
    regions = tmp_path / 'keep.bed'
    regions.write_text(content)
    output = tmp_path / 'out.bw'
    with pytest.raises(SystemExit, match="has no intervals"):
        bamCoverage.main(["-b", PAIRED, "-o", str(output),
                          "--whiteListFileName", str(regions)])
    assert not output.exists()
    empty = tmp_path / 'empty.bed'
    empty.write_text('')
    bamCoverage.main(["-b", PAIRED, "-o", str(output), "-bl", str(empty)])
    assert output.exists()


@pytest.mark.parametrize("touch", ["sense", "antisense"])
def test_explicit_feature_touch_strand_needs_strandedness(tmp_path, touch):
    from deeptoolsr import bamCoverage
    with pytest.raises(SystemExit, match="needs --strandedness"):
        bamCoverage.main([
            "-b", PAIRED, "-o", str(tmp_path / "out.bw"),
            "--featureTouchStrand", touch])


@pytest.mark.parametrize("option,value", [
    ("--binSize", "5.5"),
    ("--binSize", "0"),
    ("--minMappingQuality", "256"),
    ("--samFlagInclude", "65536"),
    ("--minFragmentLength", "-1"),
    ("--scaleFactor", "nan"),
    ("--scaleFactorMinus", "inf"),
    ("--zoomLevels", "-1"),
    ("--compressionLevel", "0"),
    ("--numberOfProcessors", "0"),
])
def test_cli_rejects_invalid_numeric_values_before_opening_output(
        tmp_path, option, value):
    from deeptoolsr import bamCoverage
    out = tmp_path / "out.bw"
    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", PAIRED, "-o", str(out), option, value])
    assert not out.exists()


def test_cli_rejects_inverted_fragment_length_range(tmp_path, capsys):
    from deeptoolsr import bamCoverage
    out = tmp_path / "out.bw"
    with pytest.raises(SystemExit):
        bamCoverage.main([
            "-b", PAIRED, "-o", str(out),
            "--minFragmentLength", "501", "--maxFragmentLength", "500"])
    assert "minFragmentLength must be less than or equal" in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("removed", [
    ["--normalizeUsing", "RPGC"],
    ["--effectiveGenomeSize", "100"],
])
def test_removed_rpgc_options_are_rejected(tmp_path, removed):
    from deeptoolsr import bamCoverage
    output = tmp_path / "out.bw"
    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", PAIRED, "-o", str(output)] + removed)
    assert not output.exists()


def test_cli_rejects_output_aliasing_loaded_bam_index(tmp_path, capsys):
    from deeptoolsr import bamCoverage
    bam = tmp_path / "reads.bam"
    index = tmp_path / "reads.bam.bai"
    with open(PAIRED, "rb") as handle:
        bam.write_bytes(handle.read())
    with open(PAIRED + ".bai", "rb") as handle:
        index.write_bytes(handle.read())
    original = index.read_bytes()

    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", str(bam), "-o", str(index)])

    assert "aliases input" in capsys.readouterr().err
    assert index.read_bytes() == original


def test_cli_rejects_output_aliasing_index_of_extensionless_input(tmp_path, capsys):
    # New function: the alias tests above copy fixture files with extensions;
    # htslib finds this input's index by cutting the path at its last dot.
    from deeptoolsr import bamCoverage
    folder = tmp_path / "run.v1"
    folder.mkdir()
    bam, index = folder / "reads", tmp_path / "run.csi"
    synthetic.write_bam(tmp_path / "reads.bam", [synthetic.record("a", 10, -1, 0, 0, mtid=-1)])
    os.replace(tmp_path / "reads.bam", bam)
    pysam.index("-c", str(bam), str(index))
    original = index.read_bytes()
    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", str(bam), "-o", str(index), "--outFileFormat", "bedgraph"])
    assert "aliases input" in capsys.readouterr().err
    assert index.read_bytes() == original


@pytest.mark.parametrize("name,index_name", [
    ("reads.CRAM", "reads.CRAM.crai"),
    ("reads.Cram", "reads.crai"),
    ("reads.bam", "reads.bam.crai"),
])
def test_cram_index_is_chosen_by_format_not_suffix(tmp_path, capsys, name, index_name):
    from deeptoolsr import bamCoverage
    cram, index = tmp_path / name, tmp_path / index_name
    cram.write_bytes(open(ROOT + "test1.cram", "rb").read())
    index.write_bytes(open(ROOT + "test1.cram.crai", "rb").read())
    (tmp_path / "reads.bai").write_bytes(b"not the loaded index")

    original = index.read_bytes()
    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", str(cram), "-o", str(index)])
    assert "aliases input" in capsys.readouterr().err
    assert index.read_bytes() == original


@pytest.mark.parametrize("target", ("bam", "index"))
def test_cli_rejects_output_aliasing_either_half_of_an_idx_spec(
        tmp_path, capsys, target):
    from deeptoolsr import bamCoverage
    bam = tmp_path / "explicit.bam"
    index = tmp_path / "explicit-index.bai"
    with open(PAIRED, "rb") as handle:
        bam.write_bytes(handle.read())
    with open(PAIRED + ".bai", "rb") as handle:
        index.write_bytes(handle.read())
    output = bam if target == "bam" else index
    original = output.read_bytes()

    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", f"{bam}##idx##{index}", "-o", str(output),
                          "--outFileFormat", "bedgraph"])

    assert "aliases input" in capsys.readouterr().err
    assert output.read_bytes() == original


# --- helpers ---------------------------------------------------------------

def _chrom_len(bam, chrom):
    with pysam.AlignmentFile(bam, "rb") as f:
        return f.get_reference_length(chrom)


def _values(path, chrom, length):
    bw = pyBigWig.open(path)
    v = np.nan_to_num(np.array(bw.values(chrom, 0, length), dtype=np.float64))
    bw.close()
    return v


def _perbin(path, chrom, length, binsize):
    bw = pyBigWig.open(path)
    ivs = bw.intervals(chrom)
    bw.close()
    nb = (length + binsize - 1) // binsize
    a = np.zeros(nb)
    for s, e, val in (ivs or []):
        a[s // binsize:(e + binsize - 1) // binsize] = val
    return a


def _primary_reads(bam, chrom):
    """Yield primary, mapped reads on a chromosome (matches the default filter_mode)."""
    with pysam.AlignmentFile(bam, "rb") as f:
        for r in f.fetch(chrom):
            if r.flag & (BAM_FUNMAP | BAM_FSECONDARY | BAM_FSUPPLEMENTARY):
                continue
            yield r


def _gt_perbase_depth(bam, chrom):
    """True per-base depth from aligned blocks (get_blocks splits on N/D)."""
    L = _chrom_len(bam, chrom)
    d = np.zeros(L, dtype=np.int64)
    for r in _primary_reads(bam, chrom):
        for bs, be in r.get_blocks():
            d[bs:be] += 1
    return d


def _fixture_fragments(bam, chrom):
    """The fixture contains inward pairs, lone proper mates and single-end reads."""
    by_name = {}
    for read in _primary_reads(bam, chrom):
        by_name.setdefault(read.query_name, []).append(read)
    for mates in by_name.values():
        # Each unit's strand is read 1's (--strandedness forward): a read 2 flips its own.
        strand = mates[0].is_reverse != (mates[0].is_paired and mates[0].is_read2)
        if len(mates) == 2:
            forward, reverse = sorted(mates, key=lambda read: read.is_reverse)
            yield forward.reference_start, reverse.reference_end, strand, mates
        else:
            read, = mates
            if read.is_proper_pair and not read.mate_is_unmapped:
                if read.is_reverse:
                    yield read.next_reference_start, read.reference_end, strand, mates
                else:
                    start = read.reference_start
                    yield start, start + abs(read.template_length), strand, mates
            else:
                yield read.reference_start, read.reference_end, strand, mates


def _gt_extended_depth(bam, chrom, extend, *, count_reads):
    length = _chrom_len(bam, chrom)
    depth = np.zeros(length, dtype=np.int64)
    for start, end, reverse, mates in _fixture_fragments(bam, chrom):
        if not mates[0].is_paired:
            if reverse:
                start = min(start, end - extend)
            else:
                end = max(end, start + extend)
        depth[max(0, start):min(length, end)] += len(mates) if count_reads else 1
    return depth


# --- per-base / aggregation correctness ------------------------------------

def test_binsize1_mean_is_perbase_depth(tmp_path):
    out = str(tmp_path / "d.bw")
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=1, aggregation="mean",
                                  filter_mode="deeptools")
    L = _chrom_len(PAIRED, "chr2")
    assert np.array_equal(_values(out, "chr2", L), _gt_perbase_depth(PAIRED, "chr2").astype(float))


def test_mean_equals_binnedaverage(tmp_path):
    out = str(tmp_path / "m.bw")
    bs = 50
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=bs, aggregation="mean",
                                  filter_mode="deeptools")
    L = _chrom_len(PAIRED, "chr2")
    depth = _gt_perbase_depth(PAIRED, "chr2").astype(float)
    nb = (L + bs - 1) // bs
    pad = nb * bs - L
    if pad:
        depth = np.concatenate([depth, np.zeros(pad)])
    expected = depth.reshape(nb, bs).sum(axis=1)
    width = np.full(nb, bs)
    if pad:
        width[-1] = bs - pad
    expected = expected / width
    assert np.allclose(expected, _perbin(out, "chr2", L, bs), atol=1e-5)


def test_sum_equals_mean_times_binsize(tmp_path):
    bs = 50
    ms = str(tmp_path / "s.bw")
    mm = str(tmp_path / "m.bw")
    _coverage.bam_coverage_bigwig(PAIRED, ms, bin_size=bs, aggregation="sum",
                                  filter_mode="deeptools")
    _coverage.bam_coverage_bigwig(PAIRED, mm, bin_size=bs, aggregation="mean",
                                  filter_mode="deeptools")
    L = _chrom_len(PAIRED, "chr2")
    # full bins only (last bin may be partial; chr2 len is a multiple of 50 here)
    assert np.allclose(_perbin(ms, "chr2", L, bs), _perbin(mm, "chr2", L, bs) * bs, atol=1e-3)


def test_cigar_n_split_and_softclip(tmp_path):
    # chr_cigar contains 10S20M10N10M10S: 30 aligned bases, intron + clips uncovered.
    out = str(tmp_path / "c.bw")
    _coverage.bam_coverage_bigwig(CIGAR, out, bin_size=1, aggregation="mean",
                                  filter_mode="deeptools")
    L = _chrom_len(CIGAR, "chr_cigar")
    assert np.array_equal(_values(out, "chr_cigar", L),
                          _gt_perbase_depth(CIGAR, "chr_cigar").astype(float))


# --- read models -----------------------------------------------------------

def test_extend_counts_fragment_once(tmp_path):
    out = str(tmp_path / "e.bw")
    ext = 300
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=1, aggregation="sum",
                                  filter_mode="primary", extend_reads=ext,
                                  count_unit="fragment")
    L = _chrom_len(PAIRED, "chr2")
    assert np.allclose(_values(out, "chr2", L),
                       _gt_extended_depth(PAIRED, "chr2", ext, count_reads=False), atol=1e-4)

    rejected = tmp_path / "rejected.bw"
    with pytest.raises(RuntimeError) as exc:
        _coverage.bam_coverage_bigwig(PAIRED, str(rejected), bin_size=1, extend_reads=ext,
                                      filter_mode="deeptools", count_unit="fragment")
    assert all(word in str(exc.value) for word in ("deeptools", "fragment"))
    assert not rejected.exists()


def test_extended_read_count_uses_alignment_weight(tmp_path):
    out = str(tmp_path / "weighted.bw")
    extension = 300
    _coverage.bam_coverage_bigwig(
        PAIRED, out, bin_size=1, aggregation="count",
        filter_mode="deeptools", extend_reads=extension)
    length = _chrom_len(PAIRED, "chr2")
    assert np.array_equal(
        _values(out, "chr2", length),
        _gt_extended_depth(PAIRED, "chr2", extension, count_reads=True))


@pytest.mark.parametrize("mode", ["5prime", "3prime", "center"])
@pytest.mark.parametrize("length", [1, 20, 500])
def test_collapse_matches_ground_truth(tmp_path, mode, length):
    out = str(tmp_path / f"col_{mode}_{length}.bw")
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=1, aggregation="sum",
                                  filter_mode="primary", collapse=mode,
                                  collapsed_length=length, count_unit="fragment",
                                  strandedness="forward")
    L = _chrom_len(PAIRED, "chr2")
    d = np.zeros(L, dtype=np.int64)
    for fs, fe, reverse, _ in _fixture_fragments(PAIRED, "chr2"):
        if mode == "center":
            c = (fs + fe) // 2
            a, b = c - length // 2, c - length // 2 + length
        else:
            anchor_left = (mode == "5prime") != reverse
            a, b = (fs, fs + length) if anchor_left else (fe - length, fe)
        a, b = max(a, fs), min(b, fe)
        a, b = max(0, a), min(L, b)
        if b > a:
            d[a:b] += 1
    assert np.array_equal(_values(out, "chr2", L), d.astype(float))


# --- strand ----------------------------------------------------------------

def test_split_partitions_unstranded(tmp_path):
    plus = str(tmp_path / "p.bw")
    minus = str(tmp_path / "m.bw")
    uns = str(tmp_path / "u.bw")
    common = dict(bin_size=50, aggregation="count", filter_mode="deeptools",
                  strandedness="reverse")
    _coverage.bam_coverage_bigwig(PAIRED, plus, minus, filter_rna_strand="split", **common)
    _coverage.bam_coverage_bigwig(PAIRED, uns, filter_rna_strand="none", **common)
    L = _chrom_len(PAIRED, "chr2")
    p = _perbin(plus, "chr2", L, 50)
    m = _perbin(minus, "chr2", L, 50)
    u = _perbin(uns, "chr2", L, 50)
    assert np.array_equal(p + m, u)  # complete partition, nothing lost or doubled


def test_split_equals_separate_strand_runs(tmp_path):
    plus = str(tmp_path / "p.bw")
    minus = str(tmp_path / "m.bw")
    fwd = str(tmp_path / "f.bw")
    rev = str(tmp_path / "r.bw")
    common = dict(bin_size=50, aggregation="count", filter_mode="deeptools",
                  strandedness="reverse")
    _coverage.bam_coverage_bigwig(PAIRED, plus, minus, filter_rna_strand="split", **common)
    _coverage.bam_coverage_bigwig(PAIRED, fwd, filter_rna_strand="forward", **common)
    _coverage.bam_coverage_bigwig(PAIRED, rev, filter_rna_strand="reverse", **common)
    L = _chrom_len(PAIRED, "chr2")
    assert np.array_equal(_perbin(plus, "chr2", L, 50), _perbin(fwd, "chr2", L, 50))
    assert np.array_equal(_perbin(minus, "chr2", L, 50), _perbin(rev, "chr2", L, 50))


# --- normalization (the correctness fix) -----------------------------------

def _implied_D(tmp_path, denom, frs):
    raw = str(tmp_path / f"raw_{denom}_{frs}.bw")
    cpm = str(tmp_path / f"cpm_{denom}_{frs}.bw")
    common = dict(bin_size=50, aggregation="count", filter_mode="deeptools",
                  strandedness="reverse", filter_rna_strand=frs)
    _coverage.bam_coverage_bigwig(PAIRED, raw, **common)
    _coverage.bam_coverage_bigwig(PAIRED, cpm, normalization="cpm",
                                  normalization_denominator=denom, **common)
    L = _chrom_len(PAIRED, "chr2")
    r = _perbin(raw, "chr2", L, 50)
    c = _perbin(cpm, "chr2", L, 50)
    nz = r > 0
    return float(np.median(r[nz] * 1e6 / c[nz]))


def test_library_denominator_is_filter_independent(tmp_path):
    # The fix: library size is the same for forward and reverse strand filtering.
    df = _implied_D(tmp_path, "library", "forward")
    dr = _implied_D(tmp_path, "library", "reverse")
    assert np.isclose(df, dr)


def test_filtered_denominator_depends_on_strand(tmp_path):
    # The old behaviour (opt-in): filtered denominator differs by strand.
    ff = _implied_D(tmp_path, "filtered", "forward")
    fr = _implied_D(tmp_path, "filtered", "reverse")
    assert not np.isclose(ff, fr)
    # the two strand subsets partition the library
    assert np.isclose(ff + fr, _implied_D(tmp_path, "library", "none"))


@pytest.mark.parametrize("count_unit", ["read", "fragment"])
@pytest.mark.parametrize("denominator", ["library", "filtered"])
def test_split_cpm_equals_separate_strand_runs(tmp_path, denominator, count_unit):
    # Each split output must be normalised exactly like the separate run of its
    # strand: "filtered" is strand-dependent, "library" is shared.
    filter_mode = "primary" if count_unit == "fragment" else "deeptools"
    common = dict(bin_size=50, aggregation="count", filter_mode=filter_mode,
                  strandedness="reverse", normalization="cpm",
                  normalization_denominator=denominator, count_unit=count_unit)
    out = {name: str(tmp_path / (name + ".bw"))
           for name in ("plus", "minus", "fwd", "rev")}
    _coverage.bam_coverage_bigwig(PAIRED, out["plus"], out["minus"],
                                  filter_rna_strand="split", **common)
    _coverage.bam_coverage_bigwig(PAIRED, out["fwd"],
                                  filter_rna_strand="forward", **common)
    _coverage.bam_coverage_bigwig(PAIRED, out["rev"],
                                  filter_rna_strand="reverse", **common)
    L = _chrom_len(PAIRED, "chr2")
    got = {k: _perbin(v, "chr2", L, 50) for k, v in out.items()}
    np.testing.assert_allclose(got["plus"], got["fwd"], rtol=1e-6)
    np.testing.assert_allclose(got["minus"], got["rev"], rtol=1e-6)


def test_cpm_scale(tmp_path):
    raw = str(tmp_path / "raw.bw")
    cpm = str(tmp_path / "cpm.bw")
    st = _coverage.bam_index_stats(PAIRED)
    D = st["total_mapped"]
    _coverage.bam_coverage_bigwig(PAIRED, raw, bin_size=50, aggregation="count",
                                  filter_mode="deeptools")
    _coverage.bam_coverage_bigwig(PAIRED, cpm, bin_size=50, aggregation="count",
                                  filter_mode="deeptools", normalization="cpm")
    L = _chrom_len(PAIRED, "chr2")
    r = _perbin(raw, "chr2", L, 50)
    c = _perbin(cpm, "chr2", L, 50)
    nz = r > 0
    assert np.allclose(c[nz], r[nz] * 1e6 / D, rtol=1e-5)


def test_rpkm_uses_each_bins_actual_width(tmp_path):
    raw = str(tmp_path / "raw-rpkm.bw")
    rpkm = str(tmp_path / "rpkm.bw")
    bin_size = 137
    denominator = _coverage.bam_index_stats(SINGLE)["total_mapped"]
    common = dict(bin_size=bin_size, aggregation="count",
                  filter_mode="deeptools")
    _coverage.bam_coverage_bigwig(SINGLE, raw, **common)
    _coverage.bam_coverage_bigwig(
        SINGLE, rpkm, normalization="rpkm", **common)
    length = _chrom_len(SINGLE, "3R")
    counts = _perbin(raw, "3R", length, bin_size)
    observed = _perbin(rpkm, "3R", length, bin_size)
    widths = np.full(counts.size, bin_size, dtype=float)
    widths[-1] = length - bin_size * (counts.size - 1)
    np.testing.assert_allclose(
        observed, counts * 1e9 / (denominator * widths), rtol=2e-5)


# --- region masks ----------------------------------------------------------

def test_whitelist_and_blacklist_masks(tmp_path):
    base = str(tmp_path / "b.bw")
    masked = str(tmp_path / "m.bw")
    _coverage.bam_coverage_bigwig(PAIRED, base, bin_size=50, aggregation="count",
                                  filter_mode="deeptools")
    _coverage.bam_coverage_bigwig(
        PAIRED, masked, bin_size=50, aggregation="count", filter_mode="deeptools",
        whitelist={"2": [(5000000, 5000600)]},
        blacklist={"2": [(5000300, 5000400)]})
    L = _chrom_len(PAIRED, "chr2")
    b = _perbin(base, "chr2", L, 50)
    m = _perbin(masked, "chr2", L, 50)
    w0, w1 = 5000000 // 50, (5000600 - 1) // 50
    k0, k1 = 5000300 // 50, (5000400 - 1) // 50
    assert np.all(m[:w0] == 0) and np.all(m[w1 + 1:] == 0)      # outside whitelist zeroed
    assert np.all(m[k0:k1 + 1] == 0)                            # blacklisted subregion zeroed
    assert np.array_equal(m[w0:k0], b[w0:k0])                   # kept region unchanged


def test_blacklist_past_the_chromosome_end_keeps_the_last_partial_bin(tmp_path):
    # chr1 is 105 bp: the last 10 bp bin is [100, 105). A blacklist interval at
    # 105-109 lies past the end and touches no base, so the bin stays (as in
    # deepTools 3.5.6).
    bam, bed, out = tmp_path / "short.bam", tmp_path / "black.bed", tmp_path / "out.bw"
    synthetic.write_bam(bam, [synthetic.record("a", 100, -1, 0, 0, mtid=-1, cigar=((0, 5),)),
                              synthetic.record("c", 10, -1, 0, 0, tid=1, mtid=-1)], (105, 100))
    bed.write_bytes(b"chr1\t105\t109\n")
    bamCoverage.main(["-b", str(bam), "-o", str(out), "-bs", "10", "-bl", str(bed),
                      "--normalizeUsing", "read-count"])
    values = synthetic.read_values(out)
    assert values[100:105].tolist() == [1.0] * 5


@pytest.mark.parametrize("overlap", [False, True])
def test_empty_whitelist_retains_nothing(tmp_path, overlap):
    out = str(tmp_path / ("empty_touch.bw" if overlap else "empty_mask.bw"))
    _coverage.bam_coverage_bigwig(
        PAIRED, out, bin_size=50, aggregation="sum",
        filter_mode="deeptools", whitelist={}, filter_by_overlap=overlap)
    length = _chrom_len(PAIRED, "chr2")
    assert np.all(_perbin(out, "chr2", length, 50) == 0)


def test_whitelist_on_different_chromosome_retains_nothing(tmp_path):
    out = str(tmp_path / "mismatch.bw")
    _coverage.bam_coverage_bigwig(
        PAIRED, out, bin_size=50, aggregation="sum",
        filter_mode="deeptools", whitelist={"not_chr2": [(0, 100)]},
        filter_by_overlap=True)
    length = _chrom_len(PAIRED, "chr2")
    assert np.all(_perbin(out, "chr2", length, 50) == 0)


# --- parallel == serial (determinism) --------------------------------------

CONFIGS = [
    dict(bin_size=1, aggregation="mean"),
    dict(bin_size=50, aggregation="count"),
    dict(bin_size=7, aggregation="sum"),
    dict(bin_size=50, aggregation="mean", extend_reads=300),
    dict(bin_size=1, aggregation="sum", collapse="5prime", collapsed_length=20),
    dict(bin_size=50, aggregation="count", min_mapping_quality=10, sam_flag_exclude=16),
    dict(bin_size=1, aggregation="count", normalization="cpm"),
    dict(bin_size=1, aggregation="count", normalization="bpm"),
    dict(bin_size=1, aggregation="mean", filter_by_overlap=True,
         whitelist={"chr2": [(5000100, 5000400)]}),
]


@pytest.mark.parametrize("cfg", CONFIGS)
def test_parallel_matches_serial(tmp_path, cfg):
    ser = tmp_path / "s.bw"
    par = tmp_path / "p.bw"
    synthetic.coverage_cli(PAIRED, ser, filter_mode="deeptools", threads=1, **cfg)
    synthetic.coverage_cli(PAIRED, par, filter_mode="deeptools", threads=4, **cfg)
    L = _chrom_len(PAIRED, "chr2")
    assert np.array_equal(_values(str(ser), "chr2", L), _values(str(par), "chr2", L))


# --- P8: fragment-touch overlap filter -------------------------------------

def _touch_qnames(bam, chrom, region):
    tq = set()
    for r in _primary_reads(bam, chrom):
        for bs, be in r.get_blocks():
            if bs < region[1] and be > region[0]:
                tq.add(r.query_name)
                break
    return tq


def _perbase_for_qnames(bam, chrom, qnames):
    L = _chrom_len(bam, chrom)
    d = np.zeros(L, dtype=np.int64)
    for r in _primary_reads(bam, chrom):
        if r.query_name not in qnames:
            continue
        for bs, be in r.get_blocks():
            d[bs:be] += 1
    return d


def test_overlap_whitelist_keep_touch(tmp_path):
    region = (5000100, 5000300)
    out = str(tmp_path / "w.bw")
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=1, aggregation="sum",
                                  filter_mode="deeptools", filter_by_overlap=True,
                                  whitelist={"chr2": [region]})
    L = _chrom_len(PAIRED, "chr2")
    keep = _touch_qnames(PAIRED, "chr2", region)
    assert np.array_equal(_values(out, "chr2", L),
                          _perbase_for_qnames(PAIRED, "chr2", keep).astype(float))


def test_overlap_blacklist_drop_touch(tmp_path):
    region = (5000100, 5000300)
    out = str(tmp_path / "b.bw")
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=1, aggregation="sum",
                                  filter_mode="deeptools", filter_by_overlap=True,
                                  blacklist={"chr2": [region]})
    L = _chrom_len(PAIRED, "chr2")
    allq = {r.query_name for r in _primary_reads(PAIRED, "chr2")}
    keep = allq - _touch_qnames(PAIRED, "chr2", region)
    assert np.array_equal(_values(out, "chr2", L),
                          _perbase_for_qnames(PAIRED, "chr2", keep).astype(float))


def test_overlap_is_pair_aware(tmp_path):
    # A kept fragment's non-touching mate still contributes coverage outside the region.
    region = (5000100, 5000300)
    out = str(tmp_path / "p.bw")
    _coverage.bam_coverage_bigwig(PAIRED, out, bin_size=1, aggregation="sum",
                                  filter_mode="deeptools", filter_by_overlap=True,
                                  whitelist={"chr2": [region]})
    L = _chrom_len(PAIRED, "chr2")
    v = _values(out, "chr2", L)
    assert (v[:region[0]] > 0).any() or (v[region[1]:] > 0).any()


def test_overlap_keeps_long_pair_across_windows(tmp_path):
    bam = str(tmp_path / 'long_pair.bam')
    header = {'HD': {'VN': '1.6', 'SO': 'coordinate'},
              'SQ': [{'SN': 'chr1', 'LN': 1000}]}
    records = []
    for pos, mate_pos, flag, tlen in (
            (90, 250, 99, 210), (250, 90, 147, -210)):
        read = pysam.AlignedSegment()
        read.query_name = 'long-pair'
        read.query_sequence = 'A' * 50
        read.query_qualities = pysam.qualitystring_to_array('I' * 50)
        read.flag = flag
        read.reference_id = 0
        read.reference_start = pos
        read.mapping_quality = 60
        read.cigar = [(0, 50)]
        read.next_reference_id = 0
        read.next_reference_start = mate_pos
        read.template_length = tlen
        records.append(read)
    with pysam.AlignmentFile(bam, 'wb', header=header) as handle:
        for read in records:
            handle.write(read)
    pysam.index(bam)

    # Only the forward mate touches the whitelist; the reverse mate is kept with it.
    output = tmp_path / 'out.bw'
    synthetic.coverage_cli(bam, output, bin_size=1, aggregation='count',
                           filter_by_overlap=True, whitelist={'chr1': [(90, 100)]},
                           max_zooms=0)
    assert _values(str(output), 'chr1', 1000)[250] == 1


def test_overlap_is_splice_aware(tmp_path):
    # chr_cigar read is 10S20M10N10M10S: whitelisting the N gap must NOT keep it.
    r = next(iter(pysam.AlignmentFile(CIGAR, "rb").fetch("chr_cigar")))
    blocks = r.get_blocks()
    gap = (blocks[0][1], blocks[1][0])
    L = _chrom_len(CIGAR, "chr_cigar")
    out = str(tmp_path / "s.bw")
    _coverage.bam_coverage_bigwig(CIGAR, out, bin_size=1, aggregation="sum",
                                  filter_mode="deeptools", filter_by_overlap=True,
                                  whitelist={"chr_cigar": [gap]})
    assert np.all(_values(out, "chr_cigar", L) == 0)          # spliced over -> dropped
    out2 = str(tmp_path / "s2.bw")
    _coverage.bam_coverage_bigwig(CIGAR, out2, bin_size=1, aggregation="sum",
                                  filter_mode="deeptools", filter_by_overlap=True,
                                  whitelist={"chr_cigar": [(blocks[0][0], blocks[0][0] + 5)]})
    assert (_values(out2, "chr_cigar", L) > 0).any()           # aligned block -> kept


# --- BPM normalization -----------------------------------------------------

def test_bpm_sums_to_million(tmp_path):
    raw = str(tmp_path / "raw.bw")
    bpm = str(tmp_path / "bpm.bw")
    _coverage.bam_coverage_bigwig(PAIRED, raw, bin_size=50, aggregation="count",
                                  filter_mode="deeptools")
    _coverage.bam_coverage_bigwig(PAIRED, bpm, bin_size=50, aggregation="count",
                                  filter_mode="deeptools", normalization="bpm")
    L = _chrom_len(PAIRED, "chr2")
    r = _perbin(raw, "chr2", L, 50)
    b = _perbin(bpm, "chr2", L, 50)
    assert np.allclose(b, r * 1e6 / r.sum(), rtol=1e-4)
    assert abs(b.sum() - 1e6) < 1.0


@pytest.mark.parametrize("normalization", ["none", "cpm", "bpm"])
def test_scale_factor_minus_is_additional(tmp_path, normalization):
    common = dict(bin_size=50, aggregation="count", filter_mode="deeptools",
                  strandedness="reverse", filter_rna_strand="split",
                  normalization=normalization)
    p0 = str(tmp_path / "p0.bw")
    m0 = str(tmp_path / "m0.bw")
    _coverage.bam_coverage_bigwig(PAIRED, p0, m0, **common)
    p1 = str(tmp_path / "p1.bw")
    m1 = str(tmp_path / "m1.bw")
    _coverage.bam_coverage_bigwig(PAIRED, p1, m1, scale_factor=2.0,
                                  scale_factor_minus=-3.0, **common)
    L = _chrom_len(PAIRED, "chr2")
    assert np.allclose(_perbin(p1, "chr2", L, 50),
                       2 * _perbin(p0, "chr2", L, 50))
    assert np.allclose(_perbin(m1, "chr2", L, 50),
                       -6 * _perbin(m0, "chr2", L, 50))


def test_bpm_split_pooled_denominator(tmp_path):
    plus = str(tmp_path / "p.bw")
    minus = str(tmp_path / "m.bw")
    _coverage.bam_coverage_bigwig(
        PAIRED, plus, minus, bin_size=50, aggregation="count", filter_mode="deeptools",
        strandedness="reverse", filter_rna_strand="split", normalization="bpm")
    L = _chrom_len(PAIRED, "chr2")
    total = _perbin(plus, "chr2", L, 50).sum() + _perbin(minus, "chr2", L, 50).sum()
    assert abs(total - 1e6) < 1.0  # pooled denominator -> the two tracks share it


# --- P8b: strand-oriented touch (--featureTouchStrand) ---------------------

def _tf_reverse(r):  # transcript strand under reverse (dUTP) library
    read_sign = -1 if r.is_reverse else 1
    is_r2 = (r.flag & 0x1) and (r.flag & 0x80)
    return read_sign if is_r2 else -read_sign


def _touchstrand_gt(region, feat_strand, mode):
    keep = set()
    for r in _primary_reads(PAIRED, "chr2"):
        if not any(bs < region[1] and be > region[0] for bs, be in r.get_blocks()):
            continue
        fs = _tf_reverse(r)
        ok = {"ignore": True, "sense": fs == feat_strand,
              "antisense": fs == -feat_strand}[mode]
        if ok:
            keep.add(r.query_name)
    return _perbase_for_qnames(PAIRED, "chr2", keep)


@pytest.mark.parametrize("feat", [1, -1])
@pytest.mark.parametrize("mode", ["ignore", "sense", "antisense"])
def test_feature_touch_strand(tmp_path, feat, mode):
    region = (5000100, 5000300)
    out = str(tmp_path / "t.bw")
    _coverage.bam_coverage_bigwig(
        PAIRED, out, bin_size=1, aggregation="sum", filter_mode="deeptools",
        whitelist={"chr2": [(region[0], region[1], feat)]}, filter_by_overlap=True,
        strandedness="reverse", feature_touch_strand=mode)
    L = _chrom_len(PAIRED, "chr2")
    assert np.array_equal(_values(out, "chr2", L),
                          _touchstrand_gt(region, feat, mode).astype(float))


# --- P9: strandedness inference --------------------------------------------

def _tf_forward(r):
    read_sign = -1 if r.is_reverse else 1
    is_r2 = (r.flag & 0x1) and (r.flag & 0x80)
    return -read_sign if is_r2 else read_sign


@pytest.mark.parametrize("gene", [1, -1])
def test_infer_strandedness_matches_ground_truth(tmp_path, gene):
    reg = (5000000, 5010000)
    fwd = rev = 0
    for r in _primary_reads(PAIRED, "chr2"):
        if r.reference_start >= reg[1] or r.reference_end <= reg[0]:
            continue
        if _tf_forward(r) == gene:
            fwd += 1
        else:
            rev += 1
    fraction = fwd / (fwd + rev)
    expected = "forward" if fraction >= 0.8 else "reverse" if fraction <= 0.2 else "none"
    options = ("-bs", "1000", "--filterMode", "deeptools")
    assert synthetic.inferred_strandedness(
        tmp_path, PAIRED, [("2", reg[0], reg[1], gene)], *options) == expected
    # flipping the gene strand flips the call
    flipped = {"forward": "reverse", "reverse": "forward", "none": "none"}[expected]
    assert synthetic.inferred_strandedness(
        tmp_path, PAIRED, [("chr2", reg[0], reg[1], -gene)], *options) == flipped


def test_infer_strandedness_ignores_multimappers(tmp_path):
    # Sense reads at MAPQ 60 and more antisense multimappers at MAPQ 1 (like
    # rRNA reads on ORFs inside a repeat): only the unique reads decide.
    reads = [synthetic.record("u%d" % i, 10 + 3 * i, -1, 0, 0, mtid=-1, mapq=60)
             for i in range(20)]
    reads += [synthetic.record("m%d" % i, 12 + 3 * i, -1, 16, 0, mtid=-1, mapq=1)
              for i in range(30)]
    bam = tmp_path / "reads.bam"
    synthetic.write_bam(bam, sorted(reads, key=lambda r: r.reference_start))
    assert synthetic.inferred_strandedness(tmp_path, bam, [("chr1", 0, 200, 1)]) == "forward"


def _inferred_calls_and_fractions(tmp_path, capsys, alignments, probes, *options):
    """{name: call} and {name: reported forward fraction} for each alignment file."""
    calls, fractions = {}, {}
    for name, path in alignments.items():
        capsys.readouterr()
        calls[name] = synthetic.inferred_strandedness(tmp_path, path, probes, *options)
        fractions[name] = re.search(r"forward-fraction ([\d.]+)", capsys.readouterr().err).group(1)
    return calls, fractions


def test_infer_strandedness_ignores_the_order_of_reads_with_one_start(tmp_path, capsys):
    """200 sense and 200 antisense reads starting at one base of one of 100 probes."""
    sense, antisense = ([synthetic.record(f"{flag}-{i}", 1010, -1, flag, 0, mtid=-1,
                                          cigar=((0, length),)) for i in range(200)]
                        for flag, length in ((0, 10), (16, 12)))
    alignments = {}
    for name, reads in (("sense first", sense + antisense), ("antisense first", antisense + sense),
                        ("alternating", [r for both in zip(sense, antisense) for r in both])):
        alignments[name] = tmp_path / f"{name}.bam"
        synthetic.write_bam(alignments[name], reads, (102000,))
    probes = [("chr1", start, start + 50, 1) for start in range(1000, 101000, 1000)]
    calls, fractions = _inferred_calls_and_fractions(tmp_path, capsys, alignments, probes)
    assert calls == dict.fromkeys(alignments, "none"), fractions
    assert len(set(fractions.values())) == 1, fractions


def test_infer_strandedness_is_the_same_for_bam_and_cram(tmp_path, capsys):
    """129 probes, of which only the middle one holds reads."""
    empty = [("chr22", start + 10 * i, start + 10 * i + 1, 1)
             for start in (0, 40000000) for i in range(64)]
    alignments = {suffix: ROOT + "pointseq_slice." + suffix for suffix in ("bam", "cram")}
    calls, fractions = _inferred_calls_and_fractions(
        tmp_path, capsys, alignments, empty + [("chr22", 36250000, 36350000, 1)], "-bs", "1000")
    assert calls == {"bam": "forward", "cram": "forward"}, fractions
    assert fractions["bam"] == fractions["cram"]


def _single_reads(prefix, count, flag, cigar=((0, 10),)):
    return [synthetic.record(f"{prefix}{i}", 1010, -1, flag, 0, mtid=-1, cigar=cigar)
            for i in range(count)]


_LONG_CIGAR = ((0, 5), (1, 1)) * 600
_SENSE_PAIR = [synthetic.record("pair", 1010, 1100, 99, 100), synthetic.record("pair", 1100, 1010, 147, -100)]


@pytest.mark.parametrize("reads, probes, expected", [
    pytest.param(_single_reads("s", 9, 0, _LONG_CIGAR) + _single_reads("a", 1, 16, _LONG_CIGAR), 1,
                 ("forward", "0.900", "10"), id="reads of 1,200 CIGAR entries count"),
    pytest.param(_single_reads("s", 200, 0) + _single_reads("a", 800, 16), 128,
                 ("reverse", "0.200", "1000"), id="a pile on one start is all used"),
    pytest.param(_single_reads("a", 9, 16) + _SENSE_PAIR, 1,
                 ("reverse", "0.100", "10"), id="a pair and a single read are one each"),
])
def test_infer_strandedness_counts_every_observation(tmp_path, capsys, reads, probes, expected):
    """File-probe inference counts each read or proper pair once, whatever its shape or pile."""
    bam = tmp_path / "reads.bam"
    synthetic.write_bam(bam, reads, (130000,))
    call = synthetic.inferred_strandedness(
        tmp_path, bam, [("chr1", 1000 * i, 1000 * i + 50, 1) for i in range(1, probes + 1)])
    report = re.search(r"forward-fraction ([\d.]+) over (\d+)", capsys.readouterr().err)
    assert (call, *report.groups()) == expected


def test_infer_strandedness_samples_the_same_reads_in_bam_and_cram(tmp_path, monkeypatch):
    """A pile of 200 reads with = and X in their CIGARs: a sample of 100 is the same in BAM and CRAM."""
    reads = (_single_reads("s", 160, 0, ((7, 4), (8, 2), (7, 4))) + _single_reads("a", 40, 16, ((7, 5), (8, 5))))
    counts = {}
    for fmt in ("bam", "cram"):
        monkeypatch.setattr(synthetic, "_format", fmt)
        synthetic.write_bam(tmp_path / ("reads." + fmt), reads, (2000,))
        found = numerical__coverage.infer_strandedness(
            str(tmp_path / ("reads." + fmt)), [("chr1", 1000, 1050, 1)], 0, True, False, [], 0,
            sample_size=100)
        counts[fmt] = (found["forward"], found["reverse"])
    assert counts["bam"] == counts["cram"], counts
    assert sum(counts["bam"]) == 100


def test_infer_strandedness_empty(tmp_path):
    assert synthetic.inferred_strandedness(
        tmp_path, PAIRED, [("chr2", 0, 10, 1)], "-bs", "1000") == "none"


@pytest.mark.parametrize("probe_chrom", ["chr2", "2"])
def test_cli_strandedness_file(tmp_path, probe_chrom):
    from deeptoolsr import bamCoverage
    bed = tmp_path / "probes.bed"
    bed.write_text(f"{probe_chrom}\t5000000\t5010000\tg\t0\t-\n")
    out = str(tmp_path / "o.bw")
    # inference returns "none" on this mixed synthetic data -> plain run succeeds
    bamCoverage.main(["-b", PAIRED, "-o", out, "-bs", "50",
                      "--normalizeUsing", "read-count",
                      "--filterMode", "deeptools", "--strandedness", "file=" + str(bed)])
    assert os.path.exists(out)


def test_strandedness_colon_alias_is_rejected(tmp_path):
    from deeptoolsr import bamCoverage
    with pytest.raises(SystemExit, match='file=BED'):
        bamCoverage.main([
            '-b', PAIRED, '-o', str(tmp_path / 'old.bw'),
            '--strandedness', 'file:' + str(tmp_path / 'probes.bed')])


def _named_reads_bam(path, names):
    """One 10 bp forward read at 0-10 on each 20 bp chromosome of `names`."""
    from tests.helpers.coverage import record
    header = {"HD": {"SO": "coordinate"},
              "SQ": [{"SN": name, "LN": 20} for name in names]}
    with pysam.AlignmentFile(str(path), "wb", header=header) as handle:
        for tid in range(len(names)):
            handle.write(record(f"r{tid}", 0, -1, 0, 0, tid=tid, mtid=-1))
    pysam.index(str(path))
    return path


def _masked_run(tmp_path, bam, bed, name="out.bw"):
    output = tmp_path / name
    bamCoverage.main(["-b", str(bam), "-o", str(output), "-bs", "1", "-p", "1",
                      "--zoomLevels", "0", "--normalizeUsing", "read-count",
                      "-bl", str(bed)])
    return output


def test_bam_bed_chromosome_aliases_are_exact_first(tmp_path):
    bam = _named_reads_bam(tmp_path / "names.bam", ["1", "chr1", "chrM"])
    bed = tmp_path / "regions.bed"
    bed.write_text("1\t0\t5\nchr1\t5\t10\nMT\t0\t5\n")
    output = _masked_run(tmp_path, bam, bed)
    read = np.r_[np.ones(10), np.zeros(10)]
    for chrom, (start, end) in (("1", (0, 5)), ("chr1", (5, 10)), ("chrM", (0, 5))):
        expected = read.copy()
        expected[start:end] = 0
        np.testing.assert_array_equal(_values(str(output), chrom, 20), expected, err_msg=chrom)


def test_unresolved_bed_chromosomes_warn_once_and_remain_empty(
        tmp_path, capsys):
    bam = _named_reads_bam(tmp_path / "names.bam", ["chr1"])
    bed = tmp_path / 'regions.bed'
    bed.write_text(
        'missing	0	10\nmissing	20	30\n'
        'also_missing	0	10\tgene\t0\t+\n')

    output = _masked_run(tmp_path, bam, bed)
    np.testing.assert_array_equal(_values(str(output), "chr1", 20), np.r_[np.ones(10), np.zeros(10)])
    warning = capsys.readouterr().err
    assert 'omitted unresolved chromosome names' in warning
    assert warning.count('missing') == 2  # one within also_missing, one distinct name

    with pytest.raises(SystemExit, match="no stranded"):
        bamCoverage.main(["-b", str(bam), "-o", str(tmp_path / "probe.bw"),
                          "--strandedness", f"file={bed}"])
    warning = capsys.readouterr().err
    assert 'omitted unresolved chromosome name' in warning
    assert 'also_missing' in warning


def test_unresolved_ignore_for_normalization_warns(tmp_path, capsys):
    from deeptoolsr import bamCoverage
    output = tmp_path / 'out.bw'
    bamCoverage.main([
        '-b', PAIRED, '-o', str(output), '--binSize', '10000000',
        '--normalizeUsing', 'CPM', '--ignoreForNormalization', 'typoChrom'])
    assert output.exists()
    warning = capsys.readouterr().err
    assert '--ignoreForNormalization' in warning
    assert 'typoChrom' in warning


@pytest.mark.parametrize('flagged', [False, True])
def test_ignore_duplicates_warns_when_no_read_is_flagged(tmp_path, capsys, flagged):
    # --ignoreDuplicates relies on the BAM duplicate flag (0x400); a BAM where
    # no read carries it was most likely never marked, so the user is told.
    from tests.helpers.coverage import record, write_bam
    bam = tmp_path / 'reads.bam'
    write_bam(bam, [record(f'r{i}', 10 * i, -1, 1024 if flagged and i == 2 else 0, 0, mtid=-1)
                    for i in range(4)])
    bamCoverage.main(['-b', str(bam), '-o', str(tmp_path / 'out.bw'), '--ignoreDuplicates'])
    warning = [line for line in capsys.readouterr().err.splitlines() if '--ignoreDuplicates' in line]
    assert bool(warning) != flagged
    assert all('flag' in line.lower() or 'mark' in line.lower() for line in warning)


@pytest.mark.parametrize("value", ["off", "reads", "fragments", "auto", "sometimes"])
def test_filter_by_overlap_rejects_values(tmp_path, capsys, value):
    output = tmp_path / "out.bw"
    with pytest.raises(SystemExit) as exc:
        bamCoverage.main(["-b", PAIRED, "-o", str(output), "--filterByOverlap", value])
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "--filterByOverlap" in error and value in error and "unrecognized" in error
    assert not output.exists()


def test_probe_regions_merge_duplicates_and_remove_opposite_overlap(tmp_path):
    # Evidence comes only from 10-25 and 35-40 (+): three sense reads at 12-22
    # call forward; ten antisense reads inside the doubly annotated 25-35
    # would outweigh them.
    from tests.helpers.coverage import record, write_bam
    bam = tmp_path / "reads.bam"
    write_bam(bam, [record(f"f{i}", 12, -1, 0, 0, mtid=-1) for i in range(3)]
              + [record(f"r{i}", 27, -1, 16, 0, mtid=-1, cigar=((0, 5),)) for i in range(10)])
    probes = [("1", 10, 30, 1), ("chr1", 20, 40, 1), ("chr1", 25, 35, -1)]
    assert synthetic.inferred_strandedness(tmp_path, bam, probes) == "forward"


# --- bedGraph output -------------------------------------------------------

OUTPUT_OPTIONS = {
    "plain": [],
    "cpm": ["--normalizeUsing", "CPM"],
    "bpm": ["--normalizeUsing", "BPM"],
    "extend": ["--extendReads", "150"],
    "collapse": ["--collapse", "5prime"],
    "split": ["--strandedness", "reverse", "--filterRNAstrand", "split"],
    "blacklist": ["--blackListFileName", "{blacklist}"],
}


def _runs(path):
    """Every (chrom, start, end, value) run of a bigWig or bedGraph(.gz) output,
    equal neighbours joined and values at bedGraph's precision (%g)."""
    if path.suffix == ".bw":
        with pyBigWig.open(str(path)) as bw:
            rows = [(c, s, e, v) for c in bw.chroms() for s, e, v in bw.intervals(c) or ()]
    else:
        with (gzip.open if path.suffix == ".gz" else open)(path, "rt") as fh:
            rows = [(c, int(s), int(e), float(v))
                    for c, s, e, v in (line.split("\t") for line in fh)]
    runs = []
    for c, s, e, v in rows:
        v = float(f"{v:g}")
        if runs and runs[-1][0] == c and runs[-1][2] == s and runs[-1][3] == v:
            runs[-1][2] = e
        else:
            runs.append([c, s, e, v])
    return runs


@pytest.mark.parametrize("option", OUTPUT_OPTIONS)
def test_every_output_format_holds_the_same_track(tmp_path, option):
    """bigWig, bedGraph and bedGraph.gz carry the same runs for each output
    path: plain, normalised (CPM; BPM replays a stored scan), extended,
    collapsed, strand-split and masked."""
    bam = ROOT + "pointseq_slice.bam"  # real paired, spliced, both strands
    blacklist = tmp_path / "blacklist.bed"
    blacklist.write_text("chr22\t36270003\t36290005\nchr22\t36320000\t36320010\n")
    options = [value.format(blacklist=blacklist) for value in OUTPUT_OPTIONS[option]]
    tracks = {}
    for name in ("cov.bw", "cov.bedgraph", "cov.bedgraph.gz"):
        out = tmp_path / name.replace(".", "_")
        out.mkdir()
        fmt = "bigwig" if name.endswith(".bw") else "bedgraph"
        bamCoverage.main(["-b", bam, "-o", str(out / name), "-of", fmt, "-bs", "7",
                          "-p", "2", *options])
        tracks[name] = {path.name.removesuffix(".gz").rsplit(".", 1)[0]: _runs(path)
                        for path in out.iterdir()}
    expected = tracks.pop("cov.bw")
    assert all(expected.values()) and len(expected) == (2 if option == "split" else 1)
    for name, got in tracks.items():
        assert got == expected, name


# --- CLI -------------------------------------------------------------------

def test_cli_exposes_one_semantic_metric_selector():
    from deeptoolsr import bamCoverage
    parser = bamCoverage.parse_arguments()
    args = parser.parse_args(["-b", PAIRED, "-o", "out.bw"])
    assert args.normalizeUsing == "coverage-mean"
    assert not hasattr(args, "binAggregation")
    with pytest.raises(SystemExit):
        parser.parse_args([
            "-b", PAIRED, "-o", "out.bw", "--binAggregation", "count"])


def test_cli_runs_and_splits(tmp_path):
    from deeptoolsr import bamCoverage
    out = str(tmp_path / "cli.bw")
    bamCoverage.main(["-b", PAIRED, "-o", out, "-bs", "50",
                      "--normalizeUsing", "read-count",
                      "--filterMode", "deeptools"])
    assert os.path.exists(out)
    sp = str(tmp_path / "s.bw")
    bamCoverage.main(["-b", PAIRED, "-o", sp, "--filterRNAstrand", "split",
                      "--strandedness", "reverse", "--suffix", ".plus", ".minus"])
    assert os.path.exists(str(tmp_path / "s.plus.bw"))
    assert os.path.exists(str(tmp_path / "s.minus.bw"))


def test_cli_split_without_strandedness_errors(tmp_path):
    from deeptoolsr import bamCoverage
    with pytest.raises(SystemExit):
        bamCoverage.main(["-b", PAIRED, "-o", str(tmp_path / "x.bw"),
                          "--filterRNAstrand", "split"])


# From audit regressions.

@pytest.fixture()
def io_native_backends(monkeypatch):
    monkeypatch.delenv('DTP_BAM_BACKEND', raising=False)


@pytest.mark.usefixtures('io_native_backends')
def test_corrupt_bam_is_not_committed_as_success(tmp_path):
    source = tmp_path / 'corrupt.bam'
    header = {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': 'chr1', 'LN': 100000}]}
    with pysam.AlignmentFile(str(source), 'wb', header=header) as bam:
        for i in range(2000):
            record = pysam.AlignedSegment()
            record.query_name = f'r{i}'
            record.query_sequence = 'A' * 50
            record.flag = 0
            record.reference_id = 0
            record.reference_start = i * 20
            record.mapping_quality = 60
            record.cigar = [(0, 50)]
            bam.write(record)
    pysam.index(str(source))
    data = bytearray(source.read_bytes())
    offsets, pos = ([], 0)
    while pos < len(data):
        offsets.append(pos)
        pos += struct.unpack_from('<H', data, pos + 16)[0] + 1
    data[offsets[2] + 20] ^= 255
    source.write_bytes(data)
    output = tmp_path / 'output.bedgraph'
    output.write_bytes(b'PREVIOUS VALID RESULT')
    with pytest.raises(SystemExit):
        bamCoverage.main(['-b', str(source), '-o', str(output), '--outFileFormat', 'bedgraph', '--binSize', '100'])
    assert output.read_bytes() == b'PREVIOUS VALID RESULT'


# From numerical audit regressions.

def write_bam(path, paired=False):
    chromosomes = ['chr1'] if paired else ['chr1', 'chr2']
    header = {'HD': {'VN': '1.6', 'SO': 'coordinate'}, 'SQ': [{'SN': chrom, 'LN': 100} for chrom in chromosomes]}
    with pysam.AlignmentFile(str(path), 'wb', header=header) as out:
        for i in range(2):
            read = pysam.AlignedSegment()
            read.query_name = 'pair' if paired else f'read{i}'
            read.query_sequence = 'A' * 10
            read.flag = [99, 147][i] if paired else 0
            read.reference_id = 0 if paired else i
            read.reference_start = [10, 50][i] if paired else 10
            read.mapping_quality = 60
            read.cigarstring = '10M'
            if paired:
                read.next_reference_id = 0
                read.next_reference_start = [50, 10][i]
                read.template_length = [50, -50][i]
            out.write(read)
    pysam.index(str(path))


def bw_values(path, chrom='chr1'):
    with pyBigWig.open(str(path)) as bw:
        return np.array(bw.values(chrom, 0, bw.chroms(chrom)))


@pytest.mark.parametrize('normalization', ['BPM', 'CPM'])
@pytest.mark.parametrize('threads', [1, 2])
def test_n02_ignore_chromosome_changes_normalization_denominator(tmp_path, normalization, threads):
    bam = tmp_path / 'two.bam'
    write_bam(bam)
    observed = []
    for ignore in (False, True):
        output = tmp_path / f'{normalization}{ignore}.bw'
        args = ['-b', str(bam), '-o', str(output), '--binSize', '10', '-p', str(threads), '--normalizeUsing', normalization]
        if ignore:
            args += ['--ignoreForNormalization', '2']
        bamCoverage.main(args)
        observed.append(bw_values(output)[10])
        assert bw_values(output, 'chr2')[10] == observed[-1]
    assert observed == [500000, 1000000]


def _extend_run(bam, output, *extend, threads=1):
    bamCoverage.main(['-b', str(bam), '-o', str(output), '-bs', '1', '-p', str(threads),
                      '--zoomLevels', '0', '--countUnit', 'fragment', '--extendReads', *extend])
    return output.read_bytes()


def test_native_fragment_estimation_uses_tlen(tmp_path):
    bam = tmp_path / 'paired.bam'
    write_bam(bam, paired=True)
    assert (_extend_run(bam, tmp_path / 'auto.bw')
            == _extend_run(bam, tmp_path / 'tlen.bw', '50'))
    # A dovetailed proper pair (reverse mate left of the forward mate) has
    # |TLEN| 30, shorter than its 50 bp reads; bare --extendReads extends the
    # singleton at 200 by that estimate, not by the read length.
    from tests.helpers.coverage import record, write_bam as write_reads
    dovetail, output = tmp_path / 'dovetail.bam', tmp_path / 'dovetail.bw'
    write_reads(dovetail, [record('d', 100, 120, 147, -30, cigar=((0, 50),)),
                           record('d', 120, 100, 99, 30, cigar=((0, 50),)),
                           record('s', 200, -1, 0, 0, mtid=-1)], (300,))
    bamCoverage.main(['-b', str(dovetail), '-o', str(output), '-bs', '1',
                      '--extendReads', '--countUnit', 'fragment'])
    np.testing.assert_array_equal(np.nan_to_num(bw_values(output)[200:]), np.r_[np.ones(30), np.zeros(70)])


@pytest.mark.parametrize('paired', [True, False])
def test_fragment_estimation_is_the_same_per_reference_and_serial(tmp_path, paired):
    # References scanned in parallel number their records as one serial scan
    # would, counting placed unmapped records; names repeat across references.
    from tests.helpers.coverage import record, write_bam as write_reads
    rng = np.random.default_rng(7)
    reads = []
    for tid in (0, 2, 3):
        for i in range(300):
            start, length = int(rng.integers(0, 900)), int(rng.integers(20, 400))
            name = f'r{i % 40}'
            if paired:
                mate = start + max(0, length - 10)
                reads += [record(name, start, mate, 99, length, tid=tid, mtid=tid),
                          record(name, mate, start, 147, -length, tid=tid, mtid=tid)]
            else:
                reads.append(record(name, start, -1, 0, 0, tid=tid, mtid=-1,
                                    cigar=((0, int(rng.integers(5, 30))),)))
            if i % 7 == 0:
                reads.append(record(f'u{i}', start, start, 0x4 | 0x1 | 0x20, 0, tid=tid, mtid=tid))
    bam = tmp_path / 'references.bam'
    write_reads(bam, reads, (2000, 2000, 2000, 2000))
    serial = _extend_run(bam, tmp_path / 'serial.bw')
    assert _extend_run(bam, tmp_path / 'parallel.bw', threads=4) == serial


@pytest.mark.parametrize('threads', [1, 2])
def test_n02_bpm_exclusions_share_denominator_across_split_tracks(tmp_path, threads):
    backend = numerical__coverage
    bam, plus, minus = (tmp_path / 'split.bam', tmp_path / 'plus.bw', tmp_path / 'minus.bw')
    with pysam.AlignmentFile(str(bam), 'wb', header={'HD': {'SO': 'coordinate'}, 'SQ': [{'SN': chrom, 'LN': 100} for chrom in ('chr1', 'chr2')]}) as out:
        for chrom in range(2):
            for reverse in (False, True):
                read = pysam.AlignedSegment()
                read.query_name = f'read{chrom}{reverse}'
                read.query_sequence = 'A' * 10
                read.reference_id = chrom
                read.reference_start = 30 if reverse else 10
                read.cigarstring = '10M'
                read.flag = 16 if reverse else 0
                out.write(read)
    pysam.index(str(bam))
    backend.bam_coverage_bigwig(str(bam), str(plus), str(minus), bin_size=10, aggregation='count', normalization='bpm', strandedness='forward', filter_rna_strand='split', ignore_for_normalization=['2'], threads=threads, window_size=2, scale_factor=3, scale_factor_minus=-2)
    for chrom in ('chr1', 'chr2'):
        expected = np.zeros(100)
        expected[10:20] = 3 * 1000000.0 / 2
        np.testing.assert_array_equal(bw_values(plus, chrom), expected)
        expected[:] = 0
        expected[30:40] = -6 * 1000000.0 / 2
        np.testing.assert_array_equal(bw_values(minus, chrom), expected)


@pytest.mark.parametrize('split', [False, True])
def test_n02_bpm_empty_denominator_preserves_existing_outputs(tmp_path, split):
    bam = tmp_path / 'two.bam'
    write_bam(bam)
    base = tmp_path / 'output.bw'
    paths = [tmp_path / 'output.plus.bw', tmp_path / 'output.minus.bw'] if split else [base]
    for path in paths:
        path.write_bytes(b'previous valid coverage')
    args = ['-b', str(bam), '-o', str(base), '--normalizeUsing', 'BPM', '--ignoreForNormalization', 'chr1', 'chr2', '-p', '2']
    if split:
        args += ['--strandedness', 'forward', '--filterRNAstrand', 'split']
    before = set(tmp_path.iterdir())
    with pytest.raises(SystemExit, match='BPM denominator is zero'):
        bamCoverage.main(args)
    for path in paths:
        assert path.read_bytes() == b'previous valid coverage'
    assert set(tmp_path.iterdir()) == before


# Argument contract.

TEST_DATA = Path(__file__).parent / 'test_data'


CONTRACT_PAIRED = TEST_DATA / 'test_paired.bam'


def test_bam_collapse_extension_conflict_is_rejected_before_output(tmp_path, capsys):
    from deeptoolsr import bamCoverage
    output = tmp_path / 'out.bw'
    with pytest.raises(SystemExit):
        bamCoverage.main(['-b', str(CONTRACT_PAIRED), '-o', str(output), '--extendReads', '200', '--collapse', 'center'])
    assert 'cannot be used together' in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize('extra,message', [(['--collapsedLength', '5'], 'unused without --collapse'), (['--scaleFactorMinus', '-1'], 'unused unless --filterRNAstrand split'), (['--suffix', '.a', '.b'], 'unused unless --filterRNAstrand split'), (['--normalizationDenominator', 'filtered'], 'unused unless --normalizeUsing is CPM or RPKM'), (['--normalizeUsing', 'BPM', '--exactScaling'], 'unused unless --normalizeUsing is CPM or RPKM'), (['--normalizeUsing', 'CPM', '--normalizationDenominator', 'filtered', '--exactScaling'], 'redundant with --normalizationDenominator filtered'), (['--ignoreForNormalization', 'chrM'], 'unused for unnormalized coverage metrics'), (['--referenceFasta', 'missing.fa'], 'unused for BAM/SAM input')])
def test_explicit_inert_bam_options_warn(tmp_path, capsys, extra, message):
    bam = _probe_bam(tmp_path)
    output = tmp_path / 'out.bw'
    bamCoverage.main(['-b', str(bam), '-o', str(output)] + extra)
    assert output.exists()
    option = [word for word in extra if word.startswith('--')][-1]
    warning = [line for line in capsys.readouterr().err.splitlines() if message in line]
    assert warning and option in warning[0]


def _strand_reads(tmp_path):
    """Single-end 100 bp reads on chr1:0-400 (strandedness forward): two + and
    one - read at 0-100, one + and three - reads at 200-300."""
    from tests.helpers.coverage import record, write_bam
    bam = tmp_path / 'strands.bam'
    layout = [(0, 0), (0, 0), (0, 16), (200, 0), (200, 16), (200, 16), (200, 16)]
    write_bam(bam, [record(f'r{i}', start, -1, flag, 0, mtid=-1, cigar=((0, 100),))
                    for i, (start, flag) in enumerate(layout)], (400,))
    return bam


@pytest.mark.parametrize('listing,touch,split,expected', [
    # Unsplit stranded output: a + entry masks only + fragments under sense.
    ('-bl', 'sense', False, [[1, 0, 1, 0]]),
    ('-bl', 'antisense', False, [[2, 0, 3, 0]]),
    ('-bl', 'ignore', False, [[0, 0, 0, 0]]),
    ('-bl', None, False, [[1, 0, 1, 0]]),          # sense is the stranded default
    ('-wl', 'sense', False, [[2, 0, 3, 0]]),
    ('-wl', 'antisense', False, [[1, 0, 1, 0]]),
    ('-wl', 'ignore', False, [[3, 0, 4, 0]]),
    # Split output: one strand per file.
    ('-bl', 'sense', True, [[0, 0, 1, 0], [1, 0, 0, 0]]),
    ('-bl', 'antisense', True, [[2, 0, 0, 0], [0, 0, 3, 0]]),
    ('-bl', 'ignore', True, [[0, 0, 0, 0], [0, 0, 0, 0]]),
])
def test_stranded_bin_mask_follows_feature_touch_strand(tmp_path, listing, touch, split, expected):
    from tests.helpers.coverage import read_values
    bam = _strand_reads(tmp_path)
    bed = tmp_path / 'list.bed'
    bed.write_text('chr1\t0\t100\ta\t0\t+\nchr1 200 300 b 0 -\n')  # whitespace line too
    output = tmp_path / 'out.bw'
    args = ['-b', str(bam), '-o', str(output), '-bs', '100', '--normalizeUsing', 'read-count',
            '--strandedness', 'forward', listing, str(bed)]
    if touch:
        args += ['--featureTouchStrand', touch]
    if split:
        args += ['--filterRNAstrand', 'split']
    bamCoverage.main(args)
    outputs = ([tmp_path / 'out.plus.bw', tmp_path / 'out.minus.bw'] if split else [output])
    for path, bins in zip(outputs, expected, strict=True):
        np.testing.assert_array_equal(read_values(path)[::100], bins)


def test_unstranded_bin_mask_is_positional(tmp_path):
    from tests.helpers.coverage import read_values
    bam = _strand_reads(tmp_path)
    bed = tmp_path / 'list.bed.gz'
    with gzip.open(bed, 'wt') as handle:
        handle.write('chr1\t0\t100\ta\t0\t+\nchr1\t200\t300\tb\t0\t-\n')
    output = tmp_path / 'out.bw'
    bamCoverage.main(['-b', str(bam), '-o', str(output), '-bs', '100',
                      '--normalizeUsing', 'read-count', '-bl', str(bed)])
    np.testing.assert_array_equal(read_values(output)[::100], [0, 0, 0, 0])


def test_gtf_blacklist_masks_transcripts(tmp_path):
    from tests.helpers.coverage import read_values
    bam = _strand_reads(tmp_path)
    gtf = tmp_path / 'list.gtf.gz'
    with gzip.open(gtf, 'wt') as handle:
        handle.write('chr1\tsrc\ttranscript\t1\t100\t.\t+\t.\tgene_id "a"; transcript_id "a";\n'
                     'chr1\tsrc\texon\t201\t300\t.\t-\t.\tgene_id "b"; transcript_id "b";\n')
    output = tmp_path / 'out.bw'
    bamCoverage.main(['-b', str(bam), '-o', str(output), '-bs', '100', '--normalizeUsing',
                      'read-count', '--strandedness', 'forward', '-bl', str(gtf)])
    np.testing.assert_array_equal(read_values(output)[::100], [1, 0, 4, 0])


def _probe_bam(tmp_path):
    from tests.helpers.coverage import record, write_bam
    bam = tmp_path / "reads.bam"
    write_bam(bam, [record("f", 12, -1, 0, 0, mtid=-1)])
    return bam


def test_probe_bed_reads_gzip_and_undecodable_names(tmp_path):
    bam = _probe_bam(tmp_path)
    bed = tmp_path / "probes.bed.gz"
    with gzip.open(bed, "wb") as handle:
        handle.write(b"chr1\t10\t30\tg\xe9ne\t0\t+\n")
    inferred, explicit = tmp_path / "inferred.bw", tmp_path / "explicit.bw"
    common = ["-b", str(bam), "-bs", "1", "--filterRNAstrand", "forward"]
    bamCoverage.main(common + ["-o", str(inferred), "--strandedness", f"file={bed}"])
    bamCoverage.main(common + ["-o", str(explicit), "--strandedness", "forward"])
    assert inferred.read_bytes() == explicit.read_bytes()


def test_probe_bed_parse_errors_name_the_file(tmp_path, capsys):
    bam = _probe_bam(tmp_path)
    bed = tmp_path / "probes.bed"
    bed.write_text("chr1\tten\t30\tg\t0\t+\n")
    output = tmp_path / "out.bw"
    with pytest.raises(SystemExit) as raised:
        bamCoverage.main(["-b", str(bam), "-o", str(output), "--strandedness", f"file={bed}"])
    assert raised.value.code != 0
    assert "probes.bed" in str(raised.value) + capsys.readouterr().err
    assert not output.exists()
