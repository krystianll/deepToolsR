"""Tests for bigWigOperationsR (info, transform and its wrappers)."""
from tests.helpers.bigwig import pyBigWig
import subprocess
import sys
import math

from deeptoolsr import bigWigOperations
from tests.helpers.matrix_cli import compute_matrix
import gzip

import numpy as np
import pytest

_bigwig = pytest.importorskip("deeptoolsr._bigwig")


def _make_bigwig(path):
    bw = pyBigWig.open(path, "w")
    bw.addHeader([("chr1", 1000)])
    bw.addEntries(["chr1", "chr1", "chr1"], [0, 100, 500], ends=[100, 200, 600],
                  values=[1.0, 2.0, 3.0])
    bw.close()


def _values(path, chrom, length):
    bw = pyBigWig.open(path)
    v = np.nan_to_num(np.array(bw.values(chrom, 0, length), dtype=np.float64))
    bw.close()
    return v


def test_scale_flips_and_scales(tmp_path):
    src = str(tmp_path / "in.bw")
    _make_bigwig(src)
    for factor in (-1.0, 2.5, 0.0):
        out = str(tmp_path / ("o%s.bw" % factor))
        bigWigOperations.main(["scale", "-b", src, "-o", out, "-s", str(factor)])
        assert np.allclose(_values(out, "chr1", 1000), _values(src, "chr1", 1000) * factor)


def test_cli_info_chromsizes(tmp_path, capsys):
    src = str(tmp_path / "in.bw")
    _make_bigwig(src)
    cs = str(tmp_path / "chrom.sizes")
    bigWigOperations.main(["info", src, "--chromSizes", cs])
    assert open(cs).read().strip() == "chr1\t1000"


def test_cli_rejects_output_aliasing_input(tmp_path, capsys):
    src = str(tmp_path / "in.bw")
    _make_bigwig(src)
    with pytest.raises(SystemExit):
        bigWigOperations.main(["merge", "-b", src, "-o", src])
    assert "aliases input" in capsys.readouterr().err


@pytest.mark.parametrize("command", [
    ["scale", "-b", "in.bw", "-o", "out.bw", "-s", "nan"],
    ["scale", "-b", "in.bw", "-o", "out.bw", "-s", "inf"],
    ["merge", "-b", "in.bw", "-o", "out.bw", "--binSize", "5.5"],
    ["merge", "-b", "in.bw", "-o", "out.bw", "--binSize", "0"],
    ["merge", "-b", "in.bw", "-o", "out.bw", "--scale", "1e9999"],
    ["merge", "-b", "in.bw", "-o", "out.bw", "-p", "0"],
    ["merge", "-b", "in.bw", "-o", "out.bw", "--compressionLevel", "0"],
    ["compare", "-b1", "in.bw", "-b2", "in.bw", "-o", "out.bw", "--pseudocount", "1", "2", "3"],
    ["compare", "-b1", "in.bw", "-b2", "in.bw", "-o", "out.bw", "--pseudocount", "nan"],
    ["compare", "-b1", "in.bw", "-b2", "in.bw", "-o", "out.bw", "--scaleFactors", "1", "inf"],
    *[["compare", "-b1", "in.bw", "-b2", "in.bw", "-o", "out.bw", "--scaleFactors", pair]
      for pair in ("0.7:", "1:2:3", "0.7:inf")],
])
def test_cli_rejects_invalid_numeric_values_before_opening_files(command, tmp_path, capsys):
    command = [str(tmp_path / part) if part in ("in.bw", "out.bw") else part
               for part in command]
    with pytest.raises(SystemExit):
        bigWigOperations.main(command)
    option = [part for part in command if part.startswith("-")][-1]
    assert option in capsys.readouterr().err
    assert not (tmp_path / "out.bw").exists()


def test_scale_omits_nonfinite_input_values_with_one_warning(tmp_path, capfd):
    src = str(tmp_path / "nonfinite.bw")
    _mk(src, {"chr1": (30, [(0, 10, 2.0), (10, 20, float("inf")),
                            (20, 30, float("nan"))])})
    out = str(tmp_path / "scaled.bw")

    bigWigOperations.main(["scale", "-b", src, "-o", out, "-s", "3"])

    assert pyBigWig.open(out).intervals("chr1") == ((0, 10, 6.0),)
    warning = capfd.readouterr().err
    assert warning.count("omitted non-finite values") == 1
    assert src in warning


def _mk(path, entries):
    """entries: {chrom: (length, [(start, end, value), ...])}."""
    bw = pyBigWig.open(path, "w")
    bw.addHeader([(c, l) for c, (l, _) in entries.items()])
    for c, (l, ivs) in entries.items():
        bw.addEntries([c] * len(ivs), [s for s, _, _ in ivs],
                      ends=[e for _, e, _ in ivs], values=[float(v) for _, _, v in ivs])
    bw.close()


def _merge(inputs, out, fmt="bigwig", operation="sum", bin_size=1, scale=1.0, threads=1,
           zooms=10):
    bigWigOperations.main(["merge", "-b", *inputs, "-o", out, "--operation", operation,
                           "-bs", str(bin_size), "--scale", str(scale), "-p", str(threads),
                           "--zoomLevels", str(zooms),
                           "-of", "bedgraph" if fmt.startswith("bedgraph") else "bigwig"])


def test_merge_sum_mean_scale(tmp_path):
    a = str(tmp_path / "a.bw")
    b = str(tmp_path / "b.bw")
    _mk(a, {"chr1": (1000, [(0, 100, 1.0), (100, 200, 2.0)])})
    _mk(b, {"chr1": (1000, [(0, 100, 3.0), (150, 250, 4.0)])})
    va, vb = _values(a, "chr1", 1000), _values(b, "chr1", 1000)
    o = str(tmp_path / "sum.bw")
    _merge([a, b], o, "bigwig", "sum", 1, 1.0, 1)
    assert np.allclose(_values(o, "chr1", 1000), va + vb)
    om = str(tmp_path / "mean.bw")
    _merge([a, b], om, "bigwig", "mean", 1, 1.0, 1)
    assert np.allclose(_values(om, "chr1", 1000), (va + vb) / 2)
    osc = str(tmp_path / "sc.bw")
    _merge([a, b], osc, "bigwig", "sum", 1, 3.0, 1)
    assert np.allclose(_values(osc, "chr1", 1000), 3 * (va + vb))


def test_merge_omits_nonfinite_input_values_and_names_each_file(tmp_path, capfd):
    a = str(tmp_path / "a.bw")
    b = str(tmp_path / "b.bw")
    _mk(a, {"chr1": (20, [(0, 10, 2.0), (10, 20, float("inf"))])})
    _mk(b, {"chr1": (20, [(0, 10, float("nan")), (10, 20, 4.0)])})
    out = str(tmp_path / "merged.bw")

    _merge([a, b], out, "bigwig", "sum", 10, 1.0, 2, 0)

    assert np.allclose(_values(out, "chr1", 20),
                       np.r_[np.full(10, 2.0), np.full(10, 4.0)])
    warning = capfd.readouterr().err
    assert warning.count("omitted non-finite values") == 2
    assert a in warning and b in warning


def test_native_matrix_compute_omits_nonfinite_values_with_warning(tmp_path, capfd):
    src = str(tmp_path / "matrix-input.bw")
    _mk(src, {"chr1": (20, [(0, 10, 2.0), (10, 20, float("inf"))])})

    bed = tmp_path / "regions.bed"
    bed.write_text("chr1\t0\t20\tr\t0\t+\n")

    _, _, matrix = compute_matrix(tmp_path / "matrix.gz", [src], [bed],
                                  "-b", "0", "-a", "20", "-bs", "10")

    assert matrix[0, 0] == 2.0
    assert np.isnan(matrix[0, 1])
    warning = capfd.readouterr().err
    assert warning.count("omitted non-finite values") == 1
    assert src in warning


def test_merge_union_and_missing_is_zero(tmp_path):
    a = str(tmp_path / "a.bw")
    b = str(tmp_path / "b.bw")
    _mk(a, {"chr1": (1000, [(0, 100, 1.0)]), "chr2": (500, [(0, 50, 5.0)])})
    _mk(b, {"chr1": (1000, [(0, 100, 3.0)])})  # no chr2
    o = str(tmp_path / "u.bw")
    _merge([a, b], o, "bigwig", "sum", 1, 1.0, 1)
    bw = pyBigWig.open(o)
    assert set(bw.chroms()) == {"chr1", "chr2"}
    bw.close()
    assert np.allclose(_values(o, "chr2", 500), _values(a, "chr2", 500))  # a only


@pytest.mark.parametrize("name_length", [203, 1000])
@pytest.mark.parametrize("fmt,suffix,opener", [
    ("bedgraph", ".bedgraph", open),
    ("bedgraph.gz", ".bedgraph.gz", gzip.open),
])
def test_merge_bedgraph_supports_long_chromosome_names(
        tmp_path, name_length, fmt, suffix, opener):
    chrom = "c" * name_length
    src = str(tmp_path / "long.bw")
    _mk(src, {chrom: (100, [(0, 100, 1.25)])})
    out = str(tmp_path / ("out" + suffix))

    _merge([src], out, fmt, "sum", 1, 1.0, 1, 0)

    with opener(out, "rt") as fh:
        assert fh.read() == f"{chrom}\t0\t100\t1.25\n"


def test_merge_length_mismatch_errors(tmp_path):
    a = str(tmp_path / "a.bw")
    c = str(tmp_path / "c.bw")
    _mk(a, {"chr1": (1000, [(0, 100, 1.0)])})
    _mk(c, {"chr1": (2000, [(0, 100, 1.0)])})
    with pytest.raises(SystemExit, match="different lengths"):
        _merge([a, c], str(tmp_path / "x.bw"))


def test_merge_preserves_chrom_order_chr10_accessible(tmp_path):
    # Input order chr1, chr10, chr2 (non-lexical) must survive so chr10 stays readable.
    ents = {"chr1": (100, [(0, 50, 1.0)]), "chr10": (100, [(0, 50, 2.0)]),
            "chr2": (100, [(0, 50, 3.0)])}
    a = str(tmp_path / "a.bw")
    b = str(tmp_path / "b.bw")
    _mk(a, ents)
    _mk(b, ents)
    o = str(tmp_path / "o.bw")
    _merge([a, b], o, "bigwig", "sum", 1, 1.0, 1)
    bw = pyBigWig.open(o)
    for chrom in ("chr1", "chr10", "chr2"):
        assert bw.stats(chrom, 0, 100, type="sum")[0] is not None  # accessible
    bw.close()


def test_merge_binsize_and_parallel(tmp_path):
    a = str(tmp_path / "a.bw")
    b = str(tmp_path / "b.bw")
    _mk(a, {"chr1": (10000, [(0, 5000, 2.0)])})
    _mk(b, {"chr1": (10000, [(0, 5000, 4.0)])})
    s = str(tmp_path / "s.bw")
    m = str(tmp_path / "m.bw")
    _merge([a, b], s, "bigwig", "sum", 50, 1.0, 1)
    _merge([a, b], m, "bigwig", "sum", 50, 1.0, 4)
    assert np.array_equal(_values(s, "chr1", 10000), _values(m, "chr1", 10000))


def _base(path, chrom, length):
    """Per-base values of a track; NaN where it has no data."""
    with pyBigWig.open(path) as bw:
        if chrom not in bw.chroms():
            return np.full(length, np.nan)
        return np.array(bw.values(chrom, 0, length), dtype=np.float64)


def _bins(base, bin_size, stat="mean", as_zero=False, masked=None):
    """Reference bins: `stat` over each bin's unmasked bases with data (with
    `as_zero`, unmasked bases without data are 0); NaN for a bin without such
    bases and for a fully masked bin."""
    masked = np.zeros(len(base), bool) if masked is None else masked
    out = []
    for start in range(0, len(base), bin_size):
        values = base[start:start + bin_size][~masked[start:start + bin_size]]
        values = np.nan_to_num(values) if as_zero else values[~np.isnan(values)]
        out.append(getattr(np, stat)(values) if len(values) else np.nan)
    return np.array(out)


def _read_output(path, length, bin_size, chrom="chr1"):
    """Per-bin output values; NaN where nothing was written."""
    out = np.full(length, np.nan)
    if path.endswith(".bw"):
        for s, e, v in pyBigWig.open(path).intervals(chrom) or ():
            out[s:e] = v
    else:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt") as handle:
            for line in handle:
                name, s, e, v = line.split()
                if name == chrom:
                    out[int(s):int(e)] = float(v)
    return out[::bin_size]


def _bed(path, entries):
    with open(path, "wb") as handle:
        handle.write(b"".join(b"chr1\t%d\t%d\n" % entry for entry in entries))
    return path


def _nonzero(x, extreme):
    return extreme(x[np.isfinite(x) & (x != 0)])


def _log2fc(a, b, pc):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log2((a + pc) / (b + pc))


# Two tracks with gaps (missing data) and zeros; bases [6, 10) are blacklisted
# (a fully and a partly masked bin at -bs 3), and hold a's smallest value, so a
# data-term pseudocount must skip them.
_A = [(0, 6, 2.0), (6, 9, 0.25), (9, 20, 4.0), (20, 26, 0.0), (30, 48, 1.5), (52, 60, -3.0)]
_B = [(0, 4, 1.0), (4, 15, 0.0), (15, 33, 3.0), (40, 60, 0.5)]
_C = [(0, 60, 1.0)]


@pytest.mark.parametrize("steps,reference", [
    pytest.param(["--add", "1", "2", "--subtract", "0.5", "--scale", "2", "3", "--sum"],
                 lambda a, b: np.nansum([(a + .5) * 2, (b + 1.5) * 3], axis=0)
                 * np.where(np.isnan(a) & np.isnan(b), np.nan, 1),
                 id="per-track values then sum over tracks with a value"),
    pytest.param(["--log2", "--mean"],
                 lambda a, b: np.nanmean([np.log2(np.where(a > 0, a, np.nan)),
                                          np.log2(np.where(b > 0, b, np.nan))], axis=0),
                 id="log2 of <=0 is missing and mean skips it"),
    pytest.param(["--log2", "--difference"],
                 lambda a, b: np.log2(np.where(a > 0, a, np.nan))
                 - np.log2(np.where(b > 0, b, np.nan)),
                 id="log2 keeps both tracks for a two-track step"),
    pytest.param(["--difference", "--zeroAsMissingData"],
                 lambda a, b: np.where(a - b == 0, np.nan, a - b),
                 id="difference missing if either is; zero results missing"),
    pytest.param(["--missingDataAsZero", "--ratio", "--pseudocount", "1"],
                 lambda a, b: (np.nan_to_num(a) + 1) / (np.nan_to_num(b) + 1),
                 id="missingDataAsZero then ratio with a number"),
    pytest.param(["--missingDataAsZero", "--ratio", "--pseudocount", "1", "--zeroHandling",
                  "any"],
                 lambda a, b: np.where((np.nan_to_num(a) == 0) | (np.nan_to_num(b) == 0),
                                       np.nan, (np.nan_to_num(a) + 1) / (np.nan_to_num(b) + 1)),
                 id="zeroHandling any judged before the pseudocount"),
    pytest.param(["--missingDataAsZero", "--difference", "--zeroHandling", "both"],
                 lambda a, b: np.where((np.nan_to_num(a) == 0) & (np.nan_to_num(b) == 0),
                                       np.nan, np.nan_to_num(a) - np.nan_to_num(b)),
                 id="zeroHandling both"),
    pytest.param(["--scale", "2", "1", "--log2FC", "--pseudocount",
                  "(min-numerator + max-denominator) / 2"],
                 lambda a, b: _log2fc(2 * a, b, (_nonzero(2 * a, np.min)
                                                 + _nonzero(b, np.max)) / 2),
                 id="log2FC with a data-term expression taken at that step"),
    pytest.param(["--reciprocalRatio", "--pseudocount", "max-numerator/8"],
                 lambda a, b: (lambda r: np.where(r >= 1, r, -1 / r))(
                     (a + _nonzero(a, np.max) / 8) / (b + _nonzero(a, np.max) / 8)),
                 id="reciprocalRatio"),
    pytest.param(["--log2FC", "--pseudocount", "min-denominator/1_0"],
                 lambda a, b: _log2fc(a, b, _nonzero(b, np.min) / 10),
                 id="digit separators in the pseudocount expression"),
    pytest.param(["--ratio", "--pseudocount", "1 + max-numerator*0"],
                 lambda a, b: (a + 1) / (b + 1),
                 id="multiplying by zero in the pseudocount is not a division by zero"),
])
@pytest.mark.parametrize("bin_size", [1, 3])
def test_transform_steps_match_reference(tmp_path, steps, reference, bin_size):
    a, b = str(tmp_path / "a.bw"), str(tmp_path / "b.bw")
    _mk(a, {"chr1": (60, _A)})
    _mk(b, {"chr1": (60, _B)})
    masked = np.zeros(60, bool)
    masked[6:10] = True
    bed = _bed(str(tmp_path / "bl.bed"), [(6, 10)])
    as_zero = "--missingDataAsZero" in steps
    ta, tb = (_bins(_base(path, "chr1", 60), bin_size, as_zero=as_zero, masked=masked)
              for path in (a, b))
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = reference(ta, tb)
    expected[~np.isfinite(expected)] = np.nan
    expected[[masked[s:s + bin_size].all() for s in range(0, 60, bin_size)]] = np.nan
    outputs = []
    for threads in ("1", "max"):
        out = str(tmp_path / ("o%s.bw" % threads))
        bigWigOperations.main(["transform", "-b", a, b, "-o", out, "-bl", bed,
                               "-bs", str(bin_size), "-p", threads] + steps)
        outputs.append(_read_output(out, 60, bin_size))
    np.testing.assert_allclose(outputs[0], expected.astype(np.float32), rtol=1e-6)
    np.testing.assert_array_equal(outputs[0], outputs[1])


@pytest.mark.parametrize("stat", ["mean", "median", "min", "max", "sum"])
@pytest.mark.parametrize("as_zero", [False, True])
@pytest.mark.parametrize("smooth", [False, True])
def test_transform_bin_statistic_and_masks_survive_zero_fill_and_smoothing(
        tmp_path, stat, as_zero, smooth):
    # -bs 4 over 48 bases: bin 1 is fully blacklisted, bin 5 lies outside the
    # whitelist, bin 3 is half masked; bin 9 has no data.
    src = str(tmp_path / "in.bw")
    _mk(src, {"chr1": (48, [(0, 3, 1.0), (3, 5, 5.0), (5, 13, 2.0), (14, 15, 7.0),
                            (17, 24, 0.0), (24, 30, 3.0), (30, 36, -1.0), (40, 44, 6.0)])})
    masked = np.ones(48, bool)
    masked[:20] = masked[24:] = False
    masked[4:8] = masked[14:16] = True
    bl = _bed(str(tmp_path / "bl.bed"), [(4, 8), (14, 16)])
    wl = _bed(str(tmp_path / "wl.bed"), [(0, 20), (24, 48)])
    expected = _bins(_base(src, "chr1", 48), 4, stat, as_zero, masked)
    bin_masked = masked.reshape(-1, 4).all(axis=1)
    if smooth:  # --smooth 12 = 3 bins centred; masked bins stay out
        expected = np.array([np.nanmean(expected[max(i - 1, 0):i + 2])
                             if not bin_masked[i] and np.isfinite(expected[max(i - 1, 0):i + 2]).any()
                             else np.nan for i in range(12)])
    out = str(tmp_path / "o.bg")
    bigWigOperations.main(["transform", "-b", src, "-o", out, "-bs", "4", "-of", "bedgraph",
                           "-bl", bl, "-wl", wl, "--averageTypeBins", stat]
                          + ["--missingDataAsZero"] * as_zero + ["--smooth", "12"] * smooth)
    np.testing.assert_allclose(_read_output(out, 48, 4), expected, rtol=1e-5)


@pytest.mark.parametrize("smooth_length,bin_size", [(3, 1), (4, 1), (45, 10)])
@pytest.mark.parametrize("as_zero", [False, True])
def test_smooth_window_rule_across_internal_windows_and_chromosome_ends(
        tmp_path, smooth_length, bin_size, as_zero):
    # 300 kb at bin size 1 spans two native windows (2**18 bins each); data at
    # both chrom ends and around the internal window edge, with gaps that
    # --smooth fills from neighbours unless they count as 0.
    length, edge = 300_000, 1 << 18
    src = str(tmp_path / "in.bw")
    _mk(src, {"chr1": (length, [(0, 3, 4.0), (3, 25, 1.0), (edge - 30, edge - 1, 2.0),
                                (edge, edge + 2, 8.0), (length - 33, length, 3.0)])})
    n = smooth_length // bin_size
    m = _bins(_base(src, "chr1", length), bin_size, as_zero=as_zero)
    left, right = n // 2, (n - 1) // 2 + 1
    has = np.isfinite(m)
    csum, ccount = np.r_[0.0, np.cumsum(np.nan_to_num(m))], np.r_[0, np.cumsum(has)]
    i = np.arange(len(m))
    lo, hi = np.maximum(i - left, 0), np.minimum(i + right, len(m))
    with np.errstate(invalid="ignore"):
        expected = (csum[hi] - csum[lo]) / (ccount[hi] - ccount[lo])
    outputs = []
    for threads in ("1", "max"):
        out = str(tmp_path / ("o%s.bw" % threads))
        bigWigOperations.main(["transform", "-b", src, "-o", out, "--smooth",
                               str(smooth_length), "-bs", str(bin_size), "-p", threads]
                              + ["--missingDataAsZero"] * as_zero)
        outputs.append(_read_output(out, length, bin_size))
    np.testing.assert_allclose(outputs[0], expected, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(outputs[0], outputs[1])


def test_bin_size_1_intervals_across_the_internal_window_edge_and_mask_edges(tmp_path):
    # No existing -bs 1 test without --smooth puts data across the internal
    # window edge (2**18 bases): equal values join across it, a value change
    # at it starts a new interval, and blacklist edges inside an interval cut it.
    edge = 1 << 18
    a, b = str(tmp_path / "a.bw"), str(tmp_path / "b.bw")
    _mk(a, {"chr1": (edge + 100, [(edge - 50, edge + 50, 2.0), (edge + 50, edge + 100, 1.0)])})
    _mk(b, {"chr1": (edge + 100, [(edge - 20, edge, 1.0), (edge, edge + 70, 3.0)])})
    bed = _bed(str(tmp_path / "bl.bed"), [(edge - 40, edge - 30), (edge + 10, edge + 20)])
    expected = ((edge - 50, edge - 40, 2.0), (edge - 30, edge - 20, 2.0),
                (edge - 20, edge, 3.0), (edge, edge + 10, 5.0), (edge + 20, edge + 50, 5.0),
                (edge + 50, edge + 70, 4.0), (edge + 70, edge + 100, 1.0))
    for threads in ("1", "max"):
        out = str(tmp_path / ("o%s.bw" % threads))
        bigWigOperations.main(["merge", "-b", a, b, "-o", out, "-p", threads])
        masked = str(tmp_path / ("m%s.bw" % threads))
        bigWigOperations.main(["transform", "-b", a, b, "-o", masked, "--sum", "-bl", bed,
                               "-p", threads])
        with pyBigWig.open(out) as bw:
            assert bw.intervals("chr1") == (  # merge counts missing data as 0
                (0, edge - 50, 0.0), (edge - 50, edge - 20, 2.0), (edge - 20, edge, 3.0),
                (edge, edge + 50, 5.0), (edge + 50, edge + 70, 4.0),
                (edge + 70, edge + 100, 1.0))
        with pyBigWig.open(masked) as bw:
            assert bw.intervals("chr1") == expected


def test_transform_whitelist_without_a_matching_chromosome_is_an_error(tmp_path):
    """A whitelist with no interval on the track's chromosomes stops the run and writes nothing."""
    src, out, bed = str(tmp_path / "in.bw"), tmp_path / "o.bw", tmp_path / "keep.bed"
    _make_bigwig(src)
    bed.write_bytes(b"other\t0\t100\n")
    with pytest.raises(SystemExit, match="keep.bed.*no intervals"):
        bigWigOperations.main(["transform", "-b", src, src, "-o", str(out), "--sum", "-wl", str(bed)])
    assert not out.exists()


@pytest.mark.parametrize("operation,reference", [
    ("log2", lambda a, b: np.log2((a + 1) / (b + 3))),
    ("ratio", lambda a, b: (a + 1) / (b + 3)),
    ("reciprocal_ratio",
     lambda a, b: np.where((a + 1) / (b + 3) >= 1, (a + 1) / (b + 3), -(b + 3) / (a + 1))),
    ("subtract", lambda a, b: a - b),
    ("add", lambda a, b: a + b),
    ("mean", lambda a, b: (a + b) / 2),
    ("first", lambda a, b: a),
    ("second", lambda a, b: b),
])
@pytest.mark.parametrize("bin_size,suffix", [(1, ".bw"), (7, ".bg")])
def test_compare_operations_match_reference_at_any_thread_count(
        tmp_path, operation, reference, bin_size, suffix):
    a, b = str(tmp_path / "a.bw"), str(tmp_path / "b.bw")
    # Gaps without data count as 0; one chrom missing from b reads as 0.
    _mk(a, {"chr1": (50, [(0, 12, 2.0), (12, 30, 5.0), (40, 50, 0.5)]),
            "chr2": (10, [(0, 10, 1.0)])})
    _mk(b, {"chr1": (50, [(5, 20, 4.0), (25, 45, 1.5)])})
    outputs = []
    for threads in ("1", "max"):
        out = str(tmp_path / (threads + suffix))
        bigWigOperations.main([
            "compare", "-b1", a, "-b2", b, "-o", out, "--operation", operation,
            "--scaleFactors", "2", "0.5", "--pseudocount", "1", "3",
            "-bs", str(bin_size), "-p", threads, "-of", suffix == ".bw" and "bigwig"
            or "bedgraph"])
        outputs.append(_read_output(out, 50, bin_size))
    expected = reference(2 * _bins(_base(a, "chr1", 50), bin_size, as_zero=True),
                         0.5 * _bins(_base(b, "chr1", 50), bin_size, as_zero=True))
    np.testing.assert_allclose(outputs[0], expected, rtol=1e-5)  # bedGraph: 6 digits
    np.testing.assert_array_equal(outputs[0], outputs[1])
    if suffix == ".bw":
        chr2 = pyBigWig.open(str(tmp_path / "1.bw")).values("chr2", 0, 10)
        np.testing.assert_allclose(chr2, reference(np.full(10, 2.0), np.zeros(10)),
                                   rtol=1e-6)


@pytest.mark.parametrize("wrapper,chain", [
    (["merge", "--operation", "mean", "--scale", "-2", "-bs", "3"],
     ["--missingDataAsZero", "--mean", "--scale", "-2", "-bs", "3"]),
    (["merge", "--operation", "sum"], ["--missingDataAsZero", "--sum"]),
    (["compare", "--operation", "log2", "--pseudocount", "0.5", "--scaleFactors", "2", "1",
      "--skipZeroOverZero", "-bs", "2"],
     ["--missingDataAsZero", "--scale", "2", "1", "--log2FC", "--pseudocount", "0.5",
      "--zeroHandling", "both", "-bs", "2"]),
    (["compare", "--operation", "subtract"], ["--missingDataAsZero", "--difference"]),
    pytest.param(["compare", "--operation", "subtract", "--scaleFactors", "0.7:1"],
                 ["--missingDataAsZero", "--scale", "0.7", "1", "--difference"],
                 id="deepTools' S1:S2 form"),
    (["scale", "-s", "-1.5"], ["--scale", "-1.5"]),
])
def test_each_wrapper_equals_its_transform_chain(tmp_path, wrapper, chain):
    a, b = str(tmp_path / "a.bw"), str(tmp_path / "b.bw")
    _mk(a, {"chr1": (60, _A), "chr2": (9, [(0, 4, 1.0)])})
    _mk(b, {"chr1": (60, _B)})
    inputs = {"merge": ["-b", a, b], "compare": ["-b1", a, "-b2", b], "scale": ["-b", a]}
    wrapped, direct = str(tmp_path / "wrapped.bw"), str(tmp_path / "direct.bw")
    bigWigOperations.main([wrapper[0]] + inputs[wrapper[0]] + ["-o", wrapped] + wrapper[1:])
    bigWigOperations.main(["transform", "-b"] + ([a] if wrapper[0] == "scale" else [a, b])
                          + ["-o", direct] + chain)
    with pyBigWig.open(wrapped) as left, pyBigWig.open(direct) as right:
        assert left.chroms() == right.chroms()
        for chrom in left.chroms():
            assert left.intervals(chrom) == right.intervals(chrom)


@pytest.mark.parametrize("command,written,left_out", [
    (["compare", "--operation", "ratio", "--pseudocount", "0"], 10, 10),
    (["compare", "--operation", "ratio", "--pseudocount", "0", "--skipZeroOverZero"], 10, 5),
    (["transform", "--scale", "1e38", "--scale", "1e38", "--difference"], 0, 5),
])
def test_nonfinite_results_are_left_out_with_one_counting_warning(
        tmp_path, capfd, command, written, left_out):
    a, b, out = str(tmp_path / "a.bw"), str(tmp_path / "b.bw"), str(tmp_path / "o.bw")
    _mk(a, {"chr1": (20, [(0, 10, 2.0)])})
    _mk(b, {"chr1": (20, [(5, 15, 4.0)])})
    # compare: x/0 on [0, 5), 0/0 on [15, 20); transform: -2e76 on [5, 10)
    # leaves float32 (the other bins miss an input and are not counted).
    inputs = ["-b1", a, "-b2", b] if command[0] == "compare" else ["-b", a, b]
    bigWigOperations.main(command[:1] + inputs + ["-o", out] + command[1:])
    assert sum(e - s for s, e, _ in pyBigWig.open(out).intervals("chr1") or ()) == written
    warnings = [line for line in capfd.readouterr().err.splitlines() if "Warning" in line]
    assert len(warnings) == 1 and str(left_out) in warnings[0]


@pytest.mark.parametrize("arguments,option", [
    (["--difference"], "--difference"),
    (["--sum", "--ratio"], "--ratio"),
    (["--add", "1", "2"], "--add"),
    (["--scale", "row-sum", "--sum"], "--scale"),
    (["--smooth", "10", "-bs", "10", "--sum"], "--smooth"),
    (["--add", "1"], "tracks"),
])
def test_transform_rejects_bad_chains_before_opening_files(tmp_path, capsys, arguments,
                                                           option):
    out = tmp_path / "o.bw"
    with pytest.raises(SystemExit):
        bigWigOperations.main(["transform", "-b"] + [str(tmp_path / n) for n in
                                                     ("a.bw", "b.bw", "c.bw")]
                              + ["-o", str(out)] + arguments)
    assert option in capsys.readouterr().err
    assert not out.exists()


@pytest.mark.parametrize("step,value,option", [
    ("--sum", 6.0, ["--pseudocount", "1"]),
    ("--difference", -2.0, ["--pseudocount", "1"]),  # --difference takes no pseudocount
    ("--sum", 6.0, ["--zeroHandling", "any"]),
    ("--sum", 6.0, ["--pseudocount", "min-numerator"]),
])
def test_transform_warns_about_pair_options_no_step_uses(tmp_path, capsys, step, value, option):
    a, b, out = str(tmp_path / "a.bw"), str(tmp_path / "b.bw"), str(tmp_path / "o.bw")
    _mk(a, {"chr1": (20, [(0, 10, 2.0)])})
    _mk(b, {"chr1": (20, [(0, 10, 4.0)])})
    bigWigOperations.main(["transform", "-b", a, b, "-o", out, step] + option)
    assert pyBigWig.open(out).values("chr1", 0, 1) == [value]
    warnings = [line for line in capsys.readouterr().err.splitlines() if "Warning" in line]
    assert len(warnings) == 1 and option[0] in warnings[0]


# From audit regressions.

@pytest.fixture()
def io_native_backends(monkeypatch):
    monkeypatch.delenv('DTP_BAM_BACKEND', raising=False)


@pytest.mark.usefixtures('io_native_backends')
@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX write-failure injection')
@pytest.mark.parametrize('kind', ['bedgraph', 'bigwig'])
def test_close_failure_preserves_existing_output(tmp_path, kind):
    source = tmp_path / 'input.bw'
    with pyBigWig.open(str(source), 'w') as bw:
        bw.addHeader([('chr1', 1000)])
        bw.addEntries(['chr1'] * 20, list(range(0, 1000, 50)), ends=list(range(50, 1001, 50)), values=[float(i % 2 + 1) for i in range(20)])
    output = tmp_path / ('output.bedgraph' if kind == 'bedgraph' else 'output.bw')
    previous = b'PREVIOUS VALID RESULT'
    output.write_bytes(previous)
    child = subprocess.run([sys.executable, '-c', "\nimport resource, signal, sys\nfrom deeptoolsr import bigWigOperations\nsignal.signal(signal.SIGXFSZ, signal.SIG_IGN)\nlimit = 64 if sys.argv[3] == 'bedgraph' else 200\nresource.setrlimit(resource.RLIMIT_FSIZE, (limit, resource.getrlimit(resource.RLIMIT_FSIZE)[1]))\nif sys.argv[3] == 'bedgraph':\n    bigWigOperations.main(['merge', '-b', sys.argv[1], '-o', sys.argv[2],\n                          '-of', 'bedgraph', '-bs', '50'])\nelse:\n    bigWigOperations.main(['scale', '-b', sys.argv[1], '-o', sys.argv[2],\n                          '-s', '2', '--zoomLevels', '0'])\n", str(source), str(output), kind], capture_output=True, text=True, timeout=30)
    assert child.returncode != 0 and output.read_bytes() == previous, (child.returncode, child.stderr, output.read_bytes())


# From numerical audit regressions.

@pytest.mark.parametrize('numerator,denominator,pc', [(2e-20, 1e-20, 1.0), (2.0, 1.0, 1e+30)])
def test_n06_log2fc_preserves_small_representable_effect(tmp_path, numerator, denominator, pc):
    a, b, out = (str(tmp_path / name) for name in ("a.bw", "b.bw", "log2.bw"))
    _mk(a, {"chr1": (10, [(0, 10, numerator)])})
    _mk(b, {"chr1": (10, [(0, 10, denominator)])})
    stored_a, stored_b = (float(np.float32(value)) for value in (numerator, denominator))
    expected = math.log1p((stored_a - stored_b) / (stored_b + pc)) / math.log(2)
    bigWigOperations.main(["compare", "-b1", a, "-b2", b, "-o", out, "--operation", "log2",
                           "--pseudocount", repr(pc), "-bs", "10", "--zoomLevels", "0"])
    with pyBigWig.open(out) as reader:
        actual = reader.values("chr1", 0, 10)
    for value in actual:
        assert math.isclose(value, expected, rel_tol=2 * np.finfo(np.float32).eps, abs_tol=0)


@pytest.mark.parametrize('zooms', [[], ['--zoomLevels', '0']])
def test_scale_clips_an_interval_past_the_chromosome_end(tmp_path, zooms):
    # Owner ruling 2026-11-17: such intervals are cut at the chromosome end, as
    # merge always did, and the rest of the file is written.
    src, out = str(tmp_path / "bad.bw"), str(tmp_path / "o.bw")
    bw = pyBigWig.open(src, "w")
    bw.addHeader([("chr1", 100), ("chr2", 1000)], maxZooms=0)
    bw.addEntries(["chr1"], [90], ends=[110], values=[1.0])
    bw.addEntries(["chr2"], [0], ends=[10], values=[2.0])
    bw.close()
    bigWigOperations.main(["scale", "-b", src, "-o", out, "-s", "2", *zooms])
    with pyBigWig.open(out) as bw:
        assert bw.intervals("chr1") == ((90, 100, 2.0),)
        assert bw.intervals("chr2") == ((0, 10, 4.0),)


@pytest.mark.parametrize("step,option,expected", [
    ("--sum", "--pseudocount min-numerator", ((0, 30, 2.0),)),
    ("--difference", "--pseudocount min-denominator", ((0, 30, 2.0),)),
])
def test_unused_data_pseudocount_does_not_fail_when_a_track_is_all_zero(
        tmp_path, capsys, step, option, expected):
    # A data-term pseudocount without a ratio step only warns; the extremes
    # it would need (here absent: B is all 0) must not make the run fail.
    # (The existing warning test has no zero-only track.)
    a, b, out = str(tmp_path / "a.bw"), str(tmp_path / "b.bw"), str(tmp_path / "o.bw")
    _mk(a, {"chr1": (30, [(0, 30, 2.0)])})
    _mk(b, {"chr1": (30, [(0, 30, 0.0)])})
    bigWigOperations.main(["transform", "-b", a, b, "-o", out, step] + option.split())
    assert pyBigWig.open(out).intervals("chr1") == expected
    assert "--pseudocount" in capsys.readouterr().err


@pytest.mark.parametrize("step,zero_handling", [
    ("--sum", "both"), ("--mean", "any"), ("--sum", "any"), ("--mean", "both")])
def test_zero_handling_is_not_applied_to_sum_and_mean_in_transform(
        tmp_path, step, zero_handling):
    # Only a two-track step (difference/ratios) uses --zeroHandling; the
    # existing warning test does not check the output of a track holding 0.
    a, b, out = str(tmp_path / "a.bw"), str(tmp_path / "b.bw"), str(tmp_path / "o.bg")
    _mk(a, {"chr1": (20, [(0, 10, 0.0), (10, 20, 1.0)])})
    _mk(b, {"chr1": (20, [(0, 20, 0.0)])})
    bigWigOperations.main(["transform", "-b", a, b, "-o", out, step, "--zeroHandling",
                           zero_handling, "-of", "bedgraph"])
    expected = [0.0] * 10 + [1.0 if step == "--sum" else 0.5] * 10
    np.testing.assert_array_equal(_read_output(out, 20, 1), expected)


@pytest.mark.parametrize("operation,expected", [
    ("add", [np.nan] * 10 + [1.0] * 10), ("mean", [np.nan] * 10 + [0.5] * 10),
    ("first", [np.nan] * 10 + [1.0] * 10), ("second", [np.nan] * 10 + [0.0] * 10)])
def test_compare_skip_zero_over_zero_leaves_out_bins_for_every_operation(
        tmp_path, operation, expected):
    # Pins the wrapper's behaviour (as upstream bigwigCompare) independently of
    # transform, where --zeroHandling does not touch sum/mean.
    a, b, out = str(tmp_path / "a.bw"), str(tmp_path / "b.bw"), str(tmp_path / "o.bg")
    _mk(a, {"chr1": (20, [(0, 10, 0.0), (10, 20, 1.0)])})
    _mk(b, {"chr1": (20, [(0, 20, 0.0)])})
    bigWigOperations.main(["compare", "-b1", a, "-b2", b, "-o", out, "--operation", operation,
                           "--skipZeroOverZero", "-of", "bedgraph"])
    np.testing.assert_array_equal(_read_output(out, 20, 1), expected)


def test_zero_as_missing_data_catches_results_that_become_zero_in_float32(tmp_path):
    a, out = str(tmp_path / "a.bw"), str(tmp_path / "o.bw")
    _mk(a, {"chr1": (20, [(0, 10, 1e-30), (10, 20, -1e-30)])})
    bigWigOperations.main(["transform", "-b", a, "-o", out, "--scale", "1e-30",
                           "--zeroAsMissingData"])
    assert not pyBigWig.open(out).intervals("chr1")


def test_nonfinite_count_covers_only_bins_left_out_after_smoothing(tmp_path, capfd):
    # --log2 of the 0 value makes base 10 missing; --smooth 3 fills it (1.5).
    a, out = str(tmp_path / "a.bw"), str(tmp_path / "o.bg")
    _mk(a, {"chr1": (30, [(0, 10, 2.0), (10, 11, 0.0), (11, 30, 4.0)])})
    bigWigOperations.main(["transform", "-b", a, "-o", out, "--log2", "--smooth", "3",
                           "-of", "bedgraph"])
    assert not np.isnan(_read_output(out, 30, 1)[10])
    assert "not finite" not in capfd.readouterr().err


def test_input_nonfinite_warning_is_printed_once_with_a_data_pseudocount(tmp_path, capfd):
    a, b, out = str(tmp_path / "a.bw"), str(tmp_path / "b.bw"), str(tmp_path / "o.bw")
    _mk(a, {"chr1": (30, [(0, 10, 2.0), (10, 20, float("nan")), (20, 30, 3.0)])})
    _mk(b, {"chr1": (30, [(0, 30, 1.0)])})
    bigWigOperations.main(["transform", "-b", a, b, "-o", out, "--ratio", "--pseudocount",
                           "min-denominator"])
    warning = capfd.readouterr().err
    assert warning.count("omitted non-finite values") == 1
