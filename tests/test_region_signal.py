"""deeptoolsr.region_signal: signal sums, maxima and covered bases over regions.

Expected values come from a per-base array built in the test, independently of
the bigWig/bedGraph readers.
"""

import gzip
import math

import numpy as np
import pytest

import deeptoolsr
from tests.helpers.bigwig import pyBigWig

# chr2 is long enough that bigWig regions there fall into several 2 Mb read spans.
SIZES = {"chr1": 1000, "MT": 300, "chr2": 5_000_000}
# (chrom, start, end, value); written unsorted to the bedGraph.
INTERVALS = [
    ("chr1", 500, 600, -1.25),
    ("chr1", 10, 50, 2.5),
    ("chr1", 50, 60, 4.0),
    ("chr1", 100, 200, -3.0),
    ("chr1", 200, 210, math.nan),
    ("chr1", 900, 1000, 0.75),
    ("MT", 0, 300, 1.5),
]
# A dense run of 2-base intervals, so maxima span many intervals.
INTERVALS += [("chr1", s, s + 2, ((s * 37) % 23 - 11) / 4) for s in range(600, 900, 2)]
INTERVALS += [("chr2", s, s + 500, (s // 500) % 7 - 2.5) for s in range(0, 5_000_000, 250_000)]


def write_bedgraph(path, compress=False):
    lines = ["track type=bedGraph", "browser position chr1:1-100", "# comment"]
    lines += [f"{c}\t{s}\t{e}\t{v}" for c, s, e, v in INTERVALS]
    data = ("\n".join(lines) + "\n").encode()
    path.write_bytes(gzip.compress(data) if compress else data)
    return path


def write_bigwig(path):
    bw = pyBigWig.open(str(path), "w")
    bw.addHeader(list(SIZES.items()))
    for chrom in SIZES:
        rows = sorted((s, e, v) for c, s, e, v in INTERVALS if c == chrom)
        bw.addEntries([chrom] * len(rows), [r[0] for r in rows],
                      ends=[r[1] for r in rows], values=[r[2] for r in rows])
    bw.close()
    return path


def per_base(absolute):
    bases = {c: np.full(n, np.nan) for c, n in SIZES.items()}
    for c, s, e, v in INTERVALS:
        bases[c][s:e] = abs(v) if absolute else v
    return bases


def expected(chroms, starts, ends, absolute):
    """(sum, max, covered) of every region from the per-base truth."""
    alias = {"1": "chr1", "chr1": "chr1", "chrM": "MT", "MT": "MT", "chr2": "chr2"}
    bases = per_base(absolute)
    result = []
    for chrom, start, end in zip(chroms, starts, ends):
        if chrom not in alias:
            result.append((0.0, math.nan, 0))
            continue
        values = bases[alias[chrom]][start:end]
        finite = values[np.isfinite(values)]
        result.append((finite.sum(), finite.max() if finite.size else math.nan,
                       finite.size))
    return result


def regions():
    rng = np.random.default_rng(7)
    starts = rng.integers(0, 990, 300)
    ends = starts + rng.integers(1, 200, 300)
    chroms = ["chr1"] * 300
    special = [
        ("chr1", 30, 520),    # intervals cut on both ends, NaN interval inside
        ("chr1", 300, 400),   # entirely in a gap
        ("chr1", 950, 1500),  # past the chromosome end
        ("1", 0, 1000),       # chr1 <-> 1 alias
        ("chrM", 100, 250),   # chrM <-> MT alias
        ("chrX", 0, 100),     # missing from every file
        ("chr2", 0, 5_000_000),          # longer than one read span
        ("chr2", 1_999_800, 2_000_400),  # across a span edge
        ("chr2", 4_999_900, 5_000_100),  # past the end of a long chromosome
    ]
    long_starts = rng.integers(0, 4_990_000, 60)  # spread over several spans
    special += [("chr2", int(s), int(s) + int(n)) for s, n in zip(long_starts, rng.integers(1, 600_000, 60))]
    chroms += [c for c, _, _ in special]
    starts = list(starts) + [s for _, s, _ in special]
    ends = list(ends) + [e for _, _, e in special]
    return chroms, starts, ends


@pytest.mark.parametrize("kinds, coords, threads, absolute", [
    pytest.param(("bigwig", "bedgraph", "gzip"), "list", 1, False, id="all-kinds-list-serial"),
    pytest.param(("bigwig", "bedgraph", "gzip"), "int64", 4, True, id="all-kinds-int64-threads-absolute"),
    pytest.param(("bigwig", "bedgraph", "gzip"), "int32", 4, [True, False, True],
                 id="all-kinds-int32-per-file-absolute"),
    pytest.param(("bedgraph", "gzip"), "int64", 1, [False, True], id="bedgraph-only"),
    pytest.param(("bedgraph", "gzip"), "int32", 4, True, id="bedgraph-only-threads"),
])
def test_region_signal_matches_per_base_truth(tmp_path, capfd, kinds, coords, threads, absolute):
    writers = {"bigwig": lambda: write_bigwig(tmp_path / "sample.bw"),
               "bedgraph": lambda: write_bedgraph(tmp_path / "sample.bedgraph"),
               "gzip": lambda: write_bedgraph(tmp_path / "sample.bedgraph.gz", compress=True)}
    files = [writers[kind]() for kind in kinds]
    chroms, starts, ends = regions()
    convert = {"list": lambda v: [int(x) for x in v],
               "int32": lambda v: np.asarray(v, dtype=np.int32),
               "int64": lambda v: np.asarray(v, dtype=np.int64)}[coords]
    original = (list(chroms), convert(starts), convert(ends))

    result = deeptoolsr.region_signal(files, chroms, convert(starts), convert(ends),
                                      absolute=absolute, threads=threads)
    # The NaN interval at chr1:200-210 is skipped with one warning per file.
    warnings = [line for line in capfd.readouterr().err.splitlines() if "non-finite" in line]
    assert len(warnings) == len(files)
    assert all(any(f.name + "'" in line for line in warnings) for f in files)

    assert result.sum.shape == result.max.shape == result.covered.shape == (len(chroms), len(files))
    assert result.sum.dtype == np.float64 and result.max.dtype == np.float64
    assert result.covered.dtype == np.int64
    per_file = absolute if isinstance(absolute, list) else [absolute] * len(files)
    for f, file_absolute in enumerate(per_file):
        truth = np.array(expected(chroms, starts, ends, file_absolute), dtype=float)
        np.testing.assert_array_equal(result.sum[:, f], truth[:, 0], err_msg=files[f].name)
        np.testing.assert_array_equal(result.max[:, f], truth[:, 1], err_msg=files[f].name)
        np.testing.assert_array_equal(result.covered[:, f], truth[:, 2], err_msg=files[f].name)
    # Same answer serially, and the inputs are left as they were.
    serial = deeptoolsr.region_signal(files, chroms, convert(starts), convert(ends),
                                      absolute=absolute, threads=1)
    for got, want in zip(serial, result):
        np.testing.assert_array_equal(got, want)
    assert chroms == original[0]
    np.testing.assert_array_equal(convert(starts), original[1])


def test_region_signal_check_hook_runs_and_stops_the_work(tmp_path):
    bedgraph = write_bedgraph(tmp_path / "sample.bedgraph")
    n = 10_000
    calls = []
    result = deeptoolsr.region_signal([bedgraph], ["chr1"] * n, np.zeros(n, np.int64),
                                      np.full(n, 100, np.int64), check=lambda: calls.append(1))
    assert calls and result.covered.shape == (n, 1)

    def stop():
        raise KeyError("stopped by caller")

    with pytest.raises(KeyError, match="stopped by caller"):
        deeptoolsr.region_signal([bedgraph], ["chr1"] * n, np.zeros(n, np.int64),
                                 np.full(n, 100, np.int64), check=stop)


def _bad_file(tmp_path, name, text):
    path = tmp_path / name
    path.write_bytes(text)
    return path


@pytest.mark.parametrize("case, error, words", [
    ("length mismatch", ValueError, ["same length"]),
    ("end not after start", ValueError, ["region 1", "end"]),
    ("negative start", ValueError, ["region 0", "negative"]),
    ("absolute length", ValueError, ["absolute"]),
    ("overlapping intervals", ValueError, ["overlapping", "chr1:10-50", "chr1:40-60"]),
    ("malformed line", ValueError, ["line 2", "malformed"]),
    ("missing file", FileNotFoundError, ["absent.bedgraph"]),
    ("unreadable bigWig", RuntimeError, ["bigWig", "broken.bw"]),
])
def test_region_signal_errors(tmp_path, case, error, words):
    good = write_bedgraph(tmp_path / "sample.bedgraph")
    kwargs = dict(files=[good], chroms=["chr1", "chr1"], starts=[0, 10], ends=[5, 20])
    if case == "length mismatch":
        kwargs["ends"] = [5]
    elif case == "end not after start":
        kwargs["ends"] = [5, 10]
    elif case == "negative start":
        kwargs["starts"] = [-1, 10]
    elif case == "absolute length":
        kwargs["absolute"] = [True, False]
    elif case == "overlapping intervals":
        kwargs["files"] = [_bad_file(tmp_path, "overlap.bedgraph",
                                     b"chr1\t40\t60\t1\nchr1\t10\t50\t2\n")]
    elif case == "malformed line":
        kwargs["files"] = [_bad_file(tmp_path, "bad.bedgraph", b"chr1\t0\t10\t1\nchr1\t10\tx\t2\n")]
    elif case == "missing file":
        kwargs["files"] = [tmp_path / "absent.bedgraph"]
    elif case == "unreadable bigWig":
        kwargs["files"] = [_bad_file(tmp_path, "broken.bw",
                                     (0x888FFC26).to_bytes(4, "little") + b"\0" * 60)]
    with pytest.raises(error) as raised:
        deeptoolsr.region_signal(**kwargs)
    for word in words:
        assert word in str(raised.value)
