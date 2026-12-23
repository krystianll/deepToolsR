"""BAM, CRAM and bgzipped SAM give the same coverage; damaged indexes are errors."""

import gzip
import io
import subprocess
import sys

import pytest

from deeptoolsr import _bigwig, bamCoverage, regions
from tests.helpers.coverage import record, write_bam

pysam = pytest.importorskip("pysam")

CHROM_LENGTH = 3_000_000


def _write_sorted(path, header, reads):
    unsorted = path.with_suffix(".unsorted.bam")
    with pysam.AlignmentFile(str(unsorted), "wb", header=header) as out:
        for name, flag, pos, mate_pos, tlen in reads:
            read = pysam.AlignedSegment(out.header)
            read.query_name, read.flag, read.reference_id = name, flag, 0
            read.reference_start, read.mapping_quality = pos, 30
            read.cigarstring, read.query_sequence = "50M", "ACGT" * 12 + "AC"
            if flag & 1:
                read.next_reference_id, read.next_reference_start = 0, mate_pos
                read.template_length = tlen
            out.write(read)
    pysam.sort("-o", str(path), str(unsorted))
    pysam.index(str(path))


@pytest.fixture(scope="module")
def alignments(tmp_path_factory):
    """The same reads as BAM, CRAM and bgzipped SAM (+ .csi), spread over
    several coverage windows, with pairs whose mates sit across window edges."""
    base = tmp_path_factory.mktemp("alignments")
    reads = [(f"s{i}", 16 if i % 3 else 0, i * 7_919, -1, 0) for i in range(350)]
    for i in range(120):
        start = (i * 24_989) % (CHROM_LENGTH - 2_000)
        mate = start + 150 + (i % 5) * 40
        size = mate + 50 - start
        reads += [(f"p{i}", 99, start, mate, size), (f"p{i}", 147, mate, start, -size)]
    bam = base / "reads.bam"
    _write_sorted(bam, {"HD": {"VN": "1.6", "SO": "coordinate"},
                        "SQ": [{"SN": "chr1", "LN": CHROM_LENGTH}]}, reads)
    # AlignmentFile rather than pysam.view: pysam's samtools view crashes on Windows.
    cram, sam = base / "reads.cram", base / "reads.sam"
    for path, mode, options in ((cram, "wc", [b"no_ref=1"]), (sam, "w", [])):
        with pysam.AlignmentFile(str(bam)) as src, pysam.AlignmentFile(
                str(path), mode, template=src, format_options=options) as dst:
            for read in src:
                dst.write(read)
    pysam.index(str(cram))
    sam_gz = base / "reads.sam.gz"
    pysam.tabix_compress(str(sam), str(sam_gz))
    pysam.index("-c", str(sam_gz))
    blacklist = base / "black.bed"
    blacklist.write_text("chr1\t1048000\t1049000\nchr1\t2097000\t2098500\n")
    return {"bam": bam, "cram": cram, "sam.gz": sam_gz, "blacklist": blacklist}


def _bedgraph(alignments, kind, tmp_path, options):
    out = tmp_path / f"{kind}.bedgraph"
    options = [str(alignments["blacklist"]) if o == "BLACKLIST" else o for o in options]
    bamCoverage.main(["-b", str(alignments[kind]), "-o", str(out),
                      "--outFileFormat", "bedgraph", "-bs", "100"] + options)
    return out.read_text()


@pytest.mark.parametrize("threads", ["1", "4"])
@pytest.mark.parametrize("options", [
    [],
    ["--normalizeUsing", "CPM"],
    ["--normalizeUsing", "RPKM"],
    ["--extendReads"],
    ["--extendReads", "--blackListFileName", "BLACKLIST", "--filterByOverlap"],
], ids=["plain", "cpm", "rpkm", "extend", "filter-by-overlap"])
def test_cram_and_sam_gz_coverage_equals_bam(alignments, tmp_path, threads, options):
    # Each worker and mate lookup must load its own index: a CRAM index set
    # the region on the handle that loaded it (wrong ranges), and a SAM.gz
    # worker without its header crashed.
    expected = _bedgraph(alignments, "bam", tmp_path, options + ["-p", threads])
    assert expected.count("\n") > 100
    for kind in ("cram", "sam.gz"):
        assert _bedgraph(alignments, kind, tmp_path, options + ["-p", threads]) == expected, kind


@pytest.fixture
def tiny_bam(tmp_path):
    """One 1500 bp reference with one index bin, as in the damaged-index repros."""
    bam = tmp_path / "tiny.bam"
    _write_sorted(bam, {"HD": {"VN": "1.6", "SO": "coordinate"},
                        "SQ": [{"SN": "3R", "LN": 1500}]},
                  [(f"r{i}", 0, i * 70, -1, 0) for i in range(20)])
    return bam


@pytest.mark.parametrize("offset, value", [
    (4, 0x00),     # no references listed (crashed in htslib)
    (12, 0x26),    # the data bin moved off the chromosome (empty track)
    (14, 0xFF),    # bin id out of range (empty track)
    (15, 0xFF),    # bin id above INT_MAX (hung inside htslib)
    (16, None),    # ends after a bin id (htslib freed a pointer it never set)
], ids=["n-ref", "moved-bin", "bad-bin", "negative-bin", "cut-in-bin"])
def test_damaged_bai_is_an_error(tiny_bam, tmp_path, offset, value):
    index = tiny_bam.parent / (tiny_bam.name + ".bai")
    data = bytearray(index.read_bytes())
    if value is None:
        del data[offset:]
    else:
        data[offset] = value
    index.write_bytes(bytes(data))
    run = subprocess.run(
        [sys.executable, "-c", "from deeptoolsr.bamCoverage import main; main()",
         "-b", str(tiny_bam), "-o", str(tmp_path / "out.bedgraph"),
         "--outFileFormat", "bedgraph"],
        capture_output=True, text=True, timeout=120)
    assert run.returncode == 1, run.stderr
    assert "does not match the file" in run.stderr and "re-index it" in run.stderr
    assert not (tmp_path / "out.bedgraph").exists()


def test_damaged_csi_bin_is_an_error(tiny_bam, tmp_path):
    # A CSI bin id above INT_MAX hung inside htslib, as for a .bai.
    (tiny_bam.parent / (tiny_bam.name + ".bai")).unlink()
    pysam.index("-c", str(tiny_bam))
    index = tiny_bam.parent / (tiny_bam.name + ".csi")
    data = bytearray(gzip.decompress(index.read_bytes()))
    data[24:28] = (0xFFFFFFF0).to_bytes(4, "little")  # the first bin id
    index.write_bytes(gzip.compress(bytes(data)))
    run = subprocess.run(
        [sys.executable, "-c", "from deeptoolsr.bamCoverage import main; main()",
         "-b", str(tiny_bam), "-o", str(tmp_path / "out.bw")],
        capture_output=True, text=True, timeout=120)
    assert run.returncode == 1, run.stderr
    assert "bin id 4294967280 is impossible" in run.stderr and "re-index it" in run.stderr


def _bai_without_pseudo_bin(data):
    """The same BAI without the per-reference metadata bin 37450 (optional)."""
    count = int.from_bytes(data[4:8], "little")
    out, at = bytearray(data[:8]), 8
    for _ in range(count):
        bins, kept = int.from_bytes(data[at:at + 4], "little"), []
        at += 4
        for _ in range(bins):
            size = 8 + 16 * int.from_bytes(data[at + 4:at + 8], "little")
            if int.from_bytes(data[at:at + 4], "little") != 37450:
                kept.append(data[at:at + size])
            at += size
        intervals = 4 + 8 * int.from_bytes(data[at:at + 4], "little")
        out += len(kept).to_bytes(4, "little") + b"".join(kept) + data[at:at + intervals]
        at += intervals
    return bytes(out + data[at:])


@pytest.mark.parametrize("damage, may_reject", [
    ("foreign-bai", True),       # the index of another BAM: its first 3 of the 20 reads
    ("no-pseudo-bin", False),    # valid BAI without the optional mapped-count bin
    ("csi-depth-10", True),      # CSI header depth patched below the real one
    ("csi-depth-19", True),
])
def test_index_gives_true_mapped_count_or_is_rejected(tiny_bam, tmp_path, damage, may_reject):
    # CPM divides by the mapped count: 20 reads give 50000 per read. A wrong
    # count from an index must never reach the track; the run either counts
    # truly or stops asking to re-index.
    bai = tiny_bam.parent / (tiny_bam.name + ".bai")
    if damage == "foreign-bai":
        # Same header, so the other file's data starts where this one's does.
        reads = [record(f"r{i}", i * 70, -1, 0, 0, mtid=-1, cigar=((0, 50),)) for i in range(20)]
        tiny_bam = tmp_path / "a" / "reads.bam"
        other = tmp_path / "b" / "reads.bam"
        for path, count in ((tiny_bam, 20), (other, 3)):
            path.parent.mkdir()
            write_bam(path, reads[:count], (1500,))
        (tiny_bam.parent / "reads.bam.bai").write_bytes((other.parent / "reads.bam.bai").read_bytes())
    elif damage == "no-pseudo-bin":
        bai.write_bytes(_bai_without_pseudo_bin(bai.read_bytes()))
    else:
        bai.unlink()
        pysam.index("-c", str(tiny_bam))
        index = tiny_bam.parent / (tiny_bam.name + ".csi")
        data = bytearray(gzip.decompress(index.read_bytes()))
        data[8:12] = int(damage.rsplit("-", 1)[1]).to_bytes(4, "little")
        index.write_bytes(gzip.compress(bytes(data)))
    output = tmp_path / "out.bedgraph"
    run = subprocess.run(
        [sys.executable, "-c", "from deeptoolsr.bamCoverage import main; main()",
         "-b", str(tiny_bam), "-o", str(output), "--outFileFormat", "bedgraph",
         "-bs", "1", "--normalizeUsing", "CPM"],
        capture_output=True, text=True, timeout=120)
    if may_reject and run.returncode == 1 and "re-index it" in run.stderr:
        assert not output.exists()
        return
    assert run.returncode == 0, run.stderr
    first = output.read_text().splitlines()[0].split("\t")
    assert first[1:3] == ["0", "50"] and float(first[3]) == pytest.approx(50000), first


def test_empty_crai_is_an_error(alignments, tmp_path):
    cram = tmp_path / "reads.cram"
    cram.write_bytes(alignments["cram"].read_bytes())
    (tmp_path / "reads.cram.crai").write_bytes(gzip.compress(b""))
    with pytest.raises(SystemExit, match="does not match the file.*re-index it"):
        bamCoverage.main(["-b", str(cram), "-o", str(tmp_path / "out.bw")])


def test_alignment_file_without_reads_gives_an_all_zero_track(tmp_path):
    # A BAM or CRAM holding only a header is valid input: every bin is zero.
    bam, cram = tmp_path / "empty.bam", tmp_path / "empty.cram"
    _write_sorted(bam, {"HD": {"VN": "1.6", "SO": "coordinate"},
                        "SQ": [{"SN": "chr1", "LN": 1000}]}, [])
    with pysam.AlignmentFile(str(bam)) as src, pysam.AlignmentFile(
            str(cram), "wc", template=src, format_options=[b"no_ref=1"]):
        pass
    pysam.index(str(cram))
    tracks = {}
    for path in (bam, cram):
        out = tmp_path / (path.name + ".bedgraph")
        bamCoverage.main(["-b", str(path), "-o", str(out), "--outFileFormat", "bedgraph", "-bs", "100"])
        tracks[path.suffix] = out.read_text()
    assert tracks[".bam"] == "chr1\t0\t1000\t0\n"
    assert tracks[".cram"] == tracks[".bam"]


def test_large_nearly_empty_chromosome_writes_a_bigwig(tmp_path):
    # Too wide for any zoom level: the bigWig is written without zoom levels.
    bam = tmp_path / "wide.bam"
    _write_sorted(bam, {"HD": {"VN": "1.6", "SO": "coordinate"},
                        "SQ": [{"SN": "chr1", "LN": 2_000_000_000}]}, [("r", 0, 1000, -1, 0)])
    out = tmp_path / "wide.bw"
    bamCoverage.main(["-b", str(bam), "-o", str(out), "-bs", "10000"])
    info = _bigwig.bigwig_info(str(out))
    assert info["chroms"] == {"chr1": 2_000_000_000} and info["nLevels"] == 0
    assert info["maxVal"] == pytest.approx(50 / 10000) and info["nBasesCovered"] == 2_000_000_000


def test_messages_and_labels_quote_paths_and_lines_as_valid_utf8(tmp_path):
    # A native path that is not valid UTF-8 (a Windows ANSI path) never breaks
    # a message or a label, and an overlong bad line is quoted shortly.
    def region_set():
        return regions._regions.RegionSet("transcript", "exon", "transcript_id", False, None)

    # Windows decodes native paths from the ANSI code page; elsewhere they
    # are UTF-8, so bytes that are not show as U+FFFD.
    e, y = ((b"\xe9".decode("mbcs"), b"\xff".decode("mbcs")) if sys.platform == "win32"
            else ("\ufffd", "\ufffd"))
    name = b"/data/r\xe9gions.bed"
    lines = b"chr1\t1\t100\tn\t0\t+\nchr1\t5\t" + b"x" * 5000 + b"\n"
    with pytest.raises(RuntimeError) as error:
        region_set().read_stream(io.BytesIO(lines).read, name)
    message = str(error.value)
    assert message.startswith("BED line with 3 columns in /data/r" + e + "gions.bed, "
                              "whose first region line has 6 (6 or more needed): chr1")
    assert len(message) < 400 and message.endswith("\u2026")
    with pytest.raises(RuntimeError, match="cannot open .*missing" + y + ".bed"):
        region_set().read_file(str(tmp_path).encode() + b"/missing\xff.bed")
    labelled = region_set()
    labelled.read_stream(io.BytesIO(b"chr1\t1\t100\n").read, name)
    labelled.finish()
    assert labelled.labels == ["r" + e + "gions.bed"]
