"""Synthetic coverage input helpers."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from tests.helpers.bigwig import pyBigWig

pysam = pytest.importorskip("pysam")


def record(
    name,
    start,
    mate,
    flag,
    tlen,
    *,
    tid=0,
    mtid=0,
    mapq=60,
    cigar=((0, 10),),
    group=None,
):
    read = pysam.AlignedSegment()
    read.query_name = name
    read.query_sequence = "A" * sum(
        length for op, length in cigar if op in (0, 1, 4, 7, 8)
    )
    read.reference_id, read.reference_start = tid, start
    read.next_reference_id, read.next_reference_start = mtid, mate
    read.flag, read.template_length, read.mapping_quality = flag, tlen, mapq
    read.cigartuples = cigar
    if group is not None:
        read.set_tag("RG", group)
    return read


_FORMAT = {"bam": ("wb", {}), "cram": ("wc", {"format_options": [b"no_ref=1"]})}
_format = "bam"


@pytest.fixture(params=sorted(_FORMAT), autouse=True)
def every_alignment_format(request, monkeypatch):
    """Imported into a test module, runs each of its tests on BAM and on CRAM:
    write_bam then writes a BAM or a reference-free CRAM under the same path
    (htslib reads the format from the file's content, not its name)."""
    monkeypatch.setattr(sys.modules[__name__], "_format", request.param)
    return request.param


def write_bam(path, reads, lengths=(200,), read_groups=("A", "B")):
    header = {
        "HD": {"SO": "coordinate"},
        "SQ": [{"SN": f"chr{i + 1}", "LN": length} for i, length in enumerate(lengths)],
        "RG": [{"ID": group} for group in read_groups],
    }
    mode, options = _FORMAT[_format]
    with pysam.AlignmentFile(str(path), mode, header=header, **options) as handle:
        for read in sorted(reads, key=lambda r: (r.reference_id, r.reference_start)):
            handle.write(read)
    pysam.index(str(path))


def read_values(path, chrom="chr1"):
    with pyBigWig.open(str(path)) as bw:
        return np.asarray(bw.values(chrom, 0, bw.chroms(chrom)))


def deep_pileup_bam(path, pairs):
    """`pairs` identical proper pairs stacked at 1000-1110 on a 5 kb chromosome."""
    reads = []
    for i in range(pairs):
        reads += [record(f'p{i}', 1000, 1100, 99, 110), record(f'p{i}', 1100, 1000, 147, -110)]
    write_bam(path, reads, (5000,))


_METRICS = {("mean", "none"): "coverage-mean", ("sum", "none"): "coverage-sum",
            ("count", "none"): "read-count", ("count", "cpm"): "CPM",
            ("count", "rpkm"): "RPKM", ("count", "bpm"): "BPM"}


def _write_regions(path, regions):
    """{chrom: [(start, end[, strand +1/-1/0]), ...]} -> BED3 or BED6."""
    lines = []
    for chrom, rows in regions.items():
        for row in rows:
            if len(row) == 2:
                lines.append("%s\t%d\t%d\n" % (chrom, row[0], row[1]))
            else:
                lines.append("%s\t%d\t%d\t.\t0\t%s\n" % (
                    chrom, row[0], row[1], {1: "+", -1: "-", 0: "."}[row[2]]))
    path.write_text("".join(lines))
    return str(path)


def coverage_cli(bam, output, output_minus=None, *, bin_size=50, aggregation="mean",
                 normalization="none", threads=1, count_unit="read",
                 whitelist=None, blacklist=None, strandedness="none",
                 feature_touch_strand="ignore", filter_rna_strand="none",
                 sam_flag_include=(), extra=(), in_child=False, **options):
    """Run bamCoverageR in-process with the given options.

    Keyword names follow the output options (bin_size -> --binSize, ...);
    whitelist/blacklist dicts are written as BED files next to `output`.
    With `output_minus`, runs --filterRNAstrand split and writes the two
    tracks to `output` and `output_minus`. `extra` appends raw arguments;
    `in_child` runs the command in a fresh interpreter."""
    output = Path(output)
    work = output.parent
    args = ["-b", str(bam), "--binSize", str(bin_size),
            "--normalizeUsing", _METRICS[aggregation, normalization],
            "-p", str(threads), "--countUnit", count_unit,
            "--strandedness", strandedness]
    if strandedness != "none" or feature_touch_strand != "ignore":
        args += ["--featureTouchStrand", feature_touch_strand]
    if whitelist is not None:
        args += ["--whiteListFileName",
                 _write_regions(work / (output.name + ".white.bed"), whitelist)]
    if blacklist is not None:
        args += ["--blackListFileName",
                 _write_regions(work / (output.name + ".black.bed"), blacklist)]
    patterns = [",".join(([hex(must)] if must else []) +
                         (["^" + hex(must_not)] if must_not else []))
                for must, must_not in sam_flag_include]
    if patterns:
        args += ["--samFlagInclude", *patterns]
    flags = {"min_mapping_quality": "--minMappingQuality",
             "sam_flag_exclude": "--samFlagExclude", "filter_mode": "--filterMode",
             "min_fragment_length": "--minFragmentLength",
             "max_fragment_length": "--maxFragmentLength",
             "extend_reads": "--extendReads", "collapse": "--collapse",
             "collapsed_length": "--collapsedLength", "edge_gaps": "--edgeGaps",
             "normalization_denominator": "--normalizationDenominator",
             "scale_factor": "--scaleFactor", "scale_factor_minus": "--scaleFactorMinus",
             "max_zooms": "--zoomLevels", "compression_level": "--compressionLevel",
             "out_format": "--outFileFormat", "reference_fasta": "--referenceFasta"}
    switches = {"ignore_duplicates": "--ignoreDuplicates", "skip_introns": "--skipIntrons",
                "exact_scaling": "--exactScaling", "filter_by_overlap": "--filterByOverlap"}
    for key, value in options.items():
        if key in switches:
            args += [switches[key]] if value else []
        elif key == "ignore_for_normalization":
            args += ["--ignoreForNormalization", *value] if value else []
        elif key == "extend_reads" and not value:
            continue
        else:
            args += [flags[key], str(value)]
    if output_minus is None:
        _run(args + ["--filterRNAstrand", filter_rna_strand, "-o", str(output)] + list(extra),
             in_child)
        return
    assert filter_rna_strand == "split"
    base = work / ("split" + output.suffix)
    _run(args + ["--filterRNAstrand", "split", "-o", str(base),
                 "--suffix", ".split-forward", ".split-reverse"] + list(extra), in_child)
    os.replace(work / ("split.split-forward" + output.suffix), output)
    os.replace(work / ("split.split-reverse" + output.suffix), output_minus)


def _run(args, in_child):
    if not in_child:
        from deeptoolsr import bamCoverage
        bamCoverage.main(args)
        return
    # A fresh interpreter, so a native crash fails the test instead of the run.
    done = subprocess.run([sys.executable, "-m", "deeptoolsr.bamCoverage", *args],
                          capture_output=True, timeout=600)
    assert done.returncode == 0, done.stderr.decode(errors="replace")


def inferred_strandedness(tmp_path, bam, probes, *options):
    """The strandedness that --strandedness file=BED chooses, judged by output.

    With --filterRNAstrand forward, an inferred call must write the same track
    as that call given explicitly; an undecided call (none) is refused.
    `probes`: [(chrom, start, end, strand +1/-1)]; `options` go last."""
    bed = tmp_path / "probes.bed"
    bed.write_text("".join("%s\t%d\t%d\tg\t0\t%s\n" % (c, b, e, "+" if s > 0 else "-")
                           for c, b, e, s in probes))
    from deeptoolsr import bamCoverage

    common = ["-b", str(bam), "-bs", "1", "-p", "1", "--zoomLevels", "0",
              "--normalizeUsing", "read-count", "--filterRNAstrand", "forward", *options]
    inferred = tmp_path / "inferred.bw"
    try:
        bamCoverage.main(common + ["-o", str(inferred), "--strandedness", f"file={bed}"])
    except SystemExit as error:
        assert "needs --strandedness forward|reverse" in str(error)
        return "none"
    matches = []
    for call in ("forward", "reverse"):
        explicit = tmp_path / f"{call}.bw"
        bamCoverage.main(common + ["-o", str(explicit), "--strandedness", call])
        if explicit.read_bytes() == inferred.read_bytes():
            matches.append(call)
    assert len(matches) == 1, matches
    return matches[0]
