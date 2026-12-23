#!/usr/bin/env python
"""Release benchmark: deepToolsR vs deepTools 3.5.6 vs deepTools 4.0.0.

Runs every benchmark case for each tool, measuring wall time and peak memory
of the whole process tree. The tree (the process and all its descendants) is
walked every 50 ms and two memory figures are recorded per run:

- peak_footprint_mb (headline): for every process ever seen in the tree, the
  kernel-recorded peak of that process, summed over processes. On macOS this
  is ri_lifetime_max_phys_footprint from proc_pid_rusage (the physical
  footprint Activity Monitor shows; monotonic, so no short peak is missed).
  On Linux it is VmHWM from /proc/PID/status (kernel peak RSS). On other
  platforms (Windows) it is not recorded (null). Exact for single-process
  tools (deepToolsR, deepTools 4.0.0); for deepTools 3.5.6, which forks worker
  processes, it is an upper bound because the workers' peaks need not
  coincide.
- peak_rss_mb (secondary): the peak of the RSS summed over the tree at each
  sample. On macOS RSS also counts freed malloc pages kept for reuse, and
  forked workers' shared pages are counted in each worker.

Data is never bundled: pass paths. Example:

    python benchmarks/release/bench.py run \
        --chip-bam DATA/ENCFF772IUE.bam --rna-bam RNA.bam \
        --regions DATA/protein_coding_genes.bed --workdir DATA/runs \
        --matrix-bigwigs S1.plus.bw S2.plus.bw S3.plus.bw S4.plus.bw \
        --matrix-bigwigs-minus S1.minus.bw S2.minus.bw S3.minus.bw S4.minus.bw \
        --r-bin R_VENV/bin --v356-bin DT356_VENV/bin --v400-bin DT400_ENV/bin
    python benchmarks/release/bench.py parity --workdir DATA/runs
    python benchmarks/release/bench.py report --workdir DATA/runs \
        --out benchmarks/release

`run` appends one JSON line per run to WORKDIR/runs.jsonl (resumable: runs
already recorded are skipped). `--only` selects benchmark groups
(bamcov_chip, bamcov_chip_cram, rna, collapse, fragments, chip_extend, chip_blacklist,
matrix, matrix_stranded, plot); `--tools` a subset of deepToolsR, 3.5.6,
4.0.0 (only the selected tools' --*-bin options are needed). Portable across
macOS, Linux and Windows. Before every run the harness waits until the machine
is idle (system CPU below --idle-cpu percent, no pytest/pip/cmake process) and
discards and repeats a run during which such a process or a busy VM
(qemu/UTM/VirtualBox/Hyper-V) appeared. Needs psutil, numpy, pyBigWig,
matplotlib.
"""

import argparse
import ctypes
import ctypes.util
import gzip
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

TOOLS = ("deepToolsR", "3.5.6", "4.0.0")
GROUP_NAMES = ("bamcov_chip", "bamcov_chip_cram", "rna", "collapse", "fragments", "chip_extend",
               "chip_blacklist", "matrix", "matrix_stranded", "plot")
EXE = {  # tool -> command name map
    "deepToolsR": {"bamCoverage": "bamCoverageR", "computeMatrix": "computeMatrixR",
                   "plotHeatmap": "plotHeatmapR", "plotProfile": "plotProfileR",
                   "computeMatrixOperations": "computeMatrixOperationsR"},
    "3.5.6": {}, "4.0.0": {},
}


BUSY_CMD = re.compile(r"pytest|pip install|cmake", re.I)
VM_NAME = re.compile(r"qemu|virtualbox|vmmem|vmware", re.I)
IDLE_CPU = 15.0
NO_WAIT = False


def busy():
    """True while a test suite, pip/cmake build or busy VM runs on this machine."""
    if NO_WAIT:
        return False
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if p.info["pid"] == me:
                continue
            if BUSY_CMD.search(" ".join(p.info["cmdline"] or [])):
                return True
            if VM_NAME.search(p.info["name"] or "") and p.cpu_percent(0.2) > 20:
                return True
        except psutil.Error:
            pass
    return False


def wait_idle():
    while not NO_WAIT and (busy() or psutil.cpu_percent(interval=2) > IDLE_CPU):
        time.sleep(15)


class _RusageInfoV4(ctypes.Structure):  # struct rusage_info_v4, <sys/resource.h>
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("fields", ctypes.c_uint64 * 40)]


if sys.platform == "darwin":
    _libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    _libc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RusageInfoV4)]
    _libc.proc_pid_rusage.restype = ctypes.c_int


def peak_mem(pid):
    """Kernel-recorded peak memory of `pid` in bytes so far, or None (gone / unsupported).

    macOS: ri_lifetime_max_phys_footprint (RUSAGE_INFO_V4 field 28). Linux: VmHWM.
    """
    if sys.platform == "darwin":
        info = _RusageInfoV4()
        if _libc.proc_pid_rusage(pid, 4, ctypes.byref(info)) != 0:
            return None
        return info.fields[28]
    if sys.platform.startswith("linux"):
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            pass
    return None


def measure(cmd, timeout, env=None):
    """Run cmd (extra environment `env`); return (wall_s, peak_rss_bytes, peak_footprint_bytes
    or None, returncode); repeat if the machine got busy."""
    while True:
        wait_idle()
        res = _measure(cmd, timeout, env)
        if res is not None:
            return res
        print("contended run discarded; retrying", flush=True)


def _measure(cmd, timeout, env):
    errlog = Path(cmd[cmd.index("-o") + 1] + ".stderr")
    t0 = time.perf_counter()
    with errlog.open("w") as fh:
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=fh,
                                env={**os.environ, **env} if env else None)
    ps = psutil.Process(proc.pid)
    peak, peaks, last_check, contended = 0, {}, t0, False
    while True:
        # Sample before poll(): once poll() reaps the root, its peak can no longer be read,
        # so the last sample is always taken while the root is still running or a zombie.
        try:
            tree = [ps] + ps.children(recursive=True)
        except psutil.Error:
            tree = [ps]
        total = 0
        for p in tree:
            try:
                total += p.memory_info().rss
            except psutil.Error:
                pass
            fp = peak_mem(p.pid)
            if fp is not None:
                peaks[p.pid] = max(peaks.get(p.pid, 0), fp)
        peak = max(peak, total)
        if proc.poll() is not None:
            break
        if time.perf_counter() - last_check > 2:
            contended = contended or busy()
            last_check = time.perf_counter()
        if time.perf_counter() - t0 > timeout:
            for p in ps.children(recursive=True):
                p.kill()
            proc.kill()
            proc.wait()
            return time.perf_counter() - t0, peak, sum(peaks.values()) or None, "timeout"
        time.sleep(0.05)
    wall = time.perf_counter() - t0
    if contended:
        return None
    if proc.returncode:
        print(errlog.read_text()[-2000:])
    return wall, peak, sum(peaks.values()) or None, proc.returncode


def exe(args, tool, name):
    base = {"deepToolsR": args.r_bin, "3.5.6": args.v356_bin, "4.0.0": args.v400_bin}[tool]
    if not base:
        raise SystemExit(f"--tools includes {tool}: pass its --*-bin directory")
    name = EXE[tool].get(name, name)
    found = shutil.which(name, path=str(Path(base).expanduser()))
    if not found:
        raise SystemExit(f"{name} not found in {base}")
    return found


def cases(args, w):
    """Yield (group, case, threads, tool, [cmds], note, env). Several cmds = sequential steps;
    env (dict or None) is added to the environment of every step."""
    chip, rna = args.chip_bam, args.rna_bam
    for bs in (50, 1):
        for p in (1, 4, 8):
            for tool in args.tools:
                out = w / f"chip_bs{bs}" / f"{tool}_p{p}.bw"
                cmd = [exe(args, tool, "bamCoverage"), "-b", chip, "-o", str(out),
                       "--binSize", str(bs), "--normalizeUsing", "CPM", "-p", str(p)]
                yield "bamcov_chip", f"bamCoverage ChIP bs{bs}", p, tool, [cmd], "", None
    crams = {"ref": args.chip_cram_ref, "noref": args.chip_cram_noref}
    # htslib's default REF_PATH asks the EBI md5 server over the network before using the
    # @SQ UR: path; a local, empty md5 cache keeps the reference lookup offline.
    env = {"REF_PATH": str(w / "no_md5_cache" / "%s")}
    for v, bs in ((v, bs) for v in ("ref", "noref") for bs in (50, 1)):
        if not crams[v]:
            continue
        for p in (1, 4, 8):
            for tool in args.tools:
                out = w / f"chip_cram_{v}_bs{bs}" / f"{tool}_p{p}.bw"
                cmd = [exe(args, tool, "bamCoverage"), "-b", crams[v], "-o", str(out),
                       "--binSize", str(bs), "--normalizeUsing", "CPM", "-p", str(p)]
                note = ""
                if v == "ref" and tool == "deepToolsR":
                    cmd += ["--referenceFasta", args.reference_fasta]
                elif v == "ref":
                    note = "reference from the CRAM @SQ UR: tag"
                yield "bamcov_chip_cram", f"bamCoverage ChIP CRAM {v} bs{bs}", p, tool, [cmd], note, env
    for bs, p in ((bs, p) for bs in (10, 1) for p in (1, 4, 8)):
        for tool in args.tools:
            if tool == "3.5.6" and bs == 1 and p != 8:
                continue  # owner decision: 3.5.6 bs1 RNA (two strand runs) at -p 8 only
            d = w / f"rna_bs{bs}"
            common = ["-b", rna, "--binSize", str(bs), "-p", str(p)]
            if tool == "deepToolsR":
                cmds = [[exe(args, tool, "bamCoverage"), *common, "-o", str(d / f"{tool}.bw"),
                         "--normalizeUsing", "read-count", "--strandedness", "reverse",
                         "--filterRNAstrand", "split"]]
                note = ("one run, --normalizeUsing read-count --strandedness reverse "
                        "--filterRNAstrand split")
            else:
                cmds = [[exe(args, tool, "bamCoverage"), *common, "-o", str(d / f"{tool}.{s}.bw"),
                         "--filterRNAstrand", s] for s in ("forward", "reverse")]
                note = "two runs (--filterRNAstrand forward, reverse)"
            yield "rna", f"RNA stranded bs{bs}", p, tool, cmds, note, None
    # Common analyses beyond plain coverage, binSize 1. Where deepTools has no
    # option of the same meaning, its nearest recipe is named in the note and
    # its output is compared in `parity`.
    # PRO-seq (single-end, read 1 only): each read starts at the RNA's 3' end (the
    # polymerase), on the opposite strand.
    for p in (1, 4, 8) if args.proseq_bam else ():
        for tool in args.tools:
            d = w / "collapse_bs1"
            common = ["-b", args.proseq_bam, "--binSize", "1", "-p", str(p)]
            if tool == "deepToolsR":
                cmds = [[exe(args, tool, "bamCoverage"), *common, "-o", str(d / f"{tool}_p{p}.bw"),
                         "--collapse", "3", "--strandedness", "reverse", "--filterRNAstrand", "split"]]
                note = "one run, --collapse 3 --strandedness reverse --filterRNAstrand split"
            else:
                cmds = [[exe(args, tool, "bamCoverage"), *common, "-o", str(d / f"{tool}_p{p}.{s}.bw"),
                         "--Offset", "1", "--filterRNAstrand", s]
                        for s in ("forward", "reverse")]
                note = "two runs (--Offset 1 --filterRNAstrand forward, reverse)"
            yield "collapse", "PRO-seq 3' ends, both strands, bs1", p, tool, cmds, note, None
    for p in (1, 4, 8) if args.atac_bam else ():
        for tool in args.tools:
            # The same command; deepTools extends both mates over the fragment, so its
            # values are twice deepToolsR's (one count per fragment), see `parity`.
            cmd = [exe(args, tool, "bamCoverage"), "-b", args.atac_bam, "--binSize", "1", "-p", str(p),
                   "-o", str(w / "fragments_bs1" / f"{tool}_p{p}.bw"), "--extendReads"]
            yield "fragments", "ATAC-seq fragments bs1", p, tool, [cmd], "--extendReads", None
    for p in (1, 4, 8):
        for tool in args.tools:
            cmd = [exe(args, tool, "bamCoverage"), "-b", chip, "--binSize", "1", "-p", str(p),
                   "-o", str(w / "chip_extend_bs1" / f"{tool}_p{p}.bw"),
                   "--extendReads", "200", "--normalizeUsing", "CPM"]
            yield "chip_extend", "ChIP --extendReads 200 bs1", p, tool, [cmd], "", None
    if args.blacklist:
        for p in (1, 4, 8):
            for tool in args.tools:
                cmd = [exe(args, tool, "bamCoverage"), "-b", chip, "--binSize", "1", "-p", str(p),
                       "-o", str(w / "chip_blacklist_bs1" / f"{tool}_p{p}.bw"),
                       "--blackListFileName", args.blacklist, "--normalizeUsing", "RPKM"]
                yield "chip_blacklist", "ChIP blacklist + RPKM bs1", p, tool, [cmd], "", None
    if not args.regions:
        return  # computeMatrix and plot groups need --regions and the bigWigs
    genes = gene_sets(args)
    for size, (_n, samples, mode, opts) in MATRIX_SIZES.items():
        bws = args.matrix_bigwigs[:samples]
        labels = [f"S{i + 1}" for i in range(samples)]
        for p in (1, 4, 8):
            for tool in args.tools:
                out = w / f"matrix_{size}" / f"{tool}_p{p}.gz"
                cmd = [exe(args, tool, "computeMatrix"), mode, "-S", *bws, "-R", genes[size],
                       *opts, "--binSize", "10", "--samplesLabel", *labels,
                       "-o", str(out), "-p", str(p)]
                yield "matrix", f"computeMatrix {size}", p, tool, [cmd], "", None
    for size in STRANDED_SIZES:
        _n, samples, mode, opts = MATRIX_SIZES[size]
        plus, minus = args.matrix_bigwigs[:samples], args.matrix_bigwigs_minus[:samples]
        common = [*opts, "--binSize", "10", "--samplesLabel", *[f"S{i + 1}" for i in range(samples)]]
        for p in (1, 4, 8) if size == "medium" else (8,):  # owner: stranded big at -p 8 only
            for tool in args.tools:
                out = w / f"matrix_stranded_{size}" / f"{tool}_p{p}.gz"
                cm = exe(args, tool, "computeMatrix")
                if tool == "deepToolsR":
                    cmds = [[cm, mode, "-S", *plus, "--scoreFileNameMinus", *minus,
                             "-R", genes[size], *common, "-o", str(out), "-p", str(p)]]
                    note = "one run, --scoreFileNameMinus"
                else:
                    parts = [out.with_suffix(f".{s}.gz") for s in ("plus", "minus")]
                    cmds = [[cm, mode, "-S", *bws, "-R", genes[f"{size}.{s}"], *common,
                             "-o", str(part), "-p", str(p)]
                            for s, bws, part in (("plus", plus, parts[0]), ("minus", minus, parts[1]))]
                    cmds.append([exe(args, tool, "computeMatrixOperations"), "rbind", "-m",
                                 *map(str, parts), "-o", str(out)])
                    note = "computeMatrix on + genes and on - genes, then computeMatrixOperations rbind"
                yield "matrix_stranded", f"computeMatrix stranded {size}", p, tool, cmds, note, None
    for size in MATRIX_SIZES:
        mat = str(w / f"input_matrix_{size}.gz")
        for name in ("plotHeatmap", "plotProfile"):
            for tool in args.tools:
                # deepTools plotting is single-threaded; deepToolsR defaults to -p auto
                # (half the cores), so it always gets an explicit -p.
                for p in (1, 8) if tool == "deepToolsR" else (1,):
                    out = w / f"plot_{name}_{size}" / f"{tool}_p{p}.png"
                    cmd = [exe(args, tool, name), "-m", mat, "-o", str(out),
                           *PLOT_OPTS[name](tool, size)]
                    if tool == "deepToolsR":
                        cmd += ["-p", str(p)]
                    yield "plot", f"{name} {size}", p, tool, [cmd], "", None


# Figure geometry for the plot benchmarks. deepTools 3.5.6 is the reference: plotHeatmap
# --heatmapHeight 28 --heatmapWidth 4, plotProfile --plotHeight 7 --plotWidth 11, all at
# --dpi 200. The tools map these centimetres to pixels differently (3.5.6 and 4.0.0 size
# the whole figure grid, deepToolsR sizes the data panel), so deepToolsR's and 4.0.0's
# values were calibrated so that each heatmap/profile panel has the same pixel size as in
# 3.5.6 (measured from the frame lines of the PNGs; see RESULTS.md).
HEATMAP_CM = {  # tool -> (height, {size: per-sample width})
    "3.5.6": (28, {"small": 4, "medium": 4, "big": 4}),
    "deepToolsR": (21.34, {"small": 2.69, "medium": 2.69, "big": 3.18}),
    "4.0.0": (28.96, {"small": 4.64, "medium": 4.40, "big": 4.54}),
}
PROFILE_CM = {  # tool -> (height, {size: per-sample width})
    "3.5.6": (7, {"small": 11, "medium": 11, "big": 11}),
    "deepToolsR": (4.71, {"small": 9.54, "medium": 9.54, "big": 10.26}),
    "4.0.0": (7.60, {"small": 10.73, "medium": 10.73, "big": 10.88}),
}
PLOT_OPTS = {
    "plotHeatmap": lambda tool, size: [
        "--heatmapHeight", str(HEATMAP_CM[tool][0]), "--heatmapWidth", str(HEATMAP_CM[tool][1][size]),
        "--dpi", "200", "--sortRegions", "descend"],
    "plotProfile": lambda tool, size: [
        "--plotHeight", str(PROFILE_CM[tool][0]), "--plotWidth", str(PROFILE_CM[tool][1][size]),
        "--dpi", "200"],
}

# size -> (genes, samples, computeMatrix mode, mode options); gene sets are nested.
MATRIX_SIZES = {
    "small": (3000, 1, "reference-point", ["--referencePoint", "TSS", "-b", "3000", "-a", "3000"]),
    "medium": (10000, 1, "reference-point", ["--referencePoint", "TSS", "-b", "3000", "-a", "3000"]),
    "big": (20000, 4, "scale-regions", ["-m", "4000", "-b", "3000", "-a", "3000"]),
}
STRANDED_SIZES = ("medium", "big")


def gene_sets(args):
    """Nested seeded random gene draws (small in medium in big), written beside --regions."""
    import numpy as np
    src = Path(args.regions)
    lines = [x for x in src.read_text().splitlines() if x.strip()]
    order = np.random.default_rng(args.seed).permutation(len(lines))
    out = {}
    for size, (n, *_rest) in MATRIX_SIZES.items():
        path = src.with_name(f"{src.stem}.{size}_{n}.seed{args.seed}.bed")
        if not path.exists():
            pick = sorted(order[:n])
            path.write_text("\n".join(lines[i] for i in pick) + "\n")
        out[size] = str(path)
        for strand, sign in (("plus", "+"), ("minus", "-")):
            part = path.with_suffix(f".{strand}.bed")
            if not part.exists():
                part.write_text("".join(x + "\n" for x in path.read_text().splitlines()
                                        if x.split("\t")[5] == sign))
            out[f"{size}.{strand}"] = str(part)
    return out


def prepare_inputs(w, tools):
    """Stage each size's -p 8 matrix from the first selected tool (deepToolsR by
    default) as the plots' shared input, so every tool plots the same file."""
    for size in MATRIX_SIZES:
        src, dst = w / f"matrix_{size}" / f"{tools[0]}_p8.gz", f"input_matrix_{size}.gz"
        if src.exists() and not (w / dst).exists():
            shutil.copy(src, w / dst)


def machine_info(args):
    """Machine and tool versions, recorded once per workdir."""
    cpu = platform.processor()
    if platform.system() == "Darwin":
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True).stdout.strip()
    elif platform.system() == "Linux":
        m = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())
        cpu = m.group(1) if m else cpu or platform.machine()
    info = {"os": platform.platform(), "mac_ver": platform.mac_ver()[0], "machine": platform.machine(),
            "cpu": cpu, "cores_logical": psutil.cpu_count(),
            "cores_physical": psutil.cpu_count(logical=False),
            "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "python": platform.python_version(), "tools": {}}
    for tool in args.tools:
        info["tools"][tool] = {}
        for name in ("bamCoverage", "computeMatrix", "plotHeatmap", "plotProfile"):
            r = subprocess.run([exe(args, tool, name), "--version"], capture_output=True, text=True)
            info["tools"][tool][name] = (r.stdout + r.stderr).strip().splitlines()[-1]
    return info


def cmd_run(args):
    w = Path(args.workdir).expanduser()
    w.mkdir(parents=True, exist_ok=True)
    log = w / "runs.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done[(r["case"], r["threads"], r["tool"], r["rep"])] = r
    global IDLE_CPU, NO_WAIT
    IDLE_CPU, NO_WAIT = args.idle_cpu, args.no_wait
    info = machine_info(args)
    if (w / "machine.json").exists():  # keep versions of tools not re-run this time
        kept = json.loads((w / "machine.json").read_text())["tools"]
        info["tools"] = {**kept, **info["tools"]}
    (w / "machine.json").write_text(json.dumps(info, indent=1))
    if (not args.only or "bamcov_chip_cram" in args.only) and not (
            args.chip_cram_ref or args.chip_cram_noref):
        print("no --chip-cram-ref/--chip-cram-noref: skipping bamcov_chip_cram", flush=True)
    if (not args.only or {"matrix", "matrix_stranded", "plot"} & set(args.only)) and not (
            args.regions and args.matrix_bigwigs and args.matrix_bigwigs_minus):
        raise SystemExit("computeMatrix and plot groups need --regions, --matrix-bigwigs "
                         "and --matrix-bigwigs-minus (or choose groups with --only)")
    if args.chip_cram_ref and not args.reference_fasta:
        raise SystemExit("--chip-cram-ref needs --reference-fasta")
    for group, case, p, tool, cmds, note, env in cases(args, w):
        if (args.only and group not in args.only) or tool not in args.tools:
            continue
        prepare_inputs(w, args.tools)
        for rep in range(1, args.reps + 1):
            key = (case, p, tool, rep)
            if key in done:
                continue
            if rep > 1 and done.get((case, p, tool, 1), {}).get("status") == "timeout":
                break
            for c in cmds:
                Path(c[c.index("-o") + 1]).parent.mkdir(parents=True, exist_ok=True)
            # A failed step (crash, non-zero status) is recorded and not retried; the next
            # rep still runs. Only a timeout stops the remaining reps.
            wall, rss, fp, status = 0.0, 0, None, 0
            for c in cmds:
                t, r, f, status = measure(c, args.timeout - wall, env)
                wall, rss = wall + t, max(rss, r)
                fp = f if fp is None else max(fp, f or 0)
                if status:
                    break
            rec = {"group": group, "case": case, "threads": p, "tool": tool, "rep": rep,
                   "wall_s": round(wall, 3), "peak_rss_mb": round(rss / 2**20, 1),
                   "peak_footprint_mb": None if fp is None else round(fp / 2**20, 1),
                   "status": status, "steps": len(cmds), "note": note,
                   "cmd": [" ".join(c) for c in cmds]}
            done[key] = rec
            with log.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
            fp_mb = "-" if fp is None else f"{fp / 2**20:.0f}"
            print(f"{case:32s} p{p} {tool:10s} rep{rep} {wall:8.1f}s footprint {fp_mb:>6s} MB "
                  f"rss {rss / 2**20:6.0f} MB {status}", flush=True)
            if status == "timeout":
                break
    prepare_inputs(w, args.tools)


# ---------------------------------------------------------------- parity
PARITY_CHROMS = ("chr19", "chr21", "chr22")


def bw_diff(a, b, scale_a=1):
    """Compare bigWig a (times scale_a) with b on PARITY_CHROMS."""
    import numpy as np
    import pyBigWig
    fa, fb = pyBigWig.open(str(a)), pyBigWig.open(str(b))
    worst, nbad, n = 0.0, 0, 0
    for c in PARITY_CHROMS:
        va = scale_a * np.nan_to_num(fa.values(c, 0, fa.chroms(c), numpy=True))
        vb = np.nan_to_num(fb.values(c, 0, fb.chroms(c), numpy=True))
        d = np.abs(va - vb)
        worst = max(worst, float(d.max()))
        nbad += int((d > 1e-3 * np.maximum(1, np.abs(vb))).sum())
        n += d.size
    return {"max_abs_diff": worst, "bases_over_tol": nbad, "bases": n}


def read_matrix(path):
    import numpy as np
    rows = {}
    with gzip.open(path, "rt") as fh:
        next(fh)
        for line in fh:
            f = line.rstrip("\n").split("\t")
            rows[tuple(f[:3] + f[5:6])] = np.array([float(x) for x in f[6:]])
    return rows


def matrix_diff(a, b):
    import numpy as np
    ra, rb = read_matrix(a), read_matrix(b)
    common = ra.keys() & rb.keys()
    worst = 0.0
    for k in common:
        va, vb = ra[k], rb[k]
        if va.shape != vb.shape:
            worst = float("inf")
            continue
        both = ~(np.isnan(va) & np.isnan(vb))
        d = np.abs(np.nan_to_num(va[both], nan=np.inf) - np.nan_to_num(vb[both], nan=np.inf))
        if d.size:
            worst = max(worst, float(np.nan_to_num(d.max(), posinf=np.inf)))
    return {"rows_a": len(ra), "rows_b": len(rb), "rows_common": len(common),
            "max_abs_diff": worst}


def cmd_parity(args):
    w = Path(args.workdir).expanduser()
    res = []
    for bs in (50, 1):
        for other in ("3.5.6", "4.0.0"):
            b = w / f"chip_bs{bs}" / f"{other}_p8.bw"
            if b.exists():
                res.append({"check": f"bamCoverage ChIP bs{bs} p8", "vs": other,
                            **bw_diff(w / f"chip_bs{bs}" / "deepToolsR_p8.bw", b)})
    for v, bs in ((v, bs) for v in ("ref", "noref") for bs in (50, 1)):
        d = w / f"chip_cram_{v}_bs{bs}"
        for tool in TOOLS:
            a, b = d / f"{tool}_p8.bw", w / f"chip_bs{bs}" / f"{tool}_p8.bw"
            if a.exists() and b.exists():
                res.append({"check": f"bamCoverage ChIP CRAM {v} bs{bs} p8 vs same tool BAM",
                            "vs": tool, **bw_diff(a, b)})
        a, b = d / "deepToolsR_p8.bw", d / "3.5.6_p8.bw"
        if a.exists() and b.exists():
            res.append({"check": f"bamCoverage ChIP CRAM {v} bs{bs} p8", "vs": "3.5.6",
                        **bw_diff(a, b)})
    for bs in (10, 1):
        d = w / f"rna_bs{bs}"
        for other in ("3.5.6", "4.0.0"):
            for mine, s in (("plus", "forward"), ("minus", "reverse")):
                a, b = d / f"deepToolsR.{mine}.bw", d / f"{other}.{s}.bw"
                if a.exists() and b.exists():
                    res.append({"check": f"RNA bs{bs} {s} (R split .{mine})", "vs": other,
                                **bw_diff(a, b)})
        a, b = d / "R_tworun.forward.bw", d / "deepToolsR.plus.bw"
        if a.exists():
            res.append({"check": f"RNA bs{bs} split vs deepToolsR two-run forward", "vs": "deepToolsR",
                        **bw_diff(b, a)})
    for other in ("3.5.6", "4.0.0"):
        d = w / "collapse_bs1"
        for mine, s in (("plus", "forward"), ("minus", "reverse")):
            a, b = d / f"deepToolsR_p8.{mine}.bw", d / f"{other}_p8.{s}.bw"
            if a.exists() and b.exists():
                res.append({"check": f"PRO-seq 3' ends bs1 {s} (R split .{mine})", "vs": other,
                            **bw_diff(a, b)})
        for group, label, scale in (
                ("fragments", "ATAC-seq fragments, deepToolsR x2 (deepTools counts both mates)", 2),
                ("chip_extend", "ChIP -e 200", 1), ("chip_blacklist", "ChIP blacklist RPKM", 1)):
            a, b = w / f"{group}_bs1" / "deepToolsR_p8.bw", w / f"{group}_bs1" / f"{other}_p8.bw"
            if a.exists() and b.exists():
                res.append({"check": f"{label} bs1 p8", "vs": other, **bw_diff(a, b, scale)})
    for size in STRANDED_SIZES:
        for other in ("3.5.6", "4.0.0"):
            b = w / f"matrix_stranded_{size}" / f"{other}_p8.gz"
            if b.exists():
                res.append({"check": f"computeMatrix stranded {size} p8 (rows matched by region)",
                            "vs": f"{other} rbind", **matrix_diff(
                                w / f"matrix_stranded_{size}" / "deepToolsR_p8.gz", b)})
    for size in MATRIX_SIZES:
        for other in ("3.5.6", "4.0.0"):
            b = w / f"matrix_{size}" / f"{other}_p8.gz"
            if b.exists():
                res.append({"check": f"computeMatrix {size} p8", "vs": other,
                            **matrix_diff(w / f"matrix_{size}" / "deepToolsR_p8.gz", b)})
    (w / "parity.json").write_text(json.dumps(res, indent=1))
    for r in res:
        print(json.dumps(r))


# ---------------------------------------------------------------- report
def display_version(info):
    """deepToolsR version as published, e.g. "bamCoverageR 0.10.1b0" -> "0.10.1-beta"."""
    v = info["tools"].get("deepToolsR", {}).get("bamCoverage", "").split()[-1:]
    if not v:
        return None
    return re.sub(r"b(\d+)$", lambda m: "-beta" if m.group(1) == "0" else f"-beta{m.group(1)}", v[0])


def cmd_report(args):
    import statistics
    from plot_results import mean_ci, plot_all
    w, out = Path(args.workdir).expanduser(), Path(args.out)
    recs = [json.loads(x) for x in (w / "runs.jsonl").read_text().splitlines()]
    # Published copies carry no local paths (the RNA data set is unpublished).
    (out / "runs.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "cmd"} for r in recs], indent=1))
    info = json.loads((w / "machine.json").read_text())
    for t in info["tools"].values():
        t.pop("path", None)
    (out / "machine.json").write_text(json.dumps(info, indent=1))
    if (w / "parity.json").exists():
        shutil.copy(w / "parity.json", out / "parity.json")
    rows, keys = [], []
    for r in recs:
        k = (r["group"], r["case"], r["threads"], r["tool"])
        if k not in keys:
            keys.append(k)
    for k in keys:
        rs = [r for r in recs if (r["group"], r["case"], r["threads"], r["tool"]) == k]
        ok = [r for r in rs if r["status"] == 0]
        failed = [str(r["status"]) for r in rs if r["status"] != 0]
        if not ok:
            rows.append({"group": k[0], "case": k[1], "threads": k[2], "tool": k[3], "n": 0,
                         "n_failed": len(failed), "status": ";".join(failed)})
            continue
        t = [r["wall_s"] for r in ok]
        m = [r["peak_rss_mb"] for r in ok]
        tm, tlo, thi = mean_ci(t)
        mm, mlo, mhi = mean_ci(m)
        f = [r["peak_footprint_mb"] for r in ok if r.get("peak_footprint_mb") is not None]
        fstats = {}
        if f:
            fm, flo, fhi = mean_ci(f)
            fstats = {"footprint_mean_mb": round(fm, 1), "footprint_ci95_lo_mb": round(flo, 1),
                      "footprint_ci95_hi_mb": round(fhi, 1),
                      "footprint_median_mb": statistics.median(f), "footprint_min_mb": min(f),
                      "footprint_max_mb": max(f)}
        rows.append({"group": k[0], "case": k[1], "threads": k[2], "tool": k[3], "n": len(ok),
                     "n_failed": len(failed), "status": ";".join(["ok"] + failed), **fstats, "wall_mean_s": round(tm, 3), "wall_ci95_lo_s": round(tlo, 3),
                     "wall_ci95_hi_s": round(thi, 3), "rss_mean_mb": round(mm, 1),
                     "rss_ci95_lo_mb": round(mlo, 1), "rss_ci95_hi_mb": round(mhi, 1),
                     "wall_median_s": statistics.median(t),
                     "wall_min_s": min(t), "wall_max_s": max(t),
                     "rss_median_mb": statistics.median(m), "rss_min_mb": min(m),
                     "rss_max_mb": max(m)})
    cols = ["group", "case", "threads", "tool", "n", "n_failed", "status", "wall_mean_s",
            "wall_ci95_lo_s", "wall_ci95_hi_s", "wall_median_s", "wall_min_s", "wall_max_s",
            "footprint_mean_mb", "footprint_ci95_lo_mb", "footprint_ci95_hi_mb",
            "footprint_median_mb", "footprint_min_mb", "footprint_max_mb", "rss_mean_mb",
            "rss_ci95_lo_mb", "rss_ci95_hi_mb", "rss_median_mb", "rss_min_mb", "rss_max_mb"]
    with (out / "summary.csv").open("w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            fh.write(",".join(str(r.get(c, "")) for c in cols) + "\n")
    with (out / "runs.csv").open("w") as fh:
        rc = ["group", "case", "threads", "tool", "rep", "wall_s", "peak_footprint_mb", "peak_rss_mb",
              "status"]
        fh.write(",".join(rc) + "\n")
        for r in recs:
            fh.write(",".join("" if r.get(c) is None else str(r[c]) for c in rc) + "\n")
    plot_all(recs, out / "figures", display_version(info))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--chip-bam", required=True)
    r.add_argument("--rna-bam", required=True)
    r.add_argument("--chip-cram-ref", help="the ChIP reads as CRAM encoded against --reference-fasta "
                   "(its @SQ UR: tags must point at that FASTA)")
    r.add_argument("--chip-cram-noref", help="the ChIP reads as CRAM with embedded reference")
    r.add_argument("--reference-fasta", help="indexed FASTA of --chip-cram-ref (deepToolsR --referenceFasta)")
    r.add_argument("--proseq-bam", help="PRO-seq BAM for the collapse group "
                   "(ENCODE ENCFF734UYU)")
    r.add_argument("--atac-bam", help="paired-end ATAC-seq BAM for the fragments group "
                   "(ENCODE ENCFF724QHH)")
    r.add_argument("--blacklist", help="blacklist BED for the chip_blacklist group "
                   "(ENCODE GRCh38 ENCFF356LFX)")
    r.add_argument("--regions",
                   help="gene BED; nested random subsets are written beside it")
    r.add_argument("--matrix-bigwigs", nargs=4, metavar="BW",
                   help="4 plus-strand bigWigs for computeMatrix (the first is the 1-sample input)")
    r.add_argument("--matrix-bigwigs-minus", nargs=4, metavar="BW",
                   help="the 4 matching minus-strand bigWigs (stranded computeMatrix)")
    r.add_argument("--seed", type=int, default=20260930, help="gene-subset seed")
    r.add_argument("--workdir", required=True)
    r.add_argument("--r-bin", help="directory holding bamCoverageR etc.")
    r.add_argument("--v356-bin", help="directory holding deepTools 3.5.6 executables")
    r.add_argument("--v400-bin", help="directory holding deepTools 4.0.0 executables")
    r.add_argument("--tools", nargs="+", choices=TOOLS, default=list(TOOLS))
    r.add_argument("--idle-cpu", type=float, default=15.0,
                   help="system CPU %% below which a run may start (default 15)")
    r.add_argument("--no-wait", action="store_true",
                   help="skip the idle gate (smoke tests only; timings are not valid)")
    r.add_argument("--reps", type=int, default=3)
    r.add_argument("--timeout", type=float, default=1800, help="seconds per run (all steps)")
    r.add_argument("--only", nargs="*", choices=list(GROUP_NAMES))
    p = sub.add_parser("parity")
    p.add_argument("--workdir", required=True)
    q = sub.add_parser("report")
    q.add_argument("--workdir", required=True)
    q.add_argument("--out", default=str(Path(__file__).parent))
    a = ap.parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache/matplotlib"))
    {"run": cmd_run, "parity": cmd_parity, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
