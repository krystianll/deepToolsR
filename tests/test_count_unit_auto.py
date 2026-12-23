"""bamCoverageR --countUnit auto: read for plain runs, fragment with -e/--collapse,
except unstranded --collapse 5prime/3prime (a fragment has no 5'/3' end there)."""

import json

import pytest

from deeptoolsr import bamCoverage, config, deeptoolsr_list_tools
from tests.helpers.count_unit import MAPQ, write_count_unit_bam

pytest.importorskip("pysam")

MODELS = {
    "plain": ([], "read"),
    "extend": (["-e", "60"], "fragment"),
    "5prime": (["--collapse", "5prime"], "read"),
    "3prime": (["--collapse", "3prime"], "read"),
    "center": (["--collapse", "center"], "fragment"),
    "stranded-5prime": (["--collapse", "5prime", "--strandedness", "forward"], "fragment"),
}
# Unstranded, a fragment has no 5'/3' end: counting fragments is refused.
NO_FRAGMENT_END = ("5prime", "3prime")


@pytest.fixture(scope="module")
def bam(tmp_path_factory):
    return write_count_unit_bam(tmp_path_factory.mktemp("count_unit") / "pairs.bam")


def outputs(tmp_path, bam, name, *options):
    out = tmp_path / name
    out.mkdir()
    bamCoverage.main(["-b", str(bam), "-o", str(out / "cov.bedgraph"), "-of", "bedgraph",
                      "-bs", "10", "--minMappingQuality", str(MAPQ), *options])
    return {p.name: p.read_bytes() for p in sorted(out.iterdir())}


@pytest.mark.parametrize("model,split", [*((model, False) for model in MODELS),
                                         ("extend", True)])
def test_auto_equals_resolved_unit(tmp_path, bam, model, split):
    flags, unit = MODELS[model]
    common = [*flags, "--normalizeUsing", "read-count"]
    if split:
        common += ["--strandedness", "reverse", "--filterRNAstrand", "split"]
    expected = outputs(tmp_path, bam, "explicit", *common, "--countUnit", unit)
    assert outputs(tmp_path, bam, "default", *common) == expected
    assert outputs(tmp_path, bam, "auto", *common, "--countUnit", "auto") == expected
    if model in NO_FRAGMENT_END:
        with pytest.raises(SystemExit, match="--countUnit fragment needs --strandedness"):
            outputs(tmp_path, bam, "other", *common, "--countUnit", "fragment")
        return
    other = "fragment" if unit == "read" else "read"
    assert outputs(tmp_path, bam, "other", *common, "--countUnit", other) != expected


def store(value):
    config.options_path().parent.mkdir(parents=True, exist_ok=True)
    config.options_path().write_text(json.dumps({"count_unit": value}))


@pytest.mark.parametrize("model", ["plain", "extend"])
@pytest.mark.parametrize("stored", ["auto", "read", "fragment"])
def test_stored_count_unit(tmp_path, bam, capsys, stored, model):
    flags, auto_unit = MODELS[model]
    deeptoolsr_list_tools.process_args(["options", "--countUnit", stored])
    assert "bamCoverageR count unit: {}".format(stored) in capsys.readouterr().out
    assert json.loads(config.options_path().read_text())["count_unit"] == stored
    unit = auto_unit if stored == "auto" else stored
    expected = outputs(tmp_path, bam, "explicit", *flags, "--countUnit", unit)
    assert outputs(tmp_path, bam, "stored", *flags) == expected
    for cli in ("read", "fragment", "auto"):
        want = auto_unit if cli == "auto" else cli
        assert (outputs(tmp_path, bam, "cli-" + cli, *flags, "--countUnit", cli)
                == outputs(tmp_path, bam, "ref-" + cli, *flags, "--countUnit", want))
    if stored == "fragment" and not flags:  # the refusal names the stored setting
        with pytest.raises(SystemExit, match="stored default .deeptoolsr options --countUnit fragment"):
            outputs(tmp_path, bam, "refused", "--collapse", "5prime")


def test_default_options_show_auto(capsys):
    deeptoolsr_list_tools.process_args(["options"])
    assert "bamCoverageR count unit: auto" in capsys.readouterr().out


@pytest.mark.parametrize("model", ["plain", "extend"])
def test_invalid_stored_count_unit_falls_back_to_auto(tmp_path, bam, capsys, model):
    flags, unit = MODELS[model]
    expected = outputs(tmp_path, bam, "explicit", *flags, "--countUnit", unit)
    store("pairs")
    capsys.readouterr()
    assert outputs(tmp_path, bam, "stored", *flags) == expected
    err = capsys.readouterr().err
    assert "count_unit" in err and "auto" in err
