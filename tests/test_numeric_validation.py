import numpy as np
import argparse
import math
from pathlib import Path

import pytest

from deeptoolsr import numeric_validation as nv
from deeptoolsr.describe import describe
from deeptoolsr.matrix import OwnedMatrix


MATRIX = Path(__file__).parent / "test_data" / "computeMatrixOperations.mat.gz"


@pytest.mark.parametrize("value", ["nan", "NaN", "inf", "+inf", "-inf", "1e9999"])
def test_finite_float_rejects_nonfinite_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        nv.finite_float(value)


@pytest.mark.parametrize("value", ["1e-9999", "-1e-9999"])
def test_finite_float_rejects_silent_double_underflow(value):
    with pytest.raises(argparse.ArgumentTypeError):
        nv.finite_float(value)


@pytest.mark.parametrize("value", ["3.5e38", "1e-50", "-3.5e38"])
def test_float32_scalar_rejects_overflow_and_underflow(value):
    with pytest.raises(argparse.ArgumentTypeError):
        nv.float32_finite(value)


@pytest.mark.parametrize("value", ["5.5", "5e0", "nan", "inf", str(1 << 80)])
def test_positive_int_rejects_fractional_nonfinite_and_overflow_values(value):
    with pytest.raises(argparse.ArgumentTypeError):
        nv.positive_int(value)


def test_directional_infinities_are_only_valid_for_open_filter_side():
    assert nv.lower_bound_float("-inf") == -math.inf
    assert nv.upper_bound_float("inf") == math.inf
    with pytest.raises(argparse.ArgumentTypeError):
        nv.lower_bound_float("inf")
    with pytest.raises(argparse.ArgumentTypeError):
        nv.upper_bound_float("-inf")


@pytest.mark.parametrize("value", ["-2", "0", "13"])
def test_compression_level_rejects_values_outside_minus_one_or_one_to_twelve(value):
    with pytest.raises(argparse.ArgumentTypeError):
        nv.compression_level(value)


@pytest.mark.parametrize("value,expected", [("-1", -1), ("1", 1), ("12", 12)])
def test_compression_level_accepts_supported_values(value, expected):
    assert nv.compression_level(value) == expected


@pytest.mark.parametrize("extra", [
    ["--binSize", "5.5"],
    ["--binSize", "0"],
    ["--scale", "nan"],
    ["--minThreshold", "inf"],
    ["--maxThreshold", "-inf"],
])
def test_compute_matrix_rejects_invalid_numeric_arguments(tmp_path, extra):
    from deeptoolsr import computeMatrix
    args = [
        "reference-point", "-R", "regions.bed", "-S", "signal.bw",
        "-o", str(tmp_path / "out.gz"),
    ] + extra
    with pytest.raises(SystemExit):
        computeMatrix.process_args(args)


def test_compute_matrix_rejects_inverted_thresholds(tmp_path):
    from deeptoolsr import computeMatrix
    with pytest.raises(SystemExit):
        computeMatrix.process_args([
            "reference-point", "-R", "regions.bed", "-S", "signal.bw",
            "-o", str(tmp_path / "out.gz"),
            "--minThreshold", "2", "--maxThreshold", "1"])


@pytest.mark.parametrize("args", [
    ["filterValues", "-m", "in.gz", "-o", "out.gz", "--min", "nan"],
    ["filterValues", "-m", "in.gz", "-o", "out.gz", "--max", "-inf"],
    ["filterValues", "-m", "in.gz", "-o", "out.gz", "--min", "2", "--max", "1"],
    ["transform", "-m", "in.gz", "-o", "out.gz", "--add", "inf"],
    ["transform", "-m", "in.gz", "-o", "out.gz", "--scale", "nan"],
    ["transform", "-m", "in.gz", "-o", "out.gz", "--pseudocount", "inf"],
])
def test_matrix_operations_reject_invalid_numeric_arguments(tmp_path, args):
    from deeptoolsr import computeMatrixOperations
    mapped = [str(tmp_path / value) if value in ("in.gz", "out.gz") else value
              for value in args]
    with pytest.raises(SystemExit):
        computeMatrixOperations.main(mapped)


@pytest.mark.parametrize("module_name,extra", [
    ("plotProfile", ["--dpi", "0"]),
    ("plotProfile", ["--profileWidth", "nan"]),
    ("plotProfile", ["--pseudocount", "inf"]),
    ("plotProfile", ["--yMin", "nan"]),
    ("plotHeatmap", ["--dpi", "0"]),
    ("plotHeatmap", ["--heatmapWidth", "inf"]),
    ("plotHeatmap", ["--zMin", "1-2=nan"]),
    ("plotHeatmap", ["--zMax", "-inf"]),
])
def test_plot_commands_reject_invalid_numeric_arguments(
        tmp_path, module_name, extra):
    from deeptoolsr import plotHeatmap, plotProfile
    module = plotHeatmap if module_name == "plotHeatmap" else plotProfile
    args = extra + ["-m", str(MATRIX), "-o", str(tmp_path / "out.pdf")]
    with pytest.raises(SystemExit):
        module.parse_arguments().parse_args(args)


@pytest.mark.parametrize("module_name,extra,message", [
    ("plotProfile", ["--yMin", "0", "3", "--yMax", "1"], "pair 2 (3, 1)"),
    ("plotProfile", ["--yMin", "0", "10", "--yMax", "5", "20", "30"],
     "pair 4 (10, 5)"),
    ("plotHeatmap", ["--zMin", "0", "10", "--zMax", "5", "20", "30"],
     "pair 4 (10, 5)"),
    ("plotHeatmap", ["--zMin", "1", "--zMax", "1"], "pair 1 (1, 1)"),
    ("plotHeatmap", ["--zMin", "2", "--zMax", "1"], "pair 1 (2, 1)"),
])
def test_plots_reject_contradictory_recycled_limits(
        tmp_path, capsys, module_name, extra, message):
    # computeMatrixOperations.mat.gz has four samples: four profile panels
    # and four heatmap colour scales.
    from deeptoolsr import plotHeatmap, plotProfile
    module = plotHeatmap if module_name == "plotHeatmap" else plotProfile
    output = tmp_path / "out.png"
    with pytest.raises(SystemExit):
        module.main(["-m", str(MATRIX), "-o", str(output)] + extra)
    assert message in capsys.readouterr().err
    assert not output.exists()


# From general audit regressions.

def _one_bin_matrix(path, samples):
    data = np.column_stack(samples).astype(np.float32)
    rows, count = data.shape[0], len(samples)
    regions = [['chr1', [(i * 10, i * 10 + 5)], f'r{i}', 0, '+', '0'] for i in range(rows)]
    parameters = {
        'upstream': [0] * count, 'downstream': [0] * count, 'body': [1] * count,
        'unscaled 5 prime': [0] * count, 'unscaled 3 prime': [0] * count,
        'ref point': [None] * count, 'bin size': [1] * count, 'sort regions': 'keep',
        'sort using': 'mean', 'min threshold': None, 'max threshold': None,
        'sample_labels': [f's{i}' for i in range(count)], 'group_labels': ['g'],
        'sample_boundaries': list(range(count + 1)), 'group_boundaries': [0, rows]}
    OwnedMatrix.from_compute(parameters, data, regions).save(str(path), compressed=True,
                                                             threads=1)


_SPIKE = np.zeros(1000)
_SPIKE[0] = 10  # min 0, both automatic percentiles 0, max 10
_HALVES = np.repeat([0.0, 1.0], 500)
# min 0, automatic percentiles 1 and 3, max 5
_STEPS = np.concatenate([[0], np.ones(499), np.full(499, 3), [5]])


@pytest.mark.parametrize('samples,flags,expected', [
    pytest.param([_SPIKE], [], [[0, 10]], id='flat_percentiles_use_data_range'),
    pytest.param([np.ones(1000)], [], [[0.95, 1.05]], id='constant_is_padded'),
    pytest.param([np.full(1000, np.nan)], [], [[0, 1]], id='all_missing'),
    pytest.param([_HALVES], ['--zMin', '10'], [[10, 10.5]], id='explicit_low_kept'),
    pytest.param([_HALVES], ['--zMax', '-10'], [[-10.5, -10]], id='explicit_high_kept'),
    pytest.param([_STEPS, _STEPS], ['--zMin', 'auto', '2', '--zMax', '4', 'auto'],
                 [[1, 4], [2, 3]], id='mixed_pairs'),
])
def test_color_range_fallbacks_preserve_explicit_bounds(tmp_path, samples, flags, expected):
    path = tmp_path / 'matrix.gz'
    _one_bin_matrix(path, samples)
    record = describe('plotHeatmapR', ['-m', str(path), *flags], force_load=True)
    observed = [bar['z_range']['value'] for bar in record['colorbars']]
    np.testing.assert_allclose(observed, expected)
