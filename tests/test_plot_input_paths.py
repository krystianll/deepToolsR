"""Plot CLI path errors retain their parser-facing form."""

import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize('tool', ('plotHeatmapR', 'plotProfileR'))
def test_missing_matrix_path_reports_parser_error(tool, tmp_path):
    missing = tmp_path / 'missing.gz'
    output = tmp_path / 'plot.png'
    result = subprocess.run([tool, '-m', str(missing), '-o', str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert result.stdout == ''
    assert '--matrixFile/-m' in result.stderr and str(missing) in result.stderr


@pytest.mark.parametrize('tool', ('plotHeatmapR', 'plotProfileR'))
def test_unwritable_plot_output_keeps_option_message(tool, tmp_path):
    matrix = Path(__file__).parent / 'test_heatmapper' / 'master.mat.gz'
    output = tmp_path / 'missing-directory' / 'plot.png'
    result = subprocess.run([tool, '-m', str(matrix), '-o', str(output)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert '--outFileName/-out/-o' in result.stderr and str(output) in result.stderr
