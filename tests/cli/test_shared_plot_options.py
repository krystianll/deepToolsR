"""Shared plot destinations preserve each wrapper's public spelling."""

from pathlib import Path

import pytest

from deeptoolsr.prepare import OptionError, parse_command
from deeptoolsr.describe import describe

MATRIX = Path(__file__).parent.parent / 'test_heatmapper' / 'master.mat.gz'


@pytest.mark.parametrize('tool, flag', [
    ('plotHeatmapR', '--yMinSummaryPlot'),
    ('plotProfileR', '--yMin'),
])
def test_bad_y_min_names_the_invoked_spelling(tool, flag):
    with pytest.raises(OptionError, match=flag):
        parse_command(tool, ['-m', 'unused', flag, 'bad'], 'worker')


@pytest.mark.parametrize('flag', ['--yAxisLabel', '-y'])
def test_heatmap_y_label_aliases_share_one_destination(flag):
    record = describe('plotHeatmapR', ['-m', str(MATRIX), flag, 'signal'])
    texts = record['sample_sets'][0]['texts']
    assert texts['heatmap_y_axis_label']['value'] == 'signal'
    assert texts['y_axis_label']['value'] == ''
