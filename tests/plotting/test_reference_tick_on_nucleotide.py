"""Reference-point ticks sit on the reference nucleotide's bin.

computeMatrix opens the downstream bins with the TSS nucleotide and closes
the upstream bins with the TES nucleotide, so the TSS tick sits on the first
downstream bin and the TES tick on the last upstream bin, as scale-regions
places its TSS and TES ticks. The header's reference point decides, never
the label.
"""

import csv
import json

import numpy as np
import pytest

from deeptoolsr import _compute_matrix_io, plotHeatmap, plotProfile
from tests.helpers.drawn_figure import drawn_figure


def _write(path, references, upstream=10, downstream=20, bin_size=1):
    count, bins = len(references), (upstream + downstream) // bin_size
    header = {
        'sample_labels': [f'Sample {index}' for index in range(count)],
        'sample_boundaries': [index * bins for index in range(count + 1)],
        'group_labels': ['GENE1'], 'group_boundaries': [0, 4],
        'bin size': [bin_size] * count, 'upstream': [upstream] * count,
        'body': [0] * count, 'downstream': [downstream] * count,
        'unscaled 5 prime': [0] * count, 'unscaled 3 prime': [0] * count,
        'ref point': list(references), 'min threshold': None,
        'max threshold': None, 'sort regions': 'no', 'sort using': 'mean',
        'proc number': 1}
    regions = [['chr1', [(i * 100, i * 100 + 50)], f'region{i}', i, '+', '0']
               for i in range(4)]
    values = np.random.default_rng(3).random((4, count * bins)).astype(np.float32)
    _compute_matrix_io.write_matrix(
        str(path), json.dumps(header), regions, values, 1)
    return str(path)


# (reference points, upstream, downstream, bin size, label) -> each panel's
# breakpoint bins and labels in the exported profile table.
@pytest.mark.parametrize('references, upstream, downstream, bin_size, label, expected', [
    pytest.param(['TSS'], 10, 20, 1, 'here', [([0, 10, 29], ['-10', 'here', '20'])],
                 id='tss_on_first_downstream_bin'),
    pytest.param(['TES'], 10, 20, 1, 'here', [([0, 9, 29], ['-10', 'here', '20'])],
                 id='tes_on_last_upstream_bin'),
    pytest.param(['TSS'], 100, 200, 10, 'here', [([0, 10, 29], ['-100', 'here', '200'])],
                 id='tss_wide_bins'),
    pytest.param(['TES'], 100, 200, 10, 'here', [([0, 9, 29], ['-100', 'here', '200'])],
                 id='tes_wide_bins'),
    pytest.param(['center'], 10, 20, 1, 'here', [([0, 9.5, 29], ['-10', 'here', '20'])],
                 id='centre_keeps_the_edge'),
    pytest.param(['PAS'], 10, 20, 1, 'here', [([0, 9.5, 29], ['-10', 'here', '20'])],
                 id='unknown_reference_keeps_the_edge'),
    pytest.param([None], 10, 20, 1, 'here', [([0, 9.5, 29], ['-10', None, '20'])],
                 id='no_reference_keeps_the_edge'),
    pytest.param(['TES'], 10, 20, 1, 'PAS', [([0, 9, 29], ['-10', 'PAS', '20'])],
                 id='label_does_not_decide_the_side'),
    pytest.param(['TSS'], 10, 0, 1, 'here', [([0, 9.5], ['-10', 'here'])],
                 id='missing_downstream_keeps_the_edge'),
    pytest.param(['TES'], 0, 20, 1, 'here', [([0, 19], ['here', '20'])],
                 id='missing_upstream_keeps_the_edge'),
    pytest.param(['TSS'], 1, 1, 1, 'here', [([0, 1], ['-1', 'here'])],
                 id='tss_outer_tick_gives_way'),
    pytest.param(['TES'], 1, 1, 1, 'here', [([0, 1], ['here', '1'])],
                 id='tes_outer_tick_gives_way'),
    pytest.param(['TSS', 'TES'], 10, 20, 1, 'here',
                 [([0, 10, 29], ['-10', 'here', '20']), ([0, 9, 29], ['-10', 'here', '20'])],
                 id='each_sample_uses_its_own_reference'),
])
def test_profile_table_records_the_reference_tick(
        tmp_path, references, upstream, downstream, bin_size, label, expected):
    matrix = _write(tmp_path / 'matrix.gz', references, upstream, downstream, bin_size)
    table = tmp_path / 'profile.tsv'
    plotProfile.main(['-m', matrix, '--refPointLabel', label,
                      '-o', str(tmp_path / 'plot.png'),
                      '--outFileNameData', str(table)])
    with open(table, newline='', encoding='utf-8') as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    assert [(json.loads(row['breakpoint_bins']), json.loads(row['breakpoint_labels']))
            for row in rows] == expected


def test_heatmap_tick_matches_the_profile_tick(tmp_path, monkeypatch):
    matrix = _write(tmp_path / 'matrix.gz', ['TES'])
    figure = drawn_figure(monkeypatch, plotHeatmap.main, [
        '-m', matrix, '--sortRegions', 'no', '--dpi', '50',
        '-o', str(tmp_path / 'plot.png')])
    axes = {axis.get_gid(): axis for axis in figure.axes if axis.get_gid()}
    profile = next(axis for gid, axis in axes.items()
                   if gid.endswith('/profile'))
    block = next(axis for gid, axis in axes.items() if '/block/' in gid)
    # Heatmap pixel i spans [i, i + 1]; the profile knot i sits at i.
    assert list(block.get_xticks()) == [
        value + .5 for value in profile.get_xticks()]
    assert 9.5 in list(block.get_xticks())
