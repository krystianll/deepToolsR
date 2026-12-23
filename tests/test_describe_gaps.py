"""Describe reports each per-target error the plot raises, naming its option."""

import pytest

from deeptoolsr import plotMatrix
from deeptoolsr.describe import describe
from deeptoolsr.prepare import OptionError
from tests.helpers.describe_matrix import write_describe_matrix


@pytest.fixture
def plain(tmp_path):
    """Three samples ('Sample A', 'Sample A', 'Sample B'), two groups."""
    return write_describe_matrix(tmp_path / 'plain.gz')


@pytest.fixture
def mixed(tmp_path):
    return write_describe_matrix(tmp_path / 'mixed.gz', mixed=True)


def _plot(command, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        plotMatrix.main([*command, '-o', str(tmp_path / 'plot.png')])
    return error.value.code, capsys.readouterr().err


# The message names the option and the offending value.
COLLECTED = [
    (['--profile', '--yMax', '9=5'], 'assignment_out_of_range', '--yMax',
     'sample set', 9, '9'),
    (['--profile', '--yMin', '4=0'], 'assignment_out_of_range', '--yMin',
     'sample set', 4, '4'),
    (['--heatmap', '--zMin', '0', '--zMax', '1', '--zMid', '1=5'],
     'zmid_out_of_range', '--zMid', 'sample set', 1, '5'),
    (['--heatmap', '--colorMap', '2=notacolormap'], 'unknown_colour_map',
     '--colorMap', 'sample set', 2, 'notacolormap'),
    (['--heatmap', '--colorList', 'red,zzz'], 'unknown_colour',
     '--colorList', 'sample set', 1, 'zzz'),
    (['--profile', '--colorsPerSample', 'red', 'notacolor'],
     'unknown_colour', '--colorsPerSample', 'series', 2, 'notacolor'),
    (['--profile', '--samplesLabel', '5=x'], 'assignment_out_of_range',
     '--samplesLabel', 'sample', 5, '5'),
    (['--profile', '--samplesLabel', 'a', 'b'], 'label_count',
     '--samplesLabel', 'sample', None, '2'),
    (['--profile', '--regionsLabel', 'a', 'b', 'c', 'd', 'e'], 'label_count',
     '--regionsLabel', 'region group', None, '5'),
]


@pytest.mark.parametrize('extra, code, option, target, slot, value',
                         COLLECTED)
def test_describe_collects_what_the_plot_rejects(
        plain, tmp_path, capsys, extra, code, option, target, slot, value):
    command = ['-m', plain, *extra]
    problem, = describe('plotMatrixR', command)['problems']
    assert (problem['code'], problem['severity'], problem['option'],
            problem['target'], problem['slot']) == (
        code, 'error', option, target, slot)
    assert option in problem['message'] and value in problem['message']
    status, err = _plot(command, tmp_path, capsys)
    assert (status, err) == (2, problem['message'] + '\n')


def test_unknown_colour_map_keeps_the_automatic_scale(plain):
    record = describe('plotMatrixR', ['-m', plain, '--heatmap',
                                      '--colorMap', 'notacolormap'])
    assert record['problems'][0]['code'] == 'unknown_colour_map'
    assert record['colorbars']


def test_bad_region_labels_leave_the_group_names(plain):
    record = describe('plotMatrixR', ['-m', plain, '--profile',
                                      '--regionsLabel', 'a', 'b', 'c'])
    problem = record['problems'][0]
    assert (problem['code'], problem['option']) == ('label_count', '--regionsLabel')
    assert describe('plotMatrixR', ['-m', plain, '--profile'])[
        'groups'] == record['groups']


def test_zmid_with_auto_limits_is_still_checked_with_values(plain):
    record = describe('plotMatrixR', ['-m', plain, '--heatmap',
                                      '--zMid', '1000'])
    assert record['problems'] == []


@pytest.mark.parametrize('extra, option', [
    (['--yMax', 'abc'], '--yMax'),
    (['--cellWidth', '5', '--profileHeight', '5',
      '--profileAspectRatio', '2'], '--profileHeight'),
])
def test_parse_errors_name_their_option(plain, extra, option):
    with pytest.raises(OptionError) as error:
        describe('plotMatrixR', ['-m', plain, '--profile', *extra])
    assert error.value.option == option


def test_geometry_clash_message_is_a_sentence(mixed, tmp_path, capsys):
    command = ['-m', mixed, '--profile', '--arrangeSamples', '1,3', '2']
    problem = describe('plotMatrixR', command)['problems'][0]
    assert problem['code'] == 'geometry_clash'
    for part in ('sample set 1', 'Sample A', 'Sample B', 'reference-point', 'scale-regions'):
        assert part in problem['message']
    status, _ = _plot(command, tmp_path, capsys)
    assert status == 'Error: ' + problem['message']


def test_merged_region_labels_of_the_wrong_count_name_the_option(
        plain, tmp_path, capsys):
    command = ['-m', plain, '--profile', '--sameGroupLabels', 'merge',
               '--regionsLabel', 'a', 'b', 'c']
    with pytest.raises(OptionError) as error:
        describe('plotMatrixR', command)
    assert (error.value.code, error.value.option) == (
        'label_count', '--regionsLabel')
    assert _plot(command, tmp_path, capsys) == (2, str(error.value) + '\n')


def test_small_group_warning_with_too_few_region_labels(tmp_path):
    """The warning names the group as the resolved labels do."""
    import json
    import numpy as np
    from deeptoolsr import _compute_matrix_io
    rows = 1001
    regions = [['chr1', [(i * 20, i * 20 + 10)], f'region{i}', i, '+', '0']
               for i in range(rows)]
    header = {
        'sample_labels': ['Sample A'], 'sample_boundaries': [0, 2],
        'group_labels': ['GENE1', 'GENE2'],
        'group_boundaries': [0, rows - 1, rows],
        'bin size': [1], 'upstream': [1], 'body': [0], 'downstream': [1],
        'unscaled 5 prime': [0], 'unscaled 3 prime': [0], 'ref point': ['TSS'],
        'min threshold': None, 'max threshold': None, 'sort regions': 'no',
        'sort using': 'mean', 'proc number': 1}
    path = str(tmp_path / 'small.gz')
    _compute_matrix_io.write_matrix(
        path, json.dumps(header), regions,
        np.ones((rows, 2), dtype=np.float32), 1)
    record = describe('plotProfileR', ['-m', path, '--filterNans', 'any_bin',
                                       '--regionsLabel', 'a'], force_load=True)
    assert 'label_count' in [item['code'] for item in record['problems']]
    assert any("'GENE2'" in message and 'too small' in message
               for message in record['warnings'])
