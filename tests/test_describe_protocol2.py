"""Describe protocol 2: sample sets, the per-target option table, problems."""

import json

import pytest

from deeptoolsr import plotMatrix
from deeptoolsr.describe import describe, describe_cli
from deeptoolsr.session import PlotSession
from tests.helpers.describe_matrix import write_describe_matrix


@pytest.fixture
def mixed(tmp_path):
    return write_describe_matrix(tmp_path / 'mixed.gz', mixed=True)


@pytest.fixture
def plain(tmp_path):
    return write_describe_matrix(tmp_path / 'plain.gz')


def _texts(record, index):
    return record['sample_sets'][index - 1]['texts']


def test_sample_sets_list_samples_geometry_and_texts(mixed):
    record = describe('plotMatrixR', ['-m', mixed, '--profile',
                                      '--arrangeSamples', '1,2', '3'])
    assert record['protocol'] == 2
    first, second = record['sample_sets']
    assert (first['index'], first['samples'], first['groups']) == (
        1, [1, 2], None)
    assert first['geometry'] == {
        'mode': 'reference-point', 'reference_point': 'TSS', 'upstream': 1,
        'downstream': 1, 'body': 0, 'unscaled_5_prime': 0,
        'unscaled_3_prime': 0, 'bin_size': 1, 'bin_count': 2}
    assert second['geometry']['mode'] == 'scale-regions'
    assert second['geometry']['bin_count'] == 4
    # Duplicate sample labels stay distinct by index.
    assert first['texts']['subplot_title'] == {
        'auto': 'Sample A, Sample A', 'value': 'Sample A, Sample A'}
    assert first['texts']['x_axis_label']['value'] == 'distance from TSS'
    assert first['texts']['reference_label']['value'] == 'TSS'
    assert first['texts']['start_label'] == {'auto': None, 'value': None}
    assert second['texts']['x_axis_label']['value'] == 'gene distance'
    assert second['texts']['reference_label'] == {'auto': None,
                                                  'value': None}
    assert second['texts']['start_label'] == {'auto': 'TSS', 'value': 'TSS'}
    assert second['texts']['end_label'] == {'auto': 'TES', 'value': 'TES'}


def test_override_keeps_its_automatic_value(mixed):
    record = describe('plotMatrixR', [
        '-m', mixed, '--heatmap', '--arrangeSamples', '1,2', '3',
        '--sampleSetLabels', '2=Treated', '--endLabel', 'stop',
        '--heatmapYAxisLabel', 'regions'])
    assert _texts(record, 1)['subplot_title'] == {
        'auto': 'Sample A, Sample A', 'value': 'Sample A, Sample A'}
    assert _texts(record, 2)['subplot_title'] == {
        'auto': 'Sample B', 'value': 'Treated'}
    assert _texts(record, 2)['end_label'] == {'auto': 'TES', 'value': 'stop'}
    assert _texts(record, 1)['heatmap_y_axis_label'] == {
        'auto': '', 'value': 'regions'}


def test_groups_as_sample_sets_counts_promoted_panels(plain):
    record = describe('plotMatrixR', [
        '-m', plain, '--profile', '--perGroup', '--groupsAsSampleSets',
        '--sampleSetLabels', '2=Second'])
    sets = record['sample_sets']
    assert [item['groups'] for item in sets] == [[1], [2]]
    assert [item['samples'] for item in sets] == [[1, 2, 3], [1, 2, 3]]
    assert _texts(record, 1)['subplot_title']['value'] == 'GENE1'
    assert _texts(record, 2)['subplot_title'] == {'auto': 'GENE2',
                                                  'value': 'Second'}
    assert record['problems'] == []


def test_per_group_makes_one_sample_set(plain):
    record = describe('plotProfileR', ['-m', plain, '--perGroup'])
    assert [item['samples'] for item in record['sample_sets']] == [[1, 2, 3]]
    assert record['sample_sets'][0]['groups'] is None


def test_geometry_clash_is_a_problem_and_other_sets_are_described(mixed):
    command = ['-m', mixed, '--profile', '--arrangeSamples', '1,3', '2']
    record = describe('plotMatrixR', command)
    clash, other = record['sample_sets']
    assert clash['geometry'] is None and clash['samples'] == [1, 3]
    assert other['geometry']['mode'] == 'reference-point'
    problem, = record['problems']
    assert problem['code'] == 'geometry_clash'
    assert (problem['severity'], problem['target'], problem['slot'],
            problem['samples']) == ('error', 'sample set', 1, [1, 3])
    assert problem['message'].startswith(
        'Samples in sample set 1 cannot share a panel')
    assert record['warnings'] == []


def test_plot_still_raises_the_geometry_clash(mixed, tmp_path):
    with pytest.raises(SystemExit) as error:
        plotMatrix.main(['-m', mixed, '--profile', '--arrangeSamples',
                         '1,3', '2', '-o', str(tmp_path / 'plot.png')])
    assert str(error.value.code).startswith(
        'Error: Samples in sample set 1 cannot share a panel')


def test_out_of_range_assignment_is_a_problem_with_a_fallback(plain):
    record = describe('plotMatrixR', [
        '-m', plain, '--heatmap', '--arrangeSamples', '1,2', '3',
        '--colorMap', '1-3=viridis', '--sampleSetLabels', '5=x', 'Kept'])
    problems = record['problems']
    assert [(item['code'], item['option'], item['target'], item['slot'])
            for item in problems] == [
        ('assignment_out_of_range', '--sampleSetLabels', 'sample set', 5),
        ('assignment_out_of_range', '--colorMap', 'sample set', 3)]
    assert '--colorMap' in problems[1]['message']
    assert 'sample set 3' in problems[1]['message']
    assert [_texts(record, index)['subplot_title']['value']
            for index in (1, 2)] == ['Kept', 'Kept']


def test_plot_still_raises_the_out_of_range_assignment(plain, tmp_path,
                                                       capsys):
    with pytest.raises(SystemExit) as error:
        plotMatrix.main(['-m', plain, '--profile', '--sampleSetLabels',
                         '5=x', '-o', str(tmp_path / 'plot.png')])
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert '--sampleSetLabels' in err and 'sample set 5' in err


def test_describe_cli_prints_problems_and_exits_zero(mixed, capsys):
    describe_cli('plotMatrixR', ['-m', mixed, '--profile',
                                 '--arrangeSamples', '1,3', '2'])
    out, err = capsys.readouterr()
    assert err == ''
    assert json.loads(out)['problems'][0]['code'] == 'geometry_clash'


def test_record_round_trips_through_json(mixed):
    record = describe('plotMatrixR', ['-m', mixed, '--profile',
                                      '--arrangeSamples', '1,3', '2'])
    assert json.loads(json.dumps(record)) == record
    assert set(record['options'][0]) == {'option', 'counts', 'recycles',
                                         'assignments'}


def test_warnings_appear_as_warning_problems(plain):
    record = describe('plotMatrixR', ['-m', plain, '--profile',
                                      '--groupsAsSampleSets'])
    assert record['warnings']
    assert [item['message'] for item in record['problems']
            if item['severity'] == 'warning'] == record['warnings']


def test_session_mode_prints_nothing(mixed, capfd):
    with PlotSession(cache_bytes=0) as session:
        record = session.describe(['plotMatrixR', '-m', mixed, '--profile',
                                   '--arrangeSamples', '1,3', '2',
                                   '--groupsAsSampleSets',
                                   '--sampleSetLabels', '9=x'])
    assert len(record['problems']) == 3
    assert capfd.readouterr() == ('', '')
