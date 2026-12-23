"""describe predicts value-dependent groups from the header alone."""


import numpy as np
import pytest

from deeptoolsr.describe import describe
from deeptoolsr.prepare import DataError
from tests.helpers.describe_matrix import write_three_group_matrix


@pytest.fixture
def matrix(tmp_path):
    rng = np.random.default_rng(7)
    # Three well-separated levels, so every cluster and quantile has rows.
    levels = np.repeat([0.0, 10.0, 20.0], 10)[:, None]
    return write_three_group_matrix(tmp_path / 'm.gz', levels + rng.random((30, 4)))


def _without_values(record):
    record = dict(record, values_read=None)
    record['groups'] = [dict(group, regions=None)
                        for group in record['groups']]
    record['colorbars'] = [dict(bar, z_range=None)
                           for bar in record['colorbars']]
    record['series'] = [dict(item, pseudocount=None)
                        for item in record['series']]
    if record['y_limits'] is not None:
        record['y_limits'] = [
            dict(group, data_range=None, auto=None, per_panel=[
                dict(entry, auto=None, value=None)
                for entry in group['per_panel']])
            for group in record['y_limits']]
    return record


CASES = {
    'kmeans': ['plotHeatmapR', '--kmeans', '3'],
    'hclust': ['plotHeatmapR', '--hclust', '3'],
    'kmeans_profile': ['plotProfileR', '--kmeans', '2'],
    'quantiles': ['plotHeatmapR', '--quantileSortedRegions', '3'],
    'quantiles_profile': ['plotProfileR', '--quantileSortedRegions', '2'],
    'merge_quantiles': ['plotHeatmapR', '--sameGroupLabels', 'merge',
                        '--regionsLabel', 'A', 'B', 'A', 'B',
                        '--quantileSortedRegions', '4'],
    'merge': ['plotProfileR', '--sameGroupLabels', 'merge',
              '--regionsLabel', 'A', 'B', 'A'],
    'merge_kmeans': ['plotHeatmapR', '--kmeans', '3', '--sameGroupLabels',
                     'merge', '--regionsLabel', 'X', 'Y', 'X'],
    'filter': ['plotHeatmapR', '--filterNans', 'any_bin'],
    'arrange_clusters': ['plotHeatmapR', '--kmeans', '3',
                         '--arrangeGroups', '3', '1'],
    'arrange_named': ['plotHeatmapR', '--kmeans', '3', '--regionsLabel',
                      '2=middle', '--arrangeGroups', 'middle', 'cluster_1'],
    'arrange_quantiles': ['plotHeatmapR', '--quantileSortedRegions', '3',
                          '--arrangeGroups', 'GENE1_Q3', '1'],
    'arrange_merge': ['plotProfileR', '--sameGroupLabels', 'merge',
                      '--regionsLabel', 'A', 'B', 'A', '--arrangeGroups',
                      '2'],
    'relabel_clusters': ['plotHeatmapR', '--kmeans', '3', '--regionsLabel',
                         '1=low', '3=high', '--sortRegions', 'ascend'],
    'relabel_quantiles': ['plotHeatmapR', '--quantileSortedRegions', '2',
                          '--regionsLabel', '1=first'],
}


@pytest.mark.parametrize('name', CASES)
def test_header_only_record_equals_loaded(name, matrix):
    tool, *options = CASES[name]
    header_only = describe(tool, ['-m', matrix, *options])
    loaded = describe(tool, ['-m', matrix, *options], force_load=True)
    assert header_only['values_read'] is False
    assert all(bar['z_range'] is None for bar in header_only['colorbars'])
    assert loaded['values_read'] is True
    assert all(group['regions'] for group in loaded['groups'])
    assert _without_values(header_only) == _without_values(loaded)
    # Clustering and filtering decide the counts; merging and quantile
    # pooling only regroup the header's rows, so their counts are exact.
    counted = '--kmeans' not in options and '--hclust' not in options and (
        '--filterNans' not in options)
    assert [group['regions'] for group in header_only['groups']] == (
        [group['regions'] for group in loaded['groups']] if counted else
        [None] * len(loaded['groups']))


def test_plain_command_keeps_header_counts(matrix):
    record = describe('plotHeatmapR', ['-m', matrix])
    assert record['values_read'] is False
    assert [group['regions'] for group in record['groups']] == [10, 10, 10]


def test_empty_cluster_diverges_from_the_run(tmp_path):
    # Identical rows form one populated cluster; the header cannot know.
    path = write_three_group_matrix(tmp_path / 'flat.gz', np.ones((30, 4)))
    record = describe('plotHeatmapR', ['-m', path, '--kmeans', '3'])
    assert record['values_read'] is False
    assert [group['key'] for group in record['groups']] == [
        'cluster_1', 'cluster_2', 'cluster_3']


def test_empty_cluster_is_dropped_when_loaded(tmp_path):
    path = write_three_group_matrix(tmp_path / 'flat.gz', np.ones((30, 4)))
    record = describe('plotHeatmapR', ['-m', path, '--kmeans', '3'],
                      force_load=True)
    assert len(record['groups']) < 3


def test_quantiles_beyond_regions_fail_header_only(matrix):
    with pytest.raises(DataError, match='bigger than the number of regions'):
        describe('plotHeatmapR', ['-m', matrix,
                                  '--quantileSortedRegions', '31'])


def test_out_of_range_numbering_is_reported_header_only(matrix):
    record = describe('plotHeatmapR', ['-m', matrix, '--kmeans', '2',
                                       '--regionsLabel', '3=extra'])
    assert record['values_read'] is False
    assert record['problems']
    assert [group['label'] for group in record['groups']] == [
        'cluster_1', 'cluster_2']


def test_merge_counts_are_exact_without_filtering(matrix):
    merge = ['--sameGroupLabels', 'merge', '--regionsLabel', 'A', 'B', 'A']
    record = describe('plotProfileR', ['-m', matrix, *merge])
    assert record['values_read'] is False
    assert [group['regions'] for group in record['groups']] == [20, 10]
    filtered = describe('plotProfileR', ['-m', matrix, *merge,
                                         '--filterNans', 'any_bin'])
    assert [group['regions'] for group in filtered['groups']] == [None, None]


def test_unknown_counts_show_a_placeholder(matrix):
    record = describe('plotProfileR', ['-m', matrix, '--kmeans', '2',
                                       '--showRegionCounts'])
    assert record['values_read'] is False
    assert [group['label'] for group in record['groups']] == [
        'cluster_1 [n = ???]', 'cluster_2 [n = ???]']
    assert all(group['regions'] is None for group in record['groups'])
    known = describe('plotProfileR', ['-m', matrix, '--quantileSortedRegions',
                                      '3', '--showRegionCounts'])
    assert [group['label'] for group in known['groups']] == [
        'GENE1_Q1 [n = 10]', 'GENE1_Q2 [n = 10]', 'GENE1_Q3 [n = 10]']
