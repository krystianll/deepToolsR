"""Describe reports the plot's colour limits only when it read values."""

import json

import numpy as np
import pytest

from deeptoolsr import _compute_matrix_io
from deeptoolsr import plotHeatmap
from deeptoolsr.session import Cancelled, PlotSession
from tests.helpers.drawn_figure import drawn_figure
from tests.helpers.hidden_samples import write_hidden_sample_matrix


def _write_matrix(path):
    values = (np.arange(8 * 4, dtype=np.float32).reshape(8, 4) / 4 + 0.5)
    regions = [['chr1', [(i * 20, i * 20 + 10)], f'region{i}', i, '+', '0']
               for i in range(8)]
    header = {
        'sample_labels': ['Sample A', 'Sample B'],
        'sample_boundaries': [0, 2, 4],
        'group_labels': ['Group A', 'Group B'],
        'group_boundaries': [0, 4, 8],
        'bin size': [1, 1], 'upstream': [1, 1], 'body': [0, 0],
        'downstream': [1, 1], 'unscaled 5 prime': [0, 0],
        'unscaled 3 prime': [0, 0], 'ref point': [None, None],
        'min threshold': None, 'max threshold': None,
        'sort regions': 'no', 'sort using': 'mean', 'proc number': 1,
    }
    _compute_matrix_io.write_matrix(
        str(path), json.dumps(header, separators=(',', ':')),
        regions, values, 1)
    return str(path)


@pytest.fixture
def matrix(tmp_path):
    return _write_matrix(tmp_path / 'values.gz')


def test_header_only_describe_reads_no_values(matrix):
    with PlotSession(cache_bytes=0) as session:
        record = session.describe(['plotHeatmapR', '-m', matrix])
    assert record['values_read'] is False
    assert record['colorbars']
    assert all(bar['z_range'] is None for bar in record['colorbars'])
    assert 'y_range' not in record['sample_sets'][0]
    json.dumps(record)


def _drawn_limits(monkeypatch, command):
    """The value range of each drawn colour bar."""
    figure = drawn_figure(monkeypatch, plotHeatmap.main, command)
    return [list(axis.get_ylim()) for axis in figure.axes
            if (axis.get_gid() or '').startswith('colorbar/')]


def test_kmeans_describe_reports_the_plotted_limits(matrix, tmp_path, capfd,
                                                    monkeypatch):
    command = ['plotHeatmapR', '-m', matrix, '--kmeans', '2']
    with PlotSession() as session:
        record = session.describe(command, force_load=True)
        assert capfd.readouterr() == ('', '')
    assert record['values_read'] is True
    (bar,) = record['colorbars']
    drawn, = _drawn_limits(monkeypatch, [*command[1:], '-o', str(tmp_path / 'auto.png')])
    assert bar['z_range']['auto'] == bar['z_range']['value']
    assert bar['z_range']['value'] == pytest.approx(drawn, rel=1e-6)


def test_typed_z_max_differs_from_auto(matrix):
    command = ['plotHeatmapR', '-m', matrix, '--kmeans', '2']
    with PlotSession() as session:
        automatic = session.describe(command, force_load=True)
        record = session.describe([*command, '--zMax', '42'], force_load=True)
    (auto_bar,), (bar,) = automatic['colorbars'], record['colorbars']
    assert bar['z_range']['value'] == [auto_bar['z_range']['value'][0], 42.0]
    assert bar['z_range']['auto'] == auto_bar['z_range']['auto']
    assert bar['z_range']['value'][1] != bar['z_range']['auto'][1]


def test_force_load_reads_values(matrix):
    with PlotSession() as session:
        header_only = session.describe(['plotHeatmapR', '-m', matrix])
        loaded = session.describe(['plotHeatmapR', '-m', matrix],
                                  force_load=True)
    assert header_only['values_read'] is False
    assert loaded['values_read'] is True
    assert all(len(bar['z_range']['auto']) == 2
               for bar in loaded['colorbars'])
    strip = {'values_read', 'colorbars'}

    def unread(record):
        record = {key: value for key, value in record.items()
                  if key not in strip}
        record['series'] = [dict(item, pseudocount=None)
                            for item in record['series']]
        record['y_limits'] = [
            dict(group, data_range=None, auto=None, per_panel=[
                dict(entry, auto=None, value=None)
                for entry in group['per_panel']])
            for group in record['y_limits']]
        return record
    assert unread(loaded) == unread(header_only)


def test_profile_only_describe_has_no_colorbar_limits(matrix):
    with PlotSession() as session:
        record = session.describe(['plotProfileR', '-m', matrix],
                                  force_load=True)
    assert record['values_read'] is True
    assert record['colorbars'] == []


@pytest.mark.parametrize('previous,stage', [
    ('parse', 'load'), ('load', 'order'), ('order', 'limits')])
def test_cancelled_describe_stops_at_a_stage(matrix, previous, stage):
    """A cancel seen after ``previous`` stops describe before ``stage``."""
    command = ['plotHeatmapR', '-m', matrix, '--kmeans', '2']
    with PlotSession() as session:
        reached = []
        with pytest.raises(Cancelled):
            session.describe(command, force_load=True, progress=reached.append,
                             cancelled=lambda: previous in reached)
        assert reached[-1] == previous
        record = session.describe(command, force_load=True)
    assert record['values_read'] is True
    assert record['colorbars'][0]['z_range'] is not None


@pytest.mark.parametrize('tool,arrange', [
    pytest.param('plotHeatmapR', ['--arrangeSamples', '1', '2'], id='heatmap'),
    pytest.param('plotHeatmapR', ['--perGroup', '--arrangeSamples', '1,2'],
                 id='heatmap_per_group'),
    pytest.param('plotMatrixR', ['--heatmap', '--arrangeSamples', '1', '2'],
                 id='matrix')])
def test_automatic_z_limits_come_from_drawn_samples(tmp_path, tool, arrange):
    source = write_hidden_sample_matrix(tmp_path / 'hidden.gz')
    with PlotSession() as session:
        record = session.describe([tool, '-m', source, *arrange],
                                  force_load=True)
    assert record['colorbars']
    for bar in record['colorbars']:
        low, high = bar['z_range']['auto']
        # drawn samples A and B span 0 to 3.75; hidden C reaches 106
        assert 0 <= low <= high <= 3.75, bar['z_range']
