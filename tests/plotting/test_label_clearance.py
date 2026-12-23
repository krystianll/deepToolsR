"""Minimum clearance between neighbouring labels sharing one gutter."""

import gzip
import json
from pathlib import Path

import matplotlib
import pytest

from deeptoolsr import plotMatrix
from tests.helpers.drawn_figure import drawn_figure

matplotlib.use('Agg')

DATA = Path(__file__).parents[1] / 'test_data'


def _two_group_matrix(tmp_path, labels):
    lines = gzip.open(DATA / 'computeMatrixOperations.mat.gz',
                      'rt').read().splitlines()
    header = json.loads(lines[0][1:])
    header['group_labels'] = list(labels)
    header['group_boundaries'] = [0, 98, 196]
    matrix = tmp_path / 'matrix.gz'
    with gzip.open(matrix, 'wt') as handle:
        handle.write('@' + json.dumps(header) + '\n' +
                     '\n'.join(lines[1:]) + '\n')
    return str(matrix)


def _drawn(monkeypatch, tmp_path, matrix, *flags):
    """The drawn stack-label text boxes of the first cell, bottom to top (in
    points), and the gap between its first two heatmap blocks (points)."""
    figure = drawn_figure(monkeypatch, plotMatrix.main, [
        '--heatmap', '-m', matrix, '-o', str(tmp_path / 'plot.png'),
        '--dpi', '144', *flags])
    figure.dpi = 144
    renderer = figure.canvas.get_renderer()
    boxes = sorted((axis.texts[0].get_window_extent(renderer)
                    for axis in figure.axes
                    if str(axis.get_gid()).startswith('label/stack/1/1/')),
                   key=lambda box: box.y0)
    blocks = sorted((axis.get_window_extent(renderer) for axis in figure.axes
                     if str(axis.get_gid()).startswith('cell/1/1/block/')),
                    key=lambda box: box.y0)
    gap = (blocks[1].y0 - blocks[0].y1) * 72 / figure.dpi
    return [(box.y0 * 72 / figure.dpi, box.y1 * 72 / figure.dpi)
            for box in boxes], gap


SMALL = ('--showRegionCounts', '--samplesLabel', *'abcdefgh',
         '--cellWidth', '3', '--heatmapHeight', '6')


# Drawn text extents are compared with a 0.05 pt tolerance for the
# renderer's pixel rounding at 144 dpi.
@pytest.mark.parametrize('labels', [
    pytest.param(('genes_Q1xxx', 'genes_Q2xxx'), id='both_labels_intrude'),
    pytest.param(('genes_Q1xxxxxxxxxxxx', 'g'), id='one_sided_intrusion'),
])
def test_region_labels_keep_minimum_drawn_clearance(tmp_path, monkeypatch, labels):
    boxes, _ = _drawn(monkeypatch, tmp_path, _two_group_matrix(tmp_path, labels),
                      *SMALL)
    assert len(boxes) == 2
    (_, lower_top), (upper_bottom, _) = boxes
    assert upper_bottom - lower_top >= 4.0 - 0.05


def test_labels_inside_cells_keep_the_block_gap(tmp_path, monkeypatch):
    matrix = _two_group_matrix(tmp_path, ('a', 'b'))
    boxes, gap = _drawn(monkeypatch, tmp_path, matrix, *SMALL)
    assert len(boxes) == 2
    _, unlabelled = _drawn(monkeypatch, tmp_path, matrix, *SMALL,
                           '--regionLabelLocation', 'none')
    assert gap == pytest.approx(unlabelled, abs=0.05)


def test_adjacent_sample_labels_keep_minimum_clearance(tmp_path, monkeypatch):
    matrix = str(Path(__file__).parents[1] / 'test_heatmapper' / 'master_multi.mat.gz')
    boxes, _ = _drawn(monkeypatch, tmp_path, matrix, '--arrangeSamples', '1,2',
                      '--samplesLabel', 'a long sample label',
                      'another long label', 'C', 'D')
    assert len(boxes) > 1
    for (_, lower_top), (upper_bottom, _) in zip(boxes, boxes[1:]):
        assert upper_bottom - lower_top >= 4.0 - 0.05
