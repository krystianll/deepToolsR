"""Region labels may flow from the sample name into the group line."""
import matplotlib
import pytest

from deeptoolsr import plotMatrix
from deeptoolsr.plotting.text_layout import (SharedGapBandSpec, generate_label_candidates,
                                             optimize_shared_gap_layout)
from tests.helpers.drawn_figure import drawn_figure

matplotlib.use('Agg')

DATA = 'tests/test_heatmapper/master_multi.mat.gz'


def _measure(text):
    lines = text.split('\n')
    return 6.0 * max(len(line) for line in lines), 10.0 * len(lines)


def test_preferred_break_offers_flowed_layouts_after_preserved_ones():
    text = 'B45C A123B vs. WT\ngenes_Q1 [n = 3,809]'
    plain = generate_label_candidates(text, _measure, max_lines=3)
    offered = generate_label_candidates(text, _measure, max_lines=3,
                                        preferred_break=0)
    assert offered[:len(plain)] == plain
    flowed = offered[len(plain):]
    assert ('B45C A123B vs.', 'WT — genes_Q1', '[n = 3,809]') in {
        candidate.lines for candidate in flowed}
    assert all(candidate.break_penalty >= 0.1 for candidate in flowed)
    assert not any('WT genes' in line or '—' in line for candidate in plain
                   for line in candidate.lines)


def test_newlines_other_than_the_preferred_one_stay_hard():
    text = 'first\nsecond name\ngroup'
    for candidate in generate_label_candidates(
            text, _measure, max_lines=3, preferred_break=1):
        assert candidate.lines[0] == 'first'
    assert generate_label_candidates(text, _measure, max_lines=3,
                                     preferred_break=5) == \
        generate_label_candidates(text, _measure, max_lines=3)


def test_preferred_break_wins_when_the_geometry_ties():
    # Every two-line layout has the same box; the flowed one balances better.
    def box(text):
        lines = text.count('\n') + 1
        return (60.0 if lines == 2 else 200.0), 10.0 * lines

    candidates = tuple(c for c in generate_label_candidates(
        'long name here\ng', box, max_lines=2, preferred_break=0,
        line_measure=lambda line: (6.0 * len(line), 10.0))
        if c.line_count == 2)
    assert {c.lines for c in candidates} == {
        ('long name here', 'g'), ('long name', 'here — g')}
    chosen = optimize_shared_gap_layout(
        (SharedGapBandSpec(candidate_sets=(candidates,), spans=((0, 0),),
                           primary_dimension='height'),),
        cell_extent=(100.0,), base_common_gap=8.0, base_private_gaps=(),
        original_block_extent=100.0, max_common_gap_points=96.0,
        hard_outer_containment=False, label_min_clearance=4.0)
    assert chosen.bands[0].candidates[0].lines == ('long name here', 'g')


def _drawn_stack(monkeypatch, argv, cell='1/1'):
    """The drawn stack labels of one cell, bottom to top, as (text,
    bottom, top) in points, and the gaps between its heatmap blocks."""
    figure = drawn_figure(monkeypatch, plotMatrix.main, argv)
    renderer = figure.canvas.get_renderer()
    points = 72 / figure.dpi
    labels = sorted(((axis.texts[0].get_text(),
                      *(lambda box: (box.y0 * points, box.y1 * points))(
                          axis.texts[0].get_window_extent(renderer)))
                     for axis in figure.axes
                     if str(axis.get_gid()).startswith(f'label/stack/{cell}/')),
                    key=lambda item: item[1])
    blocks = sorted((axis.get_window_extent(renderer) for axis in figure.axes
                     if str(axis.get_gid()).startswith(f'cell/{cell}/block/')),
                    key=lambda box: box.y0)
    gaps = [(upper.y0 - lower.y1) * points for lower, upper in zip(blocks, blocks[1:])]
    return labels, gaps


def test_long_sample_name_flows_to_shrink_the_region_gap(
        monkeypatch, tmp_path):
    labels, gaps = _drawn_stack(monkeypatch, [
        '--heatmap', '-m', DATA, '--arrangeSamples', '1,2', '3,4',
        '--samplesLabel', 'GENE1 vs. Control', 'A123B vs. WT', 'B45C vs. WT',
        'B45C A123B vs. WT', '--sampleSetGroupArrangement', 'overlay',
        '--showRegionCounts', '--regionsLabel', 'genes_Q1', 'genes_Q2',
        '--cellWidth', '3', '--heatmapHeight', '6',
        '-o', str(tmp_path / 'wrap.png')], cell='1/2')
    texts = [text.split('\n') for text, _, _ in labels]
    assert any(lines[0] == 'B45C A123B vs.' and
               lines[1].startswith('WT \u2014 genes_Q') for lines in texts)
    # Without flowing, the 77 pt label 'B45C A123B vs. WT|genes_Q…|[n = 3]'
    # forced a 44.5 pt gap. Drawn extents allow 0.05 pt of pixel rounding.
    assert gaps and max(gaps) < 44.5
    for (_, _, lower_top), (_, upper_bottom, _) in zip(labels, labels[1:]):
        assert upper_bottom - lower_top >= 4.0 - 0.05
    assert max(top - bottom for _, bottom, top in labels) < 77.0


def test_flowed_seam_uses_the_title_separator_and_is_measured():
    candidates = generate_label_candidates(
        'test\ngroup1.bed', _measure, max_lines=3, preferred_break=0)
    by_lines = {c.lines: c for c in candidates}
    assert ('test', 'group1.bed') in by_lines
    flowed = by_lines[('test \u2014 group1.bed',)]
    assert flowed.width == 6.0 * len('test \u2014 group1.bed')
    assert flowed.break_penalty == pytest.approx(0.1)
    # No flowed layout breaks at the separator itself.
    assert not any(line.startswith('\u2014') or line.endswith('\u2014')
                   for c in candidates for line in c.lines)
    assert all('\u2014' not in line for c in candidates
               if c.break_penalty == 0.0 for line in c.lines)


def test_flowing_that_would_widen_the_gap_keeps_the_preferred_break(
        monkeypatch, tmp_path):
    # One-line 'test — group1.bed' labels are thinner but only fit if the
    # stacks move apart, so the name keeps its own line.
    labels, _ = _drawn_stack(monkeypatch, [
        '--heatmap', '--profile', '-m', DATA, '--arrangeSamples', '1,2',
        '3,4', '--colorbarLocation', 'below',
        '-o', str(tmp_path / 'cap.png')])
    assert labels
    for text, _, _ in labels:
        assert '\u2014' not in text
        assert text.split('\n')[0] == 'test'
