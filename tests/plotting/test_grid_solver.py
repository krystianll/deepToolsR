"""Grid layout rules, checked on the figures the plot commands draw."""

import itertools
import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pytest

from deeptoolsr import config, plotHeatmap, plotMatrix, plotProfile
from deeptoolsr.plotting.fonts import style_rc
from tests.helpers.drawn_figure import drawn_figure

MATRIX = Path(__file__).parents[1] / 'test_heatmapper' / 'master_multi.mat.gz'
LONG_X = ('A very long untreated condition header|antisense',
          'A very long untreated condition header|sense',
          'Another long treated condition header|antisense',
          'Another long treated condition header|sense')
SCALES = ('--zMin', '1=-2', '2=-2.5', '3=-1.5', '4=-1', '--zMax', '1')
WIDE_TITLES = ('--samplesLabel', *('a very wide sample title {}'.format(n)
                                   for n in ('one', 'two', 'three', 'four')))


# One case per layout rule; master_multi has four samples and two groups.
@pytest.mark.parametrize('tool,flags', [
    pytest.param(plotMatrix, ('--heatmap', '--profile', '--gridRows', '2'),
                 id='profile_cells_and_stacks_share_a_multirow_grid'),
    pytest.param(plotMatrix, ('--heatmap', '--profile'),
                 id='stack_blocks_sit_under_their_profile'),
    pytest.param(plotHeatmap, ('--gridRows', '2', '--sortRegions', 'descend'),
                 id='sort_indicator_beside_the_top_stack_row'),
    pytest.param(plotProfile, ('--plotType', 'heatmap', '--gridRows', '2'),
                 id='cell_colorbar_ticks_clear_the_next_cell_in_each_row'),
    pytest.param(plotHeatmap, ('--legendLocation', 'above'),
                 id='summary_legend_above'),
    pytest.param(plotHeatmap, ('--legendLocation', 'below'),
                 id='summary_legend_below'),
    pytest.param(plotHeatmap, ('--legendLocation', 'right'),
                 id='summary_legend_right'),
    pytest.param(plotHeatmap, ('--colorbarLocation', 'right', *SCALES),
                 id='side_colorbars_widen_the_grid_for_more_scales'),
    pytest.param(plotHeatmap, ('--colorbarLocation', 'below_common',
                               *SCALES),
                 id='below_common_colorbars_enlarge_the_canvas'),
    pytest.param(plotHeatmap, ('--nestedHeaders', '--samplesLabel', *LONG_X),
                 id='long_x_headers_wrap_or_widen_the_column_gap'),
    pytest.param(plotHeatmap, ('--nestedHeaders', '--regionsLabel',
                               'A very long stack header name|genes',
                               'A very long stack header name|enhancers'),
                 id='long_stack_headers_wrap_or_grow_the_block_gap'),
    pytest.param(plotHeatmap, ('--nestedHeaders', '--regionLabelLocation',
                               'left', '--yAxisLabel', 'regions',
                               '--regionsLabel', 'Set|genes', 'Set|enhancers'),
                 id='left_stack_headers_clear_heatmap_y_labels'),
    pytest.param(plotProfile, ('--arrangeSamples', '1,2', '3,4',
                               '--sampleSetGroupArrangement', 'by_row',
                               '--nestedHeaders', '--legendLocation', 'right',
                               '--sampleSetLabels',
                               'A very long experiment header|rep 1',
                               'A very long experiment header|rep 2'),
                 id='long_row_headers_wrap_beside_row_labels_and_legends'),
    pytest.param(plotHeatmap, ('--config', 'literal-title-gap', *WIDE_TITLES),
                 id='wide_titles_without_title_gap_growth'),
    pytest.param(plotHeatmap, ('--regionsLabel',
                               'a long middle region label that wraps',
                               'another long region label that wraps'),
                 id='region_labels_wrap_beside_their_blocks'),
])
def test_drawn_slots_stay_apart_and_on_the_canvas(tmp_path, monkeypatch,
                                                  tool, flags):
    literal = tmp_path / 'literal.json'
    literal.write_text(json.dumps(
        {'label_layout': {'auto_panel_title_column_gap': False}}))
    flags = [str(literal) if flag == 'literal-title-gap' else flag
             for flag in flags]
    figure = drawn_figure(monkeypatch, tool.main, [
        '-m', str(MATRIX), '-o', str(tmp_path / 'plot.png'), '--dpi', '100',
        *flags])
    try:
        # Measure under the style the figure was drawn with.
        with matplotlib.rc_context(style_rc(config.resolve_style({})[0])):
            figure.canvas.draw()
            renderer = figure.canvas.get_renderer()
            boxes = {axis.get_gid(): axis.get_tightbbox(renderer)
                     for axis in figure.axes if axis.get_gid()}
        # Every slot (data axes with their ticks, labels, headers and their
        # rules, legends, colour bars and their titles) is drawn inside the
        # canvas and overlaps no other slot. Boxes come from float
        # transforms; 0.01 px only absorbs float rounding.
        tolerance = .01
        canvas = figure.bbox
        assert len(boxes) > 10
        for role, box in boxes.items():
            assert (box.x0 >= canvas.x0 - tolerance and
                    box.y0 >= canvas.y0 - tolerance and
                    box.x1 <= canvas.x1 + tolerance and
                    box.y1 <= canvas.y1 + tolerance), role
        for (first, one), (second, other) in itertools.combinations(
                boxes.items(), 2):
            apart = (min(one.x1, other.x1) - max(one.x0, other.x0) <= tolerance
                     or min(one.y1, other.y1) - max(one.y0, other.y0)
                     <= tolerance)
            assert apart, (first, second)
    finally:
        plt.close(figure)
