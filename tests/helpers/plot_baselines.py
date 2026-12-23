"""The plot-baseline cases and their direct renderers, shared by the tests
that check the rendered layout of the same cases."""

from pathlib import Path
from unittest.mock import patch

from deeptoolsr.matrix import Matrix
from tests.helpers.heatmap_build import render_heatmap
from tests.helpers.plot_data import plot_data
from tests.helpers.profile_build import build_profile_case

DATA = Path(__file__).parents[1] / 'test_heatmapper'
# Options files for layout settings that have no command-line flag.
OPTIONS = Path(__file__).parents[1] / 'test_baselines' / 'options'

DEFAULT_COLORS = {'colorMap': ['Reds'], 'colorList': None, 'colorNumber': 256,
                  'missingDataColor': 'black', 'alpha': 1.0}

# One fixed DPI for every case. Measurement is FreeType-hinted and therefore
# non-linear in DPI, so a case that varied it would be recording a second
# variable rather than isolating the change under test.
DPI = 100


def _colors(**overrides):
    merged = dict(DEFAULT_COLORS)
    merged.update(overrides)
    return merged


# Cases are chosen to separate the things later phases touch: the colour-limit
# resolution (zMin/zMax/zMid), the missing-data colour and colour map that feed
# the raster LUT, the geom/stat distinction hiding inside plot_type, the panel
# geometry knobs, and the per-group partition that splits one declared height
# across several blocks.
HEATMAP_CASES = {
    'heatmap_basic': dict(
        matrix='master.mat.gz'),
    'heatmap_multi': dict(
        matrix='master_multi.mat.gz'),
    'heatmap_multi_pergroup': dict(
        matrix='master_multi.mat.gz', perGroup=True),
    'heatmap_explicit_limits': dict(
        matrix='master_multi.mat.gz', zMin=[0.0], zMax=[5.0]),
    'heatmap_zmid': dict(
        matrix='master_multi.mat.gz', zMin=[0.0], zMid=[1.0], zMax=[5.0]),
    'heatmap_missing_colour': dict(
        matrix='master_multi.mat.gz',
        colorMapDict=_colors(missingDataColor='white')),
    'heatmap_colormap': dict(
        matrix='master_multi.mat.gz',
        colorMapDict=_colors(colorMap=['viridis'])),
    'heatmap_geom_fill': dict(
        matrix='master_multi.mat.gz', plotType='fill'),
    'heatmap_stat_se': dict(
        matrix='master_multi.mat.gz', averageType='mean', plotType='se'),
    'heatmap_dimensions': dict(
        matrix='master_multi.mat.gz', heatmapWidth=4.0, heatmapHeight=12.0),
    'heatmap_labels': dict(
        matrix='master_multi.mat.gz', plotTitle='A title',
        xAxisLabel='distance', heatmapYAxisLabel='signal'),
    'heatmap_no_box': dict(
        matrix='master_multi.mat.gz', boxAroundHeatmaps=False),
    'heatmap_summary_legend': dict(
        matrix='master_multi.mat.gz', legendLocation='above',
        commonLegend='no'),
    'heatmap_x_show_all': dict(
        matrix='master_multi.mat.gz', xAxisVisibility='show_all'),
}

PROFILE_CASES = {
    'profile_basic': dict(
        matrix='master_multi.mat.gz'),
    'profile_pergroup': dict(
        matrix='master_multi.mat.gz', per_group=True),
    'profile_fill': dict(
        matrix='master_multi.mat.gz', plot_type='fill'),
    'profile_se': dict(
        matrix='master_multi.mat.gz', averagetype='mean', plot_type='se'),
    # The auxiliary heatmap mode uses a different finalizer from line profiles,
    # so it has its own case.
    'profile_heatmap_mode': dict(
        matrix='master_multi.mat.gz', plot_type='heatmap'),
    'profile_heatmap_mode_pergroup': dict(
        matrix='master_multi.mat.gz', plot_type='heatmap', per_group=True),
    'profile_dimensions': dict(
        matrix='master_multi.mat.gz', plot_width=4.0, plot_height=3.0),
    'profile_panel_legends': dict(
        matrix='master_multi.mat.gz', legend_location='above',
        subplot_common_legend='no'),
    'profile_common_legend': dict(
        matrix='master_multi.mat.gz', legend_location='above',
        subplot_common_legend='yes'),
    'profile_grid_legends': dict(
        matrix='master_multi.mat.gz', legend_location='above',
        subplot_group_placement='by_row'),
    'profile_right_legends': dict(
        matrix='master_multi.mat.gz', grid_columns=2,
        legend_location='right', subplot_common_legend='no'),
    # Pins the gap between the figure title and the profile titles.
    'profile_title': dict(
        matrix='master_multi.mat.gz', plot_title='A profile title'),
    'profile_x_runs': dict(
        matrix='master_multi.mat.gz', grid_columns=1,
        reference_point_label=['TSS', 'TES', 'center', 'peak']),
}


# Cell layouts are exercised through the public plotMatrixR command.
# These commands share the 2-group, 4-sample matrix used by the older cases.
MATRIX_CASES = {
    'matrix_multi_sample_cell': ('--heatmap', '--profile',
                                 '--arrangeSamples', '1,2', '3,4',
                                 '--colorbarLocation', 'below'),
    'matrix_pergroup_sets': ('--heatmap', '--perGroup',
                             '--arrangeSamples', '1', '2', '3', '4'),
    'matrix_by_row': ('--heatmap', '--profile',
                      '--sampleSetGroupArrangement', 'by_row'),
    'matrix_by_column': ('--heatmap',
                         '--sampleSetGroupArrangement', 'by_column'),
    'matrix_grid_columns': ('--heatmap', '--profile', '--gridColumns', '1'),
    'matrix_x_runs': ('--heatmap', '--gridColumns', '1',
                      '--refPointLabel', 'A', 'A', 'B', 'B'),
    'matrix_colorbar_scopes_right': (
        '--heatmap', '--profile', '--gridColumns', '1',
        '--colorbarLocation', 'right'),
    'matrix_colorbar_scopes_below': (
        '--heatmap', '--profile', '--gridColumns', '1',
        '--colorbarLocation', 'below'),
    'matrix_colorbar_scopes_below_common': (
        '--heatmap', '--profile', '--gridColumns', '1',
        '--colorbarLocation', 'below_common'),
    'matrix_ci_summary': ('--heatmap', '--profile', '--plotType', 'ci'),
    'matrix_label_runs': ('--heatmap', '--heatmapYAxisLabel', 'A', 'A', 'B', 'B'),
    'matrix_series_heatmap_grid': ('--profile', '--plotType', 'heatmap',
                                   '--gridColumns', '2'),
    'matrix_profile_only_equivalence': (
        '--profile', '--sortRegions', 'ascend',
        '--yAxisLimits', 'per_sample_set'),
    # The outer X axis, shared down each column.
    'matrix_by_row_outer': ('--heatmap', '--profile',
                            '--sampleSetGroupArrangement', 'by_row',
                            '--xAxisVisibility', 'outer'),
    'matrix_x_runs_outer': ('--heatmap', '--gridColumns', '1',
                            '--refPointLabel', 'A', 'A', 'B', 'B',
                            '--xAxisVisibility', 'outer'),
    'matrix_grid_columns_outer': ('--heatmap', '--profile', '--gridColumns',
                                  '1', '--xAxisVisibility', 'outer'),
    # Nested headers: one header with a rule over each pair of columns.
    'matrix_nested_headers': ('--heatmap', '--profile', '--nestedHeaders',
                              '--samplesLabel', 'Untreated|antisense',
                              'Untreated|sense', 'Treated|antisense',
                              'Treated|sense'),
    # Nested headers beside the region labels of one stacked cell.
    'matrix_nested_stack_headers': ('--heatmap', '--arrangeSamples', '1,3',
                                    '--samplesLabel', '1=Sample A',
                                    '3=Sample B', '--regionsLabel', 'genes',
                                    'enhancers', '--nestedHeaders'),
    # Nested headers beside the row labels of facet rows.
    'matrix_nested_row_headers': ('--profile', '--sampleSetGroupArrangement',
                                  'by_row', '--nestedHeaders',
                                  '--samplesLabel', 'Untreated|rep 1',
                                  'Untreated|rep 2', 'Treated|rep 1',
                                  'Treated|rep 2'),
    # With region-label gap growth off the stack keeps its base block gap
    # and its span; the labels wrap to more lines instead.
    'matrix_stack_span_strict': (
        '--heatmap', '--heatmapHeight', '3',
        '--config', str(OPTIONS / 'no_region_label_gap_growth.json'),
        '--regionsLabel', 'a long gene region label', 'a long enhancer label'),
    # With no row-gap growth allowed, the inner heatmap Y label wraps to fit
    # its stack and widens the column gap instead.
    'matrix_heatmap_column_gap_cap': (
        '--heatmap', '--profile', '--gridColumns', '2', '--heatmapHeight', '3',
        '--config', str(OPTIONS / 'no_row_gap_growth.json'),
        '--heatmapYAxisLabel', 'left signal', 'right column signal label',
        'left signal', 'right column signal label'),
    # Common colour bars below keep their block width and pack into rows,
    # enlarging the canvas.
    'matrix_colorbar_below_common_enlarges': (
        '--heatmap', '--colorbarLocation', 'below_common',
        '--zMin', '1=-2', '2=-2.5', '3=-1.5', '4=-1', '--zMax', '1'),
    # With title-gap growth off, wide titles keep the base column gap.
    'matrix_title_gap_growth_off': (
        '--heatmap', '--config', str(OPTIONS / 'no_title_gap_growth.json'),
        '--samplesLabel', *('a very wide sample title {}'.format(n)
                            for n in ('one', 'two', 'three', 'four'))),
    # Headers longer than their columns wrap rather than widen the gap.
    'matrix_long_x_headers_wrap': (
        '--heatmap', '--nestedHeaders', '--samplesLabel',
        *('{}|{}'.format(header, strand) for header in (
            'An untreated condition header that is much too long to fit '
            'on one line',
            'A treated condition header that is also much too long to fit '
            'on one line') for strand in ('antisense', 'sense'))),
}


def _load_matrix(name):
    return Matrix.load(str(DATA / name), threads=1)


def render_heatmap_case(case, out_path):
    options = dict(case)
    hm = _load_matrix(options.pop('matrix'))
    colors = options.pop('colorMapDict', DEFAULT_COLORS)
    show_summary_plot = options.pop('showSummaryPlot', 'on')
    figure, solution = render_heatmap(
        plot_data(hm), out_path, colorMapDict=colors,
        showSummaryPlot=show_summary_plot, image_format='png', dpi=DPI,
        threads=1, **options)
    return solution, figure


def render_profile_case(case, out_path):
    options = dict(case)
    hm = _load_matrix(options.pop('matrix'))
    # The direct-render defaults are intentionally different from CLI defaults.
    options.setdefault('y_min', [None])
    options.setdefault('y_max', [None])
    built = build_profile_case(
        plot_data(hm), out_path, image_format='png', dpi=DPI, **options)
    return built.solution, built.figure


def render_matrix_case(case, out_path):
    from deeptoolsr import plotMatrix

    built = []
    original = plotMatrix.build_matrix_figure

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        built.append(result)
        return result

    argv = ['-m', str(DATA / 'master_multi.mat.gz'), '-o', str(out_path),
            '--dpi', str(DPI), '-p', '1', *case]
    with patch.object(plotMatrix, 'build_matrix_figure', capture):
        plotMatrix.main(argv)
    assert len(built) == 1
    figure, solution = built[0]
    return solution, figure


ALL_CASES = [('heatmap', name, case) for name, case in HEATMAP_CASES.items()]
ALL_CASES += [('profile', name, case) for name, case in PROFILE_CASES.items()]
ALL_CASES += [('matrix', name, case) for name, case in MATRIX_CASES.items()]
