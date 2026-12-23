"""The shared plot front end preserves the two established commands."""

from pathlib import Path
import re

import pytest

from deeptoolsr import plotHeatmap, plotMatrix, plotProfile
from deeptoolsr.describe import describe
from tests.helpers.plot_baselines import (
    HEATMAP_CASES, MATRIX_CASES, PROFILE_CASES)


DATA = Path(__file__).parent.parent / 'test_heatmapper'
PARTIAL = Path(__file__).parent.parent / 'test_data' / 'prepare_expected' / 'input.gz'


def _case_flags(kind, case):
    flags = []
    names = {
        'plot_type': 'plotType', 'averagetype': 'averageType',
        'plot_width': 'plotWidth', 'plot_height': 'profileHeight',
        'legend_location': 'legendLocation',
        'subplot_group_placement': 'sampleSetGroupArrangement',
        'grid_columns': 'gridColumns',
        'reference_point_label': 'refPointLabel',
        'per_group': 'perGroup',
        'plot_title': 'plotTitle',
        'subplot_common_legend': 'commonLegend',
    }
    for name, value in case.items():
        if name in ('matrix', 'colorMapDict') or value is None:
            continue
        if name == 'boxAroundHeatmaps':
            flags.extend(['--boxAroundHeatmaps', 'yes' if value else 'no'])
            continue
        if value is False:
            continue
        if isinstance(value, bool):
            flags.append('--' + names.get(name, name))
        else:
            option = names.get(name, name)
            if kind == 'heatmap' and option == 'heatmapYAxisLabel':
                option = 'yAxisLabel'
            if kind == 'heatmap' and option in ('plotType', 'averageType',
                                                'legendLocation'):
                option += 'SummaryPlot'
            if option == 'boxAroundHeatmaps':
                value = 'yes' if value else 'no'
            flags.extend(['--' + option, *map(str, value if isinstance(
                value, (list, tuple)) else (value,))])
    for name, value in case.get('colorMapDict', {}).items():
        if value is not None:
            flags.extend(['--' + name, *map(str, value if isinstance(
                value, (list, tuple)) else (value,))])
    return flags


@pytest.mark.parametrize('kind,name,case', [
    *[('heatmap', name, case) for name, case in HEATMAP_CASES.items()],
    *[('profile', name, case) for name, case in PROFILE_CASES.items()],
])
def test_plot_matrix_matches_wrapper_outputs(kind, name, case, tmp_path):
    wrapper = plotHeatmap if kind == 'heatmap' else plotProfile
    common = ['-m', str(DATA / case['matrix']), '-p', '1', '--dpi', '100',
              '--sortRegions', 'no', *_case_flags(kind, case)]
    matrix_flags = ['--heatmap', '--profile'] if kind == 'heatmap' else ['--profile']
    if kind == 'heatmap':
        replacements = {'--plotTypeSummaryPlot': '--plotType',
                        '--averageTypeSummaryPlot': '--averageType',
                        '--legendLocationSummaryPlot': '--legendLocation',
                        '--yAxisLabel': '--heatmapYAxisLabel',
                        '--heatmapWidth': '--cellWidth'}
        translated = [replacements.get(item, item) for item in common]
    else:
        translated = [('--cellWidth' if item == '--plotWidth' else item)
                      for item in common]
        translated += ['--yAxisLimits', 'per_sample_set']
    outputs = []
    commands = ((wrapper, common),
                (plotMatrix, [*translated, *matrix_flags]))
    for command, flags in commands:
        stem = 'wrapper' if command is wrapper else 'matrix'
        paths = [tmp_path / f'{stem}{suffix}' for suffix in
                 ('.png', '.tsv', '.mat', '.bed')]
        argv = [*flags, '-o', str(paths[0]),
                '--outFileNameMatrix', str(paths[2]),
                '--outFileSortedRegions', str(paths[3])]
        if kind == 'profile':
            argv += ['--outFileNameData', str(paths[1])]
        command.main(argv)
        outputs.append(tuple(path.read_bytes() for path in paths if path.exists()))
    assert outputs[0] == outputs[1], name


@pytest.mark.parametrize('name', [
    name for name in MATRIX_CASES if name != 'matrix_ci_summary'])
def test_new_matrix_cases_match_wrapper_outputs(name, tmp_path):
    """Equivalent wrapper spellings preserve every available file byte."""
    case = MATRIX_CASES[name]
    heatmap = '--heatmap' in case
    profile = '--profile' in case
    wrapper = plotHeatmap if heatmap else plotProfile
    wrapper_flags = [flag for flag in case
                     if flag not in ('--heatmap', '--profile')]
    if heatmap:
        spellings = {'--plotType': '--plotTypeSummaryPlot',
                     '--heatmapYAxisLabel': '--yAxisLabel'}
        wrapper_flags = [spellings.get(flag, flag) for flag in wrapper_flags]
        if not profile:
            wrapper_flags.extend(['--showSummaryPlot', 'off'])
    # plotHeatmapR deliberately offers only lines/fill/se/std summaries;
    # matrix_ci_summary has no equivalent wrapper spelling.
    outputs = []
    for command, flags, stem in ((plotMatrix, case, 'matrix'),
                                 (wrapper, wrapper_flags, 'wrapper')):
        paths = {suffix: tmp_path / f'{stem}.{suffix}'
                 for suffix in ('png', 'mat', 'bed', 'tsv')}
        argv = ['-m', str(DATA / 'master_multi.mat.gz'), '-p', '1',
                '--dpi', '100', *flags, '-o', str(paths['png']),
                '--outFileNameMatrix', str(paths['mat']),
                '--outFileSortedRegions', str(paths['bed'])]
        if not heatmap:
            argv.extend(['--outFileNameData', str(paths['tsv'])])
        command.main(argv)
        outputs.append({suffix: path.read_bytes() for suffix, path in
                        paths.items() if path.exists()})
    assert outputs[0] == outputs[1], name


@pytest.mark.parametrize('extra', [
    ['--arrangeSamples', '1,2'], ['--sampleSetGroupArrangement', 'adjacent'],
    ['--gridColumns', '2'], ['--commonLegend'],
    ['--sameGroupLabels', 'together'], ['--sameGroupLabels', 'merge'],
    ['--sameSampleLabels', 'together'],
    ['--plotType', 'ci'],
])
def test_formerly_guarded_heatmap_modes_render_and_describe(extra, tmp_path):
    argv = ['-m', str(DATA / 'master_multi.mat.gz'),
            '-o', str(tmp_path / 'out.png'), '--profile', '--heatmap', *extra]
    plotMatrix.main(argv)
    assert (tmp_path / 'out.png').stat().st_size > 0
    record = describe('plotMatrixR', argv)
    assert record['cells']
    assert any(cell['blocks'] for cell in record['cells'])


def test_no_panel_and_series_heatmap_conflict(tmp_path, capsys):
    base = ['-m', str(DATA / 'master.mat.gz'), '-o', str(tmp_path / 'x.png')]
    with pytest.raises(SystemExit) as stopped:
        plotMatrix.main(base)
    assert stopped.value.code == 2
    assert 'choose --profile, --heatmap or both' in capsys.readouterr().err
    with pytest.raises(SystemExit) as stopped:
        plotMatrix.main([*base, '--heatmap', '--plotType', 'heatmap'])
    assert stopped.value.code == 2
    assert 'cannot be combined with --heatmap' in capsys.readouterr().err


@pytest.mark.parametrize('panel,hidden_options', [
    pytest.param('--profile', ['--zMin', '0', '--colorMap', 'viridis'],
                 id='heatmap_options_without_heatmap'),
    # Valid only without a profile: CI bands cannot accompany a median.
    pytest.param('--heatmap', ['--averageType', 'median', '--plotType', 'ci'],
                 id='profile_options_without_profile'),
])
def test_profile_heatmap_options_are_inert(tmp_path, panel, hidden_options):
    base = ['-m', str(DATA / 'master.mat.gz'), panel, '-p', '1']
    first, second = tmp_path / 'first.png', tmp_path / 'second.png'
    plotMatrix.main([*base, '-o', str(first)])
    plotMatrix.main([*base, '-o', str(second), *hidden_options])
    assert first.read_bytes() == second.read_bytes()


@pytest.mark.parametrize('panels', [['--profile'], ['--profile', '--heatmap']])
def test_drawn_profile_refuses_ci_band_for_median(tmp_path, capsys, panels):
    with pytest.raises(SystemExit) as stopped:
        plotMatrix.main(['-m', str(DATA / 'master.mat.gz'), *panels,
                         '-o', str(tmp_path / 'out.png'),
                         '--averageType', 'median', '--plotType', 'ci'])
    assert stopped.value.code == 2
    assert '--plotType ci' in capsys.readouterr().err
    assert not (tmp_path / 'out.png').exists()


def test_filter_nans_is_shared_membership(tmp_path):
    beds = []
    for mode in ('--profile', '--heatmap'):
        plot, bed = tmp_path / (mode[2:] + '.png'), tmp_path / (mode[2:] + '.bed')
        plotMatrix.main(['-m', str(PARTIAL), '-o', str(plot), mode,
                         '--filterNans', 'any_bin', '--outFileSortedRegions',
                         str(bed), '-p', '1'])
        beds.append(bed.read_bytes())
    assert beds[0] == beds[1]


@pytest.mark.parametrize('choice', ['yes', 'heatmap only'])
def test_invalid_summary_plot_choices_are_usage_errors(choice, capsys):
    with pytest.raises(SystemExit) as stopped:
        plotHeatmap.process_args(['-m', 'unused', '-o', 'unused.png',
                                  '--showSummaryPlot', choice])
    assert stopped.value.code == 2
    error = capsys.readouterr().err
    # The option and its allowed choices; argparse quotes them on some Python versions only.
    assert '--showSummaryPlot' in error and re.search(r"\bon\b'?, '?off\b", error)


def test_plot_matrix_error_spells_its_y_min(capsys):
    with pytest.raises(SystemExit) as stopped:
        plotMatrix.process_args(['-m', 'unused', '-o', 'unused.png', '--profile',
                                 '--yMin', 'bad'])
    assert stopped.value.code == 2
    assert '--yMin' in capsys.readouterr().err


def test_heatmap_wrapper_arrangement_renders_and_describes(tmp_path):
    argv = ['-m', str(DATA / 'master_multi.mat.gz'),
            '-o', str(tmp_path / 'out.png'), '--arrangeSamples', '1,2', '3,4']
    plotHeatmap.main(argv)
    assert (tmp_path / 'out.png').stat().st_size > 0
    record = describe('plotHeatmapR', argv)
    assert [cell['samples'] for cell in record['cells']] == [[1, 2], [3, 4]]


def test_profile_height_with_heatmap_uses_derived_aspect(tmp_path):
    matrix = DATA / 'master.mat.gz'
    wrapper, shared = tmp_path / 'wrapper.png', tmp_path / 'shared.png'
    plotHeatmap.main(['-m', str(matrix), '-o', str(wrapper), '-p', '1',
                      '--heatmapWidth', '4',
                      '--aspectRatioSummaryPlot', '2'])
    plotMatrix.main(['-m', str(matrix), '-o', str(shared), '-p', '1',
                     '--profile', '--heatmap', '--cellWidth', '4',
                     '--profileHeight', '2'])
    assert wrapper.read_bytes() == shared.read_bytes()


def test_profile_only_explicit_defaults_match_profile_wrapper_bytes(tmp_path):
    base = ['-m', str(DATA / 'master_multi.mat.gz'), '-p', '1']
    outputs = []
    for stem, command, extra in (
            ('profile', plotProfile, ()),
            ('matrix', plotMatrix, ('--profile', '--sortRegions', 'ascend',
                                    '--yAxisLimits', 'per_sample_set'))):
        paths = [tmp_path / f'{stem}.{suffix}' for suffix in
                 ('png', 'tsv', 'mat', 'bed')]
        command.main([*base, *extra, '-o', str(paths[0]),
                      '--outFileNameData', str(paths[1]),
                      '--outFileNameMatrix', str(paths[2]),
                      '--outFileSortedRegions', str(paths[3])])
        outputs.append(tuple(path.read_bytes() for path in paths))
    assert outputs[0] == outputs[1]


def test_profile_toggle_keeps_heatmap_outputs_and_limits(tmp_path):
    matrix = str(DATA / 'master_multi.mat.gz')
    outputs, ranges = [], []
    for flags in (('--heatmap',), ('--heatmap', '--profile')):
        stem = tmp_path / str(len(flags))
        argv = ['-m', matrix, '-p', '1', '--sortRegions', 'no', *flags]
        plotMatrix.main([*argv, '-o', f'{stem}.png',
                         '--outFileNameMatrix', f'{stem}.tab',
                         '--outFileSortedRegions', f'{stem}.bed'])
        outputs.append((Path(f'{stem}.tab').read_bytes(),
                        Path(f'{stem}.bed').read_bytes()))
        ranges.append([bar['z_range'] for bar in describe(
            'plotMatrixR', argv, force_load=True)['colorbars']])
    assert outputs[0] == outputs[1] and ranges[0] == ranges[1]
    assert ranges[0]


# `ci` is the analytic t interval; `bootstrap` is resampling based.
@pytest.mark.parametrize('statistics', [
    (),
    ('--plotType', 'ci', '--averageType', 'mean', '--sortRegions', 'keep'),
    ('--plotType', 'bootstrap', '--averageType', 'mean', '--sortRegions', 'keep'),
])
def test_profile_table_is_written_with_or_without_heatmaps(tmp_path, statistics):
    matrix = str(DATA / 'master_multi.mat.gz')
    tables = []
    for flags in (('--profile',), ('--profile', '--heatmap')):
        table = tmp_path / f'{len(flags)}.tsv'
        plotMatrix.main(['-m', matrix, '-o', str(tmp_path / 'plot.png'),
                         '-p', '1', '--outFileNameData', str(table), *flags,
                         *statistics])
        tables.append(table.read_bytes())
    assert tables[0] and tables[0] == tables[1]
    with pytest.raises(SystemExit, match='needs a profile panel'):
        plotMatrix.main(['-m', matrix, '-o', str(tmp_path / 'plot.png'),
                         '--heatmap', '--outFileNameData',
                         str(tmp_path / 'none.tsv')])
    assert not (tmp_path / 'none.tsv').exists()
