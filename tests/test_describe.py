"""Describe is a renderer-free view of the same resolved plot series."""

import json
from pathlib import Path
import subprocess

import pytest

from deeptoolsr.prepare import (
    OptionError, parse_command)
from deeptoolsr.describe import describe
from deeptoolsr.parserCommon import plot_parser
from tests.helpers.capture_series_goldens import cases, write_input
from tests.helpers.generate_describe_goldens import CASES as GOLDEN_CASES
from tests.helpers.generate_prepare_expected import CASES as PREPARE_CASES


ROOT = Path(__file__).resolve().parents[1]
GOLDENS = ROOT / 'tests' / 'contract' / 'describe'
SERIES_INDEX = json.loads((ROOT / 'tests' / 'contract' / 'series' /
                           'index.json').read_text())
PREPARE_INDEX = json.loads((ROOT / 'tests' / 'test_data' /
                            'prepare_expected' / 'cases.json').read_text())


@pytest.mark.parametrize('name', GOLDEN_CASES)
def test_describe_golden(name, tmp_path):
    tool, source, options = GOLDEN_CASES[name]
    matrix = tmp_path / (source + '.gz')
    write_input(matrix, distinct=source == 'distinct')
    actual = describe(tool, ['-m', str(matrix), *options])
    accepted = {option for action in plot_parser(tool)._actions
                for option in action.option_strings}
    assert all(domain['option'] in accepted
               for domain in actual['color_domains'])
    assert actual == json.loads((GOLDENS / (name + '.json')).read_text())
    if name != 'kmeans':
        def without_values(record):
            record = dict(record, values_read=None)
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
        loaded = describe(tool, ['-m', str(matrix), *options],
                          force_load=True)
        assert loaded['values_read'] and not actual['values_read']
        assert without_values(actual) == without_values(loaded)


@pytest.mark.parametrize('name,case', [
    (name, case) for name, case in cases().items() if not case.rejected])
def test_describe_matches_series_plan(name, case, tmp_path):
    """describe() reports the panels, series and row labels the series
    golden records for the drawn figure."""
    matrix = tmp_path / 'input.gz'
    write_input(matrix, distinct=case.source == 'distinct')
    tool = 'plotHeatmapR' if case.tool == 'heatmap' else 'plotProfileR'
    actual = describe(tool, ['-m', str(matrix), '-p', '1', '--sortRegions', 'no',
                             *case.options])
    golden = json.loads((ROOT / 'tests' / 'contract' / 'series'
                         / (name + '.json')).read_text())['semantic']
    accepted = {option for action in plot_parser(tool)._actions
                for option in action.option_strings}
    assert all(domain['option'] in accepted
               for domain in actual['color_domains'])
    series = {item['key']: item for item in actual['series']}
    assert [(panel['kind'], panel['title'], panel['row'], panel['column'],
             [(series[key]['group'], series[key]['sample'], series[key]['label'])
              for key in panel['series']])
            for panel in actual['panels']] == [
        (panel['kind'], panel['title'], panel['row'] + 1, panel['column'] + 1,
         [(item['group'] + 1, item['sample'] + 1, item['label'])
          for item in panel['series']])
        for panel in golden['panels']]
    assert actual['row_labels'] == golden['row_labels']
    titles = {panel['index']: panel['title'] for panel in actual['panels']}
    cell_titles = {cell['index']: cell['title'] for cell in actual['cells']}
    for domain in actual['color_domains']:
        for slot in domain['slots']:
            if domain['kind'] == 'series':
                assert slot['label'] == series[slot['series'][0]]['label']
                assert slot['automatic'].startswith('#')
            elif slot['panels']:
                assert slot['label'] == titles[slot['panels'][0]]
                assert slot['automatic'] == 'RdYlBu_r'
            else:
                assert slot['label'] == cell_titles[slot['cells'][0]]
                assert slot['automatic'] == 'RdYlBu'


def _run(*argv):
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                          timeout=30)


@pytest.mark.parametrize('name', [name for name, case in cases().items()
                                  if case.rejected])
def test_series_rejections_match_cli(name, tmp_path):
    case = cases()[name]
    matrix = tmp_path / 'input.gz'
    write_input(matrix, distinct=case.source == 'distinct')
    tool = 'plotHeatmapR' if case.tool == 'heatmap' else 'plotProfileR'
    args = ['-m', str(matrix), '-o', str(tmp_path / 'plot.png'), *case.options]
    cli = _run(tool, *args)
    metadata = _run('deeptoolsr', 'describe', tool, *args)
    assert metadata.returncode == cli.returncode == SERIES_INDEX[name]['status']
    assert metadata.stdout == ''
    assert cli.stderr.splitlines()[-1].removeprefix('ValueError: ') == (
        metadata.stderr.splitlines()[-1].removeprefix('ValueError: '))


@pytest.mark.parametrize('name', [name for name, case in PREPARE_CASES.items()
                                  if case[3]])
def test_prepare_rejections_match_cli(name):
    tool, options, input_name, _, _ = PREPARE_CASES[name]
    command = 'plotHeatmapR' if tool == 'heatmap' else 'plotProfileR'
    args = ['-m', str(ROOT / 'tests' / 'test_data' / 'prepare_expected' /
                      input_name), '-o', str(ROOT / '.cache' / 'describe.png'),
            *options]
    result = _run('deeptoolsr', 'describe', command, *args)
    if name == 'reject_label_count':
        # describe reports the plot's label-count error as a problem.
        assert result.returncode == 0, result.stderr
        problems = [problem for problem in json.loads(result.stdout)['problems']
                    if problem['severity'] == 'error']
        assert [(problem['code'], problem['message'] + '\n')
                for problem in problems] == [
            ('label_count', PREPARE_INDEX[name]['stderr'])]
        return
    assert result.returncode == PREPARE_INDEX[name]['status']
    assert result.stderr == PREPARE_INDEX[name]['stderr']
    assert result.stdout == ''


@pytest.mark.parametrize('tool', ('plotHeatmapR', 'plotProfileR', 'plotMatrixR'))
def test_output_paths_are_optional_and_not_probed(tool, tmp_path):
    matrix = tmp_path / 'input.gz'
    write_input(matrix)
    mode = ['--profile'] if tool == 'plotMatrixR' else []
    without_output = describe(tool, ['-m', str(matrix), *mode])
    assert without_output['values_read'] is False
    forbidden = tmp_path / 'missing-parent' / 'forbidden.png'
    with_output = describe(tool, ['-m', str(matrix), '-o', str(forbidden),
                                  *mode])
    assert without_output == with_output
    assert not forbidden.parent.exists()


@pytest.mark.parametrize('tool', ('plotHeatmapR', 'plotProfileR', 'plotMatrixR'))
@pytest.mark.parametrize('flags', (['--help'], ['--version'], ['--bad-option']))
def test_non_cli_parse_errors_are_values(tool, flags, capsys):
    with pytest.raises(OptionError):
        describe(tool, ['-m', 'absent.gz', *flags])
    assert capsys.readouterr().out == ''


@pytest.mark.parametrize('tool', ('plotHeatmapR', 'plotProfileR', 'plotMatrixR'))
@pytest.mark.parametrize('flags', (['--help'], ['--version'], ['--vers'],
                                   ['--hel'], ['-hp', '2']))
def test_cli_help_and_version_still_exit(tool, flags, capsys):
    with pytest.raises(SystemExit) as result:
        parse_command(tool, flags, 'cli')
    assert result.value.code == 0
    assert capsys.readouterr().out


def test_describe_cli_json_bytes_match_golden(tmp_path):
    matrix = tmp_path / 'input.gz'
    write_input(matrix)
    tool, _source, options = GOLDEN_CASES['heatmap_summary']
    result = _run('deeptoolsr', 'describe', tool, '-m', str(matrix), *options)
    assert result.returncode == 0, result.stderr
    assert result.stdout == (GOLDENS / 'heatmap_summary.json').read_text()


def test_empty_header_has_the_plot_error(tmp_path):
    matrix = tmp_path / 'empty.mat'
    from deeptoolsr.matrix import read_header
    source = ROOT / 'tests' / 'test_data' / 'prepare_expected' / 'input.gz'
    header = dict(read_header(source).parameters)
    header['group_boundaries'] = [0] * len(header['group_boundaries'])
    matrix.write_text('@' + json.dumps(header) + '\n')
    result = _run('deeptoolsr', 'describe', 'plotHeatmapR', '-m', str(matrix))
    assert result.returncode == 1
    assert result.stdout == ''
    assert 'No regions' in result.stderr and result.stderr.count('\n') == 1


@pytest.mark.parametrize('colour', ['tab:blue', 'xkcd:sky blue', '0.3',
                                    '#12345678', 'not-a-colour', '2'])
def test_missing_data_colour_validation_matches_cli(colour, tmp_path):
    matrix = tmp_path / 'input.gz'
    write_input(matrix)
    args = ['-m', str(matrix), '-o', str(tmp_path / 'plot.png'),
            '--missingDataColor', colour]
    cli = _run('plotHeatmapR', *args)
    metadata = _run('deeptoolsr', 'describe', 'plotHeatmapR', *args)
    assert (metadata.returncode == 0) == (cli.returncode == 0)
    if cli.returncode:
        assert metadata.returncode == cli.returncode
        assert metadata.stderr.splitlines()[-1] == cli.stderr.splitlines()[-1]


def test_heatmap_colormap_slots_name_their_cells():
    matrix = str(Path(__file__).parent / 'test_heatmapper' /
                 'master_multi.mat.gz')
    base = ['-m', matrix, '--profile', '--arrangeSamples', '1,2', '3,4']
    alone = describe('plotMatrixR', base)
    stacked = describe('plotMatrixR', [*base, '--heatmap'])
    # Profiles, series and their colours do not change under a stack.
    for key in ('panels', 'series'):
        assert stacked[key] == alone[key]
    assert stacked['color_domains'][:-1] == alone['color_domains']
    colormap = stacked['color_domains'][-1]
    assert colormap['kind'] == 'colormap'
    assert [slot['cells'] for slot in colormap['slots']] == [[1], [2]]


def test_describe_reports_the_warnings_a_run_prints(tmp_path):
    matrix = tmp_path / 'repeated.gz'
    write_input(matrix)
    quiet = describe('plotProfileR', ['-m', str(matrix)])
    assert quiet['warnings'] == []
    noisy = describe('plotProfileR', [
        '-m', str(matrix), '--bootstrapReplicates', '50',
        '--groupsAsSampleSets'])
    first, second = noisy['warnings']
    assert '--bootstrapReplicates' in first and '--plotType bootstrap' in first
    assert '--groupsAsSampleSets' in second and 'overlay' in second


@pytest.mark.parametrize('tool, extra, problem', [
    ('plotProfileR', ['--colorsPerSample', 'red'], None),
    ('plotProfileR', ['--colorsPerSample', 'red', 'blue', 'green'], None),
    ('plotProfileR', ['--colorsPerSample', '1=notacolor'],
     ('unknown_colour', '--colorsPerSample')),
    ('plotProfileR', ['--colorsPerSample', 'red', 'blue'], None),
    ('plotProfileR', ['--perGroup', '--plotType', 'heatmap',
                      '--colorsPerSample', 'bogusmap'], None),
    ('plotHeatmapR', ['--colorMap', 'bogus'],
     ('unknown_colour_map', '--colorMap')),
    ('plotHeatmapR', ['--colorList', 'red,zzz'],
     ('unknown_colour', '--colorList')),
])
def test_describe_runs_the_plot_colour_checks(tool, extra, problem, tmp_path):
    matrix = str(ROOT / 'tests' / 'test_heatmapper' / 'master_multi.mat.gz')
    cli = _run(tool, '-m', matrix, '-o', str(tmp_path / 'p.png'), *extra)
    metadata = _run('deeptoolsr', 'describe', tool, '-m', matrix, *extra)
    if problem:
        # A bad colour is an error problem; the plot still rejects it.
        assert cli.returncode == 2 and metadata.returncode == 0
        found, = json.loads(metadata.stdout)['problems']
        assert (found['code'], found['option'], found['severity']) == (
            *problem, 'error')
        assert found['message'] + '\n' == cli.stderr.splitlines()[-1] + '\n'
        return
    assert metadata.returncode == cli.returncode
    if cli.returncode:
        assert metadata.stderr == cli.stderr.splitlines()[-1] + '\n'
    else:
        printed = [line for line in cli.stderr.splitlines()
                   if line.startswith('WARNING: --colorsPerSample')]
        assert json.loads(metadata.stdout)['warnings'] == printed


HEADER_LABELS = ('--arrangeSamples', '1,2', '3', '--samplesLabel',
                 'Untreated|antisense', 'Untreated|sense', 'Treated|sense',
                 '--regionsLabel', 'genes', 'genes', 'enhancers')
X_HEADERS = [
    {'axis': 'x', 'level': 1, 'text': 'Untreated', 'row': 1, 'cells': [1]},
    {'axis': 'x', 'level': 1, 'text': 'Treated', 'row': 1, 'cells': [2]}]
STACK_HEADERS = [
    {'axis': 'stack', 'level': 1, 'text': 'antisense', 'row': 1,
     'cells': [1], 'blocks': [1, 2, 3]},
    {'axis': 'stack', 'level': 1, 'text': 'sense', 'row': 1, 'cells': [1],
     'blocks': [4, 5, 6]},
    {'axis': 'stack', 'level': 2, 'text': 'Untreated', 'row': 1,
     'cells': [1], 'blocks': [1, 2, 3, 4, 5, 6]}]


@pytest.mark.parametrize('name,options,headers', [
    ('off_adds_nothing', (), None),
    ('on_reports_levels_and_headers', ('--nestedHeaders',),
     X_HEADERS + STACK_HEADERS),
    ('hidden_region_labels_have_no_stack_headers',
     ('--nestedHeaders', '--regionLabelLocation', 'none'), X_HEADERS),
])
def test_describe_reports_outer_header_levels(name, options, headers,
                                              tmp_path):
    matrix = tmp_path / 'distinct.gz'
    write_input(matrix, distinct=True)
    record = describe('plotHeatmapR', ['-m', str(matrix), *HEADER_LABELS,
                                       *options])
    added = {'title_levels', 'stack_label_levels'}
    if headers is None:
        assert not {'headers', 'row_label_levels'} & set(record)
        assert not any(added & set(cell) for cell in record['cells'])
        assert record['cells'][0]['title'] == (
            'Untreated|antisense, Untreated|sense')
        return
    assert record['headers'] == headers
    assert record['row_label_levels'] == []
    assert [cell['title_levels'] for cell in record['cells']] == [
        ['Untreated', 'antisense, sense'], ['Treated', 'sense']]
    assert record['cells'][1]['stack_label_levels'] == [
        ['genes'], ['genes'], ['enhancers']]
    # Legends and colorbar titles cannot carry headers: levels are joined.
    assert [item['label'] for item in record['series']][-3:] == [
        'genes', 'genes', 'enhancers']
    assert record['series'][0]['label'] == 'genes: Untreated antisense'
    assert record['colorbars'][0]['title']['auto_text'] == (
        'Untreated antisense, Untreated sense,\nTreated sense')
