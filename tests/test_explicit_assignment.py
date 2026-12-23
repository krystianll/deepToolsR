"""Tests for explicit N,M=value assignment and a-b ranges."""

import re

import pytest

from deeptoolsr.prepare import OptionError
from deeptoolsr import plotMatrix
from deeptoolsr.describe import describe
from tests.helpers.drawn_figure import drawn_figure


EIGHT = 'tests/test_data/computeMatrixOperations.mat.gz'  # eight samples
DEFAULT = [f'SRR6486{run}.{strand}' for strand in ('forward', 'reverse')
           for run in (67, 68, 69, 70)]
SETS = ('--arrangeSamples', '1', '2', '3', '4', '--colorbarLocation', 'below')


def _labels(*pairs):
    """DEFAULT with the 1-based positions in ``pairs`` replaced."""
    labels = list(DEFAULT)
    for position, label in pairs:
        labels[position - 1] = label
    return labels


@pytest.mark.parametrize('flags,field,expected', [
    pytest.param(('--samplesLabel', '1,2=A'), 'samples', _labels((1, 'A'), (2, 'A')),
                 id='list_assignment_others_keep_defaults'),
    pytest.param(('--samplesLabel', '3-4=B'), 'samples', _labels((3, 'B'), (4, 'B')),
                 id='range_assignment'),
    pytest.param(('--samplesLabel', '4-2=X'), 'samples',
                 _labels((2, 'X'), (3, 'X'), (4, 'X')), id='reversed_range'),
    pytest.param(('--samplesLabel', '1,2=A', 'P'), 'samples', ['A', 'A'] + ['P'] * 6,
                 id='plain_pool_fills_the_rest'),
    pytest.param(('--samplesLabel', r'1\=x', '2=b'), 'samples',
                 ['1=x', 'b'] + ['1=x'] * 6, id='escaped_equals_is_text'),
    pytest.param(('--samplesLabel', '1:red', '2=b'), 'samples',
                 ['1:red', 'b'] + ['1:red'] * 6, id='colon_is_literal'),
    pytest.param(('--samplesLabel', '1=A\\\\B', r'2=C\nD'), 'samples',
                 _labels((1, 'A\\B'), (2, 'C\nD')), id='text_escapes_decode'),
    pytest.param((*SETS, '--zMin', '1', '2'), 'z_min', [1, 2, 1, 2],
                 id='plain_values_recycle'),
    pytest.param((*SETS, '--zMin', '1,2=5', '0'), 'z_min', [5, 5, 0, 0],
                 id='assignment_and_recycled_pool'),
    pytest.param((*SETS, '--zMin', '1,2=5'), 'z_min', [5, 5, 'auto', 'auto'],
                 id='unassigned_without_pool_use_the_default'),
    pytest.param(('--arrangeSamples', '1-2', '4-3'), 'sets', [[1, 2], [4, 3]],
                 id='sample_set_ranges'),
    pytest.param(('--arrangeSamples', '3-1'), 'sets', [[3, 2, 1]],
                 id='reversed_sample_set_range'),
    pytest.param(('--samplesLabel', *[f'wt-{n}' for n in range(1, 9)],
                  '--arrangeSamples', 'wt-1', 'wt-2'), 'sets', [[1], [2]],
                 id='hyphenated_names_are_names'),
    pytest.param(('--regionsLabel', r'1\=A'), 'groups', ['1=A'],
                 id='escaped_region_label'),
])
def test_explicit_assignments_and_ranges(flags, field, expected):
    record = describe('plotMatrixR', ['-m', EIGHT, '--heatmap', '--profile', *flags])
    assert record['problems'] == []
    observed = {
        'samples': lambda: [sample['label'] for sample in record['samples']],
        'z_min': lambda: [bar['scale']['z_min'] for bar in record['colorbars']],
        'sets': lambda: [item['samples'] for item in record['sample_sets']],
        'groups': lambda: [group['label'] for group in record['groups']],
    }[field]()
    assert observed == expected


def test_text_escapes_decode_in_the_drawn_title(tmp_path, monkeypatch):
    figure = drawn_figure(monkeypatch, plotMatrix.main, [
        '-m', EIGHT, '--profile', '--plotTitle', r'Top\nBottom',
        '-o', str(tmp_path / 'plot.png')])
    texts = [text.get_text() for text in figure.findobj(
        lambda artist: hasattr(artist, 'get_text'))]
    assert 'Top\nBottom' in texts


def test_a_sample_in_two_ranged_sets_is_refused():
    with pytest.raises(OptionError, match=r"(?s)'SRR648668\.forward'.*sample set"):
        describe('plotMatrixR', ['-m', EIGHT, '--profile', '--arrangeSamples', '1-2', '2-3'])


def test_out_of_range_assignment_names_option_and_domain():
    record = describe('plotMatrixR', ['-m', EIGHT, '--heatmap', '--arrangeSamples',
                                      '1,2', '3', '--colorList', '1-3=white,red'])
    problem, = [item for item in record['problems'] if item['severity'] == 'error']
    assert (problem['code'], problem['option'], problem['target'], problem['slot']) == (
        'assignment_out_of_range', '--colorList', 'sample set', 3)


def test_samples_label_assignment_uses_sample_domain(tmp_path):
    matrix = 'tests/test_data/prepare_expected/input.gz'
    command = ['--profile', '-m', matrix, '-o', str(tmp_path / 'plot.png'),
               '--samplesLabel', '2=Case']
    record = describe('plotMatrixR', command)
    assert [sample['label'] for sample in record['samples']] == [
        'one', 'Case', 'three']
    plotMatrix.main(command)
    assert (tmp_path / 'plot.png').is_file()


def test_samples_label_out_of_range_names_invoked_alias(tmp_path, capsys):
    command = ['--profile', '-m', 'tests/test_data/prepare_expected/input.gz',
               '-o', str(tmp_path / 'plot.png'), '--sampleLabels', '4=Case']
    problem, = describe('plotMatrixR', command)['problems']
    assert (problem['code'], problem['option'], problem['target'],
            problem['slot']) == ('assignment_out_of_range', '--sampleLabels', 'sample', 4)
    with pytest.raises(SystemExit) as error:
        plotMatrix.main(command)
    assert error.value.code == 2
    err = capsys.readouterr().err
    assert re.search(r'--sampleLabels.*\b4\b.*\b3 samples', err)


def test_sample_set_assignment_out_of_range_names_invoked_alias(tmp_path):
    command = ['--heatmap', '-m', 'tests/test_data/prepare_expected/input.gz',
               '-o', str(tmp_path / 'plot.png'), '--arrangeSamples', '1,2',
               '3', '--colorMap', '1-3=viridis']
    problems = describe('plotMatrixR', command)['problems']
    assert [(problem['code'], problem['option'], problem['slot'])
            for problem in problems if problem['severity'] == 'error'] == [
        ('assignment_out_of_range', '--colorMap', 3)]
    assert re.search(r'--colorMap.*1-3.*\b2 sample sets', problems[0]['message'])


def test_numeric_colon_alias_is_rejected(tmp_path, capsys):
    command = ['--heatmap', '-m',
               'tests/test_data/prepare_expected/input.gz',
               '-o', str(tmp_path / 'plot.png'), '--zMin', '1:0']
    with pytest.raises(SystemExit) as error:
        plotMatrix.main(command)
    assert error.value.code == 2
    assert '1:0' in capsys.readouterr().err


def test_equivalent_color_spellings_draw_the_same_figure(tmp_path):
    base = ['--profile', '-m', 'tests/test_data/prepare_expected/input.gz']
    # The Empty group is plotted now (no header-threshold re-filter).
    colors = ['red', 'blue', 'green']
    plotMatrix.main([*base, '-o', str(tmp_path / 'a.png'), '--colorsPerSample', *colors])
    plotMatrix.main([*base, '-o', str(tmp_path / 'b.png'), '--colors', *colors])
    assert (tmp_path / 'a.png').read_bytes() == (tmp_path / 'b.png').read_bytes()


def _line_colours(tmp_path, monkeypatch, *options):
    """Rendered series colours, in legend order (one per colour slot)."""
    from matplotlib.colors import to_hex
    figure = drawn_figure(monkeypatch, plotMatrix.main, [
        '--profile', '-m', MULTI, '-o', str(tmp_path / 'plot.png'), *options])
    legends = [axis.get_legend() for axis in figure.axes
               if axis.get_legend()] + list(figure.legends)
    colours = []
    for legend in legends:
        for handle in legend.legend_handles:
            colour = to_hex(handle.get_color())
            if colour not in colours:
                colours.append(colour)
    return colours


def _default_line_colours(count):
    from matplotlib import colormaps
    from matplotlib.colors import to_hex
    return [to_hex(colormaps['jet'](index / float(count)))
            for index in range(count)]


# master_multi.mat.gz without --arrangeSamples overlays two group series
# (two colour slots) in every panel.
@pytest.mark.parametrize('assignment, expected', [
    (('1=red', 'blue'), ['#ff0000', '#0000ff']),
    (('2=blue', 'red'), ['#ff0000', '#0000ff']),
    (('2=blue',), [_default_line_colours(2)[0], '#0000ff']),
])
def test_line_colour_assignment_addresses_colour_slots(
        tmp_path, monkeypatch, assignment, expected):
    assert _line_colours(tmp_path, monkeypatch, '--colorsPerSample',
                         *assignment) == expected


def test_line_colour_assignment_colours_one_legend_entry(
        tmp_path, monkeypatch):
    from matplotlib.colors import to_hex
    base = ('--quantiles', '2', '--arrangeSamples', '1,2', '3,4')
    colours = _line_colours(tmp_path, monkeypatch, *base,
                            '--colorsPerSample', '3=red')
    defaults = _default_line_colours(8)
    assert len(colours) == 8
    assert colours[2] == to_hex('red')
    assert [c for i, c in enumerate(colours) if i != 2] == [
        c for i, c in enumerate(defaults) if i != 2]


@pytest.mark.parametrize('options, index, count', [
    ((), 3, 2),
    (('--quantiles', '2', '--arrangeSamples', '1,2', '3,4'), 9, 8),
])
def test_line_colour_assignment_out_of_range_names_slot_count(
        tmp_path, capsys, options, index, count):
    command = ['--profile', '-m', MULTI, '-o', str(tmp_path / 'plot.png'),
               *options, '--colorsPerSample', f'{index}=red']
    with pytest.raises(SystemExit) as error:
        plotMatrix.main(command)
    assert error.value.code == 2
    assert re.search(rf'--colorsPerSample.*\b{index}\b.*\b{count}\b',
                     capsys.readouterr().err)


# --- capability tags (PR E) ------------------------------------------------


MULTI = 'tests/test_heatmapper/master_multi.mat.gz'


def _plot_matrix(tmp_path, *options):
    plotMatrix.main(['-m', MULTI, '-o', str(tmp_path / 'plot.png'),
                     *options])


def _plot_matrix_error(tmp_path, capsys, *options):
    with pytest.raises(SystemExit) as error:
        _plot_matrix(tmp_path, *options)
    assert error.value.code == 2
    return capsys.readouterr().err


def test_plain_line_colours_need_exactly_one_per_series(tmp_path, capsys):
    _plot_matrix(tmp_path, '--profile', '--colorsPerSample', 'red', 'blue')
    err = _plot_matrix_error(tmp_path, capsys, '--profile',
                             '--colorsPerSample', 'red')
    assert re.search(r'--colorsPerSample.*\b2 colours.*\b1 given', err)


def test_too_many_plain_line_colours_warn_and_are_ignored(tmp_path, capsys):
    _plot_matrix(tmp_path, '--profile', '--colors', 'red', 'blue', 'green')
    assert re.search(r'--colors\b.*\b3 colours.*\b2 coloured series.*\b1\b',
                     capsys.readouterr().err)


def test_mixed_line_colours_fill_remaining_series_in_order(tmp_path, capsys):
    base = ('--profile', '--quantiles', '2', '--arrangeSamples', '1,2', '3,4')
    _plot_matrix(tmp_path, *base, '--colorsPerSample', '1=red', *['blue'] * 7)
    assert 'WARNING' not in capsys.readouterr().err
    err = _plot_matrix_error(tmp_path, capsys, *base, '--colorsPerSample',
                             '1=red', 'blue')
    assert re.search(r'--colorsPerSample.*\b1 plain colours.*\b7 series', err)
    _plot_matrix(tmp_path, *base, '--colorsPerSample', '1=red',
                 *['blue'] * 8)
    assert re.search(r'\b8 plain colours.*\b7 series.*\b1\b', capsys.readouterr().err)


def test_line_colour_count_follows_arranged_series(tmp_path, capsys):
    err = _plot_matrix_error(
        tmp_path, capsys, '--profile', '--quantiles', '2',
        '--arrangeSamples', '1,2', '3,4', '--plotColors', 'red', 'blue')
    assert re.search(r'--plotColors.*\b8 colours.*\b2 given', err)


def test_series_heatmap_maps_need_exactly_one_per_panel(tmp_path, capsys):
    base = ('--profile', '--plotType', 'heatmap', '--perGroup')
    panels = describe('plotMatrixR', [
        *base, '-m', MULTI, '-o', str(tmp_path / 'plot.png')])['panels']
    count = len(panels)
    assert count > 1
    _plot_matrix(tmp_path, *base, '--colorsPerSample', *(['Reds'] * count))
    _plot_matrix(tmp_path, *base, '--colorsPerSample', '1=Blues')
    err = _plot_matrix_error(tmp_path, capsys, *base,
                             '--colorsPerSample', 'Reds')
    assert re.search(rf'--colorsPerSample.*\b{count} colour maps.*\b1 given', err)
    _plot_matrix(tmp_path, *base, '--colorsPerSample',
                 *(['Reds'] * (count + 1)))
    assert re.search(rf'\b{count + 1} colour maps.*\b{count} panels.*\b1\b',
                     capsys.readouterr().err)


def test_mixed_series_heatmap_maps_fill_remaining_panels(tmp_path, capsys):
    base = ('--profile', '--plotType', 'heatmap')  # 4 panels
    _plot_matrix(tmp_path, *base, '--colorsPerSample', '1=Blues',
                 *['Reds'] * 3)
    assert 'WARNING' not in capsys.readouterr().err
    err = _plot_matrix_error(tmp_path, capsys, *base, '--colorsPerSample',
                             '1=Blues', 'Reds')
    assert re.search(r'--colorsPerSample.*\b1 plain colour maps.*\b3 panels', err)
    _plot_matrix(tmp_path, *base, '--colorsPerSample', '1=Blues',
                 *['Reds'] * 4)
    assert re.search(r'\b4 plain colour maps.*\b3 panels.*\b1\b', capsys.readouterr().err)
