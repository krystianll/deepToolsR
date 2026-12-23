"""Shared plot preparation against the pinned CLI fixture contract."""
from deeptoolsr.matrix import OwnedMatrix
from tests.helpers.parity import original
import matplotlib.pyplot as plt
from deeptoolsr import computeMatrix
from tests.helpers.bigwig import pyBigWig
from tests.helpers.parity import read_matrix

import gzip
import re
from pathlib import Path

import numpy as np
import pytest

from deeptoolsr import plotHeatmap, plotProfile
from deeptoolsr.matrix import Matrix
from deeptoolsr.prepare import (heatmap_spec, prepare, profile_spec, resolve_prepared_labels)
from tests.helpers.hidden_samples import (
    plot_outputs, write_hidden_sample_matrix)
from tests.helpers.generate_prepare_expected import CASES


FIXTURES = Path(__file__).parent / 'test_data' / 'prepare_expected'


def _args(case, tmp_path):
    tool, options, input_name, _, compressed = CASES[case]
    module = plotHeatmap if tool == 'heatmap' else plotProfile
    suffix = '.gz' if compressed else '.txt'
    argv = ['-m', str(FIXTURES / input_name),
            '-o', str(tmp_path / (case + '.png')),
            '--outFileSortedRegions', str(tmp_path / (case + '.bed')),
            '--outFileNameMatrix', str(tmp_path / (case + suffix)),
            *options]
    args = module.parse_arguments().parse_args(argv)
    return args, heatmap_spec if tool == 'heatmap' else profile_spec


def _run(case, tmp_path):
    args, project = _args(case, tmp_path)
    matrix = Matrix.load(FIXTURES / CASES[case][2], threads=1)
    spec = project(args, matrix.header)
    layout, warnings = prepare(matrix, spec, threads=1)
    labels = resolve_prepared_labels(
        layout, spec, regions_label=args.regionsLabel,
        samples_label=args.samplesLabel,
        show_counts=args.showRegionCounts, header=matrix.header)
    return args, matrix, spec, layout, labels, warnings


def test_small_group_warning_uses_premerge_override(tmp_path, capsys):
    source = tmp_path / 'small.gz'
    make_matrix(source, np.zeros((201, 1)), [0, 1, 201])
    plotProfile.main(['-m', str(source), '-o', str(tmp_path / 'plot.png'),
                      '--sortRegions', 'no', '--regionsLabel', 'Tiny', 'Rest',
                      '--sameGroupLabels', 'merge'])
    err = capsys.readouterr().err
    assert re.search(r"'Tiny'.*too small", err)
    assert 'Rest' not in err


@pytest.mark.parametrize('tool', ['heatmap', 'profile'])
def test_unconsumed_profile_sort_is_skipped(tool, tmp_path):
    module = plotHeatmap if tool == 'heatmap' else plotProfile

    plot_type = '--plotTypeSummaryPlot' if tool == 'heatmap' else '--plotType'

    def table(sort):
        # Bootstrap intervals depend on the row order the run uses.
        path = tmp_path / f'{sort}.tab'
        module.main(['-m', str(FIXTURES / 'input.gz'), '-o', str(tmp_path / 'plot.png'),
                     '--sortRegions', sort, plot_type, 'bootstrap',
                     '--outFileNameData', str(path)])
        return path.read_bytes()

    # Only a drawn heatmap consumes the row order; a profile keeps the input order.
    assert (table('ascend') == table('keep')) is (tool == 'profile')


# From general audit regressions.

def make_matrix(path, values, bounds=None):
    data = np.asarray(values, dtype=np.float32)
    rows, bins = data.shape
    bounds = [0, rows] if bounds is None else bounds
    labels = [f'group{i}' for i in range(len(bounds) - 1)]
    regions = [['chr1', [(i * 10, i * 10 + 5)], f'r{i}', 0, '+', '0'] for i in range(rows)]
    parameters = {'upstream': [0], 'downstream': [0], 'body': [bins], 'unscaled 5 prime': [0], 'unscaled 3 prime': [0], 'ref point': [None], 'bin size': [1], 'sort regions': 'keep', 'sort using': 'mean', 'min threshold': None, 'max threshold': None, 'sample_labels': ['sample'], 'group_labels': labels, 'sample_boundaries': [0, bins], 'group_boundaries': bounds}
    OwnedMatrix.from_compute(parameters, data, regions).save(str(path), compressed=True, threads=1)


def render(tmp_path, values, extra=(), bounds=None, upstream=False):
    source, dest = (tmp_path / 'matrix.gz', tmp_path / 'heatmap.png')
    make_matrix(source, values, bounds)
    args = ['-m', str(source), '-o', str(dest), *extra]
    try:
        if upstream:
            original('plotHeatmap', args)
        else:
            plotHeatmap.main(args)
        assert dest.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    finally:
        plt.close('all')


@pytest.mark.parametrize('route', ['kmeans', 'hclust', 'filterNans', 'input'])
def test_g03_empty_groups(tmp_path, route):
    data = np.tile([1.0, 2.0], (6, 1))
    bounds = None
    if route in ('kmeans', 'hclust'):
        extra = ['--' + route, '3']
    elif route == 'filterNans':
        data[:3] = np.nan
        bounds = [0, 3, 6]
        extra = ['--filterNans', 'any_bin']
    else:
        bounds = [0, 0, 6]
        extra = []
    render(tmp_path, data, extra, bounds)


# From general second audit regressions.

def matrix_args(bw, regions, output, extra=()):
    return ['reference-point', '-S', str(bw), '-R', str(regions), '-o', str(output), '-b', '0', '-a', '10', '-bs', '10', *extra]


def assert_rows(path, names=('one', 'two'), values=(2.0, 7.0)):
    header, rows, observed = read_matrix(path)
    assert [row[3] for row in rows] == list(names)
    np.testing.assert_array_equal(observed, np.asarray(values).reshape(-1, 1))
    return header


def filtered_groups(tmp_path, criterion, extra=()):
    bw, bed, out = (tmp_path / 'signal.bw', tmp_path / 'regions.bed', tmp_path / 'out.gz')
    with pyBigWig.open(str(bw), 'w') as handle:
        handle.addHeader([('chr1', 100)])
        handle.addEntries(['chr1', 'chr1'], [0, 50], ends=[50, 100], values=[0.0, 7.0])
    bed.write_text('chr1\t10\t20\tone\t0\t+\n#zero\nchr1\t60\t70\ttwo\t0\t+\n#signal\n')
    options = {'skipZeros': ['--skipZeros'], 'minimum': ['--minThreshold', '1'], 'maximum': ['--maxThreshold', '1']}
    if criterion == 'blacklist':
        blacklist = tmp_path / 'excluded.bed'
        blacklist.write_text('chr1\t10\t20\n')
        filter_args = ['--blackListFileName', str(blacklist), '--blackListMode', 'hard']
    else:
        filter_args = options[criterion]
    computeMatrix.main(matrix_args(bw, bed, out, [*filter_args, *extra]))
    if criterion == 'maximum':
        assert_rows(out, ['one'], [0])
    else:
        assert_rows(out, ['two'], [7])


@pytest.mark.parametrize('criterion', ['skipZeros', 'minimum', 'maximum', 'blacklist'])
@pytest.mark.parametrize('extra', [[], ['--quiet'], ['--sortRegions', 'no']])
def test_h05_filtering_a_whole_group_does_not_require_quiet(tmp_path, criterion, extra):
    filtered_groups(tmp_path, criterion, extra)


# --arrangeSamples hides samples from every step without its own sample list.

TOOLS = ['plotHeatmapR', 'plotProfileR', 'plotMatrixR']


@pytest.mark.parametrize('tool', TOOLS)
@pytest.mark.parametrize('arrange', [
    pytest.param(['--arrangeSamples', '1', '2'], id='sets'),
    pytest.param(['--perGroup', '--arrangeSamples', '1,2'], id='per_group')])
def test_default_sort_uses_only_drawn_samples(tmp_path, tool, arrange):
    source = write_hidden_sample_matrix(tmp_path / 'source.gz')
    base = [*arrange, '--sortRegions', 'descend']
    runs = iter(range(100))

    def order(*flags):
        out = tmp_path / f'run{next(runs)}'
        return plot_outputs(out, tool, source, *base, *flags)[0]
    hidden_sort = order('--sortUsingSamples', '3')
    # an explicit list may still name the hidden sample
    assert [name for name, _ in hidden_sort][:4] == ['r6', 'r4', 'r2', 'r0']
    drawn_only = order('--sortUsingSamples', '1', '2')
    assert [name for name, _ in drawn_only] == [f'r{i}'
                                                for i in range(7, -1, -1)]
    assert order() == drawn_only, 'default sort used the hidden sample'
    assert order('--sortUsingSamples', '1-2') == drawn_only, 'range'
    assert order('--sortUsingSamples', 'Sample C') == hidden_sort, 'name'
    assert order('--sortUsingSamples', 'Sample A', '2-3') == order(
        '--sortUsingSamples', '1', '2', '3'), 'name and range'


# A range far past the sample count is refused by its ends: it is never
# expanded (a list this long cannot exist) and the message stays one line.
HUGE_RANGE = '1-2000000000000000000'


@pytest.mark.parametrize('flags', [
    pytest.param(['--arrangeSamples', HUGE_RANGE], id='arrangeSamples'),
    pytest.param(['--sortRegions', 'descend', '--sortUsingSamples',
                  HUGE_RANGE], id='sortUsingSamples'),
    pytest.param(['--kmeans', '2', '--clusterUsingSamples', HUGE_RANGE],
                 id='clusterUsingSamples')])
def test_huge_sample_range_is_refused_concisely(tmp_path, capsys, flags):
    source = write_hidden_sample_matrix(tmp_path / 'source.gz')
    output = tmp_path / 'plot.png'
    with pytest.raises(SystemExit) as stopped:
        plotHeatmap.main(['-m', source, '-o', str(output), *flags])
    code = stopped.value.code
    assert code not in (0, None)
    message = (code if isinstance(code, str) else '') + capsys.readouterr().err
    assert 'Traceback' not in message
    assert len(message) < 500, 'the expanded range was printed'
    # It names the offending range or its first sample past the three.
    assert HUGE_RANGE in message or re.search(r'\b4\b', message), message
    assert not output.exists()


@pytest.mark.parametrize('tool', ['plotHeatmapR', 'plotProfileR'])
def test_matrix_output_keeps_only_drawn_samples_in_matrix_order(tmp_path,
                                                                tool):
    source = write_hidden_sample_matrix(tmp_path / 'source.gz')
    _, written = plot_outputs(tmp_path / 'run', tool, source,
                              '--arrangeSamples', '3', '1',
                              '--sortRegions', 'keep')
    # A plain matrix file (an '@' header line, then rows), not a panel
    # expansion: one column block per drawn sample, in matrix order.
    with gzip.open(written, 'rt') as handle:
        assert handle.read(1) == '@'
    header, _, values = read_matrix(written)
    _, _, original_values = read_matrix(source)
    assert header['sample_labels'] == ['Sample A', 'Sample C']
    assert header['sample_boundaries'] == [0, 2, 4]
    np.testing.assert_array_equal(values, original_values[:, [0, 1, 4, 5]])


# Sorting is stable: tied rows keep their input order in both directions,
# and rows without a key stay last (ascend) or first (descend). The group
# has more than 16 rows so numpy's unstable default reorders ties on every
# CPU, not only on x86.

TIED_ROWS = 40


def tied_values():
    """Row i holds i % 3 in every bin; row 5 is all NaN."""
    values = [[i % 3, i % 3] for i in range(TIED_ROWS)]
    values[5] = [np.nan, np.nan]
    return values


def stable_order(method):
    keyed = [i for i in range(TIED_ROWS) if i != 5]
    if method == 'descend':
        ordered = sorted(keyed, key=lambda i: -(i % 3))
        return ['r5'] + [f'r{i}' for i in ordered]
    return [f'r{i}' for i in sorted(keyed, key=lambda i: i % 3)] + ['r5']


@pytest.mark.parametrize('tool', TOOLS)
@pytest.mark.parametrize('using', ['mean', 'max'])
@pytest.mark.parametrize('method', ['ascend', 'descend'])
def test_sort_keeps_tied_rows_in_input_order(tmp_path, tool, using, method):
    source = tmp_path / 'source.gz'
    make_matrix(source, tied_values())
    rows, written = plot_outputs(tmp_path / 'run', tool, source,
                                 '--sortRegions', method,
                                 '--sortUsing', using)
    expected = stable_order(method)
    assert [name for name, _ in rows] == expected
    assert [row[3] for row in read_matrix(written)[1]] == expected


@pytest.mark.parametrize('method', ['ascend', 'descend'])
def test_quantiles_cut_from_stable_order(tmp_path, method):
    source = tmp_path / 'source.gz'
    make_matrix(source, tied_values())
    rows, _ = plot_outputs(tmp_path / 'run', 'plotHeatmapR', source,
                           '--sortRegions', method,
                           '--quantileSortedRegions', '3')
    names = stable_order(method)
    bounds = [0, 13, 26, 40]
    expected = [(name, f'group0_Q{q + 1}')
                for q in range(3) for name in names[bounds[q]:bounds[q + 1]]]
    assert rows == expected


@pytest.mark.parametrize('method', ['ascend', 'descend'])
def test_compute_matrix_sort_keeps_tied_rows_in_input_order(tmp_path,
                                                            method):
    bw, bed, out = (tmp_path / 'signal.bw', tmp_path / 'regions.bed',
                    tmp_path / 'out.gz')
    starts = [i * 10 for i in range(TIED_ROWS)]
    with pyBigWig.open(str(bw), 'w') as handle:
        handle.addHeader([('chr1', TIED_ROWS * 10)])
        handle.addEntries(['chr1'] * TIED_ROWS, starts,
                          ends=[s + 10 for s in starts],
                          values=[float(i % 3) for i in range(TIED_ROWS)])
    bed.write_bytes(''.join(f'chr1\t{s}\t{s + 5}\tr{i}\t0\t+\n'
                            for i, s in enumerate(starts)).encode())
    computeMatrix.main(matrix_args(bw, bed, out, [
        '--sortRegions', method, '--sortUsing', 'mean']))
    direction = -1 if method == 'descend' else 1
    expected = [f'r{i}' for i in sorted(range(TIED_ROWS),
                                        key=lambda i: direction * (i % 3))]
    assert [row[3] for row in read_matrix(out)[1]] == expected
