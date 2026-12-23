"""Frozen matrix and projected row operations against pinned CLI bytes."""
import bz2
from deeptoolsr import computeMatrixOperations as cmo
from deeptoolsr import computeMatrix
from tests.helpers.bigwig import pyBigWig
from tests.helpers.parity import read_matrix

import gzip
from pathlib import Path

import numpy as np
import pytest


FIXTURES = Path(__file__).parent / 'test_data' / 'prepare_expected'


# From general second audit regressions.

def signal(tmp_path):
    path = tmp_path / 'signal.bw'
    with pyBigWig.open(str(path), 'w') as bw:
        bw.addHeader([('chr1', 100)])
        bw.addEntries(['chr1', 'chr1'], [0, 50], ends=[50, 100], values=[2.0, 7.0])
    return path


def matrix_args(bw, regions, output, extra=()):
    return ['reference-point', '-S', str(bw), '-R', str(regions), '-o', str(output), '-b', '0', '-a', '10', '-bs', '10', *extra]


def assert_rows(path, names=('one', 'two'), values=(2.0, 7.0)):
    header, rows, observed = read_matrix(path)
    assert [row[3] for row in rows] == list(names)
    np.testing.assert_array_equal(observed, np.asarray(values).reshape(-1, 1))
    return header


def suffix_bed(tmp_path, kind):
    path = tmp_path / 'regions.bed'
    if kind == 'groups':
        path.write_text('chr1\t10\t20\tone\t0\t+\n#genes\nchr1\t60\t70\ttwo\t0\t+\n#genes_antisense\n')
        return (path, ['one', 'two'])
    path.write_text('chr1\t10\t20\tone\t0\t+\nchr1\t60\t70\ttwo_antisense\t0\t+\n#genes_antisense\n')
    return (path, ['one', 'two_antisense'])


@pytest.mark.parametrize('kind', ['groups', 'row'])
@pytest.mark.parametrize('options', [[], ['--quiet'], ['--sortRegions', 'no']],
                         ids=['keep', 'keep_quiet', 'no_sort'])
def test_h01_keep_preserves_literal_antisense_names(tmp_path, kind, options):
    bw = signal(tmp_path)
    regions, names = suffix_bed(tmp_path, kind)
    out = tmp_path / 'out.gz'
    computeMatrix.main(matrix_args(bw, regions, out, options))
    assert_rows(out, names)


@pytest.mark.parametrize('kind', ['groups', 'row'])
def test_h01_explicit_sort_preserves_literal_antisense_names(tmp_path, kind):
    bw = signal(tmp_path)
    regions, names = suffix_bed(tmp_path, kind)
    source, out = (tmp_path / 'source.gz', tmp_path / 'out.gz')
    computeMatrix.main(matrix_args(bw, regions, source, ['--sortRegions', 'no']))
    cmo.main(['sort', '-m', str(source), '-R', str(regions), '-o', str(out)])
    assert_rows(out, names)


def compressed_bed(tmp_path, compression):
    text = b'chr1\t60\t70\ttwo\t0\t+\nchr1\t10\t20\tone\t0\t+\n'
    path = tmp_path / ('regions.bed' + ('.' + compression if compression else ''))
    path.write_bytes(gzip.compress(text) if compression == 'gz' else bz2.compress(text) if compression == 'bz2' else text)
    return path


@pytest.mark.parametrize('route', ['compute', 'source_sort', 'output_sort'])
def test_generated_groups_preserve_literal_suffixes_and_group_collisions(tmp_path, route):
    bw = signal(tmp_path)
    minus = tmp_path / 'minus.bw'
    with pyBigWig.open(str(minus), 'w') as handle:
        handle.addHeader([('chr1', 100)])
        handle.addEntries(['chr1'], [0], ends=[100], values=[11.0])
    bed = tmp_path / 'collisions.bed'
    bed.write_text('chr1\t60\t70\ttwo_antisense\t0\t+\nchr1\t10\t20\tone\t0\t+\n#genes\nchr1\t20\t30\tliteral_antisense\t0\t+\n#genes_antisense\n')
    source, out = (tmp_path / 'source.gz', tmp_path / 'out.gz')
    output_bed = tmp_path / 'output.bed'
    computeMatrix.main(matrix_args(bw, bed, source, ['--scoreFileNameMinus', str(minus), '--antisense', 'as_groups', '--sortRegions', 'no' if route == 'source_sort' else 'keep', '--outFileSortedRegions', str(output_bed)]))
    if route != 'compute':
        cmo.main(['sort', '-m', str(source), '-R', str(output_bed if route == 'output_sort' else bed), '-o', str(out)])
    else:
        out = source
    header = assert_rows(out, ['two_antisense', 'one', 'two_antisense_antisense', 'one_antisense', 'literal_antisense', 'literal_antisense_antisense'], [7, 2, 11, 11, 2, 11])
    assert header['group_labels'] == ['genes', 'genes_antisense_r1', 'genes_antisense', 'genes_antisense_antisense']
    assert header['group_boundaries'] == [0, 2, 4, 5, 6]
    assert header['antisense_group_sources'] == {'genes_antisense_r1': 'genes', 'genes_antisense_antisense': 'genes_antisense'}


@pytest.mark.parametrize('quiet', [False, True])
@pytest.mark.parametrize('filter_option', ['--skipZeros', '--minThreshold'])
def test_generated_group_survives_when_entire_source_group_is_filtered(tmp_path, quiet, filter_option):
    plus, minus = (tmp_path / 'plus.bw', tmp_path / 'minus.bw')
    for path, value in [(plus, 0.0), (minus, 7.0)]:
        with pyBigWig.open(str(path), 'w') as handle:
            handle.addHeader([('chr1', 100)])
            handle.addEntries(['chr1'], [0], ends=[100], values=[value])
    bed, out = (compressed_bed(tmp_path, None), tmp_path / 'out.gz')
    options = [filter_option] + (['1'] if filter_option == '--minThreshold' else [])
    if quiet:
        options.append('--quiet')
    computeMatrix.main(matrix_args(plus, bed, out, ['--scoreFileNameMinus', str(minus), '--antisense', 'as_groups', *options]))
    assert_rows(out, ['two_antisense', 'one_antisense'], [7, 7])


@pytest.mark.parametrize('missing', [False, True])
def test_partial_row_selection_preserves_nan_values(tmp_path, missing):
    from deeptoolsr.matrix import Matrix, OwnedMatrix
    values = np.array([[2.0, np.nan], [7.0, 4.0]], dtype=np.float32)
    if missing:
        values[1, 1] = np.nan
    regions = [['chr1', [(10, 20)], 'one', 0, '+', '0'], ['chr1', [(60, 70)], 'two', 0, '+', '0']]
    params = {'group_labels': ['genes'], 'group_boundaries': [0, 2], 'sample_labels': ['sample'], 'sample_boundaries': [0, 2], 'upstream': [0], 'downstream': [0], 'body': [2], 'unscaled 5 prime': [0], 'unscaled 3 prime': [0], 'ref point': [None], 'bin size': [1]}
    matrix = OwnedMatrix.from_compute(params, values, regions)
    bed = tmp_path / 'select.bed'
    bed.write_text('chr1\t60\t70\ttwo\t0\t+\n')
    order = cmo.sortMatrix(matrix, [str(bed)], 'transcript', 'transcript_id')
    assert order == [1]
    output = tmp_path / 'selected.gz'
    matrix.save(output, compressed=True, threads=1, row_order=order)
    selected = Matrix.load(output, 1)
    assert selected.regions[0][2] == 'two'
    assert selected.values[0, 0] == 7
    if missing:
        assert np.isnan(selected.values[0, 1])
    else:
        assert selected.values[0, 1] == 4
