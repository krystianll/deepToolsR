from deeptoolsr import computeMatrix
from deeptoolsr import computeMatrixOperations as cmo
import gzip
import json
import os
import shutil

import numpy as np
import pytest

from deeptoolsr.matrix import Matrix
from tests.helpers.bigwig import pyBigWig
from tests.helpers.matrix_header import matrix_header
from tests.helpers.parity import read_matrix


TEST_DATA = os.path.join(os.path.dirname(__file__), 'test_data')
SOMEGENES = os.path.join(TEST_DATA, 'somegenes.txt.gz')


def parse_matrix_text(path):
    """Header, region columns and values of a matrix file, parsed here."""
    with gzip.open(path, 'rt') as handle:
        header = json.loads(handle.readline()[1:])
        fields = [line.rstrip().split('\t') for line in handle if line.strip()]
    return header, [row[:6] for row in fields], np.array([[float(x) for x in row[6:]]
                                                         for row in fields])


def subset(source, output, *options):
    cmo.main(['subset', '-m', str(source), '-o', str(output), '--samples', 'signal', *options])


def test_matrix_round_trip_matches_independently_parsed_file(tmp_path):
    output = tmp_path / 'out.gz'
    subset(SOMEGENES, output)
    header, rows, values = parse_matrix_text(SOMEGENES)
    out_header, out_rows, out_values = read_matrix(output)
    assert out_rows == rows
    assert out_header['sample_boundaries'] == header['sample_boundaries']
    np.testing.assert_allclose(out_values, values, atol=1e-6, equal_nan=True)


def test_parallel_round_trip_with_multiblock_regions(tmp_path):
    rows = 17
    signal = np.arange(400, dtype=float)
    signal[60:63] = np.nan  # region3's first block
    track, bed, computed, copied = (tmp_path / name for name in (
        'signal.bw', 'regions.bed', 'computed.gz', 'copied.gz'))
    with pyBigWig.open(str(track), 'w') as bw:
        bw.addHeader([('chr1', 400)])
        starts = [i for i in range(400) if np.isfinite(signal[i])]
        bw.addEntries(['chr1'] * len(starts), starts, ends=[i + 1 for i in starts],
                      values=[signal[i] for i in starts])
    bed.write_text(''.join(
        f'chr1\t{r * 20}\t{r * 20 + 10}\tregion{r}\t0\t{"-" if r % 2 else "+"}'
        f'\t{r * 20}\t{r * 20 + 10}\t0\t2\t3,3\t0,7\n' for r in range(rows)))
    computeMatrix.main(['scale-regions', '-S', str(track), '-R', str(bed), '--metagene',
                        '--regionBodyLength', '5', '-bs', '1', '-o', str(computed),
                        '-p', '4', '--quiet'])
    subset(computed, copied, '-p', '4')

    _, regions, values = read_matrix(computed)
    assert regions == [['chr1', f'{r * 20},{r * 20 + 7}', f'{r * 20 + 3},{r * 20 + 10}',
                        f'region{r}', '0.0', '-' if r % 2 else '+'] for r in range(rows)]
    assert set(np.argwhere(np.isnan(values))[:, 0]) == {3}
    _, copied_regions, copied_values = read_matrix(copied)
    assert copied_regions == regions
    np.testing.assert_array_equal(copied_values, values)


def test_nan_is_written_as_nan_text(tmp_path):
    source, output = tmp_path / 'source.gz', tmp_path / 'out.gz'
    write_matrix(source, 'chr1\t0\t2\tr\t0\t+\tnan\t2\n')
    cmo.main(['transform', '-m', str(source), '--add', '1', '-o', str(output)])
    with gzip.open(output, 'rt') as handle:
        handle.readline()
        missing, value = handle.readline().rstrip('\n').split('\t')[6:]
    assert missing == 'nan' and float(value) == 3


def test_plain_matrix_round_trip_is_selected_by_output_suffix(tmp_path):
    output = tmp_path / 'matrix.mat'
    subset(SOMEGENES, output)
    data = output.read_bytes()
    assert data.startswith(b'@')
    with open(output) as handle:
        header = json.loads(handle.readline()[1:])
        fields = [line.rstrip().split('\t') for line in handle if line.strip()]
    source_header, rows, values = parse_matrix_text(SOMEGENES)
    assert [row[:6] for row in fields] == rows
    assert header['sample_labels'] == source_header['sample_labels']
    np.testing.assert_allclose([[float(x) for x in row[6:]] for row in fields], values,
                               atol=1e-6, equal_nan=True)


@pytest.mark.parametrize('compressed', [False, True])
def test_matrix_header_escapes_control_characters_in_labels(
        tmp_path, compressed):
    sample_labels = ['sample0\nline\tcolumn\\slash\rreturn']
    group_labels = ['group0\nline\tcolumn\\slash\rreturn']
    output = tmp_path / ('matrix.mat.gz' if compressed else 'matrix.mat')

    cmo.main(['relabel', '-m', SOMEGENES, '-o', str(output),
              '--groupLabels', *group_labels, '--sampleLabels', *sample_labels])

    opener = gzip.open if compressed else open
    with opener(output, 'rt', newline='') as handle:
        header_line = handle.readline()
        assert handle.readline()  # the first body row was not absorbed
    assert header_line.startswith('@')
    assert header_line.endswith('\n')
    assert header_line.count('\n') == 1
    assert '\r' not in header_line
    parsed = json.loads(header_line[1:])
    assert parsed['sample_labels'] == sample_labels
    assert parsed['group_labels'] == group_labels


def test_matrix_input_compression_is_detected_from_magic_not_suffix(tmp_path):
    disguised, output = tmp_path / 'compressed-without-gz.mat', tmp_path / 'out.gz'
    shutil.copyfile(SOMEGENES, disguised)

    subset(disguised, output)

    np.testing.assert_allclose(read_matrix(output)[2], parse_matrix_text(SOMEGENES)[2],
                               atol=1e-6, equal_nan=True)


# From read validation regressions.

ROW = 'chr1\t0\t2\tr\t0\t+\t1\t2\n'


OLD = b'previous successful output'


@pytest.fixture()
def validation_isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path / 'config'))


def write_matrix(path, body=ROW, header=None):
    text = '@' + json.dumps(matrix_header() if header is None else header) + '\n' + body
    path.write_bytes(gzip.compress(text.encode()))


def operate(operation, source, output, threads=1):
    args = {'filterStrand': ['--strand', '+'], 'subset': ['--samples', 'sample'], 'reorder': ['--samples', 'sample'], 'mask': ['--onFilterFail', 'maskSample'], 'drop': [], 'relabel': ['--sampleLabels', 'new'], 'rbind': ['--sameGroupLabels', 'separate'], 'cbind': ['--blind']}
    if operation == 'read':
        return Matrix.load(source, threads=threads)
    if operation == 'info':
        return cmo.main(['info', '-m', str(source)])
    command = 'filterValues' if operation in ('mask', 'drop') else operation
    cmo.main([command, '-m', str(source), *([str(source)] if operation in ('rbind', 'cbind') else []), '-o', str(output), *args[operation], *(['-p', str(threads)] if operation not in ('relabel',) else [])])


def expect_rejection(operation, source, output):
    output.write_bytes(OLD)
    try:
        operate(operation, source, output)
    except (ValueError, RuntimeError, OverflowError, EOFError, OSError, SystemExit):
        assert output.read_bytes() == OLD
        return
    pytest.fail(f'{operation} accepted malformed input; old output preserved: {output.read_bytes() == OLD}')


@pytest.mark.usefixtures('validation_isolated_config')
@pytest.mark.parametrize('processors', [1, 3])
@pytest.mark.parametrize('encoding', ['plain', 'gzip', 'members'])
@pytest.mark.parametrize('ending', ['lf', 'crlf', 'no_final_newline'])
@pytest.mark.parametrize('operation', ['read', 'subset', 'mask'])
def test_valid_matrix_encodings_and_line_endings(tmp_path, monkeypatch, processors, encoding, ending, operation):
    header = '@' + json.dumps(matrix_header()) + '\n'
    body = ROW
    if ending == 'crlf':
        header, body = (header.replace('\n', '\r\n'), body.replace('\n', '\r\n'))
    elif ending == 'no_final_newline':
        body = body.rstrip('\n')
    data = (header + body).encode()
    if encoding == 'gzip':
        data = gzip.compress(data)
    elif encoding == 'members':
        data = gzip.compress(header.encode() + body[:7].encode()) + gzip.compress(body[7:].encode())
    source, output = (tmp_path / 'input.dat', tmp_path / 'out.gz')
    source.write_bytes(data)
    result = operate(operation, source, output, processors)
    if operation != 'read':
        result = Matrix.load(output, threads=1)
    np.testing.assert_array_equal(result.values, [[1.0, 2.0]])


@pytest.mark.usefixtures('validation_isolated_config')
@pytest.mark.parametrize('operation', ['read', 'filterStrand', 'subset', 'mask', 'drop'])
def test_bad_gzip_crc_is_rejected_and_output_preserved(tmp_path, operation):
    source, output = (tmp_path / 'bad.gz', tmp_path / 'out.gz')
    write_matrix(source)
    data = bytearray(source.read_bytes())
    data[-8] ^= 1
    source.write_bytes(data)
    expect_rejection(operation, source, output)


@pytest.mark.usefixtures('validation_isolated_config')
@pytest.mark.parametrize('removed_bytes', [4, 8])
@pytest.mark.parametrize('operation', ['read', 'filterStrand', 'subset', 'mask', 'drop'])
def test_incomplete_gzip_footer_must_abort(tmp_path, operation, removed_bytes):
    source, output = (tmp_path / 'truncated.gz', tmp_path / 'out.gz')
    write_matrix(source)
    source.write_bytes(source.read_bytes()[:-removed_bytes])
    with pytest.raises(EOFError):
        gzip.decompress(source.read_bytes())
    expect_rejection(operation, source, output)


@pytest.mark.usefixtures('validation_isolated_config')
@pytest.mark.parametrize('body', ['', ROW * 2], ids=['too_few', 'too_many'])
@pytest.mark.parametrize('operation', ['info', 'filterStrand', 'subset', 'reorder', 'mask', 'drop',
                                       'relabel', 'rbind', 'cbind'])
def test_streaming_row_count_must_match_header(tmp_path, operation, body):
    source, output = (tmp_path / 'bad.gz', tmp_path / 'out.gz')
    write_matrix(source, body)
    expect_rejection(operation, source, output)


@pytest.mark.usefixtures('validation_isolated_config')
@pytest.mark.parametrize('body', [ROW.rstrip() + '\t3\n', ROW.replace('\t0\t2\t', '\t5\t2\t'), ROW.replace('\t2\n', '\toops\n')], ids=['extra_bin', 'reversed_block', 'invalid_number'])
@pytest.mark.parametrize('operation', ['info', 'filterStrand', 'subset', 'relabel', 'rbind',
                                       'cbind'])
def test_streaming_rows_must_be_valid(tmp_path, operation, body):
    source, output = (tmp_path / 'bad.gz', tmp_path / 'out.gz')
    write_matrix(source, body)
    expect_rejection(operation, source, output)


@pytest.mark.usefixtures('validation_isolated_config')
@pytest.mark.parametrize('operation', ['subset', 'reorder'])
def test_shared_sample_geometry_works_for_gzip_output(tmp_path, operation):
    source = tmp_path / 'two_samples.gz'
    header = {**matrix_header(), 'sample_labels': ['a', 'b'], 'sample_boundaries': [0, 2, 4]}
    write_matrix(source, ROW.rstrip() + '\t3\t4\n', header)
    plain = tmp_path / 'plain.mat'
    cmo.main([operation, '-m', str(source), '-o', str(plain), '--samples', 'b'])
    matrix = Matrix.load(plain, threads=1)
    np.testing.assert_array_equal(matrix.values, [[3.0, 4.0]])
    compressed = tmp_path / 'compressed.gz'
    cmo.main([operation, '-m', str(source), '-o', str(compressed), '--samples', 'b'])
    matrix = Matrix.load(compressed, threads=1)
    np.testing.assert_array_equal(matrix.values, [[3.0, 4.0]])
