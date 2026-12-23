import pytest

from deeptoolsr import computeMatrix
from deeptoolsr import computeMatrixOperations


def test_matrix_help_uses_r_command_names():
    matrix_help = computeMatrix.parse_arguments().format_help()
    operations_help = computeMatrixOperations.parse_arguments().format_help()

    assert "$ computeMatrixR reference-point --help" in matrix_help
    assert "$ computeMatrixR scale-regions --help" in matrix_help
    assert "computeMatrixOperationsR subset" in operations_help
    assert "computeMatrixOperationsR transform -h" in operations_help


def test_compute_matrix_without_a_command_shows_help(capsys):
    for argv, expected in (([], 'computeMatrixR reference-point --help'),
                           (['scale-regions'], '--regionsFileName')):
        with pytest.raises(SystemExit) as stop:
            computeMatrix.process_args(argv)
        assert stop.value.code == 0
        assert expected in capsys.readouterr().out
    with pytest.raises(SystemExit) as stop:
        computeMatrix.process_args(['--config', 'auto'])
    assert stop.value.code == 2
    assert 'choose a command' in capsys.readouterr().err
