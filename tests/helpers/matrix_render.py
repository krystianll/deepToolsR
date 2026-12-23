"""Render a plotMatrixR command and keep what the figure builder drew."""

from pathlib import Path

from deeptoolsr import plotMatrix
from deeptoolsr.describe import describe

MATRIX = Path(__file__).parents[1] / 'test_heatmapper' / 'master_multi.mat.gz'


def render_matrix(tmp_path, monkeypatch, *flags):
    """Capture the real builder result while the command saves a real PNG."""
    built = {}
    original = plotMatrix.build_matrix_figure

    def capture(matrix, layout, labels, plan, spec, prepared, run, extents,
                **kwargs):
        figure, solution = original(
            matrix, layout, labels, plan, spec, prepared, run, extents,
            **kwargs)
        built.update(figure=figure, solution=solution, layout=layout,
                     plan=plan, prepared=prepared, spec=spec)
        return figure, solution

    argv = ['-m', str(MATRIX), '-o', str(tmp_path / 'matrix.png'),
            '-p', '1', '--dpi', '100', '--sortRegions', 'no', *flags]
    with monkeypatch.context() as patch:
        patch.setattr(plotMatrix, 'build_matrix_figure', capture)
        plotMatrix.main(argv)
    gids = [axis.get_gid() for axis in built['figure'].axes]
    assert all(gids)
    assert len(gids) == len(set(gids))
    assert set(gids) <= set(built['solution'].rects)
    built['png'] = (tmp_path / 'matrix.png').read_bytes()
    built['describe'] = describe('plotMatrixR', argv)
    return built
