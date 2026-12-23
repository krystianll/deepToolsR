"""The figure a plot command draws, read back after the command saved it."""

from deeptoolsr import plotMatrix


def drawn_figure(monkeypatch, main, argv):
    """Run ``main(argv)`` (a plot command's entry point) and return the
    Matplotlib figure it drew and saved."""
    drawn = {}
    original = plotMatrix.build_matrix_figure

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        drawn['figure'] = result[0]
        return result

    with monkeypatch.context() as patch:
        patch.setattr(plotMatrix, 'build_matrix_figure', capture)
        main(argv)
    return drawn['figure']
