"""Measurement shortcuts must not change any layout result."""
import pytest

from deeptoolsr.plotting import legend
from deeptoolsr.plotting.legend import LegendEntrySpec, measure_legend
from deeptoolsr.plotting.scene import MatplotlibMeasureContext


def _entries(count, word):
    return [LegendEntrySpec('{} {}'.format(word, index), 'red')
            for index in range(count)]


def _full_search(context, entries, location, maximum):
    """The descending column search, trying every column count."""
    columns = (range(len(entries), 0, -1)
               if location in ('above', 'below') else [1])
    for ncols in columns:
        size = legend._measure(context, tuple(entries), ncols, None,
                               legend.DEFAULT_GEOMETRY)
        if size.width <= maximum:
            break
    return size, ncols


@pytest.mark.parametrize('maximum', [60.0, 120.0, 250.0, 1000.0])
def test_legend_column_search_matches_the_full_search(maximum):
    context = MatplotlibMeasureContext()
    entries = _entries(6, 'key')
    measured = measure_legend(context, entries, 'above', maximum)
    assert (measured.size, measured.ncols) == _full_search(
        context, entries, 'above', maximum)
