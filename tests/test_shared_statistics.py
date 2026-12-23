"""Shared kernels preserve independent numerical and public option contracts."""

import numpy as np
import pytest

from deeptoolsr import _statistics, stats as kernels
from deeptoolsr.stats import bootstrap_ci
from tests.helpers.statistics_reference import statistic_reference


@pytest.mark.parametrize('statistic', kernels.STATISTIC_CHOICES['profile'])
@pytest.mark.parametrize('layout', ['plain', 'masked', 'reversed'])
@pytest.mark.parametrize('processors', [1, 3])
def test_bootstrap_center_and_interval_share_preparation(statistic, layout, processors):
    data = np.array([[0, -4, np.nan, 0], [2, -2, np.nan, 0],
                     [8, 0, np.nan, np.nan], [np.nan, -8, np.nan, 0]], dtype=np.float64)
    if layout == 'masked':
        data[0, 1] = np.nan
    elif layout == 'reversed':
        data = data[::-1, ::-1]
    before = np.ma.filled(data, np.nan).copy()
    expected = [statistic_reference(column, statistic, pc=1, trim=.25)
                for column in before.T]
    kwargs = dict(pseudocount=-1, trim_perc=.25, n_resamples=80, seed=9,
                  threads=processors)
    center, lower, upper = bootstrap_ci(data, statistic, include_center=True, **kwargs)
    standalone = bootstrap_ci(data, statistic, **kwargs)
    np.testing.assert_allclose(np.ma.filled(center, np.nan), expected,
                               rtol=3e-14, atol=3e-14, equal_nan=True)
    np.testing.assert_array_equal([lower, upper], standalone)
    np.testing.assert_array_equal(np.ma.filled(data, np.nan), before)


def test_bin_and_filter_capabilities_keep_deliberately_removed_std_out():
    assert set(kernels.STATISTIC_CHOICES['bin']) == {'mean', 'median', 'min', 'max', 'sum'}
    assert set(kernels.STATISTIC_CHOICES['filter']) == set(_statistics.filter_statistics)
    assert 'std' in kernels.STATISTIC_CHOICES['profile']
    assert 'std' not in kernels.STATISTIC_CHOICES['filter']
