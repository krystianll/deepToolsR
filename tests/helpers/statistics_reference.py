"""Independent per-series statistics (numpy, scipy and math), for oracles."""

import math

import numpy as np
from scipy import stats


def geom_reference(values, pc):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    sign = np.sign(math.fsum(values) / len(values))
    shifted = sign * values + pc
    shifted = shifted[shifted > 0]
    if not len(shifted):
        return np.nan
    return sign * (math.exp(math.fsum(map(math.log, shifted)) / len(shifted)) - pc)


def statistic_reference(values, statistic, pc=1.0, trim=0.2):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan
    if statistic == 'geom_mean':
        return geom_reference(values, pc)
    if statistic == 'trim_mean':
        return stats.trim_mean(values, trim)
    return getattr(np, statistic)(values)
