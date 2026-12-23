"""deepToolsR: deepTools rebuilt around a native core."""

from deeptoolsr.api import (
    DeepToolsRWarning, Matrix, MatrixRows, ProfileStatistics, RegionSignal,
    describe_plot, order_regions, plot_matrix, profile_statistics, read_matrix,
    region_groups, region_signal)

__all__ = ["DeepToolsRWarning", "Matrix", "MatrixRows", "ProfileStatistics",
           "RegionSignal", "describe_plot", "order_regions", "plot_matrix",
           "profile_statistics", "read_matrix", "region_groups",
           "region_signal"]
