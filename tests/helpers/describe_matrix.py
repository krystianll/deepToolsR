"""A small matrix file with repeated sample labels, for describe tests."""

import json

import numpy as np

from deeptoolsr import _compute_matrix_io


def write_describe_matrix(path, *, mixed=False):
    """Two groups; samples 1 and 2 share a label; sample 3 may be scaled."""
    values = np.arange(4 * 8, dtype=np.float32).reshape(4, 8) / 10 + 1
    regions = [['chr1', [(i * 20, i * 20 + 10)], f'region{i}', i, '+', '0']
               for i in range(4)]
    header = {
        'sample_labels': ['Sample A', 'Sample A', 'Sample B'],
        'sample_boundaries': [0, 2, 4, 8] if mixed else [0, 2, 4, 6],
        'group_labels': ['GENE1', 'GENE2'], 'group_boundaries': [0, 2, 4],
        'bin size': [1, 1, 1], 'upstream': [1, 1, 1],
        'body': [0, 0, 2 if mixed else 0], 'downstream': [1, 1, 1],
        'unscaled 5 prime': [0, 0, 0], 'unscaled 3 prime': [0, 0, 0],
        'ref point': ['TSS', 'TSS', None if mixed else 'TSS'],
        'min threshold': None, 'max threshold': None, 'sort regions': 'no',
        'sort using': 'mean', 'proc number': 1}
    if not mixed:
        values = values[:, :6]
    _compute_matrix_io.write_matrix(
        str(path), json.dumps(header), regions, values, 1)
    return str(path)


def write_three_group_matrix(path, values, groups=('GENE1', 'GENE2', 'GENE3'), bounds=None):
    """Two samples; three region groups of 10 rows each by default."""
    rows = len(values)
    bounds = bounds or [0, 10, 20, rows]
    regions = [['chr1', [(i * 20, i * 20 + 10)], f'region{i}', i, '+', '0']
               for i in range(rows)]
    header = {
        'sample_labels': ['Sample A', 'Sample B'],
        'sample_boundaries': [0, 2, 4],
        'group_labels': list(groups), 'group_boundaries': bounds,
        'bin size': [1], 'upstream': [1], 'body': [0], 'downstream': [1],
        'unscaled 5 prime': [0], 'unscaled 3 prime': [0],
        'ref point': ['TSS'], 'min threshold': None, 'max threshold': None,
        'sort regions': 'no', 'sort using': 'mean', 'proc number': 1}
    _compute_matrix_io.write_matrix(
        str(path), json.dumps(header), regions,
        np.asarray(values, dtype=np.float32), 1)
    return str(path)
