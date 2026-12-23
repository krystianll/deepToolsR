"""The smallest valid matrix-file header, for hand-written matrix files."""


def matrix_header(rows=1, bins=2):
    return {
        'group_boundaries': [0, rows],
        'sample_boundaries': [0, bins],
        'group_labels': ['group'],
        'sample_labels': ['sample'],
        'bin size': [1],
        'upstream': [1],
        'body': [0],
        'downstream': [1],
        'unscaled 5 prime': [0],
        'unscaled 3 prime': [0],
        'ref point': ['TSS'],
    }
