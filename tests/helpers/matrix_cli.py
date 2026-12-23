"""Run the matrix and bigWig command-line tools the way a user does."""

import os
import subprocess
import sys

import numpy as np

from deeptoolsr import computeMatrix
from deeptoolsr.matrix import OwnedMatrix
from tests.helpers.parity import read_matrix


def compute_matrix(output, scores, regions, *options, mode="reference-point"):
    """Run computeMatrixR in-process and return read_matrix(output)."""
    computeMatrix.main([mode, "-S", *map(str, scores), "-R", *map(str, regions),
                        "-o", str(output), "--quiet", "-p", "1", *map(str, options)])
    return read_matrix(output)


_CHILD = (
    "import sys\n"
    "try:\n"
    "    import resource\n"
    "    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
    "except ImportError:\n"
    "    pass\n"
    "from importlib import import_module\n"
    "import_module('deeptoolsr.' + sys.argv[1]).main(sys.argv[2:])\n"
)


def run_tool_child(tool, *args, timeout=60):
    """Run deeptoolsr.<tool>.main(args) in a fresh interpreter, so a native
    crash fails the test (negative return code) instead of the test run."""
    # The tool prints file-derived text; a Windows pipe would default to cp1252.
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-c", _CHILD, tool, *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8",
                          timeout=timeout, env=env)


def write_multigroup_matrix(path, data, group_boundaries, sample_boundaries,
                            group_labels, sample_labels):
    n = data.shape[0]
    regions = [['chr1', [(i, i + 1)], 'r%d' % i, 0, '+', '0'] for i in range(n)]
    ns = len(sample_labels)
    parameters = {
        'upstream': [0] * ns, 'downstream': [0] * ns,
        'body': [sample_boundaries[i + 1] - sample_boundaries[i] for i in range(ns)],
        'unscaled 5 prime': [0] * ns, 'unscaled 3 prime': [0] * ns,
        'ref point': [None] * ns, 'bin size': [1] * ns,
        'sort regions': 'keep', 'sort using': 'mean',
        'sample_labels': list(sample_labels), 'group_labels': list(group_labels),
        'sample_boundaries': list(sample_boundaries),
        'group_boundaries': list(group_boundaries),
    }
    OwnedMatrix.from_compute(parameters, data.astype(np.float32), regions).save(
        str(path), compressed=str(path).endswith('.gz'), threads=1)
