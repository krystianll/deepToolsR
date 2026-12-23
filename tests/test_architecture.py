"""Expected architecture rules, checked in fresh Python processes."""

import subprocess
import sys

import pytest


IMPORT_STATE = '''
import importlib
import pkgutil
import matplotlib
import numpy as np

def state():
    return {
        'backend': matplotlib.get_backend(),
        'rcParams': {key: repr(value) for key, value in matplotlib.rcParams.items()},
        'numpy_errors': np.geterr(),
        'colormaps': sorted(matplotlib.colormaps),
    }

before = state()
import deeptoolsr
for entry in pkgutil.walk_packages(deeptoolsr.__path__, 'deeptoolsr.'):
    importlib.import_module(entry.name)
after = state()
changed = [key for key in before if before[key] != after[key]]
assert not changed, 'import changed ' + ', '.join(changed)
'''


@pytest.mark.parametrize('code', [
    IMPORT_STATE,
], ids=['import-state'])
def test_architecture(code):
    result = subprocess.run([sys.executable, '-c', code],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
