"""Role-keyed rendered-output baselines for the plotting engine.

Old axes → role gids (indices in the new roles are 1-based):

  heatmap data / summary-data-i → cell/1/c/block/k / cell/1/c/profile
  sample-title-slot-i → cell/1/c/title
  region-label-slot-i → label/stack/1/1/k
  heatmap-y-label-slot-c → label/heatmap_y/1/column
  merged-x-axis-label-slot → label/x/first-column/run
  summary-y-label-slot → label/y/1/1
  colorbar-below-i → colorbar/cell/start-cell
  colorbar-right-i, colorbar-below-common-i → colorbar/figure/i
  colorbar-label-i → colorbar_title/cell/start-cell (below), or
                     colorbar_title/figure/i (side or below-common)
  unnamed sort indicator / summary legend → indicator / legend/figure/1
  profile data / series-heatmap data → cell/r/c/profile
  series-heatmap colorbar → colorbar/cell/cell-index
  profile-panel-title-slot → cell/r/c/title
  shared-scope-legend-slot → legend/scope/owner
  subplot-row-label-slot-r → label/row/r
  merged-x/y-axis-label-slot → label/x or y/anchor/run
  unnamed panel/common legend → legend/cell/index or legend/figure/1
  unnamed figure title → title

The digest detects pixel changes; the role rects identify the placed axes
that moved. Label selections are read from the independently pinned solver
snapshot, never recomputed while recording a figure.

Digests depend on the renderer and Python environment, so the baseline file
keys them by platform, architecture and library versions. Tests skip when the
current environment has no digest, or fail under ``--require-pixels``.
Regenerate with::

    pytest tests/test_plot_baselines.py --rebaseline

The geometry summaries are compared on every environment, since the solver is
arithmetic over measured extents and only the measurements are renderer-bound.
"""

import hashlib
import json
import platform
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import pytest

from tests.helpers.artist_state import artist_state
from tests.helpers.plot_baselines import (
    ALL_CASES, HEATMAP_CASES, PROFILE_CASES, render_heatmap_case as _render_heatmap,
    render_matrix_case as _render_matrix, render_profile_case as _render_profile)


BASELINE = Path(__file__).parent / 'test_baselines' / 'plot_baselines.json'
SELECTIONS = Path(__file__).parent / 'contract' / 'label_selections.json'


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _role_rects(figure):
    """Capture every final axes rect, requiring unique and complete roles."""
    width_points = figure.get_figwidth() * 72.0
    height_points = figure.get_figheight() * 72.0
    roles = {}
    for axis in figure.axes:
        role = axis.get_gid()
        assert role, 'placed axes has no role gid'
        assert role not in roles, 'duplicate plot role: {}'.format(role)
        bounds = axis.get_position().bounds
        roles[role] = [round(bounds[0] * width_points, 4),
                       round(bounds[1] * height_points, 4),
                       round(bounds[2] * width_points, 4),
                       round(bounds[3] * height_points, 4)]
    return roles


def _record(kind, case, tmp_path, name):
    out_path = tmp_path / '{}.png'.format(name)
    render = {'heatmap': _render_heatmap, 'profile': _render_profile,
              'matrix': _render_matrix}[kind]
    _, figure = render(case, out_path)
    return {
        'figure_size': [round(figure.get_figwidth() * 72.0, 4),
                        round(figure.get_figheight() * 72.0, 4)],
        'roles': _role_rects(figure),
        # Saved (rendered) tick state of visible axes; auto locators settle
        # at savefig, after the scene records' artist_state was captured.
        'artist_state': {axis.get_gid(): state for axis in figure.axes
                         if axis.axison and (state := artist_state(axis))},
        'label_selections': json.loads(SELECTIONS.read_text())['baselines'][name],
        'png_sha256': _digest(out_path),
    }


def _environment():
    return (f'{platform.system()}-{platform.machine()}-'
            f'py{sys.version_info.major}.{sys.version_info.minor}-'
            f'mpl{matplotlib.__version__}-'
            f'ft{matplotlib.ft2font.__freetype_version__}')


def _load_baseline():
    if not BASELINE.exists():
        return None
    return json.loads(BASELINE.read_text())


@pytest.fixture(scope='session')
def baseline():
    stored = _load_baseline()
    if stored is None:
        pytest.skip('no baseline recorded; run with --rebaseline')
    return stored


@pytest.mark.parametrize('kind,name,case',
                         ALL_CASES, ids=[entry[1] for entry in ALL_CASES])
def test_plot_geometry_matches_baseline(kind, name, case, baseline, tmp_path):
    """The solved layout is unchanged.

    Geometry is compared on every platform. The solver is pure arithmetic over
    measured extents, so a difference here is either a real layout change or a
    measurement change -- both of which are worth failing on.
    """
    expected = baseline['geometry'].get(name)
    if expected is None:
        pytest.skip(
            'case {!r} is not in the baseline; rebaseline'.format(name))
    actual = _record(kind, case, tmp_path, name)
    actual.pop('png_sha256')
    assert actual == expected, 'solved geometry changed for case {!r}'.format(name)


@pytest.mark.parametrize('kind,name,case',
                         ALL_CASES, ids=[entry[1] for entry in ALL_CASES])
def test_plot_pixels_match_baseline(kind, name, case, baseline, tmp_path, request):
    """The rendered pixels are unchanged.

    Skipped when the current renderer has no digest, unless the pixel gate
    requires one for every case.
    """
    current = _environment()
    expected = baseline['digests'].get(current, {}).get(name)
    if expected is None:
        message = 'no pixel digest for {!r} under {}'.format(name, current)
        if request.config.getoption('--require-pixels'):
            pytest.fail(message)
        pytest.skip(message)
    actual = _record(kind, case, tmp_path, name)
    assert actual['png_sha256'] == expected, (
        'rendered pixels changed for case {!r} while its geometry did not; '
        'look at drawing or colour mapping'.format(name))


def test_heatmap_show_all_puts_x_values_under_each_heatmap(tmp_path):
    """A summary above a heatmap keeps tick marks only; the heatmap carries
    the tick values and the distance label."""
    _, figure = _render_heatmap(
        HEATMAP_CASES['heatmap_x_show_all'], tmp_path / 'heatmap.png')
    gids = {axis.get_gid() or '': axis for axis in figure.axes}
    summaries = [axis for gid, axis in gids.items()
                 if gid.endswith('/profile')]
    assert len(summaries) == 4
    for axis in summaries:
        assert not axis.get_xlabel()
        assert axis.xaxis.get_tick_params()['labelbottom'] is False
        assert any(line.get_visible() for line in axis.xaxis.get_ticklines())
    bottoms = [gids[f'cell/1/{column}/block/2'] for column in range(1, 5)]
    assert all(axis.xaxis.get_visible() and
               [tick.get_text() for tick in axis.get_xticklabels()] ==
               ['-100 bp', 'TSS', '100 bp'] for axis in bottoms)
    assert {gid: axis.texts[0].get_text() for gid, axis in gids.items()
            if gid.startswith('label/x/')} == {
                f'label/x/{column}/1': 'distance from TSS'
                for column in range(1, 5)}


def test_profile_right_legends_keep_one_slot_per_cell(tmp_path):
    _, figure = _render_profile(
        PROFILE_CASES['profile_right_legends'], tmp_path / 'profile.png')
    assert {axis.get_gid() for axis in figure.axes
            if (axis.get_gid() or '').startswith('legend/')} == {
                'legend/cell/1', 'legend/cell/2',
                'legend/cell/3', 'legend/cell/4'}


def test_profile_distinct_x_runs_keep_each_label(tmp_path):
    _, figure = _render_profile(
        PROFILE_CASES['profile_x_runs'], tmp_path / 'profile.png')
    slots = {axis.get_gid(): axis.texts[0].get_text()
             for axis in figure.axes
             if (axis.get_gid() or '').startswith('label/x/')}
    assert slots == {f'label/x/1/{index}': f'distance from {label}'
                     for index, label in enumerate(
                         ('TSS', 'TES', 'center', 'peak'), 1)}
    panels = [axis for axis in figure.axes
              if (axis.get_gid() or '').endswith('/profile')]
    assert len(panels) == 4
    assert all(any(tick.get_visible() and tick.get_text()
                   for tick in axis.get_xticklabels()) for axis in panels)


def test_rebaseline(request, tmp_path):
    """Regenerate the baseline file. Only runs under --rebaseline."""
    if not request.config.getoption('--rebaseline'):
        pytest.skip('use --rebaseline to regenerate')
    geometry = {}
    digests = dict((_load_baseline() or {}).get('digests', {}))
    current_digests = {}
    for kind, name, case in ALL_CASES:
        record = _record(kind, case, tmp_path, name)
        current_digests[name] = record.pop('png_sha256')
        geometry[name] = record
    digests[_environment()] = current_digests
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(
        {'geometry': geometry, 'digests': digests},
        indent=2, sort_keys=True) + '\n')


def test_rebaseline_keeps_other_environment_digests(tmp_path, monkeypatch):
    baseline_path = tmp_path / 'baseline.json'
    baseline_path.write_text(json.dumps({
        'geometry': {'old': {'figure_size': [1, 2]}},
        'digests': {'other-env': {'old': 'older-digest'}},
    }))
    monkeypatch.setitem(globals(), 'BASELINE', baseline_path)
    monkeypatch.setitem(globals(), 'ALL_CASES', [('heatmap', 'new', {})])
    monkeypatch.setitem(globals(), '_record', lambda *_: {
        'png_sha256': 'new-digest', 'figure_size': [3, 4]})
    request = SimpleNamespace(config=SimpleNamespace(
        getoption=lambda option: option == '--rebaseline'))
    test_rebaseline(request, tmp_path)
    updated = json.loads(baseline_path.read_text())
    assert updated['geometry'] == {'new': {'figure_size': [3, 4]}}
    assert updated['digests']['other-env'] == {'old': 'older-digest'}
    assert updated['digests'][_environment()] == {'new': 'new-digest'}
