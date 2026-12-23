"""Warm plot requests preserve cold output bytes and cache dependencies."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from deeptoolsr import parserCommon, plotMatrix
from deeptoolsr.describe import describe
from deeptoolsr.matrix import Matrix, OwnedMatrix
from deeptoolsr.session import Cancelled, OPTION_STAGES, PlotSession
from tests.helpers.hidden_samples import write_hidden_sample_matrix


MATRIX = Path(__file__).parent / 'test_heatmapper' / 'master_multi.mat.gz'
PARTIAL = Path(__file__).parent / 'test_data' / 'prepare_expected' / 'input.gz'


def test_option_ownership_covers_all_three_parsers():
    destinations = set()
    for tool in ('plotMatrixR', 'plotHeatmapR', 'plotProfileR'):
        parser = parserCommon.plot_parser(tool)
        destinations.update(action.dest for action in parser._actions)
    destinations.difference_update(('help', 'version'))
    assert set(OPTION_STAGES) == destinations
    assert set(OPTION_STAGES.values()) <= {
        'source', 'order', 'statistics', 'limits', 'color', 'labels',
        'scene', 'output', 'execution', 'ignored'}


@pytest.mark.parametrize('tool', ('plotMatrixR', 'plotHeatmapR',
                                  'plotProfileR'))
@pytest.mark.parametrize('flag', ('--help', '--version', 'missing_output'))
def test_cli_mode_uses_original_parser_actions(tool, flag, capsys):
    raw = ['-m', str(MATRIX)] if flag == 'missing_output' else [flag]
    with pytest.raises(SystemExit) as expected:
        parserCommon.plot_parser(tool).parse_args(raw)
    parser_output = capsys.readouterr()
    with pytest.raises(SystemExit) as actual:
        plotMatrix.matrix_main(tool)(raw)
    assert actual.value.code == expected.value.code
    assert capsys.readouterr() == parser_output


def test_cli_parse_warning_uses_emit_callback(tmp_path):
    command, _paths = _command(
        tmp_path, 'warning', ('--profile', '--pseudocount', '1'))
    messages = []
    with PlotSession(cache_bytes=0) as session:
        result = session.run(command, mode='cli',
                             emit=lambda stream, text: messages.append(
                                 (stream, text)))
    assert messages and messages[0][0] == 'stderr'
    assert '--pseudocount is unused' in messages[0][1]
    assert result.warnings[0] == messages[0][1]


def _command(root, stem, flags=(), *, source=MATRIX, fmt='png', files=False,
             table=False):
    root.mkdir(parents=True, exist_ok=True)
    paths = {'plot': root / f'{stem}.{fmt}'}
    argv = ['plotMatrixR', '-m', str(source), '-p', '1', '--dpi', '70',
            '-o', str(paths['plot']), *flags]
    if files or table:
        paths['table'] = root / f'{stem}.tsv'
        argv += ['--outFileNameData', str(paths['table'])]
    if files:
        paths.update(matrix=root / f'{stem}.mat.gz',
                     bed=root / f'{stem}.bed')
        argv += ['--outFileNameMatrix', str(paths['matrix']),
                 '--outFileSortedRegions', str(paths['bed'])]
    return argv, paths


def _bytes(paths):
    return {name: path.read_bytes() for name, path in paths.items()
            if path.exists()}


def _warm_cold(session, tmp_path, before, after, *, source=MATRIX,
               fmt='png', files=False, before_files=False):
    warm = tmp_path / 'warm'
    cold = tmp_path / 'cold'
    command, _ = _command(warm, 'first', before, source=source, fmt=fmt,
                          files=before_files)
    session.run(command)
    command, warm_paths = _command(
        warm, 'last', after, source=source, fmt=fmt, files=files)
    result = session.run(command)
    command, cold_paths = _command(
        cold, 'last', after, source=source, fmt=fmt, files=files)
    plotMatrix.main(command[1:])
    assert _bytes(warm_paths) == _bytes(cold_paths)
    return result


@pytest.mark.parametrize('name,before,after', [
    ('line_to_fill', ('--profile', '--plotType', 'lines'), ('--profile', '--plotType', 'fill')),
    ('title', ('--profile',), ('--profile', '--plotTitle', 'Changed')),
    ('counts', ('--profile',), ('--profile', '--showRegionCounts')),
    ('relabel', ('--profile',),
     ('--profile', '--regionsLabel', 'A', 'A', '--sameGroupLabels', 'together')),
    ('resize', ('--profile',), ('--profile', '--cellWidth', '9')),
    ('dpi', ('--profile',), ('--profile', '--dpi', '100')),
    ('aspect', ('--heatmap',), ('--heatmap', '--heatmapAspectRatio', '3')),
    ('color', ('--profile',), ('--profile', '--colorsPerSample', '#ff0000', '#0000ff')),
    ('heatmap_lut', ('--heatmap',), ('--heatmap', '--colorMap', 'plasma')),
    ('bad_color', ('--heatmap',), ('--heatmap', '--missingDataColor', 'red')),
    ('z_mid', ('--heatmap',), ('--heatmap', '--zMid', '1.2')),
    ('z_explicit', ('--heatmap',), ('--heatmap', '--zMin', '0')),
    ('z_max', ('--heatmap',), ('--heatmap', '--zMax', '2')),
    ('per_group', ('--heatmap', '--zMin', '-1', 'auto', '--zMax', 'auto', '4'),
     ('--heatmap', '--perGroup', '--zMin', '-1', 'auto', '--zMax', 'auto', '4')),
    ('band', ('--profile', '--plotType', 'lines'), ('--profile', '--plotType', 'ci')),
    ('average', ('--profile', '--averageType', 'mean'), ('--profile', '--averageType', 'median')),
    ('ci_level', ('--profile', '--plotType', 'ci', '--ci_level', '0.5'),
     ('--profile', '--plotType', 'ci', '--ci_level', '0.99')),
    ('legend', ('--profile',), ('--profile', '--legendLocation', 'right')),
    ('merge', ('--profile', '--sameGroupLabels', 'merge'),
     ('--profile', '--sameGroupLabels', 'merge', '--regionsLabel', 'A', 'A')),
    ('first_profile', ('--heatmap', '--sortRegions', 'keep'),
     ('--heatmap', '--profile', '--sortRegions', 'keep')),
    ('enable_heatmap_keep', ('--profile', '--sortRegions', 'keep'),
     ('--profile', '--heatmap', '--sortRegions', 'keep')),
    ('enable_heatmap_sorted', ('--profile', '--sortRegions', 'descend'),
     ('--profile', '--heatmap', '--sortRegions', 'descend')),
    ('enable_heatmap_unconsumed', ('--profile', '--sortRegions', 'descend'),
     ('--profile', '--heatmap', '--sortRegions', 'descend')),
    ('arrangement', ('--heatmap', '--profile'),
     ('--heatmap', '--profile', '--sampleSetGroupArrangement', 'by_row')),
    ('grid_columns', ('--heatmap', '--profile'), ('--heatmap', '--profile', '--gridColumns', '2')),
    ('filter', ('--heatmap',), ('--heatmap', '--filterNans', 'any_bin')),
    ('quantiles', ('--heatmap', '--sortRegions', 'descend'),
     ('--heatmap', '--sortRegions', 'descend', '--quantileSortedRegions', '2')),
    ('arrange_reorder', ('--heatmap', '--arrangeSamples', '1', '2'),
     ('--heatmap', '--arrangeSamples', '2', '1')),
    ('arrange_hide', ('--heatmap', '--arrangeSamples', '1', '2'),
     ('--heatmap', '--arrangeSamples', '1', '3')),
])
def test_warm_transition_matches_cold(name, before, after, tmp_path):
    with PlotSession(cache_bytes=64 << 20) as session:
        _warm_cold(session, tmp_path, before, after,
                   before_files=name == 'enable_heatmap_sorted')


@pytest.mark.parametrize('fmt', ('png', 'pdf', 'svg'))
def test_output_path_and_format_match_cold(fmt, tmp_path):
    with PlotSession(cache_bytes=64 << 20) as session:
        _warm_cold(
            session, tmp_path, ('--profile', '--sortRegions', 'keep'),
            ('--profile', '--sortRegions', 'keep'),
            fmt=fmt, files=True)


@pytest.mark.parametrize('fmt', ('pdf', 'svg'))
def test_heatmap_export_formats_match_cold(fmt, tmp_path):
    with PlotSession(cache_bytes=64 << 20) as session:
        _warm_cold(
            session, tmp_path, ('--heatmap', '--sortRegions', 'keep'),
            ('--heatmap', '--sortRegions', 'keep'), fmt=fmt)


def test_inert_heatmap_options(tmp_path):
    with PlotSession(cache_bytes=64 << 20) as session:
        first, _ = _command(tmp_path, 'plain', ('--profile',))
        session.run(first)
        changed, paths = _command(
            tmp_path, 'inert',
            ('--profile', '--zMin', '0', '--colorMap', 'viridis'))
        session.run(changed)
    assert (tmp_path / 'plain.png').read_bytes() == _bytes(paths)['plot']


def test_equivalent_size_spellings_draw_the_same_figure(tmp_path):
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(
            tmp_path, 'height', ('--profile', '--cellWidth', '6',
                                 '--profileHeight', '3'))[0])
        session.run(_command(
            tmp_path, 'ratio', ('--profile', '--cellWidth', '6',
                                '--profileAspectRatio', '2'))[0])
    assert (tmp_path / 'height.png').read_bytes() == (
        tmp_path / 'ratio.png').read_bytes()


def test_heatmap_only_both_hide_show_round_trip(tmp_path):
    flags = ('--heatmap', '--sortRegions', 'keep')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'heatmap', flags)[0])
        session.run(_command(tmp_path, 'both1', (*flags, '--profile'))[0])
        session.run(_command(tmp_path, 'hidden', flags)[0])
        session.run(_command(tmp_path, 'both2',
                             (*flags, '--profile'))[0])
    fresh, path = _command(tmp_path / 'fresh', 'both2',
                           (*flags, '--profile'))
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'both2.png').read_bytes() == _bytes(path)['plot']


def test_statistics_edited_while_profile_hidden(tmp_path):
    heatmap = ('--heatmap', '--sortRegions', 'keep')
    both = (*heatmap, '--profile')
    edited = (*both, '--plotType', 'ci', '--ci_level', '0.5')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'both', both)[0])
        session.run(_command(tmp_path, 'hidden', heatmap)[0])
        session.run(_command(tmp_path, 'edited', edited)[0])
    fresh, paths = _command(tmp_path / 'fresh', 'edited', edited)
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'edited.png').read_bytes() == paths['plot'].read_bytes()


def test_ci_level_changes_heatmap_summary(tmp_path):
    base = ('--profile', '--heatmap', '--plotType', 'ci',
            '--averageType', 'mean', '--sortRegions', 'keep')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'low',
                             (*base, '--ci_level', '0.5'))[0])
        session.run(_command(tmp_path, 'high',
                             (*base, '--ci_level', '0.99'))[0])
    fresh, paths = _command(tmp_path / 'fresh', 'high',
                            (*base, '--ci_level', '0.99'))
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'low.png').read_bytes() != (
        tmp_path / 'high.png').read_bytes()
    assert (tmp_path / 'high.png').read_bytes() == paths['plot'].read_bytes()


def test_wrapper_and_matrix_spelling_share_scene_and_caches(tmp_path):
    flags = ('--sortRegions', 'keep', '--yAxisLimits', 'per_sample_set')
    with PlotSession(cache_bytes=64 << 20) as session:
        wrapper, _ = _command(tmp_path, 'wrapper', flags)
        wrapper[0] = 'plotProfileR'
        session.run(wrapper)
        matrix, _ = _command(tmp_path, 'matrix', (*flags, '--profile'))
        session.run(matrix)
    assert (tmp_path / 'wrapper.png').read_bytes() == (
        tmp_path / 'matrix.png').read_bytes()


def test_series_heatmap_scan_round_trip(tmp_path):
    auto = ('--profile', '--plotType', 'heatmap')
    explicit = (*auto, '--yMin', '0', '--yMax', '2')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'auto1', auto)[0])
        session.run(_command(tmp_path, 'fixed', explicit)[0])
        session.run(_command(tmp_path, 'auto2', auto)[0])
    fresh, paths = _command(tmp_path / 'fresh', 'auto2', auto)
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'auto2.png').read_bytes() == _bytes(paths)['plot']


def test_partial_nans_toggle_heatmap(tmp_path):
    base = ('--profile', '--filterNans', 'any_bin', '--sortRegions', 'keep')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'profile1', base,
                             source=PARTIAL)[0])
        session.run(_command(tmp_path, 'both', (*base, '--heatmap'),
                             source=PARTIAL)[0])
        session.run(_command(tmp_path, 'profile2', base,
                             source=PARTIAL)[0])
    fresh, paths = _command(tmp_path / 'fresh', 'profile2', base,
                            source=PARTIAL)
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'profile2.png').read_bytes() == _bytes(paths)['plot']


def _order_sensitive_matrix(path):
    source = Matrix.load(str(MATRIX), 1)
    values = np.random.default_rng(17).lognormal(
        size=(24, source.values.shape[1])).astype(np.float32)
    values *= np.linspace(0.5, 2.0, 24, dtype=np.float32)[:, None]
    parameters = dict(source.header.parameters)
    parameters['group_boundaries'] = [0, 12, 24]
    regions = [source.regions[row % 3 + (row // 12) * 3]
               for row in range(24)]
    OwnedMatrix.from_compute(parameters, values, regions).save(
        path, compressed=True, threads=1)


def _unequal_matrix(path):
    source = Matrix.load(str(MATRIX), 1)
    parameters = dict(source.header.parameters)
    parameters['group_boundaries'] = [0, 2, 5]
    OwnedMatrix.from_compute(parameters, source.values[:5].copy(),
                             source.regions[:5]).save(
        path, compressed=True, threads=1)


def test_per_group_unequal_groups_matches_cold(tmp_path):
    source = tmp_path / 'unequal.gz'
    _unequal_matrix(source)
    with PlotSession(cache_bytes=64 << 20) as session:
        _warm_cold(session, tmp_path,
                   ('--heatmap',), ('--heatmap', '--perGroup'),
                   source=source)


def test_together_relabel_reuses_layout_but_changes_scene(tmp_path):
    base = ('--profile', '--sameGroupLabels', 'together')
    changed = (*base, '--regionsLabel', 'Equal', 'Equal')
    with PlotSession(cache_bytes=64 << 20) as session:
        first, _ = _command(tmp_path, 'first', base)
        session.run(first)
        _warm_cold(session, tmp_path, base, changed)
    assert (tmp_path / 'first.png').read_bytes() != \
        (tmp_path / 'warm' / 'last.png').read_bytes()


def test_adding_matrix_output_consumes_sort(tmp_path):
    base = ('--profile', '--sortRegions', 'descend')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'no_matrix', base)[0])
        command, warm_paths = _command(
            tmp_path, 'with_matrix', base, files=True)
        session.run(command)
    fresh, fresh_paths = _command(
        tmp_path / 'fresh', 'with_matrix', base, files=True)
    plotMatrix.main(fresh[1:])
    assert _bytes(warm_paths) == _bytes(fresh_paths)


def test_kmeans_quantiles_kmeans_no_compounding(tmp_path):
    base = ('--profile', '--kmeans', '2', '--sortRegions', 'keep')
    other = ('--profile', '--numberOfProcessors', '1',
             '--quantileSortedRegions', '2', '--sortRegions', 'descend')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'kmeans1', base)[0])
        session.run(_command(tmp_path, 'quantiles', other)[0])
        session.run(_command(tmp_path, 'kmeans2', base)[0])
    fresh, paths = _command(tmp_path / 'fresh', 'kmeans2', base)
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'kmeans2.png').read_bytes() == paths['plot'].read_bytes()


def test_bootstrap_order_round_trip(tmp_path):
    source = tmp_path / 'order_sensitive.gz'
    _order_sensitive_matrix(source)
    base = ('--profile', '--plotType', 'bootstrap', '--averageType', 'mean',
            '--bootstrapReplicates', '30', '--sortRegions', 'descend')
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'profile1', base, source=source,
                             table=True)[0])
        session.run(_command(tmp_path, 'sorted', (*base, '--heatmap'),
                             source=source)[0])
        session.run(_command(tmp_path, 'profile2', base,
                             source=source, table=True)[0])
    fresh, paths = _command(tmp_path / 'fresh', 'profile2', base,
                            source=source, table=True)
    plotMatrix.main(fresh[1:])
    warm = {'plot': tmp_path / 'profile2.png',
            'table': tmp_path / 'profile2.tsv'}
    assert _bytes(warm) == _bytes(paths)
    sorted_command, sorted_paths = _command(
        tmp_path / 'sorted_profile', 'sorted', base, source=source,
        files=True)
    plotMatrix.main(sorted_command[1:])
    assert sorted_paths['table'].read_bytes() != paths['table'].read_bytes()


def test_zero_budget_and_publish_boundary(tmp_path):
    seen = []
    with PlotSession(cache_bytes=0) as session:
        command, paths = _command(tmp_path, 'zero', ('--profile',), files=True)

        def progress(stage):
            seen.append(stage)

        session.run(
            command, progress=progress,
            cancelled=lambda: bool(seen and seen[-1] == 'publish'))
        session.run(_command(tmp_path, 'zero2',
                             ('--profile',))[0])
    assert _bytes(paths)
    assert 'publish' in seen


def test_source_replacement_and_reload(tmp_path):
    source = tmp_path / 'source.gz'
    source.write_bytes(MATRIX.read_bytes())
    other = MATRIX.parent / 'master.mat.gz'

    def png(stem):
        return (tmp_path / f'{stem}.png').read_bytes()

    def cold(stem):
        command, paths = _command(tmp_path / 'cold', stem, ('--profile',),
                                  source=source)
        plotMatrix.main(command[1:])
        return paths['plot'].read_bytes()

    with PlotSession(cache_bytes=64 << 20) as session:
        def args(stem):
            return _command(tmp_path, stem, ('--profile',), source=source)[0]
        session.run(args('first'))
        session.run(args('second'))
        assert png('second') == png('first')
        replacement = tmp_path / 'replacement.gz'
        replacement.write_bytes(other.read_bytes())
        os.replace(replacement, source)
        session.run(args('replaced'))
        assert png('replaced') != png('first')
        assert png('replaced') == cold('replaced')
        source.write_bytes(MATRIX.read_bytes())
        session.reload()
        session.run(args('reloaded'))
        assert png('reloaded') == png('first')


def test_config_content_hash_with_restored_mtime(tmp_path):
    config = tmp_path / 'options.json'
    left = {'font_multiplier': 1.0}
    right = {'font_multiplier': 1.2}
    config.write_text(json.dumps(left))
    before = config.stat()
    flags = ('--profile', '--config', str(config))
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(_command(tmp_path, 'initial', flags)[0])
        config.write_text(json.dumps(right))
        os.utime(config, ns=(before.st_atime_ns, before.st_mtime_ns))
        session.run(_command(tmp_path, 'changed', flags)[0])
    fresh, paths = _command(tmp_path / 'fresh', 'changed', flags)
    plotMatrix.main(fresh[1:])
    assert (tmp_path / 'initial.png').read_bytes() != (
        tmp_path / 'changed.png').read_bytes()
    assert (tmp_path / 'changed.png').read_bytes() == paths['plot'].read_bytes()


def _cold_png(tmp_path, stem, flags):
    command, paths = _command(tmp_path / 'cold', stem, flags)
    plotMatrix.main(command[1:])
    return paths['plot'].read_bytes()


def test_request_config_and_auto_override_session_defaults(
        tmp_path, monkeypatch):
    inherited = tmp_path / 'inherited.json'
    explicit = tmp_path / 'explicit.json'
    automatic_dir = tmp_path / 'automatic'
    automatic_dir.mkdir()
    automatic = automatic_dir / 'options.txt'
    inherited.write_text(json.dumps({'font_multiplier': 1.0}))
    explicit.write_text(json.dumps({'font_multiplier': 1.2}))
    automatic.write_text(json.dumps({'font_multiplier': 1.4,
                                     'number_of_processors': 2}))
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(automatic_dir))
    runs = {'inherited': ('--profile',),
            'explicit': ('--profile', '--config', str(explicit), '-p', '2'),
            'automatic': ('--profile', '--config', 'auto', '-p', 'auto')}
    with PlotSession(config=str(inherited), threads=1,
                     cache_bytes=64 << 20) as session:
        for stem, flags in runs.items():
            session.run(_command(tmp_path, stem, flags)[0])
    expected = {
        'inherited': _cold_png(tmp_path, 'inherited',
                               ('--profile', '--config', str(inherited))),
        'explicit': _cold_png(tmp_path, 'explicit', runs['explicit']),
        'automatic': _cold_png(tmp_path, 'automatic', runs['automatic'])}
    warm = {stem: (tmp_path / f'{stem}.png').read_bytes() for stem in runs}
    assert warm == expected
    assert len(set(warm.values())) == 3


@pytest.mark.parametrize('config_flag,processor_flag', [
    (('--config',), ('-p', '2')),
    (('--config=',), ('-p2',)),
    (('--config=',), ('-p4',)),
    (('--conf',), ('--numberOfProcessors', '2')),
    (('--conf=',), ('--numberOfProcessors=2',)),
    (('--conf',), ('--numberOf', '4')),
    (('--config',), ('--numberOfProc=2',)),
])
def test_explicit_run_option_spellings_override_session_defaults(
        tmp_path, config_flag, processor_flag):
    """Running and describing share one config precedence."""
    inherited = tmp_path / 'inherited.json'
    explicit = tmp_path / 'explicit.json'
    inherited.write_text('{}')
    explicit.write_text(json.dumps({'font_multiplier': 1.3}))
    config_args = (config_flag[0] + str(explicit),) if config_flag[0].endswith('=') \
        else (*config_flag, str(explicit))
    command = _command(tmp_path, 'spelling',
                       ('--profile', *config_args, *processor_flag))[0]
    with PlotSession(config=str(inherited), threads=1, cache_bytes=0) as session:
        session.run(command)
        record = session.describe(command)
    assert (tmp_path / 'spelling.png').read_bytes() == _cold_png(
        tmp_path, 'spelling', ('--profile', '--config', str(explicit)))
    assert record == describe('plotMatrixR', [
        '-m', str(MATRIX), '-p', '1', '--dpi', '70', '-o', str(tmp_path / 'spelling.png'),
        '--profile', '--config', str(explicit)])


def test_cancel_before_build_does_not_publish(tmp_path):
    stages = []
    command, paths = _command(tmp_path, 'cancelled', ('--heatmap',))
    with PlotSession(cache_bytes=64 << 20) as session:
        with pytest.raises(Cancelled):
            session.run(command, progress=stages.append,
                        cancelled=lambda: 'scene' in stages)
    assert not any(path.exists() for path in paths.values())


@pytest.mark.parametrize('kind', ['--profile', '--heatmap'])
def test_cancel_pending_at_publish_does_not_publish(tmp_path, monkeypatch,
                                                    kind):
    # A cancel that arrives before publication begins wins, even when the
    # last check before it was an earlier stage.
    stages, pending = [], []
    command, paths = _command(tmp_path, 'cancel_publish', (kind,),
                              files=kind == '--profile')
    with PlotSession(cache_bytes=64 << 20) as session:
        original_stage = session.stage

        def stage(name, cancelled, progress):
            if name == 'publish':
                pending.append(True)
            return original_stage(name, cancelled, progress)

        monkeypatch.setattr(session, 'stage', stage)
        with pytest.raises(Cancelled):
            session.run(command, progress=stages.append,
                        cancelled=lambda: bool(pending))
    assert 'publish' not in stages
    assert not any(path.exists() for path in paths.values())


def test_changing_arranged_samples_resorts_on_drawn_samples(tmp_path):
    """Default sort follows the new --arrangeSamples subset in one session."""
    # Sample B mirrors C, so all samples together sort r7..r0 while the
    # drawn samples A and C put the even rows first.
    source = write_hidden_sample_matrix(tmp_path / 'hidden.gz',
                                        b_mirrors_c=True)

    def command(stem, *flags):
        bed = tmp_path / f'{stem}.bed'
        return ['plotHeatmapR', '-m', source, '-p', '1',
                '-o', str(tmp_path / f'{stem}.png'), '--sortRegions',
                'descend', '--outFileSortedRegions', str(bed), *flags], bed
    with PlotSession(cache_bytes=64 << 20) as session:
        session.run(command('first', '--arrangeSamples', '1', '2')[0])
        argv, warm = command('second', '--arrangeSamples', '1', '3')
        session.run(argv)
    argv, explicit = command('explicit', '--arrangeSamples', '1', '3',
                             '--sortUsingSamples', '1', '3')
    with PlotSession(cache_bytes=0) as fresh:
        fresh.run(argv)
    assert warm.read_bytes() == explicit.read_bytes()


# The function steps (deeptoolsr.read_matrix -> order_regions ->
# profile_statistics -> plot_matrix) write plotMatrixR's bytes.
_CHAIN_CASES = {
    'profile_only_unsorted': (
        ('--profile', '--plotType', 'se'), 'png', dict(table=True),
        dict(rows_shown=False), dict(plot_type='se'), {}),
    'heatmap_clustered': (
        ('--heatmap', '--kmeans', '2', '--colorMap', 'viridis',
         '--zMax', '1.5'), 'pdf', {},
        dict(kmeans=2), None,
        dict(heatmap=True, color_map=['viridis'], z_max=[1.5])),
    'both_with_also_save_and_slots': (
        ('--profile', '--heatmap', '--sortRegions', 'descend',
         '--arrangeSamples', '1,2', '3,4', '--yMax', '2=3',
         '--plotTitle', 'a\\=b', '--samplesLabel', 'A', 'B', 'C', 'D'),
        'svg', dict(files=True),
        dict(sort_regions='descend', arrange_samples=[[1, 2], [3, 4]]), {},
        dict(heatmap=True, y_max=[None, 3], plot_title='a=b',
             samples_label=['A', 'B', 'C', 'D'])),
    'series_heatmap': (
        ('--profile', '--plotType', 'heatmap'), 'png', {},
        dict(rows_shown=False), dict(plot_type='heatmap'), {}),
    'pptx': (('--profile', '--heatmap'), 'pptx', {}, {}, {},
             dict(heatmap=True)),
    # A colour bar the list leaves None keeps its automatic title.
    'colorbar_titles_with_gaps': (
        ('--heatmap', '--arrangeSamples', '1', '2', '3', '4', '--zAxisLimits',
         'per_heatmap', '--colorbarLabels', 'auto', '2=Custom'), 'png', {},
        dict(arrange_samples=[[1], [2], [3], [4]]), None,
        dict(heatmap=True, z_axis_limits='per_heatmap', colorbar_labels=[None, 'Custom'])),
}


@pytest.mark.parametrize('case', _CHAIN_CASES)
def test_function_chain_writes_cli_bytes_after_a_warm_draw(case, tmp_path):
    """Each step's held result feeds the next; a title edit redraws through
    the held rows, statistics and scan memo, and the redraw is the CLI's."""
    import deeptoolsr

    flags, fmt, files, order, statistics, plot = _CHAIN_CASES[case]
    if fmt == 'pptx':
        pytest.importorskip('svgslide')
    command, cli = _command(tmp_path / 'cli', 'out', flags, fmt=fmt, **files)
    plotMatrix.main(command[1:])
    _, chain = _command(tmp_path / 'chain', 'out', flags, fmt=fmt, **files)
    outputs = dict(file=chain['plot'], profile_values=chain.get('table'),
                   plotted_matrix=chain.get('matrix'),
                   sorted_regions=chain.get('bed'))
    rows = deeptoolsr.order_regions(deeptoolsr.read_matrix(MATRIX), **order)
    held = (None if statistics is None else
            deeptoolsr.profile_statistics(rows, **statistics))
    deeptoolsr.plot_matrix(rows, held, dpi=70, **{
        **plot, 'plot_title': 'warm', 'file': tmp_path / f'warm.{fmt}'})
    record = deeptoolsr.plot_matrix(rows, held, dpi=70, **plot, **outputs)
    assert _bytes(chain) == _bytes(cli) and len(_bytes(cli)) == len(cli)
    assert record['values_read'] and record['tool'] == 'plotMatrixR'


def _scale(name):
    return lambda record: [bar['scale'][name] for bar in record['colorbars']]


def _y_max(record):
    return [panel['value'][1] if panel['value'] != panel['auto'] else 'auto'
            for limits in record['y_limits'] for panel in limits['per_panel']]


# Per family: the figure, the {label: value} and its list by slot (slots are
# labelled WT, KO, WT, KO2; 'X' names none), and the values the record shows
# per slot (colours of series are seen only in the bytes).
_BY_LABEL_CASES = {
    'colors': (dict(per_group=True), 'colors', {'WT': 'red', 'KO': 'blue'},
               ['red', 'blue', 'red', None], None, None),
    'color_map': ({}, 'color_map', {'WT': 'viridis'},
                  ['viridis', None, 'viridis', None], _scale('color_map'),
                  ['viridis', 'RdYlBu', 'viridis', 'RdYlBu']),
    'color_list': ({}, 'color_list', {'KO': ['white', 'red']},
                   [None, ['white', 'red'], None, None], _scale('color_list'),
                   [None, ['white', 'red'], None, None]),
    'z_limits': ({}, 'z_max', {'WT': 3, 'KO2': 'auto'}, [3, None, 3, 'auto'],
                 _scale('z_max'), [3.0, 'auto', 3.0, 'auto']),
    'y_limits': ({}, 'y_max', {'WT': 2}, [2, None, 2, None], _y_max,
                 [2.0, 'auto', 2.0, 'auto']),
    # Names are the labels without region counts ("[n = 3]").
    'colors_with_region_counts': (
        dict(show_region_counts=True, regions_label=['WT', 'KO']), 'colors',
        {'KO': 'blue'}, [None, 'blue'], None, None),
}


@pytest.mark.parametrize('family', _BY_LABEL_CASES)
def test_plot_matrix_sets_slots_by_label(family, tmp_path):
    """A {label: value} sets every slot showing that label (WT twice), leaves
    the others automatic, warns about a label no slot shows, and draws the
    bytes of the same values given as a list by slot."""
    import deeptoolsr

    figure, name, by_label, by_slot, shown, expected = _BY_LABEL_CASES[family]
    profile = family.startswith(('colors', 'y_limits'))
    figure = dict(dict(samples_label=['WT', 'KO', 'WT', 'KO2']), **figure,
                  heatmap=not profile)
    rows = deeptoolsr.order_regions(deeptoolsr.read_matrix(MATRIX),
                                    rows_shown=not profile)
    statistics = deeptoolsr.profile_statistics(rows) if profile else None
    with pytest.warns(deeptoolsr.DeepToolsRWarning) as caught:
        record = deeptoolsr.plot_matrix(
            rows, statistics, dpi=70, file=tmp_path / 'label.png',
            **figure, **{name: {**by_label, 'X': by_slot[0] or 1}})
    deeptoolsr.plot_matrix(rows, statistics, dpi=70, file=tmp_path / 'slot.png',
                           **figure, **{name: by_slot})
    unknown = [str(warning.message) for warning in caught
               if "'X'" in str(warning.message)]
    labels = ("'WT', 'KO'" if 'show_region_counts' in figure
              else "'WT', 'KO', 'KO2'")
    assert len(unknown) == 1 and unknown[0].endswith(labels)
    assert ((tmp_path / 'label.png').read_bytes() ==
            (tmp_path / 'slot.png').read_bytes())
    described = deeptoolsr.describe_plot(
        MATRIX, profile=profile, **figure, **{name: by_label})
    assert not [message for message in described['warnings']
                if 'no series' in message or 'no panel' in message]
    if shown is not None:
        assert shown(record) == expected
        if not profile:
            assert shown(described) == expected


def _two_level_matrix(path):
    """Rows of two values: k-means asked for 3 clusters forms 2."""
    source = Matrix.load(str(MATRIX), 1)
    values = np.ones(source.values.shape, dtype=np.float32)
    values[3:] = 2
    OwnedMatrix.from_compute(dict(source.header.parameters), values,
                             source.regions).save(path, compressed=True,
                                                  threads=1)


@pytest.mark.parametrize('ordering,source,labels', [
    ('matrix_groups_less_one_filtering_emptied',
     dict(source=PARTIAL, filter_nans='any_bin'), ['North', 'South']),
    ('kmeans_forming_fewer_clusters', dict(kmeans=3),
     ['cluster_1', 'cluster_2']),
    ('hclust', dict(source=MATRIX, hclust=2), ['cluster_1', 'cluster_2']),
    ('quantiles', dict(source=MATRIX, quantiles=2),
     ['group1.bed_Q1', 'group1.bed_Q2']),
])
def test_region_groups_lists_every_formed_group(ordering, source, labels,
                                                tmp_path):
    """region_groups numbers, names and counts the groups as plotMatrixR's
    record does, and still lists all of them when arrange_groups keeps one."""
    import deeptoolsr

    order = dict(source)
    path = order.pop('source', None)
    if path is None:
        path = tmp_path / 'two_levels.gz'
        _two_level_matrix(path)
    matrix = deeptoolsr.read_matrix(path)
    formed = deeptoolsr.region_groups(deeptoolsr.order_regions(matrix, **order))
    drawn = deeptoolsr.plot_matrix(deeptoolsr.order_regions(matrix, **order),
                                   heatmap=True)['groups']
    assert [group['label'] for group in formed['groups']] == labels
    assert formed['groups'] == [
        {'number': group['original'], 'label': group['key'],
         'regions': group['regions']} for group in drawn]
    last = formed['groups'][-1]['number']
    arranged = deeptoolsr.order_regions(matrix, arrange_groups=[last], **order)
    assert deeptoolsr.region_groups(arranged) == formed
    assert [group['original'] for group in deeptoolsr.plot_matrix(
        arranged, heatmap=True)['groups']] == [last]


@pytest.mark.parametrize('labels,kept', [
    pytest.param(('3=Third',), (), id='assignment'),
    pytest.param(('A', 'B', 'Third'), ('A', 'B'), id='plain_list'),
    pytest.param(('4=Fourth',), None, id='past_k_is_still_an_error'),
])
def test_labels_of_clusters_that_did_not_form_are_dropped(
        labels, kept, tmp_path, capsys):
    """--kmeans 3 forming 2: a label for cluster 3 is dropped with a warning
    and the figure is the one without it; past k it is still refused."""
    import warnings

    import deeptoolsr

    source = tmp_path / 'two_levels.gz'
    _two_level_matrix(source)
    command = ['-m', str(source), '--heatmap', '--kmeans', '3', '-p', '1',
               '--dpi', '70']
    capsys.readouterr()
    if kept is None:
        with pytest.raises(SystemExit) as refused:
            plotMatrix.main([*command, '-o', str(tmp_path / 'refused.png'),
                             '--regionsLabel', *labels])
        assert refused.value.code == 2
        assert ('--regionsLabel: 4 names region group 4, but there are only '
                '2 region groups') in capsys.readouterr().err
        return
    plotMatrix.main([*command, '-o', str(tmp_path / 'dropped.png'),
                     '--regionsLabel', *labels])
    message = ("--regionsLabel: group 3 was not formed (2 of 3 clusters); "
               "dropping its label 'Third'.")
    assert 'WARNING: ' + message + '\n' in capsys.readouterr().err
    plotMatrix.main([*command, '-o', str(tmp_path / 'kept.png'),
                     *(('--regionsLabel', *kept) if kept else ())])
    assert ((tmp_path / 'dropped.png').read_bytes() ==
            (tmp_path / 'kept.png').read_bytes())
    rows = deeptoolsr.order_regions(deeptoolsr.read_matrix(source), kmeans=3)
    slots = [None, None, 'Third'] if kept == () else list(labels)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        record = deeptoolsr.plot_matrix(rows, heatmap=True,
                                        regions_label=slots)
    assert message in record['warnings']
    assert message in [str(warning.message) for warning in caught]
    # The header cannot tell which clusters will form: no problem there.
    assert not deeptoolsr.describe_plot(
        source, heatmap=True, kmeans=3, regions_label=slots)['problems']


@pytest.mark.parametrize('options,option', [
    pytest.param({}, '--profile', id='no_panel'),
    pytest.param(dict(profile=True, plot_type='ci', average_type='median'),
                 '--plotType', id='band_with_a_median'),
    pytest.param(dict(profile=True, heatmap=True, plot_type='heatmap'),
                 '--plotType', id='series_heatmap_with_heatmap'),
    pytest.param(dict(profile=True, quantiles=2, kmeans=2),
                 '--quantileSortedRegions', id='quantiles_with_clustering'),
    pytest.param(dict(profile=True, arrange_groups=[3]), '--arrangeGroups',
                 id='a_group_that_does_not_exist'),
    pytest.param(dict(profile=True, y_min=[5], y_max=[1]), '--yMin',
                 id='y_min_not_below_y_max'),
    pytest.param(dict(profile=True, kmeans='x'), None,
                 id='a_value_of_the_wrong_type_raises'),
    pytest.param(dict(profile=True, pseudocount=1,
                      colors=['red', 'blue', 'green']), (),
                 id='warnings_only_in_plain_text'),
])
def test_describe_plot_records_broken_rules(options, option):
    """A broken rule between options is an error problem naming the option
    to change, with the header facts still described; a bad value raises.
    Warnings are plain text, without the command's prefix and newline."""
    import deeptoolsr

    if option is None:
        with pytest.raises(ValueError, match='--kmeans'):
            deeptoolsr.describe_plot(MATRIX, **options)
        return
    record = deeptoolsr.describe_plot(MATRIX, **options)
    errors = [problem for problem in record['problems']
              if problem['severity'] == 'error']
    assert [problem['option'] for problem in errors] == list(
        option and [option])
    warned = record['warnings'] + [problem['message'] for problem in
                                   record['problems']
                                   if problem['severity'] == 'warning']
    assert all(not text.lower().startswith('warning') and text == text.strip()
               for text in warned)
    assert option or len([text for text in record['warnings']
                          if '--pseudocount' in text or 'colours' in text]) == 2
    assert [group['label'] for group in record['groups']] == [
        'group1.bed', 'group2.bed']


@pytest.mark.parametrize('step,refusal', [
    ('heatmap_of_profile_only_rows', 'rows_shown'),
    ('a_midpoint_set_by_label', "--zMid: 5 .* \\(panel 'KO'\\)"),
    ('labels_that_contradict_the_merge', 'regions_label'),
    ('no_panel', '--profile'),
    ('statistics_of_other_rows', 'statistics'),
])
def test_plot_matrix_refuses_rows_it_cannot_draw(step, refusal, tmp_path):
    import deeptoolsr

    matrix = deeptoolsr.read_matrix(MATRIX)
    plot = dict(file=tmp_path / 'refused.png', heatmap=True)
    rows = deeptoolsr.order_regions(matrix)
    statistics = None
    if step == 'heatmap_of_profile_only_rows':
        rows = deeptoolsr.order_regions(matrix, rows_shown=False)
    elif step == 'labels_that_contradict_the_merge':
        rows = deeptoolsr.order_regions(
            matrix, same_group_labels='merge', regions_label=['A', 'A'])
        plot['regions_label'] = ['A', 'B']
    elif step == 'no_panel':
        plot['heatmap'] = False
    elif step == 'a_midpoint_set_by_label':
        plot.update(samples_label=['WT', 'KO', 'WT', 'KO2'], z_mid={'KO': 5},
                    z_min=[0], z_max=[4])
    else:
        statistics = deeptoolsr.profile_statistics(
            deeptoolsr.order_regions(matrix))
    with pytest.raises(ValueError, match=refusal):
        deeptoolsr.plot_matrix(rows, statistics, **plot)
    assert not plot['file'].exists()


@pytest.mark.parametrize('step', ['read_matrix', 'order_regions',
                                  'profile_statistics', 'plot_matrix'])
def test_check_stops_a_step(step, tmp_path):
    import deeptoolsr

    class Stop(Exception):
        pass

    def stop():
        raise Stop

    matrix = deeptoolsr.read_matrix(MATRIX)
    rows = deeptoolsr.order_regions(matrix, kmeans=2)
    calls = {
        'read_matrix': lambda: deeptoolsr.read_matrix(MATRIX, check=stop),
        'order_regions': lambda: deeptoolsr.order_regions(
            matrix, kmeans=2, check=stop),
        'profile_statistics': lambda: deeptoolsr.profile_statistics(
            rows, check=stop),
        'plot_matrix': lambda: deeptoolsr.plot_matrix(
            rows, heatmap=True, file=tmp_path / 'stopped.png', check=stop),
    }
    with pytest.raises(Stop):
        calls[step]()
    assert not (tmp_path / 'stopped.png').exists()
