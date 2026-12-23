from tests.helpers.bigwig import pyBigWig
from deeptoolsr import plotProfile
import argparse
import gzip
import importlib.util
import json
import os
from pathlib import Path
import zipfile

import pytest

from deeptoolsr import config
from deeptoolsr import computeMatrix
from deeptoolsr import deeptoolsr_list_tools
from deeptoolsr import plotHeatmap
from deeptoolsr import options as run_options


def test_options_are_persisted(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    deeptoolsr_list_tools.process_args([
        'options', '--numberOfProcessors', '2'])

    with (tmp_path / 'options.txt').open() as handle:
        assert json.load(handle)['number_of_processors'] == 2
    assert 'Number of processors: 2' in capsys.readouterr().out


def test_old_native_disable_settings_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    config.save_options({'native_compute': False, 'native_io': False})
    monkeypatch.setenv('DEEPTOOLSR_DISABLE_NATIVE_COMPUTE', '1')
    monkeypatch.setenv('DEEPTOOLSR_DISABLE_NATIVE_IO', '1')
    assert 'native_compute' not in config.load_options()
    assert 'native_io' not in config.load_options()
    deeptoolsr_list_tools.process_args(['options'])
    stored = json.loads((tmp_path / 'options.txt').read_text())
    assert 'native_compute' not in stored
    assert 'native_io' not in stored


def test_legacy_raster_setting_and_environment_are_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    matrix = Path(__file__).parent.parent / 'test_heatmapper' / 'master.mat.gz'

    def render(name):
        output = tmp_path / name
        plotHeatmap.main(['-m', str(matrix), '-o', str(output),
                          '--showSummaryPlot', 'off'])
        return output.read_bytes()

    plain = render('plain.png')
    monkeypatch.setenv('DEEPTOOLSR_DISABLE_NATIVE_RASTER', '1')
    config.save_options({'native_raster': False})
    assert 'native_raster' not in config.load_options()
    assert render('legacy.png') == plain


def test_auto_threads_use_stored_value_or_half_the_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'cpu_count', lambda: 8)
    args = argparse.Namespace(config=str(tmp_path / 'options.txt'),
                              numberOfProcessors='auto')
    assert run_options.resolve_run_options(args).threads == 4
    config.save_options({'number_of_processors': 3}, tmp_path / 'options.txt')
    assert run_options.resolve_run_options(args).threads == 3
    args.numberOfProcessors = 'max'
    assert run_options.resolve_run_options(args).threads == 8


def test_processor_edits_preserve_or_remove_only_the_requested_key(tmp_path):
    path = tmp_path / 'chosen' / 'options.txt'
    base = ['options', '--config', str(path)]
    deeptoolsr_list_tools.process_args(base + ['--fontMultiplier', '1.2'])
    assert 'number_of_processors' not in json.loads(path.read_text())
    for value, expected in [('3', 3), ('max', 'max')]:
        deeptoolsr_list_tools.process_args(base + ['-p', value])
        assert json.loads(path.read_text())['number_of_processors'] == expected
        deeptoolsr_list_tools.process_args(base + ['--fontMultiplier', '1.3'])
        assert json.loads(path.read_text())['number_of_processors'] == expected
    deeptoolsr_list_tools.process_args(base + ['-p', 'auto'])
    assert 'number_of_processors' not in json.loads(path.read_text())


def test_invalid_stored_processor_warns_and_uses_auto(tmp_path, monkeypatch,
                                                      capsys):
    monkeypatch.setattr(os, 'cpu_count', lambda: 6)
    path = tmp_path / 'options.txt'
    path.write_text(json.dumps({'number_of_processors': 'unreadable'}))
    args = argparse.Namespace(config=str(path), numberOfProcessors='auto')
    assert run_options.resolve_run_options(args).threads == 3
    assert 'invalid number_of_processors' in capsys.readouterr().err


def test_config_file_changes_plot_fonts_and_auto_uses_config_dir(tmp_path,
                                                                 monkeypatch):
    matrix = Path(__file__).parent.parent / 'test_heatmapper' / 'master.mat.gz'
    custom = tmp_path / 'custom.txt'
    custom.write_text(json.dumps({'font_multiplier': 1.5}))
    first, second = tmp_path / 'default.png', tmp_path / 'custom.png'
    base = ['-m', str(matrix), '--showSummaryPlot', 'off', '-p', '1']
    plotHeatmap.main(base + ['-o', str(first)])
    plotHeatmap.main(base + ['-o', str(second), '--config', str(custom)])
    assert first.read_bytes() != second.read_bytes()
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    (tmp_path / 'options.txt').write_bytes(custom.read_bytes())
    auto = tmp_path / 'auto.png'
    plotHeatmap.main(base + ['-o', str(auto), '--config', 'auto'])
    assert auto.read_bytes() == second.read_bytes()
    resolved = run_options.resolve_run_options(
        argparse.Namespace(config='auto', numberOfProcessors='auto'),
        plotting=True)
    assert resolved.style.font_multiplier == 1.5


@pytest.mark.parametrize('stored,flags,threads', [
    (2, ['-p', 'auto'], 2),  # an explicit options file, -p auto
    (3, [], 3),  # the default options file, no -p
    (3, ['-p', '1'], 1),  # -p overrides the options file
])
def test_compute_matrix_header_records_resolved_threads(tmp_path, monkeypatch,
                                                        stored, flags, threads):
    monkeypatch.setattr(os, 'cpu_count', lambda: 8)
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    path = tmp_path / 'options.txt'
    config.save_options({'number_of_processors': stored}, path)
    source = Path(__file__).parent.parent / 'test_heatmapper'
    output = tmp_path / 'matrix.gz'
    config_flags = ['--config', str(path)] if stored == 2 else []
    computeMatrix.main([
        'reference-point', '-S', str(source / 'test.bw'),
        '-R', str(source / 'test2.bed'), '-b', '100', '-a', '100',
        '-bs', '10', '-o', str(output), *config_flags, *flags])
    with gzip.open(output, 'rt') as handle:
        header = json.loads(handle.readline()[1:])
    assert header['proc number'] == threads


# --- persistent typography / geometry style ---------------------------------


def _stored(tmp_path):
    with (tmp_path / 'options.txt').open() as handle:
        return json.load(handle)


def test_options_command_materialises_full_expanded_schema(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    # Any options invocation, even one that changes nothing, writes the file.
    deeptoolsr_list_tools.process_args(['options'])
    stored = _stored(tmp_path)
    defaults = config.default_style_dict()
    assert {key: stored[key] for key in defaults} == defaults
    assert '_invalid' not in stored


def test_region_label_gap_growth_is_read_from_options_file(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    config.save_options({'label_layout': {
        'heatmap_region_label_gap_growth': False}})
    args = argparse.Namespace(config='auto', numberOfProcessors='auto')
    run = run_options.resolve_run_options(args, plotting=True)
    assert run.style.label_layout.heatmap_region_label_gap_growth is False


def test_font_family_and_multiplier_are_persisted_and_reset(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    deeptoolsr_list_tools.process_args(
        ['options', '--fontFamily', 'Arial', 'Helvetica', 'sans-serif',
         '--fontMultiplier', '1.25'])
    stored = _stored(tmp_path)
    assert stored['font_family'] == ['Arial', 'Helvetica', 'sans-serif']
    assert stored['font_multiplier'] == 1.25

    deeptoolsr_list_tools.process_args(['options', '--fontFamily', 'default'])
    assert _stored(tmp_path)['font_family'] == ['sans-serif']
    deeptoolsr_list_tools.process_args(['options', '--fontMultiplier', 'default'])
    assert _stored(tmp_path)['font_multiplier'] == 1.0


def test_invalid_font_multiplier_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    for bad in ('nonsense', '-1', '0', '10.01', '1e6', 'nan', 'inf'):
        with pytest.raises(SystemExit, match='at most 10'):
            deeptoolsr_list_tools.process_args(
                ['options', '--fontMultiplier', bad])
    assert not (tmp_path / 'options.txt').exists()


@pytest.mark.skipif(os.name == 'nt' or os.geteuid() == 0,
                    reason='POSIX directory permissions')
def test_options_in_a_read_only_directory_fail_in_one_line(tmp_path):
    readonly = tmp_path / 'readonly'
    readonly.mkdir()
    readonly.chmod(0o555)
    try:
        with pytest.raises(SystemExit) as caught:
            deeptoolsr_list_tools.process_args([
                'options', '--config', str(readonly / 'options.txt'),
                '--numberOfProcessors', '2'])
    finally:
        readonly.chmod(0o755)
    assert str(caught.value).startswith('deeptoolsr options failed: ')
    assert not (readonly / 'options.txt').exists()


def test_multiplier_never_compounds_base_sizes(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    deeptoolsr_list_tools.process_args(['options', '--fontMultiplier', '1.5'])
    first = _stored(tmp_path)['typography']['figure_title_text']['size']
    deeptoolsr_list_tools.process_args(['options', '--fontMultiplier', '1.5'])
    second = _stored(tmp_path)['typography']['figure_title_text']['size']
    assert first == second == 12.0


def test_options_writer_preserves_typos_and_unknown_keys(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    (tmp_path / 'options.txt').write_text(json.dumps({
        'typography': {'x_tick_label_text': {'size': 'huge'}},
        'geometry': {'figure_edge_padding': -4},
        'my_experiment_note': 'keep me',
    }))
    deeptoolsr_list_tools.process_args(['options'])
    stored = _stored(tmp_path)
    # The user's original (invalid) values and unknown keys survive verbatim.
    assert stored['typography']['x_tick_label_text']['size'] == 'huge'
    assert stored['geometry']['figure_edge_padding'] == -4
    assert stored['my_experiment_note'] == 'keep me'
    # ... and the reasons are recorded for the user.
    assert any('x_tick_label_text.size' in msg for msg in stored['_invalid'])
    assert any('figure_edge_padding' in msg for msg in stored['_invalid'])


def test_options_writer_preserves_invalid_whole_style_section(
        tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    (tmp_path / 'options.txt').write_text(json.dumps({
        'geometry': 'not an object'}))
    deeptoolsr_list_tools.process_args(['options'])
    stored = _stored(tmp_path)
    assert stored['geometry'] == 'not an object'
    assert any('geometry: expected an object' in msg
               for msg in stored['_invalid'])


def test_load_style_falls_back_without_writing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    (tmp_path / 'options.txt').write_text(json.dumps({
        'font_multiplier': 3.0,
        'typography': {'y_tick_label_text': {'size': 0}},
    }))
    before = (tmp_path / 'options.txt').read_text()
    style = run_options.resolve_run_options(
        argparse.Namespace(config='auto', numberOfProcessors='auto'),
        plotting=True).style
    # Valid override applied, invalid one replaced by its default in memory.
    assert style.font_multiplier == 3.0
    assert style.typography.y_tick_label_text.size == 8.0
    assert 'y_tick_label_text.size' in capsys.readouterr().err
    # The plotting path must never rewrite the user's file.
    assert (tmp_path / 'options.txt').read_text() == before


def test_load_style_missing_file_returns_defaults(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    style = run_options.resolve_run_options(
        argparse.Namespace(config='auto', numberOfProcessors='auto'),
        plotting=True).style
    assert style.font_family == ('sans-serif',)
    assert style.font_multiplier == 1.0
    assert not (tmp_path / 'options.txt').exists()


# From audit regressions.

@pytest.fixture()
def io_native_backends(monkeypatch):
    monkeypatch.delenv('DTP_BAM_BACKEND', raising=False)


def sparse_inputs(root):
    source = root / 'source.bw'
    with pyBigWig.open(str(source), 'w') as bw:
        bw.addHeader([('chr1', 100)])
        bw.addEntries(['chr1', 'chr1'], [10, 50], ends=[20, 70], values=[100.0, 1.0])
    bed = root / 'regions.bed'
    bed.write_text('chr1\t10\t30\tbad\t0\t+\nchr1\t50\t70\tgood\t0\t+\n')
    return ['reference-point', '-S', str(source), '-R', str(bed), '-a', '20', '-b', '0', '--binSize', '10', '--sortRegions', 'keep']


@pytest.mark.usefixtures('io_native_backends')
def test_per_bin_std_is_no_longer_advertised(tmp_path):
    output = tmp_path / 'std.gz'
    with pytest.raises(SystemExit) as error:
        computeMatrix.main(sparse_inputs(tmp_path) + ['--averageTypeBins', 'std', '-o', str(output)])
    assert error.value.code == 2
    assert not output.exists()


# Argument contract.

TEST_DATA = Path(__file__).parent.parent / 'test_data'


MATRIX = TEST_DATA / 'computeMatrixOperations.mat.gz'


@pytest.mark.parametrize('command,extra,message', [('heatmap', ['--kmeans', '2', '--hclust', '2'], 'not allowed with argument'), ('heatmap', ['--kmeans', '2', '--quantiles', '2'], 'cannot be combined'), ('heatmap', ['--silhouette'], 'requires --kmeans or --hclust'), ('profile', ['--kmeans', '2', '--hclust', '2'], 'not allowed with argument'), ('profile', ['--hclust', '2', '--quantiles', '2'], 'cannot be combined'), ('profile', ['--silhouette'], 'requires --kmeans or --hclust')])
def test_clustering_compatibility_table(tmp_path, capsys, command, extra, message):
    process = plotHeatmap.process_args if command == 'heatmap' else plotProfile.process_args
    with pytest.raises(SystemExit):
        process(['-m', str(MATRIX), '-o', str(tmp_path / 'out.pdf')] + extra)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize('command,option,value,message', [('heatmap', '--heatmapHeight', '2.9', 'between 3 and 100'), ('heatmap', '--heatmapHeight', '101', 'between 3 and 100'), ('heatmap', '--heatmapWidth', '0.9', 'between 1 and 100'), ('heatmap', '--heatmapWidth', '101', 'between 1 and 100'), ('profile', '--profileHeight', '0.4', 'between 0.5 and 100'), ('profile', '--profileHeight', '101', 'between 0.5 and 100'), ('profile', '--profileWidth', '0.9', 'between 1 and 100'), ('profile', '--profileWidth', '101', 'between 1 and 100')])
def test_plot_dimension_contract_table(tmp_path, capsys, command, option, value, message):
    process = plotHeatmap.process_args if command == 'heatmap' else plotProfile.process_args
    with pytest.raises(SystemExit):
        process(['-m', str(MATRIX), '-o', str(tmp_path / 'out.pdf'), option, value])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize('extra,message', [(['--bootstrapReplicates', '20'], 'unused unless --plotType bootstrap'), (['--ci_level', '0.8'], 'unused unless --plotType ci or bootstrap'), (['--pseudocount', '1'], 'unused unless --averageType geom_mean'), (['--trim_perc', '0.1'], 'unused unless --averageType trim_mean')])
def test_explicit_inert_profile_bootstrap_controls_warn(tmp_path, capsys, extra, message):
    plotProfile.process_args(['-m', str(MATRIX), '-o', str(tmp_path / 'out.pdf')] + extra)
    assert message in capsys.readouterr().err


@pytest.mark.parametrize('extra,message', [(['--pseudocountSummaryPlot', '1'], 'unused unless --averageTypeSummaryPlot geom_mean'), (['--trimPercSummaryPlot', '0.1'], 'unused unless --averageTypeSummaryPlot trim_mean'), (['--colorNumber', '16'], 'unused without --colorList'), (['--bootstrapReplicates', '20'], 'unused unless --plotTypeSummaryPlot bootstrap'), (['--ci_level', '0.8'], 'unused unless --plotTypeSummaryPlot ci or bootstrap'), (['--showSummaryPlot', 'off', '--averageTypeSummaryPlot', 'median'], 'summary-plot statistic options are unused'), (['--showSummaryPlot', 'off', '--ci_level', '0.8'], 'summary-plot statistic options are unused')])
def test_explicit_inert_heatmap_controls_warn(tmp_path, capsys, extra, message):
    plotHeatmap.process_args(['-m', str(MATRIX), '-o', str(tmp_path / 'out.pdf')] + extra)
    assert message in capsys.readouterr().err


def test_incompatible_hidden_heatmap_summary_is_only_warned(tmp_path, capsys):
    plotHeatmap.process_args(['-m', str(MATRIX), '-o', str(tmp_path / 'out.pdf'), '--showSummaryPlot', 'off', '--plotTypeSummaryPlot', 'se', '--averageTypeSummaryPlot', 'median'])
    assert 'summary-plot statistic options are unused' in capsys.readouterr().err


def test_options_save_keeps_symlink_and_sibling_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    (tmp_path / 'real.json').write_text('{}')
    (tmp_path / 'options.txt').symlink_to('real.json')
    (tmp_path / 'options.tmp').write_text('mine')
    deeptoolsr_list_tools.process_args(['options', '--numberOfProcessors', '2'])
    assert (tmp_path / 'options.txt').is_symlink()
    assert json.loads((tmp_path / 'real.json').read_text())[
        'number_of_processors'] == 2
    assert (tmp_path / 'options.tmp').read_text() == 'mine'
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        'options.tmp', 'options.txt', 'real.json']


def test_corrupt_options_file_is_an_error_and_kept(tmp_path, monkeypatch):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    (tmp_path / 'options.txt').write_text('{"raster_filter": ')
    with pytest.raises(SystemExit, match='cannot read options file'):
        deeptoolsr_list_tools.process_args(['options', '--rasterFilter', 'box'])
    assert (tmp_path / 'options.txt').read_text() == '{"raster_filter": '


def test_parallel_options_saves_never_tear_the_file(tmp_path):
    import concurrent.futures
    path = tmp_path / 'options.txt'
    payload = {'pad': 'x' * 200000}
    # Windows refuses to replace or open a file another thread is replacing or
    # reading (WinError 5): such a save or read fails whole, never half-written.
    busy = PermissionError if os.name == 'nt' else ()

    def save_and_read(index):
        try:
            config.save_options({**payload, 'index': index}, path)
            return json.loads(path.read_text())['pad']
        except busy:
            return payload['pad']
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for pad in pool.map(save_and_read, range(32)):
            assert pad == payload['pad']
    assert [p.name for p in tmp_path.iterdir()] == ['options.txt']


def test_font_multiplier_upper_limit_is_ten(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))
    deeptoolsr_list_tools.process_args(['options', '--fontMultiplier', '10'])
    assert _stored(tmp_path)['font_multiplier'] == 10.0
    (tmp_path / 'options.txt').write_text(json.dumps({'font_multiplier': 1e308}))
    resolved = run_options.resolve_run_options(
        argparse.Namespace(config='auto', numberOfProcessors='auto'),
        plotting=True)
    assert resolved.style.font_multiplier == 1.0
    err = capsys.readouterr().err
    assert err.count('\n') == 1 and 'font_multiplier' in err
    assert 'at most 10' in err


@pytest.mark.parametrize('content', [b'{"font_multiplier": 1.5', b'\xff\xfe',
                                     b'[1]'])
def test_damaged_options_file_is_an_error_for_every_tool(tmp_path, content):
    damaged = tmp_path / 'damaged.txt'
    damaged.write_bytes(content)
    matrix = Path(__file__).parent.parent / 'test_heatmapper' / 'master.mat.gz'
    with pytest.raises(SystemExit) as plot:
        plotHeatmap.main(['-m', str(matrix), '-o', str(tmp_path / 'h.png'),
                          '--config', str(damaged)])
    with pytest.raises(SystemExit) as compute:
        computeMatrix.main(['reference-point', '-S', str(tmp_path / 'x.bw'),
                            '-R', str(tmp_path / 'x.bed'),
                            '-o', str(tmp_path / 'x.gz'),
                            '--config', str(damaged)])
    for caught in (plot, compute):
        message = str(caught.value)
        assert str(damaged) in message and '\n' not in message
        assert 'options file' in message
    assert not (tmp_path / 'h.png').exists()


def test_options_without_changes_does_not_rewrite(tmp_path, capsys):
    path = tmp_path / 'options.txt'
    deeptoolsr_list_tools.process_args(['options', '--config', str(path)])
    assert 'Saved options' in capsys.readouterr().out
    before = path.read_bytes()
    stored = json.loads(before)
    stored['geometry']['figure_edge_padding'] = -4
    path.write_text(json.dumps(stored))
    before = path.read_bytes()
    deeptoolsr_list_tools.process_args(['options', '--config', str(path)])
    output = capsys.readouterr().out
    assert path.read_bytes() == before
    assert 'Saved options' not in output and 'figure_edge_padding' in output
    deeptoolsr_list_tools.process_args(
        ['options', '--config', str(path), '--fontMultiplier', '2'])
    assert 'Saved options' in capsys.readouterr().out
    stored = json.loads(path.read_bytes())
    assert stored['font_multiplier'] == 2.0
    assert any('figure_edge_padding' in msg for msg in stored['_invalid'])


@pytest.mark.skipif(importlib.util.find_spec('svgslide') is None,
                    reason='svgslide (the deepToolsR[pptx] extra) is not '
                    'installed')
def test_pptx_options_round_trip_and_change_the_output(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv('DEEPTOOLSR_CONFIG_DIR', str(tmp_path))

    def shapes(name):
        output = tmp_path / name
        plotProfile.main(['-m', str(MATRIX), '-o', str(output)])
        with zipfile.ZipFile(output) as package:
            return package.read('ppt/slides/slide1.xml').count(b'<p:sp>')

    deeptoolsr_list_tools.process_args(['options'])
    stored = _stored(tmp_path)
    assert (stored['pptx_merge'], stored['pptx_merge_scope'],
            stored['pptx_precision']) == (2000, 'group', None)
    default = shapes('default.pptx')
    # Every tick mark looks the same: merged figure-wide when sets of two
    # merge, one shape each when nothing merges.
    deeptoolsr_list_tools.process_args([
        'options', '--pptxMerge', '0', '--pptxMergeScope', 'figure',
        '--pptxPrecision', '0.01'])
    stored = _stored(tmp_path)
    assert (stored['pptx_merge'], stored['pptx_merge_scope'],
            stored['pptx_precision']) == (0, 'figure', 0.01)
    assert 'PowerPoint merge: 0' in capsys.readouterr().out
    merged = shapes('merged.pptx')
    deeptoolsr_list_tools.process_args(['options', '--pptxMerge', 'none'])
    assert _stored(tmp_path)['pptx_merge'] is None
    assert 'PowerPoint merge: none' in capsys.readouterr().out
    unmerged = shapes('unmerged.pptx')
    assert merged < default <= unmerged
    deeptoolsr_list_tools.process_args([
        'options', '--pptxMerge', 'default', '--pptxMergeScope', 'default',
        '--pptxPrecision', 'default'])
    stored = _stored(tmp_path)
    assert (stored['pptx_merge'], stored['pptx_merge_scope'],
            stored['pptx_precision']) == (2000, 'group', None)
    with pytest.raises(SystemExit):
        deeptoolsr_list_tools.process_args(['options', '--pptxPrecision', '0'])

    # Invalid stored values fall back to the defaults, with a warning.
    config.save_options({'pptx_merge': -1, 'pptx_merge_scope': 'page',
                         'pptx_precision': 'fine'})
    capsys.readouterr()
    assert shapes('fallback.pptx') == default
    warnings = capsys.readouterr().err
    for key in ('pptx_merge', 'pptx_merge_scope', 'pptx_precision'):
        assert 'ignoring invalid {}'.format(key) in warnings
