"""The shared plot command front end over one matrix and cell plan."""

import sys
import unicodedata

from deeptoolsr import parserCommon
from deeptoolsr.cli_errors import concise_cli_errors
from deeptoolsr.matrix import save, save_bed
from deeptoolsr.matrix_file import matrix_output_is_compressed
from deeptoolsr.path_validation import OutputSet, portable_file_name
from deeptoolsr.prepare import (
    DataError, OptionError, PlotData, _common_spec, command_labels,
    listed_samples, option_error, parse_command, warning_text)
from deeptoolsr.plotting.cli_io import check_plot_outputs
from deeptoolsr.plotting.matrix_plan import resolve_matrix_plan
from deeptoolsr.plotting.matrix_spec import project_matrix_spec
from deeptoolsr.plotting.matrix_figure import build_matrix_figure
from deeptoolsr.plotting.prepared import prepare_matrix
from deeptoolsr.plotting.profile import write_profile_table
from deeptoolsr.plotting.series import flat_label
from deeptoolsr.plotting.rendering import (
    require_svgslide, resolve_figure_format, save_figure_atomic)
from deeptoolsr.stats import statistics_spec


def order_rows(matrix, args, layout_for, emit, *, shown=None):
    """The order stage: the request's DataSpec and its filtered, clustered and
    sorted rows, with their preparation warnings (not yet reported).

    ``layout_for(spec)`` prepares the rows (``prepare``, or a session's
    cache of it); ``shown`` overrides ``rows_shown(args)``.
    """
    spec = _common_spec(args, matrix.header, shown)
    if args.hclust is not None:
        emit('stdout', 'Performing hierarchical clustering.'
             'Please note that it might be very slow for large datasets.\n\n')
    layout, warnings = layout_for(spec)
    return spec, layout, warnings


def report_data_error(error, args, emit):
    """Report the warnings that came before a DataError."""
    for warning in error.warnings:
        emit('stderr', warning_text(
            warning, error.layout, regions_label=args.regionsLabel)
            if error.layout is not None else str(warning))


def plot_data(args, matrix, layout, spec):
    """The rows with the request's display labels."""
    labels = command_labels(args, layout, spec, matrix.header)
    return PlotData(matrix, layout, labels, args.run_options.threads,
                    args.distanceUnit, args.distanceUnitLocation)


def _prepare_data(matrix, args, spec, layout, warnings, emit):
    """Label the ordered rows and report the order stage as the CLI does."""
    data = plot_data(args, matrix, layout, spec)
    ordering = ('Samples used for ordering within each group:  {}\n'.format(
        [number - 1 for number in listed_samples(
            args.sortUsingSamples, data.labels.samples, '--sortUsingSamples')])
        if args.sortUsingSamples is not None else None)
    for warning in warnings:
        if not args.show_heatmap or not warning.kind.startswith('silhouette_'):
            emit('stderr', warning_text(
                warning, layout, regions_label=args.regionsLabel))
    if data.labels.unformed is not None:
        emit('stderr', warning_text(data.labels.unformed, layout))
    if args.show_heatmap:
        if args.sortRegions != 'no' and ordering is not None:
            emit('stdout', ordering)
        for warning in warnings:
            if warning.kind.startswith('silhouette_'):
                emit('stderr', warning_text(warning, layout))
    elif (spec.row_order_consumed and spec.sort_method not in ('no', 'keep')
          and spec.cluster_k is None and ordering is not None):
        emit('stdout', ordering)
    return data


# How each tool asks for a profile panel, for errors that need one.
_PROFILE_PANEL_OPTION = {
    'plotMatrixR': '--profile',
    'plotHeatmapR': '--showSummaryPlot on',
}


def check_outputs(args, group_paths=()):
    if args.outFileNameData and not args.show_profile:
        raise OptionError(
            '--outFileNameData writes the profile values and needs a '
            'profile panel ({})'.format(_PROFILE_PANEL_OPTION[args.tool]),
            prefix='Error: ', exit_code=1)
    outputs = [
        (args.outFileName, '--outFileName/-out/-o'),
        (args.outFileNameData, '--outFileNameData'),
        (args.outFileNameMatrix, '--outFileNameMatrix'),
        (args.outFileSortedRegions, '--outFileSortedRegions'),
        *((path, '--outFileSortedRegionsPerGroup') for path in group_paths)]
    try:
        check_plot_outputs(args.matrixFile, outputs)
        if args.outFileName is not None and resolve_figure_format(
                args.outFileName, args.plotFileFormat) == 'pptx':
            require_svgslide()
    except ImportError as error:
        raise option_error(error) from None
    except ValueError as error:
        if isinstance(error, DataError):
            raise
        raise option_error(error) from error


def _group_region_paths(args, labels):
    """PREFIX_<label>.bed of every drawn group; clashing names are refused."""
    prefix = args.outFileSortedRegionsPerGroup
    if prefix is None:
        return ()
    if prefix.lower().endswith('.bed'):
        prefix = prefix[:-len('.bed')]
    paths, seen = [], {}
    for label in labels.group_keys:
        name = portable_file_name(flat_label(label, args.nestedHeaders))
        if not name:
            raise option_error(ValueError(
                f"--outFileSortedRegionsPerGroup: region group '{label}' "
                'gives an empty file name; name it with --regionsLabel'))
        key = unicodedata.normalize('NFC', name).casefold()
        if key in seen:
            raise option_error(ValueError(
                f"--outFileSortedRegionsPerGroup: region groups "
                f"'{seen[key]}' and '{label}' would both be written to "
                f"{prefix}_{name}.bed; give them different names with "
                '--regionsLabel'))
        seen[key] = label
        paths.append(f'{prefix}_{name}.bed')
    return tuple(paths)


def _stage_outputs(outputs, args, group_paths):
    """Stage the auxiliary outputs; each is published atomically."""
    return (outputs.stage(args.outFileNameData, '.profile.tsv.tmp'),
            outputs.stage(args.outFileNameMatrix, '.matrix.tmp'),
            outputs.stage(args.outFileSortedRegions, '.regions.tmp'),
            tuple(outputs.stage(path, '.regions.tmp')
                  for path in group_paths))


def _write_outputs(paths, args, data, plan, spec, prepared, samples):
    table, matrix, regions, group_regions = paths
    if table:
        write_profile_table(table, plan, prepared, spec)
    if matrix:
        save(data.matrix, data.layout, data.labels, matrix,
             compressed=matrix_output_is_compressed(args.outFileNameMatrix),
             threads=args.run_options.threads, samples=samples)
    if regions:
        with open(regions, 'w', newline='', encoding='utf-8') as handle:
            save_bed(data.matrix, data.layout, data.labels, handle)
    for group, path in enumerate(group_regions):
        with open(path, 'w', newline='', encoding='utf-8') as handle:
            save_bed(data.matrix, data.layout, data.labels, handle,
                     group=group)


def _stage_data(session, args, cancelled, progress, emit):
    """Load and order through the session's resident matrix and caches."""
    threads = args.run_options.threads
    session.stage('load', cancelled, progress)
    matrix = session.matrix_for(args.matrixFile, threads)
    session.stage('order', cancelled, progress)
    try:
        spec, layout, warnings = order_rows(
            matrix, args, lambda spec: session.layout(spec, threads), emit)
        return _prepare_data(matrix, args, spec, layout, warnings, emit), spec
    except DataError as error:
        report_data_error(error, args, emit)
        raise


def _plan_for_request(args, tool, data):
    figure_spec = project_matrix_spec(args, tool)
    try:
        plan, sample_plans, scales = resolve_matrix_plan(
            data.matrix.header, data.layout, data.labels, figure_spec)
    except OptionError:
        raise
    except ValueError as error:
        raise option_error(error) from error
    return figure_spec, plan, sample_plans, scales


def _prepare_numeric(args, data, figure_spec, plan, sample_plans, scales,
                     numeric, stage, emit):
    stage('statistics')
    try:
        prepared = prepare_matrix(
            data, plan, sample_plans, scales, figure_spec, args.run_options,
            numeric=numeric)
    except ValueError as error:
        if isinstance(error, (DataError, OptionError)):
            raise
        raise option_error(error) from error
    for message in prepared.warnings:
        emit('stderr', f'WARNING: {message}\n')
    if not numeric.limits_staged:
        stage('limits')
    return prepared


def draw_rows(data, data_spec, args, numeric, extents, stage, emit):
    """The plot stage: plan, numbers, figure and every requested output.

    Returns the written paths and the request's ``MatrixFigureSpec``.
    ``numeric`` (a ``StagedNumeric``) supplies statistics, scans and
    bitmaps; ``stage(name)`` is called as each later stage begins. Without
    ``--outFileName`` no figure is built; the other outputs are written.
    """
    run_options = args.run_options
    group_paths = _group_region_paths(args, data.labels)
    if group_paths:
        check_outputs(args, group_paths)
    figure_spec, plan, sample_plans, scales = _plan_for_request(
        args, args.tool, data)
    prepared = _prepare_numeric(
        args, data, figure_spec, plan, sample_plans, scales, numeric, stage,
        emit)
    with OutputSet() as outputs:
        plot_path = outputs.stage(args.outFileName, '.plot.tmp')
        paths = _stage_outputs(outputs, args, group_paths)
        stage('scene')
        try:
            figure = None if plot_path is None else build_matrix_figure(
                data.matrix, data.layout, data.labels, plan, figure_spec,
                prepared, run_options, extents,
                raster_renderer=numeric.render)[0]
            stage('publish')
            if figure is not None:
                save_figure_atomic(
                    figure, plot_path, dpi=figure_spec.dpi,
                    image_format=resolve_figure_format(
                        args.outFileName, args.plotFileFormat),
                    pptx=run_options.pptx)
            _write_outputs(paths, args, data, plan, figure_spec, prepared,
                           data_spec.drawn_samples)
        except ValueError as error:
            if isinstance(error, (DataError, OptionError)):
                raise
            raise option_error(error) from error
    return tuple(path for path in (
        args.outFileName, args.outFileNameData, args.outFileNameMatrix,
        args.outFileSortedRegions) if path) + group_paths, figure_spec


def run_session_request(session, args, run_options, *, cancelled, progress,
                        emit):
    """Run one parsed plot request through a session: the CLI and serve.

    The order and plot stages are the cores the function steps run too
    (``deeptoolsr.api``); the session adds its resident matrix and caches.
    """
    from deeptoolsr.session import (StagedNumeric, project_color_spec,
                                    project_scan_spec, project_scene_digest)

    def stage(name):
        session.stage(name, cancelled, progress)

    args.run_options = run_options
    check_outputs(args)
    data, data_spec = _stage_data(session, args, cancelled, progress, emit)
    outputs, figure_spec = draw_rows(
        data, data_spec, args, StagedNumeric(session, stage), session.extents,
        stage, emit)
    digest = project_scene_digest(
        args, figure_spec, data_spec,
        statistics_spec(figure_spec) if figure_spec.show_profile else None,
        project_scan_spec(figure_spec), project_color_spec(figure_spec),
        data.layout, config_digest=session.config_digest)
    return outputs, digest


def matrix_main(tool):
    """Return a CLI entry point with the tool's pinned parser and messages."""
    @concise_cli_errors(tool, errors=(ValueError, OSError))
    def main(argv=None):
        from deeptoolsr.session import PlotSession

        raw = list(sys.argv[1:] if argv is None else argv)

        def emit(stream, message):
            (sys.stdout if stream == 'stdout' else sys.stderr).write(message)

        try:
            PlotSession(cache_bytes=0).run([tool, *raw], mode='cli', emit=emit)
        except OptionError as error:
            if error.parser_error:
                parserCommon.plot_parser(tool).error(str(error))
            if error.exit_code == 1:
                raise SystemExit(error.prefix + str(error)) from error
            sys.stderr.write(error.prefix + str(error) + '\n')
            raise SystemExit(error.exit_code) from error
        except DataError as error:
            if error.parser_error:
                parserCommon.plot_parser(tool).error(str(error))
            raise SystemExit(str(error)) from error
    return main


def parse_arguments(args=None):
    return parserCommon.plot_parser('plotMatrixR')


def process_args(args=None):
    return parse_command('plotMatrixR', args, 'cli')


main = matrix_main('plotMatrixR')
