"""deepToolsR's Python function API.

Plain functions with keyword arguments that return data: they never exit,
never read ``sys.argv`` and never change their arguments, and errors are
ordinary exceptions with plain messages. Long-running functions take an
optional ``check`` callable, called between chunks of work; whatever it
raises stops the work.

The plot functions are plotMatrixR as a chain of steps (``read_matrix`` ->
``order_regions`` -> ``profile_statistics`` -> ``plot_matrix``): each takes
only its stage's options, and their results are passed on, never copied.
Their keyword arguments are plotMatrixR's options, read by plotMatrixR's own
parser in memory, and the steps run the stage cores the command runs, so
the files are the command's bytes (docs/FUNCTION_API.md).
"""

import copy
from dataclasses import dataclass, field
import inspect
import os
from pathlib import Path
import re
from typing import NamedTuple
import warnings

import numpy as np

from deeptoolsr import _compute_matrix_native
from deeptoolsr.matrix import Matrix

__all__ = ["DeepToolsRWarning", "Matrix", "MatrixRows", "ProfileStatistics",
           "RegionSignal", "describe_plot", "order_regions", "plot_matrix",
           "profile_statistics", "read_matrix", "region_groups", "region_signal"]


class DeepToolsRWarning(UserWarning):
    """A warning deepToolsR's commands print on stderr, from a function."""

    def __init__(self, message):
        super().__init__(message)


def _threads(threads):
    if isinstance(threads, bool) or not isinstance(threads, (int, np.integer)) or threads < 1:
        raise ValueError(f"threads must be an integer of at least 1, not {threads!r}")
    return int(threads)


def _stages(check):
    """The stage callback of the plot cores: ``check()`` as each stage begins."""
    if check is not None and not callable(check):
        raise TypeError("check must be callable")
    return (lambda _stage: check()) if check is not None else (lambda _stage: None)


def _quiet(_stream, _message):
    """An ``emit`` for a parse whose warnings another parse reports."""


def _plain(message):
    """A warning's text without the command's ``WARNING:`` prefix and newline."""
    message = message.strip()
    return message[len("warning: "):] if message.lower().startswith("warning: ") else message


def _plain_record(record):
    """The record with its warning texts plain (see ``_plain``)."""
    record["warnings"] = [_plain(message) for message in record["warnings"]]
    for problem in record["problems"]:
        if problem["severity"] == "warning":
            problem["message"] = _plain(problem["message"])
    return record


def _warn(stream, message):
    """The cores' ``emit``: warnings become DeepToolsRWarning, notes are dropped."""
    if stream == "stderr":
        warnings.warn(_plain(message), DeepToolsRWarning, stacklevel=2)


class RegionSignal(NamedTuple):
    """Signal of every file over every region, each of shape (regions, files)."""

    sum: np.ndarray
    """Value x bases with a finite value, added over the region (float64)."""
    max: np.ndarray
    """Largest finite value in the region (float64); NaN when ``covered`` is 0."""
    covered: np.ndarray
    """Number of bases with a finite value (int64)."""


def _coordinates(values, name):
    """Integer coordinates as a 1-D array; contiguous int32/int64 arrays are used as they are."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size and array.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integers, not {array.dtype}")
    if array.dtype not in (np.int32, np.int64) or not array.flags.c_contiguous:
        array = np.ascontiguousarray(array, dtype=np.int64)
    return array


def region_signal(files, chroms, starts, ends, *, absolute=False, threads=1, check=None):
    """Sum, maximum and covered bases of each file's signal over each region.

    Parameters
    ----------
    files : sequence of str or path-like
        bigWig or bedGraph files, mixed freely. A file that starts with the
        bigWig magic number is read as bigWig; any other file as bedGraph
        (plain or gzip; ``track``, ``browser`` and ``#`` lines are skipped).
    chroms : sequence of str
        One chromosome name per region. Every file resolves a name itself: the
        exact name, else its alias (``chr1`` and ``1``, ``chrM`` and ``MT``).
        A chromosome a file lacks gives no signal (sum 0, covered 0, max NaN).
    starts, ends : sequence of int
        0-based region coordinates, end exclusive (BED). A C-contiguous int32
        or int64 NumPy array is read in place. Every end must be after its
        start; bases past a chromosome's end have no signal.
    absolute : bool or sequence of bool
        Use the absolute value of the signal (e.g. a minus-strand file stored
        as negative numbers): one value for all files, or one per file.
    threads : int
        Threads to split the regions over.
    check : callable, optional
        Called without arguments after every few thousand regions; whatever
        it raises stops the work and propagates (no partial result).

    Returns
    -------
    RegionSignal
        ``(sum, max, covered)``, arrays of shape ``(len(starts), len(files))``.
        Stored non-finite values are skipped, with a warning once per file.

    Example
    -------
    >>> signal = region_signal(["sample.bw"], ["chr1"], [1000], [2000])
    >>> mean_over_covered_bases = signal.sum[0, 0] / signal.covered[0, 0]

    Several regions, e.g. the gene body of GENE1 and its promoter, are rows:

    >>> signal = region_signal(["sample.bw", "sample.bedgraph.gz"],
    ...                        ["chr1", "chr1"], [5000, 3000], [9000, 5000],
    ...                        threads=4)
    >>> signal.sum.shape
    (2, 2)
    """
    paths = [os.fspath(path) for path in files]
    if not paths:
        raise ValueError("at least one file is required")
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"file not found: {path}")
    chroms = list(chroms)
    if not all(isinstance(chrom, str) for chrom in chroms):
        raise TypeError("chroms must be strings")
    starts = _coordinates(starts, "starts")
    ends = _coordinates(ends, "ends")
    if not len(chroms) == len(starts) == len(ends):
        raise ValueError(
            f"chroms, starts and ends must have the same length "
            f"(got {len(chroms)}, {len(starts)} and {len(ends)})")
    if isinstance(absolute, (bool, np.bool_)):
        absolute = [bool(absolute)] * len(paths)
    else:
        absolute = [bool(value) for value in absolute]
        if len(absolute) != len(paths):
            raise ValueError(
                f"absolute has {len(absolute)} values for {len(paths)} files")
    threads = _threads(threads)
    _stages(check)
    return RegionSignal(*_compute_matrix_native.region_signal(
        paths, chroms, starts, ends, absolute, threads, check))


# plotMatrixR as functions. An argument is the snake_case of its parser
# destination, except these.
_RENAMED = {"quantileSortedRegions": "quantiles", "show_profile": "profile",
            "show_heatmap": "heatmap", "plotFileFormat": "file_format",
            "outFileName": "file", "outFileNameData": "profile_values",
            "outFileNameMatrix": "plotted_matrix",
            "outFileSortedRegions": "sorted_regions",
            "outFileSortedRegionsPerGroup": "group_regions"}


def _option_actions():
    """Argument name -> the plotMatrixR parser action it sets."""
    from deeptoolsr.parserCommon import plot_parser
    from deeptoolsr.session import OPTION_STAGES

    return {_RENAMED.get(action.dest) or re.sub(r"(?<!^)(?=[A-Z])", "_", action.dest).lower(): action
            for action in plot_parser("plotMatrixR")._actions
            if OPTION_STAGES.get(action.dest) not in (None, "source", "execution", "ignored")}


def _default(action):
    """An option's parser default in its Python form (``yes``/``no`` as bools)."""
    return {"yes": True, "no": False}.get(action.default, action.default) \
        if isinstance(action.default, str) else action.default


def _token(value, text):
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, (list, tuple)):
        return ",".join(map(str, value))
    value = str(value)
    # Labels and titles are plain text: escape what plotMatrixR decodes.
    return value.replace("\\", "\\\\").replace("=", "\\=").replace("\n", "\\n") if text else value


def _tokens(arguments):
    """plotMatrixR's tokens for the option arguments that differ from its defaults.

    A list with ``None`` sets only the slots it fills (``N=value``).
    """
    from deeptoolsr.parserCommon import per_target_options
    from deeptoolsr.session import OPTION_STAGES

    actions = _option_actions()
    per_target = {entry["option"] for entry in per_target_options("plotMatrixR")}
    tokens = []
    for name, value in arguments.items():
        action = actions.get(name)
        if action is None or value is None or _same(value, _default(action)):
            continue
        spelling = _spelling(action)
        text = OPTION_STAGES[action.dest] == "labels" or action.dest == "colorbarLabels"
        if action.nargs == 0:
            tokens += [spelling] if value else []
        elif action.nargs in ("+", "*"):
            values = list(value) if isinstance(value, (list, tuple)) else [value]
            items = [_token(item, text) for item in values]
            if None in values:
                if per_target.isdisjoint(action.option_strings):
                    raise ValueError(f"{name}: None leaves a slot automatic, which only "
                                     "options that address slots allow")
                items = [f"{slot}={_token(item, text)}"
                         for slot, item in enumerate(values, 1) if item is not None]
                if action.dest == "colorbarLabels" and items:
                    items.insert(0, "auto")  # A bar not named keeps its automatic title
            tokens += [spelling, *items] if items else []
        else:
            tokens.append(f"{spelling}={_token(value, text)}")
    return tokens


def _spelling(action):
    """The option spelling the tokens and messages use."""
    return ("--" + action.dest if "--" + action.dest in action.option_strings else
            next(option for option in action.option_strings if option.startswith("--")))


# The per-slot options that also take {label: value}, and the slots they
# address: the profile series (legend labels), or the sample sets (the title
# of each set's first panel or heatmap cell).
_BY_LABEL = {"colors": "series", "color_map": "set", "color_list": "set", "z_min": "set",
             "z_max": "set", "z_mid": "set", "y_min": "set", "y_max": "set"}


def _slot_labels(args, header, layout, spec, counts):
    """The label of every series slot and every sample set, in slot order,
    as the figure shows it without region counts (``args`` is this pass's
    own namespace)."""
    from deeptoolsr.plotting.matrix_plan import resolve_matrix_plan
    from deeptoolsr.plotting.matrix_spec import project_matrix_spec
    from deeptoolsr.prepare import collecting_problems, command_labels

    args.showRegionCounts = False
    with collecting_problems():
        plan, sample_plans, _ = resolve_matrix_plan(
            header, layout, command_labels(args, layout, spec, header, counts=counts),
            project_matrix_spec(args, "plotMatrixR"), counts)
    titles = {panel.index: panel.title for panel in plan.panels}
    series = {item.key: item.label for item in plan.series}
    domain = plan.color_domains[0] if args.show_profile else None
    # A series heatmap colours panels, not series.
    kind = "series" if domain is not None and domain.kind == "series" else "panel"
    return {"series": (kind, [series[slot.series[0]] if kind == "series" else
                              titles[slot.panels[0]] for slot in (domain.slots if domain else ())]),
            "set": ("panel", [next(cell.title for cell in plan.cells if cell.sample_set == index)
                              for index in range(len(sample_plans))])}


def _by_label(arguments, parse, header, layout, spec, counts=None):
    """``arguments`` with every {label: value} turned into a list by slot.

    ``parse(arguments)`` gives the namespace whose figure the labels are
    read from. Returns the arguments, ``{spelling: (noun, {slot: label})}``
    of the slots set by label (for messages) and the unknown-label warnings.
    """
    named = {name: value for name, value in arguments.items()
             if name in _BY_LABEL and isinstance(value, dict)}
    if not named:
        return arguments, {}, []
    labels = _slot_labels(parse({**arguments, **dict.fromkeys(named)}),
                          header, layout, spec, counts)
    actions, labelled, warned = _option_actions(), {}, []
    for name, value in named.items():
        noun, slots = labels[_BY_LABEL[name]]
        unknown = [key for key in value if key not in slots]
        if unknown:
            warned.append(f"{name}: no {noun} is labelled "
                          f"{', '.join(map(repr, unknown))}; the labels are "
                          f"{', '.join(map(repr, dict.fromkeys(slots))) or 'none'}")
        values = [value.get(label) for label in slots]
        arguments = {**arguments, name: values if any(item is not None for item in values) else None}
        labelled[_spelling(actions[name])] = (noun, {
            slot: label for slot, label in enumerate(slots, 1) if label in value})
    return arguments, labelled, warned


def _labelled(error, labelled):
    """``error`` naming the label its slot was set by, when set by label."""
    noun, slots = labelled.get(error.option, (None, {}))
    if error.slot not in slots:
        return error
    named = copy.copy(error)
    named.args = (f"{error} ({noun} '{slots[error.slot]}')",)
    return named


def _same(value, default):
    """Whether an argument is its option's default (so it gives no token)."""
    if isinstance(value, bool) or isinstance(default, bool):
        return value is default
    try:
        return bool(value == default)
    except (TypeError, ValueError):
        return False


def _parse(source, tokens, threads, *, mode="worker", emit=None):
    """plotMatrixR's namespace for ``tokens``, validated by its parser."""
    from deeptoolsr.prepare import parse_command

    args = parse_command("plotMatrixR", [f"--matrixFile={source}", f"--numberOfProcessors={threads}",
                                         *tokens], mode, emit=emit)
    args.tool = "plotMatrixR"
    return args


def _run_options(args, config, *, plotting, emit):
    """Run options from the options file ``config`` (None: built-in settings)."""
    from deeptoolsr import options

    path = raw = None
    if config is not None:
        path = Path(os.fspath(config)).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"options file not found: {path}")
        raw = options.read_config_bytes(path)
    return options.resolve_run_options_from_bytes(args, raw, path, plotting=plotting, emit=emit)


def _held(result, **private):
    for name, value in private.items():
        object.__setattr__(result, name, value)
    return result


@dataclass(frozen=True, eq=False)
class MatrixRows:
    """The rows ``order_regions`` drew from a matrix: an index map over it.

    ``layout.rows`` are the matrix rows in drawing order (None: all, in file
    order) and ``layout.group_bounds`` the groups' positions in them;
    ``options`` are the arguments ``order_regions`` was given.
    """

    matrix: Matrix
    layout: object
    options: dict
    _spec: object = field(default=None, init=False, repr=False)
    _preparation: tuple = field(default=(), init=False, repr=False)
    # Percentile scans of these rows for automatic limits, filled by plot_matrix.
    _scans: dict = field(default_factory=dict, init=False, repr=False)


@dataclass(frozen=True, eq=False)
class ProfileStatistics:
    """The profile numbers of every (group, drawn sample) block of some rows.

    ``blocks`` maps 0-based ``(group, sample)`` to the block's ``x``,
    ``center`` and band (``lower``, ``upper``; None without a band);
    ``options`` are the arguments ``profile_statistics`` was given.
    """

    blocks: dict
    options: dict
    _spec: object = field(default=None, init=False, repr=False)
    _rows: object = field(default=None, init=False, repr=False)


class _Held:
    """plot_matrix's numbers: the held statistics and the rows' scan memo."""

    def __init__(self, rows, statistics):
        self.rows = rows
        self.statistics = statistics

    def statistics_batch(self, data, pairs, spec, threads):
        from deeptoolsr.stats import calculate_group_statistics_batch

        held = (self.statistics.blocks if self.statistics is not None and
                self.statistics._spec == spec else {})
        missing = tuple(dict.fromkeys(pair for pair in pairs if pair not in held))
        computed = dict(zip(missing, calculate_group_statistics_batch(
            data, missing, spec, threads=threads))) if missing else {}
        return tuple(held[pair] if pair in held else computed[pair] for pair in pairs)

    def scan(self, data, probabilities, exact, threads, region=None):
        from deeptoolsr.stats import scan_prepared_matrix

        key = (tuple(probabilities), bool(exact), region)
        if key not in self.rows._scans:
            self.rows._scans[key] = scan_prepared_matrix(
                data, probabilities, exact=exact, threads=threads, region=region)
        return self.rows._scans[key]

    def render_bitmaps(self, requests, threads):
        from deeptoolsr.plotting.heatmap import flush_deferred_heatmap_rasters

        flush_deferred_heatmap_rasters(requests, threads)


def read_matrix(file, *, threads=1, check=None):
    """Load a computeMatrixR matrix (gzip or plain) for the plot functions.

    Returns a ``Matrix``: ``header``, read-only float32 ``values`` (regions x
    bins of every sample), ``regions`` and ``source`` (the file's identity).
    """
    threads = _threads(threads)
    _stages(check)("load")
    return Matrix.load(os.fspath(file), threads)


def order_regions(matrix, *, kmeans=None, hclust=None, cluster_using_samples=None,
                  cluster_using_groups=None, silhouette=False, quantiles=1,
                  sort_regions="ascend", sort_using="mean", sort_using_samples=None,
                  filter_nans="keep", same_group_labels="independent", arrange_groups=None,
                  arrange_samples=None, regions_label=None, samples_label=None,
                  rows_shown=True, config=None, threads=1, check=None):
    """Filter, cluster, sort and group a matrix's rows (plotMatrixR's order options).

    ``rows_shown=False``: the figure and files will not show the row order
    (a profile only), so the rows are not sorted, as plotMatrixR does then.
    Pass ``regions_label``/``samples_label`` only when they change the rows
    (``same_group_labels="merge"``, samples or groups named by label).
    Returns ``MatrixRows``; the matrix is not copied.
    """
    from deeptoolsr.plotMatrix import order_rows, report_data_error
    from deeptoolsr.prepare import DataError, prepare, warning_text

    options = {name: value for name, value in locals().items()
               if name not in ("matrix", "threads", "check")}
    if not isinstance(matrix, Matrix):
        raise TypeError("matrix must be the Matrix read_matrix returns")
    threads = _threads(threads)
    stage = _stages(check)
    args = _parse(matrix.source.realpath, [*_tokens(options), "--profile"], threads)
    args.run_options = _run_options(args, config, plotting=False, emit=_warn)
    stage("order")
    try:
        spec, layout, preparation = order_rows(
            matrix, args, lambda spec: prepare(matrix, spec, threads), _warn,
            shown=bool(rows_shown))
    except DataError as error:
        report_data_error(error, args, _warn)
        raise
    for warning in preparation:
        _warn("stderr", warning_text(warning, layout, regions_label=args.regionsLabel))
    return _held(MatrixRows(matrix, layout, options), _spec=spec, _preparation=preparation)


def profile_statistics(rows, *, average_type="mean", plot_type="lines", pseudocount=None,
                       trim_perc=0.05, ci_level=0.95, bootstrap_replicates=300,
                       threads=1, check=None):
    """The profile's centre and band of every (group, drawn sample) block.

    plotMatrixR's statistics options; ``plot_type`` chooses the band
    (``se``, ``std``, ``ci``, ``bootstrap``) and how plot_matrix draws it.
    Returns ``ProfileStatistics`` for ``plot_matrix``.
    """
    from deeptoolsr.plotting.matrix_spec import project_matrix_spec
    from deeptoolsr.stats import calculate_group_statistics_batch, statistics_spec

    options = {name: value for name, value in locals().items()
               if name not in ("rows", "threads", "check")}
    if not isinstance(rows, MatrixRows):
        raise TypeError("rows must be the MatrixRows order_regions returns")
    threads = _threads(threads)
    stage = _stages(check)
    args = _parse(rows.matrix.source.realpath, ["--profile", *_tokens(options)], threads)
    spec = statistics_spec(project_matrix_spec(args, "plotMatrixR"))
    samples = rows._spec.drawn_samples or range(len(rows.matrix.header.sample_labels))
    pairs = tuple((group, sample) for group in range(len(rows.layout.group_bounds) - 1)
                  for sample in samples)
    stage("statistics")
    blocks = dict(zip(pairs, calculate_group_statistics_batch(rows, pairs, spec, threads=threads)))
    return _held(ProfileStatistics(blocks, options), _spec=spec, _rows=rows)


def region_groups(rows):
    """The region groups ``order_regions`` formed, as plain data.

    Every group the matrix, the clustering or the quantiles formed, before
    ``arrange_groups`` picks and orders them and before
    ``same_group_labels="merge"`` joins them, numbered as ``regions_label``
    (``N=``) and ``arrange_groups`` number them::

        {"groups": [{"number": 1, "label": "cluster_1", "regions": 5}, ...]}

    ``label`` is deepToolsR's own name (the matrix group's, ``cluster_N`` or
    the quantile's); ``regions`` the rows in the group. Groups that held no
    rows (emptied by ``filter_nans``, or clusters that did not form) are not
    listed. Reads the held rows only.
    """
    if not isinstance(rows, MatrixRows):
        raise TypeError("rows must be the MatrixRows order_regions returns")
    return {"groups": [{"number": number, "label": label, "regions": regions}
                       for number, label, regions in rows.layout.formed_groups]}


def plot_matrix(rows, statistics=None, *, heatmap=False, file=None, file_format=None,
                profile_values=None, plotted_matrix=None, sorted_regions=None,
                group_regions=None,
                regions_label=None, samples_label=None, show_region_counts=False,
                sample_set_labels=None, plot_title=None, x_axis_label=None,
                y_axis_label=None, heatmap_y_axis_label=None, ref_point_label=None,
                start_label=None, end_label=None, nested_headers=False,
                sample_set_group_arrangement="overlay", per_group=False,
                groups_as_sample_sets=False, grid_columns=None, grid_rows=None,
                same_sample_labels="independent", common_legend="auto",
                legend_location="best", cell_width=None, profile_height=None,
                profile_aspect_ratio=None, heatmap_height=None, heatmap_aspect_ratio=None,
                dpi=200,
                y_min=None, y_max=None, y_scale=None, y_pseudolog_sigma=1.0,
                y_axis_limits="per_y_label", lines_as_steps=False, colors=None,
                axis_visibility=None, x_axis_visibility="show_all", y_axis_visibility="outer",
                z_min=None, z_max=None, z_mid=None, z_axis_limits="common", color_map=None,
                color_list=None, color_number=256, missing_data_color="black",
                interpolation_method="auto", alpha=1.0, box_around_heatmaps=True,
                colorbar_labels=None, colorbar_location="best", region_label_location="right",
                sort_indicator="auto", lines_at_tick_marks=False, minor_tick_marks="none",
                label_rotation=0.0, distance_unit="auto", distance_unit_location="ticks",
                text_hinting=None, config=None, threads=1, check=None):
    """Draw the rows as plotMatrixR does and write the files asked for.

    ``statistics`` (from ``profile_statistics``) draws the profile, ``None``
    none; ``heatmap=True`` draws the heatmap. ``file`` is the figure (png,
    pdf, svg, eps or pptx, from its suffix or ``file_format``); the other
    paths are plotMatrixR's "also save" outputs. ``colors``, ``color_map``,
    ``color_list``, ``z_min``, ``z_max``, ``z_mid``, ``y_min`` and ``y_max``
    take one value, a list by slot, or a dict by the label the figure shows,
    e.g. ``colors={"WT": "black", "KO": "red"}``. Returns the drawn record
    (plotMatrixR's ``describe`` record, values read).
    """
    from matplotlib import rc_context

    from deeptoolsr.describe import describe_parsed, warning_collector
    from deeptoolsr.plotMatrix import check_outputs, draw_rows, plot_data
    from deeptoolsr.plotting.fonts import style_rc
    from deeptoolsr.prepare import OptionError, warning_text
    from deeptoolsr.session import StagedNumeric

    arguments = {name: value for name, value in locals().items()
                 if name not in ("rows", "statistics", "config", "threads", "check")}
    if not isinstance(rows, MatrixRows):
        raise TypeError("rows must be the MatrixRows order_regions returns")
    if statistics is not None and (not isinstance(statistics, ProfileStatistics)
                                   or statistics._rows is not rows):
        raise ValueError("statistics must be profile_statistics' result for these rows")
    threads = _threads(threads)
    stage = _stages(check)
    found = []
    collect = warning_collector(found)

    def parse_emit(stream, message):
        collect(stream, message)
        _warn(stream, message)

    def parse(arguments, emit=None):
        tokens = [*_tokens(rows.options),
                  *(["--profile", *_tokens(statistics.options)] if statistics is not None else []),
                  *_tokens(arguments)]
        args = _parse(rows.matrix.source.realpath, tokens, threads, emit=emit)
        args.run_options = _run_options(args, config, plotting=True, emit=_warn if emit else _quiet)
        return args

    arguments, labelled, unknown = _by_label(arguments, parse, rows.matrix.header,
                                             rows.layout, rows._spec)
    try:
        args = parse(arguments, parse_emit)
        for message in unknown:
            parse_emit("stderr", message)
        spec = _drawn_spec(rows, args)
        check_outputs(args)
        numeric = StagedNumeric(_Held(rows, statistics), stage)
        data = plot_data(args, rows.matrix, rows.layout, spec)
        if data.labels.unformed is not None:
            _warn("stderr", warning_text(data.labels.unformed, rows.layout))
        with rc_context(style_rc(args.run_options.style)):
            draw_rows(data, spec, args, numeric, {}, stage, _warn)
        return _plain_record(describe_parsed(
            "plotMatrixR", args, rows.matrix.header, spec, rows.layout, rows._preparation,
            found, matrix=rows.matrix, numeric=numeric))
    except OptionError as error:
        named = _labelled(error, labelled)
        if named is error:
            raise
        raise named from error


def _drawn_spec(rows, args):
    """The rows' DataSpec, refused when this figure needs other rows."""
    from deeptoolsr.prepare import OptionError, _common_spec, rows_shown

    header, shown = rows.matrix.header, rows.options["rows_shown"]
    if not shown and rows_shown(args) and _common_spec(args, header, True) != rows._spec:
        raise OptionError("the regions were ordered for a profile only (rows_shown=False); "
                          "order them with rows_shown=True to draw a heatmap or write the rows")
    if _common_spec(args, header, shown) != rows._spec:
        raise OptionError("the rows were ordered with other settings than this figure's: "
                          "give order_regions the same regions_label, samples_label and config")
    return rows._spec


def describe_plot(file, **options):
    """plotMatrixR's header-only ``describe`` record for these options.

    Takes every option argument of ``order_regions``, ``profile_statistics``
    and ``plot_matrix`` (same names and defaults), ``profile`` and
    ``heatmap`` for the panels, and ``config``; reads only the matrix header.
    A value of the wrong type or not among the choices raises, as a missing
    file does; a broken rule between options is a problem in the record.
    """
    from deeptoolsr.prepare import DataError, OptionError, parse_values

    values = describe_plot.__signature__.bind(file, **options).arguments
    config, path = values.pop("config", None), os.fspath(values.pop("file"))
    # Values by label are type-checked as the plain list of their values.
    parse_values("plotMatrixR", [f"--matrixFile={path}", *_tokens({
        name: list(value.values()) or None if name in _BY_LABEL and isinstance(value, dict)
        else value for name, value in values.items()})], "describe")
    found, labelled = [], {}
    try:
        return _plain_record(_described(path, values, config, found, labelled))
    except (OptionError, DataError) as error:
        record = _described(path, {"profile": True}, config, found, {})
        for name in ("panels", "row_labels", "cells", "series", "color_domains", "colorbars",
                     "sample_sets", "y_limits"):
            record[name] = []
        record["size_defaults"] = None
        record["problems"].insert(0, _rule_problem(error, labelled))
        return _plain_record(record)


def _described(path, values, config, found, labelled):
    """describe_plot's record; ``labelled`` receives the slots set by label."""
    from deeptoolsr.describe import describe_parsed, warning_collector
    from deeptoolsr.matrix import read_header
    from deeptoolsr.plotting.series import UNKNOWN_COUNT
    from deeptoolsr.prepare import _common_spec, predict_layout

    def parse(values, emit=None):
        args = _parse(path, _tokens(values), 1, mode="describe", emit=emit)
        args.run_options = _run_options(args, config, plotting=False, emit=emit or _quiet)
        return args

    args = parse({name: value for name, value in values.items() if name not in _BY_LABEL})
    header = read_header(path, normalize=True)
    spec = _common_spec(args, header)
    layout, prepared = predict_layout(header, spec)
    counts = None if spec.counts_from_header() else len(layout.origins) * (UNKNOWN_COUNT,)
    values, slots, unknown = _by_label(values, parse, header, layout, spec, counts)
    labelled.update(slots)
    args = parse(values, warning_collector(found))
    found += [("warning", message) for message in unknown]
    record = describe_parsed("plotMatrixR", args, header, spec, layout, prepared, list(found))
    for problem in record["problems"]:
        noun, named = labelled.get(problem["option"], (None, {}))
        if problem["slot"] in named:
            problem["message"] += f" ({noun} '{named[problem['slot']]}')"
    return record


def _rule_problem(error, labelled):
    """A broken rule as a record problem; ``option`` is the option it names
    (its own, else the first option its message names)."""
    from deeptoolsr.prepare import OptionError

    problem = (_labelled(error, labelled).problem() if isinstance(error, OptionError) else
               {"code": "option_error", "severity": "error", "option": error.option,
                "target": None, "slot": None, "samples": None, "message": str(error)})
    if problem["option"] is None:
        spellings = {spelling: _spelling(action) for action in _option_actions().values()
                     for spelling in action.option_strings}
        problem["option"] = next((spellings[word] for word in re.findall(r"--\w+", problem["message"])
                                  if word in spellings), None)
    return problem


def _describe_signature():
    """``file`` and every option argument of the plot steps, once, plus the panels."""
    steps = (order_regions, profile_statistics, plot_matrix)
    parameters = {"file": inspect.Parameter("file", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                  "profile": inspect.Parameter("profile", inspect.Parameter.KEYWORD_ONLY,
                                               default=False)}
    for step in steps:
        for parameter in inspect.signature(step).parameters.values():
            if parameter.kind is parameter.KEYWORD_ONLY and parameter.name not in (
                    "rows_shown", "threads", "check", "file", "file_format", "profile_values",
                    "plotted_matrix", "sorted_regions", "group_regions"):
                parameters.setdefault(parameter.name, parameter)
    config = parameters.pop("config")
    return inspect.Signature([*parameters.values(), config])


describe_plot.__signature__ = _describe_signature()
