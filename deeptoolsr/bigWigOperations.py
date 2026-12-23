#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""bigWigOperationsR -- fast operations on bigWig files.

Subcommands:
  info       print header info (like Kent bigWigInfo); optionally dump chrom.sizes.
  transform  ordered steps over one or more tracks, bin by bin (the steps and
             settings of computeMatrixOperationsR transform, plus --smooth).
  scale, merge, compare  shortcuts for common transform chains.
"""

import argparse
import sys

from deeptoolsr.cli_errors import concise_cli_errors
from deeptoolsr.path_validation import atomic_output_path, validate_input_output_paths
from deeptoolsr.numeric_validation import (
    CompatibilityRule,
    compression_level,
    finite_float,
    float32_finite,
    nonnegative_int,
    positive_uint32,
    validate_compatibility_rules,
)

from deeptoolsr import _bigwig, parserCommon, options as run_options
from deeptoolsr.native_path import native_path
from deeptoolsr.regions import load_blacklist
from deeptoolsr.stats import STATISTIC_CHOICES
from deeptoolsr.transform_common import PSEUDOCOUNT_TERMS, Pseudocount, TransformAction

_OPTION = {'add': '--add', 'subtract_value': '--subtract', 'scale': '--scale',
           'log2': '--log2', 'smooth': '--smooth', 'sum': '--sum', 'mean': '--mean',
           'difference': '--difference', 'ratio': '--ratio', 'log2fc': '--log2FC',
           'reciprocal_ratio': '--reciprocalRatio'}
_BINARY = ('difference', 'ratio', 'log2fc', 'reciprocal_ratio')


def _cmd_info(args):
    for path in args.bigwig:
        hdr = _bigwig.bigwig_info(native_path(path), not bool(args.chromSizes))
        chroms = hdr['chroms']
        if not args.chromSizes:
            print("file:          %s" % path)
            print("  version:       %d" % hdr["version"])
            print("  zoomLevels:    %d" % hdr["nLevels"])
            print("  chromCount:    %d" % len(chroms))
            print("  basesCovered:  %d" % hdr["nBasesCovered"])
            print("  mean:          %g" % hdr["mean"])
            print("  min:           %g" % hdr["minVal"])
            print("  max:           %g" % hdr["maxVal"])
            print("  std:           %g" % hdr["std"])
    if args.chromSizes:
        # Use the first bigWig's chrom list.
        chroms = _bigwig.bigwig_info(native_path(args.bigwig[0]), False)['chroms']
        lines = ["%s\t%d" % (c, length) for c, length in chroms.items()]
        if args.chromSizes == "-":
            sys.stdout.write("\n".join(lines) + "\n")
        else:
            with atomic_output_path(args.chromSizes, suffix='.chromsizes.tmp') as temporary:
                with open(temporary, "w", newline="", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
            sys.stderr.write("Wrote %s\n" % args.chromSizes)


def transform_chain(pipeline, tracks, bin_size):
    """Check a transform pipeline before any file is opened and return the
    native chain [(step, [numbers])]; errors name the offending option."""
    chain = []
    for name, values in pipeline:
        option = _OPTION[name]
        if name in ('add', 'subtract_value', 'scale'):
            if len(values) not in (1, tracks):
                raise ValueError('{} takes one value or one per current track ({}), got {}'
                                 .format(option, tracks, len(values)))
            try:
                numbers = [float32_finite(value) for value in values]
            except argparse.ArgumentTypeError as error:
                raise ValueError('{} takes finite numbers: {}'.format(option, error))
        elif name == 'smooth':
            try:
                numbers = [positive_uint32(values[0]) // bin_size]
            except argparse.ArgumentTypeError as error:
                raise ValueError('--smooth: {}'.format(error))
            if numbers[0] < 2:
                raise ValueError('--smooth {} spans fewer than two bins of --binSize {}'
                                 .format(values[0], bin_size))
        elif name == 'log2':
            numbers = []
        else:
            if name in _BINARY and tracks != 2:
                raise ValueError('{} needs exactly two current tracks; {} remain'
                                 .format(option, tracks))
            numbers, tracks = [], 1
        chain.append((name, numbers))
    if tracks != 1:
        raise ValueError('the steps leave {} tracks; end with --sum, --mean or a two-track '
                         'step such as --log2FC to get one'.format(tracks))
    return chain


def _out_format(args):
    if args.outFileFormat == "bedgraph" and args.outFileName.endswith(".gz"):
        return "bedgraph.gz"
    return args.outFileFormat


def _masks(path, inputs):
    """{chrom: [(start, end)]} of a BED/GTF for the inputs' chromosomes."""
    if path is None:
        return None
    regions = load_blacklist(path)
    chroms = {name for bigwig in inputs
              for name in _bigwig.bigwig_info(native_path(bigwig), False)['chroms']}
    return {name: regions.intervals(name) for name in chroms}


def run_transform(args, inputs, chain, *, missing_as_zero, zero_as_missing=False,
                  zero_mode='keep', zero_every_pair=False, pseudocount=(0.0, 0.0),
                  average='mean', blacklist=None, whitelist=None):
    """Run the transform engine; `pseudocount` is an expression or a
    (numerator, denominator) pair. `zero_mode` applies at the two-track
    difference and ratio steps, or with `zero_every_pair` (compare) at every
    step that combines two tracks."""
    masks = _masks(blacklist, inputs) or {}, _masks(whitelist, inputs)
    if whitelist and not any(masks[1].values()):
        raise ValueError('whitelist {} has no intervals on the inputs\' chromosomes'.format(whitelist))
    settings = dict(bin_size=args.binSize, average=average, missing_as_zero=missing_as_zero,
                    zero_as_missing=zero_as_missing,
                    zero_mode={'keep': 0, 'any': 1, 'both': 2}[zero_mode],
                    zero_every_pair=zero_every_pair)
    if isinstance(pseudocount, Pseudocount):
        terms = {}
        ratio = any(name in _BINARY[1:] for name, _ in chain)
        if pseudocount.terms and ratio:
            found = _bigwig.bigwig_transform_extremes(
                [native_path(path) for path in inputs], chain, _bigwig.TransformSettings(pseudocount1=0, pseudocount2=0, **settings),
                *masks, args.run_options.threads)
            terms = dict(zip(PSEUDOCOUNT_TERMS, found))
            for term in pseudocount.terms:
                if terms[term] != terms[term]:
                    raise ValueError('--pseudocount {}: the {} track has no non-zero values'
                                     .format(term, term.split('-')[1]))
        pseudocount = (pseudocount.value(terms) if ratio else 0.0,) * 2
    with atomic_output_path(args.outFileName, suffix='.bigwig.tmp') as temporary:
        _bigwig.bigwig_transform(
            [native_path(path) for path in inputs], native_path(temporary), _out_format(args), chain,
            _bigwig.TransformSettings(pseudocount1=pseudocount[0], pseudocount2=pseudocount[1],
                                      **settings),
            *masks, args.run_options.threads, args.zoomLevels, args.compressionLevel)
    sys.stderr.write("Wrote %s\n" % args.outFileName)


def _cmd_transform(args):
    run_transform(args, args.bigwig, args.chain, missing_as_zero=args.missingDataAsZero,
                  zero_as_missing=args.zeroAsMissingData,
                  zero_mode=args.zeroHandling or 'keep', pseudocount=args.pseudocount,
                  average=args.averageTypeBins, blacklist=args.blackListFileName,
                  whitelist=args.whiteListFileName)


def _cmd_scale(args):
    args.binSize, args.outFileFormat = 1, 'bigwig'
    run_transform(args, [args.bigwig], [('scale', [args.scaleFactor])], missing_as_zero=False)


def _cmd_merge(args):
    run_transform(args, args.bigwig, [(args.operation, []), ('scale', [args.scale])],
                  missing_as_zero=True)


_COMPARE_STEP = {'log2': 'log2fc', 'ratio': 'ratio', 'reciprocal_ratio': 'reciprocal_ratio',
                 'subtract': 'difference', 'add': 'sum', 'mean': 'mean',
                 'first': 'first', 'second': 'second'}


def _cmd_compare(args):
    pseudocounts = args.pseudocount * 2 if len(args.pseudocount) == 1 else args.pseudocount
    run_transform(args, [args.bigwig1, args.bigwig2],
                  [('scale', args.scaleFactors), (_COMPARE_STEP[args.operation], [])],
                  missing_as_zero=True, pseudocount=pseudocounts,
                  zero_mode='both' if args.skipZeroOverZero else 'keep', zero_every_pair=True)


def _add_binned_output_options(parser, merge_scale=False):
    """Bin size, threads and output options shared by transform, merge and compare."""
    parser.add_argument("--binSize", "-bs", type=positive_uint32, default=1,
                        help="Output bin size (default 1 = per-base, exact).")
    if merge_scale:
        parser.add_argument("--scale", type=float32_finite, default=1.0,
                            help="Scale the merged output.")
    run_options.add_processor_option(parser)
    parser.add_argument("--outFileFormat", "-of", choices=["bigwig", "bedgraph"],
                        default="bigwig",
                        help="bigwig (default); bedgraph, with .gz name = gzipped.")
    parser.add_argument("--zoomLevels", type=nonnegative_int, default=10)
    parser.add_argument("--compressionLevel", type=compression_level, default=-1)


def parse_arguments():
    p = argparse.ArgumentParser(prog="bigWigOperationsR",
                                description="Operations on bigWig files.")
    parserCommon.add_version(p, 'bigWigOperationsR')
    run_options.add_config_option(p)
    sub = p.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="Print bigWig header info / chrom.sizes.")
    run_options.add_config_option(info, default=argparse.SUPPRESS)
    info.add_argument("bigwig", nargs="+", help="Input bigWig file(s).")
    info.add_argument("--chromSizes", "-c", default=None, metavar="FILE",
                      help="Write chrom.sizes (name<TAB>length) to FILE ('-' = stdout) "
                           "instead of printing header info.")
    info.set_defaults(func=_cmd_info)

    scale = sub.add_parser("scale", help="Scale every value in a bigWig by a factor.")
    run_options.add_config_option(scale, default=argparse.SUPPRESS)
    scale.add_argument("--bigwig", "-b", required=True, help="Input bigWig.")
    scale.add_argument("--outFileName", "-o", required=True, help="Output bigWig.")
    scale.add_argument("--scaleFactor", "-s", type=float32_finite, required=True,
                       help="Multiply every value by this (e.g. -1 to flip).")
    scale.add_argument("--zoomLevels", type=nonnegative_int, default=10)
    scale.add_argument("--compressionLevel", type=compression_level, default=-1)
    scale.set_defaults(func=_cmd_scale)

    merge = sub.add_parser("merge", help="Merge multiple bigWigs (sum/mean).")
    run_options.add_config_option(merge, default=argparse.SUPPRESS)
    merge.add_argument("--bigwig", "-b", nargs="+", required=True,
                       help="Input bigWigs. Chroms are the union of inputs (a chrom "
                            "missing from a sample contributes 0); shared chroms must "
                            "agree on length.")
    merge.add_argument("--outFileName", "-o", required=True, help="Output.")
    merge.add_argument("--operation", choices=["sum", "mean"], default="sum",
                       help="Combine inputs by sum (default) or mean.")
    _add_binned_output_options(merge, merge_scale=True)
    merge.set_defaults(func=_cmd_merge)

    compare = sub.add_parser("compare", help="Compare two bigWigs bin by bin.")
    run_options.add_config_option(compare, default=argparse.SUPPRESS)
    compare.add_argument("--bigwig1", "-b1", required=True, help="First bigWig.")
    compare.add_argument("--bigwig2", "-b2", required=True, help="Second bigWig.")
    compare.add_argument("--outFileName", "-o", required=True, help="Output.")
    compare.add_argument("--operation", default="log2",
                         choices=["log2", "ratio", "reciprocal_ratio", "subtract",
                                  "add", "mean", "first", "second"],
                         help="Per bin, with a and b the scaled values: log2 (default) "
                              "or ratio of (a + pseudocount) / (b + pseudocount); "
                              "reciprocal_ratio = ratio if >= 1 else -1/ratio; "
                              "a - b, a + b, (a + b) / 2, a or b. Bins whose result "
                              "is not finite are left out.")
    compare.add_argument("--pseudocount", type=finite_float, nargs="+", default=[1.0],
                         metavar="PC",
                         help="Added to bin values for log2, ratio and reciprocal_ratio: "
                              "one value for both files or two (file 1, file 2).")
    compare.add_argument("--scaleFactors", nargs="+", default=["1", "1"], metavar="S",
                         help="Multiply each file's bin values first: S1 S2 or S1:S2 "
                              "(default 1 1).")
    compare.add_argument("--skipZeroOverZero", action="store_true",
                         help="Leave out bins where both scaled values are 0.")
    _add_binned_output_options(compare)
    compare.set_defaults(func=_cmd_compare)

    transform = sub.add_parser(
        "transform", help="Ordered steps over one or more bigWigs, bin by bin.",
        description="Reads every input at --binSize, applies the steps from left to "
                    "right and writes the one track they leave. Steps and settings mean "
                    "what they mean in computeMatrixOperationsR transform. Bins without "
                    "a value are not written.")
    run_options.add_config_option(transform, default=argparse.SUPPRESS)
    transform.add_argument("--bigwig", "-b", nargs="+", required=True,
                           help="Input bigWigs. Chroms are the union of inputs (a chrom "
                                "missing from an input is missing data there); shared "
                                "chroms must agree on length.")
    transform.add_argument("--outFileName", "-o", required=True, help="Output.")
    steps = transform.add_argument_group("Ordered steps (executed from left to right)")
    for option, name, help_text in (
            ("--add", "add", "Add value(s): one, or one per current track."),
            ("--subtract", "subtract_value", "Subtract value(s): one, or one per current track."),
            ("--scale", "scale", "Multiply by factor(s): one, or one per current track."),
    ):
        steps.add_argument(option, dest="chain", action=TransformAction, const=name,
                           nargs="+", metavar="VALUE", help=help_text)
    steps.add_argument("--smooth", dest="chain", action=TransformAction, const="smooth",
                       nargs=1, metavar="BP",
                       help="Sliding mean of each track over BP // binSize bins (at least "
                            "2), centred, with an even count one more bin on the left, "
                            "clipped at chromosome ends; of the bins that have a value.")
    for option, name, help_text in (
            ("--log2", "log2", "log2 of every track; values <= 0 become missing."),
            ("--sum", "sum", "Sum the tracks that have a value (one or more tracks -> one)."),
            ("--mean", "mean", "Average the tracks that have a value (one or more -> one)."),
            ("--difference", "difference", "First minus second track (two -> one)."),
            ("--ratio", "ratio", "(first + pseudocount) / (second + pseudocount)."),
            ("--log2FC", "log2fc", "log2 of the --ratio."),
            ("--reciprocalRatio", "reciprocal_ratio",
             "The --ratio r if r >= 1, else -1/r."),
    ):
        steps.add_argument(option, dest="chain", action=TransformAction, const=name,
                           nargs=0, help=help_text)
    settings = transform.add_argument_group("Transform settings")
    settings.add_argument("--pseudocount", default=None, metavar="EXPR",
                          help="Pseudocount for --ratio, --log2FC and --reciprocalRatio "
                               "(default 0): an expression of numbers and min-numerator, "
                               "max-numerator, min-denominator, max-denominator (the "
                               "smallest or largest non-zero value of that track at that "
                               "step, genome-wide) with + - * / and parentheses, for "
                               "example min-denominator/2.")
    settings.add_argument("--zeroHandling", choices=["keep", "any", "both"], default=None,
                          help="At the two-track step: keep (default), or leave out a bin "
                               "when either or both inputs are 0 (before the pseudocount).")
    settings.add_argument("--missingDataAsZero", action="store_true",
                          help="Bins without data are 0 before the first step.")
    settings.add_argument("--zeroAsMissingData", action="store_true",
                          help="Results of exactly 0 are not written.")
    settings.add_argument("--blackListFileName", "-bl", metavar="BED",
                          help="BED or GTF (plain, gzip or bzip2): its bases are missing "
                               "data (strand ignored); a bin without other bases is left "
                               "out, also with --missingDataAsZero and --smooth.")
    settings.add_argument("--whiteListFileName", "-wl", metavar="BED",
                          help="BED or GTF: bases outside it are treated as blacklisted.")
    settings.add_argument("--averageTypeBins", default="mean", choices=STATISTIC_CHOICES["bin"],
                          help="Statistic over a bin's bases that have data (with "
                               "--missingDataAsZero, other unmasked bases count as 0); sum "
                               "is base-weighted. (Default: mean)")
    _add_binned_output_options(transform)
    transform.set_defaults(func=_cmd_transform, chain=[])
    return p


@concise_cli_errors("bigWigOperationsR")
def main(args=None):
    parser = parse_arguments()
    parsed = parser.parse_args(args)
    if parsed.command == "compare" and len(parsed.pseudocount) > 2:
        parser.error("--pseudocount takes one or two values, got %d"
                     % len(parsed.pseudocount))
    if parsed.command == "compare":
        given = " ".join(parsed.scaleFactors)
        try:
            first, second = ":".join(parsed.scaleFactors).split(":")
            parsed.scaleFactors = [finite_float(first), finite_float(second)]
        except (argparse.ArgumentTypeError, ValueError):
            parser.error("--scaleFactors takes two finite numbers, S1 S2 or S1:S2, got '%s'" % given)
    if parsed.command == "transform":
        steps = {name for name, _ in parsed.chain}
        has_binary = bool(steps & set(_BINARY))
        has_ratio = bool(steps & set(_BINARY) - {"difference"})
        validate_compatibility_rules(parser, parsed, (), [
            CompatibilityRule(
                lambda ns, _opts: not has_ratio and ns.pseudocount is not None,
                "--pseudocount is unused without --ratio, --log2FC or --reciprocalRatio",
                "warning"),
            CompatibilityRule(
                lambda ns, _opts: not has_binary and ns.zeroHandling is not None,
                "--zeroHandling is unused without --difference, --ratio, --log2FC or "
                "--reciprocalRatio", "warning")])
        try:
            parsed.pseudocount = Pseudocount(parsed.pseudocount or "0")
            parsed.chain = transform_chain(parsed.chain, len(parsed.bigwig), parsed.binSize)
        except (argparse.ArgumentTypeError, ValueError) as error:
            parser.error(str(error))
    parsed.run_options = run_options.resolve_run_options(parsed)
    outputs = []
    if parsed.command == "info":
        # "--chromSizes -" writes to stdout, the one real stream output.
        outputs = [parsed.chromSizes] if parsed.chromSizes != "-" else []
    else:
        outputs = [parsed.outFileName]
    if parsed.command == "compare":
        inputs = [parsed.bigwig1, parsed.bigwig2]
    else:
        inputs = parsed.bigwig if isinstance(parsed.bigwig, list) else [parsed.bigwig]
    inputs = inputs + [path for path in (getattr(parsed, "blackListFileName", None),
                                         getattr(parsed, "whiteListFileName", None)) if path]
    try:
        validate_input_output_paths(inputs, outputs)
    except ValueError as error:
        parser.error(str(error))
    parsed.func(parsed)


if __name__ == "__main__":
    main()
