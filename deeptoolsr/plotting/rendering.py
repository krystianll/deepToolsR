"""Small helpers for renderer-dependent layout and figure output."""

import io
import os
import re

import matplotlib

from deeptoolsr.path_validation import atomic_output_path


def draw_without_rendering(figure):
    """Settle artists with Agg's current renderer, without a canvas draw.

    Matplotlib's Figure.draw_without_rendering fetches a renderer by calling
    FigureCanvasAgg.draw, which allocates a full bitmap even with drawing
    disabled. Our figures already own an Agg canvas and its renderer.
    This relies on private RendererAgg._draw_disabled(), as Figure does;
    rerun tests/test_render_passes.py after a Matplotlib upgrade.
    """
    renderer = figure.canvas.get_renderer()
    with renderer._draw_disabled():
        figure.draw(renderer)


def resolve_figure_format(destination, image_format=None):
    """Return the format to pass to ``Figure.savefig``.

    Plot files are written through a temporary path whose ``.tmp`` suffix
    must not be used by Matplotlib for format inference.  Resolve the format
    from the final destination instead, while retaining the documented
    precedence of an explicit ``--plotFileFormat`` value.
    """
    if image_format:
        return image_format
    extension = os.path.splitext(os.fspath(destination))[1].lstrip('.')
    if extension:
        return extension.lower()
    return 'png'


def save_figure_atomic(figure, destination, *, dpi=None, image_format=None,
                       pptx=None):
    """Save *figure* atomically without losing final-path format inference.

    ``pptx`` (a ``PptxOptions``; None: svgslide's defaults) sets the merge
    and precision of a ``.pptx`` output and is ignored by every other format.
    """
    resolved_format = resolve_figure_format(destination, image_format)
    metadata = {'pdf': {'CreationDate': None},
                'svg': {'Date': None}}.get(resolved_format)
    with atomic_output_path(destination, suffix='.plot.tmp') as temporary:
        with matplotlib.rc_context({'svg.hashsalt': 'deeptoolsr'}):
            if resolved_format == 'pptx':
                _save_pptx(figure, temporary, dpi, pptx)
            else:
                figure.savefig(temporary, dpi=dpi, format=resolved_format,
                               metadata=metadata)


def require_svgslide():
    """Return the svgslide module, or fail naming the package to install."""
    try:
        import svgslide
    except ImportError:
        raise ImportError('PowerPoint (.pptx) output needs the svgslide '
                          'package: pip install svgslide') from None
    return svgslide


def _save_pptx(figure, path, dpi, options):
    """Convert the figure's SVG (text kept as text) into an editable .pptx.

    Matplotlib's default sans-serif resolves to DejaVu Sans, which PowerPoint
    lacks: it becomes Arial unless the configured family names it.
    """
    svgslide = require_svgslide()
    buffer = io.BytesIO()
    with _exact_images(figure) as boxes:
        figure.savefig(buffer, dpi=dpi, format='svg',
                       metadata={'Date': None})
    fonts = ({} if 'DejaVu Sans' in matplotlib.rcParams['font.family']
             else {'DejaVu Sans': 'Arial'})
    settings = {} if options is None else {
        'merge': options.merge, 'merge_scope': options.merge_scope,
        'precision': options.precision}
    svgslide.convert(_place_images(buffer.getvalue().decode('utf-8'), boxes),
                     path, fonts=fonts, **settings)


class _exact_images:
    """Draw each visible ``AxesImage`` unrasterised under a unique SVG id.

    A rasterised image is snapped to the save-dpi pixel grid (and its size
    rounded up to whole pixels), so it misses its axes frame by up to a pixel.
    Unrasterised, Matplotlib writes the image under its gid; ``__enter__``
    returns ``{gid: (x, y, width, height)}``, the exact box of each image in
    points from the figure's top left, for :func:`_place_images`.
    """

    def __init__(self, figure):
        self.figure = figure
        self.states = []

    def __enter__(self):
        figure = self.figure
        height = figure.bbox.height
        to_points = 72 / figure.dpi
        boxes = {}
        for axis in figure.axes:
            for image in axis.images:
                if not image.get_visible():
                    continue
                gid = 'deeptoolsr-image-{}'.format(len(boxes))
                self.states.append(
                    (image, image.get_rasterized(), image.get_gid()))
                box = image.get_window_extent()
                boxes[gid] = tuple(float(value) * to_points for value in (
                    box.x0, height - box.y1, box.width, box.height))
                image.set_rasterized(False)
                image.set_gid(gid)
        return boxes

    def __exit__(self, *_exc):
        for image, rasterized, gid in self.states:
            image.set_rasterized(rasterized)
            image.set_gid(gid)


_IMAGE = re.compile(r'<image\b[^>]*\bid="(deeptoolsr-image-\d+)"[^>]*>')
_BOX_ATTRIBUTES = re.compile(
    r'\s(?:transform|x|y|width|height|preserveAspectRatio)="[^"]*"')


def _place_images(svg, boxes):
    """Stretch each tagged ``<image>`` over its exact box, keeping
    Matplotlib's vertical flip of the stored pixels (SVG would otherwise
    keep the pixels' aspect ratio inside the box)."""
    def place(match):
        x, y, width, height = boxes[match.group(1)]
        element = _BOX_ATTRIBUTES.sub('', match.group(0))
        return element.replace('<image', (
            '<image transform="scale(1 -1) translate(0 -{h!r})" x="{x!r}" '
            'y="{y!r}" width="{w!r}" height="{h!r}" '
            'preserveAspectRatio="none"').format(
                x=x, y=-y, w=width, h=height), 1)
    return _IMAGE.sub(place, svg)


def suspend_axes_images(figure):
    """Hide visible ``AxesImage`` artists and return restorable state.

    Layout measurements depend on axes decorations, not on heatmap pixels.
    Temporarily hiding images prevents every provisional layout pass from
    resampling the matrix while preserving axes limits and geometry.
    """
    states = []
    for axis in figure.axes:
        for image in axis.images:
            visible = image.get_visible()
            states.append((image, visible))
            if visible:
                image.set_visible(False)
    return states


def restore_axes_images(states):
    """Restore image visibility captured by :func:`suspend_axes_images`."""
    for image, visible in states:
        image.set_visible(visible)
