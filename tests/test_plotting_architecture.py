import importlib.util
import re
import sys
import xml.etree.ElementTree as ElementTree
import zipfile
from pathlib import Path

import pytest

from deeptoolsr import plotHeatmap, plotMatrix, plotProfile
from deeptoolsr.plotHeatmap import process_args as heatmap_args
from deeptoolsr.plotProfile import process_args as profile_args


@pytest.mark.parametrize('processor', [profile_args, heatmap_args])
def test_profile_and_heatmap_no_longer_accept_plotly(processor, tmp_path):
    matrix = tmp_path / 'matrix.gz'
    matrix.touch()
    with pytest.raises(SystemExit):
        processor(['-m', str(matrix), '-o', str(tmp_path / 'plot.html'),
                   '--plotFileFormat', 'plotly'])


@pytest.mark.parametrize('name,flags,signature', [
    ('plot.pdf', [], b'%PDF-'),
    ('plot.png', [], b'\x89PNG\r\n\x1a\n'),
    ('plot.png', ['--plotFileFormat', 'pdf'], b'%PDF-'),
    ('plot', [], b'\x89PNG\r\n\x1a\n'),
])
def test_figure_format_follows_the_option_or_the_extension(tmp_path, name, flags, signature):
    destination = tmp_path / name
    plotProfile.main(['-m', str(PPTX_MATRIX), '-o', str(destination), *flags])
    assert destination.read_bytes().startswith(signature)


PPTX_MATRIX = (Path(__file__).parent / 'test_data'
               / 'computeMatrixOperations.mat.gz')
needs_svgslide = pytest.mark.skipif(
    importlib.util.find_spec('svgslide') is None,
    reason='svgslide (the deepToolsR[pptx] extra) is not installed')
EMU_PER_POINT = 12700


def pptx_slide(path):
    """The slide XML of a one-slide .pptx written by a plot command."""
    with zipfile.ZipFile(path) as package:
        return package.read('ppt/slides/slide1.xml').decode('utf-8')


def pptx_pictures(slide):
    """Each picture's (x, y, width, height) in EMU."""
    return [tuple(map(int, box)) for box in re.findall(
        r'<p:pic>.*?<a:off x="(\d+)" y="(\d+)"/>'
        r'<a:ext cx="(\d+)" cy="(\d+)"/>', slide, re.S)]


def svg_heatmap_frames(path):
    """The frame (x, y, width, height, in points) of each heatmap block of a
    plot's SVG output: the box of the block axes' background rectangle."""
    svg = '{http://www.w3.org/2000/svg}'
    frames = []
    for block in ElementTree.parse(path).getroot().iter(svg + 'g'):
        if '/block/' in (block.get('id') or ''):
            corners = [float(value) for value in re.findall(
                r'[-\d.]+', block.find(svg + 'g').find(svg + 'path').get('d'))]
            xs, ys = corners[0::2], corners[1::2]
            frames.append((min(xs), min(ys), max(xs) - min(xs),
                           max(ys) - min(ys)))
    return frames


@needs_svgslide
@pytest.mark.parametrize('tool,options,name,image_format', [
    ('plotHeatmapR', (), 'plot.pptx', None),
    ('plotProfileR', (), 'plot.pptx', None),
    ('plotMatrixR', ('--heatmap', '--profile'), 'plot.pptx', None),
    ('plotHeatmapR', (), 'plot.png', 'pptx'),
], ids=['heatmap', 'profile', 'matrix', 'plotFileFormat_beats_suffix'])
def test_pptx_output_is_editable_with_heatmaps_on_their_frames(
        tmp_path, tool, options, name, image_format):
    main = {'plotHeatmapR': plotHeatmap.main, 'plotProfileR': plotProfile.main,
            'plotMatrixR': plotMatrix.main}[tool]
    command = ['-m', str(PPTX_MATRIX), *options]
    output = tmp_path / name
    main([*command, '-o', str(output)]
         + (['--plotFileFormat', image_format] if image_format else []))
    main([*command, '-o', str(tmp_path / 'plot.svg')])
    slide = pptx_slide(output)
    # Real text boxes carry the plot's labels, with DejaVu Sans as Arial.
    texts = re.findall(r'<a:t>([^<]*)</a:t>', slide)
    assert 'SRR648667.forward' in texts
    assert set(re.findall(r'<a:latin typeface="([^"]+)"', slide)) == {'Arial'}
    # Every heatmap block is one picture exactly on its axes frame: svgslide
    # rounds each offset and extent to a whole EMU, the SVG frame is written
    # to 1e-6 pt (0.013 EMU), so 1 EMU bounds both (unfixed: ~4000 EMU).
    frames = svg_heatmap_frames(tmp_path / 'plot.svg')
    assert len(frames) == (0 if tool == 'plotProfileR' else 8)
    pictures = pptx_pictures(slide)
    for frame in frames:
        expected = [value * EMU_PER_POINT for value in frame]
        assert any(all(abs(got - want) <= 1 for got, want in
                       zip(picture, expected)) for picture in pictures), frame


def test_pptx_output_without_svgslide_fails_before_drawing(
        tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, 'svgslide', None)
    output = tmp_path / 'plot.pptx'
    with pytest.raises(SystemExit) as raised:
        plotHeatmap.main(['-m', str(PPTX_MATRIX), '-o', str(output)])
    assert 'pip install svgslide' in str(raised.value)
    assert list(tmp_path.iterdir()) == []


def test_profile_line_width_flows_to_line_and_legend_handle(tmp_path):
    def strokes(name, *flags):
        output = tmp_path / name
        plotProfile.main(['-m', str(PPTX_MATRIX), '-o', str(output), *flags])
        return re.findall(r'stroke-width: ([0-9.]+)', output.read_text())

    config = tmp_path / 'options.json'
    config.write_text('{"drawing": {"profile_line_width": 3.25}}')
    default = strokes('default.svg')
    wide = strokes('wide.svg', '--config', str(config))
    # Each profile line and its legend handle: 1.5 pt by default, the
    # configured width otherwise; every other stroke is unchanged.
    assert default.count('1.5') == wide.count('3.25') >= 2
    assert '1.5' not in wide
    assert [w for w in wide if w != '3.25'] == [d for d in default if d != '1.5']
