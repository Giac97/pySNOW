"""Scale bar: a round (or chosen) length and its size in pixels for a camera, its shapes for a given style, and
drawing it on images.

With a perspective camera the scale is exact only in the plane through the focal point (the centre of rotation),
parallel to the screen; with an orthographic camera it holds everywhere.

Styles (`ScaleBarStyle.style`):
* line       a line with end ticks, and shorter ticks at the subdivisions
* rectangle  an outlined bar; with subdivisions the segments are alternately filled (map-like)
* filled     a solid bar; subdivisions are shown as gaps
"""

import math
from dataclasses import dataclass

import numpy as np

STYLES = ["line", "rectangle", "filled"]
UNITS = ["auto", "Å", "nm"]
POSITIONS = ["lower right", "lower left", "upper left", "upper right"]


@dataclass
class ScaleBarStyle:
    length: float = 0.0          # Å; 0 = automatic round length about `fraction` of the width
    divisions: int = 1           # subintervals
    style: str = "line"
    thickness: float = 3.0       # px (line width, or half the height of the bar for rectangle/filled)
    units: str = "auto"
    division_labels: bool = False
    fraction: float = 0.18
    font_size: float = 15.0      # px
    color: str = ""              # '' = automatic (white or black against the background)
    position: str = "lower right"


def nice_length(target: float) -> float:
    """Largest length 1, 2 or 5 × 10^n not longer than `target` (> 0)."""
    if not target > 0 or not math.isfinite(target):
        return 0.0
    exponent = math.floor(math.log10(target))
    for mantissa in (5, 2, 1):
        value = mantissa * 10.0 ** exponent
        if value <= target * (1 + 1e-9):
            return value
    return 10.0 ** exponent


def visible_height(parallel: bool, parallel_scale: float, view_angle: float, position, focal_point) -> float:
    """Height (Å) of the view at the focal plane."""
    if parallel:
        return 2.0 * parallel_scale
    distance = float(np.linalg.norm(np.asarray(position, float) - np.asarray(focal_point, float)))
    return 2.0 * distance * math.tan(math.radians(view_angle) / 2)


def pixels_per_angstrom(height_px: float, parallel, parallel_scale, view_angle, position, focal_point) -> float:
    h = visible_height(parallel, parallel_scale, view_angle, position, focal_point)
    return height_px / h if h > 0 else 0.0


def bar_for(width_px: float, px_per_unit: float, fraction: float = 0.18, length: float = 0.0):
    """(length in Å, length in pixels): `length` if given, else a round length about `fraction` of the width."""
    if px_per_unit <= 0:
        return 0.0, 0.0
    if not length > 0:
        length = nice_length(fraction * width_px / px_per_unit)
    return length, length * px_per_unit


def label(length: float, units: str = "auto") -> str:
    """'5 Å' below 1 nm and '2 nm' above with units='auto' (when the length is a whole number of nm)."""
    whole_nm = abs(length / 10 - round(length / 10)) < 1e-9
    if units == "Å" or (units == "auto" and (length < 10 or not whole_nm)):
        return f"{length:g} Å"
    return f"{length / 10:g} nm"


def shapes(px: float, style: ScaleBarStyle, scale: float = 1.0):
    """Geometry of a bar `px` pixels long starting at x = 0, in pixels with y upwards from the bottom of the bar.

    Returns (lines [(x0, y0, x1, y1)], filled rectangles [(x, y, w, h)], subdivision x positions, line width,
    top y of the drawing)."""
    n = max(1, int(style.divisions))
    t = max(1.0, style.thickness * scale)
    xs = [px * k / n for k in range(n + 1)]
    lines, rects = [], []
    if style.style == "line":
        tick = 2.0 * t + 2 * scale
        lines.append((0.0, tick, px, tick))
        for k, x in enumerate(xs):
            h = tick if k in (0, n) else 0.6 * tick
            lines.append((x, tick - h, x, tick + h))
        return lines, rects, xs, t, 2 * tick
    h = max(3.0, 2.0 * t)
    if style.style == "rectangle":
        for k in range(n):
            if n == 1 or k % 2 == 0:
                rects.append((xs[k], 0.0, xs[k + 1] - xs[k], h))
        lines += [(0.0, 0.0, px, 0.0), (0.0, h, px, h), (0.0, 0.0, 0.0, h), (px, 0.0, px, h)]
        lines += [(x, 0.0, x, h) for x in xs[1:-1]]
        return lines, rects, xs, max(1.0, scale), h
    gap = min(2.0 * scale, 0.2 * px / n) if n > 1 else 0.0       # filled
    for k in range(n):
        left = gap / 2 if k else 0.0
        right = gap / 2 if k < n - 1 else 0.0
        rects.append((xs[k] + left, 0.0, xs[k + 1] - xs[k] - left - right, h))
    return lines, rects, xs, 1.0, h


def label_positions(xs, length, style: ScaleBarStyle, font_px: float = None):
    """[(x, text)]: the total length at the centre, or the values at the subdivisions (0 … total, the unit only on
    the last one), thinned out so that they do not overlap with text of `font_px` pixels."""
    n = len(xs) - 1
    if not (style.division_labels and n > 1):
        return [(0.5 * xs[-1], label(length, style.units))]
    last = label(length, style.units)
    unit = last.split()[-1]
    scale = 0.1 if unit == "nm" else 1.0
    texts = [f"{length * scale * k / n:.3g}" for k in range(n + 1)]
    texts[0], texts[-1] = "0", last
    step = 1
    if font_px:
        widest = max(0.6 * font_px * len(t) for t in texts[:-1]) + 0.6 * font_px
        spacing = xs[1] - xs[0]
        step = max(1, math.ceil(widest / max(spacing, 1e-9)))
    keep = [k for k in range(0, n + 1, step)]
    if keep[-1] != n:
        if keep[-1] != 0 and (n - keep[-1]) < step:
            keep[-1] = n           # too close to the end: move it there
        else:
            keep.append(n)
    return [(xs[k], texts[k]) for k in keep]


def place(w, h, px_per_unit, style: ScaleBarStyle, zoom=1.0, font_px=15.0, text_width=None, text_height=None,
          margin=None):
    """Layout of the bar inside a w x h image, never cropped: (length, px, shapes, labels, x0, y0 (bottom of the bar,
    y upwards from the bottom of the image), fitted) where fitted is False if the length had to be shortened.

    text_width(text) -> pixels (default: an estimate from `font_px`)."""
    text_width = text_width or (lambda t: 0.6 * font_px * len(t))
    text_height = text_height or 1.25 * font_px
    margin = max(4.0, 0.035 * min(w, h)) if margin is None else margin
    length, px = bar_for(w, px_per_unit, style.fraction, style.length)
    fitted = True
    for _ in range(40):
        if px <= 0:
            return None
        geo = shapes(px, style, zoom)
        labels = label_positions(geo[2], length, style, font_px)
        left = min([0.0] + [x - text_width(t) / 2 for x, t in labels])
        right = max([px] + [x + text_width(t) / 2 for x, t in labels])
        if right - left <= w - 2 * margin or px < 4:
            break
        # too long for the image (e.g. a fixed length): the largest round length that fits
        fitted = False
        length = nice_length(0.98 * length * (w - 2 * margin) / (right - left))
        px = length * px_per_unit
    x0 = margin - left if "left" in style.position else w - margin - right
    top = geo[4] + 3 * zoom + text_height
    y0 = margin if "lower" in style.position else max(margin, h - margin - top)
    return length, px, geo, labels, x0, y0, fitted


def _font(size):
    """DejaVu Sans (shipped with matplotlib, has 'Å'), else the default font of Pillow."""
    from PIL import ImageFont
    try:
        import os
        import matplotlib
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), size)
    except Exception:
        try:
            return ImageFont.load_default(size=size)
        except TypeError:          # Pillow < 10.1
            return ImageFont.load_default()


def draw_scale_bar(png_file: str, px_per_unit: float, color: str = "white", position: str = None,
                   fraction: float = None, style: ScaleBarStyle = None):
    """Draw the scale bar on a rendered image (in place), e.g. after a POV-Ray render.

    Sizes of `style` (thickness, font) refer to a 450 px high image and grow with the image height."""
    from PIL import Image, ImageDraw
    style = ScaleBarStyle(**vars(style)) if style is not None else ScaleBarStyle()
    if position is not None:
        style.position = position
    if fraction is not None:
        style.fraction = fraction
    color = style.color or color
    image = Image.open(png_file)
    mode = image.mode
    image = image.convert("RGBA")
    w, h = image.size
    zoom = max(1.0, h / 450)
    draw = ImageDraw.Draw(image)
    font = _font(max(8, round(style.font_size * zoom)))
    font_px = font.size if hasattr(font, "size") else style.font_size * zoom
    text_h = draw.textbbox((0, 0), "0Å", font=font)[3]
    layout = place(w, h, px_per_unit, style, zoom, font_px, lambda t: draw.textlength(t, font=font), text_h)
    if layout is None:
        return
    length, px, (lines, rects, xs, width, top), labels, x0, y0, _ = layout

    def to_img(x, y):                       # y upwards from the bottom of the bar -> image rows
        return x0 + x, h - y0 - y
    for x, y, rw, rh in rects:
        (ax, ay), (bx, by) = to_img(x, y + rh), to_img(x + rw, y)
        draw.rectangle([ax, ay, bx, by], fill=color)
    for xa, ya, xb, yb in lines:
        draw.line([to_img(xa, ya), to_img(xb, yb)], fill=color, width=max(1, round(width)))
    for x, text in labels:
        box = draw.textbbox((0, 0), text, font=font)
        tx, ty = to_img(x, top + 3 * zoom)
        draw.text((tx - (box[2] - box[0]) / 2, ty - box[3]), text, fill=color, font=font)
    image.convert(mode if mode in ("RGB", "RGBA") else "RGBA").save(png_file)
