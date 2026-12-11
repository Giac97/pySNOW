"""Movie building blocks independent of the GUI (used by snow.gui.app.movie_dialog):

* playback: which trajectory frames (fractional, for interpolated sub-frames) every image shows, with time
  remapping (ease in/out, slow start/end), loops and ping-pong, holds at the start and the end;
* interpolation of two pipeline outputs (positions with the minimum image convention, float properties);
* parameter tracks: modifier parameters animated over the movie (slice sweeps, fading transparency, color ranges,
  modifiers switched on and off);
* stereoscopic 3D: eye cameras (toe-in around a convergence point) and the composition of the two eyes (anaglyphs,
  side by side, top-bottom, row interleaved, wiggle);
* image effects: motion blur (average of sub-frames), atom trails, plot inset with a moving cursor, progress bar,
  title card, fades;
* manifests of rendered frames, to resume an interrupted export and to re-encode frames without rendering them.

Images are float RGBA arrays (height, width, 4) in [0, 1].
"""

import hashlib
import json
import os
from dataclasses import asdict, dataclass

import numpy as np

# ============================================================================================
# Playback: trajectory position of every image
# ============================================================================================

REMAPS = {
    "linear": lambda u: u,
    "ease in-out": lambda u: u * u * (3 - 2 * u),
    "slow start": lambda u: u * u,
    "slow end": lambda u: 1 - (1 - u) ** 2,
}
LOOPS = ["once", "loop", "ping-pong"]


def _cycle(u, loop, repeats):
    """Position 0-1 in the trajectory at movie time u (0-1) for the loop mode."""
    repeats = max(1, int(repeats))
    if loop == "once":
        return u
    x = u * repeats
    k = min(int(np.floor(x)), repeats - 1)
    local = x - k
    if loop == "loop":
        return local
    return local * 2 if local <= 0.5 else 2 - local * 2           # ping-pong: there and back each repeat


def playback(frames, n_images=None, subframes=1, remap="linear", loop="once", repeats=1, interpolate=True,
             hold_start=0, hold_end=0):
    """Trajectory position of every image as (frame a, frame b, fraction from a to b).

    frames: the trajectory frames used (in order); n_images: images of the movie (default: every frame, with
    `subframes` images per frame interval, times the loop repeats); interpolate: fractional positions between
    frames (else the nearest frame); hold_start/hold_end: images repeating the first/last position.
    """
    frames = list(frames)
    if not frames:
        return []
    m = len(frames)
    repeats = max(1, int(repeats)) if loop != "once" else 1
    if n_images is None:
        per = (m - 1) * max(1, int(subframes))
        n_images = per * (2 if loop == "ping-pong" else 1) * repeats + 1 if m > 1 else 1
    n_images = max(1, int(n_images))
    curve = REMAPS.get(remap, REMAPS["linear"])
    out = []
    for k in range(n_images):
        u = k / (n_images - 1) if n_images > 1 else 0.0
        p = curve(float(np.clip(_cycle(u, loop, repeats), 0, 1))) * (m - 1)
        if not interpolate:
            p = float(round(p))
        i = min(int(np.floor(p)), m - 1)
        j = min(i + 1, m - 1)
        f = p - i if j > i else 0.0
        out.append((frames[i], frames[j], f))
    if out:
        out = [out[0]] * max(0, int(hold_start)) + out + [out[-1]] * max(0, int(hold_end))
    return out


def interpolate_frames(a, b, f):
    """Frame between two pipeline outputs: positions (minimum image across periodic boundaries) and float per-atom
    properties interpolated, the rest from the nearest one. Falls back to the nearest frame if the atoms differ."""
    if b is None or f <= 1e-9:
        return a
    if f >= 1 - 1e-9:
        return b
    near = a if f < 0.5 else b
    if a.n_atoms != b.n_atoms or not np.array_equal(a.elements, b.elements):
        return near
    d = b.positions - a.positions
    if a.box is not None and any(a.pbc):
        try:
            inv = np.linalg.inv(a.box)
            frac = d @ inv
            for axis, periodic in enumerate(a.pbc):
                if periodic:
                    frac[:, axis] -= np.round(frac[:, axis])
            d = frac @ a.box
        except np.linalg.LinAlgError:
            pass
    out = near.copy()
    out.positions = a.positions + f * d
    for name, va in a.properties.items():
        vb = b.properties.get(name)
        va = np.asarray(va)
        if vb is None or name == "Selection" or va.dtype.kind != "f" or np.shape(vb) != va.shape:
            continue
        out.properties[name] = va + f * (np.asarray(vb, float) - va)
    return out


# ============================================================================================
# Parameter tracks (keyframed styles)
# ============================================================================================

EASINGS = {"linear": lambda u: u, "smooth": lambda u: u * u * (3 - 2 * u), "ease in": lambda u: u * u,
           "ease out": lambda u: 1 - (1 - u) ** 2, "step": lambda u: 1.0 if u >= 0.5 else 0.0}


@dataclass
class Track:
    """A modifier parameter going from `start_value` to `end_value` between the movie fractions start and end
    (before: start_value, after: end_value). param 'enabled' switches the modifier (value >= 0.5: on)."""
    modifier: int                  # index of the modifier in the pipeline
    param: str
    start_value: float = 0.0
    end_value: float = 1.0
    start: float = 0.0             # 0-1 fraction of the movie
    end: float = 1.0
    easing: str = "smooth"

    def value(self, u):
        span = self.end - self.start
        x = 1.0 if span <= 0 and u >= self.end else (0.0 if span <= 0 else (u - self.start) / span)
        x = EASINGS.get(self.easing, EASINGS["linear"])(float(np.clip(x, 0, 1)))
        return self.start_value + x * (self.end_value - self.start_value)


def track_overrides(tracks, u):
    """{modifier index: {param: value}} of the tracks at movie fraction u (later tracks win)."""
    out = {}
    for t in tracks:
        out.setdefault(int(t.modifier), {})[t.param] = t.value(u)
    return out


def apply_overrides(modifiers, overrides):
    """Clones of the modifiers with the animated values (ints rounded, bools from >= 0.5)."""
    if not overrides:
        return modifiers
    out = []
    for i, mod in enumerate(modifiers):
        values = overrides.get(i)
        if not values:
            out.append(mod)
            continue
        mod = mod.clone()
        for name, value in values.items():
            if name == "enabled":
                mod.enabled = value >= 0.5
                continue
            if name not in mod.values:
                continue
            kind = mod.param(name).kind
            mod.values[name] = (int(round(value)) if kind == "int" else bool(value >= 0.5) if kind == "bool"
                                else float(value))
        out.append(mod)
    return out


def animatable_params(modifier):
    """Names of the parameters of a modifier that can be animated (numbers and switches) plus 'enabled'."""
    return ["enabled"] + [p.name for p in modifier.params if p.kind in ("float", "int", "bool")]


# ============================================================================================
# Stereoscopic 3D
# ============================================================================================

STEREO_MODES = {
    "Off": None,
    "Anaglyph red/cyan (Dubois, least ghosting)": "dubois",
    "Anaglyph red/cyan (color)": "color",
    "Anaglyph red/cyan (half color)": "half",
    "Anaglyph red/cyan (gray)": "gray",
    "Anaglyph green/magenta": "green-magenta",
    "Anaglyph amber/blue": "amber-blue",
    "Side by side (parallel viewing, VR)": "sbs",
    "Side by side (cross-eyed)": "sbs-cross",
    "Side by side, half width (3D TV)": "sbs-half",
    "Top-bottom (over-under)": "tb",
    "Top-bottom, half height (3D TV)": "tb-half",
    "Row interleaved (passive 3D monitors)": "rows",
    "Wiggle (eyes alternate, no glasses)": "wiggle",
}

# Dubois least-squares anaglyph matrices (red-cyan), applied to the RGB of each eye
_DUBOIS_L = np.array([[0.456, 0.500, 0.176], [-0.040, -0.038, -0.016], [-0.015, -0.021, -0.005]])
_DUBOIS_R = np.array([[-0.043, -0.088, -0.002], [0.378, 0.734, -0.018], [-0.072, -0.113, 1.226]])
_LUMA = np.array([0.299, 0.587, 0.114])


def eye_cameras(state, separation=0.03, convergence=None):
    """(left, right) camera states for a camera state (MainWindow._camera_state format): the eyes turn around the
    convergence point (default the focal point; else a distance in front of the camera), `separation` the eye
    distance over the convergence distance (1/30 is comfortable). Works with orthographic views too."""
    from snow.gui.core.camera_path import _state, _unit, rotate
    pos = np.asarray(state["position"], float)
    focal = np.asarray(state["focal_point"], float)
    view = focal - pos
    distance = float(np.linalg.norm(view))
    view = _unit(view)
    up = _unit(state["view_up"])
    up = _unit(up - np.dot(up, view) * view)
    pivot = pos + view * (convergence if convergence and convergence > 0 else distance)
    half = np.arctan(separation / 2)
    eyes = []
    for sign in (-1, 1):                         # left eye: turned to the left around the pivot
        angle = -sign * half
        p = pivot + rotate(pos - pivot, up, angle)
        fp = pivot + rotate(focal - pivot, up, angle)
        eyes.append(_state(p, fp, up, state.get("view_angle", 30.0), state.get("parallel_scale", 1.0)))
    return eyes[0], eyes[1]


def output_size(mode, width, height):
    """Size of the composed image for a stereo mode, given the size of one eye."""
    kind = STEREO_MODES.get(mode, mode)
    if kind in ("sbs", "sbs-cross"):
        return 2 * width, height
    if kind == "tb":
        return width, 2 * height
    return width, height


def compose_stereo(mode, left, right, index=0):
    """One image from the two eyes (float RGBA arrays of the same size)."""
    kind = STEREO_MODES.get(mode, mode)
    if kind is None:
        return left
    alpha = np.maximum(left[..., 3:4], right[..., 3:4])
    lr, rr = left[..., :3], right[..., :3]
    if kind == "dubois":
        rgb = np.clip(lr @ _DUBOIS_L.T + rr @ _DUBOIS_R.T, 0, 1)
    elif kind in ("color", "half", "gray"):
        if kind == "gray":
            lr = np.repeat((lr @ _LUMA)[..., None], 3, axis=2)
            rr = np.repeat((rr @ _LUMA)[..., None], 3, axis=2)
            rgb = np.concatenate([lr[..., :1], rr[..., 1:]], axis=2)
        elif kind == "half":
            rgb = np.concatenate([(lr @ _LUMA)[..., None], rr[..., 1:]], axis=2)
        else:
            rgb = np.concatenate([lr[..., :1], rr[..., 1:]], axis=2)
    elif kind == "green-magenta":
        rgb = np.stack([rr[..., 0], lr[..., 1], rr[..., 2]], axis=2)
    elif kind == "amber-blue":
        rgb = np.stack([lr[..., 0], lr[..., 1], (rr @ _LUMA)], axis=2)
    elif kind in ("sbs", "sbs-cross"):
        a, b = (left, right) if kind == "sbs" else (right, left)
        return np.concatenate([a, b], axis=1)
    elif kind == "sbs-half":
        return np.concatenate([_squeeze(left, 1), _squeeze(right, 1)], axis=1)
    elif kind == "tb":
        return np.concatenate([left, right], axis=0)
    elif kind == "tb-half":
        return np.concatenate([_squeeze(left, 0), _squeeze(right, 0)], axis=0)
    elif kind == "rows":
        out = left.copy()
        out[1::2] = right[1::2]
        return out
    elif kind == "wiggle":
        return left if index % 2 == 0 else right
    else:
        raise ValueError(f"Unknown stereo mode {mode}")
    return np.concatenate([rgb, alpha], axis=2)


def _squeeze(image, axis):
    """Half size along an axis (average of pixel pairs)."""
    n = image.shape[axis] // 2 * 2
    image = image[:n] if axis == 0 else image[:, :n]
    return 0.5 * (image[0::2] + image[1::2]) if axis == 0 else 0.5 * (image[:, 0::2] + image[:, 1::2])


# ============================================================================================
# Images
# ============================================================================================

def load_image(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"), float) / 255.0


def save_image(path, image, alpha=True):
    from PIL import Image
    data = np.clip(np.round(np.asarray(image) * 255), 0, 255).astype(np.uint8)
    im = Image.fromarray(data, "RGBA")
    (im if alpha else im.convert("RGB")).save(path)


def average(images):
    """Motion blur: mean of the sub-frame images (premultiplied by alpha, so transparent edges stay clean)."""
    stack = np.asarray(images, float)
    a = stack[..., 3:4]
    rgb = (stack[..., :3] * a).sum(axis=0)
    total = a.sum(axis=0)
    return np.concatenate([np.where(total > 0, rgb / np.maximum(total, 1e-12), stack[0, ..., :3]),
                           total / len(stack)], axis=2)


def shutter_offsets(samples, shutter=0.5):
    """Fractions of a frame interval of the motion blur sub-frames, centered on the image (shutter 0-1)."""
    samples = max(1, int(samples))
    if samples == 1:
        return [0.0]
    return list(np.linspace(-shutter / 2, shutter / 2, samples))


def _rgba(color, alpha=1.0):
    from PIL import ImageColor
    r, g, b = ImageColor.getrgb(color)[:3]
    return r / 255, g / 255, b / 255, alpha


def blend(base, overlay):
    """Alpha compositing of a float RGBA overlay onto the base (same size)."""
    a = overlay[..., 3:4]
    out = base.copy()
    out[..., :3] = overlay[..., :3] * a + base[..., :3] * (1 - a)
    out[..., 3:4] = a + base[..., 3:4] * (1 - a)
    return out


def paste(base, patch, x, y):
    """Composite a float RGBA patch with its top left corner at (x, y) (clipped to the image)."""
    h, w = base.shape[:2]
    ph, pw = patch.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + pw), min(h, y + ph)
    if x1 <= x0 or y1 <= y0:
        return base
    out = base.copy()
    out[y0:y1, x0:x1] = blend(base[y0:y1, x0:x1], patch[y0 - y:y1 - y, x0 - x:x1 - x])
    return out


def fade(image, amount, color="#000000"):
    """Mix the image towards a color (amount 0: unchanged, 1: only the color)."""
    if amount <= 0:
        return image
    r, g, b, _ = _rgba(color)
    out = image.copy()
    out[..., :3] = image[..., :3] * (1 - amount) + np.array([r, g, b]) * amount
    out[..., 3] = image[..., 3] * (1 - amount) + amount
    return out


def fade_amount(t, duration, fade_in=0.0, fade_out=0.0):
    """Fade (0-1) at time t (s) of a movie lasting `duration` s."""
    a = 0.0
    if fade_in > 0 and t < fade_in:
        a = max(a, 1 - t / fade_in)
    if fade_out > 0 and t > duration - fade_out:
        a = max(a, 1 - (duration - t) / fade_out)
    return float(np.clip(a, 0, 1))


def _draw_layer(width, height, paint):
    """Float RGBA layer painted with PIL by paint(draw, zoom)."""
    from PIL import Image, ImageDraw
    layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    paint(ImageDraw.Draw(layer), max(1.0, height / 450))
    return np.asarray(layer, float) / 255.0


def progress_bar(image, fraction, color="#ffffff", thickness=0.008, position="bottom"):
    h, w = image.shape[:2]
    t = max(2, int(round(thickness * h)))
    c = tuple(int(255 * x) for x in _rgba(color)[:3])

    def paint(draw, zoom):
        y0 = h - t if position == "bottom" else 0
        draw.rectangle([0, y0, w, y0 + t], fill=c + (60,))
        draw.rectangle([0, y0, int(round(fraction * w)), y0 + t], fill=c + (230,))
    return blend(image, _draw_layer(w, h, paint))


def title_card(image, title, subtitle="", opacity=1.0, color="#ffffff", backing=True):
    """Centered title (and subtitle) over the image, with a translucent band behind it."""
    from snow.gui.core.scalebar import _font
    if opacity <= 0 or not title.strip():
        return image
    h, w = image.shape[:2]
    c = tuple(int(255 * x) for x in _rgba(color)[:3])
    light = sum(c) / 3 > 128

    def paint(draw, zoom):
        big, small = _font(max(12, int(0.07 * h))), _font(max(10, int(0.035 * h)))
        lines = [(title, big)] + ([(subtitle, small)] if subtitle.strip() else [])
        boxes = [draw.textbbox((0, 0), text, font=font) for text, font in lines]
        heights = [b[3] - b[1] for b in boxes]
        gap = int(0.02 * h)
        total = sum(heights) + gap * (len(lines) - 1)
        y = (h - total) / 2
        if backing:
            pad = int(0.04 * h)
            draw.rectangle([0, y - pad, w, y + total + pad],
                           fill=((0, 0, 0) if light else (255, 255, 255)) + (int(120 * opacity),))
        for (text, font), box, hh in zip(lines, boxes, heights):
            draw.text(((w - (box[2] - box[0])) / 2 - box[0], y - box[1]), text, font=font,
                      fill=c + (int(255 * opacity),))
            y += hh + gap
    return blend(image, _draw_layer(w, h, paint))


INSET_POSITIONS = ["bottom right", "bottom left", "top right", "top left"]


def plot_inset(image, x, ys, cursor, label="", position="bottom right", size=0.32, color="#ffffff",
               line_color="#4c9be8", x_label="Frame", window=None):
    """Small plot of ys(x) with a vertical cursor at `cursor` (and the point on the curve), drawn on the image.
    window: show only the last `window` x units (a scrolling plot)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    h, w = image.shape[:2]
    pw = max(120, int(size * w))
    ph = max(80, int(pw * 0.6))
    dpi = 100 * max(1.0, h / 700)
    fig = Figure(figsize=(pw / dpi, ph / dpi), dpi=dpi)
    fig.patch.set_alpha(0.0)
    FigureCanvasAgg(fig)
    ax = fig.add_axes([0.2, 0.22, 0.75, 0.6])
    light = sum(_rgba(color)[:3]) / 3 > 0.5
    ax.set_facecolor((0, 0, 0, 0.45) if light else (1, 1, 1, 0.6))
    x, ys = np.asarray(x, float), np.asarray(ys, float)
    shown = (x >= cursor - window) & (x <= cursor) if window else np.ones(len(x), bool)
    ax.plot(x[shown] if window else x, ys[shown] if window else ys, color=line_color, lw=1.4)
    if not window:
        ax.plot(x[x <= cursor], ys[x <= cursor], color=line_color, lw=2.4)
    ax.axvline(cursor, color=color, lw=1.0, alpha=0.9)
    if len(x):
        ax.plot([cursor], [np.interp(cursor, x, ys)], "o", color=color, ms=4)
        if window:
            ax.set_xlim(cursor - window, max(cursor, cursor - window + 1e-9))
    ax.set_xlabel(x_label, color=color, fontsize=7)
    ax.set_title(label, color=color, fontsize=8)
    ax.tick_params(colors=color, labelsize=6)
    for spine in ax.spines.values():
        spine.set_color(color)
    canvas = fig.canvas
    canvas.draw()
    patch = np.asarray(canvas.buffer_rgba(), float) / 255.0
    margin = int(0.02 * h)
    ph, pw = patch.shape[:2]
    px = margin if "left" in position else w - pw - margin
    py = margin if "top" in position else h - ph - margin
    return paste(image, patch, px, py)


def draw_trails(image, history, camera, color=None, width=0.004, fade_tail=True):
    """Lines through the past positions of atoms projected with `camera` (PovCamera). history: list of (n, 3)
    arrays, oldest first; color: '#rrggbb' or None (one color per atom from a colormap)."""
    from snow.gui.core.annotations import project
    if len(history) < 2:
        return image
    h, w = image.shape[:2]
    pts = np.asarray(history, float)                   # (steps, n, 3)
    steps, n = pts.shape[:2]
    xy, depth = project(pts.reshape(-1, 3), camera, w, h)
    xy = xy.reshape(steps, n, 2)
    depth = depth.reshape(steps, n)
    if color:
        colors = [tuple(int(255 * c) for c in _rgba(color)[:3])] * n
    else:
        from matplotlib import colormaps
        cmap = colormaps["turbo"]
        colors = [tuple(int(255 * c) for c in cmap(k / max(n - 1, 1))[:3]) for k in range(n)]
    lw = max(1, int(round(width * h)))

    def paint(draw, zoom):
        for k in range(steps - 1):
            alpha = int(255 * ((k + 1) / (steps - 1) if fade_tail else 1.0))
            for a in range(n):
                if depth[k, a] <= 0 or depth[k + 1, a] <= 0:
                    continue
                draw.line([tuple(xy[k, a]), tuple(xy[k + 1, a])], fill=colors[a] + (alpha,), width=lw)
    return blend(image, _draw_layer(w, h, paint))


def unwrap(history, box=None, pbc=(False, False, False)):
    """Positions over time made continuous across periodic boundaries (minimum image between steps)."""
    out = [np.asarray(history[0], float)]
    if box is None or not any(pbc):
        return [np.asarray(p, float) for p in history]
    inv = np.linalg.inv(box)
    for p in history[1:]:
        d = (np.asarray(p, float) - out[-1]) @ inv
        for axis, periodic in enumerate(pbc):
            if periodic:
                d[:, axis] -= np.round(d[:, axis])
        out.append(out[-1] + d @ box)
    return out


# ============================================================================================
# Frames on disk: resume and re-encode
# ============================================================================================

MANIFEST = "snow_movie.json"


def image_key(settings, spec):
    """Hash identifying a rendered image: the render settings and what the image shows."""
    text = json.dumps({"settings": settings, "spec": spec}, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def read_manifest(folder):
    try:
        with open(os.path.join(folder, MANIFEST)) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def write_manifest(folder, keys, fps, settings):
    with open(os.path.join(folder, MANIFEST), "w") as f:
        json.dump({"keys": keys, "fps": fps, "settings": settings}, f)


def reusable(folder, keys):
    """Indices of the images already rendered in `folder` with the same keys (a resumed export skips them)."""
    old = read_manifest(folder).get("keys", [])
    done = set()
    for k, key in enumerate(keys):
        if k < len(old) and old[k] == key and os.path.isfile(os.path.join(folder, f"frame_{k:05d}.png")):
            done.add(k)
    return done


@dataclass
class ImageSpec:
    """What one image of the movie shows."""
    frame_a: int
    frame_b: int
    fraction: float
    camera: dict = None            # camera state, None: the current view
    overrides: dict = None         # {modifier index: {param: value}}
    time: float = 0.0              # seconds from the start of the movie

    def to_dict(self):
        return asdict(self)


__all__ = ["REMAPS", "LOOPS", "playback", "interpolate_frames", "Track", "EASINGS", "track_overrides",
           "apply_overrides", "animatable_params", "STEREO_MODES", "eye_cameras", "output_size", "compose_stereo",
           "load_image", "save_image", "average", "shutter_offsets", "blend", "paste", "fade", "fade_amount",
           "progress_bar", "title_card", "INSET_POSITIONS", "plot_inset", "draw_trails", "unwrap", "MANIFEST",
           "image_key", "read_manifest", "write_manifest", "reusable", "ImageSpec"]
