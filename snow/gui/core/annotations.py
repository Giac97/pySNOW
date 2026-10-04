"""Annotations of the viewport (screen texts, atom labels, arrows), resolved for a frame and drawn on rendered images.

An annotation is a dict:
* {"type": "text", "text": "...", "x": 0.05, "y": 0.92, "size": 18, "color": ""}     (x, y: top left corner of
  the text, as fractions of the width/height from the bottom left)
* {"type": "labels", "atoms": [i, ...] or "expression": "CN < 9", "template": "{Element}{Index}", "size": 14,
  "color": ""}                       (template: attributes of the atom: Element, Index, X, Y, Z and its properties)
* {"type": "arrow", "start": i or [x, y, z], "end": j or [x, y, z], "color": "#ffc83d", "width": 0.12}
"""

import numpy as np


def describe(a) -> str:
    kind = a.get("type")
    if kind == "text":
        return f"Text '{a.get('text', '')}'"
    if kind == "labels":
        which = a.get("expression") or f"{len(a.get('atoms', []))} atom(s)"
        return f"Labels {a.get('template', '{Element}{Index}')} on {which}"
    if kind == "arrow":
        return f"Arrow {a.get('start')} → {a.get('end')}"
    return str(a)


def _point(spec, frame):
    if isinstance(spec, (int, np.integer)):
        if not 0 <= int(spec) < frame.n_atoms:
            return None
        return frame.positions[int(spec)]
    return np.asarray(spec, float)


def atom_values(frame, i) -> dict:
    values = {"Element": str(frame.elements[i]), "Index": int(i), "X": float(frame.positions[i, 0]),
              "Y": float(frame.positions[i, 1]), "Z": float(frame.positions[i, 2])}
    for name, v in frame.properties.items():
        v = np.asarray(v)
        if v.ndim == 1:
            values[name] = v[i].item() if hasattr(v[i], "item") else v[i]
    return values


def resolve(annotations, frame):
    """Items to draw for `frame`: {'texts': [(x, y, text, size, color)], 'labels': [(xyz, text, size, color)],
    'arrows': [(start, end, color, width)]} (missing atoms are skipped)."""
    from snow.gui.core import expressions
    from snow.gui.core.movie import format_overlay
    out = {"texts": [], "labels": [], "arrows": []}
    for a in annotations or []:
        kind = a.get("type")
        color = a.get("color", "")
        if kind == "text":
            text = format_overlay(a.get("text", ""), frame.attributes, frame.index)
            out["texts"].append((float(a.get("x", 0.05)), float(a.get("y", 0.9)), text, float(a.get("size", 18)),
                                 color))
        elif kind == "labels":
            if a.get("expression"):
                try:
                    atoms = np.flatnonzero(expressions.evaluate(frame, a["expression"]).astype(bool))
                except Exception:
                    atoms = []
            else:
                atoms = [i for i in a.get("atoms", []) if 0 <= i < frame.n_atoms]
            template = a.get("template", "{Element}{Index}")
            for i in atoms:
                out["labels"].append((frame.positions[i].copy(), format_overlay(template, atom_values(frame, i), i),
                                      float(a.get("size", 14)), color))
        elif kind == "arrow":
            p, q = _point(a.get("start"), frame), _point(a.get("end"), frame)
            if p is not None and q is not None and np.linalg.norm(q - p) > 1e-6:
                out["arrows"].append((p, q, color or "#ffc83d", float(a.get("width", 0.12))))
    return out


def project(points, camera, width, height):
    """Pixel coordinates (x right, y down) of 3D points seen by `camera` (PovCamera: VTK conventions, vertical
    view angle or parallel scale) in a width x height image; also returns the depth (> 0 in front)."""
    pts = np.atleast_2d(np.asarray(points, float))
    pos, focal = np.asarray(camera.position, float), np.asarray(camera.focal_point, float)
    fwd = focal - pos
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(camera.view_up, float)
    up = up - np.dot(up, fwd) * fwd
    up /= np.linalg.norm(up)
    right = np.cross(fwd, up)
    d = pts - pos
    xc, yc, zc = d @ right, d @ up, d @ fwd
    aspect = width / height
    if camera.parallel:
        half = camera.parallel_scale
        ndc_x, ndc_y = xc / (half * aspect), yc / half
    else:
        half = np.tan(np.radians(camera.view_angle) / 2) * np.maximum(zc, 1e-9)
        ndc_x, ndc_y = xc / (half * aspect), yc / half
    return np.column_stack([(ndc_x + 1) / 2 * width, (1 - ndc_y) / 2 * height]), zc


def draw_on_image(png_file, items, camera, default_color="white"):
    """Draw the texts and labels of resolved annotations on a rendered image (in place); arrows are 3D objects of
    the renderer. Sizes refer to a 450 px high image and grow with it."""
    from PIL import Image, ImageDraw
    from snow.gui.core.scalebar import _font
    if not items["texts"] and not items["labels"]:
        return
    image = Image.open(png_file)
    mode = image.mode
    image = image.convert("RGBA")
    w, h = image.size
    zoom = max(1.0, h / 450)
    draw = ImageDraw.Draw(image)
    for x, y, text, size, color in items["texts"]:
        font = _font(max(8, round(size * zoom)))
        lines = text.splitlines() or [""]
        line_h = draw.textbbox((0, 0), "Ag", font=font)[3] * 1.15
        top = (1 - y) * h                                   # (x, y): top left corner of the text
        for k, line in enumerate(lines):
            draw.text((x * w, top + k * line_h), line, fill=color or default_color, font=font)
    if items["labels"]:
        xy, depth = project(np.array([p for p, *_ in items["labels"]]), camera, w, h)
        for (px, py), z, (_, text, size, color) in zip(xy, depth, items["labels"]):
            if z <= 0:
                continue
            font = _font(max(8, round(size * zoom)))
            box = draw.textbbox((0, 0), text, font=font)
            tx, ty = px - (box[2] - box[0]) / 2, py - (box[3] - box[1]) / 2 - box[1]
            outline = "black" if (color or default_color) in ("white", "#ffffff") else "white"
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                draw.text((tx + dx * zoom, ty + dy * zoom), text, fill=outline, font=font)
            draw.text((tx, ty), text, fill=color or default_color, font=font)
    image.convert(mode if mode in ("RGB", "RGBA") else "RGBA").save(png_file)
