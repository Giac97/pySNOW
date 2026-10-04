"""Export of a frame to a Tachyon scene (the ray tracer of VMD), rendered with the same view, colors and radii as the
viewport: the VMD publication look, with ambient occlusion, outlines and depth cueing, and fast even with 1e5-1e6
atoms (much faster than POV-Ray on large structures).

The scene data are the ones of the POV-Ray export (`snow.gui.core.povray.PovScene` / `PovCamera`), so the render
dialog, the movie export and the overlays (annotations, scale bar, legend) work the same with both renderers.

Tachyon builds its right vector as up x view, which mirrors the image of a right-handed scene: the camera frustum is
given with left and right swapped to undo it. Colors are used as they are (sRGB, like VMD): no gamma handling.
"""

import os
import shutil
from dataclasses import dataclass
from typing import Optional

import numpy as np

from snow.gui.core.povray import FINISHES, PovCamera, PovOptions, PovScene, RenderJob

# per finish: (texture of metal atoms, texture of non-metal atoms) as
# (diffuse, mirror reflection, phong type, phong, phong size, opacity)
TEXTURES = {
    "Glossy": ((0.65, 0.0, "Plastic", 0.5, 40, 1.0),) * 2,
    "Metallic": ((0.55, 0.2, "Metal", 0.6, 60, 1.0), (0.65, 0.0, "Plastic", 0.5, 40, 1.0)),
    "Matte": ((0.8, 0.0, "Plastic", 0.0, 10, 1.0),) * 2,
    "Plastic": ((0.6, 0.0, "Plastic", 0.85, 120, 1.0),) * 2,
    "Glass": ((0.3, 0.1, "Plastic", 0.8, 200, 0.3),) * 2,
    "Mirror": ((0.15, 0.7, "Metal", 0.9, 150, 1.0),) * 2,
}
assert set(TEXTURES) == set(FINISHES)

QUALITIES = {
    # name: (antialiasing samples, ambient occlusion samples)
    "Draft": (0, 4),
    "Good": (4, 16),
    "Best": (12, 48),
}


@dataclass
class TachyonOptions(PovOptions):
    ambient_occlusion: bool = True   # sky light with occlusion (soft contact shadows, the VMD "AO" look)
    ao_strength: float = 0.7         # fraction of the light coming from the sky (the rest from the lamps)
    outline: float = 0.0             # dark silhouette lines around atoms and bonds (0 = none, 1 = black)
    outline_width: float = 0.3
    depth_cueing: float = 0.0        # fade towards the background with depth (0 = none, 1 = strong)


def tachyon_executable() -> Optional[str]:
    for name in ("tachyon", "tachyon_LINUXAMD64", "tachyon_MACOSXARM64", "tachyon_MACOSX"):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


def _v(x):
    return f"{x[0]:.5f} {x[1]:.5f} {x[2]:.5f}"


def _c(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return f"{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}"


def _basis(camera: PovCamera):
    pos, focal = np.asarray(camera.position, float), np.asarray(camera.focal_point, float)
    view = focal - pos
    distance = np.linalg.norm(view)
    view /= distance
    up = np.asarray(camera.view_up, float)
    up = up - np.dot(up, view) * view
    up /= np.linalg.norm(up)
    return pos, focal, view, up, np.cross(view, up), distance


class _Textures:
    """Named texture definitions (TexDef), one per distinct appearance, referenced by the objects."""

    def __init__(self, options):
        self.options = options
        self.names = {}
        self.lines = []

    def __call__(self, color, texture, opacity=1.0, outline=True, ambient=0.0):
        diffuse, mirror, phong_type, phong, size, base_opacity = texture
        opacity = min(float(opacity), base_opacity)
        key = (tuple(np.round(np.clip(color, 0, 1), 3)), texture, round(opacity, 3), outline, ambient)
        if key not in self.names:
            name = f"T{len(self.names)}"
            self.names[key] = name
            o = self.options
            line = (f"TexDef {name} Ambient {ambient:g} Diffuse {diffuse:g} Specular {mirror:g} "
                    f"Opacity {opacity:.3f}")
            if outline and o.outline > 0:
                line += f" Outline {min(o.outline, 1.0):g} Outline_Width {o.outline_width:g}"
            line += f" Phong {phong_type} {phong:g} Phong_size {size:g} Color {_c(key[0])} TexFunc 0"
            self.lines.append(line)
        return self.names[key]


def scene_text(scene: PovScene, camera: PovCamera, options: TachyonOptions) -> str:
    """Tachyon source of the scene."""
    if options.finish not in TEXTURES:
        raise ValueError(f"Unknown finish '{options.finish}'. Available: {', '.join(TEXTURES)}")
    pos, focal, view, up, right, distance = _basis(camera)
    aspect = options.width / options.height
    aa, ao_samples = QUALITIES[options.quality]

    out = ["# pySNOW scene exported for Tachyon", "Begin_Scene", f"Resolution {options.width} {options.height}",
           "Shader_Mode " + ("Full" if options.shadows else "Medium"), "  Trans_VMD", "  Fog_VMD"]
    if options.ambient_occlusion:
        sky = float(np.clip(options.ao_strength, 0.0, 1.0))
        out += ["  Ambient_Occlusion", f"    Ambient_Color {sky:g} {sky:g} {sky:g}",
                f"    Rescale_Direct {1.0 - 0.6 * sky:g}", f"    Samples {ao_samples}"]
    out.append("End_Shader_Mode")

    # camera: the frustum has left and right swapped to keep the right-handed orientation of the viewport
    if camera.parallel:
        half_h = camera.parallel_scale
        projection = "Orthographic"
    else:
        half_h = np.tan(np.radians(camera.view_angle) / 2)      # image plane at the focal length 1
        projection = "Perspective"
    half_w = half_h * aspect
    out += ["Camera", f"  Projection {projection}", f"  Zoom {0.5 / half_h:.6f}", "  Aspectratio 1",
            f"  Antialiasing {aa}", "  Raydepth 8", f"  Center {_v(pos)}", f"  Viewdir {_v(view)}",
            f"  Updir {_v(up)}", f"  Frustum {half_w:.6f} {-half_w:.6f} {-half_h:.6f} {half_h:.6f}", "End_Camera"]

    # key light above-left of the camera, fill light from the right (directions of travel of the light)
    key = view - 0.6 * up + 0.5 * right
    fill = view + 0.2 * up - 0.3 * right
    out.append(f"Directional_Light Direction {_v(key / np.linalg.norm(key))} Color 1 1 1")
    out.append(f"Directional_Light Direction {_v(fill / np.linalg.norm(fill))} Color 0.35 0.35 0.35")

    out.append(f"Background {_c(options.background)}")
    if options.background_top is not None:
        if camera.parallel:
            center = float(np.dot(pos, up))
            out.append(f"Background_Gradient Sky_Ortho_Plane UpDir {_v(up)} TopVal {center + half_h:.5f} "
                       f"BottomVal {center - half_h:.5f} TopColor {_c(options.background_top)} "
                       f"BottomColor {_c(options.background)}")
        else:
            s = half_h / np.sqrt(1 + half_h ** 2)
            out.append(f"Background_Gradient Sky_Sphere UpDir {_v(up)} TopVal {s:.5f} BottomVal {-s:.5f} "
                       f"TopColor {_c(options.background_top)} BottomColor {_c(options.background)}")

    n = len(scene.positions)
    if options.depth_cueing > 0 and n:
        depth = (np.asarray(scene.positions, float) - pos) @ view
        near, far = max(float(depth.min()), 1e-3), float(depth.max())
        out.append(f"Fog Linear Start {near:.4f} End {near + (far - near) / min(options.depth_cueing, 1.0) * 1.2:.4f} "
                   f"Density 1.0 Color {_c(options.background)}")

    tex = _Textures(options)
    body = []
    materials = [m if m and m != "Default" else None for m in (scene.materials or [None] * n)]
    for m in set(materials) - {None}:
        if m not in TEXTURES:
            raise ValueError(f"Unknown material '{m}'. Available: {', '.join(TEXTURES)}")
    metal_tex, other_tex = TEXTURES[options.finish]
    transparency = np.zeros(n) if scene.transparency is None else np.clip(np.asarray(scene.transparency, float), 0, 1)
    for p, r, c, metal, t, m in zip(scene.positions, scene.radii, scene.colors, scene.metal, transparency, materials):
        if t >= 0.999:
            continue
        texture = TEXTURES[m][0] if m else (metal_tex if metal else other_tex)
        body.append(f"Sphere Center {_v(p)} Rad {r:.4f} {tex(c, texture, 1.0 - t)}")

    if scene.bonds is not None and len(scene.bonds):
        for i, j in scene.bonds:
            mid = 0.5 * (scene.positions[i] + scene.positions[j])
            for a in (i, j):
                body.append(f"FCylinder Base {_v(scene.positions[a])} Apex {_v(mid)} Rad {options.bond_radius:.4f} "
                            f"{tex(scene.colors[a], other_tex)}")

    if scene.cell is not None:
        a, b, c = np.asarray(scene.cell, float)
        o = np.asarray(scene.origin, float)
        corners = [o + i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
        cell_tex = tex(options.cell_color, (0.6, 0.0, "Plastic", 0.0, 10, 1.0), outline=False, ambient=0.4)
        for i, j in edges:
            body.append(f"FCylinder Base {_v(corners[i])} Apex {_v(corners[j])} Rad {options.cell_radius:.4f} {cell_tex}")
        for corner in corners:
            body.append(f"Sphere Center {_v(corner)} Rad {options.cell_radius:.4f} {cell_tex}")

    for mesh in scene.meshes or []:
        body += _mesh_text(mesh, tex, options)

    for start, end, color, width in scene.arrows or []:
        body += _arrow_text(np.asarray(start, float), np.asarray(end, float), color, width, tex)

    if scene.site_positions is not None:
        for p, c in zip(scene.site_positions, scene.site_colors):
            body.append(f"Sphere Center {_v(p)} Rad {scene.site_radius:.4f} {tex(c, other_tex)}")

    return "\n".join(out + tex.lines + body + ["End_Scene"]) + "\n"


def _mesh_text(mesh, tex, options):
    pts = np.asarray(mesh.points, float)
    faces = np.asarray(mesh.faces, int)
    colors = np.clip(mesh.face_colors(), 0, 1)
    opacity = float(mesh.opacity)
    out = []
    for (a, b, c), color in zip(faces, colors):
        name = tex(color, (0.6, 0.0, "Plastic", 0.3, 40, 1.0), opacity, outline=False, ambient=0.1)
        out.append(f"Tri V0 {_v(pts[a])} V1 {_v(pts[b])} V2 {_v(pts[c])} {name}")
    if mesh.edges:
        edges = {tuple(sorted(e)) for a, b, c in faces for e in ((a, b), (b, c), (a, c))}
        edge_tex = tex((0.1, 0.1, 0.12), (0.6, 0.0, "Plastic", 0.0, 10, 1.0), outline=False)
        r = 0.4 * options.cell_radius
        for a, b in edges:
            out.append(f"FCylinder Base {_v(pts[a])} Apex {_v(pts[b])} Rad {r:.4f} {edge_tex}")
    return out


def _arrow_text(start, end, color, width, tex, sides=16):
    """Arrow as a cylinder and a cone made of triangles (Tachyon has no cone primitive)."""
    length = np.linalg.norm(end - start)
    if length < 1e-6:
        return []
    hexa = color.lstrip("#")
    rgb = [int(hexa[k:k + 2], 16) / 255 for k in (0, 2, 4)] if len(hexa) == 6 else [1.0, 0.8, 0.2]
    name = tex(rgb, (0.7, 0.0, "Plastic", 0.4, 40, 1.0), outline=False, ambient=0.1)
    axis = (end - start) / length
    tip = start + (end - start) * max(0.0, 1 - min(0.35, 0.8 / length))
    out = [f"FCylinder Base {_v(start)} Apex {_v(tip)} Rad {width:.4f} {name}"]
    u = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    angles = np.linspace(0, 2 * np.pi, sides + 1)
    rim = [tip + 2.2 * width * (np.cos(t) * u + np.sin(t) * w) for t in angles]
    for k in range(sides):
        out.append(f"Tri V0 {_v(rim[k])} V1 {_v(rim[k + 1])} V2 {_v(end)} {name}")
        out.append(f"Tri V0 {_v(rim[k + 1])} V1 {_v(rim[k])} V2 {_v(tip)} {name}")
    return out


def write_scene(path, scene: PovScene, camera: PovCamera, options: TachyonOptions):
    with open(path, "w") as f:
        f.write(scene_text(scene, camera, options))


def render_arguments(dat_file: str, png_file: str, options: TachyonOptions) -> list:
    args = [dat_file, "-format", "PNG", "-o", png_file]
    if options.threads and options.threads > 0:
        args += ["-numthreads", str(int(options.threads))]
    return args


def start_render(png_file: str, scene: PovScene, camera: PovCamera, options: TachyonOptions) -> RenderJob:
    """Write the scene and start tachyon without waiting (finish with snow.gui.core.povray.finish_render)."""
    import subprocess
    import tempfile
    exe = tachyon_executable()
    if exe is None:
        raise RuntimeError("Tachyon (tachyon) was not found in PATH: install it from Tools → Install simulation "
                           "codes and tools")
    tmp = tempfile.mkdtemp(prefix="snow_tachyon_")
    dat = os.path.join(tmp, "scene.dat")
    write_scene(dat, scene, camera, options)
    process = subprocess.Popen([exe] + render_arguments(dat, os.path.join(tmp, "scene.png"), options), cwd=tmp,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return RenderJob(process, tmp, png_file, "Tachyon")


def render_png(png_file: str, scene: PovScene, camera: PovCamera, options: TachyonOptions, timeout=None) -> str:
    """Render `scene` to `png_file` with Tachyon and wait for it."""
    from snow.gui.core.povray import finish_render
    return finish_render(start_render(png_file, scene, camera, options), timeout=timeout)
