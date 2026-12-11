"""Export of a frame to a POV-Ray scene, rendered with the same view, colors and radii as the viewport.

POV-Ray uses a left-handed coordinate system; the camera is given a negative 'right' vector so that the
rendered image is not mirrored with respect to the (right-handed) interactive viewport.
"""

import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

FINISHES = {
    # name: (finish of metal atoms, finish of non-metal atoms)
    "Glossy": ("ambient 0.08 diffuse 0.75 specular 0.45 roughness 0.015 brilliance 1.2",
               "ambient 0.08 diffuse 0.75 specular 0.45 roughness 0.015 brilliance 1.2"),
    "Metallic": ("ambient 0.02 diffuse 0.4 brilliance 3 metallic specular 0.8 roughness 0.008 "
                 "reflection { 0.25, 0.6 metallic fresnel off }",
                 "ambient 0.08 diffuse 0.75 specular 0.4 roughness 0.02"),
    "Matte": ("ambient 0.1 diffuse 0.85 specular 0.05 roughness 0.1",
              "ambient 0.1 diffuse 0.85 specular 0.05 roughness 0.1"),
    "Plastic": ("ambient 0.06 diffuse 0.7 specular 0.9 roughness 0.004 phong 0.3 phong_size 60",
                "ambient 0.06 diffuse 0.7 specular 0.9 roughness 0.004 phong 0.3 phong_size 60"),
    "Glass": ("ambient 0 diffuse 0.1 specular 0.9 roughness 0.002 reflection { 0.03, 0.4 fresnel on } "
              "conserve_energy",) * 2,
    "Mirror": ("ambient 0 diffuse 0.08 brilliance 4 metallic specular 0.9 roughness 0.001 "
               "reflection { 0.75 metallic }",) * 2,
}
MATERIALS = list(FINISHES)        # per-element choices in the dialog (besides "Default")
TRANSMIT = {"Glass": 0.75}         # light transmitted by the pigment of transparent materials
REFLECTIVE = ("Metallic", "Mirror")  # materials that need the studio dome to reflect something

QUALITIES = {
    # name: (antialias threshold or None, area light samples)
    "Draft": (None, 1),
    "Good": (0.3, 4),
    "Best": (0.05, 7),
}


@dataclass
class PovCamera:
    position: np.ndarray
    focal_point: np.ndarray
    view_up: np.ndarray
    view_angle: float = 30.0       # vertical field of view (degrees), as in VTK
    parallel: bool = False
    parallel_scale: float = 10.0   # half of the visible height for orthographic views, as in VTK


@dataclass
class PovOptions:
    width: int = 1600
    height: int = 1200
    finish: str = "Glossy"
    quality: str = "Good"
    shadows: bool = True
    radiosity: bool = False
    transparent: bool = False
    background: tuple = (0.12, 0.14, 0.19)
    background_top: Optional[tuple] = None  # vertical gradient towards this color (perspective views)
    bond_radius: float = 0.18
    cell_radius: float = 0.04
    cell_color: tuple = (0.75, 0.75, 0.8)
    threads: int = 0                 # POV-Ray render threads (+WT); 0 = all the cores (POV-Ray's default)
    focal_blur: float = 0.0          # depth of field (perspective): aperture as a fraction of the focal distance
    focal_distance: float = 0.0      # distance in focus along the view (0: the focal point of the camera)


@dataclass
class PovScene:
    """Geometry to export: atoms plus optional bonds (index pairs), cell and site spheres."""

    positions: np.ndarray
    radii: np.ndarray
    colors: np.ndarray
    metal: np.ndarray
    bonds: Optional[np.ndarray] = None
    cell: Optional[np.ndarray] = None
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))
    site_positions: Optional[np.ndarray] = None
    site_colors: Optional[np.ndarray] = None
    site_radius: float = 0.4
    transparency: Optional[np.ndarray] = None   # per atom, 0 (opaque) to 1 (invisible)
    materials: Optional[list] = None            # per atom material name (None or "Default": the global one)
    meshes: Optional[list] = None               # snow.gui.core.frame.Mesh: polyhedra, surfaces
    arrows: Optional[list] = None               # (start, end, color '#rrggbb', shaft radius)


def render_frame(viewport_width, viewport_height, render_aspect):
    """Largest centered rectangle (x, y, w, h) with the render aspect ratio inside the viewport (pixels)."""
    vw, vh = float(viewport_width), float(viewport_height)
    if render_aspect >= vw / vh:
        w, h = vw, vw / render_aspect
    else:
        w, h = vh * render_aspect, vh
    return (vw - w) / 2, (vh - h) / 2, w, h


def fit_camera(camera: "PovCamera", viewport_width, viewport_height, render_aspect) -> "PovCamera":
    """Camera rendering exactly the `render_frame` rectangle of the viewport.

    The viewport camera defines the vertical extent; when the render is relatively wider than the viewport,
    the frame is shorter than the viewport and the vertical field of view (or parallel scale) shrinks.
    """
    _, _, _, h = render_frame(viewport_width, viewport_height, render_aspect)
    shrink = h / float(viewport_height)
    angle = 2 * np.degrees(np.arctan(np.tan(np.radians(camera.view_angle) / 2) * shrink))
    return PovCamera(camera.position, camera.focal_point, camera.view_up, angle, camera.parallel,
                     camera.parallel_scale * shrink)


def _v(x):
    return f"<{x[0]:.5f},{x[1]:.5f},{x[2]:.5f}>"


def srgb_to_linear(c):
    """Colors of the viewport are sRGB; POV-Ray (assumed_gamma 1.0) works with linear intensities."""
    c = np.clip(np.asarray(c, dtype=float), 0, 1)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _rgb(c):
    c = srgb_to_linear(c)
    return f"rgb<{c[0]:.4f},{c[1]:.4f},{c[2]:.4f}>"


def _rgbt(c, transmit):
    c = srgb_to_linear(c)
    return f"rgbt<{c[0]:.4f},{c[1]:.4f},{c[2]:.4f},{transmit:.3f}>"


def scene_text(scene: PovScene, camera: PovCamera, options: PovOptions) -> str:
    """POV-Ray source of the scene."""
    if options.finish not in FINISHES:
        raise ValueError(f"Unknown finish '{options.finish}'. Available: {', '.join(FINISHES)}")
    aspect = options.width / options.height
    pos, focal = np.asarray(camera.position, float), np.asarray(camera.focal_point, float)
    view_dir = focal - pos
    distance = np.linalg.norm(view_dir)
    view_dir /= distance
    up = np.asarray(camera.view_up, float)
    up = up - np.dot(up, view_dir) * view_dir
    up /= np.linalg.norm(up)
    right = np.cross(view_dir, up)

    out = ["// pySNOW scene exported for POV-Ray 3.7", "#version 3.7;", ""]
    gs = ["assumed_gamma 1.0", "max_trace_level 8"]
    if options.radiosity:
        gs.append("radiosity { pretrace_start 0.08 pretrace_end 0.01 count 120 nearest_count 6 "
                  "error_bound 0.6 recursion_limit 1 low_error_factor 0.6 gray_threshold 0 brightness 1.1 "
                  "adc_bailout 0.01 normal on }")
        gs.append("ambient_light rgb<0,0,0>")
    out += ["global_settings { " + " ".join(gs) + " }", ""]
    out.append(f"background {{ {_rgb(options.background)}" + (" transmit 1.0" if options.transparent else "") + " }")

    # camera: negative 'right' keeps the right-handed orientation of the viewport
    if camera.parallel:
        h = 2 * camera.parallel_scale
        out.append(f"camera {{ orthographic location {_v(pos)} look_at {_v(focal)} sky {_v(up)} "
                   f"right <{-h * aspect:.5f},0,0> up <0,{h:.5f},0> }}")
    else:
        h_angle = 2 * np.degrees(np.arctan(np.tan(np.radians(camera.view_angle) / 2) * aspect))
        blur = ""
        if options.focal_blur > 0:      # depth of field: blurred in front of and behind the focus plane
            samples = {"Draft": 12, "Good": 36, "Best": 96}.get(options.quality, 36)
            sharp = pos + view_dir * (options.focal_distance if options.focal_distance > 0 else distance)
            blur = (f" aperture {options.focal_blur * distance:.5f} blur_samples {samples} "
                    f"focal_point {_v(sharp)} confidence 0.9 variance 1/256")
        out.append(f"camera {{ perspective location {_v(pos)} look_at {_v(focal)} sky {_v(up)} "
                   f"right <{-aspect:.5f},0,0> up <0,1,0> angle {h_angle:.5f}{blur} }}")

    if options.background_top is not None and not options.transparent and not camera.parallel:
        # vertical gradient as in the viewport: map the visible range of directions along 'up' to [0, 1]
        half = np.sin(np.radians(camera.view_angle) / 2)
        out.append(f"sky_sphere {{ pigment {{ gradient {_v(up)} color_map {{ [0 color {_rgb(options.background)}] "
                   f"[1 color {_rgb(options.background_top)}] }} scale {2 * half:.5f} translate {_v(-half * up)} }} }}")

    # key light above-left of the camera, fill light from the other side, rim light from behind
    _, samples = QUALITIES[options.quality]
    span = max(np.ptp(scene.positions, axis=0).max() if len(scene.positions) else 1.0, 1.0)
    key = pos + distance * (0.6 * up - 0.5 * right)
    if options.shadows and samples > 1:
        size = 0.25 * distance
        out.append(f"light_source {{ {_v(key)} color rgb 1.0 area_light {_v(size * right)}, {_v(size * up)}, "
                   f"{samples}, {samples} adaptive 1 jitter circular }}")
    else:
        out.append(f"light_source {{ {_v(key)} color rgb 1.0" + ("" if options.shadows else " shadowless") + " }")
    out.append(f"light_source {{ {_v(pos + distance * (0.3 * right - 0.2 * up))} color rgb 0.35 shadowless }}")
    out.append(f"light_source {{ {_v(focal - view_dir * 0.5 * distance + 2 * span * up)} color rgb 0.15 shadowless }}")

    metal_finish, other_finish = FINISHES[options.finish]
    n = len(scene.positions)
    materials = [m if m and m != "Default" else None for m in (scene.materials or [None] * n)]
    for m in set(materials) - {None}:
        if m not in FINISHES:
            raise ValueError(f"Unknown material '{m}'. Available: {', '.join(FINISHES)}")
    out += ["", f"#declare F_METAL = finish {{ {metal_finish} }}", f"#declare F_OTHER = finish {{ {other_finish} }}"]
    for m in sorted(set(materials) - {None}):
        out.append(f"#declare F_{m.upper()} = finish {{ {FINISHES[m][0]} }}")
    out += ["#macro A(P, R, C, F) sphere { P, R pigment { color C } finish { F } } #end",
            "#macro G(P, R, C, F) sphere { P, R pigment { color C } finish { F } interior { ior 1.45 } } #end",
            "#macro B(P1, P2, R, C) cylinder { P1, P2, R pigment { color C } finish { F_OTHER } } #end", ""]

    if options.finish in REFLECTIVE or any(m in REFLECTIVE for m in materials):
        # bright studio dome, invisible to the camera but reflected by the metals
        center = scene.positions.mean(axis=0) if len(scene.positions) else np.zeros(3)
        out.append(f"sphere {{ {_v(center)}, {20 * span + distance:.3f} hollow "
                   "pigment { gradient y color_map { [0.0 rgb 0.25] [0.5 rgb 0.6] [0.75 rgb 1.4] [1.0 rgb 0.9] } "
                   f"scale {40 * span + 2 * distance:.3f} translate {_v(center - (20 * span + distance) * np.array([0, 1, 0]))} }} "
                   "finish { emission 1 diffuse 0 } no_image no_shadow }")
        out.append("")

    transparency = np.zeros(n) if scene.transparency is None else np.clip(np.asarray(scene.transparency, float), 0, 1)
    for p, r, c, metal, t, m in zip(scene.positions, scene.radii, scene.colors, scene.metal, transparency, materials):
        if t >= 0.999:
            continue
        finish = f"F_{m.upper()}" if m else ("F_METAL" if metal else "F_OTHER")
        transmit = max(float(t), TRANSMIT.get(m, 0.0))
        color = _rgbt(c, transmit) if transmit > 0 else _rgb(c)
        out.append(f"{'G' if m == 'Glass' else 'A'}({_v(p)},{r:.4f},{color},{finish})")

    if scene.bonds is not None and len(scene.bonds):
        for i, j in scene.bonds:
            mid = 0.5 * (scene.positions[i] + scene.positions[j])
            out.append(f"B({_v(scene.positions[i])},{_v(mid)},{options.bond_radius:.4f},{_rgb(scene.colors[i])})")
            out.append(f"B({_v(scene.positions[j])},{_v(mid)},{options.bond_radius:.4f},{_rgb(scene.colors[j])})")

    if scene.cell is not None:
        a, b, c = np.asarray(scene.cell, float)
        o = np.asarray(scene.origin, float)
        corners = [o + i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
        for i, j in edges:
            out.append(f"cylinder {{ {_v(corners[i])}, {_v(corners[j])}, {options.cell_radius:.4f} "
                       f"pigment {{ color {_rgb(options.cell_color)} }} finish {{ ambient 0.4 diffuse 0.6 }} no_shadow }}")
        for corner in corners:
            out.append(f"sphere {{ {_v(corner)}, {options.cell_radius:.4f} pigment {{ color {_rgb(options.cell_color)} }} "
                       "finish { ambient 0.4 diffuse 0.6 } no_shadow }")

    for mesh in scene.meshes or []:
        out += _mesh_text(mesh, options)

    for start, end, color, width in scene.arrows or []:
        start, end = np.asarray(start, float), np.asarray(end, float)
        length = np.linalg.norm(end - start)
        tip = start + (end - start) * max(0.0, 1 - min(0.35, 0.8 / length))
        hexa = color.lstrip("#")
        rgb = [int(hexa[k:k + 2], 16) / 255 for k in (0, 2, 4)] if len(hexa) == 6 else [1.0, 0.8, 0.2]
        out.append(f"union {{ cylinder {{ {_v(start)}, {_v(tip)}, {width:.4f} }} "
                   f"cone {{ {_v(tip)}, {2.2 * width:.4f}, {_v(end)}, 0 }} pigment {{ color {_rgb(rgb)} }} "
                   "finish { ambient 0.1 diffuse 0.7 specular 0.4 } }")

    if scene.site_positions is not None:
        for p, c in zip(scene.site_positions, scene.site_colors):
            out.append(f"A({_v(p)},{scene.site_radius:.4f},{_rgb(c)},F_OTHER)")
    return "\n".join(out) + "\n"


def _mesh_text(mesh, options):
    """Triangles of a mesh grouped by colour, with the transparency of the mesh (and thin edges if requested)."""
    pts = np.asarray(mesh.points, float)
    faces = np.asarray(mesh.faces, int)
    colors = np.round(np.clip(mesh.face_colors(), 0, 1), 3)
    transmit = 1.0 - float(mesh.opacity)
    out = []
    for color in np.unique(colors, axis=0):
        tri = faces[np.all(colors == color, axis=1)]
        out.append("mesh {")
        out += [f"  triangle {{ {_v(pts[a])}, {_v(pts[b])}, {_v(pts[c])} }}" for a, b, c in tri]
        out.append(f"  texture {{ pigment {{ color {_rgbt(color, transmit)} }} "
                   "finish { ambient 0.15 diffuse 0.6 specular 0.3 roughness 0.02 } }")
        out.append("  no_shadow }" if transmit > 0.3 else "}")
    if mesh.edges:
        edges = {tuple(sorted(e)) for a, b, c in faces for e in ((a, b), (b, c), (a, c))}
        r = 0.4 * options.cell_radius
        for a, b in edges:
            out.append(f"cylinder {{ {_v(pts[a])}, {_v(pts[b])}, {r:.4f} pigment {{ color rgb<0.1,0.1,0.12> }} "
                       "no_shadow }")
    return out


def write_scene(path, scene: PovScene, camera: PovCamera, options: PovOptions):
    with open(path, "w") as f:
        f.write(scene_text(scene, camera, options))


def povray_executable() -> Optional[str]:
    for name in ("povray", "povray3.7", "pvengine64", "pvengine"):
        exe = shutil.which(name)
        if exe:
            return exe
    return None


def render_arguments(pov_file: str, png_file: str, options: PovOptions) -> list:
    """Command line arguments of povray (file names relative to the working directory, see `render_directory`).

    POV-Ray's default I/O restrictions only allow writing in the working directory, so the scene and the
    image are referenced by name and povray is run inside their directory.
    """
    aa, _ = QUALITIES[options.quality]
    args = [f"+I{os.path.basename(pov_file)}", f"+O{os.path.basename(png_file)}", f"+W{options.width}",
            f"+H{options.height}", "+FN", "-D", "-P", "+Q11"]
    if aa is not None:
        args += ["+A", f"+A{aa}", "+AM2", "+R3", "+J0.5"]
    if options.transparent:
        args.append("+UA")
    if options.threads and options.threads > 0:
        args.append(f"+WT{int(options.threads)}")
    return args


def parallel_frames(requested=0, cores=None):
    """(number of POV-Ray processes, threads each) for rendering movie frames.

    POV-Ray already uses every core for one image, but each frame also has ~1-2 s of single-threaded work
    (start-up, bounding hierarchy, PNG output): rendering a few frames at once hides it. Measured on 14 cores,
    8 frames: 1 at a time 15.2 s, 2 at a time 10.8 s, 4 at a time 12.2 s; automatic = 2 on 4 or more cores."""
    cores = cores or os.cpu_count() or 1
    n = requested if requested and requested > 0 else (2 if cores >= 4 else 1)
    n = max(1, min(int(n), cores))
    return n, max(1, cores // n)


class RenderJob:
    """A render running in the background (see start_render / finish_render; also used by snow.gui.core.tachyon)."""

    def __init__(self, process, directory, png_file, name="POV-Ray"):
        self.process, self.directory, self.png_file, self.name = process, directory, png_file, name

    def done(self):
        return self.process.poll() is not None


def start_render(png_file: str, scene: PovScene, camera: PovCamera, options: PovOptions) -> RenderJob:
    """Write the scene and start povray without waiting (render several frames at once with movies)."""
    import subprocess
    import tempfile
    exe = povray_executable()
    if exe is None:
        raise RuntimeError("POV-Ray (povray) was not found in PATH")
    tmp = tempfile.mkdtemp(prefix="snow_pov_")
    pov = os.path.join(tmp, "scene.pov")
    write_scene(pov, scene, camera, options)
    process = subprocess.Popen([exe] + render_arguments(pov, os.path.join(tmp, "scene.png"), options), cwd=tmp,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return RenderJob(process, tmp, png_file)


def finish_render(job: RenderJob, timeout=None) -> str:
    """Wait for a render started with start_render and move its image to job.png_file."""
    try:
        log, err = job.process.communicate(timeout=timeout)
        err = err or log
        out = os.path.join(job.directory, "scene.png")
        if job.process.returncode != 0 or not os.path.isfile(out):
            raise RuntimeError(f"{job.name} failed: " + (err or "").strip()[-400:])
        shutil.move(out, job.png_file)
        return job.png_file
    finally:
        shutil.rmtree(job.directory, ignore_errors=True)


def cancel_render(job: RenderJob):
    if not job.done():
        job.process.kill()
        job.process.wait()
    shutil.rmtree(job.directory, ignore_errors=True)


def render_png(png_file: str, scene: PovScene, camera: PovCamera, options: PovOptions, timeout=None) -> str:
    """Render `scene` to `png_file` with POV-Ray and wait for it (used for movies)."""
    import subprocess
    import tempfile
    exe = povray_executable()
    if exe is None:
        raise RuntimeError("POV-Ray (povray) was not found in PATH")
    with tempfile.TemporaryDirectory(prefix="snow_pov_") as tmp:
        pov = os.path.join(tmp, "scene.pov")
        out = os.path.join(tmp, "scene.png")
        write_scene(pov, scene, camera, options)
        result = subprocess.run([exe] + render_arguments(pov, out, options), cwd=tmp, capture_output=True, text=True,
                                timeout=timeout)
        if result.returncode != 0 or not os.path.isfile(out):
            raise RuntimeError("POV-Ray failed: " + (result.stderr or result.stdout).strip()[-400:])
        shutil.move(out, png_file)
    return png_file


def add_scale_bar(png_file: str, camera: PovCamera, height_px: int, color: str = "white",
                  position: str = None, style=None):
    """Draw a scale bar (snow.gui.core.scalebar.ScaleBarStyle) on an image rendered with `camera` (in place)."""
    from snow.gui.core.scalebar import draw_scale_bar, pixels_per_angstrom
    px = pixels_per_angstrom(height_px, camera.parallel, camera.parallel_scale, camera.view_angle, camera.position,
                             camera.focal_point)
    draw_scale_bar(png_file, px, color, position, style=style)


def add_legend(png_file: str, color_legend: dict = None, species: list = None, species_colors=None,
               text_color: str = "white"):
    """Draw a color bar (for color coded properties) or an element legend on a rendered image, in place.

    Parameters
    ----------
    png_file : str
        rendered image
    color_legend : dict, optional
        {'property', 'colormap', 'vmin', 'vmax'} of the color coding shown in the viewport
    species : list[str], optional
        element names for an element legend (used when there is no color legend)
    species_colors : array-like, optional
        RGB colors of `species`
    text_color : str
        color of the legend text
    """
    import matplotlib.image as mpimg
    from matplotlib import colormaps
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    image = mpimg.imread(png_file)
    h, w = image.shape[:2]
    dpi = 100
    fig = Figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(image)
    ax.set_axis_off()
    size = max(8.0, min(w, h) / 45)  # font size in points, proportional to the image
    if color_legend is not None:
        cax = fig.add_axes([0.9, 0.25, 0.022, 0.5])
        mappable = ScalarMappable(Normalize(color_legend["vmin"], color_legend["vmax"]),
                                  colormaps[color_legend["colormap"]])
        bar = fig.colorbar(mappable, cax=cax)
        bar.outline.set_visible(False)
        bar.ax.tick_params(colors=text_color, labelsize=0.8 * size, length=0)
        bar.set_label(color_legend["property"], color=text_color, fontsize=size)
    elif species:
        step = 1.8 * size / 72 * dpi / h
        for k, (name, color) in enumerate(zip(species, species_colors)):
            y = 1 - 0.05 - k * step
            # circles in inches, so that they stay round whatever the image aspect ratio
            fig.add_artist(Circle((0.9 * w / dpi, y * h / dpi), 0.32 * size / 72, transform=fig.dpi_scale_trans,
                                  facecolor=tuple(np.clip(color, 0, 1)), edgecolor=text_color, linewidth=0.5))
            fig.text(0.915, y, name, color=text_color, fontsize=size, va="center")
    fig.savefig(png_file, dpi=dpi, transparent=True)


_PROGRESS = re.compile(r"Rendered\s+(\d+)\s+of\s+(\d+)\s+pixels")


def parse_progress(text: str) -> Optional[float]:
    """Fraction of rendered pixels from povray's console output (last match), or None."""
    matches = _PROGRESS.findall(text)
    if not matches:
        return None
    done, total = matches[-1]
    return int(done) / max(int(total), 1)
