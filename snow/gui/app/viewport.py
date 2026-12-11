"""Interactive 3D viewport based on pyvista/VTK.

Atoms are drawn as shaded sphere impostors with their physical radius (fast also for 1e5-1e6 atoms).
Picking is done by casting the mouse ray against the atom spheres, independently of the VTK mapper.
Click picks an atom, Ctrl/Shift+click adds or removes atoms from the picks (2-4 picks show the distance, angle or
dihedral). In move mode, dragging moves the picked atoms parallel to the screen.
"""

import time

from dataclasses import dataclass

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget
from scipy.spatial import cKDTree

from snow.gui.core.elements import element_colors, element_radii

SELECTION_COLOR = np.array([1.0, 0.1, 0.1])

NON_METALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "As", "Se", "Br", "Kr", "Te", "I",
              "Xe", "X"}


def studio_environment(width=512, height=256):
    """Procedural equirectangular 'photo studio' environment: soft gradient and three softboxes."""
    u, v = np.meshgrid(np.linspace(0, 1, width), np.linspace(0, 1, height))
    lat, lon = (0.5 - v) * np.pi, u * 2 * np.pi
    img = np.where(lat > 0, 0.55 + 0.35 * np.sin(np.clip(lat, 0, None)), 0.25 + 0.1 * np.sin(np.clip(-lat, 0, None)))
    for lon0, lat0, size, power in ((0.8, 0.7, 0.35, 3.0), (3.5, 0.5, 0.45, 2.0), (5.2, 0.2, 0.3, 1.2)):
        cos_d = np.sin(lat) * np.sin(lat0) + np.cos(lat) * np.cos(lat0) * np.cos(lon - lon0)
        img = img + power * np.exp(-(np.arccos(np.clip(cos_d, -1, 1)) / size) ** 4)
    img = np.clip(img / img.max(), 0, 1)
    texture = pv.Texture((np.dstack([img, img, 0.97 * img]) * 255).astype(np.uint8))
    texture.mipmap = True
    texture.interpolate = True
    return texture


def sphere_resolution(n_atoms):
    """Sphere mesh resolution for PBR rendering, decreasing with the number of atoms to stay interactive."""
    for limit, res in ((2000, 32), (20000, 18), (100000, 10)):
        if n_atoms <= limit:
            return res
    return 6


@dataclass
class RenderSettings:
    radius_scale: float = 1.0
    show_bonds: bool = False
    bond_cutoff: float = 3.0
    bond_width: float = 4.0
    show_cell: bool = True
    show_sites: bool = True
    site_radius: float = 0.4
    site_colormap: str = "coolwarm"
    show_selection: bool = True
    show_legend: bool = True
    show_axes: bool = True
    show_forces: bool = True
    force_scale: float = 1.0      # arrow length (Å) per eV/Å
    parallel_projection: bool = False
    background: str = "#101318"
    background_top: str = "#2a3140"
    gradient: bool = True
    max_bonds: int = 2_000_000
    render_mode: str = "fast"     # 'fast' (sphere impostors) or 'pbr' (physically based sphere meshes)
    metallic: float = 0.85        # PBR metallicity of metal atoms (non-metals are dielectric)
    roughness: float = 0.3
    environment: bool = True      # image based lighting from a procedural studio environment
    ssao: bool = True             # screen space ambient occlusion (PBR mode)
    occlusion: bool = False       # per-atom ambient occlusion (any mode; snow.gui.core.occlusion)
    occlusion_strength: float = 0.7
    outlines: bool = False        # dark silhouettes (eye-dome lighting)
    shadows: bool = False         # cast shadows (PBR mode: the sphere impostors cannot receive them)
    antialiasing: str = "fxaa"    # fxaa (fast, always on) or ssaa (supersampling on top: best, slower)
    show_scale_bar: bool = False  # exact in the focal plane (everywhere with orthographic projection)
    scale_bar_position: str = "lower right"
    scale_bar_length: float = 0.0          # Å, 0 = automatic round length
    scale_bar_divisions: int = 1
    scale_bar_style: str = "line"          # line, rectangle, filled
    scale_bar_thickness: float = 3.0       # px
    scale_bar_units: str = "auto"          # auto, Å, nm
    scale_bar_division_labels: bool = False
    scale_bar_font_size: float = 15.0      # px
    scale_bar_color: str = ""              # '' = automatic
    rotation_center: str = "free"          # see snow.gui.core.geometry.ROTATION_CENTERS; followed during playback
    rotation_atom: int = 0                 # for 'atom'
    rotation_point: tuple = (0.0, 0.0, 0.0)  # for 'point' (Å)
    center_marker: bool = False            # small crosshair at the rotation center


class Viewport(QWidget):
    atomPicked = Signal(int)  # -1 when clicking on empty space
    picksChanged = Signal(list)          # ordered list of picked atoms
    atomsDragged = Signal(list, list)    # (atoms, displacement vector) at the end of a drag in move mode
    contextRequested = Signal(int, object)   # right click (no drag): atom under the cursor (-1) and world point

    def __init__(self, parent=None, offscreen_size=None):
        """offscreen_size=(w, h): no window, an off-screen plotter of that size (background movie renders)."""
        super().__init__(parent)
        self.offscreen = offscreen_size is not None
        if self.offscreen:
            import pyvista as pv
            self.plotter = pv.Plotter(off_screen=True, window_size=[int(offscreen_size[0]), int(offscreen_size[1])])
        else:
            layout = QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            self.plotter = QtInteractor(self)
            layout.addWidget(self.plotter.interactor)
        self.settings = RenderSettings()
        self.frame = None
        self.annotations = []          # see snow.gui.core.annotations
        self._picks = []
        self.move_mode = False
        self._drag = None          # (base frame, atoms, start world point, depth) while dragging
        self._last_drag_draw = 0.0
        self._actors = {}
        self._camera_initialized = False
        self._environment = None
        self._effects = {"environment": False, "ssao": False, "shadows": False, "outlines": False,
                         "antialiasing": "none"}      # effects currently active
        self._occlusion = (None, None)                   # (key, exposure) of the last frame
        self._apply_static_settings()
        self._press_pos = None
        if not self.offscreen:
            iren = self.plotter.iren
            iren.add_observer("LeftButtonPressEvent", self._on_press)
            iren.add_observer("LeftButtonReleaseEvent", self._on_release)
            iren.add_observer("MouseMoveEvent", self._on_move)
            iren.add_observer("RightButtonPressEvent", self._on_right_press)
            iren.add_observer("RightButtonReleaseEvent", self._on_right_release)
        self._right_press = None
        self._center_animate = False
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._animation_step)
        self._anim = None
        self._camera_style = None
        self._make_scale_bar()

    # --- public API ----------------------------------------------------------------------------

    def close(self):
        if self.plotter is None:
            return
        self.plotter.close()
        if self.offscreen:           # released now, not by the garbage collector at exit (noisy pyvista errors)
            import gc
            self.plotter.deep_clean()
            self.plotter = None
            gc.collect()
        super().close()

    def set_settings(self, settings: RenderSettings):
        old = self.settings
        if (old.rotation_center, old.rotation_atom, tuple(old.rotation_point)) != \
                (settings.rotation_center, settings.rotation_atom, tuple(settings.rotation_point)):
            self._center_animate = True       # an explicit change: glide to the new center
        self.settings = settings
        self._apply_static_settings()
        if self.frame is not None:
            self.show_frame(self.frame)

    @property
    def _picked(self):
        return self._picks[-1] if self._picks else -1

    @_picked.setter
    def _picked(self, index):
        self._picks = [index] if index >= 0 else []

    @property
    def picks(self):
        return list(self._picks)

    def show_frame(self, frame, reset_camera=False):
        self.frame = frame
        self._picks = [i for i in self._picks if i < frame.n_atoms]
        for name in list(self._actors):
            self.plotter.remove_actor(self._actors.pop(name), render=False)
        self._clear_overlays()

        if frame.n_atoms:
            self._add_atoms(frame)
            if self.settings.show_bonds:
                self._add_bonds(frame)
        if self.settings.show_cell and frame.box is not None:
            self._add_cell(frame)
        if self.settings.show_sites:
            self._add_sites(frame)
        if frame.meshes:
            self._add_meshes(frame)
        if self.annotations:
            self._add_annotations(frame)
        if self.settings.show_forces and ("Force" in frame.properties or "Mode displacement" in frame.properties):
            self._add_forces(frame)
        if self.settings.show_legend:
            self._add_legend(frame)
        self._add_pick_marker()

        if reset_camera or not self._camera_initialized:
            self.plotter.reset_camera(render=False)
            self._camera_initialized = True
        self.apply_rotation_center(animate=self._center_animate)
        self._center_animate = False
        self.plotter.render()

    # --- rotation center -----------------------------------------------------------------------

    def rotation_center_point(self):
        from snow.gui.core.geometry import rotation_center
        if self.frame is None:
            return None
        s = self.settings
        return rotation_center(self.frame, s.rotation_center, s.rotation_atom, self._picks, s.rotation_point)

    def apply_rotation_center(self, animate=False):
        """Move the camera focal point (the point the view rotates and zooms around) to the rotation center of
        the settings, keeping the viewing direction and distance; followed frame by frame during playback."""
        target = self.rotation_center_point()
        if target is not None:
            self.set_focal_point(target, animate=animate)
        else:
            self._add_center_marker()

    def set_focal_point(self, point, animate=True, duration=0.25):
        cam = self.plotter.camera
        focal = np.array(cam.focal_point, float)
        delta = np.asarray(point, float) - focal
        if np.linalg.norm(delta) < 1e-9:
            self._add_center_marker()
            return
        position = np.array(cam.position, float)
        if animate and self.isVisible():
            self._anim = (time.time(), duration, focal, position, delta)
            self._anim_timer.start()
            return
        self._anim_timer.stop()
        self._anim = None
        cam.focal_point = tuple(focal + delta)
        cam.position = tuple(position + delta)
        self.plotter.renderer.ResetCameraClippingRange()
        self._add_center_marker()

    def _animation_step(self):
        if self._anim is None:
            self._anim_timer.stop()
            return
        t0, duration, focal, position, delta = self._anim
        f = min(1.0, (time.time() - t0) / duration)
        f = f * f * (3 - 2 * f)                  # smoothstep
        cam = self.plotter.camera
        cam.focal_point = tuple(focal + f * delta)
        cam.position = tuple(position + f * delta)
        self.plotter.renderer.ResetCameraClippingRange()
        if f >= 1.0:
            self._anim_timer.stop()
            self._anim = None
            self._add_center_marker()
        self.plotter.render()

    def _add_center_marker(self):
        actor = self._actors.pop("center_marker", None)
        if actor is not None:
            self.plotter.remove_actor(actor, render=False)
        if not self.settings.center_marker or self.frame is None:
            return
        c = np.array(self.plotter.camera.focal_point, float)
        size = 0.6
        lines = []
        for axis in range(3):
            d = np.zeros(3)
            d[axis] = size
            lines.append(pv.Line(c - d, c + d))
        mesh = lines[0].merge(lines[1:])
        self._actors["center_marker"] = self.plotter.add_mesh(mesh, color="#ffb020", line_width=3,
                                                              render_lines_as_tubes=False, pickable=False,
                                                              reset_camera=False, render=False)

    # --- right click ---------------------------------------------------------------------------

    def _on_right_press(self, obj, event):
        self._right_press = self.plotter.iren.get_event_position()

    def _on_right_release(self, obj, event):
        pos = self.plotter.iren.get_event_position()
        start, self._right_press = self._right_press, None
        if start is None or abs(pos[0] - start[0]) + abs(pos[1] - start[1]) > 3:
            return                      # a right drag zooms the view
        self.request_context(*pos)

    def request_context(self, x, y):
        """Context menu at display position (x, y): the atom under it and the point at the depth of the focal
        plane (or of the atom)."""
        index = self.pick_atom(x, y) if self.frame is not None and self.frame.n_atoms else -1
        if index >= 0:
            point = np.array(self.frame.positions[index], float)
        else:
            point = self._to_world(x, y, self._display_depth(np.array(self.plotter.camera.focal_point)))
        self.contextRequested.emit(index, point)

    def clear(self):
        self.frame = None
        for name in list(self._actors):
            self.plotter.remove_actor(self._actors.pop(name), render=False)
        self._clear_overlays()
        self.plotter.render()

    def _clear_overlays(self):
        self.plotter.remove_legend(render=False)
        for title in list(self.plotter.scalar_bars.keys()):
            self.plotter.remove_scalar_bar(title, render=False)

    def set_picked(self, index: int):
        self._picked = index
        self._add_pick_marker()
        self.plotter.render()

    def set_picks(self, picks):
        n = self.frame.n_atoms if self.frame is not None else 0
        self._picks = [int(i) for i in dict.fromkeys(picks) if 0 <= i < n]
        self._add_pick_marker()
        if self.settings.rotation_center == "picked":
            self.apply_rotation_center(animate=True)
        self.plotter.render()
        self.picksChanged.emit(self.picks)

    def set_move_mode(self, on: bool):
        """Move mode: left drag moves the picked atoms instead of rotating the camera."""
        from vtkmodules.vtkInteractionStyle import vtkInteractorStyleUser
        interactor = self.plotter.iren.interactor
        if on and not self.move_mode:
            self._camera_style = interactor.GetInteractorStyle()
            style = vtkInteractorStyleUser()
            # pyvista attaches button-release observers to its own style: this one needs its own
            style.AddObserver("LeftButtonReleaseEvent", self._on_release)
            interactor.SetInteractorStyle(style)
        elif not on and self.move_mode and self._camera_style is not None:
            interactor.SetInteractorStyle(self._camera_style)
        self.move_mode = on
        self._drag = None

    def view(self, direction: str):
        {"+x": self.plotter.view_yz, "-x": lambda: self.plotter.view_yz(negative=True),
         "+y": self.plotter.view_xz, "-y": lambda: self.plotter.view_xz(negative=True),
         "+z": self.plotter.view_xy, "-z": lambda: self.plotter.view_xy(negative=True),
         "iso": self.plotter.view_isometric}[direction]()
        self.plotter.reset_camera()
        self.apply_rotation_center()
        self.plotter.render()

    def zoom_all(self):
        self.plotter.reset_camera()
        self.apply_rotation_center()
        self.plotter.render()

    def zoom_to(self, points, margin=2.0):
        """Fit the view to some atoms (e.g. the selection), keeping the viewing direction."""
        pts = np.asarray(points, float).reshape(-1, 3)
        if not len(pts):
            return
        lo, hi = pts.min(axis=0) - margin, pts.max(axis=0) + margin
        self.plotter.reset_camera(bounds=(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]))
        self.apply_rotation_center()
        self.plotter.render()

    def screenshot(self, path, scale=2, transparent=False, window_size=None):
        """Image of the view; with window_size=(w, h) it is rendered at that size (overlays laid out for it)."""
        if window_size is not None:
            self.plotter.screenshot(path, transparent_background=transparent, window_size=list(window_size))
            self.plotter.render()
        else:
            self.plotter.screenshot(path, transparent_background=transparent, scale=scale)

    # --- scale bar -----------------------------------------------------------------------------

    def _make_scale_bar(self):
        from vtkmodules.vtkCommonDataModel import vtkPolyData
        from vtkmodules.vtkRenderingCore import vtkActor2D, vtkPolyDataMapper2D
        self._bar_line_poly, self._bar_fill_poly = vtkPolyData(), vtkPolyData()
        self._bar_actors = []
        for poly in (self._bar_fill_poly, self._bar_line_poly):
            mapper = vtkPolyDataMapper2D()
            mapper.SetInputData(poly)
            actor = vtkActor2D()
            actor.SetMapper(mapper)
            actor.SetVisibility(False)
            actor.SetPickable(False)
            self.plotter.renderer.AddViewProp(actor)
            self._bar_actors.append(actor)
        self._bar_fill_actor, self._bar_line_actor = self._bar_actors
        self._bar_texts = []
        self.plotter.renderer.AddObserver("StartEvent", lambda *_: self._update_scale_bar())
        self.scale_bar = None        # (length Å, pixels) currently drawn

    def _bar_text(self, k):
        from vtkmodules.vtkRenderingCore import vtkTextActor
        while len(self._bar_texts) <= k:
            text = vtkTextActor()
            tp = text.GetTextProperty()
            tp.SetJustificationToCentered()
            tp.SetVerticalJustificationToBottom()
            text.SetPickable(False)
            self.plotter.renderer.AddViewProp(text)
            self._bar_texts.append(text)
        return self._bar_texts[k]

    def scale_bar_style(self):
        from snow.gui.core.scalebar import ScaleBarStyle
        s = self.settings
        return ScaleBarStyle(length=s.scale_bar_length, divisions=s.scale_bar_divisions, style=s.scale_bar_style,
                             thickness=s.scale_bar_thickness, units=s.scale_bar_units,
                             division_labels=s.scale_bar_division_labels, font_size=s.scale_bar_font_size,
                             color=s.scale_bar_color, position=s.scale_bar_position)

    def px_per_angstrom(self, height_px=None):
        """Pixels per Å in the focal plane of the current camera."""
        from snow.gui.core.scalebar import pixels_per_angstrom
        cam = self.plotter.camera
        h = height_px if height_px is not None else self.plotter.renderer.GetSize()[1]
        return pixels_per_angstrom(h, bool(cam.GetParallelProjection()), cam.GetParallelScale(), cam.GetViewAngle(),
                                   cam.GetPosition(), cam.GetFocalPoint())

    def _update_scale_bar(self):
        from vtkmodules.vtkCommonCore import vtkPoints
        from vtkmodules.vtkCommonDataModel import vtkCellArray
        from PySide6.QtGui import QColor
        from snow.gui.core.scalebar import place
        style = self.scale_bar_style()
        visible = self.settings.show_scale_bar and self.frame is not None and self.frame.n_atoms > 0 \
            and not getattr(self, "suppress_scale_bar", False)
        w, h = self.plotter.renderer.GetSize()
        for actor in self._bar_actors + self._bar_texts:
            actor.SetVisibility(False)
        self.scale_bar = None
        if not visible or w <= 0 or h <= 0:
            return
        zoom = max(1.0, h / 900)        # high resolution screenshots render a larger window
        font = int(style.font_size * zoom)
        layout = place(w, h, self.px_per_angstrom(h), style, zoom, font, margin=max(12.0, 0.035 * min(w, h)))
        if layout is None or layout[1] < 2:
            return
        length, px, (lines, rects, xs, width, top), labels, x0, y0, _ = layout
        self.scale_bar = (length, px)
        color = QColor(style.color) if style.color else QColor(self._fg())
        rgb = (color.redF(), color.greenF(), color.blueF())
        for poly, items, kind in ((self._bar_line_poly, lines, "lines"), (self._bar_fill_poly, rects, "rects")):
            points, cells = vtkPoints(), vtkCellArray()
            for item in items:
                if kind == "lines":
                    xa, ya, xb, yb = item
                    corners = ((xa, ya), (xb, yb))
                else:
                    x, y, rw, rh = item
                    corners = ((x, y), (x + rw, y), (x + rw, y + rh), (x, y + rh))
                cells.InsertNextCell(len(corners))
                for cx, cy in corners:
                    cells.InsertCellPoint(points.InsertNextPoint(x0 + cx, y0 + cy, 0.0))
            poly.SetPoints(points)
            if kind == "lines":
                poly.SetLines(cells)
            else:
                poly.SetPolys(cells)
            poly.Modified()
        self._bar_line_actor.GetProperty().SetLineWidth(width)
        for actor, items in ((self._bar_line_actor, lines), (self._bar_fill_actor, rects)):
            actor.GetProperty().SetColor(*rgb)
            actor.SetVisibility(bool(items))
        for k, (x, text) in enumerate(labels):
            actor = self._bar_text(k)
            actor.SetInput(text)
            tp = actor.GetTextProperty()
            tp.SetFontSize(font)
            tp.SetColor(*rgb)
            actor.SetDisplayPosition(int(x0 + x), int(y0 + top + 3 * zoom))
            actor.SetVisibility(True)

    # --- scene construction --------------------------------------------------------------------

    def _apply_static_settings(self):
        s = self.settings
        self.plotter.set_background(s.background, top=s.background_top if s.gradient else None)
        if s.parallel_projection:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()
        if s.show_axes:
            self.plotter.show_axes()
        else:
            self.plotter.hide_axes()
        self._apply_effects()

    def _apply_effects(self):
        s = self.settings
        pbr = s.render_mode == "pbr"
        wanted = {"environment": pbr and s.environment, "ssao": pbr and s.ssao, "shadows": pbr and s.shadows,
                  "outlines": s.outlines, "antialiasing": "ssaa" if s.antialiasing == "ssaa" else "fxaa"}
        p, current = self.plotter, self._effects
        try:
            if wanted["environment"] != current["environment"]:
                if wanted["environment"]:
                    if self._environment is None:
                        self._environment = studio_environment()
                    p.set_environment_texture(self._environment, show_background=False)
                else:
                    p.remove_environment_texture()
            if wanted["ssao"] != current["ssao"]:
                if wanted["ssao"]:
                    p.enable_ssao(radius=1.5, bias=0.01, kernel_size=64, blur=True)
                else:
                    p.disable_ssao()
            if wanted["shadows"] != current["shadows"]:
                if wanted["shadows"]:
                    p.enable_shadows()
                else:
                    p.disable_shadows()
            if wanted["outlines"] != current["outlines"]:
                if wanted["outlines"]:
                    p.enable_eye_dome_lighting()
                else:
                    p.disable_eye_dome_lighting()
            if wanted["antialiasing"] != current["antialiasing"]:
                # FXAA is switched on once (before the window is shown) and never off: re-enabling it later breaks
                # its full-screen quad in the Qt widget; supersampling is an extra render pass toggled on top
                passes = p.renderer._render_passes
                if wanted["antialiasing"] == "ssaa":
                    passes.enable_ssaa_pass()
                else:
                    passes.disable_ssaa_pass()
                if current["antialiasing"] == "none" and wanted["antialiasing"] != "none":
                    p.renderer.SetUseFXAA(True)
        except Exception:          # an effect the OpenGL driver does not support: keep what works
            pass
        self._effects = wanted

    def exposure(self, frame):
        """Per-atom ambient occlusion exposure of `frame` (cached for the last positions and radii)."""
        from snow.gui.core.occlusion import ambient_occlusion, occlusion_directions
        radii = self.atom_radii(frame)
        visible = self.atom_opacity(frame) >= 1          # ghost atoms do not shade the others
        key = hash((np.ascontiguousarray(frame.positions).tobytes(), radii.tobytes(), visible.tobytes()))
        if self._occlusion[0] != key:
            exposure = np.ones(frame.n_atoms)
            if visible.any():
                exposure[visible] = ambient_occlusion(frame.positions[visible], radii[visible],
                                                      directions=occlusion_directions(frame.n_atoms))
            self._occlusion = (key, exposure)
        return self._occlusion[1]

    def atom_colors(self, frame, occlusion=True):
        """Colors of the atoms as drawn (darkened by the ambient occlusion unless occlusion=False: the ray tracers
        compute their own lighting)."""
        if "Color" in frame.properties:
            colors = np.asarray(frame.properties["Color"], float).reshape(-1, 3)
        else:
            colors = element_colors(frame.elements)
        if self.settings.show_selection and "Selection" in frame.properties:
            sel = np.asarray(frame.properties["Selection"]).astype(bool)
            if sel.any():
                colors = colors.copy()
                colors[sel] = SELECTION_COLOR
        if occlusion and self.settings.occlusion and frame.n_atoms:
            from snow.gui.core.occlusion import brightness
            colors = colors * brightness(self.exposure(frame), self.settings.occlusion_strength)[:, None]
        return colors

    def atom_radii(self, frame):
        if "Radius" in frame.properties:
            radii = np.asarray(frame.properties["Radius"], float)
        else:
            radii = element_radii(frame.elements)
        return radii * self.settings.radius_scale

    @staticmethod
    def atom_opacity(frame):
        """Per-atom opacity (1 - 'Transparency' property, rounded to 0.05 to group the atoms in few actors)."""
        if "Transparency" not in frame.properties:
            return np.ones(frame.n_atoms)
        t = np.clip(np.nan_to_num(np.asarray(frame.properties["Transparency"], float)), 0.0, 1.0)
        return np.round((1.0 - t) * 20) / 20

    def _add_atoms(self, frame):
        poly = pv.PolyData(frame.positions.copy())
        poly["rgb"] = (np.clip(self.atom_colors(frame), 0, 1) * 255).astype(np.uint8)
        poly["radius"] = self.atom_radii(frame)
        opacity = self.atom_opacity(frame)
        for value in np.unique(opacity):
            if value <= 0:
                continue                         # fully transparent: hidden
            mask = opacity == value
            suffix = "" if value >= 1 else f":ghost{value:.2f}"
            if self.settings.render_mode == "pbr":
                self._add_pbr_atoms(frame, poly, mask, suffix, value)
            elif value < 1:
                # sphere impostors cannot be transparent: ghost atoms are sphere meshes
                # (no depth peeling: it breaks the impostor shader of the opaque atoms)
                part = pv.PolyData(poly.points[mask])
                part["rgb"], part["radius"] = poly["rgb"][mask], poly["radius"][mask]
                res = max(8, sphere_resolution(int(mask.sum())))
                mesh = part.glyph(scale="radius", geom=pv.Sphere(radius=1.0, theta_resolution=res,
                                                                   phi_resolution=res), orient=False, factor=1.0)
                self._actors["atoms" + suffix] = self.plotter.add_mesh(
                    mesh, scalars="rgb", rgb=True, smooth_shading=True, opacity=float(value), specular=0.3,
                    show_scalar_bar=False, render=False, reset_camera=False, pickable=False)
            else:
                part = pv.PolyData(poly.points[mask])
                part["rgb"], part["radius"] = poly["rgb"][mask], poly["radius"][mask]
                actor = self.plotter.add_mesh(part, style="points_gaussian", scalars="rgb", rgb=True, emissive=False,
                                              render_points_as_spheres=True, show_scalar_bar=False, render=False,
                                              reset_camera=False, pickable=False)
                actor.mapper.scale_array = "radius"
                actor.mapper.scale_factor = 1.0
                self._actors["atoms" + suffix] = actor

        legend = frame.color_legend
        if legend is not None:
            dummy = pv.PolyData(np.zeros((2, 3)))
            dummy["v"] = [legend["vmin"], legend["vmax"]]
            hidden = self.plotter.add_mesh(dummy, scalars="v", cmap=legend["colormap"],
                                           clim=(legend["vmin"], legend["vmax"]), render=False, reset_camera=False,
                                           show_scalar_bar=True, scalar_bar_args={
                                               "title": legend["property"], "vertical": True,
                                               "position_x": 0.88, "position_y": 0.25, "height": 0.5, "width": 0.06,
                                               "fmt": "%.3g", "color": self._fg()})
            hidden.SetVisibility(False)
            self._actors["legend_dummy"] = hidden

    def _add_pbr_atoms(self, frame, poly, subset=None, suffix="", opacity=1.0):
        """Atoms as sphere meshes with physically based materials: metals reflect, non-metals are dielectric."""
        s = self.settings
        res = sphere_resolution(frame.n_atoms)
        sphere = pv.Sphere(radius=1.0, theta_resolution=res, phi_resolution=res)
        metal = np.array([e not in NON_METALS for e in frame.elements])
        subset = np.ones(frame.n_atoms, bool) if subset is None else subset
        for name, mask, metallic, roughness in (("atoms" + suffix, metal & subset, s.metallic, s.roughness),
                                                ("atoms_nonmetal" + suffix, ~metal & subset, 0.0,
                                                 max(s.roughness, 0.45))):
            if not mask.any():
                continue
            centers = pv.PolyData(poly.points[mask])
            centers["rgb"] = poly["rgb"][mask]
            centers["radius"] = poly["radius"][mask]
            mesh = centers.glyph(scale="radius", geom=sphere, orient=False, factor=1.0)
            self._actors[name] = self.plotter.add_mesh(
                mesh, scalars="rgb", rgb=True, pbr=True, metallic=metallic, roughness=roughness,
                smooth_shading=True, show_scalar_bar=False, render=False, reset_camera=False, pickable=False,
                opacity=float(opacity))

    def bond_pairs(self, frame):
        pairs = cKDTree(frame.positions).query_pairs(self.settings.bond_cutoff, output_type="ndarray")
        if "Transparency" in frame.properties and len(pairs):
            opaque = self.atom_opacity(frame) >= 1
            pairs = pairs[opaque[pairs[:, 0]] & opaque[pairs[:, 1]]]      # no bonds to ghost atoms
        return pairs[: self.settings.max_bonds]

    def site_colors(self, sites):
        from matplotlib import colormaps
        values = np.asarray(sites.values, float)
        span = np.ptp(values) or 1.0
        return colormaps[self.settings.site_colormap]((values - values.min()) / span)[:, :3]

    def pov_scene(self):
        """The current frame and camera as POV-Ray scene data, with the colors and radii shown on screen."""
        from snow.gui.core.povray import PovCamera, PovScene
        frame, s = self.frame, self.settings
        site_pos, site_col = [], []
        if s.show_sites:
            for sites in frame.sites.values():
                if len(sites.positions):
                    site_pos.append(np.asarray(sites.positions, float))
                    site_col.append(self.site_colors(sites))
        scene = PovScene(
            positions=frame.positions, radii=self.atom_radii(frame), colors=np.clip(self.atom_colors(frame, occlusion=False), 0, 1),
            metal=np.array([e not in NON_METALS for e in frame.elements], bool),
            bonds=self.bond_pairs(frame) if s.show_bonds else None,
            cell=frame.box if s.show_cell and frame.box is not None else None, origin=frame.origin,
            site_positions=np.vstack(site_pos) if site_pos else None,
            site_colors=np.vstack(site_col) if site_col else None, site_radius=s.site_radius,
            transparency=1.0 - self.atom_opacity(frame) if "Transparency" in frame.properties else None,
            meshes=list(frame.meshes.values()),
            arrows=self.annotation_items(frame)["arrows"] if self.annotations else None)
        cam = self.plotter.camera
        camera = PovCamera(np.array(cam.position), np.array(cam.focal_point), np.array(cam.up), cam.view_angle,
                           bool(cam.parallel_projection), cam.parallel_scale)
        return scene, camera

    def _add_bonds(self, frame):
        s = self.settings
        pairs = self.bond_pairs(frame)
        if not len(pairs):
            return
        # split each bond in two halves, each colored as its atom (OVITO style)
        colors = self.atom_colors(frame)
        mid = 0.5 * (frame.positions[pairs[:, 0]] + frame.positions[pairs[:, 1]])
        n = frame.n_atoms
        points = np.vstack([frame.positions, mid])
        mid_idx = n + np.arange(len(pairs))
        lines = np.empty((2 * len(pairs), 3), dtype=np.int64)
        lines[:, 0] = 2
        lines[0::2, 1], lines[0::2, 2] = pairs[:, 0], mid_idx
        lines[1::2, 1], lines[1::2, 2] = pairs[:, 1], mid_idx
        poly = pv.PolyData(points, lines=lines.ravel())
        seg_colors = np.empty((2 * len(pairs), 3))
        seg_colors[0::2], seg_colors[1::2] = colors[pairs[:, 0]], colors[pairs[:, 1]]
        poly.cell_data["rgb"] = (seg_colors * 255).astype(np.uint8)
        self._actors["bonds"] = self.plotter.add_mesh(
            poly, scalars="rgb", rgb=True, render_lines_as_tubes=True, line_width=s.bond_width,
            render=False, reset_camera=False, pickable=False, show_scalar_bar=False)

    def _add_cell(self, frame):
        a, b, c = frame.box
        o = frame.origin
        corners = np.array([o + i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        edges = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]
        lines = np.array([[2, i, j] for i, j in edges]).ravel()
        self._actors["cell"] = self.plotter.add_mesh(pv.PolyData(corners, lines=lines), color=self._fg(),
                                                     line_width=1.5, render=False, reset_camera=False, pickable=False)

    def _add_sites(self, frame):
        for k, (name, sites) in enumerate(frame.sites.items()):
            if not len(sites.positions):
                continue
            rgb = self.site_colors(sites)
            poly = pv.PolyData(np.asarray(sites.positions, float))
            poly["rgb"] = (rgb * 255).astype(np.uint8)
            actor = self.plotter.add_mesh(poly, style="points_gaussian", scalars="rgb", rgb=True, emissive=False,
                                          render_points_as_spheres=True, render=False, reset_camera=False,
                                          pickable=False, show_scalar_bar=False)
            actor.mapper.scale_factor = self.settings.site_radius
            self._actors[f"sites:{name}"] = actor

    def set_annotations(self, annotations):
        self.annotations = list(annotations)
        if self.frame is not None:
            self.show_frame(self.frame)

    def annotation_items(self, frame=None):
        from snow.gui.core.annotations import resolve
        return resolve(self.annotations, frame if frame is not None else self.frame)

    def _add_annotations(self, frame):
        items = self.annotation_items(frame)
        fg = self._fg()
        for k, (x, y, text, size, color) in enumerate(items["texts"]):
            actor = self.plotter.add_text(text, position=(x, y), viewport=True, font_size=int(size * 0.75),
                                          color=color or fg, name=f"ann_text{k}")
            actor.GetTextProperty().SetVerticalJustificationToTop()      # (x, y): top left corner of the text
            self._actors[f"ann:text{k}"] = actor
        if items["labels"]:
            groups = {}
            for p, text, size, color in items["labels"]:
                groups.setdefault((size, color), []).append((p, text))
            for k, ((size, color), entries) in enumerate(groups.items()):
                self._actors[f"ann:labels{k}"] = self.plotter.add_point_labels(
                    np.array([p for p, _ in entries]), [t for _, t in entries], font_size=int(size),
                    text_color=color or fg, shape=None, show_points=False, always_visible=True, render=False,
                    reset_camera=False, name=f"ann_labels{k}", shadow=True)
        for k, (p, q, color, width) in enumerate(items["arrows"]):
            length = float(np.linalg.norm(q - p))
            arrow = pv.Arrow(start=p, direction=q - p, scale=length, tip_length=min(0.35, 0.8 / length),
                             tip_radius=min(0.12, 2.2 * width / length), shaft_radius=min(0.05, width / length))
            self._actors[f"ann:arrow{k}"] = self.plotter.add_mesh(arrow, color=color, smooth_shading=True,
                                                                  render=False, reset_camera=False, pickable=False)

    def _add_meshes(self, frame):
        for name, mesh in frame.meshes.items():
            faces = np.asarray(mesh.faces, np.int64)
            if not len(faces):
                continue
            cells = np.hstack([np.full((len(faces), 1), 3), faces]).ravel()
            poly = pv.PolyData(np.asarray(mesh.points, float), cells)
            poly.cell_data["rgb"] = (np.clip(mesh.face_colors(), 0, 1) * 255).astype(np.uint8)
            smooth = bool(getattr(mesh, "smooth", False))
            if smooth:
                poly = poly.compute_normals(cell_normals=False, split_vertices=False, auto_orient_normals=False)
            self._actors[f"mesh:{name}"] = self.plotter.add_mesh(
                poly, scalars="rgb", rgb=True, opacity=float(mesh.opacity), show_edges=bool(mesh.edges),
                edge_color="#20242c" if self._fg() == "white" else "#606670", line_width=1, smooth_shading=smooth,
                specular=0.4 if smooth else 0.3, show_scalar_bar=False, render=False, reset_camera=False,
                pickable=False)

    def _add_forces(self, frame):
        """Arrows of the forces, or of the displacements of a normal mode."""
        mode = "Force" not in frame.properties
        forces = np.asarray(frame.properties["Mode displacement" if mode else "Force"], float).reshape(-1, 3)
        norms = np.linalg.norm(forces, axis=1)
        if not np.any(norms > 1e-8):
            return
        poly = pv.PolyData(frame.positions.copy())
        poly["force"] = forces
        poly["magnitude"] = norms
        arrow = pv.Arrow(tip_length=0.3, tip_radius=0.12, shaft_radius=0.045)
        factor = 1.5 if mode else self.settings.force_scale       # mode vectors are normalized to 1
        arrows = poly.glyph(orient="force", scale="magnitude", factor=factor, geom=arrow)
        self._actors["forces"] = self.plotter.add_mesh(arrows, color="#4fd1c5" if mode else "#ffc83d", smooth_shading=True, render=False,
                                                       reset_camera=False, pickable=False, show_scalar_bar=False)

    def _add_legend(self, frame):
        if frame.color_legend is not None or "Color" in frame.properties or not frame.n_atoms:
            return
        species = frame.species()
        if len(species) > 12:
            return
        colors = element_colors(np.array(species))
        self.plotter.add_legend([[s, c] for s, c in zip(species, colors)], face="circle", bcolor=None,
                                size=(0.08, 0.04 * len(species)), loc="upper right")

    def _add_pick_marker(self):
        for name in ("pick", "pick_lines", "measure"):
            if name in self._actors:
                self.plotter.remove_actor(self._actors.pop(name), render=False)
        if self.frame is None:
            return
        picks = [i for i in self._picks if 0 <= i < self.frame.n_atoms]
        if not picks:
            return
        radii = self.atom_radii(self.frame)
        spheres = pv.MultiBlock([pv.Sphere(radius=1.15 * radii[i], center=self.frame.positions[i],
                                           theta_resolution=24, phi_resolution=24) for i in picks]).combine()
        color = "#ffb020" if self.move_mode else "#ff3b3b"
        self._actors["pick"] = self.plotter.add_mesh(spheres, color=color, style="wireframe", opacity=0.9,
                                                     line_width=1, render=False, reset_camera=False, pickable=False)
        if 2 <= len(picks) <= 4:
            from snow.gui.core.geometry import measure
            line = pv.lines_from_points(self.frame.positions[picks])
            self._actors["pick_lines"] = self.plotter.add_mesh(line, color=color, line_width=2, render=False,
                                                               reset_camera=False, pickable=False)
            label, value, unit = measure(self.frame, picks)
            # the VTK font has no Greek letters: words instead of d/∠/φ
            name = {2: "distance", 3: "angle", 4: "dihedral"}[len(picks)]
            label = name + " " + label[label.index("("):]
            self._actors["measure"] = self.plotter.add_text(f"{label} = {value:.3f} {unit}", position="lower_left",
                                                            font_size=11, color=self._fg(), name="measure")

    def _fg(self):
        colors = [self.settings.background] + ([self.settings.background_top] if self.settings.gradient else [])
        lum = np.mean([sum(int(c.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) / 3 for c in colors])
        return "black" if lum > 140 else "white"

    # --- picking -------------------------------------------------------------------------------

    def _modifier_held(self):
        interactor = self.plotter.iren.interactor
        return bool(interactor.GetControlKey() or interactor.GetShiftKey())

    def _on_press(self, obj, event):
        self._press_pos = self.plotter.iren.get_event_position()
        self._drag = None
        self._press_picked = False
        if not self.move_mode or self.frame is None or not self.frame.n_atoms:
            return
        index = self.pick_atom(*self._press_pos)
        if index < 0:
            return
        if index not in self._picks:
            self._picks = self._picks + [index] if self._modifier_held() else [index]
            self._press_picked = True       # already picked: the release must not toggle it again
            self._add_pick_marker()
            self.plotter.render()
            self.picksChanged.emit(self.picks)
        depth = self._display_depth(self.frame.positions[self._picks].mean(axis=0))
        self._drag = (self.frame, list(self._picks), self._to_world(*self._press_pos, depth), depth, None)

    def _on_move(self, obj, event):
        if self._drag is None:
            return
        base, atoms, start, depth, _ = self._drag
        now = self._to_world(*self.plotter.iren.get_event_position(), depth)
        delta = now - start
        self._drag = (base, atoms, start, depth, delta)
        if time.time() - self._last_drag_draw < 0.03:
            return
        self._last_drag_draw = time.time()
        preview = base.copy()
        preview.positions = base.positions.copy()
        preview.positions[atoms] += delta
        self.show_frame(preview)
        self._picks = atoms
        self._add_pick_marker()
        self.plotter.render()

    def _on_release(self, obj, event):
        pos = self.plotter.iren.get_event_position()
        if self._drag is not None:
            base, atoms, start, depth, delta = self._drag
            self._drag = None
            if delta is not None and np.linalg.norm(delta) > 1e-6:
                self.atomsDragged.emit(list(atoms), [float(x) for x in delta])
                return
        if self._press_pos is None or self.frame is None or not self.frame.n_atoms:
            return
        if abs(pos[0] - self._press_pos[0]) + abs(pos[1] - self._press_pos[1]) > 3:
            return  # it was a rotation, not a click
        index = self.pick_atom(*pos)
        if getattr(self, "_press_picked", False):
            pass
        elif self._modifier_held() and index >= 0:
            self._picks = [i for i in self._picks if i != index] if index in self._picks else self._picks + [index]
        else:
            self._picked = index
        self._add_pick_marker()
        if self.settings.rotation_center == "picked":
            self.apply_rotation_center(animate=True)
        self.plotter.render()
        self.atomPicked.emit(index)
        self.picksChanged.emit(self.picks)

    def _display_depth(self, point):
        renderer = self.plotter.renderer
        renderer.SetWorldPoint(*point, 1.0)
        renderer.WorldToDisplay()
        return renderer.GetDisplayPoint()[2]

    def _to_world(self, x, y, depth):
        renderer = self.plotter.renderer
        renderer.SetDisplayPoint(x, y, depth)
        renderer.DisplayToWorld()
        w = renderer.GetWorldPoint()
        return np.array(w[:3]) / w[3]

    def pick_atom(self, x, y) -> int:
        renderer = self.plotter.renderer
        ends = []
        for z in (0.0, 1.0):
            renderer.SetDisplayPoint(x, y, z)
            renderer.DisplayToWorld()
            w = renderer.GetWorldPoint()
            ends.append(np.array(w[:3]) / w[3])
        origin, direction = ends[0], ends[1] - ends[0]
        direction /= np.linalg.norm(direction)
        rel = self.frame.positions - origin
        t = rel @ direction
        dist2 = np.einsum("ij,ij->i", rel, rel) - t ** 2
        radii = self.atom_radii(self.frame)
        hit = np.where(dist2 <= radii ** 2)[0]
        if not len(hit):
            return -1
        # entry point of the ray in each hit sphere: nearest one wins
        entry = t[hit] - np.sqrt(np.maximum(radii[hit] ** 2 - dist2[hit], 0))
        return int(hit[np.argmin(entry)])
