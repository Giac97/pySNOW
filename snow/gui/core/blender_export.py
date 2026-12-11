"""Export of the 3D scene for path-traced rendering: Blender (Cycles), glTF/OBJ for other renderers, OSPRay.

Blender: `write_blender_scene` writes a folder with a data file (`scene_data.npz`: positions, radii, colors... of
every frame), a configuration (`scene.json`: camera, lights, render settings) and a self-contained Python script
(`scene.py`) that builds the scene with the Blender API and optionally renders it:

    blender --background --python scene.py                  # build, render, save scene.blend
    blender --background --python scene.py -- --no-render    # only build (and save the .blend)
    blender --python scene.py                                # open the scene in Blender

Atoms are point clouds instanced with UV spheres by geometry nodes (fast also for 1e5 atoms), colored by a per-atom
attribute read by Principled BSDF materials (metals reflect with the metallic/roughness of the viewport, non-metals
are dielectric). Bonds (two halves colored as their atoms), the cell and the meshes (polyhedra, surfaces) are
meshes. Trajectories are animated with shape keys (same atoms in every frame) or one set of objects per frame.

glTF/OBJ: `export_mesh_scene` writes the scene as sphere/cylinder meshes through the VTK exporters.
OSPRay: `render_ospray` uses VTK's OSPRay pass when the VTK build has it (`ospray_available`).
"""

import json
import os
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass

import numpy as np

SCRIPT_NAME = "scene.py"
CONFIG_NAME = "scene.json"
DATA_NAME = "scene_data.npz"

ENGINES = ["CYCLES", "EEVEE"]
LIGHTING = ["studio", "sun", "world", "hdri"]
ANIMATION = ["auto", "shape keys", "objects per frame"]


@dataclass
class BlenderOptions:
    width: int = 1600
    height: int = 1200
    engine: str = "CYCLES"
    samples: int = 128
    denoise: bool = True
    gpu: bool = True                  # use a GPU if Cycles finds one (OptiX, CUDA, HIP, oneAPI, Metal)
    transparent: bool = False         # transparent background (PNG with alpha)
    lighting: str = "studio"          # studio (sun + area fill + world), sun (+ world), world only, hdri
    light_strength: float = 1.0
    world_color: str = "#ffffff"      # ambient light of the world
    world_strength: float = 0.35
    hdri_path: str = ""               # equirectangular image for lighting = 'hdri'
    background: str = ""              # color seen by the camera; '' = the viewport background
    view_transform: str = "Standard"  # Standard keeps the pySNOW colors; AgX / Filmic compress highlights
    sphere_segments: int = 32
    bond_radius: float = 0.0          # Å, 0 = automatic (see `auto_bond_radius`)
    cell_radius: float = 0.05         # Å
    cell_color: str = ""              # '' = the viewport foreground (white or black)
    metallic: float = 0.85            # metal atoms (non-metals: 0)
    roughness: float = 0.3
    coat: float = 0.0                 # clear coat on the atoms
    render: bool = True               # render when run in background mode
    animation: str = "auto"           # see ANIMATION
    fps: int = 24
    output: str = "render.png"        # still image; animations write output_####.png
    save_blend: bool = True           # save scene.blend next to the script

    @classmethod
    def from_dict(cls, d):
        known = set(cls.__dataclass_fields__)
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


# ---------------------------------------------------------------------------------------------
# Scene data
# ---------------------------------------------------------------------------------------------

def _hex(color):
    color = color.lstrip("#")
    return [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def frame_record(viewport, frame):
    """Arrays of one frame as drawn by the viewport (colors without the screen-space occlusion)."""
    from snow.gui.app.viewport import NON_METALS
    s = viewport.settings
    rec = {"positions": np.asarray(frame.positions, float),
           "radii": np.asarray(viewport.atom_radii(frame), float),
           "colors": np.clip(np.asarray(viewport.atom_colors(frame, occlusion=False), float), 0, 1),
           "metal": np.array([e not in NON_METALS for e in frame.elements], bool),
           "opacity": np.asarray(viewport.atom_opacity(frame), float),
           "elements": np.asarray(frame.elements).astype(str)}
    rec["bonds"] = (np.asarray(viewport.bond_pairs(frame), np.int64).reshape(-1, 2)
                    if s.show_bonds and frame.n_atoms > 1 else np.zeros((0, 2), np.int64))
    if s.show_cell and frame.box is not None:
        rec["cell"] = np.asarray(frame.box, float)
        rec["origin"] = np.asarray(frame.origin, float)
    if s.show_sites:
        pos, col = [], []
        for sites in frame.sites.values():
            if len(sites.positions):
                pos.append(np.asarray(sites.positions, float))
                col.append(viewport.site_colors(sites))
        if pos:
            rec["site_positions"], rec["site_colors"] = np.vstack(pos), np.vstack(col)
    rec["meshes"] = [(np.asarray(m.points, float), np.asarray(m.faces, np.int64), np.clip(m.face_colors(), 0, 1),
                      float(m.opacity)) for m in frame.meshes.values() if len(m.faces)]
    return rec


def auto_bond_radius(records, requested=0.0):
    """The requested bond radius, or (0) 0.18 Å, at most 40% of the smallest radius of a bonded atom."""
    if requested and requested > 0:
        return float(requested)
    radius = 0.18
    for rec in records:
        if len(rec["bonds"]):
            radius = min(radius, 0.4 * float(np.min(rec["radii"][np.unique(rec["bonds"])])))
    return max(radius, 0.01)


def viewport_camera(viewport, aspect=None):
    """Camera dict of the viewport (snow.gui.core.movie_bundle.camera_dict), fitted to a render aspect ratio."""
    from snow.gui.core.povray import PovCamera, fit_camera
    cam = viewport.plotter.camera
    camera = PovCamera(np.array(cam.position), np.array(cam.focal_point), np.array(cam.up), cam.view_angle,
                       bool(cam.parallel_projection), cam.parallel_scale)
    if aspect:
        w, h = viewport.plotter.window_size
        camera = fit_camera(camera, w, h, aspect)
    return {"position": [float(x) for x in camera.position], "focal_point": [float(x) for x in camera.focal_point],
            "view_up": [float(x) for x in camera.view_up], "view_angle": float(camera.view_angle),
            "parallel": bool(camera.parallel), "parallel_scale": float(camera.parallel_scale)}


def scene_records(viewport, frames=None):
    """Records of `frames` (Frame objects; default the frame shown)."""
    frames = [viewport.frame] if frames is None else list(frames)
    return [frame_record(viewport, f) for f in frames if f is not None]


def animation_mode(records, requested="auto"):
    """'still', 'shape keys' (same atoms, colors and bonds of the first frame) or 'objects per frame'."""
    if len(records) <= 1:
        return "still"
    same = all(len(r["positions"]) == len(records[0]["positions"])
               and np.array_equal(r["elements"], records[0]["elements"]) for r in records)
    if requested == "shape keys" and same:
        return "shape keys"
    if requested == "objects per frame" or not same:
        return "objects per frame"
    return "shape keys"


def write_blender_scene(directory, records, camera, options: BlenderOptions, background="#101318",
                        foreground="white", title="pySNOW scene", site_radius=0.4):
    """Write scene.py, scene.json and scene_data.npz into `directory`; returns the path of the script."""
    os.makedirs(directory, exist_ok=True)
    options = BlenderOptions.from_dict(asdict(options))
    options.bond_radius = auto_bond_radius(records, options.bond_radius)
    mode = animation_mode(records, options.animation)
    arrays, frames = {}, []
    for k, rec in enumerate(records):
        info = {"n_atoms": int(len(rec["positions"])), "cell": "cell" in rec, "sites": "site_positions" in rec,
                "meshes": [m[3] for m in rec["meshes"]]}
        for key in ("positions", "radii", "colors", "metal", "opacity", "bonds", "cell", "origin", "site_positions",
                    "site_colors"):
            if key in rec:
                arrays[f"f{k}_{key}"] = rec[key]
        for m, (points, faces, colors, _) in enumerate(rec["meshes"]):
            arrays[f"f{k}_mesh{m}_points"], arrays[f"f{k}_mesh{m}_faces"] = points, faces
            arrays[f"f{k}_mesh{m}_colors"] = colors
        frames.append(info)
    np.savez_compressed(os.path.join(directory, DATA_NAME), **arrays)
    config = {"snow_blender_scene": 1, "title": title, "data_file": DATA_NAME, "frames": frames, "animation": mode,
              "camera": camera, "background": background, "foreground": foreground, "site_radius": float(site_radius),
              "options": asdict(options)}
    with open(os.path.join(directory, CONFIG_NAME), "w") as f:
        json.dump(config, f, indent=1)
    script = os.path.join(directory, SCRIPT_NAME)
    with open(script, "w") as f:
        f.write(BLENDER_SCRIPT.replace("@FALLBACK_DIR@", repr(os.path.abspath(directory))))
    return script


# ---------------------------------------------------------------------------------------------
# Running Blender
# ---------------------------------------------------------------------------------------------

def find_blender():
    """Path of the Blender executable ($SNOW_BLENDER, PATH, usual install locations) or None."""
    env = os.environ.get("SNOW_BLENDER")
    if env and os.path.isfile(env):
        return env
    found = shutil.which("blender")
    if found:
        return found
    for path in ("/Applications/Blender.app/Contents/MacOS/Blender", "/snap/bin/blender",
                 os.path.expanduser("~/.local/bin/blender"), "/opt/blender/blender",
                 r"C:\Program Files\Blender Foundation\Blender\blender.exe"):
        if os.path.isfile(path):
            return path
    return None


def blender_command(blender, script, render=True, extra=()):
    return [blender, "--background", "--factory-startup", "--python", script, "--",
            "--render" if render else "--no-render", *extra]


_SAMPLE = re.compile(r"Sample (\d+)/(\d+)")
_SNOW = re.compile(r"SNOW-PROGRESS (\d+)/(\d+)")


def parse_progress(line, state):
    """Update `state` {'frame', 'frames', 'sample', 'samples'} from a line of Blender's output; returns the
    fraction done (or None if the line has no progress information)."""
    m = _SNOW.search(line)
    if m:
        state["frame"], state["frames"] = int(m.group(1)), int(m.group(2))
        state["sample"] = 0
    m2 = _SAMPLE.search(line)
    if m2:
        state["sample"], state["samples"] = int(m2.group(1)), int(m2.group(2))
    if not (m or m2):
        return None
    frames = max(state.get("frames", 1), 1)
    inner = state.get("sample", 0) / max(state.get("samples", 1), 1)
    return min(1.0, (state.get("frame", 0) + inner) / frames)


def run_blender(blender, script, render=True, on_line=None):
    """Run Blender synchronously (for scripts and tests); returns (exit code, output)."""
    proc = subprocess.Popen(blender_command(blender, script, render), stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, cwd=os.path.dirname(script))
    lines = []
    for line in proc.stdout:
        lines.append(line)
        if on_line is not None:
            on_line(line.rstrip("\n"))
    return proc.wait(), "".join(lines)


# ---------------------------------------------------------------------------------------------
# glTF / OBJ and OSPRay (VTK)
# ---------------------------------------------------------------------------------------------

def _cylinders_poly(a, b, radius, resolution=12):
    import pyvista as pv
    lines = np.empty((len(a), 3), np.int64)
    lines[:, 0] = 2
    lines[:, 1] = np.arange(len(a))
    lines[:, 2] = len(a) + np.arange(len(a))
    poly = pv.PolyData(np.vstack([a, b]), lines=lines.ravel())
    return poly.tube(radius=radius, n_sides=resolution, capping=True)


def mesh_plotter(viewport, frame=None, window_size=None, options: BlenderOptions = None, sphere_resolution=24):
    """Off-screen pyvista plotter with the scene as real geometry (spheres, cylinders): for the exporters and
    the OSPRay pass (the viewport draws atoms as impostors that they do not understand)."""
    import pyvista as pv
    options = options or BlenderOptions()
    frame = viewport.frame if frame is None else frame
    rec = frame_record(viewport, frame)
    size = window_size or viewport.plotter.window_size
    pl = pv.Plotter(off_screen=True, window_size=[int(size[0]), int(size[1])])
    pl.set_background(viewport.settings.background)
    sphere = pv.Sphere(radius=1.0, theta_resolution=sphere_resolution, phi_resolution=sphere_resolution)
    colors = np.round(rec["colors"] * 255).astype(int)
    if len(np.unique(colors, axis=0)) > 256:
        colors = (colors // 16) * 16 + 8
    visible = rec["opacity"] > 0
    keys = np.column_stack([colors, rec["metal"].astype(int), np.round(rec["opacity"] * 20).astype(int)])
    for key in np.unique(keys[visible], axis=0):
        mask = visible & np.all(keys == key, axis=1)
        centers = pv.PolyData(rec["positions"][mask])
        centers["radius"] = rec["radii"][mask]
        mesh = centers.glyph(scale="radius", geom=sphere, orient=False, factor=1.0)
        metal = bool(key[3])
        pl.add_mesh(mesh, color=tuple(int(c) for c in key[:3]), pbr=True,
                    metallic=options.metallic if metal else 0.0,
                    roughness=options.roughness if metal else max(options.roughness, 0.45),
                    opacity=key[4] / 20, smooth_shading=True)
    bonds = rec["bonds"]
    if len(bonds):
        p = rec["positions"]
        mid = 0.5 * (p[bonds[:, 0]] + p[bonds[:, 1]])
        for side in (0, 1):
            ends = bonds[:, side]
            cols = colors[ends]
            for col in np.unique(cols, axis=0):
                mask = np.all(cols == col, axis=1)
                pl.add_mesh(_cylinders_poly(p[ends[mask]], mid[mask], auto_bond_radius([rec], options.bond_radius)),
                            color=tuple(int(c) for c in col), smooth_shading=True)
    if "cell" in rec:
        a, b, c = rec["cell"]
        o = rec["origin"]
        corners = np.array([o + i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        edges = np.array([(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7),
                          (6, 7)])
        color = options.cell_color or viewport._fg()
        pl.add_mesh(_cylinders_poly(corners[edges[:, 0]], corners[edges[:, 1]], options.cell_radius), color=color)
    if "site_positions" in rec:
        centers = pv.PolyData(rec["site_positions"])
        centers["rgb"] = (rec["site_colors"] * 255).astype(np.uint8)
        pl.add_mesh(centers.glyph(geom=pv.Sphere(radius=viewport.settings.site_radius), orient=False, scale=False),
                    scalars="rgb", rgb=True, smooth_shading=True)
    for points, faces, fcolors, opacity in rec["meshes"]:
        cells = np.hstack([np.full((len(faces), 1), faces.shape[1]), faces]).ravel()
        poly = pv.PolyData(points, cells)
        poly.cell_data["rgb"] = (fcolors * 255).astype(np.uint8)
        pl.add_mesh(poly, scalars="rgb", rgb=True, opacity=opacity)
    cam = viewport.plotter.camera
    pl.camera.position, pl.camera.focal_point, pl.camera.up = cam.position, cam.focal_point, cam.up
    pl.camera.view_angle = cam.view_angle
    pl.camera.parallel_projection = cam.parallel_projection
    pl.camera.parallel_scale = cam.parallel_scale
    pl.reset_camera_clipping_range()
    return pl


def export_mesh_scene(viewport, path, frame=None, options=None):
    """Write the scene as glTF (.gltf / .glb) or Wavefront OBJ (.obj + .mtl); returns the path."""
    pl = mesh_plotter(viewport, frame, options=options)
    try:
        ext = os.path.splitext(path)[1].lower()
        if ext in (".gltf", ".glb"):
            pl.export_gltf(path, inline_data=True, save_normals=True)
        elif ext == ".obj":
            pl.export_obj(path)
        elif ext == ".vtkjs":
            pl.export_vtksz(path)
        else:
            raise ValueError(f"Unknown mesh format '{ext}' (use .gltf, .glb or .obj)")
    finally:
        pl.close()
    return path


def ospray_available():
    """True if the VTK build has the OSPRay ray tracing pass."""
    try:
        from vtkmodules.vtkRenderingRayTracing import vtkOSPRayPass  # noqa: F401
        return True
    except ImportError:
        return False


def render_ospray(viewport, path, width=1600, height=1200, samples=16, renderer="pathtracer", denoise=True,
                  frame=None, options=None, transparent=False):
    """Render the current view with VTK's OSPRay pass (path tracer or scivis) to a PNG."""
    from vtkmodules.vtkRenderingRayTracing import vtkOSPRayPass, vtkOSPRayRendererNode
    pl = mesh_plotter(viewport, frame, window_size=(width, height), options=options)
    try:
        ren = pl.renderer
        ray_pass = vtkOSPRayPass()
        ren.SetPass(ray_pass)
        vtkOSPRayRendererNode.SetRendererType("OSPRay " + renderer if renderer in ("pathtracer", "scivis")
                                              else renderer, ren)
        vtkOSPRayRendererNode.SetSamplesPerPixel(int(samples), ren)
        if hasattr(vtkOSPRayRendererNode, "SetEnableDenoiser"):
            vtkOSPRayRendererNode.SetEnableDenoiser(int(bool(denoise)), ren)
        pl.screenshot(path, transparent_background=transparent)
    finally:
        pl.close()
    return path


# ---------------------------------------------------------------------------------------------
# The Blender script (runs inside Blender's Python: bpy, mathutils and numpy only)
# ---------------------------------------------------------------------------------------------

BLENDER_SCRIPT = r'''"""Scene exported by pySNOW for Blender (Cycles).

    blender --background --python scene.py                   build, render (if enabled), save scene.blend
    blender --background --python scene.py -- --no-render     only build and save scene.blend
    blender --python scene.py                                 open the scene in Blender

Options after "--": --render / --no-render, --samples N, --width W --height H, --output PATH, --gpu / --cpu,
--transparent, --frames A:B (subset of an animation). scene.json holds every setting and can be edited.
"""

import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector

FALLBACK_DIR = @FALLBACK_DIR@
CONFIG_NAME = "scene.json"


def here():
    try:
        d = os.path.dirname(os.path.abspath(__file__))
        if os.path.isfile(os.path.join(d, CONFIG_NAME)):
            return d
    except NameError:
        pass
    return FALLBACK_DIR


def parse_args(opts):
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    i, frames = 0, None
    while i < len(argv):
        a = argv[i]
        nxt = argv[i + 1] if i + 1 < len(argv) else None
        if a == "--render":
            opts["render"] = True
        elif a == "--no-render":
            opts["render"] = False
        elif a == "--gpu":
            opts["gpu"] = True
        elif a == "--cpu":
            opts["gpu"] = False
        elif a == "--transparent":
            opts["transparent"] = True
        elif a in ("--samples", "--width", "--height") and nxt:
            opts[a[2:]] = int(nxt)
            i += 1
        elif a == "--output" and nxt:
            opts["output"] = nxt
            i += 1
        elif a == "--frames" and nxt:
            lo, _, hi = nxt.partition(":")
            frames = (int(lo or 0), int(hi) if hi else None)
            i += 1
        i += 1
    return frames


def hex_rgb(color):
    color = color.lstrip("#")
    return [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]


def to_linear(c):
    """sRGB (0-1) to the linear values Blender uses for colors."""
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def named_color(name):
    return {"white": [1.0, 1.0, 1.0], "black": [0.0, 0.0, 0.0]}.get(name) or hex_rgb(name)


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.node_groups,
                 bpy.data.worlds):
        for item in list(coll):
            if item.users == 0 or item.name.startswith("snow"):
                coll.remove(item)
    for coll in list(bpy.data.collections):
        bpy.data.collections.remove(coll)


def collection(name, parent=None):
    coll = bpy.data.collections.new(name)
    (parent or bpy.context.scene.collection).children.link(coll)
    return coll


def set_input(node, names, value):
    for name in names:
        if name in node.inputs:
            node.inputs[name].default_value = value
            return True
    return False


# --- materials ---------------------------------------------------------------------------------

def material(name, metallic, roughness, attribute=None, attribute_type="GEOMETRY", color=None, alpha=1.0,
             coat=0.0, emission=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF") or nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_input(bsdf, ["Metallic"], float(metallic))
    set_input(bsdf, ["Roughness"], float(roughness))
    set_input(bsdf, ["Coat Weight", "Clearcoat"], float(coat))
    if color is not None:
        set_input(bsdf, ["Base Color"], (*to_linear(color), 1.0))
    if attribute:
        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_type = attribute_type
        attr.attribute_name = attribute
        attr.location = (-300, 200)
        nt.links.new(attr.outputs["Color"], bsdf.inputs["Base Color"])
        if emission:
            nt.links.new(attr.outputs["Color"], bsdf.inputs["Emission Color" if "Emission Color" in bsdf.inputs
                                                             else "Emission"])
    if alpha < 1:
        set_input(bsdf, ["Alpha"], float(alpha))
        if hasattr(mat, "blend_method"):
            try:
                mat.blend_method = "BLEND"
            except Exception:
                pass
    return mat


# --- geometry -------------------------------------------------------------------------------------

def mesh_from_arrays(name, verts, faces=None, face_sizes=None):
    """Mesh from (n, 3) vertices and flat face vertex indices with their sizes."""
    me = bpy.data.meshes.new(name)
    verts = np.asarray(verts, np.float32).reshape(-1, 3)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    if faces is not None and len(face_sizes):
        faces = np.asarray(faces, np.int32).ravel()
        sizes = np.asarray(face_sizes, np.int32)
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
        me.loops.add(len(faces))
        me.loops.foreach_set("vertex_index", faces)
        me.polygons.add(len(sizes))
        me.polygons.foreach_set("loop_start", starts)
        try:                                   # Blender < 4: sizes are set explicitly
            me.polygons.foreach_set("loop_total", sizes)
        except (AttributeError, TypeError, RuntimeError):
            pass
    me.update(calc_edges=True)
    me.validate()
    return me


def add_attribute(me, name, values, kind="FLOAT_COLOR", domain="POINT"):
    attr = me.attributes.new(name, kind, domain)
    values = np.asarray(values, np.float32)
    if kind == "FLOAT_COLOR":
        rgba = np.ones((len(values), 4), np.float32)
        rgba[:, :3] = to_linear(values)
        attr.data.foreach_set("color", rgba.ravel())
    else:
        attr.data.foreach_set("value", values.ravel())
    return attr


def new_object(name, data, coll):
    obj = bpy.data.objects.new(name, data)
    coll.objects.link(obj)
    return obj


def group_sockets(ng):
    if hasattr(ng, "interface"):                       # Blender 4
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    else:                                              # Blender 3
        ng.inputs.new("NodeSocketGeometry", "Geometry")
        ng.outputs.new("NodeSocketGeometry", "Geometry")


def sphere_instancer(name, mat, segments):
    """Geometry nodes: one UV sphere (radius = the 'snow_radius' attribute) on every vertex."""
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    group_sockets(ng)
    n = ng.nodes
    gin, gout = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    sphere = n.new("GeometryNodeMeshUVSphere")
    sphere.inputs["Segments"].default_value = int(segments)
    sphere.inputs["Rings"].default_value = max(4, int(segments) // 2)
    sphere.inputs["Radius"].default_value = 1.0
    smooth = n.new("GeometryNodeSetShadeSmooth")
    setmat = n.new("GeometryNodeSetMaterial")
    setmat.inputs["Material"].default_value = mat
    radius = n.new("GeometryNodeInputNamedAttribute")
    radius.data_type = "FLOAT"
    radius.inputs["Name"].default_value = "snow_radius"
    inst = n.new("GeometryNodeInstanceOnPoints")
    links = ng.links
    links.new(sphere.outputs["Mesh"], smooth.inputs["Geometry"])
    links.new(smooth.outputs["Geometry"], setmat.inputs["Geometry"])
    links.new(gin.outputs[0], inst.inputs["Points"])
    links.new(setmat.outputs["Geometry"], inst.inputs["Instance"])
    links.new(radius.outputs["Attribute"], inst.inputs["Scale"])
    links.new(inst.outputs["Instances"], gout.inputs[0])
    for k, node in enumerate((gin, sphere, smooth, setmat, radius, inst, gout)):
        node.location = (200 * k - 600, 0)
    return ng


def spheres_object(name, positions, radii, colors, mat, segments, coll):
    me = mesh_from_arrays(name, positions)
    add_attribute(me, "snow_radius", radii, "FLOAT")
    add_attribute(me, "snow_color", colors)
    obj = new_object(name, me, coll)
    mod = obj.modifiers.new("pySNOW spheres", "NODES")
    mod.node_group = sphere_instancer(name + " instancer", mat, segments)
    return obj


def cylinders(a, b, radius, segments=12):
    """Vertices, faces and face sizes of capped cylinders from a[i] to b[i]."""
    a, b = np.asarray(a, float).reshape(-1, 3), np.asarray(b, float).reshape(-1, 3)
    m = len(a)
    d = b - a
    length = np.linalg.norm(d, axis=1)
    u = d / np.where(length > 0, length, 1)[:, None]
    ref = np.where(np.abs(u[:, :1]) < 0.9, [[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]])
    p = np.cross(u, ref)
    p /= np.linalg.norm(p, axis=1)[:, None]
    q = np.cross(u, p)
    ang = 2 * np.pi * np.arange(segments) / segments
    ring = radius * (np.cos(ang)[None, :, None] * p[:, None, :] + np.sin(ang)[None, :, None] * q[:, None, :])
    verts = np.concatenate([a[:, None] + ring, b[:, None] + ring], axis=1).reshape(-1, 3)
    s = np.arange(segments)
    side = np.stack([s, (s + 1) % segments, segments + (s + 1) % segments, segments + s], axis=1)  # (seg, 4)
    caps0, caps1 = s[::-1], segments + s
    per = np.concatenate([side.ravel(), caps0, caps1])
    base = (2 * segments * np.arange(m))[:, None]
    faces = (per[None, :] + base).ravel()
    sizes = np.tile(np.concatenate([np.full(segments, 4), [segments, segments]]), m)
    return verts, faces, sizes


def bond_geometry(rec, radius):
    """Half bonds colored as their atom."""
    p, pairs, colors = rec["positions"], rec["bonds"], rec["colors"]
    mid = 0.5 * (p[pairs[:, 0]] + p[pairs[:, 1]])
    a = np.vstack([p[pairs[:, 0]], p[pairs[:, 1]]])
    b = np.vstack([mid, mid])
    col = np.vstack([colors[pairs[:, 0]], colors[pairs[:, 1]]])
    verts, faces, sizes = cylinders(a, b, radius, 10)
    return verts, faces, sizes, np.repeat(col, 20, axis=0)


def cell_geometry(cell, origin, radius):
    a, b, c = cell
    corners = np.array([origin + i * a + j * b + k * c for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    edges = np.array([(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)])
    d = corners[edges[:, 1]] - corners[edges[:, 0]]
    d /= np.linalg.norm(d, axis=1)[:, None]
    return cylinders(corners[edges[:, 0]] - radius * d, corners[edges[:, 1]] + radius * d, radius, 12)


# --- building ------------------------------------------------------------------------------------

def load_records(cfg, data):
    records = []
    for k, info in enumerate(cfg["frames"]):
        rec = {key: data[f"f{k}_{key}"] for key in ("positions", "radii", "colors", "metal", "opacity", "bonds")}
        if info["cell"]:
            rec["cell"], rec["origin"] = data[f"f{k}_cell"], data[f"f{k}_origin"]
        if info["sites"]:
            rec["site_positions"], rec["site_colors"] = data[f"f{k}_site_positions"], data[f"f{k}_site_colors"]
        rec["meshes"] = [(data[f"f{k}_mesh{m}_points"], data[f"f{k}_mesh{m}_faces"], data[f"f{k}_mesh{m}_colors"],
                          opacity) for m, opacity in enumerate(info["meshes"])]
        records.append(rec)
    return records


class Materials:
    def __init__(self, opts, cfg):
        self.opts, self.cfg, self.cache = opts, cfg, {}

    def atoms(self, metal, alpha):
        key = ("atoms", bool(metal), round(float(alpha), 2))
        if key not in self.cache:
            o = self.opts
            self.cache[key] = material(f"snow {'metal' if metal else 'non-metal'} atoms"
                                       + ("" if alpha >= 1 else f" {alpha:.2f}"),
                                       o["metallic"] if metal else 0.0,
                                       o["roughness"] if metal else max(o["roughness"], 0.45),
                                       "snow_color", "INSTANCER", alpha=alpha, coat=o.get("coat", 0.0))
        return self.cache[key]

    def get(self, name, **kw):
        if name not in self.cache:
            self.cache[name] = material("snow " + name, **kw)
        return self.cache[name]


def build_frame(rec, k, opts, cfg, mats, coll):
    """Objects of one frame; returns them."""
    objs = []
    segments = int(opts["sphere_segments"])
    alpha = np.asarray(rec["opacity"], float)
    metal = np.asarray(rec["metal"], bool)
    for is_metal in (True, False):
        for value in np.unique(alpha):
            mask = (metal == is_metal) & (alpha == value)
            if value <= 0 or not mask.any():
                continue
            name = f"snow atoms {'metal' if is_metal else 'non-metal'}" + ("" if value >= 1 else f" {value:.2f}")
            if k is not None:
                name += f" f{k}"
            objs.append(spheres_object(name, rec["positions"][mask], rec["radii"][mask], rec["colors"][mask],
                                       mats.atoms(is_metal, value), segments, coll))
    if len(rec["bonds"]):
        verts, faces, sizes, colors = bond_geometry(rec, opts["bond_radius"])
        me = mesh_from_arrays("snow bonds", verts, faces, sizes)
        add_attribute(me, "snow_color", colors)
        for poly in me.polygons:
            poly.use_smooth = True
        me.materials.append(mats.get("bonds", metallic=0.0, roughness=0.4, attribute="snow_color"))
        objs.append(new_object("snow bonds" + (f" f{k}" if k is not None else ""), me, coll))
    if "cell" in rec:
        verts, faces, sizes = cell_geometry(np.asarray(rec["cell"]), np.asarray(rec["origin"]), opts["cell_radius"])
        me = mesh_from_arrays("snow cell", verts, faces, sizes)
        color = named_color(opts.get("cell_color") or cfg["foreground"])
        me.materials.append(mats.get("cell", metallic=0.0, roughness=0.6, color=color))
        objs.append(new_object("snow cell" + (f" f{k}" if k is not None else ""), me, coll))
    if "site_positions" in rec:
        pos = np.asarray(rec["site_positions"])
        objs.append(spheres_object("snow sites" + (f" f{k}" if k is not None else ""), pos,
                                   np.full(len(pos), cfg.get("site_radius", 0.4)), rec["site_colors"],
                                   mats.get("sites", metallic=0.0, roughness=0.5, attribute="snow_color",
                                            attribute_type="INSTANCER"), 16, coll))
    for m, (points, faces, colors, opacity) in enumerate(rec["meshes"]):
        faces = np.asarray(faces)
        me = mesh_from_arrays(f"snow mesh {m}", points, faces.ravel(), np.full(len(faces), faces.shape[1]))
        add_attribute(me, "snow_color", colors, domain="FACE")
        me.materials.append(mats.get(f"mesh {m}", metallic=0.0, roughness=0.35, attribute="snow_color",
                                     alpha=float(opacity)))
        objs.append(new_object(f"snow mesh {m}" + (f" f{k}" if k is not None else ""), me, coll))
    return objs


def keyframe_visibility(objs, k, n_frames):
    """Objects of frame k visible only at Blender frame k + 1."""
    for obj in objs:
        for f, hidden in ((k, True), (k + 1, False), (k + 2, True)):
            if 1 <= f <= n_frames or (f == 0 and k == 0):
                obj.hide_render = obj.hide_viewport = hidden
                obj.keyframe_insert("hide_render", frame=max(f, 0))
                obj.keyframe_insert("hide_viewport", frame=max(f, 0))
        constant_keys(obj.animation_data)


def shape_key_animation(obj, positions_per_frame):
    """Vertex positions of every frame as shape keys switched on one frame at a time."""
    obj.shape_key_add(name="Basis", from_mix=False)
    n = len(positions_per_frame)
    for k, pos in enumerate(positions_per_frame):
        key = obj.shape_key_add(name=f"frame {k}", from_mix=False)
        key.data.foreach_set("co", np.asarray(pos, np.float32).ravel())
        for f, value in ((k, 0.0), (k + 1, 1.0), (k + 2, 0.0)):
            if 1 <= f <= n or f == k + 1:
                key.value = value
                key.keyframe_insert("value", frame=f)
    constant_keys(obj.data.shape_keys.animation_data)


def constant_keys(anim):
    """Constant interpolation of the keyframes (legacy and layered actions of Blender >= 4.4)."""
    action = anim.action if anim is not None else None
    if action is None:
        return
    curves = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                curves += list(bag.fcurves)
    if not curves:
        try:
            curves = list(action.fcurves)
        except AttributeError:
            pass
    for fc in curves:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


def build(cfg, records, opts):
    scene = bpy.context.scene
    mats = Materials(opts, cfg)
    root = collection("pySNOW")
    mode = cfg["animation"]
    if mode == "objects per frame":
        for k, rec in enumerate(records):
            objs = build_frame(rec, k, opts, cfg, mats, collection(f"frame {k}", root))
            keyframe_visibility(objs, k, len(records))
    else:
        objs = build_frame(records[0], None, opts, cfg, mats, root)
        if mode == "shape keys":
            first = records[0]
            for obj in objs:
                name = obj.name
                if name.startswith("snow atoms"):
                    metal = "non-metal" not in name
                    alpha = float(name.split()[-1]) if name.split()[-1][0].isdigit() else 1.0
                    mask = (np.asarray(first["metal"], bool) == metal) & np.isclose(first["opacity"], alpha)
                    shape_key_animation(obj, [r["positions"][mask] for r in records])
                elif name.startswith("snow bonds"):
                    keys = []
                    for r in records:
                        r = dict(r, bonds=first["bonds"], colors=first["colors"])
                        keys.append(bond_geometry(r, opts["bond_radius"])[0])
                    shape_key_animation(obj, keys)
                elif name.startswith("snow cell") and all("cell" in r for r in records):
                    shape_key_animation(obj, [cell_geometry(np.asarray(r["cell"]), np.asarray(r["origin"]),
                                                            opts["cell_radius"])[0] for r in records])
    scene.frame_start, scene.frame_end = 1, max(1, len(records))
    scene.render.fps = int(opts.get("fps", 24))
    return root


def scene_extent(records):
    p = np.asarray(records[0]["positions"], float).reshape(-1, 3)
    if not len(p):
        return np.zeros(3), 10.0
    lo, hi = p.min(axis=0), p.max(axis=0)
    return 0.5 * (lo + hi), float(max(np.linalg.norm(hi - lo), 5.0))


def camera_matrix(position, focal, up):
    pos, f = Vector(position), (Vector(focal) - Vector(position)).normalized()
    r = f.cross(Vector(up)).normalized()
    u = r.cross(f)
    return Matrix(((r.x, u.x, -f.x, pos.x), (r.y, u.y, -f.y, pos.y), (r.z, u.z, -f.z, pos.z), (0, 0, 0, 1)))


def add_camera(cam, size):
    data = bpy.data.cameras.new("snow camera")
    data.sensor_fit = "VERTICAL"
    if cam["parallel"]:
        data.type = "ORTHO"
        data.ortho_scale = 2 * cam["parallel_scale"]
    else:
        data.angle_y = math.radians(cam["view_angle"])
    dist = (Vector(cam["position"]) - Vector(cam["focal_point"])).length
    data.clip_start = max(0.01, 0.001 * dist)
    data.clip_end = 10 * (dist + size)
    obj = bpy.data.objects.new("snow camera", data)
    bpy.context.scene.collection.objects.link(obj)
    obj.matrix_world = camera_matrix(cam["position"], cam["focal_point"], cam["view_up"])
    bpy.context.scene.camera = obj
    return obj


def point_light_at(obj, target):
    direction = Vector(target) - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_lights(cfg, opts, center, size):
    cam = cfg["camera"]
    pos, focal = Vector(cam["position"]), Vector(cam["focal_point"])
    f = (focal - pos).normalized()
    r = f.cross(Vector(cam["view_up"])).normalized()
    u = r.cross(f)
    strength = float(opts["light_strength"])
    mode = opts["lighting"]
    if mode in ("studio", "sun"):
        sun = bpy.data.lights.new("snow key (sun)", "SUN")
        sun.energy = 3.0 * strength
        sun.angle = math.radians(8)
        obj = bpy.data.objects.new("snow key (sun)", sun)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = Vector(center) + size * (-0.6 * r + 0.8 * u - 0.7 * f)
        point_light_at(obj, center)
    if mode == "studio":
        dist = 1.5 * size
        area = bpy.data.lights.new("snow fill (area)", "AREA")
        area.size = size
        area.energy = 25.0 * strength * dist ** 2
        obj = bpy.data.objects.new("snow fill (area)", area)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = Vector(center) + dist * (0.8 * r + 0.1 * u - 0.6 * f).normalized()
        point_light_at(obj, center)
        rim = bpy.data.lights.new("snow rim (area)", "AREA")
        rim.size = 0.6 * size
        rim.energy = 15.0 * strength * dist ** 2
        obj = bpy.data.objects.new("snow rim (area)", rim)
        bpy.context.scene.collection.objects.link(obj)
        obj.location = Vector(center) + dist * (0.2 * r + 0.7 * u + 0.7 * f).normalized()
        point_light_at(obj, center)


def setup_world(cfg, opts):
    world = bpy.data.worlds.new("snow world")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    light = nt.nodes.new("ShaderNodeBackground")
    light.inputs["Strength"].default_value = float(opts["world_strength"])
    if opts["lighting"] == "hdri" and opts.get("hdri_path") and os.path.isfile(opts["hdri_path"]):
        env = nt.nodes.new("ShaderNodeTexEnvironment")
        env.image = bpy.data.images.load(opts["hdri_path"])
        nt.links.new(env.outputs["Color"], light.inputs["Color"])
    else:
        light.inputs["Color"].default_value = (*to_linear(hex_rgb(opts["world_color"])), 1.0)
    seen = nt.nodes.new("ShaderNodeBackground")
    seen.inputs["Color"].default_value = (*to_linear(hex_rgb(opts.get("background") or cfg["background"])), 1.0)
    seen.inputs["Strength"].default_value = 1.0
    path = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    nt.links.new(light.outputs["Background"], mix.inputs[1])
    nt.links.new(seen.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])


def enable_gpu():
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except KeyError:
        return None
    for kind in ("OPTIX", "CUDA", "HIP", "ONEAPI", "METAL"):
        try:
            prefs.compute_device_type = kind
        except TypeError:
            continue
        try:
            prefs.get_devices()
        except Exception:
            pass
        devices = [d for d in prefs.devices if d.type == kind]
        if devices:
            for d in prefs.devices:
                d.use = d.type == kind
            return kind
    return None


def setup_render(opts, cfg):
    scene = bpy.context.scene
    engine = opts["engine"]
    if engine == "EEVEE":
        engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
        scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
        try:
            scene.eevee.taa_render_samples = int(opts["samples"])
        except AttributeError:
            pass
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = int(opts["samples"])
        scene.cycles.use_denoising = bool(opts["denoise"])
        scene.cycles.device = "CPU"
        if opts["gpu"]:
            kind = enable_gpu()
            if kind:
                scene.cycles.device = "GPU"
                print(f"pySNOW: rendering on the GPU ({kind})")
    scene.render.resolution_x, scene.render.resolution_y = int(opts["width"]), int(opts["height"])
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = bool(opts["transparent"])
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA" if opts["transparent"] else "RGB"
    try:
        scene.view_settings.view_transform = opts.get("view_transform") or "Standard"
    except TypeError:
        scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"


def output_path(opts, base):
    out = opts["output"]
    return out if os.path.isabs(out) else os.path.join(base, out)


def main():
    base = here()
    with open(os.path.join(base, CONFIG_NAME)) as f:
        cfg = json.load(f)
    opts = cfg["options"]
    frames = parse_args(opts)
    data = np.load(os.path.join(base, cfg["data_file"]))
    records = load_records(cfg, data)
    if frames is not None:
        records = records[frames[0]:frames[1]]
        cfg["frames"] = cfg["frames"][frames[0]:frames[1]]
        if len(records) <= 1:
            cfg["animation"] = "still"
    clear_scene()
    setup_render(opts, cfg)
    setup_world(cfg, opts)
    build(cfg, records, opts)
    center, size = scene_extent(records)
    add_camera(cfg["camera"], size)
    add_lights(cfg, opts, center, size)
    if opts.get("save_blend", True) and bpy.app.background:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(base, "scene.blend"))
        print("pySNOW: saved", os.path.join(base, "scene.blend"), flush=True)
    if opts.get("render") and bpy.app.background:
        scene = bpy.context.scene
        out = output_path(opts, base)
        n = scene.frame_end - scene.frame_start + 1
        if cfg["animation"] == "still":
            scene.render.filepath = out
            print("SNOW-PROGRESS 0/1", flush=True)
            bpy.ops.render.render(write_still=True)
            print("SNOW-PROGRESS 1/1", flush=True)
            print("pySNOW: wrote", out, flush=True)
        else:
            stem = os.path.splitext(out)[0]
            for k in range(n):
                scene.frame_set(scene.frame_start + k)
                scene.render.filepath = f"{stem}_{k:04d}.png"
                print(f"SNOW-PROGRESS {k}/{n}", flush=True)
                bpy.ops.render.render(write_still=True)
                print("pySNOW: wrote", scene.render.filepath, flush=True)
            print(f"SNOW-PROGRESS {n}/{n}", flush=True)


main()
'''
