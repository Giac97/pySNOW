"""Chemical ordering, diffusion/hops, melting, surface meshes and polyhedra, annotations."""

import numpy as np
import pytest

from snow.descriptors import chemical_order as co
from snow.descriptors import diffusion as df
from snow.descriptors import melting as ml
from snow.descriptors.surface_mesh import alpha_shape, coordination_polyhedra, sphericity

ase = pytest.importorskip("ase")
from ase.build import bulk, fcc111  # noqa: E402
from ase.cluster import Icosahedron, Octahedron  # noqa: E402


def test_warren_cowley_and_segregation():
    o = Octahedron("Cu", 7, 2)
    el = np.array(o.get_chemical_symbols())
    r = np.linalg.norm(o.positions - o.positions.mean(axis=0), axis=1)
    el[r < 4.5] = "Au"                                           # Au core, Cu shell
    alpha, hetero = co.warren_cowley(el, o.positions, 3.0)
    assert alpha[("Au", "Cu")] > 0.3 and alpha[("Au", "Au")] < 0           # segregated
    shells = co.surface_core_composition(el, o.positions, 3.0)
    assert shells["surface"]["Cu"] == 1.0 and shells["core"]["Au"] == 1.0
    assert hetero[(el == "Au") & (r < 2.0)].max() == 0          # the centre has only Au neighbours
    rng = np.random.default_rng(1)
    el2 = np.where(rng.random(len(el)) < 0.5, "Au", "Cu")
    alpha2, _ = co.warren_cowley(el2, o.positions, 3.0)
    assert abs(alpha2[("Au", "Cu")]) < 0.15                              # random alloy
    rr, fractions, total = co.radial_composition(el, o.positions, 10)
    assert fractions["Au"][0] == 1.0 and fractions["Cu"][-1] == 1.0 and total.sum() == len(el)
    n = len(el)
    assert co.excess_energy(-3.0 * n, el, {"Au": -3.0, "Cu": -3.0}) == pytest.approx(0)
    assert co.parse_references("Au: -3.8, Cu=-3.5") == {"Au": -3.8, "Cu": -3.5}


def test_diffusion_and_hops():
    rng = np.random.default_rng(0)
    dt, d_true = 0.1, 0.5
    traj = np.cumsum(rng.normal(0, np.sqrt(2 * d_true * dt), (600, 80, 3)), axis=0)
    msd = df.msd_groups(traj, np.zeros(80, int))["all"]
    assert df.diffusion_coefficient(np.arange(600) * dt, msd)[0] == pytest.approx(d_true, rel=0.25)
    hop = np.zeros((300, 2, 3))
    hop[:, 0, 0] = 2.5 * (np.arange(300) // 50)
    hop += rng.normal(0, 0.12, hop.shape)
    events, hops = df.detect_hops(hop, 1.2, 5)
    assert hops.tolist() == [5, 0] and [e[1] for e in events] == pytest.approx([50, 100, 150, 200, 250], abs=2)
    ea, a, r2 = df.arrhenius([400, 500, 600], [1e12 * np.exp(-0.4 / (df.KB_EV * t)) for t in (400, 500, 600)])
    assert ea == pytest.approx(0.4) and a == pytest.approx(1e12) and r2 == pytest.approx(1)
    # unwrapping across a periodic boundary
    cell = np.diag([10.0, 10.0, 10.0])
    wrapped = [np.array([[9.8, 0, 0]]), np.array([[0.1, 0, 0]])]
    assert np.allclose(df.unwrap(wrapped, cell, (True, True, True))[1], [[10.1, 0, 0]])
    labels = df.layer_labels(fcc111("Cu", (2, 2, 4), vacuum=5).positions)
    assert np.bincount(labels).tolist() == [4, 4, 4, 4]


def test_melting_tools():
    rng = np.random.default_rng(0)
    p = Icosahedron("Cu", 3).positions
    solid = [p + rng.normal(0, 0.05, p.shape) for _ in range(20)]
    liquid = [p.copy()]
    for _ in range(19):
        liquid.append(liquid[-1] + rng.normal(0, 0.3, p.shape))
    assert ml.lindemann_index(solid, peratom=False) < 0.03 < 0.1 < ml.lindemann_index(liquid, peratom=False)
    s, ids = ml.solid_like_cna(solid[:5], 3.0)
    assert s.all()
    s, _ = ml.solid_like_cna(liquid[-1], 3.0)
    assert s.mean() < 0.3
    fcc = bulk("Cu", "fcc", a=3.61, cubic=True).repeat(3)
    s, bonds = ml.solid_like(fcc.positions, 3.0, pbc=True, box=fcc.cell.lengths())
    assert s.all() and bonds.min() == 12
    t = np.linspace(300, 1500, 300)
    e = 0.003 * t + 1.0 / (1 + np.exp(-(t - 1000) / 20)) + rng.normal(0, 0.005, 300)
    res = ml.melting_temperature(t, e)
    assert res["Tm"] == pytest.approx(1000, abs=40) and res["jump"] == pytest.approx(1.0, abs=0.3)
    assert ml.crossing([0, 1, 2], [0.0, 0.4, 1.0], 0.7) == pytest.approx(1.5)


def test_alpha_shape_and_polyhedra():
    rng = np.random.default_rng(0)
    p = rng.normal(size=(3000, 3))
    p = 10 * p / np.linalg.norm(p, axis=1)[:, None]
    faces, volume, area = alpha_shape(np.vstack([p, [[0, 0, 0]]]), 50)
    assert volume == pytest.approx(4 / 3 * np.pi * 1000, rel=0.01) and area == pytest.approx(4 * np.pi * 100,
                                                                                              rel=0.01)
    assert sphericity(volume, area) == pytest.approx(1, abs=0.01)
    # outward orientation: normals point away from the centre
    pts = np.vstack([p, [[0, 0, 0]]])
    n = np.cross(pts[faces[:, 1]] - pts[faces[:, 0]], pts[faces[:, 2]] - pts[faces[:, 0]])
    assert np.all(np.einsum("ij,ij->i", n, pts[faces[:, 0]]) > 0)
    nacl = bulk("NaCl", "rocksalt", a=5.64).repeat(3)
    cl = np.array(nacl.get_chemical_symbols()) == "Cl"
    center = int(np.argmin(np.linalg.norm(nacl.positions - nacl.positions.mean(axis=0), axis=1)
                           + 100 * cl))
    (c, verts, tri, vol), = coordination_polyhedra(nacl.positions, [center], 3.0, cl)
    assert len(verts) == 6 and len(tri) == 8 and vol == pytest.approx(4 / 3 * 2.82 ** 3, rel=1e-3)


def test_mesh_modifiers_and_povray():
    from snow.gui.core import Frame
    from snow.gui.core import modifiers as M
    from snow.gui.core.povray import PovCamera, PovOptions, PovScene, scene_text
    a = Icosahedron("Cu", 3)
    f = Frame(np.array(a.get_chemical_symbols()), a.positions)
    out = M.SurfaceMeshModifier().apply(f, None)
    assert out.attributes["Sphericity"] > 0.9 and "surface" in out.meshes
    out = M.CoordinationPolyhedra(centers="Index == 0", cutoff=3.0).apply(out, None)
    assert out.attributes["Polyhedra"] == 1 and len(out.meshes["polyhedra"].faces) == 20     # icosahedron
    n = out.n_atoms
    scene = PovScene(out.positions, np.ones(n), np.full((n, 3), 0.5), np.ones(n, bool),
                     meshes=list(out.meshes.values()), arrows=[(np.zeros(3), np.ones(3), "#ff0000", 0.1)])
    text = scene_text(scene, PovCamera(np.array([0, 0, 40.0]), np.zeros(3), np.array([0, 1.0, 0])), PovOptions())
    assert text.count("triangle {") == len(out.meshes["surface"].faces) + 20 and "cone {" in text


def test_annotations_resolve_and_project():
    from snow.gui.core import Frame
    from snow.gui.core.annotations import project, resolve
    from snow.gui.core.povray import PovCamera
    f = Frame(np.array(["Cu", "Au"]), np.array([[0, 0, 0], [3.0, 0, 0]]),
              properties={"CN": np.array([1, 1])}, attributes={"Energy (eV)": -1.5})
    items = resolve([{"type": "text", "text": "E = {Energy (eV):.1f}"},
                     {"type": "labels", "expression": "Element == \"Au\"", "template": "{Element}{Index} {CN}"},
                     {"type": "arrow", "start": 0, "end": 1},
                     {"type": "arrow", "start": 0, "end": 7}], f)                 # missing atom: skipped
    assert items["texts"][0][2] == "E = -1.5" and items["labels"][0][1] == "Au1 1" and len(items["arrows"]) == 1
    cam = PovCamera(np.array([0, 0, 10.0]), np.zeros(3), np.array([0, 1.0, 0]), 30.0, True, 5.0)
    xy, depth = project(np.array([[0, 0, 0], [5.0, 5.0, 0]]), cam, 200, 100)
    assert np.allclose(xy[0], [100, 50]) and np.allclose(xy[1], [150, 0]) and np.all(depth > 0)
