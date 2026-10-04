"""Structure comparison, slicing/transparency modifiers, POV-Ray materials and the ASE task scripts (NEB,
vibrations, adsorption) run with EMT."""

import json
import subprocess
import sys

import numpy as np
import pytest

from snow.gui.core import Frame, compare
from snow.gui.core import modifiers as M
from snow.gui.core.pipeline import Context

ase = pytest.importorskip("ase")
from ase.build import add_adsorbate, fcc100, fcc111  # noqa: E402
from ase.cluster import Decahedron, Icosahedron  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


def frame_of(atoms, box=True):
    return Frame(np.array(atoms.get_chemical_symbols()), atoms.positions.copy(),
                 box=atoms.cell.array.copy() if box else None, pbc=tuple(atoms.pbc))


# --- comparison --------------------------------------------------------------------------------

@pytest.mark.parametrize("size", [3, 4])
def test_match_recovers_rotation_and_permutation(size):
    a = Icosahedron("Cu", size)
    el = np.array(a.get_chemical_symbols())
    el[::3] = "Au"
    rng = np.random.default_rng(size)
    perm = rng.permutation(len(a))
    R = Rotation.random(random_state=size).as_matrix()
    B = (a.positions @ R.T + [1, 2, 3])[perm] + rng.normal(0, 0.01, a.positions.shape)
    m = compare.match(a.positions, B, el, el[perm], permute=True)
    assert m.rmsd < 0.03
    assert np.array_equal(el[perm][m.permutation], el)
    # without matching the atoms the same structure is far away
    with pytest.raises(ValueError, match="different order"):
        compare.match(a.positions, B, el, el[perm])


def test_rmsd_alignment_only():
    a = Decahedron("Pt", 3, 2, 0)
    R = Rotation.from_euler("xyz", [20, 30, 40], degrees=True).as_matrix()
    el = a.get_chemical_symbols()
    assert compare.match(a.positions, a.positions @ R.T + 5, el).rmsd < 1e-8
    assert compare.match(a.positions, a.positions @ R.T + 5, el, align=False).rmsd > 1


def test_fingerprints_motifs_and_isomers():
    ico, deca = Icosahedron("Cu", 3), Decahedron("Cu", 3, 2, 0)
    f_ico = compare.fingerprint(ico.get_chemical_symbols(), ico.positions)
    rot = ico.positions @ Rotation.random(random_state=1).as_matrix().T
    assert compare.fingerprint_distance(f_ico, compare.fingerprint(ico.get_chemical_symbols(), rot[::-1])) < 1e-9
    f_deca = compare.fingerprint(deca.get_chemical_symbols(), deca.positions)
    assert compare.fingerprint_distance(f_ico, f_deca) > 0.1
    assert compare.motif(ico.positions, 3.0) == "icosahedral"
    assert compare.motif(deca.positions, 3.0) == "decahedral"
    rng = np.random.default_rng(0)
    frames = [(ico.get_chemical_symbols(), ico.positions + rng.normal(0, 0.02, ico.positions.shape))
              for _ in range(3)] + [(deca.get_chemical_symbols(), deca.positions)] * 2
    groups = compare.find_isomers(frames, [10, 11, 12, 13, 14], energies=[3.0, 1.0, 2.0, 0.5, 0.7], cutoff=3.0)
    assert [(g.representative, sorted(g.frames), g.motif) for g in groups] == [
        (13, [13, 14], "decahedral"), (11, [10, 11, 12], "icosahedral")]


def test_rmsd_modifier():
    from snow.gui.core.io import MemorySource
    a = Icosahedron("Cu", 3)
    f0 = frame_of(a, box=False)
    f1 = f0.copy()
    f1.positions = f0.positions @ Rotation.random(random_state=3).as_matrix().T
    f1.positions[0] += [0.3, 0, 0]
    source = MemorySource([f0, f1], "mem.xyz")
    out = M.RMSDToReference(reference=0).apply(f1, Context(source, 1))
    disp = out.properties["Displacement (Å)"]
    assert out.attributes["RMSD (Å)"] == pytest.approx(np.sqrt(np.mean(disp ** 2)))
    assert np.argmax(disp) == 0 and disp[0] > 0.25


# --- slicing and transparency ------------------------------------------------------------------

def test_slice_modes():
    slab = fcc100("Cu", (2, 2, 6), vacuum=5.0)
    f = frame_of(slab)
    z = f.positions[:, 2]
    middle = 0.5 * (z.min() + z.max())
    out = M.Slice(normal="0 0 1", action="delete").apply(f, None)          # keep below the centre
    assert out.n_atoms == int(np.sum(z <= middle + 1e-9)) and out.positions[:, 2].max() <= middle + 1e-9
    slab_out = M.Slice(normal="0 0 1", width=2.0, action="select").apply(f, None)
    sel = slab_out.properties["Selection"].astype(bool)
    assert np.all(np.abs(z[~sel] - middle) <= 1.0) and np.all(np.abs(z[sel] - middle) > 1.0)
    ghost = M.Slice(normal="0 0 1", action="make transparent", transparency=0.7, invert=True).apply(f, None)
    t = ghost.properties["Transparency"]
    assert np.all(t[z < middle - 1e-6] == 0.7) and np.all(t[z > middle + 1e-6] == 0)
    # Miller indices of the cell: (001) of this cell is along z
    miller = M.Slice(normal="0 0 1", miller=True, action="select").apply(f, None)
    assert np.array_equal(miller.properties["Selection"], M.Slice(normal="0 0 1", action="select")
                          .apply(f, None).properties["Selection"])
    with pytest.raises(ValueError, match="cell"):
        M.Slice(miller=True).apply(Frame(f.elements, f.positions), None)


def test_transparency_modifier_and_povray():
    from snow.gui.core.povray import PovCamera, PovOptions, PovScene, scene_text
    a = Icosahedron("Cu", 2)
    f = frame_of(a, box=False)
    out = M.Transparency(expression="Index < 3", transparency=0.6).apply(f, None)
    assert out.properties["Transparency"].tolist()[:4] == [0.6, 0.6, 0.6, 0.0]
    n = out.n_atoms
    scene = PovScene(out.positions, np.ones(n), np.full((n, 3), 0.5), np.ones(n, bool),
                     transparency=out.properties["Transparency"], materials=["Glass"] + ["Default"] * (n - 1))
    text = scene_text(scene, PovCamera(np.array([0, 0, 30.0]), np.zeros(3), np.array([0, 1.0, 0])), PovOptions())
    assert "#declare F_GLASS" in text and text.count("interior { ior") == 1    # only the macro
    assert sum(line.startswith("G(") for line in text.splitlines()) == 1
    assert sum("rgbt<" in line for line in text.splitlines() if line.startswith(("A(", "G("))) == 3
    with pytest.raises(ValueError, match="Unknown material"):
        scene.materials = ["Wood"] * n
        scene_text(scene, PovCamera(np.array([0, 0, 30.0]), np.zeros(3), np.array([0, 1.0, 0])), PovOptions())


# --- ASE tasks -----------------------------------------------------------------------------------

def emt():
    from snow.gui.core import ase_run
    calc = ase_run.default_values()["Calculator"]
    calc["calculator"] = "EMT (ASE)"
    return calc


def write_xyz(path, frame):
    from snow.gui.core.gpaw_input import structure_xyz
    from snow.gui.core.qe import StructureOptions
    path.write_text(structure_xyz(frame, StructureOptions()))


def run_script(directory, script, log):
    with open(directory / log, "w") as out:
        subprocess.run([sys.executable, "-u", script], cwd=directory, stdout=out, stderr=subprocess.STDOUT,
                       timeout=600, check=True)


def test_neb_with_emt(tmp_path):
    from snow.gui.core import ase_tasks as T
    s1 = fcc100("Cu", (2, 2, 3), vacuum=5.0)
    add_adsorbate(s1, "Au", 1.7, "hollow")
    s2 = s1.copy()
    s2.positions[-1, 0] += s1.cell[0, 0] / 2
    fixed = np.flatnonzero(s1.positions[:, 2] < s1.positions[:, 2].min() + 0.5).tolist()
    values = {f.name: f.default for f in T.NEB_FIELDS}
    values.update(images=3, steps=200, fmax=0.05)
    (tmp_path / "neb.py").write_text(T.neb_script(frame_of(s1), frame_of(s2), emt(), values, fixed=fixed))
    write_xyz(tmp_path / "initial.xyz", frame_of(s1))
    write_xyz(tmp_path / "final.xyz", frame_of(s2))
    run_script(tmp_path, "neb.py", "neb_band.log")
    out = T.read_neb(str(tmp_path / "neb_band.extxyz"))
    assert out.status == "done" and len(out.steps) == 5
    s, e = out.series["NEB energy E - E0 (eV) vs path (Å)"]
    assert s[0] == 0 and np.all(np.diff(s) > 0) and max(e) > 0.1 and abs(e[-1]) < 1e-3   # symmetric hop
    results = json.loads((tmp_path / "neb.json").read_text())
    assert results["saddle_image"] == 2 and results["barrier_forward"] == pytest.approx(max(e), abs=1e-6)
    with pytest.raises(ValueError, match="same atoms"):
        T.neb_script(frame_of(s1), frame_of(s2[:-1]), emt(), values)


def test_vibrations_with_emt(tmp_path):
    from snow.gui.core import ase_tasks as T
    a = Icosahedron("Cu", 2)          # 13 atoms: 39 modes, 6 of them rigid translations/rotations
    f = frame_of(a, box=False)
    values = {f_.name: f_.default for f_ in T.VIB_FIELDS}
    values.update(fmax=0.001)
    (tmp_path / "vib.py").write_text(T.vib_script(f, emt(), values))
    write_xyz(tmp_path / "structure.xyz", f)
    run_script(tmp_path, "vib.py", "vib.log")
    res = T.load_results(str(tmp_path / "vib.json"))
    freqs = np.sort(np.abs(res["frequencies_cm"]))
    assert len(freqs) == 39 and np.all(freqs[:6] < 15) and freqs[6] > 40       # rigid modes near zero
    elements, positions, vec = T.mode_frames(res, 20, amplitude=0.3, n_frames=8)
    assert len(positions) == 8 and np.abs(vec).max() == pytest.approx(1.0)
    assert np.allclose(positions[2] - positions[0], 0.3 * vec)


def test_unique_adsorption_sites():
    from snow.gui.core import ase_tasks as T
    kinds111 = ["atop", "bridge", "three-hollow"]
    for size in ((3, 3, 4), (4, 4, 4)):
        sites = T.unique_sites(frame_of(fcc111("Cu", size, vacuum=7.0)), kinds111, 3.0, 12, "+z", pbc=True)
        assert sorted(s.type for s in sites) == ["atop", "bridge", "three-hollow", "three-hollow"]   # fcc + hcp
    sites = T.unique_sites(frame_of(fcc100("Cu", (3, 3, 4), vacuum=7.0)), ["atop", "bridge", "four-hollow"], 3.0, 12,
                           "+z", pbc=True)
    assert sorted(s.type for s in sites) == ["atop", "bridge", "four-hollow"]
    assert all(np.allclose(s.direction, [0, 0, 1]) for s in sites)


def test_four_hollow_sites_are_real_hollows():
    from snow.catalysis.add_molecule import surface_sites
    from snow.gui.core.geometry import minimum_image
    from ase.cluster import Octahedron
    slab = fcc100("Cu", (3, 3, 4), vacuum=7.0)
    f = frame_of(slab)
    coords, box, offset = f.pbc_transform(True)
    sites, dirs = surface_sites(coords, 3.0, 12, "four-hollow", pbc=True, box=box)
    assert len(sites) == 18 and np.sum(dirs[:, 2] > 0.5) == 9         # 3x3 hollows on each surface
    for site in sites + offset:
        d = np.sort(np.linalg.norm(minimum_image(f.positions - site, f.box, f.pbc), axis=1))[:4]
        assert d.max() / d.min() < 1.01
    f111 = frame_of(fcc111("Cu", (3, 3, 4), vacuum=7.0))
    coords, box, _ = f111.pbc_transform(True)
    sites, _ = surface_sites(coords, 3.0, 12, "four-hollow", pbc=True, box=box)
    assert len(sites) == 0                    # no square sites on periodic (111) (a finite slab has side walls)
    octa = Octahedron("Cu", 6, 2)                                      # six (100) facets with 2x2 hollows
    assert len(surface_sites(octa.positions, 3.0, 12, "four-hollow")[0]) == 24


def test_cnap_library(tmp_path):
    from snow.descriptors.cna import cnap_peratom, parse_pattern, pattern_string
    from snow.descriptors.cnap_library import CNAPLibrary
    a = Icosahedron("Cu", 3)
    ids, keys = cnap_peratom(a.positions, 3.0, return_keys=True)
    assert pattern_string(keys[0]) == "12[5,5,5]" and ids[0] == 5
    assert parse_pattern("2[5,5,5] 10[4,2,2]") == parse_pattern("10[4, 2, 2]  2[5,5,5]")
    # remove one surface atom: some neighbours get new environments
    pos = np.delete(a.positions, np.argmax(np.linalg.norm(a.positions, axis=1)), axis=0)
    ids, keys = cnap_peratom(pos, 3.0, return_keys=True)
    unknown = sorted({pattern_string(k) for i, k in zip(ids, keys) if i == 0})
    assert unknown
    lib = CNAPLibrary(str(tmp_path / "lib.json"))
    pid = lib.add(unknown[0], "vacancy neighbour")
    assert pid == 101 and lib.find(unknown[0]) == 101
    with pytest.raises(ValueError, match="already named"):
        lib.add(unknown[0], "again")
    with pytest.raises(ValueError, match="built-in"):
        lib.add("12[4,2,1]", "fcc")
    again = CNAPLibrary(str(tmp_path / "lib.json"))           # stored on disk
    ids2 = cnap_peratom(pos, 3.0, extra=again.extra())
    named = [pattern_string(k) == unknown[0] for k in keys]
    assert np.all(ids2[named] == 101) and np.array_equal(ids2[~np.array(named)], ids[~np.array(named)])
    assert again.add(unknown[-1], "other") == 102 if len(unknown) > 1 else True


def test_cna_modifier_uses_library(tmp_path, monkeypatch):
    monkeypatch.setenv("SNOW_CNAP_LIBRARY", str(tmp_path / "lib.json"))
    from snow.descriptors.cnap_library import CNAPLibrary
    a = Icosahedron("Cu", 3)
    pos = np.delete(a.positions, np.argmax(np.linalg.norm(a.positions, axis=1)), axis=0)
    f = Frame(np.array(["Cu"] * len(pos)), pos)
    mod = M.CommonNeighbourAnalysis(cutoff=3.0)
    out = mod.apply(f, None)
    env = out.properties["CNA environment"]
    unknown = env[out.properties["CNA pattern"] == 0][0]
    key_before = mod.state_key()
    CNAPLibrary().add(unknown, "my site")
    assert mod.state_key() != key_before                      # cached results are not reused
    out = mod.apply(f, None)
    assert np.all(out.properties["CNA pattern"][env == unknown] == 101)
    assert any("101: my site" in t for t in out.tables["CNA patterns"].x_ticklabels)
