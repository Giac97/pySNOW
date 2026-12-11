"""Tests of the Qt-independent core of the GUI (data model, readers, modifiers, pipeline)."""

import os
import subprocess
import sys

import numpy as np
import pytest

from snow.descriptors.saxs import iq_from_dist_mat
from snow.descriptors.steinhardt import peratom_steinhardt
from snow.descriptors.utils import distance_matrix
from snow.gui.core.pipeline import Context
from snow.gui.core import REGISTRY, Frame, Pipeline, expressions, modifiers as M, open_source, write_frame_xyz
from snow.io import read_order_lammps_dump, read_xyz_movie, write_xyz_movie

ALLOY = "tutorial/tutorial_structures/Au52Rh19.xyz"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fcc(n=3, a=4.08):
    g = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    cells = np.array(np.meshgrid(range(n), range(n), range(n), indexing="ij")).reshape(3, -1).T
    return ((cells[:, None, :] + g[None]) * a).reshape(-1, 3)


def test_extxyz_lattice_and_properties(tmp_path):
    path = tmp_path / "s.xyz"
    path.write_text('2\nLattice="5 0 0 0 6 0 0 0 7" Properties=species:S:1:pos:R:3:charge:R:1:force:R:3 '
                    'pbc="T T F"\nAu 0 0 0 0.5 1 2 3\nPt 1 1 1 -0.5 4 5 6\n')
    frame = open_source(str(path)).get_frame(0)
    assert np.allclose(np.diag(frame.box), [5, 6, 7])
    assert frame.pbc == (True, True, False)
    assert np.allclose(frame.properties["charge"], [0.5, -0.5])
    assert frame.properties["force"].shape == (2, 3)


def test_xyz_movie_matches_snow_reader(tmp_path):
    path = str(tmp_path / "movie.xyz")
    rng = np.random.default_rng(0)
    coords = [rng.random((5, 3)) * 10 for _ in range(4)]
    write_xyz_movie(path, [["Cu"] * 5] * 4, coords)
    source = open_source(path)
    assert source.n_frames == 4
    els, ref = read_xyz_movie(path)
    for i in range(4):
        assert np.allclose(source.get_frame(i).positions, ref[i])


def test_lammps_dump_reader():
    path = "tutorial/tutorial_structures/example.dump"
    source = open_source(path)
    species, movie = read_order_lammps_dump(path)
    assert source.n_frames == len(movie)
    frame = source.get_frame(len(movie) - 1)
    assert np.allclose(frame.positions, movie[-1])
    assert frame.pbc == (False, False, False)  # 'ff ff ff' boundaries


def test_write_and_read_back_properties(tmp_path):
    frame, _ = Pipeline(open_source(ALLOY), [M.CoordinationNumber(cutoff=3.0)]).evaluate(0)
    path = str(tmp_path / "out.xyz")
    write_frame_xyz(path, frame)
    back = open_source(path).get_frame(0)
    assert np.array_equal(back.elements, frame.elements)
    assert np.allclose(back.properties["CN"], frame.properties["CN"])


def test_expressions():
    frame = Frame(["Au", "Pt", "Au"], [[0, 0, 0], [1, 0, 0], [2, 0, 0]], properties={"CNA pattern": np.array([1, 2, 3])})
    assert expressions.evaluate(frame, 'Element == "Au" and X > 1').tolist() == [False, False, True]
    assert expressions.evaluate(frame, "0 < X < 2 or not CNA_pattern != 1").tolist() == [True, True, False]
    assert np.allclose(expressions.evaluate(frame, "sqrt(X**2) + 1"), [1, 2, 3])
    with pytest.raises(NameError):
        expressions.evaluate(frame, "unknown > 1")


@pytest.mark.parametrize("name", list(REGISTRY))
def test_every_modifier_runs(name):
    if name == "ColorCoding":
        pytest.importorskip("matplotlib")
    params = {
        "ColorCoding": dict(property="CN"),
        "PropertyHistogram": dict(property="CN"),
        "ExpressionSelection": dict(expression="CN < 12"),
        "AssignElements": dict(mapping="Au=Ag"),
    }.get(name, {})
    mod = REGISTRY[name](**params)
    if "cutoff" in mod.values and mod.param("cutoff").suggest:
        mod.values["cutoff"] = 3.1
    mods = [M.CoordinationNumber(cutoff=3.1), M.ExpressionSelection(expression="CN < 12"), mod]
    if name == "PtORRActivity":
        mods.insert(0, M.AssignElements(mapping="Au=Pt, Rh=Pt"))
    frame, statuses = Pipeline(open_source(ALLOY), mods).evaluate(0)
    if name == "Replicate":   # the test cluster has no cell
        assert not statuses[-1].ok and "cell" in statuses[-1].message
        return
    if REGISTRY[name].category == "Porous":   # frameworks need a periodic cell (tested in test_porous.py)
        assert not statuses[-1].ok and "periodic" in statuses[-1].message
        return
    if name == "StructureMapLabels":   # needs a labels file written by the structure map panel
        assert not statuses[-1].ok and "Labels file" in statuses[-1].message
        return
    if REGISTRY[name].category == "Electronic":   # need volumetric data (tested in test_electronic.py)
        assert not statuses[-1].ok and "volumetric" in statuses[-1].message
        return
    if name == "VibrationalDOS":   # the test file is a single structure
        assert not statuses[-1].ok and "trajectory" in statuses[-1].message
        return
    assert all(s.ok for s in statuses), [s.message for s in statuses]


def test_cache_reuses_upstream_results():
    pipeline = Pipeline(open_source(ALLOY), [M.CoordinationNumber(cutoff=3.1), M.Rotate(angle=30)])
    _, _, steps1 = pipeline.evaluate(0, intermediate=True)
    pipeline.modifiers[1].values["angle"] = 60
    _, _, steps2 = pipeline.evaluate(0, intermediate=True)
    assert steps2[1] is steps1[1]          # coordination not recomputed
    assert steps2[2] is not steps1[2]      # rotation recomputed
    pipeline.modifiers[1].enabled = False
    out, statuses = pipeline.evaluate(0)
    assert np.allclose(out.positions, steps1[0].positions) and statuses[1].message == "disabled"


def test_errors_do_not_break_pipeline():
    pipeline = Pipeline(open_source(ALLOY), [M.ExpressionSelection(expression="nonsense > 1"),
                                             M.CoordinationNumber(cutoff=3.1)])
    out, statuses = pipeline.evaluate(0)
    assert not statuses[0].ok and statuses[1].ok and "CN" in out.properties


def test_pipeline_json_roundtrip(tmp_path):
    pipeline = Pipeline(open_source(ALLOY), [M.CoordinationNumber(cutoff=2.9), M.Steinhardt(degrees="6")])
    pipeline.modifiers[1].enabled = False
    path = str(tmp_path / "p.json")
    pipeline.save(path)
    loaded = Pipeline.load(path)
    assert [m.to_dict() for m in loaded.modifiers] == [m.to_dict() for m in pipeline.modifiers]
    assert loaded.source.path == pipeline.source.path


def test_exported_script_reproduces_results(tmp_path):
    mods = [M.CoordinationNumber(cutoff=3.1), M.GeneralizedCoordination(cutoff=3.1, surface_cn=12),
            M.ShapeDescriptors(), M.ExpressionSelection(expression="CN < 9"),
            M.AddAdsorbates(molecule="OH", sites="bridge", cutoff=3.1, coverage=0.5, seed=2)]
    pipeline = Pipeline(open_source(ALLOY), mods)
    frame, _ = pipeline.evaluate(0)
    script = tmp_path / "analysis.py"
    script.write_text(pipeline.to_script() + "\nimport json\nprint('RESULT', json.dumps({k: float(np.real(v)) "
                      "for k, v in results[-1]['attrs'].items()}))\n")
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""))
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, env=env, cwd=tmp_path)
    assert out.returncode == 0, out.stderr
    import json
    attrs = json.loads(out.stdout.split("RESULT", 1)[1])
    assert attrs["Mean CN"] == pytest.approx(frame.attributes["Mean CN"])
    assert attrs["Selected atoms"] == frame.attributes["Selected atoms"]
    assert attrs["Gyration radius (Å)"] == pytest.approx(frame.attributes["Gyration radius (Å)"])
    assert attrs["Adsorbed molecules"] == frame.attributes["Adsorbed molecules"] > 0


def test_saxs_modifier_matches_debye_formula():
    frame = open_source("test/AlAu_ih13.xyz").get_frame(0)
    mod = M.SAXS(q_min=0.5, q_max=4.0, n_q=8, bin_width=0.0005)
    out = mod.apply(frame, Context())
    table = out.tables["SAXS"]
    dist = distance_matrix(frame.positions)
    ref = [iq_from_dist_mat(list(frame.elements), q, dist) for q in table.x]
    assert np.allclose(table.columns["I(q)"], ref, rtol=1e-3)


def test_steinhardt_periodic_fcc():
    pos = fcc(4)
    for box in (np.array([16.32] * 3), np.eye(3) * 16.32):
        q = peratom_steinhardt(pos, [4, 6], 3.3, pbc=True, box=box)
        assert np.allclose(q[0], 0.19094, atol=1e-4) and np.allclose(q[1], 0.57452, atol=1e-4)


def test_delete_selected_slices_properties():
    pipeline = Pipeline(open_source(ALLOY), [M.CoordinationNumber(cutoff=3.1),
                                             M.ExpressionSelection(expression='Element == "Rh"'), M.DeleteSelected()])
    out, _ = pipeline.evaluate(0)
    assert set(out.elements) == {"Au"} and len(out.properties["CN"]) == out.n_atoms == 52


def test_pbc_transform_respects_non_periodic_directions():
    pos = np.array([[0.5, 0.5, -3.0], [9.8, 0.5, 2.0], [5.0, 5.0, 14.0]])
    frame = Frame(["Pt"] * 3, pos, box=np.diag([10.0, 10.0, 12.0]), pbc=(True, True, False))
    coords, box, offset = frame.pbc_transform(True)
    assert np.all(coords >= 0) and np.all(coords < box)
    assert box[2] > 17.0 + 2 * 10                      # z is not periodic: vacuum added beyond the atoms
    assert np.allclose(np.mod(coords + offset - pos, [10, 10, 1e9]) % 10, 0, atol=1e-9)
    assert np.allclose(coords[:, 2] + offset[2], pos[:, 2])
