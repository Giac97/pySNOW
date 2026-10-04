"""Replication, substitutional alloys, interstitial sites, rattling and molecules."""

import os
from collections import Counter

import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from snow.build import modify
from snow.build.molecule import read_sdf
from snow.gui.core import Frame, Pipeline, modifiers as M


def lattice(basis, n, a):
    cells = np.array(np.meshgrid(*[range(n)] * 3, indexing="ij")).reshape(3, -1).T
    return ((cells[:, None] + np.array(basis)[None]) * a).reshape(-1, 3), np.eye(3) * n * a


FCC = [[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]


def test_fcc_interstitial_sites():
    pos, cell = lattice(FCC, 2, 4.08)
    sites = modify.interstitial_sites(pos, cell, (True, True, True))
    kinds = Counter(sites["kind"])
    assert kinds == {"tetrahedral": 64, "octahedral": 32}          # 8 + 4 per conventional cell
    kind = np.array(sites["kind"])
    assert np.allclose(sites["radius"][kind == "tetrahedral"], 4.08 * np.sqrt(3) / 4)
    assert np.allclose(sites["radius"][kind == "octahedral"], 4.08 / 2)


def test_bcc_tetrahedral_sites():
    pos, cell = lattice([[0, 0, 0], [.5, .5, .5]], 3, 2.87)
    sites = modify.interstitial_sites(pos, cell, (True, True, True))
    assert Counter(sites["kind"]) == {"tetrahedral": 12 * 27} and np.allclose(sites["radius"], 2.87 * np.sqrt(5) / 4)


def test_cluster_sites_are_inside():
    from snow.build.icosahedra import Shell, build_icosahedron, mackay_path
    _, pos = build_icosahedron([Shell(h, k, "Au", 2.88) for h, k in mackay_path(4)])
    sites = modify.interstitial_sites(pos)
    assert len(sites["positions"]) > 100
    assert np.linalg.norm(sites["positions"], axis=1).max() < np.linalg.norm(pos, axis=1).max()


def test_insert_substitute_replicate_rattle():
    pos, cell = lattice(FCC, 2, 4.08)
    sites = modify.interstitial_sites(pos, cell, (True, True, True))
    octa = sites["positions"][np.array(sites["kind"]) == "octahedral"]
    el, new_pos, chosen = modify.insert_interstitials(["Pd"] * 32, pos, octa, "H", 8, seed=0, min_separation=2.5)
    assert len(el) == 40 and pdist(new_pos[32:]).min() >= 2.5 and cdist(new_pos[32:], pos).min() == pytest.approx(2.04)
    with pytest.raises(ValueError):
        modify.insert_interstitials(["Pd"] * 32, pos, octa, "H", 100, min_separation=2.5)
    new, sub = modify.random_substitution(["Pd"] * 32, {"Ag": 0.25, "Au": 0.125}, seed=1)
    assert Counter(new.tolist()) == {"Pd": 20, "Ag": 8, "Au": 4} and sub.sum() == 12
    new2, _ = modify.random_substitution(["Pd"] * 32, {"Ag": 0.25, "Au": 0.125}, seed=1)
    assert np.array_equal(new, new2)                                           # reproducible
    with pytest.raises(ValueError):
        modify.random_substitution(["Pd"] * 4, {"Ag": 0.7, "Au": 0.5})
    el, rep, rcell, index = modify.replicate(["Pd"] * 32, pos, cell, (2, 1, 3))
    assert len(el) == 192 and np.allclose(np.diag(rcell), [16.32, 8.16, 24.48]) and index.max() == 31
    assert pdist(rep).min() == pytest.approx(4.08 / np.sqrt(2))
    moved = modify.rattle(pos, 0.1, seed=0, mask=np.arange(32) < 16)
    assert np.allclose(moved[16:], pos[16:]) and not np.allclose(moved[:16], pos[:16])


def test_modifiers_in_pipeline():
    pos, cell = lattice(FCC, 2, 4.08)

    class Src:
        path, n_frames = "mem", 1

        def get_frame(self, i):
            return Frame(["Pd"] * 32, pos, box=cell, pbc=(True, True, True))

        def script_lines(self):
            return ["elements_list, coords_list = [], []"]
    pipeline = Pipeline(Src(), [M.Replicate(nx=1, ny=1, nz=2),
                                M.SubstitutionalAlloy(substitutions="Ag:25%", host="Pd", seed=3),
                                M.InterstitialSites(action="insert atoms", kind="octahedral", element="H", number=4,
                                                    pbc=True, min_separation=2.5),
                                M.Rattle(stdev=0.02)])
    frame, statuses = pipeline.evaluate(0)
    assert all(s.ok for s in statuses), [s.message for s in statuses]
    assert Counter(frame.elements.tolist()) == {"Pd": 48, "Ag": 16, "H": 4}
    assert frame.properties["Interstitial"].sum() == 4 and len(frame.properties["Substituted"]) == 68
    assert frame.attributes["octahedral sites"] == 64
    script = pipeline.to_script()
    compile(script, "script.py", "exec")


SDF_V2000 = """2519
  -OEChem-

  3  2  0     0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.1173 O   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000    0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
    0.0000   -0.7572   -0.4692 H   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0  0  0  0
  1  3  1  0  0  0  0
M  END
$$$$
"""


def test_read_sdf():
    elements, coords = read_sdf(SDF_V2000)
    assert elements == ["O", "H", "H"] and coords.shape == (3, 3)
    assert np.linalg.norm(coords[1] - coords[0]) == pytest.approx(0.9572, abs=1e-3)


def test_smiles_with_rdkit():
    pytest.importorskip("rdkit")
    from snow.build.molecule import from_smiles
    elements, coords, info = from_smiles("CCO", method="rdkit")
    assert Counter(elements) == {"C": 2, "O": 1, "H": 6} and info["formula"] == "C2H6O"
    assert np.allclose(coords.mean(axis=0), 0, atol=1e-8) and pdist(coords).min() > 0.9
    with pytest.raises(ValueError):
        from_smiles("C1CC(", method="rdkit")


@pytest.mark.skipif(not os.environ.get("SNOW_ONLINE_TESTS"), reason="set SNOW_ONLINE_TESTS=1 to query PubChem")
def test_pubchem():
    from snow.build.molecule import from_pubchem
    elements, coords, info = from_pubchem("2244")
    assert len(elements) == 21 and info["formula"] == "C9H8O4"
    assert from_pubchem("c1ccccc1", "smiles")[2]["cid"] == "241"
