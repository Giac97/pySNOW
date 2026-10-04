"""Porous materials: CIF reading (symmetry, disorder), pore analysis, building blocks, GCMC, database helpers and
the GUI modifiers, on small synthetic structures."""

import json

import numpy as np
import pytest

from snow.porous import building_blocks, cif, databases, gcmc, pores

ROCKSALT = """data_NaCl
_symmetry_space_group_name_H-M 'F m -3 m'
_symmetry_Int_Tables_number 225
_cell_length_a 5.64(1)
_cell_length_b 5.64
_cell_length_c 5.64
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
loop_
_symmetry_equiv_pos_as_xyz
x,y,z
x,y+1/2,z+1/2
x+1/2,y,z+1/2
x+1/2,y+1/2,z
-x,-y,-z
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_occupancy
Na1 Na+ 0 0 0 1
Cl1 Cl- 0.5 0.5 0.5 1
O1 O 0.25 0.25 0.25 0.3
"""


def toy_pcu(a=8.0, water=True):
    """Zn nodes on a cubic lattice joined by O-C-C-O linkers along x, y, z (a pcu net), optionally with a free
    water molecule in the pore."""
    el, pos = ["Zn"], [[0.0, 0.0, 0.0]]
    for axis in range(3):
        for name, x in (("O", 2.0), ("C", 3.3), ("C", 4.7), ("O", 6.0)):
            p = [0.0, 0.0, 0.0]
            p[axis] = x * a / 8.0
            el.append(name)
            pos.append(p)
    if water:
        c = np.array([a / 2, a / 2, a / 2])
        el += ["O", "H", "H"]
        pos += [c, c + [0.96, 0, 0], c + [-0.24, 0.93, 0]]
    return np.array(el), np.array(pos, float), np.eye(3) * a


def test_cif_symmetry_and_disorder(tmp_path):
    c = cif.read_cif(ROCKSALT)
    assert c.spacegroup == "F m -3 m" and c.spacegroup_number == 225
    assert sorted(c.elements.tolist()) == ["Cl"] * 4 + ["Na"] * 4      # partial O dropped, duplicates merged
    assert c.warnings and "partial" in c.warnings[0]
    assert abs(c.volume - 5.64 ** 3) < 1e-6
    every = cif.read_cif(ROCKSALT, occupancy="all")
    assert (every.elements == "O").sum() == 5            # 4 centring images + the inversion image
    path = tmp_path / "out.cif"
    cif.write_cif(path, c.elements, c.positions, c.cell, charges=np.arange(8) * 0.1)
    back = cif.read_cif(str(path))
    assert len(back.elements) == 8 and np.allclose(back.charges, np.arange(8) * 0.1)
    assert np.allclose(back.cell, c.cell, atol=1e-5)


def test_parse_symop_and_cell():
    rot, tr = cif.parse_symop("-x+1/2, y-z, 0.25+z")
    assert np.allclose(rot, [[-1, 0, 0], [0, 1, -1], [0, 0, 1]]) and np.allclose(tr, [0.5, 0, 0.25])
    m = cif.cell_matrix(3, 4, 5, 90, 90, 120)
    assert np.allclose(np.linalg.norm(m, axis=1), [3, 4, 5])
    assert cif.element_of("C12A") == "C" and cif.element_of("Cu1", "Cu2+") == "Cu" and cif.element_of("OW") == "O"


def test_pores_single_atom():
    a = 10.0
    el, pos, cell = np.array(["Ar"]), np.zeros((1, 3)), np.eye(3) * a
    res = pores.analyse(el, pos, cell, probe=1.0, spacing=0.25, asa_samples=200)
    r = pores.radius("Ar")
    assert abs(res.lcd - 2 * (np.sqrt(3) * a / 2 - r)) < 0.05
    assert abs(res.void_fraction - (1 - 4 / 3 * np.pi * r ** 3 / a ** 3)) < 0.01
    assert res.channels and max(d for _, d, _ in res.channels) == 3
    assert -0.6 < res.pld - 2 * (a / np.sqrt(2) - r) < 0.05     # bottleneck: the square window of four images
    assert abs(res.asa - 4 * np.pi * (r + 1.0) ** 2) / (4 * np.pi * (r + 1.0) ** 2) < 0.05
    s = pores.summary(res, el)
    assert s["Channel dimensionality"] == 3 and s["ASA (m²/g)"] > 0
    x, dist, cum = pores.pore_size_distribution(res, n_samples=2000)
    assert len(x) and abs(cum[0] - 1) < 1e-9


def test_pores_closed_pocket():
    # a dense shell of atoms around the centre: the cavity does not percolate for a large probe
    a = 6.0
    pts = np.array([[i, j, k] for i in (0, 0.5) for j in (0, 0.5) for k in (0, 0.5)]) * a
    res = pores.analyse(np.array(["Xe"] * len(pts)), pts, np.eye(3) * a, probe=1.5, spacing=0.2, asa_samples=50)
    assert not res.channels


def test_building_blocks_toy_pcu():
    el, pos, cell = toy_pcu()
    dec = building_blocks.decompose(el, pos, cell)
    kinds = sorted(b["kind"] for b in dec.blocks)
    assert kinds.count("node") == 1 and kinds.count("linker") == 3
    assert dec.topology == "pcu"
    assert (dec.kind == "solvent").sum() == 3
    assert dec.blocks[dec.block[0]]["connections"] == 6
    mask = building_blocks.solvent_atoms(el, pos, cell)
    assert mask.sum() == 3 and mask[-3:].all()
    found = building_blocks.checks(el, pos, cell)
    assert any("solvent" in msg for _, msg, _ in found)
    assert building_blocks.formula(["H", "C", "O", "C"]) == "C2HO"


def test_gcmc_helpers_and_short_run(tmp_path):
    ads = gcmc.ADSORBATES["Ar"]
    assert abs(gcmc.fugacity_coefficient(1e3, 298, ads["tc"], ads["pc"], ads["omega"]) - 1) < 1e-3
    assert gcmc.fugacity_coefficient(100e5, 298, ads["tc"], ads["pc"], ads["omega"]) < 1
    assert gcmc.supercell_reps(np.eye(3) * 10, 12.8).tolist() == [3, 3, 3]
    el, pos, cell = toy_pcu(a=12.0, water=False)
    s = gcmc.GCMCSettings(adsorbate="Ar", pressures_bar=(1.0, 20.0), cycles=15, equilibration=5, cutoff=6.0,
                          grid_spacing=0.5, snapshot_every=5)
    out = gcmc.run(el, pos, cell, s, trajectory=str(tmp_path / "g.extxyz"), results=str(tmp_path / "gcmc.json"),
                   log=lambda m: None)
    assert len(out) == 2 and out[1]["molecules_per_cell"] >= out[0]["molecules_per_cell"] >= 0
    data = json.load(open(tmp_path / "gcmc.json"))
    assert data["pysnow_results"] == "isotherm" and len(data["isotherm"]) == 2
    live = gcmc.read_gcmc(str(tmp_path / "g.extxyz"))
    assert live.steps and "Isotherm (mol/kg vs bar)" in live.series
    gcmc.raspa_input(str(tmp_path / "raspa"), str(tmp_path / "g.extxyz"), "CO2")
    text = open(tmp_path / "raspa" / "simulation.input").read()
    assert "GenericMOFs" in text and "CO2" in text


def test_reference_isotherms(tmp_path):
    rec = {"source": "MOFX-DB", "name": "X", "isotherms": [
        {"adsorbates": [{"formula": "CH4"}], "temperature": 298.0, "pressureUnits": "bar", "adsorptionUnits": "mol/kg",
         "DOI": "d", "isotherm_data": [{"pressure": 5, "total_adsorption": 2.0}, {"pressure": 1, "total_adsorption": 1.0}]},
        {"adsorbates": [{"formula": "CH4"}], "temperature": 77.0, "pressureUnits": "bar", "adsorptionUnits": "mol/kg",
         "isotherm_data": [{"pressure": 1, "total_adsorption": 9}]},
        {"adsorbates": [{"formula": "Xe"}, {"formula": "Kr"}], "temperature": 298.0, "pressureUnits": "bar",
         "adsorptionUnits": "mol/kg", "isotherm_data": [{"pressure": 1, "total_adsorption": 9}]}]}
    refs = databases.reference_isotherms(rec, "CH4", 298)
    assert len(refs) == 1 and refs[0]["pressure_bar"] == [1, 5] and refs[0]["key"] == "mol_kg"
    path = tmp_path / "X.cif"
    path.write_text(ROCKSALT)
    with open(tmp_path / "X.ref.json", "w") as f:
        json.dump(rec, f)
    assert databases.reference(str(path))["name"] == "X"


def test_gui_modifiers_and_cif_source(tmp_path):
    pytest.importorskip("PySide6")
    from snow.gui.core import modifiers  # noqa: F401  (registers the modifiers)
    from snow.gui.core.frame import Frame
    from snow.gui.core.io import open_source, write_frame_cif
    from snow.gui.core.pipeline import REGISTRY, Context
    el, pos, cell = toy_pcu()
    frame = Frame(el, pos, box=cell, pbc=(True, True, True))
    out = REGISTRY["BuildingBlocks"]().apply(frame, Context())
    assert out.attributes["Topology"] == "pcu" and out.attributes["Solvent atoms"] == 3
    assert set(np.unique(out.properties["Block kind"])) == {0, 1, 3}
    out = REGISTRY["RemoveSolvent"]().apply(frame, Context())
    assert out.n_atoms == frame.n_atoms - 3
    out = REGISTRY["FrameworkChecks"]().apply(frame, Context())
    assert "Check errors" in out.attributes
    out = REGISTRY["PoreAnalysisModifier"](spacing=0.3, samples=50, show_channels=False).apply(frame, Context())
    assert out.attributes["LCD (Å)"] > 3 and "Pore size distribution" in out.tables
    path = tmp_path / "toy.cif"
    write_frame_cif(str(path), frame)
    src = open_source(str(path))
    assert src.fmt == "cif" and src.get_frame(0).n_atoms == frame.n_atoms and all(src.get_frame(0).pbc)
