import io

import numpy as np
import pytest

from snow.gui.core import Frame, qe


def slab():
    """Small periodic slab (x, y periodic, vacuum along z) with the bottom atom selected."""
    pos = np.array([[0, 0, 5], [1.4, 1.4, 5], [0, 1.4, 7], [1.4, 0, 7], [0.7, 0.7, 9]], float)
    return Frame(["Pd", "Pd", "Pd", "Pd", "O"], pos, box=np.diag([2.8, 2.8, 20.0]), pbc=(True, True, False),
                 properties={"Selection": np.array([1, 1, 0, 0, 0])})


def test_fortran_values():
    assert qe.fortran(True) == ".true." and qe.fortran(False) == ".false."
    assert qe.fortran(1e-8) == "1d-8" and qe.fortran(40.0) == "40.0" and qe.fortran(0.3) == "0.3"
    assert qe.fortran(3) == "3" and qe.fortran("scf") == "'scf'"


def test_monkhorst_pack_conventions():
    cell = np.diag([3.0, 4.0, 30.0])
    b = 2 * np.pi / np.array([3.0, 4.0, 30.0])
    assert qe.grid_from_spacing(cell, 0.2) == [int(np.ceil(x / 0.2)) for x in b]
    assert qe.grid_from_spacing(cell, 0.2, periodic=(True, True, False)) == [11, 8, 1]
    assert qe.grid_from_spacing(cell, 0.05, two_pi=False) == [7, 5, 1]
    assert qe.grid_from_density(cell, 3.5) == [int(np.ceil(3.5 * x)) for x in b]
    assert qe.grid_from_spacing(cell, 0.2, even=True) == [12, 8, 2]
    # pymatgen automatic_density: (kppra/nat * a b c)^(1/3) / a_i
    mult = (1000 / 4 * 3 * 4 * 30) ** (1 / 3)
    assert qe.grid_from_kppra(cell, 4, 1000) == [int(np.floor(max(mult / L, 1))) for L in (3, 4, 30)]


def test_density_matches_ase():
    ase = pytest.importorskip("ase")
    from ase.calculators.calculator import kptdensity2monkhorstpack
    atoms = ase.Atoms("Cu", cell=[[0, 1.8, 1.8], [1.8, 0, 1.8], [1.8, 1.8, 0]], pbc=True)
    for d in (2.0, 3.5, 6.0):
        assert qe.grid_from_density(atoms.cell[:], d) == list(kptdensity2monkhorstpack(atoms, d, even=False))


def test_namelists_follow_calculation():
    values = qe.default_values()
    sp = qe.species_from_elements(["Pd", "O"])
    text = qe.pw_input(slab(), values, sp, qe.StructureOptions(), qe.KPoints(mode="spacing", spacing=0.3))
    assert "&IONS" not in text and "&CELL" not in text and "nat = 5" in text and "ntyp = 2" in text
    assert "K_POINTS automatic\n  8 8 1  0 0 0" in text           # one k-point along the vacuum
    values["CONTROL"]["calculation"] = "vc-relax"
    values["SYSTEM"]["nspin"] = "2"
    sp[0].magnetization = 0.3
    text = qe.pw_input(slab(), values, sp, qe.StructureOptions(fix_selected=True), qe.KPoints(mode="gamma"),
                       extra={"SYSTEM": "nosym = .true."})
    assert "&IONS" in text and "&CELL" in text and "starting_magnetization(1) = 0.3" in text
    assert "nosym = .true." in text and text.endswith("K_POINTS gamma\n")
    assert sum(line.endswith("0 0 0") for line in text.splitlines() if line.startswith("  Pd")) == 2


def test_dynamics_must_match_calculation():
    values = qe.default_values()
    values["CONTROL"]["calculation"] = "relax"
    values["IONS"]["ion_dynamics"] = "langevin"      # left over from an MD
    assert qe.dynamics_corrections(values) == {("IONS", "ion_dynamics"): "bfgs"}
    with pytest.raises(ValueError, match="langevin"):
        qe.pw_input(slab(), values, qe.species_from_elements(["Pd", "O"]), qe.StructureOptions(), qe.KPoints())
    values["CONTROL"]["calculation"] = "vc-md"
    assert qe.dynamics_corrections(values) == {("IONS", "ion_dynamics"): "beeman", ("CELL", "cell_dynamics"): "pr"}
    values["CONTROL"]["calculation"] = "scf"         # IONS/CELL are not written
    assert qe.dynamics_corrections(values) == {}


def test_input_is_read_back_by_ase():
    pytest.importorskip("ase")
    from ase.io.espresso import read_espresso_in
    frame = slab()
    for units in ("angstrom", "crystal", "bohr"):
        text = qe.pw_input(frame, qe.default_values(), qe.species_from_elements(frame.elements),
                           qe.StructureOptions(positions_units=units, fix_selected=True), qe.KPoints())
        atoms = read_espresso_in(io.StringIO(text))
        assert atoms.get_chemical_symbols() == list(frame.elements)
        assert np.allclose(atoms.cell[:], frame.box, atol=1e-6)
        assert np.allclose(atoms.positions, frame.positions, atol=1e-6)
        assert sorted(atoms.constraints[0].get_indices().tolist()) == [0, 1]


def test_vacuum_box_for_isolated_systems():
    frame = Frame(["O", "O"], [[0, 0, 0], [0, 0, 1.2]])
    cell, pos, periodic = qe.build_cell(frame, qe.StructureOptions(cell_mode="vacuum", vacuum=5.0))
    assert np.allclose(np.diag(cell), [10, 10, 11.2]) and np.allclose(pos.min(axis=0), 5.0)
    assert periodic == (False, False, False)
    assert qe.KPoints(mode="density").resolve(cell, 2, periodic) == ("automatic", [1, 1, 1])


def test_find_pseudo(tmp_path):
    for name in ("Pd.pbe-nd-rrkjus.UPF", "P.pbe.UPF", "O_pbe.upf", "readme.txt"):
        (tmp_path / name).write_text("")
    assert qe.find_pseudo(str(tmp_path), "Pd") == "Pd.pbe-nd-rrkjus.UPF"
    assert qe.find_pseudo(str(tmp_path), "P") == "P.pbe.UPF"       # not the Pd file
    assert qe.find_pseudo(str(tmp_path), "O") == "O_pbe.upf"
    assert qe.find_pseudo(str(tmp_path), "Au") is None
