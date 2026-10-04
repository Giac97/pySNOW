import io

import numpy as np
import pytest

from snow.build.magnetism import (electron_parity_note, initial_guess, neighbor_pairs, shell_electrons,
                                  unpaired_electrons)

ase = pytest.importorskip("ase")
from ase.build import bcc100, bulk, fcc111, make_supercell, add_adsorbate  # noqa: E402
from ase.spacegroup import crystal  # noqa: E402


def guess(atoms, **kw):
    cell = np.asarray(atoms.cell) if atoms.cell.rank == 3 else None
    return initial_guess(atoms.get_chemical_symbols(), atoms.positions, cell, tuple(atoms.pbc), **kw)


def by_element(g, el):
    return g.moments[g.elements == el], g.oxidation[g.elements == el]


def test_ion_electron_counts():
    assert shell_electrons("Fe", 3) == ("d", 5) and shell_electrons("Gd", 3) == ("f", 7)
    assert shell_electrons("Ru", 4) == ("d", 4) and shell_electrons("Mg", 2) == (None, 0)
    assert [unpaired_electrons("d", n) for n in range(11)] == [0, 1, 2, 3, 4, 5, 4, 3, 2, 1, 0]
    assert unpaired_electrons("d", 6, "low") == 0 and unpaired_electrons("d", 8, square_planar=True) == 0
    assert unpaired_electrons("f", 7) == 7 and unpaired_electrons("f", 13) == 1


def test_periodic_pairs_counted_once():
    atoms = bulk("Fe", cubic=True)
    i, j, d, v = neighbor_pairs(atoms.positions, np.asarray(atoms.cell), (True,) * 3, cutoff=2.6)
    assert len(d) == 8                     # 8 nearest neighbours per atom × 2 atoms / 2
    assert np.allclose(np.linalg.norm(v, axis=1), d)


def test_metals_and_surfaces():
    m, _ = by_element(guess(bulk("Fe", cubic=True)), "Fe")
    assert np.allclose(m, 2.2)
    assert np.allclose(by_element(guess(bulk("Ni")), "Ni")[0], 0.6)
    slab = bcc100("Fe", (2, 2, 5), vacuum=8)
    g = guess(slab)
    z = slab.positions[:, 2]
    assert g.moments[z > z.max() - 0.1].min() > 2.6 > g.moments[np.abs(z - np.median(z)) < 0.1].max()
    assert not np.any(guess(bulk("Pt")).moments)


@pytest.mark.parametrize("name,atoms,element,ox,moment", [
    ("MnO", bulk("MnO", "rocksalt", a=4.44, cubic=True), "Mn", 2, 5),
    ("NiO", bulk("NiO", "rocksalt", a=4.17, cubic=True), "Ni", 2, 2),
    ("Fe2O3", crystal(["Fe", "O"], basis=[(0, 0, 0.3553), (0.3059, 0, 0.25)], spacegroup=167,
                      cellpar=[5.035, 5.035, 13.72, 90, 90, 120]), "Fe", 3, 5),
    ("LiCoO2", crystal(["Li", "Co", "O"], basis=[(0, 0, 0.5), (0, 0, 0), (0, 0, 0.2396)], spacegroup=166,
                       cellpar=[2.816, 2.816, 14.05, 90, 90, 120]), "Co", 3, 0),
    ("LiFePO4", crystal(["Li", "Fe", "P", "O", "O", "O"],
                        basis=[(0, 0, 0), (0.2822, 0.25, 0.9747), (0.0948, 0.25, 0.418), (0.0968, 0.25, 0.7428),
                               (0.4571, 0.25, 0.2060), (0.1656, 0.0465, 0.2848)], spacegroup=62,
                        cellpar=[10.33, 6.01, 4.69, 90, 90, 90]), "Fe", 2, 4),
])
def test_oxides(name, atoms, element, ox, moment):
    g = guess(atoms)
    m, o = by_element(g, element)
    assert np.allclose(o, ox) and np.allclose(m, moment), name
    assert abs(g.charges.sum()) < 1e-9 and np.allclose(g.charges, 0.5 * g.oxidation)


def test_mixed_valence_magnetite():
    atoms = crystal(["Fe", "Fe", "O"], basis=[(0.125, 0.125, 0.125), (0.5, 0.5, 0.5), (0.2549, 0.2549, 0.2549)],
                    spacegroup=227, setting=2, cellpar=[8.396] * 3 + [90] * 3)
    g = guess(atoms)
    fe = g.elements == "Fe"
    tetrahedral = fe & (g.coordination == 4)
    assert tetrahedral.sum() == 8 and np.all(g.oxidation[tetrahedral] == 3)
    octahedral = fe & ~tetrahedral
    assert np.sum(g.oxidation[octahedral] == 3) == 8 and np.sum(g.oxidation[octahedral] == 2) == 8
    assert np.allclose(g.moments[fe & (g.oxidation == 2)], 4) and np.allclose(g.moments[fe & (g.oxidation == 3)], 5)


def test_antiferromagnetic_orders():
    g = guess(bulk("Cr", cubic=True), ordering="antiferro-layers", direction=(0, 0, 1))
    assert sorted(g.moments) == [-0.6, 0.6]
    g = guess(bulk("Cr", cubic=True).repeat(2), ordering="antiferro-neighbours")
    assert g.total_moment == pytest.approx(0) and not g.warnings
    # AFM-II NiO: not possible in the cubic cell, alternating (111) planes in the rhombohedral one
    g = guess(bulk("NiO", "rocksalt", a=4.17, cubic=True), ordering="antiferro-layers", direction=(1, 1, 1))
    assert "odd number" in " ".join(g.warnings)
    afm2 = make_supercell(bulk("NiO", "rocksalt", a=4.17), [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    g = guess(afm2, ordering="antiferro-layers", direction=(1, 1, 1))
    assert sorted(by_element(g, "Ni")[0]) == [-2, 2] and not g.warnings


def test_adsorbates_stay_metallic():
    slab = bcc100("Fe", (2, 2, 4), vacuum=8)
    add_adsorbate(slab, "O", 0.6, "hollow")
    g = guess(slab)
    assert np.all(g.moments[g.elements == "Fe"] > 2.1) and np.all(g.oxidation == 0)
    slab = fcc111("Pt", (2, 2, 3), vacuum=8)
    add_adsorbate(slab, "O", 1.2, "fcc")
    assert not np.any(guess(slab).moments)


def test_parity():
    assert electron_parity_note(["Na"]) and not electron_parity_note(["Na"], moments=[1.0])
    assert not electron_parity_note(["Fe"]) and not electron_parity_note(["Na"], total_charge=1)


def _afm_nio_frame():
    from snow.gui.core.frame import Frame
    a = make_supercell(bulk("NiO", "rocksalt", a=4.17), [[1, 1, 0], [0, 1, 1], [1, 0, 1]])
    return Frame(elements=np.array(a.get_chemical_symbols()), positions=a.positions, box=np.asarray(a.cell),
                 pbc=(True,) * 3)


def test_writers_use_site_moments():
    from snow.gui.core import gpaw_input, qe, siesta
    frame = _afm_nio_frame()
    st = qe.StructureOptions()
    cell, pos, per = qe.build_cell(frame, st)
    g = initial_guess(frame.elements, pos, cell, per, ordering="antiferro-layers", direction=(1, 1, 1))
    init = qe.AtomicInitial(g.moments, g.charges, {"Ni": 18.0})
    values = qe.default_values()
    values["SYSTEM"]["nspin"] = "2"
    text = qe.pw_input(frame, values, qe.species_from_elements(frame.elements), st, qe.KPoints(), initial=init)
    assert "ntyp = 3" in text and "starting_magnetization(1) = 0.1111" in text
    assert "starting_magnetization(2) = -0.1111" in text and "starting_charge(3) = -1.0" in text
    assert "  Ni1 " in text and "  Ni2 " in text

    sv = siesta.default_values()
    sv["Electronic"]["Spin"] = "polarized"
    fdf = siesta.fdf_input(frame, sv, [siesta.SiestaSpecies("Ni"), siesta.SiestaSpecies("O")], st, qe.KPoints(),
                           initial=init)
    block = fdf.split("%block DM.InitSpin")[1].split("%endblock")[0].split()
    assert block == ["1", "+2.000", "3", "-2.000"]

    xyz = gpaw_input.structure_xyz(frame, st, g.moments)
    atoms = ase.io.read(io.StringIO(xyz), format="extxyz")
    assert np.allclose(atoms.get_initial_magnetic_moments(), g.moments)
    values = gpaw_input.default_values()
    values["Calculator"]["spinpol"] = True
    opts = gpaw_input.GPAWOptions(site_moments=g.moments)
    assert "initial_magmoms column" in gpaw_input.script(frame, values, st, qe.KPoints(), opts)


def test_qe_type_limit():
    from snow.gui.core import qe
    from snow.gui.core.frame import Frame
    n = 40
    frame = Frame(elements=np.array(["Fe"] * n), positions=np.random.default_rng(0).random((n, 3)) * 20)
    moments = np.linspace(0.5, 4.0, n)
    types, labels = qe.site_types(frame.elements, qe.species_from_elements(frame.elements), qe.AtomicInitial(moments))
    assert len(types) <= qe.MAX_TYPES and len(set(labels)) == len(types)
    assert all(len(t.name) <= 3 for t in types)
