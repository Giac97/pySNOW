"""QE tasks of surfaces, mechanics and bonding (snow.electronic.qe_analysis_tasks): the analyses (equations of
state, elastic constants, work function, surface and adsorption energies, effective masses, bond indices), the inputs
of every task, the collection of results from pw.x outputs and the results panels."""

import json
import os

import numpy as np
import pytest

from snow.electronic import qe_tasks as T
from snow.gui.core import qe
from snow.gui.core.frame import Frame


def _frame(atoms, pbc=None):
    return Frame(np.array(atoms.get_chemical_symbols()), atoms.positions.copy(), box=np.array(atoms.cell),
                 pbc=tuple(pbc if pbc is not None else atoms.pbc))


def silicon():
    from ase.build import bulk
    return _frame(bulk("Si", "diamond", a=5.47))


def al_slab_h():
    from ase.build import add_adsorbate, fcc111
    s = fcc111("Al", (1, 1, 3), a=4.04, vacuum=7.0)
    add_adsorbate(s, "H", 1.6, "ontop")
    s.center(vacuum=7.0, axis=2)
    return _frame(s)


def build(task, frame, **settings):
    values = qe.default_values()
    values["CONTROL"]["prefix"] = "t"
    sp = qe.species_from_elements(frame.elements)
    fields = {f.name: f.default for f in T.task_fields(task, True)}
    fields.update(settings)
    return T.build_task(task, fields, frame, values, sp, qe.StructureOptions(),
                        qe.KPoints(mode="automatic", grid=(4, 4, 4)))


# --------------------------------------------------------------------------------------------
# Analyses
# --------------------------------------------------------------------------------------------

def test_eos_fits_recover_parameters():
    from snow.electronic.eos import EV_A3_GPA, birch_murnaghan, fit_eos
    v = np.linspace(37, 45, 9)
    e = birch_murnaghan(v, -10.0, 40.9, 89.0 / EV_A3_GPA, 4.2)
    fits = fit_eos(v, e)
    bm = fits["Birch-Murnaghan"]
    assert bm["v0"] == pytest.approx(40.9, abs=1e-4) and bm["b0"] == pytest.approx(89.0, abs=0.01)
    assert bm["bp"] == pytest.approx(4.2, abs=1e-3)
    for name in ("Vinet", "Murnaghan"):
        assert fits[name]["v0"] == pytest.approx(40.9, abs=0.05)
        assert fits[name]["b0"] == pytest.approx(89.0, rel=0.02)
    with pytest.raises(ValueError):
        fit_eos(v[:3], e[:3])


@pytest.mark.parametrize("symmetry", ["cubic", "hexagonal", "general"])
def test_elastic_constants_from_linear_stress(symmetry):
    from snow.electronic import elastic as EL
    c = np.zeros((6, 6))
    if symmetry == "cubic":
        c[:3, :3] = 57.0
        np.fill_diagonal(c[:3, :3], 153.0)
        c[3, 3] = c[4, 4] = c[5, 5] = 75.0
    elif symmetry == "hexagonal":
        c11, c12, c13, c33, c44 = 160.0, 80.0, 60.0, 180.0, 45.0
        c[0, 0] = c[1, 1] = c11
        c[0, 1] = c[1, 0] = c12
        c[0, 2] = c[2, 0] = c[1, 2] = c[2, 1] = c13
        c[2, 2] = c33
        c[3, 3] = c[4, 4] = c44
        c[5, 5] = (c11 - c12) / 2
    else:
        rng = np.random.default_rng(1)
        a = rng.normal(size=(6, 6)) * 10
        c = a @ a.T + 100 * np.eye(6)
    residual = np.array([0.3, 0.3, 0.3, 0, 0, 0])
    points = [{"voigt": None, "strain": 0.0, "stress": residual.tolist()}]
    for j in EL.SYMMETRIES[symmetry]:
        for e in EL.strain_values(0.01, 2):
            strain = np.zeros(6)
            strain[j] = e
            points.append({"voigt": j, "strain": e, "stress": (c @ strain + residual).tolist()})
    fitted, slopes, fits = EL.fit_constants(points, symmetry)
    assert np.allclose(fitted, c, atol=1e-6)
    m = EL.vrh(fitted)
    if symmetry == "cubic":
        assert m["K_V"] == pytest.approx((153 + 2 * 57) / 3) and m["K_R"] == pytest.approx(m["K_V"])
    assert all(ok for _n, _v, ok in EL.born_stability(fitted, symmetry))
    bad = fitted.copy()
    bad[3, 3] = bad[4, 4] = bad[5, 5] = -1.0
    assert not all(ok for _n, _v, ok in EL.born_stability(bad, symmetry))


def test_strain_and_stress_conventions():
    from snow.electronic import elastic as EL
    cell = np.eye(3) * 4.0
    new, pos = EL.strained_cell(cell, [[1.0, 1.0, 1.0]], 3, 0.02)
    assert new[1, 2] == pytest.approx(0.04) and new[2, 1] == pytest.approx(0.04)     # ε_yz = ε4/2
    assert np.allclose(pos[0], [1.0, 1.01, 1.01])
    text = ("     total   stress  (Ry/bohr**3)                   (kbar)     P=       -10.00\n"
            "  -0.00006798   0.00000000   0.00000000          -10.00        0.00        0.00\n"
            "   0.00000000  -0.00006798   0.00000000            0.00      -10.00        0.00\n"
            "   0.00000000   0.00000000  -0.00006798            0.00        0.00      -10.00\n")
    s = EL.read_stress(text)
    assert np.allclose(np.diag(s), 1.0)          # −(−10 kbar) = +1 GPa: tension
    assert EL.detect_symmetry(silicon().box) == "cubic"
    from ase.build import bulk
    assert EL.detect_symmetry(bulk("Mg", "hcp", a=3.2, c=5.2).cell.array) == "hexagonal"


def test_slab_geometry_dipole_and_work_function():
    from snow.electronic import surfaces as SF
    f = al_slab_h()
    geo = SF.slab_geometry(f.box, f.positions)
    assert geo["axis"] == 2 and geo["vacuum"] > 12 and len(geo["layers"]) == 4
    control, system = SF.dipole_parameters(geo)
    assert control == {"tefield": True, "dipfield": True} and system["edir"] == 3
    # the saw-tooth region lies in the vacuum
    mid = np.mod(system["emaxpos"] + system["eopreg"] / 2 - geo["top"], 1.0)
    assert 0 < mid < geo["gap"]
    # synthetic potential: flat 4 eV above the top, 3 eV below, slab in between
    length = geo["length"]
    x = np.linspace(0, length, 400, endpoint=False)
    s = x / length
    v = np.full_like(x, -5.0)
    up = np.mod(s - geo["top"], 1.0) < np.mod(system["emaxpos"] - geo["top"], 1.0)
    lo = np.mod(s - system["emaxpos"] - system["eopreg"], 1.0) < np.mod(geo["top"] + geo["gap"] - system["emaxpos"]
                                                                       - system["eopreg"], 1.0)
    v[up] = 4.0
    v[lo] = 3.0
    wf = SF.work_function(x, v, 0.0, geo, system)
    assert wf["phi_top"] == pytest.approx(4.0) and wf["phi_bottom"] == pytest.approx(3.0)
    assert wf["dipole_step"] == pytest.approx(1.0)


def test_surface_energy_linear_fit_and_references():
    from snow.electronic import surfaces as SF
    area, gamma, eps = 10.0, 0.05, -3.0
    n = np.array([3, 4, 5, 6])
    e = 2 * area * gamma + n * eps
    r = SF.surface_energies(n, e, area, bulk_per_layer=eps + 0.001)
    assert r["gamma_fit"] == pytest.approx(gamma) and r["fit_bulk_per_layer"] == pytest.approx(eps)
    g = [row["gamma"] for row in r["rows"]]
    assert g[-1] < g[0]                                   # the drift of a slightly wrong bulk reference
    assert r["rows"][0]["gamma_fitref"] == pytest.approx(gamma)
    assert SF.parse_miller("1-10") == (1, -1, 0) and SF.parse_miller("1 1 1") == (1, 1, 1)
    from ase.build import bulk
    b = _frame(bulk("Al", "fcc", a=4.04))
    s3, s5 = SF.build_slab(b, (1, 1, 1), 3, 6.0), SF.build_slab(b, (1, 1, 1), 5, 6.0)
    unit = SF.oriented_bulk(b, (1, 1, 1))
    assert np.allclose(s3.box[:2], s5.box[:2]) and s5.n_atoms == 5 * unit.n_atoms
    # the oriented cell is the bulk crystal (ABC stacking: c has an in-plane component), same volume per atom
    from ase import Atoms
    from ase.neighborlist import neighbor_list
    d = neighbor_list("d", Atoms(unit.elements.tolist(), unit.positions, cell=unit.box, pbc=True), 3.0)
    assert len(d) == 12 and np.allclose(d, 4.04 / np.sqrt(2))
    assert np.linalg.norm(unit.box[2][:2]) > 0.5


def test_adsorption_references_and_fragments():
    from snow.electronic import surfaces as SF
    scheme = SF.reference_scheme({"C": 1, "O": 1, "H": 2}, {"C": "CO"})
    mu = SF.chemical_potentials(scheme, {"H2": -32.0, "H2O": -470.0, "CO": -590.0})
    assert mu["H"] == pytest.approx(-16.0) and mu["O"] == pytest.approx(-438.0)
    assert mu["C"] == pytest.approx(-590.0 + 438.0)
    assert SF.adsorption_energy(-1000.0, -500.0, {"H": 2}, mu) == pytest.approx(-468.0)
    with pytest.raises(ValueError):
        SF.reference_scheme({"Au": 1})
    f = al_slab_h()
    assert SF.fragment_mask(f).tolist() == [False, False, False, True]
    assert SF.fragment_mask(f, "indices", "3").tolist() == [False, False, False, True]
    assert SF.fragment_mask(f, "expression", 'Element == "H"').sum() == 1
    with pytest.raises(ValueError):
        SF.fragment_mask(f, "indices", "0-3")


def test_effective_mass_fits():
    from snow.electronic import effective_mass as EM
    t = np.linspace(-0.08, 0.08, 17)
    m, alpha = 0.25, 0.5
    e_cb = 1.0 + EM.HBAR2_2ME * t ** 2 / m
    r = EM.fit_line(t, e_cb, "cbm", 2000.0)
    assert r["m_parabolic"] == pytest.approx(m, rel=1e-6) and r["m_fd"] == pytest.approx(m, rel=1e-6)
    assert r["curvature_ok"]
    # Kane band: ε(1 + αε) = ħ²t²/2m
    k2 = EM.HBAR2_2ME * t ** 2 / m
    eps = (-1 + np.sqrt(1 + 4 * alpha * k2)) / (2 * alpha)
    r = EM.fit_line(t, -eps, "vbm", 2000.0)
    assert r["m_kane"] == pytest.approx(m, rel=1e-4) and r["alpha"] == pytest.approx(alpha, rel=1e-3)
    edges = EM.band_edges(np.array([[0.0, 1.0], [0.2, 1.5], [-0.5, 0.9]]), 2)
    assert edges["vbm"][:2] == (1, 0) and edges["cbm"][:2] == (2, 1) and edges["gap"] == pytest.approx(0.7)
    use_path, dirs = EM.parse_directions("path, 100, 1-10, 1 1 1")
    assert use_path and len(dirs) == 3 and EM.direction_label(dirs[1]) == "[1 -1 0]"


def test_epsilon_table_with_overflows(tmp_path):
    p = tmp_path / "epsi.dat"
    p.write_text("# energy grid [eV]     epsi_x  epsi_y  epsi_z\n#\n"
                 "    0.001000000*********************************************\n"
                 "    0.04105073466483.43167362266483.42934447666483.417832346\n"
                 "    2.000000000    1.500000000    1.500000000    1.500000000\n")
    d = T.read_epsilon_table(str(p))
    assert d.shape == (3, 4) and np.isnan(d[0, 1]) and d[1, 1] == pytest.approx(66483.431673622)
    assert d[2].tolist() == [2.0, 1.5, 1.5, 1.5]


# --------------------------------------------------------------------------------------------
# Inputs and collection
# --------------------------------------------------------------------------------------------

def test_inputs_of_every_task():
    si = silicon()
    files, steps, info = build("eos", si, points=5)
    assert len(steps) == 5 and info["results_kind"] == "qe_eos"
    vols = [abs(np.linalg.det(np.array([[float(x) for x in ln.split()] for ln in
                                        files[s["input"]].split("CELL_PARAMETERS angstrom\n")[1].splitlines()[:3]])))
            for s in steps]
    assert vols[0] < vols[-1] and all("K_POINTS automatic\n  4 4 4" in files[s["input"]] for s in steps)
    assert all(s["name"] not in ("relax", "vc-relax", "scf") for s in steps)  # no carrying of structures
    files, steps, info = build("elastic", si)
    assert info["symmetry"] == "cubic" and len(steps) == 1 + 2 * 4 and "tstress = .true." in files["e0.pwi"]
    files, steps, info = build("effective_mass", si)
    assert [s["name"] for s in steps] == ["scf", "bands", "bands at the edges"]
    files, steps, info = build("bonding", si, lobster=True)
    assert "nosym" in files["t.scf.pwi"] and "noinv" in files["t.scf.pwi"] and "basisfunctions Si 3s 3p" in \
        files["lobsterin"]
    assert T.check_keys("bonding", {}) == ("projwfc",)
    slab = al_slab_h()
    files, steps, info = build("workfunction", slab)
    assert "dipfield = .true." in files["t.scf.pwi"] and "emaxpos" in files["t.scf.pwi"]
    assert steps[-1]["collect"] == "x_workfunction" and info["dipole"]["edir"] == 3
    files, steps, info = build("adsorption", slab)
    assert info["composition"] == {"H": 1} and [s["name"] for s in steps][-1] == "H2 (box)"
    assert "martyna-tuckerman" in files["ref_H2.pwi"] and "K_POINTS gamma" in files["ref_H2.pwi"]
    assert "nat = 3" in files["substrate.pwi"]
    files, steps, info = build("density_difference", slab)
    assert {"A.pwi", "B.pwi", "AB.pwi"} <= set(files) and "nat = 1" in files["A.pwi"]
    from ase.build import bulk
    files, steps, info = build("surface_energy", _frame(bulk("Al", "fcc", a=4.04)), layers="3, 5")
    assert [s["name"] for s in steps] == ["oriented bulk", "slab 3 layers", "slab 5 layers"]
    k_slab = files["slab3.pwi"].split("K_POINTS automatic\n")[1].split()[:3]
    k_bulk = files["bulk.pwi"].split("K_POINTS automatic\n")[1].split()[:3]
    assert k_slab[:2] == k_bulk[:2] and k_slab[2] == "1"
    with pytest.raises(ValueError):
        build("workfunction", si)


def _pw_output(energy_ry, kbar):
    return (f"!    total energy              =    {energy_ry:.8f} Ry\n"
            f"     total   stress  (Ry/bohr**3)                   (kbar)     P=  {kbar:.2f}\n"
            f"   0.0 0.0 0.0     {kbar:.2f}  0.00  0.00\n   0.0 0.0 0.0  0.00  {kbar:.2f}  0.00\n"
            f"   0.0 0.0 0.0  0.00  0.00  {kbar:.2f}\n     JOB DONE.\n")


def test_collect_eos_points(tmp_path):
    from snow.electronic.eos import EV_A3_GPA, birch_murnaghan
    files, steps, info = build("eos", silicon(), points=6)
    cfg = dict(info, steps=steps)
    results = {"steps": []}
    for st in steps:
        v = st["point"]["volume"]
        e = birch_murnaghan(v, -1271.0, 40.9, 89.0 / EV_A3_GPA, 4.2) / 13.605693122994
        T.collect(st, _pw_output(e, 0.0), results, cfg, str(tmp_path))
    assert len(results["points"]) == 6
    assert results["fits"]["Birch-Murnaghan"]["b0"] == pytest.approx(89.0, rel=1e-3)


# --------------------------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------------------------

def _results(kind, **data):
    r = {"pysnow_results": kind, "steps": [{"name": "scf", "ok": True, "seconds": 1.0, "output": "x.pwo"}],
         "elements": ["Si", "Si"], "positions": silicon().positions.tolist(), "cell": silicon().box.tolist(),
         "periodic": [True, True, True], "settings": {}}
    r.update(data)
    return r


def panel_results():
    from snow.electronic import effective_mass as EM
    from snow.electronic.eos import EV_A3_GPA, birch_murnaghan, fit_eos
    v = np.linspace(38, 44, 7)
    e = birch_murnaghan(v, -10.0, 40.9, 89.0 / EV_A3_GPA, 4.2)
    t = np.linspace(-0.08, 0.08, 17)
    line = {"edge": "cbm", "name": "CBM [1 0 0]", "direction": "[1 0 0]", "t": t.tolist(), "n": 17, "band": 4,
            "bands": {"CB": (1 + EM.HBAR2_2ME * t ** 2 / 0.9).tolist()}}
    c = (np.eye(6) * 50 + 10).tolist()
    return {
        "qe_eos": _results("qe_eos", points=[{"volume": a, "energy": b, "pressure": 0.0} for a, b in zip(v, e)],
                           fits=fit_eos(v, e)),
        "elastic": _results("elastic", symmetry="cubic", C=c, moduli={"K_V": 80.0, "K_R": 80.0, "K_H": 80.0},
                            stability=[["C44 > 0", 60.0, True]], slopes={"0": [60.0, 10, 10, 0, 0, 0]},
                            fits={"0": {"strains": [-0.01, 0, 0.01], "stresses": [[-0.6, -.1, -.1, 0, 0, 0],
                                                                                  [0] * 6, [0.6, .1, .1, 0, 0, 0]],
                                        "intercepts": [0] * 6}}),
        "workfunction": _results("workfunction", profile={"x": [0, 1, 2, 3], "v": [4, -5, -5, 4],
                                                          "macroscopic": [4, -5, -5, 4], "axis": "c"},
                                 workfunction={"phi": 4.1, "phi_top": 4.1, "phi_bottom": 4.1, "fermi": 0.0,
                                               "vacuum_top": 4.1, "vacuum_bottom": 4.1},
                                 geometry={"length": 4.0, "layers": [0.5], "vacuum": 3.0, "spacing": 0.0}),
        "surface_energy": _results("surface_energy", surface={"rows": [{"layers": 3, "energy": -9.0},
                                                                        {"layers": 4, "energy": -12.0}],
                                                               "area": 10.0}),
        "qe_adsorption": _results("qe_adsorption", points=[{"kind": "total", "energy": -10.0, "name": "a"}],
                                  adsorption={"composition": {"H": 1}, "scheme": {"H": [["H2", 0.5]]}}),
        "density_difference": _results("density_difference", x=[0, 1, 2], planar=[0, 0.1, 0],
                                       displacement=[0, 0.1, 0.1], max=0.1, min=-0.1, abs_integral=0.2,
                                       fragment=[1]),
        "bonding": _results("bonding", lowdin={"populations": [4.0, 4.0], "shells": [{"s": 1.2, "p": 2.8}] * 2,
                                               "spilling": 0.01}, valence={"Si": 4.0}, charges=[0.0, 0.0],
                            bonds=[{"i": 0, "j": 1, "elements": "Si-Si", "distance": 2.37, "shift": [0, 0, 0],
                                    "wiberg": 0.92}]),
        "effective_mass": _results("effective_mass", lines=[line], window_meV=50.0,
                                   edges={k: {"energy": 1.0, "k_frac": [0, 0, 0]} for k in ("vbm", "cbm")}),
    }


def test_panels_open(tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    pytest.importorskip("pyvistaqt")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from snow.gui.app.main_window import MainWindow
    w = MainWindow()
    try:
        for kind, data in panel_results().items():
            path = tmp_path / kind / "workflow.json"
            path.parent.mkdir()
            path.write_text(json.dumps(data))
            assert w.show_results(str(path)), kind
            app.processEvents()
            panel = w.inspector.currentWidget()
            assert panel.__module__ == f"snow.gui.app.results_{kind}"
        em = w.inspector.currentWidget()
        assert em.rows[0]["m_parabolic"] == pytest.approx(0.9, rel=1e-6)
        em.window_spin.setValue(5.0)
        assert em.rows[0]["n_points"] < 17
    finally:
        w.close()
