"""Tools of the pw.x input generator: symmetry, cost estimate, documentation and diffs, auto-setup, restart."""

import os

import numpy as np
import pytest

from snow.gui.core import Frame, qe, qe_cost, qe_defaults, qe_help, qe_restart, symmetry

A_SI = 5.43
FCC = np.array([[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]]) * A_SI
DIAMOND = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
                    [0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.75, 0.25, 0.75], [0.25, 0.75, 0.75]]) * A_SI


@pytest.fixture
def numpy_symmetry(monkeypatch):
    monkeypatch.setattr(symmetry, "_spglib", None)


# --------------------------------------------------------------------------------------------
# Symmetry
# --------------------------------------------------------------------------------------------

def test_symmetry_operations_numpy(numpy_symmetry):
    si = symmetry.analyze(FCC, [[0, 0, 0], [A_SI / 4] * 3], ["Si", "Si"])
    assert si.n_ops == 48 and si.point_group == "m-3m" and si.crystal_system == "cubic"
    assert si.has_inversion and si.n_fractional == 24 and si.fft_fact == (4, 4, 4)
    conv = symmetry.analyze(np.eye(3) * A_SI, DIAMOND, ["Si"] * 8)
    assert conv.n_ops == 192 and conv.n_primitive == 2                 # 4 pure translations × 48
    nacl = symmetry.analyze(FCC * 5.64 / A_SI, [[0, 0, 0], [2.82, 0, 0]], ["Na", "Cl"])
    assert nacl.n_ops == 48 and nacl.n_fractional == 0
    a, c = 3.21, 5.21
    hcp_cell = np.array([[a, 0, 0], [-a / 2, a * np.sqrt(3) / 2, 0], [0, 0, c]])
    hcp = symmetry.analyze(hcp_cell, np.array([[1 / 3, 2 / 3, 0.25], [2 / 3, 1 / 3, 0.75]]) @ hcp_cell, ["Mg"] * 2)
    assert hcp.n_ops == 24 and hcp.point_group == "6/mmm" and hcp.crystal_system == "hexagonal"
    # pw.x accuracy: a distortion of 0.01 Å is not symmetric for pw.x, but it is within 0.05 Å
    pos = DIAMOND.copy()
    pos[0] += [0.01, 0, 0]
    assert len(symmetry.pw_operations(np.eye(3) * A_SI, pos, ["Si"] * 8)[0]) < 24
    assert symmetry.analyze(np.eye(3) * A_SI, pos, ["Si"] * 8, tol=0.05).n_ops == 192


def test_irreducible_kpoints_as_pw():
    rots = symmetry.analyze(FCC, [[0, 0, 0], [A_SI / 4] * 3], ["Si", "Si"]).rotations
    assert symmetry.irreducible_kpoints((6, 6, 6), (0, 0, 0), rots)[0] == 16        # pw.x: 16 k-points
    n, w = symmetry.irreducible_kpoints((4, 4, 4), (1, 1, 1), rots)
    assert n == 10 and abs(w.sum() - 1) < 1e-12
    assert symmetry.irreducible_kpoints((4, 4, 4), (0, 0, 0), None)[0] == 36        # time reversal only


def test_primitive_symmetrize_and_origin(numpy_symmetry):
    cell = np.eye(3) * A_SI
    pcell, ppos, pel = symmetry.primitive(cell, DIAMOND, np.array(["Si"] * 8))
    assert len(pel) == 2 and abs(abs(np.linalg.det(pcell)) - A_SI ** 3 / 4) < 1e-6
    rng = np.random.default_rng(1)
    noisy = DIAMOND + rng.normal(0, 0.003, DIAMOND.shape)
    new_cell, new_pos = symmetry.symmetrize(cell, noisy, ["Si"] * 8, tol=0.05)
    assert np.abs(new_pos - noisy).max() < 0.02
    assert symmetry.analyze(new_cell, new_pos, ["Si"] * 8, tol=1e-6).n_ops == 192
    # supercells: pw.x keeps only the operations without fractional translation about the origin
    shifted = DIAMOND + [0.3, 0.1, 0.2]
    assert len(symmetry.pw_operations(cell, shifted, ["Si"] * 8)[0]) < 24
    shift, n = symmetry.best_origin(cell, shifted, ["Si"] * 8)
    assert n == 24 and len(symmetry.pw_operations(cell, shifted + shift, ["Si"] * 8)[0]) == 24


def test_standardize_and_ibrav(numpy_symmetry):
    pytest.importorskip("ase")
    cell = np.eye(3) * 5.64
    pos = np.array([[0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5],
                    [0.5, 0.5, 0.5]]) * 5.64
    el = np.array(["Na", "Cl", "Cl", "Cl", "Na", "Na", "Na", "Cl"])
    scell, spos, sel = symmetry.standardize(cell, pos, el)
    assert sorted(sel) == ["Cl", "Na"] and np.allclose(np.linalg.norm(scell, axis=1), 5.64 / np.sqrt(2))
    ibrav, celldm, text = symmetry.qe_ibrav(FCC)
    assert ibrav == 2 and abs(celldm[1] - A_SI / 0.529177210903) < 1e-6 and "celldm(1)" in text


# --------------------------------------------------------------------------------------------
# Cost estimate (reference values printed by pw.x 7.5)
# --------------------------------------------------------------------------------------------

def test_fft_order():
    assert [qe_cost.good_fft_order(n) for n in (21, 25, 35, 45, 49)] == [24, 25, 36, 45, 50]
    assert qe_cost.good_fft_order(25, 4) == 32 and qe_cost.good_fft_order(13, 4) == 16


def test_cost_matches_pw_x():
    """Si (PAW, 30/240 Ry, 6×6×6): pw.x prints 16889/5985 G-vectors, FFT 36/32, 16 k-points, 8 bands, 61.80 MB."""
    rots = symmetry.analyze(FCC, [[0, 0, 0], [A_SI / 4] * 3], ["Si", "Si"])
    si = [qe_cost.Species(2, 4.0, n_projectors=18, n_atomic_wfc=4, n_beta=6, lmax=2, ultrasoft=True)]
    values = qe.default_values()
    values["SYSTEM"].update(ecutwfc=30.0, ecutrho=240.0, occupations="smearing")
    est = qe_cost.estimate(FCC, si, values, "automatic", (6, 6, 6), (0, 0, 0), rots.rotations, rots.fft_fact,
                           qe_cost.Layout(1, 1, 1), n_atoms=2, memory_mb=8000, cores=4)
    assert (est.ngm, est.ngms, est.fft, est.fft_smooth) == (16889, 5985, (36, 36, 36), (32, 32, 32))
    assert est.nk == 16 and est.nbnd == 8 and est.nkb == 36
    assert est.ram_per_process == pytest.approx(61.80, abs=0.02)
    pools = qe_cost.estimate(FCC, si, values, "automatic", (6, 6, 6), (0, 0, 0), rots.rotations, rots.fft_fact,
                             qe_cost.Layout(2, 1, 2), n_atoms=2, memory_mb=8000, cores=4)
    assert pools.ram_per_process == pytest.approx(36.97, abs=0.02)            # mpirun -np 2 pw.x -nk 2
    assert est.suggested.ranks == 4 and est.suggested.pools in (2, 4) and not est.warnings
    bad = qe_cost.estimate(FCC, si, values, "automatic", (1, 1, 1), (0, 0, 0), rots.rotations, rots.fft_fact,
                           qe_cost.Layout(8, 2, 8), n_atoms=2, memory_mb=8000, cores=4)
    assert any("pools" in w for w in bad.warnings) and any("oversubscribed" in w for w in bad.warnings)


def test_cost_gamma_molecule_matches_pw_x():
    """H2O in a 10 × 10.5 × 11 Å box, NC 40 Ry, K_POINTS gamma: pw.x prints 133147 G-vectors, FFT 80×80×90,
    4 bands, 111.35 MB."""
    species = [qe_cost.Species(1, 6.0, 13, 4, 5, 2), qe_cost.Species(2, 1.0, 5, 1, 3, 1)]
    values = qe.default_values()
    values["SYSTEM"].update(ecutwfc=40.0, ecutrho=0.0, occupations="fixed")
    est = qe_cost.estimate(np.diag([10.0, 10.5, 11.0]), species, values, "gamma", n_atoms=3, memory_mb=8000, cores=2)
    assert est.ngm == 133147 and est.fft == (80, 80, 90) and est.nbnd == 4 and est.nk == 1
    assert est.ram_per_process == pytest.approx(111.35, abs=0.05)


def test_cost_calibration_from_outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    here = os.path.join(os.path.dirname(__file__), "qe_outputs")
    sizes = qe_cost.output_sizes(open(os.path.join(here, "o2_relax.out")).read())
    assert sizes and sizes["wall"] == pytest.approx(12.36) and sizes["iterations"] > 4
    paths = qe_cost.find_outputs([here])
    assert not paths                                 # *.out files of other names are not pw.x run folders
    spw, n = qe_cost.calibrate([os.path.join(here, f) for f in sorted(os.listdir(here))])
    assert n >= 2 and 1e-11 < spw < 1e-6
    assert os.path.isfile(tmp_path / "cache" / "snow" / "qe_cost_calibration.json")


# --------------------------------------------------------------------------------------------
# Documentation and diffs
# --------------------------------------------------------------------------------------------

DEF = """
namelist SYSTEM {
    var ecutwfc -type REAL {
        status { REQUIRED }
        info { kinetic energy cutoff (Ry) for wavefunctions }
    }
    var occupations -type CHARACTER {
        options {
            info { Available options are: }
            opt -val 'smearing' { gaussian smearing for metals; see @ref degauss }
            opt -val 'fixed' { for insulators with a gap }
        }
    }
    vargroup -type INTEGER {
        var nr1
        var nr2
        info { FFT mesh }
    }
    dimension starting_magnetization -start 1 -end ntyp -type REAL {
        default { 0 }
        info { Starting spin polarization }
    }
}
namelist ELECTRONS {
    var conv_thr -type REAL {
        default { 1.D-6 }
        info { Convergence threshold }
    }
}
"""

HTML = """<h2> Namelist: <span class="namelist"><span style="font-weight:normal">&amp;</span>ELECTRONS</span></h2></th>
<a name="id1"></a><a name="mixing_beta"></a><table width="100%"><tr>
<th align="left">mixing_beta</th>
<td style="x">REAL</td></tr><tr>
<td><i>Default:</i></td><td> 0.7D0
</td></tr><tr><td colspan="2"><blockquote><pre>mixing factor for self-consistency</pre></blockquote></td></tr></table>
"""


def test_parse_documentation():
    docs = qe_help.parse_def(DEF)
    assert docs["ecutwfc"].namelist == "SYSTEM" and docs["ecutwfc"].status == "REQUIRED"
    assert [v for v, _ in docs["occupations"].options] == ["'smearing'", "'fixed'"]
    assert "degauss" in docs["occupations"].options[0][1] and "@ref" not in docs["occupations"].options[0][1]
    assert docs["nr2"].description == "FFT mesh" and docs["starting_magnetization"].default == "0"
    assert docs["conv_thr"].namelist == "ELECTRONS" and docs["conv_thr"].default == "1.D-6"
    html_docs = qe_help.parse_html(HTML)
    assert html_docs["mixing_beta"].default == "0.7D0" and html_docs["mixing_beta"].namelist == "ELECTRONS"
    assert "mixing factor" in html_docs["mixing_beta"].tooltip()
    assert qe_help.parse_value("1.d-8") == 1e-8 and qe_help.parse_value(".TRUE.") is True
    assert qe_help.parse_value("'scf'") == "scf"


def test_line_status_and_reference_diff(monkeypatch):
    docs = qe_help.builtin_docs()
    monkeypatch.setattr(qe_help, "load", lambda *a, **k: (docs, "test"))
    text = ("&CONTROL\n  calculation = 'scf'\n  prefix = 'si'\n/\n&ELECTRONS\n  conv_thr = 1d-6\n"
            "  mixing_beta = 0.3\n/\nK_POINTS automatic\n  4 4 4 0 0 0\n")
    status, _ = qe_help.line_status(text)
    by_line = dict(zip(text.splitlines(), (s for s, _ in status)))
    assert by_line["  calculation = 'scf'"] == "default" and by_line["  conv_thr = 1d-6"] == "default"
    assert by_line["  mixing_beta = 0.3"] == "changed" and by_line["  prefix = 'si'"] == "changed"
    reference = text.replace("mixing_beta = 0.3", "mixing_beta = 0.7").replace("4 4 4", "2 2 2") \
        .replace("  prefix = 'si'\n", "  prefix = 'si'\n  tstress = .true.\n")
    status, missing = qe_help.line_status(text, reference)
    by_line = dict(zip(text.splitlines(), (s for s, _ in status)))
    assert by_line["  mixing_beta = 0.3"] == "modified" and by_line["  4 4 4 0 0 0"] == "new"
    assert by_line["  calculation = 'scf'"] == "" and any("tstress" in m for m in missing)


# --------------------------------------------------------------------------------------------
# Auto-setup
# --------------------------------------------------------------------------------------------

def _pt_slab(adsorbate=False):
    a = 2.77
    cell = np.array([[2 * a, 0, 0], [a, a * np.sqrt(3), 0], [0, 0, 22.0]])
    pos = []
    for layer in range(3):
        shift = np.array([a / 2, a * np.sqrt(3) / 6, 0]) * layer
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            pos.append(np.array([i * a + j * a / 2, j * a * np.sqrt(3) / 2, 7.0 + 2.26 * layer]) + shift)
    el = ["Pt"] * len(pos)
    if adsorbate:
        pos += [pos[-1] + [0, 0, 1.85], pos[-1] + [0, 0, 3.0]]
        el += ["C", "O"]
    return el, cell, np.array(pos)


def test_auto_setup_slab_and_molecule():
    values = qe.default_values()
    el, cell, pos = _pt_slab(adsorbate=True)
    sk, sug = qe_defaults.suggest(el, cell, pos, (True, True, True), values, qe.KPoints(mode="spacing"),
                                  qe.StructureOptions())
    keys = {s.key: s for s in sug}
    assert sk.kind == "slab" and sk.vacuum_axes == [2] and sk.adsorbate and sk.metal
    assert keys["kpoints"].kpoints["grid"][2] == 1
    dip = keys["dipole"].changes
    assert dip[("SYSTEM", "edir")] == 3 and dip[("CONTROL", "dipfield")] is True and keys["dipole"].checked
    z = (pos[:, 2] / 22.0)
    lo, hi = dip[("SYSTEM", "emaxpos")], dip[("SYSTEM", "emaxpos")] + dip[("SYSTEM", "eopreg")]
    assert not np.any((z > lo) & (z < hi)) and hi <= 1.0                   # the sawtooth drops in the vacuum
    assert keys["vdw"].changes[("SYSTEM", "vdw_corr")] == "grimme-d3" and "mixing" in keys
    sk, sug = qe_defaults.suggest(*_pt_slab()[:3], (True, True, True), values)
    assert sk.symmetric_slab and not {s.key: s for s in sug}["dipole"].checked
    # water molecule in a vacuum box: Γ only, Martyna-Tuckerman with enough vacuum
    w = np.array([[0, 0, 0], [0.76, 0.59, 0], [-0.76, 0.59, 0]]) + 3.0
    sk, sug = qe_defaults.suggest(["O", "H", "H"], np.diag([7.5, 7.0, 6.0]), w, (False,) * 3, values,
                                  qe.KPoints(), qe.StructureOptions(cell_mode="vacuum", vacuum=2.0),
                                  cell_mode="vacuum")
    keys = {s.key: s for s in sug}
    assert sk.kind == "molecule" and keys["kpoints"].kpoints == {"mode": "gamma"}
    assert keys["isolated"].changes[("SYSTEM", "assume_isolated")] == "martyna-tuckerman"
    assert keys["isolated"].structure["vacuum"] >= 3 and keys["occupations"].changes[("SYSTEM", "occupations")] == "fixed"


def test_auto_setup_magnetism_and_hubbard():
    values = qe.default_values()
    cell = np.eye(3) * 4.17
    el = ["Ni", "O"]
    sk, sug = qe_defaults.suggest(el, cell, np.array([[0, 0, 0], [2.085, 0, 0]]), (True,) * 3, values,
                                  labels_by_element={"Ni": ["Ni1", "Ni2"], "O": ["O"]})
    keys = {s.key: s for s in sug}
    assert keys["magnetism"].changes[("SYSTEM", "nspin")] == "2" and keys["magnetism"].magnetism["mode"] == "estimate"
    assert keys["hubbard"].cards == "HUBBARD {ortho-atomic}\nU Ni1-3d 6.2\nU Ni2-3d 6.2"
    assert qe.replace_card("HUBBARD {atomic}\nU Ni-3d 4", keys["hubbard"].cards) == keys["hubbard"].cards
    gap = ("     highest occupied, lowest unoccupied level (ev):     5.1234    6.6234\n")
    assert qe_defaults.gap_from_output(gap) == pytest.approx(1.5)
    metal = ("     the Fermi energy is     7.0000 ev\n End of self-consistent calculation\n"
             "          k = 0.0000 0.0000 0.0000 (  100 PWs)   bands (ev):\n\n    -5.0000   6.9000   7.1000   9.0\n\n"
             "     the Fermi energy is     7.0000 ev\n")
    assert qe_defaults.gap_from_output(metal) == pytest.approx(0.2)


def test_extra_key_helpers():
    text = qe.set_extra_key("nosym = .true.\nedir = 3", "edir", 2)
    assert text == "nosym = .true.\nedir = 2" and qe.extra_keys(text) == {"nosym": ".true.", "edir": "2"}
    assert qe.set_extra_key(text, "nosym", None) == "edir = 2"


# --------------------------------------------------------------------------------------------
# Restart
# --------------------------------------------------------------------------------------------

def _si8():
    return Frame(["Si"] * 8, DIAMOND + 0.02, box=np.eye(3) * A_SI, pbc=(True, True, True),
                 properties={"Selection": np.array([1, 0, 0, 0, 0, 0, 0, 0])})


def test_parse_input_round_trip():
    frame = _si8()
    values = qe.default_values()
    values["CONTROL"]["calculation"] = "relax"
    text = qe.pw_input(frame, values, qe.species_from_elements(frame.elements),
                       qe.StructureOptions(positions_units="crystal", fix_selected=True),
                       qe.KPoints(mode="automatic", grid=(3, 3, 2), shift=(1, 0, 0)),
                       extra={"SYSTEM": "nosym = .true.", "CARDS": "HUBBARD {ortho-atomic}\nU Si-3p 1.0"})
    pw = qe_restart.parse_pw_input(text)
    assert pw.values["CONTROL"]["calculation"] == "relax" and pw.values["SYSTEM"]["nosym"] is True
    assert np.allclose(pw.cell, frame.box) and np.allclose(pw.positions, frame.positions, atol=1e-8)
    assert pw.fixed.tolist() == [True] + [False] * 7 and pw.labels == ["Si"] * 8
    assert pw.kpoints == {"mode": "automatic", "grid": (3, 3, 2), "shift": (1, 0, 0)}
    assert pw.cards.startswith("HUBBARD") and pw.species[0][0] == "Si"


STOPPED = """     Program PWSCF v.7.5 starts on  9Oct2026
     lattice parameter (alat)  =      10.2612  a.u.
!    total energy              =     -63.03264077 Ry
     Forces acting on atoms (cartesian axes, Ry/au):

     atom    1 type  1   force =     0.01  0.0  0.0
ATOMIC_POSITIONS (angstrom)
Si            0.0100000000        0.0000000000        0.0000000000    0   0   0
Si            0.0000000000        2.7150000000        2.7150000000
Si            2.7150000000        0.0000000000        2.7150000000
Si            2.7150000000        2.7150000000        0.0000000000
Si            1.3575000000        1.3575000000        1.3575000000
Si            1.3575000000        4.0725000000        4.0725000000
Si            4.0725000000        1.3575000000        4.0725000000
Si            4.0725000000        4.0725000000        1.3575000000

     Maximum CPU time exceeded

     max_seconds     =       3.00
=------------------------------------------------------------------------------=
   JOB DONE.
=------------------------------------------------------------------------------=
"""


def test_inspect_stopped_run(tmp_path):
    frame = _si8()
    values = qe.default_values()
    values["CONTROL"].update(calculation="relax", prefix="si8", outdir="./out")
    (tmp_path / "si8.pwi").write_text(qe.pw_input(frame, values, qe.species_from_elements(frame.elements),
                                                  qe.StructureOptions(), qe.KPoints()))
    (tmp_path / "si8.pwo").write_text(STOPPED)
    save = tmp_path / "out" / "si8.save"
    save.mkdir(parents=True)
    (save / "charge-density.dat").write_text("x")
    (save / "data-file-schema.xml").write_text('<atomic_structure nat="8"><atomic_positions>'
                                              + '<atom name="Si"/>' * 8 + "</atomic_positions>")
    (tmp_path / "out" / "si8.restart_scf").write_text("x")
    info = qe_restart.inspect_run(str(tmp_path))
    assert info.status == "stopped" and info.restartable and info.has_density and not info.has_wavefunctions
    assert info.prefix == "si8" and info.last_source == "last ionic step" and info.last_fixed[0]
    assert info.last_positions[0, 0] == pytest.approx(0.01)
    assert qe_restart.outdir_conflict(str(tmp_path), "./out", "si8", ["Si"] * 8) == ""
    assert "different structure" in qe_restart.outdir_conflict(str(tmp_path), "./out", "si8", ["Si"] * 2)
    dest = qe_restart.copy_save(str(save), str(tmp_path / "new" / "out"), "next", wavefunctions=False)
    assert sorted(os.listdir(dest)) == ["charge-density.dat", "data-file-schema.xml"]
    assert qe_restart.backup(str(tmp_path / "si8.pwo")).endswith("si8.pwo.1")
    assert not (tmp_path / "si8.pwo").exists()
    crashed = STOPPED.split("     Maximum CPU")[0]
    (tmp_path / "si8.pwo").write_text(crashed)
    os.utime(tmp_path / "si8.pwo", (1, 1))
    info = qe_restart.inspect_run(str(tmp_path))
    assert info.status == "crashed" and not info.restartable and info.last_positions is not None


# --------------------------------------------------------------------------------------------
# Dialog (offscreen)
# --------------------------------------------------------------------------------------------

@pytest.fixture
def qt_app(monkeypatch, tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setenv("SNOW_OFFLINE", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("SNOW_RUNS_DIR", str(tmp_path / "runs"))
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    yield app


def _dialog(frame, tmp_path):
    from snow.gui.app.qe_dialog import QEInputDialog
    d = QEInputDialog(frame, str(tmp_path))
    d.update_cost()
    d.update_symmetry(force=True)
    return d


def test_dialog_cost_symmetry_help_diff(qt_app, tmp_path):
    frame = Frame(["Si", "Si"], [[0, 0, 0], [A_SI / 4] * 3], box=FCC, pbc=(True, True, True))
    d = _dialog(frame, tmp_path)
    d.set_kpoints({"mode": "automatic", "grid": (6, 6, 6), "shift": (0, 0, 0)})
    d.update_cost()
    est = d.cost_panel.estimate
    assert est.nk == 16 and est.nk_exact and "PW/k" in d.cost_line.text()
    assert "48 symmetry operations" in d.symmetry_box.result.text()
    assert "pw.x will use 48" in d.symmetry_box.result.text() and "ibrav = 2" in d.symmetry_box.ibrav.text()
    assert "<b>ecutwfc</b>" in d.namelists["SYSTEM"].widgets["ecutwfc"].toolTip()
    d.namelists["SYSTEM"].help.show_key("startingpot")
    assert "startingpot" in d.namelists["SYSTEM"].help.browser.toPlainText()
    d.cost_panel.pools.setValue(32)
    assert any("pools" in w for w in d.cost_panel.estimate.warnings)
    d.cost_panel.pools.setValue(1)
    d.update_diff()
    kinds = {s for s, _ in d.highlighter.status}
    assert "changed" in kinds
    line = next(ln for ln in d.text.toPlainText().splitlines() if ln.strip().startswith("ecutwfc"))
    reference = d.text.toPlainText().replace(line, "  ecutwfc = 1234.0")
    d.set_diff_reference(text=reference)
    lines = d.text.toPlainText().splitlines()
    modified = [lines[k] for k, (s, _) in enumerate(d.highlighter.status) if s == "modified"]
    assert modified == [line]
    d.close()


def test_dialog_auto_setup_and_symmetrize(qt_app, tmp_path):
    el, cell, pos = _pt_slab(adsorbate=True)
    d = _dialog(Frame(el, pos, box=cell, pbc=(True, True, True)), tmp_path)
    d.update_suggestions()
    for k in range(d.auto_page.list.count()):
        if d.auto_page.suggestions[k].key in ("dipole", "kpoints", "vdw", "mixing", "occupations"):
            d.auto_page.list.item(k).setCheckState(qt_checked())
    d.apply_suggestions()
    text = d.text.toPlainText()
    assert "dipfield = .true." in text and "tefield = .true." in text and "edir = 3" in text
    assert "vdw_corr = 'grimme-d3'" in text and "mixing_mode = 'local-TF'" in text
    assert text.split("K_POINTS automatic\n")[1].split()[2] == "1"
    d.close()
    # a slightly distorted Si supercell: symmetrize gives pw.x the full symmetry back
    rng = np.random.default_rng(3)
    frame = Frame(["Si"] * 8, DIAMOND + rng.normal(0, 0.01, DIAMOND.shape), box=np.eye(3) * A_SI,
                  pbc=(True, True, True))
    d = _dialog(frame, tmp_path)
    d.symmetry_box.tolerance.setValue(0.1)
    d.update_symmetry(force=True)
    assert "Nearly symmetric" in d.symmetry_box.warnings.text()
    d.symmetrize_structure()
    d.update_symmetry(force=True)
    assert "pw.x will use 24" in d.symmetry_box.result.text() and d.frame is not d._viewport_frame
    d.reduce_structure("primitive")
    assert d.frame.n_atoms == 2 and "nat = 2" in d.text.toPlainText()
    d.revert_structure()
    assert d.frame is d._viewport_frame and "nat = 8" in d.text.toPlainText()
    d.close()


def qt_checked():
    from PySide6.QtCore import Qt
    return Qt.Checked


def test_dialog_restart_and_chain(qt_app, tmp_path):
    run = tmp_path / "old"
    run.mkdir()
    frame = _si8()
    values = qe.default_values()
    values["CONTROL"].update(calculation="relax", prefix="si8", outdir="./out")
    (run / "si8.pwi").write_text(qe.pw_input(frame, values, qe.species_from_elements(frame.elements),
                                             qe.StructureOptions(), qe.KPoints(mode="automatic", grid=(3, 3, 3))))
    (run / "si8.pwo").write_text(STOPPED)
    save = run / "out" / "si8.save"
    save.mkdir(parents=True)
    (save / "charge-density.dat").write_text("x")
    d = _dialog(frame, tmp_path)
    info = d.inspect_run(str(run))
    assert info.restartable and d.restart_page.continue_button.isEnabled()
    d.continue_run()
    text = d.text.toPlainText()
    assert "restart_mode = 'restart'" in text and "prefix = 'si8'" in text and "3 3 3" in text
    assert d.exec_page.dir_mode.currentData() == "fixed" and d.exec_page.directory.text() == str(run)
    d.geometry_from_run()
    assert np.allclose(d.frame.positions[0], [0.01, 0, 0]) and "restart_mode" not in d.text.toPlainText()
    assert d.structure_page.fix.isChecked()
    d.restart_page.reuse_density.setChecked(True)
    assert "startingpot = 'file'" in d.text.toPlainText() and d._reuse["source"] == str(save)
    d.restart_page.reuse_density.setChecked(False)
    assert "startingpot" not in d.text.toPlainText()
    files, steps = d.chain_files(d.values(), d.text.toPlainText(), "si8")
    assert [s["name"] for s in steps] == ["relax", "scf"]
    assert "calculation = 'scf'" in files["si8.scf.pwi"] and "calculation = 'relax'" in files["si8.relax.pwi"]
    d.close()
