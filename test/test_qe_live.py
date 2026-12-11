"""Live monitor of Quantum ESPRESSO runs (snow.gui.core.qe_live): incremental parsing, plots, estimates, warnings."""
import time

import json
import os

import pytest

from snow.gui.core import qe_live as L

HERE = os.path.join(os.path.dirname(__file__), "qe_outputs")


def _feed_in_pieces(parser, path, tmp_path, pieces=7):
    """Copy `path` into a growing file, `pieces` chunks (cut mid-line), reading it with a Tail after each one."""
    text = open(path).read()
    out = tmp_path / os.path.basename(path)
    out.write_text("")
    tail = L.Tail(str(out))
    size = len(text) // pieces + 1
    for k in range(pieces):
        with open(out, "a") as f:
            f.write(text[k * size:(k + 1) * size])
        lines, reset = tail.read()
        assert not reset
        parser.feed(lines)
    with open(out, "a") as f:
        f.write("\n")
    parser.feed(tail.read()[0])
    return parser


def _whole(parser, path):
    parser.feed(open(path).read().splitlines())
    return parser


def test_pw_relax_incremental_equals_whole(tmp_path):
    a = _feed_in_pieces(L.PwLive(), os.path.join(HERE, "o2_relax.out"), tmp_path)
    b = _whole(L.PwLive(), os.path.join(HERE, "o2_relax.out"))
    assert a.ionic == b.ionic and len(a.ionic) > 2
    assert [c["acc"] for c in a.scf_done] == [c["acc"] for c in b.scf_done]
    s = a.summary()
    assert s["kind"] == "relax"
    titles = [p["title"] for p in s["plots"]]
    assert titles[0].startswith("SCF accuracy") and "Max force" in titles and "Total energy" in titles
    assert "SCF iterations per ionic step" in titles
    force = next(p for p in s["plots"] if p["title"] == "Max force")
    assert force["logy"] and force["target"] == pytest.approx((a.forc_thr or 1e-3) * L.RY_BOHR)
    if a.done:
        assert s["fraction"] == 1.0 and s["eta"] == 0.0


def test_pw_vc_relax_pressure_volume():
    p = _whole(L.PwLive(), os.path.join(HERE, "pd_vc.out"))
    s = p.summary()
    assert s["kind"] == "vc-relax"
    titles = [x["title"] for x in s["plots"]]
    assert "Pressure" in titles and "Cell volume" in titles


def test_pw_md():
    p = _whole(L.PwLive(), os.path.join(HERE, "o2_md.out"))
    assert p.kind == "md" and len(p.ionic) > 2
    assert any(x["title"] == "Temperature" for x in p.plots())


def _scf_text(accuracies, beta=0.7, mode="plain", smearing=True, start_cpu=1.0, dt=2.0):
    head = ["     Program PWSCF v.7.5 starts on " + time.strftime("%e%b%Y at %k:%M:%S ") ,
            "     scf convergence threshold =      1.0E-08",
            "     mixing beta               =       %.4f" % beta,
            "     number of iterations used =            8  %s     mixing" % mode,
            "     number of k points=     4" + ("  Gaussian smearing, width (Ry)=  0.0005" if smearing else ""),
            "     total cpu time spent up to now is        0.5 secs", ""]
    body = []
    for k, a in enumerate(accuracies, 1):
        body += [f"     iteration #{k:3d}     ecut=    25.00 Ry     beta= {beta:.2f}",
                 "     Davidson diagonalization with overlap",
                 f"     total cpu time spent up to now is {start_cpu + dt * k:10.1f} secs", "",
                 "     total energy              =    -249.80187487 Ry",
                 f"     estimated scf accuracy    <    {a:.8f} Ry", ""]
    return head + body


def test_scf_estimate_from_convergence_rate():
    p = L.PwLive("&ELECTRONS\n conv_thr = 1e-8\n/\n")
    p.feed(_scf_text([1e-1, 1e-2, 1e-3, 1e-4]))
    eta, note = p.eta()
    assert p.scf_left() == 4                      # one decade per iteration down to 1e-8
    assert eta == pytest.approx(4 * 2.0, rel=0.3) and "per SCF iteration" in note
    assert 0.3 < p.fraction() < 0.6
    assert not [w for w in p.warning_list() if w["level"] != "info"]


def test_scf_not_converging_warning():
    import math
    acc = [0.4 * (1 + 0.8 * math.sin(k)) * 10 ** (k / 10) for k in range(20)]      # oscillating, growing
    p = L.PwLive("occupations = 'smearing'\nmixing_beta = 0.95\n")
    p.feed(_scf_text(acc, beta=0.95))
    w = [x for x in p.warning_list() if x["title"].startswith("SCF")]
    assert w and w[0]["level"] == "warning"
    assert "mixing_beta" in w[0]["hint"] and "local-TF" in w[0]["hint"] and "degauss" in w[0]["hint"]
    assert p.eta()[0] is None and p.scf_left() is None
    p.feed(["     convergence NOT achieved after  20 iterations: stopping"])
    assert any(x["level"] == "error" and x["title"] == "SCF not converged" for x in p.warning_list())


def test_errors_and_crashes():
    p = L.PwLive()
    p.feed(["     negative rho (up, down):  2.5E-01 0.000E+00",
            "     WARNING: integrated charge=     8.00009921, expected=     8.00000000",        # harmless
            " %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%",
            "     Error in routine cdiaghg (21):",
            "     S matrix not positive definite",
            " %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%",
            "MPI_ABORT was invoked on rank 1 in communicator MPI_COMM_WORLD",
            "forrtl: severe (41): insufficient virtual memory"])
    titles = [w["title"] for w in p.warning_list()]
    assert "Negative charge density" in titles
    assert not any("charge differs" in t for t in titles)
    assert any("S matrix" in t for t in titles) and p.error
    assert any(t.startswith("MPI") for t in titles) and "Out of memory" in titles
    assert p.warning_list()[0]["level"] == "error"


def test_nscf_kpoints_rate():
    lines = ["     number of k points=   100", "     Band Structure Calculation"]
    for k in range(1, 21):
        lines += [f"     Computing kpt #:  {k:4d}  of   100", f"     total cpu time spent up to now is {k * 0.5:8.1f} secs"]
    p = L.PwLive("calculation = 'nscf'\n")
    p.feed(lines)
    eta, note = p.eta()
    assert eta == pytest.approx(80 * 0.5, rel=0.05) and "k-point" in note
    assert p.fraction() == pytest.approx(0.2)
    assert any(x["title"] == "k-points" for x in p.plots())
    assert "k-point 20/100" in p.detail()


PH = """
     Program PHONON v.7.5 starts on  9Oct2026 at  9:40:00
     Dynamical matrices for ( 2, 2, 2)  uniform grid of q-points
     (   3 q-points):
     Calculation of q =    0.0000000   0.0000000   0.0000000
     convergence threshold     =      1.0E-14
     There are    2 irreducible representations
     Representation #   1 mode #   1
     Self-consistent Calculation
      iter #   1 total cpu time :     1.0 secs   av.it.:   6.1
      thresh= 1.000E-02 alpha_mix =  0.700 |ddv_scf|^2 =  1.091E-06
      iter #   2 total cpu time :     2.0 secs   av.it.:  10.1
      thresh= 1.045E-04 alpha_mix =  0.700 |ddv_scf|^2 =  8.720E-10
      iter #   3 total cpu time :     3.0 secs   av.it.:  10.1
      thresh= 1.045E-04 alpha_mix =  0.700 |ddv_scf|^2 =  8.720E-15
     End of self-consistent calculation
     Convergence has been achieved
     Representation #   2 mode #   2
     Self-consistent Calculation
      iter #   1 total cpu time :     4.0 secs   av.it.:   6.1
      thresh= 1.000E-02 alpha_mix =  0.700 |ddv_scf|^2 =  1.091E-06
"""


def test_ph_progress():
    p = L.PhLive()
    p.feed(PH.splitlines())
    s = p.summary()
    assert p.nq == 3 and p.iq == 1 and p.nirr == 2 and p.tr2 == 1e-14
    assert s["fraction"] == pytest.approx((0 + 0.5) / 3)
    assert s["plots"][0]["logy"] and s["plots"][0]["target"] == 1e-14
    assert "q-point 1/3" in s["detail"] and "representation 2/2" in s["detail"]
    assert s["eta"] is not None and s["eta"] > 0


HP = """
     conv. thresh. for chi     =       1.0E-06
     Atoms which will be perturbed:

        1   Ni        58.6934   tau( 1) = (  0.00000  0.00000  0.00000  )
        2   Ni        58.6934   tau( 2) = (  0.50000  0.50000  0.50000  )

                          PERTURBED ATOM #    1
     The grid of q-points ( 1, 1, 1)  (  1 q-points ) :
     Calculation for q #   1 = (   0.0000000   0.0000000   0.0000000 )
      atom #  1   q point #   1   iter #   1
      chi:   1  -0.4678525500
      Total CPU time :     1.1 s
      atom #  1   q point #   1   iter #   2
      chi:   1  -0.3495238752   residue:    0.1183286748
      chi:   2   0.2782138933   residue:    0.1171321346
      Total CPU time :     1.8 s
      atom #  1   q point #   1   iter #   3
      chi:   1  -0.3495238752   residue:    0.0183286748
      Total CPU time :     2.4 s
"""


def test_hp_progress():
    p = L.HpLive()
    p.feed(HP.splitlines())
    assert p.n_pert == 2 and p.nq == 1 and p.atom == 1
    s = p.summary()
    assert s["plots"][0]["y"] == [pytest.approx(0.1183286748), pytest.approx(0.0183286748)]
    assert "perturbed atom 1/2" in s["detail"]


def test_kpoints_of_input():
    assert L.kpoints_of_input("K_POINTS automatic\n 4 4 2 0 0 0\n") == (None, 32)
    assert L.kpoints_of_input("K_POINTS {gamma}\n") == (1, None)
    assert L.kpoints_of_input("K_POINTS crystal\n 3\n 0 0 0 1\n 0.5 0 0 1\n 0 .5 0 1\n") == (3, None)
    assert L.kpoints_of_input("K_POINTS crystal_b\n 3\n 0 0 0 20\n 0.5 0 0 10\n 0 .5 0 1\n") == (31, None)


def test_workflow_monitor(tmp_path):
    """Stages, history, overall estimate and step switching of a workflow directory followed incrementally."""
    d = tmp_path
    steps = [{"name": "scf", "program": "pw.x", "input": "s.scf.pwi", "output": "s.scf.pwo"},
             {"name": "nscf", "program": "pw.x", "input": "s.nscf.pwi", "output": "s.nscf.pwo"},
             {"name": "projwfc", "program": "projwfc.x", "input": "s.projwfc.in", "output": "s.projwfc.out"}]
    (d / "workflow_config.json").write_text(json.dumps({"prefix": "s", "steps": steps}))
    (d / "s.scf.pwi").write_text("&CONTROL\n calculation='scf'\n/\nK_POINTS automatic\n 4 4 4 0 0 0\n")
    (d / "s.nscf.pwi").write_text("&CONTROL\n calculation='nscf'\n/\nK_POINTS automatic\n 8 8 8 0 0 0\n")
    (d / "s.projwfc.in").write_text("&PROJWFC\n/\n")
    (d / "workflow.log").write_text("=== Step 1/3: scf (pw.x -in s.scf.pwi) ===\n")
    (d / "s.scf.pwo").write_text("\n".join(_scf_text([1e-1, 1e-2, 1e-3])) + "\n")
    m = L.QEMonitor(str(d), str(d / "s.scf.pwo"))
    info = m.progress(str(d))
    assert [s[1] for s in info["stages"]] == ["active", "pending", "pending"]
    assert info["plots"][0]["title"].startswith("SCF accuracy") and len(info["plots"][0]["x"]) == 3
    assert "scf" in info["eta"] and "workflow" in info["eta"] and "estimate" in info["eta"]
    with open(d / "s.scf.pwo", "a") as f:
        f.write("\n".join(_scf_text([1e-4, 1e-5])[7:]) + "\n!    total energy              =     -15.7 Ry\n"
                "     convergence has been achieved in   5 iterations\n"
                "     PWSCF        :      12.00s CPU      13.00s WALL\n   JOB DONE.\n")
    with open(d / "workflow.log", "a") as f:
        f.write("=== Step 2/3: nscf (pw.x -in s.nscf.pwi) ===\n")
    (d / "s.nscf.pwo").write_text("     number of k points=   100\n     Band Structure Calculation\n"
                                  + "".join(f"     Computing kpt #:  {k}  of   100\n"
                                            f"     total cpu time spent up to now is {k:6.1f} secs\n"
                                            for k in range(1, 11)))
    info = m.progress(str(d))
    assert [s[1] for s in info["stages"]] == ["done", "active", "pending"]
    assert [h["name"] for h in info["history"]] == ["1. scf", "2. nscf"]
    assert info["history"][0]["plots"][0]["title"].startswith("SCF accuracy")
    assert info["plots"][0]["title"] == "k-points"
    assert 0.1 < info["fraction"] < 0.99           # weighted by the time of the steps (nscf is the longest)
    assert "nscf" in info["eta"] and "≈" in info["eta"]
    with open(d / "workflow.log", "a") as f:
        f.write("Step nscf failed (exit code 1); see s.nscf.pwo\nWorkflow finished in 30 s\n")
    with open(d / "s.nscf.pwo", "a") as f:
        f.write(" %%%%%%%%%%%%%%\n     Error in routine efermig (1):\n     too few bands\n %%%%%%%%%%%%%%\n")
    info = m.progress(str(d))
    assert info["stages"][1][1] == "error" and not info["finished"]
    assert any("Too few bands" in w["title"] and "nbnd" in w["hint"] for w in info["warnings"])


def test_single_run_monitor(tmp_path):
    out = tmp_path / "snow.pwo"
    (tmp_path / "snow.pwi").write_text("&CONTROL\n calculation = 'relax'\n/\n")
    out.write_text(open(os.path.join(HERE, "o2_relax.out")).read())
    m = L.QEMonitor(str(tmp_path), str(out))
    info = None
    for _ in range(3):
        info = m.progress(str(tmp_path))
    assert info["stages"][1][0] == "Ionic steps"
    assert len(info["plots"]) >= 3 and info["plot"] is info["plots"][0]


def test_live_output_uses_the_monitor(tmp_path):
    from snow.gui.core.qe_output import read_pw_output
    from snow.gui.core.runners import LiveOutput
    out = tmp_path / "snow.pwo"
    out.write_text(open(os.path.join(HERE, "o2_relax.out")).read())
    run = LiveOutput(str(out), read_pw_output, "pw.x", "qe-out")
    assert run.update(force=True) > 0
    info = run.progress(str(tmp_path))
    assert info["plots"] and info["stages"]


def test_stage_panel_multiple_plots(tmp_path):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from snow.gui.app.lammps_live import StageProgress
    p = _whole(L.PwLive(), os.path.join(HERE, "o2_relax.out"))
    plots = p.plots()
    warn = [{"level": "warning", "title": "SCF not converging", "text": "it 30", "hint": "lower mixing_beta",
             "count": 2}]
    info = {"stages": [("scf", "done", ""), ("relax", "active", "ionic step 3")], "plots": plots,
            "plot": plots[0], "fraction": 0.5, "eta": "≈ 2 min (estimate)", "finished": False, "files": [],
            "warnings": warn,
            "history": [{"index": 1, "name": "1. scf", "plots": plots[:1], "warnings": [], "state": "done"},
                        {"index": 2, "name": "2. relax", "plots": plots, "warnings": warn, "state": "active"}],
            "current": 2}
    w = StageProgress()
    w.update_from(info, None, True)
    app.processEvents()
    assert len(w.figure.axes) == len(plots)
    assert not w.warnings.isHidden() and "mixing_beta" in w.warnings.text()
    assert not w.step_combo.isHidden() and w.step_combo.count() == 3
    assert "Time left" in w.detail.text()
    w.step_combo.setCurrentIndex(1)
    w._replot()
    assert len(w.figure.axes) == 1 and w.warnings.isHidden()
    w.update_from(dict(info, plots=None, history=[], warnings=[]), None, True)   # old-style progress dicts
    assert w.step_combo.isHidden()
