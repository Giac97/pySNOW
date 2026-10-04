"""Convergence scans (Quantum ESPRESSO): values, inputs, parsing and the suggested value."""

import numpy as np
import pytest

from snow.electronic import convergence as C


def test_parse_values():
    assert C.parse_values("25:40:5", "ecutwfc") == [25, 30, 35, 40]
    assert C.parse_values("0.2 0.4, 0.3", "kpoints") == [0.4, 0.3, 0.2]
    with pytest.raises(ValueError):
        C.parse_values("", "ecutwfc")


def test_analyse_suggestion():
    scan = C.ScanSettings("ecutwfc", [20, 30, 40, 50, 60], energy_tol=1.0, force_tol=10, pressure_tol=1.0)
    e = [-100.0, -100.05, -100.0035, -100.0006, -100.0]      # eV, 2 atoms
    pts = [{"value": v, "label": f"{v}", "energy": en, "n_atoms": 2, "max_force": 0.01, "pressure": 0.1 * (60 - v)
            / 10} for v, en in zip(scan.values, e)]
    a = C.analyse(pts, scan)
    assert a["suggested"]["label"] == "50"       # 40 Ry: 1.75 meV/atom; 50 Ry: 0.3 meV/atom and 0.1 kbar
    assert a["rows"][3]["converged"] and not a["rows"][2]["converged"]
    assert C.analyse(pts[:1], scan)["suggested"] is None


def test_parse_scf_and_inputs():
    text = """     number of atoms/cell      =            2
!    total energy              =     -22.75000000 Ry
     atom    1 type  1   force =     0.00100000    0.00000000    0.00000000
     atom    2 type  1   force =    -0.00100000    0.00000000    0.00000000
          total   stress  (Ry/bohr**3)                   (kbar)     P=      -12.50
     highest occupied level (ev):    13.6437
     PWSCF        :      1.20s CPU      1.50s WALL
"""
    out = C.parse_scf(text)
    assert abs(out["energy"] + 22.75 * C.RY) < 1e-9 and out["n_atoms"] == 2
    assert abs(out["max_force"] - 0.001 * C.RY / 0.529177210903) < 1e-9
    assert out["pressure"] == -12.5 and out["fermi"] == 13.6437 and out["wall"] == 1.5
    ase_build = pytest.importorskip("ase.build")
    from snow.gui.core import qe
    from snow.gui.core.frame import Frame
    c = ase_build.bulk("C", "diamond", a=3.567)
    f = Frame(np.array(["C", "C"]), c.positions, box=c.cell.array, pbc=(True,) * 3)
    values = qe.default_values()
    sp = qe.species_from_elements(f.elements)
    files, steps = C.scan_inputs(f, values, sp, qe.StructureOptions(), qe.KPoints(mode="automatic"),
                                 scan=C.ScanSettings("ecutwfc", [30, 40], dual=4))
    assert len(steps) == 2 and "ecutrho = 160.0" in files[steps[1]["input"]] and "outdir = './out_01'" in \
        files[steps[1]["input"]]
    files, steps = C.scan_inputs(f, values, sp, qe.StructureOptions(), qe.KPoints(mode="automatic"),
                                 scan=C.ScanSettings("kpoints", [0.5, 0.49, 0.3]))
    assert len(steps) == 2 and steps[0]["label"] != steps[1]["label"]          # same grid computed once
