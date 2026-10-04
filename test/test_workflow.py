"""Electronic structure workflow (Quantum ESPRESSO): inputs, carrying the relaxed structure, number of bands, band
paths, the driver with a fake pw.x, and a real run when pw.x and a carbon pseudopotential are available."""

import json
import os
import shutil
import sys

import numpy as np
import pytest

from snow.electronic import workflow as W
from snow.gui.core import qe
from snow.gui.core.frame import Frame

RELAX_OUT = """     lattice parameter (alat)  =       6.7400  a.u.
     number of electrons       =         8.00
Begin final coordinates
     new unit-cell volume =    300.00 a.u.^3

CELL_PARAMETERS (alat=  6.74000000)
   0.000000   0.510000   0.510000
   0.510000   0.000000   0.510000
   0.510000   0.510000   0.000000

ATOMIC_POSITIONS (alat)
C        0.000000000   0.000000000   0.000000000
C        0.250000000   0.250000000   0.250000000    0   0   0
End final coordinates
     JOB DONE.
"""


def diamond():
    from ase.build import bulk
    c = bulk("C", "diamond", a=3.567)
    return Frame(np.array(["C", "C"]), c.positions, box=c.cell.array, pbc=(True,) * 3)


def inputs(settings, prefix="c"):
    f = diamond()
    values = qe.default_values()
    values["CONTROL"]["prefix"] = prefix
    values["SYSTEM"]["occupations"] = "fixed"
    sp = qe.species_from_elements(f.elements)
    return W.workflow_inputs(f, values, sp, qe.StructureOptions(), qe.KPoints(mode="automatic", grid=(4, 4, 4)),
                             settings=settings)


def test_inputs_and_path():
    pytest.importorskip("ase")
    files, steps, info = inputs(W.WorkflowSettings(relax="vc-relax", band_density=10))
    assert [s["name"] for s in steps] == ["vc-relax", "scf", "nscf", "projwfc", "bands"]
    assert "calculation = 'vc-relax'" in files["c.vc-relax.pwi"] and "calculation = 'nscf'" in files["c.nscf.pwi"]
    assert "verbosity = 'high'" in files["c.bands.pwi"] and "K_POINTS crystal" in files["c.bands.pwi"]
    assert "filpdos = 'c'" in files["c.projwfc.in"]
    assert info["path"] == "GXWKGLUWLK,UX" and info["lattice"] == "FCC"
    labels = [info["labels"][k] for k in sorted(info["labels"], key=int)]
    assert labels[0] == "Γ" and labels[-3:] == ["K", "U", "X"]
    files, steps, _ = inputs(W.WorkflowSettings(dos=False, bands=False))
    assert [s["name"] for s in steps] == ["scf"]


def test_band_path_slab_and_generic():
    cell = np.diag([3.0, 3.0, 20.0])
    kpts, labels, path, _ = W.band_path(cell, (True, True, False), density=10)
    assert np.allclose(kpts[:, 2], 0) and len(labels) >= 3


def test_relaxed_structure_and_bands():
    cell, pos = W.relaxed_blocks(RELAX_OUT)
    rows = np.array([[float(x) for x in ln.split()] for ln in cell.splitlines()[1:]])
    assert np.allclose(rows[0], [0, 0.51 * 6.74 * W.BOHR, 0.51 * 6.74 * W.BOHR])
    assert pos.startswith("ATOMIC_POSITIONS angstrom") and pos.rstrip().endswith("0 0 0")   # fixed flags kept
    text = ("&SYSTEM\n  ecutwfc = 30\n/\nCELL_PARAMETERS angstrom\n 1 0 0\n 0 1 0\n 0 0 1\n\n"
            "ATOMIC_POSITIONS angstrom\n  C 0 0 0\n  C 1 1 1\n\nK_POINTS automatic\n  4 4 4 0 0 0\n")
    new = W.apply_structure(text, cell, pos)
    assert "K_POINTS automatic\n  4 4 4" in new and "C 1 1 1" not in new
    assert "nbnd = 12" in W.set_nbnd(new, 12) and W.set_nbnd(W.set_nbnd(new, 12), 14).count("nbnd") == 1
    assert W.bands_needed("number of Kohn-Sham states=  4\nnumber of electrons = 8.00\n", 1.3) == 10
    assert W.fermi_of("the Fermi energy is    5.1234 ev") == 5.1234


FAKE_PW = r'''
import re, sys
inp = open(sys.argv[sys.argv.index("-in") + 1]).read()
calc = re.search(r"calculation = '(\w+)'", inp)
calc = calc.group(1) if calc else "projwfc"
print("     Program PWSCF" if calc != "projwfc" else "     Program PROJWFC")
print("     number of Kohn-Sham states=  4\n     number of electrons = 8.00")
print("INPUT_ECHO_START"); print(inp); print("INPUT_ECHO_END")
if calc == "relax":
    print(open(sys.argv[-1] if False else "relax_tail.txt").read())
if calc in ("scf", "nscf"):
    print("     highest occupied level (ev):    10.0000")
if calc == "bands":
    print("     End of band structure calculation\n")
    for k in range(3):
        print(f"          k = 0.0000 0.0000 {0.1 * k:.4f} (  100 PWs)   bands (ev):\n\n    -5.0 9.0 9.5 10.0 14.0 15.0\n")
if calc == "projwfc":
    open("c.pdos_tot", "w").write("# E (eV)  dos(E)    pdos(E)\n 0.0 1.0 1.0\n 1.0 1.0 1.0\n")
print("     JOB DONE.")
'''


def test_driver_with_fake_pw(tmp_path):
    pytest.importorskip("ase")
    files, steps, info = inputs(W.WorkflowSettings(relax="relax", band_density=5))
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    (tmp_path / "relax_tail.txt").write_text(RELAX_OUT.replace("     JOB DONE.\n", ""))
    (tmp_path / "fake.py").write_text(FAKE_PW)
    cmd = [sys.executable, str(tmp_path / "fake.py"), "-in", "{input}"]
    cfg = dict(info, steps=steps, band_factor=1.3, stop_file="STOP_SNOW", commands={"pw.x": cmd, "projwfc.x": cmd})
    (tmp_path / "workflow_config.json").write_text(json.dumps(cfg))
    cwd = os.getcwd()
    try:
        res = W.run_workflow(str(tmp_path / "workflow_config.json"), log=lambda m: None)
    finally:
        os.chdir(cwd)
    assert [s["ok"] for s in res["steps"]] == [True] * 5
    scf_in = (tmp_path / "c.scf.pwi").read_text()
    assert "1.8189" in scf_in                          # relaxed cell (0.51 alat, alat = 6.74 bohr) carried over
    assert "0.8916636" in scf_in and "ATOMIC_POSITIONS angstrom" in scf_in    # 0.25 alat converted to Å
    assert "nbnd = 10" in (tmp_path / "c.nscf.pwi").read_text()
    assert res["pdos"].endswith("c.pdos_tot") and res["bands"].endswith("c.bands.pwo")
    assert json.loads((tmp_path / "workflow.json").read_text())["fermi"] == 10.0


def _carbon_pseudo():
    for d in (os.environ.get("ESPRESSO_PSEUDO", ""), os.path.expanduser("~/Software/Scientific/QE/pseudo")):
        if d and os.path.isfile(os.path.join(d, "C.UPF")):
            return d
    return None


@pytest.mark.skipif(not shutil.which("pw.x") or not shutil.which("projwfc.x") or not _carbon_pseudo(),
                    reason="needs pw.x, projwfc.x and C.UPF")
def test_real_diamond_workflow(tmp_path):
    from snow.electronic.bands import read_bands
    from snow.electronic.dos import integrated, read_dos
    f = diamond()
    values = qe.default_values()
    values["CONTROL"].update(prefix="c", pseudo_dir=_carbon_pseudo())
    values["SYSTEM"].update(ecutwfc=25.0, ecutrho=100.0, occupations="fixed")
    sp = qe.species_from_elements(f.elements)
    sp[0].pseudo = "C.UPF"
    files, steps, info = W.workflow_inputs(f, values, sp, qe.StructureOptions(),
                                           qe.KPoints(mode="automatic", grid=(3, 3, 3)),
                                           settings=W.WorkflowSettings(nscf_spacing=0.35, band_density=8))
    for name, text in files.items():
        (tmp_path / name).write_text(text)
    cfg = dict(info, steps=steps, band_factor=1.3, stop_file="STOP_SNOW",
               commands={"pw.x": ["pw.x", "-in", "{input}"], "projwfc.x": ["projwfc.x", "-in", "{input}"]})
    (tmp_path / "workflow_config.json").write_text(json.dumps(cfg))
    cwd = os.getcwd()
    try:
        res = W.run_workflow(str(tmp_path / "workflow_config.json"), log=lambda m: None)
    finally:
        os.chdir(cwd)
    assert all(s["ok"] for s in res["steps"])
    gap = read_bands(res["bands"]).gap()
    assert not gap["metal"] and 2.5 < gap["gap"] < 5.5
    dos = read_dos(res["pdos"], res["fermi"])
    assert abs(integrated(dos.energy, dos.total, gap["vbm"] + 0.3) - 8) < 0.3
