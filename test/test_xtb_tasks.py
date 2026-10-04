"""xTB options, the electronic properties and ML dataset scripts, sTDA parsing, thermochemistry and IR intensities."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

from snow.descriptors.vibrational import (ir_intensities, lorentzian_spectrum, principal_moments, rotor_geometry,
                                          thermochemistry)
from snow.gui.core import Frame, ase_run, xtb_tasks

STDA_OUT = """
 excitation energies, transition moments and TDA amplitudes
 state    eV      nm       fL        Rv(corr)
    1    4.518   274.4     0.0002     0.0000    -1.00(   7->   8) -0.05(   2->   8)  0.05(   4->   8)
    2    6.509   190.5     0.0295    -0.0000    -0.97(   7->   9)  0.18(   7->  10) -0.11(   7->  12)
    3    7.705   160.9     0.1204    -0.0000     0.97(   7->  10)  0.19(   7->   9)  0.12(   7->  13)

  alpha tensor
"""


def acetaldehyde():
    pos = np.array([[1.218, 0.361, 0.0], [0.0, 0.464, 0.0], [-0.477, 1.465, 0.0], [-0.948, -0.700, 0.0],
                    [-0.386, -1.634, 0.0], [-1.596, -0.653, 0.882], [-1.596, -0.653, -0.882]])
    return Frame(np.array(["O", "C", "H", "C", "H", "H", "H"]), pos)


def xtb_values(**changes):
    values = ase_run.default_values()["Calculator"]
    values["calculator"] = "xTB (tblite)"
    values.update(changes)
    return values


def test_xtb_calculator_options():
    imports, lines = ase_run.calculator_lines(xtb_values(), "")
    assert lines[-1] == "calc = tblite_calculator(method='GFN2-xTB', verbosity=0)"   # defaults are not passed
    _, lines = ase_run.calculator_lines(xtb_values(xtb_charge=-1, xtb_uhf=2, xtb_solvation="ALPB",
                                                   xtb_solvent="dmso", xtb_etemp=2000.0), "")
    assert ("charge=-1, multiplicity=3, solvation=('alpb', 'dmso'), electronic_temperature=2000.0"
            in lines[-1])
    assert any("def tblite_calculator" in line for line in lines)
    with pytest.raises(ValueError, match="GBSA has no parameters"):
        ase_run.calculator_lines(xtb_values(xtb_solvation="GBSA", xtb_solvent="octanol"), "")
    # a state saved before the new fields existed still works
    old = {k: v for k, v in xtb_values().items() if not k.startswith("xtb_") or k == "xtb_method"}
    assert ase_run.calculator_lines(old, "")[1][-1].startswith("calc = tblite_calculator(")


def test_props_script():
    props = {f.name: f.default for f in xtb_tasks.PROPS_FIELDS}
    props.update(uvvis=True, relax=True)
    text = xtb_tasks.props_script(acetaldehyde(), xtb_values(xtb_solvation="ALPB", xtb_solvent="water"), props)
    compile(text, "props.py", "exec")
    assert "IPEA_SHIFT = 4.8455" in text and "STDA_SOLVENT = 'h2o'" in text and "def run_stda" in text
    assert "glibc.rtld.execstack" in text                 # tblite scripts restart with the glibc tunable
    gfn1 = xtb_tasks.props_script(acetaldehyde(), xtb_values(xtb_method="GFN1-xTB"), props)
    assert "IPEA_SHIFT = 0.0" in gfn1
    with pytest.raises(ValueError, match="xTB"):
        xtb_tasks.props_script(acetaldehyde(), dict(xtb_values(), calculator="EMT (ASE)"), props)
    crystal = Frame(np.array(["Cu"]), np.zeros((1, 3)), box=np.eye(3) * 2.5, pbc=(True, True, True))
    with pytest.raises(ValueError, match="UV/Vis"):
        xtb_tasks.props_script(crystal, xtb_values(), props)


def test_parse_stda_and_uv_spectrum():
    energies, nm, f, rotatory = xtb_tasks.parse_stda(STDA_OUT)
    assert np.allclose(energies, [4.518, 6.509, 7.705]) and np.allclose(nm, [274.4, 190.5, 160.9])
    assert np.allclose(f, [0.0002, 0.0295, 0.1204]) and np.allclose(rotatory, 0)       # achiral
    assert len(xtb_tasks.parse_stda("no table")[0]) == 0
    grid = np.linspace(0, 15, 30001)
    eps = xtb_tasks.uv_spectrum(energies, f, grid, 0.3)
    assert np.trapezoid(eps, grid) == pytest.approx(28700 * f.sum(), rel=1e-4)        # area ∝ oscillator strength
    assert abs(grid[np.argmax(eps)] - 7.705) < 0.02


def test_ecd():
    # [6]helicene (sTDA-xTB): the bright band at 3.888 eV with R = -383.5, then +95.1 at 4.379 eV
    helicene = STDA_OUT.replace("    1    4.518   274.4     0.0002     0.0000",
                                "    1    3.888   318.9     0.7404  -383.4981")
    helicene = helicene.replace("    2    6.509   190.5     0.0295    -0.0000", "    2    4.379   283.1     0.2521    95.1343")
    energies, _, _, rotatory = xtb_tasks.parse_stda(helicene)
    assert np.allclose(rotatory, [-383.4981, 95.1343, -0.0])
    grid = np.linspace(2.0, 9.0, 20001)
    d_eps = xtb_tasks.ecd_spectrum(energies, rotatory, grid, 0.3)
    assert abs(grid[np.argmin(d_eps)] - 3.888) < 0.02 and d_eps.min() < 0 < d_eps.max()
    # area of a band: E R / 22.96 (Stephens-Harada), and the mirror image has the opposite spectrum
    single = xtb_tasks.ecd_spectrum([4.0], [100.0], grid, 0.3)
    assert np.trapezoid(single, grid) == pytest.approx(4.0 * 100.0 / 22.96, rel=1e-4)
    assert np.allclose(xtb_tasks.ecd_spectrum(energies, -rotatory, grid, 0.3), -d_eps)


def test_dataset_script():
    ds = {f.name: f.default for f in xtb_tasks.DATASET_FIELDS}
    text = xtb_tasks.dataset_script(acetaldehyde(), xtb_values(), ds)
    compile(text, "dataset.py", "exec")
    assert "TEMPERATURES = [300.0, 600.0, 1000.0]" in text and "REF_forces" in text
    with pytest.raises(ValueError, match="Temperatures"):
        xtb_tasks.parse_temperatures("300 hot")
    with pytest.raises(ValueError, match="positive"):
        xtb_tasks.parse_temperatures("0")
    command = xtb_tasks.mace_command({"train_file": "train.extxyz", "valid_file": None}, "/data")
    assert "--train_file=/data/train.extxyz" in command and "--valid_fraction=0.1" in command
    assert "--energy_key=REF_energy" in command


def test_dataset_runs_with_emt(tmp_path):
    """The dataset script end to end with a calculator available everywhere (EMT)."""
    pytest.importorskip("ase")
    pos = np.array([[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5], [2.5, 2.5, 0], [1.25, 1.25, 1.8]], float)
    frame = Frame(np.array(["Cu", "Cu", "Au", "Cu", "Au", "Cu"]), pos)
    ds = {f.name: f.default for f in xtb_tasks.DATASET_FIELDS}
    ds.update(temperatures="300 900", steps=40, sample_every=10, rattle=4, validation=0.2)
    values = ase_run.default_values()["Calculator"]
    values["calculator"] = "EMT (ASE)"
    (tmp_path / "dataset.py").write_text(xtb_tasks.dataset_script(frame, values, ds))
    lines = [str(frame.n_atoms), ""] + [f"{e} {p[0]} {p[1]} {p[2]}" for e, p in zip(frame.elements, pos)]
    (tmp_path / "structure.xyz").write_text("\n".join(lines) + "\n")
    subprocess.run([sys.executable, "dataset.py"], cwd=tmp_path, check=True, capture_output=True, timeout=300)
    summary = json.loads((tmp_path / "dataset.json").read_text())
    assert summary["kinds"]["md"] == 8 and summary["kinds"]["rattled"] == 4 and summary["kinds"]["relaxed"] == 1
    assert summary["n_train"] + summary["n_valid"] == sum(summary["kinds"].values())
    from ase.io import read
    train = read(tmp_path / "train.extxyz", ":")
    assert len(train) == summary["n_train"] and "REF_energy" in train[0].info and "REF_forces" in train[0].arrays


def test_thermochemistry_matches_ase():
    pytest.importorskip("ase")
    from ase.build import molecule
    from ase.thermochemistry import HarmonicThermo, IdealGasThermo
    water = molecule("H2O")
    vib = np.array([1538.7, 3643.4, 3651.8]) * 1.239841984e-4
    ref = IdealGasThermo(vib_energies=vib, potentialenergy=-137.9, atoms=water, geometry="nonlinear",
                         symmetrynumber=2, spin=0)
    mine = thermochemistry(vib, 298.15, -137.9, "nonlinear", water.get_masses(), water.positions, 2, 0)
    assert mine["free_energy"] == pytest.approx(ref.get_gibbs_energy(298.15, 101325.0, verbose=False), abs=1e-6)
    assert mine["enthalpy"] == pytest.approx(ref.get_enthalpy(298.15, verbose=False), abs=1e-6)
    harmonic = HarmonicThermo(vib_energies=vib, potentialenergy=-137.9)
    mine = thermochemistry(vib, 500.0, -137.9)
    assert mine["free_energy"] == pytest.approx(harmonic.get_helmholtz_energy(500.0, verbose=False), abs=1e-6)
    # Sackur-Tetrode: argon at 298.15 K and 1 bar, 154.8 J/(mol K)
    argon = thermochemistry([], 298.15, 0.0, "monatomic", [39.948], [[0, 0, 0]], pressure=1e5)
    assert argon["entropy"] * 96485.33212 == pytest.approx(154.8, abs=0.1)
    # quasi-RRHO: a soft mode raised to the cutoff lowers the entropy
    soft = np.array([5.0, 1500.0]) * 1.239841984e-4
    assert thermochemistry(soft, 300, low_cutoff_cm=50)["entropy"] < thermochemistry(soft, 300)["entropy"]
    assert rotor_geometry([12.0, 16.0, 16.0], [[0, 0, 0], [0, 0, 1.16], [0, 0, -1.16]]) == "linear"
    assert rotor_geometry(water.get_masses(), water.positions) == "nonlinear"
    assert np.all(np.diff(principal_moments(water.get_masses(), water.positions)) >= 0)


def test_ir_intensities_and_spectrum():
    # one coordinate of mass m with dμ/dx = q: intensity = q²/m in (e²/amu), converted to km/mol
    derivatives = np.zeros((3, 3))
    derivatives[0, 0] = 0.5                          # moving the atom along x changes μx by 0.5 e·Å/Å
    km_mol = ir_intensities(derivatives, np.eye(3), [4.0])
    assert km_mol[0] == pytest.approx(0.25 / 4 * 4.80320471 ** 2 * 42.2561) and np.allclose(km_mol[1:], 0)
    grid = np.linspace(0, 4000, 4001)
    spectrum = lorentzian_spectrum([1000.0, 3000.0], grid, 20.0, [10.0, 5.0])
    assert spectrum[1000] == pytest.approx(10.0, rel=1e-3) and spectrum[3000] == pytest.approx(5.0, rel=1e-3)


def test_stda_component(tmp_path, monkeypatch):
    from snow.gui.core import components as C
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    comp = C.COMPONENTS["stda"]
    assert not C.is_installed(comp)
    steps = C.install_commands(["stda"], None)
    assert len(steps) == 1 and callable(steps[0][1])                     # a download, no package manager

    class Response:
        def __init__(self, url):
            self.data = url.encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self.data
    monkeypatch.setattr(C.urllib.request, "urlopen", lambda request, timeout=0: Response(request.full_url))
    assert C.run_steps(steps, log=lambda line: None)
    assert C.is_installed(comp)
    assert os.access(os.path.join(C.tools_dir("stda"), "stda"), os.X_OK)
    assert os.path.isfile(os.path.join(C.tools_dir("stda"), ".param_gbsa_h2o"))
    monkeypatch.setenv("PATH", "/usr/bin")
    C.activate()
    assert shutil.which("xtb4stda") == os.path.join(C.tools_dir("stda"), "xtb4stda")
    assert xtb_tasks.stda_executables() is not None
    assert C.run_steps(C.remove_commands(["stda"], None), log=lambda line: None)
    assert not os.path.exists(C.tools_dir("stda"))
