"""Readers of SIESTA, GPAW and LAMMPS outputs (fixtures produced in the development of the input generators)."""

import os

import numpy as np
import pytest

from snow.gui.core.gpaw_output import read_gpaw_output
from snow.gui.core.io import detect_format, open_source
from snow.gui.core.lammps_output import read_lammps_dump, read_lammps_log, read_lammps_run
from snow.gui.core.siesta_output import read_siesta_output

HERE = os.path.join(os.path.dirname(__file__), "run_outputs")


def path(name):
    return os.path.join(HERE, name)


def test_detection():
    assert detect_format(path("siesta_o2.out")) == "siesta-out"
    assert detect_format(path("gpaw_o2_md.txt")) == "gpaw-out"
    assert detect_format(path("log.lammps")) == "lammps-log"
    assert detect_format(path("trajectory.lammpstrj")) == "lammps-dump"


def test_siesta():
    out = read_siesta_output(path("siesta_o2.out"))
    assert out.code == "SIESTA" and out.calculation == "relax" and out.status == "done" and len(out.steps) == 3
    assert np.allclose(out.steps[0].positions[1], [3.6, 3.55, 4.82])        # input geometry
    assert np.allclose(out.steps[-1].positions[1], [3.59837078, 3.54951398, 4.79212127], atol=1e-5)  # 'Final'
    assert out.steps[-1].energy == pytest.approx(-893.052815)
    assert out.steps[0].magnetization == pytest.approx(2.0) and out.steps[0].fixed.tolist() == [True, False]
    assert out.steps[0].max_force() == pytest.approx(1.824525) and out.steps[0].n_scf > 3


def test_gpaw():
    out = read_gpaw_output(path("gpaw_o2_md.txt"))
    assert out.code == "GPAW" and out.status == "done" and out.version == "26.7.0"
    assert out.pbc == (False, False, False) and len(out.steps) >= 4
    last = out.steps[-1]
    assert last.forces.shape == (2, 3) and last.positions.shape == (2, 3)
    assert last.energy == pytest.approx(4.576801) and last.n_scf > 3 and last.fermi is not None


def test_lammps():
    frames = read_lammps_dump(path("trajectory.lammpstrj"))
    assert len(frames) == 2 and frames[0]["elements"][0] == "Pt" and frames[0]["forces"].shape == (309, 3)
    log = read_lammps_log(path("log.lammps"))
    assert log["minimize"] and log["status"] == "done" and "PotEng" in log["thermo"]
    for start in ("trajectory.lammpstrj", "log.lammps"):
        out = read_lammps_run(path(start))
        assert out.calculation == "minimize" and len(out.steps) == 2
        assert out.steps[-1].energy == pytest.approx(-1643.91) and out.steps[0].extra["Timestep"] == 0
        assert out.pbc == (False, False, False)


def test_sources_and_frames():
    for name, code in (("siesta_o2.out", "SIESTA"), ("gpaw_o2_md.txt", "GPAW"), ("log.lammps", "LAMMPS")):
        source = open_source(path(name))
        frame = source.get_frame(source.n_frames - 1)
        assert source.output.code == code and "Energy (eV)" in frame.attributes and "Run: energy" in frame.tables
    lammps = open_source(path("trajectory.lammpstrj")).get_frame(1)
    assert "Force" in lammps.properties and any(t.startswith("Thermo:") for t in lammps.tables)
