import os
import stat
import subprocess
import time

import numpy as np
import pytest

from snow.gui.core import lammps_input, lammps_run
from snow.gui.core.frame import Frame
from snow.gui.core.lammps_output import DumpFollower, read_lammps_dump
from snow.gui.core.qe import StructureOptions


def _frame_text(step, positions):
    lines = ["ITEM: TIMESTEP", str(step), "ITEM: NUMBER OF ATOMS", str(len(positions)),
             "ITEM: BOX BOUNDS pp pp pp", "0 10", "0 10", "0 10", "ITEM: ATOMS id type element x y z"]
    lines += [f"{k + 1} 1 Au {p[0]} {p[1]} {p[2]}" for k, p in enumerate(positions)]
    return "\n".join(lines) + "\n"


def test_dump_follower_reads_complete_frames_only(tmp_path):
    path = tmp_path / "traj.lammpstrj"
    follower = DumpFollower(str(path))
    assert follower.read_new() == []
    pos = np.arange(9.0).reshape(3, 3)
    first, second = _frame_text(0, pos), _frame_text(10, pos + 1)
    path.write_text(first + second[:57])           # second frame cut in the middle of a line
    frames = follower.read_new()
    assert [f["step"] for f in frames] == [0]
    with open(path, "a") as f:
        f.write(second[57:])
    frames = follower.read_new()
    assert [f["step"] for f in frames] == [10] and np.allclose(frames[0]["positions"], pos + 1)
    assert follower.read_new() == []
    path.write_text(_frame_text(5, pos))            # rewritten by a new run
    assert [f["step"] for f in follower.read_new()] == [5]
    assert [f["step"] for f in read_lammps_dump(str(path))] == [5]


def test_live_run_attaches_late_thermo(tmp_path):
    run = lammps_run.LiveLammpsRun(str(tmp_path))
    pos = np.zeros((2, 3)) + [[0, 0, 0], [2.5, 0, 0]]
    (tmp_path / "trajectory.lammpstrj").write_text(_frame_text(0, pos) + _frame_text(100, pos))
    log = tmp_path / "log.lammps"
    log.write_text("LAMMPS (22 Jul 2025)\nrun 1000\nStep Temp PotEng\n0 300 -5.0\n")
    assert run.update() == 2
    assert run.output.steps[0].energy == -5.0 and run.output.steps[1].energy is None
    with open(log, "a") as f:
        f.write("100 290 -5.5\n")
    assert run.update() == 0
    assert run.output.steps[1].energy == -5.5 and run.output.steps[1].temperature == 290
    assert run.last_thermo() == {"Temp": 290.0, "PotEng": -5.5} and run.last_timestep == 100
    with open(log, "a") as f:
        f.write("Loop time of 1.0 on 1 procs\nTotal wall time: 0:00:01\n")
    run.finish(0)
    assert run.output.status == "done"


def _fake_lmp(tmp_path, text, name="lmp"):
    path = tmp_path / name
    path.write_text("#!/bin/sh\ncat <<'EOF'\n" + text + "\nEOF\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return str(path)


@pytest.mark.skipif(os.name != "posix", reason="shell script executable")
def test_probe_and_command(tmp_path):
    text = ("Large-scale Atomic/Molecular Massively Parallel Simulator - 22 Jul 2025 - Update 6\n\n"
            "MPI v1.0: LAMMPS MPI STUBS for LAMMPS version 22 Jul 2025\n\nInstalled packages:\n\n"
            "KSPACE MANYBODY OPENMP\n\nList of individual style options included in this LAMMPS executable\n\n"
            "* Pair styles:\n\neam            eam/alloy       eam/fs          lj/cut\n\n* Bond styles:\n\nharmonic\n")
    exe = lammps_run.probe(_fake_lmp(tmp_path, text))
    assert exe.ok and exe.version == "22 Jul 2025 - Update 6" and not exe.mpi and exe.openmp
    assert exe.pair_styles == {"eam", "eam/alloy", "eam/fs", "lj/cut"} and "harmonic" not in exe.pair_styles
    argv, env = lammps_run.command(exe, threads=4)
    assert argv[1:] == ["-in", "in.lammps", "-log", "log.lammps", "-nocite", "-sf", "omp", "-pk", "omp", "4"]
    assert env["OMP_NUM_THREADS"] == "4"
    with pytest.raises(ValueError, match="serial"):
        lammps_run.command(exe, ranks=2)
    broken = lammps_run.probe(_fake_lmp(tmp_path, "error while loading shared libraries", "lmp_broken"))
    assert not broken.ok and "shared libraries" in broken.error


def _au_frame():
    from ase.cluster import Icosahedron
    atoms = Icosahedron("Au", 3)
    return Frame(elements=np.array(atoms.get_chemical_symbols()), positions=atoms.positions)


def _input(task="md nve", steps=2000):
    pytest.importorskip("ase")
    frame = _au_frame()
    values = lammps_input.default_values()
    values["Run"].update(task=task, steps=steps, dump=50, thermo=50)
    pot = lammps_input.LammpsPotential(style="lj/cut", lj={"Au": (0.4, 2.6)}, lj_cutoff=7.0)
    st = StructureOptions(cell_mode="vacuum")
    return frame, lammps_input.input_script(frame, values, pot, st), lammps_input.data_file(frame, st)


def test_live_script_adds_clean_stop():
    _, script, _ = _input()
    live = lammps_run.live_script(script)
    lines = live.splitlines()
    halt = next(k for k, line in enumerate(lines) if line.startswith("fix             snow_halt"))
    assert halt < next(k for k, line in enumerate(lines) if line.startswith("thermo_style"))
    assert f"is_file({lammps_run.STOP_FILE})" in live and "error soft" in lines[halt]


def _working_lammps():
    for path in lammps_run.candidate_paths():
        exe = lammps_run.probe(path, timeout=20)
        if exe.ok and "lj/cut" in exe.pair_styles:
            return exe
    return None


@pytest.mark.skipif(os.name != "posix", reason="process groups")
def test_real_run_followed_and_stopped(tmp_path):
    exe = _working_lammps()
    if exe is None:
        pytest.skip("no working LAMMPS executable")
    frame, script, data = _input(steps=10 ** 8)
    (tmp_path / "in.lammps").write_text(lammps_run.live_script(script))
    (tmp_path / "structure.data").write_text(data)
    argv, env = lammps_run.command(exe)
    proc = subprocess.Popen(argv, cwd=tmp_path, env={**os.environ, **env}, stdout=subprocess.DEVNULL,
                            stderr=subprocess.STDOUT, start_new_session=True)
    run = lammps_run.LiveLammpsRun(str(tmp_path))
    try:
        t = time.time()
        while len(run.output.steps) < 5 and time.time() - t < 60:
            time.sleep(0.2)
            run.update()
        assert len(run.output.steps) >= 5
        (tmp_path / lammps_run.STOP_FILE).touch()
        proc.wait(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
    run.finish(proc.returncode)
    assert proc.returncode == 0 and run.output.status == "done"
    assert (tmp_path / "final.data").exists()
    assert run.output.steps[-1].energy is not None and run.output.steps[0].elements[0] == "Au"
    assert len(run.output.steps[-1].positions) == frame.n_atoms
