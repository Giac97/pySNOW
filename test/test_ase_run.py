import os
import subprocess
import sys

import numpy as np
import pytest

from snow.gui.core import Frame, ase_run, lammps_input
from snow.gui.core.ase_run import Stage
from snow.gui.core.qe import StructureOptions


def cluster():
    pos = np.array([[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [0, 0, 2.5], [2.5, 2.5, 0], [1.25, 1.25, 1.8]], float)
    return Frame(np.array(["Cu", "Cu", "Au", "Cu", "Au", "Cu"]), pos)


def emt_values(every=2):
    values = ase_run.default_values()
    values["Calculator"]["calculator"] = "EMT (ASE)"
    values["Run"]["every"] = every
    return values


def test_script_imports_only_what_is_needed():
    text = ase_run.script(cluster(), emt_values(), [Stage("minimize", 10)])
    assert "from ase.calculators.emt import EMT" in text and "calc = EMT()" in text
    assert "Langevin" not in text and "def run_md" not in text and "def basin_hopping" not in text
    text = ase_run.script(cluster(), emt_values(), [Stage("md", 10, thermostat="bussi", t_start=300, t_end=600)])
    assert "from ase.md.bussi import Bussi" in text and "ZeroRotation(atoms)" in text   # cluster: no rotation
    assert "run_md(dyn, 1, 10, 300, 600, 2, time_fs)" in text
    values = ase_run.default_values()
    values["Calculator"].update(calculator="MACE-MP (foundation model)", mace_model="small", dispersion=True)
    text = ase_run.script(cluster(), values, [Stage("minimize", 10, cell=True)])
    assert "mace_mp(model='small', device='cpu', default_dtype='float64', dispersion=True)" in text
    assert "FrechetCellFilter" in text


def test_invalid_protocols():
    frame = cluster()
    with pytest.raises(ValueError, match="at least one stage"):
        ase_run.script(frame, emt_values(), [])
    single = Frame(np.array(["Cu"] * 3), np.eye(3) * 2.5)
    with pytest.raises(ValueError, match="two elements"):
        ase_run.script(single, emt_values(), [Stage("basin hopping", 5, swap=0.5)])
    values = emt_values()
    values["Calculator"]["calculator"] = "Custom (Python code)"
    with pytest.raises(ValueError, match="calc"):
        ase_run.script(frame, values, [Stage()], custom_code="x = 1")


def test_emt_protocol_runs(tmp_path):
    pytest.importorskip("ase")
    frame = cluster()
    stages = [Stage("minimize", 30), Stage("md", 10, t_start=100, t_end=400), Stage("md", 4, thermostat="nve"),
              Stage("basin hopping", 3, t_start=500, dr=0.1, swap=0.5)]
    (tmp_path / "ase_run.py").write_text(ase_run.script(frame, emt_values(), stages, fixed=[0]))
    lines = [str(frame.n_atoms), ""] + [f"{e} {p[0]} {p[1]} {p[2]}" for e, p in zip(frame.elements, frame.positions)]
    (tmp_path / "structure.xyz").write_text("\n".join(lines) + "\n")
    with open(tmp_path / "run.log", "w") as log:
        subprocess.run([sys.executable, "-u", "ase_run.py"], cwd=tmp_path, stdout=log, stderr=subprocess.STDOUT,
                       timeout=300, check=True)
    out = ase_run.read_ase_run(str(tmp_path / "run.extxyz"))
    assert out.status == "done" and out.version == "EMT (ASE)"
    assert [s.extra["stage"] for s in out.steps][0] == 1 and out.steps[-1].extra["stage"] == 4
    md = [s for s in out.steps if s.extra.get("kind") == "md"]
    assert md and all(s.temperature is not None and s.time is not None for s in md)
    assert md[0].extra["target"] == 100 and max(s.extra["target"] for s in md) == 400
    assert np.allclose(out.steps[-1].positions[0], frame.positions[0])         # fixed atom
    assert "Temperature (K)" in out.series
    assert (tmp_path / "final.xyz").exists() and (tmp_path / "best.xyz").exists()


def test_stop_file_ends_the_protocol(tmp_path):
    pytest.importorskip("ase")
    frame = cluster()
    (tmp_path / "ase_run.py").write_text(ase_run.script(frame, emt_values(1), [Stage("md", 100000), Stage("minimize")],
                                                        stop_file="STOP_SNOW"))
    lines = [str(frame.n_atoms), ""] + [f"{e} {p[0]} {p[1]} {p[2]}" for e, p in zip(frame.elements, frame.positions)]
    (tmp_path / "structure.xyz").write_text("\n".join(lines) + "\n")
    (tmp_path / "STOP_SNOW").write_text("")
    result = subprocess.run([sys.executable, "-u", "ase_run.py"], cwd=tmp_path, capture_output=True, text=True,
                            timeout=300)
    assert result.returncode == 0 and "Stopped on request" in result.stdout
    assert "stage 2" not in result.stdout and (tmp_path / "final.xyz").exists()


def test_detect_ase_run_format(tmp_path):
    from snow.gui.core.io import detect_format, open_source
    path = tmp_path / "run.extxyz"
    path.write_text('1\nProperties=species:S:1:pos:R:3:forces:R:3 energy=-1.0 fmax=0.1 stage=1 kind=minimize step=0 '
                    'pbc="F F F"\nCu 0 0 0 0.1 0 0\n')
    assert detect_format(str(path)) == "ase-run"
    frame = open_source(str(path)).get_frame(0)
    assert frame.attributes["Energy (eV)"] == -1.0 and frame.attributes["stage"] == 1


def test_lammps_protocol():
    frame = cluster()
    values = lammps_input.default_values()
    values["Run"]["task"] = lammps_input.PROTOCOL
    pot = lammps_input.LammpsPotential(style="lj/cut", lj={"Cu": (0.4, 2.3), "Au": (0.45, 2.6)})
    stages = [Stage("minimize", 100, optimizer="FIRE"), Stage("md", 1000, t_start=10, t_end=800),
              Stage("md", 500, thermostat="bussi", t_start=800, t_end=50, taut=100)]
    text = lammps_input.input_script(frame, values, pot, StructureOptions(cell_mode="vacuum"), stages)
    assert "min_style       fire" in text and "minimize        0.0 0.05 100 1000" in text
    assert "fix             thermostat all langevin 10 800 0.1" in text
    assert "fix             thermostat all temp/csvr 800 50 0.1" in text
    assert text.count("velocity        all create") == 1          # velocities kept between MD stages
    with pytest.raises(ValueError, match="ASE engine"):
        lammps_input.input_script(frame, values, pot, StructureOptions(cell_mode="vacuum"),
                                  [Stage("basin hopping", 5)])
    with pytest.raises(ValueError, match="periodic"):
        lammps_input.input_script(frame, values, pot, StructureOptions(cell_mode="vacuum"),
                                  [Stage("minimize", cell=True)])


def test_glibc_execstack_workaround(monkeypatch):
    from snow.gui.core import runners
    monkeypatch.setattr(runners, "needs_execstack_tunable", lambda: True)
    env = runners.compatible_env({"PATH": "/bin", "GLIBC_TUNABLES": "glibc.malloc.check=0"})
    assert env["GLIBC_TUNABLES"] == "glibc.malloc.check=0:glibc.rtld.execstack=2" and env["PATH"] == "/bin"
    assert runners.compatible_env(env)["GLIBC_TUNABLES"] == env["GLIBC_TUNABLES"]          # added once
    assert runners.compatible_env({})["GLIBC_TUNABLES"] == "glibc.rtld.execstack=2"
    monkeypatch.setattr(runners, "needs_execstack_tunable", lambda: False)
    assert "GLIBC_TUNABLES" not in runners.compatible_env({"PATH": "/bin"})
    # scripts using tblite restart themselves with the tunable when run by hand
    values = ase_run.default_values()
    values["Calculator"]["calculator"] = "xTB (tblite)"
    text = ase_run.script(cluster(), values, [Stage("minimize", 10)])
    assert "glibc.rtld.execstack=2" in text and text.index("os.execv") < text.index("from tblite.ase import")
    compile(text, "ase_run.py", "exec")
    assert "execstack" not in ase_run.script(cluster(), emt_values(), [Stage("minimize", 10)])


def test_run_process_sets_the_tunable(tmp_path, monkeypatch):
    from snow.gui.core import runners
    pytest.importorskip("PySide6")
    from snow.gui.app.lammps_live import RunProcess
    monkeypatch.setattr(runners, "needs_execstack_tunable", lambda: True)
    monkeypatch.delenv("GLIBC_TUNABLES", raising=False)
    proc = RunProcess([sys.executable, "-c", "import os; open('env.txt', 'w').write(os.environ['GLIBC_TUNABLES'])"],
                      {}, str(tmp_path))
    proc.proc.wait(timeout=60)
    assert (tmp_path / "env.txt").read_text() == "glibc.rtld.execstack=2"
