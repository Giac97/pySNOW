"""Components managed by pySNOW: commands, status, PATH activation and detection (no network)."""

import os
import stat

import pytest

from snow.gui.core import components as C


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    prefix = tmp_path / "data" / "pySNOW" / "env"
    monkeypatch.delenv("SNOW_ENV_PREFIX", raising=False)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    return prefix


def _exe(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho hi\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


def test_install_and_remove_commands(fake_env):
    steps = C.install_commands(["qe", "mace", "lammps"], "/x/micromamba", mpi=True)
    title, argv, env = steps[0]
    assert argv[:4] == ["/x/micromamba", "create", "-p", str(fake_env)]
    assert "conda-forge" in argv and "python=3.11" in argv and "qe" in argv
    assert "lammps=*=*openmpi*" in argv and "openmpi" in argv
    assert env["MAMBA_ROOT_PREFIX"].endswith(os.path.join("pySNOW", "mamba"))
    pips = [s[1] for s in steps[1:]]
    assert pips[0][-3:] == ["torch", "--index-url", "https://download.pytorch.org/whl/cpu"]
    assert pips[1][-1] == "mace-torch" and pips[0][0] == C.env_python()
    _exe(fake_env / "bin" / "python")
    assert C.install_commands(["qe"], "/x/mm")[0][1][1] == "install"          # existing environment
    rm = C.remove_commands(["qe", "mace"], "/x/mm")
    assert rm[0][1][-1] == "mace-torch" and rm[1][1][-1] == "qe"


def test_status_activation_and_detection(fake_env, monkeypatch):
    qe = C.COMPONENTS["qe"]
    assert not C.env_exists() and not C.is_installed(qe) and not C.activate()
    _exe(fake_env / "bin" / "python")
    _exe(fake_env / "bin" / "pw.x")
    (fake_env / "lib" / "python3.11" / "site-packages" / "mace").mkdir(parents=True)
    assert C.is_installed(qe) and C.is_installed(C.COMPONENTS["mace"])
    assert not C.is_installed(C.COMPONENTS["lammps"])
    assert C.activate() and os.environ["PATH"].split(os.pathsep)[0] == str(fake_env / "bin")
    from snow.gui.core import runners
    assert runners.environment_roots()[0] == str(fake_env)
    assert str(fake_env / "bin" / "pw.x") in runners.candidate_paths("pw.x")
    assert C.disk_usage() > 0
    C.remove_environment()
    assert not C.env_exists()


def test_platform_and_cli(fake_env, capsys):
    assert C.conda_platform() in ("linux-64", "linux-aarch64", "osx-64", "osx-arm64", "win-64", "linux-ppc64le")
    assert C.MICROMAMBA_URL.format(platform="linux-64").endswith("/linux-64/latest")
    assert C.main(["list"]) == 0
    assert "qe" in capsys.readouterr().out
    assert C.main(["path"]) == 0
    with pytest.raises(SystemExit):
        C.main(["install", "nonsense"])


def test_components_for_run_pages():
    pytest.importorskip("PySide6")
    from snow.gui.app.components_dialog import components_for
    assert components_for("pw.x") == ["qe"]
    assert components_for("python", ("mace", "ase")) == ["mace"]
    assert components_for("python", ("gpaw",)) == ["gpaw"]
