"""Linux desktop integration: launcher and icons (in a temporary XDG data folder)."""

import os
import shutil
import sys

import pytest

pytest.importorskip("PIL")
from snow.gui import desktop  # noqa: E402


def test_install_and_uninstall(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    path = desktop.install(python=sys.executable, log=lambda m: None)
    assert path == str(tmp_path / "applications" / "pysnow.desktop") and desktop.installed()
    text = open(path).read()
    for line in ("Name=pySNOW", "Icon=pysnow", "StartupWMClass=pySNOW", "Terminal=false"):
        assert line in text
    exec_line = next(line for line in text.splitlines() if line.startswith("Exec="))
    assert "-m snow.gui %F" in exec_line
    from PIL import Image
    for size, icon in desktop.icon_paths().items():
        assert Image.open(icon).size == (size, size)
    if shutil.which("desktop-file-validate"):
        import subprocess
        result = subprocess.run(["desktop-file-validate", path], capture_output=True, text=True)
        assert result.returncode == 0 and not result.stdout.strip(), result.stdout
    assert desktop.uninstall(log=lambda m: None) == 1 + len(desktop.ICON_SIZES)
    assert not desktop.installed()


def test_exec_command_adds_pythonpath_for_other_interpreters():
    other = shutil.which("python3")
    if other is None or os.path.realpath(other) == os.path.realpath(sys.executable):
        pytest.skip("no other Python interpreter")
    command = desktop.exec_command(other)
    import subprocess
    has_snow = subprocess.run([other, "-c", "import snow"], capture_output=True,
                              env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                              cwd=os.path.expanduser("~")).returncode == 0
    assert command.endswith("-m snow.gui %F") and (("PYTHONPATH=" in command) != has_snow or has_snow)
    assert desktop._quote("/a b/python") == '"/a b/python"' and desktop._quote("/usr/bin/python") == "/usr/bin/python"
