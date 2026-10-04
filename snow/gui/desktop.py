"""Desktop integration on Linux: an application launcher (``pysnow.desktop``) and icons in the user's icon theme, so
that pySNOW appears in the application menu and the running windows show the pySNOW icon in the dock, the
Activities overview and Alt+Tab.

GNOME (Wayland) and KDE identify a running window by its application id, which Qt takes from
``QGuiApplication.setDesktopFileName`` (see ``snow.gui.main``), and look up the launcher with the same name to get
its icon; on X11 the ``StartupWMClass`` key matches the window class. Without the launcher the windows get a generic
icon.

    snow-gui --install-desktop      (or: python -m snow.gui --install-desktop)
    snow-gui --uninstall-desktop
"""

import os
import shutil
import subprocess
import sys

APP_ID = "pysnow"
ICON_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)


def data_home():
    return os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")


def desktop_path():
    return os.path.join(data_home(), "applications", f"{APP_ID}.desktop")


def icon_paths():
    return {s: os.path.join(data_home(), "icons", "hicolor", f"{s}x{s}", "apps", f"{APP_ID}.png") for s in ICON_SIZES}


def logo_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "app", "logo.png")


def _quote(arg):
    """Quoting of an Exec argument (desktop entry specification)."""
    if not any(c in arg for c in ' \t\n"\'\\><~|&;$*?#()`'):
        return arg
    return '"' + arg.replace("\\", "\\\\").replace('"', '\\"').replace("`", "\\`").replace("$", "\\$") + '"'


def exec_command(python=None):
    """Command line of the launcher: this Python interpreter running snow.gui, with PYTHONPATH when pySNOW is used
    from a source folder that the interpreter would not find by itself."""
    python = python or sys.executable
    package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    argv = [python, "-m", "snow.gui"]
    probe = subprocess.run([python, "-c", "import snow, os; print(os.path.dirname(os.path.dirname(snow.__file__)))"],
                           capture_output=True, text=True, cwd=os.path.expanduser("~"),
                           env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    found = probe.stdout.strip() if probe.returncode == 0 else ""
    if os.path.realpath(found or "/nonexistent") != os.path.realpath(package_root):
        argv = ["env", f"PYTHONPATH={package_root}"] + argv
    return " ".join(_quote(a) for a in argv) + " %F"


def desktop_entry(command):
    return "\n".join([
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.5",
        "Name=pySNOW",
        "GenericName=Nanostructure analysis",
        "Comment=Analysis and simulation of nanoparticles, surfaces and frameworks",
        f"Exec={command}",
        f"Icon={APP_ID}",
        "Terminal=false",
        "StartupNotify=true",
        "StartupWMClass=pySNOW",
        "Categories=Science;Chemistry;Physics;",          # one main category (Science), or it shows twice
        "Keywords=atoms;nanoparticle;cluster;molecular dynamics;DFT;crystal;MOF;",
        "",
    ])


def _square_icons(source, sizes):
    """{size: PIL image}: the logo padded to a square (transparent) and scaled."""
    from PIL import Image
    image = Image.open(source).convert("RGBA")
    bbox = image.getbbox()                       # trim transparent borders, then pad to a square
    if bbox:
        image = image.crop(bbox)
    side = max(image.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
    return {s: square.resize((s, s), Image.LANCZOS) for s in sizes}


def _refresh_caches():
    """Ask the desktop to notice the new files (best effort: the tools may be missing)."""
    for argv in (["update-desktop-database", os.path.join(data_home(), "applications")],
                 ["gtk-update-icon-cache", "-f", "-t", os.path.join(data_home(), "icons", "hicolor")]):
        if shutil.which(argv[0]):
            subprocess.run(argv, capture_output=True)


def install(python=None, log=print):
    """Write the icons and the launcher; returns the path of the launcher."""
    for size, image in _square_icons(logo_path(), ICON_SIZES).items():
        path = icon_paths()[size]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        image.save(path)
    path = desktop_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(desktop_entry(exec_command(python)))
    os.chmod(path, 0o755)
    _refresh_caches()
    log(f"Installed {path} and the pySNOW icons in {os.path.join(data_home(), 'icons', 'hicolor')}.")
    log("pySNOW is now in the application menu (it may take a few seconds to appear).")
    return path


def uninstall(log=print):
    removed = 0
    for path in [desktop_path()] + list(icon_paths().values()):
        if os.path.isfile(path):
            os.remove(path)
            removed += 1
    _refresh_caches()
    log(f"Removed {removed} file(s).")
    return removed


def installed():
    return os.path.isfile(desktop_path())
