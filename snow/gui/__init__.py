"""Graphical interface for pySNOW: visualize structures and apply analysis pipelines.

Launch it with ``snow-gui [structure] [--pipeline pipeline.json]`` or ``python -m snow.gui``.
It needs the optional dependencies: ``pip install "snow[gui]"``.

The `snow.gui.core` subpackage (data model, modifiers, pipeline) does not depend on Qt and can be
used in scripts to run pipelines saved from the GUI::

    from snow.gui.core import Pipeline
    pipeline = Pipeline.load("pipeline.json")
    frame, statuses = pipeline.evaluate(0)
"""


def main(argv=None):
    import argparse
    import sys

    parser = argparse.ArgumentParser(prog="snow-gui", description="pySNOW graphical analysis tool")
    parser.add_argument("structure", nargs="*", help="structure, trajectory, session or pipeline to open (several "
                                                     "files or a folder: batch processing)")
    parser.add_argument("--pipeline", "-p", help="pipeline (.json) to load")
    parser.add_argument("--format", "-f", default="auto",
                        help="file format: auto, xyz, lammps-dump, lammps-data, ase (default: auto)")
    parser.add_argument("--install-desktop", action="store_true",
                        help="add pySNOW to the application menu (launcher and icons, Linux) and exit")
    parser.add_argument("--uninstall-desktop", action="store_true", help="remove the launcher and icons and exit")
    args = parser.parse_args(argv)
    if args.install_desktop or args.uninstall_desktop:
        from snow.gui import desktop
        desktop.uninstall() if args.uninstall_desktop else desktop.install()
        return 0

    try:
        from PySide6.QtWidgets import QApplication
        import pyvistaqt  # noqa: F401
        import matplotlib  # noqa: F401
    except ImportError as err:
        sys.exit(f"The pySNOW GUI needs extra dependencies ({err.name} is missing). "
                 'Install them with: pip install "snow[gui]"')

    from PySide6.QtGui import QIcon
    from snow.gui.app.main_window import MainWindow
    import os

    from PySide6.QtCore import QSettings
    from snow.gui.app import theme

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("pySNOW")
    # application id of the windows (Wayland app_id): the desktop matches it with pysnow.desktop to show the pySNOW
    # icon in the dock and Alt+Tab (snow-gui --install-desktop installs the launcher)
    app.setDesktopFileName("pysnow")
    theme.apply(app, QSettings("pySNOW", "snow-gui").value("theme", "dark"))
    logo = os.path.join(os.path.dirname(__file__), "app", "logo.png")
    if os.path.exists(logo):
        app.setWindowIcon(QIcon(logo))
    window = MainWindow()
    window.show()
    if args.pipeline:
        window.load_pipeline(args.pipeline, with_source=not args.structure)
    if len(args.structure) == 1 and args.format != "auto":
        window.open_file(args.structure[0], args.format)
    elif args.structure:
        window.open_paths(args.structure)
    return app.exec()
