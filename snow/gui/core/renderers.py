"""The external ray tracers of the render dialog and of the movie export, by name.

Both take the same scene data (`snow.gui.core.povray.PovScene` / `PovCamera`) and options (`PovOptions`, of which
`TachyonOptions` is an extension), and have the same functions: write_scene, render_arguments, start_render (finish
and cancel with snow.gui.core.povray.finish_render / cancel_render).
"""

from snow.gui.core import povray, tachyon

RENDERERS = ("POV-Ray", "Tachyon")
_MODULES = {"POV-Ray": povray, "Tachyon": tachyon}
_EXECUTABLES = {"POV-Ray": povray.povray_executable, "Tachyon": tachyon.tachyon_executable}
_OPTIONS = {"POV-Ray": povray.PovOptions, "Tachyon": tachyon.TachyonOptions}
EXTENSIONS = {"POV-Ray": ".pov", "Tachyon": ".dat"}
INSTALL_HINTS = {
    "POV-Ray": "Install it from Tools → Install simulation codes and tools (or 'dnf install povray', 'apt install "
               "povray', 'conda install -c conda-forge povray')",
    "Tachyon": "Install it from Tools → Install simulation codes and tools (or 'conda install -c conda-forge "
               "tachyon'; it is also shipped with VMD)",
}


def module(name):
    return _MODULES[name]


def executable(name):
    return _EXECUTABLES[name]()


def make_options(name, **kwargs):
    """Options of renderer `name`; keywords that it does not know (e.g. Tachyon's outline for POV-Ray) are ignored."""
    cls = _OPTIONS[name]
    fields = cls.__dataclass_fields__
    return cls(**{k: v for k, v in kwargs.items() if k in fields})
