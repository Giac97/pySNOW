"""Modifier framework and analysis pipeline.

A `Pipeline` is a data source followed by an ordered list of `Modifier`s, applied top to bottom
(like OVITO's modification pipeline). Results of every step are cached, keyed by the frame index
and the state of all modifiers up to that step, so editing a modifier only re-evaluates it and the
ones below it.
"""

import json
import threading
import time
import warnings as _warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Optional

from snow.gui.core.io import open_source

REGISTRY = OrderedDict()


def register(cls):
    REGISTRY[cls.__name__] = cls
    return cls


@dataclass
class Param:
    """Declarative description of a modifier parameter, used to build its editor in the GUI.

    kind is one of 'float', 'int', 'bool', 'choice', 'str', 'expression', 'property', 'element',
    'color', 'file', 'volume'. 'property', 'element' and 'volume' (grids of frame.volumes; empty = the first)
    choices are filled from the modifier's input frame.
    """

    name: str
    label: str
    kind: str
    default: Any
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    decimals: int = 3
    choices: list = field(default_factory=list)
    tooltip: str = ""
    allow_empty: bool = False  # for 'element': allow "no element"
    suggest: str = ""  # 'cutoff' or 'nn_distance': the GUI presets it from the loaded structure


class Modifier:
    """Base class: subclasses set the class attributes and implement `apply` (and `script`)."""

    label = "Modifier"
    category = "Other"
    description = ""
    params: list = []
    script_imports: list = []
    # changes the atoms (number, elements or positions): not re-applied to a trajectory simulated from its output
    modifies_structure = False

    def __init__(self, **values):
        self.values = {p.name: p.default for p in self.params}
        unknown = set(values) - set(self.values)
        if unknown:
            raise KeyError(f"{type(self).__name__} has no parameters {sorted(unknown)}")
        self.values.update(values)
        self.enabled = True
        self.title = self.label

    def __getitem__(self, name):
        return self.values[name]

    def param(self, name) -> Param:
        return next(p for p in self.params if p.name == name)

    def apply(self, frame, ctx):
        raise NotImplementedError

    def script(self) -> list:
        """Lines of a standalone pySNOW script reproducing this step (see `Pipeline.to_script`)."""
        return [f"# '{self.title}' has no script equivalent"]

    def state_key(self):
        return (type(self).__name__, self.enabled, json.dumps(self.values, sort_keys=True, default=str))

    def to_dict(self):
        return {"type": type(self).__name__, "enabled": self.enabled, "title": self.title,
                "params": dict(self.values)}

    @classmethod
    def from_dict(cls, d):
        mod_cls = REGISTRY[d["type"]]
        known = {p.name for p in mod_cls.params}
        mod = mod_cls(**{k: v for k, v in d.get("params", {}).items() if k in known})
        mod.enabled = d.get("enabled", True)
        mod.title = d.get("title", mod.label)
        return mod

    def clone(self):
        return Modifier.from_dict(self.to_dict())


class Context:
    """Information available to modifiers besides their input frame."""

    def __init__(self, source=None, frame_index=0, cancel_event=None, progress=None):
        self.source = source
        self.frame_index = frame_index
        self._cancel = cancel_event
        self._progress = progress       # callback(fraction) of the running modifier, or None
        self.warnings = []              # messages of the running modifier (shown in the pipeline list)

    def check_cancelled(self):
        if self._cancel is not None and self._cancel.is_set():
            raise Cancelled()

    def warn(self, message):
        """A non-fatal problem of the running modifier: shown as a warning badge on its step."""
        if message not in self.warnings:
            self.warnings.append(str(message))

    def progress(self, fraction):
        """Report the progress (0-1) of a slow modifier; also checks for cancellation."""
        self.check_cancelled()
        if self._progress is not None:
            self._progress(float(fraction))


class Cancelled(Exception):
    pass


@dataclass
class StepStatus:
    ok: bool = True
    message: str = ""
    seconds: float = 0.0
    warnings: list = field(default_factory=list)
    cached: bool = False            # result taken from the cache in this evaluation


class Pipeline:
    def __init__(self, source=None, modifiers=None, cache_size=256):
        self.source = source
        self.modifiers = list(modifiers or [])
        self._cache = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.RLock()

    # --- editing -------------------------------------------------------------------------------

    def set_source(self, source):
        self.source = source
        self.clear_cache()

    def clear_cache(self):
        with self._lock:
            self._cache.clear()

    @property
    def n_frames(self) -> int:
        return self.source.n_frames if self.source is not None else 0

    # --- evaluation ----------------------------------------------------------------------------

    def evaluate(self, frame_index: int, modifiers=None, upto: Optional[int] = None, cancel_event=None,
                 intermediate=False, on_step=None):
        """Evaluate the pipeline for one frame.

        Parameters
        ----------
        frame_index : int
            frame of the source to evaluate
        modifiers : list[Modifier], optional
            snapshot of the modifiers to apply (defaults to `self.modifiers`). The GUI passes clones so
            that parameters can be edited while a background evaluation is running.
        upto : int, optional
            only apply modifiers[:upto] (used to know the input of a given modifier)
        cancel_event : threading.Event, optional
            set it to abort the evaluation between modifiers
        intermediate : bool, default False
            also return the output frame of every step (index 0 is the source frame)
        on_step : callable, optional
            on_step(i, fraction) when modifier i starts (fraction 0) and when it reports progress

        Returns
        -------
        frame : Frame
            output of the last applied modifier
        statuses : list[StepStatus]
            one status per applied modifier
        steps : list[Frame]
            source frame followed by the output of each modifier. Only returned if `intermediate` is True
        """
        if self.source is None:
            raise RuntimeError("No data source loaded")
        modifiers = self.modifiers if modifiers is None else modifiers
        if upto is not None:
            modifiers = modifiers[:upto]
        ctx = Context(self.source, frame_index, cancel_event)

        with self._lock:
            frame = self.source.get_frame(frame_index)
        key = (self.source.path, frame_index)
        statuses = []
        steps = [frame]
        for i, mod in enumerate(modifiers):
            key = key + (mod.state_key(),)
            with self._lock:
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache.move_to_end(key)
            if cached is not None:
                frame, status = cached
                statuses.append(replace(status, cached=True))
                steps.append(frame)
                continue
            ctx.check_cancelled()
            status = StepStatus()
            if mod.enabled:
                if on_step is not None:
                    on_step(i, 0.0)
                ctx.warnings = []
                ctx._progress = (lambda f, i=i: on_step(i, f)) if on_step is not None else None
                t0 = time.perf_counter()
                with _warnings.catch_warnings(record=True) as caught:
                    _warnings.simplefilter("always")
                    try:
                        frame = mod.apply(frame, ctx)
                        status.message = _summary(frame)
                    except Cancelled:
                        raise
                    except Exception as err:  # keep going: the modifier is shown in error state
                        status = StepStatus(False, f"{type(err).__name__}: {err}")
                status.seconds = time.perf_counter() - t0
                status.warnings = list(ctx.warnings)
                for w in caught:
                    text = f"{w.category.__name__}: {w.message}"
                    if text not in status.warnings and not issubclass(w.category, (DeprecationWarning,
                                                                                  PendingDeprecationWarning)):
                        status.warnings.append(text)
            else:
                status.message = "disabled"
            statuses.append(status)
            steps.append(frame)
            with self._lock:
                self._cache[key] = (frame, status)
                while len(self._cache) > self._cache_size:
                    self._cache.popitem(last=False)
        if intermediate:
            return frame, statuses, steps
        return frame, statuses

    def snapshot(self):
        return [m.clone() for m in self.modifiers]

    # --- persistence ---------------------------------------------------------------------------

    def to_dict(self):
        return {
            "snow_gui_pipeline": 1,
            "source": self.source.to_dict() if self.source is not None else None,
            "modifiers": [m.to_dict() for m in self.modifiers],
        }

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, d, load_source=True):
        source = None
        if load_source and d.get("source"):
            source = open_source(d["source"]["path"], d["source"].get("format", "auto"))
        return cls(source, [Modifier.from_dict(m) for m in d.get("modifiers", [])])

    @classmethod
    def load(cls, path, load_source=True):
        with open(path) as f:
            return cls.from_dict(json.load(f), load_source)

    def to_script(self) -> str:
        """A standalone Python script running the same analysis with pySNOW on every frame."""
        imports = ["import numpy as np"]
        for mod in self.modifiers:
            if mod.enabled:
                for line in mod.script_imports:
                    if line not in imports:
                        imports.append(line)
        lines = ['"""Analysis pipeline exported from the pySNOW GUI."""', ""] + imports + [""]
        if self.source is not None:
            lines += self.source.script_lines()
        else:
            lines += ["elements_list, coords_list = [], []  # load your structures here"]
        lines += [
            "box = None  # simulation box ([Lx, Ly, Lz] or (3,3) cell), needed by modifiers using PBC",
            "",
            "results = []",
            "for iframe, (elements, coords) in enumerate(zip(elements_list, coords_list)):",
            "    elements = np.asarray(elements).astype(str)",
            "    coords = np.asarray(coords, dtype=float)",
            "    props, attrs, tables = {}, {}, {}  # per-atom properties, global attributes, data tables",
        ]
        for mod in self.modifiers:
            if not mod.enabled:
                continue
            lines += ["", f"    # --- {mod.title} ---"]
            lines += ["    " + line if line else "" for line in mod.script()]
        lines += [
            "",
            "    results.append({'elements': elements, 'coords': coords, 'props': props,",
            "                    'attrs': attrs, 'tables': tables})",
            "    print(f'frame {iframe}:', {k: v for k, v in attrs.items()})",
            "",
        ]
        return "\n".join(lines)


def _summary(frame):
    return f"{frame.n_atoms} atoms"
