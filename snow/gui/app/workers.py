"""Background evaluation of the pipeline, so the interface stays responsive during long analyses."""

import threading
import traceback

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from snow.gui.core.pipeline import Cancelled


class _Signals(QObject):
    done = Signal(int, int, object, object, object)  # generation, frame index, frame, statuses, steps
    failed = Signal(int, str)
    cancelled = Signal(int)
    step = Signal(int, int, float)                   # generation, modifier index, fraction


class _EvalJob(QRunnable):
    def __init__(self, pipeline, index, modifiers, generation, cancel, signals):
        super().__init__()
        self.args = pipeline, index, modifiers, generation, cancel
        self.signals = signals
        self.setAutoDelete(True)

    def run(self):
        pipeline, index, modifiers, generation, cancel = self.args
        try:
            frame, statuses, steps = pipeline.evaluate(
                index, modifiers, cancel_event=cancel, intermediate=True,
                on_step=lambda i, f: self.signals.step.emit(generation, i, f))
            self.signals.done.emit(generation, index, frame, statuses, steps)
        except Cancelled:
            self.signals.cancelled.emit(generation)
        except Exception:
            self.signals.failed.emit(generation, traceback.format_exc())


class Evaluator(QObject):
    """Evaluates one frame at a time; a new request cancels the running one (between modifiers)."""

    resultReady = Signal(int, object, object, object)  # frame index, frame, statuses, steps
    failed = Signal(str)
    busyChanged = Signal(bool)
    stepStarted = Signal(int, float)                   # modifier index being computed, progress fraction

    def __init__(self, pipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._signals = _Signals()
        self._signals.done.connect(self._on_done)
        self._signals.failed.connect(self._on_failed)
        self._signals.cancelled.connect(self._on_cancelled)
        self._signals.step.connect(lambda g, i, f: g == self._generation and self.stepStarted.emit(i, f))
        self._generation = 0
        self._running = None  # (generation, cancel event)
        self._pending = None

    def request(self, index):
        self._generation += 1
        job = (self._generation, index, self.pipeline.snapshot())
        if self._running is not None:
            self._running[1].set()
            self._pending = job
        else:
            self._start(job)

    def _start(self, job):
        generation, index, modifiers = job
        cancel = threading.Event()
        self._running = (generation, cancel)
        self.busyChanged.emit(True)
        self.pool.start(_EvalJob(self.pipeline, index, modifiers, generation, cancel, self._signals))

    def _next(self):
        self._running = None
        if self._pending is not None:
            job, self._pending = self._pending, None
            self._start(job)
        else:
            self.busyChanged.emit(False)

    def _on_done(self, generation, index, frame, statuses, steps):
        if generation == self._generation:
            self.resultReady.emit(index, frame, statuses, steps)
        self._next()

    def _on_failed(self, generation, message):
        if generation == self._generation:
            self.failed.emit(message)
        self._next()

    def _on_cancelled(self, generation):
        self._next()

    def wait(self):
        self.pool.waitForDone()


class _SeriesSignals(QObject):
    progress = Signal(int)
    done = Signal(object, object)
    failed = Signal(str)


class _SeriesJob(QRunnable):
    def __init__(self, pipeline, modifiers, frames, cancel, signals):
        super().__init__()
        self.pipeline, self.modifiers, self.frames, self.cancel, self.signals = pipeline, modifiers, frames, cancel, signals

    def run(self):
        try:
            rows = []
            for k, i in enumerate(self.frames):
                frame, _ = self.pipeline.evaluate(i, self.modifiers, cancel_event=self.cancel)
                rows.append({key: v for key, v in frame.attributes.items()
                             if isinstance(v, (int, float, complex, np.number))})
                self.signals.progress.emit(k + 1)
            names = []
            for r in rows:
                names += [n for n in r if n not in names]
            attrs = {n: np.array([r.get(n, np.nan) for r in rows]) for n in names}
            self.signals.done.emit(np.asarray(self.frames), attrs)
        except Cancelled:
            self.signals.failed.emit("cancelled")
        except Exception:
            self.signals.failed.emit(traceback.format_exc())


class TimeSeriesRunner(QObject):
    progress = Signal(int)
    finished = Signal(object, object)
    failed = Signal(str)

    def __init__(self, pipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._signals = _SeriesSignals()
        self._signals.progress.connect(self.progress)
        self._signals.done.connect(self.finished)
        self._signals.failed.connect(self.failed)
        self._cancel = None

    def start(self, frames):
        self._cancel = threading.Event()
        self.pool.start(_SeriesJob(self.pipeline, self.pipeline.snapshot(), list(frames), self._cancel, self._signals))

    def cancel(self):
        if self._cancel is not None:
            self._cancel.set()

    def wait(self):
        self.pool.waitForDone()
