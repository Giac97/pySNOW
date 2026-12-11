"""Movies rendered in the background: a queue of exports run one after the other in their own render window
(a copy of the viewport with the settings, camera and pipeline of the moment the export was queued), so the main
window stays usable. A status-bar button shows the progress and opens the queue (cancel, open the results)."""

import copy
import os
import time

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout,
                               QWidget)

from snow.gui.app import icons


class RenderWindow(QWidget):
    """Window of a background export: the last image done and the progress. The rendering happens in an
    off-screen copy of the viewport (same size, settings and annotations as the main one when it was queued)."""

    def __init__(self, main_viewport, title):
        super().__init__(None, Qt.Window)
        from PySide6.QtWidgets import QApplication
        from snow.gui.app.viewport import Viewport
        self.setWindowTitle(f"pySNOW — rendering {title}")
        layout = QVBoxLayout(self)
        size = main_viewport.plotter.window_size
        self.viewport = Viewport(offscreen_size=size)
        self.viewport.set_settings(copy.deepcopy(main_viewport.settings))
        self.viewport.annotations = list(main_viewport.annotations)
        self.image = QLabel("The images appear here as they are rendered")
        self.image.setAlignment(Qt.AlignCenter)
        self.image.setMinimumSize(320, 200)
        layout.addWidget(self.image, 1)
        self.label = QLabel()
        self.label.setProperty("muted", True)
        self.label.setWordWrap(True)
        layout.addWidget(self.label)
        screen = QApplication.primaryScreen()
        self.resize(560, 420)
        if screen is not None:
            g = screen.availableGeometry()
            self.move(g.right() - 580, g.bottom() - 460)

    def show_image(self, path):
        from PySide6.QtGui import QPixmap
        pixmap = QPixmap(path)
        if not pixmap.isNull():
            self.image.setPixmap(pixmap.scaled(self.image.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class MovieJob:
    def __init__(self, dialog, specs, output, ext):
        w = dialog.window
        from snow.gui.core.pipeline import Pipeline
        self.dialog, self.specs, self.output, self.ext = dialog, specs, output, ext
        self.title = os.path.basename(output.rstrip(os.sep)) or output
        self.pipeline = Pipeline(w.pipeline.source, w.pipeline.snapshot())     # frozen: the user may go on
        self.camera = w._camera_state()
        self.window = None
        self.steps = None
        self.state = "queued"        # queued, running, done, error, cancelled
        self.done, self.total, self.label = 0, len(specs), "queued"
        self.result, self.error = None, ""
        self.started = None

    def start(self):
        self.window = RenderWindow(self.dialog.window.viewport, self.title)
        self.window.show()
        self.steps = self.dialog.render_steps(self.specs, self.output, self.ext, viewport=self.window.viewport,
                                              pipeline=self.pipeline, camera=self.camera)
        self.state = "running"
        self.started = time.time()

    def step(self, budget=0.05):
        """Advance the render for about `budget` seconds (or until it waits for a ray tracer)."""
        end = time.time() + budget
        try:
            while time.time() < end:
                self.done, self.total, self.label, waiting = next(self.steps)
                if waiting:
                    break
        except StopIteration as stop:
            self.result = stop.value
            self.state = "done" if stop.value else "cancelled"
            self.close()
        except Exception as err:
            self.state, self.error = "error", f"{type(err).__name__}: {err}"
            self.close()
        else:
            last = getattr(self.dialog, "last_frame", None)
            if self.window is not None:
                self.window.label.setText(f"{self.label}  {self.eta()}")
                if last and last != getattr(self, "_shown", None) and os.path.isfile(last):
                    self._shown = last
                    self.window.show_image(last)

    def cancel(self):
        if self.steps is not None and self.state == "running":
            self.steps.close()          # runs the clean-up (renders killed, temporary files removed)
        self.state = "cancelled"
        self.close()

    def close(self):
        if self.window is not None:
            self.window.viewport.close()
            self.window.close()
            self.window.deleteLater()
            self.window = None

    def eta(self):
        if self.state != "running" or not self.done or self.started is None:
            return ""
        left = (time.time() - self.started) * (self.total - self.done) / self.done
        return f"{left / 60:.0f} min left" if left > 90 else f"{left:.0f} s left"


class MovieQueue(QObject):
    changed = Signal()
    finished = Signal(object)            # MovieJob

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.jobs = []
        self.timer = QTimer(self)
        self.timer.setInterval(30)
        self.timer.timeout.connect(self._tick)
        self.button = QPushButton()
        self.button.setFlat(True)
        self.button.setIcon(icons.icon("film"))
        self.button.clicked.connect(self.show_dialog)
        self.button.setVisible(False)
        window.statusBar().addPermanentWidget(self.button)
        self._dialog = None

    def add(self, job):
        self.jobs.append(job)
        if not self.timer.isActive():
            self.timer.start()
        self._refresh()

    def running(self):
        return next((j for j in self.jobs if j.state == "running"), None)

    def _tick(self):
        job = self.running()
        if job is None:
            job = next((j for j in self.jobs if j.state == "queued"), None)
            if job is None:
                self.timer.stop()
                self._refresh()
                return
            try:
                job.start()
            except Exception as err:
                job.state, job.error = "error", f"{type(err).__name__}: {err}"
                self._refresh()
                return
        job.step()
        if job.state != "running":
            self.finished.emit(job)
            message = {"done": f"Movie written to {job.result}", "cancelled": f"Movie {job.title} cancelled",
                       "error": f"Movie {job.title} failed: {job.error}"}[job.state]
            self.window.statusBar().showMessage(message, 15000)
        self._refresh()

    def _refresh(self):
        active = [j for j in self.jobs if j.state in ("queued", "running")]
        job = self.running()
        if active:
            percent = int(100 * job.done / max(job.total, 1)) if job else 0
            more = f" (+{len(active) - 1} queued)" if len(active) > 1 else ""
            self.button.setText(f"Rendering {job.title if job else ''}: {percent} %{more}")
            self.button.setVisible(True)
        else:
            done = [j for j in self.jobs if j.state == "done"]
            self.button.setText(f"{len(done)} movie(s) rendered" if done else "Movies")
            self.button.setVisible(bool(self.jobs))
        self.changed.emit()

    def show_dialog(self):
        if self._dialog is None:
            self._dialog = MovieQueueDialog(self)
        self._dialog.show()
        self._dialog.refresh()
        self._dialog.raise_()


class MovieQueueDialog(QDialog):
    def __init__(self, queue):
        super().__init__(queue.window)
        self.queue = queue
        self.setWindowTitle("Movie exports")
        self.resize(560, 360)
        layout = QVBoxLayout(self)
        self.list = QListWidget()
        layout.addWidget(self.list, 1)
        row = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self._cancel)
        self.open_button = QPushButton("Open")
        self.open_button.clicked.connect(self._open)
        self.folder_button = QPushButton("Open folder")
        self.folder_button.clicked.connect(lambda: self._open(folder=True))
        self.clear_button = QPushButton("Clear finished")
        self.clear_button.clicked.connect(self._clear)
        for b in (self.cancel_button, self.open_button, self.folder_button, self.clear_button):
            row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        queue.changed.connect(self.refresh)
        self.list.currentRowChanged.connect(lambda _r: self._buttons())

    def refresh(self):
        # called at every step of the render (every 30 ms): only when shown, and the items are updated in place
        if not self.isVisible():
            return
        jobs = self.queue.jobs
        listed = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        if len(listed) != len(jobs) or any(a is not b for a, b in zip(listed, jobs)):
            row = self.list.currentRow()
            self.list.clear()
            for job in jobs:
                item = QListWidgetItem()
                item.setData(Qt.UserRole, job)
                self.list.addItem(item)
            if 0 <= row < self.list.count():
                self.list.setCurrentRow(row)
        for i, job in enumerate(jobs):
            percent = int(100 * job.done / max(job.total, 1))
            text = {"queued": "queued", "running": f"{percent} % — {job.label} {job.eta()}",
                    "done": f"done → {job.result}", "cancelled": "cancelled",
                    "error": f"failed: {job.error}"}[job.state]
            item = self.list.item(i)
            if item.text() != f"{job.title}: {text}":
                item.setText(f"{job.title}: {text}")
        self._buttons()

    def _job(self):
        item = self.list.currentItem()
        return item.data(Qt.UserRole) if item else None

    def _buttons(self):
        job = self._job()
        self.cancel_button.setEnabled(job is not None and job.state in ("queued", "running"))
        self.open_button.setEnabled(job is not None and job.state == "done")
        self.folder_button.setEnabled(job is not None)

    def _cancel(self):
        job = self._job()
        if job is not None:
            job.cancel()
            self.queue._refresh()

    def _open(self, folder=False):
        job = self._job()
        if job is None:
            return
        path = job.result if job.result and not folder else os.path.dirname(os.path.abspath(job.output))
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def _clear(self):
        self.queue.jobs = [j for j in self.queue.jobs if j.state in ("queued", "running")]
        self.queue._refresh()
