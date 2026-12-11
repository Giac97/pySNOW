"""Simulations started from the GUI (LAMMPS, pw.x, SIESTA, GPAW/ASE scripts): the process (pause, clean stop,
kill) and a console panel."""

import os
import queue
import signal
import subprocess
import sys
import threading
import time

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.core.lammps_run import STOP_FILE
from snow.gui.core.qe_live import duration
from snow.gui.core.runners import descendants, tree_cpu_seconds


class RunProcess(QObject):
    """A simulation process in its own process group (mpirun and all its ranks are paused/stopped together).

    The output is read by a thread and delivered in batches by `output` (and copied to `stdout_path` if given);
    `finished(exit code)` at the end. A clean stop creates the `stop_files` (relative to the run directory).
    """

    output = Signal(str)
    finished = Signal(int)
    stateChanged = Signal(str)     # 'running', 'paused', 'stopping', 'finished'

    def __init__(self, argv, env, directory, parent=None, stop_files=(STOP_FILE,), stdin_path=None, stdout_path=None):
        super().__init__(parent)
        self.argv, self.directory = argv, directory
        self.stop_files = list(stop_files)
        self.state = "idle"
        self.started = None
        self.interrupted = None        # 'stop' or 'kill' when the end was requested from the GUI
        self._paused_at, self._paused_total = None, 0.0
        self._queue = queue.Queue()
        from snow.gui.core.runners import compatible_env
        full_env = dict(os.environ)
        full_env.update(env)
        full_env = compatible_env(full_env)
        for name in self.stop_files:
            stop = os.path.join(directory, name)
            if os.path.exists(stop):
                os.remove(stop)
        stdin = open(os.path.join(directory, stdin_path)) if stdin_path else subprocess.DEVNULL
        self._log = open(os.path.join(directory, stdout_path), "w") if stdout_path else None
        kwargs = {"start_new_session": True} if os.name == "posix" else \
            {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        self.proc = subprocess.Popen(argv, cwd=directory, env=full_env, stdin=stdin,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                     errors="replace", **kwargs)
        self.started = time.time()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self._timer.start()
        self._set_state("running")

    def _read(self):
        for line in self.proc.stdout:
            if self._log is not None:
                self._log.write(line)
                self._log.flush()
            self._queue.put(line)
        self.proc.stdout.close()
        if self._log is not None:
            self._log.close()

    def _poll(self):
        lines = []
        try:
            while len(lines) < 5000:
                lines.append(self._queue.get_nowait())
        except queue.Empty:
            pass
        if lines:
            self.output.emit("".join(lines))
        if self.proc.poll() is not None and not self._reader.is_alive() and self._queue.empty():
            self._timer.stop()
            self._set_state("finished")
            self.finished.emit(self.proc.returncode)

    def _set_state(self, state):
        self.state = state
        self.stateChanged.emit(state)

    # --- control -------------------------------------------------------------------------------

    @property
    def running(self):
        return self.proc.poll() is None

    def elapsed(self):
        if self.started is None:
            return 0.0
        paused = self._paused_total + (time.time() - self._paused_at if self._paused_at else 0.0)
        return time.time() - self.started - paused

    def _signal_group(self, sig):
        """Signal the process, its process group and all its descendants (MPI ranks may live in other groups)."""
        if not self.running:
            return
        if os.name != "posix":
            self.proc.send_signal(sig)
            return
        pids = [self.proc.pid] + descendants(self.proc.pid)
        try:
            os.killpg(os.getpgid(self.proc.pid), sig)
        except (ProcessLookupError, PermissionError):
            pass
        for pid in pids:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

    @staticmethod
    def can_pause():
        return os.name == "posix"

    def pause(self):
        if self.state == "running" and self.can_pause():
            self._signal_group(signal.SIGSTOP)
            self._paused_at = time.time()
            self._set_state("paused")

    def resume(self):
        if self.state == "paused":
            self._signal_group(signal.SIGCONT)
            self._paused_total += time.time() - self._paused_at
            self._paused_at = None
            self._set_state("running")

    @property
    def can_stop(self):
        return bool(self.stop_files)

    def stop(self):
        """Clean stop (the code ends the current run at its next check), or termination if the code has none."""
        if not self.stop_files:
            self.kill()
            return
        self.interrupted = self.interrupted or "stop"
        for name in self.stop_files:
            path = os.path.join(self.directory, name)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            open(path, "w").close()
        if self.state == "paused":
            self.resume()
        if self.running:
            self._set_state("stopping")

    def kill(self):
        self.interrupted = "kill"
        if self.state == "paused":
            self.resume()
        self._signal_group(signal.SIGTERM)
        QTimer.singleShot(3000, lambda: self._signal_group(signal.SIGKILL if os.name == "posix" else
                                                           signal.SIGTERM))


LammpsProcess = RunProcess


class StageProgress(QWidget):
    """Progress of a multi-stage run (run.progress(directory), e.g. the UV/Vis-ECD TDDFT script): the stages with
    their state, the active one with a progress bar and its convergence plot, and a heartbeat (time since the last
    output, CPU use of the processes) so that a long silent step is not mistaken for a hang.

    Optional keys of the progress dict (snow.gui.core.qe_live): 'plots' (several plots: logy, target, kind 'bar'),
    'warnings' ([{level, title, text, hint, count}], shown prominently with their suggestion) and 'history'
    ([{index, name, plots, warnings, state}] of the steps already started, with 'current': a step selector)."""

    SPINNER = "◐◓◑◒"
    STALE = 120          # s without output before the heartbeat says so

    def __init__(self, parent=None):
        super().__init__(parent)
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from PySide6.QtWidgets import QProgressBar
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        self.chips = QHBoxLayout()
        self.chips.setSpacing(4)
        self._chip_labels = []
        layout.addLayout(self.chips)
        row = QHBoxLayout()
        self.detail = QLabel()
        self.detail.setTextFormat(Qt.RichText)
        self.detail.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setMaximumWidth(220)
        self.bar.setTextVisible(True)
        row.addWidget(self.detail, 1)
        row.addWidget(self.bar)
        layout.addLayout(row)
        self.heartbeat = QLabel()
        self.heartbeat.setTextFormat(Qt.RichText)
        self.heartbeat.setWordWrap(True)
        layout.addWidget(self.heartbeat)
        self.warnings = QLabel()              # problems found in the output, with a suggestion
        self.warnings.setTextFormat(Qt.RichText)
        self.warnings.setWordWrap(True)
        self.warnings.setVisible(False)
        layout.addWidget(self.warnings)
        from PySide6.QtWidgets import QComboBox
        selector = QHBoxLayout()
        self.step_label = QLabel("Plots of")
        self.step_combo = QComboBox()
        self.step_combo.setToolTip("Convergence plots of the current step (followed automatically) or of a "
                                   "previous step of the workflow")
        self.step_combo.activated.connect(lambda _i: self._replot())
        selector.addWidget(self.step_label)
        selector.addWidget(self.step_combo, 1)
        self.step_label.setVisible(False)
        self.step_combo.setVisible(False)
        layout.addLayout(selector)
        self.figure = Figure(figsize=(5, 1.8), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setMinimumHeight(150)
        self.canvas.setMaximumHeight(190)
        layout.addWidget(self.canvas)
        self._tick = 0
        self._plotted = None
        self._lines = None          # (layout, [(axes, line)]) of the several plots, updated in place
        self._info = None
        self._cpu = None            # (time, cpu seconds) of the previous sample
        self._cpu_text = ""
        self._last_change = None    # (newest mtime seen, time it was seen)

    def reset(self):
        self._plotted, self._cpu, self._cpu_text, self._last_change = None, None, "", None
        self._lines = None
        self._info = None
        self.step_combo.clear()
        self.step_combo.setVisible(False)
        self.step_label.setVisible(False)
        self.warnings.setVisible(False)
        self.figure.clear()
        self.canvas.draw_idle()

    def update_from(self, info, pid=None, running=True):
        t = theme.current()
        self._tick += 1
        stages = info["stages"]
        while len(self._chip_labels) < len(stages):
            label = QLabel()
            label.setTextFormat(Qt.RichText)
            self._chip_labels.append(label)
            self.chips.addWidget(label)
            if len(self._chip_labels) < len(stages):
                arrow = QLabel("›")
                arrow.setProperty("muted", True)
                self.chips.addWidget(arrow)
        if self.chips.count() and self.chips.itemAt(self.chips.count() - 1).spacerItem() is None:
            self.chips.addStretch(1)
        active = None
        for label, (name, state, detail) in zip(self._chip_labels, stages):
            if state == "active" and running:
                symbol, color = self.SPINNER[self._tick % 4], t.accent
                active = (name, detail)
            elif state == "active":
                symbol, color = "■", t.warning
                active = (name, detail)
            else:
                symbol, color = {"done": ("✓", t.success), "error": ("✗", t.danger)}.get(state, ("○", t.muted))
                if state == "error":
                    active = (name, detail)
            weight = "bold" if state in ("active", "error") else "normal"
            label.setText(f"<span style='color:{color}'>{symbol}</span> "
                          f"<span style='font-weight:{weight}'>{name}</span>")
            label.setToolTip(detail)
        if info.get("finished"):
            self.detail.setText(f"<span style='color:{t.success}'><b>All stages done</b></span>")
            self.bar.setRange(0, 100)
            self.bar.setValue(100)
        elif active:
            name, detail = active
            eta = info.get("eta") or ""
            if eta:
                eta = eta if eta[:1] in "≈~<>" or eta.startswith(("unknown", "this step")) else f"about {eta}"
                eta = f"<br><span style='color:{t.muted}'>Time left: {eta}</span>"
            self.detail.setText(f"<b>{name}</b>" + (f": {detail}" if detail else "") + eta)
            if info.get("fraction") is None:
                self.bar.setRange(0, 0 if running else 100)       # busy indicator: no measurable progress
            else:
                self.bar.setRange(0, 100)
                self.bar.setValue(int(round(100 * info["fraction"])))
        self._heartbeat(info.get("files", []), pid, running)
        self._info = info
        self._update_selector(info.get("history") or [], info.get("current"))
        self._replot()

    def _update_selector(self, history, current):
        """Step selector: 'current step' (follows the run) and every step already started."""
        combo = self.step_combo
        names = ["Current step (follows the run)"] + [
            h["name"] + ("  (running)" if h["index"] == current and h.get("state") == "active" else "")
            for h in history]
        if [combo.itemText(i) for i in range(combo.count())] != names:
            chosen = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(names[0], None)
            for h, name in zip(history, names[1:]):
                combo.addItem(name, h["index"])
            index = combo.findData(chosen) if chosen is not None else 0
            combo.setCurrentIndex(max(0, index))
            combo.blockSignals(False)
        visible = len(history) > 1
        combo.setVisible(visible)
        self.step_label.setVisible(visible)

    def _replot(self):
        info = self._info or {}
        chosen = self.step_combo.currentData() if not self.step_combo.isHidden() else None
        entry = next((h for h in info.get("history") or [] if h["index"] == chosen), None)
        if entry is not None:
            plots, warnings = entry["plots"], entry["warnings"]
        else:
            plots = info.get("plots")
            if plots is None:
                plots = [info["plot"]] if info.get("plot") else []
            warnings = info.get("warnings") or []
        self._show_warnings(warnings)
        self._plot_all(plots)

    def _show_warnings(self, warnings):
        t = theme.current()
        if not warnings:
            self.warnings.setVisible(False)
            return
        rows = []
        for w in warnings[:5]:
            color = {"error": t.danger, "warning": t.warning}.get(w.get("level"), t.muted)
            symbol = {"error": "✗", "warning": "⚠"}.get(w.get("level"), "ℹ")
            count = f" (×{w['count']})" if w.get("count", 1) > 1 else ""
            text = f"<span style='color:{color}'><b>{symbol} {_html(w['title'])}</b>{count}</span>"
            if w.get("text"):
                text += f"<br><span style='color:{t.muted}'>{_html(w['text'])}</span>"
            if w.get("hint"):
                text += f"<br>→ {_html(w['hint'])}"
            rows.append(text)
        if len(warnings) > 5:
            rows.append(f"<span style='color:{t.muted}'>… and {len(warnings) - 5} more</span>")
        self.warnings.setText("<br>".join(rows))
        level = "error" if any(w.get("level") == "error" for w in warnings) else "warning"
        border = t.danger if level == "error" else t.warning
        self.warnings.setStyleSheet(f"QLabel {{ border: 1px solid {border}; border-radius: 4px; padding: 4px; }}")
        self.warnings.setVisible(True)

    def _plot_all(self, plots):
        """One or several plots (dicts: title, x, y, ylabel, xlabel, logy, target, target_label, kind)."""
        plots = [p for p in plots if p and len(p["x"]) >= (1 if p.get("kind") == "bar" else 2)]
        if len(plots) <= 1 and not any(p.get("logy") or p.get("kind") == "bar" for p in plots):
            self._plot(plots[0] if plots else None)        # the classic single plot
            return
        key = tuple((p["title"], len(p["x"]), p["y"][-1] if p["y"] else None, p.get("target")) for p in plots)
        key = (key, theme.current().name)
        if key == self._plotted:
            return
        self._plotted = key
        # same plots with more points (every tick of a running step): new data in the lines drawn
        layout = (tuple((p["title"], p.get("kind"), bool(p.get("logy")), p.get("target"), p.get("target_label"),
                         p.get("xlabel", "iteration"), p["ylabel"]) for p in plots), key[1])
        if self._lines is not None and self._lines[0] == layout and self._update_lines(plots, self._lines[1]):
            self.canvas.draw_idle()
            return
        self._lines = None
        self.figure.clear()
        n = len(plots)
        cols = min(n, 3)
        rows = (n + cols - 1) // cols
        height = 160 * rows + 20
        self.canvas.setMinimumHeight(min(height, 150 * rows))
        self.canvas.setMaximumHeight(height)
        self.canvas.setVisible(True)
        t = theme.current()
        axes, lines = [], []
        for i, p in enumerate(plots):
            ax = self.figure.add_subplot(rows, cols, i + 1)
            axes.append(ax)
            x, y = p["x"], p["y"]
            line = None
            if p.get("kind") == "bar":
                ax.bar(x, y, color=t.accent, width=0.8)
            elif p.get("logy"):
                pts = [(a, b) for a, b in zip(x, y) if b is not None and b > 0]
                if pts:
                    line, = ax.semilogy([a for a, _ in pts], [b for _, b in pts], "-o", ms=2.5, lw=1.2,
                                        color=t.accent)
            else:
                line, = ax.plot(x, y, "-o" if len(x) < 60 else "-", ms=2.5, lw=1.2, color=t.accent)
            lines.append(line)
            target = p.get("target")
            if target is not None and (not p.get("logy") or target > 0):
                ax.axhline(target, color=t.success, lw=1.0, ls="--", label=p.get("target_label") or "converged")
                ax.legend(fontsize=6, frameon=False, loc="best")
            ax.set_title(p["title"], fontsize=7.5)
            ax.set_xlabel(p.get("xlabel", "iteration"), fontsize=6.5)
            ax.set_ylabel(p["ylabel"], fontsize=6.5)
            ax.tick_params(labelsize=6)
        theme.style_axes(self.figure, axes)
        self.canvas.draw_idle()
        self._lines = (layout, list(zip(axes, lines)))

    @staticmethod
    def _update_lines(plots, drawn):
        """Put the new data of `plots` in the lines drawn ([(axes, line)]); False if one cannot be updated in place
        (bar chart, or a log plot that had no positive value yet)."""
        if any(line is None for _, line in drawn):
            return False
        for p, (ax, line) in zip(plots, drawn):
            x, y = p["x"], p["y"]
            if p.get("logy"):
                pts = [(a, b) for a, b in zip(x, y) if b is not None and b > 0]
                line.set_data([a for a, _ in pts], [b for _, b in pts])
            else:
                line.set_data(x, y)
                line.set_marker("o" if len(x) < 60 else "None")
            ax.relim()
            ax.autoscale_view()
        return True

    def _heartbeat(self, files, pid, running):
        t = theme.current()
        if not running:
            self.heartbeat.setText("")
            return
        now = time.time()
        newest = max((os.path.getmtime(f) for f in files if os.path.exists(f)), default=None)
        if newest is not None and (self._last_change is None or newest > self._last_change[0]):
            self._last_change = (newest, now)
        quiet = now - newest if newest is not None else None
        if pid is not None and self._tick % 2 == 0:
            sample = tree_cpu_seconds(pid)
            if sample is not None:
                cpu, n = sample
                if self._cpu is not None and now > self._cpu[0]:
                    percent = 100 * (cpu - self._cpu[1]) / (now - self._cpu[0])
                    self._cpu_text = f"CPU {percent:.0f} % ({n} process{'es' if n > 1 else ''})"
                    self._cpu_percent = percent
                self._cpu = (now, cpu)
        parts = []
        if quiet is not None:
            parts.append(f"last output {duration(quiet)} ago")
        if self._cpu_text:
            parts.append(self._cpu_text)
        text = " · ".join(parts)
        busy = getattr(self, "_cpu_percent", None)
        if quiet is not None and quiet > self.STALE:
            if busy is not None and busy > 20:
                text = (f"<span style='color:{t.muted}'>{text} — computing (this step writes nothing for a "
                        f"while)</span>")
            elif busy is not None:
                text = (f"<span style='color:{t.warning}'>⚠ {text} — no output and almost no CPU use: the run may be "
                        f"stuck (Kill it, and check the console)</span>")
            else:
                text = f"<span style='color:{t.muted}'>{text}</span>"
        else:
            beat = "●" if self._tick % 2 else "○"
            text = f"<span style='color:{t.success}'>{beat}</span> <span style='color:{t.muted}'>{text}</span>"
        self.heartbeat.setText(text)

    def _plot(self, plot):
        key = None if plot is None else (plot["title"], len(plot["x"]))
        if key == self._plotted:
            return
        self._plotted = key
        self._lines = None
        self.canvas.setMinimumHeight(150)
        self.canvas.setMaximumHeight(190)
        self.figure.clear()
        self.canvas.setVisible(plot is not None and len(plot["x"]) > 1)
        if plot is None or len(plot["x"]) < 2:
            return
        t = theme.current()
        ax = self.figure.add_subplot(111)
        ax.plot(plot["x"], plot["y"], "-", lw=1.3, color=t.accent)
        if plot.get("target") is not None:
            ax.axhline(plot["target"], color=t.success, lw=1.0, ls="--", label="converged")
            ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.set_title(plot["title"], fontsize=8)
        ax.set_xlabel(plot.get("xlabel", "iteration"), fontsize=7)
        ax.set_ylabel(plot["ylabel"], fontsize=7)
        ax.tick_params(labelsize=7)
        theme.style_axes(self.figure, [ax])
        self.canvas.draw_idle()


def _html(text):
    import html
    return html.escape(str(text))


class LiveRunPanel(QWidget):
    """Status, controls and console of a simulation started from the GUI."""

    followChanged = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = None
        self.directory = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        top = QHBoxLayout()
        self.status = QLabel("No run")
        self.status.setTextFormat(Qt.RichText)
        self.status.setWordWrap(True)
        top.addWidget(self.status, 1)
        self.pause_button = QPushButton("Pause")
        self.pause_button.setIcon(icons.icon("pause"))
        self.pause_button.setToolTip("Suspend the LAMMPS processes (and resume them)")
        self.pause_button.clicked.connect(self._toggle_pause)
        self.stop_button = QPushButton("Stop")
        self.stop_button.setIcon(icons.icon("stop"))
        self.stop_button.setToolTip("Stop cleanly: the current run, relaxation or minimization ends at the next "
                                    "check and the rest of the input is executed")
        self.stop_button.clicked.connect(lambda: self.process and self.process.stop())
        self.kill_button = QPushButton("Kill")
        self.kill_button.setIcon(icons.icon("close"))
        self.kill_button.setToolTip("Terminate the code immediately (the steps already written are kept)")
        self.kill_button.clicked.connect(lambda: self.process and self.process.kill())
        self.folder_button = QPushButton("Open folder")
        self.folder_button.setIcon(icons.icon("open"))
        self.folder_button.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(self.directory)))
        self.follow = QCheckBox("Follow the last frame")
        self.follow.setChecked(True)
        self.follow.setToolTip("Show each new frame as soon as it is written")
        self.follow.toggled.connect(self.followChanged)
        for w in (self.follow, self.pause_button, self.stop_button, self.kill_button, self.folder_button):
            top.addWidget(w)
        layout.addLayout(top)
        self.thermo = QLabel()
        self.thermo.setProperty("muted", True)
        self.thermo.setWordWrap(True)
        layout.addWidget(self.thermo)
        self.stages = StageProgress()
        self.stages.setVisible(False)
        layout.addWidget(self.stages)
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(5000)
        self.console.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.console.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        layout.addWidget(self.console, 1)
        self._set_buttons()

    def attach(self, process: RunProcess, directory, command_text, code="LAMMPS"):
        self.process = process
        self.code = code
        self.directory = directory
        self.console.clear()
        self.console.appendPlainText(f"$ cd {directory}\n$ {command_text}\n")
        self.stages.reset()
        self.stages.setVisible(False)
        process.output.connect(self._append)
        process.stateChanged.connect(lambda _s: self._set_buttons())
        self._set_buttons()

    def _append(self, text):
        bar = self.console.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        self.console.moveCursor(self.console.textCursor().MoveOperation.End)
        self.console.insertPlainText(text)
        if at_end:
            bar.setValue(bar.maximum())

    def _toggle_pause(self):
        if self.process is None:
            return
        if self.process.state == "paused":
            self.process.resume()
        else:
            self.process.pause()

    def _set_buttons(self):
        state = self.process.state if self.process else "idle"
        alive = state in ("running", "paused", "stopping")
        self.pause_button.setEnabled(alive and state != "stopping" and RunProcess.can_pause())
        self.pause_button.setText("Resume" if state == "paused" else "Pause")
        self.pause_button.setIcon(icons.icon("play" if state == "paused" else "pause"))
        self.stop_button.setEnabled(state in ("running", "paused") and self.process.can_stop)
        self.kill_button.setEnabled(alive)
        self.folder_button.setEnabled(bool(self.directory))

    def update_status(self, run, exit_code=None):
        """Status line from the process and the LiveLammpsRun."""
        t = theme.current()
        state = self.process.state if self.process else "idle"
        if state == "finished":
            ok = exit_code == 0 and run.output.status != "error"
            if self.process.interrupted == "stop" and ok:
                text, color = "stopped on request", t.warning
            elif self.process.interrupted == "kill":
                text, color = "killed", t.danger
            else:
                text, color = ("finished", t.success) if ok else (f"stopped (exit code {exit_code})", t.danger)
        else:
            text, color = {"running": ("running", t.accent), "paused": ("paused", t.warning),
                           "stopping": ("stopping…", t.warning)}.get(state, (state, t.muted))
        elapsed = self.process.elapsed() if self.process else 0
        minutes, seconds = divmod(int(elapsed), 60)
        parts = [f"<b>{getattr(self, 'code', 'LAMMPS')}</b> {run.output.version} — "
                 f"<span style='color:{color}'><b>{text}</b></span>", f"{len(run.output.steps)} frame(s)"]
        if run.last_timestep is not None:
            parts.append(f"timestep {run.last_timestep}")
        parts.append(f"{minutes}:{seconds:02d}")
        html = " · ".join(parts)
        if run.output.error:
            html += f"<br><span style='color:{t.danger}'>{run.output.error}</span>"
        self.status.setText(html)
        progress = getattr(run, "progress", None)
        if run is not None:
            from snow.gui.core.runners import run_progress
            try:
                info = progress(self.directory) if progress is not None else run_progress(run)
            except Exception:             # files in the middle of a write: next tick
                info = None
            if info is not None:
                self.stages.setVisible(True)
                alive = state in ("running", "paused", "stopping")
                self.stages.update_from(info, self.process.proc.pid if self.process and alive else None, alive)
        last = run.last_thermo()
        if last:
            self.thermo.setText("Last values: " + ", ".join(f"{k} = {v:.6g}" for k, v in last.items()))
        self._set_buttons()


def command_text(argv):
    import shlex
    return " ".join(shlex.quote(a) for a in argv) if sys.platform != "win32" else " ".join(argv)
