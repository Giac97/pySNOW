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


def descendants(pid):
    """Process ids of all the descendants of a process (Linux /proc, otherwise pgrep -P)."""
    children = {}
    if os.path.isdir("/proc"):
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat") as f:
                    stat = f.read()
            except OSError:
                continue
            ppid = int(stat[stat.rfind(")") + 2:].split()[1])   # the name may contain spaces
            children.setdefault(ppid, []).append(int(entry))
    out, todo = [], [pid]
    while todo:
        current = todo.pop()
        if children:
            kids = children.get(current, [])
        else:
            try:
                result = subprocess.run(["pgrep", "-P", str(current)], capture_output=True, text=True, timeout=5)
                kids = [int(x) for x in result.stdout.split()]
            except (OSError, subprocess.TimeoutExpired, ValueError):
                kids = []
        out += kids
        todo += kids
    return out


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
                text, color = "stopped on request", "#e0a030"
            elif self.process.interrupted == "kill":
                text, color = "killed", t.danger
            else:
                text, color = ("finished", t.success) if ok else (f"stopped (exit code {exit_code})", t.danger)
        else:
            text, color = {"running": ("running", t.accent), "paused": ("paused", "#e0a030"),
                           "stopping": ("stopping…", "#e0a030")}.get(state, (state, t.muted))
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
        last = run.last_thermo()
        if last:
            self.thermo.setText("Last values: " + ", ".join(f"{k} = {v:.6g}" for k, v in last.items()))
        self._set_buttons()


def command_text(argv):
    import shlex
    return " ".join(shlex.quote(a) for a in argv) if sys.platform != "win32" else " ".join(argv)
