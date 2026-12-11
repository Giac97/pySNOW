"""Quantum ESPRESSO tasks beyond pw.x (snow.electronic.qe_tasks): the pages of the pw.x dialog (cutoffs,
pseudopotentials with their checks, k-points, magnetism, cards, execution) plus a Task page. The steps run one after
the other (snow.electronic.workflow.run_workflow) and are followed live stage by stage; the results open in pySNOW
(densities and potentials as volumes, spectra, modes, phonon bands, Hubbard U, Wannier centres, orderings)."""

import json
import os
import shutil
from dataclasses import replace

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QComboBox, QFormLayout, QLabel, QListWidgetItem, QStackedWidget

from snow.electronic import qe_tasks as T
from snow.gui.app import theme
from snow.gui.app.input_widgets import FieldsPage, page_frame
from snow.gui.app.qe_dialog import QEInputDialog

STATE_KEY = "qe/tasks"


class QETaskDialog(QEInputDialog):
    single_pw_run = False

    def __init__(self, frame, directory, parent=None, task="post"):
        self._task_ready = False
        super().__init__(frame, directory, parent)
        self.setWindowTitle("Quantum ESPRESSO tasks")
        try:
            saved = json.loads(QSettings("pySNOW", "snow-gui").value(STATE_KEY, "{}"))
        except (TypeError, ValueError):
            saved = {}
        periodic = frame.box is not None and any(frame.pbc)
        page, layout = page_frame(
            "Task", "What to compute after the self-consistent run. The settings of the other pages (cutoffs, "
            "pseudopotentials, smearing, spin, k-points) are used by every pw.x step; the calculation type is set "
            "by the task. The Checks page tells whether the pseudopotentials suit the task.")
        form = QFormLayout()
        layout.addLayout(form)
        self.task = QComboBox()
        for key, label in T.TASKS.items():
            self.task.addItem(label, key)
        form.addRow("Task", self.task)
        self.task_pages = QStackedWidget()
        self.task_fields = {}
        for key in T.TASKS:
            fields = T.task_fields(key, periodic)
            values = {f.name: f.default for f in fields}
            values.update({k: v for k, v in saved.get(key, {}).items() if k in values})
            sub = FieldsPage(T.TASKS[key], "", fields, values, self._changed)
            self.task_fields[key] = sub
            self.task_pages.addWidget(sub)
        layout.addWidget(self.task_pages, 1)
        self.task_info = QLabel()
        self.task_info.setWordWrap(True)
        self.task_info.setProperty("muted", True)
        layout.addWidget(self.task_info)
        index = next(i for i in range(self.nav.count()) if self.nav.item(i).text() == "Run in pySNOW")
        self.nav.insertItem(index, QListWidgetItem("Task"))
        self.stack.insertWidget(index, page)
        self.task.currentIndexChanged.connect(self._task_changed)
        start = task if task != "post" else saved.get("task", task)      # a task asked for, else the last one
        self.task.setCurrentIndex(max(0, self.task.findData(start)))
        self.task_pages.setCurrentIndex(self.task.currentIndex())
        self.nav.setCurrentRow(index)
        self._task_ready = True
        self._changed()

    # --- task -----------------------------------------------------------------------------------

    def current_task(self):
        return self.task.currentData()

    def task_settings(self):
        return self.task_fields[self.current_task()].values()

    def _task_changed(self, index):
        self.task_pages.setCurrentIndex(index)
        self._changed()

    def check_tasks(self):
        if not getattr(self, "_task_ready", False):
            return ()
        return T.check_keys(self.current_task(), self.task_settings())

    def run_label(self):
        from snow.gui.app.input_widgets import frame_formula
        if not getattr(self, "_task_ready", False):
            return super().run_label()
        return f"{frame_formula(self.frame.elements)}_qe-{self.current_task()}"

    def build(self, absolute_pseudo_dir=False):
        values = self.values()
        if absolute_pseudo_dir:
            values["CONTROL"]["pseudo_dir"] = self.pseudo_dir()
        return T.build_task(self.current_task(), self.task_settings(), self.frame, values,
                            self.species_page.species(), self.structure_page.options(), self.kpoints_page.kpoints(),
                            self.extra(), self.initial())

    def _changed(self, *args):
        super()._changed(*args)
        if not getattr(self, "_task_ready", False) or self._loading:
            return
        for page in self.task_fields.values():
            page.show_relevant()
        try:
            files, steps, info = self.build()
        except Exception as err:
            self.task_info.setText(f"⚠ {err}")
            theme.set_status(self.task_info, "danger")
            return
        self.text.setPlainText("\n".join(f"! ===== {name} =====\n{text}" for name, text in files.items()))
        theme.set_status(self.task_info)
        self.task_info.setText("Steps: " + " → ".join(f"{s['name']} ({s['program']})" for s in steps) + ".")

    def _save_state(self):
        super()._save_state()
        if getattr(self, "_task_ready", False):
            saved = {key: page.values() for key, page in self.task_fields.items()}
            saved["task"] = self.current_task()
            QSettings("pySNOW", "snow-gui").setValue(STATE_KEY, json.dumps(saved))

    # --- run ------------------------------------------------------------------------------------

    def _commands(self, programs):
        """argv templates of the programs ({input}): MPI for the parallel codes, next to pw.x or in PATH."""
        from snow.gui.core.runners import with_mpi
        exe = self.exec_page.validated()
        ranks, threads = self.exec_page.ranks.value(), self.exec_page.threads.value()
        commands, env = {}, {}
        for program in programs:
            local = os.path.join(os.path.dirname(exe.path), program)
            path = local if os.path.isfile(local) else shutil.which(program)
            if not path:
                raise ValueError(f"{program} not found next to pw.x or in PATH")
            serial = program in T.SERIAL
            commands[program], env = with_mpi(replace(exe, path=path, code=program), [path, "-in", "{input}"],
                                              1 if serial else ranks, threads)
        return commands, env

    def run_live(self):
        from snow.gui.app.workflow_dialog import start_workflow
        from snow.gui.core.runners import STOP_FILE
        self._changed()
        if not self.checks_allow_run():
            return
        try:
            files, steps, info = self.build(absolute_pseudo_dir=True)
            commands, env = self._commands(sorted({s["program"] for s in steps}))
        except Exception as err:
            self.error.setText(f"⚠ {err}")
            theme.set_status(self.error, "danger")
            return
        if not self._fetch_missing():
            return
        directory = self.exec_page.run_directory(self, self.directory, self.run_label())
        if directory is None:
            return
        config = dict(info, steps=steps, stop_file=STOP_FILE, commands=commands)
        start_workflow(self, directory, files, config, env, f"QE {self.current_task()}")


__all__ = ["QETaskDialog"]
