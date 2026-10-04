"""Batch processing dialog: the current pipeline applied to many files (in background processes), with a table of
the attributes of every processed frame, a scatter/line plot of two columns and CSV export."""

import os
import threading

import numpy as np
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QListWidget, QMessageBox, QProgressBar,
                               QPushButton, QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout,
                               QWidget)

from snow.gui.app import icons, theme
from snow.gui.core import batch


class _Signals(QObject):
    progress = Signal(int, int, str, object)
    finished = Signal(object)
    failed = Signal(str)


class BatchDialog(QDialog):
    def __init__(self, window, paths=()):
        super().__init__(window)
        self.window = window
        self.setWindowTitle("Batch processing")
        self.resize(1150, 760)
        self.rows = []
        self._cancel = threading.Event()
        self._thread = None
        self.signals = _Signals()
        self.signals.progress.connect(self._on_progress)
        self.signals.finished.connect(self._on_finished)
        self.signals.failed.connect(self._on_failed)
        layout = QVBoxLayout(self)
        n_mods = len(window.pipeline.modifiers)
        intro = QLabel(f"The current pipeline ({n_mods} modifier(s): "
                       + (", ".join(m.title for m in window.pipeline.modifiers if m.enabled)[:300] or "none")
                       + ") is applied to every file; the global attributes of each processed frame are collected "
                         "in one table. Drop files or folders here too.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        layout.addWidget(intro)
        split = QSplitter(Qt.Horizontal)
        layout.addWidget(split, 1)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.files = QListWidget()
        self.files.setSelectionMode(QAbstractItemView.ExtendedSelection)
        ll.addWidget(QLabel("Files"))
        ll.addWidget(self.files, 1)
        row = QHBoxLayout()
        for text, slot in (("Add files…", self.add_files), ("Add folder…", self.add_folder),
                           ("Remove", self.remove_selected), ("Clear", lambda: self.files.clear())):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        ll.addLayout(row)
        form = QFormLayout()
        self.patterns = QLineEdit(" ".join(batch.STRUCTURE_PATTERNS))
        self.patterns.setToolTip("File name patterns used for folders")
        form.addRow("Folder patterns", self.patterns)
        self.recursive = QCheckBox("Include sub-folders")
        self.recursive.setChecked(True)
        form.addRow(self.recursive)
        self.which = QComboBox()
        self.which.addItems(["last", "first", "all"])
        self.which.setToolTip("Frames of each file to process (last: e.g. the final structure of a relaxation)")
        form.addRow("Frames", self.which)
        self.every = QSpinBox()
        self.every.setRange(1, 100000)
        form.addRow("Every n-th frame (all)", self.every)
        self.workers = QSpinBox()
        self.workers.setRange(1, max(1, os.cpu_count() or 1))
        self.workers.setValue(min(4, os.cpu_count() or 1))
        self.workers.setToolTip("Parallel processes (one file each)")
        form.addRow("Parallel processes", self.workers)
        self.export = QCheckBox("Also write the processed frames (extended XYZ)")
        form.addRow(self.export)
        ll.addLayout(form)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.table = QTableWidget(0, 0)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.table.cellDoubleClicked.connect(self._open_row)
        self.table.setToolTip("Double click a row to open that file at that frame")
        rl.addWidget(self.table, 3)
        plot_row = QHBoxLayout()
        self.x_col = QComboBox()
        self.y_col = QComboBox()
        self.style = QComboBox()
        self.style.addItems(["points", "line", "histogram of y"])
        for label, w in (("x", self.x_col), ("y", self.y_col), ("", self.style)):
            if label:
                plot_row.addWidget(QLabel(label))
            plot_row.addWidget(w, 1)
        rl.addLayout(plot_row)
        from snow.gui.app.results_panel import _figure_widget
        self.fig, self.canvas = _figure_widget(6, 2.6)
        rl.addWidget(self.canvas, 2)
        for w in (self.x_col, self.y_col, self.style):
            w.currentTextChanged.connect(self._plot)
        split.addWidget(right)
        split.setSizes([380, 770])

        bottom = QHBoxLayout()
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        bottom.addWidget(self.progress, 1)
        self.status = QLabel()
        self.status.setProperty("muted", True)
        bottom.addWidget(self.status, 1)
        self.run_button = QPushButton(icons.icon("play"), "Run")
        self.run_button.clicked.connect(self.run)
        self.stop_button = QPushButton(icons.icon("stop"), "Stop")
        self.stop_button.clicked.connect(self._cancel.set)
        self.stop_button.setEnabled(False)
        self.csv_button = QPushButton(icons.icon("save"), "Export CSV…")
        self.csv_button.clicked.connect(self.export_csv)
        self.csv_button.setEnabled(False)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        for b in (self.run_button, self.stop_button, self.csv_button, close):
            bottom.addWidget(b)
        layout.addLayout(bottom)
        self.setAcceptDrops(True)
        self.add_paths(paths)

    # --- files ---------------------------------------------------------------------------------

    def add_paths(self, paths):
        found = batch.collect_files(paths, self.patterns.text().split(), self.recursive.isChecked())
        present = {self.files.item(k).text() for k in range(self.files.count())}
        for f in found:
            if f not in present:
                self.files.addItem(f)
        self.status.setText(f"{self.files.count()} file(s)")

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Add files", self.window._last_dir())
        self.add_paths(paths)

    def add_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Add folder", self.window._last_dir())
        if path:
            self.add_paths([path])

    def remove_selected(self):
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])

    # --- run -----------------------------------------------------------------------------------

    def run(self):
        files = [self.files.item(k).text() for k in range(self.files.count())]
        if not files:
            self.status.setText("Add files or folders first")
            return
        export_dir = None
        if self.export.isChecked():
            export_dir = QFileDialog.getExistingDirectory(self, "Directory of the processed frames",
                                                          os.path.dirname(files[0]))
            if not export_dir:
                return
        pipeline = self.window.pipeline.to_dict()
        self.rows = []
        self._cancel.clear()
        self.progress.setRange(0, len(files))
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        which, every, workers = self.which.currentText(), self.every.value(), self.workers.value()

        def work():
            try:
                rows = batch.run_batch(files, pipeline, which, every, workers, export_dir,
                                       progress=lambda d, n, p, r: self.signals.progress.emit(d, n, p, r),
                                       cancelled=self._cancel.is_set)
                self.signals.finished.emit(rows)
            except Exception as err:
                self.signals.failed.emit(f"{type(err).__name__}: {err}")
        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    def _on_progress(self, done, total, path, rows):
        self.progress.setValue(done)
        errors = sum(bool(r.get("Errors")) for r in rows)
        self.status.setText(f"{done}/{total}: {os.path.basename(path)}" + (f" ({errors} with errors)" if errors
                                                                          else ""))
        self.rows.extend(rows)
        self._fill_table()

    def _on_finished(self, rows):
        self.rows = rows
        self._fill_table()
        self.progress.setVisible(False)
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.csv_button.setEnabled(bool(rows))
        n_err = sum(bool(r.get("Errors")) for r in rows)
        self.status.setText(f"{len(rows)} frame(s) from {len({r['File'] for r in rows})} file(s)"
                            + (" — stopped" if self._cancel.is_set() else "")
                            + (f" — {n_err} with errors (see the Errors column)" if n_err else ""))

    def _on_failed(self, message):
        self.progress.setVisible(False)
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        QMessageBox.critical(self, "Batch processing", message)

    # --- table and plot ------------------------------------------------------------------------

    def _fill_table(self):
        cols = batch.columns(self.rows)
        self.table.setSortingEnabled(False)
        self.table.clear()
        self.table.setColumnCount(len(cols))
        self.table.setRowCount(len(self.rows))
        self.table.setHorizontalHeaderLabels(cols)
        for r, row in enumerate(self.rows):
            for c, key in enumerate(cols):
                v = row.get(key, "")
                if key == "File":
                    item = QTableWidgetItem(os.path.basename(v))
                    item.setToolTip(v)
                    item.setData(Qt.UserRole + 1, r)
                elif isinstance(v, float):
                    item = QTableWidgetItem(f"{v:.6g}")
                    item.setData(Qt.EditRole, v)
                else:
                    item = QTableWidgetItem(str(v))
                if key == "Errors" and v:
                    item.setForeground(Qt.red)
                    item.setToolTip(str(v).replace("; ", "\n"))
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.table.setItem(r, c, item)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()
        for c in range(self.table.columnCount()):
            self.table.setColumnWidth(c, min(self.table.columnWidth(c), 260))
        numeric = [c for c in cols if c not in ("File", "Errors") and
                   any(isinstance(row.get(c), float) for row in self.rows)]
        for combo, default in ((self.x_col, "Frame"), (self.y_col, None)):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(["(file index)"] + numeric)
            if current in numeric or current == "(file index)":
                combo.setCurrentText(current)
            elif default in numeric:
                combo.setCurrentText(default)
            elif combo is self.y_col and numeric:
                useful = [c for c in numeric if c not in ("Frame", "Number of atoms", "Seconds")]
                combo.setCurrentText(useful[0] if useful else numeric[min(1, len(numeric) - 1)])
            combo.blockSignals(False)
        self._plot()

    def _column(self, name):
        if name == "(file index)":
            files = list(dict.fromkeys(r["File"] for r in self.rows))
            return np.array([files.index(r["File"]) for r in self.rows], float)
        return np.array([r.get(name) if isinstance(r.get(name), float) else np.nan for r in self.rows], float)

    def _plot(self, *args):
        from snow.gui.app.results_panel import _style_axes
        self.fig.clear()
        if not self.rows or not self.y_col.currentText():
            self.canvas.draw_idle()
            return
        ax = self.fig.add_subplot(111)
        y = self._column(self.y_col.currentText())
        color = theme.current().accent
        if self.style.currentText() == "histogram of y":
            ax.hist(y[np.isfinite(y)], bins=30, color=color, alpha=0.8)
            ax.set_xlabel(self.y_col.currentText())
            ax.set_ylabel("Count")
        else:
            x = self._column(self.x_col.currentText())
            ok = np.isfinite(x) & np.isfinite(y)
            order = np.argsort(x[ok])
            ax.plot(x[ok][order], y[ok][order], "o" if self.style.currentText() == "points" else "o-", ms=4,
                    color=color)
            ax.set_xlabel(self.x_col.currentText())
            ax.set_ylabel(self.y_col.currentText())
        _style_axes(ax)
        self.canvas.draw_idle()

    def _open_row(self, r, _c):
        item = self.table.item(r, 0)
        row = self.rows[item.data(Qt.UserRole + 1)] if item is not None else None
        if row and self.window.open_file(row["File"]) and row.get("Frame", 0) >= 0:
            self.window.anim.slider.setValue(int(row["Frame"]))

    def export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", os.path.join(self.window._last_dir(),
                                                                               "batch.csv"), "CSV (*.csv)")
        if path:
            batch.write_csv(path, self.rows)
            self.status.setText(f"Written {path}")

    def closeEvent(self, event):
        self._cancel.set()
        super().closeEvent(event)
