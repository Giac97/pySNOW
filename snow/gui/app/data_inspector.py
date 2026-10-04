"""Bottom panel showing the pipeline output: particles, attributes, data tables (with plots), sites, time series."""

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QSize, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QLineEdit, QListWidget, QMessageBox, QProgressBar, QPushButton, QSplitter,
                               QTableView, QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import theme
from snow.gui.core import expressions
from snow.gui.core.frame import DataTable


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    if isinstance(v, complex):
        return f"{v.real:.6g}"
    return str(v)


class PlotWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(5, 3), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(QSize(16, 16))
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas, 1)
        self._last = None
        theme.style_axes(self.figure, [])

    def restyle(self):
        """Re-draw the last plot with the current theme (and matplotlib toolbar icons for its background)."""
        layout = self.layout()
        layout.removeWidget(self.toolbar)
        self.toolbar.deleteLater()
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setIconSize(QSize(16, 16))
        layout.insertWidget(0, self.toolbar)
        if self._last is not None:
            method, args = self._last
            method(*args)
        else:
            self.clear()

    def _finish(self):
        theme.style_axes(self.figure, self.figure.axes)
        self.canvas.draw_idle()

    def plot_table(self, table: DataTable):
        self._last = (self.plot_table, (table,))
        self.figure.clear()
        ax = self.figure.add_subplot()
        x = np.asarray(table.x, dtype=float)
        n = len(table.columns)
        for k, (name, y) in enumerate(table.columns.items()):
            y = np.asarray(y, dtype=float)
            if table.plot_kind == "bar":
                if table.x_ticklabels is not None:
                    width = 0.8 / n
                    pos = np.arange(len(x)) + (k - (n - 1) / 2) * width
                else:
                    width = (np.min(np.diff(x)) if len(x) > 1 else 1.0) * 0.9 / n
                    pos = x + (k - (n - 1) / 2) * width
                ax.bar(pos, y, width=width, label=name)
            elif table.plot_kind == "scatter":
                ax.plot(x, y, "o", ms=3, label=name)
            else:
                ax.plot(x, y, "-", lw=1.4, label=name)
        if table.x_ticklabels is not None:
            ax.set_xticks(np.arange(len(x)))
            ax.set_xticklabels(table.x_ticklabels, rotation=35, ha="right", fontsize=8)
        if table.log_y:
            ax.set_yscale("log")
        ax.set_xlabel(table.x_label)
        ax.set_ylabel(table.y_label)
        ax.set_title(table.title, fontsize=10)
        if n > 1:
            ax.legend(fontsize=8)
        self._finish()

    def plot_series(self, x, series: dict, x_label="Frame"):
        self._last = (self.plot_series, (x, series, x_label))
        self.figure.clear()
        ax = self.figure.add_subplot()
        axes = [ax]
        for k, (name, y) in enumerate(series.items()):
            target = ax if k == 0 else ax.twinx() if len(series) == 2 else ax
            if target is not ax:
                axes.append(target)
            line, = target.plot(x, y, "-o", ms=2.5, lw=1.2, label=name, color=f"C{k}")
            if len(series) <= 2:
                target.set_ylabel(name, color=line.get_color())
        ax.set_xlabel(x_label)
        if len(series) > 2:
            ax.legend(fontsize=8)
        self._finish()  # twin axes keep the series colors on their labels

    def clear(self):
        self._last = None
        self.figure.clear()
        theme.style_axes(self.figure, [])
        self.canvas.draw_idle()


class ParticleModel(QAbstractTableModel):
    def __init__(self):
        super().__init__()
        self.frame = None
        self.rows = np.zeros(0, int)
        self.columns = []

    def set_frame(self, frame, rows=None):
        self.beginResetModel()
        self.frame = frame
        self.rows = np.arange(frame.n_atoms) if rows is None else rows
        self.columns = [("Index", None), ("Element", None), ("X", 0), ("Y", 1), ("Z", 2)]
        for name, values in frame.properties.items():
            values = np.asarray(values)
            if name == "Color":
                continue
            if values.ndim == 2:
                self.columns += [(f"{name}.{i}", (name, i)) for i in range(values.shape[1])]
            else:
                self.columns.append((name, (name, None)))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if self.frame is None else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return len(self.columns)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.columns[section][0]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or self.frame is None:
            return None
        i = int(self.rows[index.row()])
        name, key = self.columns[index.column()]
        if name == "Index":
            return str(i)
        if name == "Element":
            return str(self.frame.elements[i])
        if isinstance(key, int):
            return f"{self.frame.positions[i, key]:.5f}"
        prop, comp = key
        v = self.frame.properties[prop][i]
        return _fmt(v[comp] if comp is not None else v)

    def atom_at(self, row):
        return int(self.rows[row])


class DataInspector(QTabWidget):
    atomSelected = Signal(int)
    computeTimeSeries = Signal()
    cancelTimeSeries = Signal()
    frameRequested = Signal(int)          # click on a time series plot: show that frame

    def __init__(self, parent=None):
        super().__init__(parent)
        self.frame = None
        self._time_series = None
        self._build_particles()
        self._build_attributes()
        self._build_tables()
        self._build_sites()
        self._build_trajectory()

    # --- construction --------------------------------------------------------------------------

    def _build_particles(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)
        row = QHBoxLayout()
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText('Filter expression, e.g. CN < 9 and Element == "Au"  (Enter to apply)')
        self.filter_edit.returnPressed.connect(self._apply_filter)
        self.filter_label = QLabel()
        row.addWidget(self.filter_edit, 1)
        row.addWidget(self.filter_label)
        export = QPushButton("Export CSV…")
        export.clicked.connect(self._export_particles)
        row.addWidget(export)
        layout.addLayout(row)
        self.particle_model = ParticleModel()
        self.particle_view = QTableView()
        self.particle_view.setModel(self.particle_model)
        self.particle_view.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.particle_view.setSelectionMode(QAbstractItemView.SingleSelection)
        self.particle_view.verticalHeader().setVisible(False)
        self.particle_view.setAlternatingRowColors(True)
        self.particle_view.setShowGrid(False)
        self.particle_view.verticalHeader().setDefaultSectionSize(20)
        self.particle_view.selectionModel().currentRowChanged.connect(
            lambda cur, prev: cur.isValid() and self.atomSelected.emit(self.particle_model.atom_at(cur.row())))
        layout.addWidget(self.particle_view)
        self.addTab(w, "Particles")

    def _build_attributes(self):
        self.attr_table = QTableWidget(0, 2)
        self.attr_table.setHorizontalHeaderLabels(["Attribute", "Value"])
        self.attr_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.attr_table.horizontalHeader().setStretchLastSection(True)
        self.attr_table.verticalHeader().setVisible(False)
        self.attr_table.setAlternatingRowColors(True)
        self.attr_table.setShowGrid(False)
        self.attr_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.addTab(self.attr_table, "Attributes")

    def _build_tables(self):
        w = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(2, 2, 2, 2)
        self.table_list = QListWidget()
        self.table_list.currentTextChanged.connect(self._show_table)
        ll.addWidget(self.table_list, 1)
        self.show_values = QCheckBox("Show values")
        self.show_values.toggled.connect(lambda _: self._show_table(self.table_list.currentItem().text()
                                                                    if self.table_list.currentItem() else ""))
        ll.addWidget(self.show_values)
        b = QPushButton("Export CSV…")
        b.clicked.connect(self._export_table)
        ll.addWidget(b)
        w.addWidget(left)
        right = QSplitter(Qt.Horizontal)
        self.table_plot = PlotWidget()
        right.addWidget(self.table_plot)
        self.table_values = QTableWidget()
        self.table_values.setVisible(False)
        self.table_values.verticalHeader().setVisible(False)
        right.addWidget(self.table_values)
        w.addWidget(right)
        w.setSizes([180, 800])
        self.addTab(w, "Data tables")

    def _build_sites(self):
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(2, 2, 2, 2)
        row = QHBoxLayout()
        self.site_combo = QComboBox()
        self.site_combo.currentTextChanged.connect(self._show_sites)
        row.addWidget(QLabel("Site set:"))
        row.addWidget(self.site_combo, 1)
        b = QPushButton("Export XYZ…")
        b.clicked.connect(self._export_sites)
        row.addWidget(b)
        layout.addLayout(row)
        self.site_table = QTableWidget()
        self.site_table.verticalHeader().setVisible(False)
        self.site_table.setAlternatingRowColors(True)
        self.site_table.setShowGrid(False)
        self.site_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        layout.addWidget(self.site_table)
        self.addTab(w, "Sites")

    def _build_trajectory(self):
        from PySide6.QtWidgets import QFormLayout, QSpinBox
        w = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(2, 2, 2, 2)
        info = QLabel("Evaluate the pipeline on the frames and analyse global attributes along the trajectory. "
                      "Click the plot to show a frame.")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        ll.addWidget(info)
        row = QHBoxLayout()
        self.ts_button = QPushButton("Compute")
        self.ts_button.clicked.connect(self.computeTimeSeries)
        self.ts_cancel = QPushButton("Cancel")
        self.ts_cancel.clicked.connect(self.cancelTimeSeries)
        self.ts_cancel.setEnabled(False)
        row.addWidget(self.ts_button)
        row.addWidget(self.ts_cancel)
        ll.addLayout(row)
        form = QFormLayout()
        self.ts_every = QSpinBox()
        self.ts_every.setRange(1, 100000)
        self.ts_every.setToolTip("Evaluate one frame every n (faster for long trajectories)")
        form.addRow("Every n-th frame", self.ts_every)
        self.ts_progress = QProgressBar()
        ll.addLayout(form)
        ll.addWidget(self.ts_progress)
        self.ts_list = QListWidget()
        self.ts_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.ts_list.itemSelectionChanged.connect(self._plot_time_series)
        ll.addWidget(self.ts_list, 1)
        opts = QFormLayout()
        self.ts_x = QComboBox()
        self.ts_x.addItem("Frame")
        self.ts_x.currentTextChanged.connect(self._plot_time_series)
        opts.addRow("x axis", self.ts_x)
        self.ts_mode = QComboBox()
        self.ts_mode.addItems(["vs x", "histogram", "autocorrelation", "block averaging", "cumulative average"])
        self.ts_mode.currentTextChanged.connect(self._plot_time_series)
        opts.addRow("Plot", self.ts_mode)
        self.ts_window = QSpinBox()
        self.ts_window.setRange(0, 100000)
        self.ts_window.setSpecialValueText("off")
        self.ts_window.setToolTip("Centred running average over this many points")
        self.ts_window.valueChanged.connect(self._plot_time_series)
        opts.addRow("Running average", self.ts_window)
        discard = QHBoxLayout()
        self.ts_discard = QSpinBox()
        self.ts_discard.setRange(0, 10 ** 7)
        self.ts_discard.setToolTip("Points excluded from the statistics (equilibration)")
        self.ts_discard.valueChanged.connect(self._plot_time_series)
        auto = QPushButton("auto")
        auto.setToolTip("Equilibration detected for the first selected series (maximum number of uncorrelated "
                        "samples)")
        auto.clicked.connect(self._auto_discard)
        discard.addWidget(self.ts_discard, 1)
        discard.addWidget(auto)
        opts.addRow("Discard first", discard)
        self.ts_band = QCheckBox("Mean ± error band")
        self.ts_band.toggled.connect(self._plot_time_series)
        opts.addRow(self.ts_band)
        ll.addLayout(opts)
        b = QPushButton("Export CSV…")
        b.clicked.connect(self._export_time_series)
        ll.addWidget(b)
        self.ts_list.setMinimumHeight(110)
        from PySide6.QtWidgets import QScrollArea
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(left)
        w.addWidget(scroll)
        right = QSplitter(Qt.Vertical)
        self.ts_plot = PlotWidget()
        self.ts_plot.canvas.mpl_connect("button_press_event", self._ts_clicked)
        right.addWidget(self.ts_plot)
        self.ts_stats = QTableWidget(0, 9)
        self.ts_stats.setHorizontalHeaderLabels(["Series", "Mean", "± SEM (blocks)", "Std", "Min", "Max", "τ (pts)",
                                                 "N eff", "Drift / x"])
        self.ts_stats.verticalHeader().setVisible(False)
        self.ts_stats.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.ts_stats.setToolTip("Statistics after the discarded points. τ: integrated autocorrelation time in points; "
                                 "N eff: independent samples; SEM from block averaging (correlation aware); "
                                 "drift: slope of a linear fit")
        right.addWidget(self.ts_stats)
        right.setSizes([380, 130])
        w.addWidget(right)
        w.setSizes([260, 800])
        self._ts_marker = []
        self.addTab(w, "Time series")

    def refresh_style(self):
        self.setDocumentMode(True)
        self.table_plot.restyle()
        self.ts_plot.restyle()

    # --- updates -------------------------------------------------------------------------------

    def set_frame(self, frame):
        self.frame = frame
        self._apply_filter()
        self._update_marker()

        self.attr_table.setRowCount(len(frame.attributes))
        for r, (k, v) in enumerate(frame.attributes.items()):
            self.attr_table.setItem(r, 0, QTableWidgetItem(str(k)))
            self.attr_table.setItem(r, 1, QTableWidgetItem(_fmt(v)))

        current = self.table_list.currentItem().text() if self.table_list.currentItem() else None
        self.table_list.blockSignals(True)
        self.table_list.clear()
        self.table_list.addItems(list(frame.tables))
        self.table_list.blockSignals(False)
        names = list(frame.tables)
        if names:
            self.table_list.setCurrentRow(names.index(current) if current in names else 0)
            self._show_table(self.table_list.currentItem().text())
        else:
            self.table_plot.clear()
            self.table_values.setRowCount(0)

        current = self.site_combo.currentText()
        self.site_combo.blockSignals(True)
        self.site_combo.clear()
        self.site_combo.addItems(list(frame.sites))
        if current in frame.sites:
            self.site_combo.setCurrentText(current)
        self.site_combo.blockSignals(False)
        self._show_sites(self.site_combo.currentText())

    def select_atom(self, index):
        rows = np.where(self.particle_model.rows == index)[0]
        if len(rows):
            self.particle_view.blockSignals(True)
            self.particle_view.selectRow(int(rows[0]))
            self.particle_view.scrollTo(self.particle_model.index(int(rows[0]), 0))
            self.particle_view.blockSignals(False)

    def _apply_filter(self):
        if self.frame is None:
            return
        expr = self.filter_edit.text().strip()
        rows = None
        self.filter_edit.setStyleSheet("")
        self.filter_edit.setToolTip("Available names: " + ", ".join(expressions.available_names(self.frame)))
        if expr:
            try:
                rows = np.where(expressions.evaluate(self.frame, expr).astype(bool))[0]
            except Exception as err:
                self.filter_edit.setStyleSheet(f"color: {theme.current().danger};")
                self.filter_edit.setToolTip(str(err))
        self.particle_model.set_frame(self.frame, rows)
        shown = self.particle_model.rowCount()
        self.filter_label.setText(f"{shown} / {self.frame.n_atoms} atoms")

    def _show_table(self, name):
        if self.frame is None or name not in self.frame.tables:
            return
        table = self.frame.tables[name]
        self.table_plot.plot_table(table)
        self.table_values.setVisible(self.show_values.isChecked())
        if self.show_values.isChecked():
            cols = [table.x_label] + list(table.columns)
            self.table_values.setColumnCount(len(cols) + (table.x_ticklabels is not None))
            headers = (["label"] if table.x_ticklabels is not None else []) + cols
            self.table_values.setHorizontalHeaderLabels(headers)
            self.table_values.setRowCount(len(table.x))
            for r in range(len(table.x)):
                values = ([table.x_ticklabels[r]] if table.x_ticklabels is not None else []) + \
                         [table.x[r]] + [c[r] for c in table.columns.values()]
                for c, v in enumerate(values):
                    self.table_values.setItem(r, c, QTableWidgetItem(_fmt(v)))

    def _show_sites(self, name):
        if self.frame is None or name not in self.frame.sites:
            self.site_table.setRowCount(0)
            return
        sites = self.frame.sites[name]
        has_members = sites.members is not None
        headers = ["#", "X", "Y", "Z", sites.value_name] + (["Atoms"] if has_members else [])
        self.site_table.setColumnCount(len(headers))
        self.site_table.setHorizontalHeaderLabels(headers)
        n = len(sites.positions)
        self.site_table.setRowCount(n)
        for r in range(n):
            vals = [r, *sites.positions[r], sites.values[r]] + ([list(sites.members[r])] if has_members else [])
            for c, v in enumerate(vals):
                self.site_table.setItem(r, c, QTableWidgetItem(_fmt(v)))

    # --- time series ---------------------------------------------------------------------------

    def time_series_started(self, n_frames):
        self.ts_progress.setRange(0, n_frames)
        self.ts_progress.setValue(0)
        self.ts_button.setEnabled(False)
        self.ts_cancel.setEnabled(True)

    def time_series_progress(self, done):
        self.ts_progress.setValue(done)

    def set_time_series(self, frames, attributes: dict):
        self.ts_button.setEnabled(True)
        self.ts_cancel.setEnabled(False)
        self._time_series = (np.asarray(frames), attributes)
        selected = {i.text() for i in self.ts_list.selectedItems()}
        self.ts_list.clear()
        names = [k for k, v in attributes.items() if k not in ("Frame",) and np.issubdtype(np.asarray(v).dtype, np.number)]
        self.ts_list.addItems(names)
        x_now = self.ts_x.currentText()
        self.ts_x.blockSignals(True)
        self.ts_x.clear()
        self.ts_x.addItems(["Frame"] + [n for n in names if n.split(" (")[0] in ("Time", "Temperature", "Step", "Pressure",
                                                                                 "Volume", "Energy")
                                        or "time" in n.lower() or "temperature" in n.lower()] +
                           [n for n in names if not ("time" in n.lower() or "temperature" in n.lower())])
        self.ts_x.setCurrentText(x_now if x_now in ["Frame"] + names else "Frame")
        self.ts_x.blockSignals(False)
        for r in range(self.ts_list.count()):
            if self.ts_list.item(r).text() in selected:
                self.ts_list.item(r).setSelected(True)
        if not self.ts_list.selectedItems() and names:
            self.ts_list.item(0).setSelected(True)
        self._plot_time_series()

    def time_series_failed(self):
        self.ts_button.setEnabled(True)
        self.ts_cancel.setEnabled(False)

    def _ts_x(self):
        frames, attrs = self._time_series
        name = self.ts_x.currentText()
        if name in attrs and name != "Frame":
            return np.real(np.asarray(attrs[name], dtype=complex)), name
        return np.asarray(frames, float), "Frame"

    def _ts_selected(self):
        frames, attrs = self._time_series
        return {i.text(): np.real(np.asarray(attrs[i.text()], dtype=complex)) for i in self.ts_list.selectedItems()}

    def _auto_discard(self):
        from snow.descriptors.timeseries import detect_equilibration
        if self._time_series is None:
            return
        series = self._ts_selected()
        if series:
            t0, _g, _n = detect_equilibration(next(iter(series.values())))
            self.ts_discard.setValue(int(t0))

    def _plot_time_series(self):
        from snow.descriptors import timeseries as T
        if self._time_series is None:
            return
        series = self._ts_selected()
        if not series:
            return
        plot = self.ts_plot
        plot._last = (lambda: self._plot_time_series(), ())
        fig = plot.figure
        fig.clear()
        ax = fig.add_subplot()
        x, x_label = self._ts_x()
        mode = self.ts_mode.currentText()
        discard = min(self.ts_discard.value(), max(len(x) - 2, 0))
        window = self.ts_window.value()
        self._ts_marker = []
        twin = len(series) == 2 and mode in ("vs x", "cumulative average")
        stats_rows = []
        for k, (name, y) in enumerate(series.items()):
            color = f"C{k}"
            target = ax.twinx() if twin and k == 1 else ax
            st = T.summary(y, x, discard)
            stats_rows.append((name, st))
            if mode == "vs x":
                faint = window > 1
                target.plot(x, y, "-o" if len(x) < 300 else "-", ms=2.5, lw=1.0, color=color,
                            alpha=0.35 if faint else 1.0, label=name)
                if faint:
                    target.plot(x, T.running_average(y, window), "-", lw=1.8, color=color,
                                label=f"{name} (avg {window})")
                if discard:
                    target.axvspan(x[0], x[discard], color="0.5", alpha=0.12, lw=0)
                if self.ts_band.isChecked() and st:
                    target.axhline(st["mean"], color=color, lw=0.8, ls="--")
                    target.axhspan(st["mean"] - st["sem"], st["mean"] + st["sem"], color=color, alpha=0.15, lw=0)
                if twin or len(series) == 1:
                    target.set_ylabel(name, **({"color": color} if twin else {}))
            elif mode == "cumulative average":
                yy = y[discard:]
                cum = np.nancumsum(yy) / np.arange(1, len(yy) + 1)
                target.plot(x[discard:], cum, "-", color=color, label=name)
                if twin or len(series) == 1:
                    target.set_ylabel(f"<{name}>", **({"color": color} if twin else {}))
            elif mode == "histogram":
                yy = y[discard:]
                ax.hist(yy[np.isfinite(yy)], bins=min(60, max(10, int(np.sqrt(len(yy))))), alpha=0.55, color=color,
                        label=name, density=len(series) > 1)
                ax.set_xlabel(name if len(series) == 1 else "value")
                ax.set_ylabel("Count" if len(series) == 1 else "Density")
            elif mode == "autocorrelation":
                acf = T.autocorrelation(y[discard:])
                lags = np.arange(len(acf))
                n_show = min(len(acf), max(20, int(10 * (st.get("tau", 1) if st else 1))))
                ax.plot(lags[:n_show], acf[:n_show], "-", color=color, label=f"{name} (τ = {st.get('tau', 0):.1f})")
                ax.axhline(0, color="0.5", lw=0.6)
                ax.set_xlabel("Lag (points)")
                ax.set_ylabel("C(lag)")
            elif mode == "block averaging":
                sizes, sems, errs = T.block_averages(y[discard:])
                ax.errorbar(sizes, sems, yerr=errs, fmt="o-", ms=3, color=color, capsize=2, label=name)
                ax.set_xscale("log", base=2)
                ax.set_xlabel("Block size (points)")
                ax.set_ylabel("SEM estimate")
        if mode in ("vs x", "cumulative average"):
            ax.set_xlabel(x_label)
            self._draw_marker(ax)
        if len(series) > 1 and not twin or mode in ("autocorrelation", "block averaging") and len(series) >= 1:
            ax.legend(fontsize=8)
        theme.style_axes(fig, fig.axes)
        plot.canvas.draw_idle()
        self._fill_ts_stats(stats_rows)

    def _fill_ts_stats(self, rows):
        self.ts_stats.setRowCount(len(rows))
        for r, (name, st) in enumerate(rows):
            values = [name] + [st.get(k) for k in ("mean", "sem", "std", "min", "max", "tau", "n_eff", "drift")]
            for c, v in enumerate(values):
                text = v if isinstance(v, str) else ("–" if v is None or not np.isfinite(v) else _fmt(v))
                if c == 7 and isinstance(v, float):
                    text = f"{v:.1f}"
                if c == 8 and st and np.isfinite(st.get("drift_err", np.nan)):
                    text += f" ± {_fmt(st['drift_err'])}"
                item = QTableWidgetItem(text)
                item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                self.ts_stats.setItem(r, c, item)

    def _draw_marker(self, ax):
        """Vertical line at the frame shown in the viewport."""
        if self.frame is None or self._time_series is None:
            return
        frames, _attrs = self._time_series
        idx = getattr(self.frame, "index", None)
        if idx is None:
            return
        k = int(np.argmin(np.abs(np.asarray(frames) - idx)))
        x, _ = self._ts_x()
        if len(x):
            self._ts_marker.append(ax.axvline(x[k], color=theme.current().accent, lw=1.0, alpha=0.8))

    def _update_marker(self):
        if not self._ts_marker or self._time_series is None or self.frame is None:
            return
        frames, _attrs = self._time_series
        idx = getattr(self.frame, "index", None)
        if idx is None:
            return
        k = int(np.argmin(np.abs(np.asarray(frames) - idx)))
        x, _ = self._ts_x()
        for line in self._ts_marker:
            line.set_xdata([x[k], x[k]])
        self.ts_plot.canvas.draw_idle()

    def _ts_clicked(self, event):
        if self._time_series is None or event.inaxes is None or event.xdata is None:
            return
        if self.ts_mode.currentText() not in ("vs x", "cumulative average"):
            return
        if self.ts_plot.toolbar.mode:          # zoom / pan active
            return
        frames, _attrs = self._time_series
        x, _ = self._ts_x()
        k = int(np.nanargmin(np.abs(x - event.xdata)))
        self.frameRequested.emit(int(frames[k]))

    # --- export --------------------------------------------------------------------------------

    def _save_path(self, title, default, filt="CSV (*.csv)"):
        path, _ = QFileDialog.getSaveFileName(self, title, default, filt)
        return path

    def _export_particles(self):
        if self.frame is None:
            return
        path = self._save_path("Export particles", "particles.csv")
        if not path:
            return
        m = self.particle_model
        with open(path, "w") as f:
            f.write(",".join(name for name, _ in m.columns) + "\n")
            for r in range(m.rowCount()):
                f.write(",".join(m.data(m.index(r, c)) for c in range(m.columnCount())) + "\n")

    def _export_table(self):
        item = self.table_list.currentItem()
        if self.frame is None or item is None:
            return
        path = self._save_path("Export data table", item.text().replace(" ", "_").replace(":", "") + ".csv")
        if path:
            self.frame.tables[item.text()].to_csv(path)

    def _export_sites(self):
        name = self.site_combo.currentText()
        if self.frame is None or name not in self.frame.sites:
            return
        path = self._save_path("Export sites", name.replace(" ", "_") + ".xyz", "XYZ (*.xyz)")
        if path:
            from snow.gui.core.io import write_sites_xyz
            write_sites_xyz(path, self.frame, name)

    def _export_time_series(self):
        if self._time_series is None:
            QMessageBox.information(self, "Time series", "Compute the time series first.")
            return
        path = self._save_path("Export time series", "time_series.csv")
        if not path:
            return
        frames, attrs = self._time_series
        names = [self.ts_list.item(r).text() for r in range(self.ts_list.count())]
        data = np.column_stack([frames] + [np.real(np.asarray(attrs[n], dtype=complex)) for n in names])
        np.savetxt(path, data, delimiter=",", header=",".join(["Frame"] + names), comments="")
