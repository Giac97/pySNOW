"""Structure map panel: SOAP descriptors of the frames of the trajectory (plus extra files), or of the atoms of one
frame, in 2D (PCA, t-SNE, UMAP) with clusters and farthest-point sampling.

Click a point to go to its frame (or open its file), hover for its label; box or lasso selection, export of the
selected frames as extended XYZ; per-atom maps color the atoms by cluster through a `StructureMapLabels` modifier.

    panel = StructureMapPanel(window)              # empty, settings from the last use
    window._show_panel("Structure map", panel)
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget, QMessageBox, QProgressBar,
                               QPushButton, QSizePolicy, QSpinBox, QTabWidget, QToolButton, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _style_axes
from snow.gui.core import structure_map as core

SETTINGS_KEY = "structure_map/settings"


def _dspin(lo, hi, value, decimals=2, step=0.1, special=None, tip=""):
    w = QDoubleSpinBox()
    w.setRange(lo, hi)
    w.setDecimals(decimals)
    w.setSingleStep(step)
    if special:
        w.setSpecialValueText(special)
    w.setValue(value)
    w.setToolTip(tip)
    return w


def _ispin(lo, hi, value, special=None, tip=""):
    w = QSpinBox()
    w.setRange(lo, hi)
    if special:
        w.setSpecialValueText(special)
    w.setValue(value)
    w.setToolTip(tip)
    return w


def _energy_name(names):
    """The attribute most likely to be the energy of the frames, or None."""
    lowered = [(n, n.lower()) for n in names]
    for key in ("potential energy", "total energy", "energy"):
        for n, low in lowered:
            if low == key or low.startswith(key):
                return n
    for n, low in lowered:
        if "energy" in low and "kinetic" not in low:
            return n
    return None


class StructureMapPanel(QWidget):
    """Interactive structure map; `result` (from `core.from_json`) shows a saved map."""

    def __init__(self, window, result=None, path=None, parent=None):
        super().__init__(parent)
        from snow.descriptors import structure_map as sm
        self.window, self.path = window, path
        self.result = None
        self.selected = np.zeros(0, bool)
        self._descriptors = None
        self._pool = ThreadPoolExecutor(1)
        self._future = None
        self._cancel = None
        self._status = {}
        self._last_point = -1
        self._selector = None
        self._annotation = None
        self._display_xy = None
        packages = sm.available()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        head = QHBoxLayout()
        heading = QLabel("Structure map")
        heading.setProperty("heading", True)
        head.addWidget(heading)
        head.addStretch(1)
        self.toggle = QToolButton()
        self.toggle.setText("Settings")
        self.toggle.setCheckable(True)
        self.toggle.setChecked(result is None)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setArrowType(Qt.DownArrow)
        self.toggle.toggled.connect(self._toggle_settings)
        head.addWidget(self.toggle)
        layout.addLayout(head)

        # --- settings -------------------------------------------------------------------------------
        self.tabs = QTabWidget()
        self.tabs.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)
        layout.addWidget(self.tabs)

        data = QWidget()
        form = QFormLayout(data)
        self.mode = QComboBox()
        self.mode.addItem("Frames of the trajectory (one point per structure)", "frames")
        self.mode.addItem("Atoms of the current frame (local environments)", "atoms")
        self.mode.currentIndexChanged.connect(self._mode_changed)
        form.addRow("Points", self.mode)
        rng = QHBoxLayout()
        self.first = _ispin(0, 10 ** 8, 0, tip="First frame")
        self.last = _ispin(-1, 10 ** 8, -1, "last", "Last frame")
        self.stride = _ispin(1, 10 ** 6, 1, tip="Every n-th frame")
        for text, w in (("from", self.first), ("to", self.last), ("every", self.stride)):
            lab = QLabel(text)
            lab.setProperty("muted", True)
            rng.addWidget(lab)
            rng.addWidget(w)
        self.frames_row = QWidget()
        self.frames_row.setLayout(rng)
        rng.setContentsMargins(0, 0, 0, 0)
        form.addRow("Frames", self.frames_row)
        self.use_pipeline = QCheckBox("Frames after the pipeline modifiers")
        self.use_pipeline.setToolTip("Map the output of the pipeline (slower) instead of the frames of the file")
        form.addRow("", self.use_pipeline)
        self.extra = QListWidget()
        self.extra.setMaximumHeight(70)
        self.extra.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.extra.setToolTip("Other structure files (all their frames, with the same stride) or folders of them")
        extra_buttons = QHBoxLayout()
        for text, slot in (("Add files…", self._add_files), ("Add folder…", self._add_folder),
                           ("Remove", self._remove_extra)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            extra_buttons.addWidget(b)
        extra_buttons.addStretch(1)
        self.extra_box = QWidget()
        box = QVBoxLayout(self.extra_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.extra)
        box.addLayout(extra_buttons)
        form.addRow("Also", self.extra_box)
        self.tabs.addTab(data, "Data")

        soap = QWidget()
        form = QFormLayout(soap)
        self.backend = QComboBox()
        self.backend.addItem("dscribe" if packages["dscribe"] else "built-in (numpy)", "auto")
        self.backend.addItem("built-in (numpy)", "numpy")
        if packages["dscribe"]:
            self.backend.addItem("dscribe", "dscribe")
        self.backend.setToolTip("dscribe's SOAP if installed; otherwise a built-in power spectrum (Gaussian radial "
                                "basis × spherical harmonics) with the same invariances")
        form.addRow("SOAP", self.backend)
        self.r_cut = _dspin(1.0, 20.0, 5.0, 2, 0.5, tip="Cutoff radius (Å)")
        form.addRow("Cutoff (Å)", self.r_cut)
        nl = QHBoxLayout()
        self.n_max = _ispin(1, 16, 6, tip="Radial basis functions")
        self.l_max = _ispin(0, 12, 4, tip="Maximum angular momentum")
        self.sigma = _dspin(0.05, 3.0, 0.5, 2, 0.05, tip="Gaussian width of the atoms (Å)")
        for text, w in (("n max", self.n_max), ("l max", self.l_max), ("σ", self.sigma)):
            lab = QLabel(text)
            lab.setProperty("muted", True)
            nl.addWidget(lab)
            nl.addWidget(w)
        form.addRow("Basis", nl)
        self.species = QLineEdit()
        self.species.setPlaceholderText("all")
        self.species.setToolTip("Species of the neighbour densities, e.g. 'Pd H' (empty: all species found)")
        form.addRow("Species", self.species)
        self.center_species = QLineEdit()
        self.center_species.setPlaceholderText("all")
        self.center_species.setToolTip("Only atoms of these species are centres (averaged per structure)")
        form.addRow("Centres", self.center_species)
        self.periodic = QCheckBox("Periodic boundaries (when the frame has a cell)")
        self.periodic.setChecked(True)
        form.addRow("", self.periodic)
        self.tabs.addTab(soap, "SOAP")

        mapping = QWidget()
        form = QFormLayout(mapping)
        self.embedding = QComboBox()
        self.embedding.addItems(sm.embedding_methods())
        self.embedding.setToolTip("PCA: linear, fast. t-SNE (scikit-learn or built-in exact): local neighbourhoods. "
                                  "UMAP (umap-learn): local and global structure")
        self.embedding.currentTextChanged.connect(self._embedding_changed)
        form.addRow("Map", self.embedding)
        self.standardize = QCheckBox("Standardize the descriptor components")
        form.addRow("", self.standardize)
        self.perplexity = _dspin(2.0, 200.0, 30.0, 1, 5.0, tip="t-SNE perplexity (effective neighbours)")
        self.perplexity_label = QLabel("Perplexity")
        form.addRow(self.perplexity_label, self.perplexity)
        self.n_neighbors = _ispin(2, 500, 15, tip="UMAP neighbours")
        self.min_dist = _dspin(0.0, 1.0, 0.1, 2, 0.05, tip="UMAP minimum distance")
        self.umap_row = QWidget()
        umap_layout = QHBoxLayout(self.umap_row)
        umap_layout.setContentsMargins(0, 0, 0, 0)
        for text, w in (("neighbours", self.n_neighbors), ("min. distance", self.min_dist)):
            lab = QLabel(text)
            lab.setProperty("muted", True)
            umap_layout.addWidget(lab)
            umap_layout.addWidget(w)
        self.umap_label = QLabel("UMAP")
        form.addRow(self.umap_label, self.umap_row)
        self.clustering = QComboBox()
        self.clustering.addItems(sm.clustering_methods())
        self.clustering.setCurrentText("k-means")
        self.clustering.currentTextChanged.connect(self._clustering_changed)
        form.addRow("Clustering", self.clustering)
        self.cluster_space = QComboBox()
        self.cluster_space.addItem("descriptors (20 principal components)", "descriptors")
        self.cluster_space.addItem("2D map", "map")
        form.addRow("Cluster in", self.cluster_space)
        self.n_clusters = _ispin(0, 50, 0, "automatic", "Number of k-means clusters (automatic: best silhouette)")
        self.max_clusters = _ispin(2, 50, 8, tip="Largest number of clusters tried by the automatic choice")
        kk = QHBoxLayout()
        kk.addWidget(self.n_clusters)
        lab = QLabel("up to")
        lab.setProperty("muted", True)
        kk.addWidget(lab)
        kk.addWidget(self.max_clusters)
        self.k_row = QWidget()
        self.k_row.setLayout(kk)
        kk.setContentsMargins(0, 0, 0, 0)
        self.k_label = QLabel("Clusters")
        form.addRow(self.k_label, self.k_row)
        self.eps = _dspin(0.0, 1e4, 0.0, 4, 0.05, "automatic", "DBSCAN radius in the clustering space")
        self.min_samples = _ispin(2, 1000, 5, tip="DBSCAN core points / HDBSCAN minimum cluster size")
        ee = QHBoxLayout()
        ee.addWidget(self.eps)
        lab = QLabel("min. points")
        lab.setProperty("muted", True)
        ee.addWidget(lab)
        ee.addWidget(self.min_samples)
        self.eps_row = QWidget()
        self.eps_row.setLayout(ee)
        ee.setContentsMargins(0, 0, 0, 0)
        self.eps_label = QLabel("Radius")
        form.addRow(self.eps_label, self.eps_row)
        self.n_fps = _ispin(1, 100000, 20, tip="Number of diverse points chosen by farthest-point sampling")
        form.addRow("FPS points", self.n_fps)
        self.tabs.addTab(mapping, "Map")

        run_row = QHBoxLayout()
        self.compute_button = QPushButton("Compute map")
        self.compute_button.setIcon(icons.icon("play"))
        self.compute_button.clicked.connect(self.compute)
        run_row.addWidget(self.compute_button)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.clicked.connect(self.cancel)
        self.cancel_button.setEnabled(False)
        run_row.addWidget(self.cancel_button)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setMaximumHeight(8)
        self.progress.setVisible(False)
        run_row.addWidget(self.progress, 1)
        layout.addLayout(run_row)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        layout.addWidget(self.status)

        # --- plot ----------------------------------------------------------------------------------
        tools = QHBoxLayout()
        lab = QLabel("Color")
        lab.setProperty("muted", True)
        tools.addWidget(lab)
        self.color_by = QComboBox()
        self.color_by.setMinimumContentsLength(10)
        self.color_by.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.color_by.currentTextChanged.connect(lambda *_: self.redraw())
        tools.addWidget(self.color_by, 1)
        self.tool = QComboBox()
        self.tool.addItem("Click: go to", "pick")
        self.tool.addItem("Box select", "box")
        self.tool.addItem("Lasso select", "lasso")
        self.tool.setToolTip("Selection tool (hold Shift to add to the selection, Ctrl+click to toggle a point)")
        self.tool.currentIndexChanged.connect(self._set_tool)
        tools.addWidget(self.tool)
        layout.addLayout(tools)
        self.fig, self.canvas = _figure_widget(5, 4)
        self.canvas.setMinimumHeight(260)
        self.ax = self.fig.add_subplot(111)
        layout.addWidget(self.canvas, 1)
        self.canvas.mpl_connect("button_press_event", self._on_click)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("draw_event", lambda *_: self._update_display_xy())

        sel = QHBoxLayout()
        self.selection_label = QLabel("")
        self.selection_label.setProperty("muted", True)
        sel.addWidget(self.selection_label, 1)
        self.cluster_choice = QComboBox()
        self.cluster_choice.setToolTip("Select all the points of a cluster")
        self.cluster_choice.activated.connect(self._select_cluster)
        sel.addWidget(self.cluster_choice)
        layout.addLayout(sel)
        buttons = QHBoxLayout()
        self.fps_button = QPushButton("Select FPS")
        self.fps_button.setToolTip("Select the farthest-point sample: the most diverse structures")
        self.fps_button.clicked.connect(self.select_fps)
        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(lambda: self.set_selection(np.zeros(len(self.selected), bool)))
        self.export_button = QPushButton("Export selected…")
        self.export_button.setIcon(icons.icon("save"))
        self.export_button.setToolTip("Selected frames as a multi-frame extended XYZ file")
        self.export_button.clicked.connect(self.export_selected)
        self.atoms_button = QPushButton("Color atoms")
        self.atoms_button.setToolTip("Add a 'Structure map labels' modifier: 'Map cluster' per atom, colored")
        self.atoms_button.clicked.connect(self.color_atoms)
        self.pick_button = QPushButton("Pick selected")
        self.pick_button.setToolTip("Pick the selected atoms in the viewport")
        self.pick_button.clicked.connect(self.pick_selected_atoms)
        self.save_button = QPushButton("Save map…")
        self.save_button.clicked.connect(self.save_dialog)
        for b in (self.fps_button, self.clear_button, self.export_button, self.atoms_button, self.pick_button,
                  self.save_button):
            buttons.addWidget(b)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)
        self._restore_settings()
        self._mode_changed()
        self._embedding_changed()
        self._clustering_changed()
        self._toggle_settings(self.toggle.isChecked())
        if result is not None:
            self.apply_settings(result.get("settings", {}))
            self.set_result(result)
        else:
            self._update_buttons()
            self._draw_empty()

    # --- settings ------------------------------------------------------------------------------------

    def settings(self):
        return {
            "mode": self.mode.currentData(), "stride": self.stride.value(), "first": self.first.value(),
            "last": self.last.value(), "use_pipeline": self.use_pipeline.isChecked(),
            "extra_paths": [self.extra.item(i).text() for i in range(self.extra.count())],
            "frame": self._current_frame(), "backend": self.backend.currentData(), "r_cut": self.r_cut.value(),
            "n_max": self.n_max.value(), "l_max": self.l_max.value(), "sigma": self.sigma.value(),
            "species": self.species.text().strip(), "center_species": self.center_species.text().strip(),
            "periodic": self.periodic.isChecked(), "embedding": self.embedding.currentText(),
            "standardize": self.standardize.isChecked(), "perplexity": self.perplexity.value(),
            "n_neighbors": self.n_neighbors.value(), "min_dist": self.min_dist.value(),
            "clustering": self.clustering.currentText(), "cluster_space": self.cluster_space.currentData(),
            "n_clusters": self.n_clusters.value(), "max_clusters": self.max_clusters.value(),
            "eps": self.eps.value(), "min_samples": self.min_samples.value(), "n_fps": self.n_fps.value(),
        }

    def apply_settings(self, s):
        s = dict(core.DEFAULTS, **(s or {}))

        def combo_data(combo, value):
            i = combo.findData(value)
            if i >= 0:
                combo.setCurrentIndex(i)

        combo_data(self.mode, s["mode"])
        self.first.setValue(int(s["first"]))
        self.last.setValue(int(s["last"]))
        self.stride.setValue(int(s["stride"]))
        self.use_pipeline.setChecked(bool(s["use_pipeline"]))
        self.extra.clear()
        self.extra.addItems([str(p) for p in s["extra_paths"]])
        combo_data(self.backend, s["backend"])
        self.r_cut.setValue(float(s["r_cut"]))
        self.n_max.setValue(int(s["n_max"]))
        self.l_max.setValue(int(s["l_max"]))
        self.sigma.setValue(float(s["sigma"]))
        self.species.setText(str(s["species"]))
        self.center_species.setText(str(s["center_species"]))
        self.periodic.setChecked(bool(s["periodic"]))
        if self.embedding.findText(s["embedding"]) >= 0:
            self.embedding.setCurrentText(s["embedding"])
        self.standardize.setChecked(bool(s["standardize"]))
        self.perplexity.setValue(float(s["perplexity"]))
        self.n_neighbors.setValue(int(s["n_neighbors"]))
        self.min_dist.setValue(float(s["min_dist"]))
        if self.clustering.findText(s["clustering"]) >= 0:
            self.clustering.setCurrentText(s["clustering"])
        combo_data(self.cluster_space, s["cluster_space"])
        self.n_clusters.setValue(int(s["n_clusters"]))
        self.max_clusters.setValue(int(s["max_clusters"]))
        self.eps.setValue(float(s["eps"]))
        self.min_samples.setValue(int(s["min_samples"]))
        self.n_fps.setValue(int(s["n_fps"]))

    def _restore_settings(self):
        try:
            saved = json.loads(QSettings("pySNOW", "snow-gui").value(SETTINGS_KEY, "") or "{}")
        except (TypeError, ValueError):
            saved = {}
        saved.pop("extra_paths", None)
        saved.pop("frame", None)
        self.apply_settings(saved)

    def _save_settings(self, s):
        keep = {k: v for k, v in s.items() if k not in ("extra_paths", "frame")}
        QSettings("pySNOW", "snow-gui").setValue(SETTINGS_KEY, json.dumps(keep))

    def _toggle_settings(self, on):
        self.tabs.setVisible(on)
        self.toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)

    def _mode_changed(self, *args):
        frames = self.mode.currentData() == "frames"
        self.frames_row.setEnabled(frames)
        self.extra_box.setEnabled(frames)
        self.n_fps.setEnabled(True)

    def _embedding_changed(self, *args):
        method = self.embedding.currentText()
        for w in (self.perplexity, self.perplexity_label):
            w.setVisible(method == "t-SNE")
        for w in (self.umap_row, self.umap_label):
            w.setVisible(method == "UMAP")

    def _clustering_changed(self, *args):
        method = self.clustering.currentText()
        for w in (self.k_row, self.k_label):
            w.setVisible(method == "k-means")
        for w in (self.eps_row, self.eps_label):
            w.setVisible(method in ("DBSCAN", "HDBSCAN"))
        self.eps.setEnabled(method == "DBSCAN")
        self.cluster_space.setEnabled(method != "none")

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "Structures to add to the map", "",
                                                "Structures (*.xyz *.extxyz *.cif *.vasp *.traj *.pdb POSCAR*);;"
                                                "All files (*)")
        self.extra.addItems(paths)

    def _add_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Folder of structures")
        if path:
            self.extra.addItem(path)

    def _remove_extra(self):
        for item in self.extra.selectedItems():
            self.extra.takeItem(self.extra.row(item))

    def _current_frame(self):
        try:
            return int(self.window.anim.slider.value())
        except AttributeError:
            return 0

    # --- computation ---------------------------------------------------------------------------------

    def compute(self):
        if self._future is not None and not self._future.done():
            return
        s = self.settings()
        pipeline = getattr(self.window, "pipeline", None)
        if (pipeline is None or pipeline.source is None) and (s["mode"] == "atoms" or not s["extra_paths"]):
            self.status.setText("Open a trajectory (or add files) first")
            return
        self._save_settings(s)
        modifiers = pipeline.snapshot() if pipeline is not None and s["use_pipeline"] else None
        self._cancel = threading.Event()
        self._status = {"text": "Starting…", "fraction": 0.0}
        descriptors = self._descriptors
        self._future = self._pool.submit(core.run, s, pipeline, modifiers, descriptors, self._status, self._cancel)
        self._busy(True)
        self._timer.start()

    def cancel(self):
        if self._cancel is not None:
            self._cancel.set()
            self.status.setText("Cancelling…")

    def _busy(self, busy):
        self.compute_button.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.progress.setVisible(busy)
        if busy:
            self.progress.setValue(0)

    def _poll(self):
        self.progress.setValue(int(1000 * self._status.get("fraction", 0.0)))
        if self._status.get("text"):
            self.status.setText(self._status["text"])
        if self._future is None or not self._future.done():
            return
        self._timer.stop()
        future, self._future = self._future, None
        self._busy(False)
        try:
            result, self._descriptors = future.result()
        except InterruptedError:
            self.status.setText("Cancelled")
            return
        except Exception as err:
            self.status.setText(f"Failed: {type(err).__name__}: {err}")
            return
        self.path = None
        self.set_result(result)
        if self._status.get("errors"):
            self.status.setText(self.status.text() + "  Skipped: " + "; ".join(self._status["errors"]))

    def wait(self, timeout=None):
        """Block until the running computation ends (scripts and tests) and show its result."""
        if self._future is not None:
            try:
                self._future.result(timeout)
            except Exception:
                pass
            self._poll()

    # --- result and plot -------------------------------------------------------------------------------

    def set_result(self, result):
        self.result = result
        n = len(result["points"])
        self.selected = np.zeros(n, bool)
        atoms = result["settings"].get("mode") == "atoms"
        names = []
        for p in result["points"]:
            names += [k for k in p.get("attributes", {}) if k not in names]
        choices = ["Cluster", "Frame index" if not atoms else "Atom index", "FPS sample"]
        if atoms:
            choices.append("Element")
        energy = _energy_name(names)
        extra = [n for n in names if n not in ("Frame", "Atom index")]
        if energy:
            extra.remove(energy)
            extra.insert(0, energy)
        if not atoms and len({p["source"] for p in result["points"]}) > 1:
            choices.append("File")
        current = self.color_by.currentText()
        self.color_by.blockSignals(True)
        self.color_by.clear()
        self.color_by.addItems(choices + extra)
        if current and self.color_by.findText(current) >= 0:
            self.color_by.setCurrentText(current)
        elif energy:
            self.color_by.setCurrentText(energy)
        else:
            self.color_by.setCurrentText("Cluster" if result["settings"].get("clustering") != "none"
                                         else choices[1])
        self.color_by.blockSignals(False)
        k = int(np.max(result["clusters"]) + 1) if n else 0
        self.cluster_choice.clear()
        self.cluster_choice.addItem("Select cluster…")
        for c in range(k):
            self.cluster_choice.addItem(f"cluster {c} ({int(np.sum(result['clusters'] == c))})", c)
        if np.any(result["clusters"] < 0):
            self.cluster_choice.addItem(f"noise ({int(np.sum(result['clusters'] < 0))})", -1)
        info = result.get("embedding_info", {})
        cinfo = result.get("cluster_info", {})
        text = f"{n} {'atoms' if atoms else 'structures'}, {result.get('n_features', '?')} SOAP features; " \
               f"{info.get('method', '?')}"
        if info.get("explained"):
            text += " (" + ", ".join(f"{100 * v:.0f} %" for v in info["explained"]) + " of the variance)"
        elif info.get("backend"):
            text += f" ({info['backend']})"
        if result["settings"].get("clustering") != "none":
            text += f"; {cinfo.get('k', k)} cluster(s)"
            if "silhouette" in cinfo:
                text += f", silhouette {cinfo['silhouette']:.2f}"
            if cinfo.get("noise"):
                text += f", {cinfo['noise']} noise point(s)"
        if result.get("seconds"):
            text += f"; {result['seconds']:.1f} s"
        self.status.setText(text + ".")
        self.toggle.setChecked(False)
        self._update_buttons()
        self.redraw()

    def _update_buttons(self):
        has = self.result is not None and len(self.result["points"]) > 0
        atoms = has and self.result["settings"].get("mode") == "atoms"
        for b in (self.fps_button, self.clear_button, self.save_button, self.cluster_choice):
            b.setEnabled(has)
        self.export_button.setVisible(not atoms)
        self.export_button.setEnabled(has and bool(self.selected.any()))
        self.atoms_button.setVisible(atoms)
        self.pick_button.setVisible(atoms)
        self.pick_button.setEnabled(atoms and bool(self.selected.any()))
        n = int(self.selected.sum()) if has else 0
        self.selection_label.setText(f"{n} selected" if n else ("Click a point to show it" if has else ""))

    def _values(self, name):
        """(values, kind) for the color choice: kind 'categorical' or 'continuous'."""
        r = self.result
        pts = r["points"]
        if name == "Cluster":
            return np.asarray(r["clusters"], float), "categorical"
        if name in ("Frame index", "Atom index"):
            key = "frame" if name == "Frame index" else "atom"
            return np.array([p.get(key, k) for k, p in enumerate(pts)], float), "continuous"
        if name == "FPS sample":
            v = np.zeros(len(pts))
            v[np.asarray(r["fps"], int)] = 1
            return v, "fps"
        if name == "Element":
            names = sorted({p.get("element", "?") for p in pts})
            return np.array([names.index(p.get("element", "?")) for p in pts], float), ("categorical", names)
        if name == "File":
            names = list(dict.fromkeys(p["source"] for p in pts))
            labels = ["trajectory" if n == "trajectory" else os.path.basename(n) for n in names]
            return np.array([names.index(p["source"]) for p in pts], float), ("categorical", labels)
        return np.array([p.get("attributes", {}).get(name, np.nan) for p in pts], float), "continuous"

    def _draw_empty(self):
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        _style_axes(self.ax)
        self.ax.text(0.5, 0.5, "Compute the map of the open trajectory\n(SOAP descriptors → 2D)",
                     ha="center", va="center", transform=self.ax.transAxes, color=theme.current().muted)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.canvas.draw_idle()

    def redraw(self):
        if self.result is None:
            return
        from matplotlib import colormaps
        t = theme.current()
        xy = self.result["xy"]
        self.fig.clear()
        self.ax = ax = self.fig.add_subplot(111)
        _style_axes(ax)
        name = self.color_by.currentText() or "Cluster"
        values, kind = self._values(name)
        size = float(np.clip(3000.0 / max(len(xy), 1), 6, 40))
        labels = None
        if isinstance(kind, tuple):
            kind, labels = kind
        if kind == "categorical":
            vals = values.astype(int)
            k = max(int(vals.max()) + 1, 1) if len(vals) else 1
            cmap = colormaps["tab10" if k <= 10 else "tab20"]
            for c in sorted(set(vals.tolist())):
                m = vals == c
                text = (labels[c] if labels else (f"cluster {c}" if c >= 0 else "noise"))
                color = cmap(c % cmap.N) if c >= 0 else (0.6, 0.6, 0.6, 1.0)
                ax.scatter(xy[m, 0], xy[m, 1], s=size, color=color, label=f"{text} ({int(m.sum())})",
                           edgecolors="none", alpha=0.85)
            if len(set(vals.tolist())) <= 20:
                legend = ax.legend(fontsize=7, loc="best", frameon=False, markerscale=1.2)
                for txt in legend.get_texts():
                    txt.set_color(t.text)
        elif kind == "fps":
            m = values > 0
            ax.scatter(xy[~m, 0], xy[~m, 1], s=size, color=t.muted, edgecolors="none", alpha=0.5, label="other")
            ax.scatter(xy[m, 0], xy[m, 1], s=size * 2.5, color=t.accent, edgecolors="none", label=f"FPS ({m.sum()})")
            legend = ax.legend(fontsize=7, loc="best", frameon=False)
            for txt in legend.get_texts():
                txt.set_color(t.text)
        else:
            finite = np.isfinite(values)
            if (~finite).any():
                ax.scatter(xy[~finite, 0], xy[~finite, 1], s=size, color=t.muted, edgecolors="none", alpha=0.4)
            sc = ax.scatter(xy[finite, 0], xy[finite, 1], s=size, c=values[finite], cmap="viridis",
                            edgecolors="none", alpha=0.9)
            if finite.any():
                bar = self.fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02)
                bar.set_label(name, color=t.text, fontsize=8)
                bar.ax.tick_params(colors=t.text, labelsize=7)
                bar.outline.set_edgecolor(t.text)
        if self.selected.any():
            ax.scatter(xy[self.selected, 0], xy[self.selected, 1], s=size * 2.2, facecolors="none",
                       edgecolors=t.text, linewidths=1.0)
        self._current_marker = ax.scatter([], [], s=size * 4, facecolors="none", edgecolors="red", linewidths=1.5)
        method = self.result.get("embedding_info", {}).get("method", "")
        prefix = "PC" if method == "PCA" else f"{method} "
        ax.set_xlabel(f"{prefix}1", fontsize=8)
        ax.set_ylabel(f"{prefix}2", fontsize=8)
        ax.tick_params(labelsize=7)
        self._annotation = ax.annotate("", (0, 0), xytext=(8, 8), textcoords="offset points", fontsize=8,
                                       color=t.text, bbox=dict(boxstyle="round", fc=t.surface, ec=t.muted, alpha=0.9))
        self._annotation.set_visible(False)
        self._set_tool()
        self._mark_current(self._last_point)
        self.canvas.draw_idle()
        self._update_buttons()

    def _update_display_xy(self):
        if self.result is not None and len(self.result["xy"]):
            self._display_xy = self.ax.transData.transform(self.result["xy"])

    def _nearest(self, event, radius=8.0):
        if self.result is None or event.inaxes is not self.ax or event.x is None:
            return -1
        if self._display_xy is None or len(self._display_xy) != len(self.result["xy"]):
            self._update_display_xy()
        d = np.hypot(self._display_xy[:, 0] - event.x, self._display_xy[:, 1] - event.y)
        i = int(np.argmin(d))
        return i if d[i] <= radius * self.canvas.devicePixelRatioF() else -1

    def _describe(self, i):
        p = self.result["points"][i]
        lines = [p.get("label", str(i))]
        if p.get("formula"):
            lines[0] += f"  {p['formula']}"
        c = int(self.result["clusters"][i])
        lines.append("noise" if c < 0 else f"cluster {c}")
        name = self.color_by.currentText()
        if name not in ("Cluster", "Frame index", "Atom index", "FPS sample", "Element", "File"):
            v = p.get("attributes", {}).get(name)
            if v is not None:
                lines.append(f"{name}: {v:.6g}")
        return "\n".join(lines)

    def _on_motion(self, event):
        if self._annotation is None:
            return
        i = self._nearest(event)
        if i < 0:
            if self._annotation.get_visible():
                self._annotation.set_visible(False)
                self.canvas.draw_idle()
            return
        self._annotation.xy = tuple(self.result["xy"][i])
        self._annotation.set_text(self._describe(i))
        self._annotation.set_visible(True)
        self.canvas.draw_idle()

    def _on_click(self, event):
        if self.tool.currentData() != "pick" or event.button != 1:
            return
        i = self._nearest(event)
        if i < 0:
            return
        mods = QApplication.keyboardModifiers()
        if mods & (Qt.ControlModifier | Qt.ShiftModifier):
            sel = self.selected.copy()
            sel[i] = not sel[i] if mods & Qt.ControlModifier else True
            self.set_selection(sel)
            return
        self.go_to(i)

    def _mark_current(self, i):
        marker = getattr(self, "_current_marker", None)
        if marker is None:
            return
        marker.set_offsets(self.result["xy"][[i]] if 0 <= i < len(self.result["xy"]) else np.zeros((0, 2)))

    def go_to(self, i):
        """Show point i: its frame (atoms mode: its atom picked) in the viewport, opening its file if needed."""
        p = self.result["points"][i]
        self._last_point = i
        self._mark_current(i)
        self.canvas.draw_idle()
        w = self.window
        source = getattr(getattr(w, "pipeline", None), "source", None)
        current = source.path if source is not None else None
        if p["source"] == "trajectory":
            wanted = self.result.get("source")
            if wanted and current != wanted:
                if not os.path.isfile(wanted) or not w.open_file(wanted):
                    self.status.setText(f"The map was computed on {wanted}, not open")
                    return
        elif current != os.path.abspath(p["source"]):
            if not w.open_file(p["source"]):
                return
        w.anim.slider.setValue(int(p["frame"]))
        if "atom" in p and hasattr(w, "viewport"):
            QTimer.singleShot(300, lambda a=int(p["atom"]): self._pick_atoms([a]))
        self.selection_label.setText(self._describe(i).replace("\n", " · "))

    def _pick_atoms(self, atoms):
        try:
            self.window.viewport.set_picks(list(atoms))
        except Exception:  # no frame shown yet
            pass

    # --- selection ---------------------------------------------------------------------------------

    def _set_tool(self, *args):
        from matplotlib.widgets import LassoSelector, RectangleSelector
        if self._selector is not None:
            try:
                self._selector.set_active(False)
                self._selector.disconnect_events()
            except Exception:
                pass
            self._selector = None
        tool = self.tool.currentData()
        color = theme.current().accent
        if tool == "box":
            self._selector = RectangleSelector(self.ax, self._on_box, useblit=True, button=[1],
                                               props=dict(facecolor=color, edgecolor=color, alpha=0.2, fill=True))
        elif tool == "lasso":
            self._selector = LassoSelector(self.ax, self._on_lasso, useblit=True, button=[1],
                                           props=dict(color=color, linewidth=1.2))

    def _combine(self, mask):
        if QApplication.keyboardModifiers() & Qt.ShiftModifier:
            mask = mask | self.selected
        self.set_selection(mask)

    def _on_box(self, press, release):
        if self.result is None or press.xdata is None or release.xdata is None:
            return
        x0, x1 = sorted((press.xdata, release.xdata))
        y0, y1 = sorted((press.ydata, release.ydata))
        xy = self.result["xy"]
        self._combine((xy[:, 0] >= x0) & (xy[:, 0] <= x1) & (xy[:, 1] >= y0) & (xy[:, 1] <= y1))

    def _on_lasso(self, vertices):
        from matplotlib.path import Path
        if self.result is None or len(vertices) < 3:
            return
        self._combine(Path(vertices).contains_points(self.result["xy"]))

    def set_selection(self, mask):
        self.selected = np.asarray(mask, bool)
        self.redraw()

    def select_fps(self):
        if self.result is None:
            return
        mask = np.zeros(len(self.result["points"]), bool)
        mask[np.asarray(self.result["fps"], int)] = True
        self._combine(mask)

    def _select_cluster(self, index):
        c = self.cluster_choice.itemData(index)
        self.cluster_choice.setCurrentIndex(0)
        if c is None or self.result is None:
            return
        self._combine(np.asarray(self.result["clusters"]) == c)

    def selected_points(self):
        return [p for p, s in zip(self.result["points"], self.selected) if s] if self.result is not None else []

    # --- actions ------------------------------------------------------------------------------------

    def export_selected(self, path=None):
        points = self.selected_points()
        if not points:
            self.status.setText("Select some points first")
            return 0
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Export the selected structures", "selected.xyz",
                                                  "Extended XYZ (*.xyz *.extxyz)")
            if not path:
                return 0
        pipeline = getattr(self.window, "pipeline", None)
        source = getattr(pipeline, "source", None)
        if any(p["source"] == "trajectory" for p in points) and self.result.get("source") and \
                (source is None or source.path != self.result["source"]):
            pipeline = _FilePipeline(self.result["source"])
        use_pipeline = bool(self.result["settings"].get("use_pipeline")) and not isinstance(pipeline, _FilePipeline)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            n = core.export_frames(path, points, pipeline, pipeline.snapshot() if use_pipeline else None,
                                   use_pipeline)
        except Exception as err:
            QMessageBox.warning(self, "Export", f"{type(err).__name__}: {err}")
            return 0
        finally:
            QApplication.restoreOverrideCursor()
        self.status.setText(f"{n} structure(s) written to {path}")
        return n

    def labels_file(self):
        """JSON file with the per-atom clusters of an atoms map (for `StructureMapLabels`)."""
        return core.write_atom_labels(self.result)

    def color_atoms(self):
        """Per-atom map: add (or replace) a 'Structure map labels' modifier coloring the atoms by cluster."""
        if self.result is None or self.result["settings"].get("mode") != "atoms":
            return None
        path = self.labels_file()
        w = self.window
        pipeline = getattr(w, "pipeline", None)
        if pipeline is None:
            return path
        frame = int(self.result["points"][0]["frame"]) if self.result["points"] else 0
        pipeline.modifiers[:] = [m for m in pipeline.modifiers if not isinstance(m, core.StructureMapLabels)]
        mod = core.StructureMapLabels(file=path)
        if hasattr(w, "panel") and hasattr(w.panel, "add_modifier"):
            w.panel.add_modifier(mod)
        else:
            pipeline.modifiers.append(mod)
        if self._current_frame() != frame:
            w.anim.slider.setValue(frame)
        self.status.setText(f"Atoms colored by map cluster ('Map cluster' property); labels in {path}")
        return path

    def pick_selected_atoms(self):
        atoms = [p["atom"] for p in self.selected_points() if "atom" in p]
        if atoms:
            frame = int(self.result["points"][0]["frame"])
            if self._current_frame() != frame:
                self.window.anim.slider.setValue(frame)
                QTimer.singleShot(300, lambda: self._pick_atoms(atoms))
            else:
                self._pick_atoms(atoms)

    def save_dialog(self, path=None):
        if self.result is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(self, "Save the structure map", "structure_map.json",
                                                  "pySNOW results (*.json)")
            if not path:
                return None
        core.save(path, self.result)
        self.path = path
        self.status.setText(f"Map saved to {path} (reopen with File ▸ Open or Tools ▸ Open results)")
        return path

    def closeEvent(self, event):
        self.cancel()
        self._pool.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)


class _FilePipeline:
    """Minimal stand-in for the window pipeline: the frames of a file (used to export from a saved map)."""

    def __init__(self, path):
        from snow.gui.core.io import open_source
        self.source = open_source(path)

    def snapshot(self):
        return []

    def evaluate(self, i, modifiers=None, **kwargs):
        return self.source.get_frame(i), []


def show_structure_map(window, title="Structure map"):
    """Open (or raise) the structure map panel in the data inspector; returns the panel."""
    old = getattr(window, "_results_tabs", {}).get(title)
    if isinstance(old, StructureMapPanel) and window.inspector.indexOf(old) >= 0:
        window.inspector.setCurrentWidget(old)
        window.docks["Data inspector"].show()
        window.docks["Data inspector"].raise_()
        return old
    panel = StructureMapPanel(window)
    window._show_panel(title, panel)
    return panel


__all__ = ["StructureMapPanel", "show_structure_map"]
