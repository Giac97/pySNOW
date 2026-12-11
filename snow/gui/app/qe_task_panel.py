"""Results of the Quantum ESPRESSO tasks (snow.electronic.qe_tasks) that have no panel of their own: volumes
(densities, potential with planar average and work function, ELF) with DOS/bands, dielectric function, Hubbard U,
Wannier functions and magnetic orderings. Γ phonons, phonon bands and TDDFPT spectra use the vibrations, phonons and
UV/Vis panels."""

import os

import numpy as np
from PySide6.QtWidgets import (QApplication, QComboBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
                               QTabWidget, QVBoxLayout, QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table

TITLES = {"post": "QE densities & potential", "optics": "Dielectric function", "hubbard": "Hubbard U",
          "wannier": "Wannier functions", "orderings": "Magnetic orderings"}


def muted(text, selectable=False):
    """A wrapped, muted note."""
    from PySide6.QtCore import Qt
    label = QLabel(text)
    label.setWordWrap(True)
    label.setProperty("muted", True)
    if selectable:
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return label


def run_header(layout, title, results, path):
    """Heading and the steps of the run (✓/✗, seconds) at the top of a QE task results panel."""
    heading = QLabel(title)
    heading.setProperty("heading", True)
    layout.addWidget(heading)
    steps = results.get("steps", [])
    text = " → ".join(f"{s['name']} {'✓' if s['ok'] else '✗'} ({s['seconds']:.0f} s)" for s in steps)
    layout.addWidget(muted(f"{text}. {os.path.dirname(os.path.abspath(path))}", True))


def results_frame(results, cell=None, positions=None, title=None):
    """Frame of the structure of a run (or with another cell / positions)."""
    from snow.gui.core.frame import Frame
    r = results
    box = cell if cell is not None else r.get("cell")
    pbc = tuple(bool(p) for p in (r.get("periodic") or (False, False, False)))
    return Frame(np.array(r["elements"]), np.asarray(positions if positions is not None else r["positions"], float),
                 box=np.asarray(box, float) if box is not None and np.any(box) else None, pbc=pbc)


def show_frame(window, frame, path, title, panel=None):
    """Show a structure as a new source (the results panel stays in front)."""
    from snow.gui.core.io import MemorySource
    window._set_source(MemorySource([frame], path, title))
    if panel is not None:
        window.inspector.setCurrentWidget(panel)


def open_isosurface(window, cube, sign="both (±)", level=None, mode=None):
    """Open a cube file with an isosurface modifier (both signs for density differences)."""
    if not window.open_file(cube):
        return None
    try:
        window.add_modifier_by_name("VolumeIsosurface")
    except Exception:
        return None
    mod = window.pipeline.modifiers[-1]
    mod.values["sign"] = sign
    if mode is not None:
        mod.values["mode"] = mode
    if level is not None:
        mod.values["level"] = level
    window.panel.statuses = []
    window.panel.refresh(select=len(window.pipeline.modifiers) - 1)
    window._schedule_evaluation()
    return mod


def vacuum_plateau(x, v, tolerance=0.1, min_width=2.0):
    """(vacuum level, width) of the flat region at the maximum of a planar average, or None (no vacuum)."""
    x, v = np.asarray(x, float), np.asarray(v, float)
    if len(x) < 4:
        return None
    flat = v >= v.max() - tolerance
    step = x[1] - x[0]
    # longest run of flat points, periodic (the vacuum may wrap around the cell)
    doubled = np.concatenate([flat, flat])
    best = run = 0
    for f in doubled:
        run = run + 1 if f else 0
        best = max(best, min(run, len(flat)))
    width = best * step
    return (float(v[flat].mean()), float(width)) if width >= min_width else None


class QETaskPanel(QWidget):
    @staticmethod
    def title(results):
        return TITLES.get(results.get("task"), "Quantum ESPRESSO")

    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(path)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        heading = QLabel(f"Quantum ESPRESSO — {self.title(results)}")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        steps = results.get("steps", [])
        info = QLabel(" → ".join(f"{s['name']} {'✓' if s['ok'] else '✗'} ({s['seconds']:.0f} s)" for s in steps)
                      + f". {self.directory}")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)
        builder = {"post": self._post, "optics": self._dielectric, "hubbard": self._hubbard,
                   "wannier": self._wannier, "orderings": self._orderings}.get(results.get("task"))
        if builder is not None:
            builder()
        if not self.tabs.count():
            self.tabs.addTab(QLabel("No results were read (see the step outputs in the run folder)."), "Results")

    # --- densities and potential --------------------------------------------------------------

    def _post(self):
        r = self.results
        volumes = r.get("volumes", [])
        if volumes:
            page = QWidget()
            pl = QVBoxLayout(page)
            rows = [[v["label"], v["units"], os.path.basename(v["path"])] for v in volumes]
            table = _table(["Quantity", "Units", "File"], rows, [None, None, None])
            pl.addWidget(table, 1)
            row = QHBoxLayout()
            for k, v in enumerate(volumes):
                b = QPushButton(icons.icon("open"), f"Show {v['name']}")
                b.setToolTip("Open the cube file with an isosurface")
                b.clicked.connect(lambda _=False, v=v: self._open_volume(v))
                row.addWidget(b)
            row.addStretch(1)
            pl.addLayout(row)
            self.tabs.addTab(page, "Volumes")
        average = r.get("planar_average")
        if average:
            page = QWidget()
            pl = QVBoxLayout(page)
            fig, canvas = _figure_widget(5, 3)
            ax = fig.add_subplot(111)
            x, v = np.asarray(average["x"]), np.asarray(average["v_eV"])
            ax.plot(x, v, color=theme.current().accent)
            fermi = r.get("fermi_scf") if r.get("fermi_scf") is not None else r.get("fermi")
            text = f"Planar average of the electrostatic potential along {average['axis']}"
            plateau = vacuum_plateau(x, v)
            if fermi is not None:
                ax.axhline(fermi, color="#e0a030", ls="--", lw=1, label=f"E_F = {fermi:.3f} eV")
            if fermi is not None and plateau is not None:
                vac, width = plateau
                ax.axhline(vac, color=theme.current().muted, ls=":", lw=1, label=f"vacuum level {vac:.3f} eV")
                text += (f". Vacuum plateau {width:.1f} Å wide: work function Φ = vacuum level − E_F = "
                         f"{vac - fermi:.3f} eV.")
            elif plateau is None:
                text += (". No flat vacuum region (≥ 2 Å): no work function (a slab with enough vacuum along this "
                         "direction is needed).")
            if fermi is not None:
                ax.legend(fontsize=7)
            ax.set_xlabel(f"along the {average['axis']} cell vector (Å)")
            ax.set_ylabel("V (eV)")
            _style_axes(ax)
            note = QLabel(text)
            note.setWordWrap(True)
            note.setProperty("muted", True)
            pl.addWidget(canvas, 1)
            pl.addWidget(note)
            self.tabs.addTab(page, "Planar average")
        if r.get("pdos") or r.get("bands"):
            from snow.gui.app.results_panel import ElectronicResultsPanel
            self.tabs.addTab(ElectronicResultsPanel(self.window, r, self.path), "DOS / bands")

    def _open_volume(self, v):
        w = self.window
        if not w.open_file(v["path"]):
            return
        try:
            w.add_modifier_by_name("VolumeIsosurface")
        except Exception:
            pass

    # --- dielectric function ---------------------------------------------------------------------

    def _dielectric(self):
        d = self.results.get("dielectric")
        if not d:
            return
        page = QWidget()
        pl = QVBoxLayout(page)
        self.fig, canvas = _figure_widget(5, 3)
        pl.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.quantity = QComboBox()
        self.quantity.addItems(["ε₁ and ε₂", "Absorption coefficient α (1/cm)", "Reflectivity",
                                "Energy loss Im(−1/ε)", "Refractive index n, κ"])
        self.component = QComboBox()
        self.component.addItems(["average", "x", "y", "z"])
        for w in (QLabel("Show"), self.quantity, QLabel("Component"), self.component):
            row.addWidget(w)
        row.addStretch(1)
        export = QPushButton(icons.icon("save"), "Export CSV…")
        export.clicked.connect(self._export_eps)
        row.addWidget(export)
        pl.addLayout(row)
        text = ("Independent-particle dielectric function (epsilon.x, no local fields or excitonic effects); "
                "the band gap of semilocal functionals is underestimated.")
        if d.get("metal"):
            text += (f" Metal (smearing occupations): interband term plus the intraband Drude term of epsilon.x "
                     f"(broadening {d.get('intrasmear') or 0.1:g} eV), so ε₁ → −∞ and ε₂ → +∞ as ω → 0 (the "
                     "lowest energies, where epsilon.x overflows, are left out). The Drude plasma frequency comes "
                     "from the Fermi surface: converge the nscf k-grid; for an insulator use fixed occupations.")
        note = QLabel(text)
        note.setWordWrap(True)
        note.setProperty("muted", True)
        pl.addWidget(note)
        self.quantity.currentTextChanged.connect(self._plot_eps)
        self.component.currentTextChanged.connect(self._plot_eps)
        self.tabs.addTab(page, "Dielectric function")
        self._plot_eps()

    def _eps(self):
        d = self.results["dielectric"]
        e = np.asarray(d["energy_eV"])
        e1, e2 = np.asarray(d["eps1"]), np.asarray(d["eps2"])
        c = self.component.currentText()
        k = None if c == "average" else "xyz".index(c)
        e1 = e1.mean(axis=1) if k is None else e1[:, k]
        e2 = e2.mean(axis=1) if k is None else e2[:, k]
        return e, e1, e2

    def _optical(self):
        e, e1, e2 = self._eps()
        eps = e1 + 1j * e2
        nk = np.sqrt(eps)
        n, kappa = nk.real, np.abs(nk.imag)
        alpha = 2 * e * kappa / 1.97327e-5            # 2 ω κ / c, ħc = 1.97327e-5 eV·cm
        refl = np.abs((nk - 1) / (nk + 1)) ** 2
        loss = (-1 / np.where(np.abs(eps) > 1e-12, eps, 1e-12)).imag
        return e, e1, e2, n, kappa, alpha, refl, loss

    def _plot_eps(self, *args):
        e, e1, e2, n, kappa, alpha, refl, loss = self._optical()
        fig = self.fig
        fig.clear()
        ax = fig.add_subplot(111)
        t = theme.current()
        q = self.quantity.currentText()
        if q.startswith("ε"):
            ax.plot(e, e1, color=t.accent, label="ε₁")
            ax.plot(e, e2, color="#e0a030", label="ε₂")
            ax.axhline(0, color=t.muted, lw=0.6)
            ax.legend(fontsize=7)
        elif q.startswith("Absorption"):
            ax.plot(e, alpha, color=t.accent)
            ax.set_yscale("log")
            ax.set_ylim(max(1.0, alpha[alpha > 0].min() if np.any(alpha > 0) else 1.0), None)
        elif q == "Reflectivity":
            ax.plot(e, refl, color=t.accent)
        elif q.startswith("Energy loss"):
            ax.plot(e, loss, color=t.accent)
        else:
            ax.plot(e, n, color=t.accent, label="n")
            ax.plot(e, kappa, color="#e0a030", label="κ")
            ax.legend(fontsize=7)
        ax.set_xlabel("Energy (eV)")
        ax.set_ylabel(q)
        _style_axes(ax)
        fig.canvas.draw_idle()

    def _export_eps(self):
        from PySide6.QtWidgets import QFileDialog
        out, _ = QFileDialog.getSaveFileName(self, "Export", os.path.join(self.directory, "dielectric.csv"),
                                             "CSV (*.csv)")
        if out:
            e, e1, e2, n, kappa, alpha, refl, loss = self._optical()
            np.savetxt(out, np.column_stack([e, e1, e2, n, kappa, alpha, refl, loss]), delimiter=",",
                       header="E_eV,eps1,eps2,n,kappa,alpha_per_cm,reflectivity,loss", comments="")

    # --- Hubbard U -------------------------------------------------------------------------------

    def _hubbard(self):
        rows_data = self.results.get("hubbard") or []
        if not rows_data:
            return
        page = QWidget()
        pl = QVBoxLayout(page)
        rows = [[r["site"], r["label"], r["manifold"], r["U_eV"]] for r in rows_data]
        pl.addWidget(_table(["Site", "Label", "Manifold", "U (eV)"], rows, ["{:.0f}", None, None, "{:.4f}"]), 1)
        card = QPlainTextEdit(self.results.get("hubbard_card", ""))
        card.setReadOnly(True)
        card.setMaximumHeight(110)
        pl.addWidget(QLabel("HUBBARD card for the next calculations (QE ≥ 7.1):"))
        pl.addWidget(card)
        row = QHBoxLayout()
        copy = QPushButton(icons.icon("copy"), "Copy")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(card.toPlainText()))
        use = QPushButton(icons.icon("check"), "Use in the QE dialogs")
        use.setToolTip("Put the card in the 'Extra cards' page of the pw.x and QE task dialogs")
        use.clicked.connect(lambda: self._use_card(card.toPlainText()))
        row.addWidget(copy)
        row.addWidget(use)
        row.addStretch(1)
        pl.addLayout(row)
        note = QLabel("Linear-response U (DFPT, hp.x). Converge it with the q-grid of hp.x and, ideally, "
                      "self-consistently (recompute U with the new card until it stops changing).")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        pl.addWidget(note)
        self.tabs.addTab(page, "Hubbard U")

    def _use_card(self, text):
        import json
        from PySide6.QtCore import QSettings
        store = QSettings("pySNOW", "snow-gui")
        try:
            state = json.loads(store.value("qe/state", "{}") or "{}")
        except (TypeError, ValueError):
            state = {}
        state["cards"] = text
        store.setValue("qe/state", json.dumps(state))
        self.window.statusBar().showMessage("HUBBARD card set in the QE dialogs (Extra cards)", 8000)

    # --- Wannier functions -----------------------------------------------------------------------

    def _wannier(self):
        w = self.results.get("wannier")
        if not w:
            return
        page = QWidget()
        pl = QVBoxLayout(page)
        rows = [[k + 1, *c, s] for k, (c, s) in enumerate(zip(w["centres"], w["spreads"]))]
        pl.addWidget(_table(["WF", "x (Å)", "y (Å)", "z (Å)", "Spread (Å²)"], rows,
                            ["{:.0f}", "{:.4f}", "{:.4f}", "{:.4f}", "{:.4f}"]), 1)
        summary = QLabel(f"{len(rows)} Wannier functions; total spread Ω = "
                         f"{w.get('omega_total', sum(w['spreads'])):.4f} Å².")
        summary.setProperty("muted", True)
        pl.addWidget(summary)
        show = QPushButton(icons.icon("atom"), "Show the centres in the structure")
        show.clicked.connect(self._show_centres)
        pl.addWidget(show)
        self.tabs.addTab(page, "Centres")
        bands = w.get("bands")
        if bands:
            page = QWidget()
            bl = QVBoxLayout(page)
            fig, canvas = _figure_widget(5, 3.2)
            ax = fig.add_subplot(111)
            x = np.asarray(bands["x"])
            for e in bands["energies"]:
                ax.plot(x, e, color=theme.current().accent, lw=1.1)
            ticks = bands.get("ticks", [])
            for _, xt in ticks:
                ax.axvline(xt, color="0.5", lw=0.5)
            if ticks:
                ax.set_xticks([xt for _, xt in ticks])
                ax.set_xticklabels(["Γ" if lab in ("G", "Γ") else lab for lab, _ in ticks])
            ax.set_xlim(x.min(), x.max())
            ax.set_ylabel("Energy (eV)")
            ax.set_title("Wannier-interpolated bands", fontsize=9)
            _style_axes(ax)
            bl.addWidget(canvas, 1)
            self.tabs.addTab(page, "Bands")

    def _show_centres(self):
        from snow.gui.core.frame import Frame, SiteSet
        from snow.gui.core.io import MemorySource
        r, w = self.results, self.results["wannier"]
        frame = Frame(np.array(r["elements"]), np.asarray(r["positions"], float),
                      box=np.asarray(r["cell"], float) if r.get("cell") else None,
                      pbc=tuple(r.get("periodic") or (False, False, False)))
        frame.sites["Wannier centres"] = SiteSet(np.asarray(w["centres"], float), np.asarray(w["spreads"], float),
                                                 "spread (Å²)")
        self.window._set_source(MemorySource([frame], self.path, "Wannier centres"))
        self.window.inspector.setCurrentWidget(self)

    # --- magnetic orderings ----------------------------------------------------------------------

    def _orderings(self):
        configs = [c for c in self.results.get("orderings", []) if c.get("energy_eV") is not None]
        if not configs:
            return
        self.configs = configs
        e0 = min(c["energy_eV"] for c in configs)
        n_mag = len(configs[0]["sites"])
        rows = [[k, c["label"], " ".join("↑" if s > 0 else "↓" for s in c["signs"]),
                 1000 * (c["energy_eV"] - e0), 1000 * (c["energy_eV"] - e0) / n_mag, c.get("magnetization"),
                 c.get("abs_magnetization")] for k, c in enumerate(configs)]
        page = QWidget()
        pl = QVBoxLayout(page)
        table = _table(["#", "Ordering", "Moments", "ΔE (meV)", "ΔE (meV/magnetic atom)", "M (μB)", "|M| (μB)"],
                       rows, ["{:.0f}", None, None, "{:.1f}", "{:.1f}", "{:.2f}", "{:.2f}"])
        table.cellDoubleClicked.connect(lambda row, col: self._show_config(int(table.item(row, 0).text())))
        pl.addWidget(table, 1)
        best = min(configs, key=lambda c: c["energy_eV"])
        note = QLabel(f"Lowest: {best['label']} ({' '.join('↑' if s > 0 else '↓' for s in best['signs'])}). "
                      "Double-click a configuration to show its moments. Configurations related by symmetry give "
                      "the same energy; larger cells allow more orderings.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        pl.addWidget(note)
        self.tabs.addTab(page, "Orderings")

    def _show_config(self, k):
        from snow.gui.core.frame import Frame
        from snow.gui.core.io import MemorySource
        r, c = self.results, self.configs[k]
        frame = Frame(np.array(r["elements"]), np.asarray(r["positions"], float),
                      box=np.asarray(r["cell"], float) if r.get("cell") else None,
                      pbc=tuple(r.get("periodic") or (False, False, False)))
        moments = np.zeros(frame.n_atoms)
        moments[c["sites"]] = c["signs"]
        frame.properties["Magnetic moment"] = moments
        frame.attributes["Energy (eV)"] = c["energy_eV"]
        self.window._set_source(MemorySource([frame], self.path, c["label"]))
        try:
            self.window.color_atoms_by("Magnetic moment", "coolwarm")
        except Exception:
            pass
        self.window.inspector.setCurrentWidget(self)
