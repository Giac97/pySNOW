"""Results panel of the adsorption energy of the QE task 'adsorption' (snow.electronic.qe_analysis_tasks,
snow.electronic.surfaces): the energies of slab + adsorbate, clean slab and reference molecules, the chemical
potentials of the adsorbate elements and E_ads."""

import os

from PySide6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from snow.gui.app import icons
from snow.gui.app.qe_task_panel import muted, run_header
from snow.gui.app.results_panel import _table

NAMES = {"total": "slab + adsorbate", "substrate": "clean slab"}


def _terms(terms):
    out = ""
    for m, c in terms:
        sign = "−" if c < 0 else ("+" if out else "")
        mag = abs(c)
        out += f" {sign} " if out or c < 0 else ""
        out += ("" if mag == 1 else ("½" if mag == 0.5 else f"{mag:g}")) + f"E({m})"
    return out.strip()


class QEAdsorptionPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Adsorption energy (Quantum ESPRESSO)", r, path)
        a = r.get("adsorption") or {}
        comp = a.get("composition") or {}
        formula = "".join(f"{el}{n if n > 1 else ''}" for el, n in comp.items())
        rows = [[NAMES.get(p.get("kind"), p.get("molecule") or p["name"]), p.get("energy"),
                 os.path.basename(p.get("output", ""))] for p in r.get("points", [])]
        table = _table(["Structure", "E (eV)", "Output"], rows, [None, "{:.5f}", None])
        table.setSortingEnabled(False)
        table.cellDoubleClicked.connect(lambda row, _c: self.open_output(row))
        layout.addWidget(table, 1)
        mu = a.get("mu") or {}
        scheme = a.get("scheme") or {}
        text = ""
        if a.get("e_ads") is not None:
            text += (f"E_ads = E(slab + {formula}) − E(slab) − Σ n_X μ_X = {a['e_ads']:.3f} eV"
                     f" ({a['e_ads_per_atom']:.3f} eV per adsorbate atom); negative: bound with respect to the "
                     "reference molecules. ")
        else:
            text += "E_ads is not available yet (some energies are missing). "
        if scheme:
            text += "Chemical potentials: " + "; ".join(
                f"μ_{el} = {_terms(terms)}" + (f" = {mu[el]:.4f} eV" if el in mu else "") for el, terms in
                scheme.items()) + ". "
        st = r.get("settings", {})
        text += (f"Slabs {'relaxed' if st.get('relax') else 'not relaxed'}"
                 + (", dipole correction" if st.get("dipole") else "") + "; molecules "
                 f"{'relaxed' if st.get('relax_refs') else 'not relaxed'} in a {st.get('box', 12):g} Å box (Γ, "
                 "Martyna-Tuckerman). No zero-point or thermal corrections. Double-click a row to open its output.")
        layout.addWidget(muted(text))
        row = QHBoxLayout()
        b = QPushButton(icons.icon("open"), "Open slab + adsorbate")
        b.clicked.connect(lambda: self.open_output(0))
        row.addWidget(b)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row

    def open_output(self, row):
        pts = self.results.get("points", [])
        if 0 <= row < len(pts) and pts[row].get("output"):
            self.window.open_file(os.path.join(self.directory, pts[row]["output"]))


def make_panel(window, data, path):
    return "Adsorption energy", QEAdsorptionPanel(window, data, path)
