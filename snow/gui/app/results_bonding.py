"""Results panel of the bonding analysis of the QE task 'bonding' (snow.electronic.qe_analysis_tasks,
snow.electronic.bonding): Löwdin charges per atom and shell, Wiberg-Mayer bond indices of the neighbour pairs from
the projections of projwfc.x, and the ICOHP of LOBSTER when it was run."""

import os

import numpy as np
from PySide6.QtWidgets import QHBoxLayout, QPushButton, QTabWidget, QVBoxLayout, QWidget

from snow.gui.app import icons
from snow.gui.app.qe_task_panel import muted, results_frame, run_header, show_frame
from snow.gui.app.results_panel import _table


class BondingPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        run_header(layout, "Bonding analysis (Quantum ESPRESSO projwfc.x)", r, path)
        low = r.get("lowdin") or {}
        spill = low.get("spilling")
        text = ("Löwdin populations on the orthogonalized atomic orbitals of the pseudopotentials; charge = valence − "
                "population" + (f"; spilling parameter {spill:.4f} (fraction of the occupied states outside the "
                                "atomic basis: the smaller, the more meaningful the analysis)" if spill is not None
                                else "") + ". ")
        if r.get("bonds"):
            text += ("Bond index: Wiberg-Mayer W_AB = Σ_μ∈A,ν∈B P_μν² of the density matrix in the same basis "
                     "(≈ 1 for a single covalent bond, ~0.1-0.5 for metallic or ionic contacts). ")
        elif r.get("bonds_error"):
            text += f"No bond indices: {r['bonds_error']}. "
        if os.path.isfile(os.path.join(self.directory, "lobsterin")):
            text += ("lobsterin written in the run folder (scf without symmetry): run LOBSTER there for COHP/ICOHP"
                     + (", read below." if r.get("icohp") else ".") + " ")
        layout.addWidget(muted(text))
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        elements = r.get("elements", [])
        pops = low.get("populations") or []
        shells = low.get("shells") or [{}] * len(elements)
        names = sorted({k for sh in shells for k in sh}, key=lambda k: "spdf".find(k[0]) if k[0] in "spdf" else 9)
        zval = r.get("valence") or {}
        rows = [[k, el, zval.get(el), pops[k] if k < len(pops) else None,
                 (r.get("charges") or [None] * len(elements))[k]] + [shells[k].get(n) for n in names]
                for k, el in enumerate(elements)]
        tabs.addTab(_table(["Atom", "Element", "Valence", "Population", "Löwdin charge (e)"] + names, rows,
                           ["{:.0f}", None, "{:.2f}", "{:.4f}", "{:+.4f}"] + ["{:.4f}"] * len(names)),
                    "Löwdin charges")
        bonds = r.get("bonds") or []
        if bonds:
            brows = [[b["i"], b["j"], b["elements"], b["distance"], b["wiberg"], " ".join(map(str, b["shift"]))]
                     for b in bonds]
            tabs.addTab(_table(["Atom A", "Atom B", "Pair", "Distance (Å)", "Wiberg-Mayer index", "Cell of B"],
                               brows, ["{:.0f}", "{:.0f}", None, "{:.4f}", "{:.4f}", None]), "Bond indices")
            per_pair = {}
            for b in bonds:
                per_pair.setdefault(b["elements"], []).append(b["wiberg"])
            srows = [[k, len(v), float(np.mean(v)), float(np.min(v)), float(np.max(v))] for k, v in per_pair.items()]
            tabs.addTab(_table(["Pair", "Bonds", "Mean index", "Min", "Max"], srows,
                               [None, "{:.0f}", "{:.4f}", "{:.4f}", "{:.4f}"]), "Per pair")
        if r.get("icohp"):
            irows = [[c["label"], c["atom1"], c["atom2"], c["distance"], c["icohp"]] for c in r["icohp"]]
            tabs.addTab(_table(["Bond", "Atom 1", "Atom 2", "Distance (Å)", "−ICOHP at E_F (eV)"],
                               [[*row[:4], -row[4]] for row in irows], [None, None, None, "{:.4f}", "{:.4f}"]),
                        "ICOHP (LOBSTER)")
        row = QHBoxLayout()
        color = QPushButton(icons.icon("atom"), "Color the atoms by Löwdin charge")
        color.clicked.connect(self.show_charges)
        color.setEnabled(any(c is not None for c in (r.get("charges") or [])))
        row.addWidget(color)
        row.addStretch(1)
        layout.addLayout(row)
        self.buttons = row

    def show_charges(self):
        r = self.results
        frame = results_frame(r)
        frame.properties["Lowdin charge"] = np.array([c if c is not None else np.nan for c in r["charges"]], float)
        show_frame(self.window, frame, self.path, "Löwdin charges", self)
        self.window.color_atoms_by("Lowdin charge", "coolwarm")


def make_panel(window, data, path):
    return "Bonding analysis", BondingPanel(window, data, path)
