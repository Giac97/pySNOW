"""Results panel of atomic charges (bader.json of the GPAW Bader run or of the QE 'bader' task,
snow.electronic.bader): per-atom charges, populations and basin volumes, charges summed per element, and the
structure with the charges as the per-atom property 'Bader charge' (colors the atoms)."""

import os

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog

from snow.gui.app.results_panel import ResultsTable


class BaderPanel(ResultsTable):
    def __init__(self, window, results, path):
        r = results
        charges = np.asarray(r["charges"], float)
        n = len(charges)
        vols = r.get("volumes") or [None] * n
        pops = r.get("populations") or [None] * n
        rows = [[k, r["elements"][k], charges[k], pops[k], vols[k]] for k in range(n)]
        per_element = {}
        for el, q in zip(r["elements"], charges):
            per_element.setdefault(el, []).append(q)
        summary = (f"{r.get('method', 'Bader')}" + (f", GPAW {r['xc']} ({r['mode']})" if r.get("xc") else "")
                   + f"; grid {' × '.join(map(str, r.get('grid', [])))}. "
                   + "Mean charge per element: " + ", ".join(f"{el} {np.mean(q):+.3f} e" for el, q in
                                                              per_element.items())
                   + f". Sum of the charges {charges.sum():+.3f} e"
                   + (f", {r['total_electrons']:.3f} electrons in the density" if r.get("total_electrons") else "")
                   + (f", {r['vacuum_charge']:.3f} e in the vacuum" if r.get("vacuum_charge") else "")
                   + (f"; {r['non_nuclear']} non-nuclear maxima" if r.get("non_nuclear") else "")
                   + (f". {r['note']}" if r.get("note") else "") + ".")
        super().__init__("Atomic charges", summary, ["Atom", "Element", "Charge (e)", "Population (e)",
                                                      "Volume (Å³)"], rows,
                         ["{:.0f}", None, "{:+.4f}", "{:.4f}", "{:.3f}"])
        self.window, self.results, self.path = window, results, path
        self.directory = os.path.dirname(os.path.abspath(path))
        self.add_button("Color the atoms by charge", self.show_charges, "atom",
                        "The structure of the run with the per-atom property 'Bader charge'")
        self.add_button("Export CSV…", self.export, "save")
        if r.get("density"):
            self.add_button("Open the density", self.open_density, "open")
        self.rowActivated.connect(self.select_atom)

    def frame(self):
        from snow.gui.core.frame import Frame
        r = self.results
        cell = r.get("cell")
        pbc = tuple(bool(p) for p in (r.get("pbc") or r.get("periodic") or (False, False, False)))
        box = None if cell is None or not np.any(cell) else np.asarray(cell, float)
        return Frame(np.array(r["elements"]), np.asarray(r["positions"], float), box=box, pbc=pbc,
                     properties={"Bader charge": np.asarray(r["charges"], float),
                                 "Bader volume": np.asarray(r.get("volumes") or np.zeros(len(r["charges"])),
                                                            float)})

    def show_charges(self):
        from snow.gui.core.io import MemorySource
        self.window._set_source(MemorySource([self.frame()], self.path, "Bader charges"))
        self.window.color_atoms_by("Bader charge", "coolwarm")
        self.window.inspector.setCurrentWidget(self)

    def select_atom(self, row):
        item = self.table.item(row, 0)
        atom = int(item.data(Qt.UserRole)) if item is not None else row
        self.window.statusBar().showMessage(
            f"Atom {atom} ({self.results['elements'][atom]}): charge {self.results['charges'][atom]:+.4f} e", 8000)

    def _path(self, name):
        return name if os.path.isabs(name) else os.path.join(self.directory, name)

    def open_density(self):
        self.window.open_file(self._path(self.results["density"]))

    def export(self, path=None):
        out = path or QFileDialog.getSaveFileName(self, "Export charges", os.path.join(self.directory,
                                                                                    "charges.csv"),
                                                  "CSV (*.csv)")[0]
        if not out:
            return
        r = self.results
        n = len(r["charges"])
        with open(out, "w") as f:
            f.write("atom,element,x,y,z,charge,population,volume\n")
            pops, vols = r.get("populations") or [np.nan] * n, r.get("volumes") or [np.nan] * n
            for k in range(n):
                p = r["positions"][k]
                f.write(f"{k},{r['elements'][k]},{p[0]:.6f},{p[1]:.6f},{p[2]:.6f},{r['charges'][k]:.6f},"
                        f"{pops[k]:.6f},{vols[k]:.6f}\n")


def make_panel(window, data, path):
    return "Bader charges", BaderPanel(window, data, path)
