"""Results of a REGC run (snow.regc.driver, regc.json): MBAR phase diagrams (coverage and most probable number of
adsorbed atoms vs T and p or μ), isotherms, the replicas (mean N, coverage, trajectories) and the sampling
history (⟨N⟩, ρ(u) convergence, replica-exchange acceptance)."""

import os

import numpy as np
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QSpinBox, QHBoxLayout, QLabel, QPushButton, QTabWidget, QVBoxLayout,
                               QWidget)

from snow.gui.app import icons, theme
from snow.gui.app.results_panel import _figure_widget, _style_axes, _table


ALL_ATOMS = "all in the box (sampled N)"
CLASS_LABELS = {"N_ads": "adsorbed", "N_sub": "subsurface", "N_gas": "gas phase", "top": "on-top sites",
                "bridge": "bridge sites", "fcc": "fcc hollows", "hcp": "hcp hollows", "hollow4": "four-fold hollows",
                # nanoparticles: regions of the cluster and three-fold hollows
                "vertex": "vertex sites", "edge": "edge sites", "facet111": "(111) facet sites",
                "facet100": "(100) facet sites", "hollow3": "three-fold hollows"}
MAPS = ["coverage and most stable N", "coverage", "most stable N", "coverage and its error (σ)",
        "effective samples"]
MIN_EFF = 50          # fewer effective MBAR samples: unreliable
CMAPS = ["viridis", "plasma", "inferno", "magma", "cividis", "turbo", "coolwarm", "RdYlBu", "Spectral", "Blues",
         "YlGnBu", "RdGy", "gnuplot", "tab10", "tab20", "Set2", "Paired"]
LOG_UNIT = "log10(p/bar)"
P_UNITS = {"bar": 1.0, "mbar": 1e3, "Pa": 1e5, "kPa": 1e2, "atm": 1 / 1.01325, "Torr": 750.061683, LOG_UNIT: 1.0}
SETTINGS_KEY = "results/regc_plot"


def _plot_settings():
    import json
    from PySide6.QtCore import QSettings
    try:
        return json.loads(QSettings("pySNOW", "snow-gui").value(SETTINGS_KEY, "{}") or "{}")
    except (TypeError, ValueError):
        return {}


def _save_plot_settings(options):
    import json
    from PySide6.QtCore import QSettings
    QSettings("pySNOW", "snow-gui").setValue(SETTINGS_KEY, json.dumps(options))


def _level_step(text, n_surf):
    """Coverage band width of the 'Coverage' choice (0: continuous)."""
    if text.startswith("steps of 1/"):
        return 1.0 / max(n_surf, 1)
    if text.startswith("steps of"):
        return float(text.split()[2])
    return 0.0


def _edges(v, log=False):
    """Cell edges of grid centres v (in log space for a log axis)."""
    v = np.asarray(v, float)
    w = np.log10(v) if log else v
    if len(w) == 1:
        e = np.array([w[0] - 0.5, w[0] + 0.5])
    else:
        mid = (w[1:] + w[:-1]) / 2
        e = np.concatenate([[w[0] - (mid[0] - w[0])], mid, [w[-1] + (w[-1] - mid[-1])]])
    return 10 ** e if log else e


class RegcPanel(QWidget):
    def __init__(self, window, results, path, parent=None):
        super().__init__(parent)
        self.window, self.r, self.path = window, results, path
        self.directory = os.path.dirname(path)
        r = results
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        geo = r.get("geometry") or {}
        cluster = geo.get("kind") == "cluster"
        heading = QLabel(f"{'Nanoparticle' if cluster else 'Surface'} phase diagram: {r['gas']} ({r['calculator']}, "
                         "replica-exchange GCMC)")
        heading.setProperty("heading", True)
        layout.addWidget(heading)
        res = r.get("reservoir", {})
        parts = [f"{len(r['temperatures_K'])} × {len(r['mu_grid'][0])} replicas",
                 f"{r['samples_per_state']} samples per state (first {r['discarded']} discarded)",
                 f"{r['n_surface']} surface atoms (coverage = N / {r['n_surface']})"]
        if cluster:
            rc = geo.get("region_counts") or {}
            parts.append(f"nanoparticle: radius {geo.get('r_cluster', 0):.1f} Å, gas sphere {geo.get('r_wall', 0):.1f} "
                         f"Å, surface {rc.get('vertex', 0)} vertex / {rc.get('edge', 0)} edge / "
                         f"{rc.get('facet111', 0)} (111) / {rc.get('facet100', 0)} (100) atoms; insertions in the "
                         f"{geo.get('insertion', 'sphere')} ({geo.get('volume', 0):.0f} Å³)")
        if r.get("converged") is not None:
            parts.append("ρ(u) converged" if r["converged"] else "ρ(u) not converged: run longer")
        if res.get("type") == "diatomic":
            parts.append(f"{r['gas']}₂ reservoir: D0 = {res['D0_used_eV']:.3f} eV ({res['d0_mode']}), "
                         f"isolated atom {res['e_atom_eV']:.3f} eV")
        for msg in r.get("extrapolated") or []:
            parts.append(f"⚠ extrapolated: {msg}")
        info = QLabel("; ".join(parts) + ".")
        info.setWordWrap(True)
        info.setProperty("muted", True)
        layout.addWidget(info)
        tabs = QTabWidget()
        layout.addWidget(tabs, 1)
        self.T = np.asarray(r["T_fine_K"])
        self.y = np.asarray(r["y"])
        self.theta_total = self.theta = np.asarray(r["coverage"])
        self.most_total = self.most = np.asarray(r["most_probable_N"])
        self.classes = np.asarray(r["coverage_classes"]) if r.get("coverage_classes") else None
        self.class_names = r.get("classes") or ["N_ads", "N_sub", "N_gas"]
        self.atoms = [ALL_ATOMS] + [CLASS_LABELS.get(c, c) for c in self.class_names] \
            if self.classes is not None else [ALL_ATOMS]
        self.n_eff = np.asarray(r["n_eff"]) if r.get("n_eff") else None
        self.picked = None
        tabs.addTab(self._diagram_page(), "Phase diagram")
        tabs.addTab(self._isotherm_page(), "Isotherms")
        tabs.addTab(self._replica_page(), "Replicas")
        if r.get("history"):
            tabs.addTab(self._history_page(), "Sampling")

    # --- phase diagram ---------------------------------------------------------------------------

    def _diagram_page(self):
        page = QWidget()
        pl = QVBoxLayout(page)
        saved = _plot_settings()
        diatomic = self.r["axis"].startswith("log10")
        self.opt = {}

        def combo(name, items, default, tip=""):
            w = QComboBox()
            w.addItems(items)
            w.setCurrentText(saved.get(name, default) if saved.get(name, default) in items else default)
            w.setToolTip(tip)
            w.currentIndexChanged.connect(self._plot_diagram)
            self.opt[name] = w
            return w

        def check(name, text, default, tip=""):
            w = QCheckBox(text)
            w.setChecked(bool(saved.get(name, default)))
            w.setToolTip(tip)
            w.toggled.connect(self._plot_diagram)
            self.opt[name] = w
            return w

        row1 = QHBoxLayout()
        if self.classes is not None:
            row1.addWidget(QLabel("Atoms"))
            row1.addWidget(combo("atoms", self.atoms, self.atoms[1], "Which gas atoms the maps count: all those in "
                                 "the box (the sampled N), or a class / adsorption site recorded with every sample "
                                 "(MBAR reweighted)"))
        for label, w in (("Show", combo("maps", MAPS, MAPS[0])),
                         ("x axis", combo("x", ["T", "p" if diatomic else "μ"], "T",
                                          "Swap the axes: temperature or pressure/μ along x")),
                         ("Pressure", combo("unit", list(P_UNITS), "bar", "Pressure axis: unit on a log scale, "
                                            "or log10(p / bar) on a linear one") if diatomic else None),
                         ("Colormap", combo("cmap", CMAPS, "viridis")),
                         ("N colormap", combo("cmap_n", CMAPS, "tab20", "Colormap of the most stable N map"))):
            if w is None:
                continue
            row1.addWidget(QLabel(label))
            row1.addWidget(w)
        row1.addWidget(check("reverse", "reversed", False, "Reverse the colormaps"))
        row1.addStretch(1)
        pl.addLayout(row1)
        row2 = QHBoxLayout()
        n_surf = self.r["n_surface"]
        row2.addWidget(QLabel("Coverage"))
        row2.addWidget(combo("levels", ["continuous", f"steps of 1/{n_surf} ML (one atom)", "steps of 0.05 ML",
                                        "steps of 0.1 ML", "steps of 0.25 ML", "steps of 0.5 ML"], "continuous",
                             "Discretize the coverage map into bands of the step"))
        row2.addWidget(check("smooth", "smooth", False, "Interpolate the continuous coverage map (Gouraud)"))
        row2.addWidget(check("contours", "isocoverage lines", False, "Labelled lines at the band edges (or 5 "
                             "levels for a continuous map)"))
        row2.addWidget(check("boundaries", "phase boundaries", True, "Where the most stable N changes, located by "
                             "bisection on the reweighted P(N) (solid: first order, a P(N) valley between the two "
                             "phases; dashed: continuous)"))
        row2.addWidget(check("unreliable", f"hatch N_eff < {MIN_EFF}", True, "Hatch the points where MBAR has fewer "
                             f"than {MIN_EFF} effective samples (too far from the sampled replicas)"))
        row2.addWidget(check("thumbs", "structures", False, "Top views of the final states of the replicas at their "
                             "(T, p/μ) points"))
        row2.addWidget(check("replicas", "sampled replicas", False, "The (T, p/μ) points of the replica ladder and "
                             "the sampled region (MBAR extrapolates outside it)"))
        row2.addStretch(1)
        pl.addLayout(row2)
        self.fig, canvas = _figure_widget(7, 3.6)
        pl.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.cursor = QLabel("Click the map: coverage and most stable N at that point")
        self.cursor.setProperty("muted", True)
        row.addWidget(self.cursor, 1)
        save = QPushButton(icons.icon("save"), "Figure…")
        save.clicked.connect(lambda: self._save(self.fig, "regc_phase_diagram.png"))
        export = QPushButton(icons.icon("save"), "Export CSV…")
        export.clicked.connect(self._export)
        self.structure_button = QPushButton(icons.icon("atom"), "Structure here")
        self.structure_button.setToolTip("A sampled configuration with the most stable N at the clicked point, from "
                                         "the nearest replica's saved frames (double-clicking the map does the same)")
        self.structure_button.setEnabled(False)
        self.structure_button.clicked.connect(self._show_structure)
        reanalyze = QPushButton(icons.icon("refresh"), "Re-analyze…")
        reanalyze.setToolTip("MBAR again on the saved samples: another grid, range or discarded fraction, without "
                             "simulating again")
        reanalyze.clicked.connect(self._reanalyze)
        for b in (self.structure_button, reanalyze, save, export):
            row.addWidget(b)
        pl.addLayout(row)
        self.fig.canvas.mpl_connect("button_press_event", self._clicked)
        self._plot_diagram()
        return page

    def _select_quantity(self, o):
        """self.theta / self.sigma / self.most of the chosen atoms (all, a class or a site)."""
        name = o.get("atoms", ALL_ATOMS)
        k = self.atoms.index(name) if name in self.atoms else 0
        r = self.r
        sig = r.get("sigma_classes")
        if k == 0:
            self.theta, self.most, self.label, self.kind = self.theta_total, self.most_total, "", "N"
            self.sigma = np.asarray(r["sigma_coverage"]) if r.get("sigma_coverage") else None
        else:
            self.theta = self.classes[..., k - 1]
            self.sigma = np.asarray(sig)[..., k - 1] if sig else None
            self.kind = self.class_names[k - 1]
            self.most = (np.asarray(r["most_probable_N_ads"]) if self.kind == "N_ads"
                         else np.rint(self.theta * r["n_surface"]).astype(int))
            self.label = CLASS_LABELS.get(self.kind, self.kind)
        if hasattr(self, "iso_fig"):
            self._plot_isotherms()

    def _options(self):
        return {k: (w.isChecked() if isinstance(w, QCheckBox) else w.currentText()) for k, w in self.opt.items()}

    def _y_values(self, o):
        """Pressure/μ coordinates of the grid and of the ladder for the plot, and the axis label."""
        if not self.r["axis"].startswith("log10"):
            return self.y, "μ (eV)", False
        unit = o.get("unit", "bar")
        if unit == LOG_UNIT:
            return self.y, "log10(p / bar)", False
        return 10.0 ** self.y * P_UNITS[unit], f"p ({unit})", True

    def _plot_diagram(self, *args):
        from matplotlib import colormaps
        from matplotlib.colors import BoundaryNorm, ListedColormap
        o = self._options()
        _save_plot_settings(o)
        self._select_quantity(o)
        fig = self.fig
        import warnings
        with warnings.catch_warnings():            # clearing shared log axes warns about their old limits
            warnings.simplefilter("ignore", UserWarning)
            fig.clear()
        yv, ylabel, log_axis = self._y_values(o)
        swap = o["x"] != "T"
        maps = {MAPS[0]: ("coverage", "N"), MAPS[1]: ("coverage",), MAPS[2]: ("N",), MAPS[3]: ("coverage", "sigma"),
                MAPS[4]: ("neff",)}[o["maps"]]
        if "sigma" in maps and self.sigma is None:
            maps = ("coverage",)
        if "neff" in maps and self.n_eff is None:
            maps = ("coverage",)
        axes = np.atleast_1d(fig.subplots(1, len(maps), sharex=True, sharey=True))
        suffix = "_r" if o["reverse"] else ""
        n_surf = self.r["n_surface"]
        step = _level_step(o["levels"], n_surf)
        T_edges, y_edges = _edges(self.T), _edges(yv, log_axis)

        def mesh(ax, values, **kw):
            """pcolormesh of values[iT, iy] with T on x (or y when swapped)."""
            if kw.pop("gouraud", False):
                X, Y = (yv, self.T) if swap else (self.T, yv)
                return ax.pcolormesh(X, Y, values if swap else values.T, shading="gouraud", **kw)
            X, Y = (y_edges, T_edges) if swap else (T_edges, y_edges)
            return ax.pcolormesh(X, Y, values if swap else values.T, shading="flat", **kw)

        def lines(ax, values, levels, **kw):
            X, Y = (yv, self.T) if swap else (self.T, yv)
            if len(levels) and np.ptp(values) > 0:
                return ax.contour(X, Y, values if swap else values.T, levels=levels, **kw)
            return None

        boundaries = np.unique(self.most)[:-1] + 0.5
        for ax, kind in zip(axes, maps):
            if kind == "coverage":
                cmap = colormaps[o["cmap"] + suffix]
                lo, hi = float(np.nanmin(self.theta)), float(np.nanmax(self.theta))
                if step:
                    edges = np.arange(np.floor(lo / step) * step, hi + step * 1.0001, step)
                    if len(edges) < 2:
                        edges = np.array([lo, hi + step])
                    norm = BoundaryNorm(edges, cmap.N)
                    m = mesh(ax, self.theta, cmap=cmap, norm=norm)
                    cb = fig.colorbar(m, ax=ax, label=f"coverage ({self.r['gas']} per surface atom)",
                                      ticks=edges if len(edges) <= 12 else None)
                    levels = edges[1:-1]
                else:
                    m = mesh(ax, self.theta, cmap=cmap, gouraud=o["smooth"])
                    cb = fig.colorbar(m, ax=ax, label=f"coverage ({self.r['gas']} per surface atom)")
                    levels = np.linspace(lo, hi, 7)[1:-1]
                if o["contours"]:
                    cs = lines(ax, self.theta, levels, colors="k", linewidths=0.7)
                    if cs is not None:
                        ax.clabel(cs, fontsize=6, fmt="%.2f")
                title = "⟨N⟩ / N_surf" + (f": {self.label}" if self.label else "")
            elif kind == "sigma":
                m = mesh(ax, self.sigma, cmap=colormaps["magma" + suffix])
                cb = fig.colorbar(m, ax=ax, label="standard error (ML)")
                title = "σ(coverage)" + (f" ({self.label})" if self.label else "")
            elif kind == "neff":
                from matplotlib.colors import LogNorm
                m = mesh(ax, np.maximum(self.n_eff, 1.0), cmap=colormaps["cividis" + suffix],
                         norm=LogNorm(vmin=max(1.0, float(self.n_eff.min())), vmax=max(2.0, float(self.n_eff.max()))))
                cb = fig.colorbar(m, ax=ax, label="effective MBAR samples")
                lines(ax, self.n_eff, [MIN_EFF], colors="w", linewidths=1.0)
                title = f"effective samples (white line: {MIN_EFF})"
            else:
                values = np.unique(self.most)
                base = colormaps[o["cmap_n"] + suffix]
                if len(values) == 1:
                    colors = [base(0.5)]
                elif getattr(base, "N", 256) <= 20:     # qualitative maps: consecutive colors
                    colors = [base(k % base.N) for k in range(len(values))]
                else:
                    colors = [base(k / (len(values) - 1)) for k in range(len(values))]
                index = np.searchsorted(values, self.most)
                m = mesh(ax, index, cmap=ListedColormap(colors), norm=BoundaryNorm(np.arange(len(values) + 1) - 0.5,
                                                                                   len(values)))
                cb = fig.colorbar(m, ax=ax, label=f"most stable N({self.r['gas']})")
                cb.set_ticks(np.arange(len(values)))
                cb.set_ticklabels([f"{int(v)}" + (f" ({v / n_surf:.2f} ML)" if len(values) <= 10 else "")
                                   for v in values])
                title = "most stable N" + (f" ({self.label})" if self.label == "adsorbed" else
                                           f" (≈ ⟨N⟩, {self.label})" if self.label else "")
            cb.ax.tick_params(labelsize=7)
            if o["boundaries"] and kind != "neff":
                color = "w" if kind == "N" else "k"
                found = (self.r.get("boundaries") or {}).get(self.kind)
                if found is not None:
                    self._draw_boundaries(ax, found, swap, o, color)
                else:
                    lines(ax, self.most.astype(float), boundaries, colors=color, linewidths=1.0,
                          linestyles="--" if kind == "coverage" else "-")
            if o["unreliable"] and self.n_eff is not None and kind != "neff" and (self.n_eff < MIN_EFF).any():
                X, Y = (yv, self.T) if swap else (self.T, yv)
                ax.contourf(X, Y, self.n_eff if swap else self.n_eff.T, levels=[0, MIN_EFF], colors="none",
                            hatches=["////"])
            if o["replicas"]:
                self._draw_ladder(ax, swap, o)
            if o["thumbs"]:
                self._draw_thumbnails(ax, swap, o)
            if self.picked is not None:
                pt, pv = self.T[self.picked[0]], yv[self.picked[1]]
                ax.plot(*((pv, pt) if swap else (pt, pv)), "+", color="#ff4040", ms=12, mew=2)
            ax.set_title(title, fontsize=9)
            if log_axis:
                (ax.set_xscale if swap else ax.set_yscale)("log")
            _style_axes(ax)
        for ax in axes:
            ax.set_xlabel(ylabel if swap else "T (K)")
        axes[0].set_ylabel("T (K)" if swap else ylabel)
        fig.canvas.draw_idle()

    def _draw_ladder(self, ax, swap, o):
        r = self.r
        T = np.asarray(r["temperatures_K"], float)
        if r["axis"].startswith("log10"):
            p = np.log10(np.asarray(r["pressures_bar"], float))
            unit = o.get("unit", "bar")
            p = p if unit == LOG_UNIT else 10 ** p * P_UNITS[unit]
            Y = np.tile(p, (len(T), 1))
        else:
            Y = np.asarray(r["mu_grid"], float)
        X = np.repeat(T[:, None], Y.shape[1], axis=1)
        xs, ys = (Y, X) if swap else (X, Y)
        ax.plot(xs.ravel(), ys.ravel(), "o", ms=4, mfc="w", mec="k", mew=0.8, ls="none")
        from matplotlib.patches import Rectangle
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="w", lw=1.2, ls=":"))

    def _y_plot(self, v, o):
        """A y value of the results (log10 p or μ) in the plotted coordinate."""
        if not self.r["axis"].startswith("log10"):
            return v
        unit = o.get("unit", "bar")
        return v if unit == LOG_UNIT else 10 ** v * P_UNITS[unit]

    def _boundary_chains(self, found):
        """The boundary points of each pair of phases linked into lines: a point joins the chain whose end is
        nearest (within ~2 grid steps in T and y)."""
        dT = np.ptp(self.T) / max(len(self.T) - 1, 1) or 1.0
        dy = np.ptp(self.y) / max(len(self.y) - 1, 1) or 1.0
        chains = []
        groups = {}
        for b in found:
            if "T" not in b:            # results of an older analysis: grid row index
                b = dict(b, T=float(self.T[b["T_index"]]))
            groups.setdefault(tuple(sorted(b["between"])), []).append(b)
        for pair, pts in groups.items():
            pts = sorted(pts, key=lambda b: (b["T"], b["y"]))
            lines = []
            for b in pts:
                best, dist = None, 2.3
                for line in lines:
                    end = line[-1]
                    d = np.hypot((b["T"] - end["T"]) / dT, (b["y"] - end["y"]) / dy)
                    if d < dist:
                        best, dist = line, d
                if best is None:
                    lines.append([b])
                else:
                    best.append(b)
            chains += [(pair, line) for line in lines]
        return chains

    def _draw_boundaries(self, ax, found, swap, o, color):
        """Phase boundaries from the analysis (solid: first order, a P(N) valley between the phases)."""
        for pair, line in self._boundary_chains(found):
            T = np.array([b["T"] for b in line])
            Y = np.array([self._y_plot(b["y"], o) for b in line])
            first = np.mean([b["first_order"] for b in line]) > 0.5
            xs, ys = (Y, T) if swap else (T, Y)
            ax.plot(xs, ys, "-" if first else "--", color=color, lw=1.4 if first else 1.0,
                    marker="." if len(line) < 3 else None)

    def _draw_thumbnails(self, ax, swap, o):
        """Top views of the final states at the ladder points."""
        from matplotlib.offsetbox import AnnotationBbox, OffsetImage
        if not hasattr(self, "_thumbs"):
            try:
                from snow.gui.core import regc_grid
                states, _ = regc_grid.load_states(self.directory, self.r)
                self._thumbs = {(s["i"], s["j"]): regc_grid.top_view(s, self.r["gas"]) for s in states}
            except Exception as err:
                self._thumbs = {}
                self.cursor.setText(f"No structures to show: {err}")
        r = self.r
        n_y = len(r["mu_grid"][0])
        zoom = 0.9 / max(1.0, 0.5 * max(len(r["temperatures_K"]), n_y))
        for (i, j), img in self._thumbs.items():
            t = r["temperatures_K"][i]
            v = np.log10(r["pressures_bar"][j]) if r["axis"].startswith("log10") else r["mu_grid"][i][j]
            v = self._y_plot(v, o)
            box = AnnotationBbox(OffsetImage(img, zoom=zoom), (v, t) if swap else (t, v), frameon=True, pad=0.1,
                                 bboxprops={"edgecolor": "#888888", "linewidth": 0.6})
            ax.add_artist(box)

    def _clicked(self, event):
        if event.inaxes is None or event.xdata is None:
            return
        o = self._options()
        swap = o["x"] != "T"
        t, v = (event.ydata, event.xdata) if swap else (event.xdata, event.ydata)
        yv, _, log_axis = self._y_values(o)
        i = int(np.argmin(np.abs(self.T - t)))
        j = int(np.argmin(np.abs(np.log10(yv) - np.log10(max(v, 1e-300))))) if log_axis else \
            int(np.argmin(np.abs(yv - v)))
        if self.r["axis"].startswith("log10"):
            unit = o.get("unit", "bar")
            unit = "bar" if unit == LOG_UNIT else unit
            y = f"p = {10 ** self.y[j] * P_UNITS[unit]:.3g} {unit}"
        else:
            y = f"μ = {self.y[j]:.3f} eV"
        err = f" ± {self.sigma[i, j]:.3f}" if getattr(self, "sigma", None) is not None else ""
        eff = f", {self.n_eff[i, j]:.0f} effective samples" if self.n_eff is not None else ""
        self.cursor.setText(f"T = {self.T[i]:.0f} K, {y}: coverage {self.theta[i, j]:.3f}{err}, most stable "
                            f"N = {self.most[i, j]}{eff}")
        self.picked = (i, j)
        self.structure_button.setEnabled(True)
        if event.dblclick:
            self._show_structure()
        else:
            self._plot_diagram()

    def _show_structure(self):
        """Open the saved frame closest to the picked (T, y) with its most stable N (total N of the frames)."""
        from snow.gui.core import regc_grid
        if self.picked is None:
            return
        i, j = self.picked
        target = int(self.most_total[i, j])
        try:
            path, frame, info = regc_grid.representative_frame(self.directory, self.r, self.T[i], self.y[j], target)
        except Exception as err:
            self.cursor.setText(f"No saved configuration: {err}")
            return
        if self.window.open_file(path):
            self.window.anim.slider.setValue(frame)
            self.window.statusBar().showMessage(info, 10000)

    def _reanalyze(self):
        from snow.gui.app.regc_reanalyze import ReanalyzeDialog
        ReanalyzeDialog(self.window, self.directory, self.r, self).exec()

    # --- isotherms --------------------------------------------------------------------------------

    def _isotherm_page(self):
        page = QWidget()
        pl = QVBoxLayout(page)
        self.iso_fig, canvas = _figure_widget(5, 3.2)
        pl.addWidget(canvas, 1)
        row = QHBoxLayout()
        self.iso_T = QComboBox()
        self.iso_T.addItem("all temperatures of the ladder")
        self.iso_T.addItems([f"{t:.0f} K" for t in self.T])
        self.iso_T.currentIndexChanged.connect(self._plot_isotherms)
        row.addWidget(QLabel("Show"))
        row.addWidget(self.iso_T)
        row.addStretch(1)
        pl.addLayout(row)
        self._plot_isotherms()
        return page

    def _plot_isotherms(self, *args):
        fig = self.iso_fig
        fig.clear()
        ax = fig.add_subplot(111)
        k = self.iso_T.currentIndex()
        if k == 0:
            from matplotlib import colormaps
            ladder = self.r["temperatures_K"]
            cmap = colormaps["plasma"]
            for n, t in enumerate(ladder):
                i = int(np.argmin(np.abs(self.T - t)))
                ax.plot(self.y, self.theta[i], color=cmap(n / max(len(ladder) - 1, 1)), label=f"{t:.0f} K")
            ax.legend(fontsize=7)
        else:
            ax.plot(self.y, self.theta[k - 1], color=theme.current().accent)
            if getattr(self, "sigma", None) is not None:
                ax.fill_between(self.y, self.theta[k - 1] - self.sigma[k - 1], self.theta[k - 1] + self.sigma[k - 1],
                                color=theme.current().accent, alpha=0.25, lw=0)
            ax2 = ax.twinx()
            ax2.step(self.y, self.most[k - 1], where="mid", color="#e0a030", lw=1)
            ax2.set_ylabel("most stable N")
            _style_axes(ax2)
        ax.set_xlabel(self.r["axis"])
        ax.set_ylabel("coverage" + (f" ({self.label} atoms)" if getattr(self, "label", "") else ""))
        _style_axes(ax)
        fig.canvas.draw_idle()

    # --- replicas ---------------------------------------------------------------------------------

    def _replica_page(self):
        page = QWidget()
        pl = QVBoxLayout(page)
        r = self.r
        diatomic = r.get("reservoir", {}).get("type") == "diatomic"
        rows = []
        for i, t in enumerate(r["temperatures_K"]):
            for j, mu in enumerate(r["mu_grid"][i]):
                n = r["mean_N_replicas"][i][j]
                p = r["pressures_bar"][j] if diatomic else None
                cls = r["mean_classes_replicas"][i][j] if r.get("mean_classes_replicas") else []
                rows.append([t, f"{p:.2e}" if p is not None else "", mu, n, n / r["n_surface"], *cls,
                             f"T{i}_mu{j}"])
        names = self.class_names if r.get("mean_classes_replicas") else []
        self.replica_table = _table(["T (K)", "p (bar)", "μ (eV)", "⟨N⟩", "coverage"]
                                    + [f"⟨{c}⟩" for c in names] + ["replica"], rows,
                                    ["{:.0f}", None, "{:.3f}", "{:.2f}", "{:.3f}"] + ["{:.2f}"] * len(names) + [None])
        self._replica_col = 5 + len(names)
        self.replica_table.cellDoubleClicked.connect(self._open_replica)
        pl.addWidget(self.replica_table, 1)
        hint = QLabel("Double-click a replica to open its saved configurations (if trajectories were saved).")
        hint.setProperty("muted", True)
        pl.addWidget(hint)
        row = QHBoxLayout()
        show = QPushButton(icons.icon("layers"), "Show final states in viewport")
        show.setToolTip("All the replicas side by side, one slab per (T, p/μ) point: a visual phase diagram. The "
                        "atoms carry Temperature, Pressure/Mu, N_adsorbed, Coverage, Adsorbate for the pipeline")
        show.clicked.connect(self._show_grid)
        self.grid_axis = QComboBox()
        self.grid_axis.addItems(["T up, " + ("p" if diatomic else "μ") + " to the right",
                                 "T to the right, " + ("p" if diatomic else "μ") + " up"])
        self.grid_hot_first = QCheckBox("highest T first")
        self.grid_repeat = QSpinBox()
        self.grid_repeat.setRange(1, 6)
        self.grid_repeat.setPrefix("repeat ")
        self.grid_repeat.setSuffix(" × ")
        self.grid_repeat.setToolTip("Periodic images of each slab in the surface plane (nanoparticles: none)")
        if (r.get("geometry") or {}).get("kind") == "cluster":
            self.grid_repeat.setEnabled(False)
        self.grid_gap = QDoubleSpinBox()
        self.grid_gap.setRange(0.0, 100.0)
        self.grid_gap.setValue(5.0)
        self.grid_gap.setPrefix("gap ")
        self.grid_gap.setSuffix(" Å")
        self.grid_labels = QCheckBox("labels")
        self.grid_labels.setChecked(True)
        self.grid_labels.setToolTip("T, p/μ, N and coverage over every tile (viewport annotation)")
        animate = QPushButton(icons.icon("film"), "Animate saved frames")
        animate.setToolTip("The same grid for every saved trajectory frame: watch all the replicas evolve together "
                           "(and export it as a movie)")
        animate.clicked.connect(lambda: self._show_grid(animated=True))
        for w in (show, animate, self.grid_axis, self.grid_hot_first, self.grid_repeat, self.grid_gap,
                  self.grid_labels):
            row.addWidget(w)
        row.addStretch(1)
        pl.addLayout(row)
        return page

    def _show_grid(self, animated=False):
        from snow.gui.core import regc_grid
        try:
            write = regc_grid.write_grid_movie if animated else regc_grid.write_grid
            path, origin = write(
                self.directory, self.r, t_axis="y" if self.grid_axis.currentIndex() == 0 else "x",
                gap=self.grid_gap.value(), repeat=self.grid_repeat.value(),
                high_T_first=self.grid_hot_first.isChecked())
        except Exception as err:
            self.window.statusBar().showMessage(f"Cannot build the replica grid: {err}", 10000)
            return
        if not self.window.open_file(path):
            return
        viewport = self.window.viewport
        keep = [a for a in viewport.annotations if not a.get("regc_grid")]
        if self.grid_labels.isChecked():
            frame = viewport.frame
            keep.append(regc_grid.label_annotation(self.r, classes=frame is not None and "N_ads" in frame.properties))
        viewport.set_annotations(keep)
        self.window.statusBar().showMessage(f"Replica grid from the {origin} ({path})", 10000)

    def _open_replica(self, row, col):
        name = self.replica_table.item(row, self._replica_col).text()
        path = os.path.join(self.directory, "trajectories", f"replica_{name}.xyz")
        if os.path.isfile(path):
            self.window.open_file(path)
        else:
            self.window.statusBar().showMessage("No trajectory for this replica (set 'Save replica "
                                                "configurations')", 8000)

    # --- sampling history -------------------------------------------------------------------------

    def _history_page(self):
        page = QWidget()
        pl = QVBoxLayout(page)
        fig, canvas = _figure_widget(5, 3.2)
        h = self.r["history"]
        axes = fig.subplots(1, 2)
        steps = [x["step"] for x in h]
        axes[0].plot(steps, [x["mean_N"] for x in h], "-o", ms=3, color=theme.current().accent)
        axes[0].set_xlabel("REGC step")
        axes[0].set_ylabel("⟨N⟩ over the replicas")
        rho = [(x["step"], x["rho_change"]) for x in h if x.get("rho_change") is not None]
        if rho:
            axes[1].semilogy(*zip(*rho), "-o", ms=3, color="#e0a030")
            axes[1].axhline(0.05, color=theme.current().muted, ls="--", lw=0.8)
        axes[1].set_xlabel("REGC step")
        axes[1].set_ylabel("ρ(u) change")
        for ax in axes:
            _style_axes(ax)
        pl.addWidget(canvas, 1)
        acc = self.r.get("acceptance") or {}
        if acc:
            note = QLabel("Replica-exchange acceptance: " + ", ".join(f"{k} {v:.2f}" for k, v in acc.items())
                          + " (low values: the ladder is too sparse along that direction).")
            note.setWordWrap(True)
            note.setProperty("muted", True)
            pl.addWidget(note)
        ladder = self.r.get("ladder")
        if ladder:
            box = QLabel("<b>Ladder advisor</b> (MBAR overlap between neighbouring replicas, recommended above "
                         f"{ladder['threshold']:g}): " + "; ".join(ladder["messages"]))
            box.setWordWrap(True)
            pl.addWidget(box)
            rows = [[f"T{p['a'][0]}_mu{p['a'][1]}", f"T{p['b'][0]}_mu{p['b'][1]}", "T" if p["axis"] == "T" else
                     ("p" if self.r["axis"].startswith("log10") else "μ"), p["overlap"],
                     "low" if p["overlap"] < ladder["threshold"] else "ok"] for p in ladder["pairs"]]
            table = _table(["replica", "neighbour", "along", "overlap", ""], rows, [None, None, None, "{:.3f}", None])
            table.setMaximumHeight(160)
            pl.addWidget(table)
            use = QPushButton(icons.icon("check"), "Use the suggested ladder in the REGC dialog")
            use.setToolTip("Sets the temperatures (and the number of pressures/μ values) of the REGC dialog")
            use.setEnabled(ladder["suggestion"] != {"temperatures_K": self.r["temperatures_K"]})
            use.clicked.connect(lambda: self._apply_ladder(ladder["suggestion"]))
            pl.addWidget(use)
        return page

    def _apply_ladder(self, suggestion):
        import json
        from PySide6.QtCore import QSettings
        st = QSettings("pySNOW", "snow-gui")
        try:
            state = json.loads(st.value("inputs/regc", "{}") or "{}")
        except (TypeError, ValueError):
            state = {}
        settings = state.setdefault("settings", {})
        settings["temperatures"] = " ".join(f"{t:g}" for t in suggestion["temperatures_K"])
        if "n_y" in suggestion:
            settings["n_p" if self.r["axis"].startswith("log10") else "n_mu"] = int(suggestion["n_y"])
        st.setValue("inputs/regc", json.dumps(state))
        self.window.statusBar().showMessage("The REGC dialog will open with the suggested ladder", 8000)

    # --- export -----------------------------------------------------------------------------------

    def _save(self, fig, name):
        out, _ = QFileDialog.getSaveFileName(self, "Save figure", os.path.join(self.directory, name),
                                             "Images (*.png *.pdf *.svg)")
        if out:
            fig.savefig(out, dpi=200, bbox_inches="tight")

    def _export(self):
        out, _ = QFileDialog.getSaveFileName(self, "Export", os.path.join(self.directory, "regc_phase_diagram.csv"),
                                             "CSV (*.csv)")
        if out:
            T, Y = np.meshgrid(self.T, self.y, indexing="ij")
            cols = [T.ravel(), Y.ravel(), self.theta_total.ravel(), self.most_total.ravel()]
            header = f"T_K,{self.r['axis']},coverage,most_probable_N"
            if self.r.get("sigma_coverage"):
                cols.append(np.asarray(self.r["sigma_coverage"]).ravel())
                header += ",sigma_coverage"
            if self.n_eff is not None:
                cols.append(self.n_eff.ravel())
                header += ",n_eff"
            if self.classes is not None:
                cols += [self.classes[..., k].ravel() for k in range(self.classes.shape[-1])]
                cols.append(np.asarray(self.r["most_probable_N_ads"]).ravel())
                header += "," + ",".join(f"coverage_{c}" for c in self.class_names) + ",most_probable_N_ads"
            np.savetxt(out, np.column_stack(cols), delimiter=",", header=header, comments="")
            found = self.r.get("boundaries") or {}
            if any(found.values()):
                rows = [(kind, b["T"] if "T" in b else self.T[b["T_index"]], b["y"], *b["between"],
                         int(b["first_order"]))
                        for kind, items in found.items() for b in items]
                with open(os.path.splitext(out)[0] + "_boundaries.csv", "w") as f:
                    f.write(f"quantity,T_K,{self.r['axis']},N_low_side,N_high_side,first_order\n")
                    for row in rows:
                        f.write(",".join(str(x) for x in row) + "\n")
