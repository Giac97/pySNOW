"""Report of an analysis session: data source, pipeline (every modifier with its parameters and description), the
outputs of each modifier (attributes, per-atom properties with their distributions, data tables with their plots),
time series, snapshots of the viewport, the results panels open in the data inspector and the references.

The report is a list of blocks, written as HTML (`report_html`, images embedded) or PDF (`write_report_pdf`, A4
pages laid out with matplotlib, as the Methods & citations report of snow.gui.app.report_dialog):

    ("h1" | "h2" | "h3" | "p" | "pre", text)
    ("kv", [(key, value), ...])                       two-column table
    ("table", headers, rows, caption)                 rows of strings (already truncated)
    ("figure", png bytes, caption)
    ("refs", [citation keys])                         numbered references (snow.gui.core.citations)

`collect_blocks(window, options, panels=...)` builds them from the main window (pipeline, current frame) and the
contents of the inspector panels (collected by snow.gui.app.report_dialog, the Qt side).
"""

import base64
import html
import io
import os
import time
from dataclasses import dataclass, field

import numpy as np

from snow.gui.core import citations

# references of the analysis methods not already in snow.gui.core.citations (same tuple layout)
EXTRA_REFERENCES = {
    "steinhardt": ("article", "Steinhardt, P. J. and Nelson, D. R. and Ronchetti, M.", "Bond-orientational order in "
                   "liquids and glasses", "Phys. Rev. B", "28", "784", "1983", "10.1103/PhysRevB.28.784"),
    "cna": ("article", "Honeycutt, J. D. and Andersen, H. C.", "Molecular dynamics study of melting and freezing of "
            "small Lennard-Jones clusters", "J. Phys. Chem.", "91", "4950", "1987", "10.1021/j100303a014"),
    "gcn": ("article", "Calle-Vallejo, F. and Martínez, J. I. and García-Lastra, J. M. and Sautet, P. and Loffreda, D.",
            "Fast prediction of adsorption properties for platinum nanocatalysts with generalized coordination "
            "numbers", "Angew. Chem. Int. Ed.", "53", "8316", "2014", "10.1002/anie.201402958"),
    "gcn_science": ("article", "Calle-Vallejo, F. and Tymoczko, J. and Colic, V. and Vu, Q. H. and Pohl, M. D. and "
                    "Morgenstern, K. and Loffreda, D. and Sautet, P. and Schuhmann, W. and Bandarenka, A. S.",
                    "Finding optimal surface sites on heterogeneous catalysts by counting nearest neighbors",
                    "Science", "350", "185", "2015", "10.1126/science.aab3501"),
    "debye": ("article", "Debye, P.", "Zerstreuung von Röntgenstrahlen", "Ann. Phys.", "351", "809", "1915",
              "10.1002/andp.19153510606"),
    "kabsch": ("article", "Kabsch, W.", "A solution for the best rotation to relate two sets of vectors",
               "Acta Cryst. A", "32", "922", "1976", "10.1107/S0567739476001873"),
    "alpha_shapes": ("article", "Edelsbrunner, H. and Mücke, E. P.", "Three-dimensional alpha shapes",
                     "ACM Trans. Graph.", "13", "43", "1994", "10.1145/174462.174466"),
}
for _key, _ref in EXTRA_REFERENCES.items():
    citations.REFERENCES.setdefault(_key, _ref)

MODIFIER_CITATIONS = {
    "Steinhardt": ["steinhardt"],
    "CommonNeighbourAnalysis": ["cna"],
    "GeneralizedCoordination": ["gcn"],
    "AdsorptionSites": ["gcn", "gcn_science"],
    "PtORRActivity": ["gcn_science"],
    "SAXS": ["debye"],
    "PowderXRD": ["debye"],
    "TotalScattering": ["debye"],
    "RMSDToReference": ["kabsch"],
    "SurfaceMeshModifier": ["alpha_shapes"],
}

SECTIONS = [("source", "Data source"), ("methods", "Methods paragraph"), ("pipeline", "Pipeline (modifiers and "
            "parameters)"), ("outputs", "Outputs of each modifier"), ("distributions", "Distributions of the "
            "per-atom properties"), ("tables", "Data tables (plots and values)"), ("series", "Time series"),
            ("snapshots", "Viewport snapshots"), ("panels", "Results panels open in the data inspector"),
            ("references", "References")]


@dataclass
class ReportOptions:
    title: str = "Analysis report"
    author: str = ""
    sections: set = field(default_factory=lambda: {key for key, _ in SECTIONS})
    snapshot_frames: list = field(default_factory=list)     # frame indices; empty = the current frame
    snapshot_size: tuple = (1200, 900)
    max_table_rows: int = 40
    series_every: int = 0             # compute the time series (one frame every n) if not computed; 0 = no
    methods: str = ""                 # methods paragraph (default: generated)


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------

def fmt(value, digits=6):
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    if isinstance(value, complex):
        return f"{value:.4g}"
    if isinstance(value, np.ndarray):
        if value.size <= 9:
            return "[" + ", ".join(fmt(v, 4) for v in value.ravel()) + "]"
        return f"array {value.shape}"
    if isinstance(value, (list, tuple)):
        if len(value) > 8:
            return f"{len(value)} items"
        return "[" + ", ".join(fmt(v, 4) for v in value) + "]"
    if isinstance(value, dict):
        return f"{len(value)} entries"
    text = str(value)
    return text if len(text) <= 120 else text[:117] + "…"


def composition(elements):
    names, counts = np.unique(np.asarray(elements).astype(str), return_counts=True)
    return " ".join(f"{n}{c}" for n, c in zip(names, counts)) or "—"


def figure_png(fig, dpi=150):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight")
    return buffer.getvalue()


def _figure(size=(6.4, 3.6)):
    from matplotlib.figure import Figure
    fig = Figure(figsize=size)
    return fig


def table_png(table):
    """Plot of a snow.gui.core.frame.DataTable (as in the data inspector)."""
    fig = _figure()
    ax = fig.add_subplot()
    x = np.asarray(table.x, float)
    n = len(table.columns)
    for k, (name, y) in enumerate(table.columns.items()):
        y = np.asarray(y, float)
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
    ax.grid(alpha=0.25)
    return figure_png(fig)


def table_rows(table, max_rows):
    """(headers, rows, note) of a DataTable, at most max_rows rows (evenly sampled)."""
    headers = ([("label")] if table.x_ticklabels is not None else []) + [table.x_label] + list(table.columns)
    x = np.asarray(table.x)
    n = len(x)
    idx = np.arange(n) if n <= max_rows else np.unique(np.linspace(0, n - 1, max_rows).round().astype(int))
    rows = []
    for i in idx:
        row = [str(table.x_ticklabels[i])] if table.x_ticklabels is not None else []
        row.append(fmt(x[i], 5))
        row += [fmt(np.asarray(c)[i], 5) for c in table.columns.values()]
        rows.append(row)
    note = "" if n <= max_rows else f" ({len(idx)} of {n} rows shown, evenly sampled)"
    return headers, rows, note


def _numeric(name, values):
    """(name, finite values as floats) of a numeric per-atom property (vectors: their norms, "(norm)" added to the
    name); (name, None) for labels."""
    values = np.asarray(values)
    if values.dtype.kind not in "biuf":
        return name, None
    v = values.astype(float)
    if v.ndim == 2:
        v = np.linalg.norm(v, axis=1)
        name += " (norm)"
    return name, v[np.isfinite(v)]


def property_png(name, values):
    """Histogram (numbers) or bar chart of the counts (labels) of a per-atom property."""
    fig = _figure((5.6, 3.2))
    ax = fig.add_subplot()
    values = np.asarray(values)
    name, v = _numeric(name, values)
    if v is not None:
        uniq = np.unique(v)
        if len(uniq) <= 30 and np.allclose(uniq, np.round(uniq)):
            counts = [(v == u).sum() for u in uniq]
            ax.bar(uniq, counts, width=0.8, color="C0")
        else:
            ax.hist(v, bins=min(60, max(10, int(np.sqrt(len(v))))), color="C0", alpha=0.85)
        ax.set_ylabel("Atoms")
    else:
        labels, counts = np.unique(values.astype(str), return_counts=True)
        order = np.argsort(-counts)[:30]
        ax.bar(np.arange(len(order)), counts[order], color="C0")
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(labels[order], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel("Atoms")
    ax.set_xlabel(name)
    ax.grid(alpha=0.25)
    return figure_png(fig)


def property_stats(name, values):
    values = np.asarray(values)
    name, v = _numeric(name, values)
    if v is not None:
        if not len(v):
            return [name, "—", "—", "—", "—"]
        return [name, fmt(v.min(), 5), fmt(v.max(), 5), fmt(v.mean(), 5), fmt(v.std(), 5)]
    labels, counts = np.unique(values.astype(str), return_counts=True)
    top = ", ".join(f"{label}: {c}" for label, c in sorted(zip(labels, counts), key=lambda t: -t[1])[:6])
    return [name, "labels", top, "", ""]


def series_png(x, y, name, x_label):
    """Series against the frames (or time) with its histogram."""
    fig = _figure((7.2, 2.8))
    ax, hx = fig.add_subplot(1, 4, (1, 3)), fig.add_subplot(1, 4, 4)
    y = np.asarray(y, float)
    ax.plot(x, y, "-o", ms=2, lw=1.1, color="C0")
    good = y[np.isfinite(y)]
    if len(good):
        ax.axhline(good.mean(), color="C1", lw=0.9, ls="--")
        hx.hist(good, bins=min(40, max(5, int(np.sqrt(len(good))))), orientation="horizontal", color="C0",
                alpha=0.8)
    hx.set_ylim(ax.get_ylim())
    hx.set_yticklabels([])
    hx.set_xlabel("count")
    ax.set_xlabel(x_label)
    ax.set_ylabel(name)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return figure_png(fig)


# ---------------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------------

def source_blocks(pipeline, source_frame, output):
    src = pipeline.source
    rows = []
    path = getattr(src, "path", None)
    if path:
        rows.append(("File", path))
        try:
            rows.append(("Size", f"{os.path.getsize(path) / 1e6:.3g} MB, modified "
                         + time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))))
        except OSError:
            pass
    rows.append(("Format", getattr(src, "fmt", type(src).__name__)))
    rows.append(("Frames", str(pipeline.n_frames)))
    f = source_frame
    rows.append(("Atoms (source, current frame)", str(f.n_atoms)))
    rows.append(("Composition", composition(f.elements)))
    if output is not None and (output.n_atoms != f.n_atoms or composition(output.elements) != composition(f.elements)):
        rows.append(("Atoms after the pipeline", f"{output.n_atoms} ({composition(output.elements)})"))
    if f.box is not None:
        box = np.asarray(f.box, float)
        lengths = np.linalg.norm(box, axis=1)
        a, b, c = box

        def angle(u, v):
            return np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1)))

        rows.append(("Cell lengths (Å)", ", ".join(f"{x:.4f}" for x in lengths)))
        rows.append(("Cell angles (°)", f"{angle(b, c):.2f}, {angle(a, c):.2f}, {angle(a, b):.2f}"))
        rows.append(("Cell volume (Å³)", f"{abs(np.linalg.det(box)):.4f}"))
        rows.append(("Periodic", " ".join("T" if p else "F" for p in f.pbc)))
    else:
        rows.append(("Cell", "none (isolated system)"))
    if f.n_atoms:
        span = np.ptp(f.positions, axis=0)
        rows.append(("Extent of the atoms (Å)", ", ".join(f"{x:.3f}" for x in span)))
    if f.attributes:
        rows.append(("Source attributes", ", ".join(f"{k} = {fmt(v)}" for k, v in list(f.attributes.items())[:12])))
    if f.properties:
        rows.append(("Source per-atom properties", ", ".join(list(f.properties)[:20])))
    return [("h2", "Data source"), ("kv", rows)]


def modifier_parameters(mod):
    rows = []
    for p in mod.params:
        value = mod.values.get(p.name)
        if p.kind == "bool":
            text = "yes" if value else "no"
        elif isinstance(value, (list, dict)) and len(value) > 3:
            text = f"{len(value)} entries"
        else:
            text = fmt(value)
        rows.append((p.label, text if text != "" else "—"))
    return rows


def modifier_citations(modifiers):
    keys = ["pysnow"]
    for mod in modifiers:
        if mod.enabled:
            for key in MODIFIER_CITATIONS.get(type(mod).__name__, []):
                if key not in keys:
                    keys.append(key)
    return keys


def methods_items(pipeline, modifiers):
    items = []
    src = pipeline.source
    n = pipeline.n_frames
    name = os.path.basename(getattr(src, "path", "") or "") or "the structure"
    items.append(citations.MethodItem(f"The {'trajectory' if n > 1 else 'structure'} {name}"
                                      + (f" ({n} frames)" if n > 1 else "") + " was analysed with pySNOW.",
                                      ["pysnow"]))
    for mod in modifiers:
        if not mod.enabled:
            continue
        params = [f"{label.lower()} {value}" for label, value in modifier_parameters(mod)[:4] if value not in ("—",)]
        text = f"{mod.title} was applied" + (f" ({'; '.join(params)})" if params else "") + "."
        items.append(citations.MethodItem(text, MODIFIER_CITATIONS.get(type(mod).__name__, [])))
    return items


def pipeline_blocks(modifiers, statuses):
    blocks = [("h2", "Pipeline")]
    if not modifiers:
        return blocks + [("p", "No modifiers: the data are shown as read.")]
    rows = []
    for k, mod in enumerate(modifiers):
        st = statuses[k] if k < len(statuses) else None
        state = "disabled" if not mod.enabled else ("error" if st is not None and not st.ok else "ok")
        rows.append([str(k + 1), mod.title, mod.category, state,
                     f"{st.seconds * 1000:.0f} ms" if st is not None and mod.enabled else ""])
    blocks.append(("table", ["#", "Modifier", "Category", "Status", "Time"], rows,
                   "Modifiers applied top to bottom"))
    for k, mod in enumerate(modifiers):
        blocks.append(("h3", f"{k + 1}. {mod.title}" + ("" if mod.enabled else " (disabled)")))
        text = mod.description or mod.label
        if mod.title != mod.label:
            text = f"{mod.label}. {text}"
        blocks.append(("p", text))
        params = modifier_parameters(mod)
        if params:
            blocks.append(("kv", params))
        st = statuses[k] if k < len(statuses) else None
        if st is not None:
            if not st.ok:
                blocks.append(("p", f"Error: {st.message}"))
            for w in st.warnings:
                blocks.append(("p", f"Warning: {w}"))
    return blocks


def _changed(before, after, attr):
    old, new = getattr(before, attr), getattr(after, attr)
    return [k for k, v in new.items() if k not in old or old[k] is not v]


def output_blocks(modifiers, steps, sections, max_rows):
    """Per modifier: what it added or changed (attributes, properties, tables, sites, meshes)."""
    blocks = [("h2", "Outputs of the modifiers")]
    if steps is None or len(steps) < 2:
        return blocks + [("p", "No modifier output.")]
    for k, mod in enumerate(modifiers):
        if k + 1 >= len(steps) or not mod.enabled:
            continue
        before, after = steps[k], steps[k + 1]
        part = [("h3", f"{k + 1}. {mod.title}")]
        changes = []
        if after.n_atoms != before.n_atoms:
            changes.append(("Atoms", f"{before.n_atoms} → {after.n_atoms} ({composition(after.elements)})"))
        elif not np.array_equal(after.elements, before.elements):
            changes.append(("Composition", f"{composition(before.elements)} → {composition(after.elements)}"))
        if after.positions is not before.positions and after.n_atoms == before.n_atoms and after.n_atoms:
            shift = np.linalg.norm(after.positions - before.positions, axis=1)
            if shift.max() > 0:
                changes.append(("Positions changed", f"mean displacement {shift.mean():.4g} Å, max {shift.max():.4g} Å"))
        if after.box is not before.box and after.box is not None:
            changes.append(("Cell", "changed"))
        for name in _changed(before, after, "sites"):
            changes.append((f"Sites '{name}'", f"{len(after.sites[name].positions)} sites, value "
                            f"{after.sites[name].value_name}"))
        for name in _changed(before, after, "meshes"):
            changes.append((f"Mesh '{name}'", f"{len(after.meshes[name].faces)} faces"))
        if changes:
            part.append(("kv", changes))
        attrs = _changed(before, after, "attributes")
        if attrs:
            part.append(("table", ["Attribute", "Value"], [[a, fmt(after.attributes[a])] for a in attrs],
                         "Global attributes"))
        props = [p for p in _changed(before, after, "properties") if p != "Color"]
        if props:
            part.append(("table", ["Property", "Min", "Max", "Mean", "Std"],
                         [property_stats(p, after.properties[p]) for p in props], "Per-atom properties"))
            if "distributions" in sections:
                for p in props:
                    values = np.asarray(after.properties[p])
                    if values.ndim <= 2 and len(values) and values.dtype.kind in "biufUS" \
                            and not (values.ndim == 2 and values.dtype.kind not in "biuf"):
                        part.append(("figure", property_png(p, values), f"Distribution of {p} ({mod.title})"))
        if "tables" in sections:
            for name in _changed(before, after, "tables"):
                table = after.tables[name]
                try:
                    part.append(("figure", table_png(table), f"{table.title or name} ({mod.title})"))
                except Exception as err:          # a malformed table must not stop the report
                    part.append(("p", f"Table {name}: no plot ({err})"))
                headers, rows, note = table_rows(table, max_rows)
                part.append(("table", headers, rows, f"{table.title or name}{note}"))
        if len(part) == 1:
            part.append(("p", "No new attributes, properties or tables (the modifier changes the structure or its "
                              "display)."))
        blocks += part
    return blocks


def series_blocks(frames, attrs, max_rows):
    blocks = [("h2", "Time series")]
    names = [k for k, v in attrs.items() if k != "Frame" and np.issubdtype(np.asarray(v).dtype, np.number)
             and np.isfinite(np.asarray(v, float)).any()]
    if not names:
        return blocks + [("p", "No numeric attributes along the trajectory.")]
    x, x_label = np.asarray(frames, float), "Frame"
    for cand in names:
        if cand.lower().startswith("time"):
            x, x_label = np.asarray(attrs[cand], float), cand
            break
    blocks.append(("p", f"{len(frames)} frames evaluated (frames {int(frames[0])}–{int(frames[-1])})."))
    rows = []
    for n in names:
        y = np.asarray(attrs[n], float)
        g = y[np.isfinite(y)]
        rows.append([n, fmt(g.mean(), 5), fmt(g.std(), 5), fmt(g.min(), 5), fmt(g.max(), 5),
                     fmt(g[-1] - g[0], 4) if len(g) > 1 else ""])
    blocks.append(("table", ["Series", "Mean", "Std", "Min", "Max", "Last − first"], rows, "Statistics"))
    for n in names:
        y = np.asarray(attrs[n], float)
        if n == x_label or np.nanstd(y) == 0:          # constant series: in the statistics table only
            continue
        blocks.append(("figure", series_png(x, attrs[n], n, x_label), f"{n} along the trajectory"))
    return blocks


def compute_series(pipeline, modifiers, every, progress=None):
    """(frames, {attribute: values}) of the numeric attributes on every n-th frame (as the time series runner)."""
    frames = list(range(0, pipeline.n_frames, max(1, int(every))))
    rows = []
    for k, i in enumerate(frames):
        frame, _ = pipeline.evaluate(i, modifiers)
        rows.append({key: v for key, v in frame.attributes.items()
                     if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)})
        if progress is not None and progress(k + 1, len(frames)) is False:
            break
    frames = frames[:len(rows)]
    names = []
    for r in rows:
        names += [n for n in r if n not in names]
    return np.asarray(frames), {n: np.array([r.get(n, np.nan) for r in rows], float) for n in names}


def snapshot_pngs(viewport, pipeline, modifiers, frames, size, camera=None):
    """[(frame index, PNG bytes)] rendered off screen with the settings and camera of `viewport`."""
    import copy
    import tempfile
    from snow.gui.app.viewport import Viewport
    out = []
    view = Viewport(offscreen_size=size)
    try:
        view.set_settings(copy.deepcopy(viewport.settings))
        view.annotations = list(viewport.annotations)
        cam = viewport.plotter.camera
        with tempfile.TemporaryDirectory() as tmp:
            for i in frames:
                frame = pipeline.evaluate(i, modifiers)[0]
                view.show_frame(frame, reset_camera=False)
                c = view.plotter.camera
                c.position, c.focal_point, c.up = cam.position, cam.focal_point, cam.up
                c.view_angle, c.parallel_scale = cam.view_angle, cam.parallel_scale
                c.parallel_projection = cam.parallel_projection
                view._camera_initialized = True
                view.plotter.reset_camera_clipping_range()
                path = os.path.join(tmp, f"snap_{i}.png")
                view.screenshot(path, window_size=size)
                with open(path, "rb") as f:
                    out.append((i, f.read()))
    finally:
        view.close()
    return out


def panel_blocks(panels, keys):
    """panels: [(title, results path or None, [PNG bytes], [(headers, rows)])] of the results panels (collected by
    snow.gui.app.report_dialog.inspector_panels): their figures, tables and, for run folders, the methods (citation
    keys added to `keys`, the reference list of the report)."""
    blocks = [("h2", "Results panels")]
    for title, path, figures, tables in panels:
        blocks.append(("h3", title))
        if path:
            directory = os.path.dirname(os.path.abspath(path))
            blocks.append(("p", f"Results: {path}"))
            try:
                text, run_keys = citations.methods_text(citations.describe_run(directory))
                blocks.append(("p", _renumber(text, run_keys, keys)))
            except Exception:
                pass
        for k, png in enumerate(figures, 1):
            blocks.append(("figure", png, f"{title}, figure {k}"))
        for k, (headers, rows) in enumerate(tables, 1):
            blocks.append(("table", headers, rows[:200], f"{title}, table {k}"
                           + (f" (200 of {len(rows)} rows)" if len(rows) > 200 else "")))
    return blocks


def _renumber(text, local_keys, keys):
    """Replace the [n] markers of a methods paragraph (local numbering) by the numbers in the report's list."""
    import re
    for key in local_keys:
        if key not in keys:
            keys.append(key)

    def sub(m):
        nums = [int(x) for x in m.group(1).split(",")]
        return "[" + ", ".join(str(keys.index(local_keys[n - 1]) + 1) for n in nums) + "]"

    return re.sub(r"\[(\d+(?:,\s*\d+)*)\]", sub, text)


def collect_blocks(window, options: ReportOptions, progress=None, panels=()):
    """All the blocks of the report of the session in `window` (snow.gui.app.main_window.MainWindow).

    panels: the results panels of the data inspector, as panel_blocks takes them (the "panels" section).
    progress(text) is called between the sections (to keep a progress dialog alive)."""
    def step(text):
        if progress is not None:
            progress(text)

    pipeline = window.pipeline
    if pipeline.source is None:
        raise RuntimeError("No data loaded")
    sections = set(options.sections)
    modifiers = pipeline.snapshot()
    index = int(getattr(window, "current_frame_index", 0))
    step("Evaluating the pipeline")
    output, statuses, steps = pipeline.evaluate(index, modifiers, intermediate=True)
    blocks = []
    info = [("Generated", time.strftime("%Y-%m-%d %H:%M")), ("Current frame", f"{index} of {pipeline.n_frames}")]
    if options.author:
        info.insert(0, ("Author", options.author))
    blocks.append(("kv", info))
    keys = modifier_citations(modifiers)
    if "methods" in sections:
        text = options.methods or citations.methods_text(methods_items(pipeline, modifiers))[0]
        blocks += [("h2", "Methods"), ("p", text)]
        for key in citations.methods_text(methods_items(pipeline, modifiers))[1]:
            if key not in keys:
                keys.append(key)
    if "source" in sections:
        blocks += source_blocks(pipeline, steps[0], output)
    if "snapshots" in sections:
        step("Rendering the snapshots")
        frames = options.snapshot_frames or [index]
        frames = [min(max(0, int(i)), pipeline.n_frames - 1) for i in frames]
        try:
            shots = snapshot_pngs(window.viewport, pipeline, modifiers, frames, tuple(options.snapshot_size))
            blocks.append(("h2", "Snapshots"))
            for i, png in shots:
                blocks.append(("figure", png, f"Frame {i}" + (" (current)" if i == index else "")))
        except Exception as err:
            blocks += [("h2", "Snapshots"), ("p", f"Snapshots not available: {err}")]
    if "pipeline" in sections:
        blocks += pipeline_blocks(modifiers, statuses)
    if "outputs" in sections and modifiers:
        step("Collecting the outputs of the modifiers")
        blocks += output_blocks(modifiers, steps, sections, options.max_table_rows)
    if "series" in sections and pipeline.n_frames > 1:
        series = getattr(getattr(window, "inspector", None), "_time_series", None)
        if series is None and options.series_every:
            step("Computing the time series")
            series = compute_series(pipeline, modifiers, options.series_every)
        if series is not None:
            blocks += series_blocks(series[0], series[1], options.max_table_rows)
        else:
            blocks += [("h2", "Time series"), ("p", "Not computed (Data inspector → Trajectory → Compute, or set "
                                                    "'compute every n-th frame' in the report options).")]
    if "panels" in sections and panels:
        blocks += panel_blocks(panels, keys)
    if "references" in sections:
        blocks += [("h2", "References"), ("refs", keys)]
    return blocks, keys


# ---------------------------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------------------------

STYLE = ("body{font-family:sans-serif;max-width:960px;margin:2em auto;line-height:1.45;color:#222;padding:0 1em}"
         "h1{border-bottom:2px solid #446;padding-bottom:0.2em}h2{margin-top:1.6em;color:#334}h3{color:#445}"
         "table{border-collapse:collapse;font-size:0.85em;margin:0.6em 0}"
         "td,th{border:1px solid #bbb;padding:2px 6px;text-align:right}th{background:#eee}"
         "table.kv td{text-align:left}table.kv td:first-child{font-weight:bold;background:#f6f6f6}"
         "figure{margin:1em 0}figcaption{font-style:italic;font-size:0.9em}img{max-width:100%}"
         "pre{background:#f4f4f4;padding:0.5em;overflow-x:auto}")


def report_html(title, blocks):
    esc = html.escape
    parts = ["<!doctype html><html><head><meta charset='utf-8'><title>" + esc(title) + "</title>",
             f"<style>{STYLE}</style></head><body>", f"<h1>{esc(title)}</h1>"]
    n_fig = n_tab = 0
    for block in blocks:
        kind = block[0]
        if kind in ("h1", "h2", "h3"):
            parts.append(f"<{kind}>{esc(block[1])}</{kind}>")
        elif kind == "p":
            parts.append(f"<p>{esc(block[1])}</p>")
        elif kind == "pre":
            parts.append(f"<pre>{esc(block[1])}</pre>")
        elif kind == "kv":
            parts.append("<table class='kv'>" + "".join(f"<tr><td>{esc(str(k))}</td><td>{esc(str(v))}</td></tr>"
                                                        for k, v in block[1]) + "</table>")
        elif kind == "table":
            _, headers, rows, caption = block
            n_tab += 1
            parts.append(f"<p><i>Table {n_tab}. {esc(caption)}</i></p><table><tr>"
                         + "".join(f"<th>{esc(str(h))}</th>" for h in headers) + "</tr>"
                         + "".join("<tr>" + "".join(f"<td>{esc(str(v))}</td>" for v in row) + "</tr>"
                                   for row in rows) + "</table>")
        elif kind == "figure":
            _, png, caption = block
            n_fig += 1
            src = "data:image/png;base64," + base64.b64encode(png).decode()
            parts.append(f"<figure><img src='{src}' style='max-width:720px'><figcaption>Figure {n_fig}. "
                         f"{esc(caption)}</figcaption></figure>")
        elif kind == "refs":
            parts.append("<ol>" + "".join(f"<li>{esc(citations.reference_text(k))}</li>" for k in block[1])
                         + "</ol>")
    parts.append("</body></html>")
    return "\n".join(parts)


def write_report_html(path, title, blocks):
    with open(path, "w", encoding="utf-8") as f:
        f.write(report_html(title, blocks))
    return path


class _PdfLayout:
    """Top-to-bottom layout of text, tables and images on A4 matplotlib pages."""

    A4 = (8.27, 11.69)
    LEFT, RIGHT, TOP, BOTTOM = 0.08, 0.92, 0.95, 0.05

    def __init__(self, pdf):
        self.pdf, self.fig, self.y, self.page = pdf, None, 0.0, 0

    def new_page(self):
        from matplotlib.figure import Figure
        if self.fig is not None:
            self.finish_page()
        self.fig = Figure(figsize=self.A4)
        self.page += 1
        self.y = self.TOP

    def finish_page(self):
        self.fig.text(0.5, 0.025, str(self.page), ha="center", fontsize=7, color="#777")
        self.pdf.savefig(self.fig)
        self.fig = None

    def need(self, height):
        if self.fig is None or self.y - height < self.BOTTOM:
            self.new_page()

    def text(self, text, size=9.5, bold=False, italic=False, wrap=105, color="black", gap=0.006, family=None):
        import textwrap
        step = size * 1.45 / 72 / self.A4[1]
        for para in str(text).split("\n"):
            for line in textwrap.wrap(para, wrap) or [""]:
                self.need(step)
                self.fig.text(self.LEFT, self.y, line, fontsize=size, fontweight="bold" if bold else "normal",
                              style="italic" if italic else "normal", va="top", color=color, family=family)
                self.y -= step
        self.y -= gap

    def image(self, png, caption):
        import matplotlib.image as mpimg
        img = mpimg.imread(io.BytesIO(png), format="png")
        h, w = img.shape[:2]
        width = 0.75 * (self.RIGHT - self.LEFT)
        height = width * (h / w) * self.A4[0] / self.A4[1]
        max_h = 0.36
        if height > max_h:
            width, height = width * max_h / height, max_h
        self.need(height + 0.03)
        x0 = self.LEFT + 0.5 * (self.RIGHT - self.LEFT - width)
        ax = self.fig.add_axes([x0, self.y - height, width, height])
        ax.imshow(img)
        ax.set_axis_off()
        self.y -= height + 0.008
        self.text(caption, 8, italic=True, gap=0.012)

    def table(self, headers, rows, caption, kv=False):
        row_h = 0.0165
        start = 0
        rows = [[str(v) for v in r] for r in rows] or [[""] * len(headers)]
        while start < len(rows):
            self.need(row_h * 3 + 0.02)
            fit = max(1, int((self.y - self.BOTTOM - 0.02) / row_h) - (0 if kv else 1))
            chunk = rows[start:start + fit]
            if caption:
                self.text(caption + (" (continued)" if start else ""), 8, italic=True, gap=0.002)
            height = row_h * (len(chunk) + (0 if kv else 1))
            ax = self.fig.add_axes([self.LEFT, self.y - height, self.RIGHT - self.LEFT, height])
            ax.set_axis_off()
            ncol = max(len(headers), max(len(r) for r in chunk))
            cells = [r + [""] * (ncol - len(r)) for r in chunk]
            cells = [[v if len(v) <= 70 else v[:67] + "…" for v in r] for r in cells]
            widths = None
            if kv:
                widths = [0.32, 0.68]
            tab = ax.table(cellText=cells, colLabels=None if kv else headers, loc="upper center",
                           cellLoc="left" if kv else "right", bbox=[0, 0, 1, 1], colWidths=widths)
            tab.auto_set_font_size(False)
            tab.set_fontsize(6.5 if ncol > 6 else 7.5)
            for (r, c), cell in tab.get_celld().items():
                cell.set_linewidth(0.3)
                if (not kv and r == 0) or (kv and c == 0):
                    cell.set_facecolor("#eeeeee")
            self.y -= height + 0.012
            start += len(chunk)


def write_report_pdf(path, title, blocks):
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(path) as pdf:
        lay = _PdfLayout(pdf)
        lay.new_page()
        lay.text(title, 17, bold=True, wrap=60, gap=0.015)
        n_fig = n_tab = 0
        for block in blocks:
            kind = block[0]
            if kind == "h1":
                lay.text(block[1], 15, bold=True, wrap=65, gap=0.01)
            elif kind == "h2":
                lay.need(0.2)
                lay.y -= 0.01
                lay.text(block[1], 13, bold=True, wrap=75, color="#223", gap=0.008)
            elif kind == "h3":
                lay.need(0.12)
                lay.text(block[1], 10.5, bold=True, wrap=90, color="#334", gap=0.004)
            elif kind == "p":
                lay.text(block[1], 9, wrap=110)
            elif kind == "pre":
                lay.text(block[1], 7.5, wrap=120, family="monospace")
            elif kind == "kv":
                lay.table(["", ""], [[str(k), str(v)] for k, v in block[1]], "", kv=True)
            elif kind == "table":
                n_tab += 1
                _, headers, rows, caption = block
                lay.table([str(h) for h in headers], rows, f"Table {n_tab}. {caption}")
            elif kind == "figure":
                n_fig += 1
                lay.image(block[1], f"Figure {n_fig}. {block[2]}")
            elif kind == "refs":
                for k, key in enumerate(block[1], 1):
                    lay.text(f"[{k}] {citations.reference_text(key)}", 8, wrap=120, gap=0.002)
        if lay.fig is not None:
            lay.finish_page()
    return path


def bibtex(keys):
    return citations.bibtex(keys)
