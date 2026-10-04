"""Export of a pySNOW session (data file + pipeline + current frame) as a Jupyter notebook that recomputes the
analysis with the pipeline core of pySNOW (no GUI needed) and plots its tables, the structure and the time series,
followed by the equivalent standalone script."""

import json
import time


def _code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def _md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def session_notebook(pipeline, frame_index=0, title="pySNOW analysis"):
    """Notebook (nbformat 4 dict) reproducing the analysis of `pipeline` (snow.gui.core.Pipeline)."""
    data = pipeline.to_dict()
    source = data.get("source") or {}
    mods = [m for m in data.get("modifiers", []) if m.get("enabled", True)]
    steps = "\n".join(f"{k + 1}. {m.get('title') or m['type']}" for k, m in enumerate(mods)) or "(no modifiers)"
    cells = [
        _md(f"""# {title}

Exported from the pySNOW GUI on {time.strftime('%Y-%m-%d %H:%M')}.

* data: `{source.get('path', '(none)')}` ({source.get('format', '?')})
* frame shown in the GUI: {frame_index}

Pipeline:

{steps}
"""),
        _code("""import json
import numpy as np
import matplotlib.pyplot as plt
from snow.gui.core import Pipeline
import snow.gui.core.modifiers  # registers the modifiers
"""),
        _md("The pipeline of the session (data file and modifiers with their parameters):"),
        _code(f"""PIPELINE = json.loads(r'''{json.dumps(data, indent=1, default=str)}''')
pipeline = Pipeline.from_dict(PIPELINE)
print(pipeline.n_frames, "frame(s)")
"""),
        _md("## Evaluate a frame"),
        _code(f"""FRAME = {int(frame_index)}
frame, statuses = pipeline.evaluate(FRAME)
for mod, status in zip(pipeline.modifiers, statuses):
    print(f"{{mod.title:40s}} {{'ok' if status.ok else 'ERROR: ' + status.message}}  ({{status.seconds:.3f}} s)")
print()
for name, value in frame.attributes.items():
    print(f"{{name:40s}} {{value}}")
"""),
        _md("Per-atom properties (first rows):"),
        _code("""try:
    import pandas as pd
    columns = {"element": frame.elements, "x": frame.positions[:, 0], "y": frame.positions[:, 1],
               "z": frame.positions[:, 2]}
    for name, values in frame.properties.items():
        values = np.asarray(values)
        if values.ndim == 1:
            columns[name] = values
    display(pd.DataFrame(columns).head(20))
except ImportError:
    print(list(frame.properties))
"""),
        _md("## Data tables"),
        _code("""for name, table in frame.tables.items():
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for label, y in table.columns.items():
        if table.plot_kind == "bar":
            ax.bar(np.asarray(table.x, float), np.asarray(y, float), label=label, alpha=0.7)
        elif table.plot_kind == "scatter":
            ax.plot(table.x, y, "o", ms=3, label=label)
        else:
            ax.plot(table.x, y, label=label)
    ax.set_xlabel(table.x_label)
    ax.set_ylabel(table.y_label)
    ax.set_title(name)
    if len(table.columns) > 1:
        ax.legend(fontsize=8)
    plt.show()
"""),
        _md("## Structure"),
        _code("""from snow.gui.core.elements import element_colors
colors = np.asarray(frame.properties["Color"], float) if "Color" in frame.properties else \\
    np.asarray(element_colors(frame.elements), float)
fig = plt.figure(figsize=(5, 5))
ax = fig.add_subplot(projection="3d")
p = frame.positions
ax.scatter(p[:, 0], p[:, 1], p[:, 2], c=colors, s=60, depthshade=True, edgecolors="k", linewidths=0.2)
ax.set_box_aspect(np.ptp(p, axis=0) + 1e-6)
ax.set_axis_off()
plt.show()
"""),
        _md("## Time series (every frame)"),
        _code("""rows = []
for i in range(pipeline.n_frames):
    f, _ = pipeline.evaluate(i)
    rows.append({k: v for k, v in f.attributes.items() if isinstance(v, (int, float, np.number))})
if len(rows) > 1:
    names = [n for n in rows[0] if n not in ("Frame", "Number of atoms")][:6]
    fig, axes = plt.subplots(len(names), 1, figsize=(6, 1.8 * len(names)), sharex=True, squeeze=False)
    for ax, name in zip(axes[:, 0], names):
        ax.plot([r.get(name, np.nan) for r in rows])
        ax.set_ylabel(name, fontsize=8)
    axes[-1, 0].set_xlabel("Frame")
    plt.show()
else:
    print("A single frame: no time series")
"""),
        _md("## Standalone script\n\nThe same analysis with the pySNOW library functions only (no GUI core):"),
        _code("# Equivalent standalone script (uncomment the last line to run it)\nSCRIPT = r'''\n"
              + pipeline.to_script().replace("'''", '"""') + "\n'''\n# exec(SCRIPT)\n"),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def write_notebook(path, pipeline, frame_index=0, title="pySNOW analysis"):
    with open(path, "w") as f:
        json.dump(session_notebook(pipeline, frame_index, title), f, indent=1)
    return path
