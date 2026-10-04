"""Batch processing: apply a saved pipeline to many files and collect the global attributes of every processed
frame into one table (CSV). Independent of Qt; files can be processed in parallel processes."""

import csv
import fnmatch
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

STRUCTURE_PATTERNS = ["*.xyz", "*.extxyz", "*.cif", "*.dump", "*.lammpstrj", "*.data", "*.lmp", "*.pwo", "*.vasp",
                      "POSCAR*", "CONTCAR*", "*.pdb"]


def collect_files(paths, patterns=None, recursive=True):
    """Files given directly plus the files of the folders matching `patterns` (sorted, without duplicates)."""
    patterns = patterns or STRUCTURE_PATTERNS
    out = []
    for p in paths:
        if os.path.isdir(p):
            walker = os.walk(p) if recursive else [(p, [], os.listdir(p))]
            for root, _dirs, names in walker:
                for n in sorted(names):
                    if any(fnmatch.fnmatch(n, pat) for pat in patterns) and not n.endswith(".ref.json"):
                        out.append(os.path.join(root, n))
        elif os.path.isfile(p):
            out.append(p)
    seen, unique = set(), []
    for f in out:
        a = os.path.abspath(f)
        if a not in seen:
            seen.add(a)
            unique.append(a)
    return unique


def frame_indices(n_frames, which="last", every=1):
    if n_frames <= 0:
        return []
    if which == "first":
        return [0]
    if which == "last":
        return [n_frames - 1]
    return list(range(0, n_frames, max(1, int(every))))


def _scalar(value):
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    if isinstance(value, str):
        return value
    return None


def process_file(path, pipeline_dict, which="last", every=1, export_dir=None):
    """Rows (dict of attributes, with 'File', 'Frame', 'Errors') of one file evaluated with the pipeline."""
    from snow.gui.core import modifiers
    del modifiers                        # imported to register the modifiers in a worker process
    from snow.gui.core.io import open_source, write_frame_xyz
    from snow.gui.core.pipeline import Pipeline
    rows = []
    t0 = time.perf_counter()
    try:
        source = open_source(path)
    except Exception as err:
        return [{"File": path, "Frame": -1, "Errors": f"cannot read: {type(err).__name__}: {err}"}]
    pipeline = Pipeline(source, Pipeline.from_dict(pipeline_dict, load_source=False).modifiers)
    for i in frame_indices(source.n_frames, which, every):
        try:
            frame, statuses = pipeline.evaluate(i)
        except Exception as err:
            rows.append({"File": path, "Frame": i, "Errors": f"{type(err).__name__}: {err}"})
            continue
        row = {"File": path, "Frame": i}
        for k, v in frame.attributes.items():
            v = _scalar(v)
            if v is not None:
                row[k] = v
        errors = [f"{m.title}: {s.message}" for m, s in zip(pipeline.modifiers, statuses) if not s.ok]
        row["Errors"] = "; ".join(errors)
        rows.append(row)
        if export_dir:
            name = os.path.splitext(os.path.basename(path))[0]
            write_frame_xyz(os.path.join(export_dir, f"{name}_processed.xyz"), frame,
                            mode="w" if i == frame_indices(source.n_frames, which, every)[0] else "a")
    for r in rows:
        r["Seconds"] = time.perf_counter() - t0
    return rows


def columns(rows):
    """Column order: File, Frame, the attributes in order of appearance, Errors last."""
    cols = ["File", "Frame"]
    for r in rows:
        for k in r:
            if k not in cols and k not in ("Errors", "Seconds"):
                cols.append(k)
    return cols + ["Seconds", "Errors"]


def write_csv(path, rows):
    cols = columns(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})


def run_batch(files, pipeline_dict, which="last", every=1, workers=1, export_dir=None, progress=None,
              cancelled=None):
    """Process the files (in `workers` processes if > 1). progress(done, total, path, rows) after every file;
    cancelled() -> True stops between files. Returns the rows in the order of the files."""
    results = {}
    if export_dir:
        os.makedirs(export_dir, exist_ok=True)
    if workers <= 1:
        for k, path in enumerate(files):
            if cancelled is not None and cancelled():
                break
            results[path] = process_file(path, pipeline_dict, which, every, export_dir)
            if progress:
                progress(k + 1, len(files), path, results[path])
    else:
        import multiprocessing
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(process_file, path, pipeline_dict, which, every, export_dir): path
                       for path in files}
            for k, fut in enumerate(as_completed(futures)):
                path = futures[fut]
                try:
                    results[path] = fut.result()
                except Exception as err:
                    results[path] = [{"File": path, "Frame": -1, "Errors": f"{type(err).__name__}: {err}"}]
                if progress:
                    progress(k + 1, len(files), path, results[path])
                if cancelled is not None and cancelled():
                    for f in futures:
                        f.cancel()
                    break
    return [r for path in files if path in results for r in results[path]]
