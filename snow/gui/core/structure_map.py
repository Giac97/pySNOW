"""Structure map of the GUI: gathers the structures (frames of the open trajectory, extra files, or the atoms of
one frame), computes SOAP descriptors, a 2D embedding, clusters and a farthest-point sample, and stores the map
as a pySNOW results file ("pysnow_results": "structure_map").

`StructureMapLabels` is a modifier that brings the per-atom results of a map (cluster, map coordinates) back
onto the atoms of the frame they were computed on, so that they can be colored or selected in the viewport.
"""

import json
import os
import time

import numpy as np

from snow.gui.core import pseudos
from snow.gui.core.io import open_source, write_frame_xyz
from snow.gui.core.pipeline import Modifier, Param, register

STRUCTURE_EXTENSIONS = (".xyz", ".extxyz", ".cif", ".vasp", ".poscar", ".traj", ".pdb", ".data", ".lmp")

DEFAULTS = {
    "mode": "frames",            # 'frames' (one point per structure) or 'atoms' (one point per atom of a frame)
    "stride": 1,
    "first": 0,
    "last": -1,                  # -1 = last frame
    "use_pipeline": False,       # frames after the modifiers instead of the source frames
    "extra_paths": [],           # files or folders added to the map
    "frame": 0,                  # frame of the per-atom mode
    "backend": "auto",           # SOAP: 'auto', 'dscribe' or 'numpy'
    "r_cut": 5.0,
    "n_max": 6,
    "l_max": 4,
    "sigma": 0.5,
    "species": "",               # density species (empty = all)
    "center_species": "",        # centre species (empty = all)
    "periodic": True,
    "embedding": "PCA",
    "standardize": False,
    "perplexity": 30.0,
    "n_neighbors": 15,
    "min_dist": 0.1,
    "clustering": "k-means",
    "cluster_space": "descriptors",   # 'descriptors' (PCA-reduced SOAP) or 'map' (2D coordinates)
    "n_clusters": 0,             # 0 = automatic (silhouette)
    "max_clusters": 8,
    "eps": 0.0,                  # DBSCAN radius (0 = automatic)
    "min_samples": 5,
    "n_fps": 20,
}

DESCRIPTOR_KEYS = ("mode", "stride", "first", "last", "use_pipeline", "extra_paths", "frame", "backend", "r_cut",
                   "n_max", "l_max", "sigma", "species", "center_species", "periodic")


def _split(text):
    return [s for s in str(text or "").replace(",", " ").split() if s]


def descriptor_key(settings, source_path):
    return json.dumps([source_path] + [settings.get(k) for k in DESCRIPTOR_KEYS], default=str)


def expand_paths(paths):
    """Files of `paths`, folders expanded to the structure files they contain (sorted, not recursive)."""
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += [os.path.join(p, f) for f in sorted(os.listdir(p))
                    if f.lower().endswith(STRUCTURE_EXTENSIONS) and os.path.isfile(os.path.join(p, f))]
        elif os.path.isfile(p):
            out.append(p)
    return out


def _numeric_attributes(frame):
    return {k: float(v.real if isinstance(v, complex) else v) for k, v in frame.attributes.items()
            if isinstance(v, (int, float, np.number)) and not isinstance(v, bool)}


def _structure(frame, periodic):
    pbc = tuple(bool(p) for p in frame.pbc) if periodic and frame.box is not None else (False,) * 3
    return (frame.elements, frame.positions - np.asarray(frame.origin, float), frame.box if any(pbc) else None, pbc)


def gather(settings, pipeline=None, modifiers=None, progress=None, cancel=None):
    """Structures and point records of the map.

    Returns
    -------
    structures : list of (elements, positions, cell, pbc)
    points : list of dicts {'source': 'trajectory' | path, 'frame': int, 'atom': int (atoms mode), 'label': str,
             'attributes': {name: float}}
    """
    s = dict(DEFAULTS, **settings)
    structures, points = [], []

    def get(i):
        if s["use_pipeline"] and pipeline is not None:
            return pipeline.evaluate(i, modifiers, cancel_event=cancel)[0]
        return pipeline.source.get_frame(i)

    if s["mode"] == "atoms":
        if pipeline is None or pipeline.source is None:
            raise ValueError("Open a structure first")
        i = min(max(int(s["frame"]), 0), pipeline.n_frames - 1)
        frame = get(i)
        structures.append(_structure(frame, s["periodic"]))
        props = {k: np.asarray(v) for k, v in frame.properties.items()
                 if np.asarray(v).ndim == 1 and np.asarray(v).dtype.kind in "biuf"}
        for a in range(frame.n_atoms):
            attrs = {"Atom index": float(a)}
            attrs.update({k: float(v[a]) for k, v in props.items()})
            points.append({"source": "trajectory", "frame": i, "atom": a, "label": f"{frame.elements[a]} {a}",
                           "element": str(frame.elements[a]), "attributes": attrs})
        return structures, points

    jobs = []
    if pipeline is not None and pipeline.source is not None:
        n = pipeline.n_frames
        last = n - 1 if s["last"] < 0 else min(int(s["last"]), n - 1)
        jobs += [("trajectory", None, i) for i in range(max(int(s["first"]), 0), last + 1, max(int(s["stride"]), 1))]
    for path in expand_paths(s["extra_paths"]):
        try:
            src = open_source(path)
            jobs += [(path, src, i) for i in range(0, src.n_frames, max(int(s["stride"]), 1))]
        except Exception as err:  # unreadable files are skipped, reported in the points list
            points.append({"error": f"{os.path.basename(path)}: {type(err).__name__}: {err}"})
    errors = [p for p in points if "error" in p]
    points = []
    for k, (origin, src, i) in enumerate(jobs):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        frame = get(i) if src is None else src.get_frame(i)
        structures.append(_structure(frame, s["periodic"]))
        attrs = _numeric_attributes(frame)
        attrs["Frame"] = float(i)
        attrs["Number of atoms"] = float(frame.n_atoms)
        label = f"frame {i}" if src is None else f"{os.path.basename(origin)} [{i}]"
        points.append({"source": origin, "frame": i, "label": label, "formula": _formula(frame.elements),
                       "attributes": attrs})
        if progress is not None and k % 10 == 0:
            progress(k / max(len(jobs), 1))
    return structures, points + errors


def _formula(elements):
    names, counts = np.unique(np.asarray(elements).astype(str), return_counts=True)
    return "".join(f"{n}{c if c > 1 else ''}" for n, c in zip(names, counts))


def compute_descriptors(structures, settings, progress=None, cancel=None):
    from snow.descriptors.structure_map import structure_descriptors
    s = dict(DEFAULTS, **settings)
    species = _split(s["species"]) or None
    centers = _split(s["center_species"]) or None
    x = structure_descriptors(structures, r_cut=s["r_cut"], n_max=int(s["n_max"]), l_max=int(s["l_max"]),
                              sigma=s["sigma"], species=species, center_species=centers, backend=s["backend"],
                              average=s["mode"] != "atoms", progress=progress, cancel=cancel)
    if s["mode"] == "atoms":
        x = x[0]
    return np.asarray(x, float)


def analyse(x, settings, progress=None, cancel=None):
    """Embedding, clusters and farthest-point sample of the descriptors x: dict of arrays and info."""
    from snow.descriptors import structure_map as sm
    s = dict(DEFAULTS, **settings)
    y, info = sm.embed(x, s["embedding"], standardize_features=s["standardize"], perplexity=s["perplexity"],
                       n_neighbors=int(s["n_neighbors"]), min_dist=s["min_dist"], progress=progress, cancel=cancel)
    space = sm.reduced_space(x, 20, s["standardize"])
    cl_space = y if s["cluster_space"] == "map" else space
    labels, cinfo = sm.cluster(cl_space, s["clustering"], int(s["n_clusters"]), int(s["max_clusters"]), s["eps"],
                               int(s["min_samples"]))
    fps = sm.farthest_point_sampling(space, int(s["n_fps"]))
    return {"xy": np.asarray(y, float), "clusters": labels, "fps": fps, "embedding_info": info,
            "cluster_info": cinfo}


def run(settings, pipeline=None, modifiers=None, descriptors=None, status=None, cancel=None):
    """Whole computation (meant for a background thread). `descriptors` = (key, x, points) of a
    previous run, reused when the descriptor settings did not change. `status` is a dict updated with
    'text' and 'fraction'."""
    status = status if status is not None else {}
    source_path = pipeline.source.path if pipeline is not None and pipeline.source is not None else ""
    key = descriptor_key(settings, source_path)
    t0 = time.perf_counter()
    if descriptors is not None and descriptors[0] == key:
        _, x, points = descriptors
    else:
        status.update(text="Reading structures…", fraction=0.0)
        structures, points = gather(settings, pipeline, modifiers,
                                    progress=lambda f: status.update(fraction=0.2 * f), cancel=cancel)
        errors = [p["error"] for p in points if "error" in p]
        points = [p for p in points if "error" not in p]
        if not structures:
            raise ValueError("No structures to map" + (": " + "; ".join(errors) if errors else ""))
        status.update(text=f"SOAP of {len(structures)} structure(s)…", fraction=0.2)
        x = compute_descriptors(structures, settings, progress=lambda f: status.update(fraction=0.2 + 0.6 * f),
                                cancel=cancel)
        if errors:
            status["errors"] = errors
    status.update(text="Embedding and clustering…", fraction=0.8)
    result = analyse(x, settings, progress=lambda f: status.update(fraction=0.8 + 0.2 * f), cancel=cancel)
    result.update(points=points, settings=dict(DEFAULTS, **settings), source=source_path, n_features=x.shape[1],
                  seconds=time.perf_counter() - t0)
    return result, (key, x, points)


# --- persistence ---------------------------------------------------------------------------------------------

def to_json(result):
    """Results dict (JSON serializable) of a map."""
    from snow.descriptors.structure_map import available
    return {"pysnow_results": "structure_map", "source": result.get("source", ""),
            "settings": result["settings"], "xy": np.asarray(result["xy"]).tolist(),
            "clusters": np.asarray(result["clusters"]).tolist(), "fps": np.asarray(result["fps"]).tolist(),
            "points": result["points"], "embedding_info": result.get("embedding_info", {}),
            "cluster_info": result.get("cluster_info", {}), "n_features": result.get("n_features"),
            "packages": available()}


def save(path, result):
    with open(path, "w") as f:
        json.dump(to_json(result), f, default=float)


def from_json(data):
    result = dict(data)
    result["xy"] = np.asarray(data["xy"], float).reshape(-1, 2)
    result["clusters"] = np.asarray(data["clusters"], int)
    result["fps"] = np.asarray(data.get("fps", []), int)
    return result


def cache_dir():
    return pseudos.cache_dir("structure_map")


def write_atom_labels(result, path=None):
    """Per-atom results of an 'atoms' map as a JSON file read by `StructureMapLabels`; returns its path."""
    pts = result["points"]
    frame = int(pts[0]["frame"]) if pts else 0
    n = max((p["atom"] for p in pts), default=-1) + 1
    labels = -np.ones(n, int)
    xy = np.full((n, 2), np.nan)
    for k, p in enumerate(pts):
        labels[p["atom"]] = result["clusters"][k]
        xy[p["atom"]] = result["xy"][k]
    if path is None:
        import hashlib
        stamp = hashlib.md5(f"{result.get('source', '')}|{frame}|".encode() + labels.tobytes()).hexdigest()[:12]
        path = os.path.join(cache_dir(), f"atoms_{stamp}.json")
    with open(path, "w") as f:
        json.dump({"source": result.get("source", ""), "frame": frame, "n_atoms": n, "cluster": labels.tolist(),
                   "map_x": xy[:, 0].tolist(), "map_y": xy[:, 1].tolist()}, f)
    return path


def export_frames(path, points, pipeline=None, modifiers=None, use_pipeline=False):
    """Write the structures of the given map points to a multi-frame extended XYZ file; returns the count."""
    sources = {}
    n = 0
    with open(path, "w"):
        pass
    for p in points:
        if p["source"] == "trajectory":
            if pipeline is None or pipeline.source is None:
                continue
            frame = pipeline.evaluate(p["frame"], modifiers)[0] if use_pipeline else \
                pipeline.source.get_frame(p["frame"])
        else:
            if p["source"] not in sources:
                sources[p["source"]] = open_source(p["source"])
            frame = sources[p["source"]].get_frame(p["frame"])
        write_frame_xyz(path, frame, mode="a")
        n += 1
    return n


# --- modifier -------------------------------------------------------------------------------------------------

_LABELS_CACHE = {}


def _read_labels(path):
    """Parsed labels file, cached while the file is unchanged (the modifier runs on every frame)."""
    stat = os.stat(path)
    key = (os.path.abspath(path), stat.st_mtime_ns, stat.st_size)
    data = _LABELS_CACHE.get(key)
    if data is None:
        with open(path) as f:
            data = json.load(f)
        _LABELS_CACHE.clear()
        _LABELS_CACHE[key] = data
    return data


@register
class StructureMapLabels(Modifier):
    label = "Structure map labels"
    category = "Structure"
    description = ("Per-atom results of a structure map (Tools ▸ Structure map, per-atom environments): the cluster "
                   "of every atom ('Map cluster', -1 = noise) and its map coordinates ('Map X', 'Map Y'), on the "
                   "frame the map was computed on. Optionally colors the atoms by cluster.")
    params = [
        Param("file", "Labels file", "file", "", tooltip="JSON written by the structure map panel"),
        Param("all_frames", "Apply to all frames (same number of atoms)", "bool", False),
        Param("color", "Color by cluster", "bool", True),
    ]

    def apply(self, frame, ctx):
        path = self["file"]
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Labels file not found: {path}")
        data = _read_labels(path)
        if not self["all_frames"] and ctx.frame_index != data["frame"]:
            ctx.warn(f"Labels computed on frame {data['frame']}: not applied to frame {ctx.frame_index}")
            return frame
        if data["n_atoms"] != frame.n_atoms:
            raise ValueError(f"The map has {data['n_atoms']} atoms, the frame {frame.n_atoms}")
        out = frame.copy()
        labels = np.asarray(data["cluster"], int)
        out.properties["Map cluster"] = labels
        out.properties["Map X"] = np.asarray(data["map_x"], float)
        out.properties["Map Y"] = np.asarray(data["map_y"], float)
        k = int(labels.max() + 1) if len(labels) else 0
        out.attributes["Map clusters"] = k
        for c in range(k):
            out.attributes[f"Map cluster {c} (%)"] = 100.0 * float(np.mean(labels == c))
        if self["color"]:
            out.properties["Color"] = cluster_colors(labels)
        return out


def cluster_colors(labels):
    """RGB (0-1) per label, tab10/tab20 colors, grey for noise (-1)."""
    from matplotlib import colormaps
    labels = np.asarray(labels, int)
    k = int(labels.max() + 1) if len(labels) else 0
    cmap = colormaps["tab10" if k <= 10 else "tab20"]
    rgb = np.array([cmap(int(c) % cmap.N)[:3] if c >= 0 else (0.6, 0.6, 0.6) for c in labels], float)
    return rgb.reshape(-1, 3)


__all__ = ["DEFAULTS", "gather", "compute_descriptors", "analyse", "run", "save", "to_json", "from_json",
           "write_atom_labels", "export_frames", "StructureMapLabels", "cluster_colors"]
