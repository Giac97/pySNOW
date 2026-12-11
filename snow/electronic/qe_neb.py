"""Nudged elastic band with Quantum ESPRESSO (neb.x): input from pw.x inputs of the end points (and optional
intermediate images), the band followed while it is optimized (prefix.xyz, neb.out), and the results in the format
of the ASE NEB task (neb.json + neb_band.extxyz, shown by snow.gui.app.results_panel.NebPanel)."""

import json
import os
import re

import numpy as np

from snow.electronic.workflow import read_text

PATH_DEFAULTS = {"num_of_images": 7, "nstep_path": 100, "opt_scheme": "broyden", "CI_scheme": "auto",
                 "path_thr": 0.05, "k_max": 0.3, "k_min": 0.2, "ds": 1.0}


def _positions_block(text):
    m = re.search(r"ATOMIC_POSITIONS[^\n]*\n(?:[ \t]*[A-Za-z][A-Za-z0-9_]*(?:[ \t]+[-+\d.eE]+){3}[^\n]*\n)+", text)
    if not m:
        raise ValueError("No ATOMIC_POSITIONS in the pw.x input")
    return m.group(0)


def neb_input(pw_texts, settings=None):
    """neb.x input from the pw.x inputs of the images (first, [intermediate...], last): the namelists, species,
    cell and k-points of the first one, the positions of all."""
    if len(pw_texts) < 2:
        raise ValueError("The first and the last image are needed")
    s = dict(PATH_DEFAULTS, **(settings or {}))
    first = pw_texts[0]
    blocks = [_positions_block(t) for t in pw_texts]
    n_atoms = [len(b.strip().splitlines()) - 1 for b in blocks]
    if len(set(n_atoms)) > 1:
        raise ValueError(f"The images have different numbers of atoms: {n_atoms}")
    engine = first.replace(blocks[0], "")
    engine = re.sub(r"(?m)^\s*calculation\s*=.*\n", "", engine)
    # positions go between the species and the k-points
    k = engine.find("K_POINTS")
    parts = ["BEGIN_POSITIONS", "FIRST_IMAGE", blocks[0].rstrip()]
    for b in blocks[1:-1]:
        parts += ["INTERMEDIATE_IMAGE", b.rstrip()]
    parts += ["LAST_IMAGE", blocks[-1].rstrip(), "END_POSITIONS", ""]
    engine = engine[:k] + "\n".join(parts) + "\n" + engine[k:]
    path = ["&PATH", "  string_method = 'neb'"] + [
        f"  {key} = {value!r}" if isinstance(value, str) else f"  {key} = {value:g}" for key, value in s.items()]
    return "\n".join(["BEGIN", "BEGIN_PATH_INPUT"] + path + ["/", "END_PATH_INPUT", "BEGIN_ENGINE_INPUT",
                                                             engine.strip(), "END_ENGINE_INPUT", "END"]) + "\n"


def iterations(neb_out):
    """[(activation energy forward, backward, [image energies], [errors])] per neb.x iteration."""
    out = []
    for block in re.split(r"-{5,} iteration\s+\d+\s+-{5,}", neb_out)[1:]:
        fwd = re.search(r"activation energy \(->\)\s*=\s*([-\d.]+)", block)
        bwd = re.search(r"activation energy \(<-\)\s*=\s*([-\d.]+)", block)
        rows = re.findall(r"^\s*\d+\s+([-\d.]+)\s+([-\d.]+)\s+([TF])\s*$", block, re.M)
        if rows:          # errors of the moving images only (frozen end points keep their forces)
            out.append((float(fwd.group(1)) if fwd else None, float(bwd.group(1)) if bwd else None,
                        [float(e) for e, _, _ in rows], [float(x) for _, x, f in rows if f == "F"] or [0.0]))
    return out


def read_images(xyz_path):
    """[(elements, positions)] of the images in prefix.xyz (the latest band)."""
    text = read_text(xyz_path).splitlines()
    images, i = [], 0
    while i < len(text):
        if not text[i].strip():
            i += 1
            continue
        try:
            n = int(text[i].split()[0])
        except ValueError:
            break
        rows = [ln.split() for ln in text[i + 2:i + 2 + n]]
        if len(rows) < n:
            break
        images.append(([r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])))
        i += 2 + n
    return images


def read_neb_run(xyz_path, cell=None):
    """RunOutput of the band (one step per image, energies of the last iteration) for the live view."""
    from snow.gui.core.run_output import RunOutput, RunStep
    directory = os.path.dirname(xyz_path)
    out = RunOutput(steps=[], code="neb.x", calculation="neb", scf_label="")
    its = iterations(read_text(os.path.join(directory, "neb.out")))
    energies = its[-1][2] if its else []
    for k, (elements, positions) in enumerate(read_images(xyz_path)):
        step = RunStep(elements=elements, positions=positions, cell=cell)
        if k < len(energies):
            step.energy = energies[k]
        out.steps.append(step)
    if "JOB DONE" in read_text(os.path.join(directory, "neb.out")):
        out.status = "done"
    return out


def neb_progress(directory):
    """Stages of a neb.x run: end points › band optimization (iteration n/nstep, largest error) › done."""
    text = read_text(os.path.join(directory, "neb.out"))
    nstep = re.search(r"nstep_path\s*=\s*(\d+)", read_text(os.path.join(directory, "neb.in")))
    nstep = int(nstep.group(1)) if nstep else None
    thr = re.search(r"path_thr\s*=\s*([\d.]+)", read_text(os.path.join(directory, "neb.in")))
    thr = float(thr.group(1)) if thr else 0.05
    its = iterations(text)
    finished = "JOB DONE" in text
    failed = "%%%%" in text and not finished
    ends_done = bool(its) or "tcpu" in text
    stages = [("End points", "done" if ends_done else ("error" if failed else "active"), "scf of the first and the "
               "last image"),
              ("Band", "done" if finished else ("pending" if not ends_done else "error" if failed else "active"),
               (f"iteration {len(its)}" + (f"/{nstep}" if nstep else "")
                + (f", largest error {max(its[-1][3]):.3f} eV/Å (converged below {thr:g})" if its else "")
                + (f", barrier {its[-1][0]:.3f} eV" if its and its[-1][0] is not None else "")) if its else ""),
              ("Done", "done" if finished else "pending", "")]
    plot, fraction = None, None
    if its:
        e = np.asarray(its[-1][2])
        plot = {"title": f"Energy profile (iteration {len(its)})", "x": list(range(1, len(e) + 1)),
                "y": (e - e[0]).tolist(), "ylabel": "E − E(first) (eV)", "target": None, "xlabel": "image"}
        errors = [max(it[3]) for it in its if it[3]]
        if errors and errors[0] > thr:     # progress of the largest error towards the threshold (log scale)
            fraction = min(0.99, max(0.0, np.log(errors[0] / max(errors[-1], 1e-12)) / np.log(errors[0] / thr)))
    files = [os.path.join(directory, n) for n in ("neb.out",)]
    return {"stages": stages, "plot": plot, "fraction": fraction, "eta": "", "finished": finished, "files": files}


def finish(directory, prefix, cell=None, pbc=(False, False, False)):
    """neb.json and neb_band.extxyz (the format of the ASE NEB task) from a finished neb.x run."""
    its = iterations(read_text(os.path.join(directory, "neb.out")))
    images = read_images(os.path.join(directory, f"{prefix}.xyz"))
    if not its or not images:
        return None
    e = np.asarray(its[-1][2])
    k = int(np.argmax(e))
    rel = e - e[0]
    results = {"pysnow_results": "neb", "energies": e.tolist(), "saddle_image": k,
               "barrier_forward": float(rel.max()), "barrier_backward": float(rel.max() - rel[-1]),
               "reaction_energy": float(rel[-1]), "code": "Quantum ESPRESSO (neb.x)", "iterations": len(its)}
    with open(os.path.join(directory, "neb.json"), "w") as f:
        json.dump(results, f, indent=1)
    lattice = ""
    if cell is not None:
        lattice = 'Lattice="' + " ".join(f"{x:.8f}" for x in np.asarray(cell).ravel()) + '" '
    with open(os.path.join(directory, "neb_band.extxyz"), "w") as f:
        for i, (elements, positions) in enumerate(images):
            f.write(f"{len(elements)}\n{lattice}Properties=species:S:1:pos:R:3 energy={e[i]:.8f} image={i} "
                    f'pbc="{" ".join("T" if p else "F" for p in pbc)}"\n')
            for el, p in zip(elements, positions):
                f.write(f"{el} {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}\n")
    return os.path.join(directory, "neb.json")


__all__ = ["neb_input", "iterations", "read_images", "read_neb_run", "neb_progress", "finish", "PATH_DEFAULTS"]
