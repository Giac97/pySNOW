"""Atomic charges from an electron density on a grid:

* Bader (QTAIM)  every grid point belongs to the density maximum reached by steepest ascent; every maximum to its
                 nearest atom. The `bader` program of the Henkelman group is used when it is found (faster, with
                 the edge refinement); otherwise a numpy implementation of the same near-grid method (Tang,
                 Sanville & Henkelman 2009, all paths advanced together) or of the on-grid method (Henkelman,
                 Arnaldsson & Jónsson, Comput. Mater. Sci. 36, 354 (2006); pointer jumping), for grids up to
                 ~200³.
* DDEC6          with the chargemol program (Manz & Gabaldon Limas), when it is found.

The partition can use a reference density (e.g. the all-electron density with the core, whose maxima sit on the
nuclei) while the charge is integrated from another one (the valence density): charge = Z_valence − population.
"""

import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from snow.electronic.bonding import valence_charges

BOHR = 0.529177210903

# --------------------------------------------------------------------------------------------
# Bader partition with numpy
# --------------------------------------------------------------------------------------------

_OFFSETS = [(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)]


def _shifted(data, d, periodic, fill):
    """data[i + d] (rolled on periodic axes, `fill` beyond the edges of the others)."""
    out = np.roll(data, shift=[-x for x in d], axis=(0, 1, 2))
    for axis, (step, per) in enumerate(zip(d, periodic)):
        if step and not per:
            index = [slice(None)] * 3
            index[axis] = slice(-1, None) if step > 0 else slice(0, 1)
            out[tuple(index)] = fill
    return out


def _ongrid_pointers(rho, steps, periodic):
    """Flat index of the neighbour (26 of them) with the largest positive density gradient (ρ_neighbour − ρ) /
    distance of every grid point, itself at a maximum."""
    shape = rho.shape
    flat_index = np.arange(rho.size).reshape(shape)
    best = np.zeros(shape)
    pointer = flat_index.copy()
    for d in _OFFSETS:
        length = float(np.linalg.norm(np.dot(d, steps)))
        grad = (_shifted(rho, d, periodic, -np.inf) - rho) / length
        better = grad > best
        if better.any():
            best[better] = grad[better]
            pointer[better] = _shifted(flat_index, d, periodic, 0)[better]
    return pointer.ravel()


def _near_grid(rho, steps, periodic, ongrid):
    """Maximum reached by every grid point with the near-grid steepest ascent (Tang, Sanville & Henkelman, J. Phys.:
    Condens. Matter 21, 084204 (2009)): steps along the density gradient rounded to the grid, the rounding error
    carried along the path and corrected when it exceeds half a grid step (no lattice bias of the on-grid
    method). All the paths advance together (vectorized); a step that does not climb falls back to the on-grid
    neighbour. The edge refinement of the bader program is left out."""
    shape = np.array(rho.shape)
    flat = rho.ravel()
    # density gradient in grid-index units, then the direction of steepest ascent in index units (metric of the
    # possibly non-orthogonal grid), scaled to at most one grid step per axis
    g = np.empty(rho.shape + (3,))
    for axis in range(3):
        if periodic[axis]:
            g[..., axis] = 0.5 * (np.roll(rho, -1, axis) - np.roll(rho, 1, axis))
        else:
            g[..., axis] = np.gradient(rho, axis=axis)
    direction = g @ np.linalg.inv(steps @ steps.T)
    norm = np.abs(direction).max(axis=-1, keepdims=True)
    direction = np.where(norm > 0, direction / np.where(norm > 0, norm, 1.0), 0.0).reshape(-1, 3)
    direction = direction.astype(np.float32)
    is_max = ongrid == np.arange(flat.size)
    current = np.arange(flat.size)
    position = np.stack(np.unravel_index(current, rho.shape), axis=1)
    error = np.zeros((flat.size, 3), np.float32)
    active = np.flatnonzero(~is_max)
    for _ in range(int(4 * shape.sum()) + 10):
        if not len(active):
            break
        here = current[active]
        step = direction[here]
        rounded = np.rint(step)
        err = error[active] + (step - rounded)
        correction = np.rint(err)
        err -= correction
        pos = position[active] + (rounded + correction).astype(np.int64)
        for axis in range(3):
            pos[:, axis] = pos[:, axis] % shape[axis] if periodic[axis] else np.clip(pos[:, axis], 0,
                                                                                      shape[axis] - 1)
        nxt = np.ravel_multi_index(pos.T, rho.shape)
        uphill = flat[nxt] > flat[here]
        fallback = ~uphill
        nxt[fallback] = ongrid[here[fallback]]
        err[fallback] = 0.0
        pos[fallback] = np.stack(np.unravel_index(nxt[fallback], rho.shape), axis=1)
        current[active], position[active], error[active] = nxt, pos, err
        active = active[~is_max[nxt]]
    if len(active):               # paths still climbing (should not happen): the on-grid result
        current[active] = _jump(ongrid)[current[active]]
    return current


def _jump(pointer):
    """Pointer jumping: the end of every chain of pointers (log2 of the longest path iterations)."""
    for _ in range(64):
        nxt = pointer[pointer]
        if np.array_equal(nxt, pointer):
            break
        pointer = nxt
    return pointer


def bader_basins(reference, steps, periodic=(True, True, True), method="near-grid"):
    """(basin (n0, n1, n2) int: index of the maximum each point climbs to, maxima: flat indices of the maxima).

    on-grid: every point points to its steepest uphill neighbour, or to itself at a maximum (Henkelman et al.
    2006), followed by pointer jumping; near-grid: the paths follow the true gradient direction (Tang et al.
    2009), less dependent on the grid orientation (the default, as in the bader program)."""
    rho = np.asarray(reference, float)
    steps = np.asarray(steps, float)
    ongrid = _ongrid_pointers(rho, steps, periodic)
    final = _near_grid(rho, steps, periodic, ongrid) if method == "near-grid" else _jump(ongrid)
    maxima, basin = np.unique(final, return_inverse=True)
    return basin.reshape(rho.shape), maxima


def _grid_positions(flat, shape, origin, steps):
    idx = np.stack(np.unravel_index(flat, shape), axis=1)
    return np.asarray(origin, float) + idx @ np.asarray(steps, float)


def nearest_atoms(points, positions, cell=None, periodic=(True, True, True)):
    """(index of the nearest atom, distance) of every point, minimum image along the periodic cell vectors."""
    points = np.asarray(points, float).reshape(-1, 3)
    positions = np.asarray(positions, float).reshape(-1, 3)
    shifts = [np.zeros(3)]
    if cell is not None and any(periodic):
        cell = np.asarray(cell, float)
        ranges = [(-1, 0, 1) if p else (0,) for p in periodic]
        shifts = [np.array([i, j, k]) @ cell for i in ranges[0] for j in ranges[1] for k in ranges[2]]
    best = np.full(len(points), np.inf)
    atom = np.zeros(len(points), int)
    for s in shifts:
        d = np.linalg.norm(points[:, None, :] - (positions[None, :, :] + s), axis=2)
        k = d.argmin(axis=1)
        dk = d[np.arange(len(points)), k]
        closer = dk < best
        best[closer], atom[closer] = dk[closer], k[closer]
    return atom, best


def bader_python(density, origin, steps, positions, periodic=(True, True, True), reference=None, vacuum=0.0,
                 method="near-grid"):
    """Bader partition with numpy (method 'near-grid' or 'on-grid'). density: (n0, n1, n2) electrons/Å³ integrated
    for the populations; reference: grid with the same shape for the partition (default: density); vacuum: points
    with reference below it (e/Å³) are left out (vacuum). Returns {'populations', 'volumes' (Å³), 'distances' (of the maxima to their atom,
    Å), 'n_maxima', 'non_nuclear' (maxima farther than 1.6 Å from any atom), 'vacuum_charge', 'vacuum_volume'}."""
    density = np.asarray(density, float)
    ref = density if reference is None else np.asarray(reference, float)
    if ref.shape != density.shape:
        raise ValueError(f"Reference grid {ref.shape} differs from the density grid {density.shape}")
    steps = np.asarray(steps, float)
    dv = float(abs(np.linalg.det(steps)))
    basin, maxima = bader_basins(ref, steps, periodic, method)
    cell = steps * np.array(density.shape)[:, None]
    atom_of_max, dist = nearest_atoms(_grid_positions(maxima, density.shape, origin, steps), positions, cell,
                                      periodic)
    atom_of_point = atom_of_max[basin].ravel()
    keep = ref.ravel() >= vacuum if vacuum > 0 else np.ones(density.size, bool)
    n_atoms = len(np.asarray(positions).reshape(-1, 3))
    pops = np.bincount(atom_of_point[keep], weights=density.ravel()[keep], minlength=n_atoms) * dv
    vols = np.bincount(atom_of_point[keep], minlength=n_atoms) * dv
    max_dist = np.zeros(n_atoms)
    np.maximum.at(max_dist, atom_of_max, dist)
    significant = ref.ravel()[maxima] > 1e-2          # maxima in the vacuum (noise, flat density) do not count
    return {"populations": pops, "volumes": vols, "distances": max_dist, "n_maxima": int(significant.sum()),
            "non_nuclear": int(np.sum((dist > 1.6) & significant)),
            "vacuum_charge": float(density.ravel()[~keep].sum() * dv), "vacuum_volume": float((~keep).sum() * dv)}


# --------------------------------------------------------------------------------------------
# External programs
# --------------------------------------------------------------------------------------------

def find_program(name):
    """Path of an executable in PATH, pySNOW's environment or its tools folder."""
    path = shutil.which(name)
    if path:
        return path
    for base in (os.path.join(os.path.expanduser("~"), ".local", "share", "pySNOW", "env", "bin"),
                 os.path.join(os.path.expanduser("~"), ".local", "share", "pySNOW", "tools", name),
                 os.path.join(os.path.expanduser("~"), ".local", "share", "pySNOW", "tools")):
        p = os.path.join(base, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def read_acf(path):
    """(populations, volumes, distances) per atom of the ACF.dat of the bader program (in the units of its input:
    bohr and bohr³ for a cube file)."""
    pops, vols, dists = [], [], []
    with open(path) as f:
        text = f.read()
    for line in text.splitlines():
        p = line.split()
        if len(p) >= 7 and p[0].isdigit():
            pops.append(float(p[4]))
            dists.append(float(p[5]))
            vols.append(float(p[6]))
    vols, dists = np.array(vols), np.array(dists)
    return np.array(pops), vols, dists


def _local(path, workdir, name):
    """A short name in workdir for a file (symbolic link, or a copy)."""
    path = os.path.abspath(path)
    target = os.path.join(workdir, name)
    if os.path.abspath(target) == path:
        return name
    if os.path.lexists(target):
        os.remove(target)
    try:
        os.symlink(path, target)
    except OSError:
        shutil.copy(path, target)
    return name


def bader_program(cube, reference=None, program=None, workdir=None, vacuum=None, log=None):
    """Run the Henkelman `bader` program on a cube file (optional reference cube for the partition); returns the
    same dictionary as bader_python. The program writes ACF.dat, BCF.dat, AVF.dat in workdir."""
    program = program or find_program("bader")
    if not program:
        raise FileNotFoundError("The bader program was not found (Tools → Install simulation codes and tools)")
    workdir = workdir or tempfile.mkdtemp(prefix="bader_")
    os.makedirs(workdir, exist_ok=True)
    argv = [program, _local(cube, workdir, "density.cube")]      # bader truncates long paths: local names
    if reference:
        argv += ["-ref", _local(reference, workdir, "reference.cube")]
    if vacuum:
        argv += ["-vac", f"{vacuum * BOHR ** 3:g}"]          # e/Å³ -> e/bohr³ (cube units)
    out = subprocess.run(argv, cwd=workdir, capture_output=True, text=True)
    if log:
        log(out.stdout[-2000:])
    acf = os.path.join(workdir, "ACF.dat")
    if out.returncode != 0 or not os.path.isfile(acf):
        raise RuntimeError(f"bader failed ({out.returncode}): {out.stderr[-500:] or out.stdout[-500:]}")
    pops, vols, dists = read_acf(acf)          # cube input: distances and volumes in bohr / bohr³
    with open(acf) as f:
        footer = f.read()
    vac = re.search(r"VACUUM CHARGE:\s*([-\d.Ee+]+)", footer)
    vac_vol = re.search(r"VACUUM VOLUME:\s*([-\d.Ee+]+)", footer)
    return {"populations": pops, "volumes": vols * BOHR ** 3, "distances": dists * BOHR, "n_maxima": None,
            "non_nuclear": None, "vacuum_charge": float(vac.group(1)) if vac else 0.0,
            "vacuum_volume": float(vac_vol.group(1)) * BOHR ** 3 if vac_vol else 0.0, "workdir": workdir}


def chargemol(cube, elements, core_electrons, net_charge=0.0, periodic=(True, True, True), program=None,
              atomic_densities=None, workdir=None, log=None):
    """DDEC6 net atomic charges with chargemol from a valence density cube. core_electrons: {element: number of
    core electrons left out of the density}. atomic_densities: the atomic_densities/ folder of the chargemol
    distribution (default: $DDEC_ATOMIC_DENSITIES or next to the program). Returns {'charges': array}."""
    program = program or find_program("chargemol") or find_program("Chargemol_09_26_2017_linux_parallel")
    if not program:
        raise FileNotFoundError("chargemol was not found")
    atomic_densities = atomic_densities or os.environ.get("DDEC_ATOMIC_DENSITIES") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.realpath(program))), "atomic_densities")
    if not os.path.isdir(atomic_densities):
        raise FileNotFoundError(f"chargemol atomic densities not found ({atomic_densities}): set "
                                "DDEC_ATOMIC_DENSITIES")
    workdir = workdir or tempfile.mkdtemp(prefix="ddec_")
    os.makedirs(workdir, exist_ok=True)
    shutil.copy(cube, os.path.join(workdir, "valence_density.cube"))
    from snow.electronic.volumetric import _atomic_numbers
    numbers = {v: k for k, v in _atomic_numbers().items()}
    core = "".join(f"{numbers[el]} {int(round(n))}\n" for el, n in core_electrons.items() if el in numbers)
    flags = "".join((".true." if p else ".false.") + "\n" for p in periodic)
    with open(os.path.join(workdir, "job_control.txt"), "w") as f:
        f.write(f"<net charge>\n{net_charge:.6f}\n</net charge>\n"
                f"<periodicity along A, B, and C vectors>\n{flags}</periodicity along A, B, and C vectors>\n"
                f"<atomic densities directory complete path>\n{os.path.abspath(atomic_densities)}/\n"
                "</atomic densities directory complete path>\n"
                "<charge type>\nDDEC6\n</charge type>\n<compute BOs>\n.false.\n</compute BOs>\n"
                f"<number of core electrons>\n{core}</number of core electrons>\n")
    out = subprocess.run([program], cwd=workdir, capture_output=True, text=True)
    if log:
        log(out.stdout[-2000:])
    result = os.path.join(workdir, "DDEC6_even_tempered_net_atomic_charges.xyz")
    if not os.path.isfile(result):
        raise RuntimeError(f"chargemol failed ({out.returncode}): {out.stderr[-500:] or out.stdout[-500:]}")
    with open(result) as f:
        lines = f.read().splitlines()
    n = int(lines[0].split()[0])
    charges = np.array([float(line.split()[4]) for line in lines[2:2 + n]])
    if len(charges) != len(elements):
        raise RuntimeError("chargemol: unexpected number of atoms in the output")
    return {"charges": charges, "workdir": workdir}


# --------------------------------------------------------------------------------------------
# Front end
# --------------------------------------------------------------------------------------------

def atomic_charges(density_path, valence=None, reference_path=None, method="auto", periodic=None, vacuum=0.0,
                   workdir=None, log=None):
    """Charges of the atoms of a density cube (e/bohr³ inside the file, as written by QE pp.x, GPAW, CP2K).

    valence: per-atom number of electrons the density accounts for (atomic numbers for an all-electron density
    with the core, the pseudopotential valences for a valence density); charge = valence − population.
    method: 'auto' (bader program, else numpy), 'bader', 'python' or 'ddec6'. Returns a dictionary of lists
    {'method', 'elements', 'positions', 'populations', 'charges', 'volumes', 'distances', ...}."""
    from snow.electronic.volumetric import read_volumetric
    vf = read_volumetric(density_path)
    vol = next(iter(vf.volumes.values()))
    elements = list(vf.elements)
    positions = np.asarray(vf.positions, float)
    if periodic is None:
        periodic = (True, True, True)
    periodic = tuple(bool(p) for p in periodic)
    if valence is None:
        from snow.electronic.volumetric import _atomic_numbers
        numbers = {v: k for k, v in _atomic_numbers().items()}
        valence = [numbers.get(e, 0) for e in elements]
    valence = np.asarray(valence, float)
    result = {"elements": elements, "positions": positions.tolist(), "valence": valence.tolist(),
              "density": os.path.abspath(density_path),
              "reference": os.path.abspath(reference_path) if reference_path else None,
              "grid": list(vol.data.shape), "total_electrons": vol.integral(), "periodic": list(periodic)}
    if method == "ddec6":
        r = chargemol(density_path, elements, {}, periodic=periodic, workdir=workdir, log=log)
        result.update(method="DDEC6 (chargemol)", charges=r["charges"].tolist(),
                      populations=(valence - r["charges"]).tolist())
        return result
    use_program = method == "bader" or (method == "auto" and find_program("bader"))
    if use_program:
        r = bader_program(density_path, reference_path, workdir=workdir, vacuum=vacuum or None, log=log)
        result["method"] = "Bader (bader program, Henkelman group)"
    else:
        reference = None
        if reference_path:
            rv = next(iter(read_volumetric(reference_path).volumes.values()))
            reference = rv.data
        r = bader_python(vol.data, vol.origin, vol.steps, positions, periodic, reference, vacuum)
        result["method"] = "Bader (near-grid steepest ascent, pySNOW)"
    pops = np.asarray(r["populations"], float)
    result.update(populations=pops.tolist(), charges=(valence - pops).tolist(),
                  volumes=np.asarray(r["volumes"], float).tolist(),
                  distances=np.asarray(r["distances"], float).tolist(),
                  n_maxima=r.get("n_maxima"), non_nuclear=r.get("non_nuclear"),
                  vacuum_charge=r.get("vacuum_charge", 0.0), vacuum_volume=r.get("vacuum_volume", 0.0))
    return result


def qe_valences(scf_output_text):
    """Valence charge of every atom from a pw.x output (species table and atomic positions)."""
    valence = valence_charges(scf_output_text)
    sites = re.findall(r"^\s*\d+\s+(\S+)\s+tau\(\s*\d+\)", scf_output_text, re.M)
    n = re.search(r"number of atoms/cell\s*=\s*(\d+)", scf_output_text)
    if n:
        sites = sites[:int(n.group(1))]
    return [valence.get(s, np.nan) for s in sites]


__all__ = ["bader_basins", "bader_python", "bader_program", "chargemol", "atomic_charges", "find_program",
           "read_acf", "qe_valences", "nearest_atoms"]
