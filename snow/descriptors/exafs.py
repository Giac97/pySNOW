"""EXAFS of structures and trajectories with FEFF (feff8l / feff6l of xraylarch): FEFF inputs for absorbing atoms
(clusters cut around them, periodic images included), sampling of absorbers over the frames of a trajectory, and the
Fourier transform of χ(k) to |χ(R)| (with the conventions of larch: Hanning window, k^w weighting).

The averaged χ(k) of many absorbers and snapshots contains the thermal and structural disorder of the simulation
(no Debye-Waller factor to fit), which is how MD-EXAFS is compared with experiment.
"""

import numpy as np

EDGES = ("K", "L3", "L2", "L1")
ATOMIC_NUMBERS = None


def _z(symbol):
    global ATOMIC_NUMBERS
    if ATOMIC_NUMBERS is None:
        from snow.misc.constants import mass
        symbols = list(mass)               # the mass table is ordered by atomic number, starting with H
        ATOMIC_NUMBERS = {s: k + 1 for k, s in enumerate(symbols)}
    return ATOMIC_NUMBERS[symbol]


def cluster_around(elements, positions, center, radius, cell=None, pbc=(False, False, False)):
    """(elements, positions relative to the absorber) of the atoms within `radius` of atom `center`, with the
    periodic images of a periodic cell; the absorber is first."""
    pos = np.asarray(positions, float)
    el = np.asarray(elements)
    shifts = [np.zeros(3)]
    if cell is not None and any(pbc):
        cell = np.asarray(cell, float)
        reps = [int(np.ceil(radius / (np.linalg.det(cell) / np.linalg.norm(np.cross(cell[(i + 1) % 3],
                                                                                 cell[(i + 2) % 3])))))
                if pbc[i] else 0 for i in range(3)]
        shifts = [i * cell[0] + j * cell[1] + k * cell[2] for i in range(-reps[0], reps[0] + 1)
                  for j in range(-reps[1], reps[1] + 1) for k in range(-reps[2], reps[2] + 1)]
    out_el, out_pos = [el[center]], [np.zeros(3)]
    for shift in shifts:
        rel = pos + shift - pos[center]
        dist = np.linalg.norm(rel, axis=1)
        keep = (dist <= radius) & (dist > 1e-6)
        out_el += el[keep].tolist()
        out_pos += list(rel[keep])
    order = np.argsort(np.linalg.norm(np.array(out_pos), axis=1), kind="stable")
    return np.array(out_el)[order], np.array(out_pos)[order]


def feff_input(elements, positions, center, edge="K", rpath=5.0, radius=None, scf_radius=None, cell=None,
               pbc=(False, False, False), title="pySNOW", kmax=16.0):
    """feff.inp for the absorber `center` (FEFF8: EXAFS card, one potential per element, the absorber's own).

    radius: atoms included (default rpath + 2 Å); scf_radius: self-consistent potentials (None: overlapped atoms,
    50 times faster and usually adequate for metals and EXAFS)."""
    if edge not in EDGES:
        raise ValueError(f"Edge must be one of {', '.join(EDGES)}")
    radius = radius or rpath + 2.0
    el, rel = cluster_around(elements, positions, center, radius, cell, pbc)
    species = sorted(set(el[1:].tolist()), key=_z)
    ipot = {s: k + 1 for k, s in enumerate(species)}
    absorber = el[0]
    if absorber not in ipot:          # an isolated absorber still needs a potential of its element
        ipot[absorber] = len(ipot) + 1
        species.append(absorber)
    lines = [f"TITLE {title}", f"EDGE {edge}", "S02 1.0", "CONTROL 1 1 1 1 1 1", "PRINT 1 0 0 0 0 0",
             f"EXAFS {kmax:g}", f"RPATH {rpath:g}"]
    if scf_radius:
        lines.append(f"SCF {scf_radius:g}")
    lines += ["POTENTIALS", f"  0 {_z(absorber)} {absorber}"]
    lines += [f"  {ipot[s]} {_z(s)} {s}" for s in species]
    lines.append("ATOMS")
    lines.append("  0.00000 0.00000 0.00000 0")
    lines += [f"  {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {ipot[s]}" for s, p in zip(el[1:], rel[1:])]
    lines.append("END")
    return "\n".join(lines) + "\n"


def choose_absorbers(n_frames, elements_per_frame, element, snapshots=20, per_snapshot=10, seed=1):
    """[(frame index, atom index)] of the absorbers: `snapshots` frames evenly spread over the trajectory, and in each
    up to `per_snapshot` atoms of `element` chosen at random (all of them if fewer)."""
    rng = np.random.default_rng(seed)
    frames = np.unique(np.linspace(0, n_frames - 1, min(snapshots, n_frames)).round().astype(int))
    out = []
    for f in frames:
        candidates = np.flatnonzero(np.asarray(elements_per_frame(f)) == element)
        if not len(candidates):
            continue
        chosen = candidates if len(candidates) <= per_snapshot else rng.choice(candidates, per_snapshot,
                                                                              replace=False)
        out += [(int(f), int(i)) for i in sorted(chosen)]
    if not out:
        raise ValueError(f"No {element} atoms in the frames")
    return out


def average_chi(spectra, k=None):
    """(k, mean χ, standard deviation) of χ(k) curves [(k, χ)] interpolated on a common grid (FEFF: 0.05 Å⁻¹)."""
    if k is None:
        kmax = min(float(np.max(s[0])) for s in spectra)
        k = np.arange(0.0, kmax + 1e-9, 0.05)
    chis = np.array([np.interp(k, np.asarray(s[0], float), np.asarray(s[1], float)) for s in spectra])
    return k, chis.mean(axis=0), chis.std(axis=0)


def hanning_window(k, kmin, kmax, dk):
    """larch's 'hanning' window: sin² ramps of width dk around kmin and kmax, 1 in between."""
    w = np.zeros_like(k)
    rise = (k >= kmin - dk / 2) & (k < kmin + dk / 2)
    flat = (k >= kmin + dk / 2) & (k <= kmax - dk / 2)
    fall = (k > kmax - dk / 2) & (k <= kmax + dk / 2)
    w[rise] = np.sin(np.pi / 2 * (k[rise] - kmin + dk / 2) / dk) ** 2
    w[flat] = 1.0
    w[fall] = np.cos(np.pi / 2 * (k[fall] - kmax + dk / 2) / dk) ** 2
    return w


def chi_r(k, chi, kweight=2, kmin=3.0, kmax=12.0, dk=1.0, rmax=8.0, nfft=2048):
    """(R, |χ(R)|, Re, Im) of the Fourier transform of k^w χ(k) with a Hanning window (larch xftf conventions:
    k step 0.05, normalization sqrt(kstep²/π))."""
    kstep = 0.05
    grid = np.arange(0, nfft) * kstep
    y = np.interp(grid, k, chi, left=0.0, right=0.0) * grid ** kweight * hanning_window(grid, kmin, kmax, dk)
    ft = np.fft.fft(y, n=nfft) * kstep / np.sqrt(np.pi)
    r = np.arange(nfft) * np.pi / (kstep * nfft)
    keep = r <= rmax
    return r[keep], np.abs(ft[keep]), ft[keep].real, ft[keep].imag


__all__ = ["feff_input", "cluster_around", "choose_absorbers", "average_chi", "chi_r", "hanning_window", "EDGES"]
