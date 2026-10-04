"""Diffusion and surface dynamics from trajectories: unwrapping of periodic coordinates, mean squared displacement
of groups of atoms, diffusion coefficients, detection of hops (e.g. adatoms moving between sites) and Arrhenius fits
of rates."""

import numpy as np

KB_EV = 8.617333262e-5          # eV/K


def unwrap(movie, cell=None, pbc=(False, False, False)):
    """Continuous trajectories: displacements between consecutive frames larger than half the cell are undone."""
    frames = [np.asarray(c, float) for c in movie]
    if cell is None or not any(pbc):
        return frames
    cell = np.asarray(cell, float)
    inv = np.linalg.inv(cell)
    mask = np.asarray(pbc, float)
    out = [frames[0].copy()]
    for f in frames[1:]:
        d = (f - frames[len(out) - 1]) @ inv
        d -= np.round(d) * mask
        out.append(out[-1] + d @ cell)
    return out


def msd_groups(movie, labels):
    """MSD (Å²) relative to the first frame for every group of atoms {label: (n_frames,)} plus 'all'."""
    frames = np.asarray([np.asarray(c, float) for c in movie])
    disp2 = np.sum((frames - frames[0]) ** 2, axis=2)
    labels = np.asarray(labels)
    out = {"all": disp2.mean(axis=1)}
    for lab in np.unique(labels):
        out[lab.item() if hasattr(lab, "item") else lab] = disp2[:, labels == lab].mean(axis=1)
    return out


def diffusion_coefficient(times, msd, dims=3, skip=0.1):
    """D (Å²/ps if times are in ps) from the slope of MSD = 2 d D t, fitted after the first `skip` fraction of the
    run (ballistic/vibrational regime). dims: 3 for bulk/clusters, 2 for in-plane surface diffusion.

    Returns (D, intercept, slope)."""
    t, m = np.asarray(times, float), np.asarray(msd, float)
    start = int(len(t) * skip)
    if len(t) - start < 2:
        raise ValueError("Too few frames to fit the MSD")
    slope, intercept = np.polyfit(t[start:], m[start:], 1)
    return slope / (2 * dims), intercept, slope


def detect_hops(movie, hop_distance, window=5, atoms=None):
    """Hops of atoms between sites: the positions are averaged over `window` frames (to remove vibrations) and a
    hop is counted when the averaged position is farther than `hop_distance` (Å, ~half the nearest-neighbour
    distance) from the site the atom last settled in.

    Returns (events [(atom, frame, distance)], hops per atom (N,))."""
    frames = np.asarray([np.asarray(c, float) for c in movie])
    n_frames, n_atoms, _ = frames.shape
    atoms = np.arange(n_atoms) if atoms is None else np.asarray(atoms, int)
    w = max(1, int(window))
    kernel = np.ones(w) / w
    events = []
    hops = np.zeros(n_atoms, int)
    for a in atoms:
        if n_frames >= w:
            smooth = np.stack([np.convolve(frames[:, a, k], kernel, "valid") for k in range(3)], axis=1)
        else:
            smooth = frames[:, a, :]
        anchor = smooth[0]
        t = 1
        while t < len(smooth):
            if np.linalg.norm(smooth[t] - anchor) > hop_distance:
                # the averaged position moves gradually through the jump: the new site is where it settles,
                # `w` frames later
                settled = min(t + w, len(smooth) - 1)
                d = float(np.linalg.norm(smooth[settled] - anchor))
                if d > hop_distance:
                    events.append((int(a), int(t + (w - 1) // 2), d))
                    hops[a] += 1
                anchor = smooth[settled]
                t = settled
            t += 1
    return events, hops


def arrhenius(temperatures, rates):
    """Fit rate = A exp(-Ea / kB T): returns (Ea in eV, A, R²) from at least two (T, rate > 0) points."""
    t, r = np.asarray(temperatures, float), np.asarray(rates, float)
    ok = (t > 0) & (r > 0) & np.isfinite(r)
    t, r = t[ok], r[ok]
    if len(t) < 2:
        raise ValueError("At least two temperatures with a positive rate are needed")
    x, y = 1.0 / (KB_EV * t), np.log(r)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res, ss_tot = np.sum((y - pred) ** 2), np.sum((y - y.mean()) ** 2)
    return float(-slope), float(np.exp(intercept)), float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0


def layer_labels(coords, axis=2, spacing=None):
    """Layer index of every atom along `axis` (0 = bottom), layers separated by gaps > spacing/2 (default: half
    of the median gap between distinct heights)."""
    z = np.asarray(coords, float)[:, axis]
    order = np.argsort(z)
    gaps = np.diff(z[order])
    if spacing is None:
        big = gaps[gaps > 0.3]
        spacing = float(np.median(big)) if len(big) else 1.0
    labels = np.zeros(len(z), int)
    labels[order] = np.concatenate([[0], np.cumsum(gaps > 0.5 * spacing)])
    return labels
