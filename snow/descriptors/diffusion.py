"""Diffusion and surface dynamics from trajectories: unwrapping of periodic coordinates, mean squared displacement
of groups of atoms, diffusion coefficients, detection of hops (e.g. adatoms moving between sites) and Arrhenius fits
of rates. Whole-trajectory analysis: MSD per group and direction averaged over every time origin (FFT), fits with
error bars from independent blocks, velocity autocorrelation and vibrational DOS."""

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
    fit = arrhenius_fit(temperatures, rates)
    return fit["Ea"], fit["A"], fit["r2"]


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


# ---------------------------------------------------------------------------------------------
# Windowed MSD, VACF and fits with error bars (diffusion analysis of whole trajectories)
# ---------------------------------------------------------------------------------------------

DIRECTIONS = {"x": (0,), "y": (1,), "z": (2,), "xy": (0, 1), "xyz": (0, 1, 2)}
A2PS_TO_CM2S = 1e-4             # 1 Å²/ps = 1e-4 cm²/s


def unwrap_images(movie, images, cells):
    """Unwrapped coordinates from wrapped positions and integer image flags (LAMMPS ix iy iz): r + n·cell."""
    return [np.asarray(c, float) + np.asarray(n, float) @ np.asarray(h, float)
            for c, n, h in zip(movie, images, cells)]


def remove_drift(positions, masses=None):
    """Positions (n_frames, n_atoms, 3) with the displacement of the centre of mass removed (thermostat or
    momentum drift would add a ballistic term to the MSD)."""
    pos = np.asarray(positions, float)
    w = np.ones(pos.shape[1]) if masses is None else np.asarray(masses, float)
    com = np.einsum("tai,a->ti", pos, w) / w.sum()
    return pos - (com - com[0])[:, None, :]


def _group_index(labels):
    labels = np.asarray(labels).astype(str)
    names = list(dict.fromkeys(labels.tolist()))
    return names, np.array([names.index(x) for x in labels])


def _accumulate(out, per_atom, index):
    """out[:, g] += sum of per_atom[:, atoms of group g]."""
    for g in np.unique(index):
        out[:, g] += per_atom[:, index == g].sum(axis=1)


def _windowed_correlation(data, labels, max_lag, chunk, per_atom):
    """Shared driver of msd_windowed and vacf_groups: per-group average over atoms of per_atom(x, s2, lags) /
    (n - lag), with x a chunk of atoms (n, c, 3) and s2(m) = Σ_k x(k) x(k+m) its FFT autocorrelation."""
    n, n_atoms, _ = data.shape
    max_lag = n if max_lag is None else max(2, min(int(max_lag), n))
    names, index = _group_index(np.zeros(n_atoms, int) if labels is None else labels)
    counts = np.bincount(index, minlength=len(names)).astype(float)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    out = np.zeros((max_lag, len(names), 3))
    lags = np.arange(max_lag)
    norm = (n - lags)[:, None, None]
    for a0 in range(0, n_atoms, chunk):
        x = data[:, a0:a0 + chunk]                                  # (n, c, 3)
        spec = np.fft.rfft(x, size, axis=0)
        s2 = np.fft.irfft(np.abs(spec) ** 2, size, axis=0)[:max_lag]
        _accumulate(out, per_atom(x, s2, lags) / norm, index[a0:a0 + chunk])
    return names, out / counts[None, :, None]


def msd_windowed(positions, labels=None, max_lag=None, chunk=256):
    """Mean squared displacement per group and Cartesian component, averaged over atoms and over every time
    origin (sliding windows, computed by FFT: O(T log T) per atom).

    positions: unwrapped (n_frames, n_atoms, 3); labels: group of every atom (e.g. elements; None: all atoms).
    Returns (names, msd) with msd of shape (n_lags, n_groups, 3) in Å², for lags 0..max_lag-1 frames."""
    pos = np.asarray(positions, float)
    n = len(pos)

    def per_atom(x, s2, lags):
        cs = np.concatenate([np.zeros((1,) + x.shape[1:]), np.cumsum(x ** 2, axis=0)])
        # S1(m) = Σ_k [x²(k) + x²(k+m)] over the n - m windows, S2(m) = Σ_k x(k) x(k+m)
        s1 = cs[n - lags] + (cs[n] - cs[lags])
        return s1 - 2 * s2

    return _windowed_correlation(pos, labels, max_lag, chunk, per_atom)


def msd_direction(msd_xyz, direction):
    """MSD along a direction of DIRECTIONS ('x', 'xy', 'xyz', ...) from per-component MSDs (..., 3)."""
    return np.asarray(msd_xyz)[..., list(DIRECTIONS[direction])].sum(axis=-1)


def fit_msd(times, msd, t_min, t_max, dims):
    """Linear fit MSD = 2 d D t + b in the window t_min <= t <= t_max.

    Returns {D, stderr (regression), intercept, n} (D in Å²/ps for t in ps), or None with < 3 points."""
    t, m = np.asarray(times, float), np.asarray(msd, float)
    ok = (t >= t_min) & (t <= t_max) & np.isfinite(m)
    if ok.sum() < 3:
        return None
    (slope, intercept), cov = np.polyfit(t[ok], m[ok], 1, cov=True)
    return {"D": float(slope / (2 * dims)), "stderr": float(np.sqrt(max(cov[0, 0], 0)) / (2 * dims)),
            "intercept": float(intercept), "n": int(ok.sum())}


def block_msds(positions, labels, n_blocks, max_lag):
    """Windowed MSDs of `n_blocks` consecutive, non-overlapping parts of the trajectory (independent time
    origins, for the error bars of D). Returns (names, [msd (lags, groups, 3) per block], lags per block)."""
    pos = np.asarray(positions, float)
    length = len(pos) // max(1, int(n_blocks))
    if length < 4:
        raise ValueError("Too few frames per block")
    lag = min(int(max_lag), length)
    blocks = []
    names = None
    for b in range(int(n_blocks)):
        names, m = msd_windowed(pos[b * length:(b + 1) * length], labels, lag)
        blocks.append(m)
    return names, blocks, lag


def vacf_groups(vel, labels=None, max_lag=None, chunk=256):
    """Velocity autocorrelation <v_i(0) v_i(t)> per group and component, averaged over atoms and every time
    origin (FFT), not normalized (Å²/ps² for velocities in Å/ps). Returns (names, c (n_lags, n_groups, 3))."""
    return _windowed_correlation(np.asarray(vel, float), labels, max_lag, chunk, lambda x, s2, lags: s2)


def arrhenius_fit(temperatures, values, errors=None):
    """Weighted fit of ln(value) = ln(A) - Ea / kB T (e.g. D(T) = D0 exp(-Ea / kB T)) with standard errors.

    errors: absolute errors of the values (weights 1/σ² of ln(value) = (value/σ)²), or None.
    Returns {Ea, Ea_err (eV), A, A_err, r2, n}."""
    t, y = np.asarray(temperatures, float), np.asarray(values, float)
    e = np.full(len(t), np.nan) if errors is None else np.asarray(errors, float)
    ok = (t > 0) & (y > 0) & np.isfinite(y)
    t, y, e = t[ok], y[ok], e[ok]
    if len(t) < 2:
        raise ValueError("At least two temperatures with a positive value are needed")
    x, ly = 1.0 / (KB_EV * t), np.log(y)
    rel = e / y
    weighted = np.all(np.isfinite(rel) & (rel > 0))
    w = 1.0 / rel if weighted else None
    if weighted:         # errors propagated from the given σ (not rescaled by the scatter of the points)
        coef, cov = np.polyfit(x, ly, 1, w=w, cov="unscaled")
    elif len(t) > 2:
        coef, cov = np.polyfit(x, ly, 1, cov=True)
    else:
        coef, cov = np.polyfit(x, ly, 1), np.full((2, 2), np.nan)
    slope, intercept = coef
    pred = slope * x + intercept
    ss_res, ss_tot = np.sum((ly - pred) ** 2), np.sum((ly - ly.mean()) ** 2)
    a = float(np.exp(intercept))
    return {"Ea": float(-slope), "Ea_err": float(np.sqrt(cov[0, 0])), "A": a, "A_err": float(a * np.sqrt(cov[1, 1])),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else 1.0, "n": int(len(t))}

