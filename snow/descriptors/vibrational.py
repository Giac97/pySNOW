"""Vibrational density of states from molecular dynamics (velocity autocorrelation function) or from normal modes.

VDOS(ν) ∝ ∫ C(t) cos(2πνt) dt with C(t) = <Σ_i m_i v_i(0)·v_i(t)> / <Σ_i m_i v_i(0)²> (mass weighted: the
spectrum of the kinetic energy; unweighted: the spectrum of the velocities)."""

import numpy as np

THZ_TO_CM = 33.35641
THZ_TO_MEV = 4.135667


def velocities(movie, dt, cell=None, pbc=(False, False, False)):
    """Velocities (Å/ps if dt is in ps) from positions by central differences (one-sided at the ends), after
    unwrapping periodic coordinates."""
    from snow.descriptors.diffusion import unwrap
    pos = np.asarray(unwrap(movie, cell, pbc), float)
    if len(pos) < 3:
        raise ValueError("At least three frames are needed")
    return np.gradient(pos, dt, axis=0)


def vacf(vel, masses=None, max_lag=None):
    """Normalized velocity autocorrelation C(t), averaged over atoms, components and time origins (FFT).

    vel: (n_frames, n_atoms, 3); masses: (n_atoms,) or None. Returns C for lags 0..max_lag-1."""
    vel = np.asarray(vel, float)
    n = len(vel)
    max_lag = n if max_lag is None else min(int(max_lag), n)
    w = np.ones(vel.shape[1]) if masses is None else np.asarray(masses, float)
    size = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(vel, size, axis=0)
    corr = np.fft.irfft(np.abs(spec) ** 2, size, axis=0)[:n]          # (n, atoms, 3)
    corr = np.einsum("tac,a->t", corr, w) / (n - np.arange(n))          # unbiased average over time origins
    return corr[:max_lag] / corr[0]


def vdos(c, dt, window="hann", zero_pad=4):
    """Density of states from an autocorrelation function sampled every dt (ps): (frequencies in THz, spectrum
    normalized to unit area)."""
    c = np.asarray(c, float)
    n = len(c)
    if window == "hann":
        c = c * np.hanning(2 * n + 1)[n:-1]          # 1 at t = 0, → 0 at the last lag
    size = zero_pad * 2 * n
    # cosine transform C(0) + 2 Σ C(k dt) cos(2π ν k dt): the real part of the (zero-padded) one-sided FFT
    spec = 2 * np.fft.rfft(c, size).real - c[0]
    freq = np.fft.rfftfreq(size, dt)
    spec = np.maximum(spec, 0)
    area = np.trapezoid(spec, freq)
    return freq, spec / area if area > 0 else spec


def broadened_spectrum(frequencies, grid, width, weights=None):
    """Sum of Gaussians (FWHM `width`) at the given frequencies (e.g. normal modes in cm⁻¹, imaginary ones
    excluded by the caller), normalized to unit area."""
    f = np.asarray(frequencies, float)
    w = np.ones_like(f) if weights is None else np.asarray(weights, float)
    sigma = width / (2 * np.sqrt(2 * np.log(2)))
    grid = np.asarray(grid, float)
    spec = (w[None, :] * np.exp(-0.5 * ((grid[:, None] - f[None, :]) / sigma) ** 2)).sum(axis=1)
    area = np.trapezoid(spec, grid)
    return spec / area if area > 0 else spec


def lorentzian_spectrum(centers, grid, width, weights=None):
    """Sum of Lorentzians (FWHM `width`) with heights proportional to `weights` (e.g. IR intensities): the
    spectrum is not normalized, so that peak heights compare across calculations."""
    c = np.asarray(centers, float)
    w = np.ones_like(c) if weights is None else np.asarray(weights, float)
    gamma = 0.5 * width
    grid = np.asarray(grid, float)
    return (w[None, :] * gamma ** 2 / ((grid[:, None] - c[None, :]) ** 2 + gamma ** 2)).sum(axis=1)


# ---------------------------------------------------------------------------------------------
# Thermochemistry (rigid rotor / harmonic oscillator)
# ---------------------------------------------------------------------------------------------

KB_EV = 8.617333262e-5            # eV/K
_KB = 1.380649e-23                # J/K
_H = 6.62607015e-34               # J s
_AMU = 1.66053906660e-27          # kg
_EV = 1.602176634e-19             # J
CM_TO_EV = 1.239841984e-4         # 1 cm⁻¹ in eV


def rotor_geometry(masses, positions, tolerance=1e-3):
    """'monatomic', 'linear' or 'nonlinear' from the principal moments of inertia."""
    if len(masses) == 1:
        return "monatomic"
    moments = principal_moments(masses, positions)
    return "linear" if moments[0] < tolerance * moments[2] else "nonlinear"


def principal_moments(masses, positions):
    """Principal moments of inertia (amu Å², ascending) about the center of mass."""
    m = np.asarray(masses, float)
    r = np.asarray(positions, float) - (m[:, None] * np.asarray(positions, float)).sum(0) / m.sum()
    inertia = np.einsum("i,ij,ik->jk", m, r, r)
    tensor = np.eye(3) * np.trace(inertia) - inertia
    return np.linalg.eigvalsh(tensor)


def thermochemistry(vib_energies, temperature=298.15, potential_energy=0.0, geometry="harmonic", masses=None,
                    positions=None, symmetry_number=1, spin=0.0, pressure=101325.0, low_cutoff_cm=0.0):
    """Enthalpy, entropy and free energy (eV, eV/K) in the rigid rotor / harmonic oscillator approximation.

    Parameters
    ----------
    vib_energies : array-like
        energies of the real vibrational modes (eV), without translations, rotations and imaginary modes
    geometry : str
        'harmonic' (adsorbates, atoms in solids, clusters treated as frozen: vibrations only), or 'monatomic',
        'linear', 'nonlinear' for an ideal gas molecule (adds translation and rotation; needs masses, positions)
    symmetry_number : int
        rotational symmetry number σ (1 for C1, 2 for H2O, 12 for CH4 and benzene...)
    spin : float
        total spin S (electronic entropy k ln(2S+1))
    pressure : float
        Pa, for the translational entropy of the ideal gas
    low_cutoff_cm : float
        modes softer than this (cm⁻¹) are raised to it (quasi-RRHO of Cramer and Truhlar): soft modes otherwise
        dominate the entropy with large errors

    Returns a dict with zpe, the vibrational/translational/rotational/electronic terms, H, S, G and TS.
    """
    t = float(temperature)
    e = np.asarray(vib_energies, float)
    e = e[e > 0]
    if low_cutoff_cm > 0:
        e = np.maximum(e, low_cutoff_cm * CM_TO_EV)
    zpe = 0.5 * e.sum()
    out = {"zpe": zpe, "potential_energy": float(potential_energy), "temperature": t}
    if t > 0:
        x = e / (KB_EV * t)
        out["u_vib"] = float((e / np.expm1(x)).sum())
        out["s_vib"] = float(KB_EV * (x / np.expm1(x) - np.log1p(-np.exp(-x))).sum())
    else:
        out["u_vib"] = out["s_vib"] = 0.0
    out["s_elec"] = KB_EV * np.log(2 * spin + 1)
    h = potential_energy + zpe + out["u_vib"]
    s = out["s_vib"] + out["s_elec"]
    if geometry != "harmonic":
        if masses is None:
            raise ValueError("The ideal gas needs the masses (and positions) of the atoms")
        m = np.asarray(masses, float)
        if t > 0:
            mass = m.sum() * _AMU
            q_trans = (2 * np.pi * mass * _KB * t / _H ** 2) ** 1.5 * _KB * t / pressure
            out["s_trans"] = KB_EV * (np.log(q_trans) + 2.5)
        else:
            out["s_trans"] = 0.0
        out["h_trans"] = 2.5 * KB_EV * t                         # 3/2 kT + pV
        if geometry == "monatomic":
            out["s_rot"], out["h_rot"] = 0.0, 0.0
        else:
            moments = principal_moments(m, positions) * _AMU * 1e-20       # kg m²
            if geometry == "linear":
                out["h_rot"] = KB_EV * t
                out["s_rot"] = KB_EV * (np.log(8 * np.pi ** 2 * moments[2] * _KB * t
                                               / (symmetry_number * _H ** 2)) + 1) if t > 0 else 0.0
            else:
                out["h_rot"] = 1.5 * KB_EV * t
                out["s_rot"] = KB_EV * (np.log(np.sqrt(np.pi * np.prod(moments)) / symmetry_number
                                               * (8 * np.pi ** 2 * _KB * t / _H ** 2) ** 1.5) + 1.5) if t > 0 else 0.0
        h += out["h_trans"] + out["h_rot"]
        s += out["s_trans"] + out["s_rot"]
    out.update(enthalpy=float(h), entropy=float(s), ts=float(t * s), free_energy=float(h - t * s))
    return out


def ir_intensities(dipole_derivatives, modes_mass_weighted, masses):
    """IR intensities (km/mol) of normal modes.

    dipole_derivatives : (3n, 3) dμ/dx of each displaced Cartesian coordinate (e·Å/Å = e)
    modes_mass_weighted : (3n, n_modes) orthonormal eigenvectors of the mass-weighted Hessian
    masses : (n,) amu of the displaced atoms
    """
    d = np.asarray(dipole_derivatives, float)
    vec = np.asarray(modes_mass_weighted, float) / np.sqrt(np.repeat(np.asarray(masses, float), 3))[:, None]
    dmu_dq = vec.T @ d                       # e / sqrt(amu) per mode
    # (e/sqrt(amu))² -> (D/Å)²/amu (1 e·Å = 4.80320 D) -> km/mol (42.2561, as ase.vibrations.Infrared)
    return (dmu_dq ** 2).sum(axis=1) * 4.80320471 ** 2 * 42.2561
