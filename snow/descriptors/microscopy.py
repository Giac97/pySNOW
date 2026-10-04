"""Simulated microscopy images of a structure seen along a direction: HAADF-STEM (incoherent Z-contrast), HRTEM
(multislice with projected potentials from electron form factors and the objective lens transfer function) and
AFM (topography of the van der Waals surface, and constant-height force / frequency shift of a Lennard-Jones probe).

Coordinates are first expressed in the frame of the view (`view_coordinates`): x to the right, y up, z towards the
viewer. Images are (ny, nx) arrays with pixel (0, 0) at the lower left of the field of view.
"""

import numpy as np
from scipy import fft as sfft

from snow.misc.scattering_factors import WAASMAIER_KIRFEL


def _fft2(a):
    return sfft.fft2(a, workers=-1)


def _ifft2(a):
    return sfft.ifft2(a, workers=-1)

# van der Waals radii (Å): Bondi, and Alvarez (2013) for elements Bondi does not list (approximate, for AFM)
VDW_RADII = {"H": 1.20, "He": 1.40, "Li": 1.82, "Be": 1.53, "B": 1.92, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47,
             "Ne": 1.54, "Na": 2.27, "Mg": 1.73, "Al": 1.84, "Si": 2.10, "P": 1.80, "S": 1.80, "Cl": 1.75,
             "Ar": 1.88, "K": 2.75, "Ca": 2.31, "Sc": 2.15, "Ti": 2.11, "V": 2.07, "Cr": 2.06, "Mn": 2.05,
             "Fe": 2.04, "Co": 2.00, "Ni": 1.63, "Cu": 1.40, "Zn": 1.39, "Ga": 1.87, "Ge": 2.11, "As": 1.85,
             "Se": 1.90, "Br": 1.85, "Kr": 2.02, "Rb": 3.03, "Sr": 2.49, "Y": 2.32, "Zr": 2.23, "Nb": 2.18,
             "Mo": 2.17, "Ru": 2.13, "Rh": 2.10, "Pd": 1.63, "Ag": 1.72, "Cd": 1.58, "In": 1.93, "Sn": 2.17,
             "Sb": 2.06, "Te": 2.06, "I": 1.98, "Xe": 2.16, "Cs": 3.43, "Ba": 2.68, "La": 2.43, "Ce": 2.42,
             "Hf": 2.23, "Ta": 2.22, "W": 2.18, "Re": 2.16, "Os": 2.16, "Ir": 2.13, "Pt": 1.75, "Au": 1.66,
             "Hg": 1.55, "Tl": 1.96, "Pb": 2.02, "Bi": 2.07}


def _z(element):
    a, _, c = WAASMAIER_KIRFEL[element]
    return round(sum(a) + c)


def view_coordinates(coords, position, focal_point, view_up):
    """Coordinates in the frame of a camera: x right, y up, z towards the viewer (origin at the focal point)."""
    fwd = np.asarray(focal_point, float) - np.asarray(position, float)
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(view_up, float)
    up = up - np.dot(up, fwd) * fwd
    up /= np.linalg.norm(up)
    right = np.cross(fwd, up)
    rel = np.asarray(coords, float) - np.asarray(focal_point, float)
    return np.column_stack([rel @ right, rel @ up, -(rel @ fwd)])


MAX_PIXELS = 6000 * 6000          # largest image (HRTEM keeps a few complex arrays of this size: ~2 GB)


class ImageTooLarge(ValueError):
    pass


class Cancelled(Exception):
    pass


def _fast_even(n):
    """Smallest even size >= n with small prime factors only: FFTs of sizes like 2476 = 2²·619 are several times
    slower than of 2500 = 2²·5⁴."""
    n = int(sfft.next_fast_len(n))
    while n % 2:
        n = int(sfft.next_fast_len(n + 1))
    return n


def field(xy, pixel, margin=5.0, size=None, max_pixels=MAX_PIXELS):
    """Pixel grid covering the projected atoms: (x0, y0, nx, ny). Raises ImageTooLarge (with the smallest usable
    pixel size) instead of allocating images that do not fit in memory."""
    lo, hi = xy.min(axis=0) - margin, xy.max(axis=0) + margin
    if size is not None:
        centre = 0.5 * (lo + hi)
        lo, hi = centre - size / 2, centre + size / 2
    n = np.ceil((hi - lo) / pixel).astype(int)
    nx, ny = (_fast_even(int(max(v, 8))) for v in n)
    if nx * ny > max_pixels:
        need = pixel * np.sqrt(nx * ny / max_pixels)
        raise ImageTooLarge(f"The image would have {nx} × {ny} pixels: use a pixel of at least {need:.3f} Å, or a "
                            "smaller region (field of view)")
    return lo[0], lo[1], nx, ny


def _report(progress, fraction):
    """Progress callback: progress(fraction) returning True cancels the calculation."""
    if progress is not None and progress(float(fraction)):
        raise Cancelled()


def gaussian_blur(image, sigma_px):
    if sigma_px <= 0:
        return image
    ny, nx = image.shape
    ky, kx = np.fft.fftfreq(ny)[:, None], np.fft.fftfreq(nx)[None, :]
    return _ifft2(_fft2(image) * np.exp(-2 * (np.pi * sigma_px) ** 2 * (kx ** 2 + ky ** 2))).real


# ---------------------------------------------------------------------------------------------
# STEM
# ---------------------------------------------------------------------------------------------

def stem_haadf(elements, xyz, pixel=0.1, probe_fwhm=0.8, exponent=1.7, margin=5.0, size=None):
    """Incoherent HAADF-STEM image: Σ_i Z_i^n δ(r - r_i) convolved with a Gaussian probe (n ~ 1.6-2).

    Returns (image, extent (x0, x1, y0, y1))."""
    xy = np.asarray(xyz, float)[:, :2]
    x0, y0, nx, ny = field(xy, pixel, margin, size)
    image = np.zeros((ny, nx))
    weights = np.array([_z(e) ** exponent for e in elements])
    ix, iy = (xy[:, 0] - x0) / pixel, (xy[:, 1] - y0) / pixel
    i0, j0 = np.floor(ix).astype(int), np.floor(iy).astype(int)
    fx, fy = ix - i0, iy - j0
    for di, dj, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        ok = (i0 + di >= 0) & (i0 + di < nx) & (j0 + dj >= 0) & (j0 + dj < ny)
        np.add.at(image, (j0[ok] + dj, i0[ok] + di), weights[ok] * w[ok])
    sigma = probe_fwhm / (2 * np.sqrt(2 * np.log(2))) / pixel
    return gaussian_blur(image, sigma), (x0, x0 + nx * pixel, y0, y0 + ny * pixel)


# ---------------------------------------------------------------------------------------------
# HRTEM
# ---------------------------------------------------------------------------------------------

def electron_wavelength(kv):
    """Relativistic electron wavelength (Å) at an accelerating voltage in kV."""
    v = kv * 1e3
    return 12.2643 / np.sqrt(v * (1 + 0.97845e-6 * v))


def interaction_constant(kv):
    """σ (rad / (V Å)) of the phase shift σ V_z."""
    v = kv * 1e3
    lam = electron_wavelength(kv)
    m0c2 = 510998.95
    return 2 * np.pi / (lam * v) * (m0c2 + v) / (2 * m0c2 + v)


def electron_form_factor(element, s):
    """Electron scattering factor (Å) from the X-ray one (Mott-Bethe): f_e(s) = 0.023934 (Z - f_x(s)) / s²,
    s = sin θ / λ (1/Å); finite at s -> 0 by a small-s cut."""
    a, b, c = WAASMAIER_KIRFEL[element]
    s = np.maximum(np.asarray(s, float), 0.025)
    fx = c + sum(ai * np.exp(-bi * s ** 2) for ai, bi in zip(a, b))
    return 0.023934 * (_z(element) - fx) / s ** 2


def _deposit(image, x, y, weight=1.0):
    """Bilinear (cloud-in-cell) deposition of points (in pixel units) on a periodic grid."""
    ny, nx = image.shape
    i0, j0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - i0, y - j0
    flat = image.reshape(-1)
    for di, dj, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        index = ((j0 + dj) % ny) * nx + (i0 + di) % nx
        flat += np.bincount(index, weights=weight * w, minlength=nx * ny).astype(flat.dtype, copy=False)


def hrtem(elements, xyz, kv=300.0, defocus=None, cs_mm=1.0, aperture_mrad=20.0, slice_thickness=2.0, pixel=0.08,
          focal_spread=30.0, margin=8.0, size=None, progress=None):
    """HRTEM image by multislice: projected potentials of the atoms in slices along z (towards the viewer, the beam
    goes along -z), Fresnel propagation between slices, objective lens with defocus (Å, negative = underfocus;
    default: Scherzer), spherical aberration Cs (mm), objective aperture (mrad) and a temporal coherence envelope
    (focal spread in Å).

    The atoms of each slice are deposited on the pixel grid (one array per element) and convolved with their
    projected potential by FFT, so memory does not depend on the number of atoms; the smoothing of the bilinear
    deposition is divided out in Fourier space. `progress(fraction)` is called per slice (True cancels).

    Returns (image normalized to the vacuum intensity, extent (x0, x1, y0, y1), parameters dict)."""
    xyz = np.asarray(xyz, float)
    x0, y0, nx, ny = field(xyz[:, :2], pixel, margin, size)
    lam = electron_wavelength(kv)
    sigma = interaction_constant(kv)
    cs = cs_mm * 1e7
    if defocus is None:
        defocus = -1.2 * np.sqrt(cs * lam)                       # Scherzer defocus
    kx = np.fft.fftfreq(nx, pixel)[None, :]
    ky = np.fft.fftfreq(ny, pixel)[:, None]
    k2 = kx ** 2 + ky ** 2
    k = np.sqrt(k2)
    area = nx * ny * pixel ** 2
    elements = np.asarray(elements).astype(str)
    species = sorted(set(elements.tolist()))
    band = k <= 2 / 3 * k.max()                                  # anti-aliasing band limit
    # Fourier transform of the bilinear deposition kernel (tent), divided out within the band limit
    tent = (np.sinc(kx * pixel) ** 2) * (np.sinc(ky * pixel) ** 2)
    kernel = {el: np.where(band, 47.878 * electron_form_factor(el, k / 2) / np.maximum(tent, 1e-6), 0.0)
              .astype(np.float32) for el in species}
    z = xyz[:, 2]
    edges = np.arange(z.max() + 1e-6, z.min() - slice_thickness, -slice_thickness)
    # single precision wave (as in common multislice codes): half the memory and time, well below model errors
    psi = np.ones((ny, nx), np.complex64)
    propagator = (np.exp(-1j * np.pi * lam * slice_thickness * k2) * band).astype(np.complex64)
    px, py = (xyz[:, 0] - x0) / pixel, (xyz[:, 1] - y0) / pixel
    order = np.argsort(-z, kind="stable")                         # top to bottom
    zs = z[order]
    for n_slice, top in enumerate(edges):
        _report(progress, n_slice / max(len(edges), 1))
        lo = np.searchsorted(-zs, -top, side="left")
        hi = np.searchsorted(-zs, -(top - slice_thickness), side="left")
        idx = order[lo:hi]
        if len(idx):
            vk = np.zeros((ny, nx), np.complex64)
            for el in species:
                sel = idx[elements[idx] == el]
                if not len(sel):
                    continue
                density = np.zeros((ny, nx), np.float32)
                _deposit(density, px[sel], py[sel])
                vk += kernel[el] * _fft2(density)
            vz = _ifft2(vk).real * np.float32(nx * ny / area)       # projected potential (V Å)
            psi *= np.exp(1j * np.float32(sigma) * vz)
        psi = _ifft2(_fft2(psi) * propagator)
    chi = np.pi * lam * defocus * k2 + 0.5 * np.pi * cs * lam ** 3 * k2 ** 2
    aperture = k * lam <= aperture_mrad * 1e-3
    envelope = np.exp(-0.5 * (np.pi * lam * focal_spread) ** 2 * k2 ** 2)
    image = np.abs(_ifft2(_fft2(psi) * np.exp(-1j * chi) * aperture * envelope)) ** 2
    return image, (x0, x0 + nx * pixel, y0, y0 + ny * pixel), {"wavelength": lam, "defocus": defocus,
                                                               "sigma": sigma}


# ---------------------------------------------------------------------------------------------
# AFM
# ---------------------------------------------------------------------------------------------

def vdw_radius(element):
    return VDW_RADII.get(element, 2.0)


def afm_topography(elements, xyz, tip_radius=1.0, pixel=0.1, margin=4.0, size=None, progress=None):
    """Contact topography: height of a hard spherical tip (radius `tip_radius`) touching the van der Waals spheres
    of the atoms. Returns (height map relative to the highest atom, extent).

    Every atom only updates the pixels under its sphere; atoms are taken from the highest down and skipped when
    they cannot raise the surface any more (buried atoms), so large structures stay fast."""
    xyz = np.asarray(xyz, float)
    x0, y0, nx, ny = field(xyz[:, :2], pixel, margin, size)
    radii = np.array([vdw_radius(e) for e in elements]) + tip_radius
    floor = xyz[:, 2].min() - radii.max()
    height = np.full((ny, nx), floor)
    order = np.argsort(-(xyz[:, 2] + radii), kind="stable")      # highest sphere tops first
    for count, a in enumerate(order):
        if count % 5000 == 0:
            _report(progress, count / len(order))
        x, y, z = xyz[a]
        r = radii[a]
        i0, i1 = int(np.floor((x - r - x0) / pixel)), int(np.ceil((x + r - x0) / pixel)) + 1
        j0, j1 = int(np.floor((y - r - y0) / pixel)), int(np.ceil((y + r - y0) / pixel)) + 1
        i0, j0, i1, j1 = max(i0, 0), max(j0, 0), min(i1, nx), min(j1, ny)
        if i0 >= i1 or j0 >= j1:
            continue
        window = height[j0:j1, i0:i1]
        if window.min() >= z + r - tip_radius:                  # hidden: cannot raise any pixel of its window
            continue
        gx = x0 + (np.arange(i0, i1) + 0.5) * pixel - x
        gy = y0 + (np.arange(j0, j1) + 0.5) * pixel - y
        d2 = gy[:, None] ** 2 + gx[None, :] ** 2
        inside = d2 < r * r
        cap = np.where(inside, z + np.sqrt(np.maximum(r * r - d2, 0)) - tip_radius, floor)
        np.maximum(window, cap, out=window)
    return height - xyz[:, 2].max(), (x0, x0 + nx * pixel, y0, y0 + ny * pixel)


def afm_lennard_jones(elements, xyz, height=3.0, probe_radius=1.66, epsilon=0.01, amplitude=1.0, pixel=0.1,
                      margin=4.0, size=None, cutoff=10.0, progress=None):
    """Constant-height non-contact AFM with a rigid Lennard-Jones probe (e.g. a CO tip, radius of O ~ 1.66 Å),
    `height` Å above the highest atom: vertical force F_z (eV/Å) and the frequency-shift-like contrast
    -dF_z/dz averaged over an oscillation `amplitude` (Å).

    Pair parameters: r_min = r_vdw(atom) + probe_radius, well depth `epsilon` (eV). Only atoms within `cutoff` of
    the tip contribute, each over the pixels within the cutoff. Returns (F_z, Δf-like, extent)."""
    xyz = np.asarray(xyz, float)
    x0, y0, nx, ny = field(xyz[:, :2], pixel, margin, size)
    rmin = np.array([vdw_radius(e) for e in elements]) + probe_radius
    z_tip = xyz[:, 2].max() + height
    heights = np.concatenate([[z_tip], z_tip + amplitude * np.cos(np.linspace(0, np.pi, 9))])
    forces = np.zeros((len(heights), ny, nx))
    near = np.flatnonzero(heights.min() - xyz[:, 2] <= cutoff)
    for count, a in enumerate(near):
        if count % 2000 == 0:
            _report(progress, count / max(len(near), 1))
        x, y, z = xyz[a]
        rm = rmin[a]
        dz = heights - z                                              # (H,)
        reach = np.sqrt(max(cutoff ** 2 - max(dz.min(), 0.0) ** 2, 0.0))
        i0, i1 = max(int(np.floor((x - reach - x0) / pixel)), 0), min(int(np.ceil((x + reach - x0) / pixel)) + 1, nx)
        j0, j1 = max(int(np.floor((y - reach - y0) / pixel)), 0), min(int(np.ceil((y + reach - y0) / pixel)) + 1, ny)
        if i0 >= i1 or j0 >= j1:
            continue
        gx = x0 + (np.arange(i0, i1) + 0.5) * pixel - x
        gy = y0 + (np.arange(j0, j1) + 0.5) * pixel - y
        r2 = (gy[:, None] ** 2 + gx[None, :] ** 2)[None] + (dz ** 2)[:, None, None]
        within = r2 <= cutoff * cutoff
        r2 = np.maximum(r2, 0.25 * rm * rm)
        s6 = (rm * rm / r2) ** 3
        # U = eps (s^12 - 2 s^6) with s = rmin / r; F_z = -dU/dz = 12 eps (s^12 - s^6) dz / r^2
        forces[:, j0:j1, i0:i1] += np.where(within, 12 * epsilon * (s6 * s6 - s6) * dz[:, None, None] / r2, 0.0)
    fz = forces[0]
    zs = heights[1:]
    gradient = np.gradient(forces[1:], zs, axis=0)
    weights = np.sin(np.linspace(0, np.pi, 9))
    df = -np.tensordot(weights / weights.sum(), gradient, axes=1)
    return fz, df, (x0, x0 + nx * pixel, y0, y0 + ny * pixel)
