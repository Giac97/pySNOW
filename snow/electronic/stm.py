"""Simulated STM images in the Tersoff-Hamann approximation: the tunnelling current is proportional to the local
density of states of the sample at the tip position, integrated over the bias window (E_F, E_F + eV) — empty states
for a positive sample bias, occupied states for a negative one.

The LDOS comes as a 3D grid (cube of GPAW or of QE pp.x plot_num = 5) whose third axis crosses the surface; the two
other axes span the surface cell and are periodic. From it:

* constant height    the LDOS on the plane at a tip height z (linear interpolation between the grid planes)
* constant current   for every column of the grid, the height where the LDOS equals the current setpoint, the tip
                     coming from the vacuum above the surface (the first crossing from the top)

plus periodic repetition of the surface cell, Gaussian blur (finite tip size, noise) and line profiles.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class LDOSGrid:
    data: np.ndarray            # (n0, n1, nz): LDOS, axes 0 and 1 in the surface (periodic), axis 2 across it
    lateral: np.ndarray         # (2, 2): in-plane coordinates (Å) of the steps of axes 0 and 1
    origin: np.ndarray          # (2,): in-plane coordinates of the grid point (0, 0)
    z: np.ndarray               # (nz,): heights (Å) of the grid planes along the surface normal
    bias: float = None          # V (sample bias)
    units: str = ""

    @property
    def cell(self):
        """In-plane surface cell (rows: the two periodic vectors, Å)."""
        n = np.array(self.data.shape[:2])[:, None]
        return self.lateral * n

    @property
    def dz(self):
        return float(self.z[1] - self.z[0]) if len(self.z) > 1 else 1.0

    def average(self, z):
        """Average LDOS over the plane at height z (a sensible current setpoint at that tip height)."""
        return float(constant_height(self, z).mean())


def surface_frame(steps, axis=2):
    """(e1, e2, normal): orthonormal in-plane axes and surface normal of a grid whose `axis` crosses the surface."""
    a, b = [np.asarray(steps[k], float) for k in range(3) if k != axis]
    normal = np.cross(a, b)
    normal /= np.linalg.norm(normal)
    e1 = a / np.linalg.norm(a)
    e2 = np.cross(normal, e1)
    if np.dot(np.asarray(steps[axis], float), normal) < 0:      # the normal points along the axis
        normal, e2 = -normal, -e2
    return e1, e2, normal


def ldos_from_volume(volume, axis=2, bias=None):
    """LDOSGrid of a snow.electronic.volumetric.Volume (cube, XSF, PARCHG...). The two other axes are taken as
    periodic: a cube written by a periodic code covers the cell with n points per axis."""
    data = np.moveaxis(np.asarray(volume.data, float), axis, 2)
    steps = np.asarray(volume.steps, float)
    e1, e2, normal = surface_frame(steps, axis)
    others = [k for k in range(3) if k != axis]
    lateral = np.array([[np.dot(steps[k], e1), np.dot(steps[k], e2)] for k in others])
    origin = np.asarray(volume.origin, float)
    z = np.dot(origin, normal) + np.arange(data.shape[2]) * np.dot(steps[axis], normal)
    return LDOSGrid(np.ascontiguousarray(data), lateral, np.array([np.dot(origin, e1), np.dot(origin, e2)]), z,
                    bias, getattr(volume, "units", ""))


def project_atoms(positions, steps, axis=2):
    """(in-plane coordinates (n, 2), heights (n,)) of atoms in the frame of ldos_from_volume."""
    e1, e2, normal = surface_frame(steps, axis)
    p = np.asarray(positions, float).reshape(-1, 3)
    return np.stack([p @ e1, p @ e2], axis=1), p @ normal


def read_ldos(path, axis=2, bias=None):
    """LDOSGrid of a volumetric file (the first grid in it)."""
    from snow.electronic.volumetric import read_volumetric
    vf = read_volumetric(path)
    volume = next(iter(vf.volumes.values()))
    grid = ldos_from_volume(volume, axis, bias)
    atoms, heights = project_atoms(vf.positions, volume.steps, axis) if len(vf.positions) else (None, None)
    return grid, vf, atoms, heights


# --------------------------------------------------------------------------------------------
# Images
# --------------------------------------------------------------------------------------------

def constant_height(grid: LDOSGrid, z):
    """(n0, n1) LDOS at height z (Å), linearly interpolated between the grid planes."""
    zs = grid.z
    if len(zs) == 1:
        return grid.data[:, :, 0].copy()
    t = (z - zs[0]) / grid.dz
    k = int(np.clip(np.floor(t), 0, len(zs) - 2))
    f = float(np.clip(t - k, 0.0, 1.0))
    return (1 - f) * grid.data[:, :, k] + f * grid.data[:, :, k + 1]


def constant_current(grid: LDOSGrid, setpoint, z_start=None):
    """(n0, n1) tip heights (Å) where the LDOS equals `setpoint`, scanning every column down from z_start (default:
    the top of the grid): the first plane with LDOS ≥ setpoint and linear interpolation with the plane above.
    Columns where the setpoint is never reached get the lowest height of the search (NaN if none)."""
    zs, data = grid.z, grid.data
    top = len(zs) - 1 if z_start is None else int(np.clip(np.floor((z_start - zs[0]) / grid.dz), 1, len(zs) - 1))
    sub = data[:, :, :top + 1]
    above = sub >= setpoint
    # index of the highest plane at or above the setpoint (from the top down)
    rev = above[:, :, ::-1]
    found = rev.any(axis=2)
    k = top - np.argmax(rev, axis=2)
    k = np.where(found, k, 0)
    k_up = np.minimum(k + 1, top)
    c_lo = np.take_along_axis(sub, k[..., None], 2)[..., 0]
    c_hi = np.take_along_axis(sub, k_up[..., None], 2)[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(np.abs(c_lo - c_hi) > 0, (c_lo - setpoint) / (c_lo - c_hi), 0.0)
    f = np.clip(np.nan_to_num(f), 0.0, 1.0)
    f = np.where(k_up > k, f, 0.0)
    heights = zs[0] + (k + f) * grid.dz
    return np.where(found, heights, zs[0])


def blur(image, lateral, sigma):
    """Periodic Gaussian blur of an (n0, n1) image of the surface cell, σ in Å."""
    if sigma <= 0:
        return image
    from scipy.ndimage import gaussian_filter
    pixels = [sigma / max(np.linalg.norm(lateral[k]), 1e-9) for k in range(2)]
    return gaussian_filter(np.asarray(image, float), pixels, mode="wrap")


def tiled(grid: LDOSGrid, image, repeat=(1, 1)):
    """(X, Y, Z): coordinates of the grid points (Å) and the image repeated `repeat` times along the two cell
    vectors, for pcolormesh/contourf (non-orthogonal cells included)."""
    r0, r1 = int(repeat[0]), int(repeat[1])
    image = np.tile(image, (r0, r1))
    i, j = np.meshgrid(np.arange(image.shape[0]), np.arange(image.shape[1]), indexing="ij")
    xy = grid.origin + i[..., None] * grid.lateral[0] + j[..., None] * grid.lateral[1]
    return xy[..., 0], xy[..., 1], image


def sample(grid: LDOSGrid, image, points):
    """Periodic bilinear interpolation of an (n0, n1) image of the cell at in-plane points (n, 2)."""
    f = (np.asarray(points, float).reshape(-1, 2) - grid.origin) @ np.linalg.inv(grid.lateral)
    n = np.array(image.shape)
    i0 = np.floor(f).astype(int)
    t = f - i0
    out = np.zeros(len(f))
    for di in (0, 1):
        for dj in (0, 1):
            idx = (i0 + (di, dj)) % n
            w = (t[:, 0] if di else 1 - t[:, 0]) * (t[:, 1] if dj else 1 - t[:, 1])
            out += w * image[idx[:, 0], idx[:, 1]]
    return out


def line_profile(grid: LDOSGrid, image, p1, p2, n_points=200):
    """(distance along the line (Å), values) of an image of the cell between two in-plane points."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    t = np.linspace(0.0, 1.0, n_points)
    points = p1 + t[:, None] * (p2 - p1)
    return t * float(np.linalg.norm(p2 - p1)), sample(grid, image, points)


def default_heights(grid: LDOSGrid, atom_heights=None):
    """(top of the surface, height of the vacuum middle above it) in Å: the tip starts below the middle of the
    vacuum so that it does not see the bottom of the periodic image of the slab."""
    lo, hi = float(grid.z[0]), float(grid.z[-1])
    if atom_heights is None or not len(atom_heights):
        return lo + 0.5 * (hi - lo), hi
    period = hi - lo + grid.dz
    zs = np.sort(np.asarray(atom_heights, float))
    zs = lo + (zs - lo) % period
    gaps = np.diff(np.concatenate([zs, [zs[0] + period]]))
    k = int(np.argmax(gaps))            # the vacuum is the largest gap between atomic planes
    top = float(zs[k])
    middle = top + 0.5 * float(gaps[k])
    return top, min(middle, hi)


def stm_image(grid: LDOSGrid, mode="constant current", height=None, setpoint=None, z_start=None, sigma=0.0):
    """(image (n0, n1), description): constant height LDOS at `height`, or constant current heights for
    `setpoint` (default: the average LDOS at `height`)."""
    if height is None:
        height = default_heights(grid)[0] + 3.0
    if mode.startswith("constant height"):
        image = constant_height(grid, height)
        text = f"constant height z = {height:.2f} Å"
    else:
        if setpoint is None:
            setpoint = grid.average(height)
        image = constant_current(grid, setpoint, z_start)
        text = f"constant current, setpoint {setpoint:.3e}"
    return blur(image, grid.lateral, sigma), text


__all__ = ["LDOSGrid", "ldos_from_volume", "read_ldos", "project_atoms", "constant_height", "constant_current",
           "blur", "tiled", "sample", "line_profile", "default_heights", "stm_image", "surface_frame"]
