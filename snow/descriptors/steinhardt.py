import numpy as np
try:
    from scipy.special import sph_harm
except ImportError:
    # scipy >= 1.17 removed sph_harm in favour of sph_harm_y(l, m, polar, azimuth)
    from scipy.special import sph_harm_y

    def sph_harm(m, l, azimuth, polar):
        return sph_harm_y(l, m, polar, azimuth)
from snow.descriptors.utils import nearest_neighbours

def _bond_angles(coords, cut_off, pbc=False, box=None):
    """Neighbour list, neighbour counts, and (atom index, polar, azimuthal angle) of every bond (minimum image)."""
    n_atoms = coords.shape[0]
    neigh_list = nearest_neighbours(coords=coords, cut_off=cut_off, pbc=pbc, box=box)

    # cell matrix (rows are cell vectors) for the minimum image convention of bond vectors
    if pbc:
        cell = np.asarray(box, dtype=float)
        if cell.shape == (3, 2):
            cell = np.diag(cell[:, 1] - cell[:, 0])
        elif cell.shape == (3,):
            cell = np.diag(cell)
        inv_cell = np.linalg.inv(cell)

    # all bonds (i, j) at once; the normalization uses the full neighbour count of each atom
    n_neigh = np.fromiter((len(nb) for nb in neigh_list), dtype=np.int64, count=n_atoms)
    i_idx = np.repeat(np.arange(n_atoms), n_neigh)
    j_idx = np.fromiter((j for nb in neigh_list for j in nb), dtype=np.int64, count=int(n_neigh.sum()))

    d_ij = coords[i_idx] - coords[j_idx]
    if pbc:
        frac = d_ij @ inv_cell
        d_ij = (frac - np.round(frac)) @ cell
    magnitude = np.linalg.norm(d_ij, axis=1)
    # skip self-interaction and coincident atoms (they still count in the normalization)
    valid = (i_idx != j_idx) & (magnitude > 0)
    i_idx, d_ij, magnitude = i_idx[valid], d_ij[valid], magnitude[valid]

    # spherical angles of every bond
    theta = np.arccos(np.clip(d_ij[:, 2] / magnitude, -1.0, 1.0))  # Polar angle
    phi = np.arctan2(d_ij[:, 1], d_ij[:, 0])                         # Azimuthal angle
    return neigh_list, n_neigh, i_idx, theta, phi


def peratom_qlm(coords: np.ndarray, l: int, cut_off: float, pbc: bool = False, box=None):
    """
    Per-atom complex Steinhardt vectors q_lm (m = -l..l), normalized by the number of neighbours.

    Used by bond-order connectivity criteria (e.g. solid/liquid classification with q6(i)·q6(j)*).

    Returns
    -------
    qlm : ndarray, shape (n_atoms, 2l+1), complex
    neigh_list : list
        neighbours of every atom
    """
    n_atoms = coords.shape[0]
    neigh_list, n_neigh, i_idx, theta, phi = _bond_angles(coords, cut_off, pbc, box)
    qlm = np.zeros((n_atoms, 2 * l + 1), dtype=complex)
    norm = np.maximum(n_neigh, 1)
    for k, m in enumerate(range(-l, l + 1)):
        y = sph_harm(m, l, phi, theta)
        qlm[:, k] = (np.bincount(i_idx, weights=y.real, minlength=n_atoms)
                     + 1j * np.bincount(i_idx, weights=y.imag, minlength=n_atoms)) / norm
    return qlm, neigh_list


def peratom_steinhardt(coords: np.ndarray, l: list[int], cut_off: float, pbc : bool=False, box = None):
    """
    Calculate per-atom Steinhardt order parameters for a given frame of atomic coordinates.

    Parameters
    ----------
    coords : ndarray
        Atomic coordinates, shape (n_atoms, 3).
    l : list[int]
        List of spherical harmonic degrees to compute (e.g. [4, 6]).
    cut_off : float
        Cutoff distance for neighbor detection.
    pbc : bool, default False
        whether to use periodic boundary conditions
    box : np.ndarray or list, optional
        simulation box to compute neighbours in pbc. Only required if `pbc` is True

    Returns
    -------
    steins : ndarray, shape (n_l, n_atoms)
        Steinhardt order parameters Q_l for each degree in l and each atom.
    """
    n_atoms = coords.shape[0]
    neigh_list, n_neigh, i_idx, theta, phi = _bond_angles(coords, cut_off, pbc, box)

    # Array to store Q_l for each atom
    Q_l = np.zeros((len(l), n_atoms))
    has_neigh = n_neigh > 0

    for id_s, q in enumerate(l):
        sum_sq = np.zeros(n_atoms)
        for m in range(-q, q + 1):
            y = sph_harm(m, q, phi, theta)
            # q_lm of each atom: sum of the spherical harmonics of its bonds, normalized
            re = np.bincount(i_idx, weights=y.real, minlength=n_atoms)
            im = np.bincount(i_idx, weights=y.imag, minlength=n_atoms)
            sum_sq[has_neigh] += (re[has_neigh] ** 2 + im[has_neigh] ** 2) / n_neigh[has_neigh] ** 2
        Q_l[id_s, has_neigh] = np.sqrt(4 * np.pi / (2 * q + 1) * sum_sq[has_neigh])

    return Q_l


#def average_steinhardt():
#    pass
