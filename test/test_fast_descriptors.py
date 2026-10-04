"""The vectorized CNA and Steinhardt implementations must reproduce the original pair-by-pair algorithms."""

import numpy as np
import pytest

from snow.descriptors import cna
from snow.descriptors.steinhardt import peratom_steinhardt, sph_harm
from snow.descriptors.utils import nearest_neighbours, pair_list
from snow.io import read_xyz


def fcc(n=4, a=4.08):
    g = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    cells = np.array(np.meshgrid(range(n), range(n), range(n), indexing="ij")).reshape(3, -1).T
    return ((cells[:, None, :] + g[None]) * a).reshape(-1, 3)


def reference_cna(coords, cut_off, pbc=False, box=None):
    """The original (pre-vectorization) pair loop of calculate_cna_fast."""
    neigh_list = nearest_neighbours(coords=coords, cut_off=cut_off, pbc=pbc, box=box)
    pairs = pair_list(coords=coords, cut_off=cut_off, pbc=pbc, box=box)
    neigh_sets = [set(n) for n in neigh_list]
    out = np.zeros((len(pairs), 3))
    for i, (a, b) in enumerate(pairs):
        common = neigh_sets[a] & neigh_sets[b]
        out[i] = (len(common), sum(len(neigh_sets[j] & common) for j in common) / 2,
                  cna.longest_path_or_cycle(np.array(list(common)), neigh_list))
    return pairs, out


def reference_steinhardt(coords, ls, cut_off, pbc=False, box=None):
    neigh_list = nearest_neighbours(coords=coords, cut_off=cut_off, pbc=pbc, box=box)
    cell = np.diag(box) if pbc else None
    q = np.zeros((len(ls), len(coords)))
    for k, l in enumerate(ls):
        for i, neigh in enumerate(neigh_list):
            qlm = np.zeros(2 * l + 1, complex)
            for j in neigh:
                d = coords[i] - coords[j]
                if pbc:
                    frac = d @ np.linalg.inv(cell)
                    d = (frac - np.round(frac)) @ cell
                theta, phi = np.arccos(d[2] / np.linalg.norm(d)), np.arctan2(d[1], d[0])
                qlm += [sph_harm(m, l, phi, theta) for m in range(-l, l + 1)]
            if neigh:
                q[k, i] = np.sqrt(4 * np.pi / (2 * l + 1) * np.sum(np.abs(qlm / len(neigh)) ** 2))
    return q


rng = np.random.default_rng(7)
_ICO = read_xyz("tutorial/tutorial_structures/Cu309_Ih.xyz")[1]
_DH = read_xyz("tutorial/tutorial_structures/Cu247_Dh.xyz")[1]
CASES = {
    "icosahedron": (_ICO, 3.1, False, None),
    "decahedron, adaptive cutoff": (_DH, None, False, None),
    "melted icosahedron": (_ICO + rng.normal(0, 0.35, _ICO.shape), 3.1, False, None),
    "periodic distorted fcc": (np.mod(fcc(4) + rng.normal(0, 0.08, (256, 3)), 16.32), 3.3, True, np.array([16.32] * 3)),
}


@pytest.mark.parametrize("case", list(CASES))
def test_cna_matches_reference(case):
    coords, cut, pbc, box = CASES[case]
    pairs_ref, sig_ref = reference_cna(coords, cut, pbc, box)
    n, sig, pairs = cna.calculate_cna_fast(coords, cut, return_pairs=True, pbc=pbc, box=box)
    assert n == len(pairs_ref) and list(pairs) == list(pairs_ref)
    assert np.array_equal(sig, sig_ref)


def test_cna_peratom_format():
    coords = CASES["melted icosahedron"][0]
    _, sig, pairs = cna.calculate_cna_fast(coords, 3.1, return_pairs=True)
    per_atom = cna.cna_peratom(coords, 3.1)
    for i in range(len(coords)):
        rows = [k for k, p in enumerate(pairs) if i in p]
        if rows:
            u, c = np.unique(sig[rows], axis=0, return_counts=True)
            assert np.array_equal(per_atom[i][0], u) and np.array_equal(per_atom[i][1], c)
        else:
            assert len(per_atom[i][0]) == 0


def test_cnap_known_environments():
    ids = cna.cnap_peratom(_ICO, 3.1)
    assert np.sum(ids == 5) == 1          # one icosahedral center
    assert np.sum(ids == 14) == 12        # twelve five-fold vertices
    assert np.all(cna.cnap_peratom(fcc(4), 3.3, pbc=True, box=np.array([16.32] * 3)) == 4)


@pytest.mark.parametrize("case", ["icosahedron", "melted icosahedron", "periodic distorted fcc"])
def test_steinhardt_matches_reference(case):
    coords, cut, pbc, box = CASES[case]
    assert np.allclose(peratom_steinhardt(coords, [4, 6], cut, pbc, box),
                       reference_steinhardt(coords, [4, 6], cut, pbc, box), atol=1e-12)
