import numpy as np
import pytest
from scipy.spatial.distance import cdist, pdist

from snow.catalysis.add_molecule import cover_sites, cover_surface, surface_sites
from snow.catalysis.molecules import available_molecules, bond_length, get_molecule, site_height
from snow.io import read_xyz

EL, COORDS = read_xyz("tutorial/tutorial_structures/Cu309_Ih.xyz")
RADII = {"Cu": 1.0, "O": 0.5, "H": 0.3, "C": 0.55, "N": 0.5}


@pytest.mark.parametrize("name", available_molecules())
def test_library_geometries(name):
    el, coords = get_molecule(name)
    assert len(el) == len(coords)
    if len(coords) > 1:
        assert pdist(coords).min() > 0.9                      # no unphysical contacts
    assert coords[:, 2].min() >= -1e-9                       # the molecule points away from the surface
    assert bond_length(name) > 1.0


def test_site_height_gives_bond_length():
    for site, rho in (("atop", 0.), ("bridge", 1.25), ("three-hollow", 2.5 / np.sqrt(3))):
        assert np.hypot(site_height(2.0, site, 2.5), rho) == pytest.approx(2.0)


def test_cover_surface_is_reproducible_and_overlap_free():
    el_o, o = get_molecule("OH")
    kw = dict(cutoff=3.1, thr_cn=12, el_adsorbate=el_o, coords_adsorbate=o, distance=1.9, atomic_radii=RADII,
              ratio=0.5, sites_type="three-hollow", verbose=False)
    el1, c1 = cover_surface(EL, COORDS, seed=4, **kw)
    el2, c2 = cover_surface(EL, COORDS, seed=4, **kw)
    assert el1 == el2 and np.array_equal(c1, c2)
    added = c1[len(EL):]
    assert len(added) > 0 and len(added) % 2 == 0
    assert cdist(added, COORDS).min() > 1.5
    assert np.array_equal(c1[:len(EL)], COORDS)


def test_cover_sites_on_chosen_sites():
    sites, directions = surface_sites(COORDS, 3.1, 12, "atop")
    assert len(sites) == 162
    el, coords = cover_sites(EL, COORDS, sites[:5], directions[:5], ["O"], np.zeros((1, 3)), 1.8, RADII,
                             seed=0, verbose=False)
    assert len(el) == len(EL) + 5
    assert np.allclose(np.sort(cdist(coords[-5:], sites[:5]).min(axis=1)), 1.8)


def fcc100_slab(n=4, layers=4, a=3.92, vacuum=10.0):
    """Periodic fcc(100) slab, periodic along x and y, with vacuum along z. Atoms straddle the x/y boundaries."""
    d = a / np.sqrt(2)
    pos = []
    for k in range(layers):
        shift = 0.5 * d * (k % 2)
        for i in range(n):
            for j in range(n):
                pos.append([i * d + shift, j * d + shift, vacuum + k * a / 2])
    box = np.array([n * d, n * d, 2 * vacuum + (layers - 1) * a / 2])
    return np.mod(np.array(pos) + [0.3, 0.3, 0], box), box


@pytest.mark.parametrize("site,per_face", [("atop", 16), ("bridge", 32), ("four-hollow", 16)])
def test_periodic_slab_has_no_side_sites(site, per_face):
    coords, box = fcc100_slab()
    sites, directions = surface_sites(coords, 3.3, 12, site, pbc=True, box=box)
    zmin, zmax = coords[:, 2].min(), coords[:, 2].max()
    top = np.isclose(sites[:, 2], zmax) & (directions[:, 2] > 0.99)
    bottom = np.isclose(sites[:, 2], zmin) & (directions[:, 2] < -0.99)
    assert top.sum() == per_face and bottom.sum() == per_face and len(sites) == 2 * per_face
    # site centers are inside the surface layer even for atoms across the periodic boundary
    from snow.descriptors.utils import minimum_image
    nearest = np.linalg.norm(minimum_image(sites[:, None, :] - coords[None], box), axis=-1).min(axis=1)
    assert nearest.max() < 2.8


def test_cover_surface_periodic_overlaps():
    coords, box = fcc100_slab()
    el = ["Pt"] * len(coords)
    el_new, c_new = cover_surface(el, coords, 3.3, 12, ["O"], np.zeros((1, 3)), 1.2, {"Pt": 1.0, "O": 0.6},
                                  sites_type="four-hollow", seed=0, verbose=False, pbc=True, box=box)
    from snow.descriptors.utils import minimum_image
    o = c_new[len(el):]
    assert len(o) == 32
    d = np.linalg.norm(minimum_image(o[:, None] - o[None], box), axis=-1)
    np.fill_diagonal(d, np.inf)
    assert d.min() > 1.2
