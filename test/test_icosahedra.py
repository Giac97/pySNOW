"""Shell-by-shell icosahedra (Canestrari, Nelli, Ferrando, Nat. Commun. 16, 1655 (2025))."""

import os

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist

from snow.build import icosahedra as ico

HERE = os.path.join(os.path.dirname(__file__), "icosahedra")
D = 2.89


def rotation(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    x, y, z = a
    c, s, C = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def icosahedral(P):
    """Invariance under the 5-fold axis through a vertex and the 3-fold axis through a facet."""
    tree = cKDTree(P)
    face = P[0] + P[1] + P[2]
    return all(tree.query(P @ R.T)[0].max() < 1e-6 for R in (rotation([0, 0, 1], 2 * np.pi / 5),
                                                               rotation(face, 2 * np.pi / 3)))


@pytest.mark.parametrize("h,k", [(0, 1), (0, 4), (1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (1, 4), (3, 3)])
def test_ck_shells(h, k):
    P = ico.ck_shell(D, h, k)
    T = h * h + k * k + h * k
    assert len(P) == 10 * T + 2
    assert pdist(P).min() > 0.9 * D
    assert np.allclose(np.linalg.norm(P[:12], axis=1), D * np.sin(2 * np.pi / 5) * np.sqrt(T))   # Eq. (2)
    assert ico.ck_shell_radius(D, h, k) == pytest.approx(D * np.sin(2 * np.pi / 5) * np.sqrt(T))
    assert icosahedral(P)


def test_enantiomers_have_the_same_geometry():
    for h, k in ((1, 2), (1, 3), (2, 3)):
        assert np.allclose(np.sort(pdist(ico.ck_shell(D, h, k))), np.sort(pdist(ico.ck_shell(D, k, h))))
        assert ico.handedness(h, k) != ico.handedness(k, h)


@pytest.mark.parametrize("h,k", [(1, 1), (1, 3), (2, 2), (2, 4), (3, 3), (3, 4), (3, 5), (4, 6), (5, 5), (4, 7)])
def test_anti_mackay_shells_are_complete_and_symmetric(h, k):
    # (3,3), (3,5), (5,5) (even m) and (4,6) (m = n = 3) were incomplete or failed in the original icobuild code
    n, m = ico.am_indices(h, k)
    P = ico.am_shell(D, n, m)
    assert len(P) == ico.am_shell_size(n, m)
    assert pdist(P).min() > 0.9 * D
    assert icosahedral(P)


def test_anti_mackay_on_mackay_cores():
    # anti-Mackay shells (1, k) covering Mackay icosahedra: 13 -> 45, 55 -> 127, 147 -> 279
    for k, total in ((1, 45), (2, 127), (3, 279)):
        shells = [ico.Shell(0, j) for j in range(k + 1)] + [ico.Shell(1, k, kind="am")]
        shells[-1].d = shells[-2].d * 1.02  # slightly larger outer particles
        assert len(ico.build_icosahedron(shells)[0]) == total


def test_magic_numbers():
    assert [len(ico.build_icosahedron([ico.Shell(*hk) for hk in ico.mackay_path(i)])[0]) for i in range(1, 6)] == \
        [ico.mackay_magic_number(i) for i in range(1, 6)] == [1, 13, 55, 147, 309]
    sizes = [len(ico.build_icosahedron([ico.Shell(*hk) for hk in ico.bg_path(i)])[0]) for i in range(1, 7)]
    assert sizes == [ico.bg_path_magic_number(i) for i in range(1, 7)] == [1, 13, 45, 117, 239, 431]   # Eq. (4)


def test_reference_structures_of_icobuild():
    def read(name):
        lines = open(os.path.join(HERE, name)).read().split("\n")
        n = int(lines[0])
        return np.array([[float(x) for x in ln.split()[1:4]] for ln in lines[2:2 + n]])
    ref = read("Cu72.xyz")
    assert cKDTree(ico.ck_shell(D, 1, 2)).query(ref)[0].max() < 1e-4
    _, positions = ico.build_icosahedron([ico.Shell(0, 0, "Au", D), ico.Shell(0, 1, "Au", D)])
    assert cKDTree(positions).query(read("Au13.xyz"))[0].max() < 1e-4


def test_classes_paths_and_checks(tmp_path):
    assert [ico.shell_class(*hk) for hk in ((0, 0), (0, 3), (2, 2), (1, 3))] == ["centre", "MC", "BG", "Ch1"]
    assert ico.step_kind((0, 4), (0, 5)) == "class-conserving" and ico.step_kind((0, 4), (1, 4)) == "class-changing"
    assert ico.optimal_mismatch((0, 4), (0, 5)) == pytest.approx(
        (2 * np.sin(2 * np.pi / 5) * 4 + 1) / (2 * np.sin(2 * np.pi / 5) * 5 - 1) - 1)   # Eq. (3), ξ = 0
    issues = ico.check_shells([ico.Shell(0, 0), ico.Shell(0, 2), ico.Shell(1, 1)])
    assert any(level == "error" for level, _ in issues) and any(level == "warning" for level, _ in issues)
    with pytest.raises(ValueError):
        ico.build_icosahedron([ico.Shell(0, 0), ico.Shell(0, 2), ico.Shell(1, 1)])
    shells = [ico.Shell(0, 0, "Na", 3.66), ico.Shell(0, 1, "Na", 3.66), ico.Shell(1, 1, "K", 4.53, "am")]
    ico.write_parameters(tmp_path / "p.in", shells)
    assert ico.read_parameters(tmp_path / "p.in") == shells
