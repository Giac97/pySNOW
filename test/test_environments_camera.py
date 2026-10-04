"""ML environment learning (fingerprints, clustering, outliers) and camera paths for movies."""

import numpy as np
import pytest

from snow.descriptors import environments as E
from snow.gui.core import camera_path as C


def _ico(shells=4):
    ase_cluster = pytest.importorskip("ase.cluster")
    a = ase_cluster.Icosahedron("Au", shells)
    return a.get_chemical_symbols(), a.positions


def test_fingerprints_invariance_and_periodic():
    el, pos = _ico()
    x, names = E.fingerprints(el, pos, 3.6)
    assert x.shape == (len(pos), len(names)) and len(names) == 12 + 10
    rot = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    perm = np.random.default_rng(1).permutation(len(pos))
    x2, _ = E.fingerprints(np.array(el)[perm], (pos @ rot.T)[perm], 3.6)
    assert np.allclose(x2, x[perm], atol=1e-9)                        # rotations and atom order
    bulk = pytest.importorskip("ase.build").bulk("Cu", "fcc", a=3.61, cubic=True).repeat(3)
    xb, _ = E.fingerprints(bulk.get_chemical_symbols(), bulk.positions, 3.0, cell=bulk.cell.array, pbc=(True,) * 3)
    assert np.ptp(xb, axis=0).max() < 1e-9                             # all atoms equivalent with periodicity


def test_clustering_ico_and_vacancy_outliers():
    el, pos = _ico(5)
    x, _ = E.fingerprints(el, pos, 3.6)
    m = E.EnvironmentModel().fit(x)
    cn = np.array([len(n) - 1 for n in __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(pos)
                   .query_ball_point(pos, 3.2)])
    for k in range(m.k):                                              # every cluster has a single coordination
        assert len(set(cn[m.labels == k].tolist())) == 1
    assert m.predict(x)[1].max() < 1e-6
    bulk = pytest.importorskip("ase.build").bulk("Cu", "fcc", a=3.61, cubic=True).repeat(4)
    bulk.positions += np.random.default_rng(0).normal(0, 0.03, bulk.positions.shape)
    xb, _ = E.fingerprints(bulk.get_chemical_symbols(), bulk.positions, 3.0, cell=bulk.cell.array,
                           pbc=(True,) * 3)
    model = E.EnvironmentModel(n_clusters=1).fit(xb)
    v = bulk.copy()
    del v[0]
    xv, _ = E.fingerprints(v.get_chemical_symbols(), v.positions, 3.0, cell=v.cell.array, pbc=(True,) * 3)
    _, score, _ = model.predict(xv)
    L = 4 * 3.61
    d = np.linalg.norm((v.positions - bulk.positions[0] + L / 2) % L - L / 2, axis=1)
    assert set(np.argsort(-score)[:12]) == set(np.flatnonzero(d < 2.8))
    assert score[d < 2.8].min() > 3 > np.median(score[d > 4])


def test_kmeans_silhouette():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2))])
    labels, centers, _ = E.kmeans(x, 2)
    assert len(set(labels[:50].tolist())) == 1 and labels[0] != labels[-1]
    assert E.silhouette(x, labels) > 0.9


def test_environment_modifier_reference_frame(tmp_path):
    pytest.importorskip("PySide6")
    from snow.gui.core import modifiers  # noqa: F401
    from snow.gui.core.io import open_source
    from snow.gui.core.pipeline import REGISTRY, Pipeline
    el, pos = _ico(4)
    rng = np.random.default_rng(1)
    with open(tmp_path / "t.xyz", "w") as fh:
        for amp in (0.0, 0.05, 0.3):
            p = pos + rng.normal(0, amp, pos.shape)
            fh.write(f"{len(p)}\n\n" + "".join(f"Au {a} {b} {c}\n" for a, b, c in p))
    pipe = Pipeline(open_source(str(tmp_path / "t.xyz")),
                    [REGISTRY["EnvironmentLearning"](fit_on="reference frame", reference=0)])
    outs = [pipe.evaluate(i)[0] for i in range(3)]
    assert outs[0].attributes["Outliers"] == 0 and outs[2].attributes["Outliers"] == len(pos)
    assert np.median(outs[1].properties["Outlier score"]) < 3
    assert "Environment map (PCA)" in outs[0].tables and outs[0].properties["Color"].shape == (len(pos), 3)


def test_orbit_and_keyframes():
    s = {"position": [0, 0, 10], "focal_point": [0, 0, 0], "view_up": [0, 1, 0], "view_angle": 30,
         "parallel_scale": 5}
    o = C.orbit(s, 4)
    assert np.allclose([x["position"] for x in o], [[0, 0, 10], [10, 0, 0], [0, 0, -10], [-10, 0, 0]], atol=1e-9)
    assert all(abs(np.linalg.norm(x["position"]) - 10) < 1e-9 for x in C.orbit(s, 30, elevation=25))
    b = {"position": [10, 0, 0], "focal_point": [1, 0, 0], "view_up": [0, 1, 0], "view_angle": 30,
         "parallel_scale": 10}
    p = C.CameraPath([C.Keyframe(s, duration=2, frame=0), C.Keyframe(b, hold=1, frame=20)])
    assert p.total_time() == 3 and np.allclose(p.camera_at(3)["position"], b["position"])
    mid = p.camera_at(1.0)
    assert abs(mid["parallel_scale"] - np.sqrt(50)) < 1e-6                   # geometric zoom interpolation
    assert abs(np.linalg.norm(np.subtract(mid["position"], mid["focal_point"])) - np.sqrt(90)) < 1e-9   # arcs around
    assert [p.frame_at(t) for t in (0, 1, 2, 3)] == [0, 10, 20, 20]
    assert len(p.sample(10)) == 31
    assert C.CameraPath.from_dict(p.to_dict()).total_time() == 3
    assert C.trajectory_frames([0, 1, 2], 6) == [0, 0, 1, 1, 2, 2]
