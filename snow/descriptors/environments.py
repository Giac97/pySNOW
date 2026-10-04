"""Machine-learning analysis of local atomic environments, with numpy/scipy only.

* `fingerprints`: per-atom descriptor of the neighbourhood within a cutoff, invariant to rotations and to the order
  of the neighbours: Gaussian-smeared radial distributions, one channel per neighbour element (like ACSF G2 / the
  radial part of SOAP), and a bond-angle (cos θ) distribution of the neighbour pairs; smooth cosine cutoff.
* `EnvironmentModel`: standardization + PCA, clustering (k-means with k chosen by silhouette, or hierarchical Ward),
  and an outlier score (mean distance to the nearest learned environments of the same cluster, in units of its
  typical value).
  Fitted on one frame (or several), it is applied to every frame of a trajectory, so that the fraction of each kind
  of environment and the defects can be followed in time.
"""

import numpy as np
from scipy.spatial import cKDTree


def _neighbors(positions, cutoff, cell=None, pbc=(False, False, False)):
    """(i, vectors r_j - r_i, distances) of all neighbours within the cutoff (periodic images included)."""
    pos = np.asarray(positions, float)
    n = len(pos)
    images, index = pos, np.arange(n)
    if cell is not None and any(pbc):
        cell = np.asarray(cell, float)
        heights = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
        reps = [int(np.ceil(cutoff / h)) if p else 0 for h, p in zip(heights, pbc)]
        shifts = np.array([[a, b, c] for a in range(-reps[0], reps[0] + 1) for b in range(-reps[1], reps[1] + 1)
                           for c in range(-reps[2], reps[2] + 1)], float) @ cell
        images = (pos[None] + shifts[:, None]).reshape(-1, 3)
        index = np.tile(np.arange(n), len(shifts))
    pairs = cKDTree(pos).sparse_distance_matrix(cKDTree(images), cutoff, output_type="ndarray")
    keep = pairs["v"] > 1e-8
    i, j, d = pairs["i"][keep], pairs["j"][keep], pairs["v"][keep]
    del index
    return i, images[j] - pos[i], d


def _cutoff_function(r, rc):
    return 0.5 * (np.cos(np.pi * np.clip(r / rc, 0, 1)) + 1)


def fingerprints(elements, positions, cutoff=4.0, n_radial=12, n_angular=10, species=None, cell=None,
                 pbc=(False, False, False), chunk=4000):
    """(n_atoms, len(species)·n_radial + n_angular) descriptors and the feature names."""
    el = np.asarray(elements).astype(str)
    species = list(species) if species is not None else sorted(set(el.tolist()))
    n = len(el)
    i, vec, d = _neighbors(positions, cutoff, cell, pbc)
    jel = np.empty(len(i), dtype=el.dtype)
    # element of every neighbour: recompute from the vector (images keep the element of their atom)
    pos = np.asarray(positions, float)
    tree = cKDTree(pos)
    target = pos[i] + vec
    if cell is not None and any(pbc):
        inv = np.linalg.inv(np.asarray(cell, float))
        frac = target @ inv
        frac -= np.floor(frac) * np.asarray(pbc, float)
        target = frac @ np.asarray(cell, float)
        pos_w = pos @ inv
        pos_w -= np.floor(pos_w) * np.asarray(pbc, float)
        tree = cKDTree(pos_w @ np.asarray(cell, float))
    jel = el[tree.query(target)[1]]
    fc = _cutoff_function(d, cutoff)
    mu = np.linspace(0.5, cutoff, n_radial)
    width = (mu[1] - mu[0]) if n_radial > 1 else cutoff / 4
    feats, names = [], []
    for s in species:
        m = jel == s
        g = np.exp(-0.5 * ((d[m, None] - mu[None]) / width) ** 2) * fc[m, None]
        radial = np.zeros((n, n_radial))
        np.add.at(radial, i[m], g)
        feats.append(radial)
        names += [f"G({s}, {x:.2f} Å)" for x in mu]
    # angular: cos θ of every pair of neighbours of each atom, weighted by fc(r_ij) fc(r_ik)
    order = np.argsort(i, kind="stable")
    i, vec, d, fc = i[order], vec[order], d[order], fc[order]
    starts = np.searchsorted(i, np.arange(n + 1))
    centers = np.linspace(-1, 1, n_angular)
    aw = 2.0 / max(n_angular - 1, 1)
    angular = np.zeros((n, n_angular))
    unit = vec / d[:, None]
    for a0 in range(0, n, chunk):
        a1 = min(n, a0 + chunk)
        for a in range(a0, a1):
            s0, s1 = starts[a], starts[a + 1]
            if s1 - s0 < 2:
                continue
            u = unit[s0:s1]
            w = fc[s0:s1]
            cos = u @ u.T
            iu = np.triu_indices(len(u), 1)
            c, ww = cos[iu], (w[:, None] * w[None, :])[iu]
            angular[a] = (np.exp(-0.5 * ((c[:, None] - centers[None]) / aw) ** 2) * ww[:, None]).sum(0)
    feats.append(angular)
    names += [f"A(cos {x:+.2f})" for x in centers]
    return np.hstack(feats), names


# --------------------------------------------------------------------------------------------
# Unsupervised learning
# --------------------------------------------------------------------------------------------

def kmeans(x, k, n_init=4, iterations=100, seed=0):
    """(labels, centroids, inertia) of k-means with k-means++ seeding (best of n_init)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centers = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d2 = np.min(((x[:, None] - np.array(centers)[None]) ** 2).sum(-1), axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else None
            centers.append(x[rng.choice(len(x), p=p)])
        c = np.array(centers)
        for _ in range(iterations):
            labels = cKDTree(c).query(x)[1]
            new = np.array([x[labels == j].mean(0) if np.any(labels == j) else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        inertia = float(((x - c[labels]) ** 2).sum())
        if best is None or inertia < best[2]:
            best = (labels, c, inertia)
    return best


def silhouette(x, labels, sample=2000, seed=0):
    """Mean silhouette coefficient (on a random sample of points)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), min(sample, len(x)), replace=False)
    xs, ls = x[idx], labels[idx]
    if len(set(ls.tolist())) < 2:
        return -1.0
    dist = np.sqrt(((xs[:, None] - xs[None]) ** 2).sum(-1))
    out = []
    for p in range(len(xs)):
        same = ls == ls[p]
        same[p] = False
        a = dist[p, same].mean() if same.any() else 0.0
        b = min(dist[p, ls == other].mean() for other in set(ls.tolist()) if other != ls[p])
        out.append((b - a) / max(a, b) if max(a, b) > 0 else 0.0)
    return float(np.mean(out))


def _ordered(labels, centroids):
    """Relabel clusters by decreasing size (cluster 0 = most common environment)."""
    sizes = np.bincount(labels, minlength=len(centroids))
    order = np.argsort(-sizes, kind="stable")
    remap = np.empty(len(order), int)
    remap[order] = np.arange(len(order))
    return remap[labels], centroids[order]


class EnvironmentModel:
    """Standardization + PCA + clustering + outlier scores of descriptors, fitted once and applied to any frame."""

    def __init__(self, n_clusters=0, method="kmeans", max_clusters=8, n_components=10, k_neighbors=5, seed=0):
        self.n_clusters, self.method, self.max_clusters = n_clusters, method, max_clusters
        self.n_components, self.k_neighbors, self.seed = n_components, k_neighbors, seed

    def fit(self, x):
        x = np.asarray(x, float)
        self.mean = x.mean(0)
        # spread of every feature, at least 5 % of its typical magnitude: features (nearly) constant in the
        # training structure (e.g. a perfect crystal) must not turn small thermal changes into huge distances
        magnitude = np.abs(x).mean(0)
        self.scale = np.maximum(x.std(0), np.maximum(0.05 * magnitude, 0.02 * float(np.abs(x).mean())))
        self.scale[self.scale < 1e-9] = 1.0
        z = (x - self.mean) / self.scale
        _u, sv, vt = np.linalg.svd(z - z.mean(0), full_matrices=False)
        self.components = vt[: min(self.n_components, len(vt))]
        var = sv ** 2
        self.explained = var[: len(self.components)] / var.sum() if var.sum() > 0 else np.zeros(len(self.components))
        y = self.project(x)
        if self.n_clusters > 0:
            ks = [self.n_clusters]
        else:
            ks = list(range(2, max(3, min(self.max_clusters, len(x) - 1) + 1)))
        best = None
        for k in ks:
            labels, centroids = self._cluster(y, k)
            score = silhouette(y, labels, seed=self.seed) if len(ks) > 1 else 0.0
            if best is None or score > best[0] + 0.02:       # prefer fewer clusters unless clearly better
                best = (score, k, labels, centroids)
        self.silhouette, self.k = best[0], best[1]
        self.labels, self.centroids = _ordered(best[2], best[3])
        # outliers: mean distance to the k nearest training environments of the same cluster (a unique but
        # regular environment, e.g. the centre of a cluster, is its own neighbour), in units of the typical value
        # for the training set, at least a tenth of the distance between the cluster centres
        self._trees = {c: cKDTree(y[self.labels == c]) for c in range(len(self.centroids))}
        typical = self._knn(y, self.labels, exclude_self=True)
        spread = float(np.median(typical))
        if len(self.centroids) > 1:
            cd = np.linalg.norm(self.centroids[:, None] - self.centroids[None], axis=-1)
            between = float(np.median(cd[np.triu_indices(len(cd), 1)]))
        else:
            between = 0.0
        self.reference_distance = max(spread, 0.1 * between, 0.05)
        return self

    def _knn(self, y, labels, exclude_self=False):
        out = np.zeros(len(y))
        for c, tree in self._trees.items():
            m = labels == c
            if not m.any():
                continue
            k = min(self.k_neighbors + (1 if exclude_self else 0), tree.n)
            d, _ = tree.query(y[m], k=k)
            d = d.reshape(m.sum(), -1)
            if exclude_self and d.shape[1] > 1:
                d = d[:, 1:]
            out[m] = d.mean(1)
        return out

    def _cluster(self, y, k):
        if self.method == "ward":
            from scipy.cluster.hierarchy import fcluster, linkage
            sample = y if len(y) <= 4000 else y[np.random.default_rng(self.seed).choice(len(y), 4000, replace=False)]
            tree = linkage(sample, "ward")
            lab_s = fcluster(tree, k, "maxclust") - 1
            centroids = np.array([sample[lab_s == j].mean(0) for j in range(lab_s.max() + 1)])
            labels = cKDTree(centroids).query(y)[1]
            return labels, centroids
        labels, centroids, _ = kmeans(y, k, seed=self.seed)
        return labels, centroids

    def project(self, x):
        z = (np.asarray(x, float) - self.mean) / self.scale
        return z @ self.components.T

    def predict(self, x):
        """(cluster labels, outlier scores, projections) of descriptors (e.g. of another frame)."""
        y = self.project(x)
        labels = cKDTree(self.centroids).query(y)[1]
        return labels, self._knn(y, labels) / self.reference_distance, y
