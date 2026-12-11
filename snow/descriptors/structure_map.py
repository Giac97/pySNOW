"""Structure maps: SOAP descriptors of many structures (or of the atoms of one structure), 2D embeddings, clustering
and farthest-point sampling.

* `soap`                    per-atom SOAP power spectra; dscribe if installed, otherwise a built-in numpy version
                            (Gaussian radial basis × real spherical harmonics)
* `structure_descriptors`   one (averaged) SOAP vector per structure, or the per-atom vectors of one structure
* `embed`                   2D map: PCA (always), t-SNE (scikit-learn, or a built-in exact numpy t-SNE), UMAP
                            (umap-learn)
* `cluster`                 k-means (automatic k by silhouette), DBSCAN (numpy), HDBSCAN (scikit-learn / hdbscan)
* `farthest_point_sampling` greedy selection of the most diverse points (e.g. frames for a training set)

Only numpy and scipy are required.
"""

import importlib.util
import math

import numpy as np
from scipy.spatial import cKDTree

from snow.descriptors.environments import _cutoff_function, kmeans, silhouette


def _have(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def available():
    """Optional packages found: {'dscribe': bool, 'umap': bool, 'sklearn': bool, 'hdbscan': bool}."""
    return {name: _have(name) for name in ("dscribe", "umap", "sklearn", "hdbscan")}


def embedding_methods():
    return ["PCA", "t-SNE"] + (["UMAP"] if _have("umap") else [])


def clustering_methods():
    return ["none", "k-means", "DBSCAN"] + (["HDBSCAN"] if _have("sklearn") or _have("hdbscan") else [])


# ---------------------------------------------------------------------------------------------------------------
# neighbours and SOAP
# ---------------------------------------------------------------------------------------------------------------

def _wrap(positions, cell, pbc):
    """Positions wrapped into the cell along the periodic directions."""
    frac = np.linalg.solve(cell.T, positions.T).T
    for d in range(3):
        if pbc[d]:
            frac[:, d] -= np.floor(frac[:, d])
    return frac @ cell


def neighbor_pairs(positions, cutoff, cell=None, pbc=(False, False, False)):
    """(i, j, vectors r_j - r_i, distances) of all pairs within the cutoff, periodic images included."""
    pos = np.asarray(positions, float)
    n = len(pos)
    images, index = pos, np.arange(n)
    if cell is not None and any(pbc):
        cell = np.asarray(cell, float)
        pos = _wrap(pos, cell, pbc)
        heights = abs(np.linalg.det(cell)) / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
        reps = [int(np.ceil(cutoff / h)) if p else 0 for h, p in zip(heights, pbc)]
        shifts = np.array([[a, b, c] for a in range(-reps[0], reps[0] + 1) for b in range(-reps[1], reps[1] + 1)
                           for c in range(-reps[2], reps[2] + 1)], float) @ cell
        images = (pos[None] + shifts[:, None]).reshape(-1, 3)
        index = np.tile(np.arange(n), len(shifts))
    pairs = cKDTree(pos).sparse_distance_matrix(cKDTree(images), cutoff, output_type="ndarray")
    keep = pairs["v"] > 1e-8
    i, j, d = pairs["i"][keep], pairs["j"][keep], pairs["v"][keep]
    return i, index[j], images[j] - pos[i], d


def _real_sph_harm(l_max, unit):
    """Real spherical harmonics of unit vectors, shape (n, (l_max+1)^2), ordered l = 0..l_max, m = -l..l."""
    from scipy.special import gammaln, lpmv
    cos_t = np.clip(unit[:, 2], -1.0, 1.0)
    phi = np.arctan2(unit[:, 1], unit[:, 0])
    out = np.empty((len(unit), (l_max + 1) ** 2))
    k = 0
    for l in range(l_max + 1):
        for m in range(-l, l + 1):
            am = abs(m)
            norm = math.sqrt((2 * l + 1) / (4 * math.pi) * math.exp(gammaln(l - am + 1) - gammaln(l + am + 1)))
            p = lpmv(am, l, cos_t)
            if m == 0:
                out[:, k] = norm * p
            elif m > 0:
                out[:, k] = math.sqrt(2) * norm * p * np.cos(am * phi)
            else:
                out[:, k] = math.sqrt(2) * norm * p * np.sin(am * phi)
            k += 1
    return out


def n_soap_features(n_species, n_max, l_max):
    k = n_species * n_max
    return k * (k + 1) // 2 * (l_max + 1)


def soap_numpy(elements, positions, r_cut=5.0, n_max=6, l_max=4, species=None, sigma=0.5, cell=None,
               pbc=(False, False, False), centers=None, normalize=True, chunk=20000):
    """Per-atom SOAP power spectra, numpy implementation (no external dependency).

    The neighbour density of each centre, ρ_Z(r) = Σ_j δ(Z, Z_j) fc(r_ij) δ(r - r_ij), is expanded on Gaussian
    radial functions g_n(r) (n_max centres from 0 to r_cut, width max(sigma, spacing / 2), i.e. the atomic Gaussian
    smearing is applied radially) and real spherical harmonics: c_Znlm = Σ_j fc(r_ij) g_n(r_ij) Y_lm(r̂_ij).
    The rotation invariant power spectrum is p_(Zn)(Z'n')l = π √(8 / (2l + 1)) Σ_m c_Znlm c_Z'n'lm with
    (Z, n) ≤ (Z', n'). It is not numerically identical to dscribe's SOAP but has the same structure and invariances.

    Parameters
    ----------
    elements, positions : arrays of the structure
    r_cut : float          cutoff radius (Å)
    n_max, l_max : int     radial and angular resolution
    species : list         species of the neighbour densities (default: those of the structure); atoms of other
                           species are ignored as neighbours
    sigma : float          Gaussian smearing of the atomic densities (Å)
    cell, pbc :            periodic cell (rows) and periodic directions
    centers : array        indices of the centre atoms (default all)
    normalize : bool       scale every power spectrum to unit length

    Returns
    -------
    (n_centers, n_features) array
    """
    from scipy.sparse import coo_matrix
    elements = np.asarray(elements).astype(str)
    positions = np.asarray(positions, float)
    species = sorted(set(elements.tolist())) if species is None else list(species)
    s_index = {s: i for i, s in enumerate(species)}
    n_s, n_lm = len(species), (l_max + 1) ** 2
    k = n_s * n_max
    centers = np.arange(len(positions)) if centers is None else np.asarray(centers, int)
    n_c = len(centers)
    if n_c == 0:
        return np.zeros((0, n_soap_features(n_s, n_max, l_max)))
    i, j, vec, d = neighbor_pairs(positions, r_cut, cell, pbc)
    codes = np.array([s_index.get(e, -1) for e in elements], int)
    slot = -np.ones(len(positions), int)
    slot[centers] = np.arange(n_c)
    keep = (codes[j] >= 0) & (slot[i] >= 0)
    ci, zj, vec, d = slot[i[keep]], codes[j[keep]], vec[keep], d[keep]
    r_n = np.linspace(0.0, r_cut, n_max)
    width = max(float(sigma), 0.5 * r_cut / max(n_max - 1, 1))
    coeff = np.zeros((n_c * k, n_lm))
    for start in range(0, len(d), chunk):
        sl = slice(start, start + chunk)
        dd = d[sl]
        radial = np.exp(-0.5 * ((dd[:, None] - r_n[None]) / width) ** 2) * _cutoff_function(dd, r_cut)[:, None]
        ylm = _real_sph_harm(l_max, vec[sl] / dd[:, None])
        rows = ((ci[sl] * n_s + zj[sl])[:, None] * n_max + np.arange(n_max)[None]).ravel()
        cols = np.repeat(np.arange(len(dd)), n_max)
        coeff += coo_matrix((radial.ravel(), (rows, cols)), shape=(n_c * k, len(dd))).tocsr() @ ylm
    coeff = coeff.reshape(n_c, k, n_lm)
    iu = np.triu_indices(k)
    feats, start = [], 0
    for l in range(l_max + 1):
        c = coeff[:, :, start:start + 2 * l + 1]
        start += 2 * l + 1
        p_l = np.einsum("akm,alm->akl", c, c)
        feats.append(math.pi * math.sqrt(8.0 / (2 * l + 1)) * p_l[:, iu[0], iu[1]])
    x = np.concatenate(feats, axis=1)
    if normalize:
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.where(norm > 0, norm, 1.0)
    return x


def soap_dscribe(elements, positions, r_cut=5.0, n_max=6, l_max=4, species=None, sigma=0.5, cell=None,
                 pbc=(False, False, False), centers=None, normalize=True):
    """Per-atom SOAP of dscribe (GTO radial basis); atoms of species not in `species` are removed first."""
    from ase import Atoms
    from dscribe.descriptors import SOAP
    elements = np.asarray(elements).astype(str)
    species = sorted(set(elements.tolist())) if species is None else list(species)
    centers = np.arange(len(elements)) if centers is None else np.asarray(centers, int)
    keep = np.isin(elements, species)
    new_index = np.cumsum(keep) - 1
    centers = centers[keep[centers]]
    periodic = cell is not None and any(pbc)
    atoms = Atoms(symbols=elements[keep].tolist(), positions=np.asarray(positions, float)[keep],
                  cell=cell if periodic else None, pbc=pbc if periodic else False)
    desc = SOAP(species=species, r_cut=r_cut, n_max=n_max, l_max=l_max, sigma=sigma, periodic=periodic,
                sparse=False)
    if len(centers) == 0:
        return np.zeros((0, desc.get_number_of_features()))
    x = np.asarray(desc.create(atoms, centers=new_index[centers].tolist()), float).reshape(len(centers), -1)
    if normalize:
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        x = x / np.where(norm > 0, norm, 1.0)
    return x


def soap(elements, positions, backend="auto", **kwargs):
    """Per-atom SOAP vectors; backend 'dscribe', 'numpy' or 'auto' (dscribe if installed)."""
    if backend == "dscribe" or (backend == "auto" and _have("dscribe")):
        return soap_dscribe(elements, positions, **kwargs)
    return soap_numpy(elements, positions, **kwargs)


def structure_descriptors(structures, r_cut=5.0, n_max=6, l_max=4, sigma=0.5, species=None, center_species=None,
                          backend="auto", average=True, normalize=True, progress=None, cancel=None):
    """SOAP descriptors of a list of structures.

    Parameters
    ----------
    structures : list of (elements, positions, cell or None, pbc) tuples
    species : list          density species (default: all the species found in the structures)
    center_species : list   only atoms of these species are centres (default all)
    average : bool          one averaged vector per structure (True) or the per-atom vectors (False)
    progress : callable     progress(fraction)
    cancel : threading.Event, optional

    Returns
    -------
    average=True: (n_structures, n_features) array; average=False: list of (n_centres, n_features) arrays
    """
    if species is None:
        species = sorted({str(e) for s in structures for e in np.asarray(s[0]).astype(str)})
    out = []
    for n, (elements, positions, cell, pbc) in enumerate(structures):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        elements = np.asarray(elements).astype(str)
        centers = None if not center_species else np.flatnonzero(np.isin(elements, list(center_species)))
        x = soap(elements, positions, backend, r_cut=r_cut, n_max=n_max, l_max=l_max, species=species, sigma=sigma,
                 cell=cell, pbc=tuple(pbc) if pbc is not None else (False,) * 3, centers=centers,
                 normalize=normalize)
        if average:
            x = x.mean(axis=0) if len(x) else np.zeros(x.shape[1])
            if normalize:
                norm = np.linalg.norm(x)
                x = x / norm if norm > 0 else x
        out.append(x)
        if progress is not None:
            progress((n + 1) / len(structures))
    return np.array(out) if average else out


# ---------------------------------------------------------------------------------------------------------------
# dimensionality reduction
# ---------------------------------------------------------------------------------------------------------------

def standardize(x):
    x = np.asarray(x, float)
    mu, sd = x.mean(0), x.std(0)
    return (x - mu) / np.where(sd > 1e-12, sd, 1.0)


def pca(x, n_components=2):
    """(scores, explained variance ratios) of the principal components of x (rows = samples)."""
    x = np.asarray(x, float)
    xc = x - x.mean(0)
    if len(x) < 2:
        return np.zeros((len(x), n_components)), np.zeros(n_components)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    var = s ** 2
    ratio = var / var.sum() if var.sum() > 0 else var
    y = u * s
    if y.shape[1] < n_components:
        y = np.hstack([y, np.zeros((len(y), n_components - y.shape[1]))])
        ratio = np.concatenate([ratio, np.zeros(n_components - len(ratio))])
    return y[:, :n_components], ratio[:n_components]


def _tsne_numpy(x, perplexity=30.0, iterations=750, seed=0, progress=None, cancel=None):
    """Exact t-SNE (van der Maaten & Hinton 2008) in numpy: O(N²) memory, fine up to a few thousand points."""
    n = len(x)
    rng = np.random.default_rng(seed)
    d2 = np.maximum(((x[:, None] - x[None]) ** 2).sum(-1), 0) if n <= 1500 else \
        np.maximum((x ** 2).sum(1)[:, None] + (x ** 2).sum(1)[None] - 2 * x @ x.T, 0)
    perplexity = min(perplexity, max((n - 1) / 3.0, 1.0))
    target = np.log(perplexity)
    p = np.zeros((n, n))
    for i in range(n):
        lo, hi, beta = 0.0, np.inf, 1.0
        di = np.delete(d2[i], i)
        di = di - di.min()
        for _ in range(64):
            w = np.exp(-di * beta)
            sw = w.sum()
            if sw <= 0:
                beta /= 2
                continue
            h = np.log(sw) + beta * (di * w).sum() / sw
            if abs(h - target) < 1e-5:
                break
            if h > target:
                lo = beta
                beta = beta * 2 if hi == np.inf else (beta + hi) / 2
            else:
                hi = beta
                beta = (beta + lo) / 2
        p[i, np.arange(n) != i] = w / max(w.sum(), 1e-300)
    p = (p + p.T) / (2 * n)
    p = np.maximum(p, 1e-12)
    y = rng.normal(0, 1e-4, (n, 2))
    velocity = np.zeros_like(y)
    gains = np.ones_like(y)
    lr = max(n / 12.0, 50.0)
    for it in range(iterations):
        if cancel is not None and cancel.is_set():
            raise InterruptedError("cancelled")
        exaggeration = 12.0 if it < 250 else 1.0
        momentum = 0.5 if it < 250 else 0.8
        sum_y = (y ** 2).sum(1)
        num = 1.0 / (1.0 + sum_y[:, None] + sum_y[None] - 2 * y @ y.T)
        np.fill_diagonal(num, 0.0)
        q = np.maximum(num / num.sum(), 1e-12)
        pq = (exaggeration * p - q) * num
        grad = 4.0 * ((np.diag(pq.sum(1)) - pq) @ y)
        gains = np.where(np.sign(grad) != np.sign(velocity), gains + 0.2, gains * 0.8).clip(0.01)
        velocity = momentum * velocity - lr * gains * grad
        y = y + velocity
        y -= y.mean(0)
        if progress is not None and it % 25 == 0:
            progress(it / iterations)
    return y


def embed(x, method="PCA", standardize_features=False, n_pca=50, perplexity=30.0, n_neighbors=15, min_dist=0.1,
          seed=0, progress=None, cancel=None):
    """2D embedding of the descriptors.

    Returns
    -------
    y : (n, 2) array
    info : dict with 'method', 'explained' (PCA variance ratios of the 2 axes for PCA) and 'backend'
    """
    x = np.asarray(x, float)
    if standardize_features:
        x = standardize(x)
    n = len(x)
    if n < 3 or method == "PCA":
        y, ratio = pca(x, 2)
        return y, {"method": "PCA", "explained": ratio.tolist(), "backend": "numpy"}
    # reduce noise and cost with PCA first
    z, _ = pca(x, min(n_pca, x.shape[1], n))
    if method == "UMAP":
        import umap
        reducer = umap.UMAP(n_components=2, n_neighbors=int(min(n_neighbors, n - 1)), min_dist=min_dist,
                            random_state=seed)
        return np.asarray(reducer.fit_transform(z)), {"method": "UMAP", "backend": "umap-learn"}
    if method == "t-SNE":
        if _have("sklearn"):
            from sklearn.manifold import TSNE
            y = TSNE(n_components=2, perplexity=min(perplexity, (n - 1) / 3.0), random_state=seed,
                     init="pca").fit_transform(z)
            return np.asarray(y), {"method": "t-SNE", "backend": "scikit-learn"}
        return _tsne_numpy(z, perplexity, seed=seed, progress=progress, cancel=cancel), \
            {"method": "t-SNE", "backend": "numpy (exact)"}
    raise ValueError(f"Unknown embedding '{method}'")


# ---------------------------------------------------------------------------------------------------------------
# clustering and sampling
# ---------------------------------------------------------------------------------------------------------------

def dbscan(x, eps=0.0, min_samples=5):
    """DBSCAN labels (-1 = noise); eps = 0 picks the median distance to the min_samples-th neighbour × 1.5."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.zeros(0, int), 0.0
    tree = cKDTree(x)
    if eps <= 0:
        k = min(min_samples, n - 1)
        eps = 1.5 * float(np.median(tree.query(x, k=k + 1)[0][:, -1])) if k >= 1 else 1.0
    neighbours = tree.query_ball_point(x, eps)
    core = np.array([len(nb) >= min_samples for nb in neighbours])
    labels = -np.ones(n, int)
    current = 0
    for i in range(n):
        if labels[i] != -1 or not core[i]:
            continue
        labels[i] = current
        stack = [i]
        while stack:
            p = stack.pop()
            if not core[p]:
                continue
            for q in neighbours[p]:
                if labels[q] == -1:
                    labels[q] = current
                    if core[q]:
                        stack.append(q)
        current += 1
    return labels, eps


def hdbscan_labels(x, min_cluster_size=5):
    try:
        from sklearn.cluster import HDBSCAN
        return HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(x)
    except ImportError:
        import hdbscan
        return hdbscan.HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(x)


def _relabel(labels):
    """Clusters numbered by decreasing size (noise stays -1)."""
    labels = np.asarray(labels, int)
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    mapping = {old: new for new, old in enumerate(order)}
    return np.array([mapping.get(l, -1) for l in labels], int)


def cluster(x, method="k-means", n_clusters=0, max_clusters=8, eps=0.0, min_samples=5, seed=0):
    """Cluster labels (0 = largest cluster, -1 = noise) and an info dict ('k', 'silhouette', 'eps')."""
    x = np.asarray(x, float)
    n = len(x)
    if method == "none" or n < 2:
        return np.zeros(n, int), {"k": 1}
    if method == "k-means":
        if n_clusters > 0:
            labels = kmeans(x, min(n_clusters, n), seed=seed)[0]
            sil = silhouette(x, labels) if len(set(labels.tolist())) > 1 else 0.0
        else:
            best = None
            for k in range(2, min(max_clusters, n - 1) + 1):
                labels = kmeans(x, k, seed=seed)[0]
                if len(set(labels.tolist())) < 2:
                    continue
                s = silhouette(x, labels)
                if best is None or s > best[1]:
                    best = (labels, s)
            labels, sil = best if best is not None else (np.zeros(n, int), 0.0)
        labels = _relabel(labels)
        return labels, {"k": int(labels.max() + 1), "silhouette": float(sil)}
    if method == "DBSCAN":
        labels, eps = dbscan(x, eps, min_samples)
        labels = _relabel(labels)
        return labels, {"k": int(labels.max() + 1), "eps": float(eps), "noise": int((labels < 0).sum())}
    if method == "HDBSCAN":
        labels = _relabel(hdbscan_labels(x, max(2, min_samples)))
        return labels, {"k": int(labels.max() + 1), "noise": int((labels < 0).sum())}
    raise ValueError(f"Unknown clustering '{method}'")


def farthest_point_sampling(x, n, start=None):
    """Indices of n points chosen greedily, each the farthest from those already chosen (start: the first one;
    default the point farthest from the mean)."""
    x = np.asarray(x, float)
    m = len(x)
    n = min(int(n), m)
    if n <= 0:
        return np.zeros(0, int)
    first = int(np.argmax(((x - x.mean(0)) ** 2).sum(1))) if start is None else int(start)
    chosen = [first]
    dist = ((x - x[first]) ** 2).sum(1)
    for _ in range(1, n):
        nxt = int(np.argmax(dist))
        if dist[nxt] <= 0:
            break
        chosen.append(nxt)
        dist = np.minimum(dist, ((x - x[nxt]) ** 2).sum(1))
    return np.array(chosen, int)


def reduced_space(x, n_components=20, standardize_features=False):
    """PCA-reduced descriptor space used for clustering and sampling (less noisy and faster than the full one)."""
    x = standardize(x) if standardize_features else np.asarray(x, float)
    return pca(x, min(n_components, x.shape[1], max(len(x), 1)))[0]


__all__ = ["available", "embedding_methods", "clustering_methods", "neighbor_pairs", "soap", "soap_numpy",
           "soap_dscribe", "structure_descriptors", "standardize", "pca", "embed", "dbscan", "cluster",
           "farthest_point_sampling", "reduced_space"]
