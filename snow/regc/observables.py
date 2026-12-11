"""Observables recorded with every REGC sample, next to the energy U and the number N of exchangeable atoms.

`SurfaceClassifier` splits the N gas atoms of a slab replica into adsorbed, subsurface and gas-phase atoms from
the current geometry (after the diffusion moves of the step):

* gas: no substrate atom within `r_bond` (also atoms bound only to other adsorbates, e.g. physisorbed layers);
* subsurface: bound, and more than `subsurface_tol` below the mean height of the (current) top layer;
* adsorbed: the others,

and the adsorbed atoms by site, from the in-plane distances to the top-layer atoms (a = their nearest-neighbour
distance): on top (one atom closer than 0.3 a), bridge (2 atoms closer than 0.78 a), three-fold hollow (3; hcp if
a second-layer atom lies below, fcc otherwise) and four-fold hollow (4); anything else is counted in N_ads only.

MBAR reweights any recorded observable with the weights of (U, N), so ⟨N_ads⟩(T, p) is as exact as ⟨N⟩(T, p).
The classifier is a small picklable object attached to the system (`system.observer`), so it also runs in the
worker processes of a parallel run.

`ClusterClassifier` does the same for a nanoparticle (`ClusterSystem`): adsorbed / subsurface (interior) / gas,
the adsorbed atoms by region of the cluster (vertex, edge, (111)- and (100)-like facets, from `cluster_surface`:
coordination and the facets of the convex hull) and by site type (top, bridge, three- and four-fold hollow).
"""

import numpy as np
from scipy.spatial import cKDTree

# bond cutoff gas atom - substrate atom (Å) when not given: ~1.3x a typical adsorption bond length
DEFAULT_BOND = {"H": 2.2, "O": 2.6, "N": 2.5, "C": 2.6, "F": 2.5, "Cl": 3.0, "S": 3.0}
CLASSES = ("N_ads", "N_sub", "N_gas")
SITES = ("top", "bridge", "fcc", "hcp", "hollow4")
OBSERVABLES = CLASSES + SITES
# per-atom codes (final states, replica grid): -1 slab, 0 adsorbed (other site), 1 subsurface, 2 gas,
# 3 top, 4 bridge, 5 fcc, 6 hcp, 7 four-fold hollow
SITE_CODES = {"slab": -1, "adsorbed": 0, "subsurface": 1, "gas": 2, "top": 3, "bridge": 4, "fcc": 5, "hcp": 6,
              "hollow4": 7}


def nn_distance_xy(xy, Lx, Ly):
    """Nearest-neighbour distance among in-plane positions (periodic in x, y)."""
    if len(xy) < 2:
        return min(Lx, Ly)
    d = xy[:, None, :] - xy[None, :, :]
    d[..., 0] -= Lx * np.round(d[..., 0] / Lx)
    d[..., 1] -= Ly * np.round(d[..., 1] / Ly)
    r = np.hypot(d[..., 0], d[..., 1])
    r[np.diag_indices(len(xy))] = np.inf
    return float(np.min(r))


class SurfaceClassifier:
    names = OBSERVABLES

    def __init__(self, top_layer, Lx, Ly, r_bond, subsurface_tol=0.5, second_layer=(), a=None):
        """top_layer / second_layer: indices of the top / second layer atoms in the substrate block [frozen atoms,
        relaxing atoms]; a: in-plane nearest-neighbour distance of the top layer (for the sites)."""
        self.top_layer = np.asarray(top_layer, int)
        self.second_layer = np.asarray(second_layer, int)
        self.Lx, self.Ly = float(Lx), float(Ly)
        self.r_bond = float(r_bond)
        self.subsurface_tol = float(subsurface_tol)
        self.a = float(a) if a else None

    def _xy(self, d):
        d = np.array(d, float)
        d[..., 0] -= self.Lx * np.round(d[..., 0] / self.Lx)
        d[..., 1] -= self.Ly * np.round(d[..., 1] / self.Ly)
        return d

    def classify(self, system):
        """Code of every gas atom (SITE_CODES): adsorbed atoms get their site code when it is recognized."""
        gas = np.asarray(system.positions, float).reshape(-1, 3)
        if not len(gas):
            return np.zeros(0, int)
        metal = np.concatenate([np.asarray(system.frozen_positions, float).reshape(-1, 3),
                                np.asarray(system.substrate_positions, float).reshape(-1, 3)])
        if not len(metal):
            return np.full(len(gas), 2, int)
        d = self._xy(gas[:, None, :] - metal[None, :, :])
        bonded = (np.einsum("ijk,ijk->ij", d, d) <= self.r_bond ** 2).any(axis=1)
        top_idx = self.top_layer[self.top_layer < len(metal)]
        top = metal[top_idx]
        z_surface = float(top[:, 2].mean()) if len(top) else float(metal[:, 2].max())
        out = np.where(bonded, 0, 2)
        out[bonded & (gas[:, 2] < z_surface - self.subsurface_tol)] = 1
        if self.a and len(top):
            ads = np.flatnonzero(out == 0)
            if len(ads):
                dt = self._xy(gas[ads, None, :2] - top[None, :, :2])
                r = np.sort(np.hypot(dt[..., 0], dt[..., 1]), axis=1)
                n_close = np.sum(r < 0.78 * self.a, axis=1)
                code = np.zeros(len(ads), int)
                code[r[:, 0] < 0.3 * self.a] = 3
                rest = code == 0
                code[rest & (n_close == 2)] = 4
                code[rest & (n_close == 4)] = 7
                three = rest & (n_close == 3)
                if three.any():
                    second = metal[self.second_layer[self.second_layer < len(metal)]]
                    hcp = np.zeros(int(three.sum()), bool)
                    if len(second):
                        ds = self._xy(gas[ads[three], None, :2] - second[None, :, :2])
                        hcp = np.hypot(ds[..., 0], ds[..., 1]).min(axis=1) < 0.3 * self.a
                    code[np.flatnonzero(three)] = np.where(hcp, 6, 5)
                out[ads] = code
        return out

    def counts(self, codes):
        c = np.asarray(codes)
        ads = np.isin(c, [0, 3, 4, 5, 6, 7])
        return (int(ads.sum()), int(np.sum(c == 1)), int(np.sum(c == 2)),
                int(np.sum(c == 3)), int(np.sum(c == 4)), int(np.sum(c == 5)), int(np.sum(c == 6)),
                int(np.sum(c == 7)))

    def __call__(self, system):
        return self.counts(self.classify(system))


# =============================================================================
# Nanoparticles
# =============================================================================
# site classes of a cluster's surface atoms and adsorption sites, and the site types
CLUSTER_REGIONS = ("vertex", "edge", "facet111", "facet100")
CLUSTER_SITES = ("top", "bridge", "hollow3", "hollow4")
CLUSTER_OBSERVABLES = CLASSES + CLUSTER_REGIONS + CLUSTER_SITES
# per-atom site-type codes of a cluster (final states): as SITE_CODES, plus 8 = three-fold hollow; the region
# (1 vertex, 2 edge, 3 facet(111), 4 facet(100), 0 other / not adsorbed) in a second array
CLUSTER_SITE_CODES = {"slab": -1, "adsorbed": 0, "subsurface": 1, "gas": 2, "top": 3, "bridge": 4, "hollow4": 7,
                      "hollow3": 8}
REGION_CODES = {"other": 0, "vertex": 1, "edge": 2, "facet111": 3, "facet100": 4}


def coordination(positions, cutoff):
    """(coordination numbers, neighbour lists) of a non-periodic set of atoms."""
    pos = np.asarray(positions, float)
    if not len(pos):
        return np.zeros(0, int), []
    # KD-tree candidates (slightly padded), then the exact `distance < cutoff` test on them
    cand = cKDTree(pos).query_ball_point(pos, cutoff * (1.0 + 1e-9), return_sorted=True)
    neigh = []
    for i, c in enumerate(cand):
        c = np.asarray(c, int)
        c = c[c != i]
        neigh.append(c[np.linalg.norm(pos[c] - pos[i], axis=-1) < cutoff])
    return np.array([len(c) for c in neigh], int), neigh


def nn_distance(positions):
    """Nearest-neighbour distance (most frequent shortest bond, robust to a few short contacts)."""
    pos = np.asarray(positions, float)
    if len(pos) < 2:
        return 2.75
    return float(np.median(cKDTree(pos).query(pos, k=2)[0][:, 1]))


def cluster_surface(positions, cutoff_factor=1.2, surface_cn=10, facet_angle_deg=10.0, plane_tol=0.35):
    """Surface analysis of a nanoparticle (non-periodic positions).

    Surface atoms: coordination below or equal to `surface_cn` (neighbours within `cutoff_factor` times the
    nearest-neighbour distance a; bulk fcc has 12). Facets: the planes of the convex hull of the surface atoms,
    merged when their normals differ by less than `facet_angle_deg`; a surface atom within `plane_tol` of a facet
    plane belongs to it; a facet is (111)-like if it contains a nearest-neighbour triangle, (100)-like otherwise.
    Region of a surface atom: in one facet → that facet type; in two → edge; in three or more → vertex; on no
    hull plane (concave sites) → by coordination (≤6 vertex, 7-8 edge, ≥9 facet(111)).

    Returns a dict: a, cn (all atoms), surface (indices), shell (depth of every atom in layers from the surface,
    0 = surface), region (per surface atom, a CLUSTER_REGIONS name), facets [{normal, offset, type, atoms}],
    region_counts."""
    pos = np.asarray(positions, float)
    a = nn_distance(pos)
    cn, neigh = coordination(pos, cutoff_factor * a)
    surface = np.flatnonzero(cn <= surface_cn)
    if not len(surface):
        surface = np.argsort(-np.linalg.norm(pos - pos.mean(axis=0), axis=1))[:max(1, len(pos) // 2)]
    # depth: breadth-first layers from the surface through the neighbour graph
    shell = np.full(len(pos), -1, int)
    shell[surface] = 0
    front, depth = list(surface), 0
    while front:
        depth += 1
        nxt = [j for i in front for j in neigh[i] if shell[j] < 0]
        nxt = list(dict.fromkeys(nxt))
        for j in nxt:
            shell[j] = depth
        front = nxt
    shell[shell < 0] = depth          # disconnected atoms: deepest
    facets = []
    in_facets = {int(i): [] for i in surface}
    try:
        from scipy.spatial import ConvexHull
        hull = ConvexHull(pos[surface]) if len(surface) >= 4 else None
    except Exception:                     # no scipy, flat or tiny clusters
        hull = None
    if hull is not None:
        cos_tol = np.cos(np.radians(facet_angle_deg))
        planes = []
        for eq in hull.equations:
            n, off = eq[:3], -eq[3]
            for pl in planes:
                if pl["normal"] @ n > cos_tol and abs(pl["offset"] - off) < plane_tol:
                    pl["n_sum"] += n
                    break
            else:
                planes.append({"normal": n.copy(), "offset": off, "n_sum": n.copy()})
        sp = pos[surface]
        for pl in planes:
            n = pl["n_sum"] / np.linalg.norm(pl["n_sum"])
            on = np.abs(sp @ n - np.max(sp @ n)) < plane_tol
            atoms = surface[on]
            if len(atoms) < 3:
                continue
            nb = set(map(int, atoms))
            tri = any(len(set(map(int, neigh[i])) & nb & set(map(int, neigh[j]))) > 0
                      for i in atoms for j in neigh[i] if int(j) in nb)
            facets.append({"normal": n.tolist(), "offset": float(np.max(sp @ n)),
                           "type": "facet111" if tri else "facet100", "atoms": [int(i) for i in atoms]})
            for i in atoms:
                in_facets[int(i)].append(len(facets) - 1)
    region = []
    for i in surface:
        f = in_facets[int(i)]
        if len(f) == 1:
            region.append(facets[f[0]]["type"])
        elif len(f) == 2:
            region.append("edge")
        elif len(f) >= 3:
            region.append("vertex")
        else:
            region.append("vertex" if cn[i] <= 6 else "edge" if cn[i] <= 8 else "facet111")
    counts = {r: int(sum(1 for x in region if x == r)) for r in CLUSTER_REGIONS}
    return {"a": a, "cn": cn, "surface": surface, "shell": shell, "region": region, "facets": facets,
            "in_facets": in_facets, "region_counts": counts}


class ClusterClassifier:
    """Adsorbed / subsurface / gas atoms on a nanoparticle, by region and by site.

    * gas: no cluster atom within `r_bond`;
    * subsurface (interior): bound, but to no surface atom, or lying more than `subsurface_tol` below the local
      surface (the mean position of the bonded surface atoms, along the outward normal from the cluster's
      centroid through them);
    * adsorbed: the others. Site type from the surface atoms within 1.3x the shortest gas-surface distance: one →
      top, two → bridge, three → three-fold hollow, four → four-fold hollow; region (CLUSTER_REGIONS) from the
      region of those atoms: a top site takes its atom's region; a bridge between atoms sharing two facets is an
      edge bridge, sharing one facet a bridge on that facet; a three-fold (four-fold) hollow lies on the facet its
      atoms share, (111)-like ((100)-like) when there is none; a site whose atoms share no facet takes the least
      coordinated region of its atoms (e.g. a bridge across an edge-vertex bond of a tiny cluster).

    Counts are those of CLUSTER_OBSERVABLES: N_ads, N_sub, N_gas, the adsorbed atoms per region, per site type.
    Surface regions and facets come from the initial structure (`cluster_surface`); the current positions are used
    for the distances.
    """

    names = CLUSTER_OBSERVABLES

    def __init__(self, surface, region, in_facets, facet_types, r_bond, subsurface_tol=0.5, cn=None):
        """surface: indices of the surface atoms in the system's substrate block [frozen atoms, relaxing atoms];
        region: their CLUSTER_REGIONS names; in_facets: {surface index: [facet ids]}; facet_types: type of every
        facet; cn: coordination of the surface atoms (ranks the regions of mixed sites)."""
        self.surface = np.asarray(surface, int)
        self.region = list(region)
        self.in_facets = {int(k): list(v) for k, v in in_facets.items()}
        self.facet_types = list(facet_types)
        self.r_bond = float(r_bond)
        self.subsurface_tol = float(subsurface_tol)
        self.cn = np.asarray(cn if cn is not None else np.zeros(len(self.surface)), float)

    def _site(self, members):
        """(site type code, region name) of an adsorbate bound to surface atoms `members` (positions in
        self.surface)."""
        n = len(members)
        code = {1: 3, 2: 4, 3: 8, 4: 7}.get(n, 0)
        if n == 1:
            return code, self.region[members[0]]
        common = set(self.in_facets.get(int(self.surface[members[0]]), []))
        for m in members[1:]:
            common &= set(self.in_facets.get(int(self.surface[m]), []))
        if n == 2 and len(common) >= 2:
            return code, "edge"
        if common:
            return code, self.facet_types[sorted(common)[0]]
        if n == 3:
            return code, "facet111"
        if n == 4:
            return code, "facet100"
        k = members[int(np.argmin(self.cn[members]))]
        return code, self.region[k]

    def classify_full(self, system):
        """(site-type codes, region codes) of every gas atom (CLUSTER_SITE_CODES, REGION_CODES)."""
        gas = np.asarray(system.positions, float).reshape(-1, 3)
        if not len(gas):
            return np.zeros(0, int), np.zeros(0, int)
        metal = np.concatenate([np.asarray(system.frozen_positions, float).reshape(-1, 3),
                                np.asarray(system.substrate_positions, float).reshape(-1, 3)])
        regions = np.zeros(len(gas), int)
        if not len(metal):
            return np.full(len(gas), 2, int), regions
        d = np.linalg.norm(gas[:, None, :] - metal[None, :, :], axis=-1)
        bonded = (d <= self.r_bond).any(axis=1)
        out = np.where(bonded, 0, 2)
        surf = self.surface[self.surface < len(metal)]
        centroid = metal.mean(axis=0)
        ds = d[:, surf]
        for g in np.flatnonzero(bonded):
            near = np.flatnonzero(ds[g] <= self.r_bond)
            if not len(near):
                out[g] = 1                                  # bound only to interior atoms
                continue
            p = metal[surf[near]].mean(axis=0)
            normal = p - centroid
            norm = np.linalg.norm(normal)
            if norm > 1e-9 and (gas[g] - p) @ (normal / norm) < -self.subsurface_tol:
                out[g] = 1
                continue
            members = np.flatnonzero(ds[g] < 1.3 * ds[g].min())
            code, region = self._site(list(members))
            out[g] = code
            regions[g] = REGION_CODES.get(region, 0)
        return out, regions

    def classify(self, system):
        return self.classify_full(system)[0]

    def counts(self, codes, regions):
        c, r = np.asarray(codes), np.asarray(regions)
        ads = np.isin(c, [0, 3, 4, 7, 8])
        return ((int(ads.sum()), int(np.sum(c == 1)), int(np.sum(c == 2)))
                + tuple(int(np.sum(ads & (r == REGION_CODES[k]))) for k in CLUSTER_REGIONS)
                + tuple(int(np.sum(c == CLUSTER_SITE_CODES[k])) for k in CLUSTER_SITES))

    def __call__(self, system):
        return self.counts(*self.classify_full(system))


__all__ = ["SurfaceClassifier", "ClusterClassifier", "cluster_surface", "coordination", "nn_distance",
           "DEFAULT_BOND", "OBSERVABLES", "CLASSES", "SITES", "SITE_CODES", "CLUSTER_OBSERVABLES",
           "CLUSTER_REGIONS", "CLUSTER_SITES", "CLUSTER_SITE_CODES", "REGION_CODES", "nn_distance_xy"]
