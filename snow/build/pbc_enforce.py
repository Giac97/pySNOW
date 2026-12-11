"""Make a structure seamlessly periodic at the faces of its cell, leaving the interior untouched.

A cut-out of a bulk crystal, of an amorphous solid or of an MD snapshot put in a cell that does not match it is not
periodic: across the cell faces atoms overlap with the periodic images of the opposite side, or gaps open. Only the
atoms within a border region (a thickness from each face along the chosen directions) are modified:

* trim: atoms of the border closer than a fraction of the bonding distance to another atom (periodic images
  included) are removed, the one with most overlaps first;
* fill: holes of the border are filled. If the interior is crystalline (its lattice translations are detected from
  the interior neighbour vectors) the crystal is extended into the gaps from both sides; otherwise atoms are added in
  the holes with the most neighbours at bonding distance, until the border has the density (and composition) of the
  interior. Only enclosed gaps are filled by default, not free surfaces (a slab, a cluster in a box);
* relax: the border atoms are relaxed with the interior fixed, with a spring network on the bonds (keeps covalent
  networks), a Lennard-Jones potential with its minimum at the bonding distance, or an ASE calculator (EMT, or any
  calculator object passed in).

Bonding distances are measured on the interior: for each pair of elements, the median over the atoms of the
distance to the closest atom of the other element. The diagnostics before/after (`periodicity_report`) list the
closest distances across the faces, the overlapping pairs, the coordination defects of the border atoms compared
with the interior and the densities. The atoms that were added or moved get the property 'Modified' = 1.
"""

import itertools

import numpy as np
from scipy.spatial import cKDTree

STRATEGIES = ("trim", "trim+fill", "trim+fill+relax")
RELAX_MODELS = ("auto", "springs", "lennard-jones", "emt (ASE)")
NON_METALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se", "Br", "Kr",
              "Sb", "Te", "I", "Xe"}


class _Space:
    """A cell (rows = cell vectors) with an origin and the directions that are periodic."""

    def __init__(self, cell, origin, periodic):
        self.cell = np.asarray(cell, float)
        self.origin = np.asarray(origin, float)
        self.periodic = np.asarray(periodic, bool)
        self.inv = np.linalg.inv(self.cell)
        volume = abs(np.linalg.det(self.cell))
        self.volume = volume
        self.heights = np.array([volume / np.linalg.norm(np.cross(self.cell[(d + 1) % 3], self.cell[(d + 2) % 3]))
                                 for d in range(3)])
        self.orthorhombic = np.allclose(self.cell - np.diag(np.diag(self.cell)), 0.0)

    def frac(self, x):
        return (np.asarray(x, float).reshape(-1, 3) - self.origin) @ self.inv

    def cart(self, f):
        return f @ self.cell + self.origin

    def wrap(self, x):
        f = self.frac(x)
        p = self.periodic
        f[:, p] -= np.floor(f[:, p])
        f[:, p] = np.where(f[:, p] >= 1.0, 0.0, f[:, p])
        return self.cart(f)

    def face_distance(self, x, dims):
        """Distance (Å) of each point from the nearest face among the directions `dims` (inf if none)."""
        f = self.frac(x)
        out = np.full(len(f), np.inf)
        for d in np.flatnonzero(dims):
            fd = f[:, d] - np.floor(f[:, d])
            out = np.minimum(out, np.minimum(fd, 1.0 - fd) * self.heights[d])
        return out


class _Tree:
    """Neighbour search with periodic images up to `cutoff`: a cKDTree with `boxsize` for orthorhombic cells larger
    than twice the cutoff, ghost atoms near the faces otherwise (triclinic or small cells)."""

    def __init__(self, space, positions, cutoff):
        self.space, self.cutoff = space, float(cutoff)
        self.x = space.wrap(positions)
        n = len(self.x)
        p = space.periodic
        lengths = np.diag(space.cell)
        self.boxed = space.orthorhombic and n > 0 and np.all(lengths[p] > 2.0 * self.cutoff + 1e-9)
        if self.boxed:
            self.shift0 = np.zeros(3)
            box = lengths.copy()
            local = self.x - space.origin
            for d in range(3):
                if not p[d]:
                    low = local[:, d].min() if n else 0.0
                    self.shift0[d] = 2.0 * self.cutoff + 5.0 - low
                    box[d] = (np.ptp(local[:, d]) if n else 0.0) + 4.0 * self.cutoff + 10.0
            self.box = box
            c = self._clamp(np.mod(local + self.shift0, box))
            self.tree = cKDTree(c, boxsize=box)
            self.c = c
            return
        f = space.frac(self.x)
        margin = self.cutoff / space.heights
        ranges = [range(-int(np.ceil(margin[d])), int(np.ceil(margin[d])) + 1) if p[d] else (0,) for d in range(3)]
        coords, index, shifts = [self.x], [np.arange(n)], [np.zeros((n, 3))]
        for s in itertools.product(*ranges):
            if not any(s):
                continue
            g = f + np.asarray(s, float)
            keep = np.ones(n, bool)
            for d in range(3):
                if p[d]:
                    keep &= (g[:, d] > -margin[d]) & (g[:, d] < 1.0 + margin[d])
            if keep.any():
                sc = np.asarray(s, float) @ space.cell
                coords.append(self.x[keep] + sc)
                index.append(np.flatnonzero(keep))
                shifts.append(np.tile(sc, (int(keep.sum()), 1)))
        self.gx = np.vstack(coords)
        self.gindex = np.concatenate(index)
        self.gshift = np.vstack(shifts)
        self.tree = cKDTree(self.gx) if len(self.gx) else None

    def _clamp(self, c):
        c = np.where(c >= self.box, c - self.box, c)  # np.mod can round up to the box length
        return np.clip(c, 0.0, np.nextafter(self.box, 0.0))

    def _local(self, points):
        return self._clamp(np.mod(self.space.wrap(points) - self.space.origin + self.shift0, self.box))

    def query(self, points, k=1, upper=None):
        """Distances and (original) indices of the k nearest atoms of `points` (wrapped into the cell)."""
        upper = self.cutoff if upper is None else min(upper, self.cutoff)
        points = np.asarray(points, float).reshape(-1, 3)
        n = len(self.x)
        if n == 0 or len(points) == 0:
            shape = (len(points),) if k == 1 else (len(points), k)
            return np.full(shape, np.inf), np.full(shape, n)
        if self.boxed:
            return self.tree.query(self._local(points), k=k, distance_upper_bound=upper)
        d, i = self.tree.query(self.space.wrap(points), k=k, distance_upper_bound=upper)
        valid = i < len(self.gx)
        out = np.full(i.shape, n)
        out[valid] = self.gindex[i[valid]]
        return d, out

    def count(self, points, radius):
        """Number of atoms (periodic images included) within `radius` of each point."""
        points = np.asarray(points, float).reshape(-1, 3)
        if not len(points) or self.tree is None:
            return np.zeros(len(points), int)
        local = self._local(points) if self.boxed else self.space.wrap(points)
        return np.asarray(self.tree.query_ball_point(local, min(radius, self.cutoff), return_length=True), int)

    def pairs(self, cutoff=None):
        """Directed pairs (i, j, shift, distance) within `cutoff`: the vector i→j is x[j] + shift − x[i]."""
        cutoff = self.cutoff if cutoff is None else min(cutoff, self.cutoff)
        n = len(self.x)
        empty = (np.zeros(0, int), np.zeros(0, int), np.zeros((0, 3)), np.zeros(0))
        if n < 2 and not (n == 1 and not self.boxed):
            return empty
        if self.boxed:
            ij = self.tree.query_pairs(cutoff, output_type="ndarray")
            if not len(ij):
                return empty
            i, j = ij[:, 0], ij[:, 1]
            dvec = self.c[j] - self.c[i]
            p = self.space.periodic
            dvec[:, p] -= self.box[p] * np.round(dvec[:, p] / self.box[p])
            shift = dvec - (self.x[j] - self.x[i])
            dist = np.linalg.norm(dvec, axis=1)
            return (np.concatenate([i, j]), np.concatenate([j, i]), np.vstack([shift, -shift]),
                    np.concatenate([dist, dist]))
        if self.tree is None:
            return empty
        sdm = cKDTree(self.x).sparse_distance_matrix(self.tree, cutoff, output_type="ndarray")
        i, g, dist = sdm["i"].astype(int), sdm["j"].astype(int), sdm["v"]
        j = self.gindex[g]
        shift = self.gshift[g]
        keep = ~((i == j) & ~np.any(shift, axis=1))
        return i[keep], j[keep], shift[keep], dist[keep]


def _radius(el):
    from snow.gui.core.elements import element_radius
    return element_radius(el)


def _types(elements):
    species = sorted(set(np.asarray(elements).tolist()))
    lookup = {e: k for k, e in enumerate(species)}
    return species, np.array([lookup[e] for e in elements], int)


def bond_table(species, types, i, j, dist, interior, image):
    """(n_species, n_species) closest-approach distances: for each pair of elements the median, over the interior
    atoms, of the distance to the closest atom of the other element (pairs through periodic images excluded);
    covalent/metallic radii for the pairs not seen."""
    ns = len(species)
    table = np.full((ns, ns), np.nan)
    sel = interior[i] & ~image
    if sel.sum() < 4:
        sel = ~image
    if sel.any():
        key = i[sel] * ns + types[j[sel]]
        order = np.lexsort((dist[sel], key))
        key_sorted = key[order]
        first = np.r_[True, key_sorted[1:] != key_sorted[:-1]]
        kmin, dmin = key_sorted[first], dist[sel][order][first]
        atom, tb = kmin // ns, kmin % ns
        ta = types[atom]
        for a in range(ns):
            for b in range(ns):
                m = (ta == a) & (tb == b)
                if m.any():
                    table[a, b] = np.median(dmin[m])
    sym = np.where(np.isnan(table), table.T, np.where(np.isnan(table.T), table, 0.5 * (table + table.T)))
    radii = np.array([_radius(e) for e in species])
    fallback = radii[:, None] + radii[None, :]
    return np.where(np.isnan(sym), fallback, sym)


def _fibonacci(n):
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5 ** 0.5) * k
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


class _State:
    """Working copy of the structure during the enforcement (positions, element types, origin flags)."""

    def __init__(self, space, positions, types, dims, border):
        self.space, self.dims, self.border = space, np.asarray(dims, bool), float(border)
        self.x = space.wrap(positions)
        self.types = np.asarray(types, int)
        self.origin_index = np.arange(len(self.x))  # index in the input, -1 for added atoms

    def in_border(self, x=None):
        x = self.x if x is None else x
        return self.space.face_distance(x, self.dims) < self.border


def _coordination(types, i, j, dist, table, factor):
    bonded = dist < factor * table[types[i], types[j]]
    return np.bincount(i[bonded], minlength=len(types)), bonded


def periodicity_report(space, x, types, species, dims, border, table, overlap, cn_factor=1.2, reference=None,
                       border_mask=None):
    """Diagnostics of the periodicity at the faces. `reference` = per-species (low, high, mode) coordination of a
    healthy interior (computed from these atoms when None); `border_mask` = atoms of the border region (default:
    within `border` of a face)."""
    from snow.misc.constants import mass
    n = len(x)
    tree = _Tree(space, x, max(cn_factor, 1.0) * table.max() + 0.1)
    i, j, shift, dist = tree.pairs()
    image = np.any(np.abs(shift) > 1e-9, axis=1)
    cn, _ = _coordination(types, i, j, dist, table, cn_factor)
    face = space.face_distance(x, dims)
    if border_mask is None:
        border_mask = face < border
    interior = ~border_mask
    if reference is None:
        reference = {}
        for t in range(len(species)):
            sel = interior & (types == t)
            if sel.sum() == 0:
                sel = types == t
            values = cn[sel]
            if len(values):
                reference[t] = (int(np.percentile(values, 5)), int(np.percentile(values, 95)),
                                int(np.bincount(values).argmax()))
    low = np.array([reference.get(t, (0, 0, 0))[0] for t in types]) if n else np.zeros(0)
    high = np.array([reference.get(t, (0, 0, 0))[1] for t in types]) if n else np.zeros(0)
    under, over = cn < low, cn > high
    unique = i < j
    limit = overlap * table[types[i], types[j]]
    ov = unique & (dist < limit)
    cross = unique & image
    seam = face < cn_factor * table.max()  # atoms whose neighbours cross a face
    fraction_border = np.prod([1.0 - min(1.0, 2.0 * border / space.heights[d]) for d in np.flatnonzero(dims)]) \
        if np.any(dims) else 1.0
    v_int, v_border = space.volume * fraction_border, space.volume * (1.0 - fraction_border)
    masses = np.array([mass.get(e, 12.0) for e in species])
    n_int, n_border = int(interior.sum()), int(border_mask.sum())

    rep = {
        "atoms": n, "border atoms": n_border, "interior atoms": n_int,
        "min distance": float(dist[unique].min()) if unique.any() else np.inf,
        "min distance across faces": float(dist[cross].min()) if cross.any() else np.inf,
        "min distance / bond (across faces)": float((dist[cross] / table[types[i[cross]], types[j[cross]]]).min())
        if cross.any() else np.inf,
        "overlapping pairs": int(ov.sum()), "overlapping pairs across faces": int((ov & image).sum()),
        "under-coordinated (border)": int((under & border_mask).sum()),
        "over-coordinated (border)": int((over & border_mask).sum()),
        "under-coordinated (seam)": int((under & seam).sum()), "over-coordinated (seam)": int((over & seam).sum()),
        "under-coordinated (interior)": int((under & interior).sum()),
        "number density interior (1/Å³)": n_int / v_int if v_int > 0 else np.nan,
        "number density border (1/Å³)": n_border / v_border if v_border > 0 else np.nan,
        "density (g/cm³)": float(masses[types].sum() / space.volume * 1.66053906660) if n else 0.0,
        "reference coordination": {species[t]: r for t, r in reference.items()},
    }
    return rep, reference


def _translations(space, x, types, t, interior, table, i, j, shift, dist, tree_by_type):
    """Lattice translations of element type t in the interior (empty for an amorphous structure)."""
    image = np.any(np.abs(shift) > 1e-9, axis=1)
    d0 = table[t, t]
    sel = interior[i] & (types[i] == t) & (types[j] == t) & ~image & (dist < 1.9 * d0)
    vecs = x[j[sel]] + shift[sel] - x[i[sel]]
    n_int = int((interior & (types == t)).sum())
    if len(vecs) < 6 or n_int < 4:
        return np.zeros((0, 3))
    vtree = cKDTree(vecs)
    rng = np.random.default_rng(0)
    seeds = vecs[rng.choice(len(vecs), size=min(len(vecs), 400), replace=False)]
    counts = np.array([len(c) for c in vtree.query_ball_point(seeds, 0.3)])
    keep = counts >= 0.4 * n_int
    centres = []
    for s in seeds[keep][np.argsort(-counts[keep])]:
        members = vecs[vtree.query_ball_point(s, 0.3)]
        c = members.mean(axis=0)
        if all(np.linalg.norm(c - o) > 0.3 for o in centres):
            centres.append(c)
    if not centres:
        return np.zeros((0, 3))
    face = space.face_distance(x, np.ones(3, bool) & space.periodic)
    sources_all = np.flatnonzero(interior & (types == t))
    valid = []
    for c in centres:
        deep = sources_all[face[sources_all] >= np.linalg.norm(c) + 0.5]
        src = deep if len(deep) >= 10 else sources_all
        d, _ = tree_by_type[t].query(x[src] + c, k=1, upper=0.25 * d0)
        if np.mean(d < 0.2 * d0) >= 0.85:
            valid.append(c)
    valid = np.array(valid).reshape(-1, 3)
    if len(valid) and np.linalg.matrix_rank(valid, tol=0.1) < 2:
        return np.zeros((0, 3))
    return valid


def _environment_count(space, x, radius, points):
    if not len(x):
        return np.zeros(len(points), int)
    return _Tree(space, x, radius).count(points, radius)


def _greedy(points, scores, cand_types, table, fill_min, space, budget):
    """Indices of a conflict-free subset of candidate sites, best scores first, within the per-type `budget`."""
    if not len(points):
        return np.zeros(0, int)
    tree = _Tree(space, points, fill_min * table.max() + 1e-6)
    i, j, _, dist = tree.pairs()
    bad = dist < fill_min * table[cand_types[i], cand_types[j]]
    i, j = i[bad], j[bad]
    order = np.lexsort((np.arange(len(points)), -scores))
    neighbours = [[] for _ in range(len(points))]
    for a, b in zip(i.tolist(), j.tolist()):
        neighbours[a].append(b)
    taken = np.zeros(len(points), bool)
    blocked = np.zeros(len(points), bool)
    budget = dict(budget)
    for k in order.tolist():
        if blocked[k] or budget.get(int(cand_types[k]), 0) <= 0:
            continue
        taken[k] = True
        budget[int(cand_types[k])] -= 1
        blocked[neighbours[k]] = True
        blocked[k] = True
    return np.flatnonzero(taken)


def _relax(space, x, types, mobile, table, model, steps, species, calculator=None):
    """Relax the mobile atoms (others fixed). Returns new (unwrapped) positions."""
    x = np.array(x, float)
    if not mobile.any() or steps <= 0:
        return x
    if calculator is not None or model.startswith("emt"):
        try:
            from ase import Atoms
            from ase.constraints import FixAtoms
            from ase.optimize import FIRE
        except ImportError as err:
            raise RuntimeError("ASE is needed for the EMT/ASE relaxation") from err
        if calculator is None:
            from ase.calculators.emt import EMT, parameters
            missing = sorted(set(species) - set(parameters))
            if missing:
                raise RuntimeError(f"EMT has no parameters for {', '.join(missing)}: use springs or Lennard-Jones")
            calculator = EMT()
        atoms = Atoms([species[t] for t in types], positions=x - space.origin, cell=space.cell,
                      pbc=space.periodic)
        atoms.set_constraint(FixAtoms(indices=np.flatnonzero(~mobile)))
        atoms.calc = calculator
        FIRE(atoms, logfile=None).run(fmax=0.05, steps=steps)
        return atoms.get_positions() + space.origin
    k = 1.0
    lj = model.startswith("lennard")
    cutoff = 1.3 * table.max()  # Lennard-Jones on the first shell only: no compression of the bond lengths
    tree = _Tree(space, x, cutoff + 0.5)
    bi, bj, bshift, bd = tree.pairs(1.12 * table.max())
    keep = (bd < 1.12 * table[types[bi], types[bj]]) & mobile[bi]
    bonds = (bi[keep], bj[keep], bshift[keep])
    wrapped0 = tree.x
    offset = x - wrapped0  # unwrapped = wrapped + offset (atoms do not move far during the relaxation)

    def neighbour_list(pos):
        t = _Tree(space, pos, cutoff + 0.5)
        i, j, s, _ = t.pairs()
        m = mobile[i]  # forces are only needed on the mobile atoms
        return i[m], j[m], s[m], pos - t.x

    def accumulate(f, i, vec):
        for c in range(3):
            f[:, c] += np.bincount(i, weights=vec[:, c], minlength=len(f))

    def forces(pos, nl):
        i, j, s, off = nl
        f = np.zeros_like(pos)
        dvec = (pos[j] - off[j]) + s - (pos[i] - off[i])
        r = np.linalg.norm(dvec, axis=1)
        r = np.maximum(r, 1e-6)
        r0 = table[types[i], types[j]]
        if lj:
            sigma = r0 / 2 ** (1 / 6)
            inside = r < 1.3 * r0
            sr6 = (sigma / r) ** 6
            dphi = np.where(inside, 24.0 / r * (-2.0 * sr6 ** 2 + sr6), 0.0)
            dphi = np.clip(dphi - np.where(inside, 24.0 / (1.3 * r0) * (-2.0 * (sigma / (1.3 * r0)) ** 12
                                                                    + (sigma / (1.3 * r0)) ** 6), 0.0), -50.0, 50.0)
        else:
            rep = 0.92 * r0
            dphi = np.where(r < rep, -k * (rep - r), 0.0)
        accumulate(f, i, (dphi / r)[:, None] * dvec)
        if not lj:
            i2, j2, s2 = bonds
            dv = (pos[j2] - offset[j2]) + s2 - (pos[i2] - offset[i2])
            r2 = np.maximum(np.linalg.norm(dv, axis=1), 1e-6)
            dphi2 = k * (r2 - table[types[i2], types[j2]])
            accumulate(f, i2, (dphi2 / r2)[:, None] * dv)
        f[~mobile] = 0.0
        return f

    # positions are unwrapped: pos - offset is the wrapped position the pair shifts refer to
    pos = x.copy()
    nl = neighbour_list(pos)
    v = np.zeros_like(pos)
    dt, dt_max, alpha, n_pos = 0.05, 0.2, 0.1, 0
    last = pos.copy()
    for step in range(steps):
        f = forces(pos, nl)
        fmax = np.abs(f).max()
        if fmax < 0.01:
            break
        power = np.sum(f * v)
        if power > 0:
            fn = np.linalg.norm(f)
            v = (1 - alpha) * v + alpha * f * np.linalg.norm(v) / max(fn, 1e-12)
            n_pos += 1
            if n_pos > 5:
                dt, alpha = min(dt * 1.1, dt_max), alpha * 0.99
        else:
            v[:] = 0.0
            dt, alpha, n_pos = dt * 0.5, 0.1, 0
        v += dt * f
        dx = dt * v
        step_len = np.linalg.norm(dx, axis=1).max()
        if step_len > 0.1:
            dx *= 0.1 / step_len
        pos += dx
        if np.linalg.norm(pos - last, axis=1).max() > 0.25:
            nl = neighbour_list(pos)
            last = pos.copy()
    return pos


def _mobile(space, state, removed_x, table, reference, cn_factor):
    """Border atoms near a defect (added atom, removed atom, coordination defect or short contact at the seam):
    the atoms the relaxation moves. A border already periodic is left alone."""
    x, types = state.x, state.types
    tree = _Tree(space, x, cn_factor * table.max() + 0.1)
    i, j, shift, dist = tree.pairs()
    cn, _ = _coordination(types, i, j, dist, table, cn_factor)
    low = np.array([reference.get(t, (0, 99, 0))[0] for t in types])
    high = np.array([reference.get(t, (0, 99, 0))[1] for t in types])
    seam = space.face_distance(x, state.dims) < cn_factor * table.max()
    short = np.zeros(len(x), bool)
    close = dist < 0.9 * table[types[i], types[j]]
    short[i[close]] = True
    defect = (state.origin_index < 0) | (seam & ((cn < low) | (cn > high))) | short
    points = np.vstack([x[defect], removed_x])
    border = state.in_border()
    if not len(points):
        return np.zeros(len(x), bool)
    d, _ = _Tree(space, points, 2.0 * table.max() + 0.1).query(x, k=1, upper=2.0 * table.max())
    return border & np.isfinite(d)


def enforce_periodicity(frame, directions=(True, True, True), border=3.0, overlap=0.75, strategy="trim+fill+relax",
                        relax="auto", steps=300, bond_length=None, fill_min=None, enclosed=0.55, cn_factor=1.2,
                        seed=0, calculator=None, progress=None):
    """New frame periodic along `directions`, modifying only the atoms within `border` Å of the cell faces.

    `overlap`: atoms closer than this fraction of the bonding distance are overlapping (trimmed). `fill_min`: added
    atoms are at least this fraction of the bonding distance from the others (default 0.85, or max(overlap, 0.75)
    when the border is relaxed afterwards). `relax`: 'auto' (Lennard-Jones for metals, springs otherwise),
    'springs', 'lennard-jones' or 'emt (ASE)'; `calculator`: an ASE calculator used instead. `enclosed`: a hole is filled only if
    its surroundings (within 2.5 bonding distances) hold at least this fraction of the atoms around an interior atom
    (0 also fills free surfaces). `bond_length` overrides the measured closest-approach distances (all pairs).
    Returns (frame, report) with the report holding 'before'/'after' diagnostics and the counts of removed, added
    and moved atoms."""
    if frame.box is None:
        raise ValueError("The structure has no cell: define a simulation box first")
    dims = np.asarray(directions, bool)
    if not dims.any():
        raise ValueError("Choose at least one direction to make periodic")
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'")
    periodic = dims | np.asarray(frame.pbc, bool)
    space = _Space(frame.box, frame.origin, periodic)
    for d in np.flatnonzero(dims):
        if 2.0 * border >= space.heights[d]:
            raise ValueError(f"The border ({border:g} Å) is thicker than half the cell along {'abc'[d]} "
                             f"({space.heights[d] / 2:.2f} Å)")
    species, types = _types(frame.elements)
    if fill_min is None:
        fill_min = max(overlap, 0.75) if strategy == "trim+fill+relax" else 0.85
    if relax == "auto":
        relax = "springs" if set(species) & NON_METALS else "lennard-jones"
    state = _State(space, frame.positions, types, dims, border)
    x0 = state.x.copy()
    border0 = state.in_border()
    interior0 = ~border0

    def say(text):
        if progress:
            progress(text)

    say("measuring bonding distances…")
    radii = np.array([_radius(e) for e in species])
    rc0 = float(np.clip(1.6 * 2 * radii.max(), 3.0, 6.5))
    tree = _Tree(space, state.x, rc0)
    i, j, shift, dist = tree.pairs()
    image = np.any(np.abs(shift) > 1e-9, axis=1)
    table = bond_table(species, types, i, j, dist, interior0, image)
    if bond_length:
        table[:] = float(bond_length)
    before, reference = periodicity_report(space, state.x, types, species, dims, border, table, overlap, cn_factor)
    report = {"before": before, "bond table": {f"{species[a]}-{species[b]}": float(table[a, b])
                                               for a in range(len(species)) for b in range(a, len(species))}}

    # ---- trim ------------------------------------------------------------------------------------------------
    say("trimming overlaps…")
    tree = _Tree(space, state.x, overlap * table.max() + 1e-6)
    i, j, shift, dist = tree.pairs()
    sel = (i < j) & (dist < overlap * table[types[i], types[j]]) & (border0[i] | border0[j])
    i, j, dist = i[sel], j[sel], dist[sel]
    alive = np.ones(len(state.x), bool)
    face = space.face_distance(state.x, dims)
    if len(i):
        # greedy minimum removal: the border atom with most overlaps first (then the one closest to a face)
        partners = {}
        for a, b in zip(i.tolist(), j.tolist()):
            partners.setdefault(a, set()).add(b)
            partners.setdefault(b, set()).add(a)
        while True:
            cand = [a for a, p in partners.items() if p and border0[a]]
            if not cand:
                break
            victim = max(cand, key=lambda a: (len(partners[a]), -face[a]))
            alive[victim] = False
            for b in partners.pop(victim):
                partners[b].discard(victim)
    removed = int((~alive).sum())
    removed_x = state.x[~alive]
    keep_index = np.flatnonzero(alive)
    state.x, state.types, state.origin_index = state.x[keep_index], state.types[keep_index], keep_index
    added = 0

    # ---- fill ------------------------------------------------------------------------------------------------
    crystalline = {}
    if strategy != "trim":
        say("filling gaps…")
        rng = np.random.default_rng(seed)
        fraction_border = np.prod([1.0 - 2.0 * border / space.heights[d] for d in np.flatnonzero(dims)])
        v_int, v_border = space.volume * fraction_border, space.volume * (1.0 - fraction_border)
        n_int_type = np.bincount(types[interior0], minlength=len(species))
        target = np.round(n_int_type / v_int * v_border).astype(int) if v_int > 0 else n_int_type * 0
        # translations measured on the input interior
        tree_t = _Tree(space, x0, 1.9 * table.max() + 0.1)
        ti, tj, tshift, tdist = tree_t.pairs()
        by_type = {t: _Tree(space, x0[types == t], 0.3 * table[t, t] + 0.05) for t in range(len(species))}
        lattice = {t: _translations(space, x0, types, t, interior0, table, ti, tj, tshift, tdist, by_type)
                   for t in range(len(species))}
        crystalline = {species[t]: int(len(v)) for t, v in lattice.items()}
        env_radius = 2.5 * table.max()
        # reference number of atoms around an interior atom (environment of a healthy site)
        deep = np.flatnonzero(interior0 & (space.face_distance(x0, dims) > border + env_radius))
        if len(deep) < 10:
            deep = np.flatnonzero(interior0)
        probe = deep[rng.choice(len(deep), size=min(len(deep), 300), replace=False)] if len(deep) else deep
        ref_env = float(np.median(_environment_count(space, x0, env_radius, x0[probe]) - 1)) if len(probe) else 0.0
        span_lo, span_hi = space.frac(x0).min(axis=0), space.frac(x0).max(axis=0)
        tol_frac = 0.3 * table.max() / space.heights
        def fill_rounds():
            count = 0
            for round_ in range(12):
                in_b = state.in_border()
                n_now = np.bincount(state.types[in_b], minlength=len(species))
                budget = {t: int(target[t] - n_now[t]) for t in range(len(species))}
                if all(v <= 0 for v in budget.values()):
                    break
                points, ptypes, pkind = [], [], []
                near = space.face_distance(state.x, dims) < border + 2.0 * table.max()
                for t in range(len(species)):
                    if budget[t] <= 0:
                        continue
                    if len(lattice[t]):
                        src = np.flatnonzero(near & (state.types == t))
                        if len(src):
                            cand = (state.x[src][:, None, :] + lattice[t][None]).reshape(-1, 3)
                            points.append(cand)
                            ptypes.append(np.full(len(cand), t))
                            pkind.append(np.ones(len(cand), int))
                    # holes at bonding distance from the border atoms (amorphous, or seams between crystal grains)
                    src = np.flatnonzero(in_b)
                    if not len(src):
                        continue
                    dirs = _fibonacci(24) @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
                    radius = table[state.types[src], t][:, None, None]
                    cand = (state.x[src][:, None, :] + radius * dirs[None]).reshape(-1, 3)
                    points.append(cand)
                    ptypes.append(np.full(len(cand), t))
                    pkind.append(np.zeros(len(cand), int))
                if not points:
                    break
                cand, ctypes, ckind = np.vstack(points), np.concatenate(ptypes), np.concatenate(pkind)
                cand = space.wrap(cand)
                f = space.frac(cand)
                ok = space.face_distance(cand, dims) < border
                for d in range(3):
                    if not periodic[d]:
                        ok &= (f[:, d] >= span_lo[d] - tol_frac[d]) & (f[:, d] <= span_hi[d] + tol_frac[d])
                cand, ctypes, ckind = cand[ok], ctypes[ok], ckind[ok]
                if not len(cand):
                    break
                # distance from the existing atoms
                tree_s = _Tree(space, state.x, 1.3 * table.max() + 0.1)
                kq = min(len(state.x), 24)
                d, idx = tree_s.query(cand, k=kq, upper=1.3 * table.max() + 0.1)
                d, idx = np.atleast_2d(d), np.atleast_2d(idx)
                if kq == 1:
                    d, idx = d.T, idx.T
                valid = idx < len(state.x)
                tnb = np.where(valid, state.types[np.minimum(idx, len(state.x) - 1)], 0)
                ref = table[ctypes[:, None], tnb]
                clash = np.any(valid & (d < fill_min * ref), axis=1)
                shell = np.sum(valid & (d >= fill_min * ref) & (d <= 1.25 * ref), axis=1)
                good = ~clash & (shell >= 1)
                cand, ctypes, shell, ckind = cand[good], ctypes[good], shell[good], ckind[good]
                if not len(cand):
                    break
                if enclosed > 0 and ref_env > 0:
                    env = _environment_count(space, state.x, env_radius, cand)
                    inside = env >= enclosed * ref_env
                    cand, ctypes, shell, ckind = cand[inside], ctypes[inside], shell[inside], ckind[inside]
                    if not len(cand):
                        break
                # consensus: sites predicted by several sources first (crystal), then by bonded neighbours
                ctree = _Tree(space, cand, 0.25 * table.max() + 1e-6)
                ci, cj, _, cd = ctree.pairs()
                close = cd < 0.25 * table[ctypes[ci], ctypes[cj]]
                consensus = np.bincount(ci[close & (ckind[cj] == 1)], minlength=len(cand)) + ckind
                score = consensus * 100 + shell
                chosen = _greedy(cand, score.astype(float), ctypes, table, fill_min, space, budget)
                if not len(chosen):
                    break
                state.x = np.vstack([state.x, cand[chosen]])
                state.types = np.concatenate([state.types, ctypes[chosen]])
                state.origin_index = np.concatenate([state.origin_index, np.full(len(chosen), -1)])
                count += len(chosen)
            return count

        if strategy == "trim+fill":
            added += fill_rounds()

    # ---- relax (alternating with fill: relaxing opens room for more atoms) -----------------------------------
    if strategy == "trim+fill+relax":
        for cycle in range(3):
            n_new = fill_rounds()
            added += n_new
            if cycle and not n_new:
                break
            mobile = _mobile(space, state, removed_x, table, reference, cn_factor)
            if not mobile.any():
                break
            say(f"relaxing the border (cycle {cycle + 1}, {int(mobile.sum())} atoms)…")
            state.x = space.wrap(_relax(space, state.x, state.types, mobile, table, relax, steps,
                                        species, calculator))
    state.x = space.wrap(state.x)
    new = state.origin_index < 0
    displaced = np.zeros(len(state.x), bool)
    old = ~new
    displaced[old] = np.linalg.norm(state.x[old] - space.wrap(x0[state.origin_index[old]]), axis=1) > 0.05
    modified = (new | displaced).astype(int)

    region = new.copy()
    region[old] = border0[state.origin_index[old]]
    out = frame.copy()
    out.elements = np.array([species[t] for t in state.types])
    out.positions = state.x
    out.pbc = tuple(bool(p) for p in periodic)
    props = {}
    for name, values in frame.properties.items():
        v = np.asarray(values)
        if name in ("Modified", "Border", "Color") or v.dtype.kind not in "biuf" or len(v) != frame.n_atoms:
            continue
        nv = np.zeros((len(state.x),) + v.shape[1:], dtype=v.dtype)
        nv[old] = v[state.origin_index[old]]
        props[name] = nv
    props["Modified"] = modified
    props["Border"] = region.astype(int)
    out.properties = props
    out.tables, out.sites, out.meshes, out.volumes = {}, {}, {}, {}
    out.color_legend = None
    say("diagnostics…")
    after, _ = periodicity_report(space, state.x, state.types, species, dims, border, table, overlap, cn_factor,
                                  reference, region)
    report.update(relax=relax if strategy == "trim+fill+relax" else None, after=after, removed=removed, added=int(added), moved=int((displaced & old).sum()),
                  modified=int(modified.sum()), crystalline=crystalline, strategy=strategy, border=border,
                  directions="".join(a for a, p in zip("abc", dims) if p))
    out.attributes = dict(frame.attributes)
    out.attributes.update({"PBC enforce: removed": removed, "PBC enforce: added": int(added),
                           "PBC enforce: moved": report["moved"], "PBC enforce: border (Å)": border,
                           "PBC enforce: directions": report["directions"]})
    return out, report


def analyze(frame, directions=(True, True, True), border=3.0, overlap=0.75, bond_length=None, cn_factor=1.2):
    """Diagnostics of the periodicity of a frame as it is (no modification)."""
    if frame.box is None:
        raise ValueError("The structure has no cell")
    dims = np.asarray(directions, bool)
    periodic = dims | np.asarray(frame.pbc, bool)
    space = _Space(frame.box, frame.origin, periodic)
    species, types = _types(frame.elements)
    x = space.wrap(frame.positions)
    interior = space.face_distance(x, dims) >= border
    radii = np.array([_radius(e) for e in species])
    tree = _Tree(space, x, float(np.clip(1.6 * 2 * radii.max(), 3.0, 6.5)))
    i, j, shift, dist = tree.pairs()
    table = bond_table(species, types, i, j, dist, interior, np.any(np.abs(shift) > 1e-9, axis=1))
    if bond_length:
        table[:] = float(bond_length)
    rep, _ = periodicity_report(space, x, types, species, dims, border, table, overlap, cn_factor)
    rep["bond table"] = {f"{species[a]}-{species[b]}": float(table[a, b])
                         for a in range(len(species)) for b in range(a, len(species))}
    return rep


_ROWS = (("atoms", "{:d}"), ("border atoms", "{:d}"), ("min distance across faces", "{:.3f} Å"),
         ("min distance / bond (across faces)", "{:.2f}"), ("overlapping pairs", "{:d}"),
         ("overlapping pairs across faces", "{:d}"), ("under-coordinated (seam)", "{:d}"),
         ("over-coordinated (seam)", "{:d}"), ("under-coordinated (border)", "{:d}"),
         ("over-coordinated (border)", "{:d}"), ("number density interior (1/Å³)", "{:.4f}"),
         ("number density border (1/Å³)", "{:.4f}"), ("density (g/cm³)", "{:.3f}"))


def _fmt(fmt, value):
    if isinstance(value, float) and not np.isfinite(value):
        return "–"
    try:
        return fmt.format(value)
    except (ValueError, TypeError):
        return str(value)


def format_report(report):
    """Plain-text table of a report from `enforce_periodicity` (before/after) or `analyze` (one column)."""
    lines = []
    if "before" in report:
        b, a = report["before"], report["after"]
        lines.append(f"{'':38s}{'before':>12s}{'after':>12s}")
        for key, fmt in _ROWS:
            lines.append(f"{key:38s}{_fmt(fmt, b.get(key)):>12s}{_fmt(fmt, a.get(key)):>12s}")
        lines.append("")
        lines.append(f"removed {report['removed']}, added {report['added']}, moved {report['moved']} "
                     f"(Modified = 1 on {report['modified']} atoms)")
        cryst = report.get("crystalline") or {}
        if cryst:
            lines.append("fill: " + ", ".join(f"{el} {'crystal (' + str(n) + ' translations)' if n else 'amorphous'}"
                                              for el, n in cryst.items()))
        ref = b.get("reference coordination", {})
    else:
        for key, fmt in _ROWS:
            lines.append(f"{key:38s}{_fmt(fmt, report.get(key)):>12s}")
        ref = report.get("reference coordination", {})
    if ref:
        lines.append("interior coordination (5–95 %, mode): "
                     + ", ".join(f"{el} {lo}–{hi} ({mo})" for el, (lo, hi, mo) in ref.items()))
    table = report.get("bond table") or {}
    if table:
        lines.append("closest-approach distances: " + ", ".join(f"{k} {v:.2f} Å" for k, v in table.items()))
    return "\n".join(lines)
