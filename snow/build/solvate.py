"""Explicit solvation: solvent molecules packed around a solute, and solvation shells cut from (MD) frames.

`solvate` fills a box (periodic, with the density of the liquid) or a spherical shell (a droplet) around the
solute with randomly oriented solvent molecules, rejecting overlaps; every atom gets the properties 'Molecule'
(index of its molecule) and 'Solvent' (1 for solvent atoms). `solvation_shell` keeps the solute and the solvent
molecules within a distance of it (or the n nearest ones): microsolvated clusters for spectra or conformer
averaging. The packing is a starting point: relax it, or equilibrate it with MD, before production runs.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

AVOGADRO = 6.02214076e23

# name: (elements, positions in Å, liquid density g/cm³ at room temperature)
SOLVENTS = {
    "water": (["O", "H", "H"], [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]], 0.997),
    "methanol": (["C", "O", "H", "H", "H", "H"],
                 [[-0.046, 0.663, 0.0], [-0.046, -0.758, 0.0], [-1.086, 0.976, 0.0], [0.431, 1.076, 0.890],
                  [0.431, 1.076, -0.890], [0.861, -1.085, 0.0]], 0.792),
    "acetonitrile": (["C", "C", "N", "H", "H", "H"],
                     [[0.0, 0.0, -1.157], [0.0, 0.0, 0.302], [0.0, 0.0, 1.459], [0.0, 1.028, -1.535],
                      [0.890, -0.514, -1.535], [-0.890, -0.514, -1.535]], 0.786),
    "acetone": (["C", "O", "C", "C", "H", "H", "H", "H", "H", "H"],
                [[0.0, 0.0, 0.180], [0.0, 0.0, 1.393], [0.0, 1.284, -0.616], [0.0, -1.284, -0.616],
                 [0.0, 2.150, 0.044], [0.882, 1.320, -1.264], [-0.882, 1.320, -1.264], [0.0, -2.150, 0.044],
                 [0.882, -1.320, -1.264], [-0.882, -1.320, -1.264]], 0.784),
    "dmso": (["S", "O", "C", "C", "H", "H", "H", "H", "H", "H"],
             [[0.0, 0.0, 0.0], [0.0, 0.0, 1.50], [1.33, 0.94, -0.73], [-1.33, 0.94, -0.73], [1.30, 0.93, -1.82],
              [2.27, 0.53, -0.37], [1.23, 1.97, -0.39], [-1.30, 0.93, -1.82], [-2.27, 0.53, -0.37],
              [-1.23, 1.97, -0.39]], 1.100),
    "chloroform": (["C", "H", "Cl", "Cl", "Cl"],
                   [[0.0, 0.0, 0.0], [0.0, 0.0, 1.073], [0.0, 1.677, -0.502], [1.452, -0.838, -0.502],
                    [-1.452, -0.838, -0.502]], 1.489),
    "dichloromethane": (["C", "H", "H", "Cl", "Cl"],
                        [[0.0, 0.0, 0.0], [0.0, 0.898, 0.592], [0.0, -0.898, 0.592], [1.479, 0.0, -0.946],
                         [-1.479, 0.0, -0.946]], 1.326),
    "benzene": (["C"] * 6 + ["H"] * 6,
                [[1.397 * np.cos(k * np.pi / 3), 1.397 * np.sin(k * np.pi / 3), 0.0] for k in range(6)]
                + [[2.481 * np.cos(k * np.pi / 3), 2.481 * np.sin(k * np.pi / 3), 0.0] for k in range(6)], 0.876),
}
VDW = {"H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "S": 1.80, "Cl": 1.75, "Br": 1.85, "I": 1.98,
       "P": 1.80, "Si": 2.10}


def _mass(elements):
    from snow.misc.constants import mass
    return float(sum(mass.get(el, 12.0) for el in elements))


def solvent_molecule(name, path=None):
    """(elements, positions centred on the centroid) of a solvent: a built-in one, or the first frame of a
    structure file."""
    if path:
        from snow.gui.core.io import open_source
        frame = open_source(path).get_frame(0)
        elements, positions = list(frame.elements), np.asarray(frame.positions, float)
    else:
        if name not in SOLVENTS:
            raise ValueError(f"Unknown solvent {name} (available: {', '.join(SOLVENTS)})")
        elements, positions, _ = SOLVENTS[name]
        positions = np.asarray(positions, float)
    return list(elements), positions - positions.mean(axis=0)


def solvate(frame, solvent="water", mode="box", padding=8.0, density=None, min_distance=2.0, seed=0,
            solvent_path=None, max_molecules=None):
    """Frame of the solute (frame) with solvent molecules.

    mode 'box': a periodic orthorhombic box with `padding` Å around the solute (or the periodic cell of the frame,
    filled), at the density of the liquid; 'sphere': a droplet extending `padding` Å beyond the solute.
    density: g/cm³ (default: the liquid's); min_distance: smallest distance between atoms of different molecules.
    """
    rng = np.random.default_rng(seed)
    elements, mol = solvent_molecule(solvent, solvent_path)
    rho = density or (SOLVENTS[solvent][2] if solvent in SOLVENTS and not solvent_path else 1.0)
    solute_pos = np.asarray(frame.positions, float)
    solute_el = list(frame.elements)
    periodic_cell = frame.box is not None and all(frame.pbc) and mode == "box"
    if periodic_cell:
        cell = np.asarray(frame.box, float)
        origin = np.asarray(frame.origin, float)
        if not np.allclose(cell - np.diag(np.diag(cell)), 0.0):
            raise ValueError("Only orthorhombic cells can be filled: build a box around the solute instead")
        lengths = np.diag(cell)
        volume = float(np.prod(lengths))
    elif mode == "box":
        lo, hi = solute_pos.min(axis=0) - padding, solute_pos.max(axis=0) + padding
        lengths = hi - lo
        origin = lo
        cell = np.diag(lengths)
        volume = float(np.prod(lengths))
    else:
        centre = solute_pos.mean(axis=0) if len(solute_pos) else np.zeros(3)
        radius = (np.linalg.norm(solute_pos - centre, axis=1).max() if len(solute_pos) else 0.0) + padding
        volume = 4 / 3 * np.pi * radius ** 3
    solute_volume = sum(4 / 3 * np.pi * VDW.get(el, 1.8) ** 3 for el in solute_el)
    free = max(volume - solute_volume, 0.0)
    target = int(round(rho * free * 1e-24 * AVOGADRO / _mass(elements)))
    if max_molecules:
        target = min(target, int(max_molecules))
    box = lengths if mode == "box" else None

    def tree(points):
        if box is not None:
            return cKDTree(np.mod(points - origin, box), boxsize=box)
        return cKDTree(points)

    all_pos = solute_pos.copy() if len(solute_pos) else np.zeros((0, 3))
    current = tree(all_pos) if len(all_pos) else None
    out_pos, out_el, molecule, solvent_flag = list(solute_pos), list(solute_el), [0] * len(solute_el), \
        [0] * len(solute_el)
    added, attempts, pending = 0, 0, []
    while added < target and attempts < 200 * max(target, 1):
        attempts += 1
        if mode == "box":
            centre_k = origin + rng.random(3) * lengths
        else:
            direction = rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            centre_k = centre + direction * radius * rng.random() ** (1 / 3)
        pts = Rotation.random(random_state=rng.integers(1 << 31)).apply(mol) + centre_k
        if mode == "sphere" and np.any(np.linalg.norm(pts - centre, axis=1) > radius):
            continue
        query = np.mod(pts - origin, box) if box is not None else pts
        if current is not None and np.isfinite(current.query(query, distance_upper_bound=min_distance)[0]).any():
            continue
        if pending:
            p = np.concatenate(pending)
            d = pts[:, None, :] - p[None, :, :]
            if box is not None:
                d -= box * np.round(d / box)
            if (np.linalg.norm(d, axis=2) < min_distance).any():
                continue
        pending.append(pts)
        added += 1
        out_pos += list(pts)
        out_el += elements
        molecule += [added] * len(elements)
        solvent_flag += [1] * len(elements)
        if len(pending) >= 50:                      # rebuild the tree with the new molecules
            all_pos = np.asarray(out_pos)
            current = tree(all_pos)
            pending = []
    from snow.gui.core.frame import Frame
    out = Frame(np.array(out_el), np.asarray(out_pos, float),
                box=cell if mode == "box" else None, origin=origin if mode == "box" else np.zeros(3),
                pbc=(True, True, True) if mode == "box" else (False, False, False))
    out.properties["Molecule"] = np.asarray(molecule, int)
    out.properties["Solvent"] = np.asarray(solvent_flag, int)
    out.attributes.update({"Solvent molecules": added, "Solvent": solvent_path or solvent,
                           "Target solvent molecules": target,
                           "Solvent density (g/cm3)": round(added * _mass(elements) / AVOGADRO / (free * 1e-24), 3)
                           if free else 0.0})
    return out


def molecules(frame):
    """Molecule index of every atom: the 'Molecule' property, or the connected components of the bonds."""
    if "Molecule" in frame.properties:
        return np.asarray(frame.properties["Molecule"], int)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from snow.porous.periodic import bonds
    periodic = frame.box is not None and any(frame.pbc)
    if periodic:
        cell, pbc = frame.box, tuple(frame.pbc)
        pos = frame.positions - frame.origin
    else:                                   # an enclosing box without periodicity
        lo = frame.positions.min(axis=0) - 5.0
        cell, pbc = np.diag(np.ptp(frame.positions, axis=0) + 10.0), (False, False, False)
        pos = frame.positions - lo
    i, j = bonds(frame.elements, pos, cell, pbc=pbc)[:2]
    n = frame.n_atoms
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def solvation_shell(frame, solute_mask, radius=4.0, nearest=0, unwrap=True):
    """Mask of the atoms of the solute and of the solvent molecules with an atom within `radius` Å of it (or
    the `nearest` closest molecules, if > 0)."""
    mol = molecules(frame)
    solute_mask = np.asarray(solute_mask, bool)
    if not solute_mask.any():
        raise ValueError("No solute atoms")
    pos = frame.positions
    periodic = frame.box is not None and any(frame.pbc)
    solute_ids = set(mol[solute_mask].tolist())
    keep = np.isin(mol, list(solute_ids))
    others = np.flatnonzero(~keep)
    if not len(others):
        return keep
    box = None if frame.box is None else np.asarray(frame.box, float)
    lengths = None if box is None else np.diagonal(box)
    if not periodic or (all(frame.pbc) and not np.count_nonzero(box - np.diag(lengths)) and np.all(lengths > 0)):
        # open or orthorhombic fully periodic cell: nearest solute atom from a k-d tree (minimum image via boxsize)
        if periodic:
            x = np.mod(pos - frame.origin, lengths)
            x = np.where(x >= lengths, 0.0, x)          # np.mod can round up to the box length
            dist = cKDTree(x[solute_mask], boxsize=lengths).query(x[others])[0]
        else:
            dist = cKDTree(pos[solute_mask]).query(pos[others])[0]
    else:                                   # general triclinic or partly periodic cell
        d = pos[others][:, None, :] - pos[solute_mask][None, :, :]
        f = d @ np.linalg.inv(box)
        f -= np.round(f) * np.asarray(frame.pbc, float)
        dist = np.linalg.norm(f @ box, axis=2).min(axis=1)
    # closest distance of every solvent molecule, molecules in order of first appearance (ties in `nearest`)
    ids, first, inverse = np.unique(mol[others], return_index=True, return_inverse=True)
    closest = np.full(len(ids), np.inf)
    np.minimum.at(closest, inverse.ravel(), dist)
    order = np.argsort(first, kind="stable")
    ids, closest = ids[order], closest[order]
    if nearest and nearest > 0:
        chosen = ids[np.argsort(closest, kind="stable")[:int(nearest)]]
    else:
        chosen = ids[closest <= radius]
    return keep | np.isin(mol, chosen)


def gather_shell(frame, mask):
    """Positions of the kept atoms with the molecules made whole and next to the solute (periodic images)."""
    pos = frame.positions.copy()
    if frame.box is None or not any(frame.pbc):
        return pos[mask]
    mol = molecules(frame)
    inv = np.linalg.inv(frame.box)
    pbc = np.asarray(frame.pbc, float)
    kept = np.flatnonzero(mask)
    ref = pos[kept[0]]
    for m in np.unique(mol[kept]):
        atoms = kept[mol[kept] == m]
        anchor = pos[atoms[0]]
        f = (anchor - ref) @ inv
        anchor = anchor - (np.round(f) * pbc) @ frame.box
        for a in atoms:
            f = (pos[a] - anchor) @ inv
            pos[a] = anchor + (f - np.round(f) * pbc) @ frame.box
    return pos[mask]


__all__ = ["SOLVENTS", "solvate", "solvent_molecule", "molecules", "solvation_shell", "gather_shell"]
