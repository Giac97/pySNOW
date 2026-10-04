"""Initial magnetic moments, oxidation states and charges for DFT calculations.

The estimate follows the chemistry of every atom:

* **Ionic atoms** (bonded to N, P, As, O, S, Se, Te or halogens): formal oxidation states are found by charge
  balance with the common oxidation states of the elements (the most common ones are preferred). Mixed valence
  (e.g. Fe3O4) is distributed over the sites with a bond valence proxy: sites with shorter and more bonds get
  the higher oxidation states. The moment is the spin-only moment 2S of the d^n / f^n ion, high spin for 3d
  ions (low spin for Co3+ and Ni3+, which are low spin in most oxides, and for 4d/5d ions), zero for square
  planar d8 ions.
* **Metallic atoms** (Cr, Mn, Fe, Co, Ni, rare earths not bonded to anions): the bulk moment, increased towards
  the free atom (Hund's rule) moment for under-coordinated atoms (surfaces, edges, small clusters):
  m = m_bulk + (m_atom - m_bulk) · max(0, 1 - CN / CN_bulk).
* All other atoms start from `default` (0 by default).

Starting from the high spin solution is the standard choice in high-throughput DFT (e.g. Materials Project):
self-consistency easily reduces a moment that is too large, but rarely finds a magnetic solution from a small
one. Antiferromagnetic orders can be imposed by layers or by alternating nearest neighbours.

Charges are the oxidation states scaled by `charge_scale` (Bader charges are typically 50-70 % of the formal
ones), corrected to sum to the total charge.
"""

import itertools
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

# Cordero et al., Dalton Trans. 2008, 2832 (Å); high/low spin averages for Mn, Fe, Co
COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05, "Cl": 1.02, "Ar": 1.06,
    "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39, "Mn": 1.39, "Fe": 1.32, "Co": 1.26,
    "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20, "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16,
    "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75, "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42,
    "Pd": 1.39, "Ag": 1.45, "Cd": 1.44, "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40,
    "Cs": 2.44, "Ba": 2.15, "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Pm": 1.99, "Sm": 1.98, "Eu": 1.98,
    "Gd": 1.96, "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75,
    "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32, "Tl": 1.45,
    "Pb": 1.46, "Bi": 1.48,
}

# common oxidation states, most common first
OXIDATION_STATES = {
    "H": [1, -1], "Li": [1], "Be": [2], "B": [3], "C": [4, -4, 2], "N": [-3, 5, 3], "O": [-2, -1], "F": [-1],
    "Na": [1], "Mg": [2], "Al": [3], "Si": [4, -4], "P": [5, -3, 3], "S": [-2, 6, 4, -1], "Cl": [-1, 7, 5],
    "K": [1], "Ca": [2], "Sc": [3], "Ti": [4, 3, 2], "V": [5, 4, 3, 2], "Cr": [3, 6, 2, 4], "Mn": [2, 4, 3, 7, 6],
    "Fe": [3, 2], "Co": [2, 3, 4], "Ni": [2, 3, 4], "Cu": [2, 1], "Zn": [2], "Ga": [3], "Ge": [4, 2],
    "As": [-3, 5, 3], "Se": [-2, 4, 6], "Br": [-1], "Rb": [1], "Sr": [2], "Y": [3], "Zr": [4], "Nb": [5, 4, 3],
    "Mo": [6, 4, 5, 3], "Tc": [7, 4], "Ru": [4, 3, 2], "Rh": [3, 4], "Pd": [2, 4], "Ag": [1], "Cd": [2],
    "In": [3], "Sn": [4, 2], "Sb": [3, 5, -3], "Te": [-2, 4, 6], "I": [-1, 5, 7], "Cs": [1], "Ba": [2], "La": [3],
    "Ce": [3, 4], "Pr": [3, 4], "Nd": [3], "Pm": [3], "Sm": [3, 2], "Eu": [3, 2], "Gd": [3], "Tb": [3, 4],
    "Dy": [3], "Ho": [3], "Er": [3], "Tm": [3], "Yb": [3, 2], "Lu": [3], "Hf": [4], "Ta": [5], "W": [6, 4],
    "Re": [7, 4, 6], "Os": [4, 8], "Ir": [4, 3], "Pt": [2, 4], "Au": [3, 1], "Hg": [2, 1], "Tl": [1, 3],
    "Pb": [2, 4], "Bi": [3, 5],
}

ANION_FORMERS = {"N", "P", "As", "O", "S", "Se", "Te", "F", "Cl", "Br", "I"}

# metallic magnets: (bulk spin moment, free atom spin moment, bulk coordination with the 1.2 covalent cutoff)
METALLIC_MOMENTS = {
    "Cr": (0.6, 6.0, 14), "Mn": (2.5, 5.0, 12), "Fe": (2.2, 4.0, 14), "Co": (1.6, 3.0, 12), "Ni": (0.6, 2.0, 12),
    "Ce": (1.0, 1.0, 12), "Pr": (2.0, 2.0, 12), "Nd": (3.0, 3.0, 12), "Pm": (4.0, 4.0, 12), "Sm": (5.0, 5.0, 12),
    "Eu": (7.0, 7.0, 8), "Gd": (7.0, 7.0, 12), "Tb": (6.0, 6.0, 12), "Dy": (5.0, 5.0, 12), "Ho": (4.0, 4.0, 12),
    "Er": (3.0, 3.0, 12), "Tm": (2.0, 2.0, 12),
}

_SYMBOLS = ("X H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
            "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
            "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi").split()
BOND_TOLERANCE = 1.2   # bonded if d < 1.2 (r_i + r_j)


def atomic_number(symbol):
    return _SYMBOLS.index(symbol) if symbol in _SYMBOLS else 0


def shell_electrons(symbol, oxidation):
    """('d' or 'f', number of electrons) of the open shell of an ion, or (None, 0) for main group ions."""
    z = atomic_number(symbol)
    if 21 <= z <= 30:
        return "d", max(z - 18 - oxidation, 0)
    if 39 <= z <= 48:
        return "d", max(z - 36 - oxidation, 0)
    if 72 <= z <= 80:
        return "d", max(z - 68 - oxidation, 0)
    if 57 <= z <= 71:
        return "f", min(max(z - 54 - oxidation, 0), 14)
    return None, 0


def unpaired_electrons(shell, n, spin_state="high", square_planar=False):
    """Number of unpaired electrons of a d^n (octahedral field) or f^n ion."""
    if shell == "f":
        return n if n <= 7 else 14 - n
    if shell != "d":
        return 0
    if square_planar and n == 8:
        return 0
    if spin_state == "low":
        return [0, 1, 2, 3, 2, 1, 0, 1, 2, 1, 0][n]
    return n if n <= 5 else 10 - n


def nominal_valence(symbol):
    """Valence electrons of the outer shells (s + p, or s + d), a fallback when the pseudopotential is unknown."""
    z = atomic_number(symbol)
    for start, length in ((0, 2), (2, 8), (10, 8), (18, 18), (36, 18), (54, 32)):
        if z <= start + length:
            v = z - start
            if length == 32 and 57 <= z <= 71:
                return 3.0                       # lanthanides with the f shell in the core
            if length == 32 and v > 16:
                v -= 14
            return float(v)
    return 1.0


# ----------------------------------------------------------------------------------------------
# Neighbours
# ----------------------------------------------------------------------------------------------

def neighbor_pairs(positions, cell=None, pbc=(False, False, False), cutoff=3.5):
    """Pairs closer than `cutoff`, with periodic images along the periodic directions.

    Returns (i, j, d, v): every bond appears once, v being the vector from atom i to the image of atom j.
    """
    positions = np.asarray(positions, float)
    pbc = tuple(bool(p) for p in pbc)
    if not any(pbc) or cell is None:
        pairs = np.array(sorted(cKDTree(positions).query_pairs(cutoff)), int).reshape(-1, 2)
        v = positions[pairs[:, 1]] - positions[pairs[:, 0]]
        return pairs[:, 0], pairs[:, 1], np.linalg.norm(v, axis=1), v
    cell = np.asarray(cell, float)
    frac = positions @ np.linalg.inv(cell)
    frac[:, list(np.flatnonzero(pbc))] %= 1.0
    base = frac @ cell
    heights = 1.0 / np.linalg.norm(np.linalg.inv(cell).T, axis=1)
    reach = [int(np.ceil(cutoff / h)) if p else 0 for h, p in zip(heights, pbc)]
    tree = cKDTree(base)
    out = []
    for shift in itertools.product(*[range(-r, r + 1) for r in reach]):
        if shift < (0, 0, 0):
            continue          # the opposite image gives the same bonds seen from the other atom
        vector = np.array(shift) @ cell
        sparse = cKDTree(base + vector).sparse_distance_matrix(tree, cutoff, output_type="coo_matrix")
        j, i, d = sparse.row, sparse.col, sparse.data      # atom i, image of atom j
        keep = (i < j) if not any(shift) else np.ones(len(i), bool)
        out.append((i[keep], j[keep], d[keep], base[j[keep]] + vector - base[i[keep]]))
    i, j, d = (np.concatenate([o[k] for o in out]) for k in range(3))
    v = np.concatenate([o[3] for o in out]).reshape(-1, 3)
    keep = d > 1e-6
    return i[keep], j[keep], d[keep], v[keep]


def _bonds(elements, positions, cell, pbc, tolerance=BOND_TOLERANCE):
    radii = np.array([COVALENT_RADII.get(e, 1.5) for e in elements])
    i, j, d, v = neighbor_pairs(positions, cell, pbc, cutoff=2 * tolerance * radii.max())
    bonded = d < tolerance * (radii[i] + radii[j])
    return i[bonded], j[bonded], d[bonded], v[bonded]


# ----------------------------------------------------------------------------------------------
# Oxidation states
# ----------------------------------------------------------------------------------------------

def _solve_states(counts, target):
    """Oxidation state of every element ({el: state or average}) with the given total, or None."""
    elements = list(counts)
    options = [OXIDATION_STATES.get(el, [0]) for el in elements]
    if np.prod([len(o) for o in options], dtype=float) > 2e5:
        options = [o[:2] for o in options]
    best = None
    for combo in itertools.product(*[range(len(o)) for o in options]):
        total = sum(counts[el] * options[k][c] for k, (el, c) in enumerate(zip(elements, combo)))
        if total == target:
            score = sum(combo)
            if best is None or score < best[0]:
                best = (score, {el: float(options[k][c]) for k, (el, c) in enumerate(zip(elements, combo))})
    if best is not None:
        return best[1], None
    # mixed valence: one element takes a non-integer average between two of its states
    for k, el in enumerate(elements):
        positive = sorted(s for s in options[k] if s > 0)
        if len(positive) < 2:
            continue
        others = [m for m in range(len(elements)) if m != k]
        for combo in itertools.product(*[range(len(options[m])) for m in others]):
            rest = sum(counts[elements[m]] * options[m][c] for m, c in zip(others, combo))
            average = (target - rest) / counts[el]
            if positive[0] < average < positive[-1]:
                transition = shell_electrons(el, 0)[0] is not None
                score = sum(combo) + 1 + (0 if transition else 2)
                if best is None or score < best[0]:
                    states = {elements[m]: float(options[m][c]) for m, c in zip(others, combo)}
                    states[el] = average
                    best = (score, states, el)
    if best is not None:
        return best[1], best[2]
    return None, None


def oxidation_states(elements, positions, cell=None, pbc=(False, False, False), total_charge=0.0):
    """
    Formal oxidation states of the atoms bonded to anions (charge balance with common oxidation states).

    Returns
    -------
    states : np.ndarray
        oxidation state of each atom (0 for metallic atoms and atoms that cannot be assigned)
    ionic : np.ndarray
        True for atoms with an assigned oxidation state
    notes : list[str]
        information (e.g. how mixed valence was distributed)
    warnings : list[str]
        problems (e.g. no charge balanced assignment)
    """
    elements = np.asarray(elements).astype(str)
    n = len(elements)
    states, ionic, notes, warnings = np.zeros(n), np.zeros(n, bool), [], []
    i, j, d, _ = _bonds(elements, positions, cell, pbc)
    anion_former = np.isin(elements, list(ANION_FORMERS))
    # atoms taking part in ionic bonds: anion formers bonded to something, and atoms bonded to anion formers
    participant = np.zeros(n, bool)
    cross = anion_former[i] != anion_former[j]
    participant[i[cross]] = participant[j[cross]] = True
    same = anion_former[i] & anion_former[j] & (elements[i] != elements[j])   # e.g. S-O, P-O
    participant[i[same]] = participant[j[same]] = True
    if not participant.any():
        return states, ionic, notes, warnings
    counts = {el: int(np.sum(participant & (elements == el))) for el in dict.fromkeys(elements[participant])}
    solution, mixed = _solve_states(counts, round(total_charge))
    if solution is None:
        warnings.append("The atoms bonded to anions (" + " ".join(f"{el}{c}" for el, c in counts.items())
                        + ") are not charge balanced with common oxidation states (adsorbates, sub-oxides or "
                        "non-stoichiometric clusters): they are treated as neutral, metals with their metallic "
                        "moments.")
        return states, ionic, notes, warnings
    for el, state in solution.items():
        sel = participant & (elements == el)
        if el == mixed:
            states[sel] = _distribute_mixed(el, state, np.flatnonzero(sel), elements, anion_former, i, j, d)
            got = np.unique(states[sel]).astype(int)
            notes.append(f"Mixed valence {el}: average {state:+.2f}, assigned " + ", ".join(
                f"{np.sum(states[sel] == s)} × {el}{s:+d}" for s in got) + " (higher states on the sites with "
                "shorter and more bonds).")
        else:
            states[sel] = state
        ionic[sel] = True
    # metal atoms on the boundary of the ionic part (e.g. a metal surface under an adsorbed O) can be pushed below
    # their lowest oxidation state: treat them as metallic
    for el in counts:
        sel = participant & (elements == el)
        positives = [s for s in OXIDATION_STATES.get(el, []) if s > 0]
        if positives and el not in ANION_FORMERS and np.all(states[sel] < min(positives) - 1e-9):
            ionic[sel] = False
            states[sel] = 0.0
    return states, ionic, notes, warnings


def _bond_valence_proxy(indices, anion_former, i, j, d, b=0.37):
    """Σ exp(-d/b) over the anion neighbours of each atom: ranks the sites by bond valence (same R0)."""
    score = np.zeros(len(anion_former))
    to_anion = anion_former[j]
    np.add.at(score, i[to_anion], np.exp(-d[to_anion] / b))
    to_anion = anion_former[i]
    np.add.at(score, j[to_anion], np.exp(-d[to_anion] / b))
    return score[indices]


def _distribute_mixed(el, average, indices, elements, anion_former, i, j, d):
    states = sorted(s for s in OXIDATION_STATES[el] if s > 0)
    low = max(s for s in states if s <= average)
    high = min(s for s in states if s >= average)
    n_high = int(round((average - low) / (high - low) * len(indices))) if high > low else 0
    order = np.argsort(-_bond_valence_proxy(indices, anion_former, i, j, d), kind="stable")
    out = np.full(len(indices), float(low))
    out[order[:n_high]] = high
    return out


# ----------------------------------------------------------------------------------------------
# Moments
# ----------------------------------------------------------------------------------------------

def _square_planar(center, neighbors):
    """Four neighbours with angles close to 90° and 180° around the centre."""
    if len(neighbors) != 4:
        return False
    v = neighbors - center
    v /= np.linalg.norm(v, axis=1)[:, None]
    cosines = (v @ v.T)[np.triu_indices(4, 1)]
    return np.sum(cosines < -0.9) == 2 and np.all(np.abs(cosines[cosines >= -0.9]) < 0.3)


def _layers(values, tolerance, period=None):
    """Layer index of each value (gaps larger than `tolerance` separate layers); with a period the first and the
    last layer merge when they are closer than `tolerance` across the boundary."""
    order = np.argsort(values)
    layer = np.zeros(len(values), int)
    current = 0
    for prev, nxt in zip(order[:-1], order[1:]):
        if values[nxt] - values[prev] > tolerance:
            current += 1
        layer[nxt] = current
    if period is not None and current > 0 and values[order[0]] + period - values[order[-1]] <= tolerance:
        layer[layer == current] = 0
    return layer


@dataclass
class InitialGuess:
    elements: np.ndarray
    moments: np.ndarray            # μB
    oxidation: np.ndarray          # formal oxidation states (0 for metallic atoms)
    charges: np.ndarray            # starting charges (e, positive = fewer electrons)
    environment: np.ndarray        # 'ionic', 'metallic' or ''
    coordination: np.ndarray
    notes: list = field(default_factory=list)       # information
    warnings: list = field(default_factory=list)    # problems the user should look at

    def groups(self):
        """Rows (element, environment, oxidation, moment, charge, count) of the distinct kinds of atoms."""
        keys = {}
        for k in range(len(self.elements)):
            key = (self.elements[k], self.environment[k], round(float(self.oxidation[k]), 2),
                   round(float(self.moments[k]), 1), round(float(self.charges[k]), 2))
            keys[key] = keys.get(key, 0) + 1
        return [key + (count,) for key, count in keys.items()]

    @property
    def total_moment(self):
        return float(self.moments.sum())


def initial_guess(elements, positions, cell=None, pbc=(False, False, False), spin_state="auto", ordering="ferro",
                  direction=(0, 0, 1), default=0.0, scale=1.0, charge_scale=0.5, total_charge=0.0,
                  layer_tolerance=0.5) -> InitialGuess:
    """
    Initial magnetic moments and charges of a structure (see the module documentation).

    Parameters
    ----------
    elements, positions : chemical symbols and (N, 3) coordinates (Å)
    cell, pbc : cell vectors (rows) and periodic directions
    spin_state : 'auto' (high spin 3d ions except Co3+/Ni3+, low spin 4d/5d), 'high' or 'low'
    ordering : 'ferro', 'antiferro-layers' (alternating layers normal to `direction`) or 'antiferro-neighbours'
        (alternating signs between nearest magnetic neighbours)
    direction : Miller indices (h k l) of the layers, relative to the cell (Cartesian without a cell)
    default : moment of the atoms that are not magnetic (μB)
    scale : factor applied to the estimated moments (> 1 to start further above the expected solution)
    charge_scale : starting charges = charge_scale × oxidation state
    total_charge : total charge of the system (e)
    """
    elements = np.asarray(elements).astype(str)
    positions = np.asarray(positions, float)
    pbc = tuple(bool(p) for p in pbc)
    n = len(elements)
    oxidation, ionic, notes, warnings = oxidation_states(elements, positions, cell, pbc, total_charge)
    i, j, d, vectors = _bonds(elements, positions, cell, pbc)
    coordination = np.bincount(np.concatenate([i, j]), minlength=n)
    anion_former = np.isin(elements, list(ANION_FORMERS))

    anion_vectors = [[] for _ in range(n)]      # vectors to the anion neighbours of the ionic cations
    cations = ionic & (oxidation > 0)
    for a, b, v in zip(i, j, vectors):
        if cations[a] and anion_former[b]:
            anion_vectors[a].append(v)
        if cations[b] and anion_former[a]:
            anion_vectors[b].append(-v)

    moments = np.zeros(n)
    environment = np.full(n, "", dtype=object)
    environment[ionic] = "ionic"
    for k in range(n):
        el = elements[k]
        if ionic[k] and oxidation[k] > 0:
            shell, count = shell_electrons(el, int(round(oxidation[k])))
            if shell is None:
                continue
            neigh = np.array(anion_vectors[k]).reshape(-1, 3)
            planar = _square_planar(np.zeros(3), neigh)
            tetrahedral = len(neigh) == 4 and not planar
            state = spin_state
            if spin_state == "auto":
                low_3d = (el, int(round(oxidation[k]))) in (("Co", 3), ("Ni", 3)) and not tetrahedral
                state = "low" if atomic_number(el) > 30 or low_3d else "high"
            moments[k] = unpaired_electrons(shell, count, state, planar and spin_state != "high")
        elif not ionic[k] and el in METALLIC_MOMENTS:
            bulk, atom, cn_bulk = METALLIC_MOMENTS[el]
            moments[k] = bulk + (atom - bulk) * max(0.0, 1.0 - coordination[k] / cn_bulk)
            environment[k] = "metallic"
    moments *= scale
    moments[np.abs(moments) < 1e-6] = default
    magnetic = np.abs(moments) > 1e-6

    if ordering == "antiferro-layers" and magnetic.sum() > 1:
        hkl = np.asarray(direction, float)
        if not np.linalg.norm(hkl):
            raise ValueError("The direction of the antiferromagnetic layers must be non-zero")
        full_cell = cell is not None and np.linalg.matrix_rank(np.asarray(cell, float)) == 3
        periodic_layers = full_cell and all(pbc[k] for k in range(3) if hkl[k])
        if full_cell:
            reciprocal = hkl @ np.linalg.inv(np.asarray(cell, float)).T     # h b1 + k b2 + l b3 (without 2π)
            spacing = 1.0 / np.linalg.norm(reciprocal)
            # the phase h f1 + k f2 + l f3 grows by 1 every period of the (hkl) planes
            phase = positions[magnetic] @ reciprocal
            if periodic_layers:
                # lattice translations change the phase by multiples of gcd(h, k, l)
                period = float(np.gcd.reduce(np.round(hkl).astype(int))) if np.allclose(hkl, np.round(hkl)) else 1.0
                layer = _layers(np.mod(phase, period), layer_tolerance / spacing, period=period)
            else:
                layer = _layers(phase, layer_tolerance / spacing)
        else:
            layer = _layers(positions[magnetic] @ (hkl / np.linalg.norm(hkl)), layer_tolerance)
        _, layer = np.unique(layer, return_inverse=True)
        n_layers = layer.max() + 1
        moments[magnetic] *= np.where(layer % 2 == 0, 1.0, -1.0)
        if n_layers % 2 and periodic_layers:
            hkl_text = " ".join(f"{x:g}" for x in direction)
            warnings.append(f"{n_layers} magnetic layer(s) per period along ({hkl_text}): an odd number is not "
                            "compatible with periodic antiferromagnetic order. Use a supercell in which the order is "
                            "periodic (e.g. double the cell along a vector that crosses an odd number of layers).")
        else:
            notes.append(f"Antiferromagnetic order: {n_layers} alternating magnetic layers.")
    elif ordering == "antiferro-neighbours" and magnetic.sum() > 1:
        index = np.flatnonzero(magnetic)
        pi, pj, pd, _ = neighbor_pairs(positions[index], cell, pbc, cutoff=8.0)
        if len(pd):
            close = pd < 1.15 * pd.min()
            pi, pj = pi[close], pj[close]
            sign = np.zeros(len(index))
            adjacency = [[] for _ in index]
            for a, b in zip(pi, pj):
                adjacency[a].append(b)
                adjacency[b].append(a)
            for start in range(len(index)):
                if sign[start]:
                    continue
                sign[start] = 1.0
                queue = [start]
                while queue:
                    a = queue.pop()
                    for b in adjacency[a]:
                        if not sign[b]:
                            sign[b] = -sign[a]
                            queue.append(b)
            frustrated = int(np.sum(sign[pi] == sign[pj]))
            moments[index] *= sign
            if frustrated:
                warnings.append(f"Antiferromagnetic order between nearest magnetic neighbours: {frustrated} of "
                                f"{len(pi)} neighbour pairs are parallel (frustrated lattice, or a cell not compatible "
                                "with the order: replicate it).")
            else:
                notes.append("Antiferromagnetic order between nearest magnetic neighbours.")

    charges = charge_scale * oxidation
    residual = total_charge - charges.sum()
    if abs(residual) > 1e-9:
        charges += residual / n
        if np.any(ionic):
            warnings.append(f"Formal charges do not sum to the total charge: {residual:+.2f} e spread over all atoms.")
    return InitialGuess(elements, moments, oxidation, charges, environment.astype(str), coordination, notes, warnings)


def electron_parity_note(elements, total_charge=0.0, moments=None):
    """A warning if the number of electrons is odd and the initial moments vanish (isolated systems)."""
    electrons = sum(atomic_number(e) for e in np.asarray(elements).astype(str)) - total_charge
    if abs(electrons - round(electrons)) < 1e-9 and int(round(electrons)) % 2 == 1:
        if moments is None or not np.any(np.abs(moments) > 1e-6):
            return "Odd number of electrons: the calculation must be spin polarized with a non-zero initial moment."
    return ""
