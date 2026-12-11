"""Surfaces with Quantum ESPRESSO (tasks of snow.electronic.qe_analysis_tasks):

* slab geometry: surface normal, vacuum gap, layers, the dipole correction placed in the vacuum
  (tefield/dipfield, edir, emaxpos, eopreg)
* work function from the planar (and macroscopic) average of the bare + Hartree potential: vacuum level on each side
  of the slab − Fermi level (two values for asymmetric slabs with the dipole correction)
* surface energy from a series of slabs: linear fit E(N) = 2Aγ + N ε_bulk (Fiorentini-Methfessel), which avoids the
  divergence of γ with a bulk reference computed separately; slabs built from the bulk on screen (ASE surface)
* adsorption energies with molecular references (½H2, H2O − H2, CO − H2O + H2, ...)
* fragments of a structure (adsorbate / substrate, two molecules) for adsorption energies and density differences
"""

import numpy as np

EV_A2_J_M2 = 16.021766208

# reference molecules per element: [(molecule, coefficient)] giving the chemical potential μ_X
REFERENCES = {
    "H": {"H2": [("H2", 0.5)]},
    "O": {"H2O": [("H2O", 1.0), ("H2", -1.0)]},
    "N": {"N2": [("N2", 0.5)], "NH3": [("NH3", 1.0), ("H2", -1.5)]},
    "C": {"CO": [("CO", 1.0), ("H2O", -1.0), ("H2", 1.0)], "CH4": [("CH4", 1.0), ("H2", -2.0)]},
    "S": {"H2S": [("H2S", 1.0), ("H2", -1.0)]},
    "F": {"HF": [("HF", 1.0), ("H2", -0.5)]},
    "Cl": {"HCl": [("HCl", 1.0), ("H2", -0.5)]},
}
NONMETALS = set("H B C N O F P S Cl Se Br I".split())


# --------------------------------------------------------------------------------------------
# Slab geometry
# --------------------------------------------------------------------------------------------

def _largest_gap(frac):
    """(start, width) of the largest empty interval of fractional coordinates in [0, 1) (periodic)."""
    f = np.sort(np.mod(np.asarray(frac, float), 1.0))
    if len(f) == 0:
        return 0.0, 1.0
    gaps = np.diff(np.concatenate([f, [f[0] + 1.0]]))
    k = int(np.argmax(gaps))
    return float(f[k]), float(gaps[k])


def slab_geometry(cell, positions, axis=None, origin=None):
    """Geometry of a slab: {'axis' (0-2), 'length' (Å, spacing of the lattice planes along the normal), 'top',
    'bottom' (fractional coordinates of the outermost atoms: the vacuum goes from top to bottom + 1), 'gap'
    (fractional), 'vacuum' (Å), 'area' (Å², of the two other cell vectors), 'layers' (fractional positions of the
    atomic layers), 'spacing' (Å, median interlayer distance)}. axis None: the cell vector with the widest vacuum."""
    cell = np.asarray(cell, float)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    frac = (np.asarray(positions, float) - origin) @ np.linalg.inv(cell)

    def plane_spacing(k):
        a, b = cell[[i for i in range(3) if i != k]]
        n = np.cross(a, b)
        return abs(np.dot(cell[k], n / np.linalg.norm(n))), float(np.linalg.norm(n))

    if axis is None:
        widths = [_largest_gap(frac[:, k])[1] * plane_spacing(k)[0] for k in range(3)]
        axis = int(np.argmax(widths))
    length, area = plane_spacing(axis)
    start, gap = _largest_gap(frac[:, axis])
    top = start
    bottom = np.mod(start + gap, 1.0)
    # atoms unwrapped so that the slab is contiguous (from bottom to top)
    z = np.mod(frac[:, axis] - bottom + 1e-6, 1.0) - 1e-6 + bottom
    zs = np.sort(z)
    layers = [[zs[0]]]
    for v in zs[1:]:
        if (v - layers[-1][-1]) * length > 0.5:
            layers.append([v])
        else:
            layers[-1].append(v)
    centres = [float(np.mean(lay)) for lay in layers]
    spacing = float(np.median(np.diff(centres)) * length) if len(centres) > 1 else 0.0
    return {"axis": int(axis), "length": float(length), "top": float(np.mod(top, 1.0)), "bottom": float(bottom),
            "gap": float(gap), "vacuum": float(gap * length), "area": float(area), "layers": centres,
            "spacing": spacing, "z_atoms": z.tolist()}


def dipole_parameters(geometry, eopreg=0.1):
    """pw.x keys of the dipole correction in the middle of the vacuum: ({CONTROL}, {SYSTEM}).
    The saw-tooth region [emaxpos, emaxpos + eopreg] is centred in the vacuum and at most a third of it."""
    gap = geometry["gap"]
    width = min(eopreg, gap / 3.0)
    centre = geometry["top"] + gap / 2.0
    emaxpos = float(np.mod(centre - width / 2.0, 1.0))
    return ({"tefield": True, "dipfield": True},
            {"edir": geometry["axis"] + 1, "emaxpos": round(emaxpos, 5), "eopreg": round(width, 5), "eamp": 0.0})


def _region_mean(s, v, a, b, margin):
    """Mean of v over fractional coordinates s in the periodic interval [a + margin, b − margin]."""
    a, b = a + margin, b - margin
    if b <= a:
        return None
    sel = (np.mod(s - a, 1.0) <= (b - a))
    return float(np.mean(v[sel])) if sel.any() else None


def work_function(x, v, fermi, geometry, dipole=None):
    """Work function from the planar average v (eV) of the electrostatic potential at distances x (Å) along the
    normal. dipole: the SYSTEM keys of dipole_parameters (or None). Returns {'vacuum_top', 'vacuum_bottom',
    'phi_top', 'phi_bottom', 'phi' (mean), 'dipole_step' (eV), 'macroscopic' (list), 'window' (Å)}; the top side is
    the vacuum just above the outermost atoms along +normal."""
    from snow.electronic.volumetric import macroscopic_average
    x, v = np.asarray(x, float), np.asarray(v, float)
    length = geometry["length"]
    s = x / length
    top, gap = geometry["top"], geometry["gap"]
    margin = min(0.4 / length, gap / 20)                  # 0.4 Å from the saw-tooth edges
    if dipole:
        e0, w = dipole["emaxpos"], dipole["eopreg"]
        # the far half of each side (from the atoms), up to the saw-tooth
        up_a = top + 0.5 * np.mod(e0 - top, 1.0)
        v_top = _region_mean(s, v, up_a, up_a + 0.5 * np.mod(e0 - top, 1.0), margin)
        lo_a = e0 + w
        lo_len = np.mod(top + gap - lo_a, 1.0)
        v_bottom = _region_mean(s, v, lo_a, lo_a + 0.5 * lo_len, margin)
    else:
        v_top = v_bottom = _region_mean(s, v, top + 0.25 * gap, top + 0.75 * gap, 0.0)
    out = {"vacuum_top": v_top, "vacuum_bottom": v_bottom, "fermi": fermi,
           "window": geometry.get("spacing") or 0.0}
    out["macroscopic"] = macroscopic_average(x, v, out["window"]).tolist() if out["window"] > 0 else v.tolist()
    if fermi is not None:
        out["phi_top"] = None if v_top is None else v_top - fermi
        out["phi_bottom"] = None if v_bottom is None else v_bottom - fermi
        both = [p for p in (out["phi_top"], out["phi_bottom"]) if p is not None]
        out["phi"] = float(np.mean(both)) if both else None
    if v_top is not None and v_bottom is not None:
        out["dipole_step"] = v_top - v_bottom
    return out


# --------------------------------------------------------------------------------------------
# Slabs and surface energies
# --------------------------------------------------------------------------------------------

def _atoms(frame):
    from ase import Atoms
    return Atoms(frame.elements.tolist(), positions=np.asarray(frame.positions) - frame.origin, cell=frame.box,
                 pbc=True)


def _frame(atoms, pbc):
    from snow.gui.core.frame import Frame
    return Frame(np.array(atoms.get_chemical_symbols()), atoms.positions.copy(), box=np.array(atoms.cell),
                 pbc=tuple(pbc))


def parse_miller(text):
    """(h, k, l) from '111', '1 1 0', '1,0,0' or '(1-10)'."""
    t = str(text).strip().strip("()[]")
    if any(c in t for c in " ,;"):
        parts = [int(p) for p in t.replace(",", " ").replace(";", " ").split()]
    else:
        parts, k = [], 0
        while k < len(t):
            if t[k] == "-":
                parts.append(-int(t[k + 1]))
                k += 2
            else:
                parts.append(int(t[k]))
                k += 1
    if len(parts) != 3 or not any(parts):
        raise ValueError(f"Miller indices '{text}': three integers, e.g. 111 or 1 1 0")
    return tuple(parts)


def build_slab(frame, miller, layers, vacuum):
    """Slab of `layers` layers (ASE surface: repeats of the oriented bulk cell along the normal) with `vacuum` Å on
    each side, from the periodic bulk frame; c is along z, the in-plane cell does not depend on the thickness."""
    from ase.build import surface
    if frame.box is None:
        raise ValueError("The surface tasks build slabs from a periodic bulk structure")
    slab = surface(_atoms(frame), miller, int(layers), vacuum=float(vacuum), periodic=True)
    return _frame(slab, (True, True, False))


def oriented_bulk(frame, miller):
    """The oriented bulk cell of build_slab (one layer, no vacuum, periodic): the bulk reference."""
    from ase.build import surface
    import itertools
    unit = surface(_atoms(frame), miller, 1, vacuum=None, periodic=True)
    # the third vector of ASE's unit is the layer spacing along the normal (no in-plane offset): it is replaced by a
    # bulk lattice vector with the same normal component (e.g. the ABC stacking of fcc(111)). The rotation of ASE's
    # cell is recovered from the in-plane vectors, which are lattice vectors.
    cell = np.array(unit.cell)
    lattice = np.asarray(frame.box, float)
    combos = [np.array(m) @ lattice for m in itertools.product(range(-4, 5), repeat=3) if any(m)]
    la, lb, ab = np.linalg.norm(cell[0]), np.linalg.norm(cell[1]), np.dot(cell[0], cell[1])
    cand_a = [v for v in combos if abs(np.linalg.norm(v) - la) < 1e-5]
    cand_b = [v for v in combos if abs(np.linalg.norm(v) - lb) < 1e-5]
    rot = None
    for va in cand_a:
        for vb in cand_b:
            if abs(np.dot(va, vb) - ab) < 1e-5:
                src = np.array([va, vb, np.cross(va, vb)])
                dst = np.array([cell[0], cell[1], np.cross(cell[0], cell[1])])
                rot = np.linalg.solve(src, dst)          # row vectors: v_rot = v @ rot
                break
        if rot is not None:
            break
    if rot is not None:
        normal = np.cross(cell[0], cell[1])
        normal /= np.linalg.norm(normal)
        d = abs(np.dot(cell[2], normal))
        best = None
        for v in combos:
            w = v @ rot
            if abs(np.dot(w, normal) - d) < 1e-4 and (best is None or np.linalg.norm(w) < np.linalg.norm(best) - 1e-9):
                best = w
        if best is not None:
            unit.set_cell([cell[0], cell[1], best], scale_atoms=False)
            unit.wrap()
    return _frame(unit, (True, True, True))


def surface_energies(layers, energies, area, n_atoms=None, bulk_per_layer=None, bulk_per_atom=None):
    """Surface energies (both faces equal) of slabs of `layers` layers with total energies (eV) and the in-plane
    area (Å²). Fiorentini-Methfessel: linear fit E(N) = 2Aγ + N ε (≥ 2 slabs). With a bulk reference (per layer,
    or per atom with n_atoms), γ_N = (E_N − N ε_bulk)/2A for every slab. Values in eV/Å² and J/m²."""
    n = np.asarray(layers, float)
    e = np.asarray(energies, float)
    ok = np.isfinite(e)
    out = {"layers": n.tolist(), "energies": e.tolist(), "area": float(area), "rows": []}
    if ok.sum() >= 2:
        slope, intercept = np.polyfit(n[ok], e[ok], 1)
        gamma = intercept / (2 * area)
        out.update(fit_bulk_per_layer=float(slope), fit_intercept=float(intercept), gamma_fit=float(gamma),
                   gamma_fit_J=float(gamma * EV_A2_J_M2))
        if ok.sum() >= 3:
            res = e[ok] - np.polyval([slope, intercept], n[ok])
            out["fit_rms_meV"] = float(np.sqrt(np.mean(res ** 2)) * 1000)
    ref = bulk_per_layer
    if ref is None and bulk_per_atom is not None and n_atoms is not None:
        per_layer = np.asarray(n_atoms, float) / np.maximum(n, 1)
        ref = float(np.mean(per_layer)) * bulk_per_atom
    if ref is not None:
        out["bulk_per_layer"] = float(ref)
    for k, (nk, ek) in enumerate(zip(n, e)):
        row = {"layers": int(nk), "energy": float(ek)}
        if ref is not None and np.isfinite(ek):
            g = (ek - nk * ref) / (2 * area)
            row.update(gamma=float(g), gamma_J=float(g * EV_A2_J_M2))
        if "fit_bulk_per_layer" in out and np.isfinite(ek):    # γ_N with the fitted bulk energy
            g = (ek - nk * out["fit_bulk_per_layer"]) / (2 * area)
            row.update(gamma_fitref=float(g), gamma_fitref_J=float(g * EV_A2_J_M2))
        out["rows"].append(row)
    return out


# --------------------------------------------------------------------------------------------
# Adsorption and fragments
# --------------------------------------------------------------------------------------------

def reference_scheme(composition, choices=None):
    """{element: [(molecule, coefficient)]} for the chemical potentials of the adsorbate elements; choices:
    {element: molecule} among REFERENCES (e.g. {'C': 'CH4', 'N': 'NH3'})."""
    choices = choices or {}
    out = {}
    for el in composition:
        if el not in REFERENCES:
            raise ValueError(f"No reference molecule for {el} (available: {', '.join(REFERENCES)})")
        options = REFERENCES[el]
        key = choices.get(el) if choices.get(el) in options else next(iter(options))
        out[el] = options[key]
    return out


def molecules_needed(scheme):
    return list(dict.fromkeys(m for terms in scheme.values() for m, _ in terms))


def reference_molecule(name, box):
    """Frame of a reference molecule (ASE g2 geometry) centred in a cubic box (Å), not periodic."""
    from ase.build import molecule
    from snow.gui.core.frame import Frame
    m = molecule(name)
    m.center()
    pos = m.positions - m.positions.mean(axis=0) + box / 2.0
    return Frame(np.array(m.get_chemical_symbols()), pos, box=np.eye(3) * box, pbc=(True, True, True))


def chemical_potentials(scheme, energies):
    """{element: μ (eV)} from the energies of the reference molecules."""
    return {el: float(sum(c * energies[m] for m, c in terms)) for el, terms in scheme.items()}


def adsorption_energy(e_total, e_substrate, composition, mu):
    """E_ads = E(substrate + adsorbate) − E(substrate) − Σ n_X μ_X."""
    return float(e_total - e_substrate - sum(n * mu[el] for el, n in composition.items()))


def composition_of(elements):
    out = {}
    for el in elements:
        out[el] = out.get(el, 0) + 1
    return out


def fragment_mask(frame, mode="auto", expression=""):
    """Atoms of fragment A (adsorbate, or the first part) as a boolean mask.

    mode 'selection': the selected atoms; 'expression': a boolean expression of the atom properties (e.g.
    'Element == "H"' or 'Position.Z > 12'); 'indices': atom indices (0-based, '0-3, 7'); 'auto': the selected
    atoms if any, else the non-metal atoms above the topmost metal atom along the slab normal (an adsorbate),
    else the molecule (bonded fragment) of the first atom."""
    n = frame.n_atoms
    if mode == "selection" or (mode == "auto" and "Selection" in frame.properties
                               and 0 < int(np.sum(frame.properties["Selection"])) < n):
        if "Selection" not in frame.properties:
            raise ValueError("No selected atoms: select fragment A first")
        mask = np.asarray(frame.properties["Selection"]).astype(bool)
    elif mode == "expression":
        from snow.gui.core.expressions import evaluate
        if not expression.strip():
            raise ValueError("Write the expression of fragment A (e.g. Element == \"H\")")
        mask = np.asarray(evaluate(frame, expression)).astype(bool)
    elif mode == "indices":
        mask = np.zeros(n, bool)
        for part in str(expression).replace(";", ",").split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part[1:]:
                a, b = part.split("-", 1)
                mask[int(a):int(b) + 1] = True
            else:
                mask[int(part)] = True
    else:
        mask = _auto_fragment(frame)
    if not mask.any() or mask.all():
        if mode == "auto":
            raise ValueError("No adsorbate or separate molecule found: choose fragment A by selection, expression or "
                             "indices")
        raise ValueError("Fragment A must contain some, but not all, of the atoms")
    return mask


def _auto_fragment(frame):
    el = frame.elements
    nonmetal = np.array([e in NONMETALS for e in el])
    if nonmetal.any() and (~nonmetal).any() and frame.box is not None:
        geo = slab_geometry(frame.box, frame.positions, None, frame.origin)
        z = np.asarray(geo["z_atoms"]) * geo["length"]
        top_metal = z[~nonmetal].max()
        mask = nonmetal & (z > top_metal + 0.3)
        if mask.any():
            return mask
    from ase.neighborlist import NeighborList, natural_cutoffs
    atoms = _atoms(frame) if frame.box is not None else None
    if atoms is None:
        from ase import Atoms
        atoms = Atoms(el.tolist(), positions=frame.positions)
    else:
        atoms.pbc = frame.pbc
    nl = NeighborList(natural_cutoffs(atoms, mult=1.1), self_interaction=False, bothways=True)
    nl.update(atoms)
    seen = {0}
    todo = [0]
    while todo:
        i = todo.pop()
        for j in nl.get_neighbors(i)[0]:
            if j not in seen:
                seen.add(int(j))
                todo.append(int(j))
    mask = np.zeros(len(el), bool)
    mask[list(seen)] = True
    return mask


def subframe(frame, mask):
    """The atoms of mask in the same cell."""
    from snow.gui.core.frame import Frame
    mask = np.asarray(mask, bool)
    props = {k: np.asarray(v)[mask] for k, v in frame.properties.items()
             if np.ndim(v) >= 1 and len(v) == frame.n_atoms}
    return Frame(frame.elements[mask], np.asarray(frame.positions)[mask], box=frame.box, origin=frame.origin,
                 pbc=frame.pbc, properties=props)


__all__ = ["EV_A2_J_M2", "REFERENCES", "slab_geometry", "dipole_parameters", "work_function", "parse_miller",
           "build_slab", "oriented_bulk", "surface_energies", "reference_scheme", "molecules_needed",
           "reference_molecule", "chemical_potentials", "adsorption_energy", "composition_of", "fragment_mask",
           "subframe"]
