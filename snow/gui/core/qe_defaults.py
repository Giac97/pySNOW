"""Physically motivated pw.x settings for a structure ("Auto-setup" of the pw.x dialog).

`analyze_structure` classifies the structure (bulk, slab, wire, molecule/cluster; layered or molecular crystals,
adsorbates; metal or insulator from the elements, optionally checked with the gap of a previous output) and
`suggest` turns it into a list of `Suggestion`s, each with an explanation and the changes it makes, so that the
user applies them one by one.
"""

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

METALS = set("""Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Cs Ba
La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi""".split())
ANIONS = {"N", "P", "As", "O", "S", "Se", "Te", "F", "Cl", "Br", "I", "H"}
SEMICONDUCTORS = {"Si", "Ge", "C", "B", "Se", "Te", "As", "Sb", "P", "S"}
MAGNETIC = {"Cr", "Mn", "Fe", "Co", "Ni", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm"}
TRANSITION_3D = {"Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn"}
ORGANIC = {"H", "C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B"}

# Hubbard U (eV) of the Materials Project for oxides and fluorides (fitted to oxidation energies, Wang et al.,
# PRB 73, 195107 (2006); Jain et al., Comput. Mater. Sci. 50, 2295 (2011)); Cu from Wang et al.
HUBBARD_U = {"Co": ("3d", 3.32), "Cr": ("3d", 3.7), "Fe": ("3d", 5.3), "Mn": ("3d", 3.9), "Mo": ("4d", 4.38),
             "Ni": ("3d", 6.2), "V": ("3d", 3.25), "W": ("5d", 6.2), "Cu": ("3d", 4.0)}
HUBBARD_ANIONS = {"O", "F"}

VACUUM_GAP = 5.0          # Å of empty space along a direction: vacuum (slab, wire, molecule)
LAYER_GAP = 2.4           # Å between atomic planes without bonds: van der Waals gap


@dataclass
class StructureKind:
    kind: str = "bulk"                    # 'bulk', 'slab', 'wire', 'molecule'
    periodic: tuple = (True, True, True)
    vacuum_axes: list = field(default_factory=list)
    gaps: list = field(default_factory=list)          # largest empty gap along each cell vector (Å)
    gap_centers: list = field(default_factory=list)   # fractional coordinate of the middle of the gap
    gap_fractions: list = field(default_factory=list)  # width of the gap as a fraction of the cell vector
    extent: float = 0.0                   # size of the molecule/cluster (Å)
    n_fragments: int = 1                  # bonded fragments
    layered_axes: list = field(default_factory=list)
    adsorbate: bool = False               # molecule(s) of light elements on a slab
    molecular_crystal: bool = False
    symmetric_slab: bool = True
    metal: Optional[bool] = None          # None: uncertain
    metal_reason: str = ""
    magnetic_elements: list = field(default_factory=list)
    nelec_parity_odd: bool = False
    o2_like: bool = False

    def describe(self):
        text = {"bulk": "bulk crystal", "slab": "slab (surface)", "wire": "wire / 1D system",
                "molecule": "molecule or cluster"}[self.kind]
        if self.vacuum_axes:
            text += " — vacuum along " + ", ".join("abc"[a] for a in self.vacuum_axes)
        if self.layered_axes:
            text += "; layered (van der Waals gaps along " + ", ".join("abc"[a] for a in self.layered_axes) + ")"
        if self.molecular_crystal:
            text += f"; molecular crystal ({self.n_fragments} molecules)"
        if self.adsorbate:
            text += "; adsorbate on the surface"
        return text


def _components(n, i, j):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b in zip(i, j):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return np.array([find(a) for a in range(n)])


def _largest_gap(values, period):
    """(width, center) of the largest gap of points on a circle of length `period`."""
    v = np.sort(np.mod(values, period))
    if len(v) == 1:
        return period, (v[0] + period / 2) % period
    d = np.diff(np.concatenate([v, [v[0] + period]]))
    k = int(np.argmax(d))
    return float(d[k]), float((v[k] + d[k] / 2) % period)


def analyze_structure(elements, cell, positions, periodic, gap_text=None):
    """StructureKind of a structure as written in the input (cell Å, Cartesian positions Å)."""
    from snow.build.magnetism import _bonds, atomic_number
    elements = np.asarray(elements).astype(str)
    cell = np.asarray(cell, float)
    pos = np.asarray(positions, float)
    sk = StructureKind(periodic=tuple(bool(p) for p in periodic))
    n = len(elements)
    inv = np.linalg.inv(cell)
    frac = pos @ inv
    heights = 1.0 / np.linalg.norm(inv.T, axis=1)          # distance between lattice planes (Å)
    for a in range(3):
        width, center = _largest_gap(frac[:, a], 1.0)
        sk.gaps.append(width * heights[a])
        sk.gap_centers.append(center)
        sk.gap_fractions.append(width)
        if not sk.periodic[a] or width * heights[a] > VACUUM_GAP:
            sk.vacuum_axes.append(a)
    sk.kind = {0: "bulk", 1: "slab", 2: "wire", 3: "molecule"}[len(sk.vacuum_axes)]
    sk.extent = float(np.max(np.ptp(pos, axis=0))) if n else 0.0
    pbc = tuple(a not in sk.vacuum_axes for a in range(3))
    try:
        bi, bj, _d, bv = _bonds(elements, pos, cell, pbc)
    except Exception:
        bi = bj = np.zeros(0, int)
        bv = np.zeros((0, 3))
    comp = _components(n, bi, bj)
    labels = np.unique(comp)
    sk.n_fragments = len(labels)
    # van der Waals gaps: empty slabs of space between atomic planes crossed by no bond (periodic directions)
    for a in range(3):
        if a in sk.vacuum_axes or not sk.periodic[a]:
            continue
        normal = inv[:, a] / np.linalg.norm(inv[:, a])
        h = pos @ normal
        hs = np.sort(np.mod(h, heights[a]))
        if len(hs) < 2:
            continue
        gaps = np.diff(np.concatenate([hs, [hs[0] + heights[a]]]))
        for k in np.flatnonzero(gaps > LAYER_GAP):
            mid = (hs[k] + gaps[k] / 2) % heights[a]
            crossing = False
            for i, v in zip(bi, bv):
                lo = h[i] % heights[a]
                hi = lo + v @ normal
                a0, a1 = min(lo, hi), max(lo, hi)
                if any(a0 < mid + s * heights[a] < a1 for s in (-1, 0, 1)):
                    crossing = True
                    break
            if not crossing:
                sk.layered_axes.append(a)
                break
    light = np.isin(elements, list(ORGANIC))
    if sk.molecular_crystal is False and sk.kind == "bulk" and sk.n_fragments > 1 \
            and not np.isin(elements, list(METALS)).any():
        sk.molecular_crystal = True
    if sk.kind == "slab":
        axis = sk.vacuum_axes[0]
        z = np.mod(frac[:, axis] - sk.gap_centers[axis], 1.0) * heights[axis]     # across the slab, vacuum outside
        heavy = ~light
        if light.any() and heavy.any():
            lo, hi = z[heavy].min(), z[heavy].max()
            sk.adsorbate = bool(np.any((z[light] > hi + 0.5) | (z[light] < lo - 0.5)))
        sk.symmetric_slab = _mirror_symmetric(elements, z)
    # metal or insulator
    present = set(elements.tolist())
    metals = present & METALS
    anions = present & ANIONS
    heavy_metals = not np.isin(elements[~light], list(set(elements[~light].tolist()) - METALS)).any()
    if metals and not anions:
        sk.metal, sk.metal_reason = True, "only metallic elements"
    elif sk.adsorbate and heavy_metals:
        sk.metal, sk.metal_reason = True, "metal surface with adsorbates"
    elif metals and anions:
        if metals & (TRANSITION_3D | MAGNETIC | {"Mo", "W", "Ru", "Rh", "Pd", "Ir", "Pt", "Nb", "Ta"}) \
                and len(anions & {"O", "N", "S", "Se", "Te"}) and np.sum(np.isin(elements, list(anions))) \
                < np.sum(np.isin(elements, list(metals))):
            sk.metal, sk.metal_reason = None, "metal-rich compound: may be metallic"
        elif metals & (TRANSITION_3D | MAGNETIC):
            sk.metal, sk.metal_reason = None, "transition-metal compound: insulating or metallic"
        else:
            sk.metal, sk.metal_reason = False, "ionic compound of metals and anions: probably insulating"
    elif present <= {"C"} and sk.kind in ("bulk", "slab"):
        coordination = np.bincount(np.concatenate([bi, bj]).astype(int), minlength=n) if len(bi) else np.zeros(n)
        if np.mean(coordination) < 3.5:
            sk.metal, sk.metal_reason = True, "sp2 carbon (graphene/graphite): semimetal"
        else:
            sk.metal, sk.metal_reason = False, "sp3 carbon: insulator"
    else:
        sk.metal, sk.metal_reason = False, "covalent / molecular: insulating"
    if gap_text:
        gap = gap_from_output(gap_text)
        if gap is not None:
            sk.metal = gap < 0.1
            sk.metal_reason = (f"previous run: gap {gap:.2f} eV" if gap >= 0.1 else
                               "previous run: no gap at the Fermi level (metallic)")
    sk.magnetic_elements = sorted(present & MAGNETIC)
    electrons = sum(atomic_number(e) for e in elements)
    sk.nelec_parity_odd = int(electrons) % 2 == 1
    if present == {"O"} and n == 2 and np.linalg.norm(pos[0] - pos[1]) < 1.35:
        sk.o2_like = True
    return sk


def _mirror_symmetric(elements, z, tol=0.15):
    """Whether a slab has the same layers on its two sides: heights z (Å) across the slab mirrored through its
    middle plane match atoms of the same element within tol (in-plane positions are not compared)."""
    mirrored = z.min() + z.max() - z
    for el in np.unique(elements):
        a, b = np.sort(z[elements == el]), np.sort(mirrored[elements == el])
        if np.max(np.abs(a - b)) > tol:
            return False
    return True


def dipole_region(center, width):
    """(eopreg, emaxpos) of the sawtooth of the dipole correction: the region where the potential drops lies in
    the middle of the vacuum gap (fractional center and width), inside [0, 1)."""
    g0, g1 = center - width / 2, center + width / 2
    pieces = [(max(g0, 0.0), min(g1, 1.0))]
    if g0 < 0:
        pieces.append((g0 + 1.0, 1.0))
    if g1 > 1:
        pieces.append((0.0, g1 - 1.0))
    a, b = max(pieces, key=lambda p: p[1] - p[0])
    eopreg = round(min(0.1, 0.5 * (b - a)), 3)
    emaxpos = round((a + b) / 2 - eopreg / 2, 4)
    return eopreg, emaxpos


def gap_from_output(text):
    """Band gap (eV) of a previous pw.x output: HOMO-LUMO line, or from the eigenvalues around the Fermi energy.
    None if it cannot be told."""
    m = re.findall(r"highest occupied, lowest unoccupied level \(ev\):\s+([-\d.]+)\s+([-\d.]+)", text)
    if m:
        homo, lumo = map(float, m[-1])
        return max(lumo - homo, 0.0)
    fermi = re.findall(r"the Fermi energy is\s+([-\d.]+)", text) or \
        re.findall(r"the spin up/dw Fermi energies are\s+([-\d.]+)", text)
    if not fermi:
        return None
    ef = float(fermi[-1])
    last = text.rsplit("End of self-consistent calculation", 1)[-1] if "End of self-consistent calculation" in text \
        else text.rsplit("End of band structure calculation", 1)[-1]
    values = []
    for block in re.findall(r"bands \(ev\):\s*\n(.*?)(?:\n\s*\n\s*(?:occupation|k =|the Fermi|------|highest))",
                            last, re.S):
        values += [float(x) for x in re.findall(r"-?\d+\.\d+", block)]
    if not values:
        return None
    values = np.array(values)
    below, above = values[values <= ef], values[values > ef]
    if not len(below) or not len(above):
        return None
    return float(max(above.min() - below.max(), 0.0))


# --------------------------------------------------------------------------------------------
# Suggestions
# --------------------------------------------------------------------------------------------

@dataclass
class Suggestion:
    key: str
    title: str
    explanation: str
    changes: dict = field(default_factory=dict)      # {(namelist, key): value}; None removes a free line
    kpoints: Optional[dict] = None                   # fields of qe.KPoints to set
    cards: Optional[str] = None                      # replaces the card with the same name in the extra cards
    structure: Optional[dict] = None                 # fields of qe.StructureOptions to set
    magnetism: Optional[dict] = None                 # e.g. {'mode': 'estimate'}
    checked: bool = True

    def summary(self):
        parts = [f"{k} = {_show(v)}" for (_nl, k), v in self.changes.items() if v is not None]
        parts += [f"remove {k}" for (_nl, k), v in self.changes.items() if v is None]
        if self.kpoints:
            mode = self.kpoints.get("mode")
            parts.append("K_POINTS gamma" if mode == "gamma" else
                         f"K_POINTS {' '.join(map(str, self.kpoints['grid']))}" if "grid" in self.kpoints else
                         f"k-points: {', '.join(f'{k} = {v}' for k, v in self.kpoints.items())}")
        if self.cards:
            parts.append(self.cards.splitlines()[0] + (" …" if len(self.cards.splitlines()) > 1 else ""))
        if self.structure:
            parts.append(", ".join(f"{k} = {v}" for k, v in self.structure.items()))
        if self.magnetism:
            parts.append("initial moments: estimated per atom")
        return "; ".join(parts)


def _show(v):
    if isinstance(v, bool):
        return ".true." if v else ".false."
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def hubbard_card(labels_by_element, projector="ortho-atomic"):
    """HUBBARD card (QE ≥ 7.1) with the Materials Project U of the elements present, or ''."""
    lines = []
    for el, labels in labels_by_element.items():
        if el in HUBBARD_U:
            manifold, u = HUBBARD_U[el]
            for label in labels:
                lines.append(f"U {label}-{manifold} {u:g}")
    return f"HUBBARD {{{projector}}}\n" + "\n".join(lines) if lines else ""


def suggest(elements, cell, positions, periodic, values, kpoints=None, structure=None, infos=None,
            labels_by_element=None, gap_text=None, nelec=None, cell_mode="frame"):
    """Suggestions for a structure and the current dialog values ({namelist: {key: value}}).

    kpoints/structure: the current qe.KPoints / qe.StructureOptions; infos: {element: UPFInfo or None};
    labels_by_element: species labels written in the input ({'Fe': ['Fe1', 'Fe2']}); gap_text: a previous
    pw.x output to check metal/insulator; nelec: valence electrons (from the pseudopotentials)."""
    from snow.gui.core import qe
    elements = np.asarray(elements).astype(str)
    n = len(elements)
    sk = analyze_structure(elements, cell, positions, periodic, gap_text)
    system, control, electrons = values["SYSTEM"], values["CONTROL"], values["ELECTRONS"]
    calc = control.get("calculation", "scf")
    labels_by_element = labels_by_element or {el: [el] for el in dict.fromkeys(elements.tolist())}
    out = []
    magnetic = bool(sk.magnetic_elements) or sk.o2_like or (sk.kind == "molecule" and sk.nelec_parity_odd)
    present = set(elements.tolist())

    # --- occupations --------------------------------------------------------------------------
    if sk.metal is True:
        out.append(Suggestion("occupations", "Metal: smearing (Marzari-Vanderbilt)",
                              f"Classified as a metal ({sk.metal_reason}): fractional occupations with cold smearing "
                              "converge the k-point sums and the SCF; degauss = 0.01-0.02 Ry is a good compromise "
                              "(check the smearing contribution to the energy, '-TS').",
                              {("SYSTEM", "occupations"): "smearing", ("SYSTEM", "smearing"): "mv",
                               ("SYSTEM", "degauss"): 0.015 if sk.kind != "molecule" else 0.005}))
    elif sk.metal is False:
        if magnetic or sk.kind == "molecule" and sk.nelec_parity_odd:
            out.append(Suggestion("occupations", "Insulator, spin polarized: small Gaussian smearing",
                                  f"Probably insulating ({sk.metal_reason}), but spin polarized: fixed occupations "
                                  "would need tot_magnetization; a small Gaussian smearing lets the moment relax.",
                                  {("SYSTEM", "occupations"): "smearing", ("SYSTEM", "smearing"): "gaussian",
                                   ("SYSTEM", "degauss"): 0.005}))
        else:
            out.append(Suggestion("occupations", "Insulator: fixed occupations",
                                  f"Probably insulating ({sk.metal_reason}): integer occupations are exact for a "
                                  "gapped system and avoid the smearing error. If the SCF oscillates or pw.x finds "
                                  "no gap, go back to smearing.",
                                  {("SYSTEM", "occupations"): "fixed"}))
    else:
        out.append(Suggestion("occupations", "Uncertain metal/insulator: small smearing",
                              f"{sk.metal_reason[:1].upper() + sk.metal_reason[1:]}. A small Marzari-Vanderbilt "
                              "smearing (0.005 Ry) is safe in both cases; rerun the check with a previous output "
                              "(gap) to decide.",
                              {("SYSTEM", "occupations"): "smearing", ("SYSTEM", "smearing"): "mv",
                               ("SYSTEM", "degauss"): 0.005}))

    # --- k-points and geometry of the system ------------------------------------------------
    if sk.kind == "molecule":
        out.append(Suggestion("kpoints", "Molecule/cluster: Γ point only",
                              "No dispersion in an isolated system: K_POINTS gamma uses real wavefunctions (half "
                              "the memory and about half the time of a 1×1×1 grid).", kpoints={"mode": "gamma"}))
        mt = "martyna-tuckerman"
        lengths = np.linalg.norm(np.asarray(cell, float), axis=1)
        needed = 2 * (sk.extent + 2.0)
        expl = ("Martyna-Tuckerman correction (assume_isolated = 'mt'): removes the interaction with the periodic "
                "images (multipoles, charged systems). It needs a cell at least twice the size of the charge density "
                f"(≥ {needed:.0f} Å here: extent {sk.extent:.1f} Å + 2 Å of density on each side).")
        struct = None
        if cell_mode == "vacuum" and structure is not None:
            vacuum = max(structure.vacuum, round((needed - sk.extent) / 2 + 0.49))
            if vacuum > structure.vacuum + 1e-6:
                struct = {"vacuum": float(vacuum)}
                expl += f" The vacuum on each side becomes {vacuum:.0f} Å."
        elif lengths.min() < needed:
            expl += f" ⚠ The cell ({lengths.min():.1f} Å) is too small for it: enlarge the box."
        out.append(Suggestion("isolated", "Isolated system: Martyna-Tuckerman", expl,
                              {("SYSTEM", "assume_isolated"): mt}, structure=struct))
    elif sk.kind in ("slab", "wire"):
        current = kpoints.resolve(cell, n, periodic)[1] if kpoints is not None else None
        spacing = 0.2 if sk.metal else 0.3
        grid = qe.grid_from_spacing(cell, spacing, tuple(a not in sk.vacuum_axes for a in range(3)))
        if current is None or any(current[a] != 1 for a in sk.vacuum_axes) or kpoints.mode == "gamma":
            out.append(Suggestion("kpoints", f"{'Slab' if sk.kind == 'slab' else 'Wire'}: one k-point along the "
                                  "vacuum",
                                  "The bands do not disperse across the vacuum: one k-point along "
                                  + ", ".join("abc"[a] for a in sk.vacuum_axes)
                                  + f", spacing {spacing} Å⁻¹ in the periodic directions "
                                  f"({'metal' if sk.metal else 'semiconductor/insulator'}).",
                                  kpoints={"mode": "automatic", "grid": tuple(grid), "shift": (0, 0, 0)}))
    elif kpoints is not None and kpoints.mode == "gamma" and n < 50:
        spacing = 0.2 if sk.metal else 0.3
        out.append(Suggestion("kpoints", "Bulk: Monkhorst-Pack grid",
                              f"A small periodic cell needs a k-point grid: spacing {spacing} Å⁻¹ "
                              f"({'metals need denser grids' if sk.metal else 'insulators converge faster'}).",
                              kpoints={"mode": "spacing", "spacing": spacing, "two_pi": True}))

    if sk.kind == "slab":
        axis = sk.vacuum_axes[0]
        eopreg, emaxpos = dipole_region(sk.gap_centers[axis], sk.gap_fractions[axis])
        expl = (f"Dipole correction (Bengtsson) along {'abc'[axis]} (edir = {axis + 1}): cancels the artificial field "
                "between the periodic images of a slab with different sides (adsorbates, polar surfaces, one-sided "
                f"relaxation). The sawtooth drops inside the vacuum: emaxpos = {emaxpos}, eopreg = {eopreg} (fractions "
                f"of the cell, the vacuum gap is {sk.gaps[axis]:.1f} Å wide).")
        changes = {("CONTROL", "tefield"): True, ("CONTROL", "dipfield"): True, ("SYSTEM", "edir"): axis + 1,
                   ("SYSTEM", "emaxpos"): emaxpos, ("SYSTEM", "eopreg"): eopreg, ("SYSTEM", "eamp"): 0.0}
        if sk.symmetric_slab and not sk.adsorbate:
            expl += " This slab looks symmetric: the correction is not needed (it does no harm)."
        if sk.gaps[axis] < 8:
            expl += f" ⚠ Only {sk.gaps[axis]:.1f} Å of vacuum: 10-15 Å are recommended with the dipole correction."
        out.append(Suggestion("dipole", "Slab: dipole correction", expl, changes,
                              checked=not sk.symmetric_slab or sk.adsorbate))
        if calc == "vc-relax":
            out.append(Suggestion("cell_dofree", "Slab: relax the cell in plane only",
                                  "cell_dofree = '2Dxy' keeps the vacuum fixed (the stress across the vacuum is "
                                  "meaningless).", {("CELL", "cell_dofree"): "2Dxy"}))

    # --- magnetism ---------------------------------------------------------------------------
    nspin = int(system.get("nspin") or 1)
    if magnetic and nspin == 1 and not system.get("noncolin"):
        why = (f"magnetic elements ({', '.join(sk.magnetic_elements)})" if sk.magnetic_elements else
               "O2 has a triplet ground state" if sk.o2_like else "odd number of electrons")
        out.append(Suggestion("magnetism", "Spin polarized (nspin = 2) with estimated moments",
                              f"Spin polarization is needed: {why}. The initial moments are estimated per atom "
                              "(oxidation states and coordination, MAGNETISM page): high-spin start, which "
                              "relaxes to the ground state more reliably than a small moment.",
                              {("SYSTEM", "nspin"): "2"}, magnetism={"mode": "estimate"}))
    elif not magnetic and nspin == 2:
        out.append(Suggestion("magnetism", "Probably non magnetic: nspin = 1",
                              "No magnetic elements and an even number of electrons: a spin-polarized run costs "
                              "twice as much and usually converges to zero moment.", {("SYSTEM", "nspin"): "1"},
                              checked=False))

    # --- van der Waals -----------------------------------------------------------------------
    why = []
    if sk.layered_axes:
        why.append("layered structure (gaps without bonds)")
    if sk.molecular_crystal:
        why.append("molecular crystal")
    if sk.adsorbate:
        why.append("adsorption of a molecule on a surface")
    if sk.kind == "molecule" and sk.n_fragments > 1:
        why.append(f"{sk.n_fragments} non-bonded fragments")
    if why and system.get("vdw_corr", "none") == "none":
        out.append(Suggestion("vdw", "Dispersion: DFT-D3",
                              "Semilocal functionals miss dispersion, which binds " + ", ".join(why)
                              + ". Grimme's DFT-D3 (vdw_corr = 'grimme-d3', zero damping) adds it at no cost; "
                              "D3 parameters exist for the usual GGA functionals (PBE, PBEsol, revPBE…).",
                              {("SYSTEM", "vdw_corr"): "grimme-d3"}))
        out.append(Suggestion("vdw_rvv10", "Dispersion: rVV10 non-local functional (alternative)",
                              "rVV10 (input_dft = 'rvv10') describes dispersion self-consistently, also for metals "
                              "and layered materials; it costs a little more and uses PBE pseudopotentials. Use "
                              "either this or DFT-D3.", {("SYSTEM", "input_dft"): "rvv10",
                                                         ("SYSTEM", "vdw_corr"): "none"}, checked=False))

    # --- Hubbard U -----------------------------------------------------------------------------
    if present & set(HUBBARD_U) and present & HUBBARD_ANIONS:
        card = hubbard_card({el: labels_by_element.get(el, [el]) for el in labels_by_element if el in present})
        expl = ("Correlated d states of a " + "/".join(sorted(present & HUBBARD_ANIONS)) + " compound: DFT+U "
                "corrects the self-interaction of the localized d electrons (gaps, moments, oxidation energies). U "
                "values of the Materials Project (Wang et al. 2006: " + ", ".join(
                    f"{el} {HUBBARD_U[el][1]:g} eV" for el in sorted(present & set(HUBBARD_U)))
                + "), with ortho-atomic projectors (QE ≥ 7.1 HUBBARD card). They were fitted with VASP projectors: "
                "compute U for your pseudopotentials with hp.x (QE tasks) for quantitative work.")
        if infos:
            bad = [el for el in present & set(HUBBARD_U) if infos.get(el) is not None and infos[el].n_wfc == 0]
            if bad:
                expl += (f" ⚠ {', '.join(bad)}: the pseudopotential has no atomic wavefunctions (PP_PSWFC), "
                         "needed by the Hubbard projectors.")
        out.append(Suggestion("hubbard", "DFT+U (Hubbard U)", expl, cards=card, checked=False))

    # --- convergence and mixing ----------------------------------------------------------------
    thr = float(np.clip(1e-10 * n, 1e-11, 1e-6))
    thr = float(f"{thr:.0e}")
    cur = float(electrons.get("conv_thr") or 1e-6)
    if abs(np.log10(cur) - np.log10(thr)) > 0.6:
        out.append(Suggestion("conv_thr", f"conv_thr = {thr:g} Ry ({n} atoms)",
                              "conv_thr is a total-energy error: it should scale with the system size. ~1e-10 Ry "
                              "per atom gives forces accurate enough for relaxations and phonons without wasting "
                              "iterations on large systems.", {("ELECTRONS", "conv_thr"): thr}))
    if calc in qe.RELAX_CALCS and calc not in ("md", "vc-md"):
        etot = float(f"{1e-5 * n:.0e}")
        if abs(float(control.get("etot_conv_thr") or 1e-4) - etot) / etot > 0.5:
            out.append(Suggestion("etot_conv_thr", f"etot_conv_thr = {etot:g} Ry",
                                  "The energy criterion of relaxations is a total energy: 1e-5 Ry per atom.",
                                  {("CONTROL", "etot_conv_thr"): etot}, checked=False))
    hard = sk.kind in ("slab", "molecule") or (sk.metal and magnetic)
    beta = float(electrons.get("mixing_beta") or 0.7)
    inhomogeneous = sk.kind in ("slab", "molecule")
    if hard and (beta > 0.25 or (inhomogeneous and electrons.get("mixing_mode", "plain") != "local-TF")):
        mode = "local-TF" if inhomogeneous else electrons.get("mixing_mode", "plain")
        out.append(Suggestion("mixing", "Gentler density mixing",
                              ("Slabs and clusters (charge sloshing across the vacuum)" if sk.kind != "bulk" else
                               "Magnetic metals") + " converge more reliably with mixing_beta = 0.2"
                              + ("; local-TF screening adapts the mixing to inhomogeneous densities."
                                 if mode == "local-TF" else "."),
                              {("ELECTRONS", "mixing_beta"): 0.2, ("ELECTRONS", "mixing_mode"): mode}))
    if (sk.metal or magnetic) and nelec and not int(system.get("nbnd") or 0) and (sk.kind == "slab" or magnetic):
        nbnd = int(np.ceil(0.65 * nelec)) + 4
        out.append(Suggestion("nbnd", f"nbnd = {nbnd} (more empty bands)",
                              "With smearing in magnetic metals and slabs the default (20 % more than the occupied "
                              "bands) can be too few for the smearing tail of both spins: ~30 % more bands help the "
                              "Davidson convergence.", {("SYSTEM", "nbnd"): nbnd}, checked=False))

    # --- cutoffs ----------------------------------------------------------------------------------
    known = [i for i in (infos or {}).values() if i is not None]
    if known:
        from snow.gui.core.pseudos import suggest_cutoffs
        wfc, rho = suggest_cutoffs(known)
        if float(system.get("ecutwfc") or 0) < wfc - 1e-6 or float(system.get("ecutrho") or 0) < rho - 1e-6:
            out.append(Suggestion("cutoffs", f"Cutoffs {wfc:g} / {rho:g} Ry",
                                  "The cutoffs are below the suggestions of the pseudopotentials (largest of the "
                                  "species; ecutrho 8× for ultrasoft/PAW without a suggestion).",
                                  {("SYSTEM", "ecutwfc"): wfc, ("SYSTEM", "ecutrho"): rho}))
    return sk, out
