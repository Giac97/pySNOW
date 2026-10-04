"""Reading and writing CIF files of crystals and frameworks (MOFs, zeolites, COFs).

The reader applies the symmetry operations of the file to the asymmetric unit, merges the atoms that coincide
across periodic boundaries, and handles partial occupancies (disorder): `occupancy='majority'` keeps the atoms with
occupancy >= 0.5 (and, for disorder groups, the most occupied group), `'all'` keeps every site.
"""

import re
from dataclasses import dataclass, field

import numpy as np

_NUMBER = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?")


def _float(text):
    """'26.3034(2)' -> 26.3034; '.' or '?' -> nan."""
    m = _NUMBER.match(str(text).strip())
    return float(m.group(0)) if m else float("nan")


def _tokens(text):
    """CIF tokens (quoted strings and ;-delimited text fields are single tokens)."""
    tokens = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            block = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                block.append(lines[i])
                i += 1
            tokens.append("\n".join(block).strip())
            i += 1
            continue
        for m in re.finditer(r"'(?:[^']|'(?=\S))*'(?=\s|$)|\"[^\"]*\"|#.*$|\S+", line):
            t = m.group(0)
            if t.startswith("#"):
                break
            if (t.startswith("'") and t.endswith("'") and len(t) > 1) or (t.startswith('"') and t.endswith('"')):
                t = t[1:-1]
            tokens.append(t)
        i += 1
    return tokens


def parse_cif(text):
    """Data blocks of a CIF: [(name, {tag: value}, [loops: {tag: [values]}])]."""
    blocks = []
    tokens = _tokens(text)
    i = 0
    current = None
    while i < len(tokens):
        t = tokens[i]
        low = t.lower()
        if low.startswith("data_"):
            current = (t[5:], {}, [])
            blocks.append(current)
            i += 1
        elif low == "loop_":
            i += 1
            tags = []
            while i < len(tokens) and tokens[i].startswith("_"):
                tags.append(tokens[i].lower())
                i += 1
            values = []
            while i < len(tokens) and not tokens[i].startswith("_") and tokens[i].lower() != "loop_" and \
                    not tokens[i].lower().startswith("data_"):
                values.append(tokens[i])
                i += 1
            n = len(tags)
            loop = {tag: values[k::n] for k, tag in enumerate(tags)} if n else {}
            if current is None:
                current = ("", {}, [])
                blocks.append(current)
            current[2].append(loop)
        elif t.startswith("_"):
            if current is None:
                current = ("", {}, [])
                blocks.append(current)
            current[1][low] = tokens[i + 1] if i + 1 < len(tokens) else ""
            i += 2
        else:
            i += 1
    return blocks


def parse_symop(text):
    """'-x+1/2, y, z-1/2' -> (3x3 rotation, translation) acting on fractional coordinates."""
    parts = [p.strip().lower().replace(" ", "") for p in text.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Cannot read the symmetry operation '{text}'")
    rot, tr = np.zeros((3, 3)), np.zeros(3)
    for row, expr in enumerate(parts):
        for sign, term in re.findall(r"([+-]?)([^+-]+)", expr):
            s = -1.0 if sign == "-" else 1.0
            m = re.fullmatch(r"(\d*\.?\d*)\*?([xyz])", term)
            if m:
                coef = float(m.group(1)) if m.group(1) not in ("", ".") else 1.0
                rot[row, "xyz".index(m.group(2))] += s * coef
            elif "/" in term:
                num, den = term.split("/")
                tr[row] += s * float(num) / float(den)
            else:
                tr[row] += s * float(term)
    return rot, tr


def cell_matrix(a, b, c, alpha, beta, gamma):
    """Cell vectors (rows) with a along x and b in the xy plane."""
    al, be, ga = np.radians([alpha, beta, gamma])
    va = [a, 0.0, 0.0]
    vb = [b * np.cos(ga), b * np.sin(ga), 0.0]
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    vc = [cx, cy, np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))]
    return np.array([va, vb, vc])


def element_of(label, type_symbol=None):
    """Element from _atom_site_type_symbol ('Cu2+', 'O1-') or from the label ('Cu1', 'C12A', 'OW')."""
    from snow.misc.constants import mass
    for text in (type_symbol, label):
        if not text or text in ("?", "."):
            continue
        m = re.match(r"([A-Z][a-z]?)", text.strip())
        if m and m.group(1) in mass:
            return m.group(1)
        m = re.match(r"([A-Z])", text.strip())
        if m and m.group(1) in mass:
            return m.group(1)
    raise ValueError(f"Cannot find the element of atom '{label}'")


@dataclass
class Crystal:
    elements: np.ndarray
    positions: np.ndarray            # Cartesian (Å)
    cell: np.ndarray                 # rows: cell vectors
    labels: list = field(default_factory=list)
    charges: np.ndarray = None       # partial charges if the file has them
    occupancies: np.ndarray = None
    name: str = ""
    spacegroup: str = ""
    spacegroup_number: int = 0
    warnings: list = field(default_factory=list)

    @property
    def fractional(self):
        return self.positions @ np.linalg.inv(self.cell)

    @property
    def volume(self):
        return float(abs(np.linalg.det(self.cell)))

    def density(self):
        """g/cm³."""
        from snow.misc.constants import mass
        return sum(mass[e] for e in self.elements) / 0.602214076 / self.volume


def _loop_with(block, tag):
    for loop in block[2]:
        if tag in loop:
            return loop
    return None


def read_cif(path_or_text, occupancy="majority", tolerance=0.05, block=0):
    """Crystal of a CIF file (or CIF text): symmetry expanded, duplicates merged, disorder handled."""
    text = path_or_text
    if "\n" not in str(path_or_text):
        with open(path_or_text, errors="replace") as f:
            text = f.read()
    blocks = [b for b in parse_cif(text) if _loop_with(b, "_atom_site_fract_x") or _loop_with(b, "_atom_site_cartn_x")]
    if not blocks:
        raise ValueError("No atoms in the CIF")
    name, tags, loops = blocks[block]
    warnings = []
    a, b, c = (_float(tags.get(f"_cell_length_{k}", "nan")) for k in "abc")
    angles = [_float(tags.get(f"_cell_angle_{k}", "90")) for k in ("alpha", "beta", "gamma")]
    if not np.all(np.isfinite([a, b, c])):
        raise ValueError("Cell lengths missing")
    cell = cell_matrix(a, b, c, *angles)
    ops = None
    for tag in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"):
        loop = _loop_with((name, tags, loops), tag)
        if loop:
            ops = [parse_symop(op) for op in loop[tag]]
            break
    if ops is None:
        ops = [(np.eye(3), np.zeros(3))]
        sg = tags.get("_symmetry_space_group_name_h-m", tags.get("_space_group_name_h-m_alt", "P1"))
        if sg.replace(" ", "").upper() not in ("P1", "?", ""):
            warnings.append(f"No symmetry operations for {sg}: only the listed atoms are used")
    atoms = _loop_with((name, tags, loops), "_atom_site_fract_x")
    labels = atoms.get("_atom_site_label", [f"X{k}" for k in range(len(atoms["_atom_site_fract_x"]))])
    types = atoms.get("_atom_site_type_symbol", [None] * len(labels))
    frac = np.array([[_float(atoms[f"_atom_site_fract_{k}"][i]) for k in "xyz"] for i in range(len(labels))])
    occ = np.array([_float(x) if x not in ("?", ".") else 1.0 for x in atoms.get("_atom_site_occupancy",
                                                                               ["1"] * len(labels))])
    occ[~np.isfinite(occ)] = 1.0
    groups = atoms.get("_atom_site_disorder_group", ["."] * len(labels))
    charge_loop = atoms.get("_atom_site_charge")
    charges = np.array([_float(x) for x in charge_loop]) if charge_loop else None
    elements = [element_of(lab, typ) for lab, typ in zip(labels, types)]
    keep = np.ones(len(labels), bool)
    if occupancy == "majority":
        partial = occ < 0.999
        if partial.any():
            warnings.append(f"{int(partial.sum())} site(s) with partial occupancy")
            g = np.array(groups)
            # disorder groups: keep the most occupied alternative
            named = [x for x in set(g.tolist()) if x not in (".", "?")]
            if len(named) > 1:
                best = max(named, key=lambda x: occ[g == x].mean())
                keep &= ~np.isin(g, [x for x in named if x != best])
            keep &= occ >= 0.5 - 1e-6
    sel = np.flatnonzero(keep)
    out_frac, out_el, out_lab, out_q, out_occ = [], [], [], [], []
    metric = cell @ cell.T
    for i in sel:
        images = np.array([rot @ frac[i] + tr for rot, tr in ops]) % 1.0
        for p in images:
            if out_frac:
                d = np.array(out_frac) - p
                d -= np.round(d)
                dist = np.sqrt(np.einsum("ij,jk,ik->i", d, metric, d))
                if dist.min() < tolerance:
                    continue
            out_frac.append(p)
            out_el.append(elements[i])
            out_lab.append(labels[i])
            out_q.append(charges[i] if charges is not None else 0.0)
            out_occ.append(occ[i])
    frac_all = np.array(out_frac) % 1.0
    crystal = Crystal(np.array(out_el), frac_all @ cell, cell, out_lab,
                      np.array(out_q) if charges is not None else None, np.array(out_occ), name=name,
                      spacegroup=tags.get("_symmetry_space_group_name_h-m",
                                          tags.get("_space_group_name_h-m_alt", "")).strip(),
                      spacegroup_number=int(_float(tags.get("_symmetry_int_tables_number",
                                                            tags.get("_space_group_it_number", "0"))) or 0),
                      warnings=warnings)
    return crystal


def write_cif(path, elements, positions, cell, charges=None, name="pysnow", labels=None):
    """P1 CIF with fractional coordinates (and partial charges if given)."""
    cell = np.asarray(cell, float)
    lengths = np.linalg.norm(cell, axis=1)
    a, b, c = cell
    alpha = np.degrees(np.arccos(np.dot(b, c) / (lengths[1] * lengths[2])))
    beta = np.degrees(np.arccos(np.dot(a, c) / (lengths[0] * lengths[2])))
    gamma = np.degrees(np.arccos(np.dot(a, b) / (lengths[0] * lengths[1])))
    frac = (np.asarray(positions, float) @ np.linalg.inv(cell)) % 1.0
    lines = [f"data_{name}", "_audit_creation_method 'pySNOW'", "_symmetry_space_group_name_H-M 'P 1'",
             "_symmetry_Int_Tables_number 1", ""]
    for k, v in zip(("a", "b", "c"), lengths):
        lines.append(f"_cell_length_{k} {v:.6f}")
    for k, v in zip(("alpha", "beta", "gamma"), (alpha, beta, gamma)):
        lines.append(f"_cell_angle_{k} {v:.6f}")
    lines += ["", "loop_", "_symmetry_equiv_pos_as_xyz", "x,y,z", "", "loop_", "_atom_site_label",
              "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
    if charges is not None:
        lines.append("_atom_site_charge")
    counts = {}
    for k, (el, f) in enumerate(zip(elements, frac)):
        counts[el] = counts.get(el, 0) + 1
        label = labels[k] if labels is not None else f"{el}{counts[el]}"
        row = f"{label} {el} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}"
        if charges is not None:
            row += f" {float(charges[k]):.5f}"
        lines.append(row)
    with open(path, "w") as out:
        out.write("\n".join(lines) + "\n")
