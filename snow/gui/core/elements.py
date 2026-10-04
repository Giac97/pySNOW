"""Default display colors (Jmol scheme) and radii (metallic radii for metals, covalent otherwise) in Å."""

import numpy as np

_DATA = {
    # symbol: (hex color, radius)
    "H": ("FFFFFF", 0.46), "He": ("D9FFFF", 0.6), "Li": ("CC80FF", 1.52), "Be": ("C2FF00", 1.12),
    "B": ("FFB5B5", 0.84), "C": ("909090", 0.76), "N": ("3050F8", 0.71), "O": ("FF0D0D", 0.66),
    "F": ("90E050", 0.57), "Ne": ("B3E3F5", 0.7), "Na": ("AB5CF2", 1.86), "Mg": ("8AFF00", 1.60),
    "Al": ("BFA6A6", 1.43), "Si": ("F0C8A0", 1.11), "P": ("FF8000", 1.07), "S": ("FFFF30", 1.05),
    "Cl": ("1FF01F", 1.02), "Ar": ("80D1E3", 1.06), "K": ("8F40D4", 2.27), "Ca": ("3DFF00", 1.97),
    "Sc": ("E6E6E6", 1.62), "Ti": ("BFC2C7", 1.47), "V": ("A6A6AB", 1.34), "Cr": ("8A99C7", 1.28),
    "Mn": ("9C7AC7", 1.27), "Fe": ("E06633", 1.26), "Co": ("F090A0", 1.25), "Ni": ("50D050", 1.24),
    "Cu": ("C88033", 1.28), "Zn": ("7D80B0", 1.34), "Ga": ("C28F8F", 1.35), "Ge": ("668F8F", 1.22),
    "As": ("BD80E3", 1.19), "Se": ("FFA100", 1.20), "Br": ("A62929", 1.20), "Kr": ("5CB8D1", 1.16),
    "Rb": ("702EB0", 2.48), "Sr": ("00FF00", 2.15), "Y": ("94FFFF", 1.80), "Zr": ("94E0E0", 1.60),
    "Nb": ("73C2C9", 1.46), "Mo": ("54B5B5", 1.39), "Tc": ("3B9E9E", 1.36), "Ru": ("248F8F", 1.34),
    "Rh": ("0A7D8C", 1.34), "Pd": ("006985", 1.37), "Ag": ("C0C0C0", 1.44), "Cd": ("FFD98F", 1.51),
    "In": ("A67573", 1.67), "Sn": ("668080", 1.40), "Sb": ("9E63B5", 1.40), "Te": ("D47A00", 1.40),
    "I": ("940094", 1.39), "Xe": ("429EB0", 1.40), "Cs": ("57178F", 2.65), "Ba": ("00C900", 2.22),
    "La": ("70D4FF", 1.87), "Ce": ("FFFFC7", 1.82), "Gd": ("45FFC7", 1.80), "Hf": ("4DC2FF", 1.59),
    "Ta": ("4DA6FF", 1.46), "W": ("2194D6", 1.39), "Re": ("267DAB", 1.37), "Os": ("266696", 1.35),
    "Ir": ("175487", 1.36), "Pt": ("D0D0E0", 1.39), "Au": ("FFD123", 1.44), "Hg": ("B8B8D0", 1.51),
    "Tl": ("A6544D", 1.70), "Pb": ("575961", 1.75), "Bi": ("9E4FB5", 1.70), "X": ("FF69B4", 0.4),
}

# colors for numeric types (e.g. LAMMPS) and unknown symbols
_PALETTE = ["1f77b4", "ff7f0e", "2ca02c", "d62728", "9467bd", "8c564b", "e377c2", "7f7f7f", "bcbd22", "17becf"]


def _rgb(hex_color):
    return np.array([int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])


def element_color(symbol: str, unknown_rank: int = 0) -> np.ndarray:
    if symbol in _DATA:
        return _rgb(_DATA[symbol][0])
    if symbol.isdigit():
        return _rgb(_PALETTE[(int(symbol) - 1) % len(_PALETTE)])
    return _rgb(_PALETTE[unknown_rank % len(_PALETTE)])


def element_radius(symbol: str) -> float:
    return _DATA.get(symbol, (None, 1.0))[1]


def element_colors(elements) -> np.ndarray:
    elements = np.asarray(elements)
    unknown = sorted(e for e in set(elements.tolist()) if e not in _DATA and not e.isdigit())
    table = {e: element_color(e, unknown.index(e) if e in unknown else 0) for e in set(elements.tolist())}
    return np.array([table[e] for e in elements]).reshape(-1, 3)


def element_radii(elements) -> np.ndarray:
    elements = np.asarray(elements)
    table = {e: element_radius(e) for e in set(elements.tolist())}
    return np.array([table[e] for e in elements], dtype=float)
