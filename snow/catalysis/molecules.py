"""A small library of adsorbates in the reference frame expected by `snow.catalysis.add_molecule`.

Every molecule has its anchor atom (the one binding to the surface) in the origin and points along +z,
which `add_molecule` aligns with the outward surface normal. Geometries and anchor-surface bond lengths
are typical gas-phase / adsorption values meant as starting configurations, to be relaxed with your
favourite energy model.
"""

import numpy as np

_SQ3 = np.sqrt(3.) / 2.


def _pyramid(bond, n=3, axial_angle=np.radians(109.47)):
    """Positions of n atoms at distance `bond` from the origin, tilted by `axial_angle` from -z (sp3 umbrella)."""
    z = -bond * np.cos(axial_angle)
    rho = bond * np.sin(axial_angle)
    return [[rho * np.cos(2 * np.pi * k / n), rho * np.sin(2 * np.pi * k / n), z] for k in range(n)]


MOLECULES = {
    # name: (elements, coordinates, anchor-surface bond length in Å, description)
    "O": (["O"], [[0., 0., 0.]], 2.00, "oxygen adatom"),
    "H": (["H"], [[0., 0., 0.]], 1.75, "hydrogen adatom"),
    "N": (["N"], [[0., 0., 0.]], 1.95, "nitrogen adatom"),
    "C": (["C"], [[0., 0., 0.]], 1.90, "carbon adatom"),
    "OH": (["O", "H"], [[0., 0., 0.], [0., 0., 0.97]], 2.05, "hydroxyl, O-bound"),
    "CO": (["C", "O"], [[0., 0., 0.], [0., 0., 1.13]], 1.90, "carbon monoxide, C-bound"),
    "NO": (["N", "O"], [[0., 0., 0.], [0., 0., 1.15]], 1.90, "nitric oxide, N-bound"),
    "O2 (end-on)": (["O", "O"], [[0., 0., 0.], [0., 0., 1.21]], 2.00, "dioxygen, end-on (O-bound)"),
    "O2 (side-on)": (["O", "O"], [[-0.65, 0., 0.], [0.65, 0., 0.]], 1.95, "dioxygen, parallel to the surface"),
    "N2": (["N", "N"], [[0., 0., 0.], [0., 0., 1.10]], 2.00, "dinitrogen, end-on"),
    "H2O": (["O", "H", "H"], [[0., 0., 0.], [0.757, 0., 0.587], [-0.757, 0., 0.587]], 2.30,
            "water, O-bound with hydrogens pointing away"),
    "OOH": (["O", "O", "H"], [[0., 0., 0.], [1.17, 0., 0.83], [1.17, 0.94, 1.17]], 2.00,
            "hydroperoxyl (ORR intermediate), O-bound"),
    "NH3": (["N"] + ["H"] * 3, [[0., 0., 0.]] + _pyramid(1.01, axial_angle=np.radians(180 - 68)), 2.15,
            "ammonia, N-bound"),
    "CH3": (["C"] + ["H"] * 3, [[0., 0., 0.]] + _pyramid(1.09, axial_angle=np.radians(180 - 70.5)), 2.05,
            "methyl, C-bound"),
    "CO2 (end-on)": (["O", "C", "O"], [[0., 0., 0.], [0., 0., 1.16], [0., 0., 2.32]], 2.60,
                     "carbon dioxide, O-bound"),
    "C6H6 (flat)": (["C"] * 6 + ["H"] * 6,
                    [[1.39 * np.cos(np.pi / 3 * k), 1.39 * np.sin(np.pi / 3 * k), 0.] for k in range(6)]
                    + [[2.48 * np.cos(np.pi / 3 * k), 2.48 * np.sin(np.pi / 3 * k), 0.] for k in range(6)],
                    2.10, "benzene, ring parallel to the surface (centred on the site)"),
    "C6H6 (upright)": (["C"] * 6 + ["H"] * 6,
                       [[0., 0., 3.877608], [-1.20832, 0., 3.179984], [-1.20832, 0., 1.784736],
                        [0., 0., 1.087112], [1.20832, 0., 1.784736], [1.20832, 0., 3.179984],
                        [0., 0., 4.96472], [-2.149787, 0., 3.72354], [-2.149787, 0., 1.24118],
                        [0., 0., 0.], [2.149787, 0., 1.24118], [2.149787, 0., 3.72354]],
                       1.80, "benzene, perpendicular to the surface (H-bound)"),
}


def available_molecules() -> list:
    return list(MOLECULES)


def get_molecule(name: str):
    """
    Elements and coordinates of a molecule of the library (anchor in the origin, pointing along +z).

    Parameters
    ----------
    name : str
        one of `available_molecules()`

    Returns
    -------
    elements : list[str]
        chemical symbols of the atoms of the molecule
    coords : np.ndarray
        (n, 3) coordinates of the atoms of the molecule
    """
    if name not in MOLECULES:
        raise KeyError(f"Unknown molecule '{name}'. Available: {', '.join(MOLECULES)}")
    elements, coords, _, _ = MOLECULES[name]
    return list(elements), np.array(coords, dtype=float)


def bond_length(name: str) -> float:
    """Typical distance (Å) between the anchor atom and the surface atom(s) it binds to."""
    return MOLECULES[name][2]


def site_height(bond: float, sites_type: str, d_nn: float) -> float:
    """
    Height of the anchor above an adsorption site giving the requested bond length to the site atoms.

    For bridge and hollow sites the anchor is above the center of the site, at a lateral distance
    rho = d_nn/2 (bridge), d_nn/sqrt(3) (three-hollow) or d_nn/sqrt(2) (four-hollow) from the site atoms,
    so that height = sqrt(bond^2 - rho^2).

    Parameters
    ----------
    bond : float
        anchor-surface atom distance
    sites_type : str
        'atop', 'bridge', 'three-hollow' or 'four-hollow'
    d_nn : float
        nearest-neighbour distance of the surface atoms

    Returns
    -------
    height : float
        distance of the anchor from the site along the surface normal
    """
    rho = {"atop": 0., "bridge": d_nn / 2., "three-hollow": d_nn / np.sqrt(3.),
           "four-hollow": d_nn / np.sqrt(2.)}[sites_type]
    return float(np.sqrt(max(bond ** 2 - rho ** 2, (0.3 * bond) ** 2)))


def read_molecule(path: str, anchor: int = 0):
    """
    Read a molecule from an xyz file and shift it so that the atom with index `anchor` is in the origin.

    The molecule is used as it is: orient it so that it points along +z.

    Returns
    -------
    elements : list[str]
    coords : np.ndarray
    """
    from snow.io.xyz import read_xyz
    elements, coords = read_xyz(path)
    coords = np.asarray(coords, dtype=float)
    return list(elements), coords - coords[anchor]
