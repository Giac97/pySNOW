"""Structure builders: clusters, surface slabs and bulk crystals from ASE (optional dependency).

The shell-by-shell icosahedra of Canestrari, Nelli and Ferrando are in `snow.build.icosahedra` (no ASE needed).
Every builder is described by a list of `Field`s (used to build its form in the GUI) and returns a `Frame`.
"""

import numpy as np

from snow.gui.core.fields import Field
from snow.gui.core.frame import Frame


def _require_ase(kind=""):
    if kind == "molecule":
        return
    try:
        import ase  # noqa: F401
    except ImportError as err:
        raise ImportError("This builder needs ASE: pip install ase") from err


def _miller_list(text):
    """'100 110 111' or '1,0,0; 1,1,0' -> [(1,0,0), (1,1,0)]."""
    out = []
    for token in text.replace(";", " ").split():
        token = token.replace(",", "").replace("(", "").replace(")", "")
        digits = [int(c) for c in token if c.isdigit()] if "-" not in token else [int(x) for x in token.split("-") if x]
        if len(digits) != 3:
            raise ValueError(f"Cannot read the Miller indices '{token}' (use e.g. 100 110 111)")
        out.append(tuple(digits))
    return out


def _numbers(text, kind=float):
    return [kind(x) for x in text.replace(",", " ").split()]


def _lattice(v):
    return v or None   # 0 = ASE reference value


def _frame(atoms) -> Frame:
    cell = np.asarray(atoms.cell)
    has_cell = atoms.cell.rank == 3
    return Frame(elements=np.array(atoms.get_chemical_symbols()), positions=atoms.positions,
                 box=cell if has_cell else None, pbc=tuple(bool(p) for p in atoms.pbc))


SYMBOL = Field("symbol", "str", "Au", label="Element")
LATTICE = Field("a", "float", 0.0, label="Lattice constant (Å, 0 = ASE reference)")

CLUSTERS = {
    "Icosahedron (Mackay)": [SYMBOL, Field("noshells", "int", 4, label="Shells", minimum=1, maximum=20), LATTICE],
    "Decahedron (Marks)": [SYMBOL, Field("p", "int", 3, label="p (atoms along the 100 edges)", minimum=1, maximum=30),
                           Field("q", "int", 2, label="q (atoms along the twin boundaries)", minimum=1, maximum=30),
                           Field("r", "int", 1, label="r (Marks re-entrance depth)", minimum=0, maximum=10), LATTICE],
    "Octahedron (truncated)": [SYMBOL, Field("length", "int", 7, label="Edge length (atoms)", minimum=2, maximum=50),
                               Field("cutoff", "int", 2, label="Truncation (atoms cut at the vertices)", minimum=0,
                                     maximum=25), LATTICE],
    "FCC cluster (surfaces & layers)": [SYMBOL,
                                        Field("surfaces", "str", "100 110 111", label="Surfaces (Miller indices)"),
                                        Field("layers", "str", "4 3 5", label="Layers from the centre (one per surface)"),
                                        LATTICE],
    "Wulff construction": [SYMBOL, Field("surfaces", "str", "100 110 111", label="Surfaces (Miller indices)"),
                           Field("energies", "str", "1.0 1.1 0.9", label="Surface energies (one per surface)"),
                           Field("size", "int", 300, label="Approximate number of atoms", minimum=13, maximum=10 ** 6),
                           Field("structure", "choice", "fcc", choices=["fcc", "bcc", "sc"], label="Lattice"),
                           Field("rounding", "choice", "closest", choices=["closest", "above", "below"],
                                 label="Rounding of the size"), LATTICE],
}

_VACUUM = Field("vacuum", "float", 10.0, label="Vacuum on each side (Å)", minimum=0.0, maximum=200.0)
_ORTHO = Field("orthogonal", "bool", True, label="Orthogonal cell (needs an even second size number)")
_DEFAULT_SYMBOL = {"fcc": "Au", "bcc": "Fe", "hcp": "Ru", "diamond": "Si"}
SURFACES = {}
for _name in ("fcc100", "fcc110", "fcc111", "fcc211", "bcc100", "bcc110", "bcc111", "hcp0001", "hcp10m10",
              "diamond100", "diamond111"):
    _ortho = _name in ("fcc111", "bcc110", "hcp0001", "fcc211")
    SURFACES[_name] = [Field("symbol", "str", _DEFAULT_SYMBOL[_name.rstrip("0123456789m")], label="Element"),
                       Field("size", "str", "3 4 4" if _ortho or _name == "hcp10m10" else "3 3 4",
                             label="Size (a b layers)"),
                       LATTICE, _VACUUM] + ([_ORTHO] if _ortho else [])
SURFACES["General (hkl) slab"] = [
    SYMBOL, Field("crystalstructure", "choice", "fcc", choices=["fcc", "bcc", "hcp", "sc", "diamond"],
                  label="Bulk structure"), LATTICE,
    Field("miller", "str", "2 1 1", label="Miller indices h k l"),
    Field("layers", "int", 4, label="Layers", minimum=1, maximum=100),
    Field("repeat", "str", "2 2", label="Repetition in plane"), _VACUUM]

BULK = {"Bulk crystal": [
    Field("name", "str", "Au", label="Element or formula (e.g. Au, NaCl, GaAs)"),
    Field("crystalstructure", "choice", "fcc", choices=["fcc", "bcc", "hcp", "sc", "diamond", "zincblende", "rocksalt",
                                                         "cesiumchloride", "fluorite", "wurtzite"], label="Structure"),
    LATTICE, Field("c", "float", 0.0, label="c (Å, hexagonal lattices, 0 = ideal)"),
    Field("cell", "choice", "conventional cubic", choices=["primitive", "conventional cubic", "orthorhombic"],
          label="Cell"),
    Field("repeat", "str", "3 3 3", label="Supercell repetition")]}

_BOX = Field("vacuum", "float", 0.0, label="Vacuum box (Å on each side, 0 = no cell)", minimum=0.0, maximum=100.0)
MOLECULES = {
    "From SMILES": [Field("smiles", "str", "CC(=O)Oc1ccccc1C(=O)O", label="SMILES"),
                    Field("method", "choice", "auto", choices=["auto", "rdkit", "pubchem"], label="Method",
                          tooltip="rdkit: 3D embedding + force field (offline); pubchem: 3D conformer of PubChem; "
                                  "auto: RDKit if installed"),
                    Field("optimize", "bool", True, label="Force field relaxation (RDKit)"),
                    Field("seed", "int", 42, label="Random seed (RDKit)", minimum=0, maximum=10 ** 6), _BOX],
    "From PubChem": [Field("identifier", "str", "aspirin", label="Name or CID"),
                     Field("namespace", "choice", "auto", choices=["auto", "name", "cid", "smiles"],
                           label="Search by", tooltip="auto: CID if it is a number, otherwise name"), _BOX],
}

KINDS = {"cluster": CLUSTERS, "surface": SURFACES, "bulk": BULK, "molecule": MOLECULES}
NETWORK_KINDS = ("molecule",)   # built on request (may need network access), not at every change


def build(kind: str, name: str, values: dict) -> Frame:
    """Build a structure with one of the ASE builders of KINDS[kind][name]."""
    _require_ase(kind)
    v = values
    
    if kind == "cluster":
        from ase import cluster
        a = _lattice(v.get("a", 0.0))
        if name == "Icosahedron (Mackay)":
            atoms = cluster.Icosahedron(v["symbol"], v["noshells"], latticeconstant=a)
        elif name == "Decahedron (Marks)":
            atoms = cluster.Decahedron(v["symbol"], v["p"], v["q"], v["r"], latticeconstant=a)
        elif name == "Octahedron (truncated)":
            atoms = cluster.Octahedron(v["symbol"], v["length"], cutoff=v["cutoff"], latticeconstant=a)
        elif name == "FCC cluster (surfaces & layers)":
            surfaces, layers = _miller_list(v["surfaces"]), _numbers(v["layers"], int)
            if len(surfaces) != len(layers):
                raise ValueError("Give one number of layers per surface")
            atoms = cluster.FaceCenteredCubic(v["symbol"], surfaces, layers, latticeconstant=a)
        elif name == "Wulff construction":
            surfaces, energies = _miller_list(v["surfaces"]), _numbers(v["energies"])
            if len(surfaces) != len(energies):
                raise ValueError("Give one surface energy per surface")
            atoms = cluster.wulff_construction(v["symbol"], surfaces, energies, v["size"], v["structure"],
                                               rounding=v["rounding"], latticeconstant=a)
        else:
            raise KeyError(name)
        atoms.translate(-atoms.positions.mean(axis=0))
        atoms.cell = None
        atoms.pbc = False
        return _frame(atoms)
    if kind == "surface":
        from ase import build as ab
        a = _lattice(v.get("a", 0.0))
        if name == "General (hkl) slab":
            bulk = ab.bulk(v["symbol"], v["crystalstructure"], a=a, cubic=v["crystalstructure"] in ("fcc", "bcc", "sc",
                                                                                                      "diamond"))
            atoms = ab.surface(bulk, tuple(_numbers(v["miller"], int)), v["layers"], vacuum=v["vacuum"])
            reps = _numbers(v["repeat"], int) + [1]
            atoms = atoms.repeat((reps[0], reps[1], 1))
        else:
            size = tuple(_numbers(v["size"], int))
            if len(size) != 3:
                raise ValueError("Size must be three integers: a b layers")
            kwargs = {"a": a, "vacuum": v["vacuum"]}
            if "orthogonal" in v and any(f.name == "orthogonal" for f in SURFACES[name]):
                kwargs["orthogonal"] = v["orthogonal"]
            atoms = getattr(ab, name)(v["symbol"], size, **kwargs)
        atoms.pbc = (True, True, False)
        return _frame(atoms)
    if kind == "bulk":
        from ase import build as ab
        kwargs = {"a": _lattice(v["a"])}
        if v.get("c"):
            kwargs["c"] = v["c"]
        if v["cell"] == "conventional cubic":
            kwargs["cubic"] = True
        elif v["cell"] == "orthorhombic":
            kwargs["orthorhombic"] = True
        atoms = ab.bulk(v["name"], v["crystalstructure"], **kwargs)
        reps = _numbers(v["repeat"], int)
        if len(reps) != 3:
            raise ValueError("Repetition must be three integers")
        atoms = atoms.repeat(tuple(reps))
        return _frame(atoms)
    if kind == "molecule":
        from snow.build import molecule
        if name == "From SMILES":
            elements, coords, info = molecule.from_smiles(v["smiles"], v["method"], v["optimize"], v["seed"])
        else:
            elements, coords, info = molecule.from_pubchem(v["identifier"], v["namespace"])
        frame = Frame(elements=np.array(elements), positions=coords)
        if v.get("vacuum"):
            lengths = np.ptp(coords, axis=0) + 2 * v["vacuum"]
            frame.positions = coords - coords.min(axis=0) + v["vacuum"]
            frame.box = np.diag(lengths)
        frame.attributes.update({k.upper() if k == "cid" else k.title(): val for k, val in info.items() if val})
        return frame
    raise KeyError(kind)


def icosahedron_frame(shells, check=True) -> Frame:
    from snow.build.icosahedra import build_icosahedron
    elements, positions = build_icosahedron(shells, check=check)
    return Frame(elements=np.array(elements), positions=positions)
