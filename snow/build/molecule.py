"""Molecules from SMILES strings (RDKit, if installed) or from PubChem (3D conformers, by CID, name or SMILES)."""

import json
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"


def read_sdf(text: str):
    """Chemical symbols and coordinates of the first molecule of an SDF/MOL text (V2000 or V3000)."""
    lines = text.splitlines()
    if len(lines) < 4:
        raise ValueError("Not an SDF/MOL file")
    counts = lines[3]
    elements, coords = [], []
    if "V3000" in counts:
        inside = False
        for line in lines:
            if line.startswith("M  V30 BEGIN ATOM"):
                inside = True
            elif line.startswith("M  V30 END ATOM"):
                break
            elif inside and line.startswith("M  V30"):
                parts = line.split()
                elements.append(parts[3])
                coords.append([float(x) for x in parts[4:7]])
    else:
        n_atoms = int(counts[0:3])
        for line in lines[4:4 + n_atoms]:
            coords.append([float(line[0:10]), float(line[10:20]), float(line[20:30])])
            elements.append(line[31:34].strip())
    if not elements:
        raise ValueError("No atoms in the SDF/MOL text")
    return elements, np.array(coords)


def _request(url, data=None, timeout=30.0):
    body = urllib.parse.urlencode(data).encode() if data else None
    request = urllib.request.Request(url, data=body, headers={"User-Agent": "pySNOW"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def from_pubchem(identifier: str, namespace: str = "auto", timeout: float = 30.0):
    """
    3D structure of a compound from PubChem.

    Parameters
    ----------
    identifier : str
        a CID (e.g. '2244'), a name (e.g. 'aspirin') or a SMILES string
    namespace : str
        'cid', 'name', 'smiles' or 'auto' (CID if the identifier is a number, otherwise name)

    Returns
    -------
    elements : list[str]
    coords : np.ndarray
        (N, 3) coordinates in Å, centred in the origin
    info : dict
        'cid', 'name' (IUPAC name) and 'formula'
    """
    identifier = identifier.strip()
    if namespace == "auto":
        namespace = "cid" if identifier.isdigit() else "name"
    try:
        if namespace == "smiles":
            sdf = _request(f"{PUBCHEM}/compound/smiles/SDF?record_type=3d", {"smiles": identifier}, timeout)
        else:
            sdf = _request(f"{PUBCHEM}/compound/{namespace}/{urllib.parse.quote(identifier)}/SDF?record_type=3d",
                           timeout=timeout)
    except urllib.error.HTTPError as err:
        if err.code == 404:
            raise ValueError(f"PubChem has no 3D conformer for {namespace} '{identifier}' (or the compound does "
                             "not exist)") from None
        raise ValueError(f"PubChem request failed: HTTP {err.code}") from None
    elements, coords = read_sdf(sdf)
    info = {"cid": sdf.splitlines()[0].strip(), "name": "", "formula": ""}
    try:
        props = json.loads(_request(f"{PUBCHEM}/compound/cid/{info['cid']}/property/IUPACName,MolecularFormula/JSON",
                                    timeout=timeout))["PropertyTable"]["Properties"][0]
        info["name"], info["formula"] = props.get("IUPACName", ""), props.get("MolecularFormula", "")
    except Exception:
        pass
    return elements, coords - coords.mean(axis=0), info


def from_smiles(smiles: str, method: str = "auto", optimize: bool = True, seed: int = 42, timeout: float = 30.0):
    """
    3D structure of a molecule from its SMILES string.

    Parameters
    ----------
    smiles : str
        SMILES string, e.g. 'CC(=O)Oc1ccccc1C(=O)O'
    method : str
        'rdkit' (ETKDG embedding, then MMFF/UFF relaxation if `optimize`), 'pubchem' (3D conformer of the
        compound in PubChem) or 'auto' (RDKit if installed, otherwise PubChem)
    optimize : bool
        force field relaxation of the RDKit geometry
    seed : int
        random seed of the RDKit embedding

    Returns
    -------
    elements, coords (centred in the origin), info dict
    """
    smiles = smiles.strip()
    if method == "auto":
        try:
            import rdkit  # noqa: F401
            method = "rdkit"
        except ImportError:
            method = "pubchem"
    if method == "pubchem":
        return from_pubchem(smiles, "smiles", timeout)
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as err:
        raise ImportError("Building from SMILES without network needs RDKit: pip install rdkit") from err
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")   # errors are reported with the exception below
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES '{smiles}'")
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    if AllChem.EmbedMolecule(mol, params) != 0:
        params.useRandomCoords = True
        if AllChem.EmbedMolecule(mol, params) != 0:
            raise ValueError("RDKit could not generate 3D coordinates for this molecule")
    if optimize:
        if AllChem.MMFFHasAllMoleculeParams(mol):
            AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
        else:
            AllChem.UFFOptimizeMolecule(mol, maxIters=2000)
    elements = [a.GetSymbol() for a in mol.GetAtoms()]
    coords = mol.GetConformer().GetPositions()
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    return elements, coords - coords.mean(axis=0), {"formula": CalcMolFormula(mol), "name": "", "cid": ""}
