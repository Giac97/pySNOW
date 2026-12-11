"""Interatomic potentials for LAMMPS: pair styles, local and online potential files, RGL (SMATB) parameters.

Potential files are searched in local LAMMPS installations ($LAMMPS_POTENTIALS, share/lammps/potentials next
to the lmp executables, conda environments) and in the potentials folder of the LAMMPS repository on GitHub.
"""

import glob
import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from typing import Optional

from snow.gui.core.pseudos import _cached, _get

GITHUB_LISTING = "https://api.github.com/repos/lammps/lammps/contents/potentials"
GITHUB_RAW = "https://raw.githubusercontent.com/lammps/lammps/develop/potentials/{name}"


@dataclass(frozen=True)
class PairStyle:
    name: str
    description: str
    extensions: tuple = ()     # potential files
    single_element: bool = False
    parameters: bool = False   # parameters typed in the GUI instead of a file
    second_file: str = ""      # e.g. the parameter file of MEAM


PAIR_STYLES = {
    "eam/alloy": PairStyle("eam/alloy", "Embedded atom method, setfl format (alloys)", (".eam.alloy", ".setfl")),
    "eam/fs": PairStyle("eam/fs", "Finnis-Sinclair EAM", (".eam.fs",)),
    "eam": PairStyle("eam", "Embedded atom method, funcfl format (one element)", (".eam",), single_element=True),
    "adp": PairStyle("adp", "Angular-dependent potential (EAM + angular terms, setfl-like)", (".adp", ".adp.txt")),
    "eam/cd": PairStyle("eam/cd", "Concentration-dependent EAM (alloys)", (".cdeam",)),
    "eam/he": PairStyle("eam/he", "EAM for metals with helium", (".eam.he",)),
    "meam/spline": PairStyle("meam/spline", "Spline-based modified EAM", (".meam.spline",)),
    "pace": PairStyle("pace", "Atomic cluster expansion (LAMMPS built with ML-PACE)", (".yace", ".ace")),
    "rgl": PairStyle("rgl", "RGL / Gupta from an RGL file, tabulated as eam/fs (any LAMMPS build)", parameters=True),
    "smatb": PairStyle("smatb", "RGL / Gupta with the native smatb style (LAMMPS built with SMTBQ/EXTRA-PAIR)",
                       parameters=True),
    "meam": PairStyle("meam", "Modified EAM (library + parameter file)", (".library.meam", "library.meam"),
                      second_file=".meam"),
    "tersoff": PairStyle("tersoff", "Tersoff (covalent)", (".tersoff",)),
    "sw": PairStyle("sw", "Stillinger-Weber (covalent)", (".sw",)),
    "lj/cut": PairStyle("lj/cut", "Lennard-Jones 12-6", parameters=True),
    "kim": PairStyle("kim", "OpenKIM model (LAMMPS built with the KIM package)", parameters=True),
}

_ELEMENTS = set("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br "
                "Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Sm Eu Gd Tb Dy Ho Er Tm "
                "Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi U".split())


@dataclass
class PotentialFile:
    name: str
    path: Optional[str] = None       # local file
    url: Optional[str] = None        # online file
    elements: list = field(default_factory=list)
    source: str = ""                 # 'local' or 'LAMMPS GitHub'

    @property
    def local(self):
        return self.path is not None and os.path.isfile(self.path)


def matches_style(name: str, style: str) -> bool:
    exts = PAIR_STYLES[style].extensions
    low = name.lower()
    if style == "eam":
        return low.endswith(".eam")  # not .eam.alloy / .eam.fs
    if style == "meam":
        return "library" in low and low.endswith(".meam") or low.startswith("library.")
    return any(low.endswith(e) for e in exts)


def elements_from_name(name: str) -> list:
    """Element symbols written in a potential file name, e.g. 'CuZr_mm.eam.fs' -> ['Cu', 'Zr'].

    The name is split at non-letters; a token counts only if it is made entirely of element symbols, so that
    author names ('Mishin', 'Ackland') are not mistaken for elements.
    """
    found = []
    for token in re.split(r"[^A-Za-z]+", name.split(".")[0]):
        parts = re.findall(r"[A-Z][a-z]?", token)
        if parts and "".join(parts) == token and all(p in _ELEMENTS for p in parts):
            found += parts
    return list(dict.fromkeys(found))


def file_elements(path: str, style: str) -> list:
    """Elements described by a potential file, read from its header."""
    with open(path, "r", errors="replace") as f:
        lines = [f.readline() for _ in range(400)]
    try:
        if style in ("eam/alloy", "eam/fs", "adp", "eam/cd", "eam/he"):
            return lines[3].split()[1:1 + int(lines[3].split()[0])]
        if style == "eam":
            from snow.gui.core.siesta import _Z
            return [_Z[int(float(lines[1].split()[0]))]]
        if style in ("tersoff", "sw"):
            found = []
            for line in lines:
                parts = line.split("#")[0].split()
                if len(parts) >= 3 and all(p in _ELEMENTS for p in parts[:3]):
                    found += parts[:3]
            return list(dict.fromkeys(found))
        if style == "meam":
            found = re.findall(r"^\s*'([A-Z][a-z]?)'", "".join(lines), re.M)
            return list(dict.fromkeys(found))
    except (IndexError, ValueError):
        pass
    return elements_from_name(os.path.basename(path))


def potential_dirs(extra=()) -> list:
    """Local directories that may contain LAMMPS potential files."""
    dirs = [d for d in extra if d]
    dirs += [d for d in os.environ.get("LAMMPS_POTENTIALS", "").split(os.pathsep) if d]
    executables = [shutil.which(n) for n in ("lmp", "lmp_serial", "lmp_mpi")]
    prefixes = [os.path.dirname(os.path.dirname(os.path.realpath(e))) for e in executables if e]
    prefixes.append(sys.prefix)
    for base in (os.path.expanduser("~/.local/share/mamba/envs"), os.path.expanduser("~/miniconda3/envs"),
                 os.path.expanduser("~/anaconda3/envs"), os.path.expanduser("~/miniforge3/envs")):
        prefixes += glob.glob(os.path.join(base, "*"))
    for prefix in prefixes:
        dirs += [os.path.join(prefix, "share", "lammps", "potentials"), os.path.join(prefix, "potentials")]
    return [d for d in dict.fromkeys(os.path.abspath(os.path.expanduser(d)) for d in dirs) if os.path.isdir(d)]


def local_potentials(style: str, elements, dirs) -> list:
    """Local potential files of a pair style that contain all `elements`."""
    out, seen = [], set()
    for d in dirs:
        for name in sorted(os.listdir(d)):
            if name in seen or not matches_style(name, style):
                continue
            path = os.path.join(d, name)
            els = file_elements(path, style)
            if set(elements) <= set(els) and (not PAIR_STYLES[style].single_element or len(set(elements)) == 1):
                out.append(PotentialFile(name, path=path, elements=els, source=f"local ({d})"))
                seen.add(name)
    return out


def online_potentials(style: str, elements, timeout: float = 30.0) -> list:
    """Potential files of a pair style in the LAMMPS GitHub repository whose name mentions all `elements`."""
    if PAIR_STYLES[style].parameters:
        return []
    listing = json.loads(_cached(GITHUB_LISTING, "lammps_potentials.json", timeout))
    out = []
    for item in listing:
        name = item["name"]
        if not matches_style(name, style):
            continue
        els = elements_from_name(name)
        if set(elements) <= set(els) and (not PAIR_STYLES[style].single_element or len(set(elements)) == 1):
            out.append(PotentialFile(name, url=item.get("download_url") or GITHUB_RAW.format(name=name),
                                     elements=els, source="LAMMPS GitHub"))
    return out


def download_potential(pot: PotentialFile, destination: str, timeout: float = 120.0) -> PotentialFile:
    os.makedirs(destination, exist_ok=True)
    path = os.path.join(destination, pot.name)
    data = _get(pot.url, timeout)
    with open(path, "wb") as f:
        f.write(data)
    return PotentialFile(pot.name, path=path, elements=pot.elements, source=f"downloaded ({destination})")


def meam_parameter_file(library_path: str) -> Optional[str]:
    """The MEAM parameter file accompanying a library file (e.g. 'library.meam' -> 'AlSi.meam'), if any."""
    d = os.path.dirname(library_path)
    candidates = [f for f in os.listdir(d) if f.lower().endswith(".meam") and "library" not in f.lower()]
    return os.path.join(d, candidates[0]) if len(candidates) == 1 else None


# --------------------------------------------------------------------------------------------
# RGL / SMATB parameters
# --------------------------------------------------------------------------------------------

@dataclass
class SMATBPair:
    """Parameters of `pair_coeff i j r0 p q A xi rc1 rc2` of LAMMPS pair_style smatb."""

    r0: float
    p: float
    q: float
    A: float
    xi: float
    rc1: float
    rc2: float


def smatb_from_rgl(path: str) -> dict:
    """{(el_a, el_b): SMATBPair} from an RGL potential file read with snow.io.potential.read_rgl."""
    from snow.io.potential import read_rgl
    rgl = read_rgl(path)
    a, b = rgl["el_a"], rgl["el_b"]
    pairs = {}
    for k, key in enumerate(((a, a), (b, b), (a, b))):
        pairs[key] = SMATBPair(float(rgl["dist"][k]), float(rgl["p"][k]), float(rgl["q"][k]), float(rgl["a"][k]),
                               float(rgl["qsi"][k]), float(rgl["cut_start"]), float(rgl["cut_end"]))
    return pairs


def rgl_eam_fs(path: str, elements, nr: int = 5000, nrho: int = 5000) -> str:
    """Tabulate an RGL (Gupta / SMATB) potential file as a LAMMPS eam/fs (Finnis-Sinclair) potential.

    The mapping is exact: F(rho) = -sqrt(rho), rho_ij(r) = [xi_ij exp(-q_ij (r/r0_ij - 1))]^2 and
    phi_ij(r) = 2 A_ij exp(-p_ij (r/r0_ij - 1)), with the 5th order polynomial tails of the RGL file between
    the two cutoffs (as computed by snow.io.potential.read_rgl).
    """
    import numpy as np
    from snow.io.potential import read_rgl
    from snow.gui.core.siesta import _Z
    from snow.misc.constants import mass

    rgl = read_rgl(path)
    a, b = rgl["el_a"], rgl["el_b"]
    index = {(a, a): 0, (b, b): 1, (a, b): 2, (b, a): 2}
    missing = [f"{x}-{y}" for x in elements for y in elements if (x, y) not in index]
    if missing:
        raise ValueError(f"The RGL file describes {a}-{b}, not {', '.join(dict.fromkeys(missing))}")
    rc1, rc2 = float(rgl["cut_start"]), float(rgl["cut_end"])
    r = np.linspace(0.0, rc2, nr)
    dr = r[1] - r[0]

    def term(k, amplitude, exponent, c3, c4, c5):
        d0 = rgl["dist"][k]
        out = amplitude[k] * np.exp(-exponent[k] * (r / d0 - 1.0))
        tail = (r >= rc1) & (r < rc2)
        x = r[tail] - rc2
        out[tail] = c5[k] * x ** 5 + c4[k] * x ** 4 + c3[k] * x ** 3
        out[r >= rc2] = 0.0
        return out

    phi = {k: 2.0 * term(k, rgl["a"], rgl["p"], rgl["a3"], rgl["a4"], rgl["a5"]) for k in range(3)}
    dens = {k: term(k, rgl["qsi"], rgl["q"], rgl["x3"], rgl["x4"], rgl["x5"]) ** 2 for k in range(3)}
    # density range: up to 18 neighbours compressed to 75 % of the bulk distance
    rho_max = 18 * max(float(np.max(rgl["qsi"])) ** 2 * np.exp(2 * float(np.max(rgl["q"])) * 0.25), 1.0)
    rho = np.linspace(0.0, rho_max, nrho)
    embed = -np.sqrt(rho)

    def block(values):
        return [" ".join(f"{v:.16e}" for v in values[i:i + 4]) for i in range(0, len(values), 4)]

    lines = ["RGL (Gupta / SMATB) potential tabulated as eam/fs by pySNOW",
             f"from {os.path.basename(path)}: {a}-{b}, cutoffs {rc1:g} {rc2:g} A",
             "F(rho) = -sqrt(rho); rho_ij = [xi exp(-q(r/r0-1))]^2; phi_ij = 2 A exp(-p(r/r0-1))",
             f"{len(elements)} " + " ".join(elements),
             f"{nrho} {rho[1] - rho[0]:.16e} {nr} {dr:.16e} {rc2:.16e}"]
    for el in elements:
        k_self = index[(el, el)]
        lines.append(f"{_Z.index(el)} {mass.get(el, 1.0):.4f} {rgl['dist'][k_self] * np.sqrt(2):.6f} fcc")
        lines += block(embed)
        for other in elements:
            lines += block(dens[index[(el, other)]])
    for i, el in enumerate(elements):
        for other in elements[:i + 1]:
            lines += block(r * phi[index[(el, other)]])
    return "\n".join(lines) + "\n"
