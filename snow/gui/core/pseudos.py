"""Pseudopotentials for Quantum ESPRESSO: libraries, online search and download, UPF header information.

Supported libraries
-------------------
* pslibrary 1.0.0 (A. Dal Corso): PAW and ultrasoft, PBE / PBEsol / LDA, from the Quantum ESPRESSO website.
* PseudoDojo 0.4 (standard and stringent accuracy): norm-conserving ONCVPSP, PBE / PBEsol / LDA, with the
  cutoff hints of the dojo tables.
* SG15 ONCVPSP 1.2: norm-conserving, PBE.

Everything downloaded (index pages, archives) is cached in ~/.cache/snow/pseudos.
"""

import io
import json
import os
import re
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from typing import Optional

RY_PER_HA = 2.0
QE_SITE = "https://pseudopotentials.quantum-espresso.org"
DOJO_SITE = "https://www.pseudo-dojo.org/pseudos"
DOJO_GITHUB = "https://raw.githubusercontent.com/PseudoDojo/ONCVPSP-{xc}-PDv0.4/master/{accuracy}.djson"
SG15_SITE = "http://www.quantum-simulation.org/potentials/sg15_oncv/upf"


@dataclass(frozen=True)
class Library:
    name: str
    functionals: tuple
    types: tuple
    description: str


LIBRARIES = {
    "pslibrary 1.0.0": Library("pslibrary 1.0.0", ("PBE", "PBEsol", "LDA"), ("PAW", "US"),
                               "PAW and ultrasoft potentials by A. Dal Corso (quantum-espresso.org)"),
    "PseudoDojo 0.4 standard": Library("PseudoDojo 0.4 standard", ("PBE", "PBEsol", "LDA"), ("NC",),
                                       "Norm-conserving ONCVPSP, standard accuracy (pseudo-dojo.org)"),
    "PseudoDojo 0.4 stringent": Library("PseudoDojo 0.4 stringent", ("PBE", "PBEsol", "LDA"), ("NC",),
                                        "Norm-conserving ONCVPSP, stringent accuracy (pseudo-dojo.org)"),
    "SG15 ONCV 1.2": Library("SG15 ONCV 1.2", ("PBE",), ("NC",),
                             "Norm-conserving ONCVPSP by Schlipf and Gygi (quantum-simulation.org)"),
}

_PSL_XC = {"PBE": "pbe", "PBEsol": "pbesol", "LDA": "pz"}
_PSL_TYPE = {"PAW": "kjpaw", "US": "rrkjus"}
_DOJO_XC = {"PBE": "pbe", "PBEsol": "pbesol", "LDA": "pw"}
_DOJO_REPO_XC = {"PBE": "PBE", "PBEsol": "PBEsol", "LDA": "LDA"}


@dataclass
class Candidate:
    """A pseudopotential file available online (or locally if `url` is None)."""

    element: str
    filename: str
    library: str
    functional: str
    pseudo_type: str
    url: Optional[str] = None
    archive_member: Optional[str] = None
    ecutwfc: Optional[float] = None   # suggested cutoffs (Ry), if known
    ecutrho: Optional[float] = None
    note: str = ""


def cache_dir() -> str:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    path = os.path.join(base, "snow", "pseudos")
    os.makedirs(path, exist_ok=True)
    return path


def _get(url: str, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "pySNOW pseudopotential fetcher"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _cached(url: str, name: str, timeout: float, max_age_days: float = 30.0) -> bytes:
    path = os.path.join(cache_dir(), name)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < max_age_days * 86400:
        with open(path, "rb") as f:
            return f.read()
    data = _get(url, timeout)
    with open(path, "wb") as f:
        f.write(data)
    return data


# --------------------------------------------------------------------------------------------
# Online search
# --------------------------------------------------------------------------------------------

def _valence_rank(filename):
    """Order pslibrary variants: fewer semicore states first (n, dn, ... before spn, spdn)."""
    tag = filename.split("-")[1] if filename.count("-") >= 2 else ""
    return len(tag), tag


def online_candidates(element: str, library: str, functional: str, pseudo_type: str, timeout: float = 30.0):
    """Pseudopotential files of `library` for an element, functional and type (may need network access)."""
    lib = LIBRARIES[library]
    if functional not in lib.functionals or pseudo_type not in lib.types:
        return []
    if library.startswith("pslibrary"):
        page = _cached(f"{QE_SITE}/legacy_tables/ps-library/{element.lower()}",
                       f"qe_table_{element.lower()}.html", timeout).decode(errors="replace")
        pattern = re.compile(rf"\b({re.escape(element)}\.{_PSL_XC[functional]}-[a-z]+-{_PSL_TYPE[pseudo_type]}"
                             r"_psl\.([\d.]+?)\.UPF)")
        found = {name: tuple(int(x) for x in version.split(".")) for name, version in pattern.findall(page)}
        if not found:
            return []
        # the newest release available for this functional (1.0.0 has no LDA for some elements)
        newest = max(found.values())
        names = sorted((n for n, v in found.items() if v == newest), key=_valence_rank)
        version = ".".join(map(str, newest))
        notes = lambda n: ", ".join(x for x in ("semicore states" if _valence_rank(n)[0] > 2 else "",
                                                 f"pslibrary {version}" if newest != (1, 0, 0) else "") if x)
        return [Candidate(element, n, library, functional, pseudo_type, f"{QE_SITE}/upf_files/{n}", note=notes(n))
                for n in names]
    if library.startswith("PseudoDojo"):
        accuracy = library.split()[-1]
        xc = _DOJO_XC[functional]
        try:
            table = json.loads(_cached(DOJO_GITHUB.format(xc=_DOJO_REPO_XC[functional], accuracy=accuracy),
                                       f"dojo_{xc}_{accuracy}.djson", timeout))
            meta = table["pseudos_metadata"].get(element)
        except Exception:
            meta = None
        hints = (meta or {}).get("hints", {}).get("normal", {})
        wfc = hints.get("ecut") * RY_PER_HA if hints.get("ecut") else None
        archive = f"nc-sr-04_{xc}_{accuracy}_upf.tgz"
        return [Candidate(element, f"{element}.{xc}-dojo04-{accuracy}.upf", library, functional, "NC",
                          f"{DOJO_SITE}/{archive}", archive_member=f"{element}.upf", ecutwfc=wfc,
                          ecutrho=4 * wfc if wfc else None, note="normal hint" if wfc else "")]
    if library.startswith("SG15"):
        name = f"{element}_ONCV_PBE-1.2.upf"
        return [Candidate(element, name, library, functional, "NC", f"{SG15_SITE}/{name}")]
    return []


def download(candidate: Candidate, destination: str, timeout: float = 120.0) -> str:
    """Download a candidate into the `destination` directory; returns the path of the file."""
    os.makedirs(destination, exist_ok=True)
    path = os.path.join(destination, candidate.filename)
    if candidate.archive_member:
        archive = _cached(candidate.url, os.path.basename(candidate.url), timeout, max_age_days=365)
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            member = next((m for m in tar.getmembers() if os.path.basename(m.name) == candidate.archive_member),
                          None)
            if member is None:
                raise FileNotFoundError(f"{candidate.archive_member} is not in {os.path.basename(candidate.url)}")
            data = tar.extractfile(member).read()
    else:
        data = _get(candidate.url, timeout)
    name = candidate.filename.lower()
    if name.endswith(".psml"):
        valid = b"<psml" in data[:5000]
    elif name.endswith(".psf"):
        valid = len(data) > 100 and not data.lstrip().startswith(b"<")
    else:
        valid = b"<PP_" in data[:200000] or b"<UPF" in data[:2000]
    if not valid:
        raise ValueError(f"{candidate.url} did not return a valid {os.path.splitext(name)[1]} pseudopotential")
    with open(path, "wb") as f:
        f.write(data)
    return path


# --------------------------------------------------------------------------------------------
# Local files
# --------------------------------------------------------------------------------------------

def local_files(pseudo_dir: str, element: str, extensions=(".upf",)) -> list:
    """Files in `pseudo_dir` with one of `extensions` whose name starts with the element symbol and a separator."""
    if not pseudo_dir or not os.path.isdir(pseudo_dir):
        return []
    pattern = re.compile(rf"^{re.escape(element)}([._\-]|$)", re.IGNORECASE)
    return sorted(f for f in os.listdir(pseudo_dir)
                  if f.lower().endswith(tuple(extensions)) and pattern.match(f))


@dataclass
class UPFInfo:
    element: str = ""
    functional: str = ""
    pseudo_type: str = ""
    z_valence: Optional[float] = None
    ecutwfc: Optional[float] = None  # suggested cutoffs (Ry), if written in the file
    ecutrho: Optional[float] = None


def normalize_functional(text: str) -> str:
    """Short name of the functional written in a UPF header ('SLA PW PBX PBC' -> 'PBE')."""
    t = " ".join(text.upper().replace("-", " ").split())
    if "PBESOL" in t or "PSX" in t:
        return "PBEsol"
    if "PBE" in t or "PBX" in t:
        return "PBE"
    if t in ("PZ", "LDA", "SLA PZ", "SLA PZ NOGX NOGC", "SLA PW", "PW") or ("PZ" in t and "GGA" not in t):
        return "LDA"
    return t.title() if t else ""


def upf_info(path: str) -> UPFInfo:
    """Element, functional, type, valence and suggested cutoffs from the header of a UPF (v1 or v2) file."""
    with open(path, "r", errors="replace") as f:
        head = f.read(60000)
    info = UPFInfo()
    header = re.search(r"<PP_HEADER(.*?)/?>", head, re.S)
    if header and "=" in header.group(1):  # UPF v2: attributes
        attrs = dict(re.findall(r'(\w+)\s*=\s*"([^"]*)"', header.group(1)))
        info.element = attrs.get("element", "").strip()
        info.functional = normalize_functional(attrs.get("functional", ""))
        info.pseudo_type = attrs.get("pseudo_type", "").strip().upper()
        if info.pseudo_type in ("USPP",):
            info.pseudo_type = "US"
        if attrs.get("is_paw", "").lower().startswith("t"):
            info.pseudo_type = "PAW"
        try:
            info.z_valence = float(attrs.get("z_valence", "nan").replace("D", "E"))
            wfc = float(attrs.get("wfc_cutoff", "0").replace("D", "E"))
            rho = float(attrs.get("rho_cutoff", "0").replace("D", "E"))
            if wfc > 1.0:  # some generators store unrelated small numbers here
                info.ecutwfc, info.ecutrho = wfc, rho if rho > wfc else None
        except ValueError:
            pass
    elif header:  # UPF v1: one value per line followed by a comment, up to </PP_HEADER>
        block = re.search(r"<PP_HEADER>(.*?)</PP_HEADER>", head, re.S)
        lines = [ln.strip() for ln in (block.group(1) if block else "").splitlines()]
        for ln in lines:
            low = ln.lower()
            if "element" in low:
                info.element = ln.split()[0]
            elif "us|nc|paw" in low or "ultrasoft" in low:
                info.pseudo_type = ln.split()[0].upper()
            elif "exchange-correlation" in low:
                info.functional = normalize_functional(ln.split("Exchange")[0].split("exchange")[0])
            elif "z valence" in low:
                try:
                    info.z_valence = float(ln.split()[0])
                except ValueError:
                    pass
    for key, attr in (("wavefunctions", "ecutwfc"), ("charge density", "ecutrho")):
        match = re.search(rf"Suggested minimum cutoff for {key}:\s*([\d.]+)\s*Ry", head)
        if match and getattr(info, attr) is None and float(match.group(1).rstrip(".") or 0) > 1.0:
            setattr(info, attr, float(match.group(1).rstrip(".")))
    return info


def suggest_cutoffs(infos, minimum_wfc: float = 30.0):
    """Cutoffs (ecutwfc, ecutrho) in Ry for a set of pseudopotentials: the largest suggestions.

    When a pseudopotential gives no suggestion, a conservative default is used: ecutrho = 4 × ecutwfc for
    norm-conserving, 8 × ecutwfc for ultrasoft/PAW potentials.
    """
    wfc = max([minimum_wfc] + [i.ecutwfc for i in infos if i.ecutwfc])
    dual = 8.0 if any(i.pseudo_type in ("US", "PAW") for i in infos) else 4.0
    rho = max([dual * wfc] + [i.ecutrho for i in infos if i.ecutrho])
    return float(round(wfc)), float(round(rho))


# --------------------------------------------------------------------------------------------
# SIESTA: PSML (PseudoDojo) and psf files
# --------------------------------------------------------------------------------------------

SIESTA_LIBRARIES = {
    "PseudoDojo 0.4 standard (PSML)": Library("PseudoDojo 0.4 standard (PSML)", ("PBE", "PBEsol", "LDA"), ("NC",),
                                              "Norm-conserving ONCVPSP in PSML format, read by SIESTA ≥ 4.1"),
    "PseudoDojo 0.4 stringent (PSML)": Library("PseudoDojo 0.4 stringent (PSML)", ("PBE", "PBEsol", "LDA"),
                                               ("NC",), "Norm-conserving ONCVPSP in PSML format, stringent accuracy"),
}
SIESTA_EXTENSIONS = (".psml", ".psf")


def siesta_candidates(element: str, library: str, functional: str, timeout: float = 30.0):
    """PSML pseudopotentials of PseudoDojo for SIESTA (one per element)."""
    lib = SIESTA_LIBRARIES[library]
    if functional not in lib.functionals:
        return []
    accuracy = "stringent" if "stringent" in library else "standard"
    xc = _DOJO_XC[functional]
    archive = f"nc-sr-04_{xc}_{accuracy}_psml.tgz"
    return [Candidate(element, f"{element}.{xc}-dojo04-{accuracy}.psml", library, functional, "NC",
                      f"{DOJO_SITE}/{archive}", archive_member=f"{element}.psml")]


def siesta_pseudo_info(path: str) -> UPFInfo:
    """Element, functional and valence of a PSML or psf pseudopotential."""
    info = UPFInfo(pseudo_type="NC")
    with open(path, "r", errors="replace") as f:
        head = f.read(20000)
    if path.lower().endswith(".psml") or "<psml" in head[:2000]:
        m = re.search(r'atomic-label="\s*([A-Za-z]+)', head)
        info.element = m.group(1) if m else ""
        m = re.search(r'z-pseudo="\s*([\d.]+)', head)
        info.z_valence = float(m.group(1)) if m else None
        # functionals are identified by their LibXC ids (exchange: 1 LDA, 101 PBE, 116 PBEsol, 102 revPBE, 117 RPBE)
        ids = [int(x) for x in re.findall(r'<functional[^>]*type="exchange"[^>]*id="(\d+)"', head)]
        names = {1: "LDA", 101: "PBE", 116: "PBEsol", 102: "revPBE", 117: "RPBE"}
        info.functional = next((names[i] for i in ids if i in names), "")
        return info
    # psf: first line 'El xc rel core', e.g. 'Pd pb nrl pcec'
    first = head.splitlines()[0].split() if head else []
    if first:
        info.element = first[0]
        info.functional = {"ca": "LDA", "pw": "LDA", "pz": "LDA", "pb": "PBE", "ps": "PBEsol", "rp": "RPBE",
                           "rv": "revPBE"}.get(first[1].lower() if len(first) > 1 else "", "")
    return info


# --------------------------------------------------------------------------------------------
# GPAW PAW datasets ("setups")
# --------------------------------------------------------------------------------------------

GPAW_SETUPS_VERSION = "24.11.0"
GPAW_SETUPS_URL = f"https://wiki.fysik.dtu.dk/gpaw-files/gpaw-setups-{GPAW_SETUPS_VERSION}.tar.gz"


def gpaw_setup_dirs(extra=()) -> list:
    """Directories where GPAW looks for datasets: user choice, $GPAW_SETUP_PATH, ~/.gpaw, gpaw_data."""
    dirs = [d for d in extra if d]
    dirs += [d for d in os.environ.get("GPAW_SETUP_PATH", "").split(os.pathsep) if d]
    for base in (os.path.expanduser("~/.gpaw"), os.path.expanduser("~/gpaw-setups"), os.path.join(cache_dir(), "gpaw")):
        if os.path.isdir(base):
            dirs += [os.path.join(base, d) for d in sorted(os.listdir(base)) if d.startswith("gpaw-setups")]
            dirs.append(base)
    try:
        import gpaw_data
        dirs.append(os.path.join(os.path.dirname(gpaw_data.__file__), "setups"))
    except ImportError:
        pass
    return [os.path.abspath(os.path.expanduser(d)) for d in dict.fromkeys(dirs) if os.path.isdir(os.path.expanduser(d))]


def gpaw_setup_file(element: str, xc: str, dirs) -> Optional[str]:
    """Path of the default PAW dataset of an element for a functional (e.g. 'Pd.PBE.gz'), or None."""
    name = {"PBEsol": "PBE"}.get(xc, xc)
    for d in dirs:
        for candidate in (f"{element}.{name}.gz", f"{element}.{name}"):
            path = os.path.join(d, candidate)
            if os.path.isfile(path):
                return path
    return None


def download_gpaw_setups(destination: str, timeout: float = 600.0) -> str:
    """Download and extract the GPAW datasets archive; returns the directory containing the setup files."""
    archive = _cached(GPAW_SETUPS_URL, os.path.basename(GPAW_SETUPS_URL), timeout, max_age_days=3650)
    os.makedirs(destination, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and ".." not in m.name and not m.name.startswith("/")]
        tar.extractall(destination, members=members)
    top = os.path.join(destination, f"gpaw-setups-{GPAW_SETUPS_VERSION}")
    return top if os.path.isdir(top) else destination
