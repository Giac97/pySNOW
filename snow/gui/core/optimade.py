"""OPTIMADE client: search any OPTIMADE database (Materials Project, OQMD, NOMAD, Alexandria, COD, JARVIS, AFLOW,
Materials Cloud, ...) and turn the structures into frames.

* `providers()`          databases from providers.optimade.org (index meta-databases → child databases), cached in
                         ~/.cache/snow/optimade/providers.json for a week, with a built-in fallback list
* `build_filter(...)`    OPTIMADE filter string from simple criteria (elements, formula, nsites, ...); band gap,
                         stability and space group use the provider-specific fields found in /info/structures
* `search(base, ...)`    one page of results, `next` link for the following page
* `fetch_structure` / `entry_to_frame` / `download`   full entry → Frame → extended XYZ in ~/.cache/snow/optimade

Only the standard library and numpy are used (urllib, timeouts on every request).
"""

import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from snow.gui.core import pseudos
from snow.gui.core.frame import Frame

PROVIDERS_URL = "https://providers.optimade.org/providers.json"
USER_AGENT = "pySNOW (OPTIMADE client)"
CACHE_DAYS = 7

# (name, base URL) used when providers.optimade.org cannot be reached
FALLBACK = [
    ("Materials Project", "https://optimade.materialsproject.org"),
    ("OQMD", "https://oqmd.org/optimade"),
    ("Alexandria (PBE)", "https://alexandria.icams.rub.de/pbe"),
    ("Alexandria (PBEsol)", "https://alexandria.icams.rub.de/pbesol"),
    ("NOMAD", "https://nomad-lab.eu/prod/v1/optimade"),
    ("Crystallography Open Database (COD)", "https://www.crystallography.net/cod/optimade"),
    ("Theoretical COD (TCOD)", "https://www.crystallography.net/tcod/optimade"),
    ("JARVIS-DFT", "https://jarvis.nist.gov/optimade/jarvisdft"),
    ("AFLOW", "https://aflow.org/API/optimade"),
    ("MC3D (PBEsol-v2), Materials Cloud", "https://optimade.materialscloud.org/main/mc3d-pbesol-v2"),
    ("MC3D (PBE-v1), Materials Cloud", "https://optimade.materialscloud.org/main/mc3d-pbe-v1"),
    ("MC2D, Materials Cloud", "https://optimade.materialscloud.org/main/mc2d"),
    ("GNoME (odbx)", "https://optimade-gnome.odbx.science"),
    ("odbx", "https://optimade.odbx.science"),
    ("MPDS (public subset)", "https://api.mpds.io"),
    ("2DMatpedia", "http://optimade.2dmatpedia.org"),
    ("Matterverse", "https://optimade.matterverse.ai"),
    ("CMR (DTU)", "https://cmr-optimade.fysik.dtu.dk"),
    ("Open Materials Database (omdb)", "http://optimade.openmaterialsdb.se"),
    ("MPDD", "http://mpddoptimade.phaseslab.org"),
]

# databases shown first (most useful for atomistic simulations)
PREFERRED = ("materialsproject", "oqmd", "alexandria.icams.rub.de/pbe", "nomad-lab", "crystallography.net/cod",
             "jarvis.nist.gov", "aflow.org", "mc3d-pbesol-v2", "optimade-gnome")

STANDARD_FIELDS = ["chemical_formula_reduced", "chemical_formula_descriptive", "nsites", "nelements", "elements"]
STRUCTURE_FIELDS = ["lattice_vectors", "cartesian_site_positions", "species_at_sites", "species", "dimension_types",
                    "nperiodic_dimensions", "chemical_formula_reduced", "nsites"]

# provider-specific properties recognized in /info/structures
EXTRA_PATTERNS = {
    "band_gap": (r"band_?gap", ("float", "number", "integer")),
    "hull": (r"hull|e_above|ehull|stability|decomposition_energy", ("float", "number", "integer")),
    "formation_energy": (r"formation_energy", ("float", "number", "integer")),
    "space_group_number": (r"space_group_it_number|sg_?number|spacegroup_number|space_group_number|"
                           r"spacegroup$|space_group$", ("integer", "float", "number")),
    "space_group_symbol": (r"space_group_symbol|hermann_mauguin|_sg$|space_group$|spacegroup_symbol|"
                           r"space_group_name", ("string",)),
}

EXCLUDE = r"index|type|provenance|direct|label|point_group|_dos_|band_structure|new_data|suggestion|operations"


class OptimadeError(RuntimeError):
    pass


def cache_dir(sub=""):
    return pseudos.cache_dir(os.path.join("optimade", sub))


def _versioned(base):
    base = base.rstrip("/")
    return base if re.search(r"/v1(\.\d+)*$", base) else base + "/v1"


def get_json(url, timeout=30):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.api+json, "
                                                                                        "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            body = json.loads(err.read().decode("utf-8", "replace"))
            errors = body.get("errors") or []
            detail = "; ".join(str(e.get("detail") or e.get("title") or e) for e in errors)[:400]
        except Exception:
            pass
        raise OptimadeError(f"HTTP {err.code} {err.reason}" + (f": {detail}" if detail else "")) from None
    except urllib.error.URLError as err:
        raise OptimadeError(f"Cannot reach {urllib.parse.urlparse(url).netloc}: {err.reason}") from None
    except TimeoutError:
        raise OptimadeError(f"Timeout ({timeout} s) from {urllib.parse.urlparse(url).netloc}") from None
    except (OSError, http.client.HTTPException) as err:
        raise OptimadeError(f"Connection to {urllib.parse.urlparse(url).netloc} failed: {err}") from None
    except ValueError as err:
        raise OptimadeError(f"Invalid JSON from {urllib.parse.urlparse(url).netloc}: {err}") from None


# --- providers -----------------------------------------------------------------------------------------------

def _sort_key(entry):
    base = entry["base_url"]
    for k, key in enumerate(PREFERRED):
        if key in base:
            return (k, entry["name"].lower())
    return (len(PREFERRED), entry["name"].lower())


def fallback_providers():
    return [{"name": n, "base_url": b, "provider": "", "description": ""} for n, b in FALLBACK]


def fetch_providers(timeout=15):
    """Child databases of all the providers registered at providers.optimade.org (network, ~5-20 s)."""
    data = get_json(PROVIDERS_URL, timeout)["data"]

    def children(p):
        attrs = p.get("attributes", {})
        base = attrs.get("base_url")
        if isinstance(base, dict):
            base = base.get("href")
        if not base:
            return []
        try:
            links = get_json(_versioned(base) + "/links", timeout)["data"]
        except Exception:
            return []
        out = []
        for link in links:
            a = link.get("attributes", {})
            url = a.get("base_url")
            if isinstance(url, dict):
                url = url.get("href")
            if a.get("link_type") != "child" or not url:
                continue
            name = a.get("name") or link.get("id")
            if name and attrs.get("name") and name.lower() == str(link.get("id", "")).lower():
                name = attrs["name"]
            out.append({"name": name, "base_url": url.rstrip("/"), "provider": attrs.get("name", p.get("id", "")),
                        "description": a.get("description", "")})
        return out

    with ThreadPoolExecutor(12) as pool:
        result = [c for cs in pool.map(children, data) for c in cs]
    seen, unique = set(), []
    for e in result:
        if e["base_url"] not in seen:
            seen.add(e["base_url"])
            unique.append(e)
    names = [e["name"] for e in unique]
    for e in unique:          # same name for several databases of a provider: add the last part of the URL
        if names.count(e["name"]) > 1:
            e["name"] = f"{e['name']} ({e['base_url'].rstrip('/').rsplit('/', 1)[-1]})"
    return sorted(unique, key=_sort_key)


def providers(refresh=False, timeout=15):
    """(databases, origin): list of {'name', 'base_url', 'provider', 'description'}; origin is 'cache', 'network'
    or 'fallback'."""
    path = os.path.join(cache_dir(), "providers.json")
    if not refresh and os.path.isfile(path) and time.time() - os.path.getmtime(path) < CACHE_DAYS * 86400:
        try:
            with open(path) as f:
                return json.load(f), "cache"
        except (OSError, ValueError):
            pass
    try:
        dbs = fetch_providers(timeout)
        if dbs:
            with open(path, "w") as f:
                json.dump(dbs, f, indent=1)
            return dbs, "network"
    except Exception:
        pass
    if os.path.isfile(path):
        try:
            with open(path) as f:
                return json.load(f), "cache"
        except (OSError, ValueError):
            pass
    return fallback_providers(), "fallback"


_INFO = {}


def structure_properties(base, timeout=20):
    """{name: type} of the properties of the structures endpoint (cached per session); {} if unavailable."""
    if base in _INFO:
        return _INFO[base]
    try:
        props = get_json(_versioned(base) + "/info/structures", timeout)["data"].get("properties", {})
        out = {k: (v.get("type") or "") if isinstance(v, dict) else "" for k, v in props.items()}
    except Exception:
        out = {}
    _INFO[base] = out
    return out


def extra_fields(props):
    """Provider-specific fields of interest: {'band_gap': name, 'hull': name, ...} found among `props`."""
    out = {}
    for key, (pattern, types) in EXTRA_PATTERNS.items():
        names = [n for n, t in props.items() if re.search(pattern, n, re.I) and not re.search(EXCLUDE, n, re.I)
                 and (not t or str(t).lower() in types)]
        if key == "space_group_number" and "space_group_it_number" in props:
            names = ["space_group_it_number"]
        if names:
            out[key] = sorted(names, key=lambda n: ("hermann_mauguin" not in n, "extended" in n,
                                                    not n.startswith("_"), len(n)))[0]
    if "space_group_symbol" in out and out["space_group_symbol"] == out.get("space_group_number"):
        out.pop("space_group_symbol")
    return out


# --- filters -------------------------------------------------------------------------------------------------

_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*\.?\d*)")


def parse_formula(text):
    """{element: count} of a formula like 'SiO2', 'Pd3H' or 'H2O' (no brackets)."""
    text = text.replace(" ", "")
    counts = {}
    pos = 0
    for m in _FORMULA_RE.finditer(text):
        if m.start() != pos:
            raise ValueError(f"Cannot parse the formula '{text}'")
        pos = m.end()
        n = float(m.group(2)) if m.group(2) else 1.0
        counts[m.group(1)] = counts.get(m.group(1), 0) + n
    if pos != len(text) or not counts:
        raise ValueError(f"Cannot parse the formula '{text}'")
    return counts


def reduced_formula(text):
    """OPTIMADE reduced formula: elements in alphabetical order, counts divided by their gcd ('SiO2' → 'O2Si')."""
    counts = parse_formula(text)
    ints = [int(round(v)) for v in counts.values()]
    g = 0
    for v in ints:
        g = math.gcd(g, v)
    g = g or 1
    return "".join(f"{e}{n // g if n // g > 1 else ''}" for e, n in sorted(zip(counts, ints)))


def anonymous_formula(text):
    """OPTIMADE anonymous formula: 'A2B' style, counts in decreasing order ('SiO2' → 'A2B'). Accepts 'A2B' too."""
    text = text.replace(" ", "")
    letters = re.findall(r"([A-Z][a-z]?)(\d*)", text)
    if re.fullmatch(r"([A-Z]\d*)+", text) and [s for s, _ in letters] == [chr(65 + k) for k in range(len(letters))]:
        counts = [int(c or 1) for _, c in letters]          # already anonymous ('AB2', 'ABC3')
    else:
        counts = [int(round(v)) for v in parse_formula(text).values()]
    g = 0
    for v in counts:
        g = math.gcd(g, v)
    g = g or 1
    counts = sorted((c // g for c in counts), reverse=True)
    names = [chr(65 + k) if k < 26 else chr(65 + k // 26 - 1) + chr(97 + k % 26) for k in range(len(counts))]
    return "".join(f"{n}{c if c > 1 else ''}" for n, c in zip(names, counts))


def _q(value):
    return '"' + str(value).replace("\\", "\\\\").replace('"', '\\"') + '"'


def build_filter(elements=(), element_mode="contains", exclude=(), nelements=(0, 0), formula="", formula_kind="reduced",
                 nsites=(0, 0), space_group="", band_gap=(None, None), max_hull=None, raw="", extras=None):
    """OPTIMADE filter string and a list of notes (criteria that this database cannot apply).

    Parameters
    ----------
    elements : list           element symbols
    element_mode : str        'contains' (HAS ALL), 'only' (exactly these elements), 'any' (HAS ANY)
    exclude : list            elements that must not be present
    nelements, nsites : (min, max), 0 = no bound
    formula : str             chemical formula; formula_kind 'reduced', 'anonymous' or 'descriptive' (substring)
    space_group : str         space group number (or symbol, if the database has a symbol field)
    band_gap : (min, max) eV, max_hull : eV/atom   need the provider fields in `extras` (see `extra_fields`)
    raw : str                 extra filter text, ANDed
    """
    extras = extras or {}
    terms, notes = [], []
    elements = [e.strip() for e in elements if e.strip()]
    if elements:
        listed = ",".join(_q(e) for e in sorted(elements))
        if element_mode == "any":
            terms.append(f"elements HAS ANY {listed}")
        else:
            terms.append(f"elements HAS ALL {listed}")
            if element_mode == "only":
                terms.append(f"nelements={len(set(elements))}")
    for e in exclude:
        if e.strip():
            terms.append(f"NOT elements HAS {_q(e.strip())}")
    lo, hi = nelements
    if lo and not (element_mode == "only" and elements):
        terms.append(f"nelements>={int(lo)}")
    if hi and not (element_mode == "only" and elements):
        terms.append(f"nelements<={int(hi)}")
    formula = formula.strip()
    if formula:
        if formula_kind == "anonymous":
            terms.append(f"chemical_formula_anonymous={_q(anonymous_formula(formula))}")
        elif formula_kind == "descriptive":
            terms.append(f"chemical_formula_descriptive CONTAINS {_q(formula)}")
        else:
            terms.append(f"chemical_formula_reduced={_q(reduced_formula(formula))}")
    lo, hi = nsites
    if lo:
        terms.append(f"nsites>={int(lo)}")
    if hi:
        terms.append(f"nsites<={int(hi)}")
    sg = str(space_group).strip()
    if sg:
        if sg.isdigit() and "space_group_number" in extras:
            terms.append(f"{extras['space_group_number']}={int(sg)}")
        elif "space_group_symbol" in extras:
            terms.append(f"{extras['space_group_symbol']}={_q(sg)}")
        else:
            notes.append("space group")
    lo, hi = band_gap
    if lo is not None or hi is not None:
        if "band_gap" in extras:
            if lo is not None:
                terms.append(f"{extras['band_gap']}>={lo:g}")
            if hi is not None:
                terms.append(f"{extras['band_gap']}<={hi:g}")
        else:
            notes.append("band gap")
    if max_hull is not None:
        if "hull" in extras:
            terms.append(f"{extras['hull']}<={max_hull:g}")
        else:
            notes.append("stability")
    if raw.strip():
        terms.append(f"({raw.strip()})")
    return " AND ".join(terms), notes


# --- search and structures -----------------------------------------------------------------------------------

def _next_link(links):
    nxt = (links or {}).get("next")
    if isinstance(nxt, dict):
        nxt = nxt.get("href")
    return nxt or None


def search(base, filter_text="", page_limit=25, url=None, fields=None, timeout=45):
    """One page of results.

    Returns
    -------
    dict with 'entries' (list of {'id', 'attributes'}), 'total' (data_returned or None), 'next' (URL or None),
    'url' (the request)
    """
    url_given = url is not None
    if url is None:
        params = {"page_limit": str(int(page_limit))}
        if filter_text:
            params["filter"] = filter_text
        if fields:
            params["response_fields"] = ",".join(fields)
        url = _versioned(base) + "/structures?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote)
    try:
        data = get_json(url, timeout)
    except OptimadeError as err:
        # some servers reject response_fields they do not know, or accept only some page sizes: retry once
        text = str(err)
        if url_given or not text.startswith("HTTP 4"):
            raise
        if "page_limit" in text.lower():
            sizes = sorted(int(v) for v in re.findall(r"\b(\d+)\b", text.split(":", 1)[-1]) if 0 < int(v) <= 1000)
            bigger = [v for v in sizes if v >= page_limit]
            return search(base, filter_text, (bigger or sizes or [10])[0], None, fields, timeout)
        if fields:
            return search(base, filter_text, page_limit, None, None, timeout)
        raise
    if "errors" in data and not data.get("data"):
        raise OptimadeError("; ".join(str(e.get("detail") or e.get("title")) for e in data["errors"]))
    entries = data.get("data") or []
    if isinstance(entries, dict):
        entries = [entries]
    meta = data.get("meta") or {}
    total = meta.get("data_returned")
    nxt = _next_link(data.get("links"))
    if nxt is None and entries and isinstance(total, int):
        # no 'next' link: page with page_offset (standard query parameter)
        parts = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parts.query))
        offset = int(query.get("page_offset", 0) or 0) + len(entries)
        if offset < total:
            query["page_offset"] = str(offset)
            nxt = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query,
                                                                                      quote_via=urllib.parse.quote)))
    return {"entries": [{"id": str(e.get("id")), "attributes": e.get("attributes") or {}} for e in entries],
            "total": total, "next": nxt, "url": url}


def fetch_structure(base, entry_id, timeout=45):
    """Attributes of one structure (all fields)."""
    try:
        data = get_json(_versioned(base) + "/structures/" + urllib.parse.quote(str(entry_id), safe=""), timeout)
    except OptimadeError as err:
        if not str(err).startswith("HTTP 4"):
            raise
        data = get_json(_versioned(base) + "/structures?" + urllib.parse.urlencode(
            {"filter": f"id={_q(entry_id)}", "page_limit": "1"}, quote_via=urllib.parse.quote), timeout)
    entry = data.get("data")
    if isinstance(entry, list):
        entry = entry[0] if entry else None
    if not entry:
        raise OptimadeError(f"Structure {entry_id} not found")
    return entry.get("attributes") or {}


def _has_structure(attrs):
    return bool(attrs.get("cartesian_site_positions")) and bool(attrs.get("species_at_sites"))


def entry_to_frame(attrs, name=""):
    """Frame of an OPTIMADE structure entry (lattice_vectors, cartesian_site_positions, species_at_sites).

    Species are mapped to their chemical symbol (the one with the highest concentration for disordered sites,
    vacancies dropped). Directions with dimension_types 0 or null lattice vectors are not periodic."""
    positions = np.array([[np.nan if v is None else v for v in p] for p in attrs["cartesian_site_positions"]], float)
    names = list(attrs["species_at_sites"])
    symbol = {}
    for sp in attrs.get("species") or []:
        symbols = list(sp.get("chemical_symbols") or [sp.get("name")])
        conc = list(sp.get("concentration") or [1.0] * len(symbols))
        pairs = [(c, s) for s, c in zip(symbols, conc) if s not in ("vacancy", "X")]
        symbol[sp.get("name")] = max(pairs)[1] if pairs else "X"
    elements = [symbol.get(n, re.sub(r"[^A-Za-z].*$", "", n) or n) for n in names]
    keep = np.array([e != "X" for e in elements]) & np.isfinite(positions).all(1)
    lattice = attrs.get("lattice_vectors")
    dims = attrs.get("dimension_types")
    box, pbc = None, (False, False, False)
    if lattice:
        rows = [[np.nan if v is None else v for v in row] for row in lattice]
        cell = np.array(rows, float)
        periodic = [bool(np.all(np.isfinite(cell[d]))) for d in range(3)]
        if dims is not None:
            periodic = [bool(d) and p for d, p in zip(dims, periodic)]
        if np.all(np.isfinite(cell)) and abs(np.linalg.det(cell)) > 1e-8:
            box = cell
            pbc = tuple(periodic)
        elif any(periodic):
            # non-periodic directions without a vector: add a vacuum vector along them
            pos = positions[keep]
            cell = np.where(np.isfinite(cell), cell, 0.0)
            for d in range(3):
                if not periodic[d]:
                    v = np.zeros(3)
                    v[d] = float(np.ptp(pos[:, d])) + 20.0 if len(pos) else 20.0
                    cell[d] = v
            if abs(np.linalg.det(cell)) > 1e-8:
                box, pbc = cell, tuple(periodic)
    frame = Frame(elements=np.array(elements)[keep], positions=positions[keep], box=box, pbc=pbc)
    frame.attributes["Formula"] = attrs.get("chemical_formula_reduced") or attrs.get("chemical_formula_descriptive") \
        or ""
    if name:
        frame.attributes["OPTIMADE id"] = name
    return frame


def _safe(text):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")[:120] or "entry"


def download(base, entry_id, database="", attrs=None, directory=None, timeout=45):
    """Write the structure as extended XYZ (+ .ref.json with the full entry) and return the .xyz path."""
    from snow.gui.core.io import write_frame_xyz
    if attrs is None or not _has_structure(attrs):
        attrs = fetch_structure(base, entry_id, timeout)
    if not _has_structure(attrs):
        raise OptimadeError(f"Entry {entry_id} has no atomic positions")
    frame = entry_to_frame(attrs, f"{database}:{entry_id}" if database else str(entry_id))
    directory = directory or cache_dir()
    host = urllib.parse.urlparse(base).netloc.split(".")[0] if not database else database
    stem = f"{_safe(host)}_{_safe(entry_id)}"
    formula = attrs.get("chemical_formula_reduced")
    if formula:
        stem += f"_{_safe(formula)}"
    path = os.path.join(directory, stem + ".xyz")
    write_frame_xyz(path, frame)
    with open(os.path.join(directory, stem + ".ref.json"), "w") as f:
        json.dump({"database": database, "base_url": base, "id": entry_id, "attributes": attrs}, f, indent=1,
                  default=str)
    return path


__all__ = ["providers", "fallback_providers", "fetch_providers", "structure_properties", "extra_fields",
           "build_filter", "reduced_formula", "anonymous_formula", "search", "fetch_structure", "entry_to_frame",
           "download", "OptimadeError", "cache_dir"]
