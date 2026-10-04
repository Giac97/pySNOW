"""Search and download porous structures from open databases.

* MOFX-DB (https://mof.tech.northwestern.edu): CoRE MOF 2014/2019, hMOF, Tobacco, IZA zeolites, PCOD-syn, with
  reference geometric properties (LCD, PLD, void fraction, surface area) and simulated isotherms.
* Crystallography Open Database (https://www.crystallography.net/cod): experimental structures (CIF with
  symmetry), searched by text and required elements.

Downloads are stored in ``~/.local/share/pySNOW/downloads`` with a ``.ref.json`` file of the database record next
to the CIF (reference properties to compare with).
"""

import json
import os
import urllib.parse
import urllib.request

MOFXDB = "https://mof.tech.northwestern.edu"
COD = "https://www.crystallography.net/cod"
MOFX_DATABASES = ["CoREMOF 2019", "CoREMOF 2014", "hMOF", "Tobacco", "IZA", "PCOD-syn"]


def _get(url, timeout=60):
    request = urllib.request.Request(url, headers={"User-Agent": "pySNOW"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def download_dir():
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    path = os.path.join(base, "pySNOW", "downloads")
    os.makedirs(path, exist_ok=True)
    return path


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def search_mofxdb(name="", database="CoREMOF 2019", page=1, **ranges):
    """Records of MOFX-DB. ranges: vf_min/vf_max, lcd_min/lcd_max, pld_min/pld_max, sa_m2g_min/sa_m2g_max.

    Returns (records, pages); a record has name, database, lcd, pld, void_fraction, surface_area_m2g,
    surface_area_m2cm3, cif, isotherms."""
    params = {"page": page}
    if name:
        params["name"] = name
    if database:
        params["database"] = database
    params.update({k: v for k, v in ranges.items() if v is not None})
    data = json.loads(_get(f"{MOFXDB}/mofs.json?{urllib.parse.urlencode(params)}"))
    records = []
    for r in data.get("results", []):
        records.append({"source": "MOFX-DB", "id": r.get("id"), "name": r.get("name"), "database": r.get("database"),
                        "lcd": _number(r.get("lcd")), "pld": _number(r.get("pld")),
                        "void_fraction": _number(r.get("void_fraction")),
                        "surface_area_m2g": _number(r.get("surface_area_m2g")),
                        "surface_area_m2cm3": _number(r.get("surface_area_m2cm3")),
                        "formula": "", "cif": r.get("cif", ""), "isotherms": r.get("isotherms") or []})
    return records, int(data.get("pages") or 0)


def search_cod(text="", elements=(), max_results=200):
    """Entries of the COD matching `text` (name, formula, authors...) and containing all `elements`."""
    params = {"format": "json"}
    if text:
        params["text"] = text
    for k, el in enumerate(elements[:8], 1):
        params[f"el{k}"] = el
    data = json.loads(_get(f"{COD}/result?{urllib.parse.urlencode(params)}"))
    out = []
    for r in data[:max_results]:
        out.append({"source": "COD", "id": r.get("file"), "name": r.get("commonname") or r.get("chemname") or
                    f"COD {r.get('file')}", "database": "COD", "formula": (r.get("formula") or "").strip("- "),
                    "spacegroup": r.get("sg"), "a": _number(r.get("a")), "volume": _number(r.get("vol")),
                    "doi": r.get("doi"), "lcd": None, "pld": None, "void_fraction": None,
                    "surface_area_m2g": None})
    return out


def download(record, directory=None):
    """CIF of a search record, saved with its .ref.json; returns the CIF path."""
    directory = directory or download_dir()
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(record["name"]))[:80]
    if record["source"] == "COD":
        path = os.path.join(directory, f"COD_{record['id']}.cif")
        text = _get(f"{COD}/{record['id']}.cif").decode("utf-8", errors="replace")
    else:
        path = os.path.join(directory, f"{record['database'].replace(' ', '')}_{safe}.cif")
        text = record.get("cif") or ""
        if not text:
            raw = json.loads(_get(f"{MOFXDB}/mofs/{record['id']}.json"))
            text = raw.get("cif", "")
    if not text.strip():
        raise ValueError(f"No CIF for {record['name']}")
    with open(path, "w") as f:
        f.write(text)
    ref = {k: v for k, v in record.items() if k != "cif"}
    with open(path[:-4] + ".ref.json", "w") as f:
        json.dump(ref, f, indent=1, default=str)
    return path


def reference(cif_path):
    """The database record saved next to a downloaded CIF, or None."""
    path = os.path.splitext(cif_path)[0] + ".ref.json"
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f)
    return None


_UNITS = {"mol/kg": "mol_kg", "cm3(STP)/g": "cm3stp_g", "cm3(STP)/cm3": "cm3stp_cm3"}


def reference_isotherms(ref, formula, temperature=None, tolerance=1.0):
    """Single-component isotherms of a MOFX-DB record for the adsorbate `formula` (e.g. 'CH4') at `temperature`
    (K): [{'label', 'units', 'key' (column of the pySNOW isotherm), 'pressure_bar', 'loading'}]."""
    out = []
    for iso in (ref or {}).get("isotherms") or []:
        try:
            ads = [a.get("formula") for a in iso.get("adsorbates", [])]
            if ads != [formula] or iso.get("pressureUnits") != "bar":
                continue
            if temperature is not None and abs(float(iso.get("temperature", 0)) - temperature) > tolerance:
                continue
            units = iso.get("adsorptionUnits", "")
            data = sorted((float(p["pressure"]), float(p["total_adsorption"])) for p in iso["isotherm_data"])
        except (TypeError, ValueError, KeyError):
            continue
        if not data:
            continue
        out.append({"label": f"{iso.get('DOI') or 'reference'} ({iso.get('temperature'):g} K, {units})",
                    "units": units, "key": _UNITS.get(units), "pressure_bar": [d[0] for d in data],
                    "loading": [d[1] for d in data]})
    return out
