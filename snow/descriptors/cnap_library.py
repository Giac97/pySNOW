"""User library of per-atom CNA patterns (CNAP).

Environments not among the built-in patterns of `snow.descriptors.cna` can be named by the user; they are stored in
a local JSON file (by default ``~/.local/share/pySNOW/cnap_patterns.json``, or ``$SNOW_CNAP_LIBRARY``) and get
IDs from 101 on, so that they are recognized when they appear again:

>>> lib = CNAPLibrary()
>>> pid = lib.add("4[3,1,1] 3[4,2,1] 2[2,1,1]", "my facet adatom")
>>> ids = cnap_peratom(coords, cutoff, extra=lib.extra())
"""

import json
import os
import time

from snow.descriptors.cna import _KNOWN, parse_pattern, pattern_string

FIRST_USER_ID = 101


def default_path() -> str:
    if os.environ.get("SNOW_CNAP_LIBRARY"):
        return os.environ["SNOW_CNAP_LIBRARY"]
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "pySNOW", "cnap_patterns.json")


class CNAPLibrary:
    """Named patterns {id: {'pattern': '12[4,2,1]', 'name': ..., 'description': ..., 'created': ...}}."""

    def __init__(self, path: str = None):
        self.path = path or default_path()
        self.entries = {}
        self.load()

    # --- file ----------------------------------------------------------------------------------

    def load(self):
        self.entries = {}
        if os.path.isfile(self.path):
            try:
                with open(self.path) as f:
                    data = json.load(f)
            except (OSError, ValueError):
                data = {}
            for item in data.get("patterns", []):
                try:
                    parse_pattern(item["pattern"])
                    self.entries[int(item["id"])] = dict(item)
                except (KeyError, ValueError):
                    continue
        return self

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        data = {"format": "pySNOW CNAP library", "version": 1,
                "patterns": [dict(v, id=k) for k, v in sorted(self.entries.items())]}
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=1, ensure_ascii=False)
        os.replace(tmp, self.path)

    # --- queries -------------------------------------------------------------------------------

    def extra(self) -> dict:
        """{pattern key: id} for `cnap_peratom(..., extra=...)`."""
        return {parse_pattern(v["pattern"]): k for k, v in self.entries.items()}

    def names(self) -> dict:
        return {k: v["name"] for k, v in self.entries.items()}

    def find(self, pattern):
        """ID of a pattern (key or string): built-in, user, or None."""
        key = parse_pattern(pattern) if isinstance(pattern, str) else tuple(pattern)
        if key in _KNOWN:
            return _KNOWN[key]
        for k, v in self.entries.items():
            if parse_pattern(v["pattern"]) == key:
                return k
        return None

    # --- changes -------------------------------------------------------------------------------

    def add(self, pattern, name: str, description: str = "", save: bool = True) -> int:
        """Name a new environment (key or string like '6[4,2,1] 6[4,2,2]'); returns its ID."""
        key = parse_pattern(pattern) if isinstance(pattern, str) else tuple(pattern)
        if not key:
            raise ValueError("Empty environment (isolated atom)")
        if key in _KNOWN:
            raise ValueError(f"{pattern_string(key)} is a built-in pattern (ID {_KNOWN[key]})")
        if not name.strip():
            raise ValueError("Give the pattern a name")
        existing = self.find(key)
        if existing is not None:
            raise ValueError(f"{pattern_string(key)} is already named '{self.entries[existing]['name']}' "
                             f"(ID {existing})")
        new_id = max([FIRST_USER_ID - 1] + list(self.entries)) + 1
        self.entries[new_id] = {"pattern": pattern_string(key), "name": name.strip(),
                                "description": description.strip(), "created": time.strftime("%Y-%m-%d")}
        if save:
            self.save()
        return new_id

    def rename(self, pid: int, name: str, description: str = None, save: bool = True):
        self.entries[pid]["name"] = name.strip()
        if description is not None:
            self.entries[pid]["description"] = description.strip()
        if save:
            self.save()

    def remove(self, pid: int, save: bool = True):
        del self.entries[pid]
        if save:
            self.save()

    def merge(self, other_path: str) -> int:
        """Add the patterns of another library file (e.g. from a colleague); returns how many were new."""
        other = CNAPLibrary(other_path)
        added = 0
        for v in other.entries.values():
            try:
                self.add(v["pattern"], v["name"], v.get("description", ""), save=False)
                added += 1
            except ValueError:
                pass
        self.save()
        return added
