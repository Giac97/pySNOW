"""Documentation of the pw.x input keys (INPUT_PW) for tooltips, the help pane and the diff of an input against the
defaults of pw.x.

Sources, in order: INPUT_PW.def or INPUT_PW.html shipped with Quantum ESPRESSO (looked for next to pw.x, in the
pySNOW environment and in common source folders), the copy of INPUT_PW.html downloaded once into
~/.cache/snow/qe_doc/, and a small built-in table of the most common keys.
"""

import glob
import html
import os
import re
import shutil
from dataclasses import dataclass, field
from typing import Optional

from snow.gui.core import pseudos

DOC_URLS = ("https://www.quantum-espresso.org/Doc/INPUT_PW.html",
            "https://gitlab.com/QEF/q-e/-/raw/develop/PW/Doc/INPUT_PW.def")


@dataclass
class KeyDoc:
    name: str
    namelist: str = ""
    type: str = ""
    default: str = ""
    status: str = ""
    options: list = field(default_factory=list)       # [(value, text)]
    description: str = ""

    def short(self, limit=420):
        text = " ".join(self.description.split())
        return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"

    def tooltip(self, limit=420):
        """Rich text: name, namelist, type, default, trimmed description and options."""
        head = f"<b>{html.escape(self.name)}</b>"
        if self.namelist:
            head += f" &nbsp;<span style='color:gray'>&amp;{html.escape(self.namelist)}</span>"
        meta = []
        if self.type:
            meta.append(html.escape(self.type))
        if self.default:
            meta.append("default: " + html.escape(" ".join(self.default.split())[:120]))
        if self.status:
            meta.append(html.escape(" ".join(self.status.split())[:120]))
        lines = [head]
        if meta:
            lines.append("<i>" + " — ".join(meta) + "</i>")
        if self.description:
            lines.append(html.escape(self.short(limit)))
        if self.options:
            opts = []
            for value, text in self.options[:10]:
                t = " ".join(text.split())
                opts.append(f"<b>{html.escape(value)}</b>" + (f": {html.escape(t[:110])}" if t else ""))
            lines.append("<br>".join(opts))
        return "<qt>" + "<br>".join(lines) + "</qt>"

    def full_html(self):
        """Complete documentation for the help pane."""
        parts = [f"<h3>{html.escape(self.name)}</h3>"]
        meta = [x for x in (f"&amp;{self.namelist}" if self.namelist else "", self.type,
                            f"default: {html.escape(' '.join(self.default.split()))}" if self.default else "",
                            html.escape(self.status)) if x]
        if meta:
            parts.append("<p><i>" + " — ".join(meta) + "</i></p>")
        if self.description:
            parts.append("<p>" + html.escape(self.description).replace("\n\n", "</p><p>").replace("\n", " ")
                         + "</p>")
        if self.options:
            parts.append("<ul>" + "".join(f"<li><b>{html.escape(v)}</b>: {html.escape(' '.join(t.split()))}</li>"
                                          for v, t in self.options) + "</ul>")
        return "".join(parts)


# --------------------------------------------------------------------------------------------
# INPUT_PW.def (helpdoc source)
# --------------------------------------------------------------------------------------------

def _block(text, start):
    """Content of the brace block opening at text[start] == '{' and the index after its closing brace."""
    depth = 0
    for i in range(start, len(text)):
        c = text[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i], i + 1
    return text[start + 1:], len(text)


def _clean(text):
    text = re.sub(r"@ref\s+", "", text)
    text = re.sub(r"@[bi]\s+", "", text)
    text = re.sub(r"@br\b", "\n", text)
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text)]
    return "\n\n".join(p for p in paragraphs if p)


def _top_blocks(body, keyword):
    """Brace blocks `keyword { ... }` at the top level of body."""
    out = []
    i, depth = 0, 0
    pattern = re.compile(rf"\b{keyword}\b[^{{\n]*\{{")
    while i < len(body):
        c = body[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
        elif depth == 0:
            m = pattern.match(body, i)
            if m and (i == 0 or not (body[i - 1].isalnum() or body[i - 1] == "_")):
                content, end = _block(body, m.end() - 1)
                out.append((m.group(0), content))
                i = end
                continue
        i += 1
    return out


def _doc_from_body(names, kind, body, namelist):
    default = next((c for _h, c in _top_blocks(body, "default")), "")
    status = next((c for _h, c in _top_blocks(body, "status")), "")
    info = [c for _h, c in _top_blocks(body, "info")]
    options = []
    for _h, opts in _top_blocks(body, "options"):
        for h, text in _top_blocks(opts, "opt"):
            m = re.search(r"-val\s+(\{[^}]*\}|'[^']*'|\S+)", h)
            value = m.group(1).strip("{}") if m else ""
            options.append((value.strip(), _clean(text)))
        info += [c for _h, c in _top_blocks(opts, "info")]
    desc = "\n\n".join(_clean(t) for t in info if t.strip())
    return {n: KeyDoc(n, namelist, kind, _clean(default), _clean(status), options, desc) for n in names}


def parse_def(text):
    """{key: KeyDoc} from an INPUT_PW.def file."""
    docs = {}
    for m in re.finditer(r"\bnamelist\s+(\w+)\s*\{", text):
        body, _ = _block(text, m.end() - 1)
        namelist = m.group(1).upper()
        for vm in re.finditer(r"(?m)^\s*(var|dimension|multidimension)\s+(\w+)([^{\n]*)\{", body):
            content, _ = _block(body, vm.end() - 1)
            kind = re.search(r"-type\s+(\w+)", vm.group(3))
            for k, d in _doc_from_body([vm.group(2)], kind.group(1) if kind else "", content, namelist).items():
                docs.setdefault(k, d)
        for gm in re.finditer(r"(?m)^\s*vargroup\s+-type\s+(\w+)\s*\{", body):
            content, _ = _block(body, gm.end() - 1)
            names = re.findall(r"(?m)^\s*var\s+(\w+)\s*$", content)
            for k, d in _doc_from_body(names, gm.group(1), content, namelist).items():
                docs.setdefault(k, d)
    return docs


# --------------------------------------------------------------------------------------------
# INPUT_PW.html (helpdoc output, as on the QE website)
# --------------------------------------------------------------------------------------------

def _html_text(fragment):
    fragment = re.sub(r"<br\s*/?>", "\n", fragment, flags=re.I)
    return html.unescape(re.sub(r"<[^>]+>", "", fragment))


def parse_html(text):
    """{key: KeyDoc} from an INPUT_PW.html file."""
    headers = [(m.start(), m.group(1).upper()) for m in
               re.finditer(r"Namelist:\s*<span class=\"namelist\">.*?&amp;</span>(\w+)", text)]
    cards = [m.start() for m in re.finditer(r"Card:\s*<span class=\"card\">", text)]
    first_card = cards[0] if cards else len(text)
    rows = list(re.finditer(r"<th[^>]*>((?:(?!</?th\b).)*?)</th>\s*<td[^>]*>\s*(REAL|INTEGER|CHARACTER|LOGICAL)\b[^<]*</td>", text,
                            re.S))
    docs = {}
    for k, m in enumerate(rows):
        if m.start() > first_card:
            break
        start = m.end()
        end = text.find("</table>", start)
        end = end if end > 0 else len(text)
        if k + 1 < len(rows):
            end = min(end, rows[k + 1].start())
        segment = text[start:end]
        th = m.group(1)
        names = [n for n in re.findall(r'<a name="([^"]+)"></a>', th) if not re.fullmatch(r"id\d+", n)]
        before = text[max(0, m.start() - 600):m.start()]
        if not names:                         # anchors just before the <table> of this key
            runs = re.findall(r'((?:<a name="[^"]+"></a>)+)\s*<table[^>]*>\s*<tr>\s*$', before)
            names = [n for n in re.findall(r'<a name="([^"]+)"></a>', runs[-1] if runs else "")
                     if not re.fullmatch(r"id\d+", n)]
        if not names:
            label = _html_text(th).strip()
            names = [re.split(r"[\s(,]", label)[0]] if label else []
        namelist = ""
        for pos, name in headers:
            if pos < m.start():
                namelist = name
        fields = dict((k.strip(":").lower(), _html_text(v).strip())
                      for k, v in re.findall(r"<i>([^<]+)</i></td>\s*<td[^>]*>(.*?)</td>", segment, re.S))
        options = []
        for value, desc in re.findall(r"<dt><tt>(.*?)</tt></dt>\s*<dd>(.*?)</dd>", segment, re.S):
            options.append((_html_text(value).strip().rstrip(":").strip(), _clean(_html_text(desc))))
        pres = re.findall(r"<pre[^>]*>(.*?)</pre>", re.sub(r"<dd>.*?</dd>", "", segment, flags=re.S), re.S)
        desc = "\n\n".join(_clean(_html_text(p)) for p in pres if _html_text(p).strip())
        for name in names:
            docs.setdefault(name, KeyDoc(name, namelist, m.group(2), fields.get("default", ""),
                                         fields.get("status", ""), options, desc))
    return docs


# --------------------------------------------------------------------------------------------
# Built-in fallback
# --------------------------------------------------------------------------------------------

_BUILTIN = {
    # key: (namelist, type, default, description)
    "calculation": ("CONTROL", "CHARACTER", "'scf'", "Task: 'scf', 'nscf', 'bands', 'relax', 'md', 'vc-relax', "
                    "'vc-md' (vc = variable cell)."),
    "prefix": ("CONTROL", "CHARACTER", "'pwscf'", "Prepended to input/output filenames: prefix.wfc, prefix.save…"),
    "outdir": ("CONTROL", "CHARACTER", "value of ESPRESSO_TMPDIR, or './'", "Directory of the temporary files and "
               "of the restart data (prefix.save)."),
    "pseudo_dir": ("CONTROL", "CHARACTER", "$ESPRESSO_PSEUDO or ~/espresso/pseudo/", "Directory containing the "
                   "pseudopotential files."),
    "restart_mode": ("CONTROL", "CHARACTER", "'from_scratch'", "'from_scratch': new calculation. 'restart': "
                     "continue an interrupted calculation (same outdir and prefix; only after a clean stop with "
                     "max_seconds or a prefix.EXIT file)."),
    "verbosity": ("CONTROL", "CHARACTER", "'low'", "'high' prints more (e.g. eigenvalues for many k-points)."),
    "tprnfor": ("CONTROL", "LOGICAL", "depends on calculation", "Calculate the forces."),
    "tstress": ("CONTROL", "LOGICAL", ".false. (.true. for vc-md/vc-relax)", "Calculate the stress."),
    "nstep": ("CONTROL", "INTEGER", "1 (scf, nscf, bands); 50 otherwise", "Number of molecular-dynamics or "
              "structural optimization steps."),
    "etot_conv_thr": ("CONTROL", "REAL", "1.0D-4", "Convergence threshold on the total energy (Ry) of ionic "
                      "minimization."),
    "forc_conv_thr": ("CONTROL", "REAL", "1.0D-3", "Convergence threshold on the forces (Ry/Bohr) of ionic "
                      "minimization."),
    "max_seconds": ("CONTROL", "REAL", "1.D+7", "Jobs stop cleanly after max_seconds CPU time (restart files are "
                    "written)."),
    "disk_io": ("CONTROL", "CHARACTER", "'low' (scf), 'medium' otherwise", "Amount of disk I/O."),
    "tefield": ("CONTROL", "LOGICAL", ".FALSE.", "Add a saw-like potential simulating an electric field (edir, "
                "emaxpos, eopreg, eamp)."),
    "dipfield": ("CONTROL", "LOGICAL", ".FALSE.", "With tefield: dipole correction of slabs (Bengtsson)."),
    "ibrav": ("SYSTEM", "INTEGER", "", "Bravais-lattice index (0: free lattice from CELL_PARAMETERS)."),
    "nat": ("SYSTEM", "INTEGER", "", "Number of atoms in the unit cell."),
    "ntyp": ("SYSTEM", "INTEGER", "", "Number of types of atoms in the unit cell."),
    "ecutwfc": ("SYSTEM", "REAL", "", "Kinetic energy cutoff (Ry) for wavefunctions."),
    "ecutrho": ("SYSTEM", "REAL", "4 * ecutwfc", "Kinetic energy cutoff (Ry) for charge density and potential: "
                "8-12 × ecutwfc for ultrasoft potentials, often 4× for PAW (test it)."),
    "nbnd": ("SYSTEM", "INTEGER", "insulators: nelec/2; metals: 20% more (minimum 4 more)", "Number of electronic "
             "states (bands) to be calculated."),
    "tot_charge": ("SYSTEM", "REAL", "0.0", "Total charge of the system."),
    "occupations": ("SYSTEM", "CHARACTER", "", "'smearing' (metals), 'tetrahedra', 'tetrahedra_opt', 'fixed' "
                    "(insulators with a gap), 'from_input'."),
    "smearing": ("SYSTEM", "CHARACTER", "'gaussian'", "'gaussian', 'methfessel-paxton' (m-p), 'marzari-vanderbilt' "
                 "(mv, cold smearing), 'fermi-dirac' (fd)."),
    "degauss": ("SYSTEM", "REAL", "0.D0", "Gaussian spreading (Ry) for Brillouin-zone integration in metals."),
    "nspin": ("SYSTEM", "INTEGER", "1", "1: non-polarized; 2: spin-polarized (LSDA), with starting_magnetization."),
    "starting_magnetization": ("SYSTEM", "REAL", "0", "Starting spin polarization on atomic type i (-1 to 1, or the "
                               "moment for QE ≥ 7.3)."),
    "noncolin": ("SYSTEM", "LOGICAL", ".false.", "Non-collinear magnetism (spinors)."),
    "lspinorb": ("SYSTEM", "LOGICAL", ".false.", "Spin-orbit coupling: fully relativistic pseudopotentials."),
    "input_dft": ("SYSTEM", "CHARACTER", "read from pseudopotential files", "Exchange-correlation functional: "
                  "overrides the one of the pseudopotentials (e.g. 'rvv10', 'pbe0')."),
    "vdw_corr": ("SYSTEM", "CHARACTER", "'none'", "Van der Waals correction: 'grimme-d2', 'grimme-d3' (dft-d3), "
                 "'ts', 'mbd', 'xdm'."),
    "assume_isolated": ("SYSTEM", "CHARACTER", "'none'", "Isolated systems: 'makov-payne', 'martyna-tuckerman' (mt), "
                        "'esm', '2D'."),
    "edir": ("SYSTEM", "INTEGER", "", "Direction of the electric field / dipole correction (1, 2, 3 = a, b, c)."),
    "emaxpos": ("SYSTEM", "REAL", "0.5D0", "Position of the maximum of the saw-like potential (crystal units), in "
                "the vacuum."),
    "eopreg": ("SYSTEM", "REAL", "0.1D0", "Zone in the unit cell where the saw-like potential decreases (crystal "
               "units), in the vacuum."),
    "eamp": ("SYSTEM", "REAL", "0.001 a.u.", "Amplitude of the electric field (0 with dipfield for the dipole "
             "correction alone)."),
    "nosym": ("SYSTEM", "LOGICAL", ".FALSE.", "If .TRUE. symmetry is not used: the full k-point grid is computed "
              "(only time reversal halves it)."),
    "noinv": ("SYSTEM", "LOGICAL", ".FALSE.", "If .TRUE. disable the use of time reversal (k ≡ -k) to reduce the "
              "k-points."),
    "conv_thr": ("ELECTRONS", "REAL", "1.D-6", "Convergence threshold for self-consistency (estimated energy "
                 "error, Ry)."),
    "electron_maxstep": ("ELECTRONS", "INTEGER", "100", "Maximum number of iterations in a scf step."),
    "mixing_beta": ("ELECTRONS", "REAL", "0.7D0", "Mixing factor for self-consistency (lower for metals, surfaces, "
                    "magnetic systems)."),
    "mixing_mode": ("ELECTRONS", "CHARACTER", "'plain'", "'plain', 'TF' (homogeneous Thomas-Fermi screening), "
                    "'local-TF' (inhomogeneous systems: surfaces, clusters)."),
    "diagonalization": ("ELECTRONS", "CHARACTER", "'david'", "'david', 'cg', 'ppcg', 'paro', 'rmm-davidson'."),
    "startingwfc": ("ELECTRONS", "CHARACTER", "'atomic+random'", "'atomic', 'atomic+random', 'random' or 'file' "
                    "(read from the restart data of outdir/prefix)."),
    "startingpot": ("ELECTRONS", "CHARACTER", "'atomic'", "'atomic' (superposition of atomic charges) or 'file' "
                    "(charge density of outdir/prefix.save)."),
    "ion_dynamics": ("IONS", "CHARACTER", "'bfgs' (relax), 'verlet' (md)", "Ionic dynamics."),
    "cell_dynamics": ("CELL", "CHARACTER", "'bfgs' (vc-relax)", "Cell dynamics."),
    "press": ("CELL", "REAL", "0.D0", "Target pressure (kbar)."),
    "press_conv_thr": ("CELL", "REAL", "0.5D0", "Convergence threshold on the pressure (kbar)."),
    "cell_dofree": ("CELL", "CHARACTER", "'all'", "Which cell parameters move ('2Dxy' for slabs, 'ibrav', …)."),
}


def builtin_docs():
    return {k: KeyDoc(k, nl, t, d, "", [], desc) for k, (nl, t, d, desc) in _BUILTIN.items()}


# --------------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------------

def cache_dir():
    return pseudos.cache_dir("qe_doc")


def candidate_files(extra=()):
    """Paths of INPUT_PW.def/.html that may document pw.x, best first."""
    names = ("INPUT_PW.def", "INPUT_PW.html")
    dirs = [d for d in extra if d]
    if os.environ.get("QE_DOC_DIR"):
        dirs.append(os.environ["QE_DOC_DIR"])
    pw = shutil.which("pw.x")
    for exe in [pw] if pw else []:
        for base in {os.path.dirname(exe), os.path.dirname(os.path.realpath(exe))}:
            root = os.path.dirname(base)
            dirs += [os.path.join(root, "PW", "Doc"), os.path.join(root, "Doc"), os.path.join(root, "doc"),
                     os.path.join(root, "share", "doc", "qe"), os.path.join(root, "share", "qe", "Doc"),
                     os.path.join(root, "share", "GUI", "PWgui", "doc")]
    for env in (os.path.expanduser("~/.local/share/pySNOW/env"), os.environ.get("CONDA_PREFIX", "")):
        if env:
            dirs += [os.path.join(env, "share", "doc", "qe"), os.path.join(env, "share", "qe", "Doc"),
                     os.path.join(env, "share", "GUI", "PWgui", "doc")]
    home = os.path.expanduser("~")
    for pattern in ("*/PW/Doc", "*/*/PW/Doc", "*/*/*/PW/Doc", "*/q-e*/PW/Doc", "*/*/q-e*/PW/Doc"):
        dirs += sorted(glob.glob(os.path.join(home, pattern)))[:5]
    dirs.append(cache_dir())
    out = []
    for d in dict.fromkeys(dirs):
        for n in names:
            p = os.path.join(d, n)
            if os.path.isfile(p) and os.path.getsize(p) > 20000 and p not in out:   # skip empty placeholders
                out.append(p)
    return out


_LOADED = {}


def parse_file(path):
    with open(path, errors="replace") as f:
        text = f.read()
    return parse_html(text) if path.lower().endswith((".html", ".htm")) else parse_def(text)


def load(extra=(), reload=False):
    """(docs {key: KeyDoc}, source description). The built-in table fills the keys the file lacks."""
    if _LOADED and not reload:
        return _LOADED["docs"], _LOADED["source"]
    docs, source = {}, "built-in summary of the most common keys"
    for path in candidate_files(extra):
        try:
            parsed = parse_file(path)
        except (OSError, ValueError):
            continue
        if len(parsed) > 50:
            docs, source = parsed, path
            break
    for k, d in builtin_docs().items():
        docs.setdefault(k, d)
    _LOADED.update(docs=docs, source=source)
    return docs, source


def have_full_doc():
    return load()[1] != "built-in summary of the most common keys"


def download(timeout=30.0):
    """Download INPUT_PW.html (or .def) into the cache; returns its path (raises on failure)."""
    last = None
    for url in DOC_URLS:
        try:
            data = pseudos._get(url, timeout)
        except Exception as err:      # network errors: try the next source
            last = err
            continue
        path = os.path.join(cache_dir(), os.path.basename(url))
        text = data.decode(errors="replace")
        parsed = parse_html(text) if path.endswith(".html") else parse_def(text)
        if len(parsed) < 50:
            last = ValueError(f"{url} is not the pw.x input documentation")
            continue
        with open(path, "w") as f:
            f.write(text)
        _LOADED.clear()
        return path
    raise last or OSError("no documentation source")


def lookup(name) -> Optional[KeyDoc]:
    """Documentation of a key (indices such as starting_magnetization(1) are ignored)."""
    key = re.sub(r"\(.*$", "", str(name)).strip()
    docs, _ = load()
    return docs.get(key) or docs.get(key.lower()) or next((d for k, d in docs.items() if k.lower() == key.lower()),
                                                          None)


# --------------------------------------------------------------------------------------------
# Defaults and diffs of inputs
# --------------------------------------------------------------------------------------------

def parse_value(text):
    """Python value of a Fortran namelist value ('.true.', 1.d-8, 'scf'), or None if not a single literal."""
    t = str(text).strip().rstrip(",").strip()
    if not t:
        return None
    low = t.lower()
    if low in (".true.", "t", ".t.", "true"):
        return True
    if low in (".false.", "f", ".f.", "false"):
        return False
    if (t[0] == t[-1] and t[0] in "'\"") and len(t) >= 2:
        return t[1:-1].strip()
    try:
        return int(t)
    except ValueError:
        pass
    try:
        return float(low.replace("d", "e"))
    except ValueError:
        return None


def default_value(name):
    """pw.x default of a key as a Python value, or None when it depends on other keys or is not documented."""
    doc = lookup(name)
    if doc is None or not doc.default:
        return None
    text = doc.default.strip()
    first = text.split()[0] if text.split() else ""
    value = parse_value(first if len(text.split()) > 1 and first.startswith("'") else text)
    if value is None and first:
        value = parse_value(first.rstrip(".,;"))
        if value is not None and len(text.split()) > 2:      # e.g. "0.D0 for ... otherwise ..."
            return None
    return value


def same_value(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return bool(a) == bool(b) and isinstance(a, bool) == isinstance(b, bool)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-12 + 1e-9 * max(abs(a), abs(b))
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return False


_LINE = re.compile(r"^\s*([A-Za-z_][\w]*(?:\([^)]*\))?)\s*=\s*(.+?)\s*,?\s*(?:!.*)?$")


def namelist_entries(text):
    """{(namelist, key): value text} of the namelists of a pw.x input, and the card lines [(card, line)]."""
    entries, cards = {}, []
    namelist, card = None, None
    for raw in text.splitlines():
        line = raw.split("!")[0].rstrip() if not raw.strip().startswith("!") else ""
        s = line.strip()
        if not s:
            continue
        if s.startswith("&"):
            namelist, card = s[1:].upper(), None
            continue
        if s == "/" and namelist:
            namelist = None
            continue
        if namelist:
            for part in re.split(r",(?=\s*[A-Za-z_]\w*(?:\([^)]*\))?\s*=)", s):
                m = _LINE.match(part)
                if m:
                    entries[(namelist, m.group(1).lower().replace(" ", ""))] = m.group(2).strip()
            continue
        head = s.split()[0].upper()
        if re.fullmatch(r"[A-Z_]{4,}", head) and head in {"ATOMIC_SPECIES", "ATOMIC_POSITIONS", "K_POINTS",
                                                           "CELL_PARAMETERS", "HUBBARD", "OCCUPATIONS",
                                                           "CONSTRAINTS", "ATOMIC_VELOCITIES", "ATOMIC_FORCES",
                                                           "ADDITIONAL_K_POINTS", "SOLVENTS", "TOTAL_CHARGE"}:
            card = head
        cards.append((card or "", " ".join(s.split())))
    return entries, cards


def line_status(text, reference=None):
    """Status of every line of a pw.x input for the diff view: list of (status, note) per line, status one of
    'default' (equal to the pw.x default), 'changed' (differs from the default), 'required', 'new' or 'modified'
    (against `reference`, another input) or ''. Also returns the reference entries missing from text."""
    ref_entries, ref_cards = namelist_entries(reference) if reference else ({}, [])
    ref_card_lines = {line for _c, line in ref_cards}
    out = []
    namelist = None
    seen = set()
    for raw in text.splitlines():
        s = raw.split("!")[0].strip()
        status, note = "", ""
        if s.startswith("&"):
            namelist = s[1:].upper()
        elif s == "/":
            namelist = None
        elif namelist and "=" in s:
            m = _LINE.match(s)
            if m:
                key = m.group(1).lower().replace(" ", "")
                seen.add((namelist, key))
                value = parse_value(m.group(2))
                if reference is not None:
                    old = ref_entries.get((namelist, key))
                    if old is None:
                        status, note = "new", "not in the reference input"
                    elif not same_value(parse_value(old), value) and old.strip() != m.group(2).strip():
                        status, note = "modified", f"reference: {old}"
                else:
                    default = default_value(key)
                    doc = lookup(key)
                    if default is not None and value is not None and same_value(default, value):
                        status, note = "default", f"pw.x default ({doc.default if doc else default})"
                    elif doc is not None and not doc.default and "REQUIRED" in (doc.status or "").upper():
                        status, note = "required", "required"
                    elif doc is not None and doc.default:
                        status, note = "changed", f"pw.x default: {' '.join(doc.default.split())[:80]}"
                    elif doc is not None:
                        status, note = "changed", ""
        elif reference is not None and s and not namelist:
            if " ".join(s.split()) not in ref_card_lines:
                status, note = "new", "not in the reference input"
        out.append((status, note))
    missing = []
    if reference is not None:
        missing = [f"&{nl} {k} = {v}" for (nl, k), v in ref_entries.items() if (nl, k) not in seen]
        lines = {" ".join(r.split("!")[0].split()) for r in text.splitlines()}
        missing += [line for _c, line in ref_cards if line not in lines]
    return out, missing
