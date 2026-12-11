"""Live monitoring of Quantum ESPRESSO runs (single pw.x runs and every step of the multi-step workflows/tasks).

The outputs are read incrementally (only the bytes added since the last call, see `Tail`) by small line parsers:

* `PwLive`      pw.x: SCF accuracy per iteration (with conv_thr), energy, max force (with forc_conv_thr), pressure
                and volume per ionic step, SCF iterations per ionic step, k-point progress of nscf/bands runs;
* `PhLive`      ph.x: q-points, irreducible representations and the |ddv_scf|² convergence of each of them;
* `HpLive`      hp.x: perturbed atoms, q-points and the χ residue per iteration;
* `StageLive`   pp.x, projwfc.x and the other post-processing codes: simple stages.

Each parser gives the plots of its run, a progress fraction, an estimate of the remaining time (from the timing of
the iterations, the observed convergence rate of the SCF accuracy, the trend of the forces, the k-point rate) and
warnings with a suggestion (SCF not converging, negative rho, BFGS resets, S matrix not positive definite, too few
bands, memory, MPI crashes...).

`QEMonitor` follows a run directory: a single output, or the steps of a workflow_config.json / scan_config.json
run (current step from workflow.log / scan.log), and returns the progress dict of the live panel
(see snow.gui.app.lammps_live.StageProgress): stages, plots, history (plots of every step), warnings,
fraction, eta.
"""

import json
import math
import os
import re
import time

from snow.electronic.workflow import read_text as _read
from snow.gui.core.qe_output import BOHR, RY, RY_BOHR

CHUNK = 2 << 20                # bytes parsed per call at most (a large output is read over a few ticks, ~0.2 s each)
MAX_POINTS = 1500              # points per plotted series
STAGNATION = 8                 # SCF iterations without a new minimum of the accuracy before a warning

_FLOAT = r"[-+]?\d*\.?\d+(?:[eEdD][-+]?\d+)?"
_NUM = re.compile(_FLOAT)


def _num(text, default=None):
    m = _NUM.search(text)
    if not m:
        return default
    try:
        return float(m.group(0).replace("d", "e").replace("D", "e"))
    except ValueError:
        return default


def duration(seconds):
    """Human readable duration."""
    seconds = int(round(max(0.0, seconds)))
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 3600:
        return f"{seconds // 60} min {seconds % 60:02d} s"
    return f"{seconds // 3600} h {seconds % 3600 // 60:02d} min"


def _qe_time(text):
    """Seconds from a QE clock like '1h 2m', '3m12.45s', '0.66s'."""
    total = 0.0
    for value, unit in re.findall(r"([\d.]+)\s*([hms])", text):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def _thin(xs, ys):
    if len(xs) <= MAX_POINTS:
        return list(xs), list(ys)
    step = len(xs) / MAX_POINTS
    idx = sorted({int(k * step) for k in range(MAX_POINTS)} | {len(xs) - 1})
    return [xs[i] for i in idx], [ys[i] for i in idx]


def _plot(title, x, y, ylabel, xlabel="iteration", logy=False, target=None, kind="line", target_label=None):
    x, y = _thin(x, y)
    return {"title": title, "x": x, "y": y, "ylabel": ylabel, "xlabel": xlabel, "logy": logy, "target": target,
            "kind": kind, "target_label": target_label}


def _loglinear_steps(values, target, window=5, min_points=3):
    """Iterations still needed for `values` (positive, decreasing on average) to go below `target`, from a fit of
    log10(value) over the last `window` points; None if they do not decrease."""
    pts = [(k, math.log10(v)) for k, v in enumerate(values) if v and v > 0][-window:]
    if len(pts) < min_points or not target or target <= 0:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return None
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx
    if slope > -0.02:
        return None
    last = pts[-1][1]
    goal = math.log10(target)
    if last <= goal:
        return 1
    return max(1, int(math.ceil((goal - last) / slope)))


def _median(values):
    values = sorted(values)
    if not values:
        return None
    n = len(values)
    return values[n // 2] if n % 2 else 0.5 * (values[n // 2 - 1] + values[n // 2])


class Tail:
    """New complete lines of a growing file (remembers the offset; starts again if the file is rewritten)."""

    def __init__(self, path):
        self.path = path
        self.offset = 0
        self._rest = ""
        self._ident = None

    def read(self):
        """(new lines, reset): reset is True when the file was replaced or truncated (parse it again)."""
        try:
            st = os.stat(self.path)
        except OSError:
            return [], False
        ident = (st.st_dev, st.st_ino)
        reset = self._ident is not None and (ident != self._ident or st.st_size < self.offset)
        if reset:
            self.offset, self._rest = 0, ""
        self._ident = ident
        if st.st_size == self.offset:
            return [], reset
        try:
            with open(self.path, "rb") as f:
                f.seek(self.offset)
                data = f.read(CHUNK)
        except OSError:
            return [], reset
        self.offset += len(data)
        lines = (self._rest + data.decode("utf-8", "replace")).split("\n")
        self._rest = lines.pop()
        return lines, reset

    @property
    def pending(self):
        try:
            return os.path.getsize(self.path) > self.offset
        except OSError:
            return False


# --------------------------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------------------------

_CRASH = [
    (re.compile(r"out of memory|cannot allocate memory|allocation failed|error allocating|oom-kill|"
                r"insufficient virtual memory|std::bad_alloc", re.I),
     "memory", "error", "Out of memory",
     "Use fewer MPI processes per node (or more nodes), a smaller cutoff or fewer k-points per pool "
     "(-nk), or reduce the system size; check the 'Estimated max dynamical RAM' line of the output."),
    (re.compile(r"segmentation fault|SIGSEGV|Program received signal|forrtl: severe|Backtrace for this error|"
                r"BAD TERMINATION|killed by signal|signal 9 \(Killed\)|^Killed$", re.I),
     "crash", "error", "The program crashed",
     "Often a memory problem (fewer processes, smaller cutoff) or a broken installation/library mismatch; "
     "check the console for the first error."),
    (re.compile(r"MPI_ABORT|prterun has exited|mpirun noticed|mpirun has exited|exited on signal|"
                r"PMPI_\w+.*failed|Fatal error in MPI", re.I),
     "mpi", "error", "MPI error: the parallel run stopped",
     "Check the error message above it in the output; with a code error (%%% block) fix the input, "
     "otherwise try fewer processes."),
]

# lower-case words of the messages above: the chunk is searched for them first (fast substring search)
_CRASH_WORDS = ("memory", "alloc", "oom-kill", "bad_alloc", "segmentation", "sigsegv", "received signal", "forrtl",
                "backtrace", "bad termination", "killed", "mpi_abort", "prterun", "mpirun", "exited on signal",
                "pmpi_", "fatal error in mpi")

_ERROR_HINTS = [
    (r"S matrix not positive definite|cholesky|cdiaghg|rdiaghg|problems computing",
     "S matrix not positive definite / diagonalization failed",
     "Check the structure (overlapping atoms), try diagonalization='cg' or 'ppcg', a different "
     "startingwfc, or a pseudopotential set with less overlapping projectors."),
    (r"charge is wrong", "Integrated charge is wrong",
     "Use smearing (occupations='smearing') for metals, more bands (nbnd), or check tot_charge and the "
     "number of electrons."),
    (r"too few bands|cannot bracket Ef|nbnd too small|bands are not enough",
     "Too few bands",
     "Increase nbnd (at least occupied + 20 % for metals and with smearing)."),
    (r"convergence NOT achieved", "SCF not converged",
     "Lower mixing_beta (e.g. 0.1–0.3), mixing_mode='local-TF' for slabs and inhomogeneous systems, more "
     "smearing (degauss) for metals, larger mixing_ndim, or more electron_maxstep."),
    (r"history already reset|bfgs failed|trust radius.*too small",
     "BFGS failed",
     "The forces may be inconsistent with the energy: tighten conv_thr, increase ecutwfc/ecutrho, or "
     "restart from the last structure; for a flat landscape loosen forc_conv_thr."),
    (r"wrong atomic coordinates|atoms .* overlap|too close", "Atoms too close",
     "Check the structure: two atoms are (almost) on top of each other."),
    (r"zero atomic wavefunctions|no atomic wavefunctions", "No atomic wavefunctions in the pseudopotentials",
     "projwfc.x and the Hubbard projectors need pseudopotentials with atomic wavefunctions (PP_PSWFC): use e.g. "
     "pslibrary or SSSP files instead of ONCV/SG15 ones."),
    (r"pseudo|UPF", "Pseudopotential problem",
     "Check pseudo_dir and the pseudopotential files (and that they match the functional)."),
]


class _Live:
    """Common state of the parsers: start time, wall/cpu time at the end, crash and error messages, warnings."""

    program = ""

    def __init__(self, input_text=""):
        self.input_text = input_text or ""
        self.reset()

    def reset(self):
        self.start = None             # epoch of 'starts on'
        self.cpu = None               # last 'cpu time' seen (s)
        self.wall_total = None        # WALL time at the end (s)
        self.cpu_total = None
        self.done = False
        self.error = ""
        self.warnings = {}            # key -> {level, title, text, hint, count}
        self._err_block = None
        self.lines = 0
        self.last_seen = None         # wall clock of the last parsed line (live runs)

    # --- warnings -----------------------------------------------------------------------------

    def warn(self, key, level, title, text="", hint=""):
        w = self.warnings.get(key)
        if w is None:
            self.warnings[key] = {"level": level, "title": title, "text": text, "hint": hint, "count": 1,
                                  "key": key}
        else:
            w["count"] += 1
            w.update({k: v for k, v in (("text", text), ("hint", hint)) if v})
            if level == "error":
                w["level"] = "error"

    def drop(self, key):
        self.warnings.pop(key, None)

    def warning_list(self):
        order = {"error": 0, "warning": 1, "info": 2}
        # the code's own error message first (MPI/crash messages usually follow from it)
        return sorted(self.warnings.values(), key=lambda w: (order.get(w["level"], 3), w.get("key") != "qe-error",
                                                             w.get("key") in ("mpi", "crash")))

    # --- lines --------------------------------------------------------------------------------

    def feed(self, lines):
        if lines:                    # crash messages: substring search over the whole chunk, then regex per line
            original = "\n".join(lines)
            chunk = original.lower()
            if len(chunk) != len(original):
                original = chunk
            seen = set()
            for word in _CRASH_WORDS:
                i = chunk.find(word)
                while i >= 0:
                    start = chunk.rfind("\n", 0, i) + 1
                    end = chunk.find("\n", i)
                    end = len(chunk) if end < 0 else end
                    if start not in seen:
                        seen.add(start)
                        text = original[start:end].strip()
                        for pattern, key, level, title, hint in _CRASH:
                            if pattern.search(text):
                                self.warn(key, level, title, text[:200], hint)
                                break
                    i = chunk.find(word, end)
        for line in lines:
            self.lines += 1
            s = line.strip()
            if self._err_block is not None:
                if s.startswith("%%%%"):
                    self._error_block(" ".join(self._err_block))
                    self._err_block = None
                elif s:
                    self._err_block.append(s)
                continue
            if not s:
                self.blank()
                continue
            if s.startswith("%%%%"):
                self._err_block = []
                continue
            if self._common(s):
                continue
            self.line(s)
        if lines:
            self.last_seen = time.time()

    def blank(self):
        pass

    def line(self, s):
        pass

    def _common(self, s):
        if "starts on" in s and s.startswith("Program"):
            m = re.search(r"starts on\s+(\d+\w{3}\d{4})\s+at\s+([\d: ]+)", s)
            if m:
                try:
                    self.start = time.mktime(time.strptime(f"{m.group(1)} {m.group(2).replace(' ', '')}",
                                                           "%d%b%Y %H:%M:%S"))
                except ValueError:
                    pass
            return True
        if s.endswith("WALL") and "CPU" in s and ":" in s and s.split(":", 1)[0].strip().isupper():
            cpu, wall = s.split(":", 1)[1].rsplit("CPU", 1)
            self.cpu_total, self.wall_total = _qe_time(cpu), _qe_time(wall)
            return True
        if s.startswith("JOB DONE"):
            self.done = True
            return True
        return False

    def _error_block(self, text):
        self.error = text
        title, hint = "Error", "See the message in the output."
        for pattern, t, h in _ERROR_HINTS:
            if re.search(pattern, text, re.I):
                title, hint = t, h
                break
        self.warn("qe-error", "error", f"{self.program} stopped: {title}", text[:300], hint)

    # --- timing -------------------------------------------------------------------------------

    def wall_ratio(self):
        """Wall seconds per CPU second printed by the code (1 when unknown)."""
        if self.wall_total and self.cpu_total:
            ratio = self.wall_total / self.cpu_total
        elif self.start and self.cpu and self.cpu > 5 and not self.done:
            ratio = (time.time() - self.start) / self.cpu
        else:
            return 1.0
        return ratio if 0.5 <= ratio <= 4.0 else 1.0       # outside: a clock mismatch or an old output

    def elapsed(self):
        """Wall seconds of the run so far (or in total when finished)."""
        if self.wall_total:
            return self.wall_total
        if self.start:
            wall = max(0.0, (self.last_seen or time.time()) - self.start)
            # a start time far older than the CPU time reported: an old output being reread (or a clock
            # mismatch), not a run in progress, so the wall clock says nothing about its speed
            if self.cpu is None or wall <= 20.0 * self.cpu + 600.0:
                return wall
        return (self.cpu or 0.0)

    def detail(self):
        return ""

    def plots(self):
        return []

    def fraction(self):
        return None

    def eta(self):
        """(seconds left or None, note)."""
        return None, ""

    def summary(self):
        eta, note = self.eta()
        return {"detail": self.detail(), "plots": self.plots(), "fraction": self.fraction(), "eta": eta,
                "eta_note": note, "warnings": self.warning_list()}

    def input_value(self, key, cast=float, default=None):
        m = re.search(rf"(?im)^[^!\n]*\b{key}\s*=\s*([^,\n/]+)", self.input_text)
        if not m:
            return default
        value = m.group(1).strip().strip("'\"")
        try:
            return cast(value.replace("d", "e").replace("D", "e")) if cast is float else cast(value)
        except ValueError:
            return default


class PwLive(_Live):
    program = "pw.x"

    def reset(self):
        super().reset()
        calc = (self.input_value("calculation", str, "scf") or "scf").lower()
        self.calculation = calc
        self.conv_thr = self.input_value("conv_thr")            # Ry
        self.forc_thr = self.input_value("forc_conv_thr")       # Ry/Bohr
        self.press_thr = self.input_value("press_conv_thr", default=0.5)
        self.nstep = self.input_value("nstep", lambda v: int(float(v)))
        self.maxstep = self.input_value("electron_maxstep", lambda v: int(float(v)), 100)
        self.beta = self.input_value("mixing_beta")
        self.mixing_mode = (self.input_value("mixing_mode", str, "") or "").lower()
        occupations = (self.input_value("occupations", str, "") or "").lower()
        self.smearing = occupations == "smearing" or None
        self.nks = None
        self.nbnd = None
        self.nelec = None
        self.nscf = calc in ("nscf", "bands")
        self.bfgs = self.md = self.vc = False
        self.ionic = []               # {energy (eV), n_scf, max_force (eV/Å), pressure, volume, cpu, conv_thr}
        self.scf = []                 # current SCF: [iteration, accuracy (Ry), cpu (s), energy (Ry)]
        self.scf_done = []            # previous SCF cycles (lists like self.scf) with their convergence
        self.kpts = []                # (k, cpu) of nscf/bands runs
        self.nk_total = None
        self.volume = None            # Å³
        self.temperature = []
        self._forces = None
        self._after_bang = False
        self._iter_cpu = None
        self.relax_done = False
        self.neg_rho = 0.0
        self.unconverged_bands = 0
        self.resets = 0
        self.stopped = ""             # 'max steps' etc.

    # --- parsing ------------------------------------------------------------------------------

    def blank(self):
        pass

    def line(self, s):
        if self._forces is not None:
            if s.startswith("atom") and "force =" in s:
                parts = s.split("=")[1].split()
                try:
                    f = math.sqrt(sum(float(v) ** 2 for v in parts[:3]))
                except ValueError:
                    f = 0.0
                self._forces = max(self._forces, f)
                return
            if self.ionic and self.ionic[-1].get("max_force") is None:
                self.ionic[-1]["max_force"] = self._forces * RY_BOHR
            self._forces = None
        c = s[0]
        if c == "i":
            if s.startswith("iteration #"):
                it = int(_num(s[11:], 0) or 0)
                if it == 1 and self.scf:
                    self._close_scf(None)
                self.scf.append([it, None, None, None])
                self._after_bang = False
                m = re.search(r"beta=\s*(" + _FLOAT + ")", s)
                if m:
                    self.beta = float(m.group(1))
        elif c == "t":
            if s.startswith("total cpu time spent up to now is"):
                self.cpu = _num(s[33:])
                if self.kpts and self.kpts[-1][1] is None:
                    self.kpts[-1] = (self.kpts[-1][0], self.cpu)
                elif self.scf and self.scf[-1][2] is None and self.scf[-1][1] is None:
                    self.scf[-1][2] = self.cpu
            elif s.startswith("total energy") and "=" in s and not s.startswith("total energy is"):
                if self.scf and self.scf[-1][1] is None:
                    self.scf[-1][3] = _num(s.split("=")[1])
            elif s.startswith("total magnetization"):
                pass
            elif s.startswith("total   stress") or s.startswith("total stress"):
                m = re.search(r"P=\s*(" + _FLOAT + ")", s)
                if m and self.ionic:
                    self.ionic[-1]["pressure"] = float(m.group(1))
                self.vc = self.vc or self.calculation.startswith("vc")
            elif s.startswith("temperature") and "=" in s:
                value = _num(s.split("=")[1])
                if value is not None:
                    self.temperature.append(value)
        elif c == "e":
            if s.startswith("estimated scf accuracy"):
                acc = _num(s.split("<")[-1])
                if self._after_bang and self.scf_done:
                    self.scf_done[-1]["acc"].append(acc)
                elif self.scf:
                    self.scf[-1][1] = acc
                    self._check_scf()
        elif c == "!":
            if "total energy" in s:
                energy = _num(s.split("=")[1])
                self.ionic.append({"energy": energy * RY if energy is not None else None,
                                   "n_scf": len(self.scf), "max_force": None, "pressure": None,
                                   "volume": self.volume, "cpu": self.cpu, "conv_thr": self.conv_thr})
                self._close_scf(True)
                self._after_bang = True
        elif c == "c":
            if s.startswith("convergence has been achieved in"):
                n = _num(s[32:])
                if n is not None and self.ionic:
                    self.ionic[-1]["n_scf"] = int(n)
            elif s.startswith("convergence NOT achieved"):
                self._close_scf(False)
                self.warn("scf-failed", "error", "SCF not converged", s,
                          self._scf_hint())
            elif s.startswith("c_bands:") and "not converged" in s:
                self.unconverged_bands += 1
                if self.unconverged_bands >= 10:
                    self.warn("c_bands", "info", "Eigenvalues not converged (c_bands)",
                              f"{self.unconverged_bands} messages so far",
                              "Usually harmless if it happens in the first iterations; if it persists, try "
                              "diagonalization='cg' or more bands.")
            elif s.startswith("crystal axes"):
                pass
        elif c == "F":
            if s.startswith("Forces acting on atoms"):
                self._forces = 0.0
        elif c == "n":
            if s.startswith("number of k points="):
                self.nks = int(_num(s[19:], 0))
                if "smearing" in s:
                    self.smearing = True
                elif self.smearing is None:
                    self.smearing = False
            elif s.startswith("number of Kohn-Sham states="):
                self.nbnd = int(_num(s.split("=")[1], 0))
            elif s.startswith("number of electrons"):
                self.nelec = _num(s.split("=")[1])
            elif s.startswith("number of iterations used"):
                self.mixing_mode = "local-tf" if "local-TF" in s else "tf" if " TF " in s else "plain"
            elif s.startswith("nstep"):
                self.nstep = int(_num(s.split("=")[1], 0)) or self.nstep
            elif s.startswith("new conv_thr"):
                self.conv_thr = _num(s.split("=")[1])
            elif s.startswith("new unit-cell volume"):
                m = re.search(r"\(\s*(" + _FLOAT + r")\s*Ang\^3", s)
                if m:
                    self.volume = float(m.group(1))
                self.vc = True
            elif s.startswith("negative rho"):
                vals = [float(v.replace("D", "E")) for v in _NUM.findall(s.split(":")[-1])]
                value = max(vals) if vals else 0.0
                self.neg_rho = max(self.neg_rho, value)
                if value > 1e-3 * max(1.0, (self.nelec or 1.0) / 10):
                    self.warn("neg-rho", "warning", "Negative charge density",
                              f"largest negative rho {self.neg_rho:.2e} e",
                              "Small values are harmless; large ones point to a too low ecutrho (use 8–12 × "
                              "ecutwfc with ultrasoft/PAW pseudopotentials) or a diverging SCF.")
        elif c == "s":
            if s.startswith("scf convergence threshold"):
                self.conv_thr = _num(s.split("=")[1])
        elif c == "m":
            if s.startswith("mixing beta"):
                self.beta = _num(s.split("=")[1])
        elif c == "u":
            if s.startswith("unit-cell volume") and self.volume is None:
                v = _num(s.split("=")[1])
                if v is not None:
                    self.volume = v * BOHR ** 3
        elif c == "f":
            if s.startswith("force convergence thresh"):
                self.forc_thr = _num(s.split("=")[1])
        elif c == "C":
            if s.startswith("Computing kpt #"):
                m = re.findall(r"\d+", s)
                if m:
                    self.kpts.append((int(m[0]), None))
                    if len(m) > 1:
                        self.nk_total = int(m[1])
                self.nscf = True
            elif s.startswith("CELL_PARAMETERS"):
                self.vc = True
        elif c == "B":
            if s.startswith("Band Structure Calculation"):
                self.nscf = True
            elif s.startswith("BFGS Geometry Optimization"):
                self.bfgs = True
        elif c == "M":
            if s.startswith("Molecular Dynamics Calculation"):
                self.md = True
        elif c == "b":
            if s.startswith("bfgs converged"):
                self.relax_done = True
        elif c == "r":
            if "reset" in s and "bfgs" in s.lower():
                self.resets += 1
                self.warn("bfgs-reset", "warning", "BFGS history reset", f"{self.resets} reset(s)",
                          "The energy went up along the BFGS step: the forces may be noisy (tighten conv_thr, "
                          "raise the cutoffs); a few resets are normal on flat landscapes.")
        elif c == "T":
            if s.startswith("The maximum number of steps has been reached"):
                self.stopped = "max steps"
                self.warn("nstep", "warning", "Maximum number of ionic steps reached",
                          "the relaxation is not converged", "Increase nstep and restart from the last structure.")
            elif s.startswith("Threshold (ethr)"):
                pass
        elif c == "W" or c == "w":
            low = s.lower()
            m = re.search(r"integrated charge\s*=\s*(" + _FLOAT + r").*expected\s*=\s*(" + _FLOAT + ")", s)
            if m:                    # small deviations are normal (PAW/US augmentation, coarse grids)
                got, expected = float(m.group(1)), float(m.group(2))
                if abs(got - expected) > 1e-3 * max(1.0, abs(expected)):
                    self.warn("charge", "warning", "Integrated charge differs from the expected one", s,
                              "Raise ecutrho (dense grid), check the pseudopotentials; with too few bands or "
                              "no smearing for a metal the charge may also come out wrong.")
            elif "charge is wrong" in low:
                self.warn("charge", "warning", "Integrated charge is wrong", s,
                          "Use smearing for metals or more bands; check tot_charge.")
        if "history already reset" in s or "trust_radius_min" in s or "trust radius < " in s:
            self.warn("bfgs-failed", "error", "BFGS failed", s,
                      "The forces may be inconsistent with the energy: tighten conv_thr, raise the cutoffs, or "
                      "restart from the last structure.")
        if "S matrix not positive definite" in s or "problems computing cholesky" in s:
            self.warn("s-matrix", "error", "S matrix not positive definite", s, _ERROR_HINTS[0][2])
        if "too few bands" in s.lower() or "cannot bracket Ef" in s:
            self.warn("bands", "error", "Too few bands", s, _ERROR_HINTS[2][2])

    def _close_scf(self, converged):
        if converged:            # the problems of a previous SCF cycle are solved
            self.drop("scf-stuck")
            self.drop("scf-maxstep")
        if self.scf:
            self.scf_done.append({"acc": [a for _, a, _, _ in self.scf if a is not None],
                                  "cpu": [t for _, _, t, _ in self.scf],
                                  "converged": converged, "conv_thr": self.conv_thr})
            self.scf = []
            if len(self.scf_done) > 2000:
                del self.scf_done[:1000]

    def _scf_hint(self):
        tips = []
        if self.beta:
            tips.append(f"lower mixing_beta (now {self.beta:g}; try {max(0.05, round(self.beta / 2.5, 2)):g})")
        else:
            tips.append("lower mixing_beta (e.g. 0.2)")
        if self.mixing_mode in ("plain", ""):
            tips.append("mixing_mode='local-TF' (slabs, surfaces, inhomogeneous systems)")
        if self.smearing is False:
            tips.append("occupations='smearing' with degauss ≈ 0.01–0.02 Ry if the system may be metallic")
        else:
            tips.append("more smearing (larger degauss, e.g. 0.01–0.02 Ry) for metals")
        tips.append("larger mixing_ndim (e.g. 12)")
        return "Try: " + "; ".join(tips) + "."

    def _check_scf(self):
        acc = [a for _, a, _, _ in self.scf if a]
        n = len(acc)
        if n >= STAGNATION + 2:
            best_before = min(acc[:-STAGNATION])
            if min(acc[-STAGNATION:]) >= 0.999 * best_before:
                self.warn("scf-stuck", "warning",
                          f"SCF not converging: the accuracy has not decreased for {STAGNATION} iterations",
                          f"iteration {self.scf[-1][0]}, accuracy {acc[-1]:.2e} Ry (best {min(acc):.2e} Ry)",
                          self._scf_hint())
                return
        if n >= 6 and acc[-1] > 30 * acc[0] and acc[-1] > 1e-2:
            self.warn("scf-stuck", "warning", "SCF diverging: the accuracy grows",
                      f"iteration {self.scf[-1][0]}, accuracy {acc[-1]:.2e} Ry (start {acc[0]:.2e} Ry)",
                      self._scf_hint())
            return
        if self.maxstep and n >= 0.8 * self.maxstep and n >= 10:
            self.warn("scf-maxstep", "warning",
                      f"SCF close to electron_maxstep ({n}/{self.maxstep})",
                      f"accuracy {acc[-1]:.2e} Ry", self._scf_hint())

    # --- results ------------------------------------------------------------------------------

    @property
    def kind(self):
        if self.md:
            return "md"
        if self.bfgs or self.calculation in ("relax", "vc-relax"):
            return "vc-relax" if (self.vc or self.calculation == "vc-relax") else "relax"
        if self.nscf:
            return "nscf"
        return "scf"

    def _iteration_time(self):
        """CPU seconds per SCF iteration (median of the last ones, without the first of each cycle)."""
        diffs = []
        for cyc in self.scf_done[-3:] + [{"cpu": [t for _, _, t, _ in self.scf]}]:     # chronological
            ts = [t for t in cyc["cpu"] if t is not None]
            diffs += [b - a for a, b in zip(ts, ts[1:]) if b >= a]
        return _median(diffs[-6:]) if diffs else None

    def scf_left(self):
        """Estimated iterations left in the current SCF (None if not converging or unknown)."""
        acc = [a for _, a, _, _ in self.scf if a]
        if not acc or "scf-stuck" in self.warnings:
            return None
        if len(acc) >= 4 and acc[-1] > min(acc) * 10:       # went far up again: no reliable trend
            return None
        left = _loglinear_steps(acc, self.conv_thr or 1e-6)
        if left is None:
            return None
        if self.maxstep:
            left = min(left, max(1, self.maxstep - len(acc)))
        return left

    def ionic_left(self):
        """Estimated ionic steps left (relax: trend of the max force toward forc_conv_thr; md: nstep)."""
        done = len(self.ionic)
        if self.md:
            return max(0, self.nstep - done) if self.nstep else None
        if self.relax_done or self.done:
            return 0
        forces = [s["max_force"] for s in self.ionic if s.get("max_force")]
        thr = (self.forc_thr or 1e-3) * RY_BOHR
        left = _loglinear_steps(forces, thr, window=4, min_points=2)
        if left is None:
            return None
        if self.kind == "vc-relax":
            left += 1            # final scf with the new G-vectors
        if self.nstep:
            left = min(left, max(0, self.nstep - done))
        return left

    def eta(self):
        """(estimated wall seconds left, note) or (None, note)."""
        ratio = self.wall_ratio()
        if self.done or self.error:
            return 0.0, ""
        if self.nscf and self.kpts:
            timed = [(k, t) for k, t in self.kpts if t is not None]
            nk = self.nk_total or self.nks
            if len(timed) >= 2 and nk:
                (k0, t0), (k1, t1) = timed[max(0, len(timed) - 30)], timed[-1]
                if k1 > k0 and t1 >= t0:
                    rate = (t1 - t0) / (k1 - k0)
                    return max(0.0, nk - k1) * rate * ratio, f"{rate * ratio:.2g} s per k-point"
            return None, "measuring the k-point rate"
        t_it = self._iteration_time()
        if t_it is None:
            return None, "measuring the time per SCF iteration"
        note = [f"{t_it * ratio:.2g} s per SCF iteration"]
        acc = [a for _, a, _, _ in self.scf if a]
        running = bool(self.scf)
        kind = self.kind
        n_scf = [s["n_scf"] for s in self.ionic[1:] if s.get("n_scf")] or \
            [s["n_scf"] for s in self.ionic if s.get("n_scf")]
        typical = _median(n_scf[-5:]) if n_scf else None
        left_scf = self.scf_left() if running else 0
        if running and left_scf is None:
            if len(acc) >= 3 or typical is None:
                return None, note[0] + ("; SCF just started" if len(acc) < 3 else "; SCF not converging yet")
            left_scf = max(1, typical - len(acc))           # like the previous SCF cycles
        current = left_scf * t_it
        if kind in ("relax", "vc-relax", "md"):
            left = self.ionic_left()
            if left is None:
                if kind == "md":
                    return None, note[0]
                return None, note[0] + "; ionic steps left unknown until the forces decrease"
            if running:
                left = max(0, left - 1)
            per_step = (typical or max(5, len(acc))) * t_it
            note.append(f"≈{left} more ionic step(s) from the trend of the forces" if kind != "md"
                        else f"{left} more MD step(s)")
            return (current + left * per_step) * ratio, "; ".join(note)
        if running:
            note.append(f"≈{left_scf} more iteration(s) from the convergence rate")
        return current * ratio, "; ".join(note)

    def fraction(self):
        if self.done:
            return 1.0
        if self.nscf and self.kpts and (self.nk_total or self.nks):
            return min(0.99, self.kpts[-1][0] / (self.nk_total or self.nks))
        kind = self.kind
        if kind == "md" and self.nstep:
            return min(0.99, len(self.ionic) / self.nstep)
        if kind in ("relax", "vc-relax"):
            left = self.ionic_left()
            if left is not None and self.ionic:
                return min(0.99, len(self.ionic) / (len(self.ionic) + left))
            return None
        acc = [a for _, a, _, _ in self.scf if a]
        if len(acc) >= 2 and self.conv_thr:
            top = math.log10(max(acc))
            span = top - math.log10(self.conv_thr)
            if span > 0:
                return max(0.0, min(0.99, (top - math.log10(acc[-1])) / span))
        return None

    def plots(self):
        plots = []
        kind = self.kind
        current = self.scf if any(a for _, a, _, _ in self.scf) else None
        if current:
            acc = [(it, a) for it, a, _, _ in current if a]
            label = f" (ionic step {len(self.ionic) + 1})" if kind != "scf" and kind != "nscf" else ""
            converged = None
        elif self.scf_done:
            last = self.scf_done[-1]
            acc = list(enumerate(last["acc"], 1))
            label = f" (ionic step {len(self.scf_done)})" if kind != "scf" and kind != "nscf" else ""
            converged = last["converged"]
        else:
            acc, label, converged = [], "", None
        if acc:
            title = "SCF accuracy" + label + (" ✓" if converged else " ✗" if converged is False else "")
            plots.append(_plot(title, [x for x, _ in acc], [y for _, y in acc], "accuracy (Ry)", logy=True,
                               target=self.conv_thr, target_label="conv_thr"))
        if self.nscf and self.kpts:
            timed = [(k, t) for k, t in self.kpts if t is not None]
            if timed:
                plots.append(_plot("k-points", [t for _, t in timed], [k for k, _ in timed], "k-point",
                                   xlabel="CPU time (s)", target=self.nk_total or self.nks,
                                   target_label="total"))
        steps = self.ionic
        if len(steps) >= 2 and kind != "scf":
            energies = [s["energy"] for s in steps if s["energy"] is not None]
            if energies:
                e0 = energies[0]
                scale, unit = (1000, "meV") if max(abs(e - e0) for e in energies) < 1 else (1, "eV")
                plots.append(_plot("Total energy", list(range(1, len(energies) + 1)),
                                   [scale * (e - e0) for e in energies], f"E − E₁ ({unit})", xlabel="ionic step"))
        if kind in ("relax", "vc-relax"):
            forces = [(k, s["max_force"]) for k, s in enumerate(steps, 1) if s.get("max_force")]
            if forces:
                plots.append(_plot("Max force", [k for k, _ in forces], [f for _, f in forces], "eV/Å",
                                   xlabel="ionic step", logy=True,
                                   target=(self.forc_thr or 1e-3) * RY_BOHR, target_label="forc_conv_thr"))
        if kind == "vc-relax":
            press = [(k, s["pressure"]) for k, s in enumerate(steps, 1) if s.get("pressure") is not None]
            if press:
                plots.append(_plot("Pressure", [k for k, _ in press], [p for _, p in press], "kbar",
                                   xlabel="ionic step", target=0.0, target_label="target"))
            vols = [(k, s["volume"]) for k, s in enumerate(steps, 1) if s.get("volume")]
            if vols:
                plots.append(_plot("Cell volume", [k for k, _ in vols], [v for _, v in vols], "Å³",
                                   xlabel="ionic step"))
        if kind == "md" and self.temperature:
            plots.append(_plot("Temperature", list(range(1, len(self.temperature) + 1)), self.temperature, "K",
                               xlabel="MD step"))
        if len(steps) >= 2 and kind != "scf":
            n = [s["n_scf"] or 0 for s in steps]
            plots.append(_plot("SCF iterations per ionic step", list(range(1, len(n) + 1)), n, "iterations",
                               xlabel="ionic step", kind="bar"))
        return plots

    def detail(self):
        parts = []
        kind = self.kind
        if self.nscf and self.kpts:
            parts.append(f"k-point {self.kpts[-1][0]}/{self.nk_total or self.nks or '?'}")
        if kind in ("relax", "vc-relax", "md"):
            parts.append(f"ionic step {max(1, len(self.ionic) + (0 if self.done or not self.scf else 1))}"
                         + (f"/{self.nstep}" if self.nstep and kind == "md" else ""))
        acc = [a for _, a, _, _ in self.scf if a]
        if acc and not self.nscf:
            parts.append(f"SCF iteration {len(acc)}, accuracy {acc[-1]:.1e} Ry"
                         + (f" → {self.conv_thr:.0e}" if self.conv_thr else ""))
        if self.ionic:
            last = self.ionic[-1]
            if last.get("max_force") is not None and kind in ("relax", "vc-relax"):
                parts.append(f"max F {last['max_force']:.3f} eV/Å")
            if last.get("pressure") is not None and kind == "vc-relax":
                parts.append(f"P {last['pressure']:.1f} kbar")
        return ", ".join(parts)

    def summary(self):
        eta, note = self.eta()
        return {"detail": self.detail(), "plots": self.plots(), "fraction": self.fraction(), "eta": eta,
                "eta_note": note, "warnings": self.warning_list(), "kind": self.kind,
                "nks": self.nks, "iteration_time": self._iteration_time(), "wall_ratio": self.wall_ratio(),
                "nbnd": self.nbnd, "n_iter": len(self.scf_done[0]["acc"]) if self.scf_done else None}


class PhLive(_Live):
    """ph.x: q-points, irreducible representations, |ddv_scf|² per iteration."""

    program = "ph.x"

    def reset(self):
        super().reset()
        self.tr2 = self.input_value("tr2_ph", default=1e-12)
        self.nq = None
        self.iq = 0
        self.nirr = None
        self.nirr_prev = None        # irreducible representations of the previous q-point
        self.irreps = []             # {q, name, iters: [ddv], cpu: [s], converged}
        self.q_cpu = {}              # q-point -> ph.x clock at its first iteration
        self._grid_next = False
        self.nscf = False

    def _irrep(self, name):
        self.irreps.append({"q": self.iq, "name": name, "iters": [], "cpu": [], "converged": None})

    def line(self, s):
        if self._grid_next:
            self._grid_next = False
            m = re.search(r"(\d+)\s*q-points", s)
            if m:
                self.nq = int(m.group(1))
                return
        if s.startswith("Dynamical matrices for"):
            m = re.search(r"(\d+)\s*q-points", s)
            if m:
                self.nq = int(m.group(1))
            else:
                self._grid_next = True
        elif s.startswith("Calculation of q"):
            self.iq += 1
            self.nirr_prev = self.nirr or self.nirr_prev
            self.nirr = None
            self.nscf = False
        elif s.startswith("Band Structure Calculation"):
            self.nscf = True
        elif s.startswith("There are") and "irreducible representations" in s:
            self.nirr = int(_num(s[9:], 0)) or None
            self.nscf = False
        elif s.startswith("Electric Fields Calculation"):
            self._irrep("E field")
        elif s.startswith("Representation #"):
            m = re.match(r"Representation #\s*(\d+)", s)
            self._irrep(f"irrep {m.group(1) if m else '?'}")
        elif s.startswith("iter #"):
            m = re.search(r"cpu time\s*:\s*(" + _FLOAT + ")", s)
            if m:
                self.cpu = float(m.group(1))
                self.q_cpu.setdefault(self.iq, self.cpu)
                if self.irreps:
                    self.irreps[-1]["cpu"].append(self.cpu)
        elif s.startswith("thresh="):
            m = re.search(r"\|ddv_scf\|\^2\s*=\s*(" + _FLOAT + ")", s)
            if m and self.irreps:
                self.irreps[-1]["iters"].append(float(m.group(1).replace("D", "E")))
        elif s.startswith("Convergence has been achieved"):
            if self.irreps:
                self.irreps[-1]["converged"] = True
        elif s.startswith("No convergence has been achieved"):
            if self.irreps:
                self.irreps[-1]["converged"] = False
            self.warn("ph-conv", "error", "ph.x: the linear response did not converge", s,
                      "Lower alpha_mix(1) (e.g. 0.3), increase nmix_ph, or converge the scf run better "
                      "(tighter conv_thr).")
        elif s.startswith("convergence threshold") and "=" in s:
            self.tr2 = _num(s.split("=")[1]) or self.tr2
        # (the 'total cpu time spent' lines are the clock of the nscf runs at each q, not of ph.x)

    def _irreps_of_q(self, iq):
        return [r for r in self.irreps if r["q"] == iq and r["name"] != "E field"]

    def fraction(self):
        if self.done:
            return 1.0
        nq = self.nq or 1
        if not self.iq:
            return 0.0
        return min(0.99, (self.iq - 1 + self._part_of_q()) / nq)

    def _part_of_q(self):
        here = self._irreps_of_q(self.iq)
        nirr = self.nirr or self.nirr_prev
        done = sum(1 for r in here if r["converged"])
        return min(1.0, done / nirr) if nirr else 0.0

    def eta(self):
        if self.done or self.error:
            return 0.0, ""
        ratio = self.wall_ratio()
        nq = self.nq or 1
        q_left = max(0, nq - self.iq)
        part = self._part_of_q()
        # time per q-point (nscf run at q included) from the q-points already done
        per_q = [self.q_cpu[q + 1] - self.q_cpu[q] for q in sorted(self.q_cpu) if q + 1 in self.q_cpu and q > 1]
        if not per_q:
            per_q = [self.q_cpu[q + 1] - self.q_cpu[q] for q in sorted(self.q_cpu) if q + 1 in self.q_cpu]
        if per_q:
            t_q = _median(per_q[-4:])
            left = t_q * ((1 - part) + q_left)
            return left * ratio, (f"{t_q * ratio:.2g} s per q-point, {q_left} q-point(s) left after this one"
                                  if nq > 1 else "")
        finished = [r for r in self.irreps if r["converged"] and len(r["cpu"]) >= 2]
        if not finished:
            return None, "measuring the time per representation"
        per_irrep = max(0.0, _median([(r["cpu"][-1] - r["cpu"][0]) * len(r["cpu"]) / (len(r["cpu"]) - 1)
                                      for r in finished[-6:]]) or 0.0)
        here = self._irreps_of_q(self.iq)
        nirr = self.nirr or self.nirr_prev or max(1, len(here))
        left_here = max(0, nirr - sum(1 for r in here if r["converged"]))
        left = (left_here + nirr * q_left * 1.3) * per_irrep        # + nscf runs at q ≠ 0, lower symmetry
        return left * ratio, (f"{per_irrep * ratio:.2g} s per representation, {left_here} left at this q"
                              + (f", {q_left} q-point(s) left" if q_left else ""))

    def plots(self):
        plots = []
        current = self.irreps[-1] if self.irreps else None
        if current and current["iters"]:
            plots.append(_plot(f"q {self.iq}: {current['name']} — |Δv_scf|²" +
                               (" ✓" if current["converged"] else ""),
                               list(range(1, len(current["iters"]) + 1)), current["iters"], "|ddv_scf|²",
                               logy=True, target=self.tr2, target_label="tr2_ph"))
        if len(self.irreps) >= 2:
            plots.append(_plot("Iterations per representation", list(range(1, len(self.irreps) + 1)),
                               [len(r["iters"]) for r in self.irreps], "iterations", xlabel="representation",
                               kind="bar"))
        return plots

    def detail(self):
        parts = []
        if self.iq:
            parts.append(f"q-point {self.iq}/{self.nq or 1}")
        if self.nscf:
            parts.append("nscf at this q")
        elif self.iq and not self._irreps_of_q(self.iq) and not (self.irreps and self.irreps[-1]["q"] == self.iq):
            parts.append("starting this q")
        elif self.irreps:
            cur = self.irreps[-1]
            here = self._irreps_of_q(self.iq)
            name = cur["name"] if cur["name"] == "E field" else f"representation {len(here)}/{self.nirr or '?'}"
            parts.append(name + (f", iteration {len(cur['iters'])}" if cur["iters"] else ""))
            if cur["iters"]:
                parts.append(f"|ddv_scf|² {cur['iters'][-1]:.1e} → {self.tr2:.0e}")
        return ", ".join(parts)


class HpLive(_Live):
    """hp.x: perturbed atoms × q-points, χ residue per iteration."""

    program = "hp.x"

    def reset(self):
        super().reset()
        self.thr = self.input_value("conv_thr_chi", default=1e-5)
        self.n_pert = None
        self.atom = 0
        self.nq = None
        self.iq = 0
        self.iters = []              # [(atom, iq, max residue)]
        self.cpu_marks = []          # cpu at each iteration
        self._pert_block = None

    def line(self, s):
        if self._pert_block is not None:
            if re.match(r"\d+\s+\w+", s) and "tau" in s:
                self._pert_block += 1
                self.n_pert = self._pert_block
                return
            self._pert_block = None
        if re.match(r"Atoms? which will be perturbed", s):
            self._pert_block = 0
        elif s.startswith("conv. thresh. for chi"):
            self.thr = _num(s.split("=")[1]) or self.thr
        elif s.startswith("PERTURBED ATOM #"):
            self.atom = int(_num(s[16:], 0))
            self.iq = 0
        elif s.startswith("The grid of q-points"):
            m = re.search(r"(\d+)\s*q-points", s)
            if m:
                self.nq = int(m.group(1))
        elif s.startswith("Calculation for q #"):
            self.iq = int(_num(s[19:], 0))
        elif s.startswith("atom #") and "iter #" in s:
            self.iters.append([self.atom, self.iq, None])
        elif s.startswith("chi:") and "residue" in s:
            value = _num(s.split("residue:")[1])
            if self.iters and value is not None:
                cur = self.iters[-1][2]
                self.iters[-1][2] = value if cur is None else max(cur, value)
        elif s.startswith("Total CPU time"):
            self.cpu = _num(s.split(":")[1])
            self.cpu_marks.append(self.cpu)
        elif "No convergence" in s or "convergence NOT achieved" in s:
            self.warn("hp-conv", "error", "hp.x: the response did not converge", s,
                      "Lower alpha_mix, increase niter_max, or tighten conv_thr of the scf run.")

    def _units(self):
        return (self.n_pert or max(1, self.atom)) * (self.nq or 1)

    def fraction(self):
        if self.done:
            return 1.0
        if not self.atom:
            return 0.0
        done = (self.atom - 1) * (self.nq or 1) + max(0, self.iq - 1)
        return min(0.99, done / self._units())

    def eta(self):
        if self.done or self.error:
            return 0.0, ""
        if len(self.cpu_marks) < 3 or not self.atom:
            return None, "measuring the time per perturbation"
        frac = self.fraction()
        if not frac:
            return None, "measuring the time per perturbation"
        t = self.cpu_marks[-1]
        return t * (1 - frac) / frac * self.wall_ratio(), "from the perturbations done"

    def plots(self):
        plots = []
        if not self.iters:
            return plots
        a, q = self.iters[-1][:2]
        series = [r for a2, q2, r in self.iters if (a2, q2) == (a, q) and r]
        if series:
            plots.append(_plot(f"atom {a}, q {q}: χ residue", list(range(2, len(series) + 2)), series,
                               "max residue", logy=True, target=self.thr, target_label="conv_thr_chi"))
        return plots

    def detail(self):
        if not self.atom:
            return "ground state"
        parts = [f"perturbed atom {self.atom}/{self.n_pert or '?'}", f"q-point {self.iq}/{self.nq or '?'}"]
        if self.iters:
            parts.append(f"iteration {sum(1 for a, q, _ in self.iters if (a, q) == tuple(self.iters[-1][:2]))}")
        return ", ".join(parts)


# stages of the simple post-processing codes: (line prefix, stage name)
STAGES = {
    "projwfc.x": [("Reading xml data", "reading the wavefunctions"), ("Calling projwave", "projecting"),
                  ("Lowdin Charges", "Löwdin charges"), ("Writing", "writing")],
    "pp.x": [("Reading xml data", "reading"), ("Reading data from", "reading"),
             ("Calling punch_plot", "computing"), ("Writing data to", "writing"), ("Writing", "writing")],
    "dos.x": [("Reading xml data", "reading")],
    "bands.x": [("Reading xml data", "reading")],
    "neb.x": [("initial path", "initial path"), ("------------------------------ iteration", "iterations")],
}


class StageLive(_Live):
    """Programs without convergence to follow: the last stage seen."""

    def __init__(self, program, input_text=""):
        self.program = program
        super().__init__(input_text)

    def reset(self):
        super().reset()
        self.stage = "starting"
        self.k = 0
        self.nks = None

    def line(self, s):
        for prefix, name in STAGES.get(self.program, ()):
            if s.startswith(prefix):
                self.stage = name
                return
        if s.startswith("nkstot ="):
            self.nks = int(_num(s.split("=")[1], 0)) or None
        elif s.startswith("k =") and self.stage == "projecting":
            self.k += 1

    def summary(self):
        detail = "done" if self.done else self.stage
        fraction = 1.0 if self.done else None
        if self.k and self.nks and not self.done:
            detail += f" (k-point {min(self.k, self.nks)}/{self.nks})"
            fraction = min(0.99, self.k / self.nks)
        return {"detail": detail, "plots": [], "fraction": fraction, "eta": 0.0 if self.done else None,
                "eta_note": "", "warnings": self.warning_list()}


def parser_for(program, input_text=""):
    base = os.path.basename(program or "pw.x")
    if base == "pw.x":
        return PwLive(input_text)
    if base == "ph.x":
        return PhLive(input_text)
    if base == "hp.x":
        return HpLive(input_text)
    return StageLive(base, input_text)


# --------------------------------------------------------------------------------------------
# Inputs of the next steps (for the overall estimate)
# --------------------------------------------------------------------------------------------

def kpoints_of_input(text):
    """(explicit number of k-points or None, grid size n1·n2·n3 or None) of a pw.x input."""
    m = re.search(r"(?im)^\s*K_POINTS\s*[({]?\s*(\w*)", text or "")
    if not m:
        return None, None
    mode = (m.group(1) or "tpiba").lower()
    rest = text[m.end():].lstrip("\n").splitlines()
    rest = [ln for ln in rest if ln.strip()]
    if mode == "gamma":
        return 1, None
    if not rest:
        return None, None
    nums = rest[0].split()
    try:
        if mode == "automatic":
            return None, int(nums[0]) * int(nums[1]) * int(nums[2])
        n = int(nums[0])
        if mode.endswith("_b"):
            weights = [int(float(ln.split()[3])) for ln in rest[1:n + 1] if len(ln.split()) >= 4]
            return sum(weights[:-1]) + 1, None
        return n, None
    except (ValueError, IndexError):
        return None, None


# --------------------------------------------------------------------------------------------
# Monitor of a run directory
# --------------------------------------------------------------------------------------------

CONFIGS = (("workflow_config.json", "workflow.log"), ("scan_config.json", "scan.log"))


class QEMonitor:
    """Follows the outputs of a QE run directory incrementally and gives the live panel its progress dict.

    main_output: the output followed by the GUI (single runs); fallback(directory): the progress function of the
    run, used for the programs this monitor has no parser for (e.g. turbo_lanczos.x)."""

    def __init__(self, directory, main_output=None, fallback=None, program="pw.x"):
        self.directory = directory
        self.main_output = main_output
        self.fallback = fallback
        self.program = program
        self.config = None
        self.log = None
        self._log_path = None
        self.parsers = {}           # step index (1-based; 0 = single run) -> (parser, Tail)
        self.current = 0
        self.total = 0
        self.finished = False
        self.failed = False
        self.stopped = False
        self.log_warnings = []
        self._history_cache = {}
        self._inputs = {}           # step index -> input text (written before the run starts: read once)
        self._nscf_rate = None

    # --- configuration ------------------------------------------------------------------------

    def _load_config(self):
        if self.config is not None:
            return
        for name, log in CONFIGS:
            path = os.path.join(self.directory, name)
            if os.path.isfile(path):
                try:
                    with open(path) as f:
                        cfg = json.load(f)
                except (OSError, ValueError):
                    return
                steps = cfg.get("steps") or []
                outs = {s.get("output") for s in steps}
                if self.main_output and os.path.basename(self.main_output) not in outs:
                    continue
                self.config = cfg
                self._log_path = os.path.join(self.directory, log)
                self.log = Tail(self._log_path)
                self.total = len(steps)
                return

    def step(self, k):
        s = self.config["steps"][k - 1]
        return {"name": s.get("name") or s.get("label") or f"step {k}",
                "program": s.get("program") or "pw.x", "input": s.get("input"), "output": s.get("output")}

    def _input_text(self, k):
        """Text of the input of step k ("" if it has none or is not written yet)."""
        text = self._inputs.get(k)
        if text is None:
            st = self.step(k)
            text = _read(os.path.join(self.directory, st["input"])) if st.get("input") else ""
            if text or not st.get("input"):
                self._inputs[k] = text
        return text

    def _parser(self, k):
        if k not in self.parsers:
            if k == 0:
                path = self.main_output
                inp = _guess_input(path)
                parser = parser_for(self.program, _read(inp) if inp else "")
            else:
                st = self.step(k)
                path = os.path.join(self.directory, st["output"])
                inp = os.path.join(self.directory, st["input"]) if st.get("input") else None
                parser = parser_for(st["program"], _read(inp) if inp else "")
            self.parsers[k] = (parser, Tail(path))
        return self.parsers[k]

    def _advance(self, k):
        parser, tail = self._parser(k)
        lines, reset = tail.read()
        if reset:
            parser.reset()
            self._history_cache.pop(k, None)
        if lines:
            parser.feed(lines)
            self._history_cache.pop(k, None)
        return parser

    def _read_log(self):
        lines, _reset = self.log.read()
        for line in lines:
            m = re.match(r"=== (?:Step )?(\d+)/(\d+)", line)
            if m:
                self.current = int(m.group(1))
                self.total = int(m.group(2)) or self.total
            elif re.match(r"Step .+ failed", line) or re.match(r"\s+failed: see", line):
                self.failed = True
            elif line.startswith("Workflow finished") or line.startswith("Scan finished"):
                self.finished = True
            elif line.startswith("Stopped on request"):
                self.stopped = True
            elif line.startswith("Could not read the results") or line.startswith("No relaxed structure"):
                self.log_warnings.append({"level": "warning", "title": line.split(":")[0], "text": line,
                                          "hint": "", "count": 1})
            elif "Traceback" in line or line.startswith(("Error", "ValueError", "RuntimeError", "OSError")):
                self.log_warnings.append({"level": "error", "title": "The workflow driver stopped", "text": line,
                                          "hint": "See workflow.log in the run folder.", "count": 1})

    # --- progress -----------------------------------------------------------------------------

    def progress(self, directory=None):
        self._load_config()
        if self.config is None:
            return self._single()
        return self._workflow()

    def _single(self):
        if not self.main_output:
            return None
        parser = self._advance(0)
        info = parser.summary()
        started = parser.lines > 0
        failed = bool(parser.error) or any(w["level"] == "error" for w in info["warnings"])
        finished = parser.done and not failed      # e.g. 'convergence NOT achieved' then JOB DONE: an error
        kind = info.get("kind", "")
        main = {"scf": "SCF", "nscf": "k-points", "relax": "Ionic steps", "vc-relax": "Ionic steps",
                "md": "MD steps"}.get(kind, parser.program)
        if finished:
            start, running = "done", "done"
        elif failed:
            start, running = ("done", "error") if started else ("error", "pending")
        else:
            start, running = ("done", "active") if started else ("active", "pending")
        stages = [("Start", start, "" if started else "waiting for the first output"),
                  (main, running, info["detail"]), ("Done", "done" if finished else "pending", "")]
        eta = ""
        if info["eta"] is not None and not finished:
            eta = f"≈ {duration(info['eta'])} (estimate: {info['eta_note']})" if info["eta_note"] else \
                f"≈ {duration(info['eta'])} (estimate)"
        elif not finished and info["eta_note"]:
            eta = f"unknown yet ({info['eta_note']})"
        plots = info["plots"]
        return {"stages": stages, "plot": plots[0] if plots else None, "plots": plots,
                "fraction": info["fraction"] if not finished else 1.0, "eta": eta, "finished": finished,
                "files": [self.main_output], "warnings": info["warnings"], "history": [], "current": None}

    def _workflow(self):
        self._read_log()
        steps = self.config["steps"]
        if self.current == 0 and steps:
            # the log may lag behind: the first step started if its output exists
            if os.path.exists(os.path.join(self.directory, steps[0].get("output", ""))):
                self.current = 1
        # read the previous steps to their end (their last lines may arrive after the log moved on; a monitor
        # started late reads them here, a chunk per call)
        for k in range(1, min(self.current, len(steps) + 1)):
            if k not in self.parsers or self.parsers[k][1].pending:
                self._advance(k)
        stages, history = [], []
        info = None
        for k in range(1, len(steps) + 1):
            st = self.step(k)
            if k < self.current:
                state = "done"
            elif k == self.current:
                state = "error" if self.failed else ("done" if self.stopped or self.finished else "active")
            else:
                state = "done" if self.finished and not self.failed and not self.stopped else "pending"
            detail = st["program"]
            if 0 < k <= self.current:
                parser = self._advance(k) if k == self.current else self._parser(k)[0]
                summary = self._summary(k, parser)
                if k == self.current:
                    info = summary
                if summary["detail"] and state in ("active", "error"):
                    detail = summary["detail"]
                elif state == "done":
                    wall = parser.elapsed()
                    detail = f"{st['program']}, {duration(wall)}" if wall else st["program"]
                if state == "error" and parser.error:
                    detail = parser.error[:200]
                history.append({"index": k, "name": f"{k}. {st['name']}", "plots": summary["plots"],
                                "warnings": summary["warnings"], "detail": summary["detail"],
                                "state": state})
            stages.append((st["name"], state, detail))
        files = [self._log_path]
        current_step = self.step(self.current) if 0 < self.current <= len(steps) else None
        if current_step:
            files.append(os.path.join(self.directory, current_step["output"]))
        fraction, eta = self._overall(info, current_step)
        warnings = list(self.log_warnings[-3:])
        for h in history:      # errors of any step; warnings of the current one
            for w in h["warnings"]:
                if w["level"] == "error" or h["index"] == self.current:
                    warnings.append(dict(w, title=f"{h['name']}: {w['title']}"))
        plots = info["plots"] if info else []
        return {"stages": stages, "plot": plots[0] if plots else None, "plots": plots, "fraction": fraction,
                "eta": eta, "finished": self.finished and not self.failed, "files": files, "warnings": warnings,
                "history": history, "current": self.current}

    def _summary(self, k, parser):
        if k != self.current and k in self._history_cache:
            return self._history_cache[k]
        summary = parser.summary()
        if k != self.current:
            self._history_cache[k] = summary
        return summary

    # --- estimates ----------------------------------------------------------------------------

    def _reference(self):
        """(CPU s per SCF iteration, irreducible k-points, k-grid size, SCF iterations, nbnd, wall/cpu ratio) of
        the pw.x steps already run (the scf one preferably)."""
        best = None
        self._nscf_rate = None       # wall seconds per k-point of a finished nscf/bands step
        for k, (parser, _tail) in sorted(self.parsers.items()):
            if not isinstance(parser, PwLive):
                continue
            if parser.nscf:
                nk = parser.nk_total or parser.nks
                if parser.done and nk:
                    self._nscf_rate = (parser.elapsed() / nk, parser.nbnd or 1)
                continue
            t_it = parser._iteration_time()
            if t_it is None and parser.scf_done and parser.cpu:
                t_it = parser.cpu / max(1, sum(len(c["acc"]) for c in parser.scf_done))
            if t_it is None:
                continue
            st = self.step(k)
            _n, grid = kpoints_of_input(self._input_text(k))
            n_iter = len(parser.scf_done[0]["acc"]) if parser.scf_done else len(parser.scf)
            ref = (t_it, parser.nks or 1, grid, max(n_iter, 5), parser.nbnd or 1, parser.wall_ratio())
            if best is None or st["name"] == "scf":
                best = ref
        return best

    def _future_cost(self, k, ref):
        """Estimated wall seconds of step k (not started), or None."""
        st = self.step(k)
        prog = os.path.basename(st["program"])
        if "program" not in self.config["steps"][k - 1]:        # parameter scans: like the previous point
            done = [self._parser(j)[0].elapsed() for j in range(1, self.current)]
            if done:
                return 1.1 * done[-1]
            return None
        text = self._input_text(k)
        calc = (re.search(r"calculation\s*=\s*['\"](\w[\w-]*)", text) or [None, "scf"])[1].lower()
        if prog == "pw.x" and calc in ("nscf", "bands") and self._nscf_rate:
            n, _grid = kpoints_of_input(text)
            if n:                    # like the nscf/bands step already run
                return self._nscf_rate[0] * n
        if ref is None:
            return None
        t_it, nk_ref, grid_ref, n_iter, nbnd_ref, ratio = ref
        if prog == "pw.x":
            n, grid = kpoints_of_input(text)
            if n is None and grid:
                n = max(1, round(nk_ref * grid / grid_ref)) if grid_ref else max(1, grid // 8)
            n = n or nk_ref
            per_k = t_it / max(1, nk_ref)
            if calc in ("nscf", "bands"):
                nbnd = re.search(r"nbnd\s*=\s*(\d+)", text)
                bands = (int(nbnd.group(1)) / nbnd_ref) if nbnd else 1.3
                return 3.0 * per_k * n * max(1.0, bands) * ratio
            factor = 6 if calc in ("relax", "vc-relax") else 1          # a few ionic steps (rough)
            return n_iter * per_k * n * factor * ratio
        if prog in ("projwfc.x", "pp.x", "dos.x", "bands.x", "dynmat.x", "q2r.x", "matdyn.x", "sumpdos.x",
                    "plotband.x", "average.x", "turbo_spectrum.x"):
            return 2.0 * t_it * ratio + 1.0
        return None                  # ph.x, hp.x, turbo_*, wannier90: unknown before they start

    def _overall(self, info, current_step):
        n = len(self.config["steps"])
        if self.finished:
            return 1.0, ""
        if not current_step or info is None:
            return 0.0, ""
        frac_here = info["fraction"]
        if frac_here is None and self.fallback is not None and not isinstance(self._parser(self.current)[0],
                                                                              (PwLive, PhLive, HpLive)):
            try:
                fb = self.fallback(self.directory)
                frac_here = (fb or {}).get("fraction")
            except Exception:
                frac_here = None
        fraction = min(0.99, (self.current - 1 + (frac_here or 0.0)) / max(1, n))
        fraction, text = self._estimate(fraction, info, current_step, n)
        self._fraction = max(getattr(self, "_fraction", 0.0), fraction)       # never goes back
        return self._fraction, text

    def _estimate(self, fraction, info, current_step, n):
        if self.failed or self.stopped:
            return fraction, ""
        here = info["eta"]
        ref = self._reference()
        future, unknown = 0.0, []
        for k in range(self.current + 1, n + 1):
            cost = self._future_cost(k, ref)
            if cost is None:
                unknown.append(self.step(k)["name"])
            else:
                future += cost
        if here is None:
            note = info.get("eta_note") or "measuring"
            text = f"this step: unknown yet ({note})"
            if future and self.current < n:
                text += f"; next steps ≈ {duration(future)}"
            return fraction, text + " — estimates"
        total = here + future
        parts = [f"≈ {duration(here)} for {current_step['name']}"]
        if self.current < n:
            parts.append(f"≈ {duration(total)} for the workflow" + (f" (+ {', '.join(unknown)}: unknown)"
                                                                     if unknown else ""))
        note = info.get("eta_note")
        text = ", ".join(parts) + " (estimates" + (f"; {note}" if note else "") + ")"
        if not unknown:          # time-weighted fraction when every step has an estimate
            done = sum(self._parser(k)[0].elapsed() for k in range(1, self.current + 1))
            if done + total > 0:
                fraction = min(0.99, done / (done + total))
        return fraction, text


def _guess_input(output_path):
    """Input of a pw.x output written by pySNOW (prefix.pwo ↔ prefix.pwi)."""
    if not output_path:
        return None
    root, _ext = os.path.splitext(output_path)
    for ext in (".pwi", ".in"):
        if os.path.isfile(root + ext):
            return root + ext
    return None


__all__ = ["Tail", "PwLive", "PhLive", "HpLive", "StageLive", "QEMonitor", "parser_for", "kpoints_of_input",
           "duration"]
