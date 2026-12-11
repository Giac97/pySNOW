"""Cost estimate of a pw.x run before running it: plane waves and FFT grids, k-points, bands, memory per process
(the formulas of pw.x's memory_report), a rough wall time and a suggested parallel layout (MPI processes, k-point
pools, OpenMP threads).

The wall time is scaled from an internal calibration constant (seconds per unit of work and core), which can be
learnt from previous pw.x outputs: `calibrate(paths)` reads their sizes, iterations and wall times.
"""

import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np

BOHR = 0.529177210903  # Å
MB = 1024.0 ** 2
COMPLEX, REAL, INT = 16.0, 8.0, 4.0

# seconds per unit of work (see `work`) on one core: median of small test runs (Si, Au, CS, CH4) on a laptop
DEFAULT_SECONDS_PER_WORK = 4e-9
STARTUP_SECONDS = 1.0


# --------------------------------------------------------------------------------------------
# G-vectors and FFT grids
# --------------------------------------------------------------------------------------------

def _allowed(n):
    """FFT dimension with factors 2, 3, 5 only (pw.x with FFTW)."""
    for f in (2, 3, 5):
        while n % f == 0:
            n //= f
    return n == 1


def good_fft_order(n, factor=1):
    """Smallest allowed FFT dimension ≥ n that is a multiple of `factor` (pw.x good_fft_order)."""
    n = max(int(n), 1)
    while not (_allowed(n) and n % max(int(factor), 1) == 0):
        n += 1
    return n


def reciprocal_bohr(cell):
    """Reciprocal lattice vectors (rows, 2π included) in 1/bohr for a cell in Å."""
    return 2 * np.pi * np.linalg.inv(np.asarray(cell, float) / BOHR).T


def gvector_count(cell, ecut, k=(0.0, 0.0, 0.0), exact_limit=3_000_000):
    """(number of G with |k+G|² < ecut (Ry), largest Miller index along each vector) for a cell in Å.

    Counted exactly when the box of Miller indices is small enough, else from the sphere volume."""
    cell = np.asarray(cell, float)
    b = reciprocal_bohr(cell)
    lengths = np.linalg.norm(cell / BOHR, axis=1)
    nmax = np.floor(np.sqrt(ecut) * lengths / (2 * np.pi)).astype(int) + 1
    volume = abs(np.linalg.det(cell / BOHR))
    if np.prod(2 * nmax + 1) > exact_limit:
        n = volume / (6 * np.pi ** 2) * ecut ** 1.5
        return int(round(n)), tuple(int(x) for x in nmax - 1)
    kc = np.asarray(k, float) @ b
    i1 = np.arange(-nmax[0], nmax[0] + 1)
    i2 = np.arange(-nmax[1], nmax[1] + 1)
    count, nb = 0, np.zeros(3, int)
    for i3 in range(-nmax[2], nmax[2] + 1):
        m = np.stack(np.meshgrid(i1, i2, [i3], indexing="ij"), -1).reshape(-1, 3)
        g = m @ b + kc
        inside = np.einsum("ij,ij->i", g, g) < ecut
        if inside.any():
            count += int(inside.sum())
            nb = np.maximum(nb, np.abs(m[inside]).max(axis=0))
    return count, tuple(int(x) for x in nb)


def fft_grid(nb, fft_fact=(1, 1, 1)):
    return tuple(good_fft_order(2 * n + 1, f) for n, f in zip(nb, fft_fact))


# --------------------------------------------------------------------------------------------
# Estimate
# --------------------------------------------------------------------------------------------

@dataclass
class Species:
    """What the estimate needs of a species: valence, projectors (Σ 2l+1), atomic wavefunctions, US/PAW."""
    count: int
    z_valence: float
    n_projectors: int = 8
    n_atomic_wfc: int = 4
    n_beta: int = 4
    lmax: int = 1
    ultrasoft: bool = False


@dataclass
class Layout:
    ranks: int = 1
    threads: int = 1
    pools: int = 1


@dataclass
class Estimate:
    volume: float = 0.0                 # Å³
    ecutwfc: float = 0.0
    ecutrho: float = 0.0
    npw: int = 0                        # plane waves per k-point (half with Γ tricks)
    ngm: int = 0                        # G-vectors of the density (dense grid)
    ngms: int = 0                       # G-vectors of the smooth grid
    fft: tuple = (0, 0, 0)              # dense FFT grid
    fft_smooth: tuple = (0, 0, 0)
    gamma: bool = False
    nk_full: int = 1
    nk: int = 1                         # irreducible k-points (before spin doubling)
    nks: int = 1                        # k-points × spin components (what pw.x loops over)
    nk_exact: bool = False              # irreducible count from the symmetry operations
    nelec: float = 0.0
    nbnd: int = 0
    nkb: int = 0                        # projectors
    natomwfc: int = 0
    ultrasoft: bool = False
    ram: dict = field(default_factory=dict)   # MB per process by item
    ram_per_process: float = 0.0        # MB
    ram_total: float = 0.0              # MB, all processes
    scf_iterations: int = 0
    ionic_steps: int = 1
    seconds: float = 0.0
    seconds_per_iteration: float = 0.0
    calibration: str = "built-in"
    layout: Layout = field(default_factory=Layout)
    suggested: Layout = field(default_factory=Layout)
    suggestion_text: str = ""
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def summary(self):
        k = f"{self.nk} k" + ("" if self.nks == self.nk else " ×2 spins")
        return (f"~{self.npw:,} PW/k, FFT {'×'.join(map(str, self.fft))}, {k}, {self.nbnd} bands, "
                f"{format_mb(self.ram_per_process)}/process, ~{format_seconds(self.seconds)}")


def format_mb(mb):
    return f"{mb / 1024:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB" if mb >= 10 else f"{mb:.1f} MB"


def format_seconds(s):
    if s < 90:
        return f"{s:.0f} s"
    if s < 5400:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def default_nbnd(nelec, smearing, noncolin=False, nelup=None, neldw=None):
    """pw.x default number of bands: occupied bands, +20 % (at least 4 more) with smearing/tetrahedra."""
    deg = 1.0 if noncolin else 2.0
    n = max(int(round(nelec / deg)), int(round(nelup or 0)), int(round(neldw or 0)))
    if smearing:
        n = max(int(round(1.2 * nelec / deg)), int(round(1.2 * (nelup or 0))), int(round(1.2 * (neldw or 0))), n + 4)
    return max(n, 1)


def scf_iterations(conv_thr, metallic=False, magnetic=False, slab=False):
    """Typical number of SCF iterations to reach conv_thr from atomic densities."""
    n = 2 + 0.6 * max(-math.log10(max(conv_thr, 1e-14)), 3)
    n *= 1.5 if metallic else 1.0
    n *= 1.4 if magnetic else 1.0
    n *= 1.3 if slab else 1.0
    return int(round(n))


def work(nks, nbnd, npw, n_smooth, nkb, gamma=False):
    """Work units of one SCF iteration: per k-point and band, FFTs of the smooth grid and the projector and
    orthogonalization products (Davidson ~3 H|ψ> per band and iteration)."""
    fft = n_smooth * math.log2(max(n_smooth, 2))
    per_band = 3 * (2 * fft + 2 * npw * nkb) + 4 * npw * nbnd
    return nks * nbnd * per_band / (2.0 if gamma else 1.0)


def efficiency(ranks, threads):
    """Effective number of cores: MPI scales well up to a few dozens of processes, OpenMP less."""
    return ranks * 0.93 ** math.log2(max(ranks, 1)) * threads ** 0.75


def estimate(cell, species, values, kpoints_mode="automatic", grid=(1, 1, 1), shift=(0, 0, 0), rotations=None,
             fft_fact=(1, 1, 1), layout: Layout = None, n_atoms=None, memory_mb=None, cores=None,
             seconds_per_work=None, calibration="built-in", slab=False, time_reversal=True):
    """Estimate of a pw.x run.

    cell: Å (rows); species: list of `Species`; values: {namelist: {key: value}} of the dialog; rotations:
    fractional rotations of the structure (irreducible k-points) or None (full grid, halved by time reversal);
    fft_fact: FFT factors required by fractional translations; layout: MPI ranks, threads and pools of the run;
    memory_mb: memory available for the run; cores: cores available; time_reversal: False with noinv."""
    system, control, electrons = values.get("SYSTEM", {}), values.get("CONTROL", {}), values.get("ELECTRONS", {})
    layout = layout or Layout()
    est = Estimate(layout=layout)
    cell = np.asarray(cell, float)
    est.volume = abs(float(np.linalg.det(cell)))
    ecutwfc = float(system.get("ecutwfc") or 30.0)
    ecutrho = float(system.get("ecutrho") or 0.0) or 4 * ecutwfc
    est.ecutwfc, est.ecutrho = ecutwfc, ecutrho
    est.gamma = kpoints_mode == "gamma"
    gfact = 2 if est.gamma else 1
    noncolin = bool(system.get("noncolin"))
    npol = 2 if noncolin else 1
    nspin = 1 if noncolin else int(system.get("nspin") or 1)

    # G-vectors and FFT grids
    est.ngm, nb = gvector_count(cell, ecutrho)
    est.fft = fft_grid(nb, fft_fact)
    if ecutrho > 4 * ecutwfc + 1e-8:
        est.ngms, nbs = gvector_count(cell, 4 * ecutwfc)
        est.fft_smooth = fft_grid(nbs, fft_fact)
    else:
        est.ngms, est.fft_smooth = est.ngm, est.fft
    if est.gamma:              # pw.x keeps only half of the G-vectors (G and -G) with Γ tricks
        est.ngm, est.ngms = (est.ngm + 1) // 2, (est.ngms + 1) // 2
    vol_bohr = est.volume / BOHR ** 3
    npw_full = vol_bohr / (6 * np.pi ** 2) * ecutwfc ** 1.5
    est.npw = int(round(npw_full / gfact))

    # k-points
    if est.gamma:
        est.nk_full = est.nk = 1
    else:
        grid = [max(int(g), 1) for g in grid]
        est.nk_full = int(np.prod(grid))
        if rotations is not None:
            from snow.gui.core.symmetry import irreducible_kpoints
            est.nk = irreducible_kpoints(grid, shift, rotations, time_reversal=time_reversal and not noncolin)[0]
            est.nk_exact = True
        else:
            est.nk = max(1, (est.nk_full + 1) // 2)
    est.nks = est.nk * (2 if nspin == 2 else 1)

    # electrons and bands
    est.nelec = sum(sp.count * sp.z_valence for sp in species) - float(system.get("tot_charge") or 0.0)
    smearing = system.get("occupations", "fixed") in ("smearing", "tetrahedra", "tetrahedra_opt", "tetrahedra_lin")
    est.nbnd = int(system.get("nbnd") or 0) or default_nbnd(est.nelec, smearing, noncolin)
    est.nkb = sum(sp.count * sp.n_projectors for sp in species)
    est.natomwfc = sum(sp.count * sp.n_atomic_wfc for sp in species) * npol
    est.ultrasoft = any(sp.ultrasoft for sp in species)
    if est.nbnd * npol > npw_full / gfact:
        est.warnings.append(f"More bands ({est.nbnd}) than plane waves ({est.npw}): pw.x stops; raise ecutwfc "
                            "or lower nbnd")

    # memory (pw.x memory_report, per process)
    est.ram = memory_report(est, species, values, layout, nspin, npol, gfact)
    est.ram_per_process = sum(v for k, v in est.ram.items() if not k.startswith("_"))
    # total as pw.x: the mixing arrays are distributed over the pools
    est.ram_total = (est.ram_per_process - est.ram.get("mixing", 0.0)) * layout.ranks \
        + est.ram.get("mixing", 0.0) * layout.ranks / max(layout.pools, 1)

    # time
    calc = control.get("calculation", "scf")
    metallic = smearing
    magnetic = nspin == 2 or noncolin
    est.scf_iterations = scf_iterations(float(electrons.get("conv_thr") or 1e-6), metallic, magnetic, slab)
    nstep = int(control.get("nstep") or 50)
    if calc in ("relax", "vc-relax"):
        est.ionic_steps = int(min(nstep, round(8 + 2 * math.sqrt(max(n_atoms or 1, 1)))))
    elif calc in ("md", "vc-md"):
        est.ionic_steps = nstep
    elif calc in ("nscf", "bands"):
        est.ionic_steps = 1
    iterations = est.scf_iterations + 0.6 * est.scf_iterations * max(est.ionic_steps - 1, 0)
    if calc in ("nscf", "bands"):
        iterations = 4            # one diagonalization to full accuracy, ~ a few Davidson sweeps
    n_smooth = int(np.prod(est.fft_smooth))
    w = work(est.nks, est.nbnd * npol, est.npw * gfact, n_smooth, est.nkb, est.gamma)
    spw = seconds_per_work or DEFAULT_SECONDS_PER_WORK
    est.calibration = calibration
    eff = efficiency(layout.ranks, layout.threads)
    est.seconds_per_iteration = spw * w / eff
    est.seconds = STARTUP_SECONDS + est.seconds_per_iteration * (iterations + 1)   # +1: initial wavefunctions

    # parallel layout
    cores = cores or available_cores()
    memory_mb = memory_mb if memory_mb is not None else available_memory_mb()
    est.suggested, est.suggestion_text = suggest_layout(est, species, values, cores, memory_mb, nspin, npol, gfact)
    if layout.pools > est.nks:
        est.warnings.append(f"{layout.pools} pools for {est.nks} k-points: pw.x stops (some pools would have no "
                            "k-point)")
    elif layout.pools > 1 and est.nks % layout.pools:
        est.notes.append(f"{est.nks} k-points over {layout.pools} pools: unbalanced (some pools have one more)")
    if layout.ranks % max(layout.pools, 1):
        est.warnings.append(f"{layout.ranks} MPI processes are not a multiple of {layout.pools} pools")
    if layout.ranks * layout.threads > cores:
        est.warnings.append(f"{layout.ranks} processes × {layout.threads} threads = "
                            f"{layout.ranks * layout.threads} > {cores} cores: oversubscribed, much slower")
    per_pool = layout.ranks // max(layout.pools, 1)
    if per_pool > est.fft[2]:
        est.warnings.append(f"{per_pool} processes per pool but only {est.fft[2]} FFT planes: use pools or "
                            "fewer processes")
    if memory_mb and est.ram_total > 0.85 * memory_mb:
        est.warnings.append(f"~{format_mb(est.ram_total)} needed in total, {format_mb(memory_mb)} available: "
                            "fewer processes (more threads), more pools are worse; or lower cutoffs/k-points")
    return est


def memory_report(est, species, values, layout, nspin, npol, gfact):
    """MB per process, by item, following pw.x's memory_report (estimates of the dynamical RAM)."""
    control, electrons = values.get("CONTROL", {}), values.get("ELECTRONS", {})
    pools = max(int(layout.pools), 1)
    nproc_bgrp = max(int(layout.ranks) // pools, 1)
    npwx_l = est.npw / nproc_bgrp
    ntyp = max(len(species), 1)
    nks_pool = max(int(math.ceil(est.nks / pools)), 1)
    disk_io = control.get("disk_io", "default")
    calc = control.get("calculation", "scf")
    io_level = {"high": 2, "medium": 1, "low": 0, "nowf": -1, "none": -1}.get(
        disk_io, 0 if calc in ("scf", "relax", "md", "vc-relax", "vc-md") else 1)
    nk = 1 if (io_level > 0 or nks_pool == 1) else nks_pool + 1
    nbnd = est.nbnd
    diag = electrons.get("diagonalization", "david")
    nbndx = 2 * nbnd if diag == "david" else nbnd
    ngm = est.ngm / nproc_bgrp
    ngm_g = est.ngm
    nnr = int(np.prod(est.fft)) / nproc_bgrp
    ngl = max(ngm_g ** (1 / 3) * 3, 1)
    nkb = est.nkb
    ram = {}
    ram["wavefunctions"] = COMPLEX * nbnd * npol * npwx_l * nk
    ram["structure factor, G-vectors"] = (COMPLEX * ngm * ntyp + REAL * ngl * ntyp + REAL * ngm * 4 + INT * ngm * 7
                                          + INT * (est.ngms / nproc_bgrp) * 2)
    ram["projectors (vkb)"] = COMPLEX * nkb * npwx_l
    lmaxkb = max((sp.lmax for sp in species), default=1)
    nbetam = max((sp.n_beta for sp in species), default=4)
    lmaxq = 2 * lmaxkb + 1
    cell_factor = 2.0 if calc in ("vc-relax", "vc-md") else 1.0
    nqxq = int((math.sqrt(est.ecutrho) / 0.01 + 4) * cell_factor)
    ram["qrad"] = REAL * nqxq * nbetam * (nbetam + 1) / 2 * lmaxq * ntyp
    scf_size = (COMPLEX * ngm + REAL * nnr) * nspin
    lscf = calc not in ("nscf", "bands")
    ram["densities, potentials"] = (3 * scf_size + COMPLEX * (nnr + ngm * (1 + ntyp)) + REAL * nnr * (2 + nspin)
                                    + (scf_size if lscf else 0))
    ramk = 0.0
    if lscf and io_level < 2:
        ramk = COMPLEX * ngm * nspin * 2 * int(electrons.get("mixing_ndim", 8) or 8)
    ram["mixing"] = ramk
    # largest temporary workspace (Davidson or wavefunction initialization)
    h = COMPLEX / gfact * 3 * nbndx ** 2 + COMPLEX / gfact * nkb * npol * nbnd
    if diag == "david":
        h += COMPLEX * nbndx * npol * npwx_l * (3 if est.ultrasoft else 2)
    maxbnd = max(est.natomwfc, nbnd)
    init = COMPLEX * npwx_l * maxbnd * (npol + 1) + REAL * maxbnd * (3 * maxbnd + 1)
    work = max(h, init)
    if est.ultrasoft:
        nh = max((sp.n_projectors for sp in species), default=8)
        maxnij = nh * (nh + 1) / 2
        maxnab = max((sp.count for sp in species if sp.ultrasoft), default=1)
        ngm_l = ngm_g / pools / nproc_bgrp
        work = max(work, REAL * ngm_l * (lmaxq * lmaxq + 1) + COMPLEX * (ngm * nspin + ngm_l * (maxnab + maxnij + 1)))
    ram["Davidson / initialization workspace"] = work
    if mem := (INT * 2 * ngm_g + REAL * ngm_g):
        total = sum(ram.values())
        if mem > total:                       # gathering all the G-vectors on one process (not smallmem)
            ram["global G-vector arrays"] = mem - total
    return {k: v / MB for k, v in ram.items()}


def suggest_layout(est, species, values, cores, memory_mb, nspin, npol, gfact):
    """(Layout, explanation): MPI processes on all cores, as many k-point pools as fit in memory (pools scale
    best), OpenMP threads only when memory forces fewer processes."""
    cores = max(int(cores), 1)
    best = None
    for ranks in range(cores, 0, -1):
        threads = max(cores // ranks, 1)
        for pools in sorted({d for d in range(1, ranks + 1) if ranks % d == 0 and d <= est.nks}, reverse=True):
            per_pool = ranks // pools
            if per_pool > max(est.fft[2], 1):
                continue
            layout = Layout(ranks, threads, pools)
            mem = sum(memory_report(est, species, values, layout, nspin, npol, gfact).values()) * ranks
            if memory_mb and mem > 0.8 * memory_mb:
                continue
            balance = (est.nks % pools == 0)
            score = efficiency(ranks, threads) * (1.15 if pools > 1 else 1.0) ** math.log2(pools) \
                * (1.0 if balance else 0.9)
            if best is None or score > best[0]:
                best = (score, layout, mem)
        if best is not None and ranks < cores // 4:
            break
    if best is None:
        return Layout(1, cores, 1), (f"Even 1 process may not fit in memory (~{format_mb(est.ram_per_process)} per "
                                     "process): lower the cutoffs or k-points")
    _score, layout, mem = best
    text = (f"{layout.ranks} MPI process{'es' if layout.ranks > 1 else ''}"
            + (f" in {layout.pools} k-point pools (-nk {layout.pools})" if layout.pools > 1 else "")
            + (f", {layout.threads} OpenMP threads each" if layout.threads > 1 else "")
            + f": ~{format_mb(mem)} in total.")
    if est.nks == 1 and layout.ranks > 1:
        text += " One k-point: plane waves and FFT planes are distributed over the processes."
    elif layout.pools > 1:
        text += " Pools split the k-points: almost perfect scaling, more memory per process."
    return layout, text


# --------------------------------------------------------------------------------------------
# Machine
# --------------------------------------------------------------------------------------------

def available_cores():
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def available_memory_mb():
    """Memory available now (MemAvailable of /proc/meminfo), else the physical memory."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / MB
    except (ValueError, OSError, AttributeError):
        return None


# --------------------------------------------------------------------------------------------
# Calibration from previous outputs
# --------------------------------------------------------------------------------------------

def _seconds(text):
    """'1h 2m', '3m45.67s', '12.34s' -> seconds."""
    total = 0.0
    for value, unit in re.findall(r"([\d.]+)\s*([hms])", text):
        total += float(value) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


def output_sizes(text):
    """Sizes and timing of a finished pw.x run read from its output, or None."""
    if "Program PWSCF" not in text[:5000]:
        return None
    m = re.search(r"PWSCF\s*:.*?CPU\s+(.*?)WALL", text)
    if not m or "JOB DONE" not in text[-3000:]:
        return None
    wall = _seconds(m.group(1))
    get = lambda pat, conv=float, default=None: (conv(re.search(pat, text).group(1))
                                                 if re.search(pat, text) else default)
    procs = get(r"running on\s+(\d+)\s+processors", int, 1)
    threads = get(r"Threads/MPI process:\s+(\d+)", int, 1)
    nks = get(r"number of k points=\s*(\d+)", int)
    nbnd = get(r"number of Kohn-Sham states=\s*(\d+)", int)
    ecut = get(r"kinetic-energy cutoff\s*=\s*([\d.]+)", float)
    volume = get(r"unit-cell volume\s*=\s*([\d.]+)", float)
    smooth = re.search(r"Smooth grid:.*?FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)", text) \
        or re.search(r"Dense\s+grid:.*?FFT dimensions: \(\s*(\d+),\s*(\d+),\s*(\d+)\)", text)
    if not (nks and nbnd and ecut and volume and smooth and wall > 0):
        return None
    gamma = "gamma-point specific algorithms are used" in text
    n_smooth = int(np.prod([int(x) for x in smooth.groups()]))
    npw = volume / (6 * np.pi ** 2) * ecut ** 1.5 / (2 if gamma else 1)
    # projectors: 'N beta functions with: l(1) = 0 ...' per species, atoms per species from the positions
    labels = re.findall(r"^\s*\d+\s+(\S+)\s+tau\(\s*\d+\)", text, re.M)
    per_type = {}
    for block in re.finditer(r"PseudoPot\.\s*#\s*\d+ for (\S+)\s+read from file.*?(?=PseudoPot\.|atomic species|$)",
                             text, re.S):
        ls = [int(x) for x in re.findall(r"l\(\s*\d+\)\s*=\s*(\d+)", block.group(0))]
        per_type[block.group(1)] = sum(2 * l + 1 for l in ls)
    nkb = sum(per_type.get(lb, 8) for lb in labels) or 8
    iterations = len(re.findall(r"^\s*iteration #", text, re.M)) or 1
    if "Band Structure Calculation" in text:
        iterations = 4                        # nscf/bands: as in `estimate`
    if re.search(r"atomic species\s+magnetization|^\s*total magnetization", text, re.M):
        nks *= 2                              # pw.x prints the k-points of one spin
    w = work(nks, nbnd, npw * (2 if gamma else 1), n_smooth, nkb, gamma)
    return {"wall": wall, "procs": procs, "threads": threads, "work": w * (iterations + 1), "iterations": iterations}


def _cache_path():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "snow", "qe_cost_calibration.json")


def find_outputs(roots, limit=300, depth=3):
    """pw.x outputs (*.pwo, *.out) under the run folders, newest first."""
    found = []
    for root in roots:
        root = os.path.expanduser(root or "")
        if not root or not os.path.isdir(root):
            continue
        base = root.rstrip(os.sep).count(os.sep)
        for dirpath, dirnames, filenames in os.walk(root):
            if dirpath.count(os.sep) - base >= depth:
                dirnames[:] = []
            dirnames[:] = [d for d in dirnames if not d.startswith(".") and not d.endswith(".save")
                           and d not in ("out", "tmp")]
            for name in filenames:
                if name.endswith((".pwo", ".pw.out", ".scf.out", ".relax.out")):
                    found.append(os.path.join(dirpath, name))
            if len(found) > 4 * limit:
                break
    found = sorted(set(found), key=lambda p: -os.path.getmtime(p) if os.path.exists(p) else 0)
    return found[:limit]


def calibrate(paths, cache=True):
    """(seconds per work unit and core, number of runs used) from finished pw.x outputs (median), or (None, 0).

    Results per file are cached in ~/.cache/snow/qe_cost_calibration.json while the file is unchanged."""
    store = {}
    path = _cache_path()
    if cache and os.path.exists(path):
        try:
            with open(path) as f:
                store = json.load(f)
        except (OSError, ValueError):
            store = {}
    values, changed = [], False
    for p in paths:
        try:
            st = os.stat(p)
        except OSError:
            continue
        key = f"{os.path.abspath(p)}:{st.st_mtime_ns}:{st.st_size}"
        if key not in store:
            try:
                with open(p, errors="replace") as f:
                    sizes = output_sizes(f.read())
            except OSError:
                sizes = None
            store[key] = None
            if sizes and sizes["work"] > 0 and sizes["wall"] > STARTUP_SECONDS * 2:
                eff = efficiency(sizes["procs"], sizes["threads"])
                store[key] = (sizes["wall"] - STARTUP_SECONDS) * eff / sizes["work"]
            changed = True
        if store[key]:
            values.append(store[key])
    if cache and changed:
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                json.dump(store, f)
        except OSError:
            pass
    if not values:
        return None, 0
    return float(np.median(values)), len(values)


def species_for_cost(elements, infos, labels=None):
    """`Species` list from the elements of the structure and {element: UPFInfo or None}."""
    from snow.build.magnetism import nominal_valence
    elements = list(np.asarray(elements).astype(str))
    out = []
    for el in dict.fromkeys(elements):
        info = infos.get(el)
        count = elements.count(el)
        zv = getattr(info, "z_valence", None)
        if not zv or zv != zv:
            zv = float(nominal_valence(el))
        if info is not None and info.beta_l:
            out.append(Species(count, zv, info.n_projectors, info.n_atomic_wfc or 4, len(info.beta_l),
                               max(info.beta_l), info.pseudo_type in ("US", "PAW")))
        else:      # unknown file: a typical norm-conserving potential with s, p (and d for transition metals)
            d = el in _TRANSITION
            out.append(Species(count, zv, 18 if d else 8, 9 if d else 4, 6 if d else 4, 2 if d else 1, False))
    return out


_TRANSITION = set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg La Ce".split())
