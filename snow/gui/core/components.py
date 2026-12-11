"""Components installed and managed by pySNOW: simulation codes (Quantum ESPRESSO, LAMMPS, GPAW, SIESTA, xtb),
tools (POV-Ray, Tachyon, ffmpeg) and machine-learning potentials (MACE, GRACE), in one conda environment owned by pySNOW
(``~/.local/share/pySNOW/env``), created with micromamba from conda-forge (and pip for packages only on PyPI).

pySNOW stays a small Python package: the codes are installed on demand, are found by the Run pages like any
other installation (the environment is searched first and its bin directory is added to PATH), and can be
removed again. micromamba is used from PATH/conda installations if present, else its official static binary is
downloaded into ``~/.local/share/pySNOW/bin``.

Licences: the codes are distributed by conda-forge/PyPI under their own licences (GPL for QE, LAMMPS, SIESTA,
GPAW, xtb; MIT for MACE...). Proprietary codes (VASP) and gated model weights (fairchem UMA) are never installed.
"""

import glob
import io
import os
import platform
import shutil
import sys
import tarfile
import urllib.request
from dataclasses import dataclass, field

MICROMAMBA_URL = "https://micro.mamba.pm/api/micromamba/{platform}/latest"
# statically linked sTDA-xTB programs and their parameter files (not packaged on conda-forge)
STDA_RELEASE = "https://github.com/grimme-lab/xtb4stda/releases/download/v1.0"
STDA_RAW = "https://raw.githubusercontent.com/grimme-lab/xtb4stda/master"
STDA_SOLVENTS = ["acetone", "acetonitrile", "benzene", "ch2cl2", "chcl3", "cs2", "dmso", "ether", "h2o", "methanol",
                 "thf", "toluene"]
PYTHON_VERSION = "3.11"


@dataclass
class Component:
    key: str
    title: str
    description: str
    conda: list = field(default_factory=list)      # conda-forge match specs
    pip: list = field(default_factory=list)        # installed with the environment's pip afterwards
    executables: list = field(default_factory=list)  # files in the environment's bin that show it is installed
    modules: list = field(default_factory=list)    # or Python packages of the environment
    size: str = ""
    licence: str = ""
    mpi_specs: dict = field(default_factory=dict)  # conda spec -> spec of the MPI build
    platforms: tuple = ("linux", "darwin")
    used_by: list = field(default_factory=list)    # codes of the Run pages (pw.x, lammps, siesta, python)
    downloads: list = field(default_factory=list)  # (url, file name, executable): files saved in tools_dir(key)


COMPONENTS = {c.key: c for c in [
    Component("qe", "Quantum ESPRESSO", "Plane-wave DFT: pw.x, projwfc.x, pp.x, dos.x, bands.x (input dialog, "
              "electronic structure workflow, live runs).", ["qe"], executables=["pw.x", "projwfc.x"],
              size="≈ 150 MB (MPI build)", licence="GPL-2.0", used_by=["pw.x"]),
    Component("lammps", "LAMMPS", "Classical molecular dynamics with EAM/MEAM/Tersoff/SW potentials and "
              "OpenKIM (LAMMPS dialog, live runs).", ["lammps"], executables=["lmp", "lmp_serial", "lmp_mpi"],
              size="≈ 200 MB", licence="GPL-2.0", mpi_specs={"lammps": "lammps=*=*openmpi*"}, used_by=["lammps"]),
    Component("gpaw", "GPAW", "Real-space / plane-wave PAW DFT in Python, with ASE (GPAW scripts). PAW datasets "
              "are downloaded by the GPAW dialog.", ["gpaw", "ase"], modules=["gpaw"], size="≈ 400 MB",
              licence="GPL-3.0", mpi_specs={"gpaw": "gpaw=*=*openmpi*"}, used_by=["python"]),
    Component("siesta", "SIESTA", "Localized-orbital DFT (SIESTA dialog).", ["siesta"], executables=["siesta"],
              size="≈ 100 MB", licence="GPL-3.0", mpi_specs={"siesta": "siesta=*=*openmpi*"},
              used_by=["siesta"]),
    Component("xtb", "xtb / tblite", "Semi-empirical tight binding (GFN1/GFN2-xTB) as an ASE calculator for "
              "fast relaxations, MD and basin hopping of molecules and clusters.", ["tblite-python", "ase"],
              modules=["tblite"], size="≈ 60 MB", licence="LGPL-3.0", used_by=["python"]),
    Component("mace", "MACE", "Machine-learning interatomic potentials (MACE-MP foundation models, CPU build of "
              "PyTorch) for the ML-potential tools: protocols, NEB, phonons, adsorption, stability.",
              ["ase", "pip"], pip=["torch --index-url https://download.pytorch.org/whl/cpu", "mace-torch"],
              modules=["mace"], size="≈ 1 GB", licence="MIT (model weights: see their cards)",
              used_by=["python"]),
    Component("grace", "GRACE", "Graph atomic cluster expansion potentials (TensorFlow) for the ML-potential "
              "tools.", ["ase", "pip"], pip=["tensorpotential"], modules=["tensorpotential"], size="≈ 1.5 GB",
              licence="ASL / see the package", used_by=["python"]),
    Component("povray", "POV-Ray", "Ray tracer for publication images and movies.", ["povray"],
              executables=["povray"], size="≈ 20 MB", licence="AGPL-3.0"),
    Component("tachyon", "Tachyon", "Ray tracer of VMD: ambient occlusion, outlines, depth cueing; fast with "
              "1e5-1e6 atoms (render dialog and movie export).", ["tachyon"], executables=["tachyon"],
              size="≈ 5 MB", licence="BSD-3-Clause"),
    Component("stda", "sTDA-xTB (UV/Vis)", "xtb4stda and stda (Grimme lab): UV/Vis absorption spectra of molecules "
              "and clusters with simplified TDA on an xTB ground state (xTB electronic properties task).",
              executables=["xtb4stda", "stda"], size="≈ 70 MB", licence="LGPL-3.0", platforms=("linux",),
              downloads=[(f"{STDA_RELEASE}/xtb4stda", "xtb4stda", True), (f"{STDA_RELEASE}/stda_v1.6.1", "stda", True),
                         (f"{STDA_RAW}/.param_stda1.xtb", ".param_stda1.xtb", False),
                         (f"{STDA_RAW}/.param_stda2.xtb", ".param_stda2.xtb", False)]
              + [(f"{STDA_RAW}/.param_gbsa_{s}", f".param_gbsa_{s}", False) for s in STDA_SOLVENTS]),
    Component("bader", "Bader charge analysis (Henkelman)", "Static bader program: grid-based Bader charges from "
              "density cubes (better than the built-in numpy partition, which is used without it).",
              downloads=[("https://theory.cm.utexas.edu/henkelman/code/bader/download/bader_lnx_64.tar.gz", "bader",
                          True)], size="≈ 1 MB", licence="GPL", platforms=("linux",)),
    Component("pymbar", "pymbar (REGC phase diagrams)", "Multistate Bennett acceptance ratio: reweighting of the "
              "replica-exchange GCMC samples into smooth surface phase diagrams.", ["pymbar"], modules=["pymbar"],
              size="≈ 20 MB", licence="MIT", used_by=["python"]),
    Component("larch", "xraylarch (EXAFS)", "X-ray absorption analysis with FEFF 6/8 (EXAFS of structures and MD "
              "trajectories).", ["xraylarch"], modules=["larch"], size="≈ 300 MB", licence="BSD / MIT",
              used_by=["python"]),
    Component("ffmpeg", "ffmpeg", "Video encoder for MP4/GIF movie export.", ["ffmpeg"], executables=["ffmpeg"],
              size="≈ 60 MB", licence="LGPL/GPL"),
    Component("mpi", "OpenMPI", "mpirun for parallel runs of the MPI builds above.", ["openmpi"],
              executables=["mpirun"], size="≈ 30 MB", licence="BSD"),
]}


# --------------------------------------------------------------------------------------------
# Locations
# --------------------------------------------------------------------------------------------

def data_root():
    base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    return os.path.join(base, "pySNOW")


def env_prefix():
    return os.environ.get("SNOW_ENV_PREFIX") or os.path.join(data_root(), "env")


def bin_dirs(prefix=None):
    prefix = prefix or env_prefix()
    if sys.platform == "win32":
        return [prefix, os.path.join(prefix, "Library", "bin"), os.path.join(prefix, "Scripts")]
    return [os.path.join(prefix, "bin")]


def env_python(prefix=None):
    prefix = prefix or env_prefix()
    return os.path.join(prefix, "python.exe") if sys.platform == "win32" else os.path.join(prefix, "bin", "python")


def env_exists(prefix=None):
    return os.path.isfile(env_python(prefix))


def tools_dir(key):
    """Folder of a downloaded component (e.g. sTDA)."""
    return os.path.join(data_root(), "tools", key)


def activate():
    """Put the managed environment's bin (and the folders of downloaded tools) first in PATH (POV-Ray, ffmpeg,
    LAMMPS, mpirun, xtb4stda found by shutil.which)."""
    paths = os.environ.get("PATH", "").split(os.pathsep)
    dirs = [tools_dir(c.key) for c in COMPONENTS.values() if c.downloads]
    if env_exists():
        dirs += bin_dirs()
    for d in reversed(dirs):
        if os.path.isdir(d) and d not in paths:
            paths.insert(0, d)
    os.environ["PATH"] = os.pathsep.join(paths)
    return env_exists()


# --------------------------------------------------------------------------------------------
# Status
# --------------------------------------------------------------------------------------------

def _site_packages(prefix):
    pattern = os.path.join(prefix, "Lib", "site-packages") if sys.platform == "win32" else \
        os.path.join(prefix, "lib", "python3*", "site-packages")
    return glob.glob(pattern)


def is_installed(component, prefix=None):
    if component.downloads:
        return all(os.path.isfile(os.path.join(tools_dir(component.key), name)) for _, name, _ in component.downloads)
    prefix = prefix or env_prefix()
    if not env_exists(prefix):
        return False
    for exe in component.executables:
        for d in bin_dirs(prefix):
            if os.path.isfile(os.path.join(d, exe)) or os.path.isfile(os.path.join(d, exe + ".exe")):
                return True
    for mod in component.modules:
        for sp in _site_packages(prefix):
            if os.path.isdir(os.path.join(sp, mod)) or glob.glob(os.path.join(sp, mod + "*.so")):
                return True
    return False


def supported(component):
    return any(sys.platform.startswith(p) for p in component.platforms)


def disk_usage(prefix=None):
    """Bytes used by the managed environment."""
    total = 0
    for root, _dirs, files in os.walk(prefix or env_prefix()):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


# --------------------------------------------------------------------------------------------
# micromamba
# --------------------------------------------------------------------------------------------

def conda_platform():
    system = sys.platform
    machine = platform.machine().lower()
    arm = machine in ("arm64", "aarch64")
    if system.startswith("linux"):
        return "linux-aarch64" if arm else ("linux-ppc64le" if machine == "ppc64le" else "linux-64")
    if system == "darwin":
        return "osx-arm64" if arm else "osx-64"
    if system == "win32":
        return "win-64"
    raise RuntimeError(f"Unsupported platform {system}/{machine}")


def find_micromamba():
    """A micromamba (or mamba/conda) executable: pySNOW's own, PATH, or conda installations."""
    own = os.path.join(data_root(), "bin", "micromamba.exe" if sys.platform == "win32" else "micromamba")
    if os.path.isfile(own):
        return own
    for name in ("micromamba", "mamba", "conda"):
        found = shutil.which(name)
        if found:
            return found
    home = os.path.expanduser("~")
    for p in ("micromamba/bin/micromamba", ".local/bin/micromamba", "miniforge3/bin/mamba", "mambaforge/bin/mamba",
              "miniconda3/bin/conda", "anaconda3/bin/conda"):
        if os.path.isfile(os.path.join(home, p)):
            return os.path.join(home, p)
    return None


def download_micromamba(log=print, timeout=300):
    """Download the static micromamba binary of this platform into ~/.local/share/pySNOW/bin."""
    url = MICROMAMBA_URL.format(platform=conda_platform())
    log(f"Downloading micromamba from {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "pySNOW"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read()
    name = "Library/bin/micromamba.exe" if sys.platform == "win32" else "bin/micromamba"
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:bz2") as tar:
        member = tar.getmember(name)
        content = tar.extractfile(member).read()
    target = os.path.join(data_root(), "bin", os.path.basename(name))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, "wb") as f:
        f.write(content)
    os.chmod(target, 0o755)
    log(f"micromamba saved to {target}")
    return target


# --------------------------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------------------------

def _manager_args(manager):
    """Flags of the package manager (micromamba, mamba or conda) for a prefix and conda-forge."""
    return ["-y", "-c", "conda-forge", "--override-channels"]


def download_component(key, log=print, timeout=300):
    """Download the files of a component into tools_dir(key) (atomically: a failed download leaves nothing)."""
    comp = COMPONENTS[key]
    target = tools_dir(key)
    os.makedirs(target, exist_ok=True)
    for url, name, executable in comp.downloads:
        log(f"Downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "pySNOW"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
        if url.endswith((".tar.gz", ".tgz")):          # the file `name` inside an archive
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
                member = next((m for m in tar.getmembers() if m.isfile() and os.path.basename(m.name) == name),
                              None)
                if member is None:
                    raise RuntimeError(f"{name} not found in {url}")
                data = tar.extractfile(member).read()
        path = os.path.join(target, name)
        with open(path + ".part", "wb") as f:
            f.write(data)
        os.replace(path + ".part", path)
        if executable:
            os.chmod(path, 0o755)
    log(f"{comp.title} saved in {target}")
    return True


def install_commands(keys, manager, prefix=None, mpi=False):
    """[(description, argv, env)] installing the components `keys` (creating the environment if needed); argv is a
    function of the log for the downloaded components."""
    prefix = prefix or env_prefix()
    downloads = [(f"Downloading {COMPONENTS[k].title}", (lambda log, k=k: download_component(k, log)), {})
                 for k in keys if COMPONENTS[k].downloads]
    keys = [k for k in keys if not COMPONENTS[k].downloads]
    if not keys:
        return downloads
    comps = [COMPONENTS[k] for k in keys]
    specs = []
    for c in comps:
        for spec in c.conda:
            spec = c.mpi_specs.get(spec, spec) if mpi else spec
            if spec not in specs:
                specs.append(spec)
    if mpi and "openmpi" not in specs and any(c.mpi_specs for c in comps):
        specs.append("openmpi")
    env = {"MAMBA_ROOT_PREFIX": os.path.join(data_root(), "mamba"), "CONDA_PKGS_DIRS":
           os.path.join(data_root(), "pkgs")}
    steps = []
    if env_exists(prefix):
        steps.append(("Installing " + ", ".join(c.title for c in comps),
                      [manager, "install", "-p", prefix] + _manager_args(manager) + specs, env))
    else:
        steps.append(("Creating the pySNOW environment with " + ", ".join(c.title for c in comps),
                      [manager, "create", "-p", prefix] + _manager_args(manager)
                      + [f"python={PYTHON_VERSION}", "pip"] + specs, env))
    for c in comps:
        for spec in c.pip:
            steps.append((f"pip: {spec.split()[0]}",
                          [env_python(prefix), "-m", "pip", "install", "--upgrade"] + spec.split(), {}))
    return downloads + steps


def remove_commands(keys, manager, prefix=None):
    prefix = prefix or env_prefix()
    steps = [(f"Removing {COMPONENTS[k].title}",
              (lambda log, k=k: (shutil.rmtree(tools_dir(k), ignore_errors=True), log(f"Removed {tools_dir(k)}"),
                                 True)[-1]), {}) for k in keys if COMPONENTS[k].downloads]
    keys = [k for k in keys if not COMPONENTS[k].downloads]
    comps = [COMPONENTS[k] for k in keys]
    conda_names = []
    for c in comps:
        for spec in c.conda:
            name = spec.split("=")[0]
            if name not in ("ase", "pip") and name not in conda_names:
                conda_names.append(name)
    env = {"MAMBA_ROOT_PREFIX": os.path.join(data_root(), "mamba")}
    pip_names = [p.split()[0] for c in comps for p in c.pip if p.split()[0] != "torch"]
    if pip_names:
        steps.append(("pip uninstall", [env_python(prefix), "-m", "pip", "uninstall", "-y"] + pip_names, {}))
    if conda_names:
        steps.append(("Removing " + ", ".join(c.title for c in comps),
                      [manager, "remove", "-p", prefix, "-y"] + conda_names, env))
    return steps


def remove_environment(prefix=None):
    shutil.rmtree(prefix or env_prefix(), ignore_errors=True)


def run_steps(steps, log=print, cancelled=None):
    """Run the commands, streaming their output to `log`; returns True if all succeeded."""
    import subprocess
    for title, argv, env in steps:
        if callable(argv):                     # done in Python (downloads)
            log(f"=== {title}")
            try:
                argv(log)
            except Exception as err:
                log(f"Failed: {type(err).__name__}: {err}")
                return False
            continue
        log(f"=== {title}\n$ {' '.join(argv)}")
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                                env=dict(os.environ, **env))
        for line in proc.stdout:
            log(line.rstrip())
            if cancelled is not None and cancelled():
                proc.terminate()
        proc.wait()
        if proc.returncode != 0:
            log(f"Failed (exit code {proc.returncode})")
            return False
    activate()
    return True


def main(argv=None):
    """Command line: python -m snow.gui.core.components {list, install, remove, path} [components] [--mpi]."""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m snow.gui.core.components",
                                     description="Simulation codes and tools managed by pySNOW")
    parser.add_argument("action", choices=["list", "install", "remove", "path"])
    parser.add_argument("components", nargs="*", help=", ".join(COMPONENTS))
    parser.add_argument("--mpi", action="store_true", help="MPI builds of LAMMPS and SIESTA")
    args = parser.parse_args(argv)
    if args.action == "path":
        print(env_prefix())
        return 0
    if args.action == "list":
        for c in COMPONENTS.values():
            state = "installed" if is_installed(c) else ("unsupported" if not supported(c) else "-")
            print(f"{c.key:8s} {state:12s} {c.size:22s} {c.title}")
        return 0
    unknown = [k for k in args.components if k not in COMPONENTS]
    if unknown or not args.components:
        parser.error(f"choose components among: {', '.join(COMPONENTS)}")
    downloads_only = all(COMPONENTS[k].downloads for k in args.components)
    manager = None if downloads_only else (find_micromamba() or download_micromamba())
    steps = install_commands(args.components, manager, mpi=args.mpi) if args.action == "install" else \
        remove_commands(args.components, manager)
    return 0 if run_steps(steps) else 1


if __name__ == "__main__":
    sys.exit(main())
