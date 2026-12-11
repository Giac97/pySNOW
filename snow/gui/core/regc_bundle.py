"""Cluster bundle of a REGC run: a self-contained folder to copy to a cluster, run there (SLURM job or any shell)
and bring back. It holds the inputs of the run (regc_config.json, structure.xyz, run_regc.py and the calculator
module), the potential files (copied, the LAMMPS commands rewritten to the copies), a copy of pySNOW's REGC
package (snow/regc, pure Python: no pySNOW installation needed on the cluster), a SLURM script and a shell script.
Back home, open regc.json of the folder in pySNOW (File → Open) to see the results.
"""

import glob
import json
import os
import re
import shutil

SLURM = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --time={time_limit}
#SBATCH --output=slurm_%j.out
{sbatch_extra}
# pySNOW REGC run: {cpus} worker processes on one node (replicas run in parallel). Needs a Python with numpy,
# scipy, ASE (and the LAMMPS Python module for LAMMPS potentials, pymbar for the phase diagram).
cd "$SLURM_SUBMIT_DIR"
{setup}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
{python} -u run_regc.py > run.log 2>&1
"""

LOCAL = """#!/bin/bash
# pySNOW REGC run on this machine (any Linux box with the Python packages of submit.slurm)
cd "$(dirname "$0")"
{setup}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
{python} -u run_regc.py > run.log 2>&1
"""

README = """pySNOW REGC cluster bundle ({gas} on {formula}, {calculator})

1. Copy this folder to the cluster (e.g. rsync -a {name}/ cluster:runs/{name}/).
2. Edit the environment lines of submit.slurm if needed (module load / conda activate), then:
       sbatch submit.slurm
   or, on any machine:  bash run_local.sh
   Progress: tail -f run.log. A clean stop (the samples so far are analyzed): touch STOP_SNOW
3. Copy the folder back and open regc.json in pySNOW (File → Open); the trajectories, final states and the
   re-analysis (another grid) work as for a run started from pySNOW.

The REGC code is in pysnow_lib/ (a copy of snow/regc); the potential files are in potentials/.
Python packages needed: numpy, scipy, ase; lammps (Python module) for LAMMPS potentials; pymbar for the analysis.
"""


def _copy_potentials(cfg, folder):
    """Copy the potential files named in the calculator settings into potentials/ (relative paths in the config)."""
    calc = cfg["calculator"]
    os.makedirs(os.path.join(folder, "potentials"), exist_ok=True)
    copied = {}

    def copy(path):
        if path not in copied:
            target = os.path.join("potentials", os.path.basename(path))
            shutil.copy(path, os.path.join(folder, target))
            copied[path] = target
        return copied[path]

    if calc.get("potential") and os.path.isfile(calc["potential"]):
        calc["potential"] = copy(calc["potential"])
    commands = []
    for cmd in calc.get("pair_commands") or []:
        words = []
        for w in re.findall(r'"[^"]*"|\S+', cmd):
            path = w.strip('"')
            words.append(copy(path) if os.path.isabs(path) and os.path.isfile(path) else w)
        commands.append(" ".join(words))
    if commands:
        calc["pair_commands"] = commands
    return list(copied.values())


def _copy_package(folder):
    import snow
    import snow.regc
    lib = os.path.join(folder, "pysnow_lib", "snow")
    os.makedirs(os.path.join(lib, "regc"), exist_ok=True)
    open(os.path.join(lib, "__init__.py"), "w").close()
    src = os.path.dirname(os.path.abspath(snow.regc.__file__))
    for path in glob.glob(os.path.join(src, "*.py")) + glob.glob(os.path.join(src, "*.md")):
        shutil.copy(path, os.path.join(lib, "regc", os.path.basename(path)))


def write_bundle(folder, files, cpus=16, time_limit="24:00:00", job_name="regc", python="python",
                 setup="", sbatch_extra="", formula=""):
    """Write the bundle in `folder` from the task files of the REGC dialog; returns the README text."""
    os.makedirs(folder, exist_ok=True)
    cfg = json.loads(files["regc_config.json"])
    cfg["protocol"]["workers"] = int(cpus)
    potentials = _copy_potentials(cfg, folder)
    for name, text in files.items():
        if name == "regc_config.json":
            continue
        path = os.path.join(folder, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
    with open(os.path.join(folder, "regc_config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    with open(os.path.join(folder, "run_regc.py"), "w") as f:
        f.write("import os\nimport sys\n\n"
                "os.chdir(os.path.dirname(os.path.abspath(__file__)))\n"
                "sys.path.insert(0, os.path.abspath('pysnow_lib'))\n"
                "os.environ['PYTHONPATH'] = sys.path[0] + os.pathsep + os.environ.get('PYTHONPATH', '')\n\n"
                "from snow.regc.driver import main\n\nmain('regc_config.json')\n")
    _copy_package(folder)
    fmt = dict(job_name=job_name, cpus=int(cpus), time_limit=time_limit, python=python, setup=setup.strip(),
               sbatch_extra="\n".join(f"#SBATCH {x.strip()}" if not x.strip().startswith("#SBATCH") else x.strip()
                                      for x in sbatch_extra.splitlines() if x.strip()))
    with open(os.path.join(folder, "submit.slurm"), "w") as f:
        f.write(SLURM.format(**fmt))
    with open(os.path.join(folder, "run_local.sh"), "w") as f:
        f.write(LOCAL.format(**fmt))
    os.chmod(os.path.join(folder, "run_local.sh"), 0o755)
    text = README.format(gas=cfg["gas"]["species"], formula=formula or ("the nanoparticle" if cfg["geometry"].get("kind") == "cluster" else "the slab"), calculator=cfg["calculator"]["type"],
                         name=os.path.basename(os.path.abspath(folder)))
    if potentials:
        text += "\nPotential files: " + ", ".join(os.path.basename(p) for p in potentials) + "\n"
    with open(os.path.join(folder, "README.txt"), "w") as f:
        f.write(text)
    return text


__all__ = ["write_bundle"]
