"""SIESTA, LAMMPS and GPAW input generators (validated with siesta 5.4, LAMMPS and GPAW 26 during development)."""

import os
import shutil
import subprocess

import numpy as np
import pytest
from scipy.spatial.distance import pdist

from snow.gui.core import Frame, gpaw_input, lammps_input, potentials, pseudos, qe, siesta

RGL = os.path.join(os.path.dirname(__file__), "AuAu.rgl")


def slab():
    pos = np.array([[0, 0, 5], [1.4, 1.4, 5], [0, 1.4, 7], [1.4, 0, 7], [0.7, 0.7, 9]], float)
    return Frame(["Pd", "Pd", "Pd", "Pd", "O"], pos, box=np.diag([2.8, 2.8, 20.0]), pbc=(True, True, False),
                 properties={"Selection": np.array([1, 1, 0, 0, 0])})


def fcc_au(n=3, a=4.08):
    g = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]])
    cells = np.array(np.meshgrid(*[range(n)] * 3, indexing="ij")).reshape(3, -1).T
    return Frame(["Au"] * (4 * n ** 3), ((cells[:, None] + g[None]) * a).reshape(-1, 3), box=np.eye(3) * n * a,
                 pbc=(True,) * 3)


# --- SIESTA -----------------------------------------------------------------------------------

def test_siesta_fdf(tmp_path):
    values = siesta.default_values()
    values["Run"].update({"SystemLabel": "slab", "MD.TypeOfRun": "CG", "MD.Steps": 5})
    values["Electronic"]["Spin"] = "polarized"
    psml = tmp_path / "Pd.x.psml"
    psml.write_text("<psml/>")
    species = [siesta.SiestaSpecies("Pd", str(psml), 0.5), siesta.SiestaSpecies("O", "", 0.0)]
    text = siesta.fdf_input(slab(), values, species, qe.StructureOptions(fix_selected=True),
                            qe.KPoints(mode="spacing", spacing=0.3), extra="SaveRho T")
    assert "%block ChemicalSpeciesLabel\n    1  46  Pd\n    2   8  O\n" in text
    assert "XC.functional            GGA" in text and "XC.authors               PBE" in text
    assert "%block Geometry.Constraints\n  atom 1 2\n" in text
    assert "%block DM.InitSpin\n      1  +0.500\n      2  +0.500" in text
    assert "MD.TypeOfRun             CG" in text and "MD.LengthTimeStep" not in text
    assert "    8   0   0  0.0\n    0   8   0  0.0\n    0   0   1  0.0" in text   # one k-point along the vacuum
    assert text.rstrip().endswith("SaveRho T")
    assert siesta.pseudo_targets(species) == {"Pd.psml": str(psml)}


def test_siesta_single_point_has_no_md_keys():
    text = siesta.fdf_input(slab(), siesta.default_values(), [siesta.SiestaSpecies("Pd"), siesta.SiestaSpecies("O")],
                            qe.StructureOptions(), qe.KPoints(mode="gamma"))
    assert "kgrid" not in text and "MD.TypeOfRun             CG" in text and "MD.Steps                 0" in text


# --- LAMMPS -----------------------------------------------------------------------------------

def test_lammps_box_preserves_geometry():
    rng = np.random.default_rng(0)
    cell = np.array([[3.0, 0.2, 0.1], [0.5, 3.2, 0.3], [0.4, 0.6, 3.5]])
    frac = rng.random((6, 3))
    lx, ly, lz, xy, xz, yz, new = lammps_input.lammps_box(cell)
    assert np.allclose(new[0, 1:], 0) and new[1, 2] == 0
    assert np.allclose(pdist(frac @ cell), pdist(frac @ new))
    assert abs(np.linalg.det(new)) == pytest.approx(abs(np.linalg.det(cell)))


def test_lammps_files():
    frame = slab()
    structure = qe.StructureOptions(fix_selected=True)
    data = lammps_input.data_file(frame, structure)
    assert "5 atoms" in data and "2 atom types" in data and "1 106.4200  # Pd" in data and "xy xz yz" not in data
    values = lammps_input.default_values()
    pot = lammps_input.LammpsPotential("eam/alloy", files=["/x/PdO.eam.alloy"])
    script = lammps_input.input_script(frame, values, pot, structure)
    assert "boundary        p p s" in script and "pair_coeff      * * PdO.eam.alloy Pd O" in script
    assert "group           fixed id 1 2" in script and "minimize" in script
    values["Run"]["task"] = "md npt"
    with pytest.raises(ValueError, match="NPT"):
        lammps_input.input_script(frame, values, pot, structure)
    values["Run"]["task"] = "md nvt"
    script = lammps_input.input_script(frame, values, pot, structure)
    assert "velocity        mobile create 300" in script and "fix             integrate mobile nvt" in script


def test_lammps_pair_styles():
    types = ["Au", "Pt"]
    pairs = {(a, b): potentials.SMATBPair(2.88, 10.0, 4.0, 0.2, 1.8, 4.0, 5.0)
             for a, b in (("Au", "Au"), ("Pt", "Pt"), ("Au", "Pt"))}
    lines = lammps_input.pair_lines(lammps_input.LammpsPotential("smatb", smatb=pairs), types)
    assert lines[0] == "pair_style      smatb" and len(lines) == 4
    lj = lammps_input.pair_lines(lammps_input.LammpsPotential("lj/cut", lj={"Au": (0.1, 2.6), "Pt": (0.2, 2.5)}),
                                 types)
    assert lj[-1] == "pair_modify     mix arithmetic"
    with pytest.raises(ValueError, match="single element"):
        lammps_input.pair_lines(lammps_input.LammpsPotential("eam", files=["Au_u3.eam"]), types)
    meam = lammps_input.pair_lines(lammps_input.LammpsPotential("meam", files=["library.meam", "AuPt.meam"]), types)
    assert meam[1] == "pair_coeff      * * library.meam Au Pt AuPt.meam Au Pt"


def test_rgl_eam_fs_table():
    from snow.io.potential import read_rgl
    rgl = read_rgl(RGL)
    lines = potentials.rgl_eam_fs(RGL, ["Au"], nr=2001, nrho=1001).splitlines()
    nrho, drho, nr, dr, cutoff = lines[4].split()
    nrho, nr, drho, dr = int(nrho), int(nr), float(drho), float(dr)
    values = np.array([float(x) for line in lines[6:] for x in line.split()])
    embed, dens, rphi = values[:nrho], values[nrho:nrho + nr], values[nrho + nr:]
    assert len(rphi) == nr and float(cutoff) == pytest.approx(rgl["cut_end"])
    assert np.allclose(embed, -np.sqrt(np.arange(nrho) * drho))
    r = np.arange(nr) * dr
    d0 = rgl["dist"][0]
    assert np.interp(d0, r, dens) == pytest.approx(rgl["qsi"][0] ** 2, rel=1e-4)
    assert np.interp(d0, r, rphi) / d0 == pytest.approx(2 * rgl["a"][0], rel=1e-4)
    assert dens[-1] == 0 and rphi[-1] == 0


def _lammps():
    for name in ("lmp", "lmp_serial", "lmp_mpi"):
        exe = shutil.which(name)
        if exe and subprocess.run([exe, "-h"], capture_output=True).returncode == 0:
            return exe
    return None


@pytest.mark.skipif(_lammps() is None, reason="no working LAMMPS executable")
def test_rgl_in_lammps_matches_direct_evaluation(tmp_path):
    frame = fcc_au()
    values = lammps_input.default_values()
    values["Run"]["task"] = "single point"
    pot = lammps_input.LammpsPotential("rgl", rgl_file=RGL)
    (tmp_path / "structure.data").write_text(lammps_input.data_file(frame, qe.StructureOptions()))
    (tmp_path / "in.lammps").write_text(lammps_input.input_script(frame, values, pot, qe.StructureOptions()))
    for name, text in lammps_input.generated_potential(pot, frame).items():
        (tmp_path / name).write_text(text)
    out = subprocess.run([_lammps(), "-in", "in.lammps"], cwd=tmp_path, capture_output=True, text=True)
    energy = float(out.stdout.split("Final potential energy:")[1].split()[0])
    assert energy / frame.n_atoms == pytest.approx(-3.7641724305, abs=1e-6)


def test_potential_files(tmp_path):
    assert potentials.elements_from_name("CuZr_mm.eam.fs") == ["Cu", "Zr"]
    assert potentials.elements_from_name("Fe_Ackland_Mishin.eam.fs") == ["Fe"]
    assert potentials.elements_from_name("PdHHe.eam.he") == ["Pd", "H", "He"]
    assert potentials.matches_style("Au_u3.eam", "eam") and not potentials.matches_style("x.eam.alloy", "eam")
    setfl = tmp_path / "AuPt.eam.alloy"
    setfl.write_text("c\nc\nc\n2 Au Pt\n10 0.1 10 0.1 5.0\n")
    assert potentials.file_elements(str(setfl), "eam/alloy") == ["Au", "Pt"]
    funcfl = tmp_path / "Pt_u3.eam"
    funcfl.write_text("comment\n78 195.08 3.92 fcc\n")
    assert potentials.file_elements(str(funcfl), "eam") == ["Pt"]
    pairs = potentials.smatb_from_rgl(RGL)
    assert pairs[("Au", "Au")].p == pytest.approx(10.229) and pairs[("Au", "Au")].rc2 == pytest.approx(4.99)


# --- GPAW -------------------------------------------------------------------------------------

@pytest.mark.parametrize("task", gpaw_input.TASKS)
def test_gpaw_script_compiles_with_minimal_imports(task):
    values = gpaw_input.default_values()
    values["Task"]["task"] = task
    values["Calculator"]["spinpol"] = True
    text = gpaw_input.script(slab(), values, qe.StructureOptions(fix_selected=True), qe.KPoints(mode="spacing"),
                             gpaw_input.GPAWOptions(magmoms={"Pd": 0.5}))
    compile(text, "gpaw_run.py", "exec")
    assert "FixAtoms(indices=[0, 1])" in text and "set_initial_magnetic_moments" in text
    assert ("from ase.optimize import BFGS" in text) == task.startswith("relax")
    assert ("from ase import units" in text) == task.startswith("md")
    assert ("FrechetCellFilter" in text) == (task == "relax atoms + cell")
    assert ("'point_group': False" in text) == (task != "single point")


def test_gpaw_dataset_generation_and_structure():
    values = gpaw_input.default_values()
    values["Calculator"]["xc"] = "PBEsol"
    text = gpaw_input.script(slab(), values, qe.StructureOptions(), qe.KPoints(mode="gamma"),
                             gpaw_input.GPAWOptions(generate=("Pd", "O"), setup_dir="/data/setups"))
    assert "Generator(symbol, xcname='PBEsol'" in text and "setup_paths.insert(0, '/data/setups')" in text
    assert "kpts=(1, 1, 1)" in text
    from snow.gui.core.io import XYZSource
    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".xyz", delete=False) as f:
        f.write(gpaw_input.structure_xyz(slab(), qe.StructureOptions()))
    frame = XYZSource(f.name).get_frame(0)
    os.unlink(f.name)
    assert frame.pbc == (True, True, False) and np.allclose(frame.box, slab().box)


def test_gpaw_relax_cell_needs_pw():
    values = gpaw_input.default_values()
    values["Calculator"]["mode"] = "lcao"
    values["Task"]["task"] = "relax atoms + cell"
    with pytest.raises(ValueError, match="plane wave"):
        gpaw_input.script(slab(), values, qe.StructureOptions(), qe.KPoints(), gpaw_input.GPAWOptions())


# --- pseudopotential files --------------------------------------------------------------------

def test_siesta_pseudo_info(tmp_path):
    psml = tmp_path / "O.psml"
    psml.write_text('<psml><pseudo-atom-spec atomic-label="O" z-pseudo="6.0"><exchange-correlation>'
                    '<libxc-info><functional name="x" type="exchange" id="116"/></libxc-info>'
                    '</exchange-correlation></pseudo-atom-spec></psml>')
    info = pseudos.siesta_pseudo_info(str(psml))
    assert (info.element, info.functional, info.z_valence) == ("O", "PBEsol", 6.0)
    psf = tmp_path / "Pd.psf"
    psf.write_text("Pd pb nrl pcec\n" + "x" * 200)
    assert pseudos.siesta_pseudo_info(str(psf)).functional == "PBE"


def test_gpaw_setup_lookup(tmp_path):
    (tmp_path / "Pd.PBE.gz").write_text("")
    (tmp_path / "Pd.LDA.gz").write_text("")
    assert pseudos.gpaw_setup_file("Pd", "LDA", [str(tmp_path)]).endswith("Pd.LDA.gz")
    assert pseudos.gpaw_setup_file("Pd", "PBEsol", [str(tmp_path)]).endswith("Pd.PBE.gz")  # flagged by the GUI
    assert pseudos.gpaw_setup_file("O", "PBE", [str(tmp_path)]) is None
