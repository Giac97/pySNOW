
<h1>
  <img src="images/logo.png" width="100" valign="middle">
  pySNOW
</h1>


`pySNOW` (a Python Suite for the NanO-World), is written in the [Python](https://www.python.org/) programming language with the aim of providing a user friendly integrated set of tools for the analysis of atomic configurations originating from Molecular Dynamics and other atomistic simulations. 

It is developed following a list of principles - namely ease of use, ease of modification, independence (from many complex packages), and integrability (with other simulation and analysis codes). 

The package supports data import, preprocessing, and analysis through dedicated routines, ultimately enabling the extraction of relevant structural and physical properties.

<p align="center">
  <img src="images/workflow.png" alt="pySNOW workflow" height="300">
</p>

<p align="center">
  A schematic representation of the pySNOW workflow.
</p>


## Documentation

The documentation is available here: [documentation](https://nanomlms.github.io/pySNOW_Docs/).


## Installation

Snow can be installed in a python environment with `pip`. Please follow our [installation tutorial](https://nanomlms.github.io/pySNOW_Docs/install/).

### System and software requirements

System requirements should be light - many analyses run well on a laptop computer. PySNOW is a python library - the only software requirements are

```
python>=3.9
numpy
scipy
```

Some optional dependencies are: `pytest` for testing, `tqdm` for visualizing progress in looped calculations. PySNOW is also proficuously coupled with the I/O modules of packages such as `ase`, which offers a plethora of formats to read data from - this data can be then directly analyzed with pySNOW.

### Simulation codes installed by pySNOW

The GUI can install the codes it drives in its own environment (`~/.local/share/pySNOW/env`, created with
micromamba from conda-forge; no administrator rights needed): Quantum ESPRESSO, LAMMPS, GPAW, SIESTA, xtb/tblite,
MACE and GRACE ML potentials, POV-Ray, Tachyon, ffmpeg and OpenMPI. Use *Tools → Install simulation codes and tools*, the
*Install…* button of any Run page, or the command line:

```
python -m snow.gui.core.components list
python -m snow.gui.core.components install qe mace povray    # --mpi for MPI builds of LAMMPS/SIESTA
```

Installed programs are found automatically together with any other installation (PATH, conda environments).
VASP and gated model weights (fairchem UMA) are not installed.

### (Optional) tests

We recommend running tests to check everything is working properly after installing pySNOW. A few automated tests can be done using the `pytest` package (an extra, optional dependence):

```
pip install pytest
cd tests
pytest
```

## Graphical interface

pySNOW ships an optional, OVITO-like graphical interface to visualize structures and trajectories and to build
analysis pipelines interactively. Install the extra dependencies (PySide6, pyvista, pyvistaqt, matplotlib) and launch it:

```
pip install "snow[gui]"
snow-gui structure.xyz            # or: python -m snow.gui
snow-gui movie.xyz --pipeline my_pipeline.json
```

On Linux, `snow-gui --install-desktop` (or Help → Add pySNOW to the application menu) installs a launcher with
the pySNOW icon, which is also shown in the dock and in Alt+Tab; `--uninstall-desktop` removes it.

- **Data sources**: XYZ / extended XYZ (single frames or movies, read lazily; `Lattice`, `pbc`, extra columns and
  numeric comment values are parsed), LAMMPS dump and data files, CIF (symmetry expanded), volumetric files (cube,
  CHGCAR, XSF), and any format readable by ASE if it is installed.
- **Pipeline**: modifiers are applied from top to bottom and can be reordered, duplicated or disabled. Each step is cached,
  so changing one parameter only recomputes the modifiers below it. Computations run in the background and can be
  interrupted. Neighbour cutoffs are preset from the nearest-neighbour distance of the loaded structure.
- **Modifiers** wrap the pySNOW routines: coordination number, atop GCN (also strained/surface only), bridge and hollow
  adsorption sites, CNA patterns and signatures, Steinhardt parameters, strain, LAE, PDDF (per element pair),
  g(r), distance from the center of mass, layer profiles, histograms, SAXS, shape descriptors, Pt ORR activity, MSD,
  adsorbate placement (library of common molecules or custom xyz, on atop/bridge/hollow or selected sites);
  plus expression selection, compute property, delete selected, rotations/centering, element assignment and color coding.
- **Data inspector**: per-atom table with expression filter (e.g. `CN < 9 and Element == "Au"`), global attributes,
  data tables with plots, adsorption sites and time series of any attribute over the whole trajectory.
- **Viewport**: fast shaded atoms or high quality physically based rendering (metallic materials, environment
  lighting, shadows), per-atom ambient occlusion and outlines that work with any number of atoms, supersampling,
  bonds, simulation cell, adsorption sites, picking (click an atom to inspect it), trajectory playback, snapshots
  and publication-quality images rendered with [POV-Ray](https://www.povray.org/) or
  [Tachyon](http://jedi.ks.uiuc.edu/~johns/tachyon/) (the VMD look: ambient occlusion, outlines, depth cueing; fast
  with 1e5-1e6 atoms). Scenes can also be exported for path tracing: a Blender (Cycles) scene rendered in the
  background with its progress shown, glTF/OBJ for other renderers, or OSPRay through VTK.
- **Quantum ESPRESSO**: generate pw.x input files from the configuration on screen (one page per namelist/card,
  Monkhorst-Pack grids from a k-point spacing or density, fixed atoms from the selection, vacuum boxes for clusters),
  pick pseudopotentials by library/functional/type and download the missing ones (pslibrary, PseudoDojo, SG15) with
  suggested cutoffs; open pw.x outputs to follow relaxations and MD (energies, forces, stress, magnetization, SCF
  convergence), also while the calculation is running. The pw.x dialog explains every input key (help pane and
  tooltips from INPUT_PW, with a diff against the pw.x defaults), estimates the cost before running (plane waves,
  FFT grids, memory per process, wall time and a suggested MPI/pool/OpenMP layout), suggests settings from the
  structure (bulk, slab, molecule; metal or insulator), restarts or continues previous runs, and has symmetry tools
  (space group, primitive and standard cells, symmetrization, ibrav). Nudged elastic band runs with neb.x.
- **Quantum ESPRESSO tasks** run as live multi-step workflows, each with its results panel: densities, potentials
  and ELF (pp.x), DOS/PDOS and bands, TDDFPT optical spectra, equation of state (Birch-Murnaghan, Vinet, Murnaghan),
  elastic constants (C_ij, Voigt-Reuss-Hill moduli, Born stability), surface energies, work functions with the
  dipole correction, adsorption energies, effective masses at the band edges, orbital-projected ("fat") bands,
  Bader charges, bonding analysis (Löwdin charges, bond indices, LOBSTER ICOHP), charge density differences and
  simulated STM images (Tersoff-Hamann). STM, fat bands with band unfolding and Bader charges also run with GPAW.
- **SIESTA, LAMMPS, GPAW**: the same "Inputs" menu generates SIESTA .fdf files (with PseudoDojo PSML
  pseudopotentials), LAMMPS input scripts and data files (EAM/MEAM/Tersoff/SW potentials from the LAMMPS repository,
  RGL potentials, Lennard-Jones, OpenKIM) and GPAW Python scripts (relaxations and MD with ASE; PAW datasets
  downloaded or generated when missing).
- **Build**: multi-shell icosahedral clusters shell by shell (Mackay, Bergman, chiral and anti-Mackay shells,
  `snow.build.icosahedra`, after Canestrari et al., Nat. Commun. 16, 1655 (2025)), and clusters, surface slabs and
  bulk crystals with the ASE builders, molecules from SMILES (RDKit) or PubChem; modifiers to replicate cells,
  generate random substitutional alloys, find interstitial sites and insert interstitial defects, and rattle atoms.
  Interfaces by lattice matching (Zur & McGill: slab on slab, 2D material on a substrate) and supported clusters;
  structures made seamlessly periodic at the cell faces; explicit solvation (periodic box or droplet) and
  solvation shells cut from MD frames.
- **Surface phase diagrams** (`snow.regc`): replica-exchange grand canonical Monte Carlo of a gas on the slab or
  nanoparticle on screen (Zhou, Scheffler & Ghiringhelli, Phys. Rev. B 100, 174106 (2019)) with LAMMPS, ASE or
  machine-learning potentials; MBAR phase diagrams of the coverage against T and p (or μ), isotherms, replica
  trajectories and convergence; re-analysis without simulating again; self-contained bundles to run on a cluster.
- **Transport**: diffusion of any trajectory (windowed MSD per species and direction, diffusion coefficients with
  error bars, VACF and vibrational DOS, Arrhenius fits over several runs) and Green-Kubo thermal conductivity from
  LAMMPS heat flux outputs.
- **Structure maps**: SOAP descriptors of the frames of a trajectory (or of the atoms of one frame) embedded in 2D
  (PCA, t-SNE, UMAP), with clusters and farthest-point sampling; click a point to go to its frame.
- **Databases**: search OPTIMADE databases (Materials Project, OQMD, NOMAD, Alexandria, COD, JARVIS, AFLOW,
  Materials Cloud, ...) and open the structures found.
- **Live simulations** from the GUI with LAMMPS, pw.x, SIESTA, GPAW and machine-learning potentials (MACE, fairchem
  UMA, GRACE, xTB or any ASE calculator): the trajectory is shown and analysed while it is written, with pause, clean
  stop and kill. Multi-stage protocols (minimize, heat, anneal/quench with temperature ramps) and basin-hopping global
  optimization with atom exchanges for the chemical ordering of alloys. NEB, vibrations/phonons (with IR spectra
  and thermochemistry: ZPE, H, S, G) and adsorption energies on all distinct sites with ML potentials; structure
  comparison (RMSD with atom matching, isomer search).
- **xTB** (tblite): charge, spin, implicit solvent (ALPB/GBSA) and electronic temperature for every run; electronic
  properties (Mulliken charges, Wiberg bond orders, dipole, orbitals and HOMO-LUMO gap, Fukui indices and vertical
  IP/EA for reactive sites) with the atoms colored by them; UV/Vis absorption and ECD spectra with sTDA-xTB,
  Boltzmann-averaged over conformers or averaged over MD snapshots; Raman (qualitative); training sets for
  machine-learning potentials from MD at several temperatures, ready for MACE fine-tuning.
- **Spectroscopy and reporting**: EXAFS (FEFF via xraylarch) averaged over MD snapshots with comparison to measured
  χ(k); XPS core-level shifts by ΔSCF with GPAW; methods paragraph, references (BibTeX) and HTML/PDF reports of any
  run.
- Initial magnetic moments and charges for DFT inputs (`snow.build.magnetism`): oxidation states by charge balance,
  d/f spin-only moments of ions, coordination dependent moments of magnetic metals, ferro/antiferromagnetic orders.
- **Porous materials** (`snow.porous`): CIF import with symmetry and disorder handling, search and download from
  MOFX-DB (CoRE MOF, hMOF, ...) and the Crystallography Open Database, pore analysis (LCD, PLD, void fraction,
  surface area, pore size distribution, channel dimensionality, accessible channels drawn in the viewport), building
  blocks and net topology of MOFs, framework checks and solvent removal, GCMC adsorption isotherms run live (or
  RASPA2 inputs), framework stability (cell relaxation and bulk modulus) with ML potentials.
- **Electronic structure** (`snow.electronic`): cube, CHGCAR/LOCPOT/ELFCAR and XSF volumetric data with
  isosurfaces (orbitals, density differences), slices, planar averages and work functions; projected DOS
  (projwfc.x, DOSCAR) with d-band centres; band structures (pw.x, bands.x, EIGENVAL) with band gaps; a Quantum
  ESPRESSO workflow from the structure on screen ((relax) → scf → nscf → projwfc.x → bands) run live from the GUI.
- **Batch processing and trajectory statistics**: apply a pipeline to many files in parallel and collect the
  results in one table; time series with running and block averages, correlation times, equilibration detection.
- **Editing and usability**: pick atoms to measure distances, angles and dihedrals; delete, move (also by
  dragging), add or change atoms as an undoable pipeline step; undo/redo; sessions; movie export (MP4/GIF, viewport
  or POV-Ray/Tachyon with several frames rendered in parallel, with attribute overlays); embedded Python console; command palette (F1) and modifier search (Ctrl+K);
  start page with examples; dockable, restorable layout; timing, warnings and progress on every pipeline step.
  Movies render in a background queue, so the main window stays usable.
- **Appearance and accessibility**: eleven built-in themes (dark, light, midnight, nord, dracula, solarized dark
  and light, graphite, paper, high contrast dark and light) and custom themes (every color, accent, font size,
  corner radius, spacing density) previewed live on the whole interface, saved, exported and imported as JSON
  (View → Theme…). Secondary text, errors, warnings and success messages are adjusted to the WCAG AA contrast of
  4.5:1 on every background they appear on, also in custom themes with hand-picked colors, and so is text on the
  accent color. Buttons, inputs, lists, tables, tabs and sliders show keyboard focus, with hover, pressed and
  disabled states kept distinct from it; status messages carry a symbol (⚠, ✓) as well as a color.
- **Simulation outputs**: pw.x, SIESTA, GPAW and LAMMPS outputs open as trajectories of their steps, with a run
  panel (energy, forces/temperature and SCF convergence) that follows running calculations.
- **Export**: processed frames/trajectories as extended XYZ, tables as CSV, pipelines as JSON and as a standalone
  Python script using pySNOW, so that analyses set up in the GUI can be rerun in batch.

To extend the GUI (new analyses, file formats, builders, simulation codes, panels), see the
[developer manual](docs/developer_manual.md).

The pipeline core (`snow.gui.core`) does not depend on Qt, so saved pipelines can also be applied from Python:

```python
from snow.gui.core import Pipeline
pipeline = Pipeline.load("my_pipeline.json")
frame, statuses = pipeline.evaluate(0)
print(frame.attributes, frame.properties["CN"])
```

## How to cite
To cite pySNOW you can refer to the following DOI: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20307346.svg)](https://doi.org/10.5281/zenodo.20307346)



