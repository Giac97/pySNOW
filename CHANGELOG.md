# 23/03/2026

## Snow descriptors
- Added support for periodic boundary conditions (PBC).

## PDDF
- Refactored PDDF-by-element calculations:
  - the function now requires two elements as input,
  - homo-PDDF calculations can be obtained by passing the same element twice,
  - hetero-PDDF calculations can be obtained by passing two different elements.
- Merged `chemical_pddf` and `hetero_pddf` into a single unified function.
- Removed the standalone `chemical_pddf` and `hetero_pddf` functions.

## Bug fixes
- Fixed several bugs, mainly affecting SAXS and PDDF.

## io.xyz
- Added support for reading XYZ movies.
- Added support for trajectories with a varying number of atoms per configuration.

# 30/04/2026

## add_molecule
- Refactored `add_molecule`.
- Added support for placing arbitrary molecules with custom orientations and angles on selected adsorption sites.
- Added functions to compute locally normal surface directions for different use cases.

## Documentation and maintenance
- General bug fixes.
- Expanded documentation.

# 14/05/2026

## coordination.py
- Standardized phantom atom handling across all functions.
- Unified the default format for returned sites.

## distributions.py
- Standardized argument ordering to `(element, coordination)` across all functions.

## Package restructuring
- Removed the `build` package.
- Moved `add_molecule.py` to the `catalysis` package.
- Moved `rototranslation.py` from `build` to `misc`.
- Merged the `lbl.py` subpackage into `distributions.py`.

## New adsorption tools (`catalysis/add_molecule.py`)
- Added support for placing adsorbed atoms and molecules on user-selected sites defined by XYZ coordinates.
- Added molecular orientation control through azimuthal and polar angles.
- Added a function to cover a specified percentage of a nanoparticle surface with adsorbates.
- Expanded tutorials with new examples and usage instructions.

## New ORR module
- Added `Pt_ORR.py` to the `catalysis` package.
- Implemented tools to calculate:
  - current,
  - mass activity,
  - specific activity
  for Pt nanoparticles following the methodology of Rossi, Baletto et al.

## read_xyz
- Added support for reading additional columns from input files.

## io.py
- Extended `read_ordered_LAMMPS_dump` with:
  - support for custom coordinate columns for non-standard dump styles,
  - optional reordering of dump files when atomic indices are available.

## utils
- Added a function to retrieve coordinates by element.

## Bug fixes
- Fixed a bug in the PDDF implementation.

## References
- Added literature references for the CNA and CNAP methods.

## Cleanup
- Removed all index frames.

## Documentation
- Expanded and added several tutorials.

# 02/10/2026

## Graphical interface
- Added `snow.gui`, an OVITO-like graphical interface (`snow-gui` command, optional `gui` dependencies) to visualize
  structures and trajectories and to build, save and apply analysis pipelines of pySNOW descriptors.
- Pipelines can be exported as standalone pySNOW Python scripts.

## Performance
- `peratom_steinhardt` is vectorized over all bonds: ~30x faster (108k atoms: 95 s -> 3 s), identical results.
- CNA (`calculate_cna_fast`, `cna_peratom`, `cnap_peratom`) computes the (r, s) signatures with sparse matrix
  products and the longest chain t once per class of identical common-neighbour graphs: 4-35x faster
  (108k atoms: 46 s -> 5 s), identical results (same pairs, order and signatures).

## Adsorbates
- New `snow.catalysis.molecules`: a library of adsorbates (O, H, N, C, OH, CO, NO, O2, N2, H2O, OOH, NH3, CH3, CO2,
  benzene) ready for `add_molecule`, typical bond lengths, and `site_height` to place anchors on bridge/hollow sites.
- `add_molecule`: new `surface_sites` and `cover_sites` (cover user-chosen sites); `cover_surface` accepts a `seed`
  for reproducible coverages and `verbose`. Overlaps are now checked only between each new molecule and the atoms
  already present, so substrates whose radii overlap no longer reject every molecule.
- Periodic boundary conditions in `add_molecule`: `surface_sites`/`cover_surface` accept `pbc` and `box`, surface
  normals and overlap checks use the minimum image convention, so periodic slabs are covered only on their real
  surfaces (no molecules on the box faces). Sites without a well defined outward direction are skipped.
- GUI: new "Add adsorbates" modifier, with periodic boundaries (enabled automatically for periodic cells,
  honouring per-direction pbc flags such as slabs periodic only in x and y) and a filter on the facing direction
  (e.g. only the top surface of a slab).
- GUI: modern dark and light themes (switchable, remembered between sessions) with line icons, gradient viewport
  background and themed plots.
- GUI: high quality images rendered with POV-Ray (File → Render with POV-Ray, or `snow.gui.core.povray` from Python):
  same view, colors and radii as the viewport, glossy/metallic/matte/plastic materials, soft shadows, optional
  radiosity, transparent background and color bar / element legend overlay.
- GUI: the POV-Ray dialog previews the viewport with the region that will be rendered (any image size or aspect
  ratio renders exactly the highlighted frame).
- GUI: Quantum ESPRESSO pw.x input generator (File → Quantum ESPRESSO input, or `snow.gui.core.qe` from Python) for
  the configuration on screen, with one page per block (&CONTROL, &SYSTEM, &ELECTRONS, &IONS, &CELL, ATOMIC_SPECIES,
  cell and positions, K_POINTS): pseudopotential lookup in pseudo_dir, vacuum boxes for isolated systems, fixed atoms
  from the selection, and Monkhorst-Pack grids set by hand or from a k-point spacing, a density (ASE convention) or
  k-points per reciprocal atom (pymatgen convention), with one k-point along non-periodic directions.
- Pseudopotentials (`snow.gui.core.pseudos`): choose library (pslibrary 1.0.0 PAW/US, PseudoDojo 0.4 standard or
  stringent NC, SG15 ONCV NC), functional (PBE, PBEsol, LDA) and type; search and download missing files into
  pseudo_dir; read element, functional, type, valence and suggested cutoffs from UPF (v1/v2) headers; suggest
  ecutwfc/ecutrho; warn about mixed functionals.
- Input generators for SIESTA (`snow.gui.core.siesta`: .fdf with species, basis, spin, constraints and k-grid;
  PseudoDojo PSML pseudopotentials searched/downloaded and copied as `<Label>.psml`), LAMMPS
  (`snow.gui.core.lammps_input`: data file in the restricted triclinic form, input script for minimization or
  NVE/NVT/NPT/Langevin MD; potentials `snow.gui.core.potentials`: eam, eam/alloy, eam/fs, meam, tersoff, sw files from
  local LAMMPS installations or the LAMMPS repository, RGL files tabulated exactly as eam/fs or written for smatb,
  Lennard-Jones, OpenKIM) and GPAW (`snow.gui.core.gpaw_input`: Python script with only the needed imports,
  calculator, structure loading, ASE optimizers or MD integrators; PAW datasets located, downloaded, or generated
  by the script for functionals without distributed datasets). In the GUI they are grouped in the new "Inputs"
  menu together with the Quantum ESPRESSO generator.
- New `snow.build.icosahedra`: shell-by-shell construction of multi-component icosahedral clusters (Canestrari,
  Nelli, Ferrando, Nat. Commun. 16, 1655 (2025)) from the icobuild code: Caspar-Klug (MC, BG, chiral) and anti-Mackay
  shells, chirality classes, path rules, magic numbers (Mackay and Eq. 4) and the optimal size mismatch of Eq. 3.
  With respect to icobuild: CK shell radii use sin(2π/5) as in Eq. 2 (they were 0.618 times too small), and
  anti-Mackay shells with even m (e.g. (3,3), (3,5), (5,5)) are complete and symmetric (one row of atoms per edge
  was missing), as well as m = n odd (e.g. (4,6), which failed).
- Live LAMMPS runs in the GUI: "Run in pySNOW" in the LAMMPS input generator writes the inputs in a run directory,
  starts LAMMPS (executables detected in PATH and conda/mamba environments and checked with `lmp -h`: version, MPI,
  OpenMP, pair styles; MPI processes and OpenMP threads) and follows the trajectory in the viewport while it is
  written, with the pipeline applied to every new frame (modifiers that already changed the simulated structure are
  disabled). Console, thermo and run plots update live; pause/resume (all processes, including MPI ranks), clean stop
  (`fix halt` on a STOP file, the rest of the script is executed) and kill. Text dumps are read incrementally
  (`DumpFollower`).
- New `snow.build.magnetism`: initial magnetic moments, oxidation states and charges for DFT. Atoms bonded to
  anions get formal oxidation states by charge balance with common oxidation states (mixed valence distributed with
  a bond valence proxy, e.g. Fe3O4) and the spin-only moment of their d/f shell (high spin 3d, low spin Co3+/Ni3+ and
  4d/5d, square planar d8); magnetic metals get bulk moments enhanced towards free-atom ones at low coordination;
  ferromagnetic or antiferromagnetic (alternating (hkl) layers or nearest neighbours) orders, with checks of
  compatibility with the cell. GUI modifier "Initial moments & oxidation states" and a "Magnetism & charges" page in
  the Quantum ESPRESSO (species split into Fe1, Fe2…, starting_magnetization from the pseudopotential valence,
  starting_charge), SIESTA (DM.InitSpin per atom) and GPAW (initial_magmoms in the structure file) generators.
- Fixed: SIESTA single point inputs wrote `MD.TypeOfRun none`, rejected by SIESTA 5; now CG with `MD.Steps 0`.
- New `snow.build.modify`: replicate (supercells), random substitutional alloys (fractions per element, exact or
  probabilistic, on a host element or a selection), interstitial sites (largest empty spheres between atoms, merged
  and classified as tetrahedral/octahedral/...; periodic, slab or cluster) with random insertion of interstitial
  atoms, and rattling. Available in the GUI as the Replicate, Substitutional alloy, Interstitial sites & defects
  and Rattle modifiers.
- New `snow.build.molecule`: molecules from SMILES (RDKit 3D embedding and force field, optional) or from PubChem
  (3D conformers by CID, name or SMILES), also in the GUI "Build" menu.
- GUI "Build" menu: icosahedral shells (with presets, path checks and optimal mismatch), and ASE clusters
  (Mackay icosahedron, Marks decahedron, truncated octahedron, FCC clusters, Wulff construction), surface slabs
  (fcc/bcc/hcp/diamond and general (hkl) slabs) and bulk crystals (`snow.gui.core.builders`, ASE optional).
- Output readers for SIESTA (stdout + .ANI trajectory), GPAW (txt, new and classic formats) and LAMMPS (dump + log
  thermo), sharing a code-independent run model (`snow.gui.core.run_output`) with the pw.x reader: all open as
  trajectories with energies, forces, stress, magnetization, temperature and SCF convergence in the run panel.
- Quantum ESPRESSO outputs (`snow.gui.core.qe_output`): pw.x outputs (scf, relax, vc-relax, md; also unfinished or
  still running) open as trajectories of the ionic steps, with energies, forces (shown as arrows), stress,
  magnetization, MD temperature and the SCF convergence of every step; a "QE run" panel shows status, energy, force
  and SCF plots and a table of the steps, and running calculations are reloaded automatically.
- GUI: high quality rendering mode with physically based materials (metallic atoms, studio environment
  lighting, ambient occlusion); the modifier list is scrollable.
- Live DFT runs: "Run in pySNOW" in the Quantum ESPRESSO, SIESTA and GPAW generators writes the inputs (and
  pseudopotentials) in a run directory, starts the code (pw.x, siesta, or a Python with GPAW, detected in PATH and
  conda/mamba environments, newest version of the required package first; MPI processes and threads) and shows the
  relaxation/MD steps in the viewport while they are written. Clean stop: pw.x `<prefix>.EXIT`, a stop file checked
  by the GPAW script at every step; SIESTA is terminated. The run panel shows "stopped on request" or "killed".
- ML potentials / ASE runs (`snow.gui.core.ase_run`, Inputs → ML potentials / ASE): a Python script with MACE-MP or
  a MACE model file, fairchem UMA, GRACE foundation models, xTB (tblite), EMT or custom code as the calculator,
  running a protocol of stages, followed live in the viewport (extended XYZ trajectory with energies, forces,
  temperature and time; it opens as a run with energy and temperature plots).
- Multi-stage protocols (ASE and LAMMPS, "protocol (stages)" task): minimizations (optionally with the cell), MD
  with a constant temperature or a linear ramp T start → T end (heating, annealing, quenching; Langevin, Bussi/CSVR
  or NVE, velocities kept between MD stages), with presets (relax, MD, anneal, melting ramp). To continue a run,
  start a protocol from any of its frames.
- Global optimization (ASE engine): basin hopping between local minima with random displacements and, for alloys,
  exchanges of atoms of different elements (chemical ordering), Metropolis acceptance; best structure in best.xyz.
- Quantum ESPRESSO generator: `ion_dynamics`/`cell_dynamics` not allowed for the chosen calculation (e.g. langevin
  left from an MD when switching to relax) are replaced by valid ones in the GUI and rejected by `pw_input`.
- Input generators: periodic structures always start from their own cell (the vacuum box used for the previous
  isolated structure is no longer restored).
- Interactive editing in the viewport: Ctrl/Shift+click picks several atoms, with the distance, angle or dihedral
  of 2-4 picked atoms shown in the viewport and status bar (minimum image for periodic cells,
  `snow.gui.core.geometry`); Edit menu to delete, move, add atoms, change their element or select them; move mode
  (Ctrl+M) drags the picked atoms parallel to the screen. Edits are stored in an "Edit atoms" pipeline modifier, so
  they can be undone, saved with the pipeline and exported to scripts.
- Undo/redo of every change of the pipeline (Ctrl+Z, Ctrl+Shift+Z), and sessions (File → Save/Open session):
  data file, pipeline, current frame, camera, display settings and picked atoms.
- Movie export (File → Export movie): MP4, WebM or GIF (or PNG frames) of a frame range, rendered with the viewport
  or with POV-Ray, with a text overlay of frame attributes (e.g. `t = {Time (ps):.2f} ps  T = {Temperature (K):.0f}
  K`). Uses ffmpeg (or Pillow for GIFs).
- Scale bar overlay (Display → Scale bar, with position): round length (1, 2, 5 × 10^n Å, nm from 1 nm) that
  follows zoom and window size, exact in the plane of the rotation centre (everywhere with orthographic projection);
  also drawn on POV-Ray renders and movie frames (`snow.gui.core.scalebar`), and saved with sessions. Options:
  fixed or automatic length, subintervals (optionally each labelled, thinned out when they would overlap), style
  (line with ticks, outlined map-like bar with alternately filled segments, solid bar), thickness, units (auto, Å,
  nm), text size and color. The bar is always kept inside the image: labels overhanging the ends are accounted for
  and a length too long for the image is shortened to the largest round length that fits (with a note). The POV-Ray
  dialog has its own scale bar options (initialized from the viewport) and draws the bar in its preview exactly
  where it will be rendered.
- CNA environments: the CNA modifier stores every atom's environment explicitly ('CNA environment', e.g.
  `12[4,2,1]` or `10[4,2,2] 2[5,5,5]`: number of pairs × (r, s, t) signature), shows it in the pattern table and when
  picking atoms, and tabulates the unidentified environments.
- User CNA pattern library (`snow.descriptors.cnap_library`, Tools → CNA pattern library): unidentified
  environments can be named (from the list of the current frame, by hand, or for the picked atom); they are stored in
  `~/.local/share/pySNOW/cnap_patterns.json` (or `$SNOW_CNAP_LIBRARY`) with IDs from 101 and recognized whenever
  they appear again (`cnap_peratom(..., extra=CNAPLibrary().extra())`, also in exported scripts); rename, delete,
  import/merge and export. `snow.descriptors.cna` exposes the built-in patterns (`CNAP_PATTERNS`), `match_cnap`,
  `pattern_key`, `pattern_string` and `parse_pattern`; `cnap_peratom` accepts `extra` and `return_keys`.
- NEB with ML potentials (Inputs → NEB, `snow.gui.core.ase_tasks`): minimum energy path between the structure on
  screen and another frame or file (atoms optionally matched element by element), climbing image, IDPP initial path,
  end points relaxed first; the band is updated live (one frame per image) with the energy profile along the path;
  barriers and saddle point in a results panel and neb.json.
- Vibrations and phonons with ML potentials (Inputs → Vibrations / phonons): finite-difference Hessian of all or
  only the selected atoms (e.g. adsorbates), frequencies (imaginary as negative), zero-point energy, normal modes
  animated in the viewport with displacement arrows and exportable as xyz movies; phonon band structure and DOS of
  crystals from a supercell (ASE Phonons).
- Adsorption energy workflow (Inputs → Adsorption energies): one molecule on each symmetry-distinct site of a slab or
  cluster (sites with the same environment computed once, minimum image for periodic cells), relaxation of
  substrate, molecule and configurations, table of E_ads with a flag for adsorbates leaving their site.
- Structure comparison (`snow.gui.core.compare`): RMSD after optimal alignment, with matching of atoms of the same
  element for alloys and permuted structures (robust also for symmetric clusters); "RMSD to reference frame"
  modifier (per-atom displacements, time series); Tools → Find isomers groups the frames of a trajectory by
  rotation/permutation invariant fingerprints, with the lowest energy representative and the CNA motif
  (icosahedral, decahedral, twinned fcc, fcc).
- Slice modifier (plane or slab by Cartesian normal or Miller indices of the cell) deleting, selecting or making
  transparent the atoms cut away; "Make transparent (ghost atoms)" modifier; transparent atoms are drawn in the
  viewport and in POV-Ray (where they get no bonds).
- POV-Ray: material per element (Glossy, Metallic, Matte, Plastic, new Glass with refraction and Mirror), also used
  for movies; the preview of the dialog is interactive (drag to rotate, right drag to pan, wheel to zoom, axis
  buttons) and moves the viewport camera.
- Chemical ordering (`snow.descriptors.chemical_order`, modifier "Chemical ordering (alloys)"): Warren-Cowley
  short-range order parameters, composition of surface/subsurface/core, radial composition profile, per-atom
  fraction of hetero neighbours, excess energy Δ = (E - Σ N_i ε_i)/N^(2/3).
- Diffusion and surface dynamics (`snow.descriptors.diffusion`, modifier "Diffusion & hops"): MSD of groups
  (surface/core, layers, elements, selection) over unwrapped trajectories, diffusion coefficients, hops between
  sites detected on time-averaged positions (per-atom counts, rates), Arrhenius fits (Tools → Arrhenius fit).
- Melting and phase detection (`snow.descriptors.melting`): Lindemann index (modifier, sliding window),
  solid/liquid atoms from recognized CNA patterns on time-averaged positions (works for icosahedral clusters) or
  q6 bond-order connectivity (bulk), and Tools → Melting analysis of heating runs: caloric curve and heat capacity,
  Lindemann index and solid fraction vs temperature, melting temperature from the three criteria. `peratom_qlm`
  in `snow.descriptors.steinhardt` returns the per-atom complex q_lm vectors.
- Coordination polyhedra and surface meshes (`snow.descriptors.surface_mesh`): polyhedra of chosen centres (with
  volumes) and the alpha-shape envelope of a nanoparticle (area, volume, sphericity), drawn as translucent meshes
  in the viewport and exported to POV-Ray (frames have a new `meshes` field).
- Annotations (View → Annotations): screen texts with attributes, labels attached to atoms (any property, by atom
  or expression) and 3D arrows; in the viewport, POV-Ray renders (texts and labels projected on the image, arrows
  as 3D objects), movies, figures and sessions.
- Figure export (File → Export figure): several frames and/or views (axes, camera bookmarks) in a grid with panel
  letters and captions, rendered with the viewport (at the panel size) or POV-Ray, saved as PNG, TIFF or PDF.
- Recent files and sessions (File → Open recent, Ctrl+Alt+1-9), display presets (View → Display presets:
  publication, slide, paper, working, plus your own) and camera bookmarks (View → Camera bookmarks, saved in
  sessions).
- Split view (View → Split view): two or four viewports with their own direction, following the centre and zoom of
  the main camera, showing the same structure or another file analysed with the same pipeline.
- Powder diffraction (`snow.descriptors.scattering`, modifier "Powder diffraction (XRD, Debye)"): Debye
  scattering equation for nanoparticles (element-pair distance histograms: fast for 10^4-10^5 atoms), X-ray
  (Waasmaier-Kirfel form factors) or neutron (coherent scattering lengths), Debye-Waller factor, common anode
  wavelengths, polarization, instrumental broadening; periodic cells are replaced by spherical crystallites of a
  given size (Scherrer broadening).
- Total scattering (modifier "Total scattering S(q) and PDF G(r)"): S(q), F(q) and the reduced PDF G(r) with the
  q max termination of experiments (optional Lorch function).
- Comparison with experiments: XRD and G(r) modifiers overlay an experimental pattern with fitted scale and
  polynomial background (Rwp); Tools → Compare with an experimental pattern ranks frames (MD snapshots, minima,
  isomers, models) by Rwp for XRD (2θ or q), SAXS or PDF data.
- Vibrational spectra (`snow.descriptors.vibrational`): density of states from the velocity autocorrelation of MD
  trajectories (modifier "Vibrational density of states (MD)", total and per element, mass weighted) and broadened
  spectra of the normal modes in the vibrations panel.
- Simulated microscopy (`snow.descriptors.microscopy`, Tools → Simulated microscopy image) along the current view:
  HAADF-STEM (incoherent Z^n contrast), HRTEM (multislice with projected potentials from Mott-Bethe electron form
  factors, objective lens defocus/Cs/aperture, temporal coherence), AFM topography (van der Waals surface with a
  spherical tip) and constant-height AFM force and frequency-shift-like contrast with a Lennard-Jones probe; images
  saved as PNG, 16-bit TIFF or NumPy arrays.
- Python console (View → Python console): the current frame, pipeline, source and window as variables, with helpers
  to evaluate any frame, show frames, add modifiers and read the picked atoms (IPython if qtconsole is installed).

- Porous materials (`snow.porous`, File → Import from an open database, Tools → Porous materials, modifiers of the
  "Porous" category):
  - CIF reader/writer (`snow.porous.cif`): symmetry operations applied to the asymmetric unit, duplicates merged
    across the cell, partial occupancy and disorder groups (majority kept, with warnings), partial charges; `.cif` files
    open in the GUI with space group, density and warnings as attributes; File → Export current frame (CIF, P1).
  - Pore analysis (modifier "Pore analysis", `snow.porous.pores`): grid-based, Zeo++-like largest cavity diameter,
    pore limiting diameter, geometric void fraction, accessible and non-accessible surface area (m²/g, m²/cm³) for
    common probe molecules, pore size distribution, channels with their dimensionality (periodic percolation) and
    isolated pockets; accessible channels drawn as a surface. On CoRE MOF / hMOF structures LCD agrees with the
    database within ~0.05 Å and void fraction within ~0.003; the grid PLD is ~0.1-0.2 Å low (about half the grid
    spacing); ASA depends on the atomic radii and probe (as in Zeo++).
  - Building blocks (modifier "Building blocks (SBU / linkers)", `snow.porous.building_blocks`): metal nodes
    (SBUs), organic linkers, terminal ligands and free solvent; the underlying net and its topology from coordination
    sequences (pcu, dia, fcu, bcu, srs, nbo, sod, ...; (3,4)-c, (3,6)-c... nets with suggestions); coloring by kind
    or block. Modifiers "Framework checks" (overlaps, missing hydrogens, isolated atoms, open metal sites,
    interpenetration) and "Remove solvent".
  - Open databases (`snow.porous.databases`, File → Import from an open database): MOFX-DB (CoRE MOF 2014/2019,
    hMOF, Tobacco, IZA, PCOD-syn; filters on void fraction, LCD, PLD, surface area) and the Crystallography Open
    Database (text and elements); the database record is saved next to the CIF and its reference values (LCD, PLD,
    void fraction, ASA, isotherms) appear with the structure and in the isotherm results.
  - GCMC adsorption isotherms (`snow.porous.gcmc`, Tools → Porous materials → GCMC adsorption isotherm): rigid
    framework, UFF + TraPPE single-site adsorbates (CH4, Ar, Kr, Xe, H2), Lorentz-Berthelot mixing, energy grid,
    Peng-Robinson fugacity, absolute loading and isosteric heat; run live from the GUI (snapshots with the adsorbed
    molecules), isotherm panel with database references; RASPA2 input (GenericMOFs) for CO2, N2, H2O and others.
  - Framework stability with ML potentials (Tools → Porous materials → Framework stability): relaxation of atoms
    and cell, volume and cell changes, Birch-Murnaghan equation of state and bulk modulus.

- Modifier search above the pipeline (Pipeline → Search and add a modifier, Ctrl+K): matches label, category and
  description, best matches first; Up/Down to choose, Enter or click to add after the selected modifier, Esc to clear.
- Command palette (F1 or Ctrl+Shift+K): fuzzy search over every menu command, all modifiers and the recent
  files; prefixes '>' (commands), '+' (modifiers), '@' (recent files).
- Pipeline status inline: every step shows its computing time (orange above 1 s), warnings (⚠ n: messages of
  `ctx.warn()` and Python warnings raised while it runs) or errors, and a running indicator with a progress bar
  while it is computed (`ctx.progress(fraction)` in slow modifiers, e.g. pore analysis); the status bar names the
  step being computed. Steps are renamed with a double click (or F2).
- Start page (View → Start page, Ctrl+Shift+H): open file/session, database import, builders, recent files and
  sessions with their folder and age, example structures (Au147 icosahedron, PtNi octahedron, Pt(111) slab, Cu
  decahedron, HKUST-1 from the COD) and pipeline templates (kept for the next structure if none is loaded).
- Drag & drop: a drop overlay says what will happen; sessions, pipelines, results, DOS and band files are
  recognized; several files or a folder open the batch processing. `snow-gui` accepts several paths.
- Dockable layout: Pipeline, Display, Data inspector and Python console are separate docks that can be moved,
  tabbed, floated or closed (View → Layout); the layout and window geometry are restored at start; Reset layout,
  Compact mode (icon-only toolbar, tighter panels) and interface font size (Ctrl+Alt+= / - / 0).
- Batch processing (Tools → Batch processing, Ctrl+Shift+B; `snow.gui.core.batch`): the current pipeline applied
  to many files or folders (first/last/all frames) in parallel processes; table of all attributes with errors per
  file, scatter/line/histogram plot of any two columns, double click to open a file at that frame, CSV export,
  optional export of the processed frames.
- Trajectory analysis (Time series tab, `snow.descriptors.timeseries`): any attribute vs frame or another
  attribute (time, temperature...), running average, histogram, autocorrelation, block averaging and cumulative
  average plots; statistics with the error of the mean from block averaging, integrated correlation time, effective
  number of samples, drift; automatic equilibration detection (discarded part shaded); every n-th frame; click on
  the plot to show that frame, with a marker at the current frame. Numeric values of extended XYZ comment lines
  (energy, time, temperature, step...) are now frame attributes.
- Electronic structure (`snow.electronic`, Tools → Electronic structure, modifiers of the "Electronic" category):
  - Volumetric data: Gaussian cube (QE pp.x, GPAW, Gaussian, CP2K; molecular orbital cubes), VASP CHGCAR, LOCPOT,
    ELFCAR, PARCHG, AECCAR and XSF DATAGRID_3D open with their atoms. Modifiers: isosurfaces (absolute or relative
    isovalue, ± lobes of orbitals and density differences in two colors, smooth shading, enclosed charge and
    volume), colored slices on lattice planes (linear or log colors), planar and macroscopic averages with vacuum
    level and work function, volume arithmetic (ρ(AB) − ρ(A) − ρ(B), |ψ|², scaling) and charge in atomic spheres.
  - Densities of states: projwfc.x (pdos_tot and pdos_atm files, spin polarized or not, Fermi level from the pw.x
    output) and VASP DOSCAR (LORBIT projections, elements from POSCAR); projections by element, element and
    orbital, orbital or atom, or only the selected/picked atoms; spin up/down mirrored, extra smearing, band centres
    and widths (d-band centre) of every projection, CSV export.
  - Band structures: pw.x outputs (bands/nscf/scf; spin polarized), bands.x .gnu files and VASP EIGENVAL; jumps of
    the k-path and high-symmetry points found automatically, editable labels, band gap (direct/indirect, from the
    electron count for insulators) with VBM/CBM marked, energies relative to E_F or the VBM, DOS side by side.
- Electronic structure workflow (Inputs → Electronic structure workflow, or Tools → Electronic structure;
  `snow.electronic.workflow`): from the structure on screen to the DOS and the bands with Quantum ESPRESSO, run live
  from pySNOW — optional relax/vc-relax (the relaxed cell and positions are carried to the next steps) → scf →
  nscf on a denser k-grid → projwfc.x (total and projected DOS) → bands along the standard high-symmetry path of
  the lattice (ASE, 2D paths for slabs, custom paths). Uses the pages of the pw.x dialog (pseudopotentials,
  cutoffs, smearing, spin, magnetism, MPI); the number of bands is set from the scf run; every step's progress is
  logged, Stop ends pw.x cleanly; at the end the band structure (with labels and gap) and the DOS (with band
  centres) appear together. Tested end to end on diamond (all steps in ~30 s on 4 threads).
- Full screen and roomier layout: any tab of the data inspector (tables, plots, time series, DOS, bands, results)
  opens in its own window that can go full screen (pop-out button in the tab bar, Ctrl+Shift+F11; F11 inside;
  closing it puts the tab back); the data inspector can be maximized over the whole window (button, Ctrl+F11 or a
  double click on a tab) and the viewport alone (Shift+F11); window full screen with F11. Result tabs can be
  closed and all tabs reordered. Tighter spacing everywhere, the modifier search and a categorized "+" menu share
  one row, and docks shown as tabs have no redundant title bar.
- Input generators grouped by kind (File → Generate input files and the Inputs toolbar menu): Quantum mechanics
  (pw.x, SIESTA, GPAW), Classical & ML potentials (LAMMPS, ASE/ML protocols) and Workflows (electronic structure,
  NEB, vibrations/phonons, adsorption energies, framework stability, GCMC isotherms).
- Simulation codes installed by pySNOW (`snow.gui.core.components`; Tools → Install simulation codes and tools,
  'Install…' on every Run page, start page, or `python -m snow.gui.core.components install ...`): Quantum ESPRESSO
  (MPI), LAMMPS, GPAW, SIESTA (optional OpenMPI builds), xtb/tblite, MACE (CPU PyTorch), GRACE, POV-Ray, ffmpeg and
  OpenMPI in a pySNOW-owned conda environment created with micromamba (downloaded automatically if no conda/mamba is
  present); install/remove per component with the installer output shown live; the environment is searched first
  and put on PATH, and every program in PATH is now offered (not only the first). Checked by real installations
  (QE 7.5 runs the electronic-structure workflow; MACE 0.3.16 with PyTorch 2.14 CPU in 40 s).
- The GUI no longer re-applies its style sheet to every widget when a window is created (faster; avoids a crash with
  windows being destroyed).
- Rotation center of the viewport (right-click menu and Display → Camera): rotate around an atom (followed during
  playback, e.g. a diffusing adatom), the center of mass, the geometric center, the cell center, the selected or
  picked atoms, the origin or any point; the camera glides to the new center keeping the viewing direction and
  an optional crosshair marks it; saved in sessions. Right click (without dragging; right drag still zooms) on an
  atom: rotate around / center on / zoom to it, pick, select, copy its coordinates, delete; anywhere: rotation
  center choices, zoom to all / selection / picked atoms, standard views, orthographic projection.
- Input generators run with no preparation:
  - Every run goes to a new folder named after the code, structure and calculation (e.g.
    `qe_Cu_scf_20261003-191140`, `neb_Cu13_...`, `ml-md_Au147_...`) next to the structure file, or in
    `~/pySNOW_runs` for built, downloaded or temporary structures (`SNOW_RUNS_DIR` to change it). The Run page
    shows the next folder; "This folder" runs in a given folder instead. The GCMC tool uses the same scheme.
  - Missing inputs are fetched when Run is pressed: QE and SIESTA pseudopotentials of the chosen library and the
    LAMMPS potential file (local, else the LAMMPS repository) are downloaded in the background and the run then
    starts by itself.
  - Checked end to end from the GUI with real codes: pw.x, SIESTA, LAMMPS (EAM), GPAW, ASE/EMT protocols, NEB,
    vibrations, adsorption energies, framework stability and the electronic-structure workflow.
- Test stability: the theme is not applied again when it is already active (it re-polished every widget of the
  application, which could crash while other windows were being destroyed), and the test process exits right
  after the report instead of destroying the remaining Qt/VTK objects.
- Camera paths and orbit movies (Export movie → Camera; `snow.gui.core.camera_path`): orbit around the rotation
  center (any axis, number of degrees, optional up/down tilt), or a path through keyframes (add/update/go to/reorder
  views, time to the next keyframe, holds, optional trajectory frame per keyframe; Catmull-Rom focal point,
  great-circle rotation of the view, geometric zoom interpolation, smooth or linear easing), previewed live in the
  viewport, saved/loaded as JSON and in sessions; the trajectory can play along. View → Turntable rotates the view
  continuously (Ctrl+Shift+R). Integer values of extended XYZ comments stay integers.
- Environment learning (modifier "Environment learning (ML clustering, outliers)", `snow.descriptors.environments`,
  numpy/scipy only): rotation-invariant fingerprints (radial distributions per element and bond angles, periodic
  boundaries), PCA, k-means with automatic number of clusters (silhouette) or Ward clustering, outlier scores (a
  vacancy's neighbours stand out, thermal noise does not); per-atom cluster, score and PC1/PC2, PCA map and cluster
  tables, coloring; fitted on a reference frame it classifies every frame of a trajectory with the same clusters.
- Convergence tests with Quantum ESPRESSO (Inputs → Workflows → Convergence test; `snow.electronic.convergence`):
  scans of ecutwfc (ecutrho = dual × ecutwfc), k-point spacing (repeated grids skipped) or smearing, run live in a
  new folder; energy per atom, forces and pressure against the most converged run, the smallest value within the
  tolerances suggested; results panel with the table and the differences relative to the tolerances.
- Project panel (left dock "Project"; `snow.gui.core.project`): the runs of a folder with their code (QE, QE
  workflow/convergence, LAMMPS, SIESTA, GPAW, ML/ASE, GCMC), status (finished, failed, stopped, running?,
  incomplete) and energy, the structures, results, sessions and pipelines; search with tag:, status:, code:
  filters; tags and notes (`.pysnow_project.json`); open runs (results + output), folders, move to the trash;
  refreshed automatically and following the folder of new runs.
- Branching undo history (left dock "History"): every pipeline change is described ("Added CNA", "Coordination:
  cutoff 3.0 → 3.2"...) with its time; changes made after undoing start a new branch and the old one is kept;
  double click restores any state of any branch.
- File → Export session as a Jupyter notebook: data file, pipeline, evaluation, attributes, per-atom properties,
  plots of every data table, 3D structure, time series over all frames and the equivalent standalone script.
- Linux desktop integration (`snow.gui.desktop`; `snow-gui --install-desktop` / `--uninstall-desktop`, or Help →
  Add pySNOW to the application menu): launcher `pysnow.desktop` and icons (16-512 px) in the user's data folder;
  the windows set the application id `pysnow`, so GNOME/KDE show the pySNOW icon in the dock, the overview and
  Alt+Tab instead of a generic one. The launcher runs the Python environment that installed it.
- Simulated microscopy of large structures (tested on 175,825 atoms): HRTEM no longer builds an array of
  pixels × atoms per slice (it ran out of memory and crashed): atoms are deposited on the grid per element and
  convolved by FFT (memory independent of the number of atoms, ~1 GB; results within ~2 % of the direct sum), FFT
  sizes with small prime factors only and multithreaded, single-precision wave: 60 s instead of a crash. AFM
  topography and force touch only the pixels near each atom (buried atoms skipped): seconds instead of hours. Images
  that would not fit in memory are refused with the smallest usable pixel size. The dialog computes in the
  background with a progress bar and Cancel.
- Pore size distribution about 50× faster (spheres on the approximate medial axis, largest first; checked against
  a brute-force reference: mean error 0.005 Å).
- Faster POV-Ray movies: several frames are rendered at the same time (*Frames at once*, auto = 2 on 4+ cores, the
  CPU threads are split between them) while the next frames are prepared, which hides the single-threaded part of
  each render (scene setup, photon/light setup, PNG writing). With 8 frames of 5,832 atoms at 1280×720 on 14 cores:
  14.6 s → 9.7 s (Good) and 11.7 s → 6.5 s (Draft). The movie dialog also has the POV-Ray quality (Draft is the
  fast preview, Best is ~4× slower than Good). The POV-Ray dialog has a *Threads* option (default: all cores; fewer
  keep the computer responsive). `snow.gui.core.povray.start_render` / `finish_render` / `cancel_render` run
  renders in the background from scripts.
- Tachyon (the ray tracer of VMD) as a second renderer next to POV-Ray, in the render dialog (*Renderer*) and in the
  movie export: ambient occlusion with adjustable strength, outlines and depth cueing, the same camera, colors,
  materials, overlays and parallel frames as POV-Ray. It is much faster on large structures (200,000 atoms at
  1280×960: 4.7 s, Good quality) and is installed from *Tools → Install simulation codes and tools* (conda-forge).
  `snow.gui.core.tachyon` writes the scenes; `snow.gui.core.renderers` lists the renderers.
- Enhanced viewport (*Rendering* section of the display settings, and two presets): per-atom ambient occlusion
  (`snow.gui.core.occlusion`, as in OVITO: exposure of each atom to the sky from many directions, darkening buried
  atoms, pores and steps; it works with the fast sphere impostors and any number of atoms: 2 s for 2e5, 5.5 s for 1e6
  atoms, once per frame), outlines (eye-dome lighting, for the Fast mode), shadows (High quality mode) and
  supersampling anti-aliasing. Presets *Enhanced (occlusion, shadows)* and *Enhanced, large systems (occlusion,
  outlines)*. The ray tracers ignore the viewport occlusion and compute their own lighting.
- xTB calculator options for every ASE tool: total charge, unpaired electrons, implicit solvent (ALPB with 25
  solvents, GBSA with 14), electronic temperature and accuracy. Only the options that differ from the defaults are
  passed. The Run page knows that charge, spin, solvation and Fukui indices need tblite ≥ 0.4: interpreters with an
  older tblite are marked as unusable and another one (e.g. pySNOW's environment) is chosen; a script started with
  an old tblite anyway stops with a message naming the interpreter.
- *xTB electronic properties* (Inputs → Classical & ML potentials; `snow.gui.core.xtb_tasks.props_script`): Mulliken
  charges, Wiberg bond orders, dipole, orbital energies and HOMO-LUMO gap; condensed Fukui indices f⁺, f⁻, f⁰ from the
  cation and the anion at the same geometry, vertical IP and EA (GFN2 with the empirical shift of xtb: acetaldehyde
  10.27 eV, experiment 10.23 eV), hardness and electrophilicity; optional UV/Vis absorption and electronic circular
  dichroism (ECD, rotatory strengths in the velocity gauge, Δε with the Stephens-Harada normalization) with sTDA-xTB.
  The results panel has tables of atoms and bonds, orbital levels, the broadened UV/Vis and ECD spectra (nm or eV,
  with the spectrum of the other enantiomer), and colors the atoms by charge, Fukui index or Wiberg valence (a Color
  coding modifier on the computed structure). [6]Helicene: rotatory strengths of the two enantiomers opposite within
  0.2 × 10⁻⁴⁰ cgs (largest 383), Δε ≈ ±200 L mol⁻¹ cm⁻¹.
- sTDA-xTB (xtb4stda + stda, Grimme lab; not on conda-forge) in the component installer: the static binaries and
  parameter files are downloaded into `~/.local/share/pySNOW/tools/stda` and put in PATH. The installer now also
  handles such downloaded components (no package manager needed).
- Vibrations: IR intensities (km/mol, from the dipole derivatives of the displaced configurations when the
  calculator gives the dipole, e.g. xTB; checked against `ase.vibrations.Infrared`) and an IR spectrum with adjustable
  line width; thermochemistry tab (rigid rotor / harmonic oscillator, ideal gas or harmonic model, temperature,
  pressure, symmetry number, spin, quasi-RRHO cutoff for soft modes): ZPE, H, S, TS and G, checked against
  `ase.thermochemistry` (`snow.descriptors.vibrational.thermochemistry`, `ir_intensities`).
- *ML training data* (Inputs → Workflows; `xtb_tasks.dataset_script`): Langevin MD at several temperatures from the
  (relaxed) structure, rattled configurations and the relaxation path, labelled with the energies, forces and stress
  of the calculator (xTB by default), split into train.extxyz and valid.extxyz with the REF_ keys of MACE; the
  results panel shows energies, the force distribution and the `mace_run_train` command to fine-tune a foundation
  model on it.
- Methods & citations report (Tools menu, and a button on every results panel; `snow.gui.core.citations`): a
  methods paragraph generated from what the run folder contains (pySNOW scripts and their protocol, pw.x/SIESTA/
  LAMMPS/GPAW inputs, results files: method, solvent, charge, MD protocol in words, analyses), with numbered
  references and the BibTeX of every code and method used (xTB, sTDA, MACE, QE, FEFF, GPAW, FIRE, Bussi, NEB, ...).
  Export as HTML (figures embedded) or PDF (text, vector figures of the panel, tables). The text is meant to be
  checked and edited.
- Raman activities in the vibrations task (xTB): static polarizability by finite electric fields (tblite; a bug of
  its Python binding with the field array is worked around), activities 45α'² + 7γ'² and depolarization ratios,
  Raman spectrum in the panel. The minimal basis of xTB underestimates polarizabilities: selection rules (benzene:
  IR/Raman mutual exclusion) and polarized/depolarized bands are right, intensities qualitative.
- EXAFS from structures and trajectories (Tools → EXAFS; `snow.descriptors.exafs`, `snow.gui.core.spectro_tasks`):
  FEFF 8 (or 6) of xraylarch on clusters cut around absorbers sampled over the frames (periodic images included),
  run in parallel and averaged (thermal and structural disorder from MD, no Debye-Waller fit); panel with k-weight,
  window, χ(k) with the spread between absorbers, |χ(R)| and overlay of a measured χ(k). fcc Cu: first-shell peak at
  2.27 Å as in experiment; overlapped-atom potentials 50× faster than self-consistent ones with the same spectrum
  (amplitude within 1 %). xraylarch is in the component installer.
- XPS core-level shifts by ΔSCF with GPAW (Tools → XPS): core-hole dataset generated on the fly, one calculation per
  inequivalent atom (environments grouped automatically), full or excited core hole; shifts relative to the lowest,
  broadened spectrum, atoms colored by shift. Ethanol C 1s: 1.52 eV (experiment ≈ 1.4 eV).
- NMR is not included: none of the codes pySNOW installs computes shieldings (GIPAW is not on conda-forge).
## Bug fixes
- X-ray form factors (`snow.descriptors.saxs.thomson`, used by SAXS): the Cromer-Mann table of
  `snow.misc.constants` lists only three of the four b coefficients, so the fourth Gaussian was dropped (f(0) was
  too small by a_4, up to ~4% for heavy elements, mostly at small q). `thomson` now uses the Waasmaier-Kirfel
  5-Gaussian parametrization (`snow.misc.scattering_factors`), checked against f(0) = Z.
- `four_hollow_gcn` (and `surface_sites(..., 'four-hollow')`, the adsorbates and adsorption sites using it) also
  returned groups of four atoms that do not surround a hollow (atoms along a row, across triangles, or with another
  atom at the centre), e.g. 54 "hollows" on top of a 3x3 Cu(100) slab instead of 9. Only groups whose atoms are
  equidistant from the centre, nearly coplanar and with no other atom closer to the centre are kept.
- `bridge_gcn`, `three_hollow_gcn`, `four_hollow_gcn`: with `pbc=True` the site positions of atoms across the periodic
  boundary were placed in the middle of the box; they now use the minimum image convention.
- `peratom_steinhardt`: bond vectors now use the minimum image convention when `pbc=True` (atoms with neighbours across
  the periodic boundary had wrong Q_l values).
- `peratom_steinhardt`: compatibility with SciPy >= 1.17, where `scipy.special.sph_harm` was removed.
- `python -m snow.gui` re-ran the GUI in worker processes (no `__main__` guard).
- *Tools → Install simulation codes and tools* failed with "TypeError: 'bool' object is not iterable" (the menu
  action passed its checked state as the list of components to preselect).
- xTB (tblite) runs failed on Linux with glibc ≥ 2.41 (Fedora 42, Ubuntu 25.04...): "libmctc-lib.so.0: cannot enable
  executable stack as shared object requires: Invalid argument". glibc no longer loads libraries that ask for an
  executable stack, and the conda-forge build of mctc-lib still does. The processes started by pySNOW (runs, workflow
  drivers, interpreter checks) get `GLIBC_TUNABLES=glibc.rtld.execstack=2`, which restores the previous behaviour for
  them only, and the generated scripts that use tblite restart themselves with it when run by hand.

# 11/12/2026

## Graphical interface: appearance and accessibility
- Text colors are checked against WCAG 2 contrast. Secondary text, errors, warnings and success messages are
  adjusted, keeping their hue, until they reach 4.5:1 on the window, panel and input backgrounds. Before this,
  most presets fell short: for example, success green on the light theme was 3.0:1 and the warning amber was
  2.0:1. The adjustment also applies to custom themes, and the stored colors are not changed.
- The accent fill behind selected items, menu entries and default buttons is darkened or lightened until its text
  is readable (white on the dark theme's blue went from 3.2:1 to 4.7:1). The accent used as text or as a focus
  ring is checked against the panels.
- Themes have a new `warning` role, also editable in the theme dialog. It replaces the amber that was hard-coded
  in about 30 places.
- Keyboard focus is now visible on push and tool buttons, lists, trees, tables, tabs, text editors and slider
  handles. Hover now lifts the background and no longer looks the same as focus. Pressed, checked and disabled
  states are styled for every control, including disabled inputs and menu items.
- Group boxes, text editors and logs, vertical sliders, tree items and splitter handles are now themed. Before,
  they fell back to the platform style.
- Status messages in dialogs use `theme.set_status(widget, "danger" | "warning" | "success" | "muted" |
  "accent")`, which replaces inline style sheets. Their colors now follow theme changes; inline style sheets kept
  the colors of the theme that was active when the message was shown.
