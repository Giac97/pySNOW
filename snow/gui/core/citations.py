"""Methods paragraph and references of a run: what was computed, with which code and method, and the BibTeX of
every code and method used.

`describe_run(directory)` reads what pySNOW wrote in a run folder (the docstring of its Python scripts, pw.x/SIESTA/
LAMMPS inputs and the results JSON files) and returns a list of `MethodItem` (sentence + citation keys);
`methods_text` joins them into a paragraph with numbered references, `bibtex` writes the entries. The text is a
starting point to edit, not a substitute for reading the inputs.
"""

import glob
import json
import os
import re
from dataclasses import dataclass, field


@dataclass
class MethodItem:
    text: str
    cite: list = field(default_factory=list)


# ---------------------------------------------------------------------------------------------
# References (journal articles with DOI; software without a reference article: URL)
# ---------------------------------------------------------------------------------------------

REFERENCES = {
    "pysnow": ("software", "Zinzani, S. and Nardi, G. and Becatti, G. and Alimonti, D. and Basso, L. F. and Rossi, K. "
               "and Baletto, F.", "pySNOW: a Python Suite for the NanO-World", "Zenodo", "", "", "",
               "10.5281/zenodo.20307346"),
    "ase": ("article", "Larsen, A. H. and others", "The atomic simulation environment — a Python library for working "
            "with atoms", "J. Phys.: Condens. Matter", "29", "273002", "2017", "10.1088/1361-648X/aa680e"),
    "gfn2": ("article", "Bannwarth, C. and Ehlert, S. and Grimme, S.", "GFN2-xTB — An Accurate and Broadly "
             "Parametrized Self-Consistent Tight-Binding Quantum Chemical Method with Multipole Electrostatics and "
             "Density-Dependent Dispersion Contributions", "J. Chem. Theory Comput.", "15", "1652", "2019",
             "10.1021/acs.jctc.8b01176"),
    "gfn1": ("article", "Grimme, S. and Bannwarth, C. and Shushkov, P.", "A Robust and Accurate Tight-Binding Quantum "
             "Chemical Method for Structures, Vibrational Frequencies, and Noncovalent Interactions of Large Molecular "
             "Systems Parametrized for All spd-Block Elements (Z = 1-86)", "J. Chem. Theory Comput.", "13", "1989",
             "2017", "10.1021/acs.jctc.7b00118"),
    "ipea1": ("article", "Ásgeirsson, V. and Bauer, C. A. and Grimme, S.", "Quantum chemical calculation of electron "
              "ionization mass spectra for general organic and inorganic molecules", "Chem. Sci.", "8", "4879",
              "2017", "10.1039/C7SC00601B"),
    "xtb_review": ("article", "Bannwarth, C. and others", "Extended tight-binding quantum chemistry methods",
                   "WIREs Comput. Mol. Sci.", "11", "e1493", "2021", "10.1002/wcms.1493"),
    "alpb": ("article", "Ehlert, S. and Stahn, M. and Spicher, S. and Grimme, S.", "Robust and Efficient Implicit "
             "Solvation Model for Fast Semiempirical Methods", "J. Chem. Theory Comput.", "17", "4250", "2021",
             "10.1021/acs.jctc.1c00471"),
    "tblite": ("software", "Ehlert, S. and others", "tblite: light-weight tight-binding framework", "", "", "", "",
               "", "https://github.com/tblite/tblite"),
    "stda": ("article", "Grimme, S.", "A simplified Tamm-Dancoff density functional approach for the electronic "
             "excitation spectra of very large molecules", "J. Chem. Phys.", "138", "244104", "2013",
             "10.1063/1.4811331"),
    "stda_xtb": ("article", "Grimme, S. and Bannwarth, C.", "Ultra-fast computation of electronic spectra for large "
                 "systems by tight-binding based simplified Tamm-Dancoff approximation (sTDA-xTB)", "J. Chem. Phys.",
                 "145", "054103", "2016", "10.1063/1.4959605"),
    "ecd_units": ("article", "Stephens, P. J. and Harada, N.", "ECD cotton effect approximated by the Gaussian curve "
                  "and other methods", "Chirality", "22", "229", "2010", "10.1002/chir.20733"),
    "casida": ("inproceedings", "Casida, M. E.", "Time-dependent density functional response theory for molecules",
               "Recent Advances in Density Functional Methods, Part I", "1", "155", "1995",
               "10.1142/9789812830586_0005"),
    "gpaw_lrtddft": ("article", "Walter, M. and Häkkinen, H. and Lehtovaara, L. and Puska, M. and Enkovaara, J. and "
                     "Rostgaard, C. and Mortensen, J. J.", "Time-dependent density-functional theory in the projector "
                     "augmented-wave method", "J. Chem. Phys.", "128", "244101", "2008", "10.1063/1.2943138"),
    "yabana_bertsch": ("article", "Yabana, K. and Bertsch, G. F.", "Time-dependent local-density approximation "
                       "in real time", "Phys. Rev. B", "54", "4484", "1996", "10.1103/PhysRevB.54.4484"),
    "gpaw_lcaotddft": ("article", "Kuisma, M. and Sakko, A. and Rossi, T. P. and Larsen, A. H. and Enkovaara, J. "
                       "and Lehtovaara, L. and Rantala, T. T.", "Localized surface plasmon resonance in silver "
                       "nanoparticles: Atomistic first-principles time-dependent density-functional theory "
                       "calculations", "Phys. Rev. B", "91", "115431", "2015", "10.1103/PhysRevB.91.115431"),
    "rt_ecd": ("article", "Makkonen, E. and Rossi, T. P. and Larsen, A. H. and Lopez-Acevedo, O. and Rinke, P. "
               "and Kuisma, M. and Chen, X.", "Real-time time-dependent density functional theory implementation "
               "of electronic circular dichroism applied to nanoscale metal-organic clusters", "J. Chem. Phys.",
               "154", "114102", "2021", "10.1063/5.0038904"),
    "mom": ("article", "Gilbert, A. T. B. and Besley, N. A. and Gill, P. M. W.", "Self-consistent field calculations "
            "of excited states using the maximum overlap method (MOM)", "J. Phys. Chem. A", "112", "13164", "2008",
            "10.1021/jp801738f"),
    "gpaw_excited": ("article", "Levi, G. and Ivanov, A. V. and Jónsson, H.", "Variational density functional "
                     "calculations of excited states via direct optimization", "J. Chem. Theory Comput.", "16",
                     "6968", "2020", "10.1021/acs.jctc.0c00597"),
    "spin_purification": ("article", "Ziegler, T. and Rauk, A. and Baerends, E. J.", "On the calculation of multiplet "
                          "energies by the Hartree-Fock-Slater method", "Theor. Chim. Acta", "43", "261", "1977",
                          "10.1007/BF00551551"),
    "regc": ("article", "Zhou, Y. and Scheffler, M. and Ghiringhelli, L. M.", "Determining surface phase diagrams "
             "including anharmonic effects", "Phys. Rev. B", "100", "174106", "2019", "10.1103/PhysRevB.100.174106"),
    "mbar": ("article", "Shirts, M. R. and Chodera, J. D.", "Statistically optimal analysis of samples from multiple "
             "equilibrium states", "J. Chem. Phys.", "129", "124105", "2008", "10.1063/1.2978177"),
    "mulliken": ("article", "Mulliken, R. S.", "Electronic Population Analysis on LCAO-MO Molecular Wave Functions. I",
                 "J. Chem. Phys.", "23", "1833", "1955", "10.1063/1.1740588"),
    "wiberg": ("article", "Wiberg, K. B.", "Application of the Pople-Santry-Segal CNDO method to the "
               "cyclopropylcarbinyl and cyclobutyl cation and to bicyclobutane", "Tetrahedron", "24", "1083", "1968",
               "10.1016/0040-4020(68)88057-3"),
    "fukui_parr": ("article", "Parr, R. G. and Yang, W.", "Density functional approach to the frontier-electron "
                   "theory of chemical reactivity", "J. Am. Chem. Soc.", "106", "4049", "1984",
                   "10.1021/ja00326a036"),
    "fukui_condensed": ("article", "Yang, W. and Mortier, W. J.", "The use of global and local molecular parameters "
                        "for the analysis of the gas-phase basicity of amines", "J. Am. Chem. Soc.", "108", "5708",
                        "1986", "10.1021/ja00279a008"),
    "qrrho": ("article", "Ribeiro, R. F. and Marenich, A. V. and Cramer, C. J. and Truhlar, D. G.", "Use of Solution-"
              "Phase Vibrational Frequencies in Continuum Models for the Free Energy of Solvation", "J. Phys. Chem. B",
              "115", "14556", "2011", "10.1021/jp205508z"),
    "mace": ("inproceedings", "Batatia, I. and Kovács, D. P. and Simm, G. N. C. and Ortner, C. and Csányi, G.",
             "MACE: Higher Order Equivariant Message Passing Neural Networks for Fast and Accurate Force Fields",
             "Advances in Neural Information Processing Systems", "35", "11423", "2022", "", "arXiv:2206.07697"),
    "mace_mp": ("misc", "Batatia, I. and others", "A foundation model for atomistic materials chemistry", "", "", "",
                "2023", "", "arXiv:2401.00096"),
    "fairchem": ("software", "Meta FAIR Chemistry", "fairchem: FAIR Chemistry's library of machine learning methods "
                 "for chemistry (UMA models)", "", "", "", "", "", "https://github.com/facebookresearch/fairchem"),
    "grace": ("article", "Bochkarev, A. and Lysogorskiy, Y. and Drautz, R.", "Graph Atomic Cluster Expansion for "
              "Semilocal Interactions beyond Equivariant Message Passing", "Phys. Rev. X", "14", "021036", "2024",
              "10.1103/PhysRevX.14.021036"),
    "qe2009": ("article", "Giannozzi, P. and others", "QUANTUM ESPRESSO: a modular and open-source software project "
               "for quantum simulations of materials", "J. Phys.: Condens. Matter", "21", "395502", "2009",
               "10.1088/0953-8984/21/39/395502"),
    "qe2017": ("article", "Giannozzi, P. and others", "Advanced capabilities for materials modelling with Quantum "
               "ESPRESSO", "J. Phys.: Condens. Matter", "29", "465901", "2017", "10.1088/1361-648X/aa8f79"),
    "lammps": ("article", "Thompson, A. P. and others", "LAMMPS - a flexible simulation tool for particle-based "
               "materials modeling at the atomic, meso, and continuum scales", "Comput. Phys. Commun.", "271",
               "108171", "2022", "10.1016/j.cpc.2021.108171"),
    "siesta": ("article", "Soler, J. M. and others", "The SIESTA method for ab initio order-N materials simulation",
               "J. Phys.: Condens. Matter", "14", "2745", "2002", "10.1088/0953-8984/14/11/302"),
    "gpaw": ("article", "Mortensen, J. J. and others", "GPAW: An open Python package for electronic structure "
             "calculations", "J. Chem. Phys.", "160", "092503", "2024", "10.1063/5.0182685"),
    "fire": ("article", "Bitzek, E. and Koskinen, P. and Gähler, F. and Moseler, M. and Gumbsch, P.", "Structural "
             "Relaxation Made Simple", "Phys. Rev. Lett.", "97", "170201", "2006", "10.1103/PhysRevLett.97.170201"),
    "bussi": ("article", "Bussi, G. and Donadio, D. and Parrinello, M.", "Canonical sampling through velocity "
              "rescaling", "J. Chem. Phys.", "126", "014101", "2007", "10.1063/1.2408420"),
    "basin_hopping": ("article", "Wales, D. J. and Doye, J. P. K.", "Global Optimization by Basin-Hopping and the "
                      "Lowest Energy Structures of Lennard-Jones Clusters Containing up to 110 Atoms",
                      "J. Phys. Chem. A", "101", "5111", "1997", "10.1021/jp970984n"),
    "cineb": ("article", "Henkelman, G. and Uberuaga, B. P. and Jónsson, H.", "A climbing image nudged elastic band "
              "method for finding saddle points and minimum energy paths", "J. Chem. Phys.", "113", "9901", "2000",
              "10.1063/1.1329672"),
    "idpp": ("article", "Smidstrup, S. and Pedersen, A. and Stokbro, K. and Jónsson, H.", "Improved initial guess for "
             "minimum energy path calculations", "J. Chem. Phys.", "140", "214106", "2014", "10.1063/1.4878664"),
    "feff8": ("article", "Ankudinov, A. L. and Ravel, B. and Rehr, J. J. and Conradson, S. D.", "Real-space "
              "multiple-scattering calculation and interpretation of x-ray-absorption near-edge structure",
              "Phys. Rev. B", "58", "7565", "1998", "10.1103/PhysRevB.58.7565"),
    "feff6": ("article", "Zabinsky, S. I. and Rehr, J. J. and Ankudinov, A. and Albers, R. C. and Eller, M. J.",
              "Multiple-scattering calculations of x-ray-absorption spectra", "Phys. Rev. B", "52", "2995", "1995",
              "10.1103/PhysRevB.52.2995"),
    "larch": ("article", "Newville, M.", "Larch: An Analysis Package for XAFS and Related Spectroscopies",
              "J. Phys.: Conf. Ser.", "430", "012007", "2013", "10.1088/1742-6596/430/1/012007"),
    "gpaw_core": ("article", "Ljungberg, M. P. and Mortensen, J. J. and Pettersson, L. G. M.", "An implementation of "
                  "core level spectroscopies in a real space projector augmented wave density functional theory code",
                  "J. Electron Spectrosc. Relat. Phenom.", "184", "427", "2011", "10.1016/j.elspec.2011.05.004"),
    "birch": ("article", "Birch, F.", "Finite Elastic Strain of Cubic Crystals", "Phys. Rev.", "71", "809", "1947",
              "10.1103/PhysRev.71.809"),
}


def bibtex_entry(key):
    kind, authors, title, journal, volume, pages, year, doi, *extra = REFERENCES[key]
    fields = [("author", authors), ("title", "{" + title + "}")]
    if kind == "article":
        fields += [("journal", journal), ("volume", volume), ("pages", pages)]
    elif kind == "inproceedings":
        fields += [("booktitle", journal), ("volume", volume), ("pages", pages)]
    elif journal:
        fields.append(("publisher", journal))
    if year:
        fields.append(("year", year))
    if doi:
        fields.append(("doi", doi))
    for value in extra:
        fields.append(("url" if value.startswith("http") else "note", value))
    bib_kind = {"software": "misc"}.get(kind, kind)
    body = ",\n".join(f"  {name} = {{{value}}}" for name, value in fields if value)
    return f"@{bib_kind}{{{key},\n{body}\n}}"


def reference_text(key):
    """One-line reference (authors, journal volume, pages (year), DOI or URL)."""
    kind, authors, title, journal, volume, pages, year, doi, *extra = REFERENCES[key]
    if kind in ("article", "inproceedings"):
        text = f"{authors}, {journal} {volume}, {pages} ({year})"
    else:
        text = f"{authors}, {title}" + (f" ({journal})" if journal else "") + (f" ({year})" if year else "")
    link = f"doi:{doi}" if doi else (extra[0] if extra else "")
    return text + (f", {link}" if link else "")


# ---------------------------------------------------------------------------------------------
# What a run folder contains
# ---------------------------------------------------------------------------------------------

def _read(path, limit=400000):
    try:
        with open(path, errors="replace") as f:
            return f.read(limit)
    except OSError:
        return ""


def _script_doc(text):
    """(title, description lines) of the docstring of a script written by pySNOW, or None."""
    m = re.match(r'\s*"""(.*?) run generated by pySNOW\.\s*\n(.*?)"""', text, re.S)
    if not m:
        return None
    return m.group(1).strip(), [line.strip() for line in m.group(2).splitlines() if line.strip()]


_XTB = re.compile(r"tblite_calculator\(method='([^']+)'[^\n]*?\)|TBLite\(method='([^']+)'")


def _calculator_items(text):
    items = []
    m = _XTB.search(text)
    if m:
        method = m.group(1) or m.group(2)
        line = m.group(0)                        # the options of the calculator only
        cite = {"GFN2-xTB": ["gfn2"], "GFN1-xTB": ["gfn1"], "IPEA1-xTB": ["ipea1"]}.get(method, ["xtb_review"])
        details = []
        charge = re.search(r"charge=(-?\d+)", line)
        mult = re.search(r"multiplicity=(\d+)", line)
        solv = re.search(r"solvation=\('(\w+)', '([\w-]+)'\)", line)
        etemp = re.search(r"electronic_temperature=([\d.]+)", line)
        if charge:
            details.append(f"total charge {int(charge.group(1)):+d}")
        if mult:
            details.append(f"spin multiplicity {mult.group(1)}")
        if etemp:
            details.append(f"electronic temperature {float(etemp.group(1)):g} K")
        sentence = f"Energies and forces were computed with the {method} tight-binding method"
        sentence += " as implemented in tblite"
        if solv:
            sentence += f", with the {solv.group(1).upper()} implicit solvation model ({solv.group(2)})"
            cite = cite + ["alpb"]
        if details:
            sentence += " (" + ", ".join(details) + ")"
        items.append(MethodItem(sentence + ".", cite + ["tblite"]))
    m = re.search(r"mace_mp\(model='([^']+)'", text)
    if m:
        items.append(MethodItem(f"Energies and forces were computed with the MACE-MP foundation machine-learning "
                                f"interatomic potential (model '{m.group(1)}')"
                                + (" with D3 dispersion" if "dispersion=True" in text else "") + ".",
                                ["mace", "mace_mp"]))
    if "MACECalculator(" in text:
        items.append(MethodItem("Energies and forces were computed with a MACE machine-learning interatomic "
                                "potential.", ["mace"]))
    m = re.search(r"get_predict_unit\('([^']+)'.*?task_name='(\w+)'", text)
    if m:
        items.append(MethodItem(f"Energies and forces were computed with the fairchem UMA model {m.group(1)} "
                                f"(task {m.group(2)}).", ["fairchem"]))
    m = re.search(r"grace_fm\('([^']+)'", text)
    if m:
        items.append(MethodItem(f"Energies and forces were computed with the GRACE foundation model {m.group(1)}.",
                                ["grace"]))
    if "calc = EMT()" in text:
        items.append(MethodItem("Energies and forces were computed with the effective medium theory potential of ASE.",
                                ["ase"]))
    return items


_THERMOSTATS = {"langevin": "a Langevin thermostat", "bussi": "the stochastic velocity rescaling thermostat"}


def stage_prose(stage):
    """A stage description of ase_run.Stage.describe() in words, or None if not recognized."""
    m = re.match(r"minimize \((\w+)(, cell)?\) to ([\d.e-]+) eV/Å, ≤ (\d+) steps", stage)
    if m:
        return (f"{m.group(1)} minimization of the atomic positions{' and the cell' if m.group(2) else ''} to a "
                f"maximum force of {m.group(3)} eV/Å (at most {m.group(4)} steps)")
    m = re.match(r"MD NVT (\w+) ([\d.]+)(?: → ([\d.]+))? K, (\d+) steps × ([\d.]+) fs \(([\d.]+) ps\)", stage)
    if m:
        temperature = (f"and the temperature ramped linearly from {m.group(2)} to {m.group(3)} K" if m.group(3)
                       else f"at {m.group(2)} K")
        return (f"{m.group(6)} ps of NVT molecular dynamics with {_THERMOSTATS.get(m.group(1), m.group(1))} "
                f"{temperature} (time step {m.group(5)} fs)")
    m = re.match(r"MD NVE, (\d+) steps × ([\d.]+) fs \(([\d.]+) ps\)", stage)
    if m:
        return f"{m.group(3)} ps of NVE molecular dynamics (time step {m.group(2)} fs)"
    m = re.match(r"basin hopping, (\d+) trials at ([\d.]+) K, Δr ≤ ([\d.]+) Å(?:, (\d+)% exchanges)?", stage)
    if m:
        return (f"basin-hopping global optimization ({m.group(1)} trials at {m.group(2)} K, random displacements up "
                f"to {m.group(3)} Å" + (f", {m.group(4)}% exchanges of unlike atoms" if m.group(4) else "") + ")")
    return None


def _protocol_items(lines, text):
    items = []
    stages = [re.sub(r"^Stage \d+:\s*", "", line) for line in lines if re.match(r"Stage \d+:", line)]
    if stages:
        words = [stage_prose(s) or s for s in stages]
        cite = []
        for s in stages:
            if "FIRE" in s and "fire" not in cite:
                cite.append("fire")
            if "bussi" in s.lower() and "bussi" not in cite:
                cite.append("bussi")
            if "basin hopping" in s and "basin_hopping" not in cite:
                cite.append("basin_hopping")
        if len(words) == 1:
            sentence = f"The protocol consisted of {words[0]}."
        else:
            sentence = "The protocol consisted of " + "; ".join(f"({k}) {w}" for k, w in enumerate(words, 1)) + "."
        items.append(MethodItem(sentence, cite))
    if "NEB(" in text or "climb" in text:
        items.append(MethodItem("The minimum energy path was obtained with the climbing-image nudged elastic band "
                                "method from an image-dependent pair potential interpolation.", ["cineb", "idpp"]))
    if "EquationOfState" in text:
        items.append(MethodItem("The equation of state was fitted with the Birch-Murnaghan form.", ["birch"]))
    return items


def _results_items(directory):
    items = []
    for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
        try:
            data = json.loads(_read(path))
        except (TypeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        kind = data.get("pysnow_results")
        if kind == "xtb_properties":
            items.append(MethodItem("Atomic partial charges are Mulliken charges and bond orders are Wiberg bond "
                                    "orders of the converged tight-binding density.", ["mulliken", "wiberg"]))
            if data.get("fukui_plus") is not None:
                items.append(MethodItem("Condensed Fukui indices were obtained by finite differences of the atomic "
                                        "charges of the N−1, N and N+1 electron systems at the same geometry, together "
                                        "with the vertical ionization potential and electron affinity"
                                        + (" (GFN2-xTB values include the empirical shift of 4.8455 eV)"
                                           if data.get("method") == "GFN2-xTB" else "") + ".",
                                        ["fukui_parr", "fukui_condensed"]))
            if data.get("uvvis"):
                chiral = any(abs(r) > 1e-3 for r in data["uvvis"].get("rotatory_strengths") or [])
                items.append(MethodItem("Excitation energies and oscillator strengths were computed with the simplified "
                                        "Tamm-Dancoff approach on the sTDA-xTB ground state"
                                        + (", and electronic circular dichroism from the rotatory strengths in the "
                                           "velocity gauge" if chiral else "")
                                        + "; spectra were broadened with Gaussian functions.",
                                        ["stda", "stda_xtb"] + (["ecd_units"] if chiral else [])))
        elif kind == "vibrations":
            text = ("Vibrational frequencies were obtained from a finite-difference Hessian (central differences) "
                    "and its mass-weighted diagonalization")
            if data.get("ir_intensities_km_mol"):
                text += "; infrared intensities from the derivatives of the dipole moment along the normal modes"
            if data.get("raman_activities_A4_amu"):
                text += ("; Raman activities (45α'² + 7γ'²) and depolarization ratios from the derivatives of the "
                         "static polarizability, obtained by finite electric fields of ±0.02 V/Å")
            items.append(MethodItem(text + ". Thermochemical corrections follow the rigid rotor / harmonic "
                                    "oscillator approximation, with low-frequency modes raised to a cutoff "
                                    "(quasi-RRHO) where stated.", ["qrrho"]))
        elif kind == "phonons":
            items.append(MethodItem("Phonon band structures and densities of states were computed with the finite "
                                    "displacement method in a supercell as implemented in ASE.", ["ase"]))
        elif kind == "exafs":
            feff = "feff8" if data.get("program", "feff8l") == "feff8l" else "feff6"
            items.append(MethodItem(f"EXAFS spectra at the {data['element']} {data['edge']} edge were computed with "
                                    f"FEFF{'8' if feff == 'feff8' else '6'} through xraylarch for "
                                    f"{data['n_sites']} absorbers from {data['n_frames']} snapshot(s), with "
                                    f"scattering paths up to {data['rpath']:g} Å and "
                                    + ("self-consistent" if data.get("scf") else "overlapped-atom")
                                    + " potentials, and averaged; the Fourier transforms use a Hanning window.",
                                    [feff, "larch"]))
        elif kind == "xps":
            items.append(MethodItem(f"{data['element']} {data['level']} core-level binding energy shifts were computed "
                                    f"as total energy differences (ΔSCF) with a {data['hole']} core hole on each "
                                    f"inequivalent atom, with GPAW and the {data['xc']} functional.",
                                    ["gpaw", "gpaw_core"]))
        elif kind == "uvvis" and data.get("uvvis", {}).get("continuous"):
            uv = data["uvvis"]
            chiral = bool(uv.get("R_per_eV"))
            items.append(MethodItem(f"UV/Vis absorption{' and electronic circular dichroism' if chiral else ''} "
                                    f"spectra were computed by real-time time-dependent density functional theory "
                                    f"(delta-kick method) with the LCAO implementation of GPAW, the {data['xc']} "
                                    f"functional, the {data['basis']} basis set and a real-space grid of "
                                    f"{data['h']:g} Å: kicks along {', '.join(uv['directions'])} were propagated "
                                    f"for {data['total_fs']:g} fs with a {data['dt_as']:g} as time step, and the "
                                    "Fourier transforms of the time-dependent dipole"
                                    + (" and magnetic" if chiral else "") + " moments were broadened with Gaussian "
                                    "functions.", ["gpaw", "yabana_bertsch", "gpaw_lcaotddft"]
                                    + (["rt_ecd"] if chiral else [])))
        elif kind == "uvvis":
            rotatory = data.get("uvvis", {}).get("rotatory_strengths") or []
            chiral = bool(rotatory) and max(abs(x) for x in rotatory) > 1e-3
            items.append(MethodItem(f"Electronic excitations were computed by linear-response time-dependent density "
                                    f"functional theory (Casida equation) with GPAW in the projector augmented-wave "
                                    f"method, the {data['xc']} functional for the ground state and the kernel, a "
                                    f"real-space grid of {data['h']:g} Å and the Kohn-Sham transitions up to "
                                    f"{data['energy_range_eV']:g} eV; UV/Vis absorption from the oscillator strengths"
                                    + (", electronic circular dichroism from the rotatory strengths in the velocity "
                                       "gauge" if chiral else "")
                                    + "; spectra were broadened with Gaussian functions.",
                                    ["gpaw", "casida", "gpaw_lrtddft"] + (["ecd_units"] if chiral else [])))
        elif kind == "regc":
            res = data.get("reservoir", {})
            ladder = (f"{len(data['temperatures_K'])} temperatures × {len(data['mu_grid'][0])} "
                      + ("H2-type pressures" if res.get("type") == "diatomic" else "chemical potentials"))
            items.append(MethodItem(f"The coverage of {data['gas']} on the slab was computed by replica-exchange grand "
                                    f"canonical Monte Carlo (REGC) on a ladder of {ladder}, with the {data['calculator']} "
                                    "potential; the lowest substrate layers were frozen"
                                    + (", the others free to relax" if data.get("geometry", {}).get("relax_substrate")
                                       else "")
                                    + ". " + ("The gas reservoir was referenced to the diatomic molecule with the "
                                              "dissociation energy and the isolated-atom energy of the same potential. "
                                              if res.get("type") == "diatomic" else "")
                                    + "The samples were reweighted with MBAR into the phase diagram.",
                                    ["regc", "mbar"]))
        elif kind == "excited_state":
            singlet = data["state"].startswith("S1 (spin")
            items.append(MethodItem(f"The {data['state'].split(' ')[0]} excited state was described by ΔSCF with the "
                                    f"maximum overlap method in GPAW (LCAO {data['basis']} basis, {data['xc']} "
                                    "functional), promoting an electron from the HOMO"
                                    + (f"−{data['hole']}" if data['hole'] else "") + " to the LUMO"
                                    + (f"+{data['particle']}" if data['particle'] else "")
                                    + ("; the singlet energy and forces were spin-purified as 2E(mixed) − E(triplet)"
                                       if singlet else "")
                                    + ". Absorption and emission energies are vertical energy differences at the "
                                    "ground- and excited-state minima.",
                                    ["gpaw", "mom", "gpaw_excited"] + (["spin_purification"] if singlet else [])))
        elif kind == "dataset":
            items.append(MethodItem(f"A training set of {data['n_train'] + data['n_valid']} configurations was "
                                    f"generated by Langevin molecular dynamics at "
                                    f"{', '.join(f'{t:g}' for t in data['temperatures'])} K, rattled and relaxed "
                                    f"structures, labelled with {data['calculator']} and split into "
                                    f"{data['n_train']} training and {data['n_valid']} validation configurations.",
                                    []))
    return items


def _qe_items(directory):
    paths = []
    for folder in [directory] + sorted(glob.glob(os.path.join(directory, "*", ""))):   # workflows: one level down
        paths += sorted(glob.glob(os.path.join(folder, "*.in")) + glob.glob(os.path.join(folder, "*.pwi")))
    kinds = []
    for path in paths:
        m = re.search(r"\bcalculation\s*=\s*'(\w+)'", _read(path))
        if m and m.group(1) not in kinds:
            kinds.append(m.group(1))
    extra = []
    if any(os.path.basename(p).endswith("projwfc.in") for p in paths):
        extra.append(MethodItem("Projected densities of states were obtained with projwfc.x.", ["qe2009", "qe2017"]))
    if "bands" in kinds:
        extra.append(MethodItem("Band structures were computed non-self-consistently along a high-symmetry path.",
                                ["qe2009", "qe2017"]))
    for path in paths:
        text = _read(path)
        if "&control" not in text.lower():
            continue
        def value(name):
            m = re.search(rf"\b{name}\s*=\s*'?([^,'\n]+)'?", text, re.I)
            return m.group(1).strip() if m else None
        cut = value("ecutwfc")
        pseudos = re.findall(r"^\s*\w+\s+[\d.]+\s+(\S+\.(?:UPF|upf))", text, re.M)
        functional = value("input_dft")
        text_out = (f"Density functional theory calculations were performed with Quantum ESPRESSO (pw.x), "
                    f"plane-wave cutoff {cut} Ry" if cut else
                    "Density functional theory calculations were performed with Quantum ESPRESSO (pw.x)")
        if functional:
            text_out += f", functional {functional}"
        if pseudos:
            text_out += f", pseudopotentials {', '.join(sorted(set(pseudos)))}"
        smearing = value("smearing")
        if smearing:
            text_out += f", {smearing} smearing of {value('degauss')} Ry"
        kpts = re.search(r"K_POINTS\s*\{?\s*automatic\s*\}?\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", text, re.I)
        if kpts:
            text_out += f", {'×'.join(kpts.groups())} Monkhorst-Pack k-point grid"
        if len(kinds) > 1:
            text_out += f"; calculations: {', '.join(kinds)}"
        return [MethodItem(text_out + ".", ["qe2009", "qe2017"])] + extra
    return []


def _other_code_items(directory):
    items = []
    fdf = glob.glob(os.path.join(directory, "*.fdf"))
    if fdf:
        text = _read(fdf[0])
        xc = re.search(r"XC\.functional\s+(\S+)", text, re.I)
        basis = re.search(r"PAO\.BasisSize\s+(\S+)", text, re.I)
        items.append(MethodItem("Density functional theory calculations were performed with SIESTA"
                                + (f" ({xc.group(1)} functional" if xc else "")
                                + (f", {basis.group(1)} basis)" if basis else (")" if xc else "")) + ".", ["siesta"]))
    for path in glob.glob(os.path.join(directory, "in.*")) + glob.glob(os.path.join(directory, "*.lmp")):
        text = _read(path)
        pair = re.search(r"^\s*pair_style\s+(.+)$", text, re.M)
        if pair:
            items.append(MethodItem(f"Molecular dynamics simulations were performed with LAMMPS (pair style "
                                    f"{pair.group(1).strip()}).", ["lammps"]))
            break
    for path in glob.glob(os.path.join(directory, "*.py")):
        text = _read(path)
        m = re.search(r"GPAW\((.*?)\)\s*$", text, re.M | re.S)
        if "from gpaw import" in text and m:
            xc = re.search(r"xc\s*=\s*'([^']+)'", text)
            items.append(MethodItem("Density functional theory calculations were performed with GPAW"
                                    + (f" ({xc.group(1)} functional)" if xc else "") + ".", ["gpaw"]))
            break
    return items


def describe_run(directory):
    """MethodItems of a run folder (codes, methods, protocol, analyses), in a sensible order."""
    items = []
    scripts = sorted(glob.glob(os.path.join(directory, "*.py")))
    used_ase = False
    for path in scripts:
        text = _read(path)
        doc = _script_doc(text)
        if doc is None:
            continue
        used_ase = used_ase or "from ase" in text
        items += _calculator_items(text)
        items += _protocol_items(doc[1], text)
    items += _qe_items(directory) + _other_code_items(directory) + _results_items(directory)
    if used_ase:
        items.append(MethodItem("Simulations were driven with the Atomic Simulation Environment.", ["ase"]))
    items.append(MethodItem("Inputs were prepared and results analysed with pySNOW.", ["pysnow"]))
    unique, seen = [], set()
    for item in items:
        if item.text not in seen:
            seen.add(item.text)
            unique.append(item)
    return unique


def methods_text(items):
    """(paragraph with [n] markers, ordered list of reference keys)."""
    order = []
    sentences = []
    for item in items:
        marks = []
        for key in item.cite:
            if key not in order:
                order.append(key)
            marks.append(order.index(key) + 1)
        sentences.append(item.text[:-1] + (" [" + ", ".join(map(str, sorted(set(marks)))) + "]" if marks else "")
                         + item.text[-1])
    return " ".join(sentences), order


def bibtex(keys):
    return "\n\n".join(bibtex_entry(k) for k in keys) + "\n"


__all__ = ["MethodItem", "REFERENCES", "describe_run", "methods_text", "bibtex", "bibtex_entry", "reference_text"]
