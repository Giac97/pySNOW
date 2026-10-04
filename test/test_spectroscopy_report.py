"""EXAFS inputs and transforms, XPS ΔSCF scripts, Raman option of the vibrations task, methods & citations."""

import json
import os

import numpy as np
import pytest

from snow.descriptors.exafs import (average_chi, choose_absorbers, chi_r, cluster_around, feff_input,
                                    hanning_window)
from snow.gui.core import Frame, ase_run, ase_tasks, citations, spectro_tasks


def fcc_cu():
    cell = np.eye(3) * 3.615
    basis = np.array([[0, 0, 0], [.5, .5, 0], [.5, 0, .5], [0, .5, .5]]) * 3.615
    return Frame(np.array(["Cu"] * 4), basis, box=cell, pbc=(True, True, True))


def ethanol():
    pos = np.array([[1.168, -0.400, 0.0], [0.0, 0.559, 0.0], [-1.190, -0.229, 0.0], [-1.946, 0.361, 0.0],
                    [2.110, 0.159, 0.0], [1.120, -1.042, 0.885], [1.120, -1.042, -0.885],
                    [0.050, 1.208, 0.884], [0.050, 1.208, -0.884]])
    return Frame(np.array(["C", "C", "O", "H", "H", "H", "H", "H", "H"]), pos)


def test_feff_input_periodic_cluster():
    cu = fcc_cu()
    el, rel = cluster_around(cu.elements, cu.positions, 0, 4.0, cu.box, cu.pbc)
    dist = np.linalg.norm(rel, axis=1)
    assert dist[0] == 0 and np.sum(np.isclose(dist, 2.556, atol=1e-3)) == 12 and np.sum(np.isclose(dist, 3.615)) == 6
    text = feff_input(cu.elements, cu.positions, 0, "K", rpath=5.0, cell=cu.box, pbc=cu.pbc)
    assert "EDGE K" in text and "RPATH 5" in text and "SCF" not in text
    assert "  0 29 Cu" in text and "  1 29 Cu" in text and text.rstrip().endswith("END")
    with_scf = feff_input(cu.elements, cu.positions, 0, scf_radius=4.5, cell=cu.box, pbc=cu.pbc)
    assert "SCF 4.5" in with_scf
    with pytest.raises(ValueError, match="Edge"):
        feff_input(cu.elements, cu.positions, 0, "M5")


def test_absorbers_and_average():
    elements = [np.array(["Cu", "Au", "Cu"])] * 50
    chosen = choose_absorbers(50, lambda f: elements[f], "Cu", snapshots=5, per_snapshot=1)
    assert len(chosen) == 5 and all(elements[f][i] == "Cu" for f, i in chosen)
    assert sorted({f for f, _ in chosen}) == [0, 12, 24, 37, 49]
    with pytest.raises(ValueError, match="No Pt"):
        choose_absorbers(50, lambda f: elements[f], "Pt")
    k = np.arange(0, 16, 0.05)
    k_avg, mean, std = average_chi([(k, np.sin(2 * k)), (k, -np.sin(2 * k))])
    assert np.allclose(mean, 0, atol=1e-12) and np.allclose(std, np.abs(np.sin(2 * k_avg)))


def test_chi_r_single_shell():
    # one shell at distance R0 with no phase shift: χ(k) = sin(2kR0) -> |χ(R)| peaks at R0
    k = np.arange(0, 18, 0.05)
    r, mag, re, im = chi_r(k, np.sin(2 * k * 2.5), kweight=0, kmin=3, kmax=15, dk=1)
    assert abs(r[np.argmax(mag)] - 2.5) < 0.05
    w = hanning_window(k, 3, 15, 1)
    assert w[(k > 4) & (k < 14)].min() == 1 and w[k < 2.4].max() == 0 and w[k > 15.6].max() == 0


def test_exafs_files():
    cu = fcc_cu()
    settings = {f.name: f.default for f in spectro_tasks.exafs_fields(["Cu"])}
    settings.update(snapshots=3, per_snapshot=2)
    files = spectro_tasks.exafs_files([cu, cu, cu], settings, stop_file="STOP_SNOW")
    sites = [n for n in files if n.endswith("feff.inp")]
    assert len(sites) == 6 and "exafs.py" in files
    compile(files["exafs.py"], "exafs.py", "exec")
    assert "STOP_FILE = 'STOP_SNOW'" in files["exafs.py"] and "feff8l" in files["exafs.py"]


def test_xps_files():
    frame = ethanol()
    groups = spectro_tasks.inequivalent_atoms(frame.elements, frame.positions, "H")
    assert sorted(len(g) for g in groups.values()) == [1, 1, 2, 2]            # mirror-equivalent hydrogens
    settings = {f.name: f.default for f in spectro_tasks.xps_fields(frame.species())}
    files = spectro_tasks.xps_files(frame, dict(settings, element="C"))
    script = files["xps.py"]
    compile(script, "xps.py", "exec")
    # the core-hole dataset carries the +1 of the missing core electron: no extra charge for the full core hole
    assert "charge=0, spinpol=True" in script and "fch1s" in script and "atoms.center(vacuum=5)" in script
    excited = spectro_tasks.xps_files(frame, dict(settings, element="C", hole="excited (neutral, xch)"))
    assert "charge=-1" in excited["xps.py"]
    crystal = spectro_tasks.xps_files(Frame(np.array(["Si", "Si"]), np.array([[0, 0, 0], [1.36, 1.36, 1.36]]),
                                            box=np.array([[0, 2.72, 2.72], [2.72, 0, 2.72], [2.72, 2.72, 0]]),
                                            pbc=(True, True, True)),
                                      dict(settings, element="Si", mode="pw"))
    assert "charge=-1" in crystal["xps.py"] and "'pw'" in crystal["xps.py"] and "fch2p" in crystal["xps.py"]
    with pytest.raises(ValueError, match="selected"):
        spectro_tasks.xps_files(frame, dict(settings, element="O", sites="selected"))
    with pytest.raises(ValueError, match="No N atoms"):
        spectro_tasks.xps_files(frame, dict(settings, element="N"))
    spectrum = spectro_tasks.xps_spectrum([0.0, 1.5], [1, 2], np.array([0.0, 1.5, 10.0]), 0.4)
    assert spectrum[1] == pytest.approx(2.0, abs=1e-3) and spectrum[2] < 1e-6


def test_raman_option():
    values = ase_run.default_values()["Calculator"]
    values["calculator"] = "xTB (tblite)"
    vib = {f.name: f.default for f in ase_tasks.VIB_FIELDS}
    vib["raman"] = True
    script = ase_tasks.vib_script(ethanol(), values, vib)
    compile(script, "vib.py", "exec")
    assert "def polarizability" in script and "RAMAN = True" in script and "XTB_OPTIONS = {'method': 'GFN2-xTB'" in script
    with pytest.raises(ValueError, match="xTB"):
        ase_tasks.vib_script(ethanol(), dict(values, calculator="EMT (ASE)"), vib)
    assert "RAMAN = False" in ase_tasks.vib_script(ethanol(), values, dict(vib, raman=False))


def test_methods_and_citations(tmp_path):
    values = ase_run.default_values()["Calculator"]
    values.update(calculator="xTB (tblite)", xtb_solvation="ALPB", xtb_solvent="water")
    stages = [ase_run.Stage("minimize", 100), ase_run.Stage("md", 500, thermostat="bussi", t_start=300, t_end=600)]
    (tmp_path / "ase_run.py").write_text(ase_run.script(ethanol(), {"Calculator": values,
                                                                    "Run": ase_run.default_values()["Run"]}, stages))
    (tmp_path / "xps.json").write_text(json.dumps({"pysnow_results": "xps", "element": "C", "level": "1s",
                                                   "xc": "PBE", "hole": "full (charge +1)", "sites": []}))
    items = citations.describe_run(str(tmp_path))
    text, keys = citations.methods_text(items)
    assert "GFN2-xTB" in text and "ALPB implicit solvation model (water)" in text
    assert "(1) FIRE minimization" in text and "temperature ramped linearly from 300 to 600 K" in text
    assert "ΔSCF" in text and text.rstrip().endswith("pySNOW [" + str(len(keys)) + "].")
    for key in ("gfn2", "alpb", "tblite", "fire", "bussi", "gpaw", "gpaw_core", "ase", "pysnow"):
        assert key in keys
    bib = citations.bibtex(keys)
    assert bib.count("@") == len(keys) and "doi = {10.1021/acs.jctc.8b01176}" in bib
    assert all(citations.reference_text(k) for k in citations.REFERENCES)
    assert citations.stage_prose("basin hopping, 50 trials at 1200 K, Δr ≤ 0.3 Å, 20% exchanges").startswith(
        "basin-hopping global optimization (50 trials at 1200 K")


def test_report_files(tmp_path):
    pytest.importorskip("matplotlib")
    from snow.gui.app.report_dialog import report_html, write_pdf
    import io
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4, 3))
    fig.add_subplot(111).plot([0, 1], [1, 0])
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    tables = [(["A", "B"], [["1", "2"]] * 60)]
    html = report_html("Report", "Some methods [1].", ["gfn2"], [buffer.getvalue()], tables)
    assert "data:image/png;base64," in html and "<li>Bannwarth" in html and html.count("<tr>") == 61
    path = write_pdf(str(tmp_path / "r.pdf"), "Report", "Some methods [1].", ["gfn2"], [buffer.getvalue()], tables,
                     panel_figures_=[fig])
    assert open(path, "rb").read(5) == b"%PDF-" and os.path.getsize(path) > 2000
