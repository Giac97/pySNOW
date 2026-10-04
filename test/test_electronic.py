"""Volumetric data (cube, CHGCAR, XSF), DOS (projwfc.x, DOSCAR) and band structures (pw.x, EIGENVAL), time series
statistics and batch processing, on small synthetic files."""

import numpy as np
import pytest

from snow.descriptors import timeseries as T
from snow.electronic import bands as B
from snow.electronic import dos as D
from snow.electronic import volumetric as V


def _cell_density(n=(16, 16, 16), a=4.0):
    cell = np.eye(3) * a
    f = np.stack(np.meshgrid(*[np.arange(k) / k for k in n], indexing="ij"), -1)
    pts = f @ cell
    rho = np.zeros(n)
    for s in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3) @ cell:
        rho += 4 * np.exp(-np.sum((pts - s) ** 2, -1) / (2 * 0.5 ** 2)) / (2 * np.pi * 0.5 ** 2) ** 1.5
    return cell, rho


def _write_chgcar(path, cell, rho):
    lines = ["test", "1.0"] + [" ".join(f"{x:.6f}" for x in r) for r in cell] + ["Cu", "1", "Direct",
                                                                                 "0 0 0", ""]
    lines.append(" ".join(map(str, rho.shape)))
    flat = (rho * abs(np.linalg.det(cell))).transpose(2, 1, 0).ravel()
    lines += [" ".join(f"{v:.8e}" for v in flat[k:k + 5]) for k in range(0, flat.size, 5)]
    path.write_text("\n".join(lines) + "\n")


def test_chgcar_cube_xsf(tmp_path):
    cell, rho = _cell_density()
    _write_chgcar(tmp_path / "CHGCAR", cell, rho)
    assert V.is_vasp_volume(str(tmp_path / "CHGCAR")) and not V.is_vasp_volume("chg_notes.txt")
    vf = V.read_volumetric(str(tmp_path / "CHGCAR"))
    vol = vf.volumes["density"]
    assert vol.periodic and np.allclose(vol.data, rho, rtol=1e-6)
    assert abs(vol.integral() - 4.0) < 1e-3
    x, avg = vol.planar_average(2)
    assert len(x) == 16 and abs(avg.mean() * 64 - 4.0) < 1e-3
    assert abs(vol.interpolate([[0, 0, 0]])[0] - rho[0, 0, 0]) < 1e-6      # file precision
    V.write_cube(str(tmp_path / "rho.cube"), vol, vf.elements, vf.positions)
    cube = V.read_volumetric(str(tmp_path / "rho.cube"))
    c = next(iter(cube.volumes.values()))
    assert np.allclose(c.data, rho, rtol=1e-4, atol=1e-8) and cube.elements == ["Cu"]
    padded = np.pad(rho, ((0, 1), (0, 1), (0, 1)), mode="wrap")
    lines = ["CRYSTAL", "PRIMVEC"] + [" ".join(map(str, r)) for r in cell] + ["PRIMCOORD", "1 1", "29 0 0 0",
                                                                            "BEGIN_BLOCK_DATAGRID_3D", "x",
                                                                            "BEGIN_DATAGRID_3D_rho", "17 17 17",
                                                                            "0 0 0"]
    lines += [" ".join(map(str, r)) for r in cell]
    lines += [" ".join(f"{v:.8e}" for v in padded.transpose(2, 1, 0).ravel()[k:k + 6])
              for k in range(0, padded.size, 6)] + ["END_DATAGRID_3D", "END_BLOCK_DATAGRID_3D"]
    (tmp_path / "rho.xsf").write_text("\n".join(lines) + "\n")
    x = V.read_volumetric(str(tmp_path / "rho.xsf"))
    assert x.volumes["rho"].periodic and np.allclose(x.volumes["rho"].data, rho, rtol=1e-6)
    assert V.macroscopic_average(np.arange(10.0), np.ones(10), 3.0).mean() == pytest.approx(1.0)


def test_volume_modifiers(tmp_path):
    pytest.importorskip("pyvista")
    from snow.gui.core import modifiers  # noqa: F401
    from snow.gui.core.io import open_source
    from snow.gui.core.pipeline import REGISTRY, Context
    cell, rho = _cell_density()
    _write_chgcar(tmp_path / "CHGCAR", cell, rho)
    src = open_source(str(tmp_path / "CHGCAR"))
    frame = src.get_frame(0)
    assert src.fmt == "volume" and "density" in frame.volumes and all(frame.pbc)
    out = REGISTRY["VolumeIsosurface"](level=0.2).apply(frame, Context())
    assert "isosurface +" in out.meshes and 0 < out.attributes["Integral inside (+)"] < 4
    out = REGISTRY["VolumeSlice"]().apply(frame, Context())
    assert len(out.meshes["slice"].faces) > 100
    out = REGISTRY["PlanarAverage"](window=1.0).apply(frame, Context())
    assert "Planar average (c)" in out.tables
    out = REGISTRY["SphereCharges"](radius=1.5).apply(frame, Context())
    assert 2.5 < out.properties["Sphere integral"][0] < 4.01
    out = REGISTRY["VolumeArithmetic"](file1=str(tmp_path / "CHGCAR")).apply(frame, Context())
    assert abs(out.attributes["difference: max"]) < 1e-9


def _write_projwfc(d, spin=False):
    e = np.linspace(-10, 5, 301)
    dos_d = np.exp(-((e + 2) ** 2) / 2)
    dos_s = 0.2 * np.ones_like(e)
    if spin:
        tot = np.column_stack([e, dos_d + dos_s, dos_d * 0.8 + dos_s, dos_d + dos_s, dos_d * 0.8 + dos_s])
        np.savetxt(d / "x.pdos_tot", tot, header="E (eV)  dosup(E)   dosdw(E)  pdosup(E)  pdosdw(E)")
        np.savetxt(d / "x.pdos_atm#1(Pt)_wfc#2(d)", np.column_stack([e, dos_d, dos_d * 0.8]),
                   header="E (eV)  ldosup(E)  ldosdw(E)")
    else:
        np.savetxt(d / "x.pdos_tot", np.column_stack([e, dos_d + dos_s, dos_d + dos_s]),
                   header="E (eV)  dos(E)    pdos(E)")
        np.savetxt(d / "x.pdos_atm#1(Pt)_wfc#2(d)", np.column_stack([e, dos_d, dos_d]),
                   header="E (eV)   ldos(E)   pdos(E)")
        np.savetxt(d / "x.pdos_atm#1(Pt)_wfc#1(s)", np.column_stack([e, dos_s, dos_s]),
                   header="E (eV)   ldos(E)   pdos(E)")
    (d / "x.scf.out").write_text("Program PWSCF v.7\n     the Fermi energy is    -1.0000 ev\n")


def test_projwfc_and_d_band_centre(tmp_path):
    _write_projwfc(tmp_path)
    d = D.read_dos(str(tmp_path / "x.pdos_tot"))
    assert d.fermi == -1.0 and not d.spin and len(d.projections) == 2
    g = d.grouped("element+orbital")
    centre, width, n = D.band_moments(d.energy, g["Pt d"])
    assert abs(centre + 2) < 1e-3 and abs(width - 1) < 1e-2
    assert D.is_dos_file("x.pdos_atm#3(O)_wfc#1(s)") and D.is_dos_file("DOSCAR")
    spin_dir = tmp_path / "spin"
    spin_dir.mkdir()
    _write_projwfc(spin_dir, spin=True)
    s = D.read_dos(str(spin_dir / "x.pdos_atm#1(Pt)_wfc#2(d)"))
    assert s.spin and s.projections[0].dos.shape[1] == 2


def test_doscar(tmp_path):
    e = np.linspace(-5, 5, 11)
    lines = ["  2  2  1  0", "x", "x", "x", "x", f" 5.0 -5.0 {len(e)} 0.5 1.0"]
    lines += [f"{x:.3f} {1.0:.3f} {0.0:.3f}" for x in e]
    for atom in range(2):
        lines.append(f" 5.0 -5.0 {len(e)} 0.5 1.0")
        lines += [f"{x:.3f} 0.1 0.2 0.3" for x in e]
    (tmp_path / "DOSCAR").write_text("\n".join(lines) + "\n")
    (tmp_path / "POSCAR").write_text("x\n1\n1 0 0\n0 1 0\n0 0 1\nPt O\n1 1\nDirect\n0 0 0\n0.5 0.5 0.5\n")
    d = D.read_dos(str(tmp_path / "DOSCAR"))
    assert d.fermi == 0.5 and [p.element for p in d.projections][::3] == ["Pt", "O"]
    assert {p.orbital for p in d.projections} == {"s", "p", "d"}


PW_BANDS = """     Program PWSCF v.7
     lattice parameter (alat)  =      10.2000  a.u.
     number of electrons       =         8.00
     End of band structure calculation

          k = 0.0000 0.0000 0.8000 (   331 PWs)   bands (ev):

    -5.8099   6.2549   6.2549   6.2549   8.8221   8.8221

          k = 0.0000 0.0000 0.9000 (   335 PWs)   bands (ev):

    -4.7668   5.9810   6.0722   6.0722   7.0000   9.0571

          k = 0.0000 0.0000 1.0000 (   335 PWs)   bands (ev):

    -3.6337   5.3339   5.6601   5.6601   6.9000   9.6301

          k = 0.0000 0.0000 0.0000 (   335 PWs)   bands (ev):

    -5.8099   6.2549   6.2549   6.2549   8.8221   8.8221

          k = 0.0000 0.1000 0.1000 (   335 PWs)   bands (ev):

    -5.0000   5.5000   5.6000   5.7000   8.0000   8.5000

     Writing output data file
"""


def test_pw_bands_gap_and_path(tmp_path):
    (tmp_path / "si.band.out").write_text(PW_BANDS)
    b = B.read_bands(str(tmp_path / "si.band.out"))
    assert b.energies.shape == (5, 6, 1) and b.n_electrons == 8
    assert b.breaks == [3] and 3 in b.special_points()
    g = b.gap()
    assert not g["metal"] and not g["direct"] and g["gap"] == pytest.approx(6.9 - 6.2549)
    assert g["k_vbm"] in (0, 3) and g["k_cbm"] == 2
    assert b.distances[3] == b.distances[2]          # the jump back to Γ has no length
    bs = D.dos_from_bands(b, sigma=0.1)
    assert bs.total.shape[1] == 1 and abs(np.trapezoid(bs.total[:, 0], bs.energy) - 6) < 0.05


def test_eigenval(tmp_path):
    lines = ["    1    1    1    1", "x", "x", "x", "x", "    8    2    3", ""]
    for k, e in enumerate(([-1.0, 0.0, 2.0], [-0.5, 0.9, 1.0])):
        lines += [f"  0.0 0.0 {0.5 * k}  0.5"] + [f"  {i + 1}  {v}  1.0" for i, v in enumerate(e)] + [""]
    (tmp_path / "EIGENVAL").write_text("\n".join(lines) + "\n")
    b = B.read_bands(str(tmp_path / "EIGENVAL"), fermi=0.75)
    assert b.energies.shape == (2, 3, 1)
    assert b.gap()["metal"] and b.n_electrons == 8


def test_timeseries_statistics():
    rng = np.random.default_rng(1)
    phi, n = 0.8, 50000
    y = np.zeros(n)
    e = rng.normal(size=n)
    for i in range(1, n):
        y[i] = phi * y[i - 1] + e[i]
    assert abs(T.correlation_time(y) - (1 + phi) / (2 * (1 - phi))) < 0.6
    assert abs(T.correlation_time(rng.normal(size=4000)) - 0.5) < 0.15
    z = np.concatenate([np.linspace(8, 0, 200), rng.normal(size=2000)])
    assert 120 < T.detect_equilibration(z)[0] < 260
    slope, err = T.drift(np.arange(200.0), 0.1 * np.arange(200) + rng.normal(size=200))
    assert abs(slope - 0.1) < 5 * err
    assert np.allclose(T.running_average([1, 2, 3, 4, 5], 3), [1.5, 2, 3, 4, 4.5])
    s = T.summary(z, discard=200)
    assert abs(s["mean"]) < 0.1 and s["n"] == 2000


def test_batch_processing(tmp_path):
    from snow.gui.core import batch, modifiers as M
    from snow.gui.core.pipeline import Pipeline
    for k, n in enumerate((2, 3)):
        pos = np.random.default_rng(k).normal(size=(n * 5, 3)) * 3
        (tmp_path / f"c{k}.xyz").write_text(f"{len(pos)}\nenergy={-k:.1f}\n" +
                                            "".join(f"Au {p[0]} {p[1]} {p[2]}\n" for p in pos))
    (tmp_path / "bad.xyz").write_text("nonsense\n")
    (tmp_path / "notes.txt").write_text("x")
    files = batch.collect_files([str(tmp_path)])
    assert [f.rsplit("/", 1)[1] for f in files] == ["bad.xyz", "c0.xyz", "c1.xyz"]
    pipe = Pipeline(None, [M.CoordinationNumber(cutoff=3.0)]).to_dict()
    rows = batch.run_batch(files, pipe)
    assert len(rows) == 3 and "cannot read" in rows[0]["Errors"]
    assert rows[1]["Number of atoms"] == 10 and rows[2]["energy"] == -1.0 and "Mean CN" in rows[1]
    batch.write_csv(str(tmp_path / "out.csv"), rows)
    header = (tmp_path / "out.csv").read_text().splitlines()[0].split(",")
    assert header[:2] == ["File", "Frame"] and header[-1] == "Errors"
    assert batch.frame_indices(10, "all", 3) == [0, 3, 6, 9] and batch.frame_indices(10, "last") == [9]
