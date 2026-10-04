"""Debye XRD, total scattering, fits, vibrational DOS and microscopy simulations."""

import numpy as np
import pytest
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist

from snow.descriptors import microscopy as mc
from snow.descriptors import scattering as sc
from snow.descriptors import vibrational as vb

ase = pytest.importorskip("ase")
from ase.build import bulk  # noqa: E402
from ase.cluster import Decahedron, Icosahedron  # noqa: E402


def test_form_factors():
    for el, z in (("C", 6), ("Cu", 29), ("Pd", 46), ("Au", 79)):
        assert sc.xray_form_factor(el, 0.0) == pytest.approx(z, abs=0.05)
    assert sc.xray_form_factor("Au", 4 * np.pi * 0.4) == pytest.approx(52.6, abs=1.0)   # sin(theta)/lambda = 0.4
    from snow.descriptors.saxs import thomson
    assert thomson("Pd", 0.0) == pytest.approx(46, abs=0.05)          # all five Gaussians (Waasmaier-Kirfel)
    assert sc.neutron_length("Ni") == pytest.approx(10.3, abs=0.1)


def test_debye_matches_direct_sum():
    a = Icosahedron("Au", 3)
    el = np.array(a.get_chemical_symbols())
    el[::3] = "Cu"
    q = np.linspace(0.5, 8, 40)
    d = cdist(a.positions, a.positions)
    f = sc.scattering_factors(["Au", "Cu"], q)
    F = np.array([f[e] for e in el])
    direct = np.array([np.sum(np.outer(F[:, k], F[:, k]) * np.sinc(d * q[k] / np.pi)) for k in range(len(q))])
    assert np.allclose(sc.debye_intensity(el, a.positions, q, bin_width=0.001), direct, rtol=5e-3)


def test_powder_pattern_bulk_peaks():
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    el, pos = sc.crystallite(cu.get_chemical_symbols(), cu.positions, cu.cell.array, 40.0)
    tt = np.arange(30, 92, 0.05)
    intensity = sc.powder_pattern(el, pos, tt)
    peaks, _ = find_peaks(intensity, prominence=0.05 * intensity.max())
    d = 3.615 / np.sqrt([3, 4, 8, 11])
    expected = 2 * np.degrees(np.arcsin(1.54056 / (2 * d)))
    assert np.allclose(tt[peaks][:4], expected, atol=0.15)
    assert sc.q_to_two_theta(sc.two_theta_to_q(43.3, 1.54), 1.54) == pytest.approx(43.3)


def test_total_scattering_first_peak():
    cu = bulk("Cu", "fcc", a=3.615, cubic=True)
    el, pos = sc.crystallite(cu.get_chemical_symbols(), cu.positions, cu.cell.array, 30.0)
    r = np.linspace(1.5, 6, 451)
    s, f, g = sc.total_scattering(el, pos, np.linspace(0.5, 25, 600), r, lorch=True)
    assert r[np.argmax(g)] == pytest.approx(3.615 / np.sqrt(2), abs=0.02)


def test_fit_and_ranking(tmp_path):
    ico, deca = Icosahedron("Au", 4), Decahedron("Au", 4, 2, 1)
    tt = np.arange(25, 90, 0.05)
    models = [sc.powder_pattern(m.get_chemical_symbols(), m.positions, tt, fwhm=0.1) for m in (ico, deca)]
    rng = np.random.default_rng(0)
    y = 2e-3 * models[1] + 100 + 0.5 * tt + rng.normal(0, 1, len(tt))
    path = tmp_path / "exp.xy"
    np.savetxt(path, np.column_stack([tt, y]), header="2theta I")
    x, yy = sc.load_pattern(str(path))
    fits = [sc.fit_pattern(x, yy, tt, m) for m in models]
    assert fits[1]["Rwp"] < 0.01 < fits[0]["Rwp"] and fits[1]["scale"] == pytest.approx(2e-3, rel=0.01)


def test_vdos_peaks():
    dt = 0.002
    t = np.arange(4000) * dt
    rng = np.random.default_rng(0)
    pos = np.zeros((len(t), 10, 3))
    for a in range(10):
        pos[:, a, 0] = 0.1 * np.cos(2 * np.pi * 8.0 * t + rng.uniform(0, 6.3))
    freq, dos = vb.vdos(vb.vacf(vb.velocities(pos, dt), max_lag=1500), dt)
    assert freq[np.argmax(dos)] == pytest.approx(8.0, abs=0.2)
    assert np.trapezoid(dos, freq) == pytest.approx(1.0)
    spec = vb.broadened_spectrum([100, 300], np.linspace(0, 400, 801), 20)
    assert np.trapezoid(spec, np.linspace(0, 400, 801)) == pytest.approx(1.0, abs=1e-3)


def test_microscopy_images():
    deca = Decahedron("Au", 3, 2, 0)
    xyz = mc.view_coordinates(deca.positions, [0, 0, 60], [0, 0, 0], [0, 1, 0])
    assert np.allclose(xyz[:, 2], deca.positions[:, 2])                # looking down -z: z towards the viewer
    img, ext = mc.stem_haadf(deca.get_chemical_symbols(), xyz, pixel=0.1)
    assert img.max() > 0 and img[0, 0] < 1e-3 * img.max()             # atoms bright, vacuum dark
    assert mc.electron_wavelength(200) == pytest.approx(0.02508, abs=1e-5)
    img, ext, par = mc.hrtem(deca.get_chemical_symbols(), xyz, kv=300, pixel=0.1)
    assert par["defocus"] < 0 and 0 < img.min() < 1 < img.max()
    h, ext = mc.afm_topography(["Au", "Au"], np.array([[0, 0, 0.0], [5, 0, 2.0]]), tip_radius=0.0, pixel=0.1)
    assert h.max() == pytest.approx(mc.vdw_radius("Au"), abs=0.05)
    fz, df, ext = mc.afm_lennard_jones(["C"], np.zeros((1, 3)), height=3.0, pixel=0.2)
    assert fz.min() < 0                                                 # attraction at 3 Å


def test_microscopy_large_structures_memory_and_cancel():
    """Large structures: HRTEM memory does not grow with the number of atoms, AFM touches only local windows,
    oversized images are refused with advice, and the progress callback can cancel."""
    import resource
    from snow.descriptors import microscopy as mc
    rng = np.random.default_rng(0)
    n = 40000                                           # a 60 Å slab of random atoms (fast, memory bound before)
    xyz = rng.uniform([-30, -30, -10], [30, 30, 10], (n, 3))
    el = np.where(rng.random(n) < 0.5, "Au", "Pt")
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    img, ext, _ = mc.hrtem(el, xyz, pixel=0.2, slice_thickness=4.0)
    grown_gb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1e6
    assert np.isfinite(img).all() and grown_gb < 1.0
    topo, _ = mc.afm_topography(el, xyz, pixel=0.2)
    assert np.isfinite(topo).all() and topo.max() <= 1e-9 + max(mc.vdw_radius("Au"), mc.vdw_radius("Pt"))
    fz, df, _ = mc.afm_lennard_jones(el, xyz, pixel=0.3)
    assert np.isfinite(fz).all() and np.isfinite(df).all()
    with pytest.raises(mc.ImageTooLarge):
        mc.stem_haadf(el, xyz, pixel=0.005)
    calls = []
    with pytest.raises(mc.Cancelled):
        mc.hrtem(el, xyz, pixel=0.2, progress=lambda f: calls.append(f) or len(calls) > 2)
    assert mc._fast_even(2472) == 2500 and mc._fast_even(2475) % 2 == 0


def test_hrtem_matches_direct_sum():
    """The FFT deposition of the projected potential agrees with the direct per-atom phase sum."""
    from snow.descriptors import microscopy as mc
    ase_cluster = pytest.importorskip("ase.cluster")
    a = ase_cluster.Icosahedron("Au", 3)
    el, xyz = np.array(a.get_chemical_symbols()), a.positions
    img, (x0, x1, y0, y1), par = mc.hrtem(el, xyz, size=24.0, pixel=0.1)
    # direct reference of the projected potential of all atoms in one slice
    ny, nx = img.shape
    kx = np.fft.fftfreq(nx, 0.1)[None, :]
    ky = np.fft.fftfreq(ny, 0.1)[:, None]
    k = np.sqrt(kx ** 2 + ky ** 2)
    band = k <= 2 / 3 * k.max()
    phase = sum(np.exp(-2j * np.pi * (kx * (x - x0) + ky * (y - y0))) for x, y in xyz[:, :2])
    direct = np.fft.ifft2(47.878 * mc.electron_form_factor("Au", k / 2) * phase * band).real
    density = np.zeros((ny, nx), np.float32)
    mc._deposit(density, (xyz[:, 0] - x0) / 0.1, (xyz[:, 1] - y0) / 0.1)
    tent = np.sinc(kx * 0.1) ** 2 * np.sinc(ky * 0.1) ** 2
    fast = np.fft.ifft2(np.where(band, 47.878 * mc.electron_form_factor("Au", k / 2) / tent, 0)
                        * np.fft.fft2(density)).real
    # sub-pixel sampling error of the deposition: ~0.5 % on the potential (~0.1 % on the final images)
    assert np.corrcoef(direct.ravel(), fast.ravel())[0, 1] > 0.99
