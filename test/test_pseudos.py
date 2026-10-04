import os

import pytest

from snow.gui.core import pseudos

V2 = '''<UPF version="2.0.1">
<PP_INFO>
    Suggested minimum cutoff for wavefunctions:  45. Ry
    Suggested minimum cutoff for charge density: 360. Ry
</PP_INFO>
<PP_HEADER generated="x" element="Pd" pseudo_type="PAW" is_paw="true" functional=" SLA  PW   PSX  PSC"
 z_valence="1.000000000000e1" wfc_cutoff="0.0" rho_cutoff="0.0"/>
'''
V1 = '''<PP_HEADER>
   0                   Version Number
  Pd                   Element
   US                  Ultrasoft pseudopotential
    T                  Nonlinear Core Correction
 SLA  PW   PBE  PBE     PBE  Exchange-Correlation functional
   10.00000000000      Z valence
</PP_HEADER>
'''


def test_normalize_functional():
    assert pseudos.normalize_functional(" SLA  PW   PBX  PBC") == "PBE"
    assert pseudos.normalize_functional("SLA PW PSX PSC") == "PBEsol"
    assert pseudos.normalize_functional("PBESOL") == "PBEsol"
    assert pseudos.normalize_functional("SLA PZ NOGX NOGC") == "LDA"


def test_upf_headers(tmp_path):
    (tmp_path / "a.UPF").write_text(V2)
    (tmp_path / "b.UPF").write_text(V1)
    v2 = pseudos.upf_info(str(tmp_path / "a.UPF"))
    assert (v2.element, v2.functional, v2.pseudo_type, v2.z_valence) == ("Pd", "PBEsol", "PAW", 10.0)
    assert (v2.ecutwfc, v2.ecutrho) == (45.0, 360.0)
    v1 = pseudos.upf_info(str(tmp_path / "b.UPF"))
    assert (v1.element, v1.functional, v1.pseudo_type, v1.z_valence) == ("Pd", "PBE", "US", 10.0)
    assert v1.ecutwfc is None


def test_local_files_and_cutoffs(tmp_path):
    for name in ("Pd.pbe-n-kjpaw_psl.1.0.0.UPF", "P.pbe.UPF", "pd_lowercase.upf", "Pt.UPF", "notes.txt"):
        (tmp_path / name).write_text("")
    assert pseudos.local_files(str(tmp_path), "Pd") == ["Pd.pbe-n-kjpaw_psl.1.0.0.UPF", "pd_lowercase.upf"]
    assert pseudos.local_files(str(tmp_path), "P") == ["P.pbe.UPF"]
    nc = pseudos.UPFInfo(pseudo_type="NC", ecutwfc=80.0)
    paw = pseudos.UPFInfo(pseudo_type="PAW", ecutwfc=45.0, ecutrho=360.0)
    assert pseudos.suggest_cutoffs([nc]) == (80.0, 320.0)
    assert pseudos.suggest_cutoffs([nc, paw]) == (80.0, 640.0)            # dual 8 with ultrasoft/PAW
    assert pseudos.suggest_cutoffs([pseudos.UPFInfo(pseudo_type="NC")]) == (30.0, 120.0)


def test_library_catalog():
    for lib in pseudos.LIBRARIES.values():
        assert lib.functionals and lib.types
    assert pseudos.online_candidates("Pd", "SG15 ONCV 1.2", "PBEsol", "NC") == []   # not offered by SG15


@pytest.mark.skipif(not os.environ.get("SNOW_ONLINE_TESTS"), reason="set SNOW_ONLINE_TESTS=1 to test downloads")
def test_online_download(tmp_path):
    for library, xc, kind in (("pslibrary 1.0.0", "PBE", "PAW"), ("PseudoDojo 0.4 standard", "PBEsol", "NC"),
                              ("SG15 ONCV 1.2", "PBE", "NC")):
        candidate = pseudos.online_candidates("O", library, xc, kind)[0]
        info = pseudos.upf_info(pseudos.download(candidate, str(tmp_path)))
        assert info.element == "O" and info.functional == xc and info.pseudo_type == kind
