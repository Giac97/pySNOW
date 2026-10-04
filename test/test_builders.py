import numpy as np
import pytest
from scipy.spatial import cKDTree

pytest.importorskip("ase")
from snow.gui.core import builders  # noqa: E402


@pytest.mark.parametrize("kind,name", [(k, n) for k, table in builders.KINDS.items() for n in table
                                       if k not in builders.NETWORK_KINDS])
def test_ase_builders(kind, name):
    frame = builders.build(kind, name, {f.name: f.default for f in builders.KINDS[kind][name]})
    nn = cKDTree(frame.positions).query(frame.positions, k=2)[0][:, 1]
    assert frame.n_atoms > 1 and nn.min() > 1.5
    if kind == "cluster":
        assert frame.box is None and np.allclose(frame.positions.mean(axis=0), 0, atol=1e-8)
    elif kind == "surface":
        assert frame.pbc == (True, True, False)
    else:
        assert all(frame.pbc)


def test_icosahedron_frame():
    from snow.build.icosahedra import Shell, mackay_path
    frame = builders.icosahedron_frame([Shell(h, k, "Pt", 2.77) for h, k in mackay_path(4)])
    assert frame.n_atoms == 147 and set(frame.elements) == {"Pt"}
