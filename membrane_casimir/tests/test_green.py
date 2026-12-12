import numpy as np
import pytest

from casimir.lattice import TriangularLattice
from casimir.operators import stiffness
from casimir.solvers.exact import pair_scan
from casimir.solvers.green import GreenSolver


@pytest.mark.parametrize("direction", ["e1", "e1+e2"])
@pytest.mark.parametrize("bc", ["free", "tilt_fixed", "pinned"])
@pytest.mark.parametrize("r", [2.0, 3.5])
def test_green_equals_sparse_logdet(direction, bc, r):
    lat = TriangularLattice(36)
    R, F, _ = pair_scan(lat, r, direction, bc=bc)
    s = np.arange(len(R)) + int(np.floor(2 * r / np.linalg.norm(lat.lattice_vector(direction, 1)))) + 1
    Rg, Fg, _, _ = GreenSolver(lat).free_energy_pair(r, s, direction, bc)
    assert np.allclose(R, Rg)
    V, Vg = F - F[-1], Fg - Fg[-1]
    assert np.allclose(V, Vg, atol=1e-9 * np.abs(V).max() + 1e-12)
