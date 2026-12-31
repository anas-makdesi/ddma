"""Grid optimisation of Ajeleye, Lavaei, Zamani 2023 (Sec. III-D, Eq. (16), Thm. 3)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core.finite_model.rectangular import RectangularPartition  # noqa: E402
from ddma.methods.cell_shape import predicted_successors  # noqa: E402
from ddma.methods.growth_bound import (  # noqa: E402
    LipschitzBounds,
    build_growth_bound_abstraction,
    grid_coefficients,
    growth_bound,
    optimal_grid,
    optimise_grid,
)

LAM = np.array([0.02, 0.01])
TAU = 0.2


def eq16(theta, eta):
    """E_j(e^alpha) of paper Eq. (16), typed from the paper (index i on the bracket)."""
    n = len(eta)
    out = 1.0
    for i in range(n):
        s = 2 * (theta @ LAM)[i] * TAU + sum((np.eye(n) + theta)[i, j] * eta[j] for j in range(n))
        out *= s / eta[i]
    return out


def test_coefficients_match_eq16():
    th = np.array([[1.2, 0.3], [0.0, 0.7]])
    ((A, p),) = grid_coefficients(th, LAM, TAU)
    for eta in ([0.1, 0.2], [0.3, 0.05]):
        assert predicted_successors(np.array(eta), A, p) == pytest.approx(eq16(th, eta))


def test_coefficients_count_cells_of_reach_box_cell_side_reading():
    # E is the mean number of cells of side eta met by c + [-chi(eta / 2), chi(eta / 2)]
    # when c is uniform over a cell (Weber et al. 2017, Thm. IV.1); chi of paper Eq. (6)
    rng = np.random.default_rng(0)
    th = np.array([[1.5, 0.4], [0.2, 0.9]])
    eta = np.array([0.1, 0.25])
    rho = growth_bound(th, eta / 2, LAM, TAU)
    c = rng.uniform(0, eta, (200_000, 2))
    count = np.prod(np.floor((c + rho) / eta) - np.floor((c - rho) / eta) + 1, axis=1)
    ((A, p),) = grid_coefficients(th, LAM, TAU)
    assert count.mean() == pytest.approx(predicted_successors(eta, A, p), rel=5e-3)


def test_coefficients_reject_bad_input():
    with pytest.raises(ValueError):
        grid_coefficients(np.ones(3), LAM, TAU)
    with pytest.raises(ValueError):
        grid_coefficients(-np.eye(2), LAM, TAU)
    assert len(grid_coefficients(np.ones((4, 5, 2, 2)), LAM, TAU)) == 20


def test_optimal_grid_keeps_volume_and_is_unique_for_irreducible_theta():
    th = np.array([[0.5, 2.0], [0.1, 0.5]])  # irreducible: paper Thm. 3
    s = optimal_grid(th, LAM, TAU, 0.01)
    assert np.prod(s.widths) == pytest.approx(0.01)
    assert s.unique and s.converged
    ((A, p),) = grid_coefficients(th, LAM, TAU)
    # no other point of the volume plane does better
    for t in np.linspace(-1, 1, 41):
        eta = s.widths * np.exp([t, -t])
        assert predicted_successors(eta, A, p) >= s.predicted - 1e-9
    # a symmetric matrix gives square cells
    sym = optimal_grid(np.array([[1.0, 1.0], [1.0, 1.0]]), [0.1, 0.1], TAU, 0.04)
    assert sym.widths == pytest.approx([0.2, 0.2], rel=1e-6)


def test_optimal_grid_width_bounds():
    th = np.array([[3.0, 0.0], [0.0, 0.1]])
    s = optimal_grid(th, LAM, TAU, 0.01, lower=0.05, upper=0.2)
    assert np.all(s.widths >= 0.05 - 1e-12) and np.all(s.widths <= 0.2 + 1e-12)


def _linear_sim(Phi):
    def sim(x, u):
        return x @ Phi.T + u

    return sim


def test_optimise_grid_reduces_transitions_and_keeps_guarantee():
    # anisotropic linear flow: coordinate 0 spreads, coordinate 1 contracts
    Phi = np.array([[1.3, 0.0], [0.0, 0.5]])
    sim = _linear_sim(Phi)
    lip = LipschitzBounds(1.3, 0.25)
    X0 = RectangularPartition.uniform([-1, -1], [1, 1], [8, 8])
    inputs = np.array([[0.0, 0.0]])
    box = ([-1.0, -1.0], [1.0, 1.0])
    g = optimise_grid(sim, X0, inputs, LAM, TAU, lip, 3, box=box, lower=0.125, upper=0.5)
    assert g.scale == 1 and len(g.theta) == 64
    assert np.prod(g.widths) == pytest.approx(0.25**2)
    assert g.predicted() <= g.predicted(g.initial_widths)
    assert np.all(g.widths >= 0.125 - 1e-12) and np.all(g.widths <= 0.5 + 1e-12)
    assert not np.allclose(g.widths, 0.25)  # the anisotropic flow moves the optimum
    assert g.cells is not None and g.cells.shape == (2,)
    # subsampled pairs: reproducible with the same generator, scaled estimate
    g1 = optimise_grid(
        sim, X0, inputs, LAM, TAU, lip, 3, pairs=10, pair_rng=np.random.default_rng(4)
    )
    g2 = optimise_grid(
        sim, X0, inputs, LAM, TAU, lip, 3, pairs=10, pair_rng=np.random.default_rng(4)
    )
    assert g1.scale == pytest.approx(6.4)
    assert np.array_equal(g1.pairs, g2.pairs) and np.allclose(g1.widths, g2.widths)
    # the abstraction on the chosen grid has the same guarantee as on any grid
    X1 = RectangularPartition.uniform(box[0], box[1], g.cells)
    a0 = build_growth_bound_abstraction(sim, X0, inputs, LAM, TAU, lip, 3)
    a1 = build_growth_bound_abstraction(sim, X1, inputs, LAM, TAU, lip, 3)
    assert a1.guarantee.status == a0.guarantee.status
    assert a1.guarantee.results == a0.guarantee.results
    assert g.sources[0].key == "ajeleye2023datadriven"
    # pair count of another grid scales the prediction; Thm. 3 counts irreducible matrices
    assert g.predicted(n_pairs=128) == pytest.approx(2 * g.predicted())
    assert 0 <= g.theorem3() <= len(g.theta)


def test_optimise_grid_rejects_bad_arguments():
    X0 = RectangularPartition.uniform([-1, -1], [1, 1], [2, 2])
    sim = _linear_sim(np.eye(2))
    lip = LipschitzBounds(1.0, 0.25)
    with pytest.raises(ValueError):
        optimise_grid(sim, X0, [[0.0, 0.0]], LAM, TAU, lip, 2, bias="other")
    with pytest.raises(ValueError):
        optimise_grid(sim, X0, [[0.0, 0.0]], LAM, TAU, lip, 2, pairs=0)
