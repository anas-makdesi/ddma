"""One grid-abstraction class for every grid method (core-usage audit, 2026-12-08).

The data-driven grid abstractions of Ajeleye et al. 2023 and Kazemi et al. 2024 are
subclasses of :class:`ddma.symbolic.GridAbstraction`, so code written for one grid
abstraction (cell masks, successor cells, the finite system, the relation) works for all.
"""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, FiniteDynamics, has  # noqa: E402
from ddma.growth_bound import (  # noqa: E402
    GrowthBoundAbstraction,
    LipschitzBounds,
    build_growth_bound_abstraction,
)
from ddma.partition import RectangularPartition  # noqa: E402
from ddma.scenario_growth import (  # noqa: E402
    FlowLipschitz,
    ScenarioGrowthAbstraction,
    build_scenario_abstraction,
)
from ddma.symbolic import (  # noqa: E402
    GridAbstraction,
    LipschitzGrowthBound,
    build_abstraction,
)

P = np.array([[0.9, 0.05], [0.0, 0.8]])
TAU = 0.1


def _sim3(x, u, w):
    return x @ P.T + u + 0.1 * w


def _ajeleye():
    from scipy.linalg import expm

    A = np.array([[-0.5, 0.3], [0.1, -0.4]])
    Pa = expm(A * 0.2)
    G = np.linalg.solve(A, Pa - np.eye(2))
    lip = LipschitzBounds(np.abs(Pa).sum(1).max(), np.abs(G).sum(1).max())
    X = RectangularPartition.uniform([-1, -1], [1, 1], [20, 20])
    return build_growth_bound_abstraction(
        lambda x, u: x @ Pa.T + u, X, [[0.0, 0.0], [0.05, 0.0]], [0.1, 0.1], 0.2, lip, k=4
    )


def _grids():
    X = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    inputs = np.array([[0.0, 0.0], [0.05, 0.0]])
    a = _ajeleye()
    s = build_scenario_abstraction(
        _sim3, X, inputs, [0.01, 0.01], TAU, FlowLipschitz(1.0), 0.1, 0.1,
        rng=np.random.default_rng(0), n_samples=30,
    )  # fmt: skip
    r = build_abstraction(
        lambda x, u, w: x @ P.T + u,
        Box([0, 0], [1, 1]),
        inputs,
        [4, 4],
        LipschitzGrowthBound(np.zeros((2, 2)), TAU),
    )
    return a, s, r


def test_every_grid_method_returns_a_grid_abstraction():
    a, s, r = _grids()
    assert isinstance(a, GrowthBoundAbstraction) and isinstance(a, GridAbstraction)
    assert isinstance(s, ScenarioGrowthAbstraction) and isinstance(s, GridAbstraction)
    assert isinstance(r, GridAbstraction)
    for g in (a, s, r):
        T = g.finite_system()
        assert has(T, FiniteDynamics)
        # the shared successor-cell and mask methods agree with the index boxes
        q, p = map(int, np.argwhere(g.enabled)[0])
        cells = g.successor_cells(q, p)
        assert np.array_equal(cells, np.sort(T.successors(q, p)))
        assert g.n_transitions() == sum(
            g.successor_cells(i, j).size for i, j in zip(*np.nonzero(g.enabled))
        )
        lo, hi = g.X.cell_boxes([0])
        assert g.cells_inside(g.X.lo, g.X.hi).all() and g.cells_inside(lo[0], hi[0]).sum() == 1
        # the relation is one object, so a guarantee and an abstraction record can share it
        assert g.relation is g.relation
        assert g.guarantee.claim.relation is g.relation
    # the shared names of the per-pair data
    assert a.radius is a.reach and a.centre_successors is a.center_succ
    assert s.radius is s.reach and s.centre_successors is s.nominal_succ
    assert a.radius.shape == (400, 2, 2) and r.radius.shape == (2, 2)
    # the sampling period is kept by the data-driven classes
    assert a.finite_system().time.period == 0.2 and s.finite_system().time.period == TAU
