"""Cells found by index arithmetic on grids whose edges drift away from an even lattice."""

import numpy as np
import pytest

from ddma import ClippedGrid, RectangularPartition
from ddma.core import Box
from ddma.methods.symbolic import build_abstraction, build_box_abstraction


def met(edges, a, b):
    """The closed cells that [a, b] meets, by definition (a relative 1e-9 of a width counts)."""
    tol = 1e-9 * np.diff(edges).min()
    q = np.flatnonzero((edges[:-1] <= b + tol) & (edges[1:] >= a - tol))
    return q[0], q[-1]


def drifting(n=2000):
    # neighbouring widths agree to a relative 1e-9, the errors add up to 1.8e-6 of a cell
    return np.r_[0.0, np.cumsum(np.r_[1.0, np.full(n - 1, 1 + 9e-10)])]


@pytest.mark.parametrize(
    "P",
    [
        RectangularPartition([drifting()]),
        RectangularPartition.uniform([100.0], [101.0], [1000]),  # rounded widths, far from 0
        RectangularPartition.uniform([1e4], [1e4 + 1], [1000]),  # rounded edges too
        RectangularPartition.uniform([-1.0], [1.0], [1000]),
        RectangularPartition([[0.0, 1.0, 3.0, 3.5]]),
        ClippedGrid.centred(Box([100.0], [101.0]), [1000]),
    ],
)
def test_closed_cells_agree_with_the_edges(P):
    e = np.asarray(getattr(P, "lattice_edges", P.edges)[0])
    w = np.diff(e).min()
    inner = e[1:-1][:: max(1, len(e) // 300)]
    for shift in (-3e-9, -1.5e-9, 0.0, 1.5e-9, 3e-9, 0.4):
        x = inner + shift * w
        f, g = P.closed_cells(x[:, None], x[:, None])
        want = np.array([met(e, v, v) for v in x])
        np.testing.assert_array_equal(np.c_[f, g], want)


def test_which_grids_allow_index_arithmetic():
    assert RectangularPartition.uniform([-1.0], [1.0], [1000]).fits_lattice
    assert RectangularPartition.uniform([100.0], [101.0], [1000]).fits_lattice
    assert not RectangularPartition([drifting()]).fits_lattice
    P = RectangularPartition.uniform([100.0], [101.0], [1000])
    origin, width = P.lattice()  # the mean width: that of the first cell misses the last edges
    assert abs(origin[0] + 1000 * width[0] - 101.0) < 1e-12


@pytest.mark.parametrize(
    "grid",
    [
        RectangularPartition([drifting()]),
        RectangularPartition.uniform([100.0], [101.0], [1000]),
    ],
)
def test_no_successor_is_missed(grid):
    """The box of successors ends 3e-9 of a cell past an edge: the cell behind it counts."""
    e = grid.edges[0]
    X, w = Box(grid.lo, grid.hi), np.diff(e).min()
    target = e[-3] + 3e-9 * w

    def image(lo, hi, u):
        y = np.full_like(lo, target)
        return y - 0.5 * w, y

    A = build_box_abstraction(image, X, [[0.0]], grid)
    want = met(e, target - 0.5 * w, target)
    assert (A.first[0, 0, 0], A.last[0, 0, 0]) == want
    if grid.fits_lattice:  # the same grid given as a number of cells
        A = build_box_abstraction(image, X, [[0.0]], list(grid.shape))
        assert (A.first[0, 0, 0], A.last[0, 0, 0]) == want
        B = build_abstraction(
            lambda x, u, w_: np.full_like(x, target), X, [[0.0]], list(grid.shape),
            lambda r, u: np.zeros(1),
        )  # fmt: skip
        assert (B.first[0, 0, 0], B.last[0, 0, 0]) == met(e, target, target)


def test_a_periodic_axis_refuses_a_drifting_grid():
    grid = RectangularPartition([drifting()])
    with pytest.raises(ValueError, match="uniform grid"):
        build_box_abstraction(
            lambda lo, hi, u: (lo, hi), Box(grid.lo, grid.hi), [[0.0]], grid, periodic=(0,)
        )


def test_only_the_periodic_axes_must_be_even():
    """A map coordinate far from 0 beside an angle: its edges are rounded, but it does not wrap."""
    X, e = Box([5e5, 0.0], [5e5 + 10, 6.28]), np.linspace(5e5, 5e5 + 10, 301)
    grid = RectangularPartition.uniform(X.lo, X.hi, [300, 8])
    assert grid.axes_fit_lattice.tolist() == [False, True]
    y = e[200] + 3e-9 * (e[1] - e[0])

    def image(lo, hi, u):
        return np.full_like(lo, (y - 0.01, 6.0)), np.full_like(lo, (y, 6.5))

    A = build_box_abstraction(image, X, [[0.0]], [300, 8], periodic=(1,))
    assert A.enabled.all()
    assert (A.first[0, 0, 0], A.last[0, 0, 0]) == met(e, y - 0.01, y)


@pytest.mark.parametrize(
    "P", [RectangularPartition.uniform([0.0], [1.0], [8]), RectangularPartition([[0.0, 1, 3]])]
)
def test_boxes_that_are_not_numbers_stay_in_the_grid(P):
    f, g = P.closed_cells([[np.nan], [-np.inf]], [[np.nan], [np.inf]])
    assert f.tolist() == [[0], [0]] and g.tolist() == [[0], [P.n_cells - 1]]
