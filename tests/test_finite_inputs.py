"""Finite input sets (roadmap M1.3): FiniteSet, the partition protocol with its two instances,
and point inputs in SymbolicAbstraction.

Done-when of the roadmap: for a model constant in the input inside each cell, the cell centres
give the same abstraction as the cells.
"""

import numpy as np
import pytest

from ddma import (
    BoundedDerivativeModel,
    FinitePointPartition,
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    affine_bounds,
    compiled_backend_available,
    safety,
)
from ddma import benchmarks as bm
from ddma.core import (
    Box,
    BoxBounded,
    BoxCells,
    Enumerable,
    Euclidean,
    FiniteSet,
    Partition,
    Sampleable,
    check_relation,
    refine,
)

BACKENDS = ["numpy"] + (["cpp"] if compiled_backend_available() else [])
W = 0.01


# ----------------------------------------------------------------------------- FiniteSet
def test_finite_set_members():
    S = FiniteSet([[0.0, 1.0], [2.0, 3.0], [-1.0, 0.5]])
    assert S.dim == 2 and len(S) == 3
    for cap in (Euclidean, Enumerable, Sampleable, BoxBounded):
        assert isinstance(S, cap)
    assert S.contains([2.0, 3.0]) is True and S.contains([2.0, 3.5]) is False
    assert S.contains([[0.0, 1.0], [1.0, 1.0]]).tolist() == [True, False]
    assert S.index([[-1.0, 0.5], [9.0, 9.0], [0.0, 1.0]]).tolist() == [2, -1, 0]
    assert S.box_hull() == Box([-1.0, 0.5], [2.0, 3.0])
    assert np.array_equal(S.elements(), S.points)
    pts = S.sample(np.random.default_rng(1), 50)
    assert pts.shape == (50, 2) and np.all(S.contains(pts))
    assert S.to_dict() == {"type": "finite_set", "points": [[0.0, 1.0], [2.0, 3.0], [-1.0, 0.5]]}
    assert S == FiniteSet(S.points) and S != FiniteSet(S.points[::-1])
    with pytest.raises(ValueError):
        S.points[0, 0] = 5.0  # read-only


def test_finite_set_one_dimensional_and_errors():
    S = FiniteSet([1.0, 2.0])
    assert S.dim == 1 and len(S) == 2
    assert S.contains(2.0) is True
    assert S.contains(np.array([1.0, 1.5, 2.0])).tolist() == [True, False, True]
    # same points as the provisional benchmarks.FiniteSet
    assert S == bm.FiniteSet([[1.0], [2.0]])
    for bad in (np.zeros((0, 2)), [[1.0], [1.0]], [[np.nan]]):
        with pytest.raises(ValueError):
            FiniteSet(bad)


# ----------------------------------------------------------------------------- partitions
def test_point_partition_protocol():
    P = FinitePointPartition([[0.0, 0.0], [1.0, 0.5], [0.2, 0.9]])
    assert isinstance(P, Partition) and isinstance(P, BoxCells)
    assert P.n_cells == 3 and P.ndim == 2 and P.shape == (3,)
    assert P.index_of([[0.2, 0.9], [0.0, 0.0]]).tolist() == [2, 0]
    with pytest.raises(ValueError):
        P.index_of([0.1, 0.1])
    assert P.cell(1) == FiniteSet([[1.0, 0.5]])
    assert P.cells_meeting(Box([0, 0], [0.5, 1])).tolist() == [0, 2]
    lo, hi = P.cell_boxes([2, 1])
    assert np.array_equal(lo, hi) and np.array_equal(lo, P.points[[2, 1]])
    assert np.array_equal(P.lo, [0.0, 0.0]) and np.array_equal(P.hi, [1.0, 0.9])
    assert P.same_as(FinitePointPartition(P.set)) and not P.same_as(RectangularPartition([[0, 1]]))


def test_rectangular_partition_protocol():
    rng = np.random.default_rng(3)
    R = RectangularPartition([[0, 0.3, 1], [0, 0.1, 0.5, 2]])
    assert isinstance(R, Partition) and isinstance(R, BoxCells)
    x = rng.uniform(0, [1, 2], (40, 2))
    q = R.index_of(x)
    assert np.array_equal(q, np.ravel_multi_index(tuple(R.locate(x).T), R.shape))
    lo, hi = R.cell_boxes(q)
    assert np.all((lo <= x) & (x <= hi))
    assert R.cell(4) == Box(*[a[0] for a in R.cell_boxes([4])])
    # cells_meeting is exact for boxes: brute force over the half-open cells
    for _ in range(20):
        a = rng.uniform(-0.2, [1.1, 2.1])
        b = a + rng.uniform(0, 0.8, 2)
        got = R.cells_meeting(Box(a, b))
        L, H = R.cell_boxes(np.arange(R.n_cells))
        a_c, b_c = np.maximum(a, R.lo), np.minimum(b, R.hi)
        meet = np.all(a_c <= b_c) & np.all(
            (H > a_c) & (L <= b_c) | ((H == R.hi) & (a_c <= H) & (L <= b_c)), axis=1
        )
        assert got.tolist() == np.flatnonzero(meet).tolist()
    assert R.cells_meeting(Box([5, 5], [6, 6])).size == 0
    with pytest.raises(TypeError):
        R.cells_meeting(FinitePointPartition([0.0]))  # no box hull


# ----------------------------------------------------------------------------- abstractions
def data(rng, k=500):
    """x+ = 0.3 x + 0.2 x_other + 0.25 u + w on (x, u) in [0, 1]^2 x [0, 1]."""
    Z = rng.uniform(-0.1, 1.1, (k, 3))
    Y = np.column_stack(
        [0.3 * Z[:, 0] + 0.2 * Z[:, 1] + 0.25 * Z[:, 2], 0.3 * Z[:, 1] + 0.2 * Z[:, 2]]
    ) + rng.uniform(-W, W, (k, 2))
    return Z, Y


def grids():
    X = RectangularPartition.uniform([0, 0], [1, 1], [7, 6])
    U = RectangularPartition.uniform([0], [1], [5])
    return X, U


def centres(U):
    return FinitePointPartition(U.cell_centers(U.all_indices()))


def same(a, b):
    return (
        np.array_equal(a.enabled, b.enabled)
        and np.array_equal(a.first, b.first)
        and np.array_equal(a.last, b.last)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("seed", range(3))
def test_centres_equal_cells_for_a_grid_map(backend, seed):
    """Done-when: a partitioned simulating map is constant in u on each cell, so the cell
    centres give the abstraction of the cells (with g of x only, features and an assumption
    box too)."""
    rng = np.random.default_rng(seed)
    X, U = grids()
    Z, Y = data(rng)
    sm = PartitionedSimulatingMap.from_data(Z, Y, RectangularPartition.product(X, U), -W, W)
    P = centres(U)
    a, b = (
        SymbolicAbstraction(X, U, sm, backend=backend),
        SymbolicAbstraction(X, P, sm, backend=backend),
    )
    assert same(a, b) and 0 < a.enabled.sum()
    e = X.edges[0]
    kw = dict(assumption=([e[1], -np.inf], [e[-2], np.inf]))
    assert same(
        SymbolicAbstraction(X, U, sm, backend=backend, **kw),
        SymbolicAbstraction(X, P, sm, backend=backend, **kw),
    )
    # g depends on x only, f learned on (x_1, u): still constant in u on the cells
    A = np.array([[0.3, 0.2], [0.0, 0.3]])
    g = affine_bounds(A)
    feats = [1, 2]
    sm2 = PartitionedSimulatingMap.from_data(
        Z[:, feats], Y - Z[:, :2] @ A.T, RectangularPartition.product(X, U).project(feats), -W, W
    )
    kw = dict(g_bounds=g, features=feats)
    a2 = SymbolicAbstraction(X, U, sm2, backend=backend, **kw)
    b2 = SymbolicAbstraction(X, P, sm2, backend=backend, **kw)
    assert same(a2, b2)
    # lazy point abstraction evaluates the same pairs
    lazy = SymbolicAbstraction(X, P, sm, backend=backend, lazy=True)
    Q, Pp = np.meshgrid(np.arange(X.n_cells), np.arange(P.n_cells), indexing="ij")
    ok, f, la = lazy.pair_boxes(Q.ravel(), Pp.ravel())
    assert np.array_equal(ok.reshape(b.enabled.shape), b.enabled)
    assert np.array_equal(f.reshape(b.first.shape), b.first)


class CellConstant:
    """A BoxDynamics wrapper that reads a grid map at the cell of the input box's centre:
    constant in u on each input cell, by construction."""

    def __init__(self, sm, X, U):
        self.sm, self.X, self.U = sm, X, U

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        q = self.X.locate(0.5 * (x_lo + x_hi))
        p = self.U.locate(0.5 * (u_lo + u_hi))
        return self.sm.bounds_at(np.hstack([q, p]))


@pytest.mark.parametrize("backend", BACKENDS)
def test_centres_equal_cells_for_a_box_model(backend):
    """Done-when through the generic path of the model contract (M1.2)."""
    X, U = grids()
    Z, Y = data(np.random.default_rng(7))
    sm = PartitionedSimulatingMap.from_data(Z, Y, RectangularPartition.product(X, U), -W, W)
    model = CellConstant(sm, X, U)
    a = SymbolicAbstraction(X, U, model, backend=backend)
    b = SymbolicAbstraction(X, centres(U), model, backend=backend)
    assert same(a, b) and same(a, SymbolicAbstraction(X, U, sm, backend=backend))


@pytest.mark.parametrize("backend", BACKENDS)
def test_points_refine_cells_when_the_model_depends_on_u(backend):
    """With g affine in u, or a gridless map, a point's successor box lies in the box of its
    cell: every pair enabled for the cell is enabled for its centre, with fewer successors."""
    rng = np.random.default_rng(11)
    X, U = grids()
    Z, Y = data(rng)
    B = np.array([[0.25], [0.2]])
    g = affine_bounds(np.zeros((2, 2)), B)
    joint = RectangularPartition.product(X, U)
    feats = [0, 1]
    sm = PartitionedSimulatingMap.from_data(
        Z[:, :2], Y - Z[:, 2:] @ B.T, joint.project(feats), -W, W
    )
    msm = MinimalSimulatingMap(Z, Y, -W, W)
    for args in ((sm, g, feats), (msm, None, None)):
        a = SymbolicAbstraction(X, U, args[0], g_bounds=args[1], features=args[2], backend=backend)
        b = SymbolicAbstraction(
            X, centres(U), args[0], g_bounds=args[1], features=args[2], backend=backend
        )
        assert np.all(b.enabled[a.enabled])
        both = a.enabled & b.enabled
        assert np.all(b.first[both] >= a.first[both]) and np.all(b.last[both] <= a.last[both])
        assert b.enabled.sum() > a.enabled.sum()


@pytest.mark.parametrize("backend", BACKENDS)
def test_bounded_derivative_model_with_points(backend):
    """A model with successor_bounds (its own grid) takes points the same way: same as the
    cells when its bounds do not depend on u inside the cells (input derivative bounds 0)."""
    rng = np.random.default_rng(5)
    X, U = grids()
    Z = rng.uniform(0, 1, (300, 3))
    A = np.array([[0.3, 0.1], [0.2, 0.3]])
    Y = Z[:, :2] @ A.T + 0.05 * np.floor(5 * Z[:, 2:])  # piecewise constant in u
    joint = RectangularPartition.product(X, U)
    B0 = np.zeros((2, 1))
    m = BoundedDerivativeModel.from_data(
        Z[:, :2], Z[:, 2:], Y, joint, A - 0.1, A + 0.1, B0, B0, -W, W
    )
    a = SymbolicAbstraction(X, U, m, backend=backend)
    b = SymbolicAbstraction(X, centres(U), m, backend=backend)
    assert same(a, b) and a.enabled.any()


def test_point_inputs_errors():
    X, U = grids()
    Z, Y = data(np.random.default_rng(0))
    sm = PartitionedSimulatingMap.from_data(Z, Y, RectangularPartition.product(X, U), -W, W)
    with pytest.raises(ValueError, match="outside"):
        SymbolicAbstraction(X, FinitePointPartition([0.5, 1.5]), sm)
    X2 = RectangularPartition.uniform([0, 0], [1, 1], [7, 5])
    with pytest.raises(ValueError, match="state partition"):
        SymbolicAbstraction(X2, centres(U), sm)
    with pytest.raises(TypeError):
        SymbolicAbstraction(X, FiniteSet([0.5]), sm)


def test_matlab_parity_counts():
    """Deterministic data shared with matlab/tests/run_finite_inputs_tests.m: the same counts
    of enabled pairs and of successor widths (cell order differs, the counts do not)."""
    g = np.meshgrid(
        np.linspace(-0.13, 1.07, 9),
        np.linspace(-0.11, 1.09, 9),
        np.linspace(-0.12, 1.08, 7),
        indexing="ij",
    )
    Z = np.column_stack([a.ravel() for a in g])
    noise = 0.01 * np.sin(7 * Z[:, 0] + 13 * Z[:, 1] + 29 * Z[:, 2])
    Y = np.column_stack(
        [
            0.3 * Z[:, 0] + 0.2 * Z[:, 1] + 0.25 * Z[:, 2] + noise,
            0.3 * Z[:, 1] + 0.2 * Z[:, 2] - noise,
        ]
    )
    X, U = grids()
    P = centres(U)

    def width(a):
        return int((a.last.astype(int) - a.first.astype(int)).sum())

    for backend in BACKENDS:
        sm = PartitionedSimulatingMap.from_data(Z, Y, RectangularPartition.product(X, U), -W, W)
        a = SymbolicAbstraction(X, U, sm, backend=backend)
        b = SymbolicAbstraction(X, P, sm, backend=backend)
        assert same(a, b) and (int(a.enabled.sum()), width(a)) == (184, 609)
        B = np.array([[0.25], [0.2]])
        kw = dict(g_bounds=affine_bounds(np.zeros((2, 2)), B), features=[0, 1], backend=backend)
        sm2 = PartitionedSimulatingMap.from_data(
            Z[:, :2], Y - Z[:, 2:] @ B.T, RectangularPartition.product(X, U).project([0, 1]), -W, W
        )
        c = SymbolicAbstraction(X, U, sm2, **kw)
        d = SymbolicAbstraction(X, P, sm2, **kw)
        assert (int(c.enabled.sum()), int(d.enabled.sum())) == (193, 201)
        assert (width(c), width(d)) == (474, 407)


# ----------------------------------------------------------------------------- controllers
def _switched(gridded=False):
    """x+ = 0.5 x + u + w, x in [0, 1], three modes u in {0, 0.25, 0.5}: a finite input set.

    ``gridded=False``: the exact interval model (a BoxDynamics of the model contract).
    ``gridded=True``: a partitioned simulating map learned from data with u spread over
    [-0.25, 0.75], one input cell per mode."""
    modes = np.array([[0.0], [0.25], [0.5]])
    X = RectangularPartition.uniform([0], [1], [20])

    class Exact:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return 0.5 * x_lo + u_lo - W, 0.5 * x_hi + u_hi + W

    model = Exact()
    if gridded:
        rng = np.random.default_rng(2)
        z = rng.uniform([-0.1, -0.25], [1.1, 0.75], (2000, 2))
        y = 0.5 * z[:, :1] + z[:, 1:] + rng.uniform(-W, W, (2000, 1))
        U = RectangularPartition([[-0.125, 0.125, 0.375, 0.625]])
        model = PartitionedSimulatingMap.from_data(z, y, RectangularPartition.product(X, U), -W, W)

    def simulator(xc, uc, r):
        return 0.5 * np.asarray(xc) + np.asarray(uc) + r.uniform(-W, W, 1)

    return X, FinitePointPartition(modes), model, simulator


@pytest.mark.parametrize("backend", BACKENDS)
def test_controller_returns_points(backend):
    X, P, sm, _ = _switched()
    A = SymbolicAbstraction(X, P, sm, backend=backend)
    safe = A.cells_inside([0.0], [0.8])
    c = safety(A, safe, backend=backend)
    assert c.domain.any()
    rng = np.random.default_rng(0)
    for q in np.flatnonzero(c.domain):
        x = X.cell_centers([[q]])[0]
        for pick in ("center", "random", "min_norm"):
            u = c(x, pick=pick, rng=rng)
            assert P.set.contains(u)
            assert c.allowed_row(q)[P.index_of(u)[0]]
        u = c.filter(x, [0.3])
        allowed = P.points[c.allowed_row(q)]
        assert np.min(np.abs(allowed - 0.3)) == pytest.approx(abs(u[0] - 0.3))


@pytest.mark.parametrize("gridded", [False, True])
def test_record_view_and_refinement_with_points(gridded):
    """The chain view: T_sys (and T_data) have the finite input set, the cell step is
    one-sided and new and unproven, the interface answers the point; refine and the
    falsifier work."""
    X, P, model, simulator = _switched(gridded)
    A = SymbolicAbstraction(X, P, model, backend="numpy")
    a = A.as_abstraction()
    assert a.concrete.input_space == P.set
    assert a.relation.two_sided is False
    cell_step = a.steps[1] if gridded else a
    if gridded:
        assert a.steps[1].concrete.input_space == P.set  # T_data
    g_cells = cell_step.guarantees[0]
    assert g_cells.status == "new_unproven" and "finite input set" in g_cells.note
    assert a.relation.interface.concrete_inputs(None, 0, 2) == FiniteSet([[0.5]])
    c = safety(A, A.cells_inside([0.0], [0.8]))
    assert c.domain.any()
    rc = refine(c, a)
    x0 = X.cell_centers([[int(np.flatnonzero(c.domain)[0])]])[0]
    u_c, u_a = rc.choose(x0, rc.start(x0))
    assert P.set.contains(u_c) and np.array_equal(u_c, P.points[u_a])
    report = check_relation(a, simulator, np.random.default_rng(1), n=150, successors=2)
    assert not report.refuted and report.n_moves > 50
    # a wrong simulator (the modes doubled) is refuted
    bad = check_relation(
        a, lambda x, u, r: simulator(x, 2 * np.asarray(u), r), np.random.default_rng(1), n=150
    )
    assert bad.refuted


def test_grid_view_unchanged():
    """Rectangular inputs keep their record (input box, two-sided when Thm. 3 item 2 holds)."""
    X, U = grids()
    Z, Y = data(np.random.default_rng(0))
    sm = PartitionedSimulatingMap.from_data(Z, Y, RectangularPartition.product(X, U), -W, W)
    a = SymbolicAbstraction(X, U, sm).as_abstraction()
    assert a.concrete.input_space == Box([0], [1])
    assert a.steps[1].relation.two_sided is True
    assert a.relation.interface.concrete_inputs(None, 0, 2) == Box(U.edges[0][2:3], U.edges[0][3:4])


def test_review_fixes():
    """Review of PR 26: other partitions are refused, cell indices are checked, a 1-D point
    of a one-dimensional set gives one boolean, and the finite-input citation says
    'proof adapted' (grid map) or uses the model note (contract model)."""
    P = FinitePointPartition([0.0, 0.5])
    for bad in (-1, 2):
        with pytest.raises(ValueError):
            P.cell(bad)
    with pytest.raises(ValueError):
        P.cell_boxes([2])
    assert P.set.contains(np.array([0.5])) is True
    assert FiniteSet([[0.0, 1.0]]).contains(np.array([0.0, 1.0])) is True

    class BoxOnly:
        ndim, n_cells = 1, 2

        def cell_boxes(self, q):
            return P.cell_boxes(q)

    X, Pm, model, _ = _switched()
    with pytest.raises(TypeError):
        SymbolicAbstraction(X, BoxOnly(), model)
    a = SymbolicAbstraction(X, Pm, model).as_abstraction()
    assert "grid cell" not in a.guarantees[0].note
    X, Pm, sm, _ = _switched(gridded=True)
    g = SymbolicAbstraction(X, Pm, sm).as_abstraction().steps[1].guarantees[0]
    assert g.sources[0].location == "Thm. 3, item 1 (proof adapted)"
