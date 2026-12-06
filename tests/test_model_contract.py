"""The model contract (roadmap M1.2): set-valued models reach SymbolicAbstraction through the
generic path, and a minimal simulating map gives the abstraction of the partitioned one."""

import numpy as np
import pytest

from ddma import (
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    affine_bounds,
    compiled_backend_available,
    safety,
)
from ddma.core import (
    Box,
    BoxDynamics,
    DataDrivenSystem,
    IntervalMap,
    MapDynamics,
    SetDynamics,
    as_box_dynamics,
    box_successors,
    check_relation,
)

BACKENDS = ["numpy"] + (["cpp"] if compiled_backend_available() else [])
W = 0.01


def data(rng, k=400, snap=None):
    """Data of x+ = 0.3 x - 0.2 x_flip + 0.2 u + w on (x, u) in [0, 1]^3 (some points
    outside the box); ``snap`` rounds the inputs to a grid so that points lie on cell edges."""
    Z = rng.uniform(-0.1, 1.1, (k, 3))
    if snap:
        Z = np.round(Z * snap) / snap
    Y = np.column_stack(
        [0.3 * Z[:, 0] - 0.2 * Z[:, 1], 0.3 * Z[:, 1] + 0.2 * Z[:, 2]]
    ) + rng.uniform(-W, W, (k, 2))
    return Z, Y


def grids():
    X = RectangularPartition.uniform([0, 0], [1, 1], [6, 5])
    U = RectangularPartition.uniform([0], [1], [4])
    return X, U


SIGNS = [None, np.array([[1, -1, 0], [0, 1, 1]])]


def same(a, b):
    return (
        np.array_equal(a.enabled, b.enabled)
        and np.array_equal(a.first, b.first)
        and np.array_equal(a.last, b.last)
    )


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("signs", SIGNS)
@pytest.mark.parametrize("snap", [None, 10])
@pytest.mark.parametrize("with_g", [False, True])
def test_msm_abstraction_equals_psm_abstraction(backend, signs, snap, with_g):
    """Roadmap M1.2 done-when: same partition, same data, same abstraction."""
    X, U = grids()
    Z, Y = data(np.random.default_rng(1), snap=snap)
    psm = PartitionedSimulatingMap.from_data(
        Z, Y, RectangularPartition.product(X, U), -W, W, signs, backend="numpy"
    )
    msm = MinimalSimulatingMap(Z, Y, -W, W, signs)
    g = affine_bounds(0.5 * np.eye(2), np.full((2, 1), 0.1)) if with_g else None
    a = SymbolicAbstraction(X, U, psm, g_bounds=g, backend=backend)
    b = SymbolicAbstraction(X, U, msm, g_bounds=g, backend=backend)
    assert 0 < a.enabled.mean() < 1  # neither trivial
    assert same(a, b)
    lazy = SymbolicAbstraction(X, U, msm, g_bounds=g, lazy=True, backend=backend)
    Q, P = np.meshgrid(np.arange(X.n_cells), np.arange(U.n_cells), indexing="ij")
    ok, first, last = lazy.pair_boxes(Q.ravel(), P.ravel())
    assert np.array_equal(ok, a.enabled.ravel())
    assert np.array_equal(first[ok], a.first.reshape(-1, 2)[ok])
    assert np.array_equal(last[ok], a.last.reshape(-1, 2)[ok])
    # same controller
    safe = np.ones(X.n_cells, bool)
    assert np.array_equal(safety(a, safe).domain, safety(b, safe).domain)


def test_msm_equals_psm_with_features():
    X, U = grids()
    Z, Y = data(np.random.default_rng(2))
    feats = [0, 2]  # f does not depend on x_2 in this model
    Yf = np.column_stack([0.3 * Z[:, 0] + 0.1 * Z[:, 2]] * 2)
    J = RectangularPartition.product(X, U).project(feats)
    psm = PartitionedSimulatingMap.from_data(Z[:, feats], Yf, J, 0.0, W)
    msm = MinimalSimulatingMap(Z[:, feats], Yf, 0.0, W)
    a = SymbolicAbstraction(X, U, psm, features=feats)
    b = SymbolicAbstraction(X, U, msm, features=feats)
    assert same(a, b) and a.enabled.any()


@pytest.mark.parametrize("signs", SIGNS)
def test_box_bounds_is_sigma_on_cells_and_a_hull(signs):
    """MSM box hull on a cell = sigma(q) (TAC 2024, Sec. II-C, eq. (11)), and it contains
    S_m at every point of the box."""
    X, U = grids()
    J = RectangularPartition.product(X, U)
    Z, Y = data(np.random.default_rng(3), snap=10)
    psm = PartitionedSimulatingMap.from_data(Z, Y, J, -W, W, signs, backend="numpy")
    msm = MinimalSimulatingMap(Z, Y, -W, W, signs)
    idx = J.all_indices()
    lo, hi = J.cell_bounds(idx)
    blo, bhi = msm.box_bounds(lo, hi)
    plo, phi = psm.bounds_at(idx)
    assert np.array_equal(blo, plo) and np.array_equal(bhi, phi)
    rng = np.random.default_rng(4)
    for k in rng.choice(idx.shape[0], 20, replace=False):
        pts = rng.uniform(lo[k], hi[k], (30, 3))
        pts[0], pts[1] = lo[k], hi[k]
        slo, shi = msm.bounds(pts)
        assert np.all(slo >= blo[k]) and np.all(shi <= bhi[k])
    with pytest.raises(ValueError, match="z_lo <= z_hi"):
        msm.box_bounds(hi[:1], lo[:1])
    with pytest.raises(ValueError, match="arrays"):
        msm.box_bounds(lo[:1, :2], hi[:1, :2])


class AffineModel:
    """A user model of the contract: the exact successor box of x+ = A x + B u + c + W."""

    def __init__(self, A, B, c, w):
        self.g = affine_bounds(A, B, c)
        self.w = np.asarray(w, float)

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        lo, hi = self.g(x_lo, x_hi, u_lo, u_hi)
        return lo - self.w, hi + self.w


def test_user_box_dynamics_reaches_the_abstraction():
    X, U = grids()
    A, B, c = np.array([[0.5, 0.1], [0.0, 0.6]]), np.array([[0.2], [0.3]]), np.array([0.2, 0.1])
    model = AffineModel(A, B, c, [W, W])
    assert isinstance(model, BoxDynamics)
    # the same abstraction through the grid path: a zero map with sigma = W and g affine
    J = RectangularPartition.product(X, U)
    shape = J.shape + (2,)
    zero = PartitionedSimulatingMap(
        J, np.full(shape, -W), np.full(shape, W), np.full(2, -W), np.full(2, W), np.ones((2, 3))
    )
    ref = SymbolicAbstraction(X, U, zero, g_bounds=affine_bounds(A, B, c))
    for backend in BACKENDS:
        got = SymbolicAbstraction(X, U, model, backend=backend)
        assert same(ref, got) and got.enabled.any() and not got.enabled.all()
    rec = got.as_abstraction()
    g = rec.guarantees[0]
    assert rec.relation.kind == "alternating_simulation" and rec.relation.left == "abstract"
    assert g.status == "new_unproven" and "user model AffineModel" in g.depends_on[0].note
    with pytest.raises(ValueError, match="already includes g"):
        SymbolicAbstraction(X, U, model, g_bounds=affine_bounds(A, B, c))


def test_bad_successor_box_shape_is_refused():
    class Bad:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return x_lo[:, :1], x_hi[:, :1]

    X, U = grids()
    with pytest.raises(ValueError, match="successor_box returned shapes"):
        SymbolicAbstraction(X, U, Bad(), backend="numpy")


def test_msm_abstraction_record_and_falsifier():
    X, U = grids()
    rng = np.random.default_rng(5)
    Z = rng.uniform(0, 1, (2000, 3))
    Y = 0.5 * Z[:, :2] + 0.2 * Z[:, 2:] + 0.2 + rng.uniform(0, W, (2000, 2))
    msm = MinimalSimulatingMap(Z, Y, 0.0, W)
    rec = SymbolicAbstraction(X, U, msm).as_abstraction()
    g = rec.guarantees[0]
    # one step, T_symb <=_AS T_sys: the minimal simulating map is not sigma o phi, so the
    # Thm. 3 chain is not claimed; the model guarantee is TAC 2024 Thm. 1
    assert rec.steps == ()
    assert g.status == "new_unproven" and g.depends_on[0].sources[0].location == "Thm. 1"

    def true_step(x, u, r):
        return 0.5 * np.asarray(x) + 0.2 * np.asarray(u)[0] + 0.2 + r.uniform(0, W, 2)

    def wrong_step(x, u, r):
        return 0.5 * np.asarray(x) + 0.2 * np.asarray(u)[0] + 0.35

    rep = check_relation(rec, true_step, np.random.default_rng(6), n=150)
    assert not rep.refuted and rep.n_moves > 0
    assert check_relation(rec, wrong_step, np.random.default_rng(6), n=150).refuted


def test_data_driven_system_capabilities():
    Z, Y = data(np.random.default_rng(7))
    msm = MinimalSimulatingMap(Z, Y, -W, W)
    g = affine_bounds(0.5 * np.eye(2), np.zeros((2, 1)))
    t = DataDrivenSystem(Box([0, 0], [1, 1]), Box([0], [1]), model=msm, g_bounds=g)
    assert isinstance(t, BoxDynamics) and isinstance(t, SetDynamics)
    assert isinstance(msm, IntervalMap)
    xl, xh, ul, uh = np.array([[0.2, 0.2]]), np.array([[0.4, 0.5]]), np.zeros((1, 1)), [[0.5]]
    lo, hi = t.successor_box(xl, xh, ul, uh)
    mlo, mhi = msm.box_bounds([[0.2, 0.2, 0.0]], [[0.4, 0.5, 0.5]])
    glo, ghi = g(xl, xh, ul, np.array(uh))
    assert np.array_equal(lo, mlo + glo) and np.array_equal(hi, mhi + ghi)
    box = t.successors(Box([0.2, 0.2], [0.4, 0.5]), Box([0.0], [0.5]))
    assert np.array_equal(box.lo, lo[0]) and np.array_equal(box.hi, hi[0])
    # a user model passes through; a grid map has no box form here
    user = AffineModel(np.eye(2), np.zeros((2, 1)), np.zeros(2), [0, 0])
    t2 = DataDrivenSystem(Box([0, 0], [1, 1]), Box([0], [1]), model=user)
    assert t2.successors(Box([0, 0], [1, 1]), Box([0], [1])) == Box([0, 0], [1, 1])
    J = RectangularPartition.uniform([0, 0, 0], [1, 1, 1], [2, 2, 2])
    psm = PartitionedSimulatingMap.from_data(Z, Y, J, -W, W)
    with pytest.raises(TypeError, match="model contract"):
        DataDrivenSystem(Box([0, 0], [1, 1]), Box([0], [1]), model=psm).successor_box(
            [[0, 0]], [[1, 1]], [[0]], [[1]]
        )


def test_as_box_dynamics_and_map_dynamics():
    Z, Y = data(np.random.default_rng(8))
    msm = MinimalSimulatingMap(Z, Y, -W, W)
    d = as_box_dynamics(msm, features=[0, 1, 2])
    assert isinstance(d, MapDynamics) and d.guarantee.claim.kind == "model_containment"
    lo, hi = d.successor_box([[0, 0]], [[1, 1]], [[0]], [[1]])
    assert np.array_equal(lo, msm.box_bounds([[0, 0, 0]], [[1, 1, 1]])[0])
    s = box_successors(d, Box([0, 0], [1, 1]), Box([0], [1]))
    assert np.array_equal(s.hi, hi[0])
    user = AffineModel(np.eye(2), np.zeros((2, 1)), np.zeros(2), [0, 0])
    assert as_box_dynamics(user) is user
    with pytest.raises(ValueError):
        as_box_dynamics(user, features=[0, 1, 2])
    with pytest.raises(TypeError):
        as_box_dynamics(object())
    with pytest.raises(TypeError, match="box_bounds"):
        MapDynamics(object())


def test_review_fixes_records_and_conflicts():
    """Code and math review of PR 25: assumptions in the record, no borrowed sources,
    no silent loss of g."""
    X, U = grids()
    Z, Y = data(np.random.default_rng(9))
    feats = [0, 2]
    msm = MinimalSimulatingMap(Z[:, feats], Y, -W, W)
    g = affine_bounds(0.5 * np.eye(2), np.zeros((2, 1)))
    rec = SymbolicAbstraction(X, U, msm, g_bounds=g, features=feats).as_abstraction()
    names = [a.name for a in rec.guarantees[0].assumptions]
    assert "sparsity" in names and "known_part" in names
    # a user model with its own assumption records is not reported as TAC Thm. 2
    user = AffineModel(np.eye(2), np.zeros((2, 1)), np.zeros(2), [W, W])
    user.assumption_records = ()
    gm = SymbolicAbstraction(X, U, user).as_abstraction().guarantees[0].depends_on[0]
    assert gm.status == "new_unproven" and gm.sources == ()
    # features equal to all of (x, u) are accepted, as in MATLAB
    a = SymbolicAbstraction(X, U, user, features=[0, 1, 2])
    assert same(a, SymbolicAbstraction(X, U, user))
    # a successor_box model with g_bounds on the record is refused, not silently dropped
    t = DataDrivenSystem(Box([0, 0], [1, 1]), Box([0], [1]), model=user, g_bounds=g)
    with pytest.raises(ValueError, match="already includes g"):
        t.successor_box([[0, 0]], [[1, 1]], [[0]], [[1]])
