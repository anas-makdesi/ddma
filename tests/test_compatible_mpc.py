"""Compatible models approach (ddma.methods.compatible_mpc): multi-affine weights, the
compatible estimate (ADHS 2024 Sec. 4), the increment safety controller against
ddma.safety and against brute force, Alg. 1 growth, and the MPC of Thm. 1 in closed loop."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma import BoundedDerivativeModel, RectangularPartition, SymbolicAbstraction, safety
from ddma.benchmarks.unicycle_mpc import DT, euler
from ddma.methods._bd_components import GrowthComponent
from ddma.methods.compatible_mpc import (
    CompatibleEstimate,
    CompatibleModel,
    CompatibleMPC,
    IncrementSafety,
    multiaffine_weights,
)
from ddma.methods.data_abstraction import affine_bounds

ROOT = Path(__file__).resolve().parents[1] / "reproductions"


# ----------------------------------------------------------------------------- weights
def test_multiaffine_weights_reproduce_multiaffine_functions_inside_and_outside():
    rng = np.random.default_rng(0)
    n = 3
    coef = rng.normal(size=2**n)  # g(z) = sum_b c_b prod_j z_j^b_j

    def g(Z):
        return sum(c * np.prod(Z ** np.array(b), axis=1)
                   for c, b in zip(coef, itertools.product((0, 1), repeat=n)))  # fmt: skip

    lo, hi = np.array([0.0, -1.0, 2.0]), np.array([0.5, 1.0, 4.0])
    V = np.array([[lo[j] if b[j] == 0 else hi[j] for j in range(n)]
                  for b in itertools.product((0, 1), repeat=n)])  # fmt: skip
    yv = g(V)
    Z = rng.uniform(lo - 1, hi + 1, (50, n))  # inside and outside the box
    w = multiaffine_weights(Z, np.broadcast_to(lo, Z.shape), np.broadcast_to(hi, Z.shape))
    np.testing.assert_allclose(w @ yv, g(Z), atol=1e-10)
    np.testing.assert_allclose(w.sum(1), 1.0)
    inside = np.all((Z >= lo) & (Z <= hi), axis=1)
    assert np.all(w[inside] >= -1e-15)


# ----------------------------------------------------------------------------- estimate
def _toy_component(K=400, seed=0, window=2):
    """y = sin(2 z1) + z1 z2 + d on [0, 2]^2, derivative bounds of the true function."""
    rng = np.random.default_rng(seed)
    P = RectangularPartition.uniform([0, 0], [2, 2], [8, 8])
    Z = rng.uniform(0, 2, (K, 2))
    y = np.sin(2 * Z[:, 0]) + Z[:, 0] * Z[:, 1] + rng.uniform(-0.05, 0.05, K)
    comp = GrowthComponent(P, [-2.0, 0.0], [4.0, 2.0], -0.05, 0.05, local="slab")
    comp.update(Z, y)
    return comp, Z, y


def test_estimate_is_compatible_and_fits_the_data():
    comp, Z, y = _toy_component()
    est = CompatibleEstimate(comp, window=2, step=1e-2)
    mid = est(Z).copy()
    est.update(Z, y)
    assert est.is_compatible()
    # compatible: estimate + W inside the cell's bounds at random points (Lemma 1)
    rng = np.random.default_rng(3)
    T = rng.uniform(0, 2, (2000, 2))
    c = comp.partition.locate(T)
    v = est(T)
    lo, hi = comp.lower[tuple(c.T)], comp.upper[tuple(c.T)]
    assert np.all(v + comp.w_lo >= lo - 1e-12) and np.all(v + comp.w_hi <= hi + 1e-12)
    # the gradient steps lower the data residual below the midpoint initialisation
    assert np.mean((est(Z) - y) ** 2) < np.mean((mid - y) ** 2)


def test_estimate_has_no_value_where_the_model_is_unbounded():
    P = RectangularPartition.uniform([0], [4], [8])
    comp = GrowthComponent(P, [-1.0], [1.0], -0.1, 0.1)
    comp.update(np.array([[0.2], [0.4]]), np.array([0.0, 0.1]))  # cone bounds every cell
    est = CompatibleEstimate(comp, window=1)
    assert np.isfinite(est.values).all()  # a growth cone bounds the whole line
    est2 = CompatibleEstimate(GrowthComponent(P, [-1.0], [1.0], -0.1, 0.1), window=1)
    assert np.isnan(est2.values).all() and np.isnan(est2(np.array([[1.0]]))).all()


def test_estimate_refuses_inconsistent_data():
    P = RectangularPartition.uniform([0], [1], [2])
    comp = GrowthComponent(P, [0.0], [0.0], 0.0, 0.0)  # f constant, no disturbance
    comp.update(np.array([[0.1], [0.9]]), np.array([0.0, 1.0]))  # contradicts the bounds
    with pytest.raises(ValueError, match="empty compatible interval"):
        CompatibleEstimate(comp)


# ----------------------------------------------------------------------------- safety
def _unicycle(n_xy=12, side=1.2, n_th=40, n_u=40, K=20_000, seed=0):
    rng = np.random.default_rng(seed)
    Px = RectangularPartition.uniform([0, 0, -np.pi], [side, side, np.pi], [n_xy, n_xy, n_th])
    Pu = RectangularPartition.uniform([0, -np.pi / 4], [2, np.pi / 4], [n_u, n_u])
    X = np.c_[rng.uniform(0, side, (K, 2)), rng.uniform(-np.pi, np.pi, K)]
    U = np.c_[rng.uniform(0, 1, K), rng.uniform(-np.pi / 4, np.pi / 4, K)]
    Xn = euler(X, U, rng.uniform(-0.05, 0.05, (K, 3)))
    A_lo, A_hi = np.zeros((3, 3)), np.zeros((3, 3))
    A_lo[:2, 2], A_hi[:2, 2] = -2 * DT, 2 * DT
    B_lo = np.array([[-1.0, 0], [-1, 0], [-10, 0]]) * DT
    B_hi = np.array([[1.0, 0], [1, 0], [10, 40]]) * DT
    m = BoundedDerivativeModel.from_data(
        X, U, Xn, RectangularPartition.product(Px, Pu), A_lo, A_hi, B_lo, B_hi,
        w_lo=-0.05 * DT, w_hi=0.05 * DT, g=lambda X, U: X,
        g_bounds=affine_bounds(np.eye(3), np.zeros((3, 2))),
        features=[[2, 3], [2, 3], [3, 4]], method="growth", local="slab",
    )  # fmt: skip
    return m, Px, Pu


@pytest.fixture(scope="module")
def uni():
    return _unicycle()


def _table(seed, n_dep, n_in, n_axes, a=-1.6, b=0.8, width=1.5):
    rng = np.random.default_rng(seed)
    lo = rng.uniform(a, b, (n_dep, n_in, n_axes))
    hi = lo + rng.uniform(0.0, width, (n_dep, n_in, n_axes))
    return lo, hi


class _TableDynamics:
    """Box dynamics x+ in x + [lo, hi](cell on axis 1, input) for ddma.SymbolicAbstraction."""

    def __init__(self, lo, hi, Px, Pu):
        self.lo, self.hi, self.Px, self.Pu = lo, hi, Px, Pu

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        d = self.Px.locate(0.5 * (x_lo + x_hi))[:, 1]
        p = self.Pu.locate(0.5 * (u_lo + u_hi))[:, 0]
        return x_lo + self.lo[d, p], x_hi + self.hi[d, p]


def test_increment_safety_equals_ddma_safety_without_periodic_axes():
    shape, n_in = (9, 8), 6
    Px = RectangularPartition.uniform([0, 0], [9, 8], list(shape))
    Pu = RectangularPartition.uniform([0], [1], [n_in])
    lo, hi = _table(0, shape[1], n_in, 2, -2.5, 1.5, 0.9)
    safe = np.ones(shape, bool)
    safe[0, 3] = safe[6, 6] = False

    def increments(dep_idx, input_idx):
        return lo[dep_idx[:, 0], input_idx[:, 0]], hi[dep_idx[:, 0], input_idx[:, 0]]

    S = IncrementSafety(Px, Pu, increments, dependent=[1], safe=safe)
    C = safety(SymbolicAbstraction(Px, Pu, _TableDynamics(lo, hi, Px, Pu)), safe.ravel())
    assert 0 < C.domain.sum() < safe.sum()
    np.testing.assert_array_equal(S.domain.ravel(), C.domain)
    for q in np.flatnonzero(C.domain):
        np.testing.assert_array_equal(S.allowed(np.unravel_index(q, shape)), C.allowed[q])
    assert S.check()
    incs = [(None, (lambda q, p=p: lo[q[1], p]), (lambda q, p=p: hi[q[1], p])) for p in range(n_in)]
    W, _ = _brute_safety(shape, np.ones(2), incs, safe, periodic=set())
    assert W == {tuple(int(v) for v in q) for q in np.argwhere(S.domain)}


def _brute_safety(shape, widths, incs, safe, periodic):
    """Explicit successor sets and the textbook safety iteration (reference)."""
    n = len(shape)
    cells = list(itertools.product(*[range(k) for k in shape]))
    succ = {}
    for q in cells:
        for p, (_, lo_f, hi_f) in enumerate(incs):
            lo, hi = lo_f(q), hi_f(q)
            if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                continue
            blo = np.array(q) * widths + lo
            bhi = (np.array(q) + 1) * widths + hi
            ok, ranges = True, []
            for j in range(n):
                N = shape[j]
                f = int(np.ceil(blo[j] / widths[j] - 1 - 1e-9))
                g = int(np.floor(bhi[j] / widths[j] + 1e-9))
                if j in periodic:
                    ranges.append(sorted({k % N for k in range(f, g + 1)}))
                else:
                    if blo[j] < -1e-12 or bhi[j] > N * widths[j] + 1e-12:
                        ok = False
                        break
                    ranges.append(range(max(f, 0), min(g, N - 1) + 1))
            if ok:
                succ[q, p] = set(itertools.product(*ranges))
    W = {q for q in cells if safe[q]}
    while True:
        keep = {q for q in W if any((q, p) in succ and succ[q, p] <= W for p in range(len(incs)))}
        if keep == W:
            break
        W = keep
    allowed = {q: [p for p in range(len(incs)) if (q, p) in succ and succ[q, p] <= W] for q in W}
    return W, allowed


def test_increment_safety_with_a_periodic_axis_equals_brute_force():
    shape, widths = (6, 7), np.array([1.0, 1.0])
    Px = RectangularPartition.uniform([0, 0], [6, 7], list(shape))
    n_in = 5
    Pu = RectangularPartition.uniform([0], [1], [n_in])
    # increment of axis 0 (free) and axis 1 (dependent, periodic) depend on axis 1 and p
    tab_lo, tab_hi = _table(1, 7, n_in, 2, -2.5, 1.5, 0.9)
    tab_hi[3, 2, 1] = tab_lo[3, 2, 1] + 9.0  # a box longer than the period

    def increments(dep_idx, input_idx):
        return tab_lo[dep_idx[:, 0], input_idx[:, 0]], tab_hi[dep_idx[:, 0], input_idx[:, 0]]

    safe = np.ones(shape, bool)
    safe[0, 2] = safe[5, 5] = False
    S = IncrementSafety(Px, Pu, increments, dependent=[1], safe=safe, periodic=[1])
    incs = [(None, (lambda q, p=p: tab_lo[q[1], p]), (lambda q, p=p: tab_hi[q[1], p]))
            for p in range(n_in)]  # fmt: skip
    W, allowed = _brute_safety(shape, widths, incs, safe, periodic={1})
    assert 0 < len(W) < safe.sum()
    assert {tuple(int(v) for v in q) for q in np.argwhere(S.domain)} == W
    for q in W:
        assert list(np.flatnonzero(S.allowed(q))) == allowed[q]


def test_grow_keeps_an_invariant_subset_of_the_recomputed_set(uni):
    m, Px, Pu = uni
    m = _unicycle()[0]  # own copy (updated below)
    safe = np.ones(Px.shape, bool)
    safe[:3, 4:8, :] = False
    S = IncrementSafety.from_model(m, Px, Pu, safe)
    before = S.domain.copy()
    rng = np.random.default_rng(9)
    K = 40
    X = np.c_[rng.uniform(0, 1.2, (K, 2)), rng.uniform(-np.pi, np.pi, K)]
    U = np.c_[rng.uniform(1, 2, K), rng.uniform(-np.pi / 4, np.pi / 4, K)]  # new speeds
    Xn = euler(X, U, rng.uniform(-0.05, 0.05, (K, 3)))
    n0 = len(m.changed_boxes)
    m.update_local(X, U, Xn, 5)
    added = S.grow(S.changed_pairs(m.changed_boxes[n0:]))
    assert np.all(S.domain[before]) and S.check()
    full = IncrementSafety.from_model(m, Px, Pu, safe)
    assert np.all(full.domain[S.domain])
    assert added == int(S.domain.sum() - before.sum())


# ----------------------------------------------------------------------------- MPC
def test_mpc_closed_loop_stays_safe_and_learns(uni):
    m = _unicycle(n_xy=12, side=1.2, K=20_000, seed=2)[0]
    _, Px, Pu = uni
    safe = np.ones(Px.shape, bool)
    cm = CompatibleModel(m, window=5, step=1e-3)
    S = IncrementSafety.from_model(m, Px, Pu, safe, periodic=[2])
    assert cm.is_compatible() and S.domain.any()
    target = np.array([1.0, 1.0])

    def cost(Xp, Us):
        return np.linalg.norm(Xp[:, 1:, :2] - target, axis=2).sum(1) + (
            1 / np.maximum(Us[:, :, 0], 1e-3)
        ).sum(1)

    def wrap(X):
        X = np.array(X, float, copy=True)
        X[..., 2] = np.mod(X[..., 2] + np.pi, 2 * np.pi) - np.pi
        return X

    def in_safe(X):
        return np.all((X[:, :2] >= 0) & (X[:, :2] <= 1.2), axis=1)

    mpc = CompatibleMPC(
        cm, S, in_safe, cost, lambda r, M, N: Pu.lo + r.random((M, N, 2)) * (Pu.hi - Pu.lo),
        horizon=3, n_samples=64, normalize=wrap,
    )  # fmt: skip
    rng = np.random.default_rng(4)
    x = wrap(Px.cell_centers(np.argwhere(S.domain)[[len(np.argwhere(S.domain)) // 2]])[0])
    for _ in range(25):
        step = mpc.solve(x, rng)
        p = np.ravel_multi_index(tuple(Pu.locate(step.u[None])[0]), Pu.shape)
        assert S.allowed_at(x)[p]
        xn = euler(x[None], step.u[None], rng.uniform(-0.05, 0.05, (1, 3)))[0]
        n0 = len(m.changed_boxes)
        cm.learn(x[None], step.u[None], xn[None])
        S.grow(S.changed_pairs(m.changed_boxes[n0:]))
        x = wrap(xn)
        assert S.contains(x)[0] and in_safe(x[None])[0]
    assert cm.is_compatible() and S.check()


@pytest.mark.slow
def test_reproduction_quick_runs_safely():
    sys.path.insert(0, str(ROOT))
    try:
        import adhs2024_online_mpc as R

        out = R.main(quick=True)
    finally:
        sys.path.remove(str(ROOT))
    assert out["n_unsafe_states"] == 0 and out["visits"] >= 4
    assert out["compatible_online"] and out["controller_invariant_online"]


def test_estimate_stays_compatible_when_the_model_window_is_larger():
    """Review finding: learn(window=w) larger than the estimate's window must re-project
    the vertices of every cell the model tightened."""
    rng = np.random.default_rng(1)
    P = RectangularPartition.uniform([0], [4], [40])
    Z = rng.uniform(0, 4, (30, 1))
    Y = np.sin(Z) + rng.uniform(-0.05, 0.05, (30, 1))
    m = BoundedDerivativeModel.from_data(
        Z[:, :0], Z, Y, P, np.zeros((1, 0)), np.zeros((1, 0)), [[-1.0]], [[1.0]],
        w_lo=-0.05, w_hi=0.05, method="growth",
    )  # fmt: skip
    cm = CompatibleModel(m, window=1, step=1e-2)
    for _ in range(100):
        z = rng.uniform(0, 4, (1, 1))
        cm.learn(z[:, :0], z, np.sin(z) + rng.uniform(-0.05, 0.05, (1, 1)), window=8)
        assert cm.is_compatible()


def test_from_model_refuses_other_partitions(uni):
    m, Px, Pu = uni
    other = RectangularPartition.uniform(Px.lo, Px.hi, [6, 6, 20])
    with pytest.raises(ValueError, match="partition"):
        IncrementSafety.from_model(m, other, Pu, np.ones(other.shape, bool))


def test_review_edge_cases():
    # a point on a face between a cell with values and one without: finite estimate
    P = RectangularPartition.uniform([0], [4], [4])
    comp = GrowthComponent(P, [-1.0], [1.0], -0.1, 0.1)
    comp.upper[:2], comp.lower[:2] = 1.0, -1.0
    est = CompatibleEstimate(comp, window=1)
    assert np.isnan(est.values[3]) and np.isfinite(est(np.array([[2.0]])))[0]
    # empty change list
    Px = RectangularPartition.uniform([0, 0], [4, 4], [4, 4])
    Pu = RectangularPartition.uniform([0], [1], [1])

    def zero(d, i):
        return np.zeros((len(d), 2)), np.zeros((len(d), 2))

    S = IncrementSafety(Px, Pu, zero, dependent=[1], safe=np.ones((4, 4), bool))
    assert S.grow([]) == 0
    # boxes touching the face of X are enabled (X closed), as in ddma.safety
    assert S.domain.all()


def test_learning_rate_schedules_and_named_counts():
    comp, Z, y = _toy_component()
    est = CompatibleEstimate(comp, window=2, step=0.5, schedule="1/sqrt(1+k)")
    assert est.rate(3) == pytest.approx(0.25)
    assert CompatibleEstimate(comp, step=0.5).rate(4) == pytest.approx(0.125)
    with pytest.raises(ValueError):
        CompatibleEstimate(comp, schedule="1/k^2")
    est.update(Z[:300], y[:300])
    est.update(Z[300:320], y[300:320], count="fast")
    assert est.k == 320 and est.counts == {"fast": 20}
    assert est.is_compatible()
    # the code's schedule learns more than the printed one from the same start
    slow = CompatibleEstimate(comp, window=2, step=1e-3)
    fast = CompatibleEstimate(comp, window=2, step=0.121, schedule="1/sqrt(1+k)")
    slow.update(Z, y)
    fast.update(Z, y)
    assert np.mean((fast(Z) - y) ** 2) < np.mean((slow(Z) - y) ** 2)
