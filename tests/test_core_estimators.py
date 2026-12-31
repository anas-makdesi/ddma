"""Tests for ddma.core.controller.estimators: estimates that stay right, and controllers that plan
with them."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma.core import (
    Assumption,
    BoundedErrorEstimator,
    Box,
    BoxMeasurement,
    EstimatingController,
    KnowledgeController,
    KnowledgeEstimator,
    LastReading,
    LinearEstimator,
    MeasuredController,
    build_estimate_abstraction,
    build_knowledge_abstraction,
    build_measured_abstraction,
    cells_inside,
)
from ddma.core.finite_model.finite import as_finite
from ddma.methods.interval_reachability import MonotoneReachability
from ddma.methods.late_readings import NetworkDelays, late_safety

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))

# A cart: position p, speed v, push u; p is read within 0.1, v is never read.
A, B, C = [[1.0, 1.0], [0.0, 1.0]], [[0.0], [1.0]], [[1.0, 0.0]]
W, V = [0.0, 0.05], [0.1]
X = Box([-5.0, -3.0], [5.0, 3.0])
PUSH = np.linspace(-0.6, 0.6, 7)[:, None]
CELLS = (50, 60)


@dataclasses.dataclass
class Cart:
    """Exact successor boxes of the cart."""

    name = "cart"
    sources = ()
    margin = 0.0

    def assumption(self):
        return Assumption("disturbance_bounds", "speed changes by at most 0.05 more than pushed")

    def box_image(self, lo, hi, u):
        return tuple(
            np.stack([b[:, 0] + b[:, 1], b[:, 1] + u[:, 0] + r], 1)
            for b, r in ((lo, -0.05), (hi, 0.05))
        )


@pytest.fixture(scope="module")
def observer():
    return LinearEstimator(A, B, C, [[0.8], [0.4]], W, V, within=X)


@pytest.fixture(scope="module")
def grids(observer):
    return {f: build_estimate_abstraction(Cart(), observer, X, PUSH, CELLS, follow=f)
            for f in (False, True)}  # fmt: skip


def successors(abst):
    T = as_finite(abst)
    return T, np.argwhere(T.enabled_mask)


# ------------------------------------------------------------------------- the linear estimator


def test_hand_calculation():
    """gap+ = gap + v - u. Gap read as 10, then u = 2, then 10.5: v = 10.5 - 10 + 2 = 2.5, with an
    error of at most 0.1 + 0.1."""
    e = LinearEstimator([[1, 1], [0, 1]], [[-1], [0]], [[1, 0]], [[1], [1]], [0, 0], [0.1])
    assert np.allclose(e.error, [0.1, 0.2])
    z = e.update([10.0, 0.7], [2.0], [10.5])  # the old guess of v cancels: 10 + v - 2 is corrected
    assert np.allclose(z, [10.5, 2.5])
    lo, hi = e.fitting(z, Box([0, 0], [50, 30]))
    assert np.allclose(lo, [10.4, 2.3]) and np.allclose(hi, [10.6, 2.7])


def test_error_stays_below_the_limit_and_the_limit_is_nearly_reached(observer):
    rng, e = np.random.default_rng(0), LinearEstimator(A, B, C, [[0.8], [0.4]], W, V)
    M = np.asarray(A) - np.array([[0.8], [0.4]]) @ (np.asarray(C) @ A)
    N = 4000
    err = rng.choice([-1, 1], (N, 2)) * e.error
    x = rng.uniform(-1, 1, (N, 2))
    z = x - err
    for _ in range(15):
        u, w = rng.uniform(-1, 1, (N, 1)), rng.choice([-1, 1], (N, 1)) * [0, 0.05]
        v = rng.choice([-0.1, 0.1], (N, 1))
        x = x @ np.transpose(A) + u @ np.transpose(B) + w
        z = np.array([e.update(zi, ui, yi) for zi, ui, yi in zip(z, u, x[:, :1] + v)])
        assert np.all(np.abs(x - z) <= e.error + 1e-12)
    # one more step from the worst corner reaches the limit, coordinate by coordinate
    K = np.eye(2) - np.array([[0.8], [0.4]]) @ np.asarray(C)
    worst = np.abs(M) @ e.error + np.abs(K) @ W + np.array([0.08, 0.04])
    assert np.allclose(worst, e.error, rtol=1e-6)


def test_boxes_that_are_not_centred():
    e = LinearEstimator(A, B, C, [[0.8], [0.4]], Box([0, 0], [0, 0.1]), Box([0.1], [0.3]))
    x, z = np.array([1.0, 0.5]), np.array([1.0, 0.5]) + e.error
    rng = np.random.default_rng(1)
    for _ in range(200):
        u = rng.uniform(-1, 1, 1)
        x = np.asarray(A) @ x + np.asarray(B) @ u + [0, rng.uniform(0, 0.1)]
        z = e.update(z, u, x[:1] + rng.uniform(0.1, 0.3, 1))
        assert np.all(np.abs(x - z) <= e.error + 1e-12)


def test_gains_without_a_proven_error_are_refused():
    with pytest.raises(ValueError, match="spectral radius"):
        LinearEstimator(A, B, C, [[0.0], [0.0]], W, V)
    with pytest.raises(ValueError, match="need not stay"):
        LinearEstimator(A, B, C, [[0.8], [0.4]], W, V, error=[0.1, 0.1])
    with pytest.raises(ValueError, match="no gain"):  # only the speed is read: p is never known
        LinearEstimator.design(A, B, [[0.0, 1.0]], W, V)
    with pytest.raises(ValueError, match="bounded box"):
        LinearEstimator(A, B, C, [[1], [1]], W, [np.inf])


def test_design_finds_a_gain():
    e = LinearEstimator.design(A, B, C, W, V)
    assert np.all(e.error <= [0.1 + 1e-6, 0.25 + 1e-6])


def test_start_and_settling(observer):
    small = Box([0.0, 0.0], [0.2, 0.4])
    z = observer.start(None, small)
    assert np.allclose(z, [0.1, 0.2])
    with pytest.raises(ValueError, match="proven after"):
        observer.start([0.0], Box([-1, -2], [1, 2]))
    with pytest.raises(ValueError, match="holds the first state"):
        observer.start([0.0])
    assert observer.settling_steps(observer.error) == 0
    # the smallest error is only approached; a slightly larger one is reached
    roomy = LinearEstimator(A, B, C, [[0.8], [0.4]], W, V, error=1.2 * observer.error)
    k = roomy.settling_steps([1.0, 2.0])
    assert k > 0
    assert np.all(roomy.error_after(k, [1.0, 2.0]) <= roomy.error)
    assert not np.all(roomy.error_after(k - 1, [1.0, 2.0]) <= roomy.error)
    # speed known, position not: the first reading is enough
    e = LinearEstimator(A, B, C, [[1.0], [1.0]], [0, 0], V, error=[0.15, 0.5])
    z = e.start([3.05], Box([2.7, 1.0], [3.3, 1.0]))
    assert abs(z[0] - 3.05) < 1e-12


def test_next_estimates_hold_every_next_estimate(observer):
    rng, n = np.random.default_rng(2), 500
    zlo = rng.uniform([-4, -2], [4, 2], (n, 2))
    zhi = zlo + [0.2, 0.1]
    u = rng.uniform(-0.6, 0.6, (n, 1))
    lo, hi = observer.next_estimates(zlo, zhi, zlo, zhi, u)
    for _ in range(20):
        z = np.where(rng.random((n, 2)) < 0.5, zlo, zhi)
        x = z + rng.choice([-1, 1], (n, 2)) * observer.error
        xn = x @ np.transpose(A) + u @ np.transpose(B)
        xn[:, 1] += rng.choice([-0.05, 0.05], n)
        y = xn[:, :1] + rng.choice([-0.1, 0.1], (n, 1))
        zn = np.array([observer.update(*row) for row in zip(z, u, y)])
        assert np.all(lo - 1e-12 <= zn) and np.all(zn <= hi + 1e-12)


# ------------------------------------------------------------------- planning with the estimate


def test_following_the_estimate_wins_where_a_sensor_loses(grids):
    share = {f: ddma.safety(a, cells_inside(a, X)).domain.mean() for f, a in grids.items()}
    assert share[False] == 0
    assert 0.2 < share[True] < 0.35


def test_following_only_removes_successors(grids):
    Ta, Tb = (as_mask(grids[f]) for f in (True, False))
    assert np.array_equal(as_finite(grids[True]).enabled_mask,
                          as_finite(grids[False]).enabled_mask)  # fmt: skip
    assert np.all(Ta <= Tb) and Ta.sum() < Tb.sum()


def as_mask(abst, some=slice(None, None, 37)):
    T, pairs = successors(abst)
    out = np.zeros((len(pairs[some]), abst.n_states + 5), bool)
    for i, (q, p) in enumerate(pairs[some]):
        s = np.asarray(T.successors(int(q), int(p)))
        out[i, s] = True
    return out


def test_closed_loop_keeps_the_true_state(grids):
    a = grids[True]
    ctrl = EstimatingController(ddma.safety(a, cells_inside(a, X)))
    rng, e = np.random.default_rng(3), a.estimator
    starts = 0
    for _ in range(40):
        c = rng.uniform([-3, -0.5], [3, 0.5])
        ctrl.start(None, Box(c, c))
        if not ctrl.in_domain():
            continue
        starts += 1
        x0 = np.clip(c + rng.choice([-1, 1], 2) * e.error * 0.999, X.lo, X.hi)

        def step(x, u):
            return np.array([x[0] + x[1], x[1] + u[0] + rng.choice([-0.05, 0.05])])

        def read(x):
            return x[:1] + rng.choice([-0.1, 0.1], 1)

        xs, us, zs = ctrl.closed_loop(x0, step, read, 40, guess=Box(c, c), rng=rng, pick="random")
        assert len(us) == 40 and np.all((xs >= X.lo) & (xs <= X.hi))
        for x, z in zip(xs, zs):
            lo, hi = e.fitting(z, X)
            assert np.all((lo - 1e-9 <= x) & (x <= hi + 1e-9))
        lo, hi = ctrl.fitting()
        assert np.all(lo <= hi)
    assert starts >= 10


def test_guarantee_names_what_it_rests_on(grids):
    for follow, a in grids.items():
        g = a.guarantee
        assert ("R-0257" in g.results) == follow
        assert "R-0075" in g.results
        assert ("mickelin2014synthesis" in {s.key for s in g.sources}) == follow
        assert "estimator_model" in {x.name for x in g.assumptions}
        assert a.method_parameters()["follows"] == follow
        full = EstimatingController(ddma.safety(a, cells_inside(a, X))).guarantee
        assert ("R-0257" in full.results) == follow
        with pytest.raises(TypeError, match="together with its estimator"):
            a.as_abstraction()


def test_the_relation_is_about_pairs(grids):
    a = grids[True]
    rel, z = a.relation.witness, np.array([0.05, 0.02])
    q = rel.reading_cell(z)
    assert rel.contains((z + 0.9 * a.estimator.error, z), q)
    assert not rel.contains((z + 1.1 * a.estimator.error, z), q)
    assert not rel.contains((z, z + 1.0), q)
    assert rel.to_dict()["name"] == "estimate_in_cell"


def test_reach_avoid_names_the_target(grids):
    a = grids[True]
    target = cells_inside(a, Box([-2.5, -1.5], [2.5, 1.5]))
    ctrl = EstimatingController(ddma.reach_avoid(a, target, ~cells_inside(a, X)), target=target)
    rng = np.random.default_rng(5)
    c = np.array([-2.9, 1.45])
    ctrl.start(None, Box(c, c))
    assert ctrl.in_domain() and not ctrl.knows_reached()
    xs, us, _ = ctrl.closed_loop(
        c,
        lambda x, u: np.array([x[0] + x[1], x[1] + u[0] + rng.uniform(-0.05, 0.05)]),
        lambda x: x[:1] + rng.uniform(-0.1, 0.1, 1),
        60,
        guess=Box(c, c),
    )
    assert ctrl.knows_reached() and 0 < len(us) < 60
    assert np.all(np.abs(xs[-1]) <= [2.5, 1.5])


# ---------------------------------------------------------------------------- other estimators


def test_the_last_reading_is_the_grid_ddma_had_before():
    sensor = BoxMeasurement(2, [0.1, 0.05])
    a = build_estimate_abstraction(Cart(), LastReading(sensor), X, PUSH, (20, 20))
    b = build_measured_abstraction(Cart(), sensor, X, PUSH, (20, 20))
    Ta, Tb = as_finite(a), as_finite(b)
    assert np.array_equal(Ta.enabled_mask, Tb.enabled_mask)
    for q, p in successors(a)[1]:
        assert np.array_equal(Ta.successors(int(q), int(p)), Tb.successors(int(q), int(p)))
    assert not a.follows and "R-0257" not in a.guarantee.results


def test_an_estimator_from_elsewhere(observer):
    e = BoundedErrorEstimator(observer.update, 2, observer.error, within=X, why="calculated")
    a = build_estimate_abstraction(Cart(), e, X, PUSH, (20, 20))
    b = build_estimate_abstraction(Cart(), observer, X, PUSH, (20, 20), follow=False)
    assert np.array_equal(as_finite(a).enabled_mask, as_finite(b).enabled_mask)
    promise = [x for x in a.guarantee.assumptions if x.name == "estimation_error"]
    assert len(promise) == 1 and not promise[0].certified and "calculated" in promise[0].statement
    assert np.allclose(e.start(None, Box([0, 0], [0.2, 0.2])), [0.1, 0.1])
    with pytest.raises(ValueError, match="too large"):
        e.start(None, Box([0, 0], [2, 2]))
    with pytest.raises(ValueError, match="does not say how"):
        build_estimate_abstraction(Cart(), e, X, PUSH, (20, 20), follow=True)
    # moving the estimate into X needs an error that may be 0
    with pytest.raises(ValueError, match="may be 0"):
        BoundedErrorEstimator(None, 2, Box([0.1, 0], [0.2, 1]), within=X)
    assert np.allclose(e.update([5.0, 3.0], [0.6], [5.1]), np.clip(
        LinearEstimator(A, B, C, [[0.8], [0.4]], W, V).update([5.0, 3.0], [0.6], [5.1]),
        X.lo, X.hi))  # fmt: skip


def test_knowledge_boxes_are_one_case():
    X2 = Box([0.0, -6.0], [10.0, 6.0])
    push = np.arange(-6.0, 7.0)[:, None]

    def step(x, u, w=None):
        return np.stack([x[:, 0] + x[:, 1] + u[:, 0], x[:, 1]], axis=1)

    oracle = MonotoneReachability(step, eps=[0, 0], origin="p+ increases with p and v")
    a = build_knowledge_abstraction(
        oracle, BoxMeasurement(2, 0.05, measured=(0,)), X2, push, [40], [40, 24], first_inputs=(6,)
    )
    c = ddma.safety(a, a.inside(X2))
    old, new = KnowledgeController(c), EstimatingController(c, KnowledgeEstimator(a))
    x, rng = np.array([5.0, 1.0]), np.random.default_rng(0)
    assert old.start(x[:1]) == new.start(x[:1])
    p = 6  # one step without a push, then the speed is known
    for _ in range(15):
        x = step(x[None], push[p][None])[0]
        y = x[:1] + rng.uniform(-0.05, 0.05, 1)
        assert old.observe(p, y) == new.observe(push[p], y)
        assert new.in_domain() and old.in_domain()
        lo, hi = new.fitting()
        assert np.all((lo <= x) & (x <= hi))
        p = old.choose()
        assert np.array_equal(new.choose(), push[p])
    assert new.guarantee.results == old.guarantee.results
    with pytest.raises(TypeError, match="their own finite model"):
        build_estimate_abstraction(oracle, KnowledgeEstimator(a), X2, push, (10, 10))
    with pytest.raises(TypeError, match="not found for this estimator"):
        EstimatingController(c)


# -------------------------------------------------------------------------- the published car


@pytest.fixture(scope="module")
def car():
    import lcss2021_apazaperez as m

    return m


def test_apaza_perez_level_with_observer(car):
    eps = car.paper_error()
    assert np.allclose(eps, [0.0449, 0.0572, 0.5978], atol=5e-5)  # printed: 0.04, 0.06, 0.59
    r = car.solve(eps)
    assert abs(r["level"] - 1.8286) < 5e-5  # the paper's number
    assert np.array_equal(r["safe"], r["reach"])
    near = [b[3] for b in car.borders(r)]
    assert np.allclose(near, [12.2, 15, 20], atol=1.1)  # read from Figure 2


def test_apaza_perez_level_with_exact_state(car):
    assert round(car.solve(np.zeros(3))["level"], 1) == 1.1


def test_apaza_perez_successor_boxes(car):
    """Runs of the cars (Euler steps of 0.5 ms) stay in the exact boxes."""
    rng, n, cars = np.random.default_rng(0), 300, car.Cars(car.TABLE)
    lo = rng.uniform([-60, 11, 12], [-20, 26, 27], (n, 3))
    hi = lo + [2, 0.4, 0.4]
    u = rng.uniform(-2.9, 1.9, (n, 1))
    a, b = cars.box_image(lo, hi, u)
    x = rng.uniform(lo, hi)
    for _ in range(10):
        w = rng.choice(car.TABLE, n)
        for _ in range(100):
            v1 = np.clip(x[:, 2] + 5e-4 * w, *car.V1)
            x = np.stack([x[:, 0] + 5e-4 * (x[:, 1] - x[:, 2]),
                          x[:, 1] + 5e-4 * (u[:, 0] - car.drag(x[:, 1])), v1], 1)  # fmt: skip
    assert np.all(a - 2e-3 <= x) and np.all(x <= b + 2e-3)


# ------------------------------------------------------------------------- refused on purpose


def test_uses_without_a_guarantee_are_refused(grids):
    small = LinearEstimator(A, B, C, [[0.8], [0.4]], W, V, within=Box([-2, -1], [2, 1]))
    with pytest.raises(ValueError, match="must contain X"):
        build_estimate_abstraction(Cart(), small, X, PUSH, CELLS)
    a = grids[True]
    safe = cells_inside(a, X)
    with pytest.raises(TypeError, match="use EstimatingController"):
        MeasuredController(ddma.safety(a, safe))
    with pytest.raises(TypeError, match="does not cover them"):
        late_safety(a, NetworkDelays(sensor=(0, 1)), safe)
    for y in (None, [np.nan]):
        with pytest.raises(ValueError, match="needs every reading"):
            a.estimator.update([0, 0], [0], y)


def test_a_settled_observer_can_start_the_controller(observer):
    rng = np.random.default_rng(0)
    for e in (observer, BoundedErrorEstimator(observer.update, 2, observer.error, within=X)):
        for _ in range(100):
            z = rng.uniform(X.lo, X.hi)
            assert np.allclose(e.start(None, Box(z - observer.error, z + observer.error)), z)


def test_large_error_ratios_are_not_refused():
    for a22, w2 in ((0.99, 1e-3), (0.999, 1e-2)):
        e = LinearEstimator(
            [[0.5, 0], [1, a22]], [[0], [1]], [[1, 0]], [[0.5], [0]], [0.1, w2], [0.1]
        )
        assert e.error[1] > 10
    assert np.all(e.error_after(1, e._eps) <= e._eps)


def test_apaza_perez_box_of_errors_leads_into_itself(car):
    assert np.all(car.error_after_step(car.paper_error()) < car.paper_error())
