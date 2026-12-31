"""The coupling compensator of van Huijgevoort and Haesaert 2022 (R-0127)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.stats import chi2, kstest, norm

import ddma
from ddma import benchmarks, core
from ddma.methods.coupling_compensator import (
    CompensatedWitness,
    compensated_relation,
    compensator_delta,
    compensator_radius,
    robust_bounds,
)
from ddma.methods.linear_gaussian_reduction import LinearGaussianSystem, decoupled

CAR = benchmarks.get("car_parking_1d")
CAR2 = benchmarks.get("car_parking_2d")


def _whole(n):
    return core.Box(np.full(n, -np.inf), np.full(n, np.inf))


def _system(A, B, C, G, bound=None):
    A, B = np.atleast_2d(A), np.atleast_2d(B)
    m = B.shape[1]
    U = _whole(m) if bound is None else core.Box([-bound] * m, [bound] * m)
    return LinearGaussianSystem(core.LinearSystem(A, B, _whole(len(A)), U, C=np.atleast_2d(C)), G)


def _car(b):
    return LinearGaussianSystem(b.setup["nominal"], b.setup["noise_matrix"])


def _cells(b, n=None):
    X = b.setup["region"]
    return ddma.RectangularPartition.uniform(X.lo, X.hi, n or b.setup["cells"])


def _hand(delta_wanted=None, F=-0.9, n=None):
    """The car with F and M given, so without CVXPY: M = 1 is exact in one dimension."""
    F = np.array([[F]])
    return compensated_relation(_car(CAR), cells=_cells(CAR, n), F=F, M=np.eye(1),
                                K=np.zeros((1, 1)), R=np.eye(1))  # fmt: skip


def test_read_as_a_distance_until_the_grid_is_left():
    """delta = 0 here, but from the last cells the finite model leaves its grid with 29 % in one
    step. Its outside state has no output, so the claim must say that it ends there."""
    a = _hand(F=0.0).as_abstraction(core.FinitePointPartition([[-1.0], [0.0], [1.0]]))
    claim = core.relation_distance(a, 20).claim
    assert claim.value == 0.0 and "without an output" in claim.until
    model, outside = a.abstract.stochastic_transitions(), a.relation.witness.outside
    assert not model.enabled_mask[outside].any()
    rows = np.argwhere(model.enabled_mask) @ [model.n_inputs, 1]
    assert max(model.row(k)[outside] for k in rows) == pytest.approx(0.293, abs=1e-3)


def test_in_the_middle_of_a_chain():
    """The finite model shows points already, so it can be the middle of a chain (R-0340). Its
    outside state raises an error when asked for an output; leaving the grid counts."""
    a = _hand(F=0.0, n=[8]).as_abstraction(core.FinitePointPartition([[0.0]]))
    d1, middle = core.relation_distance(a, 1), a.abstract
    still = core.FiniteStochasticSystem(
        core.MarkovTransitions.from_dense([[[1.0]]]),
        output_space=core.Box([-np.inf], [np.inf]),
        output_map=core.PointOutput([[0.0]]),
    )
    d2 = core.random_distance(middle, still, "2", 1, core.GapAbove(1e6))
    out = [middle.model.row(q)[a.relation.witness.outside] for q in range(8)]
    assert d2.values[:8, 0] == pytest.approx(out, abs=1e-6)
    g = core.chain_distances(d1, d2.guarantee(4, 0))
    assert g.claim.until == "" and g.claim.value == pytest.approx(d1.claim.value + out[4], abs=1e-6)


# ------------------------------------------------------------------ the coupling


def test_delta_of_a_shift():
    """Lemma 6: 1 - delta = 2 Phi(-r/2), and the total variation distance by integration."""
    w = np.linspace(-12, 15, 200_001)
    for r in (0.0, 0.045, 1.0, 3.0):
        assert compensator_delta(r) == pytest.approx(1 - 2 * norm.cdf(-r / 2), abs=1e-14)
        overlap = np.trapezoid(np.minimum(norm.pdf(w), norm.pdf(w - r)), w)
        assert 1 - compensator_delta(r) == pytest.approx(overlap, abs=1e-8)
        assert compensator_radius(compensator_delta(r)) == pytest.approx(r, abs=1e-12)
    with pytest.raises(ValueError):
        compensator_radius(1.0)


def test_joint_law_has_the_right_marginal_and_probability():
    s = _system(0.5 * np.eye(3), np.eye(3), np.eye(3), np.eye(3))
    w_ = CompensatedWitness(s, s, np.eye(3), np.eye(3), np.zeros((3, 3)), 1.0)
    rng, gamma = np.random.default_rng(0), np.array([0.6, -1.0, 0.3])
    w = rng.standard_normal((40_000, 3))
    wa = np.array([w_.abstract_noise(rng, row, gamma) for row in w])
    hit = np.linalg.norm(w - wa - gamma, axis=1) < 1e-12
    p = 1 - compensator_delta(np.linalg.norm(gamma))
    assert np.mean(hit) == pytest.approx(p, abs=4 * np.sqrt(p * (1 - p) / len(w)))
    # w_a ~ N(0, I): along gamma, across it and in its length
    unit = gamma / np.linalg.norm(gamma)
    assert kstest(wa @ unit, "norm").pvalue > 1e-3
    assert kstest(wa @ np.array([1.0, 0.6, 0.0]) / np.sqrt(1.36), "norm").pvalue > 1e-3
    assert kstest(np.sum(wa**2, axis=1), chi2(3).cdf).pvalue > 1e-3
    assert np.abs(np.cov(wa.T) - np.eye(3)).max() < 0.03
    np.testing.assert_array_equal(w_.abstract_noise(rng, w[0], np.zeros(3)), w[0])


# ------------------------------------------------------------------ epsilon and delta


def test_car_in_closed_form():
    """|e+| <= |0.9 + F| |e| + 0.05, so epsilon = 0.05 / (1 - |0.9 + F|), delta from |F| eps."""
    for F in (0.0, -0.15, -0.65, -0.9):
        r = _hand(F=F)
        eps = 0.05 / (1 - abs(0.9 + F))
        assert r.epsilon == pytest.approx(eps, rel=1e-6) and r.epsilon >= eps
        assert r.delta == pytest.approx(compensator_delta(abs(F) * eps), rel=1e-5)


@pytest.mark.parametrize("b", [CAR, CAR2], ids=["1d", "2d"])
def test_printed_pairs(b):
    """The pairs of Figs. 1 and 2, which come from the program (20)."""
    pytest.importorskip("cvxpy")
    # a delta of 0.016 / 0.051 / 0.018 on the paper, with one more digit where it was rounded
    more = {0.016: 0.0163, 0.051: 0.05075, 0.018: 0.01796}
    for eps, delta in b.reported["epsilon_delta"]:
        r = compensated_relation(_car(b), cells=_cells(b), delta=more.get(delta, delta))
        assert r.epsilon == pytest.approx(eps, abs=1.5e-3)
        assert round(r.delta, 3) == delta


def _two_states():
    """A 2-state system and a model of its first state, which leaves out how the second state
    (with its own noise) pushes the first: P = (1, 0), Q = 0."""
    c = _system([[0.8, 0.1], [0.0, 0.5]], [[1.0], [0.0]], [[1.0, 0.0]], [[0.2, 0.0], [0.0, 0.1]])
    a = _system([[0.8]], [[1.0]], [[1.0]], [[0.2, 0.0]], 0.5)
    return c, a


@pytest.fixture(scope="module")
def reduced():
    pytest.importorskip("cvxpy")
    c, a = _two_states()
    c = _system(*c.matrices, bound=1.5)
    X = ddma.RectangularPartition.uniform([-3.0], [3.0], [60])
    return compensated_relation(c, a, cells=X, delta=0.02, delta_noise=0.01, feedback_limit=0.03)


def test_smaller_model_on_a_grid(reduced):
    r = reduced
    assert 0.029 < r.delta <= 0.0301 and r.delta_noise == 0.01
    assert r.feedback[0] <= 0.03 * (1 + 1e-6)
    # one step from pairs on the edge of the relation, worst corner and noise in the ball
    c, a = r.concrete, r.abstract
    A, B, _, G = c.matrices
    _, H, _, Ga = a.matrices
    rng = np.random.default_rng(0)
    Li = np.linalg.inv(np.linalg.cholesky(r.M).T)
    k = 200_000
    d = rng.standard_normal((k, 2))
    e = r.epsilon * (d / np.linalg.norm(d, axis=1)[:, None]) @ Li.T
    D = G - r.P @ Ga
    D_c = np.linalg.norm(np.linalg.inv(Li) @ D, 2)
    assert D_c > 0  # the noise enters the two systems differently
    w = rng.standard_normal((k, 2))
    w *= np.minimum(1, np.sqrt(chi2.isf(0.01, 1)) / np.linalg.norm(w, axis=1))[:, None]
    u = rng.uniform(-0.5, 0.5, (k, 1))
    beta = rng.choice([-0.05, 0.05], (k, 1))
    new = e @ (A + B @ r.K + G @ r.F).T + w @ D.T + u @ (B @ r.R - r.P @ H).T - beta @ r.P.T
    size = np.linalg.norm(new @ np.linalg.inv(Li).T, axis=1)
    assert 0.8 * r.epsilon < size.max() <= r.epsilon * (1 + 1e-9)
    assert np.abs(e @ r.K.T).max() <= r.feedback[0] * (1 + 1e-9)
    assert np.abs(e[:, 0]).max() <= r.epsilon * (1 + 1e-9)  # the output error


@pytest.mark.parametrize("which", ["car", "reduced"])
@pytest.mark.parametrize("change", ["none", "F", "delta", "epsilon"])
def test_random_steps_keep_the_relation(which, change, reduced):
    """The falsifier plays the joint law: it finds nothing, unless the numbers are made better
    than they are (a stronger pull than the one delta was computed for, no failure probability,
    a smaller error)."""
    r = _hand(F=-0.6) if which == "car" else reduced
    changes = {
        "none": {},
        "F": {"F": 4 * r.F},
        "delta": {"delta_coupling": 0.0, "delta_noise": 0.0},
        "epsilon": {"epsilon": (0.75 if which == "car" else 0.3) * r.epsilon},
    }
    x_a = np.linspace(-9, 9, 6) if which == "car" else np.linspace(-2, 2, 6)
    report = core.check_relation(
        dataclasses.replace(r, **changes[change]).as_abstraction([-0.5, 0.0, 0.5]),
        states=x_a[:, None] @ r.P.T,
        successors=3000,
        abstract_inputs=1,
        rng=np.random.default_rng(0),
    )
    assert report.refuted == (change != "none")


# ------------------------------------------------------------------ the finite model


def test_finite_model_of_the_car():
    r = _hand(F=-0.6, n=[40])
    r = dataclasses.replace(r, K=np.array([[0.1]]), feedback=np.array([0.02]))
    a = r.as_abstraction([-1.0, 0.0, 0.99, 0.98])
    model = a.abstract.stochastic_transitions()
    assert (model.n_states, model.n_inputs) == (41, 4)
    # inputs that K e could push out of [-1, 1] are left out; the outside has none
    np.testing.assert_array_equal(
        model.enabled_mask[:40], np.tile([False, True, False, True], (40, 1))
    )
    assert not model.enabled_mask[40].any()
    x = r.cells.centers()[7] if hasattr(r.cells, "centers") else np.array([-10 + 0.5 * 7.5])
    row = np.array([model.mean(np.eye(41)[q], False, np.array([7 * 4 + 1]))[0] for q in range(41)])
    edges = np.linspace(-10, 10, 41)
    want = np.diff(norm.cdf(edges - 0.9 * float(np.ravel(x)[0])))
    np.testing.assert_allclose(row[:40], want, atol=1e-12)
    assert row.sum() == pytest.approx(1, abs=1e-12)
    # small landing probabilities can go to the outside
    small = r.as_abstraction([0.0], drop=1e-3).abstract.stochastic_transitions()
    assert (
        small.table()[1].size
        < r.as_abstraction([0.0]).abstract.stochastic_transitions().table()[1].size
    )
    np.testing.assert_allclose(small.mean(np.ones(41), False, np.arange(40)), 1, atol=1e-12)


def test_probabilities_of_cells_in_two_dimensions():
    """Products over the axes, on a grid with unequal cells, against the probability of each
    box."""
    X = ddma.RectangularPartition([[-2.0, -1, 0.5, 4, 10], [-8.0, 0, 1, 5]])
    r = compensated_relation(_car(CAR2), cells=X, F=np.zeros((2, 2)), M=np.eye(2),
                             K=np.zeros((2, 2)), R=np.eye(2))  # fmt: skip
    model = r.as_abstraction([[0.0, 1.0], [-1.0, 0.5]]).abstract.stochastic_transitions()
    lo, hi = X.cell_boxes(np.arange(12))
    for q in range(12):
        for p, u in enumerate(([0.0, 1.0], [-1.0, 0.5])):
            want = CAR2.system.landing_probability(0.5 * (lo + hi)[q], u, (lo, hi))
            got = [model.mean(np.eye(13)[k], False, np.array([2 * q + p]))[0] for k in range(13)]
            np.testing.assert_allclose(got, np.append(want, 1 - want.sum()), atol=1e-14)


def test_dropped_probabilities_keep_the_lower_bound_valid():
    r = _hand(F=-0.6, n=[60])
    goal = dict(target=CAR.spec.sets["target"], avoid=CAR.spec.sets["avoid"])
    exact = robust_bounds(r.as_abstraction([-1, 0, 1]), 10, **goal)
    rough = r.as_abstraction([-1, 0, 1], drop=1e-3)
    assert not core.check_relation(rough, states=[[-3.0], [2.0]], successors=3000,
                                   rng=np.random.default_rng(0)).refuted  # fmt: skip
    rough = robust_bounds(rough, 10, **goal)
    assert np.all(rough.lower <= exact.lower + 1e-12)
    assert np.all(rough.upper >= exact.upper - 1e-12)


# ------------------------------------------------------------------ bounds


def test_robust_recursion_against_a_direct_one():
    """Lower and upper bounds against loops written out for a small grid."""
    r = _hand(F=-0.6, n=[20])
    a = r.as_abstraction([-1.0, 1.0])
    T, A = core.Box([2.3], [7.7]), core.Box([-20.0], [-6.4])
    got = robust_bounds(a, 3, target=T, avoid=A)
    c = np.linspace(-9.5, 9.5, 20)
    kernel = np.array([[np.diff(norm.cdf(np.linspace(-10, 10, 21) - 0.9 * x - 0.5 * u))
                        for u in (-1, 1)] for x in c])  # fmt: skip
    e, d = r.epsilon, r.delta

    def low(x, k):
        if x - e <= -6.4:
            return 0.0
        if 2.3 <= x - e and x + e <= 7.7:
            return 1.0
        return 0.0 if k == 0 else max(0.0, max(p @ low_all[k - 1] for p in kernel[c == x][0]) - d)

    def high(x, k):
        if x + e <= -6.4:
            return 0.0
        if x + e >= 2.3 and x - e <= 7.7:
            return 1.0
        if k == 0:
            return 0.0
        return min(1.0, max(p @ high_all[k - 1] + 1 - p.sum() for p in kernel[c == x][0]) + d)

    low_all, high_all = [], []
    for k in range(4):
        low_all.append(np.array([low(x, k) for x in c]))
        high_all.append(np.array([high(x, k) for x in c]))
    np.testing.assert_allclose(got.lower[:20], low_all[3], atol=1e-12)
    np.testing.assert_allclose(got.upper[:20], high_all[3], atol=1e-12)
    assert (got.lower[20], got.upper[20]) == (0.0, 1.0)  # nothing is known outside


def test_bounds_pay_delta_only_until_the_goal_is_decided():
    r = _hand(F=-0.9)
    a = r.as_abstraction([-1, 0, 1])
    goal = dict(target=CAR.spec.sets["target"], avoid=CAR.spec.sets["avoid"])
    sharp = robust_bounds(a, 40, **goal)
    # delta taken off for all steps at the end
    free = robust_bounds(dataclasses.replace(r, delta_coupling=0.0).as_abstraction([-1, 0, 1]), 40,
                         **goal)  # fmt: skip
    gap = 1 - (1 - r.delta) ** 40
    assert sharp.at([-0.45])[0] > free.at([-0.45])[0] - gap + 0.15
    # the plain function would count leaving the grid as a certain failure in its upper bound
    with pytest.raises(ValueError, match="robust_bounds"):
        core.probability_bounds(a, 40, **goal)
    # points of Fig. 1, read off to about 0.02
    for x, value in ((-9.95, 0.34), (4.6, 0.79)):
        assert sharp.at([x])[0] == pytest.approx(value, abs=0.02)
    # safety for N steps from the middle loses at most N delta
    safe = robust_bounds(a, 5, safe=core.Box([-9.0], [9.0]))
    assert 1 - 5 * r.delta - 1e-3 < safe.at([0.0])[0] <= 1 - 5 * r.delta + 1e-9


def test_masks_never_decide_the_state_for_the_outside():
    """A mask says nothing about the outside, which is related to every concrete state: the
    lower bound does not count it and the upper one does."""
    r = dataclasses.replace(_hand(F=-0.6, n=[40]), delta_coupling=0.0)  # only the masks count
    a = r.as_abstraction([-1, 0, 1])
    centers = np.linspace(-9.75, 9.75, 40)
    target = np.append(np.abs(centers) < 1, False)
    safe = np.append(np.abs(centers) < 10, False)  # the whole grid
    out = []
    for t, s in ((False, False), (False, True), (True, False), (True, True)):
        target[40], safe[40] = t, s
        out.append(core.probability_bounds(a, 10, target=target.copy(), safe=safe.copy()))
    for b in out[1:]:  # whatever the mask says about it
        np.testing.assert_array_equal(b.lower, out[0].lower)
        np.testing.assert_array_equal(b.upper, out[0].upper)
    assert out[0].upper[40] == 1 and out[0].lower[40] == 0
    model = a.abstract.stochastic_transitions()
    target[40] = safe[40] = False
    before = model.reach_avoid_probability(target, ~safe, 10).upper  # leaving = failing
    assert np.any(out[0].upper[:40] > before[:40] + 0.01)


@pytest.mark.parametrize("steps", [1, 2, 10, None])
def test_staying_safe_outside_of_the_grid_is_possible(steps):
    """Every state is safe, so the probability is 1. The outside has no input; leaving the grid
    counted as a failure in the upper number."""
    r = dataclasses.replace(_hand(F=0.0, n=[40]), delta_coupling=0.0)
    b = core.probability_bounds(r.as_abstraction([-1, 0, 1]), steps, safe=np.ones(41, bool))
    np.testing.assert_allclose(b.upper, 1, atol=1e-12)
    assert b.lower[40] == 0
    assert "success in upper" in b.guarantee.claim.conditions
    assert "has failed" not in b.guarantee.claim.conditions
    none = core.probability_bounds(r.as_abstraction([-1, 0, 1]), steps, safe=np.zeros(41, bool))
    np.testing.assert_allclose(none.upper[40], 1)  # some of its states may be safe
    assert not none.upper[:40].any() and not none.lower.any()


def test_known_first_states():
    a = _hand(F=-0.6, n=[100]).as_abstraction([-1, 0, 1])
    b = robust_bounds(a, 10, target=CAR.spec.sets["target"], avoid=CAR.spec.sets["avoid"])
    assert b.at([4.8]) == (1.0, 1.0) and b.at([9.0]) == (0.0, 0.0)
    assert b.at([-50.0]) == (0.0, 1.0)  # related to no cell
    low, high = b.at(np.array([[4.8], [0.0]]))
    assert low[0] == 1.0 and 0 < low[1] <= high[1] < 1
    still = robust_bounds(a, 0, safe=core.Box([-1.0], [1.0]))
    assert still.at([0.9]) == (1.0, 1.0) and still.at([1.1]) == (0.0, 0.0)


@pytest.mark.parametrize("which", ["car", "reduced"])
def test_controller_keeps_its_promise(which, reduced):
    rng = np.random.default_rng(3)
    if which == "car":
        r = _hand(F=-0.9)
        T, A = CAR.spec.sets["target"], CAR.spec.sets["avoid"]
        a, x0, N = r.as_abstraction([-1, 0, 1]), np.array([1.0]), 10
        b = robust_bounds(a, N, target=T, avoid=A, recovery=lambda x, t: [0.0])
        low_, high_ = (T.lo[0], T.hi[0])
    else:
        r = reduced
        a, x0, N = r.as_abstraction([-0.5, -0.25, 0, 0.25, 0.5]), r.P @ [0.3], 6
        b = robust_bounds(a, N, safe=core.Box([-1.0], [1.0]), recovery=lambda x, t: [0.0])
        low_, high_ = -1.0, 1.0
    runs, ok = 1500, 0
    for _ in range(runs):
        xs, _, us = b.controller.closed_loop(x0, rng)
        y = np.asarray(xs)[:, 0]
        assert np.all(np.abs(us) <= r.concrete.nominal.input_space.hi + 1e-9)
        inside = (y >= low_) & (y <= high_)
        if which == "car":
            hit = np.argmax(inside) if inside.any() else len(y)
            ok += inside.any() and not np.any((y[:hit] >= 6.25) & (y[:hit] <= 10))
        else:
            ok += inside.all()
    low, high = b.at(x0)
    slack = 4 * np.sqrt(0.25 / runs)
    assert 0.2 < low <= high
    assert low - slack <= ok / runs <= high + slack


# ------------------------------------------------------------------ errors


def test_wrong_calls():
    car, X = _car(CAR), _cells(CAR)
    given = dict(K=np.zeros((1, 1)), R=np.eye(1), M=np.eye(1))
    with pytest.raises(ValueError, match="either delta or the compensator"):
        compensated_relation(car, cells=X)
    with pytest.raises(ValueError, match="unlimited inputs"):
        compensated_relation(car, delta=0.1)
    with pytest.raises(TypeError, match="RectangularPartition"):
        compensated_relation(car, cells=5, delta=0.1)
    with pytest.raises(ValueError, match="does not contract"):
        compensated_relation(car, cells=X, F=np.array([[0.2]]), **given)
    with pytest.raises(ValueError, match="positive definite"):
        compensated_relation(car, cells=X, F=np.zeros((1, 1)), **{**given, "M": -np.eye(1)})
    with pytest.raises(ValueError, match="needs F, K and R"):
        compensated_relation(car, cells=X, delta=0.1, M=np.eye(1))
    with pytest.raises(ValueError, match="search of K"):
        compensated_relation(car, cells=X, F=np.zeros((1, 1)), feedback_limit=1.0, **given)
    c, a = _two_states()
    with pytest.raises(ValueError, match="delta_noise"):
        compensated_relation(c, a, delta=0.1)
    r = _hand()
    with pytest.raises(ValueError, match="give inputs"):
        r.as_abstraction()
    with pytest.raises(ValueError, match="outside the input set"):
        r.as_abstraction([2.0])
    with pytest.raises(ValueError, match="drop"):
        r.as_abstraction([0.0], drop=1.0)
    small = _hand(n=[10]).as_abstraction([0.0])
    with pytest.raises(ValueError, match="give safe, or target"):
        robust_bounds(small, 3, avoid=core.Box([0.0], [1.0]))
    with pytest.raises(ValueError, match="non-negative"):
        robust_bounds(small, -1, safe=core.Box([0.0], [1.0]))


def test_without_a_grid():
    """Two continuous systems: the model of the smaller one goes to core.probability_bounds."""
    pytest.importorskip("cvxpy")
    c, a = _two_states()
    r = compensated_relation(c, a, delta=0.0, delta_noise=0.01)
    A = r.as_abstraction()
    grid = ddma.RectangularPartition.uniform([-3.0], [3.0], [60])
    model = core.interval_abstraction(
        a.system, grid, core.FinitePointPartition([[-0.2], [0.0], [0.2]])
    )
    b = core.probability_bounds(A, 4, safe=core.Box([-1.5], [1.5]), model=model)
    low, high = b.at(np.zeros(2))
    assert 0.8 < low <= high <= 1
    with pytest.raises(ValueError, match="inputs are for a relation with a grid"):
        r.as_abstraction([0.0])
    with pytest.raises(TypeError, match="finite model"):
        robust_bounds(A, 4, safe=core.Box([-1.5], [1.5]))


def test_records_are_plain_data():
    import json

    a = _hand(n=[10]).as_abstraction([-1.0, 1.0])
    w, i = a.relation.witness.to_dict(), a.relation.interface.to_dict()
    assert json.loads(json.dumps(w))["shape"] == [10] and json.loads(json.dumps(i))["name"]
    assert "R-0127" in a.guarantees[0].results


# ------------------------------------------------------------------ cases found in review


def test_a_touched_set_counts_when_the_output_has_no_density():
    """The noise does not reach the output, so it can land on the boundary of ``avoid`` for
    sure."""
    c = LinearGaussianSystem(
        core.LinearSystem(np.zeros((2, 2)), [[0.0], [1.0]], _whole(2), core.Box([0.0], [2.0]),
                          C=[[0.0, 1.0]]),
        [[1.0], [0.0]],
    )  # fmt: skip
    r = compensated_relation(
        c, cells=ddma.RectangularPartition.uniform([-8, 0], [8, 2], [4, 4]), F=np.zeros((1, 2)),
        K=np.zeros((1, 2)), R=np.eye(1), M=np.diag([1e-12, 1.0]),
    )  # fmt: skip
    b = robust_bounds(r.as_abstraction([0.0, 1.0]), 1, target=core.Box([1.0], [1.5]),
                      avoid=core.Box([0.0], [1.0]))  # fmt: skip
    assert r.epsilon == pytest.approx(0.25)
    assert b.at([0.0, 1.75])[0] == 0.0  # the input 1 ends on y = 1, which is forbidden


def test_first_state_next_to_the_grid():
    b = robust_bounds(_hand(F=0.0).as_abstraction([0.0]), 5, safe=core.Box([-20.0], [20.0]))
    low, high = b.at([-10.3])  # 0.35 from the centre of the first cell, epsilon is 0.5
    assert 0.75 < low and high > 1 - 1e-12


def test_an_error_that_shrinks_slowly():
    pytest.importorskip("cvxpy")
    s = _system([[0.99]], [[0.5]], [[1.0]], [[1.0]], 1.0)
    X = ddma.RectangularPartition.uniform([-10.0], [10.0], [200])
    r = compensated_relation(s, cells=X, delta=0.0)
    assert r.epsilon == pytest.approx(0.05 / 0.01, rel=1e-3)


@pytest.mark.parametrize("seed", range(4))
def test_equal_noise_in_other_coordinates(seed):
    """G and P G_a then differ by rounding, which needs no delta_noise."""
    pytest.importorskip("cvxpy")
    rng = np.random.default_rng(seed)
    A, G = rng.uniform(-0.5, 0.5, (2, 2)), rng.normal(size=(2, 2))
    c = _system(A, np.eye(2), [[1.0, 0.0]], G)
    small, T = decoupled(_system(A, np.eye(2), [[1.0, 0.0]], G, 1.0))
    r = compensated_relation(c, small, P=np.linalg.inv(T), Q=np.zeros((2, 2)), delta=0.01)
    assert r.delta_noise == 0.0 and r.epsilon < 1e-3


def test_feedback_limit_that_fills_the_room():
    pytest.importorskip("cvxpy")
    c, a = _two_states()
    c = _system(*c.matrices, bound=0.53)
    X = ddma.RectangularPartition.uniform([-3.0], [3.0], [60])
    r = compensated_relation(c, a, cells=X, delta=0.02, delta_noise=0.01, feedback_limit=0.03)
    assert r.feedback[0] <= 0.03
    model = r.as_abstraction([-0.5, 0.0, 0.5]).abstract.stochastic_transitions()
    assert model.enabled_mask[:60].all()


def test_terms_in_very_different_units():
    """A small input or noise next to a large one is not taken for rounding."""
    M = dict(F=np.zeros((1, 1)), K=np.zeros((2, 1)), R=np.eye(2), M=np.eye(1))
    one = core.LinearSystem([[0.5]], [[1e3, 1e-9]], _whole(1), _whole(2), C=[[1.0]])
    box = core.Box([-1.0, -1e9], [1.0, 1e9])
    two = core.LinearSystem([[0.5]], [[1e3, 0.0]], _whole(1), box, C=[[1.0]])
    r = compensated_relation(LinearGaussianSystem(one, [[1.0]]), LinearGaussianSystem(two, [[1.0]]),
                             P=np.eye(1), Q=np.zeros((2, 1)), **M)  # fmt: skip
    assert r.epsilon == pytest.approx(2.0, rel=1e-3)
    A, C = 0.5 * np.eye(2), [[0.0, 1.0]]
    c = _system(A, np.eye(2), C, np.diag([1e5, 1e-7]))
    a = _system(A, np.eye(2), C, np.diag([1e5, -1e-7]), 1.0)
    with pytest.raises(ValueError, match="delta_noise"):
        compensated_relation(c, a, P=np.eye(2), Q=np.zeros((2, 2)), delta=0.0)


def test_gain_r_with_inputs_in_different_units():
    """R = diag(10/3, 1e-5 / 0.3) makes the abstract input disappear from the error."""
    pytest.importorskip("cvxpy")
    A = np.diag([0.9, 0.8])
    c = _system(A, np.diag([0.3, 0.3e5]), np.eye(2), np.eye(2), 100.0)
    a = _system(A, np.eye(2), np.eye(2), np.eye(2), 1.0)
    X = ddma.RectangularPartition.uniform([-5, -5], [5, 5], [100, 100])
    r = compensated_relation(c, a, cells=X, delta=0.0, K=np.zeros((2, 2)))
    np.testing.assert_allclose(r.R, np.diag([10 / 3, 1e-4 / 3]), rtol=1e-12, atol=1e-18)
    assert r.epsilon < 0.578


def test_nearly_no_noise_counts_as_none():
    s = _system([[0.0]], [[1.0]], [[1.0]], [[1e-12]], 2.0)
    r = compensated_relation(s, cells=ddma.RectangularPartition.uniform([0.0], [2.0], [4]),
                             F=np.zeros((1, 1)), K=np.zeros((1, 1)), R=np.eye(1),
                             M=np.eye(1))  # fmt: skip
    b = robust_bounds(r.as_abstraction([1.25]), 1, target=core.Box([1.0], [1.5]),
                      avoid=core.Box([-1.0], [1.0 + 1e-10]))  # fmt: skip
    assert b.at([1.75])[0] == 0.0


def test_a_small_remainder_of_large_terms_is_kept():
    """B R - P B_a = 1e-5, from terms of size 1e6."""
    c = _system([[0.5]], [[1e6, -1e6]], [[1.0]], [[1.0]])
    a = _system([[0.5]], [[1.0]], [[1.0]], [[1.0]], 100.0)
    R = np.array([[1.0], [1.0 - 1e-6 - 1e-11]])
    r = compensated_relation(c, a, P=np.eye(1), Q=np.zeros((2, 1)), F=np.zeros((1, 1)),
                             K=np.zeros((2, 1)), R=R, M=np.eye(1))  # fmt: skip
    assert r.epsilon == pytest.approx(2e-3, rel=1e-3)


def test_exact_r_with_states_in_different_units():
    pytest.importorskip("cvxpy")
    rows = np.array([[1.0], [1e6]])
    B = rows * [[1.0, 0.3], [0.2, -0.7]]
    Ba = rows * [[0.5], [0.4]]
    A = np.diag([0.5, 0.4])
    c = _system(A, B, np.diag([1, 1e-6]), rows * np.eye(2))
    a = _system(A, Ba, np.diag([1, 1e-6]), rows * np.eye(2))  # unlimited inputs
    r = compensated_relation(c, a, P=np.eye(2), Q=np.zeros((2, 2)), F=np.zeros((2, 2)),
                             K=np.zeros((2, 2)), M=np.diag([1, 1e-12]))  # fmt: skip
    np.testing.assert_allclose(B @ r.R, Ba, rtol=1e-12)
    assert r.epsilon == 0.0


def test_exact_r_when_the_smaller_system_has_other_coordinates():
    pytest.importorskip("cvxpy")
    A, B, G = np.diag([0.5, 0.4]), np.array([[1.0], [1e-4]]), np.diag([1, 1e-4])
    T, C = np.array([[1.1, 1.8], [-2.6, -0.1]]), np.array([[1.0, 0.0]])
    Ti = np.linalg.inv(T)
    r = compensated_relation(_system(A, B, C, G), _system(T @ A @ Ti, T @ B, C @ Ti, T @ G),
                             P=Ti, Q=np.zeros((1, 2)), K=np.zeros((1, 2)), delta=0.0)  # fmt: skip
    np.testing.assert_allclose(r.R, [[1.0]], rtol=1e-9)
    assert r.epsilon < 1e-3
