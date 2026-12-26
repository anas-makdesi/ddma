"""Relations with a failure probability, errors on a probability, bounded noise (R-0096)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from test_core_random_abstraction import GRID, INPUTS, SAFE, _system, _with_model

import ddma
from ddma import core

KIND = "stochastic_simulation"
FINE = ddma.RectangularPartition.uniform([-2.0], [2.0], [200])


@pytest.fixture(scope="module")
def built():
    return core.markov_abstraction(_system(False), FINE, INPUTS)


def test_representative_chain_and_its_delta(built):
    delta = built.relation.precision.delta
    assert 0 < delta < 0.05
    rng = np.random.default_rng(0)
    corner = FINE.cell_boxes([57])[0]
    assert not core.check_relation(built, rng=rng, states=np.vstack([corner, [[0.5]]])).refuted
    assert not core.check_relation(built, rng=rng, n=50).refuted
    # the exact distance between neighbouring means is close to the bound
    from math import erf, sqrt

    exact = erf(0.9 * 0.01 / 0.3 / (2 * sqrt(2)))
    assert exact <= delta < 1.02 * exact  # one theta for both sides (R-0285, item 2)
    # half of it is too small
    small = _with_model(built, built.abstract.model, precision=core.Precision(0.0, 0.4 * exact))
    rep = core.check_relation(small, rng=rng, states=corner)
    assert rep.refuted and rep.n_violations["distribution"] > 0


def test_side_conditions(built):
    model = built.abstract.model
    for change, why in [
        ({"left": "concrete"}, "on the left"),
        ({"two_sided": True}, "one-sided"),
        ({"precision": core.Precision(0.1, 0.1)}, "epsilon = 0"),
    ]:
        with pytest.raises(core.RelationError, match=why):
            _with_model(built, model, **change)
    sets = core.interval_abstraction(_system(False), GRID, INPUTS)
    with pytest.raises(core.RelationError, match="one distribution"):
        _with_model(sets, sets.abstract.model, kind=KIND)
    disturbed = core.interval_abstraction(_system(True), GRID, INPUTS)
    one = core.markov_abstraction(_system(False), GRID, INPUTS).abstract.model
    with pytest.raises(core.RelationError, match="worst-case disturbance"):
        _with_model(disturbed, one, kind=KIND)
    with pytest.raises(ValueError, match="disturbance"):
        core.markov_abstraction(_system(True), GRID, INPUTS)


def test_bounds_from_the_chain_contain_those_from_intervals(built):
    b = core.probability_bounds(built, 5, safe=SAFE)
    tight = core.probability_bounds(core.interval_abstraction(_system(False), FINE, INPUTS), 5,
                                    safe=SAFE)  # fmt: skip
    q = slice(55, 145)
    gap = 1 - (1 - built.relation.precision.delta) ** 5
    assert np.all(b.lower <= tight.upper + 1e-12) and np.all(b.upper >= tight.lower - 1e-12)
    assert np.all(b.upper[q] - b.lower[q] <= 2 * gap + 1e-12)
    assert "has failed" in b.guarantee.claim.conditions
    assert core.refine(b, built) is b.controller


def test_smallest_delta_bounds_the_change_of_every_value():
    rng = np.random.default_rng(3)
    for _ in range(20):
        P = rng.dirichlet(np.ones(4), (4, 2))
        Q = 0.9 * P + 0.1 * rng.dirichlet(np.ones(4), (4, 2))
        Q = Q[:, ::-1]  # the inputs have other names
        a, c = core.MarkovTransitions.from_dense(P), core.MarkovTransitions.from_dense(Q)
        delta, answers = core.smallest_delta(a, c)
        assert delta <= 0.1 + 1e-12
        S = np.array([1, 1, 1, 0], bool)
        V = a.safety_probability(S, 3)
        policy = np.where(V.policy >= 0, answers[np.arange(4), np.arange(4), V.policy], -1)
        got = c.safety_probability(S, 3, policy=policy).lower
        assert np.all(got >= V.lower - (1 - (1 - delta) ** 3) - 1e-12)


def test_smallest_delta_is_the_smallest():
    P = np.zeros((2, 1, 2))
    P[:, 0] = [0.6, 0.4]
    Q = np.zeros((3, 2, 3))
    Q[:, 0] = [0.2, 0.2, 0.6]
    Q[:, 1] = [0.5, 0, 0.5]
    related = np.array([[1, 1, 0], [0, 0, 1]], bool)
    a, c = core.MarkovTransitions.from_dense(P), core.MarkovTransitions.from_dense(Q)
    delta, answers = core.smallest_delta(a, c, related)
    assert delta == pytest.approx(0.1) and answers[0, 0, 0] == 1 and answers[0, 2, 0] == -1
    # no input at all on the concrete side
    Q[0] = 0
    delta, _ = core.smallest_delta(a, core.MarkovTransitions.from_dense(Q), related)
    assert delta == 1
    with pytest.raises(TypeError, match="one distribution"):
        core.smallest_delta(a, core.IntervalTransitions.from_dense(P, P))


def _chain(P, points, match, precision, concrete=None):
    model = core.MarkovTransitions.from_dense(P)
    space = core.Box([0.0], [10.0])
    abstract = core.FiniteStochasticSystem(
        model, output_space=space, output_map=core.PointOutput(points)
    )
    concrete = abstract if concrete is None else concrete

    class Same:
        name = "same_number"

        def abstract_state(self, x):
            return int(np.ravel(x)[0])

        def contains(self, x, q):
            return int(np.ravel(x)[0]) == int(q)

        def to_dict(self):
            return {"type": "witness", "name": self.name}

    r = core.Relation(KIND, "abstract", match, precision, Same(), core.SameInput())
    g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("haesaert2017verification"),))
    return core.Abstraction(concrete, abstract, r, (g,), core.Method("test"))


def test_precisions_add_and_sets_shrink():
    rng = np.random.default_rng(5)
    P = [rng.dirichlet(np.ones(3), (3, 1)) for _ in range(1)]
    for _ in range(2):
        P.append(0.95 * P[-1] + 0.05 * rng.dirichlet(np.ones(3), (3, 1)))
    y = [[1.0], [2.0], [3.0]]
    d = core.Distance()
    base = _chain(P[0], y, d, core.Precision())
    inner = _chain(P[1], np.add(y, 0.1), d, core.Precision(0.11, 0.05), base.abstract)
    outer = _chain(P[2], np.add(y, 0.3), d, core.Precision(0.21, 0.05), inner.abstract)
    chain = core.compose(inner, outer)
    p = chain.relation.precision
    assert p.epsilon == pytest.approx(0.32) and p.delta == pytest.approx(0.1)
    for A in (inner, outer, chain):
        assert not core.check_relation(A, states=np.arange(3)).refuted
    wrong = _chain(P[2], np.add(y, 0.3), d, core.Precision(0.31, 1e-4), base.abstract)
    assert core.check_relation(wrong, states=np.arange(3)).refuted
    wrong = _chain(P[2], np.add(y, 0.3), d, core.Precision(0.2, 0.1), base.abstract)
    assert core.check_relation(wrong, states=np.arange(3)).n_violations["output"] == 3
    # safe outputs [0, 2.7]: abstract output 2.3 needs 2.3 + 0.32 <= 2.7
    truth = base.abstract.model.safety_probability(np.array([1, 1, 0], bool), 4)
    b = core.probability_bounds(chain, 4, safe=core.Box([0.0], [2.7]))
    assert np.all(b.lower <= truth.lower) and np.all(truth.lower <= b.upper)
    assert b.lower[2] == 0
    b = core.probability_bounds(chain, 0, safe=core.Box([0.0], [2.5]))
    assert list(b.lower) == [1, 0, 0] and list(b.upper) == [1, 1, 0]
    # a relation of another kind does not chain with it
    exact = core.interval_abstraction(_system(False), GRID, INPUTS)
    with pytest.raises((core.ChainError, ValueError)):
        core.compose(exact, outer)


# ------------------------------------------------------------------ noise cut off at a box


def test_bounded_noise_and_its_probability():
    system = _system(True)
    box = core.Box([-0.6], [0.6])
    bounded, p = core.with_bounded_noise(system, box)
    assert p == pytest.approx(0.9544997, abs=1e-6)
    assert np.allclose(bounded.disturbance.support.hi, [0.05, 0.6])
    lo, hi = bounded.successor_box([[0.0]], [[0.1]], [[0.5]], [[0.5]])
    assert np.allclose(lo, 0.5 - 0.65) and np.allclose(hi, 0.59 + 0.65)
    assert np.allclose(bounded.step([1.0], [0.5], [0.05, 0.6]), 0.9 + 0.5 + 0.65)
    assert core.Scope().check(bounded) is None and core.Scope().check(system) is not None

    # the worst-case winning set on the grid, then real runs of the random system
    cells = np.arange(40)
    T = np.zeros((40, 3, 40), bool)
    x_lo, x_hi = GRID.cell_boxes(cells)
    for k, u in enumerate(INPUTS.points):
        lo, hi = bounded.successor_box(x_lo, x_hi, np.tile(u, (40, 1)), np.tile(u, (40, 1)))
        T[:, k] = (x_hi.T >= lo) & (x_lo.T <= hi)
        T[((lo < -2) | (hi > 2)).ravel(), k] = False
    W = core.SetValuedTransitions.from_transitions(
        core.ExplicitTransitions(T.any(axis=2), np.append(0, np.cumsum(T.sum(axis=2))),
                                 np.nonzero(T)[2])
    )  # fmt: skip
    safe = np.all((x_lo >= -1.7 - 1e-9) & (x_hi <= 1.7 + 1e-9), axis=1)
    N = 6
    r = W.safety_probability(safe, N)
    start = 20
    assert r.lower[start] == 1
    g = core.Guarantee(core.SpecificationSatisfied("safety"), sources=(core.Citation("x"),))
    got = core.bounded_noise_guarantee(g, p, N)
    assert got.claim.probability == pytest.approx(p**N) and got.depends_on == (g,)
    rng, n = np.random.default_rng(0), 2000
    x = np.full((n, 1), 0.05)
    alive = np.ones(n, bool)
    for t in range(N):
        q = np.asarray(GRID.index_of(np.clip(x, -2, 2)))
        u = INPUTS.points[np.maximum(r.policy[t, q], 0)]
        x = system.sample_step(rng, x, u, 0.05 * np.sign(x))
        alive &= np.abs(x[:, 0]) <= 1.7
    ok = alive.mean()
    assert ok >= p**N - 4 * np.sqrt(0.25 / n)


def test_bounded_noise_refuses_what_it_cannot_say():
    with pytest.raises(ValueError, match="bounded"):
        core.with_bounded_noise(_system(), core.Box([-np.inf], [1.0]))
    with pytest.raises(TypeError, match="box probabilities"):
        core.with_bounded_noise(_system(law=core.SampledNoise(np.zeros((5, 1)))), SAFE)
    g = core.Guarantee(core.ReachSetInclusion(), sources=(core.Citation("x"),))
    with pytest.raises(TypeError, match="specification"):
        core.bounded_noise_guarantee(g, 0.9, 3)
    g = core.Guarantee(core.SpecificationSatisfied("safety"), sources=(core.Citation("x"),))
    with pytest.raises(ValueError, match="time limit"):
        core.bounded_noise_guarantee(g, 0.9, np.inf)


# ------------------------------------------------------------------ error on a probability


def test_lipschitz_error_holds_and_a_small_constant_is_refuted():
    std = 0.3
    nominal = core.LinearSystem([[0.9]], [[0.0]], core.Box([-1.0], [1.0]), core.Box([0], [0]))
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(std=[std]))
    X = ddma.RectangularPartition.uniform([-1.0], [1.0], [400])
    h = 0.9 / (std**2 * np.sqrt(2 * np.pi * np.e))  # largest slope of the density in x
    error, g = core.lipschitz_error(X, 3, h)
    assert error == pytest.approx(3 * h * 2.0 * 0.005) and g.claim.value == error
    assert g.sources[0].location == "Thm. 3.2"
    assert core.lipschitz_error(X, 3, np.full(400, h))[1].sources[0].location == "Thm. 3.6"
    slope = core.density_slope(system, X, np.random.default_rng(0))
    assert 0.9 * h < slope <= h * (1 + 1e-6)
    # the chain with one representative per cell against intervals on the same grid
    U = core.FinitePointPartition([[0.0]])
    chain = core.markov_abstraction(system, X, U).abstract.model
    safe = np.append(np.ones(400, bool), False)
    p = chain.safety_probability(safe, 3).lower
    b = core.probability_bounds(core.interval_abstraction(system, X, U), 3, safe=safe)
    assert np.all(b.upper[:-1] - p[:-1] <= error) and np.all(p[:-1] - b.lower[:-1] <= error)
    for bad in (-1.0, np.nan, np.ones(3)):
        with pytest.raises(ValueError, match="lipschitz"):
            core.lipschitz_error(X, 3, bad)


def _largest_distance(law, lower, upper):
    """The largest total variation distance to a distribution between the bounds: each outcome
    either falls or rises, and the mass that moves is what both sides allow."""
    fall, rise, best = law - lower, upper - law, 0.0
    for falls in itertools.product((False, True), repeat=law.size):
        falls = np.array(falls)
        best = max(best, min(fall[falls].sum(), rise[~falls].sum()))
    return best


def test_total_variation_bound_from_ranges():
    """Never below the largest distance, above it by at most max a b / (a + b), and the smallest
    value over theta (R-0285, items 2 and 3)."""
    rng, theta, better = np.random.default_rng(2), np.linspace(0, 1, 101)[:, None], 0
    for n in (1, 2, 3, 6):
        laws = rng.dirichlet(np.full(n, 0.7), (50, 5))
        lo, hi, a = laws.min(axis=1), laws.max(axis=1), laws[:, 0]
        bound = core.total_variation_bound(a, lo, hi)
        assert bound.shape == (50,)
        for k in range(50):
            fall, rise = a[k] - lo[k], hi[k] - a[k]
            true = _largest_distance(a[k], lo[k], hi[k])
            with np.errstate(invalid="ignore"):
                room = np.nanmax(fall * rise / (fall + rise), initial=0.0)
            assert true - 1e-12 <= bound[k] <= true + room + 1e-12
            grid = np.maximum(theta * fall, (1 - theta) * rise).sum(axis=1)
            assert grid.min() - 0.02 <= bound[k] <= grid.min() + 1e-12
            better += bound[k] < min(fall.sum(), rise.sum()) - 1e-3
    assert better > 50


def test_total_variation_bound_by_hand():
    """The example of R-0285: 0.03 moves from one outcome to the other, the sums say 0.06."""
    law, d = np.array([0.8, 0.2]), 0.03
    assert core.total_variation_bound(law, law - d, law + d) == pytest.approx(0.03)
    assert core.total_variation_bound(law, law, law) == 0
    assert core.total_variation_bound(law, [0.0, 0.0], [1.0, 1.0]) == pytest.approx(0.8)
    # its landing example: x+ = 0.8 x + uniform noise, from [0, 0.25] into cells of width 0.25
    ends = np.array([[0.25, 0.25, 0.25, 0.25, 0.0], [0.05, 0.25, 0.25, 0.25, 0.20]])
    centre = np.array([0.15, 0.25, 0.25, 0.25, 0.10])
    assert core.total_variation_bound(centre, ends.min(0), ends.max(0)) == pytest.approx(0.10)
    # nothing can rise, so nothing can fall
    assert core.total_variation_bound(law, [0.0, 0.0], law) == 0


def test_error_of_the_chain_is_close_to_the_true_one():
    """x+ = 0.8 x + noise on [-1, 1]. The sums of all falls or all rises gave 0.1061 and 0.0266."""
    from math import erf, sqrt

    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.8]], [[1.0]], core.Box([-1.0], [1.0]), core.FiniteSet([[0.0]])),
        core.GaussianNoise(std=[0.3]),
    )
    for n, want in ((20, 0.0571), (80, 0.01356)):
        X = ddma.RectangularPartition.uniform([-1.0], [1.0], [n])
        chain = core.markov_abstraction(system, X, core.FinitePointPartition([[0.0]]))
        delta = chain.relation.precision.delta
        # two Gaussians whose means are half a cell apart, times 0.8
        true = erf(0.8 / n / 0.3 / (2 * sqrt(2)))
        assert delta == pytest.approx(want, abs=1e-4) and true <= delta < 1.08 * true
