"""Random modes for every method that abstracts a random system on cells (R-0284, R-0285)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.core import (
    FinitePointPartition,
    GaussianNoise,
    JumpSystem,
    ModeChances,
    ModeTransitions,
    SampledNoise,
    interval_abstraction,
    markov_abstraction,
    random_mode_abstraction,
    vector_input_abstraction,
)
from ddma.core.finite_stochastic import IntervalTransitions, MarkovTransitions
from ddma.core.random_abstraction import CellOrOutside, next_state_law
from ddma.core.random_modes import _corners
from ddma.methods.polytopic_abstraction import (
    NoisePieces,
    polytopic_abstraction,
    set_valued_abstraction,
)
from ddma.methods.product_form import product_abstraction
from ddma.methods.target_bundle_abstraction import target_bundle_abstraction
from ddma.methods.target_point_abstraction import target_point_abstraction
from ddma.methods.target_set_abstraction import (
    target_set_abstraction,
    uncertain_linear_system,
)
from ddma.methods.wasserstein_abstraction import (
    EmpiricalNoise,
    WassersteinBall,
    wasserstein_abstraction,
)
from ddma.synthesis.finite_traces import prefix_automaton, prefix_probability
from ddma.synthesis.pctl import synthesize_formula
from ddma.synthesis.random_goals import automaton_bounds

linprog = pytest.importorskip("scipy.optimize").linprog

A = (np.array([[0.8, 0.1], [0.0, 0.7]]), np.array([[0.6, 0.0], [0.2, 0.8]]))
B = (np.diag([1.0, 0.6]), np.diag([0.5, 1.0]))
C = ([0.05, 0.0], [0.0, -0.1])
LAWS = (GaussianNoise(std=[0.12, 0.15]), GaussianNoise(std=[0.25, 0.2]))
GRID = RectangularPartition.uniform([-1, -1], [1, 1], [5, 4])
UNIT, U = core.Box([-1, -1], [1, 1]), core.Box([-0.6, -0.6], [0.6, 0.6])
POINTS = np.array(list(itertools.product((-0.5, 0.0, 0.5), repeat=2)))
TRUE = np.array([[[0.8, 0.2]], [[0.3, 0.7]]])
KNOWN = MarkovTransitions.from_dense(TRUE)
SOME = IntervalTransitions.from_dense(np.maximum(TRUE - 0.1, 0), np.minimum(TRUE + 0.1, 1))


def _hot(z, b, x, u):
    """The first mode fails more often when x1 is large; the repair chance falls with x2."""
    p = 0.2 + 0.15 * x[:, 0] if z == 0 else 0.6 + 0.2 * x[:, 1]
    return np.column_stack([1 - p, p])


HOT = ModeChances(2, _hot, monotone=True)


def _mode(z, noise=None, inputs=U, disturbance=None, a=None):
    extra = {} if disturbance is None else {"E": np.eye(2), "disturbance": disturbance}
    nominal = core.LinearSystem(A[z] if a is None else a, B[z], UNIT, inputs, c=C[z], **extra)
    return core.StochasticSystem.from_nominal(nominal, noise or LAWS[z])


def _convex(z, noise):
    """The mode as the hull of two linear systems."""
    M = np.stack([A[z], A[z] + [[0.05, 0.0], [0.0, -0.05]]])
    return uncertain_linear_system(M, np.stack([B[z]] * 2), UNIT, U, noise, c=C[z])


def _system(switching=KNOWN, resets=False, noises=(None, None), **options):
    after = {(0, 1): _mode(0, GaussianNoise(std=[0.1, 0.1]), a=0.1 * np.eye(2), **options)}
    return JumpSystem(
        [_mode(z, noises[z], **options) for z in range(2)], switching,
        law=KNOWN if switching is SOME or switching is None else None,
        resets=after if resets else {},
    )  # fmt: skip


def _by_points(system, X=GRID):
    return interval_abstraction(system, X, FinitePointPartition(POINTS))


def _model(abstraction):
    return abstraction.abstract.stochastic_model()


def _true_laws(a, rng, k=40, truth=None):
    """Random states, answers and disturbances: ``(pair, law)``, the law of the next mode and cell
    from the true chances and the true landing of the modes ``truth``."""
    system, model, cells = a.concrete, _model(a), CellOrOutside(GRID)
    pairs = np.flatnonzero(model.enabled_mask)
    pairs = pairs[pairs // model.n_inputs % model.S < GRID.n_cells]
    for pair in rng.choice(pairs, k):
        q, p = divmod(int(pair), model.n_inputs)
        z, s = divmod(q, model.S)
        y = GRID.cell(s).sample(rng, 1)[0]
        x = system.state(z, y)
        u = a.relation.interface.concrete_inputs(x, q, p).sample(rng, 1)[0]
        w = None if system.disturbance is None else system.disturbance.support.sample(rng, 1)[0]
        t = system.chances(x, u)
        land = [system.landing_system(z, to) if truth is None else truth[z] for to in range(2)]
        yield (
            int(pair),
            np.concatenate(
                [t[to] * next_state_law(land[to], cells, y, u[1:], w) for to in range(2)]
            ),
        )


# ------------------------------------------------------------------ the form of the model
def _random_parts(rng, S, sizes):
    parts = []
    for n in sizes:
        p = rng.dirichlet(np.full(S, 0.5), (S, n))
        parts.append(
            IntervalTransitions.from_dense(np.maximum(p - 0.1, 0), np.minimum(p + 0.15, 1))
        )
    return parts


def _dense(model):
    """The bounds of an interval model as two arrays (pairs, S)."""
    ptr, idx, lower, upper = model.table()
    out = np.zeros((2, ptr.size - 1, model.n_states))
    out[:, np.repeat(np.arange(ptr.size - 1), np.diff(ptr)), idx] = lower, upper
    return out


def _lowest(c, lo, hi):
    sol = linprog(c, A_eq=np.ones((1, len(c))), b_eq=[1.0], bounds=np.column_stack([lo, hi]))
    return sol.fun


@pytest.mark.parametrize("seed", range(4))
def test_shared_and_factored_means_are_the_extremes(seed):
    """Against a linear program for every corner of the chances (shared) and for every next mode
    (factored); random products of distributions never lie outside."""
    rng = np.random.default_rng(seed)
    M, S = 3, 4
    parts = _random_parts(rng, S, (2, 1, 2))
    t = rng.dirichlet(np.ones(M), (M, 2, S, 1))
    lo, hi = np.maximum(t - 0.1, 0), np.minimum(t + 0.2, 1)
    on = np.ones((M, 2), bool)
    shared, factored = (
        ModeTransitions(None, parts, p, chances=(lo, hi), actions=on)
        for p in ("shared", "factored")
    )
    V = rng.random(M * S)
    W = V.reshape(M, S)
    pairs = rng.choice(np.flatnonzero(shared.enabled_mask), 15, replace=False)
    got = {
        (m, h): dict(zip(pairs, m.mean(V, highest=h, pairs=pairs)))
        for m in (shared, factored) for h in (False, True)
    }  # fmt: skip
    for pair in pairs:
        z, b, k = (int(v[0]) for v in shared.split([pair]))
        s = k // parts[z].n_inputs
        g_lo, g_hi = (v[k] for v in _dense(parts[z]))
        t_lo, t_hi = lo[z, b, s, 0], hi[z, b, s, 0]
        for sign, high in ((1, False), (-1, True)):
            corner = min(_lowest(sign * (v @ W), g_lo, g_hi) for v in _corners(t_lo, t_hi))
            each = [_lowest(sign * W[to], g_lo, g_hi) for to in range(M)]
            assert got[shared, high][pair] == pytest.approx(sign * corner)
            assert got[factored, high][pair] == pytest.approx(
                sign * _lowest(np.array(each), t_lo, t_hi)
            )
        assert got[factored, False][pair] <= got[shared, False][pair] + 1e-12
        # a random product of a distribution of the chances and one of the landing
        mix = rng.dirichlet(np.ones(len(_corners(t_lo, t_hi)))) @ np.array(_corners(t_lo, t_hi))
        mean = rng.dirichlet(np.ones(4)) @ np.array(_corners(g_lo, g_hi))[rng.integers(0, 2, 4)]
        law = np.outer(mix, mean).ravel()
        assert got[shared, False][pair] - 1e-9 <= law @ V <= got[shared, True][pair] + 1e-9
        for m in (shared, factored, shared.to_intervals()[0]):
            assert m.contains(int(pair), law)
        other = mix[:, None] * np.array(_corners(g_lo, g_hi))[[0, -1, 0]]
        assert factored.contains(int(pair), other.ravel())
        assert not shared.contains(int(pair), other.ravel())


def test_corners_of_the_chances_by_hand():
    """Three modes with chances in [0.1, 0.4], [0.2, 0.5], [0.3, 0.6]."""
    got = _corners(np.array([0.1, 0.2, 0.3]), np.array([0.4, 0.5, 0.6]))
    want = {(0.1, 0.3, 0.6), (0.2, 0.2, 0.6), (0.1, 0.5, 0.4), (0.4, 0.2, 0.4)}
    want |= {(0.2, 0.5, 0.3), (0.4, 0.3, 0.3)}
    assert {tuple(np.round(t, 9)) for t in got} == want


def test_the_shared_landing_law_counts():
    """The example of R-0284: a door in the middle, modes that want opposite sides. A step lands
    left with a chance in [0, 1]; the mode is 0 or 1 with chance 1/2; the goal is (0, left) or
    (1, right). With one landing law for both modes the chance is exactly 1/2, with one per mode it
    can be 0."""
    free = IntervalTransitions.from_dense(np.zeros((2, 1, 2)), np.ones((2, 1, 2)))
    coin = MarkovTransitions.from_dense(np.full((2, 1, 2), 0.5))
    V = np.array([1.0, 0.0, 0.0, 1.0])
    np.testing.assert_allclose(ModeTransitions(coin, [free, free], "shared").mean(V), 0.5)
    np.testing.assert_allclose(ModeTransitions(coin, [free, free]).mean(V), 0.0)


# ------------------------------------------------------------------ every method
def _pieces(system):
    image = None
    pieces = NoisePieces.from_law(system.law, core.Box([-1.2, -1.2], [1.2, 1.2]), 5)
    return dict(X=GRID, U=FinitePointPartition(POINTS), pieces=pieces, image=image)


KNOWN_LAW = {
    "interval": _by_points,
    "interval, cells of inputs": lambda s: interval_abstraction(
        s, GRID, RectangularPartition.uniform(U.lo, U.hi, [3, 2])
    ),
    "interval, free boxes": lambda s: interval_abstraction(
        s, core.AdaptiveBoxPartition(GRID), FinitePointPartition(POINTS)
    ),
    "product form": lambda s: product_abstraction(s, GRID, FinitePointPartition(POINTS)),
    "polytopic": lambda s: polytopic_abstraction(s, block=2, **_pieces(s)),
    "set valued": lambda s: set_valued_abstraction(s, **_pieces(s)),
    "target points": lambda s: target_point_abstraction(s, GRID),
    "target bundles": lambda s: target_bundle_abstraction(s, GRID),
    "target sets": lambda s: target_set_abstraction(s, GRID),
}


@pytest.mark.parametrize("switching", [KNOWN, SOME, HOT, None], ids=["known", "some", "hot", "no"])
@pytest.mark.parametrize("method", KNOWN_LAW)
def test_every_method_with_a_known_law(method, switching):
    """The true law of the next mode and cell is a distribution of the model."""
    system = _system(switching)
    if method == "target sets":
        modes = [_convex(z, LAWS[z]) for z in range(2)]
        system = JumpSystem(modes, switching, system.law)
    a = random_mode_abstraction(system, KNOWN_LAW[method])
    rng, model = np.random.default_rng(1), _model(a)
    assert model.product == ("factored" if switching is HOT else "shared")
    for pair, law in _true_laws(a, rng):
        assert model.contains(pair, law, 1e-9)
    assert not core.check_relation(a, rng=rng).refuted
    bounds = core.probability_bounds(a, 3, target=core.Box([-0.4, -0.5], [0.6, 0.5]))
    assert np.all(bounds.lower <= bounds.upper + 1e-12)
    assert bounds.lower.max() > 0.2


def test_random_modes_with_resets():
    """After a failure the state lands near the origin, by another system than that of the mode."""
    system = _system(HOT, resets=True)
    a = random_mode_abstraction(system, _by_points)
    rng, model = np.random.default_rng(2), _model(a)
    assert model.product == "factored" and set(model.resets) == {(0, 1)}
    plain = _model(random_mode_abstraction(_system(HOT), _by_points))
    outside = 0
    for pair, law in _true_laws(a, rng, 80):
        assert model.contains(pair, law, 1e-9)
        outside += not plain.contains(pair, law, 1e-9)
    assert outside > 20  # leaving the reset out would be wrong
    assert not core.check_relation(a, rng=rng).refuted
    with pytest.raises(ValueError, match="resets the landing depends|with resets"):
        random_mode_abstraction(system, _by_points, product="shared")
    parts = [_by_points(s) for s in system.systems]
    again = random_mode_abstraction(system, parts, resets={(0, 1): _by_points(system.resets[0, 1])})
    V = rng.random(model.n_states)
    np.testing.assert_array_equal(_model(again).mean(V), model.mean(V))
    with pytest.raises(ValueError, match="one abstraction for each reset"):
        random_mode_abstraction(system, parts)
    with pytest.raises(ValueError, match="same cells of inputs"):
        random_mode_abstraction(system, lambda s: target_point_abstraction(s, GRID))


@pytest.mark.parametrize("resets", [False, True])
def test_random_modes_with_a_disturbance(resets):
    """A worst-case disturbance beside the noise; leaving it out of the model would be wrong."""
    W = core.Box([-0.15, -0.1], [0.15, 0.1])
    system = _system(HOT, resets=resets, disturbance=W)
    a = random_mode_abstraction(system, _by_points)
    rng, model = np.random.default_rng(3), _model(a)
    for pair, law in _true_laws(a, rng, 80):
        assert model.contains(pair, law, 1e-9)
    assert not core.check_relation(a, rng=rng, successors=3).refuted
    b = core.probability_bounds(a, 3, target=core.Box([-0.6, -0.5], [0.6, 0.5]))
    c = core.probability_bounds(
        random_mode_abstraction(_system(HOT, resets=resets), _by_points), 3,
        target=core.Box([-0.6, -0.5], [0.6, 0.5]),
    )  # fmt: skip
    assert np.all(b.lower <= c.lower + 1e-12) and np.any(b.lower < c.lower - 0.01)


# ------------------------------------------------------------------ methods that learn the noise
SAMPLED = {
    "interval": lambda s: interval_abstraction(s, GRID, FinitePointPartition(POINTS), alpha=0.05),
    "target points": lambda s: target_point_abstraction(s, GRID, alpha=0.05),
    "target bundles": lambda s: target_bundle_abstraction(s, GRID, alpha=0.05),
    "target sets": lambda s: target_set_abstraction(s, GRID, alpha=0.05),
}


@pytest.mark.parametrize("switching", [SOME, HOT], ids=["some", "hot"])
@pytest.mark.parametrize("method", SAMPLED)
def test_every_method_with_noise_from_samples(method, switching):
    """The model holds the true law, and the confidences of the two modes add up."""
    rng = np.random.default_rng(4)
    noises = [SampledNoise(LAWS[z].sample(rng, 800)) for z in range(2)]
    make = _convex if method == "target sets" else _mode
    law = KNOWN if switching is SOME else None
    system = JumpSystem([make(z, noises[z]) for z in range(2)], switching, law)
    a = random_mode_abstraction(system, SAMPLED[method])
    for pair, true in _true_laws(a, rng, truth=[make(z, LAWS[z]) for z in range(2)]):
        assert _model(a).contains(pair, true, 1e-9)
    assert a.guarantees[0].overall_confidence() == pytest.approx(0.9)


def test_noise_near_a_nominal_law():
    """Wasserstein balls: the model holds the law for every noise in the ball of each mode."""
    rng, radius = np.random.default_rng(5), 0.05
    nominal = [LAWS[z].sample(rng, 6) for z in range(2)]
    system = _system(HOT, noises=[WassersteinBall(v, radius) for v in nominal])
    a = random_mode_abstraction(
        system, lambda s: wasserstein_abstraction(s, GRID, FinitePointPartition(POINTS))
    )
    move = np.array([radius, 0.0])
    truth = [_mode(z, EmpiricalNoise(nominal[z] + move)) for z in range(2)]
    for pair, true in _true_laws(a, rng, truth=truth):
        assert _model(a).contains(pair, true, 1e-9)


# ------------------------------------------------------------------ one law per cell (R-0285)
@pytest.mark.parametrize("resets", [False, True])
def test_chain_with_an_error_per_step(resets):
    """The chain takes the chances at the centre of the cell; the true law is never further away
    than the error, in total variation, and comes near to it."""
    system = _system(HOT, resets=resets)
    parts = {z: s for z, s in enumerate(system.systems)} | dict(system.resets)
    inputs = FinitePointPartition(POINTS)
    a = random_mode_abstraction(system, lambda s: markov_abstraction(s, GRID, inputs))
    delta = a.relation.precision.delta
    assert a.relation.kind == "stochastic_simulation"
    alone = max(
        markov_abstraction(s, GRID, inputs).relation.precision.delta for s in parts.values()
    )
    # the chances change by at most 0.15 * 0.2 (first mode) and 0.2 * 0.25 (second) from the centre
    assert alone < delta <= 1 - (1 - alone) * (1 - 0.05) + 1e-12
    model, largest = _model(a), 0.0
    assert model.one_law
    for pair, law in _true_laws(a, np.random.default_rng(6), 200):
        row = model.row(pair)
        assert row.sum() == pytest.approx(1.0)
        largest = max(largest, 0.5 * np.abs(row - law).sum())
    assert 0.3 * delta < largest <= delta
    assert not core.check_relation(a, rng=np.random.default_rng(7)).refuted


def test_a_chain_needs_known_chances():
    inputs = FinitePointPartition(POINTS)
    with pytest.raises(ValueError, match="must be known"):
        random_mode_abstraction(_system(SOME), lambda s: markov_abstraction(s, GRID, inputs))


# ------------------------------------------------------------------ input vectors (R-0284, item 4)
@pytest.mark.parametrize("switching", [KNOWN, SOME, HOT], ids=["known", "some", "hot"])
def test_input_vectors(switching):
    """Free inputs do at least as well as the listed ones, up to what the search may have missed,
    and the limit covers them."""
    system, goal = _system(switching), core.Box([-0.6, -0.5], [0.6, 0.5])
    free = random_mode_abstraction(system, lambda s: vector_input_abstraction(s, GRID))
    listed = random_mode_abstraction(system, _by_points, product="shared")
    b, c = (core.probability_bounds(m, 2, target=goal) for m in (free, listed))
    assert np.all(b.lower <= b.limit + 1e-12)
    assert np.all(c.lower <= b.limit + 1e-9)
    assert np.all(c.upper <= b.upper + 1e-9)
    if switching is KNOWN:
        assert np.all(b.lower >= c.lower - 0.01) and np.any(b.lower > c.lower + 0.005)
    model, rng = _model(free), np.random.default_rng(8)
    states = np.sort(rng.choice(np.setdiff1d(np.arange(42), [20, 41]), 12, replace=False))
    inputs = np.column_stack([np.zeros(12), POINTS[rng.integers(0, 9, 12)]])
    V = rng.random(42)
    number = [int(np.flatnonzero(np.all(POINTS == u, axis=1))[0]) for u in inputs[:, 1:]]
    pairs = states * 9 + number
    for high in (False, True):
        np.testing.assert_allclose(
            model.input_mean(V, states, inputs, high),
            _model(listed).mean(V, high, pairs), atol=1e-9,
        )  # fmt: skip
    wide = model.numbered(states, inputs)
    assert np.all(wide.mean(V) <= model.input_mean(V, states, inputs) + 1e-9)
    assert not core.check_relation(free, rng=rng).refuted
    with pytest.raises(ValueError, match="product='shared'"):
        random_mode_abstraction(
            system, lambda s: vector_input_abstraction(s, GRID), product="intervals"
        )
    with pytest.raises(NotImplementedError, match="time limit only"):
        core.probability_bounds(free, None, target=goal)


# ------------------------------------------------------------------ whole runs
@pytest.mark.parametrize("method", ["interval", "chain", "free inputs"])
def test_simulated_runs_stay_within_the_bounds(method):
    """The closed loop of the controller of the model, with chances that depend on the state and,
    where the method allows it, a reset."""
    fine = RectangularPartition.uniform([-1, -1], [1, 1], [14, 12])
    inputs = FinitePointPartition(POINTS)
    how = {
        "interval": lambda s: interval_abstraction(s, fine, inputs),
        "chain": lambda s: markov_abstraction(
            s, RectangularPartition.uniform([-1, -1], [1, 1], [30, 30]), inputs
        ),
        "free inputs": lambda s: vector_input_abstraction(
            s, RectangularPartition.uniform([-1, -1], [1, 1], [8, 8]), tol=0.01, budget=30
        ),
    }[method]
    system = _system(HOT, resets=method != "free inputs")
    goal, steps = core.Box([-0.5, -0.5], [0.5, 0.5]), 2
    b = core.probability_bounds(random_mode_abstraction(system, how), steps, target=goal)
    rng, runs, hits = np.random.default_rng(9), 800, 0
    start = system.state(0, [-0.9, 0.8])
    for _ in range(runs):
        xs, _ = b.controller.closed_loop(start, rng)
        hits += any(bool(goal.contains(x[1:])) for x in xs)
    low, high = b.at(start)
    slack = 3 * np.sqrt(0.25 / runs)
    assert low > 0.2 and low - slack < hits / runs < high + slack


# ------------------------------------------------------------------ sets, goals and refusals
def test_sets_that_name_a_mode():
    a = random_mode_abstraction(_system(HOT), _by_points)
    witness, box = a.relation.witness, core.Box([-0.61, -0.51], [0.21, 0.51])
    lo, hi = GRID.cell_boxes(np.arange(20))
    cells = np.all((lo >= box.lo - 1e-9) & (hi <= box.hi + 1e-9), axis=1)
    assert cells.sum() == 4
    inside, meeting = witness.set_masks(box)
    np.testing.assert_array_equal(inside, witness.lift(cells))
    one = core.ProductSet((core.FiniteSet([[0.0]]), box))
    np.testing.assert_array_equal(witness.set_masks(one)[0], witness.lift(cells, [0]))
    other = core.ProductSet((core.FiniteSet([[1.0]]), core.Box([-3, -3], [3, 3])))
    both = witness.set_masks(core.UnionSet([one, other]))
    every = witness.lift(np.ones(20, bool), [1])
    np.testing.assert_array_equal(both[0], witness.lift(cells, [0]) | every)
    assert both[1][41] and not both[1][20]  # the box in the second mode leaves the grid
    b = core.probability_bounds(a, 3, target=one)
    c = core.probability_bounds(a, 3, target=witness.lift(cells, [0]))
    np.testing.assert_array_equal(b.lower, c.lower)
    assert np.all(core.probability_bounds(a, 3, target=box).lower >= b.lower)
    f = synthesize_formula(a, "P>=0.5 [ !bad U<=3 goal ]", {"goal": one, "bad": other})
    assert f is not None
    with pytest.raises(TypeError, match="a set of x"):
        witness.set_masks(core.Box([0, 0, 0], [1, 1, 1]))


def test_goals_without_a_time_limit():
    """``product="intervals"``: written out, looser, and good for goals without a time limit."""
    system, goal = _system(HOT, resets=True), core.Box([-0.6, -0.5], [0.6, 0.5])
    kept, plain = (
        random_mode_abstraction(system, _by_points, product=p) for p in (None, "intervals")
    )
    for pair, law in _true_laws(kept, np.random.default_rng(11)):
        assert _model(plain).contains(pair, law, 1e-9)
    b, c = (core.probability_bounds(m, 3, target=goal) for m in (kept, plain))
    assert np.all(c.lower <= b.lower + 1e-9) and np.all(b.upper <= c.upper + 1e-9)
    ever = core.probability_bounds(plain, None, target=goal)
    assert np.all(ever.lower >= c.lower - 1e-6) and np.all(ever.lower <= ever.upper + 1e-9)
    with pytest.raises(NotImplementedError):
        core.probability_bounds(kept, None, target=goal)


def test_temporal_goal():
    """First warm, then the goal, at some time: the solver for goals that finitely many steps settle
    works on the product; the one for all goals needs ``product="intervals"``."""
    a = random_mode_abstraction(_system(HOT), _by_points)
    sets = {"goal": core.Box([-0.6, -0.5], [0.6, 0.5]), "warm": core.Box([0.2, -1], [1, 1])}
    b = automaton_bounds(
        a, prefix_automaton("F (warm & F goal)"), sets, solve=prefix_probability
    )  # fmt: skip
    assert np.all(b.lower <= b.upper + 1e-12) and b.lower.max() > 0.2


def test_chances_over_a_cell():
    """The fan of the guide: 1 % at 20 degrees and 6 % at 30."""

    def fan(z, b, x, u):
        fails = np.clip(0.01 + 0.005 * (x[:, 0] - 20), 0, 1)
        p = fails if z == 0 else np.full(len(x), 0.7)
        return np.column_stack([1 - p, p])

    m = ModeChances(2, fan, monotone=True)
    lo, hi = m.over(0, 0, [[20.0], [24.0]], [[22.0], [30.0]], [[0.0]] * 2, [[0.0]] * 2)
    np.testing.assert_allclose(lo, [[0.98, 0.01], [0.94, 0.03]])
    np.testing.assert_allclose(hi, [[0.99, 0.02], [0.97, 0.06]])
    given = ModeChances(2, bounds=lambda z, b, *box: (lo, hi))
    np.testing.assert_array_equal(given.over(0, 0, *([[[0.0]] * 2] * 4))[0], lo)
    with pytest.raises(TypeError, match="only bounds"):
        given.at(0, 0, [[20.0]], [[0.0]])
    with pytest.raises(TypeError, match="nothing bounds them"):
        ModeChances(2, fan).over(0, 0, [[20.0]], [[21.0]], [[0.0]], [[0.0]])


def test_chances_that_depend_on_the_input():
    """A motor that fails more often at full power. The bounds hold per cell of inputs, and over all
    inputs when the inputs are not cells."""

    def power(z, b, x, u):
        p = 0.1 + 0.5 * u[:, 0] ** 2 if z == 0 else np.full(len(u), 0.6)
        return np.column_stack([1 - p, p])

    def bounds(z, b, x_lo, x_hi, u_lo, u_hi):
        far = np.maximum(np.abs(u_lo[:, 0]), np.abs(u_hi[:, 0]))
        near = np.where(u_lo[:, 0] * u_hi[:, 0] <= 0, 0, np.minimum(abs(u_lo), abs(u_hi))[:, 0])
        if z == 1:
            p, q = np.full((2, len(far)), 0.6)
        else:
            p, q = 0.1 + 0.5 * near**2, 0.1 + 0.5 * far**2
        return np.column_stack([1 - q, p]), np.column_stack([1 - p, q])

    system = _system(ModeChances(2, power, bounds, uses_input=True))
    for how in (_by_points, lambda s: target_point_abstraction(s, GRID)):
        a = random_mode_abstraction(system, how)
        for pair, law in _true_laws(a, np.random.default_rng(10)):
            assert _model(a).contains(pair, law, 1e-9)
    a = random_mode_abstraction(system, _by_points)
    lo, hi = _model(a).chances(np.arange(9))  # the inputs of the first cell in the first mode
    np.testing.assert_allclose(lo, hi)
    np.testing.assert_allclose(lo[:, 1], 0.1 + 0.5 * POINTS[:, 0] ** 2)


def test_what_is_refused():
    with pytest.raises(ValueError, match="same disturbance set"):
        JumpSystem([_mode(0, disturbance=core.Box([-0.1] * 2, [0.1] * 2)), _mode(1)])
    with pytest.raises(ValueError, match="two different modes"):
        JumpSystem([_mode(0), _mode(1)], resets={(0, 0): _mode(0)})
    with pytest.raises(ValueError, match="mode it leaves"):
        small = core.Box([-0.1] * 2, [0.1] * 2)
        JumpSystem([_mode(0), _mode(1)], resets={(0, 1): _mode(0, inputs=small)})
    system = _system()
    first, second = system.systems
    with pytest.raises(ValueError, match="same kind"):
        random_mode_abstraction(
            system,
            [
                _by_points(first),
                markov_abstraction(second, GRID, FinitePointPartition(POINTS)),
            ],
        )
    for wrong in ({}, {"probability": _hot, "bounds": _hot, "monotone": True}):
        with pytest.raises(ValueError):
            ModeChances(2, **wrong)
    bad = ModeChances(2, lambda z, b, x, u: np.full((len(x), 2), 0.6), monotone=True)
    with pytest.raises(ValueError, match="sum to 1"):
        bad.at(0, 0, [[0.0]], [[0.0]])
