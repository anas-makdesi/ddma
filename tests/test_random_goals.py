"""Goals without a time limit for a system with random noise (R-0096, item 10)."""

import numpy as np
import pytest
from test_core_random_abstraction import GRID, INPUTS, _system, _with_model
from test_stochastic_synthesis import CONDITIONS, automaton, on_labels

import ddma
from ddma import core
from ddma.synthesis.random_goals import automaton_bounds
from ddma.synthesis.stochastic import automaton_probability

KIND = "probabilistic_alternating_simulation"
AGAIN = on_labels("Inf(0)", 1)


class Cells:
    """Relates each state of a finite system to the cell it is in."""

    name = "cells"

    def __init__(self, cell):
        self.cell = np.asarray(cell)

    def abstract_state(self, x):
        return self.cell[np.asarray(x, int)]

    def contains(self, x, q):
        return int(np.ravel(self.abstract_state(x))[0]) == int(np.ravel(q)[0])


def lumped(P, cell, kind=KIND, delta=0.0):
    """A finite system with the rows ``P`` and the interval model on its cells."""
    n, n_c = P.shape[0], cell.max() + 1
    rows = np.zeros((*P.shape[:2], n_c))
    for q in range(n):
        rows[..., cell[q]] += P[..., q]
    low = np.array([rows[cell == c].min(axis=0) for c in range(n_c)])
    up = np.array([rows[cell == c].max(axis=0) for c in range(n_c)])
    if kind == KIND:
        model = core.IntervalTransitions.from_dense(low, np.minimum(up, 1))
    else:
        model = core.MarkovTransitions.from_dense(low)
    witness = Cells(cell)
    concrete = core.FiniteStochasticSystem(core.MarkovTransitions.from_dense(P))
    concrete = core.with_output(concrete, core.IndexSet(n_c), witness.abstract_state)
    r = core.Relation(kind, "abstract", core.Equal(), core.Precision(0.0, delta), witness,
                      core.SameInput())  # fmt: skip
    g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation("x"),))
    abstract = core.FiniteStochasticSystem(model)
    return core.Abstraction(concrete, abstract, r, (g,), core.Method("test"))


def random_system(rng, n, n_c, m):
    """Rows whose cells get similar probabilities from all states of a cell; the last two
    cells keep the run."""
    cell = np.sort(np.r_[np.arange(n_c), rng.integers(0, n_c - 2, n - n_c)])
    P = np.zeros((n, m, n))
    base = rng.random((n_c, m, n_c)) * (rng.random((n_c, m, n_c)) < 0.6)
    base[np.arange(n_c)[:, None], np.arange(m), rng.integers(0, n_c, (n_c, m))] += 0.5
    for q in range(n):
        for p in range(m):
            w = base[cell[q], p] * rng.uniform(0.7, 1.3, n_c)
            for c in np.flatnonzero(w):
                members = np.flatnonzero(cell == c)
                P[q, p, rng.choice(members)] += w[c] / w.sum()
    P[n - 2 :] = np.eye(n)[n - 2 :, None]
    return P, cell


@pytest.mark.parametrize("acceptance, k, _", CONDITIONS)
def test_the_bounds_enclose_the_values_of_the_system(acceptance, k, _):
    """The controller, run on the system with its exact labels, succeeds at least as often as
    promised, and the best controller that sees the exact state not more often than ``upper``."""
    rng = np.random.default_rng(20)
    aut, between = on_labels(acceptance, k), 0
    letters = [{i for i in range(k) if x >> i & 1} for x in range(2**k)]
    good = next(x for x in letters if aut.acceptance.accepts(x))
    bad = next(x for x in letters if not aut.acceptance.accepts(x))
    for _i in range(12):
        n_c = int(rng.integers(4, 7))
        P, cell = random_system(rng, n_c + int(rng.integers(1, 6)), n_c, 2)
        A = lumped(P, cell)
        assert not core.check_relation(A, states=np.arange(cell.size)).refuted
        sets = {f"p{i}": rng.random(n_c) < 0.5 for i in range(k)}
        for i in range(k):  # the last two cells: one is won, one is lost
            sets[f"p{i}"][-2:] = i in good, i in bad
        b = automaton_bounds(A, aut, sets)
        labels = {a: v[cell] for a, v in sets.items()}
        chain = core.MarkovTransitions.from_dense(P)
        own = automaton_probability(chain, aut, labels, policy=b.model.policy[cell])
        best = automaton_probability(chain, aut, labels)
        assert np.all(own.lower >= b.lower[cell] - 1e-9)
        assert np.all(best.limit <= b.upper[cell] + 1e-9)
        between += np.sum((b.lower > 1e-6) & (b.lower < 1 - 1e-6))
        if k == 1:
            for goal in ({"safe": sets["p0"]}, {"target": sets["p0"]}):
                r = core.probability_bounds(A, None, **goal)
                assert r.horizon is None and r.guarantee.claim.horizon is None
                g = labels["p0"]
                far = (
                    chain.safety_probability(g, None)
                    if "safe" in goal
                    else chain.reach_avoid_probability(g, horizon=None)
                )
                assert np.all(r.lower[cell] <= far.lower + 1e-9)
                assert np.all(far.limit <= r.upper[cell] + 1e-9)
    assert between > 5


def test_an_event_that_depends_on_the_past():
    """R-0096, item 3: "neither b then g, nor c then h" never happens on the system, and an
    adversary without memory would promise 1/2. The product with the automaton gives 0."""
    s, b, c, db, dc, g, h = range(7)
    P = np.zeros((7, 1, 7))
    P[s, 0, [b, c]] = 0.5
    for i, j in ((b, db), (c, dc), (db, g), (dc, h), (g, g), (h, h)):
        P[i, 0, j] = 1
    A = lumped(P, np.array([0, 1, 2, 3, 3, 4, 5]))
    ways = [
        [("0&!1", 1, []), ("1&!0", 2, []), ("(!0&!1)|(0&1)", 0, [])],
        [("2", 3, []), ("!2", 1, [])],
        [("3", 3, []), ("!3", 2, [])],
        [("t", 3, [0])],
    ]
    aut = automaton(ways, "Fin(0)", "bcgh")
    r = automaton_bounds(
        A, aut, {a: np.eye(6, dtype=bool)[i] for a, i in zip("bcgh", (1, 2, 4, 5))}
    )
    assert r.lower[0] == 0 and r.upper[0] == 1


def test_an_error_per_step_is_refused():
    """The model stays in its state for ever, the system leaves it with probability 0.01 per
    step: within N steps the bound 0.99**N is exact, and for ever nothing is left."""
    P = np.array([[[0.99, 0.01]], [[0, 1.0]]])
    exact = lumped(P, np.array([0, 1]), "stochastic_simulation")
    r = core.probability_bounds(exact, None, safe=np.array([True, False]))
    assert r.lower[0] == r.upper[0] == 0
    stay = core.MarkovTransitions.from_dense([[[1.0, 0]], [[0, 1.0]]])
    A = _with_model(exact, stay, precision=core.Precision(0.0, 0.01))
    assert not core.check_relation(A, states=np.arange(2)).refuted
    r = core.probability_bounds(A, 50, safe=np.array([True, False]))
    assert r.lower[0] == pytest.approx(0.99**50)
    with pytest.raises(ValueError, match=r"error per step \(0.01\)"):
        core.probability_bounds(A, None, safe=np.array([True, False]))
    with pytest.raises(ValueError, match=r"error per step \(0.01\)"):
        automaton_bounds(A, AGAIN, {"p0": np.array([True, False])})


def test_states_outside_and_simulation_of_a_finite_system():
    P, cell = random_system(np.random.default_rng(3), 7, 4, 2)
    b = automaton_bounds(lumped(P, cell), AGAIN, {"p0": np.array([True, False, True, False])})
    xs, memory, us = b.controller.closed_loop([0], np.random.default_rng(0), 5)
    assert xs.shape == (6, 1) and memory.size == 6 and us.shape == (5, 1)


# ------------------------------------------------------------------ a system with a real state
@pytest.fixture(scope="module")
def bounded():
    """x+ = 0.9 x + u + w + noise, the noise uniform in [-0.2, 0.2]: it can stay in the grid."""
    system = _system(law=core.UniformNoise([-0.2], [0.2]))
    return core.interval_abstraction(system, GRID, INPUTS)


def test_visit_two_sets_again_and_again(bounded):
    sets = {
        "p0": core.Box([-1.23], [-0.4]),
        "p1": core.Box([0.4], [1.23]),
        "p2": core.Box([-1.8], [1.8]),
    }
    aut = automaton(
        [
            [
                (f"{a}0&{b}1&2", 0, [i for i, x in enumerate((a, b)) if not x])
                for a in ("", "!")
                for b in ("", "!")
            ]
        ],
        "Inf(0)&Inf(1)",
        ["p0", "p1", "p2"],
    )
    b = automaton_bounds(bounded, aut, sets, specification="p0 and p1 again and again")
    lower, upper = b.at([[0.0], [1.0]])
    np.testing.assert_allclose([lower, upper], 1, atol=1e-6)
    assert b.lower[-1] == 0  # outside of the grid
    assert b.guarantee.claim.horizon is None and b.guarantee.results == ("R-0096", "R-0103")
    rng = np.random.default_rng(0)
    for x0 in (0.0, 1.7):
        xs, memory, us = b.controller.closed_loop([x0], rng, 400, lambda t, x, u: 0.05 * np.sign(x))
        assert len(us) == 400 and np.all(abs(xs) <= 1.8) and set(memory) == {0, 1}
        late = xs[200:]
        assert np.sum((late >= -1.23) & (late <= -0.4)) > 5
        assert np.sum((late >= 0.4) & (late <= 1.23)) > 5
    assert b.controller.choose([5.0], 0) == (None, 0)


def test_reaching_and_staying_without_a_time_limit(bounded):
    """Gaussian noise leaves every bounded set in the end, bounded noise need not."""
    r = core.probability_bounds(bounded, None, safe=core.Box([-1.0], [1.0]))
    assert r.at([0.0])[0] == pytest.approx(1, abs=1e-9)
    xs, _ = r.controller.closed_loop([0.9], np.random.default_rng(1), steps=300)
    assert xs.size == 301 and np.all(abs(xs) <= 1)
    with pytest.raises(ValueError, match="no time limit"):
        r.controller.closed_loop([0.9], np.random.default_rng(1))
    normal = core.interval_abstraction(_system(), GRID, INPUTS)
    r = core.probability_bounds(normal, None, safe=core.Box([-1.0], [1.0]))
    assert r.at([0.0]) == (0, 0)
    goal = {"target": core.Box([1.2], [1.6]), "avoid": core.Box([-2], [-1])}
    r = core.probability_bounds(normal, None, **goal)
    short = core.probability_bounds(normal, 30, **goal)
    assert np.all(r.lower >= short.lower - 1e-9) and 0.5 < r.at([0.0])[0] < 1
    rng = np.random.default_rng(2)
    hit = []
    for _ in range(400):
        x = r.controller.closed_loop([0.0], rng, lambda t, x, u: np.array([-0.05]), steps=300)[0]
        hit.append(np.any((x >= 1.2) & (x <= 1.6)))
    assert r.at([0.0])[0] <= np.mean(hit) + 0.1


@pytest.mark.parametrize("build", [core.markov_abstraction, core.interval_abstraction])
def test_the_controller_reads_the_state_where_the_model_did(build):
    """A Markov chain on the cells has the cell number as output; the sets are sets of states."""
    nominal = core.LinearSystem([[0.0]], [[1.0]], core.Box([-2], [2]), core.Box([-2], [2]))
    noise = core.UniformNoise([-0.125], [0.125])
    system = core.StochasticSystem.from_nominal(nominal, noise)
    grid = ddma.RectangularPartition.uniform([-2], [2], [8])
    m = build(system, grid, core.FinitePointPartition([[-1.25], [1.25]]))
    assert m.relation.precision.delta == 0
    ways = [[("0", 1, []), ("!0", 0, [])], [("1", 0, [0]), ("!1", 1, [])]]
    sets = {"p0": core.Box([-1.5], [-0.5]), "p1": core.Box([0.5], [1.5])}
    b = automaton_bounds(m, automaton(ways, "Inf(0)", ["p0", "p1"]), sets)
    assert b.at([1.0]) == pytest.approx((1, 1))
    assert b.at([[7.0], [1.0]])[0] == pytest.approx([0, 1])
    assert b.controller.propositions([-1.0]) == {"p0"}
    xs, memory, _ = b.controller.closed_loop([1.0], np.random.default_rng(0), 300)
    assert np.sum(np.diff(memory) == -1) > 20 and np.any(xs[200:] > 0.5)


def test_error_bounds_still_need_a_horizon():
    with pytest.raises(ValueError, match="horizon"):
        core.lipschitz_error(core.Box([0], [1]), None, 1.0)


def test_wrong_calls(bounded):
    with pytest.raises(ValueError, match="needs a"):
        relation = core.Relation("simulation", "abstract", core.Equal())
        other = core.Abstraction(bounded.concrete, bounded.abstract, relation, (), core.Method("t"))
        automaton_bounds(other, AGAIN, {"p0": core.Box([0], [1])})
    with pytest.raises(ValueError, match="p0"):
        automaton_bounds(bounded, AGAIN, {"other": core.Box([0], [1])})
    assert isinstance(GRID, ddma.RectangularPartition)
