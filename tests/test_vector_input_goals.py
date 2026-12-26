"""Temporal-logic goals for random systems with input vectors (R-0288)."""

from __future__ import annotations

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.synthesis.random_goals import automaton_bounds
from ddma.synthesis.stochastic import automaton_probability, extreme_runs

U = core.Box([-1.0], [1.0])
GRID = ddma.RectangularPartition.uniform([-2.0], [2.0], [10])
WIDE = core.GaussianNoise(std=[0.3])
CUT = core.GaussianNoise(std=[0.3], support=core.Box([-0.3], [0.3]))


def _hoa(states, names, acceptance, body):
    aps = " ".join(f'"{a}"' for a in names)
    return core.read_hoa(
        f"HOA: v1\nStates: {states}\nStart: 0\nAP: {len(names)} {aps}\n"
        f"Acceptance: {acceptance}\n--BODY--\n{body}\n--END--"
    )


REACH = _hoa(2, "tb", "1 Inf(0)", "State: 0\n[0] 1\n[!0&!1] 0\nState: 1\n[t] 1 {0}")
STAY = _hoa(1, "s", "1 Inf(0)", "State: 0\n[0] 0 {0}")
#: first g, then t, never b
ORDER = _hoa(
    3, "gtb", "1 Inf(0)",
    "State: 0\n[0&!2] 1\n[!0&!2] 0\nState: 1\n[1&!2] 2\n[!1&!2] 1\nState: 2\n[t] 2 {0}",
)  # fmt: skip
#: the same with s, the set not to leave, in place of b
INSIDE = _hoa(
    3, "gts", "1 Inf(0)",
    "State: 0\n[0&2] 1\n[!0&2] 0\nState: 1\n[1&2] 2\n[!1&2] 1\nState: 2\n[t] 2 {0}",
)  # fmt: skip
#: l and r again and again, and b only finitely often
PATROL = _hoa(
    1, "lrb", "3 Inf(0) & Inf(1) & Fin(2)",
    "State: 0\n[0&!1&!2] 0 {0}\n[!0&1&!2] 0 {1}\n[0&1&!2] 0 {0 1}\n[!0&!1&!2] 0\n[2] 0 {2}",
)  # fmt: skip


def _system(law=WIDE, inputs=U, disturbed=False):
    extra = {"E": [[1.0]], "disturbance": core.Box([-0.05], [0.05])} if disturbed else {}
    nominal = core.LinearSystem([[0.9]], [[1.0]], core.Box([-2.0], [2.0]), inputs, **extra)
    return core.StochasticSystem.from_nominal(nominal, law)


def _mask(a, b):
    """The cells of GRID with their centre in (a, b); the outside is in no set."""
    c = 0.5 * np.sum(GRID.cell_boxes(np.arange(10)), axis=0)[:, 0]
    return np.append((c > a) & (c < b), False)


def _model(law=WIDE, **options):
    return core.vector_input_abstraction(_system(law), GRID, **options).abstract.model


GOALS = {
    "order": (ORDER, {"g": _mask(0.4, 1.2), "t": _mask(-1.2, -0.4), "b": ~_mask(-1.2, 1.2)}),
    "patrol": (PATROL, {"l": _mask(-1.2, -0.4), "r": _mask(0.4, 1.2), "b": ~_mask(-1.2, 1.2)}),
}


@pytest.fixture(scope="module")
def solved():
    model = _model(tol=5e-3)
    return model, {k: automaton_probability(model, *goal) for k, goal in GOALS.items()}


@pytest.mark.parametrize("name", GOALS)
def test_no_list_of_inputs_leaves_the_bounds(solved, name):
    model, results = solved
    r, rng = results[name], np.random.default_rng(1)
    assert np.all(r.lower <= r.limit) and np.all(r.limit <= r.upper)
    assert np.max(r.limit - r.lower) <= 0.01
    for k in range(4):
        # states with different inputs, some of them near those of the controller
        points = rng.uniform(-1, 1, (11, 5, 1))
        if k > 1:
            own = np.where(np.isnan(r.policy[:, 0]), 0.0, r.policy[:, 0])
            points[:, :3] = np.clip(own[:, None] + rng.normal(0, 0.03, (11, 3, 1)), -1, 1)
        listed = model.numbered(np.repeat(np.arange(11), 5), points.reshape(-1, 1))
        q = automaton_probability(listed, *GOALS[name])
        assert np.all(q.lower <= r.limit + 1e-9)
        assert np.all(q.upper <= r.upper + 1e-9)


def test_better_than_three_inputs(solved):
    listed = core.interval_abstraction(
        _system(), GRID, core.FinitePointPartition([[-1.0], [0.0], [1.0]])
    )
    q = automaton_probability(listed.abstract.model, *GOALS["order"])
    r = solved[1]["order"]
    assert np.all(r.lower >= q.lower - 1e-9) and np.max(r.lower - q.lower) > 0.05


@pytest.mark.parametrize("name", GOALS)
def test_the_controller_alone_has_the_same_guarantee(solved, name):
    model, results = solved
    r = results[name]
    again = automaton_probability(model, *GOALS[name], policy=r.policy)
    assert again.lower == pytest.approx(r.lower, abs=1e-9)
    assert np.all(again.upper <= r.upper + 1e-9)
    used = r.policy[~np.isnan(r.policy)]
    assert r.policy.shape == (11, r.automaton.n_states, 1) and np.all(np.abs(used) <= 1)


def test_reaching_and_staying_agree_with_the_solvers_without_an_automaton():
    # cut-off noise: staying for ever is possible, and the inputs that allow it are a small set
    model, target, bad = _model(CUT), _mask(0.4, 0.8), ~_mask(-1.2, 1.2)
    a = automaton_probability(model, STAY, {"s": ~bad})
    b = model.safety_probability(~bad, None)
    for x, y in ((a.lower, b.lower), (a.limit, b.limit), (a.upper, b.upper)):
        assert x == pytest.approx(y, abs=1e-6)
    assert a.lower.max() == 1.0 and a.upper.min() == 0.0
    model = _model(tol=2e-3)
    a = automaton_probability(model, REACH, {"t": target, "b": bad})
    b = model.reach_avoid_probability(target, bad, None)
    assert np.all(a.lower <= b.limit + 1e-9) and np.all(b.lower <= a.limit + 1e-9)
    assert a.lower == pytest.approx(b.lower, abs=3e-3)
    assert a.upper == pytest.approx(b.upper, abs=5e-3)


@pytest.mark.parametrize("budget", [1, 12])
def test_a_small_budget_gives_looser_bounds_that_hold(solved, budget):
    r = automaton_probability(_model(budget=budget), *GOALS["order"])
    good = solved[1]["order"]
    assert np.all(r.lower <= good.limit + 1e-9) and np.all(r.limit >= good.lower - 1e-9)
    assert np.all(r.upper >= good.lower - 1e-9)


def test_an_impossible_goal_and_one_that_is_met_at_once():
    model = _model(budget=20)
    r = automaton_probability(model, STAY, {"s": np.zeros(11, bool)})
    assert not r.lower.any() and not r.limit.any() and not r.upper.any()
    assert np.isnan(r.policy).all()
    r = automaton_probability(model, STAY, {"s": np.ones(11, bool)})
    assert np.all(r.lower == 1) and np.all(r.upper == 1)


@pytest.mark.parametrize("disturbed", [False, True])
def test_simulated_runs_keep_the_bounds(disturbed):
    # sets that cut cells: their letters are open
    sets = {"g": core.Box([0.5], [1.3]), "t": core.Box([-1.3], [-0.5]),
            "s": core.Box([-1.5], [1.5])}  # fmt: skip
    model = core.vector_input_abstraction(_system(disturbed=disturbed), GRID, tol=0.02, budget=40)
    b = automaton_bounds(model, INSIDE, sets)
    assert "every controller" in b.guarantee.claim.conditions
    assert "R-0288" in b.guarantee.results
    x0, rng, wins, n = np.array([0.1]), np.random.default_rng(4), 0, 300
    push = (lambda t, x, u: np.array([0.05])) if disturbed else None
    for _ in range(n):
        x, s, u = b.controller.closed_loop(x0, rng, 60, push)
        assert np.all(np.abs(u) <= 1)
        wins += _in_order(x[:, 0])
    lower, upper = b.at(x0)
    assert 0.1 < lower < upper
    assert lower - 0.1 <= wins / n <= upper + 0.1


def _in_order(x) -> bool:
    """First [0.5, 1.3], later [-1.3, -0.5], and never outside [-1.5, 1.5] before that."""
    stage = 0
    for v in x:
        if stage < 2 and abs(v) > 1.5:
            return False
        if stage == 0 and 0.5 <= v <= 1.3:
            stage = 1
        elif stage == 1 and -1.3 <= v <= -0.5:
            stage = 2
    return stage == 2


def test_what_the_inputs_of_a_piece_have_in_common():
    model = _model()
    pieces, rng = model.input_pieces(), np.random.default_rng(0)
    states, piece = pieces.start()
    assert np.count_nonzero(states == 10) == 1 and not pieces.can_split([10], piece[:1])[0]
    piece = pieces.halves(piece).ravel()
    states = np.repeat(states, 2)
    lo, hi = pieces.hull(states, piece)
    a, b = pieces.common(states, piece)
    for _ in range(10):
        u = model._shared.pieces
        inputs = rng.uniform(u.lo[piece], u.hi[piece])
        low, high = model.bounds(states, inputs)
        assert np.all(lo <= low + 1e-12) and np.all(high <= hi + 1e-12)
        assert np.all(low <= a + 1e-12) and np.all(high >= b - 1e-12)


def test_wrong_calls(solved):
    model, results = solved
    aut, labels = GOALS["order"]
    with pytest.raises(ValueError, match="input propositions"):
        automaton_probability(model, STAY, input_labels={"s": np.ones(3, bool)})
    policy = np.array(results["order"].policy)
    with pytest.raises(ValueError, match="shape"):
        automaton_probability(model, aut, labels, policy=policy[:, 0])
    with pytest.raises(ValueError, match="outside the input set"):
        automaton_probability(model, aut, labels, policy=np.full_like(policy, 3.0))
    with pytest.raises(TypeError, match="numbered inputs"):
        extreme_runs(model, aut, labels, policy=policy)


def test_a_narrow_range_of_inputs_is_found():
    # only inputs near 0 keep the state in the one cell for ever; the others leak a little
    law = core.GaussianNoise(std=[0.3], support=core.Box([-0.495], [0.495]))
    nominal = core.LinearSystem([[0.5]], [[1.0]], core.Box([-1.0], [1.0]), core.Box([-1.0], [1.3]))
    X = ddma.RectangularPartition.uniform([-1.0], [1.0], [1])
    system = core.StochasticSystem.from_nominal(nominal, law)
    model = core.vector_input_abstraction(system, X).abstract.model
    r = automaton_probability(model, STAY, {"s": np.array([True, False])})
    assert r.lower[0] == 1.0 and abs(r.policy[0, 0, 0]) <= 0.005 + 1e-9
