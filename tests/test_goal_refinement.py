"""Splitting cells for a temporal goal (Dutreix, Coogan 2021; ddma.methods.goal_refinement)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from test_stochastic_synthesis import CONDITIONS, on_labels, random_model

import ddma
from ddma import core
from ddma.benchmarks import bistable_switch as switch
from ddma.core.goal.unlimited import highest_reach
from ddma.methods.goal_refinement import _halve, _path_mass, answer_goal, split_scores
from ddma.synthesis import stochastic
from ddma.synthesis.stochastic import automaton_probability, extreme_runs

FIRST = ddma.RectangularPartition.uniform([0, 0], [4, 4], [4, 4])
IDLE = core.FinitePointPartition([[0.0]])
ALWAYS = on_labels("Fin(0)", 1)  # p0 only finitely often


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(Path(__file__).parents[1] / "reproductions"))
    try:
        import tac2021_dutreix as module
    finally:
        sys.path.pop(0)
    return module


# ------------------------------------------------------------------ the source's case study
@pytest.mark.parametrize("number", [1, 2])
def test_the_automata_say_what_the_formulas_say(number):
    """All words u v v v ... with short u and v, against the formulas written out."""
    aut = switch.goal(number, FIRST)[0]
    assert aut.is_deterministic()
    letters = (
        [set(), {"A"}] if number == 1 else [set(), {"A"}, {"B"}, {"C"}, {"A", "C"}, {"B", "C"}]
    )
    n = 6 if number == 1 else 4
    for size, loop in ((n, k) for k in range(n)):
        for word in itertools.product(letters, repeat=size):
            has = lambda a, i: a in word[i if i < size else loop + (i - loop) % (size - loop)]  # noqa: B023, E731
            if number == 1:
                true = all(
                    has("A", t) or not has("A", t + 1) or (has("A", t + 2) and has("A", t + 3))
                    for t in range(2 * size)
                )
            else:
                times, tail = range(size), range(loop, size)
                b, c = any(has("B", t) for t in times), any(has("C", t) for t in times)
                true = (b or not all(has("A", t) for t in tail)) and not (b and c)
            # run the automaton; after enough rounds the states repeat
            s, seen, alive = 0, [], True
            for t in range(size + 4 * size * aut.n_states):
                edge = aut.step(s, {a for a in "ABC" if has(a, t)})
                if not edge:
                    alive = False
                    break
                s = edge[0].dst[0]
                seen.append(edge[0].acc)
            often = set().union(*seen[-size * aut.n_states :]) if alive else set()
            assert (alive and aut.acceptance.accepts(often)) == true, (word, loop)


def test_first_pictures(script):
    """Figs. 6 and 7, top."""
    assert script.picture(script.answer(1, max_rounds=0)) == ["y???", "y???", "yyy?", "yyyy"]
    assert script.picture(script.answer(2, max_rounds=0)) == ["n???", "????", "?n?n", "y??n"]


def test_goal_2_until_the_source_stops(script):
    r = script.answer(2)
    assert r.finished and r.rounds[-1].undecided <= 0.1
    assert r.partition.n_cells < 1100 and len(r.rounds) <= 12  # source: 4845 cells, 13 rounds
    # read off Fig. 7, bottom
    yes = [[0.5, 0.5], [0.5, 2.5], [1.5, 3.5], [2.5, 1.2], [2.5, 3.5]]
    no = [[0.5, 3.5], [1.5, 1.5], [2.2, 1.8], [2.5, 2.5], [3.5, 1.5], [3.5, 3.1], [3.5, 0.5]]
    assert r.at(yes).tolist() == [1] * 5 and r.at(no).tolist() == [0] * 7
    assert r.at([[5, 5], [-1, 0]]).tolist() == [-1, -1]
    rng = np.random.default_rng(1)
    for x in rng.uniform(0, 4, (25, 2)):
        f, q = script.simulated(2, x, rng, runs=500), r.partition.index_of(x)[0]
        slack = 5 * np.sqrt(max(f * (1 - f), 0.01) / 500)
        assert r.lower[q] - slack <= f <= r.upper[q] + slack


def test_goal_1_the_paths_need_fewer_cells(script):
    a = script.answer(1, stop=0.3)
    b = script.answer(1, stop=0.3, choose="undecided")
    assert a.finished and b.finished
    assert a.partition.n_cells < b.partition.n_cells / 2


def test_keeping_the_best_bounds(script):
    alone = script.answer(2, max_rounds=5)
    best = script.answer(2, max_rounds=5, keep=True)
    shares = [r.undecided for r in best.rounds]
    assert shares == sorted(shares, reverse=True)
    if best.partition.same_as(alone.partition):
        assert np.all(best.lower >= alone.lower) and np.all(best.upper <= alone.upper)
    assert len(best.guarantee.depends_on) > len(alone.guarantee.depends_on)
    assert best.guarantee.confidence == 1


def test_the_undecided_part_need_not_vanish():
    """Sec. VI of the source says that it tends to 0. Here every run stays in [0, 1] for ever:
    x+ = 0.9 - 2 (x - 0.6)^2 + noise in [-0.1, 0.1]. The bound of the source's Prop. 1, with
    g(x, y) = 0.18 - 2 y^2 + 2.4 x cut off to [0.1, 1.1], is too high at the peak for every cell
    size, so the model may leave whenever it comes there, and the lower bound is 0 on every grid."""

    def f(x, u, w):
        return 0.9 - 2 * (x - 0.6) ** 2

    def box(lo, hi, u_lo, u_hi):
        return tuple(np.clip(0.18 - 2 * y**2 + 2.4 * x, 0.1, 1.1) for x, y in ((lo, hi), (hi, lo)))

    D = core.Box([0], [1.2])
    nominal = core.DiscreteTimeSystem(f, D, core.FiniteSet([[0.0]]))
    noise = core.GaussianNoise(std=[0.05], support=core.Box([-0.1], [0.1]))
    system = core.StochasticSystem.from_nominal(nominal, noise, nominal_box=box)
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (2000, 1))
    for _ in range(50):
        x = system.sample_step(rng, x, np.zeros((2000, 1)))
        assert np.all((x >= 0) & (x <= 1))
    for n in (24, 96, 384):
        grid = ddma.RectangularPartition.uniform([0], [1.2], [n])
        out = np.arange(n) >= n * 5 // 6
        r = answer_goal(system, grid, IDLE, ALWAYS_OUT, {"p0": out}, ">=", 0.5, max_rounds=0)
        assert np.all(r.lower[~out] < 1e-9) and np.all(r.upper[~out] == 1)
        assert np.all(r.undecided == ~out)


#: p0 never
ALWAYS_OUT = core.read_hoa(
    'HOA: v1\nStates: 1\nStart: 0\nAP: 1 "p0"\nAcceptance: 0 t\n--BODY--\nState: 0\n[!0] 0\n--END--'
)


def test_sets_instead_of_masks():
    """A box whose faces are not grid lines: cells partly inside are open at first."""
    law = core.UniformNoise([-0.1], [0.1])
    nominal = core.LinearSystem([[0.5]], [[0.0]], core.Box([-1], [1]), IDLE.set)
    system = core.StochasticSystem.from_nominal(nominal, law)
    grid = ddma.RectangularPartition.uniform([-1], [1], [4])
    bad = core.Box([0.3], [1.0])
    r = answer_goal(
        system, grid, IDLE, ALWAYS_OUT, {"p0": bad}, ">=", 0.9, stop=0.05, max_rounds=12
    )
    # from below 0.3 the next state is at most 0.25, so the answer is x < 0.3
    assert r.finished
    assert r.at([[-0.9], [0.0], [0.2], [0.5], [0.9]]).tolist() == [1, 1, 1, 0, 0]


def test_arguments_are_checked():
    system = switch.system(True)
    aut, masks, compare, p = switch.goal(1, FIRST)
    ok = (system, FIRST, IDLE, aut, masks, compare, p)
    for at, bad, error in (
        (2, core.FinitePointPartition([[0.0], [1.0]]), NotImplementedError),
        (4, {"A": np.ones(3, bool)}, ValueError),
        (5, "=", ValueError),
        (6, 1.5, ValueError),
    ):
        with pytest.raises(error):
            answer_goal(*ok[:at], bad, *ok[at + 1 :])
    for options in ({"choose": "all"}, {"stop": 1.0}, {"share": -1}, {"path_stop": 0}):
        with pytest.raises(ValueError):
            answer_goal(*ok, **options)
    r = answer_goal(*ok, max_cells=20)
    assert not r.finished and r.partition.n_cells == 16
    with pytest.raises(ValueError):
        switch.goal(3, FIRST)
    with pytest.raises(ValueError):
        split_scores(r.last.controller.abstraction, aut, {}, [True])


@pytest.mark.parametrize("compare, decided", [(">=", 1), (">", 0), ("<=", 1), ("<", 0)])
def test_comparisons_at_the_bound(compare, decided):
    """Probability exactly 1 (or 0) against the bound 1 (or 0)."""
    p = 1.0 if compare[0] == ">" else 0.0
    law = core.UniformNoise([-0.1], [0.1])
    nominal = core.LinearSystem([[0.0]], [[0.0]], core.Box([-1], [1]), IDLE.set)
    system = core.StochasticSystem.from_nominal(nominal, law)
    out = np.array([compare[0] == "<"] * 2)
    grid = ddma.RectangularPartition.uniform([-1], [1], [2])
    r = answer_goal(system, grid, IDLE, ALWAYS_OUT, {"p0": out}, compare, p, max_rounds=0)
    assert r.at([[0.5]]).tolist() == [decided]


# ------------------------------------------------------------------ the parts
def test_halving_takes_the_longest_edge():
    P = core.AdaptiveBoxPartition(ddma.RectangularPartition([[0, 1, 3], [0, 2]]))
    P = _halve(P, np.array([True, True]))
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    got = sorted(map(tuple, np.hstack([lo, hi]).tolist()))
    assert got == [(0, 0, 1, 1), (0, 1, 1, 2), (1, 0, 2, 2), (2, 0, 3, 2)]


def test_path_mass_against_a_list_of_all_paths(monkeypatch):
    monkeypatch.setattr("ddma.methods.goal_refinement._PATHS", 7)
    rng = np.random.default_rng(3)
    for _ in range(20):
        P = rng.random((6, 6)) * (rng.random((6, 6)) < 0.6)
        P[np.arange(6), rng.integers(0, 6, 6)] += 0.3
        P /= P.sum(axis=1, keepdims=True)
        ends, starts = rng.random(6) < 0.2, np.flatnonzero(rng.random(6) < 0.6)
        true = np.zeros(6)

        def walk(path, p):
            true[path[-1]] += p  # noqa: B023
            if not ends[path[-1]]:  # noqa: B023
                for y in range(6):
                    q = p * P[path[-1], y]  # noqa: B023
                    if y not in path and q >= 0.02:
                        walk([*path, y], q)

        for s in starts:
            walk([s], 1.0)
        row, col = np.nonzero(P)
        chain = np.append(0, np.cumsum(np.bincount(row, minlength=6))), col, P[row, col]
        np.testing.assert_allclose(_path_mass(chain, starts, ends, 0.02), true, atol=1e-12)


def _as_chain(runs):
    """The best chain as a model, with a loop where it has no successor."""
    ptr, idx, prob = runs.best
    n = ptr.size - 1
    P = np.zeros((n, 1, n))
    np.add.at(P, (np.repeat(np.arange(n), np.diff(ptr)), 0, idx), prob)
    none = np.flatnonzero(np.diff(ptr) == 0)
    P[none, 0, none] = 1
    return core.MarkovTransitions.from_dense(P)


@pytest.mark.parametrize("kind", ["markov", "interval", "clusters"])
@pytest.mark.parametrize("acceptance, k, _", CONDITIONS)
def test_extreme_runs(kind, acceptance, k, _):
    rng = np.random.default_rng(20 + k)
    aut = on_labels(acceptance, k)
    for _ in range(12):
        n = int(rng.integers(4, 9))
        model = random_model(kind, rng, n=n, m=1)
        labels = {f"p{i}": rng.random(n) < 0.4 for i in range(k)}
        r, runs = automaton_probability(model, aut, labels), extreme_runs(model, aut, labels)
        np.testing.assert_array_equal(runs.lower[:, 0], r.lower)
        np.testing.assert_array_equal(runs.upper[:, 0], r.upper)
        np.testing.assert_array_equal(runs.lower, r.values)
        size = runs.lower.size
        none = np.zeros(runs.lower.shape, bool)
        wins, loses = (
            np.any([none, *(c.basin for c in runs.sets if c.wins == w)], axis=0)
            for w in (True, False)
        )
        # Alg. 2 of the source: here the unions of the basins are where the bounds are 1 and 0
        real = np.zeros(size, bool)
        real[np.flatnonzero(np.diff(runs.best[0]))] = True
        np.testing.assert_array_equal(wins.ravel()[real], runs.upper.ravel()[real] > 1 - 1e-9)
        np.testing.assert_array_equal(loses, runs.lower < 1e-9)
        for c in runs.sets:
            assert np.all(c.basin[c.members])
            assert np.all((runs.upper if c.wins else 1 - runs.lower)[c.basin] > 1 - 1e-9)
        # the chain reaches the winning basins as often as any adversary can
        chain = _as_chain(runs)
        assert chain.enabled_mask.all()
        reach = highest_reach(chain, np.arange(size), wins.ravel())
        np.testing.assert_allclose(reach[real], runs.upper.ravel()[real], atol=1e-8)


@pytest.mark.parametrize("kind", ["markov", "interval", "clusters"])
def test_one_input_needs_no_search(kind):
    """The short way of automaton_probability for one input gives what the search gives."""
    rng = np.random.default_rng(8)
    aut = on_labels("Inf(0)&Fin(1)", 2)
    for _ in range(20):
        n = int(rng.integers(4, 12))
        model = random_model(kind, rng, n=n, m=1)
        labels = {f"p{i}": rng.random(n) < 0.4 for i in range(2)}
        r = automaton_probability(model, aut, labels)
        memory, cells, inputs = stochastic._checked_goal(model, aut, labels, None)
        prod = stochastic._product(model, memory, cells, inputs)
        choice, risk = stochastic._controller(prod, prod.rows)
        np.testing.assert_array_equal(r.values.ravel(), 1 - risk)
        np.testing.assert_array_equal(r.policy.ravel(), np.where(choice >= 0, 0, -1))


def test_extreme_runs_with_a_policy_and_without_inputs():
    model = core.MarkovTransitions.from_dense([[[0, 1], [1, 0]], [[0, 1], [0, 0]]])
    aut = on_labels("Inf(0)", 1)
    with pytest.raises(ValueError, match="policy"):
        extreme_runs(model, aut, {"p0": [1, 0]})
    stay = extreme_runs(model, aut, {"p0": [1, 0]}, policy=np.array([[1], [0]]))
    go = extreme_runs(model, aut, {"p0": [1, 0]}, policy=np.array([[0], [1]]))
    assert stay.lower.ravel().tolist() == [1, 0] and go.upper.ravel().tolist() == [0, 0]
    assert [c.members.ravel().tolist() for c in go.sets if not c.wins] == [[False, True]]
    for bad in (np.array([[2], [0]]), np.zeros((1, 1), int), np.zeros((2, 1))):
        with pytest.raises(ValueError):
            extreme_runs(model, aut, {"p0": [1, 0]}, policy=bad)
    nothing = core.MarkovTransitions.from_dense(np.zeros((2, 1, 2)))
    runs = extreme_runs(nothing, aut, {"p0": [1, 0]})
    assert not runs.upper.any() and runs.sets[0].members.all()


def test_a_set_that_can_be_broken_gets_the_score():
    """Cell 1 can hold the run for ever or let it go to 2; the run starts in 0."""
    lower = [[[0, 1, 0, 0]], [[0, 0, 0, 0]], [[0, 0, 1, 0]], [[0, 0, 0, 1]]]
    upper = [[[0, 1, 0, 0]], [[0, 1, 1, 0]], [[0, 0, 1, 0]], [[0, 0, 0, 1]]]
    model = core.IntervalTransitions.from_dense(lower, upper)
    line = ddma.RectangularPartition.uniform([0], [3], [3])
    abstraction = core.interval_abstraction(
        core.StochasticSystem.from_nominal(
            core.LinearSystem([[0.5]], [[0.0]], core.Box([0], [3]), IDLE.set),
            core.UniformNoise([0.1], [0.2]),
        ),
        line,
        IDLE,
    )
    object.__setattr__(abstraction.abstract, "model", model)
    masks = {"p0": np.array([False, False, True, False])}
    score = split_scores(abstraction, ALWAYS_OUT, masks, [True, False, False])
    assert score.tolist() == [0, 1, 0]


def _reach_of_best(model, aut, labels):
    runs = extreme_runs(model, aut, labels)
    wins = np.any([c.basin for c in runs.sets if c.wins], axis=0).ravel()
    return runs.upper.ravel(), highest_reach(_as_chain(runs), np.arange(wins.size), wins)


def test_the_best_chain_does_not_circle_at_equal_values():
    """From 0 to {0, 1, 2}, from 1 to {0, 3}; 2 wins (5) or loses (6) with 0.5 each; 3 to 4 to 5.
    The shortest way to 5 leads over 2 and is not the best one."""
    up = np.zeros((7, 1, 7))
    for q, to in enumerate([[0, 1, 2], [0, 3], [5, 6], [4], [5], [5], [6]]):
        up[q, 0, to] = 1
    up[2, 0, [5, 6]] = 0.5
    low = np.where(up == 0.5, 0.5, 0)
    model = core.IntervalTransitions.from_dense(low, up)
    p0 = np.arange(7) == 5
    upper, reach = _reach_of_best(model, on_labels("Inf(0)", 1), {"p0": p0})
    np.testing.assert_allclose(upper, [1, 1, 0.5, 1, 1, 1, 0], atol=1e-9)
    np.testing.assert_allclose(reach, upper, atol=1e-8)


def test_the_best_chain_leaves_a_state_with_an_open_label():
    up = np.array([[[1.0, 1.0]], [[0.0, 1.0]]])
    model = core.IntervalTransitions.from_dense(np.zeros((2, 1, 2)), up)
    aut = core.read_hoa(
        'HOA: v1\nStates: 1\nStart: 0\nAP: 2 "bad" "p"\nAcceptance: 1 Inf(0)\n--BODY--\n'
        "State: 0\n[!0&1] 0 {0}\n[!0&!1] 0\n--END--"
    )
    p = np.array([[False, False], [False, True]])
    labels = core.CellLabels(("bad", "p"), p, np.array([[False, True], [True, False]]))
    upper, reach = _reach_of_best(model, aut, labels)
    np.testing.assert_allclose(upper, 1)
    np.testing.assert_allclose(reach, 1)


def test_cells_that_fail_for_certain_are_not_split():
    """x+ = 0.5 x + noise, never [0.3, 1] and at some time [-0.5, 0]: the edge of the first set lies
    inside a cell, but the cells right of 0.5 are answered from the start."""
    aut = core.read_hoa(
        'HOA: v1\nStates: 2\nStart: 0\nAP: 2 "bad" "g"\nAcceptance: 1 Inf(0)\n--BODY--\n'
        "State: 0\n[!0&!1] 0\n[!0&1] 1 {0}\nState: 1\n[!0] 1 {0}\n--END--"
    )
    X = core.Box([-1], [1])
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.5]], [[0.0]], X, IDLE.set), core.UniformNoise([-0.1], [0.1])
    )
    grid = ddma.RectangularPartition.uniform([-1], [1], [4])
    sets = {"bad": core.Box([0.3], [1]), "g": core.Box([-0.5], [0])}
    r = answer_goal(system, grid, IDLE, aut, sets, ">=", 0.9, stop=0.02)
    lo, hi = r.partition.cell_boxes(np.arange(r.partition.n_cells))
    assert r.finished
    assert np.sum(lo[:, 0] >= 0.5) == 1
