"""Goals met with probability 1 from may and must successors (ddma.synthesis.almost_sure)."""

import numpy as np
import pytest
from test_stochastic_synthesis import AGAIN, CONDITIONS, automaton, on_labels

from ddma.core import CellLabels
from ddma.core.finite_model.finite_stochastic import IntervalTransitions
from ddma.synthesis.almost_sure import BoxSupport, ListedSupport, almost_sure
from ddma.synthesis.stochastic import automaton_probability

TWO_STATES = automaton(
    [
        [("0&1", 0, [0]), ("0&!1", 1, []), ("!0&1", 1, [1]), ("!0&!1", 0, [])],
        [("0", 0, [2]), ("!0&1", 1, [])],  # refuses the letter without p0 and p1
    ],
    "(Fin(0) & Inf(1)) | Inf(2)",
    ["p0", "p1"],
)
GOALS = [(on_labels(acc, k), k) for acc, k, _ in CONDITIONS] + [(TWO_STATES, 2)]


def random_sets(rng, n, m):
    """may and must (states, inputs, states); either may be empty."""
    may = rng.random((n, m, n)) < 0.3
    return may, may & (rng.random((n, m, n)) < 0.4)


def listed(may, must):
    n, m, _ = may.shape
    pair, to = np.nonzero(may.reshape(n * m, n))
    ptr = np.append(0, np.cumsum(np.bincount(pair, minlength=n * m)))
    return ListedSupport(m, ptr, to, must.reshape(n * m, n)[pair, to])


def intervals(may, must):
    """The interval model with the same sets: at least 0.05 on each must successor."""
    return IntervalTransitions.from_dense(np.where(must, 0.05, 0.0), np.where(may, 1.0, 0.0))


def random_labels(rng, n, k, aut):
    inside = rng.random((n, k)) < 0.4
    return CellLabels(tuple(aut.aps), inside, ~inside & (rng.random((n, k)) > 0.2))


@pytest.mark.parametrize("aut, k", GOALS)
def test_the_probability_is_one_on_the_same_states(aut, k):
    """The game without numbers against ddma's solver for interval models, which computes the
    probabilities: lower bound 1 with the opponent, upper bound 1 with its help."""
    rng = np.random.default_rng(1)
    both = np.zeros(2)
    for _ in range(40):
        n, m = int(rng.integers(3, 9)), int(rng.integers(1, 4))
        may, must = random_sets(rng, n, m)
        labels = random_labels(rng, n, k, aut)
        exact = automaton_probability(intervals(may, must), aut, labels)
        sure = almost_sure(listed(may, must), aut, labels)
        possible = almost_sure(listed(may, must), aut, labels, helped=True)
        np.testing.assert_array_equal(sure.states, exact.lower > 1 - 1e-7)
        np.testing.assert_array_equal(possible.states, exact.upper > 1 - 1e-7)
        assert np.all(possible.won[sure.won])
        both += [sure.states.mean(), possible.states.mean()]
        # the controller itself reaches 1 against every opponent
        run = automaton_probability(intervals(may, must), aut, labels, policy=sure.policy)
        assert np.all(run.lower[sure.states] > 1 - 1e-7)
        assert np.all((sure.policy >= 0) == sure.won)
    assert 1 < both[0] < both[1] < 40


def reachable(edges):
    n = len(edges)
    return np.linalg.matrix_power((edges | np.eye(n, dtype=bool)).astype(int), n) > 0


def explicit_game(may, must, level_of):
    """The states won in the game of majumdar2024symbolic, Def. 4.2, by enumeration: for each
    positional controller, every set of states in which an opponent can keep the run."""
    n, m, _ = may.shape
    won = np.zeros(n, bool)
    options = [[p for p in range(m) if may[q, p].any()] for q in range(n)]
    for choice in np.ndindex(*(max(len(o), 1) for o in options)):
        pick = [o[c] if o else None for o, c in zip(options, choice, strict=True)]
        bad = np.array([p is None for p in pick])
        for code in range(1, 2**n):
            L = (code >> np.arange(n)) & 1 == 1
            edges = np.zeros((n, n), bool)
            for q in np.flatnonzero(L):
                if pick[q] is None:
                    break
                for extra in np.flatnonzero(may[q, pick[q]]):
                    to = must[q, pick[q]] | (np.arange(n) == extra)
                    if not np.any(to & ~L):
                        edges[q] |= to
            else:
                if np.all(edges[L].any(axis=1)):
                    walk = reachable(edges)
                    if np.all(walk[np.ix_(L, L)]) and max(level_of[L]) % 2 == 1:
                        bad |= L
        step = np.zeros((n, n), bool)
        for q, p in enumerate(pick):
            if p is not None:
                step[q] = may[q, p]
        won |= ~(reachable(step) & bad).any(axis=1)
    return won


def test_the_game_of_the_source_by_enumeration():
    """Every controller and every opponent of the game with its own states (Def. 4.2); the
    priority of a state is its colour, and the largest one seen again and again counts."""
    rng = np.random.default_rng(2)
    aut = on_labels("Inf(3) & Fin(4) | Inf(1) & Fin(2) & Fin(3) & Fin(4) | "
                    "Fin(1) & Fin(2) & Fin(3) & Fin(4)", 5)  # fmt: skip
    # colours 0..4 of the automaton: accepted when the largest one is 0, 1 or 3
    wins, total = 0, 0
    for _ in range(60):
        n, m = 4, 2
        may, must = random_sets(rng, n, m)
        colour = rng.integers(0, 5, n)
        inside = colour[:, None] == np.arange(5)
        labels = CellLabels(tuple(aut.aps), inside, ~inside)
        level_of = np.array([0, 0, 1, 2, 3])[colour]
        expected = explicit_game(may, must, level_of)
        np.testing.assert_array_equal(almost_sure(listed(may, must), aut, labels).states, expected)
        wins, total = wins + expected.sum(), total + n
    assert 0.1 * total < wins < 0.9 * total


def test_boxes_and_lists_agree():
    rng = np.random.default_rng(3)
    shape = (4, 5)
    index = np.stack(np.unravel_index(np.arange(20), shape), axis=1)
    for _ in range(30):
        first = rng.integers(0, np.array(shape), (20, 3, 2))
        last = np.minimum(first + rng.integers(0, 3, first.shape), np.array(shape) - 1)
        a = first + rng.integers(0, 2, first.shape)
        b = last - rng.integers(0, 2, first.shape)
        may, must = (
            np.all((index >= lo[:, :, None]) & (index <= hi[:, :, None]), axis=-1)
            for lo, hi in ((first, last), (a, b))
        )
        off = np.zeros((20, 3), bool)
        aut, k = GOALS[int(rng.integers(len(GOALS)))]
        labels = random_labels(rng, 20, k, aut)
        for helped in (False, True):
            boxes = BoxSupport(shape, (first, last), (a, b), off, off)
            one = almost_sure(boxes, aut, labels, helped=helped)
            two = almost_sure(listed(may, must), aut, labels, helped=helped)
            np.testing.assert_array_equal(one.won, two.won)
            np.testing.assert_array_equal(one.policy, two.policy)


def test_sets_of_an_interval_model():
    may, must = random_sets(np.random.default_rng(4), 6, 2)
    g = ListedSupport.of(intervals(may, must))
    for W in np.eye(6, dtype=bool):
        np.testing.assert_array_equal(g.meets(True, W), (must & W).any(axis=2))
        np.testing.assert_array_equal(g.meets(False, W), (may & W).any(axis=2))


def test_a_must_successor_cannot_be_avoided_and_a_possible_one_can():
    """State 0 may go to 0 and 1; the goal is to see 1 again and again."""
    may = np.array([[[1, 1]], [[1, 0]]], bool)
    labels = {"p0": np.array([False, True])}
    sure = np.array([[[0, 1]], [[1, 0]]], bool)
    open_ = np.array([[[0, 0]], [[1, 0]]], bool)
    assert almost_sure(listed(may, sure), AGAIN, labels).states.all()
    assert not almost_sure(listed(may, open_), AGAIN, labels).states.any()
    assert almost_sure(listed(may, open_), AGAIN, labels, helped=True).states.all()


def test_won_although_the_highest_colour_need_not_come_back():
    """States v (colour 2), c (4) and b (3); v goes to v or c, c to b, b to v. After b the run may
    stay in v for ever, so c is not seen again; the goal holds in either case (a gap in the proof
    of majumdar2024symbolic, Thm. 4.7, step 6)."""
    may = np.array([[[1, 1, 0]], [[0, 0, 1]], [[1, 0, 0]]], bool)
    must = may & (may.sum(axis=2, keepdims=True) == 1)
    colours = {f"p{i}": np.arange(3) == i for i in range(3)}
    goal = on_labels("Inf(1) | Fin(2)", 3)  # c again and again, or b not
    assert almost_sure(listed(may, must), goal, colours).states.all()


def test_input_labels_and_memory():
    """p1 belongs to the input: input 1 has it. The goal needs it again and again."""
    may = np.ones((2, 2, 2), bool)
    aut = on_labels("Inf(0) & Inf(1)", 2)
    r = almost_sure(
        listed(may, may), aut, {"p0": np.array([True, False])}, {"p1": np.array([False, True])}
    )
    assert r.states.all()
    s, seen = 0, set()
    for t in range(6):
        p = r.policy[t % 2, s]
        seen.add(p)
        now = [a for a, true in (("p0", t % 2 == 0), ("p1", p == 1)) if true]
        s = r.next_memory(s, now)
        assert s >= 0
    assert 1 in seen


def test_wrong_arguments():
    ok = np.zeros((2, 1, 1), int)
    no = np.zeros((2, 1), bool)
    with pytest.raises(ValueError, match="closed and lost"):
        BoxSupport((3,), (ok, ok), (ok, ok), no, no)
    with pytest.raises(ValueError, match="leaves the grid"):
        BoxSupport((2,), (ok, ok + 2), (ok, ok), no, no)
    with pytest.raises(ValueError, match="closed and lost"):
        BoxSupport((2,), (ok, ok - 1), (ok, ok), no, no)
    with pytest.raises(ValueError, match="the shape"):
        BoxSupport((2,), (ok[:, 0], ok), (ok, ok), no, no)
    with pytest.raises(ValueError, match="not a state"):
        ListedSupport(1, [0, 1, 2], [0, 5], [True, True])
    with pytest.raises(ValueError, match="fit together"):
        ListedSupport(1, [0, 1, 2], [0], [True])
    with pytest.raises(ValueError, match="one entry per pair"):
        ListedSupport(2, [0, 1], [0], [True])
