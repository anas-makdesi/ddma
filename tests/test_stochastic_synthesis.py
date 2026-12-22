"""Temporal-logic goals on finite stochastic models (ddma.synthesis.stochastic, R-0103)."""

import itertools

import numpy as np
import pytest
from test_finite_stochastic import KINDS, random_model
from test_games import _automaton_on_lasso
from test_unlimited import intervals

from ddma.core import (
    CellLabels,
    ExplicitTransitions,
    IntervalTransitions,
    MarkovTransitions,
    SetValuedTransitions,
    StochasticTransitions,
    read_hoa,
)
from ddma.synthesis.omega import synthesize_omega
from ddma.synthesis.stochastic import automaton_probability, parity_automaton

#: acceptance conditions over the propositions p0, p1, ...: Büchi, co-Büchi, Rabin, generalized
#: Büchi, Streett, and nested ones; the third entry is the number of branches of the tree
CONDITIONS = [
    ("Inf(0)", 1, 1),
    ("Fin(0)", 1, 1),
    ("Fin(0) & Inf(1)", 2, 1),
    ("Inf(0) & Inf(1)", 2, 2),
    ("Fin(0) | Inf(1)", 2, 1),
    ("Inf(0) | (Fin(1) & Inf(2))", 3, 1),
    ("(Fin(0) & Inf(1)) | (Fin(1) & Inf(2))", 3, None),
    ("(Fin(0) | Inf(1)) & (Fin(2) | Inf(3))", 4, None),
]


def automaton(edges, acceptance, names):
    """``edges[s]``: list of (guard in HOA syntax, next state, sets)."""
    n_sets = 1 + max((int(c) for c in acceptance if c.isdigit()), default=-1)
    text = f"HOA: v1\nStates: {len(edges)}\nStart: 0\nAP: {len(names)} "
    text += " ".join(f'"{a}"' for a in names)
    text += f"\nAcceptance: {n_sets} {acceptance}\n--BODY--\n"
    for s, out in enumerate(edges):
        text += f"State: {s}\n"
        for guard, to, sets in out:
            text += f"[{guard}] {to} {{{' '.join(map(str, sets))}}}\n"
    return read_hoa(text + "--END--\n")


def on_labels(acceptance, k):
    """One state; the edge is in set i when p_i holds."""
    edges = []
    for b in itertools.product([0, 1], repeat=k):
        guard = "&".join(f"{'' if x else '!'}{i}" for i, x in enumerate(b))
        edges.append((guard, 0, [i for i, x in enumerate(b) if x]))
    return automaton([edges], acceptance, [f"p{i}" for i in range(k)])


ALWAYS = automaton([[("0", 0, [])]], "t", ["g"])
EVENTUALLY = automaton([[("!0", 0, []), ("0", 1, [0])], [("t", 1, [0])]], "Inf(0)", ["g"])
AGAIN = on_labels("Inf(0)", 1)

THIRD = 1 / 3


def waiting_model(clusters):
    """bahmani2026automata, Example 1 and Fig. 1 (left)."""
    if clusters:
        ends = [[[(1.0, [z])], []] for z in (2, 3)]
        first = [[(2 * THIRD, [3]), (THIRD, [2])], []]
        return SetValuedTransitions.from_clusters(
            [first, [[(1.0, [0, 1])], [(THIRD, [3]), (2 * THIRD, [2])]], *ends]
        )
    fixed = {(0, 0, 3): 2 * THIRD, (0, 0, 2): THIRD, (1, 1, 3): THIRD, (1, 1, 2): 2 * THIRD}
    moves = {k: (v, v) for k, v in fixed.items()} | {(2, 0, 2): (1, 1), (3, 0, 3): (1, 1)}
    return intervals(moves | {(1, 0, 0): (0, 1), (1, 0, 1): (0, 1)}, 4, 2)


# ------------------------------------------------------------------ examples with known values
@pytest.mark.parametrize("clusters", [False, True])
def test_reaching_the_certain_states_is_not_the_best(clusters):
    """bahmani2026automata, Example 1: visit {1, 3} again and again. Input 0 at state 1 lets the
    adversary stay (good) or move to state 0, which is won with 2/3; input 1 is won with 1/3. Only
    state 3 is won with certainty, and no controller reaches it from 1 with more than 1/3. With one
    set of next states ({0, 1}, probability 1) for input 0 this contradicts yu2025planning,
    Theorem 1, which computes 1/3."""
    model = waiting_model(clusters)
    r = automaton_probability(model, AGAIN, {"p0": [0, 1, 0, 1]})
    np.testing.assert_allclose(r.lower, [2 / 3, 2 / 3, 0, 1], atol=1e-11)
    np.testing.assert_allclose(r.limit, r.lower, atol=1e-11)
    assert r.policy[1, 0] == 0
    certain = r.lower > 1 - 1e-9
    assert certain.tolist() == [False, False, False, True]
    recipe = model.reach_avoid_probability(certain, horizon=None)
    np.testing.assert_allclose([recipe.lower[1], recipe.limit[1]], 1 / 3, atol=1e-11)


def test_an_input_that_only_wins_while_the_adversary_waits_is_not_taken():
    """Input 0 lets the adversary stay (good) or go to the bad end; input 1 is won with 1/2. The
    only answer to input 0 with mean 1/2 is to stay, which wins, but its guaranteed mean is 0:
    the step inside a class of equal values may use only inputs that guarantee the value."""
    ends = [[[(1.0, [z])], []] for z in (1, 2)]
    model = SetValuedTransitions.from_clusters([[[(1.0, [0, 2])], [(0.5, [1]), (0.5, [2])]], *ends])
    r = automaton_probability(model, AGAIN, {"p0": [1, 1, 0]})
    np.testing.assert_allclose([r.lower[0], r.limit[0]], 0.5, atol=1e-11)
    assert r.policy[0, 0] == 1
    r = automaton_probability(model, AGAIN, {"p0": [1, 1, 0]}, policy=[[0], [0], [0]])
    assert r.lower[0] == r.limit[0] == 0


@pytest.mark.parametrize(
    "good, bad, rival", [(2.99e-10, 1e-12, 0.01), (2e-9, 1e-9, 0.5), (1e-11, 1e-13, 0.3)]
)
def test_an_input_that_wins_slowly_is_found(good, bad, rival):
    """Input 1 waits and is won with probability good / (good + bad) in the end."""
    ends = [[[0, 1, 0]] * 2, [[0, 0, 1]] * 2]
    first = [[0, rival, 1 - rival], [1 - good - bad, good, bad]]
    model = MarkovTransitions.from_dense([first, *ends])
    r = automaton_probability(model, AGAIN, {"p0": [0, 1, 0]})
    assert r.policy[0, 0] == 1
    # the checked bound costs about 1e-12 per step, as for reaching without an automaton
    same = model.reach_avoid_probability(np.array([0, 1, 0], bool), horizon=None)
    np.testing.assert_allclose(r.lower[0], same.lower[0], atol=1e-9)
    assert rival < r.lower[0] <= good / (good + bad) <= r.limit[0] + 1e-9


def test_goals_that_need_memory():
    """Both ends of a line again and again: one input goes left, one right."""
    left = MarkovTransitions.from_dense([[[1, 0], [0, 1]], [[1, 0], [0, 1]]])
    r = automaton_probability(left, on_labels("Inf(0) & Inf(1)", 2), {"p0": [1, 0], "p1": [0, 1]})
    assert r.lower.tolist() == [1, 1] and r.automaton.n_states == 2
    q, s, seen = 0, 0, []
    for _ in range(10):
        p = r.policy[q, s]
        s = r.next_memory(s, ["p0"] if q == 0 else ["p1"], p)
        q = int(p)
        seen.append(q)
    assert set(seen[-4:]) == {0, 1}


def test_labels_of_inputs():
    """Input 1 may be used only finitely often, and it is the only way out of state 0."""
    model = MarkovTransitions.from_dense([[[1, 0], [0.5, 0.5]], [[0, 1], [0, 1]]])
    aut = automaton([[("0&!1", 0, [0]), ("!0&!1", 0, []), ("1", 0, [1])]], "Inf(0)&Fin(1)", "gu")
    r = automaton_probability(model, aut, {"g": [0, 1]}, {"u": [0, 1]})
    np.testing.assert_allclose(r.lower, 1, atol=1e-11)
    assert r.policy[:, 0].tolist() == [1, 0]
    # never allowed: the word has no edge
    aut = automaton([[("0&!1", 0, [0]), ("!0&!1", 0, [])]], "Inf(0)", "gu")
    r = automaton_probability(model, aut, {"g": [0, 1]}, {"u": [0, 1]})
    assert r.lower.tolist() == r.limit.tolist() == [0, 1]


def test_an_unknown_label_is_answered_by_the_adversary():
    model = MarkovTransitions.from_dense([[[1.0]]])
    unknown = CellLabels(("p0",), np.array([[False]]), np.array([[False]]))
    for aut in (AGAIN, on_labels("Fin(0)", 1)):
        r = automaton_probability(model, aut, unknown)
        assert (r.lower[0], r.limit[0], r.upper[0]) == (0, 0, 1)
    # a letter without an edge is one of the answers, but not that of a helpful adversary
    r = automaton_probability(model, automaton([[("0", 0, [])]], "t", ["p0"]), unknown)
    assert (r.lower[0], r.limit[0], r.upper[0]) == (0, 0, 1)


def test_a_state_without_inputs_fails():
    model = MarkovTransitions.from_dense([[[0.75, 0.25, 0]], [[0, 0, 0]], [[0, 0, 1]]])
    r = automaton_probability(model, on_labels("Fin(0)", 1), {"p0": [0, 0, 0]})
    assert r.lower.tolist() == [0, 0, 1] and r.policy[1, 0] == -1
    nothing = MarkovTransitions.from_dense(np.zeros((2, 1, 2)))
    r = automaton_probability(nothing, AGAIN, {"p0": [1, 1]})
    assert not r.lower.any() and not r.upper.any() and (r.policy == -1).all()


# ------------------------------------------------------------------ agreement with other solvers
@pytest.mark.parametrize("kind", KINDS)
def test_same_values_as_the_solvers_for_safety_and_reaching(kind):
    rng = np.random.default_rng(5)
    for _ in range(25):
        n, m = int(rng.integers(4, 10)), int(rng.integers(1, 4))
        model, g = random_model(kind, rng, n=n, m=m), rng.random(n) < 0.5
        a, b = automaton_probability(model, ALWAYS, {"g": g}), model.safety_probability(g, None)
        np.testing.assert_allclose([a.lower, a.upper], [b.lower, b.upper], atol=1e-10)
        # "again and again" after the target also needs that the run never gets stuck
        model, g = random_model(kind, rng, n=n, m=m, blocked=0), rng.random(n) < 0.25
        a = automaton_probability(model, EVENTUALLY, {"g": g})
        b = model.reach_avoid_probability(g, horizon=None)
        np.testing.assert_allclose([a.lower, a.upper], [b.lower, b.upper], atol=1e-10)


@pytest.mark.parametrize("acceptance, k, _", CONDITIONS)
def test_same_winning_cells_as_the_game_solver_without_probabilities(acceptance, k, _):
    rng = np.random.default_rng(6)
    aut = parity_automaton(on_labels(acceptance, k))
    for _ in range(15):
        n, m = int(rng.integers(4, 13)), int(rng.integers(1, 4))
        on = rng.random((n, m, n)) < 0.15
        on[np.arange(n)[:, None], np.arange(m), rng.integers(0, n, (n, m))] = True
        enabled = rng.random((n, m)) > 0.1
        row, to = np.nonzero((on & enabled[:, :, None]).reshape(n * m, n))
        ptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=n * m))])
        model = ExplicitTransitions(enabled, ptr, to)
        inside = rng.random((n, k)) < 0.35
        labels = CellLabels(tuple(aut.aps), inside, ~inside & (rng.random((n, k)) > 0.2))
        r = automaton_probability(SetValuedTransitions.from_transitions(model), aut, labels)
        s = synthesize_omega(model, aut, {a: None for a in aut.aps}, labels=labels)
        np.testing.assert_array_equal(r.lower, s.winning_cells().astype(float))
        np.testing.assert_array_equal(r.limit, r.lower)


# ---------------------------------------------------------------- all controllers and adversaries
def corners(model, pair):
    """The corner points of the set of distributions of a pair, from its definition."""
    n, found = model.n_states, set()
    if isinstance(model, SetValuedTransitions):
        ptr, prob, mptr, members = model.table()
        cs = range(ptr[pair], ptr[pair + 1])
        for picks in itertools.product(*(members[mptr[c] : mptr[c + 1]] for c in cs)):
            g = np.zeros(n)
            np.add.at(g, list(picks), prob[ptr[pair] : ptr[pair + 1]])
            found.add(tuple(g))
        return np.array(sorted(found))
    ptr, idx, *b = model.table()
    s = slice(ptr[pair], ptr[pair + 1])
    to, low, up = idx[s], b[0][s], b[-1][s]
    for order in itertools.permutations(range(to.size)):
        x, left = low.copy(), 1 - low.sum()
        for i in order:
            d = min(left, up[i] - low[i])
            x[i], left = x[i] + d, left - d
        g = np.zeros(n)
        g[to] = x
        found.add(tuple(np.round(g, 14)))
    return np.array(sorted(found))


def chain_values(P, colours, acceptance, k):
    """Per Markov chain (first axis of ``P``) and state the probability that the colours seen
    infinitely often are accepted. ``colours`` (states, k)."""
    n = P.shape[-1]
    reach = (P > 0) | np.eye(n, dtype=bool)
    for _ in range(4):  # paths of up to 16 steps
        reach = (reach[..., None, :] & np.swapaxes(reach, -1, -2)[:, None]).any(-1)
    ends = (~reach | np.swapaxes(reach, -1, -2)).all(-1)
    seen = (reach[..., None] & colours).any(-2)
    accepted = np.array(
        [acceptance.accepts({i for i in range(k) if b >> i & 1}) for b in range(2**k)]
    )
    good = ends & accepted[seen @ (1 << np.arange(k))]
    A = np.where(ends[..., None], 0, P)
    return np.linalg.solve(np.eye(n) - A, good[..., None].astype(float))[..., 0]


@pytest.mark.parametrize("kind", ["interval", "clusters"])
@pytest.mark.parametrize("acceptance, k, _", CONDITIONS)
def test_against_every_controller_and_every_adversary(kind, acceptance, k, _):
    """Three states and one or two memory states. For each controller that uses the memory of
    the automaton, and each adversary that picks a corner of the set per state and memory, the
    chain is evaluated from the definition (states that a run visits again and again, linear
    equations), with the original condition on the labels."""
    rng = np.random.default_rng(100 + k)
    aut = on_labels(acceptance, k)
    n, checked = 3, 0
    for _ in range(40):
        if kind == "interval":
            low = np.zeros((n, 2, n))
            up = np.zeros((n, 2, n))
            for q, p in np.ndindex(n, 2):
                to = rng.choice(n, 2, replace=False)
                x = rng.integers(0, 5) / 4
                w = rng.choice([0, 0.25, 0.5])
                low[q, p, to] = np.maximum([x - w, 1 - x - w], 0)
                up[q, p, to] = np.minimum([x + w, 1 - x + w], 1)
            low[2], up[2] = [[0, 0, 1]] * 2, [[0, 0, 1]] * 2
            model = IntervalTransitions.from_dense(low, up)
        else:
            pairs = [
                [
                    [(x, rng.choice(n, rng.integers(1, 3), replace=False).tolist()) for x in w]
                    for w in ([0.25, 0.75], [1.0])
                ]
                for _ in range(n - 1)
            ]
            model = SetValuedTransitions.from_clusters([*pairs, [[(1.0, [2])]] * 2])
        mask = rng.random((n, k)) < 0.5
        r = automaton_probability(model, aut, {f"p{i}": mask[:, i] for i in range(k)})
        n_s = r.automaton.n_states
        if n_s > 2:
            continue
        after = np.array(
            [
                [r.next_memory(s, [f"p{i}" for i in range(k) if mask[q, i]], 0) for s in range(n_s)]
                for q in range(n)
            ]
        )
        # corner points per pair, moved to the product states q * n_s + s
        options = {}
        for q, s, p in np.ndindex(n, n_s, 2):
            c = corners(model, q * 2 + p)
            big = np.zeros((len(c), n * n_s))
            big[:, np.arange(n) * n_s + after[q, s]] = c
            options[q * n_s + s, p] = big
        colours = np.repeat(mask, n_s, axis=0)
        best = np.zeros(n)
        most = np.zeros(n)
        for policy in itertools.product([0, 1], repeat=(n - 1) * n_s):
            policy = (*policy, *[0] * n_s)
            rows = [options[i, p] for i, p in enumerate(policy)]
            pick = np.indices([len(x) for x in rows]).reshape(len(rows), -1)
            P = np.stack([x[j] for x, j in zip(rows, pick, strict=True)], axis=1)
            v = chain_values(P, colours, aut.acceptance, k)[:, ::n_s]
            best, most = np.maximum(best, v.min(axis=0)), np.maximum(most, v.max(axis=0))
        np.testing.assert_allclose(r.lower, best, atol=1e-8)
        np.testing.assert_allclose(r.limit, best, atol=1e-8)
        np.testing.assert_allclose(r.upper, most, atol=1e-8)
        checked += 1
    assert checked >= 5 or k > 2


# ------------------------------------------------------------------ larger random models
def leaking_game(rng, n, m, clusters):
    """Moves near the state; some leak to a good end (n) or a bad end (n + 1)."""

    def near(q, k):
        return np.unique((rng.integers(-2, 3, k) + q) % n).tolist()

    rows = []
    for q in range(n):
        row = []
        for _ in range(m):
            if rng.random() < 0.5:
                row.append([(1.0, near(q, 3))])
                continue
            w, a = rng.choice([1, 2, 3]) / 8, rng.choice([0, 1, 2, 3, 4]) / 4
            parts = [(1 - w, near(q, 2)), (w * a, [n]), (w * (1 - a), [n + 1])]
            row.append([x for x in parts if x[0] > 0])
        rows.append(row)
    model = SetValuedTransitions.from_clusters([*rows, *([[(1.0, [z])]] * m for z in (n, n + 1))])
    return model if clusters else model.to_intervals()[0]


@pytest.mark.parametrize("acceptance, k, branches", CONDITIONS)
def test_the_bounds_meet_and_belong_to_the_returned_controller(acceptance, k, branches):
    rng = np.random.default_rng(7)
    aut = on_labels(acceptance, k)
    assert branches in (None, parity_automaton(aut).n_states)
    letters = [{i for i in range(k) if b >> i & 1} for b in range(2**k)]
    good = next(x for x in letters if aut.acceptance.accepts(x))
    bad = next(x for x in letters if not aut.acceptance.accepts(x))
    between = 0
    for i in range(24):
        n = int(rng.integers(3, 16))
        model = leaking_game(rng, n, int(rng.integers(1, 4)), bool(i % 2))
        inside = rng.random((n + 2, k)) < 0.35
        outside = ~inside & (rng.random((n + 2, k)) > 0.1)
        for z, x in ((n, good), (n + 1, bad)):
            inside[z] = [j in x for j in range(k)]
            outside[z] = ~inside[z]
        labels = CellLabels(tuple(aut.aps), inside, outside)
        r = automaton_probability(model, aut, labels)
        assert np.all(r.lower <= r.limit + 1e-10) and np.all(r.limit <= r.upper + 1e-12)
        np.testing.assert_allclose(r.limit, r.lower, atol=1e-8)
        same = automaton_probability(model, aut, labels, policy=r.policy)
        np.testing.assert_allclose(same.lower, r.lower, atol=1e-9)
        between += np.sum((r.lower > 1e-6) & (r.lower < 1 - 1e-6))
    assert between > 50


def test_a_worse_controller_gets_its_own_bounds():
    model = waiting_model(False)
    r = automaton_probability(model, AGAIN, {"p0": [0, 1, 0, 1]}, policy=[[0], [1], [0], [0]])
    np.testing.assert_allclose([r.lower[1], r.limit[1], r.upper[1]], 1 / 3, atol=1e-11)
    r = automaton_probability(model, AGAIN, {"p0": [0, 1, 0, 1]}, policy=[[1], [-1], [0], [0]])
    assert r.lower.tolist() == [0, 0, 0, 1]  # input 1 is not enabled in state 0


# ------------------------------------------------------------------ the parts
@pytest.mark.parametrize("acceptance, k, _", CONDITIONS)
def test_the_parity_automaton_has_the_same_language(acceptance, k, _):
    rng = np.random.default_rng(8)
    aut = on_labels(acceptance, k)
    parity = parity_automaton(aut)
    assert parity.is_deterministic() and all(len(e.acc) == 1 for e in parity.edges)

    def word(length):
        return [{f"p{i}" for i in range(k) if rng.random() < 0.4} for _ in range(length)]

    for _ in range(300):
        u, v = word(rng.integers(0, 4)), word(rng.integers(1, 6))
        assert _automaton_on_lasso(aut, u, v) == _automaton_on_lasso(parity, u, v)


@pytest.mark.parametrize("kind", KINDS)
def test_embedded_model(kind):
    """Every pair of the new model has the means of the pair it comes from."""
    rng = np.random.default_rng(9)
    model = random_model(kind, rng, n=5, m=2, blocked=0)
    pairs = rng.integers(0, 10, 12)
    at = np.sort(rng.choice(5 * 3 * 4, 12, replace=False))
    shift = rng.integers(0, 3, 12)
    big = model.embedded(4, at, pairs, 3, shift)
    assert (big.n_states, big.n_inputs) == (15, 4)
    assert np.flatnonzero(big.enabled_mask.ravel()).tolist() == at.tolist()
    V = rng.random(15)
    for highest in (False, True):
        want = [model.mean(V[s::3], highest, [k])[0] for k, s in zip(pairs, shift, strict=True)]
        np.testing.assert_allclose(big.mean(V, highest, at), want, atol=1e-14)
    with pytest.raises(ValueError, match="increasing"):
        model.embedded(4, at[::-1], pairs, 3, shift)
    with pytest.raises(ValueError, match="out of range"):
        model.embedded(4, at + 60, pairs, 3, shift)
    with pytest.raises(NotImplementedError, match="embedded"):
        StochasticTransitions.embedded(model, 4, at, pairs, 3, shift)


def test_wrong_arguments():
    model = waiting_model(False)
    with pytest.raises(ValueError, match="one value per state"):
        automaton_probability(model, AGAIN, {"p0": [1, 0]})
    with pytest.raises(ValueError, match="one value per input"):
        automaton_probability(model, AGAIN, None, {"p0": [1, 0, 0]})
    with pytest.raises(ValueError, match="4 states"):
        automaton_probability(model, AGAIN, CellLabels(("p0",), *np.zeros((2, 3, 1), bool)))
    with pytest.raises(ValueError, match="does not exist"):
        automaton_probability(model, AGAIN, {"p0": [1] * 4}, policy=[[2]] * 4)
    with pytest.raises(ValueError, match="integers"):
        automaton_probability(model, AGAIN, {"p0": [1] * 4}, policy=[0] * 4)
    both = automaton([[("t", 0, []), ("0", 0, [0])]], "Inf(0)", ["p0"])
    with pytest.raises(ValueError, match="deterministic"):
        automaton_probability(model, both, {"p0": [1] * 4})


def test_running_example_of_asadi_et_al():
    """asadi2026qualitative, Fig. 1 and the examples of Secs. 3.1 to 3.3: input a moves from s_i to
    s_{i+1} or s_5, with a pair of probabilities within 0.2 (Euclidean norm) of (1/2, 1/2),
    which for two next states is an interval; b waits. The states won with certainty for the
    priorities 1 at s_2 and s_4, 2 elsewhere (largest priority, even wins) are {s_1, s_5}."""
    w = 0.2 / np.sqrt(2)
    moves = {(q, 0, t): (0.5 - w, 0.5 + w) for q in range(3) for t in (q + 1, 4)}
    model = intervals(moves | {(q, 1, q): (1, 1) for q in (0, 1, 3, 4)}, 5, 2)
    even = {"p0": [1, 0, 1, 0, 1]}
    r = automaton_probability(model, AGAIN, even)
    np.testing.assert_allclose(r.limit, r.lower, atol=1e-11)
    assert np.flatnonzero(r.lower == 1).tolist() == [0, 4]
    # the other values, by hand: s_4 is lost, s_3 wins when it moves to s_5
    np.testing.assert_allclose(r.lower[2], 0.5 - w, atol=1e-11)
    np.testing.assert_allclose(r.lower[1], (0.5 - w) + (0.5 + w) * (0.5 - w), atol=1e-11)
