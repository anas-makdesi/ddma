"""LTLf on finite words, its automaton, and the solver for goals on prefixes."""

import itertools

import numpy as np
import pytest

from ddma.core import IntervalTransitions, parse_ltl, read_hoa
from ddma.synthesis.finite_traces import holds_on_word, prefix_automaton, prefix_probability
from ddma.synthesis.stochastic import automaton_probability

FORMULAS = (
    "a", "!a", "X a", "!(X a)", "X !a", "F a", "G a", "a U b", "a W b", "a R b", "a M b",
    "G !a & F b", "F a & F b", "F (a & X b)", "G (a -> X b)", "G (a -> F b)", "(a <-> X b)",
    "(F a) xor (G b)", "!(a U (b & X a))", "F G a", "G F a", "a U (b U a)", "true", "false",
)  # fmt: skip


def meaning(f, word, i):
    """The definition of LTLf (De Giacomo and Vardi 2013, Sec. 2), written out."""
    n, op, a = len(word), f.op, f.args

    def on(g, j):
        return meaning(g, word, j)

    after = range(i, n)
    if op in ("true", "false"):
        return op == "true"
    if op == "ap":
        return f.name in word[i]
    if op == "not":
        return not on(a[0], i)
    if op == "and":
        return on(a[0], i) and on(a[1], i)
    if op == "or":
        return on(a[0], i) or on(a[1], i)
    if op == "implies":
        return not on(a[0], i) or on(a[1], i)
    if op == "equiv":
        return on(a[0], i) == on(a[1], i)
    if op == "xor":
        return on(a[0], i) != on(a[1], i)
    if op == "X":
        return i + 1 < n and on(a[0], i + 1)
    if op == "F":
        return any(on(a[0], j) for j in after)
    if op == "G":
        return all(on(a[0], j) for j in after)

    def until(p, q, weak=False):
        return any(q(j) and all(p(k) for k in range(i, j)) for j in after) or (
            weak and all(p(k) for k in after)
        )

    p, q = (lambda j: on(a[0], j)), (lambda j: on(a[1], j))
    if op in ("U", "W"):
        return until(p, q, op == "W")
    return until(q, lambda j: p(j) and q(j), op == "R")


LETTERS = [frozenset(s) for s in ("", "a", "b", "ab")]


@pytest.mark.parametrize("text", FORMULAS)
def test_words_and_automaton_follow_the_definition(text):
    f = parse_ltl(text)
    aut = prefix_automaton(f)
    for n in (1, 2, 3, 4):
        for word in itertools.product(LETTERS, repeat=n):
            assert holds_on_word(f, word) == meaning(f, word, 0)
            s, done = 0, aut.n_states - 1
            for letter in word:
                to = [e.dst[0] for e in aut.out_edges(s) if e.guard.evaluate(letter)]
                assert len(to) <= 1  # deterministic
                if not to:
                    s = None
                    break
                s = to[0]
            assert (s == done) == any(meaning(f, word[:k], 0) for k in range(1, n + 1))


def test_next_differs_from_ltl_at_the_end():
    assert not holds_on_word("X a", [{"a"}])
    assert holds_on_word("!(X a)", [{"a"}])
    assert holds_on_word("G a", [{"a"}, {"a"}])
    with pytest.raises(ValueError, match="non-empty"):
        holds_on_word("a", [])


def test_automaton_limits():
    with pytest.raises(ValueError, match="max_propositions"):
        prefix_automaton("a & b & c", max_propositions=2)
    with pytest.raises(ValueError, match="states"):
        prefix_automaton("F (a & X X X b)", max_states=2)


def random_model(rng, n=7, m=2, width=0.1, trap=True):
    p = rng.dirichlet(np.full(n, 0.5), (n, m))
    if trap:
        p[-1] = np.eye(n)[-1]
    lo, hi = np.maximum(p - width * rng.random(p.shape), 0), np.minimum(p + width, 1)
    lo[-1], hi[-1] = p[-1], p[-1]
    return IntervalTransitions.from_dense(lo, hi)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("text", ["G !o & F d", "G !o & F d & F e", "F (d & X e)"])
def test_agrees_with_the_solver_for_all_automata(seed, text):
    rng = np.random.default_rng(seed)
    model = random_model(rng)
    labels = {k: rng.random(7) < 0.3 for k in "doe"}
    labels = {k: v & (np.arange(7) < 6) for k, v in labels.items()}
    aut = prefix_automaton(text)
    labels = {k: labels[k] for k in aut.aps}
    new = prefix_probability(model, aut, labels, tol=1e-9, max_sweeps=20000)
    old = automaton_probability(model, aut, labels)
    assert np.all(new.lower <= old.upper + 1e-9) and np.all(old.lower <= new.upper + 1e-9)
    assert np.abs(new.lower - old.lower).max() < 1e-5
    assert np.abs(new.upper - old.upper).max() < 1e-5
    # its controller really gets the lower bound, by the other solver
    check = automaton_probability(model, aut, labels, policy=new.policy)
    assert np.all(check.lower >= new.lower - 1e-6)
    # stopping early is safe
    early = prefix_probability(model, aut, labels, max_sweeps=3)
    assert np.all(early.lower <= new.lower + 1e-12) and np.all(early.upper >= new.upper - 1e-12)


def test_exact_values_of_a_small_chain():
    # from 0: stay 1/2, goal 1/4, trap 1/4, so the goal is met with probability 1/2
    P = np.array([[0.5, 0.25, 0.25], [0, 1, 0], [0, 0, 1.0]])[:, None]
    model = IntervalTransitions.from_dense(P, P)
    out = prefix_probability(
        model, prefix_automaton("F d"), {"d": np.array([False, True, False])}, tol=1e-12
    )
    np.testing.assert_allclose(out.lower, [0.5, 1, 0], atol=1e-8)
    np.testing.assert_allclose(out.upper, [0.5, 1, 0], atol=1e-8)


def test_waiting_for_ever():
    d = {"d": np.array([False, True])}
    aut = prefix_automaton("F d")
    P = np.eye(2)[:, None]  # no way to the goal from state 0: found without any iteration
    out = prefix_probability(IntervalTransitions.from_dense(P, P), aut, d)
    assert out.lower[0] == 0 and out.upper[0] == 0
    # input 0 waits, input 1 reaches the goal or falls into the trap 2: the best is 1/2, and the
    # iteration from above cannot tell, since waiting keeps the value it started with
    P = np.array([[[1.0, 0, 0], [0, 0.5, 0.5]], [[0, 1.0, 0]] * 2, [[0, 0, 1.0]] * 2])
    model = IntervalTransitions.from_dense(P, P)
    d = {"d": np.array([False, True, False])}
    out = prefix_probability(model, aut, d)
    assert out.lower[0] == pytest.approx(0.5, abs=1e-8) and out.upper[0] == 1
    assert automaton_probability(model, aut, d).upper[0] == pytest.approx(0.5, abs=1e-6)
    own = prefix_probability(model, aut, d, policy=out.policy)
    assert own.upper[0] == pytest.approx(0.5, abs=1e-8)


def test_the_controller_moves_where_nothing_is_guaranteed():
    # from 0: input 0 leads to the trap 2, input 1 to the goal 1 or the trap with unknown chances
    lo, hi = np.zeros((2, 3, 2, 3))
    lo[0, 0, 2] = hi[0, 0, 2] = 1
    hi[0, 1, 1:] = 1
    for q in (1, 2):
        lo[q, :, q] = hi[q, :, q] = 1
    model = IntervalTransitions.from_dense(lo, hi)
    out = prefix_probability(model, prefix_automaton("F d"), {"d": np.array([0, 1, 0], bool)})
    assert out.lower[0] == 0 and out.upper[0] == 1
    assert out.policy[0, 0] == 1 and out.policy[2, 0] == -1


def test_wrong_inputs():
    P = np.eye(2)[:, None]
    model = IntervalTransitions.from_dense(P, P)
    aut = prefix_automaton("F d")
    d = {"d": np.array([False, True])}
    other = read_hoa(  # an automaton of another kind
        'HOA: v1\nStates: 1\nStart: 0\nAP: 1 "d"\nacc-name: Buchi\nAcceptance: 1 Inf(0)\n'
        "--BODY--\nState: 0\n[0] 0 {0}\n[!0] 0\n--END--\n"
    )
    with pytest.raises(ValueError, match="prefix_automaton"):
        prefix_probability(model, other, d)
    with pytest.raises(ValueError, match="one value per state"):
        prefix_probability(model, aut, {"d": np.array([True])})
    P = np.array([[[0, 1.0]], [[0, 0]]])  # state 1 has no input
    blocked = IntervalTransitions.from_dense(P, P)
    with pytest.raises(ValueError, match="enabled input"):
        prefix_probability(blocked, aut, d)
    with pytest.raises(ValueError, match="policy"):
        prefix_probability(model, aut, d, policy=np.zeros((2, 5), int))
    with pytest.raises(ValueError, match="does not exist"):
        prefix_probability(model, aut, d, policy=np.full((2, aut.n_states), 3))
