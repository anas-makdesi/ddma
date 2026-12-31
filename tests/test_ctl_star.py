"""Tests of ddma.synthesis.ctl_star: parsing, and answers compared with the definition."""

import itertools

import numpy as np
import pytest

from ddma.core.finite_model.finite import ExplicitTransitions
from ddma.methods.bisimulation_learning import _along_quotient
from ddma.synthesis.ctl_star import CTLStarFormula, check_ctl_star, parse_ctl_star


def graph(rows, n_inputs=1):
    ptr = np.cumsum([0, *(len(r) for r in rows)])
    return ExplicitTransitions(
        np.ones((len(rows) // n_inputs, n_inputs), bool), ptr, np.array(sum(rows, []))
    )


def random_graph(rng, n):
    rows = [sorted(rng.choice(n, rng.integers(1, 3), replace=False).tolist()) for _ in range(n)]
    return rows, {k: rng.integers(0, 2, n).astype(bool) for k in "ab"}


def lassos(rows, start, most):
    """All runs from ``start`` that visit at most ``most`` positions and then repeat: the
    positions' states and the position that follows the last one."""

    def go(run):
        for back, s in enumerate(run):
            if s in rows[run[-1]]:
                yield tuple(run), back
        if len(run) < most:
            for t in rows[run[-1]]:
                yield from go([*run, t])

    yield from go([start])


@pytest.mark.parametrize(
    "text, full",
    [
        ("AG a", "A G a"),
        ("EGFa", "EGFa"),  # a name
        ("EGF a", "E G F a"),
        ("A [ a U b ]", "A (a U b)"),
        ("[] <> a", "G F a"),
        ("! E X a & b -> c", "((!E X a & b) -> c)"),
        ("a V b", "(a R b)"),
        ('"x > 1" | "AG"', '("x > 1" | "AG")'),
        ("a U b U c", "(a U (b U c))"),
        ("a <-> b xor false", "(a <-> (b xor false))"),
    ],
)
def test_parse(text, full):
    f = parse_ctl_star(text)
    assert str(f) == full
    assert parse_ctl_star(str(f)) == f and parse_ctl_star(f) is f


@pytest.mark.parametrize("text", ["a &", "(a", "a b", "a U", "a $ b", "A"])
def test_parse_errors(text):
    with pytest.raises(ValueError):
        parse_ctl_star(text)


def test_formula_nodes():
    with pytest.raises(ValueError, match="arguments"):
        CTLStarFormula("U", (CTLStarFormula("true"),))
    with pytest.raises(ValueError, match="name"):
        CTLStarFormula("ap")
    f = parse_ctl_star("E (a U X b) & c")
    assert f.atoms() == {"a", "b", "c"} and f.uses_next() and f.is_state_formula()
    assert not parse_ctl_star("F E X a").is_state_formula()


@pytest.mark.parametrize("path", [
    "F a", "G a", "a U b", "a W b", "a R b", "a M b", "X a", "G F a", "F G a", "F a & F b",
    "G F a & F G b", "G (a -> F b)", "(F a) xor (G b)", "(a U b) <-> X a", "F (a & X (b U a))",
    "G F a & G F b & G F !a",
])  # fmt: skip
def test_some_run_against_all_lassos(path):
    """``E path`` holds exactly when one of the runs that end in a cycle satisfies the path
    formula, which the reader of single runs decides."""
    rng = np.random.default_rng(3)
    f = parse_ctl_star(path)
    for _ in range(6):
        rows, sets = random_graph(rng, 3)
        got = check_ctl_star(graph(rows), CTLStarFormula("E", (f,)), sets)
        for s in range(3):
            found = False
            for run, back in lassos(rows, s, 7):
                g = (*range(1, len(run)), back)
                obs = [{k for k in "ab" if sets[k][q]} for q in run]
                if _along_quotient(f, g, obs)[0]:
                    found = True
                    break
            assert got[s] == found, (path, rows, s)
        every = check_ctl_star(graph(rows), f, sets)  # a path formula: all runs
        assert np.array_equal(
            every,
            ~check_ctl_star(
                graph(rows), CTLStarFormula("E", (parse_ctl_star(f"!({path})"),)), sets
            ),
        )


@pytest.mark.parametrize("seed", range(8))
def test_ctl_by_fixed_points(seed):
    """EF, EG, AF, AG, E[U] agree with their fixed points."""
    rows, sets = random_graph(np.random.default_rng(seed), 6)
    a, b = sets["a"], sets["b"]

    def pre(z):
        return np.array([any(z[t] for t in r) for r in rows])

    def fix(step, z):
        while not np.array_equal(z, step(z)):
            z = step(z)
        return z

    no, yes = np.zeros(6, bool), np.ones(6, bool)
    want = {
        "EF a": fix(lambda z: a | pre(z), no),
        "EG a": fix(lambda z: a & pre(z), yes),
        "AF a": ~fix(lambda z: ~a & pre(z), yes),
        "AG a": ~fix(lambda z: ~a | pre(z), no),
        "E [ a U b ]": fix(lambda z: b | (a & pre(z)), no),
        "EX a": pre(a),
    }
    for text, mask in want.items():
        assert np.array_equal(check_ctl_star(graph(rows), text, sets), mask), text


def test_nested_quantifiers():
    # 0 can wait for ever or go to 1, which has b and stays; 2 goes to 0
    g, sets = graph([[0, 1], [1], [0]]), {"b": np.array([False, True, False])}
    for text, want in [
        ("AG EF b", (1, 1, 1)),
        ("AF b", (0, 1, 0)),
        ("E G F E X b", (1, 1, 1)),
        ("A F A G b", (0, 1, 0)),
        ("E G (!b & E F b)", (1, 0, 1)),
        ("A G F b", (0, 1, 0)),
        ("true -> !false", (1, 1, 1)),
    ]:
        assert check_ctl_star(g, text, sets).tolist() == list(map(bool, want)), text


def test_inputs_are_branches_and_errors():
    two = graph([[0], [1], [1], [1]], n_inputs=2)  # state 0: input 0 stays, input 1 goes on
    b = {"b": np.array([False, True])}
    assert check_ctl_star(two, "EG !b & EF b", b).tolist() == [True, False]
    with pytest.raises(ValueError, match="unknown"):
        check_ctl_star(two, "F c", b)
    with pytest.raises(ValueError, match="mask"):
        check_ctl_star(two, "F b", {"b": np.array([0, 1])})
    with pytest.raises(ValueError, match="without a successor"):
        stuck = ExplicitTransitions(np.array([[True], [False]]), np.array([0, 1, 1]), np.array([0]))
        check_ctl_star(stuck, "F b", b)
    many = "X " * 10 + "b"
    with pytest.raises(ValueError, match="temporal parts"):
        check_ctl_star(two, f"E ({many})", b)


def test_simplified_operators_agree_on_all_labels():
    """W, M, R written with U and G."""
    for bits in itertools.islice(itertools.product((False, True), repeat=6), 0, None, 3):
        sets = {"a": np.array(bits[:3]), "b": np.array(bits[3:])}
        g = graph([[1, 2], [0], [2, 0]])
        for left, right in [
            ("a W b", "(a U b) | G a"),
            ("a M b", "b U (a & b)"),
            ("a R b", "(b U (a & b)) | G b"),
        ]:
            one, two = (check_ctl_star(g, f"E ({t})", sets) for t in (left, right))
            assert np.array_equal(one, two)


def test_same_answers_as_the_ctl_checker():
    """On formulas of computation tree logic both checkers agree."""
    from ddma.synthesis.ctl import check_ctl

    rng = np.random.default_rng(3)
    texts = ["AG (!a | EF b)", "E [ a U AG b ]", "AF EG a", "A [ a U EX b ]", "EG !b & AX a"]
    for _ in range(40):
        rows, props = random_graph(rng, 6)
        for text in texts:
            star = check_ctl_star(graph(rows), text, props)
            assert np.array_equal(star, check_ctl(graph(rows), text, props, exact=True).yes), text
