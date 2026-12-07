"""Specification records (roadmap MS.1): LTL formulas, negation normal form, HOA automata,
conservative cell labels and the partly-inside region."""

import itertools
from pathlib import Path

import numpy as np
import pytest

import ddma.benchmarks as B
from ddma import RectangularPartition
from ddma.core import (
    Acceptance,
    Automaton,
    Box,
    BoxTests,
    CellLabels,
    Edge,
    EmptySet,
    FinitePointPartition,
    FiniteSet,
    Formula,
    TemporalSpecification,
    UnionSet,
    box_tests,
    has,
    label_cells,
    parse_ltl,
    read_hoa,
)

# ---------------------------------------------------------------------- a reference LTL checker


def _check(f: Formula, word, loop: int) -> np.ndarray:
    """Truth of ``f`` at every position of the lasso word ``word[:loop] (word[loop:])^w``
    (each letter a set of true propositions), by fixed points over the finite positions."""
    n = len(word)
    nxt = np.array([i + 1 if i + 1 < n else loop for i in range(n)])
    op, a = f.op, f.args
    if op == "true":
        return np.ones(n, bool)
    if op == "false":
        return np.zeros(n, bool)
    if op == "ap":
        return np.array([f.name in w for w in word])
    if op == "not":
        return ~_check(a[0], word, loop)
    if op == "X":
        return _check(a[0], word, loop)[nxt]
    if op == "F":  # true U x, least fixed point
        x = _check(a[0], word, loop)
        return _fix(lambda v: x | v[nxt], n, least=True)
    if op == "G":  # false R x, greatest fixed point
        x = _check(a[0], word, loop)
        return _fix(lambda v: x & v[nxt], n, least=False)
    x, y = _check(a[0], word, loop), _check(a[1], word, loop)
    if op == "and":
        return x & y
    if op == "or":
        return x | y
    if op == "implies":
        return ~x | y
    if op == "equiv":
        return x == y
    if op == "xor":
        return x != y
    if op == "U":
        return _fix(lambda v: y | (x & v[nxt]), n, least=True)
    if op == "W":
        return _fix(lambda v: y | (x & v[nxt]), n, least=False)
    if op == "R":
        return _fix(lambda v: y & (x | v[nxt]), n, least=False)
    if op == "M":
        return _fix(lambda v: y & (x | v[nxt]), n, least=True)
    raise AssertionError(op)


def _fix(step, n, least):
    v = np.zeros(n, bool) if least else np.ones(n, bool)
    for _ in range(n + 2):
        v = step(v)
    return v


def _random_formula(rng, depth, aps=("a", "b", "c")):
    if depth == 0 or rng.random() < 0.2:
        r = rng.random()
        if r < 0.1:
            return Formula.true() if rng.random() < 0.5 else Formula.false()
        return Formula.ap(aps[rng.integers(len(aps))])
    ops = ["not", "X", "F", "G", "and", "or", "implies", "equiv", "xor", "U", "R", "W", "M"]
    op = ops[rng.integers(len(ops))]
    if op in ("not", "X", "F", "G"):
        return Formula(op, (_random_formula(rng, depth - 1, aps),))
    return Formula(op, (_random_formula(rng, depth - 1, aps), _random_formula(rng, depth - 1, aps)))


def _random_word(rng, aps=("a", "b", "c")):
    n = int(rng.integers(1, 7))
    word = [frozenset(p for p in aps if rng.random() < 0.5) for _ in range(n)]
    return word, int(rng.integers(n))


# ---------------------------------------------------------------------- parser


def test_parse_spot_syntax_and_priorities():
    assert parse_ltl("!a U b & c") == parse_ltl("((!a) U b) & c")
    assert parse_ltl("a -> b -> c") == parse_ltl("a -> (b -> c)")  # right associative
    assert parse_ltl("a U b U c") == parse_ltl("a U (b U c)")
    assert parse_ltl("a | b & c") == parse_ltl("a | (b & c)")
    assert parse_ltl("a xor b | c") == parse_ltl("a xor (b | c)")
    assert parse_ltl("a -> b xor c") == parse_ltl("a -> (b xor c)")
    assert parse_ltl("GFa") == parse_ltl("G F a")  # Spot's reading of GFa
    assert parse_ltl("[]<> a") == parse_ltl("G F a")
    assert parse_ltl("a V b") == parse_ltl("a R b")
    assert parse_ltl("a && b || c") == parse_ltl("a & b | c") == parse_ltl("a /\\ b \\/ c")
    assert parse_ltl("a => b") == parse_ltl("a --> b") == parse_ltl("a -> b")
    assert parse_ltl("a <=> b") == parse_ltl("a <-> b")
    assert parse_ltl("~a") == parse_ltl("!a")
    assert parse_ltl("true & 1") == Formula("and", (Formula.true(), Formula.true()))
    assert parse_ltl("FALSE | 0") == Formula("or", (Formula.false(), Formula.false()))
    assert parse_ltl("X0") == Formula.ap("X0")  # F, G, X followed by a digit: a name
    assert parse_ltl('"Fuel" U "a b"').atoms() == {"Fuel", "a b"}
    f = parse_ltl("G !avoid & G F target1 & G F target2")
    assert f.atoms() == {"avoid", "target1", "target2"}


@pytest.mark.parametrize("bad", ["", "a &", "(a", "a b", "U a", "a $ b", ")", "a U"])
def test_parse_errors(bad):
    with pytest.raises(ValueError):
        parse_ltl(bad)


def test_text_round_trip_and_dict():
    rng = np.random.default_rng(0)
    for _ in range(300):
        f = _random_formula(rng, 4, aps=("a", "Fb", "x y", "U"))
        assert parse_ltl(f.to_spot()) == f
        assert Formula.from_dict(f.to_dict()) == f
    assert str(parse_ltl("G !avoid & G F target1")) == "G !avoid & G F target1"


def test_formula_validation():
    with pytest.raises(ValueError):
        Formula("until", ())
    with pytest.raises(ValueError):
        Formula("and", (Formula.true(),))
    with pytest.raises(ValueError):
        Formula("ap", ())
    with pytest.raises(TypeError):
        Formula("not", ("a",))


# ---------------------------------------------------------------------- negation normal form


def test_nnf_is_equivalent_on_random_words():
    """NNF (release PNF, Baier-Katoen Def. 5.23) keeps the meaning: compared with a direct
    fixed-point check on random ultimately periodic words."""
    rng = np.random.default_rng(1)
    for _ in range(400):
        f = _random_formula(rng, 4)
        g = f.nnf()
        assert g.is_nnf()
        assert g.atoms() <= f.atoms()
        for _ in range(5):
            word, loop = _random_word(rng)
            assert np.array_equal(_check(f, word, loop), _check(g, word, loop)), (f, g)


def test_nnf_rules():
    n = lambda s: parse_ltl(s).nnf()  # noqa: E731
    assert n("!(a U b)") == parse_ltl("!a R !b")
    assert n("!(a R b)") == parse_ltl("!a U !b")
    assert n("!(a W b)") == parse_ltl("!a M !b")
    assert n("!(a M b)") == parse_ltl("!a W !b")
    assert n("!G a") == parse_ltl("F !a")
    assert n("!F a") == parse_ltl("G !a")
    assert n("!X a") == parse_ltl("X !a")
    assert n("!!a") == parse_ltl("a")
    assert n("a -> b") == parse_ltl("!a | b")
    assert n("!true") == Formula.false()
    assert n("G !avoid & G F target1") == parse_ltl("G !avoid & G F target1")
    assert n("G(a -> F b)").literals() == {"!a", "b"}
    assert n("a <-> b").literals() == {"a", "b", "!a", "!b"}
    with pytest.raises(ValueError):
        parse_ltl("!(a & b)").literals()


def test_boolean_evaluation():
    g = parse_ltl("a & !b | c")
    for bits in itertools.product([False, True], repeat=3):
        val = {p for p, v in zip("abc", bits) if v}
        assert g.evaluate(val) == ((bits[0] and not bits[1]) or bits[2])
    h = g.nnf()
    assert h.holds({"a", "!b"}) and not h.holds({"a"}) and h.holds({"c"})
    with pytest.raises(ValueError):
        parse_ltl("F a").evaluate({"a"})
    with pytest.raises(ValueError):
        parse_ltl("a -> b").holds({"a"})  # not in negation normal form
    assert parse_ltl("!(a & b)").nnf().holds({"!a"})


def test_holds_is_sound_for_every_completion():
    """Conservative evaluation (elementary lemma on the Specifications page): a guard that
    holds on a set of literals holds for every total valuation consistent with them."""
    rng = np.random.default_rng(2)
    aps = ("a", "b", "c")
    for _ in range(300):
        g = _random_formula(rng, 3, aps)
        while not g.is_boolean():
            g = _random_formula(rng, 3, aps)
        state = rng.integers(3, size=3)  # 0: only "!p", 1: only "p", 2: neither (partly)
        lits = {p for p, s in zip(aps, state) if s == 1} | {
            "!" + p for p, s in zip(aps, state) if s == 0
        }
        if g.nnf().holds(lits):
            free = [p for p, s in zip(aps, state) if s == 2]
            fixed = {p for p, s in zip(aps, state) if s == 1}
            for bits in itertools.product([False, True], repeat=len(free)):
                val = fixed | {p for p, v in zip(free, bits) if v}
                assert g.evaluate(val)


# ---------------------------------------------------------------------- HOA automata

# the examples of the HOA format document (https://adl.github.io/hoaf/, "Examples"), and a
# co-safe automaton "visit target1, then strictly later target2, avoid untouched until then"
# (terminal Buchi, its formula in the name: line); shared with
# the MATLAB tests (matlab/tests/make_reference_specifications.py)
HOA_DIR = Path(__file__).resolve().parent / "data" / "hoa"
RABIN_EXPLICIT = (HOA_DIR / "rabin_explicit.hoa").read_text()
RABIN_IMPLICIT = (HOA_DIR / "rabin_implicit.hoa").read_text()
TGBA_ALIASES = (HOA_DIR / "tgba_aliases.hoa").read_text()
STATE_LABELS = (HOA_DIR / "state_labels.hoa").read_text()
SEQUENCE = (HOA_DIR / "sequence.hoa").read_text()


def test_hoa_explicit_labels():
    A = read_hoa(RABIN_EXPLICIT)
    assert A.n_states == 2 and A.initial == ((0,),) and A.aps == ("a", "b")
    assert A.n_sets == 2 and str(A.acceptance) == "Fin(0) & Inf(1)"
    assert A.acc_name == ("Rabin", "1") and A.state_names == ("a U b", None)
    assert [(e.src, e.dst, e.acc) for e in A.edges] == [
        (0, (0,), {0}),
        (0, (1,), {0}),
        (1, (1,), {1}),
    ]
    assert A.edges[0].guard == parse_ltl("a & !b")
    assert A.acceptance_kind == "parity_min_odd"  # Rabin 1 is also parity min odd 2
    assert A.is_deterministic() and not A.is_complete()  # no edge for !a & !b from 0
    assert [e.dst for e in A.step(0, {"a"})] == [(0,)]
    assert A.step(0, set()) == ()  # not complete from state 0 on !a & !b
    # the acceptance condition decides runs by the sets seen infinitely often
    assert A.acceptance.accepts({1}) and not A.acceptance.accepts({0, 1})


def test_hoa_implicit_labels_and_state_acceptance():
    A = read_hoa(RABIN_IMPLICIT)
    assert A.n_states == 3 and len(A.edges) == 12
    # implicit label i: proposition j is true iff bit j of i is set
    e = A.out_edges(0)
    assert [x.dst for x in e] == [(2,), (0,), (1,), (1,)]
    assert e[1].guard == parse_ltl("a & !b") and e[2].guard == parse_ltl("!a & b")
    assert all(x.acc == {0} for x in e)  # state acceptance moved to the edges
    assert all(x.acc == {1} for x in A.out_edges(1))
    assert A.is_deterministic() and A.is_complete()


def test_hoa_aliases_and_generalized_buchi():
    A = read_hoa(TGBA_ALIASES)
    assert A.name == "GFa & GF(b & c)"
    assert A.acceptance_kind == "generalized_buchi"
    assert A.edges[3].guard == parse_ltl("a & (b & c)")
    assert A.is_deterministic() and A.is_complete()


def test_hoa_state_labels_nondeterministic():
    A = read_hoa(STATE_LABELS)
    assert A.initial == ((0,), (1,)) and A.acceptance_kind == "buchi"
    assert all(e.guard == parse_ltl("a") for e in A.out_edges(0))
    assert all(e.guard == parse_ltl("!a") and e.acc == frozenset() for e in A.out_edges(1))
    assert not A.is_deterministic()


def test_hoa_write_read_round_trip():
    from dataclasses import replace

    for text in (RABIN_EXPLICIT, RABIN_IMPLICIT, TGBA_ALIASES, STATE_LABELS, SEQUENCE):
        A = read_hoa(text)
        B2 = read_hoa(A.to_hoa())
        assert replace(B2, properties=()) == replace(A, properties=())
    # properties that describe the body are replaced by the style to_hoa writes
    S = read_hoa(SEQUENCE)
    assert S.properties == ("trans-labels", "explicit-labels", "deterministic")
    assert read_hoa(S.to_hoa()).properties == (
        "deterministic",
        "trans-labels",
        "explicit-labels",
        "trans-acc",
    )
    text = STATE_LABELS.replace(
        "acc-name: Buchi", "properties: state-labels state-acc\nacc-name: Buchi"
    )
    W = read_hoa(read_hoa(text).to_hoa())
    assert "state-labels" not in W.properties and "state-acc" not in W.properties


def test_hoa_sequence_matches_its_formula():
    """The test automaton accepts exactly the words of the formula in its name: line
    (terminal Buchi: accepted iff the accepting sink is reached), on random lasso words."""
    A = read_hoa(SEQUENCE)
    f = parse_ltl(A.name)
    rng = np.random.default_rng(4)
    aps = ("avoid", "target1", "target2")
    for _ in range(2000):
        word, loop = _random_word(rng, aps)
        s, n = 0, len(word)
        reached = False
        for i in range(n + 3 * n):  # long enough to pass the loop twice
            letter = word[i] if i < n else word[loop + (i - n) % (n - loop)]
            es = A.step(s, letter)
            if not es:
                break
            s = es[0].dst[0]
            if s == 2:
                reached = True
                break
        assert reached == bool(_check(f, word, loop)[0]), (word, loop)


def test_hoa_sequence_and_conservative_steps():
    A = read_hoa(SEQUENCE)
    assert A.tool == ("hand-written", "1") and A.acceptance_kind == "buchi"
    assert A.is_deterministic() and not A.is_complete()
    # on a cell inside target1 and disjoint from avoid the automaton moves to state 1
    assert [e.dst for e in A.step_conservative(0, {"target1", "!avoid", "!target2"})] == [(1,)]
    # a cell that only partly meets target1 (neither literal): the move "stay" needs !target1,
    # the move "advance" needs target1, so no move is sure
    assert A.step_conservative(0, {"!avoid", "!target2"}) == ()
    # a cell meeting the obstacle enables nothing (conservative)
    assert A.step_conservative(0, {"target1"}) == ()


def test_hoa_parity_kinds_follow_the_format_document():
    canon = {
        "parity_min_odd": [("f", 0), ("Fin(0)", 1), ("Fin(0) & Inf(1)", 2),
                           ("Fin(0) & (Inf(1) | Fin(2))", 3)],
        "parity_min_even": [("t", 0), ("Inf(0)", 1), ("Inf(0) | Fin(1)", 2),
                            ("Inf(0) | (Fin(1) & Inf(2))", 3)],
        "parity_max_odd": [("Inf(1) | Fin(0)", 2), ("Fin(2) & (Inf(1) | Fin(0))", 3),
                           ("Inf(3) | (Fin(2) & (Inf(1) | Fin(0)))", 4)],
        "parity_max_even": [("Fin(1) & Inf(0)", 2), ("Inf(2) | (Fin(1) & Inf(0))", 3)],
    }  # fmt: skip
    for kind, cases in canon.items():
        for acc, n in cases:
            text = f"HOA: v1\nStates: 1\nStart: 0\nAcceptance: {n} {acc}\n--BODY--\n"
            text += "State: 0\n[t] 0\n--END--\n"
            A = read_hoa(text)
            got = A.acceptance_kind
            if (acc, n) == ("Fin(0) & Inf(1)", 2):
                assert got == "parity_min_odd"  # also Rabin 1: the same condition
            elif acc in ("t", "f"):
                assert got in ("all", "none")
            elif acc in ("Fin(0)", "Inf(0)"):
                assert got in ("co_buchi", "buchi")
            else:
                assert got == kind, (acc, got)


@pytest.mark.parametrize(
    "text, match",
    [
        ("HOA: v2\nAcceptance: 0 t\n--BODY--\n--END--", "version"),
        ("HOA: v1\nStates: 1\n--BODY--\nState: 0\n--END--", "Acceptance"),
        ("HOA: v1\nStates: 1\nAcceptance: 0 t\nAP: 2 \"a\"\n--BODY--\n--END--", "declares"),
        ("HOA: v1\nStates: 1\nAcceptance: 0 t\nAP: 1 \"a\"\n--BODY--\nState: 0\n[1] 0\n--END--",
         "proposition 1"),
        ("HOA: v1\nStates: 1\nAcceptance: 0 t\nAP: 1 \"a\"\n--BODY--\nState: 0\n0\n--END--",
         "implicit"),
        ("HOA: v1\nStates: 1\nAcceptance: 0 t\n--BODY--\nState: 0\n[t] 3\n--END--", "States"),
        ("HOA: v1\nStates: 1\nAcceptance: 1 Inf(0)\nFoo: 1\n--BODY--\n--END--", "Foo"),
        ("HOA: v1\nStates: 1\nAcceptance: 0 t\n--BODY--\nState: 0\n--ABORT--", "aborted"),
        ("HOA: v1\nStates: 1\nStates: 1\nAcceptance: 0 t\n--BODY--\n--END--", "twice"),
        ("HOA: v1\nAcceptance: 0 t\nAP: 1 \"a\"\nAlias: @x @y\n--BODY--\n--END--", "alias"),
        ("HOA: v1\nStates: 1\nAcceptance: 1 Inf(1)\n--BODY--\nState: 0\n[t] 0\n--END--",
         "undeclared"),
        ("HOA: v1 /* open", "comment"),
    ],
)  # fmt: skip
def test_hoa_errors(text, match):
    with pytest.raises(ValueError, match=match):
        read_hoa(text)


def test_hoa_comments_unknown_headers_and_files(tmp_path):
    text = (
        "HOA: v1 /* a /* nested */ comment */\nStates: 1\nStart: 0\nAcceptance: 0 t\n"
        'my-note: "kept" 3 foo\n--BODY--\nState: 0\n[t] 0\n--END--\n'
    )
    A = read_hoa(text)
    assert A.headers == (("my-note", '"kept" 3 foo'),) and A.acceptance_kind == "all"
    p = tmp_path / "aut.hoa"
    p.write_text(SEQUENCE)
    assert read_hoa(p) == read_hoa(str(p)) == read_hoa(SEQUENCE)
    with pytest.raises(FileNotFoundError):
        read_hoa(tmp_path / "missing.hoa")
    with pytest.raises(FileNotFoundError):
        read_hoa(str(tmp_path / "missing.hoa"))
    # long HOA text on one line is text, not a file name
    one_line = " ".join(SEQUENCE.split()) + " /* " + "x" * 300 + " */"
    assert read_hoa(one_line).n_states == 3
    # a tool string with quotes survives a round trip
    q = SEQUENCE.replace('tool: "hand-written" "1"', 'tool: "my \\"tool\\"" "1"')
    assert read_hoa(q).tool == ('my "tool"', "1")
    assert read_hoa(read_hoa(q).to_hoa()).tool == ('my "tool"', "1")


def test_hoa_universal_branching_is_kept():
    text = (
        "HOA: v1\nStates: 2\nStart: 0 & 1\nAcceptance: 0 t\n--BODY--\n"
        "State: 0\n[t] 0 & 1\nState: 1\n[t] 1\n--END--\n"
    )
    A = read_hoa(text)
    assert A.is_alternating and A.initial == ((0, 1),) and not A.is_deterministic()
    B2 = read_hoa(A.to_hoa())
    assert B2.edges == A.edges and B2.initial == A.initial


def test_automaton_validation():
    acc = Acceptance("t")
    with pytest.raises(ValueError):
        Automaton(1, ((0,),), ("a",), 0, acc, (Edge(0, Formula.ap("b"), (0,)),))
    with pytest.raises(ValueError):
        Automaton(1, ((0,),), ("a",), 0, acc, (Edge(0, parse_ltl("F a"), (0,)),))
    with pytest.raises(ValueError):
        Automaton(1, ((2,),), ("a",), 0, acc, ())
    with pytest.raises(ValueError):
        Automaton(1, ((0,),), ("a",), 0, acc, (Edge(0, Formula.true(), (0,), frozenset({0})),))
    with pytest.raises(ValueError):
        Acceptance("Inf")
    with pytest.raises(ValueError):
        Acceptance("Inf", set=0, negated=True).accepts({0})


# ---------------------------------------------------------------------- cell labels


def test_box_tests_on_core_sets():
    lo = np.array([[0.0, 0.0], [1.0, 1.0], [3.0, 3.0], [0.5, 0.5]])
    hi = np.array([[1.0, 1.0], [2.0, 2.0], [4.0, 4.0], [0.5, 0.5]])
    A = Box([0, 0], [1.5, 1.5])
    inside, meeting = box_tests(A, lo, hi)
    assert inside.tolist() == [True, False, False, True]
    assert meeting.tolist() == [True, True, False, True]
    U = UnionSet([Box([0, 0], [1, 2]), Box([1, 0], [2, 2])])
    inside, meeting = box_tests(U, lo, hi)
    # cell [1,2]^2 lies in the second member; cell [0,1]^2 in the first
    assert inside.tolist() == [True, True, False, True]
    assert meeting.tolist() == [True, True, False, True]
    # union of two halves of a box: covered jointly but in no single member -> not inside
    V = UnionSet([Box([0, 0], [0.5, 1]), Box([0.5, 0], [1, 1])])
    assert box_tests(V, lo[:1], hi[:1])[0].tolist() == [False]
    F = FiniteSet([[0.5, 0.5], [9, 9]])
    inside, meeting = box_tests(F, lo, hi)
    assert inside.tolist() == [False, False, False, True]
    assert meeting.tolist() == [True, False, False, True]
    inside, meeting = box_tests(EmptySet(2), lo, hi)
    assert not inside.any() and not meeting.any()
    with pytest.raises(TypeError):
        box_tests(object(), lo, hi)
    with pytest.raises(ValueError):
        box_tests(Box([0], [1]), lo, hi)


def test_box_tests_capability():
    class Disc:  # a set that knows its own box tests
        def boxes_inside(self, lo, hi):
            far = np.maximum(np.abs(lo), np.abs(hi))
            return np.sum(far**2, axis=1) <= 2.25

        def boxes_meeting(self, lo, hi):
            near = np.clip(0.0, lo, hi)
            return np.sum(near**2, axis=1) <= 2.25

    assert has(Disc(), BoxTests)
    P = RectangularPartition.uniform([-2, -2], [2, 2], [4, 4])
    L = label_cells(P, {"disc": Disc()})
    assert L.mask("disc").sum() == 4 and L.partly("disc").sum() == 12


def test_label_cells_literals_and_partly_region():
    P = RectangularPartition.uniform([0, 0], [4, 4], [4, 4])
    props = {"A": Box([0, 0], [2.5, 2]), "O": Box([3, 3], [4, 4])}
    L = label_cells(P, props)
    assert L.names == ("A", "O") and L.n_cells == 16
    grid = lambda m: m.reshape(4, 4).astype(int).tolist()  # noqa: E731
    # x index is the first (row) axis
    assert grid(L.mask("A")) == [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]
    assert grid(L.partly("A")) == [[0, 0, 1, 0], [0, 0, 1, 0], [1, 1, 1, 0], [0, 0, 0, 0]]
    assert grid(L.mask("!A")) == [[0, 0, 0, 1], [0, 0, 0, 1], [0, 0, 0, 1], [1, 1, 1, 1]]
    # every cell is in exactly one of: inside, outside, partly
    for n in L.names:
        total = L.mask(n).astype(int) + L.mask("!" + n) + L.partly(n)
        assert np.all(total == 1)
    # O touches the cells next to it only on their faces: closed cells, so they meet it
    assert L.mask("O").sum() == 1 and L.partly("O").sum() == 3
    q = np.ravel_multi_index((0, 0), P.shape)
    assert L.literals(q) == {"A", "!O"}
    assert np.array_equal(L.holds(parse_ltl("A & !O")), L.mask("A") & L.mask("!O"))
    assert np.array_equal(L.holds(parse_ltl("!(A | O)")), L.mask("!A") & L.mask("!O"))
    assert np.array_equal(L.holds(parse_ltl("A -> O")), L.mask("!A") | L.mask("O"))
    assert L.holds(parse_ltl("A | !A")).sum() == 16 - L.partly("A").sum()  # conservative
    with pytest.raises(ValueError):
        L.holds(parse_ltl("F A"))
    with pytest.raises(KeyError):
        L.mask("B")
    with pytest.raises(KeyError):
        label_cells(P, props, names=["A", "B"])
    with pytest.raises(TypeError):
        label_cells(object(), props)
    with pytest.raises(ValueError):
        CellLabels(("A",), np.ones((2, 1)), np.ones((2, 1)))
    d = L.to_dict()
    assert d["names"] == ["A", "O"] and len(d["inside"]) == 16


def test_labels_are_sound_on_sampled_points():
    """A literal that holds on a cell holds at every point of the cell (checked on random
    points of each cell, with half-open cells)."""
    rng = np.random.default_rng(3)
    P = RectangularPartition.uniform([0, 0], [3, 3], [7, 5])
    props = {
        "A": Box([0.3, 0.2], [2.1, 2.7]),
        "O": UnionSet([Box([1, 1], [1.5, 3]), Box([2.5, 0], [3, 0.4])]),
        "P": FiniteSet([[0.1, 0.1], [2.9, 2.9]]),
    }
    L = label_cells(P, props)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    for q in range(P.n_cells):
        pts = lo[q] + rng.random((200, 2)) * (hi[q] - lo[q])
        for n, S in props.items():
            inside = S.contains(pts)
            if L.mask(n)[q]:
                assert inside.all()
            if L.mask("!" + n)[q]:
                assert not inside.any()


def test_point_partition_labels_are_exact():
    P = FinitePointPartition([[0.0, 0.0], [1.0, 1.0], [2.0, 5.0]])
    L = label_cells(P, {"A": Box([0, 0], [1, 1])})
    assert L.mask("A").tolist() == [True, True, False]
    assert L.mask("!A").tolist() == [False, False, True]
    assert not L.partly("A").any()


# ---------------------------------------------------------------------- specification records


def test_temporal_specification_record():
    S = TemporalSpecification(
        {"avoid": Box([1, 1], [2, 2]), "goal": Box([3, 3], [4, 4])}, "G !avoid & F goal"
    )
    assert S.atoms() == {"avoid", "goal"} and S.literals() == {"!avoid", "goal"}
    assert S.nnf() == parse_ltl("G !avoid & F goal")
    L = S.labels(RectangularPartition.uniform([0, 0], [4, 4], [4, 4]))
    assert L.names == ("avoid", "goal")
    d = S.to_dict()
    assert d["formula"] == "G !avoid & F goal" and d["propositions"]["goal"]["type"] == "box"
    with pytest.raises(ValueError, match="without a named set"):
        TemporalSpecification({"a": Box([0], [1])}, "a U b")
    with pytest.raises(ValueError):
        TemporalSpecification({"a": Box([0], [1])})
    with pytest.raises(TypeError):
        TemporalSpecification({"a": Box([0], [1])}, formula=3)
    # set names that the parser would read as operators are kept as names
    for name in ("Fuel", "safe set", "X"):
        T = TemporalSpecification.safety(Box([0], [1]), name=name)
        assert T.formula == Formula("G", (Formula.ap(name),)) and T.atoms() == {name}
    # an automaton alone, from HOA text
    T = TemporalSpecification(
        {n: Box([0, 0], [1, 1]) for n in ("avoid", "target1", "target2")}, automaton=SEQUENCE
    )
    assert T.atoms() == {"avoid", "target1", "target2"} and T.automaton.n_states == 3
    with pytest.raises(ValueError):
        T.nnf()
    with pytest.raises(ValueError, match="without a named set"):
        TemporalSpecification({"avoid": Box([0], [1])}, automaton=SEQUENCE)


def _rect_partition(entry):
    X = entry.sets["X"]
    return RectangularPartition.uniform(X.lo, X.hi, [40, 40, 3])


@pytest.mark.parametrize("bid", ["vehicle_reach_ajeleye", "vehicle_reach_kazemi"])
def test_reach_avoid_as_specification_gives_todays_masks(bid):
    """Written as a specification, reach-avoid labels exactly the cells that the reach-avoid
    task gives ddma.reach_avoid today: target = cells inside the target and off the
    obstacles, avoid = cells meeting an obstacle (ddma.comparison._reach_methods)."""
    from ddma.comparison._reach_methods import _avoid_boxes, _cells_inside, _cells_meeting

    entry = B.get(bid)
    S = entry.spec.temporal()
    assert S.formula == parse_ltl("!avoid U (target & !avoid)")
    P = _rect_partition(entry)

    class _A:
        X = P
        n_states = P.n_cells

    L = S.labels(P)
    avoid = _cells_meeting(_A, _avoid_boxes(entry.spec.sets["avoid"]))
    target = _cells_inside(_A, entry.spec.sets["target"]) & ~avoid
    assert np.array_equal(~L.mask("!avoid"), avoid)
    assert np.array_equal(L.holds(parse_ltl("target & !avoid")), target)
    assert target.any() and avoid.any()


def test_safety_as_specification_gives_todays_mask():
    """G safe labels exactly SymbolicAbstraction.cells_inside(safe) (what ddma.safety is
    given today) on the safety entries."""
    for entry in B.all_benchmarks():
        if entry.spec.kind != "safety":
            continue
        S = entry.spec.temporal()
        assert S.formula == parse_ltl("G safe")
        safe = entry.spec.sets["safe"]
        lo = np.where(np.isfinite(safe.lo), safe.lo - 1.0, -100.0)
        hi = np.where(np.isfinite(safe.hi), safe.hi + 1.0, 100.0)
        P = RectangularPartition.uniform(lo, hi, [5 if safe.dim <= 3 else 3] * safe.dim)
        lo, hi = P.cell_bounds(P.all_indices())
        today = np.all((lo >= safe.lo) & (hi <= safe.hi), axis=1)  # cells_inside
        assert np.array_equal(S.labels(P).mask("safe"), today)


def test_benchmark_temporal_views():
    T = B.get("vehicle_patrol_reissig").spec.temporal()
    assert T.literals() == {"!avoid", "target1", "target2"}
    for bid in ("scalar_map_tac", "acc3d_tac", "unicycle_mpc_online", "unicycle_mpc_safe"):
        with pytest.raises(ValueError):
            B.get(bid).spec.temporal()


def test_matlab_reference_is_current():
    """matlab/tests/reference_specifications.json equals what its script writes now."""
    import json
    from importlib import util

    ref = Path(__file__).resolve().parents[1] / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_specifications", ref / "make_reference_specifications.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_specifications.json").read_text())
    assert new == saved
