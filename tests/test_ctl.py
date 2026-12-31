"""Formulas of computation tree logic on graphs and on abstractions (R-0118, item 3)."""

import numpy as np
import pytest

from ddma.core.finite_model.finite import ExplicitTransitions
from ddma.core.goal.progress import ProgressFact
from ddma.synthesis.ctl import CTLFormula, check_ctl, parse_ctl

FORMULAS = [
    "a", "!a & b", "a | !b", "AX a", "EX a", "A [ a U b ]", "E [ a U b ]", "AF b", "EF b",
    "AG a", "EG a", "AG EF b", "EF AG a", "A [ EX a U AG b ]", "E [ AX a U !AF b ]",
    "a => AX (b | EG a)", "!E [ a U AX b ]",
]  # fmt: skip


def graph(E):
    E = np.asarray(E, bool)
    if E.ndim == 2:
        E = E[:, None]
    n, p, _ = E.shape
    rows = E.reshape(n * p, n)
    ptr = np.r_[0, rows.sum(axis=1).cumsum()]
    return ExplicitTransitions(rows.any(axis=1).reshape(n, p), ptr, np.nonzero(rows)[1])


def naive(E, f, labels):
    """The semantics state by state, on paths: until over simple paths and lassos."""
    n = len(E)
    succ = [np.flatnonzero(r) for r in E]
    if f.op in ("true", "false"):
        return np.full(n, f.op == "true")
    if f.op == "ap":
        return labels[f.name]
    s = [naive(E, a, labels) for a in f.args]
    if f.op == "not":
        return ~s[0]
    if f.op == "and":
        return s[0] & s[1]
    if f.op == "or":
        return s[0] | s[1]
    if f.op[1] == "X":
        return np.array([(all if f.op[0] == "A" else any)(s[0][j] for j in r) for r in succ])

    def paths(q, seen):  # does every (some) run from q satisfy the until?
        if s[1][q]:
            return True
        if not s[0][q] or q in seen:  # a repeated state: some run goes round for ever
            return False
        return (all if f.op[0] == "A" else any)(paths(j, seen | {q}) for j in succ[q])

    return np.array([paths(q, frozenset()) for q in range(n)])


def random_total(rng, n, density):
    E = rng.random((n, n)) < density
    E[np.arange(n), rng.integers(0, n, n)] = True
    return E


def test_reading_formulas():
    assert str(parse_ctl("start -> A [ start U goal ]")) == '(!"start" | A [ "start" U "goal" ])'
    for text in FORMULAS:
        f = parse_ctl(text)
        assert parse_ctl(str(f)) == f and parse_ctl(f) is f
    assert parse_ctl("AG a") == parse_ctl("!E [ true U !a ]")
    assert parse_ctl("EG a") == parse_ctl("!A [ true U !a ]")
    assert parse_ctl('"my cell" & b').propositions() == ("my cell", "b")
    for bad in ("a U b", "A [ a ]", "A a", "(a", "a b", "AX", "#", ""):
        with pytest.raises(ValueError):
            parse_ctl(bad)
    with pytest.raises(ValueError, match="no operator"):
        CTLFormula("AX")


def test_exact_graph_against_the_semantics():
    rng = np.random.default_rng(1)
    for _ in range(25):
        E = random_total(rng, 6, 0.2)
        labels = {k: rng.random(6) < 0.5 for k in "ab"}
        for text in FORMULAS:
            r = check_ctl(graph(E), text, labels, exact=True)
            want = naive(E, parse_ctl(text), labels)
            assert np.array_equal(r.yes, want), text
            assert np.array_equal(r.no, ~want) and not r.undecided.any()


def test_answers_on_an_abstraction_hold_for_every_state_of_the_cell():
    rng = np.random.default_rng(2)
    decided = {"yes": 0, "no": 0}
    for k in range(60):
        n, m = 9, 4
        cell = np.r_[np.arange(m), rng.integers(0, m, n - m)]
        # deterministic half of the time, as a network without inputs is
        E = random_total(rng, n, 0.0 if k % 2 else 0.12)
        A = np.zeros((m, m), bool)
        np.logical_or.at(A, (cell[np.nonzero(E)[0]], cell[np.nonzero(E)[1]]), True)
        A |= rng.random((m, m)) < 0.05  # edges that could not be ruled out
        a_labels = {k: rng.random(m) < 0.5 for k in "ab"}
        labels = {k: v[cell] for k, v in a_labels.items()}
        for text in FORMULAS:
            r = check_ctl(graph(A), text, a_labels)
            want = naive(E, parse_ctl(text), labels)
            assert not (r.yes & r.no).any()
            assert want[r.yes[cell]].all(), text
            assert not want[r.no[cell]].any(), text
            decided["yes"] += r.yes.sum()
            decided["no"] += r.no.sum()
    assert min(decided.values()) > 500


def test_some_run_is_not_read_off_an_abstraction():
    # cell 0 has edges to 1 and 2, which may belong to different states of the cell
    E = [[0, 1, 1], [0, 1, 0], [0, 0, 1]]
    one = {"a": np.array([False, True, False])}
    both = {"a": np.array([False, True, True])}
    assert check_ctl(graph(E), "EX a", one, exact=True).yes[0]
    assert check_ctl(graph(E), "EX a", one).undecided[0]
    assert check_ctl(graph(E), "EF a", one).undecided[0]
    assert check_ctl(graph(E), "EX a", both).yes[0]
    assert check_ctl(graph(E), "AX a", one).undecided[0]  # both edges may be spurious or not
    assert check_ctl(graph(E), "AG !a", one).undecided[0]


def test_progress_rules_out_a_loop():
    E = [[1, 1], [0, 1]]
    goal = {"g": np.array([False, True])}
    assert check_ctl(graph(E), "AF g", goal).undecided[0]
    fact = ProgressFact(np.array([True, False]), np.ones(1, bool), "computed", True)
    r = check_ctl(graph(E), "AF g", goal, progress=[fact])
    assert r.yes.all()
    assert check_ctl(graph(E), "EG !g", goal, progress=[fact]).no.all()
    two = np.repeat(np.asarray(E, bool)[:, None], 2, axis=1)
    part = ProgressFact(np.array([True, False]), np.array([True, False]), "computed", True)
    with pytest.raises(ValueError, match="all inputs"):
        check_ctl(graph(two), "AF g", goal, progress=[part])


def test_inputs_are_branches():
    E = np.zeros((3, 2, 3), bool)
    E[0, 0, 1] = E[0, 1, 2] = True
    E[1:, :, :] = np.eye(3, dtype=bool)[1:, None]
    a = {"a": np.array([False, True, False])}
    r = check_ctl(graph(E), "AX a", a, exact=True)
    assert r.no[0] and check_ctl(graph(E), "EX a", a, exact=True).yes[0]


def test_labels_known_in_part_and_refusals():
    E = np.eye(2, dtype=bool)
    sure, maybe = np.array([True, False]), np.array([True, True])
    r = check_ctl(graph(E), "AG a", {"a": (sure, maybe)})
    assert list(r.yes) == [True, False] and list(r.undecided) == [False, True]
    with pytest.raises(ValueError, match="also possibly"):
        check_ctl(graph(E), "a", {"a": (maybe, sure)})
    with pytest.raises(KeyError):
        check_ctl(graph(E), "a", {})
    with pytest.raises(ValueError, match="one boolean per state"):
        check_ctl(graph(E), "a", {"a": np.array([0, 1])})
    with pytest.raises(ValueError, match="without a successor"):
        check_ctl(graph([[1, 1], [0, 0]]), "a", {"a": sure})
