"""Tests of ddma.methods.branching_bisimulation (Abate, Giacobbe, Micheletti and Schnitzer
2025)."""

import dataclasses
import itertools
import time

import numpy as np
import pytest

from ddma.core.finite_model.finite import ExplicitTransitions
from ddma.methods.bisimulation_learning import LearningFailed, learn_bisimulation
from ddma.methods.branching_bisimulation import (
    _coarsest,
    _Futures,
    learn_branching_bisimulation,
)
from ddma.methods.integer_program import IntegerProgram, both, either, ite
from ddma.synthesis.ctl_star import check_ctl_star

pytest.importorskip("z3")


def figure_4():
    """Fig. 4 of the paper."""
    up = lambda s: both(s[0] > 0, 2 * s[0] <= s[1])  # noqa: E731
    down = lambda s: both(s[0] > 0, 2 * s[0] > s[1])  # noqa: E731
    return IntegerProgram(
        ("x", "y"),
        (
            lambda s: (ite(up(s), s[0] - s[1], s[0]), ite(down(s), s[1] - s[0], s[1])),
            lambda s: (s[0], ite(s[0] > 0, s[1] - s[0], s[1])),
        ),
        {"low": lambda s: s[0] <= 0},
        name="figure 4",
    )


def up_or_down(**kwargs):
    """x > 0 goes one up or one down, x <= 0 stays."""
    return IntegerProgram(
        ("x",),
        (lambda s: (ite(s[0] > 0, s[0] - 1, s[0]),), lambda s: (ite(s[0] > 0, s[0] + 1, s[0]),)),
        {"end": lambda s: s[0] <= 0},
        name="up or down",
        **kwargs,
    )


@pytest.fixture(scope="module")
def example():
    return learn_branching_bisimulation(figure_4())


def test_example_of_the_paper(example):
    """Fig. 5: classes a (x <= 0), b (x > 0, 2x <= y), c (x > 0, 2x > y) and their edges; the
    formula of Sec. 3 holds exactly in b."""
    B = example
    B.verify()
    B.check_pairs()
    a, b, c = B.class_of((-3, 1)), B.class_of((2, 9)), B.class_of((4, 3))
    for x, y in itertools.product(range(-6, 40, 3), range(-6, 40, 3)):
        assert B.class_of((x, y)) == (a if x <= 0 else b if 2 * x <= y else c)
    assert {k: set(B.successor[k]) for k in (a, b, c)} == {a: {a}, b: {a, c}, c: {c}}
    v = B.check("E F G low & E G !low")
    assert [v.classes[k] for k in (a, b, c)] == [False, True, False]
    assert not v.holds and B.class_of(v.counterexample) in (a, c)
    assert "can go to" in B.describe() and "stays for ever" in B.describe()


def test_ranks_fall_on_the_way(example):
    """From every state of b some run stays in b while h falls and then enters the target."""
    B, p = example, example.program
    b = B.class_of((2, 9))
    for d in B.successor[b]:
        for start in [(1, 2), (1, 50), (7, 14), (13, 200)]:
            x = start
            for _ in range(10_000):
                there = [y for y in p.successors(x) if B.class_of(y) == d]
                if there:
                    break
                inner = [y for y in p.successors(x) if B.class_of(y) == b]
                following = min(inner, key=lambda y: B.rank(y, d))
                assert 0 <= B.rank(x, d) > B.rank(following, d)
                x = following
            assert there


def test_record(example):
    B = example
    g = B.guarantee()
    assert g.claim.kind == "stutter_bisimulation" and g.results == ("R-0122",)
    assert g.sources[0].key == "abate2025branching" and not g.conditional()
    ft = B.finite_transitions()
    assert [tuple(ft.successors(c, 0)) for c in range(3)] == list(B.successor)
    with pytest.raises(ValueError, match="next operator"):
        B.check("E X low")
    with pytest.raises(ValueError, match="unknown"):
        B.check("E F high")


def test_verify_finds_wrong_records(example):
    B = example
    a, b, c = B.class_of((-3, 1)), B.class_of((2, 9)), B.class_of((4, 3))

    def edges(**new):
        out = list(B.successor)
        for k, v in new.items():
            out[{"a": a, "b": b, "c": c}[k]] = tuple(sorted(v))
        ranks = {k: B.ranks.get(k, ((1, 1), 9)) for k in itertools.product(range(3), repeat=2)}
        need = {(k, d) for k in range(3) for d in range(3) if (d in out[k]) != (d == k)}
        return dataclasses.replace(
            B, successor=tuple(out), ranks={k: v for k, v in ranks.items() if k in need}
        )

    flat = dataclasses.replace(B, ranks={k: ((0, 0), 0) for k in B.ranks})
    for wrong in (
        edges(b=(a, b, c)),  # y falls for ever, so no run stays in b
        edges(b=(a,)),  # an edge is missing
        edges(c=(a, c)),  # no way back to a
        flat,
    ):
        with pytest.raises(ValueError, match="violates"):
            wrong.verify()
    with pytest.raises(ValueError, match="violates"):  # the classes need functions that fall
        flat.check_pairs()
    for wrong, text in (
        (dataclasses.replace(B, ranks={}), "ranking function"),
        (dataclasses.replace(B, ranks={k: ((0.5, 1), 0) for k in B.ranks}), "integers"),
        (dataclasses.replace(B, successor=((7,), *B.successor[1:])), "next classes"),
        (dataclasses.replace(B, successor=((), *B.successor[1:])), "next classes"),
        (dataclasses.replace(B, members=B.members[1:]), "entries"),
    ):
        with pytest.raises(ValueError, match=text):
            wrong.verify()


def test_ranks_must_be_bounded_below():
    """x <= 0 goes down for ever or stays. h(x) = x falls on the way down, so without h >= 0 the
    class would be said to reach x >= 1 (R-0122, item 4)."""
    p = IntegerProgram(
        ("x",),
        (lambda s: (ite(s[0] <= 0, s[0] - 1, s[0]),), lambda s: (s[0],)),
        {"goal": lambda s: s[0] >= 1},
    )
    B = learn_branching_bisimulation(p)
    low, high = B.class_of((-4,)), B.class_of((4,))
    assert B.successor[low] == (low,) and not B.check("E F goal").classes[low]
    following = [None, None]
    following[low], following[high] = tuple(sorted((low, high))), (high,)
    for offset in (0, 1000):
        wrong = dataclasses.replace(
            B, successor=tuple(following), ranks={(low, high): ((1,), offset)}
        )
        with pytest.raises(ValueError, match="violates"):
            wrong.verify()


def test_some_run_and_every_run():
    B = learn_branching_bisimulation(up_or_down(initial=lambda s: s[0] == 5))
    assert B.n_classes == 2
    for text, want in [
        ("E F end", True),
        ("F end", False),
        ("E G !end", True),
        ("AG EF end", True),
    ]:
        assert B.check(text).holds is want, text


def table(values):
    """The function on 0, 1, ..., written with ite."""

    def f(s):
        out = values[-1]
        for k in range(len(values) - 2, -1, -1):
            out = ite(s[0] == k, values[k], out)
        return out

    return f


@pytest.mark.parametrize("strong", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_random_finite_programs(seed, strong):
    """On a finite program the answers of the learned classes are those of the full graph, for
    every state, and the coarsest partition has at most as many classes."""
    rng = np.random.default_rng(seed)
    n = 5
    rows = rng.integers(0, n, (2, n)).tolist()
    holds = rng.integers(0, 2, n).tolist()
    p = IntegerProgram(
        ("x",),
        tuple((lambda s, r=r: (table(r)(s),)) for r in rows),
        {"a": lambda s: table(holds)(s) == 1},
        domain=lambda s: both(s[0] >= 0, s[0] < n),
    )
    B = learn_branching_bisimulation(p, strong=strong)
    B.verify()
    B.check_pairs()
    full = [sorted({r[x] for r in rows}) for x in range(n)]
    ptr = np.cumsum([0, *map(len, full)])
    graph = ExplicitTransitions(np.ones((n, 1), bool), ptr, np.array(sum(full, [])))
    formulas = ["E G a", "A F a", "E G F a", "A F G !a", "E F (a & E G F !a)", "AG (a -> EF !a)",
                "E (F G a | G (a -> F !a))"]  # fmt: skip
    formulas += ["E X a", "A X E X a", "AG (a -> E X !a)"] if strong else []
    for text in formulas:
        got = B.check(text).classes
        want = check_ctl_star(graph, text, {"a": np.array(holds) == 1})
        assert [got[B.class_of((x,))] for x in range(n)] == want.tolist(), (text, rows, holds)
    if not strong:
        block = _coarsest(range(n), dict(enumerate(full)), dict(enumerate(holds)))
        assert len(set(block.values())) <= B.n_classes


def test_one_next_state_agrees_with_the_first_method():
    p = IntegerProgram(
        ("x", "y"),
        lambda s: (ite(s[0] > s[1], s[0] - s[1], s[0]), ite(s[1] > s[0], s[1] - s[0], s[1])),
        {"done": lambda s: s[0] == s[1]},
    )
    new, old = learn_branching_bisimulation(p), learn_bisimulation(p)
    new.check_pairs()
    for x in itertools.product(range(-4, 9, 2), range(-4, 9, 3)):
        for text in ("F done", "F G done"):
            assert (
                new.check(text).classes[new.class_of(x)] == old.check(text).classes[old.class_of(x)]
            )


def test_domain_features_and_time_limit():
    p = IntegerProgram(
        ("x",),
        (lambda s: (ite(s[0] * s[0] > 50, s[0], s[0] + 1),), lambda s: (s[0],)),
        {"far": lambda s: s[0] * s[0] > 50, "sign": lambda s: s[0] < 0},
        domain=lambda s: s[0] >= -7,
    )
    B = learn_branching_bisimulation(p, features=lambda s: (s[0], s[0] * s[0]))
    assert B.check("E F far").holds and B.check("sign -> E (sign U !sign)").holds
    with pytest.raises(ValueError, match="successor outside"):
        learn_branching_bisimulation(
            dataclasses.replace(up_or_down(), domain=lambda s: either(s[0] > 0, s[0] < -3))
        )
    with pytest.raises(LearningFailed, match="within"):
        learn_branching_bisimulation(figure_4(), time_limit=0.0)


def test_signatures_separate_only_what_must_be_separate():
    """The numbers of :class:`_Futures` agree with the coarsest partition of the whole graph,
    whatever the order in which the states are asked."""
    rng = np.random.default_rng(2)
    for _ in range(10):
        n = 7
        rows = rng.integers(0, n, (2, n)).tolist()
        holds = rng.integers(0, 2, n).tolist()
        p = IntegerProgram(
            ("x",),
            tuple((lambda s, r=r: (table(r)(s),)) for r in rows),
            {"a": lambda s, h=holds: table(h)(s) == 1},
            domain=lambda s: both(s[0] >= 0, s[0] < 7),
        )
        full = {x: tuple({r[x] for r in rows}) for x in range(n)}
        block = _coarsest(range(n), full, dict(enumerate(holds)))
        futures = _Futures(p)
        number = {x: futures.follow((x,))[1] for x in rng.permutation(n).tolist()}
        for x, y in itertools.combinations(range(n), 2):
            assert (block[x] == block[y]) == (number[x] == number[y])


def test_pairs_with_primed_names():
    """The second state of a pair has its own variables, whatever the program calls its own."""
    step = lambda s: (ite(s[0] == 5, 0, s[0]), ite(s[0] == 5, 0, s[1]))  # noqa: E731
    for names in (("x", "y"), ("x", "x'")):
        p = IntegerProgram(names, step, {"up": lambda s: s[0] >= 1}, domain=lambda s: s[0] == s[1])
        B = learn_branching_bisimulation(
            dataclasses.replace(p, steps=lambda s: (s[0], s[1])), time_limit=60
        )
        with pytest.raises(ValueError, match="violates"):
            dataclasses.replace(B, program=p).check_pairs()


def test_time_limit_holds_for_long_runs_and_many_variables():
    blink = IntegerProgram(
        ("x", "b"),
        lambda s: (ite(s[0] > 0, s[0] - 1, s[0]), ite(s[0] > 0, 1 - s[1], s[1])),
        {"on": lambda s: s[1] == 1},
    )
    start = time.perf_counter()
    with pytest.raises(LearningFailed):
        learn_branching_bisimulation(blink, samples=[(5000, 0)], time_limit=3)
    many = IntegerProgram(
        tuple(f"x{i}" for i in range(17)),
        lambda s: (ite(s[0] > 0, s[0] - 1, s[0]), *s[1:]),
        {"done": lambda s: s[0] <= 0},
    )
    assert learn_branching_bisimulation(many, time_limit=60).check("F done").holds
    assert time.perf_counter() - start < 60


def test_no_signature_without_an_end():
    f = _Futures(up_or_down(), limit=100)
    assert f.follow((3,))[1] is None and f.follow((-3,))[1] is not None
    assert f.expected() == {frozenset(): 1, frozenset({"end"}): 1}
