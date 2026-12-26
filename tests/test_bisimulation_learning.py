"""Tests of ddma.methods.integer_program and ddma.methods.bisimulation_learning (Abate, Giacobbe
and Schnitzer 2024)."""

import dataclasses
import itertools
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from ddma.methods.bisimulation_learning import (
    LearningFailed,
    ObservationTree,
    _along_quotient,
    _Runs,
    _Verifier,
    learn_bisimulation,
)
from ddma.methods.integer_program import (
    IntegerProgram,
    SolverUndecided,
    both,
    either,
    ite,
    negate,
    no_python_branches,
)

pytest.importorskip("z3")


def euclid(**kwargs):
    """Fig. 1a of the paper; a terminated program keeps its state."""
    return IntegerProgram(
        ("x", "y"),
        lambda s: (ite(s[0] > s[1], s[0] - s[1], s[0]), ite(s[1] > s[0], s[1] - s[0], s[1])),
        {"done": lambda s: s[0] == s[1]},
        name="euclid",
        **kwargs,
    )


def countdown(goal, stop):
    """x falls by one until ``stop`` holds; ``goal`` is observed."""
    return IntegerProgram(
        ("x",), lambda s: (ite(stop(s), s[0], s[0] - 1),), {"goal": goal}, name="countdown"
    )


@pytest.fixture(scope="module")
def learned():
    return learn_bisimulation(euclid())


# ----------------------------------------------------------------------------- programs


def test_helpers_on_numbers():
    assert ite(True, 1, 2) == 1 and ite(False, 1, 2) == 2
    assert both() and both(True, True) and not both(True, False)
    assert not either() and either(False, True)
    assert negate(False)


def test_program_runs_on_numbers():
    p = euclid(initial=lambda s: s[0] > 0)
    assert p.run((6, 4), 3) == [(6, 4), (2, 4), (2, 2), (2, 2)]
    assert p.observation((2, 2)) == {"done"} and p.observation((2, 3)) == frozenset()
    assert p.is_initial((1, 5)) and not p.is_initial((0, 5))
    with pytest.raises(ValueError, match="2 integers"):
        p.step((1.5, 2))
    big = 10**40
    assert p.step((big + 1, big)) == (1, big)  # no overflow


def test_python_if_is_caught():
    """Z3 alone lets "if x == 5000" pass and takes the second branch, far from every small state
    that a comparison would try."""

    def step(s):
        if s[0] == 5000:
            return s
        return (ite(s[0] > 0, s[0] - 1, s[0]),)

    goal = {"goal": lambda s: s[0] <= 0}
    with pytest.raises(TypeError, match="ite, both"):
        IntegerProgram(("x",), step, goal)
    with pytest.raises(TypeError, match="ite, both"):
        IntegerProgram(("x",), lambda s: s, {"in": lambda s: 0 <= s[0] <= 3})
    p = countdown(lambda s: s[0] <= 0, lambda s: s[0] <= 0)
    with pytest.raises(TypeError, match="ite, both"):
        learn_bisimulation(p, features=lambda s: (-s[0] if s[0] == 700 else s[0],))
    assert bool(pytest.importorskip("z3").Int("a") == 1) is False  # Z3 itself is as before


def test_readings_are_compared():
    """The numbers and the solver terms of a function must agree."""
    odd = lambda s: (s[0] + (1 if isinstance(s[0], int) else 2),)  # noqa: E731
    with pytest.raises(ValueError, match="on numbers"):
        IntegerProgram(("x",), odd, {"a": lambda s: s[0] > 0})
    p = countdown(lambda s: s[0] <= 0, lambda s: s[0] <= 0)
    with pytest.raises(ValueError, match="on numbers"):
        p.compare_readings([(4,)], features=odd)


def test_table_lookup_is_caught():
    """A table compares hashes first and would miss every solver term."""
    with pytest.raises(TypeError, match="table"):
        IntegerProgram(
            ("x",),
            lambda s: ({5000: 5000}.get(s[0], ite(s[0] > 0, s[0] - 1, s[0])),),
            {"goal": lambda s: s[0] <= 0},
        )


@pytest.mark.parametrize(
    "step",
    [
        lambda s: ({True: s[0]}.get(s[0] == 5000, ite(s[0] > 0, s[0] - 1, s[0])),),
        lambda s: (ite((s[0] == 5000) in {True}, s[0], ite(s[0] > 0, s[0] - 1, s[0])),),
    ],
)
def test_table_lookup_by_a_condition_is_caught(step):
    """The state 5000 stays where it is, so "the goal is reached" is false; the lookup used to
    miss it and the proof was about another program."""
    goal = {"goal": lambda s: s[0] <= 0}
    with pytest.raises(TypeError, match="table"):
        IntegerProgram(("x",), step, goal)
    p = countdown(goal["goal"], goal["goal"])
    with pytest.raises(TypeError, match="table"):
        learn_bisimulation(p, features=lambda s: step(s))


@pytest.mark.parametrize("wrap", [lambda c: (c,), lambda c: [c, c], lambda c: None])
def test_a_predicate_returns_one_condition(wrap):
    """A comma too many made the predicate true everywhere."""
    good = {"goal": lambda s: s[0] <= 0}
    bad = lambda s: wrap(s[0] <= 0)  # noqa: E731
    with pytest.raises(TypeError, match="label 'goal' must return one condition"):
        IntegerProgram(("x",), lambda s: s, {"goal": bad})
    with pytest.raises(TypeError, match="domain must return one condition"):
        IntegerProgram(("x",), lambda s: s, good, domain=bad)
    with pytest.raises(TypeError, match="initial predicate must return one condition"):
        IntegerProgram(("x",), lambda s: s, good, initial=bad)
    for constant in (True, np.bool_(True), 1):
        IntegerProgram(("x",), lambda s: s, {"goal": lambda s, c=constant: c})


def test_tilde_on_a_condition_is_caught():
    """In Python ~True is -2, which counts as true: the state 500 stays for ever, and the proof
    said that the goal is reached."""
    goal = {"goal": lambda s: s[0] <= 0}
    down = lambda s: ite(s[0] > 0, s[0] - 1, s[0])  # noqa: E731
    step = lambda s: (ite(~(s[0] > 100), ite(s[0] > 100, s[0], down(s)), down(s)),)  # noqa: E731
    with pytest.raises(TypeError, match="negate"):
        IntegerProgram(("x",), step, goal)
    with pytest.raises(TypeError, match="negate"):
        IntegerProgram(("x",), lambda s: s, goal, domain=lambda s: ~(s[0] > 100))
    z3 = pytest.importorskip("z3")
    assert z3.is_not(~(z3.Int("a") > 1))  # Z3 itself is as before


def test_labels_that_differ_far_away_end_the_search():
    """The two readings of the label differ only above 100, where no small state shows it."""
    big = lambda s: s[0] > 100 if not isinstance(s[0], int) else False  # noqa: E731
    p = IntegerProgram(("x",), lambda s: s, {"big": big})
    with pytest.raises(ValueError, match="a proposition differs at"):
        learn_bisimulation(p, time_limit=20)


def test_class_of_a_state_does_not_overflow():
    tree = ObservationTree(frozenset(), 1, ((np.int8(50),),), (np.int8(0),), (0, 1))
    assert tree.leaf((3,)) == 0  # 150 does not fit in eight bits
    tree = ObservationTree(frozenset(), 1, ((np.int64(2**40),),), (np.int64(0),), (0, 1))
    assert tree.leaf((2**23,)) == 0
    tree = ObservationTree(frozenset(), 1, ((0.5,),), (-1,), (0, 1))
    with pytest.raises(TypeError):
        tree.leaf((4,))


def test_guard_leaves_other_threads_alone():
    z3 = pytest.importorskip("z3")
    out = []

    def other():
        c = z3.Context()
        out.append((z3.Int("u", c) == 1) in [z3.Int("u", c) == 2])
        out.append(bool(z3.Int("u", c) == 1))
        out.append(len({z3.Int("u", c)}))

    with no_python_branches():
        t = threading.Thread(target=other)
        t.start()
        t.join()
    assert len(out) == 3 and out[1:] == [False, 1]


def test_kinds_of_features():
    """Truth values and NumPy constants are integers; fractions are refused."""
    p = countdown(lambda s: s[0] <= 0, lambda s: s[0] <= 0)
    for f in (lambda s: (s[0], s[0] > 5), lambda s: (s[0], np.int64(3))):
        learn_bisimulation(p, features=f).verify()
    with pytest.raises(ValueError, match="integers"):
        learn_bisimulation(p, features=lambda s: (s[0] / 2,))


def test_verify_needs_one_successor_and_integers():
    p = countdown(lambda s: s[0] <= 0, lambda s: s[0] <= 0)
    B = learn_bisimulation(p)
    up = lambda s: (s[0] + 1,)  # noqa: E731
    with pytest.raises(ValueError, match="several successors"):
        two = IntegerProgram(("x",), (p.steps[0], up), p.labels)
        dataclasses.replace(B, program=two).verify()
    with pytest.raises(ValueError, match="integers"):
        dataclasses.replace(B, rank_offsets=(0.5,) * B.n_classes).verify()


def test_successor_as_a_list_and_numpy_states():
    """Functions may return lists; ranks are exact for NumPy states too."""
    p = IntegerProgram(
        ("x",), lambda s: [ite(s[0] > 0, s[0] - 1, s[0])], {"z": lambda s: s[0] <= 0}
    )
    B = learn_bisimulation(p, features=lambda s: (s[0], s[0] * s[0]))
    big = np.array([2**40])
    assert B.rank(big) == B.rank((2**40,)) and B.check("F z").holds


def test_domain_must_be_kept():
    p = IntegerProgram(("x",), lambda s: (s[0] - 1,), {}, domain=lambda s: s[0] >= -5)
    with pytest.raises(ValueError, match=r"\(-5,\)"):
        p.check_domain()
    with pytest.raises(ValueError, match="successor outside"):
        learn_bisimulation(p)


# ----------------------------------------------------------------------------- the paper's example


def test_euclid_is_figure_1(learned):
    """Three classes: terminated, both variables positive, some variable below 1."""
    B = learned
    B.verify()
    assert B.n_classes == 3 and not B.strong
    t, a, n = (B.class_of(x) for x in ((4, 4), (6, 4), (0, 3)))
    assert len({t, a, n}) == 3
    assert (B.successor[t], B.successor[a], B.successor[n]) == (t, t, n)
    for x in itertools.product(range(-12, 13), repeat=2):
        want = t if x[0] == x[1] else a if min(x) >= 1 else n
        assert B.class_of(x) == want
    assert B.class_of((10**30, 1)) == a and B.class_of((10**30, -1)) == n


def test_classes_predict_the_runs(learned):
    """Conditions (2) and (3) of Thm. 3 on a box of states, without the solver."""
    B = learned
    for x in itertools.product(range(-15, 16), repeat=2):
        y = B.program.step(x)
        c, e, g = B.class_of(x), B.class_of(y), B.successor[B.class_of(x)]
        if g == c:
            assert e == c
        else:
            assert e == g or (e == c and B.rank(x) >= 0 and B.rank(x) > B.rank(y))


def test_temporal_logic(learned):
    B = learned
    v = B.check("F done")
    assert not v.holds
    x = v.counterexample
    assert not any(B.program.observation(s) for s in B.program.run(x, 200))
    for x in itertools.product(range(-6, 7), repeat=2):
        ends = "done" in B.program.observation(B.program.run(x, 40)[-1])
        assert v.classes[B.class_of(x)] == ends
    assert B.check("G (done -> G done)").holds
    assert B.check("(G !done) | F G done").holds
    with pytest.raises(ValueError, match="next operator"):
        B.check("F X done")
    with pytest.raises(ValueError, match="unknown propositions"):
        B.check("F ready")


def test_initial_states_decide_the_answer():
    B = learn_bisimulation(euclid(initial=lambda s: both(s[0] >= 1, s[1] >= 1)))
    v = B.check("F done")
    assert v.holds and not all(v.classes) and v.counterexample is None


def test_record(learned):
    g = learned.guarantee()
    assert g.claim.kind == "stutter_bisimulation" and g.results == ("R-0117",)
    assert g.to_dict()["claim"]["strong"] is False and not g.conditional()
    ft = learned.finite_transitions()
    assert [int(ft.successors(q, 0)[0]) for q in range(3)] == list(learned.successor)
    assert learned.describe().count("\n") == 2


def test_verify_finds_a_wrong_candidate(learned):
    B = learned
    a = B.class_of((6, 4))
    g = list(B.successor)
    g[a] = a  # "never terminates"
    with pytest.raises(ValueError, match="violates"):
        dataclasses.replace(B, successor=tuple(g)).verify()
    flat = tuple((0, 0) for _ in B.rank_weights)
    with pytest.raises(ValueError, match="violates"):
        dataclasses.replace(B, rank_weights=flat).verify()
    tree = ObservationTree(frozenset(), 0, (), (), (0,))
    one = dict(trees=(tree,), successor=(0,), rank_weights=((0, 0),), rank_offsets=(0,))
    one |= dict(observations=(frozenset(),), members=((1, 2),), initial_members=((1, 2),))
    with pytest.raises(ValueError, match="without a tree"):
        dataclasses.replace(B, **one).verify()


def test_verify_checks_the_whole_record(learned):
    """Observations, class numbers and lengths are premises of Thm. 3 too."""
    B, n = learned, learned.n_classes
    for change, text in [
        ({"observations": (frozenset(),) * n}, "observation of its tree"),
        ({"members": B.members[1:]}, "entries"),
        ({"trees": (*B.trees, B.trees[0])}, "same observation"),
        ({"successor": (7, *B.successor[1:])}, "exactly the classes"),
    ]:
        with pytest.raises(ValueError, match=text):
            dataclasses.replace(B, **change).verify()
    first = B.trees[0]
    shared = dataclasses.replace(B.trees[1], leaves=(first.leaves[0],) * len(B.trees[1].leaves))
    with pytest.raises(ValueError, match="different observations"):
        dataclasses.replace(B, trees=(first, shared)).verify()


# ----------------------------------------------------------------------------- the ranking function


def test_rank_must_be_bounded_below():
    """x falls for ever below the goal x >= 1. The affine function h(x) = x decreases at every
    step, so without h >= 0 the class x <= 0 could be said to reach the goal."""
    B = learn_bisimulation(countdown(lambda s: s[0] >= 1, lambda s: s[0] >= 1))
    low = B.class_of((-3,))
    assert B.successor[low] == low and not B.check("F goal").holds
    wrong = dataclasses.replace(
        B,
        successor=tuple(B.class_of((1,)) for _ in B.successor),
        rank_weights=((1,),) * 2,
        rank_offsets=(0, 0),
    )
    with pytest.raises(ValueError, match="violates"):
        wrong.verify()


def test_goal_after_a_long_wait():
    """One class however many steps it takes to leave it."""
    p = countdown(lambda s: s[0] <= 0, lambda s: s[0] <= 0)
    B = learn_bisimulation(p)
    assert B.n_classes == 2 and B.check("F G goal").holds
    c = B.class_of((10**6,))
    assert B.successor[c] == B.class_of((0,))


def test_no_finite_bisimulation():
    """Paper, Sec. 5.2, Fig. 9: n = 2 k + odd counts down to zero, even and odd observed. Every
    state needs a class of its own, so the search fails, and says so."""
    p = IntegerProgram(
        ("k", "odd"),
        lambda s: (
            ite(both(s[1] == 0, s[0] > 0), s[0] - 1, s[0]),
            ite(s[0] + s[1] > 0, 1 - s[1], 0),
        ),
        {"zero": lambda s: both(s[0] == 0, s[1] == 0), "odd": lambda s: s[1] == 1},
        domain=lambda s: both(s[0] >= 0, s[1] >= 0, s[1] <= 1),
        name="even_odd",
    )
    assert p.run((1, 1), 4) == [(1, 1), (1, 0), (0, 1), (0, 0), (0, 0)]
    with pytest.raises(LearningFailed, match="larger template"):
        learn_bisimulation(p, time_limit=60, sizes=((0, 1), (1, 2), (2, 3)))


def test_large_constant():
    """Table 2, audio-compr: doubling up to 2**30 ends exactly from positive values. The ranking
    function needs a constant of that size."""
    p = IntegerProgram(
        ("x",),
        lambda s: (ite(s[0] < 2**30, 2 * s[0], s[0]),),
        {"done": lambda s: s[0] >= 2**30},
    )
    B = learn_bisimulation(p)
    B.verify()
    ends = B.check("F done").classes
    assert [ends[B.class_of((x,))] for x in (-5, 0, 1, 2**29, 2**30)] == [False, False] + [True] * 3


def test_two_observations_with_different_runs():
    """Table 1, unsafe clocks (r = 10): the class of a state depends on its whole run. The
    signatures of the runs show it."""
    move = lambda s: both(s[1] - s[0] <= 10, s[0] <= 10)  # noqa: E731
    p = IntegerProgram(
        ("x", "y"),
        lambda s: (ite(move(s), s[0] + 1, s[0]), ite(move(s), s[1] + 2, s[1])),
        {"safe": lambda s: s[1] - s[0] <= 10, "sync": lambda s: s[0] == s[1]},
        domain=lambda s: both(s[0] >= 0, s[1] >= 0, s[1] <= 2 * s[0], 2 * s[0] - s[1] <= 2),
        initial=lambda s: s[1] == 0,
    )
    runs = _Runs(p)
    assert runs.follow((0, 0))[1] != runs.follow((1, 0))[1]
    assert runs.follow((0, 0))[1] == runs.follow((0, 0))[1]
    B = learn_bisimulation(p)
    B.verify()
    v = B.check("G safe")
    assert not v.holds and v.counterexample == (0, 0)
    assert B.check("(F G safe) | (F G !safe)").holds
    assert v.classes[B.class_of((1, 0))]


def test_signature_only_for_runs_that_rest():
    """No signature for a run that repeats a cycle or grows for ever."""
    swap = IntegerProgram(("x", "y"), lambda s: (s[1], s[0]), {"up": lambda s: s[0] > s[1]})
    grow = IntegerProgram(("x",), lambda s: (s[0] + 1,), {"up": lambda s: s[0] > 0})
    assert _Runs(swap).follow((1, 2))[1] is None
    runs = _Runs(grow, steps=100)
    states, number = runs.follow((-3,))
    assert number is None and (0,) in states and (1,) in states
    assert runs.steps == 50


def test_describe_leaves_out_empty_leaves():
    """A leaf without a state and a test with one possible answer are not printed."""
    p = countdown(lambda s: s[0] <= 0, lambda s: s[0] <= 0)
    B = learn_bisimulation(p)
    obs, c = p.observation((0,)), B.class_of((0,))
    tree = ObservationTree(obs, 1, ((1,),), (-5,), (c, c), (False, True))
    B = dataclasses.replace(B, trees=tuple(tree if t.observation == obs else t for t in B.trees))
    assert "[goal]: all; stays for ever" in B.describe()


def test_region_is_the_class():
    """``region`` as a solver term and ``class_of`` on numbers agree."""
    z3 = pytest.importorskip("z3")
    B = learn_bisimulation(euclid())
    x = B.program.terms()["x"]
    for c in range(B.n_classes):
        term = B.region([c])
        for p in [(3, 5), (0, 4), (-2, 7), (6, 6), (1, 1)]:
            got = z3.simplify(z3.substitute(term, *((v, z3.IntVal(q)) for v, q in zip(x, p))))
            assert z3.is_true(got) == (B.class_of(p) == c)


# ----------------------------------------------------------------------------- variants


def test_strong_bisimulation_counts_steps():
    """x in 0..3 falls to 0. The stutter version forgets the steps, the strong one keeps them."""
    dom = {"domain": lambda s: both(s[0] >= 0, s[0] <= 3)}
    p = IntegerProgram(
        ("x",), lambda s: (ite(s[0] > 0, s[0] - 1, 0),), {"zero": lambda s: s[0] == 0}, **dom
    )
    weak, strong = learn_bisimulation(p), learn_bisimulation(p, strong=True)
    strong.verify()
    assert weak.n_classes == 2 and strong.n_classes == 4
    for x in range(4):
        assert strong.successor[strong.class_of((x,))] == strong.class_of(p.step((x,)))
    v = strong.check("X X zero")
    assert [v.classes[strong.class_of((x,))] for x in range(4)] == [True, True, True, False]


def test_features_for_a_nonlinear_program():
    """x falls while x y > 0: the test and the observation use a product, given as a feature."""
    p = IntegerProgram(
        ("x", "y"),
        lambda s: (ite(s[0] * s[1] > 0, s[0] - 1, s[0]), s[1]),
        {"stop": lambda s: s[0] * s[1] <= 0},
        domain=lambda s: both(s[0] >= -9, s[0] <= 9, s[1] >= 0, s[1] <= 9),
    )
    B = learn_bisimulation(p, features=lambda s: (s[0], s[1], s[0] * s[1]))
    B.verify()
    assert B.check("F stop").holds and B.n_classes == 2


def test_nondeterministic_programs_are_refused():
    p = IntegerProgram(("x",), (lambda s: (s[0] + 1,), lambda s: (s[0] - 1,)), {})
    assert p.successors((3,)) == ((4,), (2,)) and not p.deterministic
    with pytest.raises(ValueError, match="deterministic"):
        learn_bisimulation(p)
    with pytest.raises(ValueError, match="2 successors"):
        p.step((3,))


def test_time_limit():
    with pytest.raises((LearningFailed, SolverUndecided)):
        learn_bisimulation(euclid(), time_limit=1e-6)


PATH = """
import sys, time
import z3
from ddma.methods import bisimulation_learning as m
from ddma.methods.integer_program import IntegerProgram, ite

m.PATIENCE = 2_000  # so that the learner starts afresh
solve = m._Learner.solve

def slow(self):  # a machine on which every question takes longer
    time.sleep(float(sys.argv[1]))
    print("question", len(self.tracked))
    return solve(self)

def limit(self, name, value, set_=z3.Solver.set):  # 60 s per question, less what is used up
    if name == "timeout" and value < 30_000:
        print("cut off by the clock")
    set_(self, name, value)

m._Learner.solve = slow
z3.Solver.set = limit
p = IntegerProgram(
    ("x", "y"),
    lambda s: (ite(s[0] > s[1], s[0] - s[1], s[0]), ite(s[1] > s[0], s[1] - s[0], s[1])),
    {"done": lambda s: s[0] == s[1]},
)
b = m.learn_bisimulation(p, log=print)
b.verify()
print(b.samples, b.rounds, b.trees, b.successor)
"""


def test_the_search_does_not_depend_on_the_speed_of_the_machine():
    """Fresh starts of the learner are counted in steps of the solver, not in seconds, and
    Python's random hashes of strings change nothing. (One process per search, because Z3 keeps a
    state between two searches.) Hashes 0 and 1 gave two paths while Python's garbage collector
    could free terms of Z3 in the middle of a search."""
    paths = [
        subprocess.run(
            [sys.executable, "-c", PATH, delay],
            env={**os.environ, "PYTHONHASHSEED": hashes},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for delay, hashes in (("0", "0"), ("0.02", "1"))
    ]
    assert paths[0] == paths[1]
    assert "clock" not in paths[0]
    lines = [line for line in paths[0].splitlines() if line.startswith("sizes")]
    assert any(p == q for p, q in zip(lines, lines[1:]))  # the same template, started afresh


def test_time_limit_covers_the_verifier():
    """A question Z3 cannot answer ends at the limit of the whole search."""
    p = IntegerProgram(
        ("x", "y", "z"), lambda s: s, {"a": lambda s: s[0] ** 3 + s[1] ** 3 + s[2] ** 3 == 114}
    )
    start = time.perf_counter()
    for limit in (0.05, 0.07, 0.09, 2):  # rounding to milliseconds must not end a question early
        with pytest.raises(LearningFailed):
            learn_bisimulation(p, time_limit=limit)
    assert time.perf_counter() - start < 10


def test_time_limit_covers_the_domain():
    """Time that runs out while Z3 works on the domain is a failure of the search."""
    p = IntegerProgram(
        ("x", "y", "z"),
        lambda s: (s[0] * s[1] + 1, s[1] * s[2] + 1, s[2] * s[0] + 1),
        {"a": lambda s: s[0] > 5},
        domain=lambda s: both(
            s[0] >= 1, s[1] >= 1, s[2] >= 1, s[0] ** 3 + s[1] ** 3 != s[2] ** 3 + 5
        ),
    )
    start = time.perf_counter()
    with pytest.raises(LearningFailed):
        learn_bisimulation(p, time_limit=1, query_timeout=60)
    with pytest.raises(SolverUndecided):  # a time of less than 1 ms is not "no limit"
        p.check_domain(1e-4)
    assert time.perf_counter() - start < 10


def test_undecided_side_question_keeps_the_counterexample(monkeypatch):
    """The search goes on when only a question for more samples is undecided."""
    ask, n = _Verifier.violation, []

    def violation(self, cand, c, *where):
        if where and n:
            raise SolverUndecided("test")
        n.append(1)
        return ask(self, cand, c, *where)

    monkeypatch.setattr(_Verifier, "violation", violation)
    B = learn_bisimulation(euclid())
    monkeypatch.undo()
    B.verify()
    assert B.n_classes == 3


def test_tree_reads_its_leaves():
    t = ObservationTree(frozenset(), 2, ((1,), (1,), (1,)), (0, -5, 5), (0, 1, 2, 3))
    assert [t.leaf((x,)) for x in (7, 2, -2, -9)] == [0, 1, 2, 3]


@pytest.mark.parametrize("text", ["F a", "G a", "a U b", "a W b", "a R b", "a M b", "X a",
                                  "a -> F b", "(F a) xor (G b)", "a <-> X b", "G F a"])  # fmt: skip
def test_formulas_on_a_lasso(text):
    """The fixed points agree with the definition of each operator read along the run."""
    from ddma.core import parse_ltl

    g = (1, 2, 3, 1, 4)  # 0 -> 1 -> 2 -> 3 -> 1 and a loop at 4
    names = [frozenset(s) for s in ("", "a", "b", "ab")]

    def holds(f, c, obs):
        run = [c]  # the truth at a position depends on its class only; 10 steps see them all
        while len(run) < 10:
            run.append(g[run[-1]])
        a = [[holds(h, d, obs) for d in run] for h in f.args]

        def until(p, q):
            return any(q[j] and all(p[:j]) for j in range(10))

        neg = [[not v for v in row] for row in a]
        return {
            "ap": lambda: f.name in obs[c],
            "X": lambda: a[0][1],
            "F": lambda: any(a[0]),
            "G": lambda: all(a[0]),
            "U": lambda: until(a[0], a[1]),
            "W": lambda: until(a[0], a[1]) or all(a[0]),
            "R": lambda: not until(neg[0], neg[1]),
            "M": lambda: until(a[1], [x and y for x, y in zip(*a)]),
            "implies": lambda: neg[0][0] or a[1][0],
            "xor": lambda: a[0][0] != a[1][0],
            "equiv": lambda: a[0][0] == a[1][0],
        }[f.op]()

    f = parse_ltl(text)
    for obs in itertools.islice(itertools.product(names, repeat=5), 0, None, 7):
        got = _along_quotient(f, g, obs)
        assert got == [holds(f, c, obs) for c in range(5)], (text, obs)
