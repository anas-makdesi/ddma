"""Timed automata, clock regions and the check of Alur and Dill 1994 (R-0184)."""

from __future__ import annotations

import dataclasses
import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    Equal,
    ExplicitTransitions,
    HybridTime,
    Relation,
    RelationError,
    compose,
    parse_ltl,
    relation_kind,
)
from ddma.core.goal.automata import Acceptance, read_hoa
from ddma.methods.timed_automata import (
    ClockConstraint,
    Region,
    TimedAutomaton,
    TimedEdge,
    check,
    clock_regions,
    next_region,
    parallel,
    region_bound,
    region_of,
)
from ddma.synthesis.emptiness import accepting_lasso, accepting_states

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import tcs1994_alur as paper  # noqa: E402

INF, FIN = (lambda i: Acceptance("Inf", set=i)), (lambda i: Acceptance("Fin", set=i))


def loop(event="a", guard=None, resets=(), clocks=("x",), **kw):
    return TimedAutomaton(("s",), "s", clocks, (TimedEdge("s", "s", event, guard, resets),), **kw)


# ---------------------------------------------------------------------- clock constraints


@pytest.mark.parametrize(
    "text, yes, no",
    [
        ("x < 2", [0, 1.9], [2, 3]),
        ("2 < x <= 5", [3, 5], [2, 6]),
        ("x = 3", [3], [2.9, 3.1]),
        ("x == 0.1", [Fraction(1, 10)], [0.2]),
        ("not (x < 1 or x > 1/2*0 and x > 2)".replace("1/2*0", "0"), [1, 2], [0.5, 3]),
        ("x != 1", [0, 2], [1]),
        ("1/2 >= x", [0.5], [0.6]),
        ("true", [0], []),
        (None, [0], []),
    ],
)
def test_constraints_read_and_evaluated(text, yes, no):
    c = ClockConstraint.parse(text)
    for v in yes:
        assert c.evaluate({"x": Fraction(v) if isinstance(v, int) else v})
    for v in no:
        assert not c.evaluate({"x": v})
    again = ClockConstraint.parse(str(c))
    x = np.linspace(0, 6, 121)
    assert np.array_equal(
        np.broadcast_to(c.evaluate({"x": x}), x.shape),
        np.broadcast_to(again.evaluate({"x": x}), x.shape),
    )


@pytest.mark.parametrize("text", ["x < y", "x + y < 2", "x", "x < -1", "x < 2 <", "f(x) < 1",
                                  "x is 1", "1 < 2"])  # fmt: skip
def test_constraints_refused(text):
    with pytest.raises(ValueError):
        ClockConstraint.parse(text)


def test_satisfiable():
    ok = lambda t: ClockConstraint.parse(t).satisfiable()  # noqa: E731
    assert ok("1 < x < 2 and y = 3") and ok("x > 7") and not ok("x < 1 and x > 1")
    assert not ok("x < 0") and not ok("x = 1 and not (x <= 1 or y > 2)")


# ---------------------------------------------------------------------- regions


def test_regions_of_the_paper():
    regions = clock_regions((2, 1))  # Ex. 4.4, Fig. 9
    assert len(regions) == len(set(regions)) == 28
    assert region_bound((2, 1)) == 192
    assert len(clock_regions((2,))) == 6  # 0, (0,1), 1, (1,2), 2, above


@pytest.mark.parametrize("largest", [(2, 1), (0, 1), (1, 1, 1), (3,)])
def test_regions_agree_with_the_definition(largest):
    """Def. 4.3 checked on random readings, and the next region (Def. 4.6) on a fine time grid."""
    rng = np.random.default_rng(1)
    regions = set(clock_regions(largest))
    assert len(regions) <= region_bound(largest)
    seen = set()
    top = 6 * max(largest) + 9
    readings = [
        tuple(Fraction(int(k), 6) for k in rng.integers(0, top, len(largest))) for _ in range(1500)
    ]
    for v in readings:
        q = region_of(v, largest)
        assert q in regions and region_of(q.point(), largest) == q
        seen.add(q)
        steps = [region_of([x + Fraction(k, 60) for x in v], largest) for k in range(1, 60)]
        later = next((r for r in steps if r != q), None)
        if later is not None:
            assert next_region(q, largest) == later
    assert len(seen) > 0.9 * len(regions)

    def alike(u, v):  # the three conditions of Def. 4.3
        for x, y, c in zip(u, v, largest):
            if int(x) != int(y) and not (x > c and y > c):
                return False
        for i, c in enumerate(largest):
            if (u[i] > c) != (v[i] > c):
                return False
            if u[i] <= c and (u[i] % 1 == 0) != (v[i] % 1 == 0):
                return False
            for j, d in enumerate(largest):
                if u[i] <= c and u[j] <= d and (u[i] % 1 <= u[j] % 1) != (v[i] % 1 <= v[j] % 1):
                    return False
        return True

    for u, v in itertools.product(readings[:60], repeat=2):
        assert (region_of(u, largest) == region_of(v, largest)) == alike(u, v)


def test_last_region_has_no_next():
    assert next_region(Region((3, 2), (-1, -1)), (2, 1)) is None


# ---------------------------------------------------------------------- emptiness


def _brute(n, src, dst, col, acc, start):
    """Accepting run from ``start`` by trying every set of edges as the set met infinitely
    often."""
    reach = np.eye(n, dtype=bool)
    for s, t in zip(src, dst):
        reach[s, t] = True
    for k in range(n):
        reach |= reach[:, [k]] & reach[[k]]
    m = len(src)
    for size in range(1, m + 1):
        for E in itertools.combinations(range(m), size):
            nodes = {src[e] for e in E} | {dst[e] for e in E}
            R = np.eye(n, dtype=bool)
            for e in E:
                R[src[e], dst[e]] = True
            for k in range(n):
                R |= R[:, [k]] & R[[k]]
            if all(R[a, b] for a in nodes for b in nodes) and reach[start, src[E[0]]]:
                if acc.accepts(np.flatnonzero(col[list(E)].any(axis=0))):
                    return True
    return False


def test_emptiness_against_brute_force():
    rng = np.random.default_rng(3)
    conditions = [
        Acceptance("t"), Acceptance("f"), INF(0), FIN(0),
        Acceptance("and", (INF(0), FIN(1))),
        Acceptance("or", (Acceptance("and", (INF(0), INF(1))), FIN(2))),
        Acceptance("and", (Acceptance("or", (FIN(0), INF(1))), Acceptance("or", (FIN(1), INF(2))))),
    ]  # fmt: skip
    conditions += [c.negation() for c in conditions[4:]]
    found = 0
    for trial in range(120):
        n, m = 4, int(rng.integers(3, 8))
        src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
        col = rng.random((m, 3)) < 0.35
        acc = conditions[trial % len(conditions)]
        good = accepting_states(n, src, dst, col, acc)
        for s in range(n):
            assert good[s] == _brute(n, src, dst, col, acc, s)
            run = accepting_lasso(n, src, dst, col, acc, s)
            assert (run is not None) == good[s]
            if run is not None:
                found += 1
                path = run.edges(len(run.prefix) + 2 * len(run.cycle))
                assert src[path[0]] == run.start == s
                assert all(dst[a] == src[b] for a, b in itertools.pairwise(path))
                assert acc.accepts(np.flatnonzero(col[list(run.cycle)].any(axis=0)))
    assert found > 50


def test_negation_and_shift():
    a = Acceptance("or", (Acceptance("and", (INF(0), FIN(1))), INF(2)))
    for k in range(4):
        for sets in itertools.combinations(range(3), k):
            assert a.negation().accepts(sets) != a.accepts(sets)
            assert a.shifted(4).accepts({s + 4 for s in sets}) == a.accepts(sets)


def test_emptiness_refuses():
    with pytest.raises(ValueError, match="complemented"):
        accepting_states(1, [0], [0], [[True]], Acceptance("Inf", set=0, negated=True))
    with pytest.raises(ValueError, match="without a column"):
        accepting_states(1, [0], [0], [[True]], INF(3))
    with pytest.raises(ValueError, match="0..n-1"):
        accepting_states(1, [0], [1], [[True]], INF(0))


# ---------------------------------------------------------------------- region automaton


def random_automaton(rng, strict=True, deterministic=False, n_loc=3, clocks="xy", **kw):
    guards = [None, "x < 1", "x = 1", "x > 1", "y <= 1", "y > 1", "x >= 1 and y < 2", "y = 0",
              "x < 1/2"]  # fmt: skip
    guards = [g for g in guards if not g or set(g) & {"x", "y"} <= set(clocks)]
    rows = []
    for s in range(n_loc):
        for a in "ab":
            for _ in range(1 if deterministic else 2):
                guard, to = guards[rng.integers(len(guards))], int(rng.integers(n_loc))
                resets = [c for c in clocks if rng.random() < 0.4]
                rows.append(TimedEdge(s, to, a, guard, resets))
    acc = {int(rng.integers(n_loc))}
    return TimedAutomaton(tuple(range(n_loc)), 0, tuple(clocks), tuple(rows), events="ab",
                          accepting=acc, strict=strict, **kw)  # fmt: skip


@pytest.mark.parametrize("strict", [True, False])
def test_region_automaton_follows_every_run_and_back(strict):
    """Both ways of the relation on random automata: each random timed step has an edge with the
    same event into the region reached, and from a random reading of each state's region each edge
    can be taken after some delay."""
    rng = np.random.default_rng(5)
    from ddma.methods.timed_automata import _delay

    steps = 0
    for _ in range(12):
        A = random_automaton(rng, strict)
        R = A.region_automaton()
        out = {(int(s), A.edges[k].event, int(d)) for s, d, k in zip(R.src, R.dst, R.edge)}
        for _ in range(25):
            word, t = [], Fraction(0)
            for _ in range(5):
                t += Fraction(int(rng.integers(1 if strict else 0, 7)), 4)
                word.append(("ab"[rng.integers(2)], t))
            for run in A.run(word):
                at = [R.locate(*c) for c in run]
                assert None not in at
                for (a, _), i, j in zip(word, at, at[1:]):
                    assert (i, frozenset(a), j) in out
                    steps += 1
        for r in range(0, R.n_edges, 7):
            s, q = R.states[R.src[r]]
            wait = _delay(q.point(), R.at[r], R.largest, strict)
            values = [v / A.scale for v in q.point()]
            e = A.edges[R.edge[r]]
            moved = [v + wait / A.scale for v in values]
            assert e.guard.evaluate(dict(zip(A.clocks, moved)))
            assert R.locate(e.target, A._reset(moved, e)) == R.dst[r]
    assert steps > 100


@pytest.mark.parametrize("strict", [True, False])
def test_accepted_words_run_and_time_grows(strict):
    rng = np.random.default_rng(6)
    full = 0
    for _ in range(25):
        A = random_automaton(rng, strict)
        R = A.region_automaton()
        lasso = R.lasso()
        if lasso is None:
            continue
        full += 1
        n = len(lasso.prefix) + 30 * len(lasso.cycle)
        run = R.timed_run(lasso, n)
        assert A.possible(run.word)  # the word is possible, with exact times
        times = [t for _, t in run.word]
        k = 10 * len(lasso.cycle)
        assert times[-1] - times[-1 - k] >= Fraction(1, 2 * A.scale) * 9  # no convergence
        assert set(A.accepting) & set(run.locations[-1 - len(lasso.cycle):])  # fmt: skip
    assert full >= 8


def test_examples_of_the_paper():
    A0 = paper.fig10()
    R = A0.region_automaton()
    assert (R.n_states, R.n_edges) == (9, 19)  # Fig. 10
    assert [R.states[R.src[r]][0] for r in R.lasso().cycle] == ["s3"]
    assert not any(s == "s2" and R.live()[i] for i, (s, _) in enumerate(R.states))
    assert paper.words(A0, 5) == ["acaca", "acacd", "acddd"]  # Ex. 4.15
    path = paper.fig4().run(paper.timed("a 2, b 2.7, c 2.8, d 5"))[0]  # Ex. 3.9
    assert [tuple(float(v) for v in c[1]) for c in path] == [
        (0, 0), (0, 2), (0.7, 0), (0.8, 0.1), (3, 2.3)]  # fmt: skip
    assert paper.fig7().run(paper.timed("a 1, b 1.5, a 2, b 2.25, a 3, b 3.125"))  # Ex. 3.16
    assert not paper.fig6().run(paper.timed("b 1, b 4"))  # Ex. 3.14
    assert not any(A().is_empty() for A in (paper.fig5, paper.fig7, paper.fig8, paper.fig14))


def test_muller_family_is_exact():
    """Fig. 8 with other families: {s0, s1} needs b for ever, {s0} alone is impossible."""
    A = paper.fig8()
    only_b = A._with(condition=None, marks=None, muller=[{"s0", "s1"}])
    run = only_b.region_automaton().timed_run()
    assert {tuple(a) for a, _ in run.word[run.repeats_from :]} == {("a",), ("b",)}
    assert A._with(condition=None, marks=None, muller=[{"s0"}]).is_empty()
    assert A._with(condition=None, marks=None, muller=[]).is_empty()


def test_time_must_grow():
    """x < 1 for ever without a reset is empty (Def. 4.11), and with equal times allowed the loop
    with guard x = 0 needs the added condition that time moves."""
    assert loop(guard="x < 1").is_empty()
    assert not loop(guard="x < 1", resets="x").is_empty()
    R = loop(guard="x = 0", strict=False).region_automaton()
    assert R.n_edges == 1 and R.colours[0, 0]  # progressive as in Def. 4.11 ...
    assert R.is_empty() and not R.live()[0]  # ... but time stays at 0
    assert loop(guard="x = 0").region_automaton().n_edges == 0
    assert not loop(guard="x = 0", strict=False, clocks=("x", "y"),
                    resets="y")._with(edges=(TimedEdge("s", "s", "a", "x = 0 or y > 1", "x"),)
                                      ).is_empty()  # fmt: skip


def test_no_clocks_and_fractions():
    A = loop(clocks=())
    assert not A.is_empty() and A.region_automaton().n_states == 1
    B = loop(guard="x = 1/3", resets="x")
    assert B.scale == 3 and B.largest == (1,)
    assert [t for _, t in B.region_automaton().timed_run(letters=3).word] == [
        Fraction(1, 3), Fraction(2, 3), Fraction(1)]  # fmt: skip


def test_untimed_automaton():
    U = paper.fig10().region_automaton().untimed()
    assert U.aps == ("a", "b", "c", "d") and U.n_states == 9
    assert U.acceptance_kind == "generalized_buchi"
    assert read_hoa(U.to_hoa()).edges == U.edges
    assert len(U.step(0, {"a"})) == 3 and not U.step(0, {"a", "b"})


# ---------------------------------------------------------------------- core records


def test_abstraction_and_relation():
    A = paper.fig10()
    R = A.region_automaton()
    ab = R.as_abstraction()
    assert ab.relation.kind == "time_abstract_simulation" and ab.relation.two_sided
    assert ab.relation.transfers == {"verification"}
    assert ab.guarantee.status == "published" and not ab.conditional()
    assert ab.time_scope.describe() == "in the order of events, whatever their times"
    assert isinstance(ab.concrete.time, HybridTime)
    q = ab.relation.witness.abstract_state((3, [0.5, 0.25]))
    assert R.states[q][0] == "s3" and ab.relation.witness.contains((3, [0.5, 0.25]), q)
    assert ab.relation.witness.abstract_state((2, [0.0, 0.0])) is None
    assert ab.concrete.output_map((3, [0.5, 0.25])) == ab.abstract.output_map(q) == 3
    assert ab.concrete.initial.contains((0, [0, 0])) and not ab.concrete.initial.contains(
        (1, [0, 0])
    )
    assert ab.to_dict()["relation"]["kind"] == "time_abstract_simulation"


def test_finite_transitions_and_progress():
    R = paper.fig10().region_automaton()
    T = R.finite_transitions()
    assert T.n_states == 9 and T.n_inputs == 4 and T.n_transitions() == 19
    x, y = T.progress
    assert x.certified and x.origin == "computed" and "0 < x <= 1" in x.statement
    inside = {i for i, (_, q) in enumerate(R.states) if q.rank[0] > 0 or q.whole[0] == 1}
    assert set(np.flatnonzero(x.states)) == {i for i in inside if R.states[i][1].rank[0] >= 0}
    # only d is read: time grows, so y cannot stay below 1; the bare table does not know that
    d = R.letters.index(frozenset({"d"}))
    only_d = np.zeros(T.n_inputs, bool)
    only_d[d] = True
    D = ExplicitTransitions(T.enabled_mask & only_d, *T.rows())
    above = np.array([q.rank[1] == -1 for _, q in R.states])
    at = R.locate("s3", (1.5, 0.5))
    assert not D.reach_avoid(above).winning[at]
    assert D.reach_avoid(above, progress=T.progress).winning[at]


def test_relation_kind_checks():
    kind = relation_kind("time_abstract_simulation")
    assert not kind.needs_interface and kind.output_condition
    ab = paper.fig3().region_automaton().as_abstraction()
    rel = Relation("time_abstract_simulation", "concrete", Equal())
    with pytest.raises(RelationError, match="steps only"):
        kind.check(ab.abstract, ab.abstract, rel)
    with pytest.raises(RelationError, match="no interface"):
        kind.check(ab.concrete, ab.abstract, dataclasses.replace(rel, interface=object()))
    with pytest.raises(Exception, match="compos"):
        compose(ab, ab)


def test_hybrid_system():
    A = paper.fig4()
    H = A.hybrid().hybrid
    z = H.jump(H.flow((0, [0.0, 0.0]), None, 2.0), 0)
    z = H.jump(H.flow(z, None, 0.7), 1)
    assert z[0] == 2 and np.allclose(z[1], [0.7, 0.0])
    assert not H.can_jump((2, [1.0, 0.3]), 2) and H.can_jump((2, [0.9, 0.3]), 2)
    assert [j.name for j in H.jumps] == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="finite automaton"):
        loop(clocks=()).hybrid()


# ---------------------------------------------------------------------- systems and checks


def test_parallel_is_the_intersection_for_equal_events():
    rng = np.random.default_rng(8)
    seen = 0
    for _ in range(12):
        A, B = random_automaton(rng, n_loc=2), random_automaton(rng, n_loc=2, clocks="x")
        both = parallel([A, B])
        assert both.clocks == ("x_1", "y", "x_2")
        run = both.region_automaton().timed_run(letters=12)
        for _ in range(15):
            t = np.cumsum(rng.integers(1, 6, 4)).tolist()
            word = [("ab"[rng.integers(2)], Fraction(v, 4)) for v in t]
            assert both.possible(word) == bool(A.run(word) and B.run(word))
        if run is not None:
            seen += 1
            assert A.possible(run.word) and B.possible(run.word)
    assert seen >= 2


def test_parallel_with_other_events():
    P, Q = paper.channels(False)
    both = parallel([P, Q])
    assert {tuple(sorted(e.event)) for e in both.edges} == {
        ("a",), ("b",), ("c",), ("a", "c")}  # fmt: skip
    # each part must take part for ever: a part that is stuck makes the whole empty
    once = TimedAutomaton((0, 1), 0, (), (TimedEdge(0, 1, "z"),))
    assert parallel([P, once]).is_empty()
    assert not parallel([P, loop("z", clocks=())]).is_empty()


def _spec_rejects(P, word):
    """Whether the run of the deterministic P over the word has no edge at some letter."""
    seen = [(a & P.events, t) for a, t in word if a & P.events]
    return not P.possible(seen)


def test_check_against_direct_runs():
    rng = np.random.default_rng(9)
    kinds = {True: 0, False: 0}
    for _ in range(80):
        S = random_automaton(rng, n_loc=2, clocks="x")
        P = random_automaton(rng, deterministic=True, n_loc=2)
        assert P.is_deterministic()
        P = P if rng.random() < 0.5 else P._with(condition=None, marks=None)
        r = check(S, P)
        kinds[r.holds] += 1
        if r.holds:
            assert r.guarantee.status == "published" and r.counterexample is None
            word = S.region_automaton().timed_run(letters=12)
            if word is not None:
                assert P.possible(word.word)
        else:
            assert S.possible(r.counterexample.word)
            fails = any(s[1] is None for s in r.counterexample.locations)
            assert _spec_rejects(P, r.counterexample.word) == fails
            if not fails:  # the specification follows, but visits no accepting location for ever
                again = r.counterexample.locations[r.counterexample.repeats_from :]
                assert all(0 not in P.marks[s[1]] for s in again)
    assert min(kinds.values()) >= 5


def test_check_with_a_specification_from_parallel():
    """Each part of a parallel specification must see infinitely many events, so parts are to be
    checked one by one; with fewer events than the system it is refused."""
    S = TimedAutomaton((0, 1), 0, (), (TimedEdge(0, 1, "a"), TimedEdge(1, 1, "b")))
    P1, P2 = loop("a", clocks=()), loop("b", clocks=())
    assert check(S, P1).holds and check(S, P2).holds
    assert not check(S, parallel([P1, P2])).holds
    with pytest.raises(ValueError, match="one by one"):
        check(S, parallel([P1]))


def test_guarantee_names_the_model_of_time():
    """b directly after a is impossible only because two events never have the same time."""

    def system(strict):
        return TimedAutomaton((0, 1), 0, "x", (
            TimedEdge(0, 1, "a", None, "x"), TimedEdge(1, 1, "b", "x = 0"),
            TimedEdge(1, 1, "c", "x > 0")), strict=strict)  # fmt: skip

    def no_b(strict):
        return TimedAutomaton((0,), 0, (), (TimedEdge(0, 0, "a"), TimedEdge(0, 0, "c")),
                              events="abc", strict=strict)  # fmt: skip

    r = check(system(True), no_b(True))
    assert r.holds and [a.name for a in r.guarantee.assumptions] == ["positive_delays"]
    assert not check(system(False), no_b(False)).holds
    with pytest.raises(MemoryError):
        check(system(True), no_b(True), max_states=1)


def test_edge_listed_twice_is_deterministic():
    A = paper.fig14()
    assert A._with(edges=A.edges + A.edges[:1]).is_deterministic()


def test_railroad_crossing():
    S = paper.crossing()
    R = S.region_automaton()
    assert (R.n_states, R.n_edges) == (233, 4682)
    assert (~R.live()).sum() == 20 and (~R.live(accepted=True)).sum() == 106
    assert check(S, paper.safety()).holds
    assert check(S, paper.closing_time()).holds
    assert check(S, paper.closing_time(7)).holds and not check(S, paper.closing_time("6.5")).holds
    untimed = check(paper.crossing(timed=False), paper.safety())
    assert not untimed.holds and frozenset({"in"}) in [a for a, _ in untimed.counterexample.word]


def test_figures_20_and_21_as_drawn():
    S = paper.crossing()
    r = check(S, paper.safety(S.events))
    assert not r.holds
    first = next(i for i, s in enumerate(r.counterexample.locations) if s[1] is None)
    assert r.counterexample.word[first - 1][0] == {"idG"}  # an event the text leaves out
    with pytest.raises(ValueError, match="not deterministic"):
        check(S, paper.closing_time(loop="true"))


def test_check_channels_and_example_6_2():
    order = paper.cycle("abc")
    assert check(parallel(paper.channels(True)), order).holds
    assert not check(parallel(paper.channels(False)), order).holds
    assert check(paper.fig5(), paper.fig14()).holds
    assert not check(paper.fig3()._with(edges=paper.fig3().edges[:1] + (
        TimedEdge("s1", "s0", "b"),)), paper.fig14()).holds  # fmt: skip


def test_check_waiting_specification():
    """A specification that waits for ever where it is not accepting rejects."""
    S = TimedAutomaton((0, 1), 0, (), (TimedEdge(0, 1, "go"), TimedEdge(1, 1, "tick")))
    P = TimedAutomaton((0, 1), 0, (), (TimedEdge(0, 1, "go"),), accepting={0})
    assert not check(S, P).holds
    assert check(S, P._with(condition=None, marks=None, accepting={1})).holds


def test_refusals():
    with pytest.raises(ValueError, match="unknown location"):
        TimedAutomaton(("s",), "s", (), (TimedEdge("s", "t", "a"),))
    with pytest.raises(ValueError, match="unknown clocks"):
        loop(guard="z < 1")
    with pytest.raises(ValueError, match="one of accepting"):
        loop(accepting="s", muller=[{"s"}])
    with pytest.raises(ValueError, match="at least one event"):
        TimedEdge("s", "s", ())
    with pytest.raises(ValueError, match="times must grow"):
        loop().run([("a", 1), ("a", 1)])
    assert loop(strict=False).run([("a", 1), ("a", 1)])
    with pytest.raises(ValueError, match="agree on strict"):
        parallel([loop(), loop(strict=False)])
    with pytest.raises(ValueError, match="agree on strict"):
        check(loop(), loop(strict=False))
    with pytest.raises(ValueError, match="never does"):
        check(loop(), loop("b"))
    with pytest.raises(MemoryError):
        paper.fig10().region_automaton(max_states=3)


def test_formula_labels():
    A = loop(parse_ltl("a & !b"), events=("a", "b", "c"), clocks=())
    assert {e.event for e in A.explicit().edges} == {frozenset("a"), frozenset("ac")}
    two = TimedAutomaton(("s", "t"), "s", (), (TimedEdge("s", "s", parse_ltl("!a")),
                                               TimedEdge("s", "t", parse_ltl("!b"))),
                         events=("a", "b"))  # fmt: skip
    assert two.is_deterministic()  # no nonempty set of a, b avoids both
    assert not two._with(events=("a", "b", "c")).is_deterministic()


def test_script_output(capsys):
    paper.main()
    expected = Path(paper.__file__).parent / "expected" / "tcs1994_alur.txt"
    assert capsys.readouterr().out == expected.read_text()
