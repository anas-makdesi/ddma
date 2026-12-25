"""Zones of clock readings (Behrmann et al. 2006, R-0220), checked against the exact regions."""

from __future__ import annotations

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from ddma.core import parse_ltl
from ddma.methods.clock_zones import (
    EXTRAPOLATIONS,
    INF,
    Zone,
    ZoneGraph,
    clock_bounds,
    extrapolate,
    reach,
    simulated,
    with_invariants,
)
from ddma.methods.timed_automata import TimedAutomaton, TimedEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import sttt2006_behrmann as paper  # noqa: E402
import tcs1994_alur  # noqa: E402


def random_automaton(rng, clocks=("x", "y"), locations=4, edges=7, size=3) -> TimedAutomaton:
    def compare():
        op = rng.choice(["<", "<=", ">", ">=", "==", "!="])
        half = "/2" if rng.random() < 0.2 else ""
        return f"{rng.choice(clocks)} {op} {rng.integers(0, size + 1)}{half}"

    def guard():
        r = rng.random()
        if r < 0.2:
            return None
        if r < 0.5:
            return compare()
        text = f"{compare()} {rng.choice(['and', 'and', 'or'])} {compare()}"
        return f"not ({text})" if r > 0.9 else text

    made = tuple(
        TimedEdge(int(rng.integers(locations)), int(rng.integers(locations)),
                  str(rng.choice(["a", "b"])), guard(),
                  tuple(x for x in clocks if rng.random() < 0.4))
        for _ in range(edges)
    )  # fmt: skip
    return TimedAutomaton(tuple(range(locations)), 0, clocks, made, strict=bool(rng.random() < 0.5))


# ---------------------------------------------------------------------- against the regions


@pytest.mark.parametrize("seed", range(40))
def test_same_locations_and_edges_as_the_region_automaton(seed):
    """Thm. 1: for every operator, with and without numbers per location."""
    rng = np.random.default_rng(seed)
    A = random_automaton(rng, clocks=("x", "y", "z")[: 1 + seed % 3], size=2 + (seed % 3 < 2))
    R = A.region_automaton()
    where = {s for s, _ in R.states}
    taken = set(R.edge.tolist())
    for kind, by_location, sub in itertools.product(EXTRAPOLATIONS, (True, False), (True, False)):
        G = ZoneGraph(A, kind, by_location, sub)
        assert G.reachable() == where
        assert set(G.edge.tolist()) == taken
        # complete: what can be done from any reading that is possible just after an event can be
        # done from some state (a region holds readings that are only as good as a possible one)
        b = clock_bounds(A, by_location)
        for s, q in R.states:
            i, wait = A.locations.index(s), Fraction(1, 32) if A.strict else 0
            v = [t / A.scale + wait for t in q.point()]
            L, U = ({x: None if c < 0 else Fraction(int(c), A.scale) for x, c in zip(A.clocks, row)}
                    for row in (b.lower[i], b.upper[i]))  # fmt: skip
            here = [G.zone(k) for k in np.flatnonzero(G.location == i)]
            assert any(simulated(Z, v, L, U) for Z in here)


@pytest.mark.parametrize("seed", range(12))
def test_every_state_has_a_run_and_the_relation_is_a_simulation(seed):
    rng = np.random.default_rng(100 + seed)
    A = random_automaton(rng)
    G = ZoneGraph(A, "LU+", subsumption=seed % 2 == 0)
    for k in range(G.n_states):
        run = G.run(k)
        assert run.locations[-1] == A.locations[G.location[k]]
        paths = [p for p in A.run(run.word) if tuple(s for s, _ in p) == run.locations]
        assert paths  # the times are possible, exactly
    # walk at random and follow in the graph
    ab = G.as_abstraction()
    related = ab.relation.witness.contains
    assert ab.relation.kind == "time_abstract_simulation" and not ab.relation.two_sided
    for _ in range(30):
        s, v, q = 0, (Fraction(0),) * 2, 0
        assert related((0, v), 0)
        for _ in range(6):
            wait = Fraction(int(rng.integers(1 if A.strict else 0, 9)), 4)
            moved = tuple(x + wait for x in v)
            options = [i for i in A._out[s] if A.edges[i].guard.evaluate(dict(zip("xy", moved)))]
            if not options:
                break
            e = A.edges[options[rng.integers(len(options))]]
            v = tuple(Fraction(0) if x in e.resets else t for x, t in zip("xy", moved))
            s = e.target
            nexts = [int(d) for a, d, i in zip(G.src, G.dst, G.edge)
                     if a == q and A.edges[i] == e and related((s, v), d)]  # fmt: skip
            assert nexts
            q = nexts[0]


def test_railroad_crossing_and_its_safety():
    S = tcs1994_alur.crossing()
    G, R = ZoneGraph(S), S.region_automaton()
    assert G.reachable() == {s for s, _ in R.states}
    assert G.n_states * 5 < R.n_states
    assert G.finite_transitions().n_states == G.n_states


# ---------------------------------------------------------------------- zones


def test_zone_operations_against_points():
    rng = np.random.default_rng(3)
    points = [p for p in paper.grid(2, 5)]
    for _ in range(30):
        Z = paper.random_zone(rng, size=4)
        W = paper.random_zone(rng, size=4)
        inside = [p for p in points if Z.contains(p)]
        assert all(W.contains(p) for p in inside) or not W.includes(Z)
        assert Z.includes(Z) and Z.describe()


def test_zone_text_and_errors():
    Z = Zone.where("xy", [("x", None, ">=", 1), ("x", "y", "==", 1), ("y", None, "<", 3)])
    assert Z.describe() == "1 <= x < 4, y < 3, x - y = 1"
    assert Z.contains((1, 0)) and not Z.contains((2, 0)) and not Z.contains((4, 3))
    assert Zone.where("x").describe() == "all readings"
    empty = Zone.where("x", [("x", None, "<", 1), ("x", None, ">", 1)])
    assert empty.is_empty and empty.describe() == "empty"
    assert Zone.where("x").includes(empty) and extrapolate(empty, {}, {}) is empty
    assert not simulated(empty, [1], {}, {})
    for bad in (
        lambda: Zone.where("x", [("x", None, "<", 0.5)]),
        lambda: Zone.where("x", [("x", None, "!=", 1)]),
        lambda: Z.contains([1]),
        lambda: Z.includes(empty),
        lambda: extrapolate(Z, {}, {}, "K"),
        lambda: extrapolate(Z, {"q": 1}, {}),
        lambda: extrapolate(Z, {"x": 0.5}, {}),
        lambda: simulated(Z, [1], {}, {}),
        lambda: simulated(Z, [Fraction(1, 5000), 0], {}, {}),
    ):
        with pytest.raises(ValueError):
            bad()


def test_extrapolation_stays_inside_the_allowed_set():
    """Prop. 2 and Fig. 3."""
    r = paper.fig3(np.random.default_rng(1), 60)
    assert r["holds"] and r["inside"]
    assert all(r["arrows"].values()) and r["neither"]


def test_simulated_is_definition_6():
    """Against a search over readings on a grid that is fine enough for the open bounds."""
    rng = np.random.default_rng(5)
    old = [(a, b) for a, b in paper.grid(2, 7, 0.25)]
    for _ in range(12):
        Z = paper.random_zone(rng, size=4)
        L, U = paper.random_numbers(rng, "xy", 4)
        low = [-1 if L[x] is None else L[x] for x in "xy"]
        up = [-1 if U[x] is None else U[x] for x in "xy"]
        starts = [p for p in old if Z.contains(p)]
        for v in itertools.product(np.arange(0, 5, 0.5).tolist(), repeat=2):
            found = any(
                all(a == b or low[i] < a < b or up[i] < b < a for i, (a, b) in enumerate(zip(p, v)))
                for p in starts
            )
            assert not found or simulated(Z, v, L, U)
            if simulated(Z, v, L, U) and max(v) < 4:
                assert found


# ---------------------------------------------------------------------- numbers per clock


def test_clock_bounds():
    A = TimedAutomaton(("s", "t"), "s", ("x", "y"), (
        TimedEdge("s", "t", "a", "x > 5/2", "y"), TimedEdge("t", "t", "b", "y <= 3 and x < 1"),
    ))  # fmt: skip
    b = clock_bounds(A)
    assert A.scale == 2 and b.scale == 2
    assert b.at("s") == {"x": (Fraction(5, 2), 1), "y": (None, None)}
    assert b.at("t") == {"x": (None, 1), "y": (None, 3)}
    whole = clock_bounds(A, by_location=False)
    assert whole.at("s") == whole.at("t") == {"x": (Fraction(5, 2), 1), "y": (None, 3)}


def test_negation_and_disjunction_give_the_right_side():
    A = TimedAutomaton(("s",), "s", "x", (TimedEdge("s", "s", "a", "not (x < 2 or x = 4)"),))
    assert clock_bounds(A).at("s") == {"x": (4, 4)}
    A = TimedAutomaton(("s",), "s", "x", (TimedEdge("s", "s", "a", "not x < 2"),))
    assert clock_bounds(A).at("s") == {"x": (2, None)}


# ---------------------------------------------------------------------- invariants


def test_invariants():
    E = TimedEdge
    A = TimedAutomaton(("s", "t", "u"), "s", ("x", "y"), (
        E("s", "t", "a", "x >= 1", "x"), E("t", "u", "b", "y > 5"), E("s", "u", "c", "x > 2"),
    ))  # fmt: skip
    assert reach(A, "u")
    B = with_invariants(A, {"s": "x <= 2", "t": "x <= 3 and y < 5"})
    found = reach(B, "u")
    assert not found and found.guarantee.claim.kind == "specification_satisfied"
    assert "u" in {s for s, _ in with_invariants(A, {"t": "x <= 4"}).region_automaton().states}
    # the invariant of the target sees the clock after its reset
    assert reach(with_invariants(A, {"t": "x < 1"}), "t")
    assert not reach(with_invariants(A, {"t": "y < 1"}), "t")
    assert not reach(with_invariants(A, {"t": "x > 0"}), "t")
    for bad in ({"q": "x < 1"}, {"s": "x < 1 or y < 1"}, {"s": "x > 0"}, {"s": "z < 1"}):
        with pytest.raises(ValueError):
            with_invariants(A, bad)


# ---------------------------------------------------------------------- the search


def test_times_of_a_run_are_strict_where_needed():
    E = TimedEdge
    rows = (E(0, 1, "a", "x > 1", "x"), E(1, 2, "b", "x < 1 and y > 2"), E(2, 3, "c", "y < 5/2"))
    for strict in (True, False):
        A = TimedAutomaton((0, 1, 2, 3), 0, ("x", "y"), rows, strict=strict)
        run = reach(A, 3).run
        assert A.possible(run.word) and str(run).startswith("a@")
    late = TimedAutomaton((0, 1), 0, "x", (E(0, 1, "a", "x = 0"),), strict=True)
    assert not reach(late, 1)
    assert reach(late._with(strict=False), 1).run.word[0][1] == 0


def test_arguments_and_early_end():
    A = paper.fig1(50)
    G = ZoneGraph(A, stop_at="l1")
    assert not G.complete and G.find("l1") is not None
    for bad in (G.reachable, G.finite_transitions):
        with pytest.raises(ValueError, match="ended early"):
            bad()
    with pytest.raises(ValueError, match="ended early"):
        ZoneGraph(A, stop_at="l").find("l2")
    with pytest.raises(ValueError):
        ZoneGraph(A, "K")
    with pytest.raises(ValueError):
        ZoneGraph(A, stop_at=["nowhere"])
    with pytest.raises(MemoryError):
        ZoneGraph(A, "M", by_location=False, max_states=20)
    assert reach(A, "l").run.word == ()
    huge = TimedAutomaton(("s",), "s", "x", (TimedEdge("s", "s", "a", "x < 9000000000000"),))
    with pytest.raises(ValueError, match="too large"):
        ZoneGraph(huge)


def test_no_clocks_formula_labels_and_no_edges():
    E = TimedEdge
    A = TimedAutomaton((0, 1, 2), 0, (), (E(0, 1, parse_ltl("a | b")),), events=("a", "b"))
    G = ZoneGraph(A)
    assert G.reachable() == {0, 1} and len(G.letters) == 3
    lonely = TimedAutomaton((0,), 0, "x", ())
    assert ZoneGraph(lonely).n_states == 1


def test_a_waiting_state_inside_a_later_zone_is_left_out():
    """With subsumption all edges lead to states that remain, and fewer remain."""
    A = paper.fischer(4)
    G, H = ZoneGraph(A), ZoneGraph(A, subsumption=False)
    assert G.n_states <= H.n_states and G.reachable() == H.reachable()
    for K in (G, H):
        assert K.src.min() >= 0 and 0 <= K.dst.min() and K.dst.max() < K.n_states
        assert (K._parent[K.n_initial :] >= 0).all()


def test_initial_states_stay_first_and_are_counted_once():
    """More initial locations than are looked at in one go; each covered later by a larger zone."""
    n = 600
    edges = [TimedEdge(i, (i + 550) % n, "a", None, "y") for i in range(n)]
    A = TimedAutomaton(tuple(range(n)), tuple(range(n)), ("x", "y"), tuple(edges), strict=False)
    G = ZoneGraph(A)
    assert G.n_initial == n and G.location[:n].tolist() == list(range(n))
    twice = TimedAutomaton(("s", "t"), ("s", "s"), "x", (TimedEdge("s", "t", "a", "x > 1"),))
    assert ZoneGraph(twice).n_initial == 1 and ZoneGraph(twice).n_states == 2


def test_limit_counts_the_states_that_remain():
    edges = [TimedEdge(0, 1, "a", f"x >= {c}") for c in range(60, 0, -1)]
    A = TimedAutomaton((0, 1), 0, "x", (*edges, TimedEdge(1, 1, "b", "x = 100")))
    assert ZoneGraph(A, max_states=10).n_states <= 10
    many = tuple(TimedEdge(0, i, "a") for i in range(1, 200))
    assert reach(TimedAutomaton(tuple(range(200)), 0, (), many), 199, max_states=100)


def test_long_runs_long_guards_many_events_and_targets_from_a_generator():
    E = TimedEdge
    A = TimedAutomaton((0, 1), 0, ("x", "y"), (
        E(0, 0, "a", "y = 1", "y"), E(0, 1, "b", "x = 3000 and y = 0")), strict=False)  # fmt: skip
    assert reach(A, 1).run.word[-1][1] == 3000
    holes = " and ".join(f"x != {c}" for c in range(1, 60))
    B = TimedAutomaton((0, 1, 2), 0, "x", (E(0, 1, "a", holes, "x"),))
    assert reach(B, (s for s in (1,)))
    never = reach(B, (s for s in (2,)))
    assert not never and "2" in never.guarantee.claim.specification
    names = tuple(f"e{i}" for i in range(13))
    C = TimedAutomaton((0, 1), 0, "x", (E(0, 1, parse_ltl("!e0"), "x > 1"),), events=names)
    assert reach(C, 1).run.word[0][0] == {"e1"}
    with pytest.raises(ValueError, match="12 events"):
        ZoneGraph(C).finite_transitions()


# ---------------------------------------------------------------------- the paper


def test_fig1_does_not_depend_on_the_large_constant():
    def zones(large, kind):
        G = ZoneGraph(paper.fig1(large), kind, by_location=False)
        return int((G.location == 0).sum())

    assert [zones(k, "M") for k in (20, 50)] == [22, 52]
    assert [zones(k, "LU+") for k in (20, 50, 10**6)] == [12, 12, 12]


def test_fig2_four_cases():
    ends = [(old[0], old[-1], new[0], new[-1]) for *_, old, new in paper.fig2()]
    assert ends == [(4, 4, 4, 9), (4.25, 9, 4.25, 9), (4, 4, 2.25, 4), (4.25, 9, 2.25, 9)]


def test_not_convex_example():
    p, q, middle = paper.not_convex()
    assert tuple((a + b) / 2 for a, b in zip(p, q)) == middle


def test_smaller_matrices_need_the_corrected_procedure():
    wrong = paper.lemmas(np.random.default_rng(2), 250)
    assert wrong.pop("guard as printed") > 0
    assert wrong.pop("guard, conditions exchanged") > 0
    assert not any(wrong.values())


def test_printed_lu_tighten_forgets_a_guard():
    """One clock, only compared from below; guard x >= 3 on the zone x = 0."""
    D = Zone.where("x", [("x", None, "==", 0)]).matrix
    low, up = {0, 1}, {0}
    printed, right = paper.project(D, low, up), paper.project(D, low, up)
    paper.lu_tighten(printed, 0, 1, -5, low, up, exchanged=False, close=False)
    paper.lu_tighten(right, 0, 1, -5, low, up)
    assert not paper.is_empty(printed) and paper.is_empty(right)


def test_job_shop():
    deadline, run = paper.shortest()
    assert deadline == 9 and run.word[-1][1] == 9
    assert paper.numbers_kept(ZoneGraph(paper.job_shop(deadline=9))) == 3
    three = (*paper.JOBS, (("m2", 2), ("m1", 1)))
    A = paper.job_shop(three, 12)
    assert paper.numbers_kept(ZoneGraph(A, by_location=False)) == 4
    assert paper.numbers_kept(ZoneGraph(A)) <= 4


def test_table2_models():
    assert paper.table2("f4") == (3077, 351, 220)
    assert paper.table2("c3") == (86, 62, 35)
    A = paper.fischer(3)
    assert not reach(A, paper.clash(A))
    A = paper.fischer(2, wait=1)
    run = reach(A, paper.clash(A)).run
    assert A.possible(run.word)
    assert INF > 1 << 50
