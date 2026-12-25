"""Reproduce the examples of Alur and Dill (Theoretical Computer Science 1994): timed automata,
clock regions, the region automaton, and the check of a railroad crossing.

Source: `alur1994theory`, read in full on 2026-12-25. Every figure that shows an automaton with a
decidable question is rebuilt: Figs. 3 to 10, 14 and 17 to 21, with Examples 3.4 to 3.19, 4.4 to
4.15, 6.2 and 7.1 to 7.7. The source gives no run times and no sizes, so the numbers of states
of the railroad crossing are ddma's.

Two figures of Sec. 7.5 need a word that the source leaves out. Both are printed as drawn and as
meant:

- Fig. 20 (safety) has no loop at its last state, so an event that has nothing to do with the
  property, such as the gate idling, would be a violation while the train is inside. The text says
  that the property is about in, out, up and down only; read like this it holds.
- Fig. 21 (closing time) has a loop without a label beside the edge that reads "up", so the
  automaton is not deterministic, as the text says it is. With the label "not up" it is.

Not reproduced: the undecidability results (Sec. 5) and the tables of language classes (Figs. 15
and 16) are theorems, not computations; the automata of Figs. 12 and 13 illustrate them. The two
languages of Ex. 6.2 are compared in one direction only, the other has no algorithm in general.

Run: python reproductions/tcs1994_alur.py
"""

from __future__ import annotations

import numpy as np

from ddma.core import parse_ltl
from ddma.methods.timed_automata import (
    TimedAutomaton,
    TimedEdge,
    check,
    clock_regions,
    parallel,
    region_bound,
    region_of,
)

RAIL_EVENTS = ("in", "out", "up", "down")


def edges(*rows) -> tuple:
    """Edges from rows (source, target, event or label, guard, resets)."""
    return tuple(TimedEdge(*r) for r in rows)


def label(text: str):
    """A label of Sec. 7: all event sets that make the formula true."""
    return parse_ltl(text)


# -------------------------------------------------------------------------- Secs. 3, 4 and 6


def fig3() -> TimedAutomaton:
    """Every b comes less than 2 after the a before it (Ex. 3.4)."""
    return TimedAutomaton(("s0", "s1"), "s0", "x", edges(
        ("s0", "s1", "a", None, "x"), ("s1", "s0", "b", "x < 2")), name="Fig. 3")  # fmt: skip


def fig4() -> TimedAutomaton:
    """c less than 1 after a, d more than 2 after b (Ex. 3.5)."""
    return TimedAutomaton(("s0", "s1", "s2", "s3"), "s0", ("x", "y"), edges(
        ("s0", "s1", "a", None, "x"), ("s1", "s2", "b", None, "y"),
        ("s2", "s3", "c", "x < 1"), ("s3", "s0", "d", "y > 2")), name="Fig. 4")  # fmt: skip


def fig5() -> TimedAutomaton:
    """From some point on, every b comes less than 2 after its a (Ex. 3.13)."""
    return TimedAutomaton(("s0", "s1", "s2", "s3"), "s0", "x", edges(
        ("s0", "s1", "a"), ("s1", "s0", "b"), ("s0", "s2", "a", None, "x"),
        ("s2", "s3", "b", "x < 2"), ("s3", "s2", "a", None, "x")),
        accepting="s2", name="Fig. 5")  # fmt: skip


def fig6() -> TimedAutomaton:
    """An a at every multiple of 3 (Ex. 3.14)."""
    return TimedAutomaton(("s0",), "s0", "x", edges(
        ("s0", "s0", "a", "x < 3"), ("s0", "s0", "b", "x < 3"),
        ("s0", "s0", "a", "x = 3", "x")), accepting="s0", name="Fig. 6")  # fmt: skip


def fig7() -> TimedAutomaton:
    """An a at 1, 2, 3, ...; the delays from a to b shrink for ever (Ex. 3.16)."""
    return TimedAutomaton(("s0", "s1", "s2", "s3"), "s0", ("x", "y"), edges(
        ("s0", "s1", "a", "x = 1", "x"), ("s1", "s2", "b", None, "y"),
        ("s2", "s3", "a", "x = 1", "x"), ("s3", "s2", "b", "y < 1", "y")),
        accepting="s2", name="Fig. 7")  # fmt: skip


def fig8() -> TimedAutomaton:
    """Muller acceptance: in the end only s0 and s2 (Ex. 3.19)."""
    return TimedAutomaton(("s0", "s1", "s2"), "s0", "x", edges(
        ("s0", "s1", "a", "x < 5"), ("s1", "s0", "b", None, "x"),
        ("s0", "s2", "a", "x < 2"), ("s2", "s0", "c", None, "x")),
        muller=[{"s0", "s2"}], name="Fig. 8")  # fmt: skip


def fig10() -> TimedAutomaton:
    """The automaton A0 of Ex. 4.9."""
    return TimedAutomaton(("s0", "s1", "s2", "s3"), "s0", ("x", "y"), edges(
        ("s0", "s1", "a", None, "y"), ("s1", "s2", "b", "y = 1"), ("s1", "s3", "c", "x < 1"),
        ("s2", "s3", "c", "x < 1"), ("s3", "s1", "a", "y < 1", "y"),
        ("s3", "s3", "d", "x > 1")), name="Fig. 10")  # fmt: skip


def fig14() -> TimedAutomaton:
    """The deterministic automaton with the language of Fig. 5 (Ex. 6.2)."""
    return TimedAutomaton(("s0", "s1", "s2"), "s0", "x", edges(
        ("s0", "s1", "a", None, "x"), ("s1", "s0", "b", "x >= 2"),
        ("s1", "s2", "b", "x < 2"), ("s2", "s1", "a", None, "x")),
        muller=[{"s1", "s2"}], name="Fig. 14")  # fmt: skip


# ------------------------------------------------------------------------------- Sec. 7


def cycle(events, guards=None, resets=None, name="") -> TimedAutomaton:
    """The events one after the other, for ever."""
    k = len(events)
    guards, resets = guards or [None] * k, resets or [()] * k
    clocks = tuple(sorted({c for r in resets for c in r}))
    rows = [(i, (i + 1) % k, events[i], guards[i], resets[i]) for i in range(k)]
    return TimedAutomaton(tuple(range(k)), 0, clocks, edges(*rows), name=name)


def channels(timed: bool) -> tuple:
    """The two channels of Exs. 7.1 to 7.5."""
    if not timed:
        return cycle("ab", name="P"), cycle("bc", name="Q")
    P = TimedAutomaton((0, 1, 2), 0, "x", edges(
        (0, 1, "a", "x = 1", "x"), (1, 2, "b", "x = 1"), (2, 1, "a", "x = 3", "x")),
        name="P^T")  # fmt: skip
    return P, cycle("bc", [None, "1 < y < 2"], [("y",), ()], name="Q^T")


def crossing(timed: bool = True) -> TimedAutomaton:
    """TRAIN, GATE and CONTROLLER (Figs. 17 to 19) side by side. The figures mark accepting
    states; as the text says, every run is accepted anyway, so they are left out."""

    def part(name, clock, *rows):
        rows = [r if timed or len(r) < 4 else (*r[:3], None, *r[4:]) for r in rows]
        return TimedAutomaton(("s0", "s1", "s2", "s3"), "s0", clock, edges(*rows), name=name)

    train = part("TRAIN", "x", ("s0", "s0", "idT"), ("s0", "s1", "approach", None, "x"),
                 ("s1", "s2", "in", "x > 2"), ("s2", "s3", "out"),
                 ("s3", "s0", "exit", "x < 5"))  # fmt: skip
    gate = part("GATE", "y", ("s0", "s0", "idG"), ("s0", "s1", "lower", None, "y"),
                ("s1", "s2", "down", "y < 1"), ("s2", "s2", "idG"),
                ("s2", "s3", "raise", None, "y"), ("s3", "s0", "up", "1 < y < 2"))  # fmt: skip
    controller = part("CONTROLLER", "z", ("s0", "s0", "idC"),
                      ("s0", "s1", "approach", None, "z"), ("s1", "s2", "lower", "z = 1"),
                      ("s2", "s3", "exit", None, "z"), ("s3", "s0", "raise", "z < 1"))  # fmt: skip
    return parallel([train, gate, controller], name="crossing")


def safety(events=RAIL_EVENTS) -> TimedAutomaton:
    """Fig. 20: no "in" before "down", no "up" before "out"."""
    return TimedAutomaton(("s0", "s1", "s2"), "s0", (), edges(
        ("s0", "s0", label("!in & !down")), ("s0", "s1", label("down & !in")),
        ("s1", "s1", label("!in & !up")), ("s1", "s0", label("up & !in")),
        ("s1", "s2", label("in & !up")), ("s2", "s1", label("out & !up"))),
        events=events, name="Fig. 20")  # fmt: skip


def closing_time(bound=10, events=RAIL_EVENTS, loop="!up") -> TimedAutomaton:
    """Fig. 21: the gate opens less than ``bound`` minutes after it has closed."""
    in_time = f"x < {bound}"
    return TimedAutomaton(("s0", "s1"), "s0", "x", edges(
        ("s0", "s0", label("!down")), ("s0", "s1", label("down"), None, "x"),
        ("s1", "s1", label(loop), in_time), ("s1", "s0", label("up"), in_time)),
        events=events, accepting="s0", name="Fig. 21")  # fmt: skip


# ------------------------------------------------------------------------------- output


def words(automaton, n: int) -> list:
    """The orders of the first ``n`` single events of the accepted timed words."""
    from ddma.synthesis.emptiness import accepting_states

    R = automaton.region_automaton()
    good = accepting_states(
        R.n_states, R.src, R.dst, R.colours, R.untimed().acceptance
    )  # fmt: skip
    now = {("", i) for i in range(R.n_initial) if good[i]}
    for _ in range(n):
        now = {(w + "+".join(sorted(R.automaton.edges[R.edge[r]].event)), int(R.dst[r]))
               for w, i in now for r in np.flatnonzero(R.src == i) if good[R.dst[r]]}  # fmt: skip
    return sorted({w for w, _ in now})


def shown(values) -> str:
    return "[" + ", ".join(f"{float(v):g}" for v in values) + "]"


def timed(word) -> list:
    """A timed word from text such as ``"a 1, b 1.5"``."""
    return [tuple(w.split()) for w in word.split(",")]


def main() -> None:
    """All examples."""
    print("Sec. 3: timed automata")
    path = fig4().run(timed("a 2, b 2.7, c 2.8, d 5"))
    print("  Ex. 3.9, Fig. 4: " + " ".join(f"{s} {shown(v)}" for s, v in path[0]))
    print(f"  Ex. 3.4, Fig. 3: b after 1.9: {bool(fig3().run(timed('a 1, b 2.9')))}, "
          f"after 2: {bool(fig3().run(timed('a 1, b 3')))}")  # fmt: skip
    print(f"  Ex. 3.14, Fig. 6: a at 3: {bool(fig6().run(timed('b 1, a 3, b 4')))}, "
          f"no event at 3: {bool(fig6().run(timed('b 1, b 4')))}")  # fmt: skip
    sample = "a 1, b 1.5, a 2, b 2.25, a 3, b 3.125"
    print(f"  Ex. 3.16, Fig. 7: sample word, first letters: {bool(fig7().run(timed(sample)))}, "
          f"equal delays: {bool(fig7().run(timed('a 1, b 1.5, a 2, b 2.5')))}")  # fmt: skip
    run = fig8().region_automaton().timed_run()
    print(f"  Ex. 3.19, Fig. 8: an accepted word: {run}")
    for A in (fig3(), fig4(), fig5(), fig6(), fig7(), fig8()):
        print(f"  {A.name}: accepts some timed word: {not A.is_empty()}")

    print("Sec. 4: regions")
    regions = clock_regions((2, 1))
    corner = [q for q in regions if -1 not in q.rank and all(r == 0 for r in q.rank)]
    free = [
        q
        for q in regions
        if q.is_open and len({r for r in q.rank if r > 0}) == sum(r > 0 for r in q.rank)
    ]  # not on a diagonal either
    print(f"  Fig. 9, c_x = 2, c_y = 1: {len(regions)} regions, {len(corner)} corner points, "
          f"{len(regions) - len(corner) - len(free)} line segments, {len(free)} open regions "
          f"(Lemma 4.5: at most {region_bound((2, 1))})")  # fmt: skip
    A = TimedAutomaton(("s",), "s", ("x", "y"), edges(("s", "s", "a", "x <= 2 and y <= 1")))
    R = A.region_automaton()
    later = R.time_successors(region_of((1.5, 0.25), (2, 1)))
    print("  Ex. 4.7, after 1 < x < 2, 0 < y < x - 1:")
    for q in later:
        print(f"    {q.describe(('x', 'y'))}")
    A0 = fig10()
    R = A0.region_automaton()
    print(f"  Ex. 4.9, Fig. 10: {R.n_states} states, {R.n_edges} edges")
    for i, (s, q) in enumerate(R.states):
        ends = [f"{'+'.join(A0.edges[R.edge[r]].event)}->{R.dst[r]}"
                for r in np.flatnonzero(R.src == i)]  # fmt: skip
        print(f"    {i} {s} [{q.describe(A0.clocks)}] " + (" ".join(ends) or "no edges"))
    taken = {(A0.edges[k].source, A0.edges[k].target) for k in R.edge}
    print(f"    the edge from s2 to s3 is taken: {('s2', 's3') in taken}")
    lasso = R.lasso()
    where = {R.states[R.src[r]] for r in lasso.cycle}
    print("  Ex. 4.12: a run with growing time ends in "
          + "; ".join(f"{s} [{q.describe(A0.clocks)}]" for s, q in where))  # fmt: skip
    print("  Ex. 4.15: orders of 7 events: " + ", ".join(words(A0, 7)))

    print("Sec. 6: deterministic automata")
    print(f"  Ex. 6.2: Fig. 14 deterministic: {fig14().is_deterministic()}, "
          f"Fig. 5: {fig5().is_deterministic()}")  # fmt: skip
    print(f"  every word of Fig. 5 is accepted by Fig. 14: {check(fig5(), fig14()).holds}")

    print("Sec. 7: channels")
    order = cycle("abc", name="S")
    for t in (False, True):
        both = parallel(channels(t))
        r = check(both, order)
        text = "" if r.holds else f", not in {r.counterexample}"
        name = "with times" if t else "without times"
        print(f"  Exs. 7.3 and 7.7, {name}: always a, b, c: {r.holds}{text}")
    seen = words(parallel(channels(True)), 9)
    print(f"  Ex. 7.6: orders of 9 events with times: {', '.join(seen)}; "
          f"without: {len(words(parallel(channels(False)), 9))}")  # fmt: skip
    example = timed("a 1, b 2, c 3.8, a 4, b 5, c 6.02")
    possible = parallel(channels(True)).possible(example)
    print(f"  Ex. 7.5: the example trace is possible: {possible}")

    print("Sec. 7.5: railroad crossing")
    S = crossing()
    R = S.region_automaton()
    print(f"  {len(S.locations)} joint locations, {len(S.edges)} joint edges; region automaton "
          f"{R.n_states} states, {R.n_edges} edges")  # fmt: skip
    print(f"  states from which not all parts can go on for ever: "
          f"{int((~R.live(accepted=True)).sum())}, none can: {int((~R.live()).sum())}")  # fmt: skip
    print(f"  safety, Fig. 20 about in, out, up, down: {check(S, safety()).holds}")
    r = check(S, safety(S.events))
    print(f"  safety, Fig. 20 about all events, as drawn: {r.holds}")
    first = next(i for i, s in enumerate(r.counterexample.locations) if s[1] is None)
    print("    rejects " + " ".join(f"{'+'.join(sorted(a))}@{float(t):g}"
                                    for a, t in r.counterexample.word[:first]))  # fmt: skip
    r = check(crossing(timed=False), safety())
    first = next(i for i, s in enumerate(r.counterexample.locations) if s[1] is None)
    print(f"  safety without the times: {r.holds}: "
          + " ".join("+".join(sorted(a)) for a, _ in r.counterexample.word[:first]))  # fmt: skip
    print(f"  Fig. 21 deterministic, as drawn: {closing_time(loop='true').is_deterministic()}, "
          f"with 'not up' at the loop: {closing_time().is_deterministic()}")  # fmt: skip
    print(f"  opens within 10 minutes: {check(S, closing_time()).holds}, "
          f"read about all events: {check(S, closing_time(events=S.events)).holds}")  # fmt: skip
    tight = {b: check(S, closing_time(b)).holds for b in ("7", "6.5", "6")}
    print("  tighter bounds: " + ", ".join(f"{b} minutes {v}" for b, v in tight.items()))


if __name__ == "__main__":
    main()
