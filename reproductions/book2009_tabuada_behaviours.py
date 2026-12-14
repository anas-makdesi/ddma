"""Tabuada, "Verification and Control of Hybrid Systems", Springer 2009: the behaviour examples of
Chapters 1 and 4, recomputed with ``ddma.core.behaviour_inclusion`` (core change CR-1, R-0059).

1. **Example 4.3, Figs. 4.1 and 4.2 (bus fare machine).** The book states that the two models
   S_a and S_b are behaviourally equivalent, S_a =_B S_b (Def. 4.2). ddma decides both
   inclusions. The book does not say whether one simulates the other; the script also
   computes the largest simulation relation (Def. 4.7, greatest fixed point [elementary]) to
   show why behaviour inclusion is its own relation: S_a is not simulated by S_b (after
   "swipe", S_b commits to one of two "ding" states, each with one move), while S_b is
   simulated by S_a. A model S_c that forgets one move gives a shortest counterexample.

2. **Fig. 1.2 (a blocking system with a non-empty infinite behaviour).** The book states that
   "aaaaa..." belongs to B^omega(S) although S blocks at x_1. ddma finds x_1 dead (no
   infinite run from it), x_0 live, and admits the signal a a a a a as a prefix of an
   infinite behaviour, while "a b" is a finite behaviour that extends to no infinite one.
   The figure's transition labels ("loop", "stay") are read as inputs.

Run: ``python reproductions/book2009_tabuada_behaviours.py``.
"""

import numpy as np

from ddma.core import (
    ExplicitTransitions,
    FiniteTransitionSystem,
    PointOutput,
    Signal,
    admits,
    behaviour_inclusion,
    live_states,
)
from ddma.core.sets import FiniteSet

SWIPE, IDLE, QUARTER = 0, 1, 2
INPUTS = ("swipe", "idle", "quarter")
OUT = {"silence": 0.0, "ding": 1.0, "dong": 2.0}
NAMES = {v: k for k, v in OUT.items()}


def finite_system(n, transitions, outputs, initial, n_inputs, output_space, name):
    """A finite system from (state, input, successor) triples and one output per state."""
    en = np.zeros((n, n_inputs), bool)
    rows = [[[] for _ in range(n_inputs)] for _ in range(n)]
    for a, u, b in transitions:
        en[a, u] = True
        rows[a][u].append(b)
    lens = [len(rows[q][p]) for q in range(n) for p in range(n_inputs)]
    ptr = np.concatenate([[0], np.cumsum(lens)])
    idx = np.array([b for q in range(n) for p in range(n_inputs) for b in rows[q][p]], int)
    return FiniteTransitionSystem(
        model=ExplicitTransitions(en, ptr, idx),
        output_space=output_space,
        initial=np.array([q in initial for q in range(n)]),
        output_map=PointOutput([[o] for o in outputs]),
        name=name,
    )


def fare_machines():
    """Figs. 4.1 (S_a) and 4.2 (S_b); state x_a0 / x_b0 initial."""
    Y = FiniteSet([[v] for v in OUT.values()])
    s, d, g = OUT["silence"], OUT["ding"], OUT["dong"]
    Sa = finite_system(
        3,
        [(0, SWIPE, 1), (1, IDLE, 0), (1, QUARTER, 2), (2, IDLE, 0)],
        [s, d, g],
        [0],
        3,
        Y,
        "S_a",
    )
    Sb = finite_system(
        4,
        [(0, SWIPE, 1), (0, SWIPE, 3), (3, IDLE, 0), (1, QUARTER, 2), (2, IDLE, 0)],
        [s, d, g, d],
        [0],
        3,
        Y,
        "S_b",
    )
    return Sa, Sb


def largest_simulation(T1, T2):
    """Largest R with equal outputs and every move of T1 matched by some move of T2 into R
    (Tabuada 2009, Def. 4.7, conditions 2-3; greatest fixed point [elementary]); returns R and
    whether every initial state of T1 is related to an initial state of T2 (condition 1)."""
    f1, f2 = T1.finite_transitions(), T2.finite_transitions()
    n1, n2 = f1.n_states, f2.n_states
    R = np.array(
        [[np.array_equal(T1.output(a), T2.output(b)) for b in range(n2)] for a in range(n1)]
    )

    def moves(f, q):
        return {int(s) for p in range(f.n_inputs) for s in f.successors(q, p)}

    changed = True
    while changed:
        changed = False
        for a, b in zip(*np.nonzero(R)):
            if any(not any(R[a2, b2] for b2 in moves(f2, b)) for a2 in moves(f1, a)):
                R[a, b] = False
                changed = True
    i1, i2 = np.asarray(T1.initial), np.asarray(T2.initial)
    ok = all(R[a][i2].any() for a in np.flatnonzero(i1))
    return R, ok


def example_4_3():
    print("Example 4.3 (bus fare machine, Figs. 4.1 and 4.2)")
    Sa, Sb = fare_machines()
    ab, ba = behaviour_inclusion(Sa, Sb), behaviour_inclusion(Sb, Sa)
    print(f"  B(S_a) in B(S_b): {ab.holds} ({ab.explored} pairs explored)")
    print(f"  B(S_b) in B(S_a): {ba.holds} ({ba.explored} pairs explored)")
    print(f"  behaviourally equivalent (book: yes): {ab.holds and ba.holds}")
    lab = behaviour_inclusion(Sa, Sb, match_inputs=True).holds
    lba = behaviour_inclusion(Sb, Sa, match_inputs=True).holds
    print(f"  also with the input labels matched: {lab and lba}")
    _, sim_ab = largest_simulation(Sa, Sb)
    _, sim_ba = largest_simulation(Sb, Sa)
    print(f"  S_a simulated by S_b (Def. 4.7): {sim_ab}")
    print(f"  S_b simulated by S_a (Def. 4.7): {sim_ba}")
    # a broken model: S_c forgets that a ding may be followed by idle
    Y = Sa.output_space
    s, d, g = OUT["silence"], OUT["ding"], OUT["dong"]
    Sc = finite_system(
        3, [(0, SWIPE, 1), (1, QUARTER, 2), (2, IDLE, 0)], [s, d, g], [0], 3, Y, "S_c"
    )
    r = behaviour_inclusion(Sa, Sc)
    words = " ".join(NAMES[float(v)] for v in r.counterexample.outputs.ravel())
    labels = " ".join(INPUTS[int(u)] for u in r.counterexample.inputs.ravel())
    print(f"  B(S_a) in B(S_c) for S_c without 'ding -idle-> silence': {r.holds}")
    print(f"    shortest counterexample: {words} (inputs: {labels})")


def figure_1_2():
    print("Fig. 1.2 (blocking system with a non-empty infinite behaviour)")
    Y = FiniteSet([[0.0], [1.0]])  # a = 0, b = 1
    S = finite_system(2, [(0, 0, 0), (0, 1, 1)], [0.0, 1.0], [0], 2, Y, "S")
    live = live_states(S)
    print(f"  live states (an infinite run starts there): x0 {bool(live[0])}, x1 {bool(live[1])}")
    r = admits(S, Signal([0.0] * 5))
    print(f"  'a a a a a' admitted: {r.admitted}, extends to an infinite behaviour: {r.extendable}")
    r = admits(S, Signal([0.0, 1.0]))
    print(f"  'a b' admitted: {r.admitted}, extends to an infinite behaviour: {r.extendable}")


if __name__ == "__main__":
    example_4_3()
    figure_1_2()
