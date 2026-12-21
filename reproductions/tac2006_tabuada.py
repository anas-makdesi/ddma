"""Reproduce the examples of Tabuada and Pappas (TAC 2006) and of its textbook version
(Tabuada 2009, Sec. 8.3): finite bisimulation quotients of controllable discrete-time linear
systems on sets adapted to the system, and LTL control through them.

Sources: `tabuada2006linear`, Examples 2.13, 2.14, 3.7, 4.4 (author's copy, read through a
text extraction on 2026-12-21: the figures and some symbols were not legible, see below);
`tabuada2009verification`, Sec. 8.3, Examples 8.11, 8.12, 8.13 (read in full).

What is printed and compared with the sources:

- Paper Ex. 2.13 (spacing of two vehicles, y1+ = y2, y2+ = u, observation y1 in (-1/2, 1/2)
  or not): the quotient has 4 states S11, S12, S21, S22 with the printed sets; its
  transitions (Fig. 3 was not legible; they are compared with the Pre sets of the text).
  Ex. 3.7: the 4-state automaton for "S1 at least once in every 4 consecutive steps"
  (hand-written, data/tabuada2006/within3.hoa). Ex. 4.4: a controller exists; the input set
  that keeps the state in S12 is u in (-1/2, 1/2) (the source's first controller). A closed
  loop from four initial states is simulated.
- Paper Ex. 2.14 (3 states, 2 inputs): nu = (2, 1); 8 quotient states q1..q8 with the printed
  sign patterns of x2 - x3, -x1 - 11 x2 + 5 x3, x1 + x2 - 2 x3; Pre(S1) = {-x1 - 11 x2 + 5 x3
  > 0} and Pre(S1) n S1 = q1.
- Book Ex. 8.11 (national income): 5 classes P1a, P1b, P2, P3, P4 as printed; P2 cannot be
  reached from P4 without entering P1.
- Book Ex. 8.12: the vectors c1, c2 of the construction (8.13)-(8.18), times 144.
- Book Ex. 8.13 (camera, eps = 0.5, theta_des = 4): 5 classes P1..P5 as printed.
- Book Def. 8.8 as printed (condition 1 only for the column b_r): a pair (A, B), vectors c_r
  and two states in the same cell of Thm. 8.10's equivalence with different successors, so
  that relation is not a bisimulation without c_r^T A^l B = 0 for all columns (literature
  erratum; ddma checks the stronger condition).

Run: python reproductions/tac2006_tabuada.py   (about 2 s)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ddma.core import read_hoa
from ddma.methods.linear_bisimulation import (
    REST,
    AdaptedSet,
    FlatCoordinates,
    Interval,
    adapted_vectors,
    bisimulation_quotient,
    synthesize,
)

DATA = Path(__file__).resolve().parent / "data" / "tabuada2006"
I = Interval  # noqa: E741


def match_classes(Q, predicates: dict) -> dict:
    """Map each named printed set (a predicate on flat coordinates) to the class it equals,
    or None. Exact: compared on one representative point of every grid cell."""
    reps = Q.representatives()
    out = {}
    for name, pred in predicates.items():
        inside = np.asarray(pred(reps), bool)
        hit = None
        for q in range(Q.n_classes):
            if np.array_equal(inside, Q.cell_class == q):
                hit = q
        out[name] = hit
    return out


def show_match(label, m):
    ok = all(v is not None for v in m.values()) and len(set(m.values())) == len(m)
    print(f"  {label}: " + ", ".join(f"{k} = class {v}" for k, v in m.items())
          + ("  (all match)" if ok else "  (MISMATCH)"))  # fmt: skip
    return ok


def ex_2_13():
    print("Paper Ex. 2.13: spacing of two vehicles")
    A = np.array([[0.0, 1.0], [0.0, 0.0]])
    B = np.array([[0.0], [1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[1.0, 0.0]])
    S1 = AdaptedSet.box({(0, 0): I.open(-0.5, 0.5)})
    Q = bisimulation_quotient(F, {"S1": S1, "S2": REST})
    print(f"  nu = {F.nu}; grid cells {Q.n_grid_cells}; quotient states {Q.n_classes} "
          f"(source: 4); refinement rounds {Q.rounds}")  # fmt: skip

    def inn(v):
        return (v > -0.5) & (v < 0.5)

    m = match_classes(Q, {
        "S11": lambda z: inn(z[:, 0]) & ~inn(z[:, 1]),
        "S12": lambda z: inn(z[:, 0]) & inn(z[:, 1]),
        "S21": lambda z: ~inn(z[:, 0]) & inn(z[:, 1]),
        "S22": lambda z: ~inn(z[:, 0]) & ~inn(z[:, 1]),
    })  # fmt: skip
    show_match("printed sets", m)
    name = {v: k for k, v in m.items()}
    edges = sorted(f"{name[q]}->{name[p]}" for q, p in zip(*np.nonzero(Q.post)))
    expected = sorted(["S11->S21", "S11->S22", "S12->S11", "S12->S12", "S21->S11",
                       "S21->S12", "S22->S21", "S22->S22"])  # fmt: skip
    print(f"  transitions ({len(edges)}): {' '.join(edges)}")
    print(f"  from the text's Pre sets (Pre(S1) = {{-1/2 < y2 < 1/2}}): "
          f"{'match' if edges == expected else 'DIFFER'}")  # fmt: skip

    aut = read_hoa((DATA / "within3.hoa").read_text())
    print(f"Paper Ex. 3.7: automaton with {aut.n_states} states (source: 4), {aut.acceptance_kind}")
    ctrl = synthesize(Q, aut)
    win = sorted(name[q] for q in np.flatnonzero(ctrl.winning))
    print(f"Paper Ex. 4.4: winning quotient states: {' '.join(win)}")
    x = np.array([0.1, -0.2])  # a state of S12
    boxes = Q.input_boxes(x, m["S12"])
    print(f"  inputs keeping x = {x.tolist()} in S12: u in {boxes[0][0]} "
          f"(source's first controller: U = (-1/2, 1/2))")  # fmt: skip
    worst = 0
    for x0 in ([5.0, -7.0], [0.2, 3.0], [-2.0, 0.1], [0.0, 0.0]):
        X, U, W = ctrl.simulate(x0, 40)
        run, longest = 0, 0
        for w in W:
            run = 0 if w == "S1" else run + 1
            longest = max(longest, run)
        worst = max(worst, longest)
    print(f"  closed loop from 4 states, 40 steps: longest stretch without S1 = {worst} (<= 3)")
    print(f"  guarantee: {ctrl.guarantee.status}")


def ex_2_14():
    print("Paper Ex. 2.14: three states, two inputs")
    A = np.array([[2.0, 0.0, -1.0], [-1.0, -7.0, 11.0], [0.0, 4.0, 6.0]])
    B = np.array([[1.0, 2.0], [1.0, 1.0], [1.0, 1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[0.0, 1.0, -1.0], [1.0, 1.0, -2.0]])
    print(f"  nu = {F.nu} (source: 2, 1); c1^T A = {F.Phi[1].tolist()}")
    pos, neg = I.gt(0.0), I.le(0.0)
    obs = {
        "S1": AdaptedSet.box({(0, 0): pos, (1, 0): pos}),
        "S2": AdaptedSet.box({(0, 0): pos, (1, 0): neg}),
        "S3": AdaptedSet.box({(0, 0): neg, (1, 0): pos}),
        "S4": AdaptedSet.box({(0, 0): neg, (1, 0): neg}),
    }
    Q = bisimulation_quotient(F, obs)
    print(f"  grid cells {Q.n_grid_cells}; quotient states {Q.n_classes} (source: 8)")
    # z columns: z[0,0] = x2 - x3, z[0,1] = -x1 - 11 x2 + 5 x3, z[1,0] = x1 + x2 - 2 x3
    signs = {  # printed q1..q8: (x2 - x3 > 0, -x1 - 11x2 + 5x3 > 0, x1 + x2 - 2x3 > 0)
        "q1": (1, 1, 1), "q2": (1, 0, 1), "q3": (1, 1, 0), "q4": (1, 0, 0),
        "q5": (0, 1, 1), "q6": (0, 0, 1), "q7": (0, 1, 0), "q8": (0, 0, 0),
    }  # fmt: skip

    def pred(s):
        return lambda z: np.all([(z[:, i] > 0) == bool(s[i]) for i in range(3)], axis=0)

    m = match_classes(Q, {k: pred(s) for k, s in signs.items()})
    show_match("printed sets", m)
    s1 = np.isin(Q.cell_class, Q.classes_in("S1"))
    pre = Q.pre_cells(s1)
    reps = Q.representatives()
    print(f"  Pre(S1) = {{-x1 - 11 x2 + 5 x3 > 0}}: {np.array_equal(pre, reps[:, 1] > 0)}; "
          f"Pre(S1) n S1 = q1: {np.array_equal(pre & s1, Q.cell_class == m['q1'])}")  # fmt: skip


def ex_8_11():
    print("Book Ex. 8.11: national income")
    A = np.array([[0.5, 0.5, 0.5], [-1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    B = np.array([[0.0], [0.0], [1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[1.0, 0.0, 0.0]])
    obs = {
        "P1": AdaptedSet.box({(0, 1): I.lt(10)}),
        "P2": AdaptedSet.box({(0, 1): I.ge(10), (0, 0): I.le(2)}),
        "P3": AdaptedSet.box({(0, 1): I.ge(10), (0, 0): I.open(2, 10)}),
        "P4": AdaptedSet.box({(0, 1): I.ge(10), (0, 0): I.ge(10)}),
    }
    Q = bisimulation_quotient(F, obs)
    print(f"  nu = {F.nu}; quotient states {Q.n_classes} (source: 5)")
    m = match_classes(Q, {
        "P1a": lambda z: z[:, 1] <= 2,
        "P1b": lambda z: (z[:, 1] > 2) & (z[:, 1] < 10),
        "P2": lambda z: (z[:, 1] >= 10) & (z[:, 0] <= 2),
        "P3": lambda z: (z[:, 1] >= 10) & (z[:, 0] > 2) & (z[:, 0] < 10),
        "P4": lambda z: (z[:, 1] >= 10) & (z[:, 0] >= 10),
    })  # fmt: skip
    show_match("printed sets", m)
    avoid = {m["P1a"], m["P1b"]}
    seen, todo = {m["P4"]}, [m["P4"]]
    while todo:
        q = todo.pop()
        for p in np.flatnonzero(Q.post[q]):
            if int(p) not in seen and int(p) not in avoid:
                seen.add(int(p))
                todo.append(int(p))
    print(f"  P2 reachable from P4 without entering P1: {m['P2'] in seen} (source: no)")


def ex_8_12():
    print("Book Ex. 8.12: vectors of the construction (8.13)-(8.18)")
    A = np.array([[1, 5, 3, 4], [-2, 4, -1, 3], [0, 0, 3, 1], [2, -1, 0, 1]], float)
    B = np.array([[1, 3], [0, 2], [2, -4], [-1, 1]], float)
    C, nu = adapted_vectors(A, B)
    printed = np.array([[8, -8, 8, 24], [0, 18, 18, 36]], float)
    print(f"  nu = {nu} (source: 2, 2); 144 c1 = {np.round(144 * C[0], 9).tolist()}, "
          f"144 c2 = {np.round(144 * C[1], 9).tolist()}")  # fmt: skip
    print(f"  equal to the printed vectors: {np.allclose(144 * C, printed, atol=1e-9)}")


def ex_8_13():
    print("Book Ex. 8.13: camera (eps = 0.5, theta_des = 4)")
    A = np.array([[1.0, 1.0], [0.0, 1.0]])
    B = np.array([[0.5], [1.0]])
    F = FlatCoordinates(A, B, Upsilon=[[1.0, -0.5]])
    e, t = 0.5, 4.0
    near0, neart = I.closed(-e, e), I.closed(t - e, t + e)
    obs = {
        "home": AdaptedSet.box({(0, 0): near0, (0, 1): near0}),
        "pointed": AdaptedSet.box({(0, 0): neart, (0, 1): neart}),
        "elsewhere": REST,
    }
    Q = bisimulation_quotient(F, obs)
    print(f"  quotient states {Q.n_classes} (source: 5)")

    def inn(v, c):
        return (v >= c - e) & (v <= c + e)

    m = match_classes(Q, {
        "P1": lambda z: inn(z[:, 0], 0) & inn(z[:, 1], 0),
        "P2": lambda z: inn(z[:, 0], t) & inn(z[:, 1], t),
        "P3": lambda z: inn(z[:, 1], 0) & ~inn(z[:, 0], 0),
        "P4": lambda z: inn(z[:, 1], t) & ~inn(z[:, 0], t),
        "P5": lambda z: ~(inn(z[:, 1], 0) | inn(z[:, 1], t)),
    })  # fmt: skip
    show_match("printed sets", m)


def printed_def_8_8_gap():
    print("Book Def. 8.8 as printed: condition 1 only for the column b_r")
    # x1+ = x2 + u2, x2+ = x2 + u1, x3+ = x3 + u2; c1 = e1, c2 = e3. Printed condition 1:
    # c1^T b1 = 0, c1^T A b1 = 1 (nu1 = 2), c2^T b2 = 1 (nu2 = 1); printed condition 2:
    # c1^T A^2 B = [1, 0] and c2^T A B = [0, 1] are independent. But c1^T B = [0, 1] != 0,
    # so (8.10) fails and z[0,0]+ = z[0,1] + u2 is not a shift.
    A = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    B = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    c1, c2 = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])
    cond1 = c1 @ B[:, 0] == 0 and c1 @ A @ B[:, 0] != 0 and c2 @ B[:, 1] != 0
    cond2 = abs(np.linalg.det(np.array([c1 @ A @ A @ B, c2 @ A @ B]))) > 0
    try:
        FlatCoordinates(A, B, Upsilon=[c1, c2])
        refused = False
    except ValueError:
        refused = True

    # Adapted target {x1 > 1, x3 <= -5}; the proof's functions x1 - 1, x2 - 1, x3 + 5 (and
    # their +-e variants x1 + 1, x2 + 1, x3 - 5) for E1 = {1}, E2 = {-5}.
    def signs(x):
        x1, x2, x3 = x
        return tuple(np.sign([x1 - 1, x1 + 1, x2 - 1, x2 + 1, x3 + 5, x3 - 5]).tolist())

    def reaches(x):  # LP: max x1+ over u subject to x3+ <= -5; reachable iff the max > 1
        from scipy.optimize import linprog

        x = np.asarray(x, float)
        c = -(B[0])  # maximise x1+ = (A x)_1 + B_1 u
        res = linprog(c, A_ub=B[2][None, :], b_ub=[-5.0 - (A @ x)[2]],
                      bounds=[(-50, 50)] * 2, method="highs")  # fmt: skip
        return bool(res.status == 0 and (A @ x)[0] - res.fun > 1.0)

    xa, xb = (2.0, 1.5, 0.0), (2.0, 10.0, 0.0)
    print(f"  printed conditions hold: {bool(cond1 and cond2)}; ddma refuses these vectors: "
          f"{refused}")  # fmt: skip
    print(f"  same signs of every function of the proof: {signs(xa) == signs(xb)}; "
          f"(2, 1.5, 0) reaches the target: {reaches(xa)}, (2, 10, 0): {reaches(xb)} "
          "(the relation is not a bisimulation)")  # fmt: skip


if __name__ == "__main__":
    ex_2_13()
    ex_2_14()
    ex_8_11()
    ex_8_12()
    ex_8_13()
    printed_def_8_8_gap()
