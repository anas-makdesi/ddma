"""Calbert, Mattenet, Girard and Jungers, "Memoryless concretization relation", HSCC 2024
(read as arXiv:2403.09556v1; theorem and figure numbers of the preprint), recomputed with
``ddma.methods.memoryless_concretization``. The paper has two small examples and no numbers
from computations.

1. **Fig. 5 and Secs. IV-A, IV-C**: which relation R is between S1 and S2, the interface, the
   memoryless controllers of the two abstract solutions, and the extension S2'. All as stated.
2. **Theorem 4** says that under a memoryless concretization relation *every* reading of a run
   in the abstraction is a run of the controlled abstraction. This is false, already for S1,
   S2' of Fig. 5. It holds for the reading that the controller itself used, which is what the
   guarantee needs (theory page R-0147). Both versions, and Theorem 5 (necessity), are then
   tried on random finite systems.
3. **Fig. 9** (Sec. IV-D): x+ = x + u on [-L, L]: constant inputs cannot reach {0}, a
   feedback can. Checked for the figure's cells, and with ddma's abstraction on grids.
4. **The condition on the abstract target** (Sec. III): the printed Q_T in R(X_T) is not
   enough; a two-state counterexample.
5. Not in the paper: what feedbacks and overlapping cells change for an unstable system with
   a disturbance.

Run: ``python reproductions/hscc2024_calbert.py``
"""

from __future__ import annotations

import itertools

import numpy as np

from ddma.core import Box, ExplicitTransitions
from ddma.methods import memoryless_concretization as mc

ASR, MCR, FRR = mc.FINITE_KINDS


def finite(n, m, moves):
    rows = [sorted(r for q, p, r in moves if (q, p) == (a, u)) for a in range(n) for u in range(m)]
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    enabled = np.array([bool(r) for r in rows]).reshape(n, m)
    return ExplicitTransitions(enabled, ptr, np.array([q for r in rows for q in r]))


def yes(b):
    return "yes" if b else "no"


def reaches(system, inputs, start, target, avoid):
    """Whether every run under the allowed ``inputs`` (|Q|, |U|) reaches ``target``."""
    states = np.arange(system.n_states)
    union = [
        (q, 0, r)
        for q in states
        for p in np.flatnonzero(inputs[q])
        for r in system.successors(q, p)
    ]
    closed = finite(system.n_states, 1, union)
    return bool(closed.reach_avoid(states == target, states == avoid).winning[start])


def figure_5():
    print("1. Fig. 5: S1 (states 1 to 5), S2 and S2' (states a to f)")
    a, b, c, d, e, f = range(6)
    s1 = finite(5, 2, [(0, 0, 1), (0, 1, 3), (1, 1, 2), (1, 0, 4), (2, 0, 4), (3, 0, 4), (4, 0, 4)])
    moves = [(a, 0, b), (a, 1, e), (b, 1, d), (b, 0, f), (c, 0, d), (d, 0, f), (e, 0, f), (f, 0, f)]
    s2, s2x = finite(6, 2, moves), finite(6, 2, [*moves, (a, 0, c)])
    R = np.zeros((5, 6), bool)
    for pair in [(0, a), (1, b), (1, c), (2, d), (3, e), (4, f)]:
        R[pair] = True
    for name, s in (("S2", s2), ("S2'", s2x)):
        kinds = [yes(mc.relation_counterexample(s1, s, R, k) is None) for k in mc.FINITE_KINDS]
        print(f"  R from S1 to {name}: alternating {kinds[0]}, memoryless {kinds[1]}, "
              f"feedback refinement {kinds[2]}")  # fmt: skip
    x, q, p = mc.relation_counterexample(s1, s2, R)
    print(f"  not memoryless for S2 at (x1, x2, u2) = ({x + 1}, {'abcdef'[q]}, {'αβ'[p]})")
    E = mc.extended_relation(s1, s2, R, ASR)
    sets = [set(np.flatnonzero(E[x, q, :, 0]).tolist()) for x, q in ((0, a), (1, b), (1, c))]
    print(f"  interface under α at (1, a), (2, b), (2, c): {sets}")
    ext = mc.memoryless_extension(s1, s2, R)
    same = all(np.array_equal(u, v) for u, v in zip(ext.rows(), s2x.rows()))
    print(f"  the extension of Prop. 2 is S2': {yes(same)}")

    alpha = np.eye(2, dtype=bool)[np.zeros(6, int)]  # α in every state
    beta = alpha.copy()
    beta[a] = [False, True]  # β in a
    for name, C2 in (("α in a", alpha), ("β in a", beta)):
        for s, s_name, kind in ((s2, "S2", ASR), (s2x, "S2'", MCR)):
            C1 = mc.memoryless_inputs(mc.extended_relation(s1, s, R, kind), C2)
            print(f"  {name}: solves {s_name} {yes(reaches(s, C2, a, f, d))}, "
                  f"memoryless controller C1(1) = {np.flatnonzero(C1[0]).tolist()}, "
                  f"C1(2) = {np.flatnonzero(C1[1]).tolist()} solves S1 "
                  f"{yes(reaches(s1, C1, 0, 4, 2))}")  # fmt: skip

    print("2. Theorem 4 (every reading of a run is a run of the abstraction)")
    x, u, y, q, r = mc.quantization_counterexample(s1, s2x, alpha, R, None, [0], "any")
    print(f"  S1, S2', α everywhere: 2 is steered by cell b, input {u}, to {y + 1}; read as "
          f"{'abcdef'[q]} then {'abcdef'[r]}, which is no step of S2'")  # fmt: skip
    own = mc.quantization_counterexample(s1, s2x, alpha, R)
    print(f"  reading used by the controller: counterexample {own}")
    assert x == 1 and own is None


def random_systems(n=2000):
    rng = np.random.default_rng(0)
    count = dict.fromkeys(("mcr", "any", "own", "not", "need"), 0)

    def system(n_x, n_u):
        t = rng.random((n_x, n_u, n_x)) < 0.3
        t[np.arange(n_x), 0, rng.integers(n_x, size=n_x)] = True  # never blocked, as in the paper
        return finite(n_x, n_u, [tuple(int(i) for i in m) for m in np.argwhere(t)])

    for _ in range(n):
        s1, s2 = system(4, 3), system(3, 2)
        R = rng.random((4, 3)) < 0.5
        R[np.arange(4), rng.integers(3, size=4)] = True
        if mc.relation_counterexample(s1, s2, R, ASR) is not None:
            continue
        cx = mc.relation_counterexample(s1, s2, R)
        if cx is not None:  # Thm. 5: the controller of its proof fails
            E = mc.extended_relation(s1, s2, R, ASR)
            C2 = s2.enabled_mask.copy()
            C2[cx[1]] = np.arange(2) == cx[2]
            count["not"] += 1
            count["need"] += mc.quantization_counterexample(s1, s2, C2, R, E) is not None
        s = mc.memoryless_extension(s1, s2, R)
        first = np.eye(2, dtype=bool)[s.enabled_mask.argmax(axis=1)] & s.enabled_mask
        count["mcr"] += 1
        count["any"] += mc.quantization_counterexample(s1, s, first, R, reading="any") is not None
        count["own"] += mc.quantization_counterexample(s1, s, first, R) is not None
    print(f"  {count['mcr']} random memoryless concretization relations, one controller each: "
          f"Theorem 4 fails for {count['any']} as printed, for {count['own']} with the "
          "controller's reading")  # fmt: skip
    print(f"  {count['not']} random relations that are alternating but not memoryless: some "
          f"controller fails for {count['need']} (Theorem 5)")  # fmt: skip


def figure_9():
    print("3. Fig. 9: x+ = x + u on [-L, L], target {0}")
    L = 1.0
    widths = [max(-L + u, 0 + u) - min(-L + u, 0 + u) for u in np.linspace(-L, L, 201)]
    print(f"  constant inputs move [-L, 0) to an interval of length {min(widths):g} L, never "
          "{0}; κ(x) = -x moves every state to 0")  # fmt: skip
    one = np.ones((1, 1))
    x = np.linspace(-1, 1, 4001)[:, None]
    for k in (5, 21, 101):
        h = 1 / k
        points = np.linspace(-1 + h, 1 - h, k)[:, None]
        won = []
        for gains in ([0 * one], [0 * one, -0.9 * one]):
            box = Box([-1], [1])
            ab = mc.feedback_abstraction(
                lambda x, u: x + u, (one, one, one, one), box, box, k, points, gains=gains
            )
            ctrl = ab.reach_avoid(Box([-h - 1e-9], [h + 1e-9]))
            won.append(100 * ctrl.contains(x).mean())
        print(f"  {k:3d} equal cells, target the middle one: won with constant inputs "
              f"{won[0]:.1f} %, with feedbacks {won[1]:.1f} %")  # fmt: skip


def target_condition():
    print("4. The target of the abstract problem")
    # one input that stays; both concrete states lie in the only cell; the target is state 1
    s1, s2 = finite(2, 1, [(0, 0, 0), (1, 0, 1)]), finite(1, 1, [(0, 0, 0)])
    R = np.ones((2, 1), bool)
    assert mc.relation_counterexample(s1, s2, R, FRR) is None
    abstract = reaches(s2, np.ones((1, 1), bool), 0, 0, None)
    concrete = reaches(s1, np.ones((2, 1), bool), 1, 0, None)
    print("  states 1 and 2 in one cell, target {1}: the cell lies in R(target), as printed; "
          f"abstract problem solved {yes(abstract)}, state 2 reaches the target "
          f"{yes(concrete)}")  # fmt: skip


def unstable_system():
    print("5. An unstable system with a disturbance (ddma, not in the paper)")
    A, B = np.array([[1.2, 0.3], [-0.2, 1.1]]), np.array([[0.0, 0.4], [1.0, 0.2]])
    J = np.array([[0, 0.05], [0.05, 0]])
    X = Box([-1, -1], [1, 1])
    axis = np.linspace(-1, 1, 5)
    points = np.array(list(itertools.product(axis, axis)))
    x = np.random.default_rng(0).uniform(-1, 1, (20000, 2))
    print("  share of the states that surely reach [-r, r]^2 (12 x 12 cells, 25 input points)")
    for r, overlap in itertools.product((0.2, 0.3, 0.4), (0.0, 0.25)):
        won = []
        for gains in (np.zeros((1, 2, 2)), None):
            ab = mc.feedback_abstraction(
                lambda x, u: x @ A.T + u @ B.T + 0.05 * np.sin(x[:, ::-1]),
                (A - J, A + J, B, B), X, X, 12, points,
                w_lo=-0.01, w_hi=0.01, overlap=overlap, gains=gains,
            )  # fmt: skip
            won.append(100 * ab.reach_avoid(Box([-r, -r], [r, r])).contains(x).mean())
        print(f"  r = {r}, cells wider by {overlap:.2f} on each side: constant inputs "
              f"{won[0]:.1f} %, feedbacks {won[1]:.1f} %")  # fmt: skip


if __name__ == "__main__":
    figure_5()
    random_systems()
    figure_9()
    target_condition()
    unstable_system()
