"""Coppola, Peruffo and Mazo, "Data-driven abstractions for control systems via random
exploration" (Automatica 191, 2026, 113129, [coppola2026datadriven]; read as arXiv:2402.10668v2),
Sec. 6, recomputed with ``ddma.methods.random_exploration``.

1. The printed bounds from the printed complexities (arithmetic only).
2. Mountain car, one-stage design (i): N = 1e6 runs of H = 5 moves (50 steps each), memory
   l = 2, confidence 1 - 1e-3. Reported: 1283 sequences, complexity 633, epsilon 7.49e-4,
   failure bound 2.40e-2, and the goal is reached from every start in at most 250 steps.
   Not stated: the dynamics (taken from Gymnasium), the two inputs (full push left and right),
   whether the car stops at the goal (it does not here), whether sequences cut off by the start
   of the run are counted. Both counts are printed.
3. Fig. 5: number of sequences and epsilon for l = 1 .. 4 and N up to 1e6.
4. Two-stage design (ii): Q-learning, then the closed loop checked with l = 100. Reported:
   failure bound 1.43e-2; design (i) needs 39.3 steps more on average. Not stated: discount,
   length of an episode, inputs, outputs and horizon of the check. NOT reproduced.
5. Linear system: N = 2e6, H = 4, l = 2, confidence 1 - 1e-6. Reported: 342 sequences,
   epsilon 1.51e-4, failure bound 1.23e-2; k = 5 and 6.18e-2 for every horizon with N = 1e6,
   H = 5; 1.41e-1 (factor 11.4) from Prop. 24. The two counts are NOT reproduced.
6. Two small systems on which Props. 24 and 27 fail as printed, and ddma's versions (R-0105).

Run:  python reproductions/automatica2026_coppola.py   (about 1.5 minutes, 6 GB)
"""

from __future__ import annotations

import math
import random

import numpy as np

from ddma.benchmarks import mountain_car as mc
from ddma.methods.random_exploration import (
    ExplorationReachController,
    _greedy_cover,
    _word_codes,
    build_exploration_abstraction,
    explore_runs,
    longer_run_factor,
    settling_steps,
    unseen_run_bound,
)

# ------------------------------------------------------------------------------ mountain car

EDGES = np.asarray(mc.POSITION_EDGES)
LENGTHS = np.diff(EDGES) / (EDGES[-1] - EDGES[0])
GOAL = 5


def region(x):
    """R1 .. R5 as 0 .. 4 and G as 5."""
    return np.searchsorted(EDGES[1:-1], np.asarray(x)[:, 0], side="right")


def car_runs(n, seed=0):
    """The runs of the one-stage design."""
    draw = lambda rng, k: rng.uniform(mc.X.lo, mc.X.hi, (k, 2))  # noqa: E731
    rng = np.random.default_rng(seed)
    return explore_runs(mc.dynamics, draw, region, mc.INPUTS, n, mc.MOVES, rng)


def car_abstraction(ys, us, memory=2):
    """The abstraction of the first ``len(ys)`` runs."""
    return build_exploration_abstraction(
        ys, us, memory, 1e-3, mc.INPUTS, n_outputs=6, measure=LENGTHS, law="uniform on X"
    )


def complete_words(A):
    """Words without a blank, i.e. those that end after time l."""
    return int(np.sum(A.words[:, 0] >= 0))


def held_steps(ctrl, x):
    """Steps of the car until p >= 0.5 with the one-stage controller (inf: not in 250)."""
    x = np.array(x, float)
    A, steps = ctrl.abstraction, np.where(x[:, 0] >= 0.5, 0.0, np.inf)
    q = A.initial_state[region(x)]
    first = np.argmax(ctrl.ctrl.allowed, axis=1)
    pts = np.asarray(mc.INPUTS)[:, 0]
    p, v = x[:, 0], x[:, 1]
    for k in range(mc.MOVES):
        a = first[q]
        for j in range(mc.HOLD):
            p, v = mc.car_step(p, v, pts[a])
            steps = np.where((p >= 0.5) & np.isinf(steps), k * mc.HOLD + j + 1, steps)
        nxt = A.advance(q, a, region(np.stack([p, v], axis=1)))
        q = np.where(np.isfinite(steps), 0, nxt)
        if np.any(q < 0):
            steps[q < 0], q[q < 0] = np.nan, 0
    return steps


N_GRID = 32


def cell(p, v):
    """Cell of the 32 x 32 grid of design (ii)."""
    i = np.minimum(((p + 1.2) / 1.7 * N_GRID).astype(int), N_GRID - 1)
    return i * N_GRID + np.minimum(((v + 0.07) / 0.14 * N_GRID).astype(int), N_GRID - 1)


def q_learning(seed=0, episodes=50_000, cap=250):
    """Tabular Q-learning with exploration rate 0.01, learning rate 0.1, reward -1 per step
    (source) and discount 1, episodes of at most 250 steps, start uniform on X (ddma's choice).
    Returns the push per cell."""
    rnd, cos, n = random.Random(seed).random, math.cos, N_GRID
    Q = [[0.0, 0.0] for _ in range(n * n)]
    for _ in range(episodes):
        p, v = -1.2 + 1.8 * rnd(), -0.07 + 0.14 * rnd()
        if p >= 0.5:
            continue
        s = min(int((p + 1.2) / 1.7 * n), n - 1) * n + min(int((v + 0.07) / 0.14 * n), n - 1)
        for _ in range(cap):
            q = Q[s]
            a = int(2 * rnd()) if rnd() < 0.01 else int(q[1] > q[0])
            v = min(0.07, max(-0.07, v + 0.001 * (2 * a - 1) - 0.0025 * cos(3 * p)))
            p += v
            if p <= -1.2:
                p, v = -1.2, max(v, 0.0)
            if p >= 0.5:
                q[a] += 0.1 * (-1 - q[a])
                break
            s = min(int((p + 1.2) / 1.7 * n), n - 1) * n + min(int((v + 0.07) / 0.14 * n), n - 1)
            q[a] += 0.1 * (-1 + max(Q[s]) - q[a])
    return np.where(np.diff(np.array(Q), axis=1)[:, 0] > 0, 1.0, -1.0)


def policy_runs(policy, x, steps=250):
    """``(regions, steps to the goal)`` of the closed loop, one output per step; the car stops
    at the goal."""
    p, v = np.array(x[:, 0]), np.array(x[:, 1])
    ys, taken = np.empty((len(p), steps + 1), np.int8), np.where(p >= 0.5, 0.0, np.inf)
    for k in range(steps + 1):
        done = p >= 0.5
        ys[:, k] = region(p[:, None])
        taken = np.where(done & np.isinf(taken), k, taken)
        if k < steps:
            p2, v2 = mc.car_step(p, v, policy[cell(np.minimum(p, 0.4999), v)])
            p, v = np.where(done, p, p2), np.where(done, v, v2)
    return ys, taken


def check_policy(policy, n, rng, beta=1e-3):
    """Complexity and epsilon of the closed loop with l = 100 (runs that repeat others are left
    out before words are counted), and the number of failed runs."""
    kinds, failed = [], 0
    for _ in range(n // 50_000):
        ys, taken = policy_runs(policy, rng.uniform(mc.X.lo, mc.X.hi, (50_000, 2)))
        failed += int(np.sum(np.isinf(taken)))
        kinds.append(np.unique(ys.view(np.dtype((np.void, ys.shape[1]))).ravel()))
    ys = np.unique(np.concatenate(kinds))
    ys = ys.view(np.int8).reshape(len(ys), -1).astype(np.int64)
    codes, _ = _word_codes(ys, np.zeros((len(ys), ys.shape[1] - 1), np.int64), 100, 6, 1)
    s = _greedy_cover(codes, int(codes.max()) + 1)
    return s, unseen_run_bound(s, n, beta), failed


# ----------------------------------------------------------------------------- linear system

A_LIN = np.array([[1.0, 2.0], [-1.8, 1.0]]) / 4.0
U_LIN = np.array([[-0.3], [0.0], [0.3]])
CENTRE = 4


def linear_runs(n, horizon, seed=0):
    """Runs of the linear system; outputs are the 9 cells of [-3, 3]^2."""

    def output(x):
        c = np.minimum(np.floor((x + 3.0) / 2.0), 2).astype(int)
        return np.where(np.all(np.abs(x) <= 3.0, axis=1), 3 * c[:, 0] + c[:, 1], -1)

    return explore_runs(
        lambda x, u: x @ A_LIN.T + np.concatenate([np.zeros_like(u), u], axis=1),
        lambda rng, k: rng.uniform(-3.0, 3.0, (k, 2)), output, U_LIN, n, horizon,
        np.random.default_rng(seed),
    )  # fmt: skip


# --------------------------------------------------------------------------- counterexamples


def rotation_shares(n=1_000_000):
    """Prop. 24: the unit disc turned by 36 degrees per step; one input, l = 0, H = 1; the word
    from sector 4 to sector 5 is unseen. Share of starts that show it within 1 and 3 moves."""
    sector = np.random.default_rng(0).uniform(0, 10, n)
    hit = [np.floor((sector + k) % 10) == 4 for k in range(3)]
    return float(hit[0].mean()), float((hit[0] | hit[1] | hit[2]).mean())


def contraction_shares(n=200_000):
    """Prop. 27: f(x) = x / 10 on [-1, 1], output 1 iff \\|x\\| > 0.5, so the output is 0 from
    time k = 1 on; l = 0; two inputs without effect. The data are two runs of 2 moves from 0.8, with
    inputs (0, 1) and (1, 1). Shares of starts that some input sequence takes outside the
    abstraction within 1 and 2 moves, plain and completed."""
    out = lambda x: (np.abs(x[:, 0]) > 0.5).astype(int)  # noqa: E731
    seen = build_exploration_abstraction(
        [[1, 0, 0]] * 2, [[0, 1], [1, 1]], 0, 1e-3, [[0.0], [1.0]], n_outputs=2
    )
    x = np.random.default_rng(0).uniform(-1, 1, (n, 1))
    ys = np.stack([out(x), out(x / 10), out(x / 100)], axis=1)

    def share(A, m):
        inside = np.ones(n, bool)
        for code in range(2**m):
            us = np.tile([(code >> j) & 1 for j in range(m)], (n, 1))
            inside &= A.follows(ys[:, : m + 1], us)
        return float(1 - inside.mean())

    full = seen.with_settled_output(0, 1)
    return [share(seen, 1), share(seen, 2), share(full, 1), share(full, 2)]


# -------------------------------------------------------------------------------------- main


def main():
    print("Coppola, Peruffo and Mazo 2026, Sec. 6\n")
    print("1. Bounds from the printed complexity")
    eps = unseen_run_bound(633, 10**6, 1e-3)
    print(f"  s = 633, N = 1e6, beta = 1e-3: epsilon = {eps:.3e} (reported 7.49e-04), "
          f"times 2^5 = {32 * eps:.3e} (reported 2.40e-02)")  # fmt: skip

    ys, us = car_runs(10**6)
    A = car_abstraction(ys, us)
    ctrl = ExplorationReachController(A, [GOAL], output=region)
    print("\n2. Mountain car, one-stage design, N = 1e6, l = 2")
    print(f"  sequences: {A.n_seen} with those cut off by the start, {complete_words(A)} without "
          "(reported 1283)")  # fmt: skip
    print(f"  complexity {A.complexity} (reported 633); epsilon {A.violation:.3e} (reported "
          f"7.49e-04); failure bound {A.failure_bound():.3e} (reported 2.40e-02)")  # fmt: skip
    print(f"  moves needed from R1 .. R5: {ctrl.first_value[:5].astype(int).tolist()} of 50 steps "
          "(reported: all five within 5)")  # fmt: skip
    rng = np.random.default_rng(1)
    x = rng.uniform(mc.X.lo, mc.X.hi, (10**6, 2))
    held = held_steps(ctrl, x)
    print(f"  1e6 new starts: {int(np.sum(~np.isfinite(held)))} not at the goal in 250 steps")

    print("\n3. Fig. 5: sequences / epsilon")
    for n in (10**4, 10**5, 10**6):
        row = []
        for memory in range(1, 5):
            B = car_abstraction(ys[:n], us[:n], memory)
            row.append(f"{B.n_seen:6d} / {B.violation:.1e}")
        print(f"  N = {n:8,d}, l = 1 .. 4: " + "   ".join(row))
    del ys, us

    print("\n4. Mountain car, two-stage design (settings not stated, NOT reproduced)")
    policy, m = q_learning(), 950_000
    s, e, failed = check_policy(policy, m, np.random.default_rng(2))
    print(f"  l = 100, N = 950,000: complexity {s}, bound {e:.2e} (reported 1.43e-02); "
          f"{failed} runs missed the goal")  # fmt: skip
    if failed == 0:
        print(f"  direct test of the same runs, no failure: ln(1/beta) / N = "
              f"{math.log(1e3) / m:.1e}")  # fmt: skip
    taken = policy_runs(policy, x[:10_000])[1]
    print(f"  design (i) needs {float(np.mean(held[:10_000] - taken)):.1f} steps more on average "
          "(reported 39.3)")  # fmt: skip

    print("\n5. Linear system")
    ys, us = linear_runs(2 * 10**6, 4)
    for memory in (1, 2):
        B = build_exploration_abstraction(ys, us, memory, 1e-6, U_LIN, n_outputs=9)
        print(f"  l = {memory}: {B.n_seen} sequences, {complete_words(B)} without those cut off "
              f"(reported 342 for l = 2); complexity {B.complexity}, epsilon {B.violation:.2e} "
              f"(reported 1.51e-04), failure bound {B.failure_bound():.2e} "
              "(reported 1.23e-02)")  # fmt: skip
    rate = float(np.linalg.norm(A_LIN, 2))
    k = settling_steps(rate, 3 * math.sqrt(2), 1.0, 0.3 / (1 - rate))
    nu = longer_run_factor(1, 4, 2, 3 / abs(np.linalg.det(A_LIN)))
    print(f"  settling step k = {k} (reported 5); factor for one more move {nu:.1f} (reported "
          f"11.4), times 1.23e-2 = {nu * 1.23e-2:.2e} (reported 1.41e-01)")  # fmt: skip
    ys, us = linear_runs(10**6, 5)
    B = build_exploration_abstraction(ys, us, 2, 1e-6, U_LIN, n_outputs=9)
    C = B.with_settled_output(CENTRE, k)
    print(f"  N = 1e6, H = 5, l = 2, every horizon: bound {C.failure_bound(1000):.2e} (reported "
          f"6.18e-02) for the completed abstraction, {len(C.words)} words instead of "
          f"{len(B.words)}")  # fmt: skip

    print("\n6. Where Props. 24 and 27 fail as printed")
    v1, v3 = rotation_shares()
    lam = 1.0
    print(f"  rotation: share of starts with an unseen word within 1 move {v1:.3f}, within 3 moves "
          f"{v3:.3f}; Prop. 24 allows {v1 * (1 + lam**2):.3f}, R-0105 allows "
          f"{v1 * longer_run_factor(2, 1, 0, lam):.3f}")  # fmt: skip
    a, b, c, d = contraction_shares()
    print(f"  contraction: within 1 move {a:.3f}, within 2 moves {b:.3f} (Prop. 27: equal); with "
          f"the completed abstraction {c:.3f} and {d:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
