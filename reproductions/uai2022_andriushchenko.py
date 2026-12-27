"""Andriushchenko, Ceska, Junges and Katoen, "Inductive synthesis of finite-state controllers for
POMDPs" (``andriushchenko2022inductive``, UAI 2022, read as arXiv:2203.10803), Table 2, the two
"Grid-av" rows: a robot in a 4 x 4 grid that does not know where it is.

The robot starts in one of 14 cells, each equally likely. The other two cells are the goal and a
bad cell; both end the run. The robot moves right, left, up or down; at the border it stays. In the
second row a move fails with probability 0.1. The only reading is whether the run has ended. There
is no time limit, so the controller has to be a plan that can go on for ever.

**Published numbers** (best probability to reach the goal before the bad cell):

- no failing moves: 0.21 (PRISM), 0.93 (Storm), 0.93 (the paper);
- moves fail with 0.1: 0.21 (PRISM), 0.85 (Storm), 0.92 (the paper, after 874 s). Ho et al. 2024
  (``ho2024sound``, Table 2) print 0.928 as lower and as upper bound.

**What is guessed.** The papers named here do not print the place of the bad cell. ddma tries all
places. The goal is in a corner (Winterer et al. 2020, ``winterer2020strengthening``, Fig. 6). The
published 0.93 = 13/14 comes out exactly when the bad cell is one of the four inner cells. For the
place drawn in that Fig. 6, next to the goal, ddma finds a plan that always succeeds.

**Not reproduced**: the other rows of the table (the models are not printed in the paper) and all
computation times.

Run:  python reproductions/uai2022_andriushchenko.py [--short]
"""

import sys

import numpy as np

from ddma.core import IntervalReadings, MarkovTransitions, Plan, ReadingModel
from ddma.synthesis.noisy_readings import reach_avoid_plan

SIZE, GOAL = 4, (3, 0)
CELLS = [(x, y) for x in range(SIZE) for y in range(SIZE)]
MOVES = {"right": (1, 0), "left": (-1, 0), "up": (0, 1), "down": (0, -1)}
INNER = [(1, 1), (1, 2), (2, 1), (2, 2)]


def grid(bad, fails):
    """``(model, goal, bad, start)``: masks of the two special cells and the starting law."""
    n = len(CELLS)
    move = np.zeros((n, len(MOVES), n))
    for i, cell in enumerate(CELLS):
        for p, step in enumerate(MOVES.values()):
            to = (cell[0] + step[0], cell[1] + step[1])
            j = CELLS.index(to) if to in CELLS and cell not in (GOAL, bad) else i
            move[i, p, i] += fails
            move[i, p, j] += 1 - fails
    special = np.eye(n, dtype=bool)[[CELLS.index(GOAL), CELLS.index(bad)]]
    ended = special.any(axis=0)
    readings = IntervalReadings(np.column_stack([~ended, ended]).astype(float))
    model = ReadingModel(MarkovTransitions.from_dense(move), readings)
    return model, special[0], special[1], ~ended / (n - 2)


def best(bad, fails):
    """The plan that ddma finds, checked."""
    model, goal, lost, start = grid(bad, fails)
    return reach_avoid_plan(model, goal, lost, None, start)


def always_right(bad, fails):
    """The value of moving right for ever."""
    model, goal, lost, start = grid(bad, fails)
    plan = Plan(np.array([0]), np.zeros((1, 2), int))
    return reach_avoid_plan(model, goal, lost, None, start, plan=plan).average


def main(short=False):
    print(f"always right: {always_right((1, 1), 0.0):.4f} (PRISM prints 0.21)")
    for fails, paper in ((0.0, "0.93"), (0.1, "0.92 and 0.928")):
        print(f"\na move fails with probability {fails} (published: {paper})")
        for bad in INNER[:2] if short else [c for c in CELLS if c != GOAL]:
            r = best(bad, fails)
            print(f"  bad cell {bad}: proven {r.average:.4f}, lines of the plan {r.plan.n_lines}")
    print(f"\nbad cell next to the goal (2, 0), no failing moves: {best((2, 0), 0.0).average:.4f}")


if __name__ == "__main__":
    main("--short" in sys.argv)
