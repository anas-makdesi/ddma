"""Dutreix and Coogan, TAC (2021), Sec. VII: a bistable switch and two temporal goals (M4.8, #31).

Source: `dutreix2021specification`, read in arXiv 1903.02191v2. What runs here:

1. The first pictures of Figs. 6 and 7: the answer in each of the 4 x 4 cells.
2. The rounds of splitting for both goals, until the undecided cells fill at most 13 % and 10 % of
   the domain: number of cells and rounds beside the printed 3531 after 12 and 4845 after 13.
   The threshold for the probability of a path is not printed; 0.01 is used here.
3. The authors' earlier rule (split every undecided cell), which the source reports to reach 21.4 %
   after 11 rounds for goal 1.
4. A check on the system itself: simulated runs from random states against the bounds.

Run:  python reproductions/tac2021_dutreix.py            (about 3 minutes)
      python reproductions/tac2021_dutreix.py --quick    (half a minute: short goal 1, no part 3)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import ddma
from ddma import core
from ddma.benchmarks import bistable_switch as switch
from ddma.methods.goal_refinement import answer_goal

FIRST = ddma.RectangularPartition.uniform(switch.D.lo, switch.D.hi, [4, 4])
IDLE = core.FinitePointPartition([[0.0]])
STOP = {1: 0.13, 2: 0.1}
PRINTED = {1: (3531, 12), 2: (4845, 13)}


def answer(number: int, **options):
    """The method on goal 1 or 2, with each round on its own as in the source."""
    automaton, masks, compare, p = switch.goal(number, FIRST)
    options = {"stop": STOP[number], "keep": False, **options}
    return answer_goal(switch.system(True), FIRST, IDLE, automaton, masks, compare, p, **options)


def picture(result, n: int = 4) -> list:
    """The answers on an n x n raster, upper row first, as in the figures."""
    at = (np.arange(n) + 0.5) * 4 / n
    x = np.stack(np.meshgrid(at, at[::-1]), axis=-1).reshape(-1, 2)
    return ["".join("?ny"[a + 1] for a in row) for row in result.at(x).reshape(n, n)]


def show(result) -> None:
    """The table of rounds."""
    for k, r in enumerate(result.rounds):
        print(f"  {k:3d} {r.cells:6d} cells   undecided {100 * r.undecided:5.1f} %")


def simulated(number: int, x0, rng, runs: int = 2000, steps: int = 80) -> float:
    """How often runs from ``x0`` meet the goal. After 80 steps each run has been at x2 = 0 and
    in [0, 1]^2 for a long time and stays there, so the goal is settled."""
    automaton = switch.goal(number, FIRST)[0]
    boxes = {"A": tuple(switch.A_CELLS.values())} if number == 1 else switch.GOAL_2_CELLS
    system = switch.system(True)
    x, s = np.tile(np.asarray(x0, float), (runs, 1)), np.zeros(runs, int)
    names = automaton.aps
    letters = [{a for a, v in zip(names, w) if v} for w in np.ndindex(*(2,) * len(names))]
    edges = [[automaton.step(q, w) for w in letters] for q in range(automaton.n_states)]
    after = np.array([[e[0].dst[0] if e else -1 for e in row] for row in edges])
    for _ in range(steps):
        holds = [np.any([A.contains(x) for A in boxes[a]], axis=0) for a in names]
        w = np.ravel_multi_index(np.array(holds, int), (2,) * len(holds))
        s = np.where(s < 0, -1, after[s, w])
        x = system.sample_step(rng, x, np.zeros((runs, 1)))
    assert np.all(x <= 1)
    # goal 1: no letter was refused; goal 2: B was seen and C was not (A holds for ever)
    return float(np.mean(s >= 0 if number == 1 else s == 1))


def main(quick: bool) -> None:
    """Everything of the module docstring."""
    results = {}
    for number in (1, 2):
        print(f"Goal {number}: first cells (y yes, n no, ? undecided), upper row first")
        for row in picture(answer(number, max_rounds=0)):
            print("   ", row)
        t0 = time.perf_counter()
        early = {"stop": 0.3} if quick and number == 1 else {}
        r = results[number] = answer(number, **early)
        cells, rounds = PRINTED[number]
        show(r)
        print(f"  finished: {r.finished}; source: {cells} cells after {rounds} rounds")
        print("(timing) seconds", round(time.perf_counter() - t0, 1))
        for row in picture(r, 24):
            print("   ", row)
        print()
    if not quick:
        print("Goal 1, every undecided cell split (source: 21.4 % after 11 rounds)")
        show(answer(1, choose="undecided", max_rounds=9))
        print()
    print("Simulated runs from 150 random states per goal, against the bounds")
    rng = np.random.default_rng(0)
    for number, r in results.items():
        x = rng.uniform(switch.D.lo, switch.D.hi, (150, 2))
        q = r.partition.index_of(x)
        f = np.array([simulated(number, z, rng) for z in x])
        slack = 5 * np.sqrt(np.maximum(f * (1 - f), 0.01) / 2000)
        outside = np.sum((f < r.lower[q] - slack) | (f > r.upper[q] + slack))
        print(
            f"  goal {number}: {outside} of 150 outside the bounds by more than 5 standard errors"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="a smaller goal 1, no part 3")
    main(parser.parse_args().quick)
