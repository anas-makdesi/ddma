"""Dutreix, Huh and Coogan, NAHS (2022), Sec. 6: a random switch whose input is any point of a box.

Source: `dutreix2022abstraction`, read in arXiv 2001.09236v2. The switch of eq. (13) with the input
set U = [-0.05, 0.05]^2, its five-point subset U_fin, and two temporal goals. The source splits
cells round after round until a target precision, on a cluster; that refinement and its search for
winning components are *not* repeated here. This script puts the source's system and goals on one
uniform grid and compares

1. no input, the five inputs and the whole box: the guaranteed probability, and the number that no
   controller exceeds (R-0288);
2. the regions of Fig. 18 for goal 1: where the probability is above 0.8, below 0.8, or open;
3. simulated runs of the controllers with input vectors against their bounds.

The cells of the goals are read off the figures (:mod:`ddma.benchmarks.bistable_switch`).

Run:  python reproductions/nahs2022_dutreix.py            (about a minute)
      python reproductions/nahs2022_dutreix.py --quick    (goal 2 only)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import ddma
from ddma import core
from ddma.benchmarks import bistable_switch as switch
from ddma.synthesis.random_goals import automaton_bounds

U = core.Box([-0.05, -0.05], [0.05, 0.05])
FIVE = [[0.0, 0.0], [0.05, 0.0], [-0.05, 0.0], [0.0, 0.05], [0.0, -0.05]]
#: greatest suboptimality factor (eq. (9): what another input could still gain, over all pairs of a
#: cell and an automaton state; close to, but not the same as, the gap printed here) when the source
#: stopped, after 16,079 and 24,607 cells
PRINTED = {1: 0.8705, 2: 0.7754}
CELLS = 16


def solve(number: int, inputs):
    """The bounds for goal 1 or 2 with a list of inputs, or with the whole box."""
    X = ddma.RectangularPartition.uniform(switch.D.lo, switch.D.hi, [CELLS, CELLS])
    automaton, masks = switch.controlled_goal(number, X)
    system = switch.controlled(U)
    if inputs is None:
        model = core.vector_input_abstraction(system, X, tol=0.01)
    else:
        model = core.interval_abstraction(system, X, core.FinitePointPartition(inputs))
    return automaton_bounds(model, automaton, {k: np.append(v, False) for k, v in masks.items()})


def simulated(b, number: int, rng, starts: int = 12, runs: int = 40, steps: int = 60) -> int:
    """At how many random states the share of successful runs leaves the bounds by more than five
    standard errors. After 60 steps x2 is 0 and the goal is settled but for its last letters."""
    bad = 0
    accepts = b.controller.result.automaton
    for x0 in rng.uniform(switch.D.lo, switch.D.hi, (starts, 2)):
        wins = 0
        for _ in range(runs):
            xs, memory, _ = b.controller.closed_loop(x0, rng, steps)
            if len(xs) == steps + 1:
                last = [
                    min(accepts.step(s, b.controller.propositions(x))[0].acc)
                    for x, s in zip(xs[-11:-1], memory[-11:-1], strict=True)
                ]
                wins += min(last) % 2 == 0
        lower, upper = b.at(x0)
        share = wins / runs
        slack = 5 * np.sqrt(max(share * (1 - share), 0.05) / runs)
        # a run also ends where nothing can be guaranteed, so only the lower number is tested
        bad += share < lower - slack
        assert lower <= upper
    return bad


def main(quick: bool) -> None:
    """Everything of the module docstring."""
    for number in (2,) if quick else (1, 2):
        print(f"Goal {number}, {CELLS} x {CELLS} cells")
        for name, inputs in (("no input", FIVE[:1]), ("five inputs", FIVE), ("whole box", None)):
            t0 = time.perf_counter()
            b = solve(number, inputs)
            low, high = b.lower[:-1], b.upper[:-1]
            print(
                f"  {name:12s} guaranteed {low.mean():.3f}, no controller above {high.mean():.3f} "
                f"(means over the cells); greatest gap {np.max(high - low):.3f}"
            )
            if number == 1:
                shares = np.mean([low > 0.8, high < 0.8, (low <= 0.8) & (high >= 0.8)], axis=1)
                print(
                    "      above 0.8 / below 0.8 / open: {:.3f} / {:.3f} / {:.3f}".format(*shares)
                )
            print("(timing) seconds", round(time.perf_counter() - t0, 1))
        print(f"  suboptimality factor in the source, after its refinement: {PRINTED[number]}")
        bad = simulated(b, number, np.random.default_rng(0))
        print(f"  simulated runs from 12 random states: {bad} below the guaranteed number")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="goal 2 only")
    main(parser.parse_args().quick)
