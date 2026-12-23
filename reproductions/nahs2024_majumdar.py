"""Majumdar, Mallik, Schmuck and Soudjani, NAHS (2024), Sec. 6: a controlled switch and two
temporal goals met with probability 1 (M4.18, #125).

Source: `majumdar2024symbolic`, read in arXiv 2101.00834v3. What runs here:

1. Table 1, the approximation error of the authors' tool Mascot-SDS for five cell sizes and both
   goals: the area of the cells that are possible but not sure.
2. The same with the source's formula for the *must* cells (Sec. 4.2) in place of ddma's. It misses
   the printed values for cells of size 1/4.
3. The inner and the outer set as pictures (Fig. 5).
4. Two checks that do not use the source: the solver that works with probabilities finds the same
   inner set, and rules out some cells of the outer set; and simulated runs from the inner set meet
   goal 2.

Run:  python reproductions/nahs2024_majumdar.py            (about 1 minute)
      python reproductions/nahs2024_majumdar.py --quick    (some seconds: cells down to 1/8)
"""

from __future__ import annotations

import argparse
import time

import numpy as np

import ddma
from ddma.benchmarks import bistable_switch as switch
from ddma.core import FinitePointPartition, interval_abstraction
from ddma.methods.support_games import almost_sure_control
from ddma.synthesis.almost_sure import BoxSupport, almost_sure
from ddma.synthesis.random_goals import automaton_bounds

SYSTEM = switch.controlled()
INPUTS = FinitePointPartition(SYSTEM.input_space.points)
#: Table 1: cells per axis, errors for the goals 1 and 2
PRINTED = {8: (7.0, 11.0), 16: (6.6, 6.8), 32: (4.0, 2.0), 64: (1.7, 1.1), 128: (0.8, 0.6)}


def grid(n: int):
    """``n`` x ``n`` cells on [0, 4]^2."""
    return ddma.RectangularPartition.uniform(switch.D.lo, switch.D.hi, (n, n))


def solve(number: int, n: int):
    """The method on goal 1 or 2."""
    automaton, sets = switch.controlled_goal(number, grid(n))
    return almost_sure_control(SYSTEM, grid(n), INPUTS, automaton, sets)


def error_with_source_formula(number: int, n: int) -> float:
    """The error when a cell is a *must* successor only if it overlaps the points that all states of
    the cell can reach: f(cell) + D eroded by the size of f(cell)."""
    X = grid(n)
    q, p = np.divmod(np.arange(X.n_cells * 9), 9)
    lo, hi = SYSTEM.noise_form.nominal_box(*X.cell_boxes(q), *INPUTS.cell_boxes(p))
    lo, hi = lo.reshape(-1, 9, 2), hi.reshape(-1, 9, 2)
    a, b, h, t = switch.CUT_OFF.lo, switch.CUT_OFF.hi, 4 / n, 1e-12

    def index(x):
        return np.clip(np.floor(x / h), 0, n - 1).astype(int)

    may = index(lo + a - t), index(hi + b + t)
    first, last = index(hi + a + t), index(lo + b - t)
    last = np.where(hi + a < lo + b, last, first - 1)
    no = np.zeros((X.n_cells, 9), bool)
    support = BoxSupport(X.shape, may, (first, last), no, no)
    automaton, sets = switch.controlled_goal(number, X)
    sure, possible = (almost_sure(support, automaton, sets, helped=k).states for k in (False, True))
    return float((possible & ~sure).sum() * h * h)


def picture(result, n: int = 32) -> list:
    """``#`` sure, ``+`` possible, ``.`` neither; upper row first."""
    mark = (result.sure.astype(int) + result.possible).reshape(n, n)
    return ["".join(".+#"[v] for v in row) for row in mark.T[::-1]]


def runs_meet_goal_2(result, rng, runs: int = 100, steps: int = 200) -> int:
    """How many simulated runs from the inner set meet (G F B -> F C) & (F D -> G !C). After 100
    steps, B counts as seen again and again when it is seen at all."""
    q = rng.choice(np.flatnonzero(result.sure), runs)
    lo, hi = result.partition.cell_boxes(q)
    good = 0
    for x0 in lo + rng.random(lo.shape) * (hi - lo):
        xs, _, us = result.closed_loop(x0, rng, steps)
        seen = [result.propositions(x) for x in xs]
        c, d = (any(name in s for s in seen) for name in "CD")
        again = any("B" in s for s in seen[steps // 2 :])
        good += len(us) == steps and not (c and d) and (c or not again)
    return good


def main(quick: bool) -> None:
    """Everything of the module docstring."""
    results = {}
    print("Table 1, approximation error (area possible but not sure)")
    print("  goal  cell   inner set  outer set    error   printed   source's formula")
    for number in (1, 2):
        for n, printed in PRINTED.items():
            if quick and n > 32:
                continue
            t0 = time.perf_counter()
            r = results[number, n] = solve(number, n)
            seconds = time.perf_counter() - t0
            narrow = f"{error_with_source_formula(number, n):.3f}" if n <= 32 else "-"
            inner, outer = r.volumes()
            print(
                f"  {number:4d}  1/{n // 4:<3d} {inner:10.3f} {outer:10.3f} {r.error:8.3f}"
                f" {printed[number - 1]:8.1f} {narrow:>12}"
            )
            assert not np.any(r.sure & ~r.possible)
            print("(timing) seconds", round(seconds, 1))
    for number in (1, 2):
        print(f"\nGoal {number}, cells of size 1/8 (# sure, + possible, . neither; Fig. 5)")
        for row in picture(results[number, 32]):
            print("   ", row)
    print("\nThe solver that works with probabilities, cells of size 1/4")
    model = interval_abstraction(SYSTEM, grid(16), INPUTS)
    for number in (1, 2):
        automaton, sets = switch.controlled_goal(number, grid(16))
        outside = {a: np.append(v, False) for a, v in sets.items()}
        f, r = automaton_bounds(model, automaton, outside), results[number, 16]
        lower, upper = np.asarray(f.lower)[:-1], np.asarray(f.upper)[:-1]
        same = "the same" if np.array_equal(lower > 1 - 1e-6, r.sure) else "not the same"
        ones = np.sum(lower > 1 - 1e-6)
        print(f"  goal {number}: lower bound 1 in {ones} cells, {same} as sure;")
        print(f"          upper bound below 0.999 in {np.sum(r.possible & (upper < 0.999))} of the")
        print(f"          {r.possible.sum()} possible cells")
    good = runs_meet_goal_2(results[2, 32], np.random.default_rng(0))
    print(f"\nSimulated runs from the inner set of goal 2 that meet the goal: {good} of 100")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="cells down to 1/8 only")
    main(parser.parse_args().quick)
