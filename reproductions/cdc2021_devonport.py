"""Devonport, Saoud and Arcak, "Symbolic abstractions from data: a PAC learning approach"
(CDC 2021, arXiv:2104.13901, [devonport2021symbolic]), Sec. IV: the marine vessel, recomputed
with ``ddma.methods.pac_abstraction``.

Vessel of ``ddma.benchmarks`` entry ``marine_vessel``, tau = 5 s, 15 cells and 4 inputs per
axis (3,375 cells, 64 inputs), mu = 0.1, delta = 1e-6 (ddma: zeta and beta).

Reported: M = 23,655 samples per (cell, input) pair; 18 h for the abstraction and 4 min for
the synthesis (MATLAB, laptop); the controllable set for "reach in less than 2 minutes while
avoiding the obstacles" covers more than 92 % of the state space; Fig. 2 shows two runs, which
start from about (0.1, 0.1, -pi/3) and (4.5, 6, 0) and reach the target.

Not stated in the source, so both readings are printed: whether the heading is an angle (wrapped
at +-pi) or an interval; which cells count as obstacle cells. The inputs are 4 values per axis
with the ends of U included (cell centres win under 10 %). Target cells lie inside the target.
The sampling uses that the vessel moves the same way from every position: one cell per heading is
sampled and moved (960 pairs instead of 216,000).

What the script also shows (R-0097):
- the largest share of a cell that new samples find outside the recorded successors, per pair;
- what Theorem 1 of the source gives for the 24 moves of the two minutes: (1 - mu)^24;
- the share of simulated runs that succeed at the sampling instants, a measurement and not a
  guarantee (between two instants a run can cross an obstacle).

Run:  python reproductions/cdc2021_devonport.py
"""

from __future__ import annotations

import time

import numpy as np

import ddma
from ddma.benchmarks import marine_vessel as mv
from ddma.core import DiscreteTime, success_probability
from ddma.methods.pac_abstraction import PacReachController, build_pac_abstraction

CELLS = (15, 15, 15)
MU, DELTA = 0.1, 1e-6
INPUTS = np.stack(
    np.meshgrid(*[np.linspace(a, b, 4) for a, b in zip(mv.U.lo, mv.U.hi)], indexing="ij"), -1
).reshape(-1, 3)


def build(periodic: bool, bound: str = "paper", seed: int = 0):
    """The abstraction with the heading wrapped (``periodic``) or not."""
    X = ddma.RectangularPartition.uniform(mv.X.lo, mv.X.hi, CELLS)
    return build_pac_abstraction(
        mv.flow, X, INPUTS, MU, DELTA, bound=bound, rng=np.random.default_rng(seed),
        periodic=(2,) if periodic else (), translation=(0, 1), time=DiscreteTime(period=mv.TAU),
    )  # fmt: skip


def cell_sets(abst):
    """Target cells and the obstacle cells in three readings."""
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    c, eps = (lo + hi) / 2, 1e-9
    target = np.all((lo >= mv.TARGET.lo - eps) & (hi <= mv.TARGET.hi + eps), axis=1)
    meets, centre, inside = (np.zeros(abst.n_states, bool) for _ in range(3))
    for B in mv.OBSTACLES:
        meets |= np.all((lo < B.hi - eps) & (hi > B.lo + eps), axis=1)
        centre |= np.all((c >= B.lo) & (c <= B.hi), axis=1)
        inside |= np.all((lo >= B.lo - eps) & (hi <= B.hi + eps), axis=1)
    return target, {"meets": meets, "centre inside": centre, "fully inside": inside}


def worst_miss(abst, n: int = 20_000, seed: int = 1) -> float:
    """Largest share, over the sampled (heading cell, input) pairs, of ``n`` new states whose
    successor is in no recorded cell. Read at the middle position, where no pair is cut off."""
    rng = np.random.default_rng(seed)
    worst = 0.0
    for k in range(CELLS[2]):
        q = int(np.ravel_multi_index((7, 7, k), CELLS))
        lo, hi = abst.X.cell_boxes([q])
        x = lo + rng.random((n, 3)) * (hi - lo)
        for p in np.flatnonzero(abst.enabled[q]):
            hit = np.isin(abst.cell_of(mv.flow(x, INPUTS[p])), abst.successor_cells(q, p))
            worst = max(worst, float(1 - hit.mean()))
    return worst


def runs(abst, ctrl, x):
    """Closed loop from the rows of ``x`` for 24 periods: ``(reached, paths)``. A run fails when
    it enters an obstacle, leaves X or meets a cell without an input."""
    x = np.array(x, float)
    alive, done, paths = np.ones(len(x), bool), np.zeros(len(x), bool), [x.copy()]
    for k in range(mv.STEPS + 1):
        done |= alive & np.all((x >= mv.TARGET.lo) & (x <= mv.TARGET.hi), axis=1)
        for B in mv.OBSTACLES:
            alive &= done | ~np.all((x >= B.lo) & (x <= B.hi), axis=1)
        q = abst.cell_of(x)
        alive &= done | ((q >= 0) & ctrl.domain[q])
        go = np.flatnonzero(alive & ~done)
        if k == mv.STEPS or go.size == 0:
            break
        p = np.argmax(ctrl.allowed[q[go]], axis=1)
        x[go] = abst.wrap(mv.flow(x[go], INPUTS[p]))
        paths.append(x.copy())
    return done, np.array(paths)


def main():
    print("Devonport, Saoud and Arcak 2021, Sec. IV: marine vessel, reach-avoid in 2 minutes\n")
    kept = {}
    for periodic in (False, True):
        t = time.perf_counter()
        abst = build(periodic)
        dt = time.perf_counter() - t
        target, obstacle = cell_sets(abst)
        print(f"heading {'wrapped at +-pi' if periodic else 'an interval, not wrapped'}:")
        print(f"  M = {abst.n_samples:,} samples per pair (reported 23,655); "
              f"at most {abst.n_visited.max()} cells hit by one pair; "
              f"{abst.n_transitions():,} transitions")  # fmt: skip
        print(f"  time: abstraction {dt:.0f} s (reported 18 h)")
        for name, avoid in obstacle.items():
            c = ddma.reach_avoid(abst, target & ~avoid, avoid, model_only=True)
            win = c.domain & (c.value <= mv.STEPS)
            free = 100 * win.sum() / (~avoid).sum()
            print(f"  obstacle cells = {name:13s} ({int(avoid.sum()):3d} cells): controllable in "
                  f"2 min {100 * win.mean():.1f} % of all cells, {free:.1f} % of the free ones; "
                  f"any time {100 * c.domain.mean():.1f} %")  # fmt: skip
        kept[periodic] = (abst, target, obstacle["meets"])
    print("  (reported: more than 92 % of the state space)\n")

    abst, target, avoid = kept[True]
    ctrl = ddma.reach_avoid(abst, target & ~avoid, avoid, model_only=True)
    pac = PacReachController(ctrl, abst)
    print("What the result is worth (heading wrapped, obstacle cells = meets):")
    print(f"  largest share of a cell missed by one pair, 20,000 new states: "
          f"{100 * worst_miss(abst):.3f} % (allowed {100 * MU:.0f} %)")  # fmt: skip
    p24 = success_probability(abst.coverage, mv.STEPS, redrawn=True)
    print(f"  Theorem 1 for the 24 moves of 2 minutes: probability at least {p24:.3f}, for a "
          "state drawn again before every move")  # fmt: skip
    print(f"  ddma's guarantee for the whole winning set ({pac.steps} moves): "
          f"{pac.guarantee.claim.probability:.3f}, same reading")  # fmt: skip
    rng = np.random.default_rng(2)
    won = np.flatnonzero(ctrl.domain & (ctrl.value <= mv.STEPS))
    lo, hi = abst.X.cell_boxes(rng.choice(won, 20_000))
    ok, _ = runs(abst, ctrl, lo + rng.random(lo.shape) * (hi - lo))
    print(f"  simulated runs from 20,000 states of these cells that succeed: "
          f"{100 * ok.mean():.2f} % (measured at the sampling instants, "
          "not guaranteed)")  # fmt: skip
    ok, paths = runs(abst, ctrl, mv.STARTS)
    print("\nFig. 2, the two start states:")
    for i, s in enumerate(mv.STARTS):
        inside = np.all((paths[:, i] >= mv.TARGET.lo) & (paths[:, i] <= mv.TARGET.hi), axis=1)
        when = f"after {int(np.argmax(inside)) * mv.TAU:.0f} s" if ok[i] else "not in 2 minutes"
        print(f"  from ({s[0]:.1f}, {s[1]:.1f}, {s[2]:.2f}): target reached {when}")

    small = build(True, "visited")
    c = ddma.reach_avoid(small, target & ~avoid, avoid, model_only=True)
    win = c.domain & (c.value <= mv.STEPS)
    print("\nSample size from the visited cells (R-0097, not in the source), same mu and delta:")
    print(f"  M = {small.n_samples:,} instead of {abst.n_samples:,}; controllable in 2 min "
          f"{100 * win.mean():.1f} %")  # fmt: skip
    print(f"  largest share missed: {100 * worst_miss(small):.3f} %")


if __name__ == "__main__":
    main()
