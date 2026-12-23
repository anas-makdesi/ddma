"""Skovbekk, Laurenti, Frew, Lahijanian, IEEE L-CSS 7, 2023: noise in pieces (wave 9).

Source: `skovbekk2023formal`, read in arXiv 2309.10702v1. The goal is the same everywhere: reach G
without entering O or leaving the square, with probability at least 0.9; each cell is answered yes,
no or undecided. The paper shows pictures; they were read at the centres of small squares
(data/lcss2023_skovbekk.npz: 1 yes, 0 no, 2 undecided, -1 under a letter or line; first index x1).
What runs here:

1. Fig. 2, a linear system with cut-off Gaussian noise. The paper takes it from Dutreix and Coogan
   2018 without printing it; the system of Lahijanian et al. 2015 (Case Study 1) gives the picture.
   Also the difference between the bounds from pieces and the exact range. The paper prints 8e-4 on
   average and 0.02 at most, against the method made for such systems. Its formulas (Cor. 2) give
   far more, and refining the grid does not help (R-0125, item 4).
2. Fig. 3, noise that multiplies the state, for both readings of "N(1, 0.1)".
3. Fig. 4(d), the linear system with noise N(0, 0.1^2), and Algorithm 1 on the coarse cells of
   Fig. 4(a). The learned model behind Figs. 4(a) to 4(c) is not published, so the numbers there
   are for the known system.
4. Fig. 5, the Duffing oscillator, 10 steps. The box around the states after 0.5 time units comes
   from derivatives sampled at nine points per cell and widened by 10 %, not from Taylor models,
   so this part has no proof.
5. With --own: a car as in Fig. 6 with noise that has two peaks. The paper prints neither the
   speed nor the turning rate nor the sampling time, so the numbers are our own.

Run:  python reproductions/lcss2023_skovbekk.py          (about 1.5 min)
      python reproductions/lcss2023_skovbekk.py --own    (about 1 min more, not checked in CI)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ddma import RectangularPartition, core
from ddma.benchmarks import random_linear
from ddma.methods.noise_partitioning import Mixture1D, cluster_bounds, component_noise_system

DATA = Path(__file__).parent / "data" / "lcss2023_skovbekk.npz"
P = 0.9
Box = core.Box


def make(f, box, X, laws, enters="add", rule="pieces"):
    """The random system with the noise-free part ``f`` and an input without effect."""
    nominal = core.DiscreteTimeSystem(lambda x, u, w: f(x), X, core.FiniteSet([[0.0]]))
    return component_noise_system(
        nominal, core.IndependentNoise(laws), enters=enters, rule=rule,
        nominal_box=lambda a, b, u, v: box(a, b),
    )  # fmt: skip


def linear(A, X, laws, enters="add", rule="pieces"):
    """The same for f(x) = A x with a matrix without negative entries."""
    return make(lambda x: x @ A.T, lambda a, b: (a @ A.T, b @ A.T), X, laws, enters, rule)


def masks(cells, goal, avoid) -> tuple:
    """Which cells lie in G and in O (the regions are unions of cells); leaving counts as O."""
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    inside, bad = (
        np.any([np.all((lo >= b.lo - 1e-9) & (hi <= b.hi + 1e-9), axis=1) for b in S], axis=0)
        for S in (goal, avoid)
    )
    return np.append(inside, False), np.append(bad, True)


def verify(system, goal, avoid, start, rounds, horizon=None):
    """Answer every cell and halve the undecided ones in every direction, ``rounds`` times."""
    X, U = system.state_space, core.FinitePointPartition(system.input_space)
    cells = core.AdaptiveBoxPartition(RectangularPartition.uniform(X.lo, X.hi, start))
    model = None
    for left in range(rounds, -1, -1):
        model = core.interval_abstraction(system, cells, U, previous=model)
        goal_, bad = masks(cells, goal, avoid)
        r = core.probability_bounds(model, horizon, target=goal_, avoid=bad)
        if left:
            open_ = (r.lower < P) & (r.upper >= P)
            cells = cells.split(np.flatnonzero(open_[:-1]))
    return cells, r


def answers(cells, r, m: int) -> np.ndarray:
    """1 yes, 0 no, 2 undecided at the centres of m squares per axis."""
    axes = [a + (np.arange(m) + 0.5) * (b - a) / m for a, b in zip(cells.lo, cells.hi)]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    q = cells.index_of(x)
    out = np.where(r.lower[q] >= P, 1, np.where(r.upper[q] < P, 0, 2))
    return out.reshape((m,) * len(axes))


def compare(cells, r, name: str) -> None:
    """Print the answers beside those of the picture."""
    with np.load(DATA) as f:
        theirs = f[name]
    ours = answers(cells, r, theirs.shape[0])
    read = theirs >= 0
    n = read.sum()
    same = np.sum(read & (ours == theirs)) / n
    against = np.sum(read & (ours + theirs == 1))
    only = [np.sum(read & (a == 2) & (b != 2)) / n for a, b in ((theirs, ours), (ours, theirs))]
    print(f"  {cells.n_cells} cells; {n} points: {same:.1%} equal, opposite answers at {against}")
    print(f"  answered only here {only[0]:.1%}, only in the picture {only[1]:.1%}")


GOAL, AVOID = random_linear.DESTINATIONS.values(), random_linear.OBSTACLES.values()


def fig_2() -> None:
    """Part 1."""
    print("Fig. 2, linear system, cut-off Gaussian noise")
    laws = [core.Normal1D(0.0, np.sqrt(random_linear.VARIANCE), -0.4, 0.4)] * 2
    systems = {
        rule: linear(random_linear.A1, random_linear.X, laws, rule=rule)
        for rule in ("pieces", "shift")
    }
    for rule, system in systems.items():
        print(f" rule {rule}")
        compare(*verify(system, GOAL, AVOID, [16, 16], 4), "fig2a")
    print(" lower bounds, exact range minus pieces (printed: mean 8.0e-04, largest 0.02), and the")
    print(" probability per step that the model leaves open, from the middle of the square")
    inputs = core.FinitePointPartition(systems["pieces"].input_space)
    for m in (16, 32, 64):
        grid = RectangularPartition.uniform([-2, -2], [2, 2], [m, m])
        goal, bad = masks(grid, GOAL, AVOID)
        low, open_ = [], []
        for system in systems.values():
            model = core.interval_abstraction(system, grid, inputs)
            r = core.probability_bounds(model, None, target=goal, avoid=bad)
            low.append(r.lower[:-1])
            ptr, _, least, _ = model.abstract.stochastic_transitions().table()
            q = int(grid.index_of(np.array([[0.01, 0.01]]))[0])
            open_.append(1.0 - least[ptr[q] : ptr[q + 1]].sum())
        gap = low[1] - low[0]
        print(f"  {m} x {m}: mean {gap.mean():.3f}, largest {gap.max():.3f}; left open: pieces "
              f"{open_[0]:.3f}, exact range {open_[1]:.3f}")  # fmt: skip
        if m == 16:
            r = cluster_bounds(systems["pieces"], core.interval_abstraction(
                systems["pieces"], grid, inputs), None, target=goal, avoid=bad)  # fmt: skip
            gap = low[1] - r.lower[:-1]
            print(f"  {m} x {m} with Algorithm 1: mean {gap.mean():.3f}, largest {gap.max():.3f}")


A3 = np.array([[0.7, 0.1], [0.1, 0.8]])
GOAL_3 = [Box([0, 0], [0.5, 0.5]), Box([1, 0], [1.5, 0.5]), Box([1, 1], [1.5, 1.5])]
AVOID_3 = [Box([0.5, 0.5], [1, 1]), Box([0.5, 1.5], [1, 2]), Box([1.5, 1.5], [2, 2])]


def fig_3() -> None:
    """Part 2."""
    with np.load(DATA) as f:
        theirs = f["fig3"]
    for label, std in (("variance", np.sqrt(0.1)), ("standard deviation", 0.1)):
        print(f"Fig. 3, noise multiplies, 0.1 as {label}")
        laws = [core.Normal1D(1.0, std, 0.9, 1.1)] * 2
        system = linear(A3, Box([0, 0], [2, 2]), laws, enters="multiply")
        cells, r = verify(system, GOAL_3, AVOID_3, [16, 16], 3)
        compare(cells, r, "fig3")
        # the region at the upper left, from where the state walks down to G
        ours, left = answers(cells, r, 128), np.zeros((128, 128), bool)
        left[:24, 32:] = True
        print(f"  upper left (x1 < 0.375, x2 > 0.5): yes on {np.mean(ours[left] == 1):.1%}, "
              f"in the picture on {np.mean(theirs[left] == 1):.1%}")  # fmt: skip
    grid = RectangularPartition.uniform([0, 0], [2, 2], [64, 64])
    model = core.interval_abstraction(system, grid, core.FinitePointPartition(system.input_space))
    goal_, bad = masks(grid, GOAL_3, AVOID_3)
    transitions = model.abstract.stochastic_transitions()
    print("  the same on 64 x 64 equal cells, yes on")
    for N in (8, 10, 11, 12, 14, None):
        if N is None:
            low = core.probability_bounds(model, None, target=goal_, avoid=bad).lower
        else:
            low = transitions.reach_avoid_probability(goal_, bad, N).lower
        yes = (low[:-1].reshape(64, 64) >= P).repeat(2, 0).repeat(2, 1)
        steps = "no limit on the steps" if N is None else f"only {N} steps"
        print(f"  {steps}: {np.mean(yes[left]):.1%}")


def fig_4() -> None:
    """Part 3."""
    print("Fig. 4(d), linear system, noise N(0, 0.1^2)")
    system = linear(random_linear.A1, random_linear.X, [core.Normal1D(0.0, 0.1)] * 2)
    compare(*verify(system, GOAL, AVOID, [16, 16], 2), "fig4d")
    print("Algorithm 1 on the 8 x 8 cells of Fig. 4(a), known system")
    grid = RectangularPartition.uniform([-2, -2], [2, 2], [8, 8])
    model = core.interval_abstraction(system, grid, core.FinitePointPartition(system.input_space))
    goal_, bad = masks(grid, GOAL, AVOID)
    r = cluster_bounds(system, model, None, target=goal_, avoid=bad)
    up = r.lower - r.start.lower
    better = up > 1e-3
    print(f"  lower bound better by more than 0.001 in {better.sum()} cells, by "
          f"{up[better].mean():.3f} on average")  # fmt: skip
    print("  (printed for the learned model: 8 cells, 0.10)")
    for what, a in (("before", r.start), ("after", r)):
        yes, no = np.sum(a.lower >= P), np.sum(a.upper[:-1] < P)
        print(f"  {what}: {yes} yes, {no} no, {64 - yes - no} undecided")


# ------------------------------------------------------------------ Fig. 5
def _duffing(t, y):
    """The oscillator and the derivatives of its state after the first state."""
    x, v, xx, vx, xv, vv = y
    k = 1.0 - 3.0 * x**2
    return np.array([
        v, -0.3 * v + x - x**3 + 0.37 * np.cos(1.2 * t),
        vx, k * xx - 0.3 * vx, vv, k * xv - 0.3 * vv,
    ])  # fmt: skip


def duffing(x, steps: int = 25, time: float = 0.5) -> tuple:
    """State after 0.5 time units (Runge-Kutta, order 4) and its derivatives (k, 2, 2)."""
    y = np.zeros((6, len(x)))
    y[:2], y[2], y[5] = x.T, 1.0, 1.0
    h = time / steps
    for i in range(steps):
        t = i * h
        a = _duffing(t, y)
        b = _duffing(t + h / 2, y + h / 2 * a)
        c = _duffing(t + h / 2, y + h / 2 * b)
        d = _duffing(t + h, y + h * c)
        y = y + h / 6 * (a + 2 * b + 2 * c + d)
    return y[:2].T, np.stack([y[2:4].T, y[4:6].T], axis=2)


def duffing_box(lo, hi) -> tuple:
    """Centre plus radius times the largest sampled derivative, widened by 10 % of its range."""
    at = np.array([[i, j] for i in (0, 0.5, 1) for j in (0, 0.5, 1)])
    x = lo[:, None] + (hi - lo)[:, None] * at
    y, S = duffing(x.reshape(-1, 2))
    y, S = y.reshape(-1, 9, 2), S.reshape(-1, 9, 2, 2)
    a, b = S.min(axis=1), S.max(axis=1)
    largest = np.maximum(np.abs(a), np.abs(b)) + 0.1 * (b - a)
    r = np.einsum("kij,kj->ki", largest, 0.5 * (hi - lo))
    return y[:, 4] - r, y[:, 4] + r


def fig_5() -> None:
    """Part 4."""
    print("Fig. 5, Duffing oscillator, 10 steps")
    system = make(lambda x: duffing(x)[0], duffing_box, Box([-2, -2], [2, 2]),
                  [core.Normal1D(0.1, 0.01)] * 2)  # fmt: skip
    goal = [Box([-0.5, -0.5], [0.5, 1.5])]
    avoid = [Box([-1, -0.5], [-0.5, 0.5]), Box([0.5, -0.5], [1, 0.5])]
    compare(*verify(system, goal, avoid, [32, 32], 2, horizon=10), "fig5")


# ------------------------------------------------------------------ our own car
def car(rule: str):
    """x1+ = x1 + 0.2 cos x3, x2+ = x2 + 0.2 sin x3, x3+ = x3 - 0.2, each with noise that is
    uniform on [-0.05, -0.01] or on [0, 0.04], as in Sec. VI-5."""

    def f(x):
        return x + 0.2 * np.column_stack([np.cos(x[:, 2]), np.sin(x[:, 2]), -np.ones(len(x))])

    def box(a, b):
        # cos and sin over [a3, b3] inside (-pi, pi): ends and the extrema in between
        def ends(g, top, bottom):
            u, v = g(a[:, 2]), g(b[:, 2])
            lo, hi = np.minimum(u, v), np.maximum(u, v)
            hi = np.where((a[:, 2] <= top) & (b[:, 2] >= top), 1.0, hi)
            return np.where((a[:, 2] <= bottom) & (b[:, 2] >= bottom), -1.0, lo), hi

        c, s = ends(np.cos, 0.0, np.pi), ends(np.sin, np.pi / 2, -np.pi / 2)
        one = np.ones(len(a))
        return (a + 0.2 * np.column_stack([c[0], s[0], -one]),
                b + 0.2 * np.column_stack([c[1], s[1], -one]))  # fmt: skip

    law = Mixture1D([0.5, 0.5], [core.Uniform1D(-0.05, -0.01), core.Uniform1D(0.0, 0.04)])
    return make(f, box, Box([0, 0, -0.5], [1, 1, 2]), [law] * 3, rule=rule)


def own_car() -> None:
    """Part 5."""
    print("Own car with noise that has two peaks")
    for rule in ("pieces", "shift"):
        cells, r = verify(car(rule), [Box([0.5, 0.5, -0.5], [1, 1, 2])],
                          [Box([0.5, 0, -0.5], [1, 0.5, 2])], [16, 16, 20], 0)  # fmt: skip
        yes, no = np.mean(r.lower[:-1] >= P), np.mean(r.upper[:-1] < P)
        gap = np.mean((r.upper - r.lower)[:-1])
        print(f"  {rule}: {cells.n_cells} cells, yes {yes:.1%}, no {no:.1%}, mean gap {gap:.3f}")


if __name__ == "__main__":
    fig_2()
    fig_3()
    fig_4()
    fig_5()
    if "--own" in sys.argv:
        own_car()
