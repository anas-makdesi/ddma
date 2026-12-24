"""Ait Si, Girard and Saoud, "Specification-aware robustness margins for symbolic
controllers", 2026 (``aitsi2026specification``, arXiv:2606.28143v1), with
``ddma.methods.robustness_margins``.

What is regenerated:

- Table II (double integrator, safety): the largest margin over all states and inputs, for
  four grids and three input sets. The printed row "This paper" is not the value of the
  paper's eq. (4): it is the distance measured from the successor *cells* instead of the reach
  box. ddma prints both. The printed row "Paper [28]" (margin of the abstraction, Ait Si et al.
  2025) is not reproduced: ddma's values stand next to it.
- Figs. 3 and 4: closed-loop runs just below the margin, and above it.
- With ``--robot``: the unicycle (720,000 cells, 15 inputs): "go to C2 and stay", "go to C1 and
  stay", "visit C3 again and again", obstacles avoided, one after the other (Fig. 5); range and
  mean of the margin and number of layers for C3 (Fig. 6).

Choices the paper leaves open: a cell belongs to a region if it lies inside, and to an
obstacle if it touches it.

Run:  python reproductions/arxiv2026_aitsi.py            (about 3 s)
      python reproductions/arxiv2026_aitsi.py --robot    (about 1 min, 3 GB)
"""

import sys

import numpy as np

from ddma import RectangularPartition
from ddma.methods.robustness_margins import (
    ReachBoxes,
    abstraction_margins,
    layered_controller,
    robustness_margins,
)

GRIDS = ((40, 40), (80, 40), (80, 80), (80, 160))
#: Table II: rows "Paper [28]" and "This paper" for 3, 5 and 10 inputs
PRINTED = {
    3: ((0.118, 0.044, 0.025, 0.031), (0.899, 0.975, 1.35, 1.5)),
    5: ((0.118, 0.056, 0.056, 0.031), (0.899, 0.975, 1.35, 1.5)),
    10: ((0.129, 0.055, 0.055, 0.047), (0.899, 0.975, 1.35, 1.5)),
}
TAU, W_MAX = 0.5, 0.01
REGIONS = {"C1": ([0.3, 8.0], [3.0, 9.8]), "C2": ([4.0, 0.2], [6.5, 2.0])}
REGIONS["C3"] = ([7.3, 8.0], [9.9, 9.8])
OBSTACLES = (([2.0, 0.0], [3.0, 7.0]), ([6.0, 3.0], [7.0, 10.0]))


# ------------------------------------------------------------------ double integrator
def integrator_step(x, u, w):
    a = u[:, 0] + w.T
    return np.stack([x[:, 0] + TAU * x[:, 1] + TAU**2 / 2 * a[0], x[:, 1] + TAU * a[1]], axis=1)


def integrator(cells, n_u):
    """Exact boxes: the step is increasing in the state and in the disturbance."""

    def image(lo, hi, u):
        w = np.full(lo.shape, W_MAX)
        return integrator_step(lo, u, -w), integrator_step(hi, u, w)

    X = RectangularPartition.uniform([0, -6], [6, 6], cells)
    return ReachBoxes.from_box_image(image, X, np.linspace(-1, 1, n_u)[:, None])


def runs(m, step, x, steps, factor, w_max, rng):
    """Closed loop with the input of the largest margin and an added disturbance of
    ``factor`` times the margin with random signs; the cells visited, and -1 from the step on
    at which the domain is left."""
    c = m.controller
    cells = np.empty((steps, len(x)), np.int64)
    alive = np.ones(len(x), bool)
    for k in range(steps):
        q = c.reach.cell_of(x)
        alive &= q >= 0
        alive[alive] = c.domain[q[alive]]
        cells[k] = np.where(alive, q, -1)
        q = np.where(alive, q, 0)
        p = np.maximum(m.best_input[q], 0)
        e = factor * m.margin[q, p][:, None] * rng.choice([-1.0, 1.0], x.shape)
        y = step(x, c.reach.inputs[p], rng.uniform(-w_max, w_max, x.shape)) + e
        x = np.where(alive[:, None], y, x)
    return cells, x


def double_integrator():
    print("Table II: largest margin over all states and inputs, grids", *GRIDS)
    fmt = " ".join(["{:7.3f}"] * 4)
    for n_u in (3, 5, 10):
        rows = np.empty((3, 4))
        low = np.inf
        for i, cells in enumerate(GRIDS):
            R = integrator(cells, n_u)
            c = layered_controller(R, "safety", np.ones(R.n_states, bool))
            exact, on_cells = robustness_margins(R, c), robustness_margins(R.on_cells(), c)
            rows[:, i] = (
                abstraction_margins(R)[c.allowed].max(),
                on_cells.margin.max(),
                exact.margin.max(),
            )
            low = min(low, exact.margin[c.allowed].min())
        print(f"  {n_u} inputs")
        print("    abstraction margin, printed      ", fmt.format(*PRINTED[n_u][0]))
        print("    abstraction margin, ddma         ", fmt.format(*rows[0]))
        print("    'This paper', printed            ", fmt.format(*PRINTED[n_u][1]))
        print("    measured from the cells, ddma    ", fmt.format(*rows[1]))
        print("    eq. (4), from the reach box, ddma", fmt.format(*rows[2]))
        print(f"    smallest margin of eq. (4) over the four grids: {low:.4f}")

    R = integrator((80, 160), 5)
    c = layered_controller(R, "safety", np.ones(R.n_states, bool))
    m = robustness_margins(R, c)
    print("Figs. 3 and 4 (80 x 160 cells, 5 inputs)")
    print(f"  states with a controller: {c.domain.mean():.4f} of the cells")
    print(f"  mean over them of the largest margin: {np.nanmean(m.per_state):.3f}")
    x = np.array([[0.5, 1.0]])
    print(f"  margin at (0.5, 1): {m.at(x)[0]:.4f}, input {m(x)[0]:+.1f}")
    for factor in (0.0, 0.999, 1.5, 3.0):
        cells, _ = runs(
            m, integrator_step, np.repeat(x, 1000, 0), 100, factor, W_MAX, np.random.default_rng(0)
        )
        print(
            f"  1000 runs of 100 steps from there, added disturbance {factor:5.3f} x margin: "
            f"{int((cells[-1] < 0).sum())} leave the domain"
        )


# ------------------------------------------------------------------ mobile robot
def robot_step(x, u, w):
    v, turn = u.T
    move = np.stack([v * np.cos(x[:, 2]), v * np.sin(x[:, 2]), turn], axis=1)
    return x + move + w


def robot_boxes():
    """Growth bound of the unicycle for one step of length 1."""

    def image(lo, hi, u):
        r = (hi - lo) / 2
        y = robot_step((lo + hi) / 2, u, 0.0)
        g = np.stack([r[:, 0] + u[:, 0] * r[:, 2], r[:, 1] + u[:, 0] * r[:, 2], r[:, 2]], axis=1)
        return y - g - 0.05, y + g + 0.05

    X = RectangularPartition.uniform([0, 0, -np.pi], [10, 10, np.pi], [120, 100, 60])
    U = np.array([(v, w) for v in (0.25, 0.625, 1.0) for w in (-1.0, -0.5, 0.0, 0.5, 1.0)])
    return ReachBoxes.from_box_image(image, X, U, periodic=(2,))


def robot():
    R = robot_boxes()
    lo, hi = (b[:, :2] for b in R.X.cell_boxes(np.arange(R.n_states)))
    safe = np.ones(R.n_states, bool)
    for a, b in OBSTACLES:
        safe &= ~np.all((hi >= np.array(a) - 1e-9) & (lo <= np.array(b) + 1e-9), axis=1)
    rng = np.random.default_rng(0)
    x = {f: np.repeat([[1.0, 2.0, 0.0]], 200, 0) for f in (0.0, 0.999)}
    print("Mobile robot, Fig. 5: 200 runs from (1, 2) with heading 0")
    for goal, name in (("persistence", "C2"), ("persistence", "C1"), ("recurrence", "C3")):
        a, b = REGIONS[name]
        W = np.all((lo >= np.array(a) - 1e-9) & (hi <= np.array(b) + 1e-9), axis=1)
        c = layered_controller(R, goal, W, safe)
        m = robustness_margins(R, c)
        layers = len(c.families[-1])
        print(f"  {goal} {name}: domain {c.domain.mean():.4f} of the cells, {layers} layers")
        for f in x:
            cells, x[f] = runs(m, robot_step, x[f], 101, f, 0.05, rng)
            x[f][:, 2] = np.mod(x[f][:, 2] + np.pi, 2 * np.pi) - np.pi
            inside = W[cells] & (cells >= 0)
            last_out = [int(np.flatnonzero(~i).max(initial=-1)) + 1 for i in inside.T]
            text = (
                f"inside for good after at most {max(last_out)} steps"
                if goal == "persistence"
                else f"{inside.sum(axis=0).min()} visits or more"
            )
            print(f"    added {f:5.3f} x margin: {(cells < 0).any(axis=0).sum()} runs fail, {text}")
    print("Fig. 6: recurrence C3")
    near = R.on_cells()
    print("                                   layers  smallest  largest  mean (best input)")
    print("  printed                              32       0.0      0.7  0.0794")
    for text, mm in (
        ("measured from the cells, ddma    ", robustness_margins(near, c)),
        ("eq. (4), from the reach box, ddma", m),
    ):
        v = mm.margin[c.allowed]
        print(
            f"  {text}  {len(c.families[-1]):4d}    {v.min():6.4f}   {v.max():6.3f}  "
            f"{np.nanmean(mm.per_state):.4f} (0 outside the domain: "
            f"{np.nan_to_num(mm.per_state).mean():.4f})"
        )
    start = np.array([[1.2, 2.2, 0.0]])
    for f in (0.0, 0.999, 1.5, 3.0):
        cells, _ = runs(m, robot_step, np.repeat(start, 200, 0), 100, f, 0.05, rng)
        print(
            f"  200 runs of 100 steps from (1.2, 2.2), added {f:5.3f} x margin: "
            f"{int((cells < 0).any(axis=0).sum())} leave the domain"
        )


if __name__ == "__main__":
    if "--robot" in sys.argv:
        robot()
    else:
        double_integrator()
