"""Kim, Arcak, "Abstractions for Symbolic Controller Synthesis are Composable" (read as
arXiv:1807.09973v1; it extends Kim, Arcak, Zamani, HSCC 2018) and Kim, Arcak, Seshia, "Flexible
Computational Pipelines for Robust Abstraction-Based Control Synthesis" (CAV 2019, read as
arXiv:1905.09503), recomputed with ``ddma.methods.modular_abstraction``.

1. **Example 3** of the preprint: when a module feeds one that refuses some values. And a small
   counterexample to one step in the proof of Theorem 2 (the theorem holds; page R-0160).
2. **Sec. VII** of the preprint: six states coupled through their average, 2^30 cells, 4^6
   inputs. The number of transitions. The paper prints 8.80e14; its text gives two different
   ranges for the logistic function and not where the cells lie, so several readings are shown.
3. Not in the papers: hiding the average once for the whole system, not once per state, is
   tighter. The same for four states, with the winning cells of a safety problem.
4. **CAV 2019, Secs. 5 and 6**: the Dubins vehicle on 128^3 cells, reach a square. The
   predecessor taken through the modules one by one; the paper prints 131k target cells and 631k
   winning cells.
5. Not in the papers: a safety controller for the example of 2. on its 2^30 cells and 4096
   inputs, without building the transitions.

Run: ``python reproductions/arxiv2018_kim.py [--quick]`` (about two minutes; ``--quick`` leaves
out the other readings in 2., six states in 3., the smaller target in 4., and 5.). Times go to
the error output.
"""

from __future__ import annotations

import sys
import time

import numpy as np

from ddma.core import Box
from ddma.methods.modular_abstraction import (
    FiniteModule,
    Module,
    Wire,
    compose,
    modular_abstraction,
)
from ddma.numerics.decision_diagrams import DecisionDiagrams


class Clock:
    """Prints the seconds since the last call to the error output."""

    def __init__(self):
        self.t = time.perf_counter()

    def __call__(self, what):
        now = time.perf_counter()
        print(f"    [{what}: {now - self.t:.2f} s]", file=sys.stderr)
        self.t = time.perf_counter()


def small_examples():
    print("1. Example 3: |y - x| <= 2, then z = sqrt(y), on the whole numbers from -8 to 8")
    v = np.arange(-8, 9)
    store = DecisionDiagrams({"x": 17, "y": 17, "z": 17})
    near = FiniteModule("x", "y", store.table(("x", "y"), np.abs(v[:, None] - v) <= 2))
    root = (v[:, None] >= 0) & (v == np.floor(np.sqrt(np.maximum(v, 0)))[:, None])
    root = FiniteModule("y", "z", store.table(("y", "z"), root))
    both = v[compose(near, root).nonblocking.to_table("x")]
    plain = v[(near.relation & root.relation).exists(("y", "z")).to_table("x")]
    print(f"  accepted x: from {both.min()} (paper: x >= 2); without the last term of Def. 6 "
          f"from {plain.min()}")  # fmt: skip
    print("  the step of the proof of Thm. 2, eq. (19): M1 gives (k, y) = (0, 0) or (0, 1), k in")
    print("  {0, 1}, and M2 refuses y = 0, so the pair must refuse its only input")
    store = DecisionDiagrams({"x": 1, "k": 2, "y": 2, "z": 1})
    m1 = FiniteModule("x", ("k", "y"), store.table(("x", "k", "y"), [[[1, 1], [0, 0]]]))
    m2 = FiniteModule("y", "z", store.table(("y", "z"), [[0], [1]]))
    right = compose(m1, m2).nonblocking.count(["x"])
    some = (m1.relation & m2.relation).exists(("k", "y", "z"))
    printed = some & m1.relation.forall("k").implies(m2.nonblocking).forall("y")
    print(f"  accepted inputs: {right:.0f} with eq. (18), {printed.count(['x']):.0f} with eq. (19) "
          "as printed")  # fmt: skip


def average_example(n, *, first=-0.5, middle=15.5, height=31.0, rule="half_open", share=False):
    """The n systems of Sec. VII; cell i of each state is [first + i, first + i + 1]."""
    half = n // 2
    states = [f"x{i}" for i in range(1, n + 1)]
    inputs = [f"u{i}" for i in range(1, n + 1)]

    def step(z):  # x + u + k (x - average), through the logistic function
        s = z[:, 0] + z[:, 1] + 0.2 * (z[:, 0] - z[:, 2])
        return height / (1 + np.exp(-0.2 * (s - middle)))

    def mean(z):
        return z.mean(axis=1)

    modules = [
        Module.monotone(states[:half], "l2", mean),
        Module.monotone(states[half:], "l3", mean),
        Module.monotone(["l2", "l3"], "l1", mean),
    ] + [Module.monotone([x, u, "l1"], x + "'", step, [1, 1, -1]) for x, u in zip(states, inputs)]
    grid = Wire.grid(first, first + 32, 32)
    wires = dict.fromkeys([*states, "l1", "l2", "l3"], grid)
    wires |= dict.fromkeys(inputs, Wire(values=[-2, -1, 1, 2]))
    # the averages of whole cells end on grid lines: nothing is added for rounding
    return modular_abstraction(
        modules, wires, states, inputs, share_inner=share, rule=rule, rounding=0
    )


def six_states(quick):
    print("2. Sec. VII: six states, 32 cells and 4 inputs each (paper: 8.80e14 transitions)")
    clock = Clock()
    readings = (
        ("cells around 0..31, logistic range [0, 31], half-open cells", {}),
        ("cells [i, i + 1], logistic range [0, 32], half-open cells",
         dict(first=0.0, middle=16.0, height=32.0)),
        ("cells [i, i + 1], logistic range [0, 32], touching cells count",
         dict(first=0.0, middle=16.0, height=32.0, rule="closed")),
    )  # fmt: skip
    for text, options in readings[:1] if quick else readings:
        A = average_example(6, **options)
        clock("nine modules")
        A.parts  # noqa: B018 - computed on first use
        clock("six modules without the averages")
        n = A.n_transitions()
        clock("composed")
        print(f"  {text}: {n:.4e} transitions, {A.enabled().count(A.states + A.inputs):.3e} pairs")


def hide_once(quick):
    print("3. Hiding the average once for all states (not in the papers)")
    clock = Clock()
    for n in (4,) if quick else (4, 6):
        count = [average_example(n, share=s).n_transitions() for s in (False, True)]
        clock(f"{n} states")
        print(f"  {n} states: {count[0]:.4e} transitions, hidden once {count[1]:.4e} "
              f"({100 * (1 - count[1] / count[0]):.0f} % fewer)")  # fmt: skip
    box = Box([-0.5] * 4, [15.5] * 4)
    for share, text in ((False, "hidden per state"), (True, "hidden once")):
        c = average_example(4, share=share).safety(box)
        print(f"  4 states, stay in the lower half: {text}, {c.n_winning():.0f} of 65536 cells win")
    clock("two safety controllers")


def _range(f, top, bottom):
    """The range over [a, b] of cos or sin, largest at top and smallest at bottom."""

    def bounds(a, b):
        def has(p):
            return np.floor((b - p) / (2 * np.pi)) >= np.ceil((a - p) / (2 * np.pi))

        lo, hi = np.minimum(f(a), f(b)), np.maximum(f(a), f(b))
        return np.where(has(bottom), -1.0, lo), np.where(has(top), 1.0, hi)

    return bounds


def dubins(n=128, length=1.4):
    """x+ = x + v cos(theta), y+ = y + v sin(theta), theta+ = theta + v / length sin(omega)."""

    def shift(trig):
        def image(lo, hi):  # position, v, theta
            a, b = trig(lo[:, 2], hi[:, 2])
            return (lo[:, 0] + lo[:, 1] * a)[:, None], (hi[:, 0] + hi[:, 1] * b)[:, None]

        return image

    def turn(lo, hi):
        d = lo[:, 1] / length * np.sin(lo[:, 2])
        return (lo[:, 0] + d)[:, None], (hi[:, 0] + d)[:, None]

    modules = [
        Module(("x", "v", "theta"), "x'", shift(_range(np.cos, 0, np.pi))),
        Module(("y", "v", "theta"), "y'", shift(_range(np.sin, np.pi / 2, -np.pi / 2))),
        Module(("theta", "v", "omega"), "theta'", turn),
    ]
    wires = {
        "x": Wire.grid(-2, 2, n),
        "y": Wire.grid(-2, 2, n),
        "theta": Wire.grid(-np.pi, np.pi, n, periodic=True),
        "v": Wire(values=[0.25, 0.5]),
        "omega": Wire(values=[-1.5, 0, 1.5]),
    }
    return modular_abstraction(modules, wires, ["x", "y", "theta"], ["v", "omega"])


def dubins_reach(quick):
    print("4. CAV 2019: Dubins vehicle, 128^3 cells, reach [-h, h]^2 (paper: 131k target cells, "
          "631k winning)")  # fmt: skip
    clock = Clock()
    A = dubins()
    clock("three modules")
    for h in (0.5,) if quick else (0.4, 0.5):
        c = A.reach_avoid(Box([-h, -h, -np.inf], [h, h, np.inf]))
        clock("reach")
        note = " (as printed)" if h == 0.4 else ""
        print(f"  h = {h}{note}: {c.layers[0].count(A.states):.0f} target cells, "
              f"{c.n_winning():.0f} winning cells, {len(c.layers) - 1} steps")  # fmt: skip


def large_synthesis():
    print("5. The example of 2., stay in the lower half of every state: 2^30 cells, 4096 inputs")
    clock = Clock()
    c = average_example(6, share=True).safety(Box([-0.5] * 6, [15.5] * 6))
    clock("safety controller")
    print(f"  {c.n_winning():.0f} of {16**6} cells win, {c.iterations} rounds")


if __name__ == "__main__":
    quick = "--quick" in sys.argv[1:]
    small_examples()
    six_states(quick)
    hide_once(quick)
    dubins_reach(quick)
    if not quick:
        large_synthesis()
