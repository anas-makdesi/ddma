"""Saoud and Arcak 2023, invariant sets of monotone systems: Sec. 8.1 (check a set, Fig. 4) and
Sec. 8.2 (vehicle behind a vehicle, largest set, Figs. 5 and 6).

Source: A. Saoud, M. Arcak, "Characterization, verification and computation of robust controlled
invariants for monotone dynamical systems", arXiv 2306.13822v1 (2023)
[saoud2023characterization]. Methods: Prop. 6 with Algorithm 1 (check) and Algorithm 2 (largest
set), here ``ddma.methods.monotone_invariants``.

Sec. 8.1. x+ = A_u x + d with u in {1, 2}, d in [0, 0.2]^2, on [0, 50]^2. The set below the three
corners (50, 25), (25, 50), (36, 31) can be kept. The paper prints the next state of each corner;
none of the three is quite right (the second only in the last digit), the conclusion is.

Sec. 8.2. Distance h' = d - v and speed m v' = u - f0 - f2 v^2 (no reversing), leader speed d in
[0, 15] held for tau = 0.5 s. The paper does not say how it steps the system; the runs drawn in
its figures are those of the exact solution, used here. The state is (z, v) = (-h, v) and the
disturbance -d (Remark 3 of the paper). The least input is u = U_min, so nothing is to be chosen.
The largest set is known: h must be at least the way to a standstill behind a leader that stands,
    h >= m / (2 f2) ln(1 + f2 v^2 / (f0 - U_min)).
A leader that stands is the worst one, and behind it the distance only falls; so the distance is
never below its worst value at the end of a step, also in between the samples.

``data/arxiv2023_saoud_figures.csv``: the green curve and the runs, read from the vector graphics
of Figs. 5 and 6 in the paper's source files on arXiv (scale of the axes: 434 units for 50 m,
342.5 units for 15 m/s).

Not reproduced: the computing times (0.18 s and 1 s for Sec. 8.1, another computer), and the first
states of Fig. 5: its caption names (33.75, 13.5) and (16.25, 9.75), the drawn runs start at
(33.33, 12) and (16.67, 9).

Run:  python reproductions/arxiv2023_saoud.py [--no-plot]
"""

import csv
import sys
from pathlib import Path

import numpy as np
from common import RESULTS, Timer, save

from ddma.core import Box, CertificateNotProven, FiniteSet
from ddma.methods.monotone_invariants import (
    MonotoneStep,
    check_lower_set,
    feasible_run,
    largest_invariant,
)

# ----------------------------------------------------------------------------------- Sec. 8.1

A = {1: np.array([[1.2, 0.1], [0.2, 0.5]]), 2: np.array([[0.4, 0.1], [0.1, 1.1]])}
CORNERS = np.array([[50.0, 25], [25, 50], [36, 31]])
MODES = np.array([2, 1, 1])  # the input the paper uses at each corner
PRINTED_NEXT = np.array([[22.7, 35.2], [35.2, 30.1], [35.2, 30.1]])


def switched():
    """The system of Sec. 8.1 on [0, 50]^2."""

    def f(x, u, d):
        return np.where(u == 1, x @ A[1].T, x @ A[2].T) + d

    m = MonotoneStep(f, 2, 1, d_least=[0, 0], d_largest=[0.2, 0.2],
                     origin="the entries of A_1 and A_2 are >= 0")  # fmt: skip
    return m, m.system(Box([0, 0], [50, 50]), FiniteSet([[1.0], [2.0]]))


# ----------------------------------------------------------------------------------- Sec. 8.2

M, F0, F2 = 1370.0, 51.0709, 0.4161  # Table 1
U_MIN, V_MAX, TAU = -4031.9, 15.0, 0.5
SAFE = Box([-np.inf, -np.inf], [0.0, V_MAX])  # z = -h <= 0, v <= v_max
REGION = Box([-50.0, 0.0], [0.0, V_MAX])  # the part that the figures show
SOLID = (F0 - U_MIN) / M  # braking without air drag
DRAG = F2 / M


def full_braking(x, u, d):
    """Exact solution after TAU of v' = -SOLID - DRAG v^2 until standstill, z' = v - leader;
    ``d`` = minus the speed of the leader."""
    z, v = x.T
    w = np.sqrt(SOLID * DRAG)
    angle = np.arctan(np.sqrt(DRAG / SOLID) * v)  # falls at the constant rate w
    end = np.maximum(angle - w * TAU, 0.0)
    way = np.log(np.cos(end) / np.cos(angle)) / DRAG
    return np.stack([z + way + d[:, 0] * TAU, np.tan(end) * np.sqrt(SOLID / DRAG)], 1)


def vehicle():
    """The vehicle that always brakes fully: its least input."""
    return MonotoneStep(full_braking, 2, 0, d_least=[-V_MAX], d_largest=[0.0],
                        origin="v' depends on v alone, so a faster vehicle stays faster, "
                        "and drives further")  # fmt: skip


def way_to_stop(v):
    """The least distance from which the vehicle can stop, for the speeds ``v``."""
    return np.log(1 + DRAG / SOLID * np.asarray(v) ** 2) / (2 * DRAG)


def missing(corners, n=3001):
    """How far (largest coordinate) the largest set reaches out of the set below ``corners``."""
    v = np.linspace(0, V_MAX, n)
    edge = np.stack([-way_to_stop(v), v], 1)
    away = [np.max(p - corners, axis=1).min() for p in edge]
    return max(0.0, max(away))


def figures():
    """The curves of Figs. 5 and 6, as rows (h, v) per name."""
    path = Path(__file__).parent / "data" / "arxiv2023_saoud_figures.csv"
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["curve"], []).append((float(r["h"]), float(r["v"])))
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------------------------- report


def text(p, digits=1):
    return "(" + ", ".join(f"{a + 0.0:.{digits}f}" for a in p) + ")"


def main(plot=True):
    m, s = switched()
    print("Sec. 8.1: the set below (50, 25), (25, 50), (36, 31)")
    with Timer() as t:
        c = check_lower_set(s, CORNERS)
    nxt = np.vstack([m.highest(a, [k]) for a, k in zip(CORNERS, MODES)])
    for a, k, y, p in zip(CORNERS, MODES, nxt, PRINTED_NEXT):
        print(f"  from {text(a, 0)} with input {k}: {text(y)}, paper {text(p)}")
    print(f"  the set can be kept, least room {c.slacks['decrease']:.2f}; paper: can be kept")
    print(f"  ({t.dt:.4f}s; paper 0.18 s, and 1 s with a grid)")
    for drop in range(3):
        rest = np.delete(CORNERS, drop, axis=0)
        try:
            check_lower_set(s, rest)
            print(f"  without the corner {text(CORNERS[drop], 0)}: still kept")
        except CertificateNotProven as e:
            ce = e.counterexample
            print(f"  without the corner {text(CORNERS[drop], 0)}: not kept, from "
                  f"{text(ce['state'], 0)} for example to {text(ce['successor'])}")  # fmt: skip

    car, fig = vehicle(), figures()
    print("Sec. 8.2: vehicle behind a vehicle")
    wrong = car.violation(Box([-60, 0], [10, V_MAX]))
    print(f"  pairs of states in the wrong order after a step: {wrong or 'none'}")
    edge = fig.pop("boundary")
    gap = np.abs(edge[:, 0] - way_to_stop(edge[:, 1])).max()
    print(f"  green curve of the paper against the formula: at most {gap:.4f} m apart")
    print(f"  least distance at 15 m/s: {way_to_stop(15.0):.2f} m")
    for name, run in fig.items():
        x = [np.array([-run[0, 0], run[0, 1]])]
        for _ in run[1:]:
            x.append(car.highest(x[-1], np.zeros(0))[0])
        x = np.array(x) * [-1, 1]
        r = feasible_run(car, x[0] * [-1, 1], SAFE)
        print(f"  {name}: starts at {text(run[0], 2)}, drawn points and exact solution at most "
              f"{np.abs(x - run).max():.3f} apart; {r.verdict}, {len(r.states)} corners, "
              f"{missing(r.states):.2f} from the largest set")  # fmt: skip
    both = [feasible_run(car, fig[k][0] * [-1, 1], SAFE).states for k in fig if k != "fig6_run1"]
    print(f"  the two runs of Fig. 5 together: {missing(np.vstack(both)):.2f} from the largest set")

    fronts = {}
    for eps in (1.5, 0.1, 0.01):
        with Timer() as t:
            F = fronts[eps] = largest_invariant(car, SAFE, REGION, precision=eps)
        v = np.linspace(0, V_MAX, 1501)
        h = np.array([-F.corners[F.corners[:, 1] >= a, 0].max() for a in v])
        extra = h - way_to_stop(v)
        assert F.guarantee is not None and extra.min() >= 0
        print(f"  precision {eps}: {len(F.corners)} corners, {F.n_steps} steps of the system, "
              f"{missing(F.corners):.4f} from the largest set; at the same speed at most "
              f"{extra.max():.2f} m too careful ({t.dt:.1f}s)")  # fmt: skip
    sizes = {str(k): [len(F.corners), missing(F.corners)] for k, F in fronts.items()}
    save("arxiv2023_saoud", sizes)
    if plot:
        figure(fronts, fig)


def figure(fronts, fig):
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    v = np.linspace(0, V_MAX, 400)
    for a, eps, runs in ((ax[0], 1.5, "fig5"), (ax[1], 0.01, "fig6")):
        C = fronts[eps].corners
        C = C[np.argsort(C[:, 1])]
        a.fill_betweenx(np.r_[0, C[:, 1]], np.r_[-C[0, 0], -C[:, 0]], 50, step="pre", alpha=0.3,
                        label="kept, found by ddma")  # fmt: skip
        a.plot(way_to_stop(v), v, "g", label="largest set, formula")
        for k in fig:
            if k.startswith(runs):
                a.plot(*fig[k].T, "k.-", lw=0.7, label="run drawn in the paper")
        a.set(xlim=(0, 50), ylim=(0, 15), xlabel="distance h [m]", title=f"precision {eps}")
    ax[0].set_ylabel("speed v [m/s]")
    ax[1].legend(loc="lower right")
    plt.savefig(RESULTS / "arxiv2023_saoud.png", dpi=120)


if __name__ == "__main__":
    main(plot="--no-plot" not in sys.argv)
