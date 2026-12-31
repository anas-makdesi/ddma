"""Badings, Romao, Abate and Jansen, "Probabilities are not enough: formal controller synthesis for
stochastic dynamical models with epistemic uncertainty", AAAI 2023 (``badings2023probabilities``,
read as arXiv:2210.05989v2), with ``ddma.methods.target_set_abstraction``.

What is regenerated:

- Figs. 5 and 10, for one and two uncertain parameters: a drone in one direction with an
  uncertain mass (and spring coefficient). A controller is planned with or without the
  uncertainty and run at a true parameter that moves away from the nominal one. Shown is the share
  of the 480 start cells from which 100 simulated runs do at least as well as guaranteed;
- Table 1, the model sizes for one of five rooms, and the average of the guarantees whose maps are
  Fig. 7;
- Fig. 11, guarantees for the anesthesia model: *not* reproduced, ours are far lower;
- whether the matrices of the anesthesia model (App. C) at the 8 corners of the parameter box
  enclose those in between (they do not quite: R-0126, item 6).

Every guarantee comes in up to four versions:

1. "code": the authors' code rebuilt: a cell that no sample reached gets the probability 0, one
   box per target set, the intervals of Lemmas 1 and 2. No confidence (R-0126, item 2). Not
   rebuilt: goal cells as one state, the smallest lower bound 1e-4, rounding to 5 decimals,
   Hoeffding's lower bound for the outside, and the random choice of merged samples;
2. "text": the same with the bound of Lemma 2 for every cell, as the text says, and one box per cell
   and target set;
3. "ddma": the defaults, 95 % confidence for the whole model;
4. "ddma, target": as 3 with one box per target set (smaller models).

Values that the paper prints or that are in the figure files of its arXiv source are shown next to
them. The parameters are those of the authors' code (LAVA-LAB/DynAbs, commit cb82dd9), which
differ from the text in places (see the method page). The noise samples are ours.

Run:  python reproductions/aaai2023_badings.py              (about 1 min)
      python reproductions/aaai2023_badings.py --full       (also the largest models, 10 min)
"""

import argparse
import itertools

import numpy as np

from ddma.core import Box, probability_bounds
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import SampledNoise
from ddma.methods.target_set_abstraction import target_set_abstraction, uncertain_linear_system

N, BETA = 20_000, 1e-8  # samples; level of an interval
CODE = {"beta": BETA / 2, "interval": "source", "unseen": "zero", "error": "input_set",
        "rows": "target", "merge": 0.01}  # fmt: skip
TEXT = CODE | {"unseen": "bounded", "pilot": 0, "rows": "pair"}
DDMA = {"alpha": 0.05, "merge": 0.01}


def inside(X):
    """All cells, not the outside."""
    return np.append(np.ones(X.n_cells, bool), False)


# ----------------------------------------------------------------------------- the drone
FRICTION, NOISE = 0.05, 1e-7  # the text prints the friction 0.1
CELLS = RectangularPartition.uniform([-10, -10], [14, 10], [24, 20])
CENTRES = CELLS.cell_centers(CELLS.all_indices())
GOAL = np.append(CENTRES[:, 0] > 8, False)
#: name: corners (mass, spring), nominal, the parameter at deviation 1, printed with / without
DRONE = {
    "mass 0.75 to 1.25": (
        [(0.75, 0), (1.25, 0)], (1, 0), (0.75, 0),
        (99.8, 100, 100, 100, 100, 100, 100, 100, 97.5, 92.1, 83.2),
        (99.8, 100, 100, 99.6, 97.7, 94.5, 91.7, 87.1, 82.9, 67.1, 56.9),
    ),
    "mass 0.8 to 1.2, spring 0.4 to 0.6": (
        list(itertools.product((0.8, 1.2), (0.4, 0.6))), (1, 0.5), (0.8, 0.6),
        (100, 100, 100, 100, 100, 100, 100, 99.8, 99.8, 98.1, 95.4),
        (100, 100, 100, 97.5, 95, 90.4, 85, 81.9, 78.8, 77.9, 76.7),
    ),
}  # fmt: skip


def drone(mass, spring):
    """``(A, B)`` for position and velocity, time step 1."""
    return (np.array([[1, 1], [-spring / mass, 1 - FRICTION / mass]]),
            np.array([[0.5 / mass], [1 / mass]]))  # fmt: skip


def drone_bounds(corners, nominal, noise, **options):
    """The abstraction and its guarantee to reach position 8 within 12 steps."""
    A, B = zip(*[drone(*p) for p in corners])
    s = uncertain_linear_system(A, B, Box(CELLS.lo, CELLS.hi), Box([-5], [5]), noise)
    # one more target set, inside the goal
    a = target_set_abstraction(
        s, CELLS, targets=np.vstack([CENTRES, [11, 0]]), nominal=drone(*nominal),
        size=np.vstack([np.full((480, 2), 1.2), [1.5, 6]]), **options,
    )  # fmt: skip
    return a, probability_bounds(a, 12, target=GOAL, safe=inside(CELLS))


def success(a, bounds, A, B, runs, seed):
    """Share of ``runs`` runs per start cell (random states in it) that reach the goal."""
    rng, f, policy = np.random.default_rng(seed), a.relation.interface, bounds.controller.policy
    lo, hi = CELLS.cell_boxes(np.arange(480))
    start = np.repeat(np.arange(480), runs)
    x = rng.uniform(lo[start], hi[start])
    won = GOAL[start].copy()
    live = ~won
    b = f.B[:, 0]
    for t in range(12):
        i = np.flatnonzero(live)
        q = CELLS.index_of(x[i])
        p = policy[t, q]
        live[i[p < 0]] = False
        i, q, p = i[p >= 0], q[p >= 0], p[p >= 0]
        if not i.size:
            break
        target = f.target_of[f.first[q] + p]
        gap, h = f.targets[target] - x[i] @ f.A.T, f.half[target]
        ends = np.sort([(gap - h) / b, (gap + h) / b], axis=0)  # inputs that reach the set
        u = np.clip(gap @ b / (b @ b), np.maximum(ends[0].max(axis=1), -5),
                    np.minimum(ends[1].min(axis=1), 5))  # fmt: skip
        x[i] = x[i] @ A.T + u[:, None] * B[:, 0] + rng.normal(0, NOISE**0.5, (i.size, 2))
        stays = CELLS.contains(x[i])
        live[i[~stays]] = False
        i = i[stays]
        done = GOAL[CELLS.index_of(x[i])]
        won[i[done]], live[i[done]] = True, False
    return won.reshape(480, runs).mean(axis=1)


def drone_part():
    noise = SampledNoise(np.random.default_rng(0).normal(0, NOISE**0.5, (N, 2)))
    corners, nominal, *_ = DRONE["mass 0.75 to 1.25"]
    print("Drone, uncertain mass: guarantee to reach the goal, average over the 480 cells and")
    print("largest value outside the 120 goal cells")
    for name, options in (
        ("code", CODE), ("text", TEXT), ("ddma", DDMA),
        ("ddma, input", DDMA | {"error": "input_set"}), ("ddma, target", DDMA | {"rows": "target"})
    ):  # fmt: skip
        row = []
        for box in (corners, [nominal]):
            a, b = drone_bounds(box, nominal, noise, **options)
            v = b.lower[:-1]
            row.append(f"{v.mean():.3f} {v[~GOAL[:-1]].max():.3f}")
        print(f"  {name:13s} with uncertainty {row[0]}   without {row[1]}   "
              f"confidence {a.guarantees[0].confidence:.0%}")  # fmt: skip
    deviations = np.arange(11) / 5
    print(
        "Figs. 5, 10: start cells (%) with a simulated share of successes of at least the guarantee"
    )
    print("  deviation (1 = edge of the box)   " + " ".join(f"{d:5.1f}" for d in deviations))
    for name, (corners, nominal, edge, *printed) in DRONE.items():
        print(f"  {name}")
        for label, box, paper in zip(
            ("with uncertainty", "without"), (corners, [nominal]), printed
        ):
            print(f"    {label:17s} paper       " + " ".join(f"{v:5.1f}" for v in paper))
            for version, options in (("code", CODE), ("ddma", DDMA)):
                a, b = drone_bounds(box, nominal, noise, **options)
                share = []
                for d in deviations:
                    true = drone(*(np.array(nominal) + d * np.subtract(edge, nominal)))
                    rate = success(a, b, *true, 100, 1)
                    share.append(100 * np.mean(rate >= b.lower[:-1]))
                print(f"    {'':17s} {version:11s} " + " ".join(f"{v:5.1f}" for v in share))


# ----------------------------------------------------------------------------- one room
#: partition, half size of the target sets, printed transitions without / with uncertainty
ROOM = (
    ((15, 25), (0.2, 0.5), 84_539, 100_994),
    ((25, 35), (0.1, 0.3), 308_845, 463_173),
    ((35, 45), (0.1, 0.3), 2_103_986, 2_932_224),
    ((50, 70), (0.05, 0.15), 6_149_432, 9_520_698),
    ((70, 100), (0.05, 0.15), 51_742_285, 81_763_143),
)


def room(uncertain):
    """Temperature of a room and its radiator, time step 20 min. The radiator power is uncertain
    by 20 %, and the other rooms are between 18.5 and 23.5 degrees."""
    C, R, P, alpha2, alpha1 = 51.5203, 5.4176, 0.8, 0.025, -0.02399
    air, k1, boiler, tau = 10 / 60 * 1.204, 8.9e-4, 0.0193 * 5 / 60, 20

    def A(f):
        out = -(1 / R + f * P * alpha2 + air) / C, f * P * alpha2 / C
        return np.eye(2) + tau * np.array([out, [k1, -boiler - k1]])

    B = np.array([[tau * air / C], [0]])
    c = tau * np.array([(18 / R + alpha1) / C, boiler * 55])
    noise = np.random.default_rng(0).normal(0, 1, (N, 2)) * np.sqrt([0.002, 0.01])
    w = 5 * tau / (4 * R * C)
    system = uncertain_linear_system(
        [A(f) for f in ((0.8, 1.2) if uncertain else (1,))], [B] * (2 if uncertain else 1),
        Box([18.5, 39], [23.5, 46]), Box([15], [30]), SampledNoise(noise), c=c,
        disturbance=Box([-w, 0], [w, 0]) if uncertain else None,
    )  # fmt: skip
    return system, (A(1), B)


def room_part(cases):
    print(
        "Table 1, one room: transitions (paper; ddma's rebuild of the code), and the guarantee to"
    )
    print("stay in the comfort range for 15 steps, average and largest value over the cells")
    for uncertain in (False, True):
        system, nominal = room(uncertain)
        print("  with uncertainty" if uncertain else "  without uncertainty")
        for shape, size, *printed in cases:
            X = RectangularPartition.uniform([18.5, 39], [23.5, 46], shape)
            row = []
            for options in (CODE, DDMA | {"rows": "target", "merge": 0.02}):
                a = target_set_abstraction(system, X, size=size, nominal=nominal, **options)
                v = probability_bounds(a, 15, safe=inside(X)).lower[:-1]
                row += [a.abstract.model.n_transitions(), f"{v.mean():.2f} {v.max():.2f}"]
            print(f"    {shape[0]} x {shape[1]:3d}: {printed[uncertain]:10,d} {row[0]:10,d}   "
                  f"code {row[1]}   ddma, target {row[3]}")  # fmt: skip


# ----------------------------------------------------------------------------- anesthesia
def compartments(f10, f21, fV, minutes=1 / 3):
    """``[A B]`` of the three-compartment model with the nominal values times the factors. The
    nominal values are those that give the matrix A of the authors' code."""
    from scipy.linalg import expm

    k10, k12, k13, k21, k31, V = 0.4436 * f10, 0.114, 0.0419, 0.055 * f21, 0.0033, 16.044 * fV
    M = np.zeros((4, 4))
    M[:3] = [[-k10 - k12 - k13, k12, k13, 1 / V], [k21, -k21, 0, 0], [k31, 0, -k31, 0]]
    return expm(minutes * M)[:3]


def anesthesia_part(shapes):
    """The model of the authors' code: matrices without uncertainty, safe set
    [1, 6] x [0, 10] x [0, 10] for 20 steps. The text says 20 cells per axis, the script of the
    authors 25, 40, 40."""
    A = np.array([[0.8192, 0.03412, 0.01265], [0.01646, 0.9822, 0.0001],
                  [0.0009, 0.00002, 0.9989]])  # fmt: skip
    B = np.array([[0.01883], [0.005], [0.003]])
    noise = np.random.default_rng(0).normal(0, 1e-3**0.5, (N, 3))
    safe = Box([1, 0, 0], [6, 10, 10])
    system = uncertain_linear_system([A], [B], safe, Box([-10], [40]), SampledNoise(noise))
    print("Fig. 11, anesthesia: guarantee to stay in the safe set for 20 steps (the figure shows")
    print("values near 1 for most start cells with less than 8 in compartment 3)")
    for shape in shapes:
        X = RectangularPartition.uniform(safe.lo, safe.hi, shape)
        width = (safe.hi - safe.lo) / shape
        centres = X.cell_centers(X.all_indices())
        inner = np.all((centres > safe.lo + width) & (centres < safe.hi - width), axis=1)
        a = target_set_abstraction(system, X, targets=centres[inner], size=1.4 * width,
                                   **CODE | {"merge": 0.02})  # fmt: skip
        v = probability_bounds(a, 20, safe=inside(X)).lower[:-1]
        print(f"  {shape}: code, average {v.mean():.2f}, largest {v.max():.2f}")


def corner_part():
    """Distance of the matrices in the middle from the hull of the 8 corners: the least largest
    difference of an entry, as a share of the entry's spread over the corners."""
    from scipy.optimize import linprog

    nominal = compartments(1, 1, 1)
    code = np.array([[0.8192, 0.03412, 0.01265], [0.01646, 0.9822, 0.0001],
                     [0.0009, 0.00002, 0.9989]])  # fmt: skip
    assert np.abs(nominal[:, :3] - code).max() < 1.1e-4
    corners = np.array([compartments(*f).ravel() for f in itertools.product((0.9, 1.1), repeat=3)])
    spread = np.ptp(corners, axis=0)
    keep = spread > 1e-9
    V = ((corners - nominal.ravel())[:, keep] / spread[keep]).T
    one = np.ones((len(V), 1))
    best = linprog(np.eye(9)[8], np.block([[V, -one], [-V, -one]]), np.zeros(2 * len(V)),
                   [[1] * 8 + [0]], [1])  # fmt: skip
    print("Anesthesia: the nominal matrices are outside the hull of those at the 8 corners, by")
    print(f"{best.fun:.2%} of the spread of an entry. The input matrix of the authors' code is")
    print("(0.01883, 0.005, 0.003); the model gives "
          "(" + ", ".join(f"{v:.5f}" for v in nominal[:, 3]) + ")")  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--full", action="store_true", help="also the largest models")
    full = parser.parse_args().full
    drone_part()
    room_part(ROOM if full else ROOM[:3])
    anesthesia_part([(20, 20, 20), (25, 40, 40)] if full else [(20, 20, 20)])
    corner_part()


if __name__ == "__main__":
    main()
