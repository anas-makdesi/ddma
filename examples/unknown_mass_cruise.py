"""Cruise control with an unknown but fixed mass (core requirement 8, CR-4).

The follower car of the TAC 2024 cruise-control example (Makdesi, Girard, Fribourg 2024,
Sec. V-B, eq. (38) and the values after it: drag f0 + f1 v + f2 v^2, T0 = 0.7 s), driven
by a force F as in [makdesi2026synthesis] eq. (14), so the mass m matters:

    d+ = d + (v - v_l) T0,   v+ = v + T0 (F - f0 - f1 v - f2 v^2) / m,
    v_l+ = min(max(v_l + w T0, 5), 25),

with the state box X = [-50, -5] x [0, 30] x [5, 25] of Sec. V-B, the leader's acceleration
w in [-2, 2] m/s^2 a disturbance that changes every step, the leader's speed held in
[5, 25] (the assumption of contract (39), made true here by saturation), and 7 force
levels F = 1370 a, a in {-3, -2, ..., 3} m/s^2 (the acceleration range of eq. (38) at the
paper's mass 1370 kg). The mass is unknown but fixed: m in [1000, 1400] kg. This variant
(force input, saturated leader, the mass range) is ddma's own illustration, not a published
example.

Task: keep the state in X for ever (safety), on a grid of 90 x 90 x 30 cells. The script
compares the cells from which a controller is guaranteed to win:

(a) the mass treated as a disturbance on [1000, 1400] (it may change every step);
(b) one result per mass range of 100 kg (the mass is known when the drive starts);
(c) the mass range shrunk from 200 exact transitions of a car of 1250 kg by set
    membership (with a residual margin of 0.01), then (a) on the shrunk range;
and the exactly known mass 1250 kg for reference.

Run:  python examples/unknown_mass_cruise.py
"""

import sys

import numpy as np

from ddma.core import Box, ParametricSystem, UnknownConstants, consistent_constants, for_each_piece
from ddma.core.geometry.sets import widen
from ddma.methods.mixed_monotone import safety_controller
from ddma.methods.symbolic import build_box_abstraction

T0, F0, F1, F2 = 0.7, 51.0, 1.2567, 0.4342
X = Box([-50.0, 0.0, 5.0], [-5.0, 30.0, 25.0])
FORCES = 1370.0 * np.arange(-3.0, 4.0)[:, None]
U = Box([FORCES.min()], [FORCES.max()])
W = Box([-2.0], [2.0])
MASSES = Box([1000.0], [1400.0])
M_TRUE = 1250.0
MARGIN = 1e-12  # against rounding, on every box image


def drag(v):
    """Drag force f0 + f1 v + f2 v^2 of eq. (38)."""
    return F0 + F1 * v + F2 * v**2


def dynamics(x, u, w, m):
    """One step for rows x (k, 3), u (k, 1), w (k, 1), m (k, 1)."""
    d, v, vl = x[:, 0], x[:, 1], x[:, 2]
    return np.stack(
        [
            d + (v - vl) * T0,
            v + T0 * (u[:, 0] - drag(v)) / m[:, 0],
            np.clip(vl + w[:, 0] * T0, 5.0, 25.0),
        ],
        1,
    )


def family() -> ParametricSystem:
    """The cars of every mass in [1000, 1400] kg."""
    return ParametricSystem(
        dynamics,
        X,
        U,
        constants=UnknownConstants(MASSES, names=("m",)),
        disturbance=W,
        state_names=("d", "v", "v_l"),
        input_names=("F",),
        disturbance_names=("w",),
        name="cruise with unknown mass",
    )


def box_image(system):
    """Boxes holding every successor of a cell, for every w and m of ``system``'s
    disturbance box (w, m). d+ is increasing in d and v and decreasing in v_l; v_l+ is
    increasing in v_l and w; v+ is increasing in v on [0, 30] (1 - T0 drag'(v) / m > 0.98
    for m >= 1000, which every range used here satisfies) and affine in 1/m, so its range
    over a cell is reached at the ends of v and of 1/m
    [elementary]."""
    D = system.disturbance.support
    w_lo, w_hi = D.lo[0], D.hi[0]
    inv = (1.0 / D.hi[1], 1.0 / D.lo[1])

    def image(lo, hi, u):
        F = u[:, 0]
        d_lo = lo[:, 0] + (lo[:, 1] - hi[:, 2]) * T0
        d_hi = hi[:, 0] + (hi[:, 1] - lo[:, 2]) * T0
        lo_v = [lo[:, 1] + T0 * (F - drag(lo[:, 1])) * g for g in inv]
        hi_v = [hi[:, 1] + T0 * (F - drag(hi[:, 1])) * g for g in inv]
        l_lo = np.clip(lo[:, 2] + w_lo * T0, 5.0, 25.0)
        l_hi = np.clip(hi[:, 2] + w_hi * T0, 5.0, 25.0)
        ylo = np.stack([d_lo, np.minimum(*lo_v), l_lo], 1)
        yhi = np.stack([d_hi, np.maximum(*hi_v), l_hi], 1)
        return widen(ylo, yhi, MARGIN)

    return image


def solve(system, cells=(90, 90, 30)):
    """The maximal safety controller for the state box X on a grid of ``cells``."""
    abst = build_box_abstraction(
        box_image(system),
        X,
        FORCES,
        cells,
        margin=MARGIN,
        how="interval image of the follower over the cell and the disturbance box",
        system=system,
        method_name="example.unknown_mass_cruise",
    )
    return safety_controller(abst, X.lo, X.hi)


def shrink_from_data(n=200, seed=0):
    """Set membership (use (c)): the masses consistent with ``n`` transitions of the car of
    1250 kg. The data are exact; the residual box adds a margin of 0.01 to every row (the
    leader's acceleration is not measured: its effect on v_l+ is a residual in
    [-2 T0, 2 T0]). Real readings rounded to 0.01 would need a wider box (about 0.0101 on
    the speed row, more if the gap is read too)."""
    data = family().sample_transitions(np.random.default_rng(seed), n, [M_TRUE])

    def offset(x, u):
        return np.stack([x[:, 0] + (x[:, 1] - x[:, 2]) * T0, x[:, 1], x[:, 2]], 1)

    def gain(x, u):  # lambda = 1/m enters v+ as T0 (F - drag(v)) lambda
        g = np.zeros((len(x), 3, 1))
        g[:, 1, 0] = T0 * (u[:, 0] - drag(x[:, 1]))
        return g

    tol = 0.01
    residual = Box([-tol, -tol, W.lo[0] * T0 - tol], [tol, tol, W.hi[0] * T0 + tol])
    inverse = Box([1.0 / MASSES.hi[0]], [1.0 / MASSES.lo[0]])
    found = consistent_constants(data, offset, gain, residual, inverse)
    if found.empty:
        raise ValueError("no mass fits the data: the model or the residual bound is wrong")
    return Box([1.0 / found.box.hi[0]], [1.0 / found.box.lo[0]]), found


def run(cells=(90, 90, 30)):
    """The winning cell counts of (a), (b), (c) and of the known mass."""
    fam = family()
    out = {"cells": int(np.prod(cells))}
    out["a"] = int(solve(fam.as_disturbance(), cells).domain.sum())
    pieces = for_each_piece(fam, 4, lambda s: solve(s, cells))
    out["b"] = [int(c.domain.sum()) for c in pieces.results]
    out["b_scopes"] = [g.constant_scope.describe() for g in pieces.guarantees]
    m_range, found = shrink_from_data()
    out["c_range"] = (float(m_range.lo[0]), float(m_range.hi[0]))
    shrunk = for_each_piece(
        fam,
        m_range,
        lambda s: solve(s, cells),
        basis=found.guarantee,
        note="range in m from the set of 1/m consistent with the data (m = 1 / (1/m))",
    )
    out["c"] = int(shrunk.results[0].domain.sum())
    out["known"] = int(solve(fam.as_disturbance(Box([M_TRUE], [M_TRUE])), cells).domain.sum())
    return out


def main():
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    r = run((k, k, max(k // 3, 2)))
    print(f"winning cells out of {r['cells']}:")
    print(f"  (a) mass as a disturbance on [1000, 1400] kg: {r['a']}")
    for n, s in zip(r["b"], r["b_scopes"]):
        print(f"  (b) {s}: {n}")
    lo, hi = r["c_range"]
    print(
        f"  (c) range from 200 exact transitions of a 1250 kg car: [{lo:.1f}, {hi:.1f}] kg,", r["c"]
    )
    print(f"  mass known exactly (1250 kg): {r['known']}")


if __name__ == "__main__":
    main()
