"""Apaza-Perez, Girard, Combastel and Zolghadri (IEEE L-CSS 2021), Section IV: adaptive cruise
control when the speed of the car in front is estimated by an observer.

    d' = v2 - v1,   v2' = u - (f0 + f1 v2 + f2 v2^2) / M,   v1' = w (v1 kept in [12, 28])

Car 2 follows car 1; d <= 0 is its position relative to car 1. The controller reads d and v2 with
errors of at most 0.01 and never v1. An observer in continuous time estimates all three. The paper
proves a largest estimation error eps and puts a grid on the estimate (Theorem 3), with 0.5 s per
step. Goal: always d <= 0 and 10 <= v2 <= 30, and come as close as possible to "drive 20 m/s, or
1.5 s behind the car in front". H measures how far a state is from that. The least-violating
controller finds the smallest level that can be kept for ever (Girard and Eqtami 2021).

Paper: eps = (0.04, 0.06, 0.59); Figure 2, the sets at v1 = 12, 20, 28; "1.8286 (observer) is
reduced to 1.1 (state)".

Result: 1.8286 and 1.07 come out. They are the smallest levels that can be kept, which bound H on
every run; the paper calls them values of one simulation. The estimation error behind them is the
one computed from the printed matrix, (0.0449, 0.0572, 0.5978). Of the printed digits the first and
the last are cut off and the second is rounded up; the second alone gives 2.03. The box of errors
leads into itself over one step (numerical), as ddma needs it. Slips in the paper that ddma
corrects:

- (19) says d' = v1 - v2; with d <= 0 behind car 1 it must be v2 - v1 (as in Girard and Eqtami).
  The observer is right for the gap -d, so eps does not change;
- (19) divides u by M, but u is an acceleration in Table I;
- Table I limits the leader to [-1.7, 3] m/s^2; in Figure 3 it brakes with 3 and speeds up with
  1.7. 1.8286 belongs to the table; with both limits at 3 the level is the same;
- Figure 3 starts with an error of size eps in all three parts. That is outside the set in which
  the error is proven to stay.

Not reproduced: the curves of Figure 3 point by point (the noise and the choice among allowed
inputs are not printed). ddma simulates the same scenario and compares H with the proven level.

Run:  python reproductions/lcss2021_apazaperez.py
"""

import numpy as np
from common import Timer, save
from scipy.linalg import expm

from ddma.core import (
    Assumption,
    BoundedErrorEstimator,
    Box,
    build_estimate_abstraction,
    cells_inside,
)
from ddma.core.finite_model.finite import as_finite
from ddma.methods.attractivity_contracts import _Round

M, F0, F1, F2, G, TAU = 1370.0, 51.0, 1.2567, 0.4342, 9.82, 0.5
V1 = (12.0, 28.0)
X = Box([-100.0, 10.0, V1[0]], [0.0, 30.0, V1[1]])
CELLS = (50, 50, 40)  # eta is a radius: cells of 2 m, 0.4 m/s, 0.4 m/s
INPUTS = np.linspace(-0.3 * G, 0.2 * G, 11)[:, None]
TABLE, FIGURE3, BOTH = (-1.7, 3.0), (-3.0, 1.7), (-3.0, 3.0)
P = np.array([[353.23, -6.34, -18.73], [-6.34, 109.09, 0.23], [-18.73, 0.23, 1.99]])
LAMBDA, RHO = 10.95, (1.59, 2.31)
L = np.array([[-28.51, 0.96], [-3.01, -24.91], [-270.11, 3.08]])
DELTA = 0.01
STIFF = (F1 + 2 * F2 * 30.0) / M  # largest slope of the drag
ERROR_A = np.array([[0.0, -1, 1], [0, 0, 0], [0, 0, 0]]) + L @ np.eye(2, 3)


def drag(v):
    """Deceleration by friction and air."""
    return (F0 + F1 * v + F2 * v * v) / M


def own_speed(v, u, n=20):
    """Speed after TAU and the way driven (Runge-Kutta; both increase with v)."""
    h, way = TAU / n, 0.0
    for _ in range(n):
        k1 = u - drag(v)
        k2 = u - drag(v + h / 2 * k1)
        k3 = u - drag(v + h / 2 * k2)
        k4 = u - drag(v + h * k3)
        way = way + h * v + h * h / 6 * (k1 + k2 + k3)
        v = v + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return v, way


def leader(v, a):
    """Speed after TAU and the way driven, with constant acceleration a until the limit."""
    limit = V1[1] if a > 0 else V1[0]
    t = np.minimum((limit - v) / a, TAU)
    return v + a * t, v * t + a * t * t / 2 + limit * (TAU - t)


class Cars:
    """Exact successor boxes: d+ increases with d and v2 and decreases with v1. A gap above 100 m
    counts as 100 m (the first cell of the grid holds all of them)."""

    name, sources, margin = "two cars", (), 0.0

    def __init__(self, w):
        self.w = w

    def assumption(self):
        """What the boxes rest on."""
        return Assumption("disturbance_bounds", f"acceleration of car 1 in {self.w}")

    def box_image(self, lo, hi, u):
        """Boxes of the states after one period."""
        (v_lo, way_lo), (v_hi, way_hi) = own_speed(lo[:, 1], u[:, 0]), own_speed(hi[:, 1], u[:, 0])
        (l_lo, lead_lo), (l_hi, lead_hi) = leader(lo[:, 2], self.w[0]), leader(hi[:, 2], self.w[1])
        d_lo = np.where(lo[:, 0] <= X.lo[0], X.lo[0], lo[:, 0] + way_lo - lead_hi)
        d_hi = hi[:, 0] + way_hi - lead_lo
        return (
            np.stack([np.maximum(d_lo, X.lo[0]), v_lo, l_lo], 1),
            np.stack([np.maximum(d_hi, X.lo[0]), v_hi, l_hi], 1),
        )


def largest_H(lo, hi):
    """Largest H on boxes [elementary]. With the time gap t = -d / v2: below 1.5 s H is the larger
    of 1.5 - t and (v2 - 20) / 2. Above it H is (v2 - 20) / 2, or for v2 < 20 the smaller of
    (20 - v2) / 2 and t - 1.5. Each piece is monotone in t and v2."""
    d_lo = np.where(lo[:, 0] <= X.lo[0], -np.inf, lo[:, 0])
    t_lo, t_hi = -hi[:, 0] / hi[:, 1], -d_lo / lo[:, 1]
    slow = np.minimum((20 - lo[:, 1]) / 2, t_hi - 1.5)
    return np.maximum.reduce([1.5 - t_lo, (hi[:, 1] - 20) / 2, slow, np.zeros(len(lo))])


def H(d, v):
    """H at one state."""
    return float(largest_H(np.array([[d, v, 0.0]]), np.array([[d, v, 0.0]]))[0])


def paper_error():
    """(rho1 + rho2) / lambda * (P^-1)_ii, square root (Section IV)."""
    return np.sqrt(sum(RHO) / LAMBDA * np.diag(np.linalg.inv(P)))


def error_from_zero(step=1e-3, end=3.0):
    """Largest error of the observer from an error of 0, for all disturbances: the integral of
    |exp(A t) B| (numerical). The noise of v2 counts twice, so it is a little too large."""
    B = np.column_stack([-L * DELTA, [0, STIFF * DELTA, 0], [0, 0, max(map(abs, BOTH))]])
    E, Phi, total = expm(ERROR_A * step / 2), expm(ERROR_A * step), np.zeros(3)
    for _ in range(int(end / step)):
        total += np.abs(E @ B).sum(1) * step
        E = Phi @ E
    return total


def error_after_step(error):
    """Largest error one period later, from any error in the box (numerical)."""
    return np.abs(expm(ERROR_A * TAU)) @ error + error_from_zero(end=TAU)


def solve(error, w=TABLE):
    """The grid on the estimate and the smallest level of H that can be kept."""
    est = BoundedErrorEstimator(None, 3, error, within=X, why="matrix inequality (24) of the paper")
    abst = build_estimate_abstraction(Cars(w), est, X, INPUTS, CELLS)
    lo, hi, _ = abst.measurement.consistent_box(*abst.X.cell_boxes(np.arange(abst.X.n_cells)), X)
    h = np.round(largest_H(lo, hi), 9)
    model = as_finite(abst)
    R = _Round(model, model.enabled_mask, h)
    j = R.smallest(lambda k: R.stay(k).winning.any())
    safe = np.asarray(model.safety(cells_inside(abst, X)).winning)
    stay, reach = np.asarray(R.stay(j).winning), np.asarray(R.reach(j).winning)
    return {"abst": abst, "level": float(R.levels[j]), "round": R, "j": j,
            "safe": safe, "stay": stay, "reach": reach}  # fmt: skip


def borders(r):
    """Numbers to compare with Figure 2, per slice v1 = 12, 20, 28."""
    stay, safe = r["stay"].reshape(CELLS), r["safe"].reshape(CELLS)
    out = []
    for k in (0, 19, 39):
        rows = np.flatnonzero(stay[2, :, k])
        far = (10 + 0.4 * rows[0], 10.4 + 0.4 * rows[-1])
        out.append((*far, -100 + 2.0 * safe[:, -1, k].sum(), 10 + 0.4 * safe[-1, :, k].sum()))
    return out


def simulate(r, error, h=0.005, seed=0):
    """The scenario of Figure 3 with the observer (21): constant speed for 25 s, then full braking,
    from 75 s on full acceleration. The state starts ``error`` away from the estimate, as in the
    paper. Returns H at every step, the largest estimation errors and the first step in the kept
    set."""
    abst, R = r["abst"], r["round"]
    allowed, _ = R.controller(r["j"], r["reach"])
    rng = np.random.default_rng(seed)
    z = np.array([50.0, 25.0, 20.0])  # the gap -d, v2, v1
    x = z + error * [-1, 1, 1]
    hs, off, inside = [], np.zeros(3), []
    for k in range(200):
        seen = np.clip([-z[0], z[1], z[2]], X.lo, X.hi)
        q = abst.relation.witness.reading_cell(seen)
        choice = np.flatnonzero(allowed[q])
        u = INPUTS[choice[np.argmin(np.abs(INPUTS[choice, 0]))], 0]
        hs.append(H(-x[0], x[1]))
        inside.append(bool(r["stay"][q]))
        t = k * TAU
        a = 0.0 if t < 25 else (FIGURE3[0] if t < 75 else FIGURE3[1])
        for _ in range(round(TAU / h)):
            y = x[:2] + rng.uniform(-DELTA, DELTA, 2)
            push = a if (a > 0 and x[2] < V1[1]) or (a < 0 and x[2] > V1[0]) else 0.0
            dx = np.array([x[2] - x[1], u - drag(x[1]), push])
            dz = np.array([z[2] - z[1], u - drag(y[1]), 0.0]) + L @ (z[:2] - y)
            x, z = x + h * dx, z + h * dz
            x[2] = np.clip(x[2], *V1)
            off = np.maximum(off, np.abs(z - x))
    return np.array(hs), off, int(np.argmax(inside))


def main():
    out = {}
    eps, zero = paper_error(), error_from_zero()
    print(
        "Apaza-Perez, Girard, Combastel, Zolghadri 2021, Sec. IV: cruise control with an observer"
    )
    print(f"  largest estimation error, printed matrix: {np.round(eps, 4).tolist()} "
          "(paper: 0.04, 0.06, 0.59)")  # fmt: skip
    print(f"  from a start error of 0, same observer:   {np.round(zero, 3).tolist()}")
    later = np.round(error_after_step(eps), 3).tolist()
    print(f"  from any error in the box, one step later: {later}")
    signs = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]) * eps
    start = float(np.einsum("ij,jk,ik->i", signs, P, signs).min())
    print(f"  start error eps in Figure 3: e'Pe is at least {start:.2f}, proven to stay below "
          f"{sum(RHO) / LAMBDA:.3f} only from below it")  # fmt: skip
    cases = {
        "observer": (eps, TABLE),
        "state read exactly": (np.zeros(3), TABLE),
        "observer, eps as printed": (np.array([0.04, 0.06, 0.59]), TABLE),
        "observer, leader within 3 both ways": (eps, BOTH),
        "observer, error from 0": (zero, BOTH),
    }
    paper = {"observer": " (paper: 1.8286)", "state read exactly": " (paper: 1.1)"}
    runs = {}
    for name, (e, w) in cases.items():
        runs[name] = r = solve(e, w)
        print(f"  {name}: smallest level kept {r['level']:.4f}{paper.get(name, '')}, "
              f"{100 * r['safe'].mean():.1f} % of the cells safe")  # fmt: skip
        out[name] = {"level": r["level"], "safe": float(r["safe"].mean())}
    r = runs["observer"]
    print("  Figure 2 (observer); read from the figure: 16.2 to 23.4 far away; "
          "at 30 m/s d < -85, -79, -61; at d = 0 v2 < 12.2, 15, 20")  # fmt: skip
    for v, b in zip((12, 20, 28), borders(r)):
        print(f"    v1 = {v}: kept at a distance {b[0]:.1f} to {b[1]:.1f} m/s; "
              f"safe at 30 m/s for d < {b[2]:.0f}, at d = 0 for v2 < {b[3]:.1f}")  # fmt: skip
    print(f"    every safe cell reaches the kept set: {np.array_equal(r['safe'], r['reach'])}")
    both = runs["observer, leader within 3 both ways"]
    hs, off, k = simulate(both, eps)
    print(f"  Figure 3 scenario: in the kept set after {k} steps, then H <= "
          f"{hs[k:].max():.2f} (proven {both['level']:.2f}); estimation errors up to "
          f"{np.round(off, 2).tolist()}")  # fmt: skip
    out["figure2"] = borders(r)
    out["simulation"] = {"steps": k, "H": float(hs[k:].max()), "errors": off.tolist()}
    return out


if __name__ == "__main__":
    with Timer() as t:
        out = main()
    save("lcss2021_apazaperez", {**out, "seconds": t.dt})
