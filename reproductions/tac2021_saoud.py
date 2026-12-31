"""Saoud, Girard and Fribourg (IEEE TAC 66(3), 2021), Section V: four rooms (Table II) and 20
vehicles on a circular road (Figs. 7 and 8). Read as HAL hal-02132070v2.

**Four rooms in a ring**, in continuous time,
    dT_i/dt = alpha (T_{i+1} + T_{i-1} - 2 T_i) + beta (T_e - T_i) + gamma (T_h - T_i) u_i
with alpha = 0.45, beta = 0.045, gamma = 0.09, T_e = -1, T_h = 50, u_i in [0, 0.6]; goals
[17, 22], [19, 22], [19, 23], [19, 24]; sampling 1 s, 5 cells per axis, 3 inputs, epsilon = 0.1.
Every controller assumes that the other rooms are in their goals (one pass). Three controllers:
C sees all rooms and controls all, PD sees its two neighbours, TD sees only its own room.

**Vehicles**: distance d' = w - v to the vehicle in front (speed w), M v' = F - f0 - f1 v - f2 v^2
(v never below 0). Goal: d >= 10 m and 0 <= v <= 15 m/s; every controller sees w.

The game on the cells is ddma's; the bounds of one period use that the models are monotone
(integration errors are not bounded). ddma's own search (:mod:`ddma.methods.promise_search`) is run
on the rooms too, with the neighbours held during one step, as a network in discrete time does.

Run:  python reproductions/tac2021_saoud.py [--no-plot]
"""

import itertools
import sys

import numpy as np
from common import RESULTS, Timer, save
from scipy.linalg import expm

from ddma.core import Box, DiscreteTimeSystem, LinearCoupling, interconnect
from ddma.core.finite_model.finite import IndexBoxTransitions
from ddma.methods.promise_search import find_promises, one_pass

A, B, G, TE, TH = 0.45, 0.045, 0.09, -1.0, 50.0
GOALS = np.array([[17, 22], [19, 22], [19, 23], [19, 24]], float)
HEAT, CELLS, EPS = (0.0, 0.3, 0.6), 5, 0.1
TIMES = np.linspace(0, 1, 51)
EDGES = [np.linspace(lo, hi, CELLS + 1) for lo, hi in GOALS]
TOL = 1e-9


# ------------------------------------------------------------------------------ the four rooms


def flow(M, c, x):
    """The solution of x' = M x + c at all TIMES, from the rows of ``x``."""
    k = len(c)
    big = np.zeros((k + 1, k + 1))
    big[:k, :k], big[:k, k] = M, c
    return np.stack([x @ E[:k, :k].T + E[:k, k] for E in (expm(big * t) for t in TIMES)], 1)


def cells_of(rooms):
    q = np.array(list(np.ndindex(*(CELLS,) * len(rooms))))
    lo = np.stack([EDGES[r][q[:, k]] for k, r in enumerate(rooms)], 1)
    return lo, np.stack([EDGES[r][q[:, k] + 1] for k, r in enumerate(rooms)], 1)


def indices(lo, hi, rooms):
    first = [np.searchsorted(EDGES[r], lo[:, k] + TOL, "right") - 1 for k, r in enumerate(rooms)]
    last = [np.searchsorted(EDGES[r], hi[:, k] - TOL, "left") - 1 for k, r in enumerate(rooms)]
    first, last = (np.clip(np.stack(v, 1), 0, CELLS - 1) for v in (first, last))
    return first, np.maximum(first, last)


def controllable(view, kind, least=0.0):
    """The cells from which one controller keeps its contract. ``view`` lists the rooms in the
    state of its model, its own room first; for C all rooms are its own. ``least``: the lowest
    heating that the controller expects of its neighbours."""
    own = list(view) if kind == "C" else view[:1]
    outside = {r: [n for n in ((r - 1) % 4, (r + 1) % 4) if n not in view] for r in view}
    lo, hi = cells_of(view)
    ok, sink, first, last = [], np.zeros(len(lo), bool), [], []
    for u in itertools.product(HEAT, repeat=len(own)):
        ends = []
        for x, k, other in ((lo, 0, least), (hi, 1, 0.6)):  # the other heaters: lowest, highest
            heat = [*u, *[other] * (len(view) - len(own))]
            M = np.array([[A * ((r - s) % 4 in (1, 3)) for s in view] for r in view])
            M -= np.diag([2 * A + B + G * h for h in heat])
            far = [sum(GOALS[n, k] + (2 * k - 1) * EPS for n in outside[r]) for r in view]
            c = np.array([B * TE + G * TH * h + A * f for h, f in zip(heat, far)])
            ends.append(flow(M, c, x))
        low, high = ends
        inside = np.ones(low.shape[:2], bool)
        for k in range(len(own)):
            inside &= low[..., k] >= GOALS[view[k], 0] - TOL
            inside &= high[..., k] <= GOALS[view[k], 1] + TOL
        inside = np.logical_and.accumulate(inside, axis=1)
        gone = np.zeros_like(inside)  # a neighbour has surely left its goal: nothing is owed
        for k in range(len(own), len(view)):
            gone |= (low[..., k] > GOALS[view[k], 1] + EPS) | (
                high[..., k] < GOALS[view[k], 0] - EPS
            )
        sink |= np.any(gone & inside, axis=1)
        a, b = indices(low[:, -1], high[:, -1], view)
        ok.append(inside[:, -1])
        first.append(a)
        last.append(b)
    T = IndexBoxTransitions(
        (CELLS,) * len(view), np.stack(ok, 1), np.stack(first, 1), np.stack(last, 1)
    )
    W = T.safety(np.ones(len(lo), bool), fixed=sink).winning
    return np.asarray(W).reshape((CELLS,) * len(view))


def table_ii(least=0.0):
    C = controllable([0, 1, 2, 3], "C")
    PD = [controllable([i, (i - 1) % 4, (i + 1) % 4], "PD", least) for i in range(4)]
    TD = [controllable([i], "TD") for i in range(4)]
    q = np.moveaxis(np.indices(C.shape), 0, -1)
    pd, td = np.ones(C.shape, bool), np.ones(C.shape, bool)
    for i in range(4):
        pd &= PD[i][q[..., i], q[..., (i - 1) % 4], q[..., (i + 1) % 4]]
        td &= TD[i][q[..., i]]
    return C, PD, TD, pd, td


class HeldRoom(DiscreteTimeSystem):
    """A room whose neighbours (received: the sum, or both temperatures) are held for a step."""

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        """Exact bounds for one input value."""
        W = self.disturbance.support.box_hull()
        return self.dynamics(x_lo, u_lo, W.lo), self.dynamics(x_hi, u_lo, W.hi)


def held_rooms():
    def dynamics(x, u, w):
        rate = 2 * A + B + G * u
        rest = (A * np.sum(w, axis=-1, keepdims=True) + B * TE + G * TH * u) / rate
        return rest + (x - rest) * np.exp(-rate)

    F = np.zeros((8, 4))
    parts = []
    for i in range(4):
        near = [(i - 1) % 4, (i + 1) % 4]
        F[2 * i, near[0]] = F[2 * i + 1, near[1]] = 1
        parts.append(
            HeldRoom(
                dynamics=dynamics,
                state_space=Box([15.0], [26.0]),
                input_space=Box([0.0], [0.6]),
                disturbance=Box([15.0] * 2, [26.0] * 2),
                n_w=2,
            )
        )
    names = [f"room {i + 1}" for i in range(4)]
    return interconnect(parts, names=names, reads="state", disturbance_coupling=LinearCoupling(F))


# -------------------------------------------------------------------------------- the vehicles

M, F0, F1, F2, FMIN, FMAX, DMIN, VMAX = 1370.0, 51.0709, 0.3494, 0.4161, -4031.9, 2687.9, 10.0, 15.0
FORCES = np.linspace(FMIN, FMAX, 10)
D_EDGES, V_EDGES, W_EDGES = (
    np.linspace(DMIN, 70, 11),
    np.linspace(0, 15, 21),
    np.linspace(0, 15, 11),
)
SUB = 40  # steps of the integration per period


def speed(v, F, h):
    """One small step of the speed (midpoint rule), never below 0."""

    def rate(v):
        return (F - F0 - F1 * v - F2 * v * v) / M

    return np.maximum(v + h * rate(np.maximum(v + 0.5 * h * rate(v), 0)), 0.0)


def low_high(edges):
    """The flat cell {0} and then the cells of the grid."""
    return np.r_[0.0, edges[:-1]], np.r_[0.0, edges[1:]]


def index(edges, x, top):
    """0 for the value 0, else 1 + the number of the cell (the lower one on an edge if ``top``)."""
    if top:
        k = np.searchsorted(edges, x - TOL, "left")
    else:
        k = np.searchsorted(edges, x + TOL, "right")
    return np.where(x <= 0, 0, np.clip(k, 1, len(edges) - 1))


def vehicle_controller(tau):
    """The largest safety controller for the sampling period ``tau``: ``allowed[d, v, w, F]``."""
    d_lo, d_hi = D_EDGES.copy(), np.r_[D_EDGES[1:], np.inf]
    (v_lo, v_hi), (w_lo, w_hi) = low_high(V_EDGES), low_high(W_EDGES)
    shape = (len(d_lo), len(v_lo), len(w_lo))
    q = np.array(list(np.ndindex(*shape)))
    ok, first, last = [], [], []
    for F in FORCES:
        h = tau / SUB
        dl, dh = d_lo[q[:, 0]].copy(), d_hi[q[:, 0]].copy()
        vl, vh = v_lo[q[:, 1]].copy(), v_hi[q[:, 1]].copy()
        wl, wh = w_lo[q[:, 2]].copy(), w_hi[q[:, 2]].copy()
        good = np.ones(len(q), bool)
        for _ in range(SUB):
            nvl, nvh = speed(vl, F, h), speed(vh, F, h)
            nwl, nwh = speed(wl, FMIN, h), np.minimum(speed(wh, FMAX, h), VMAX)
            dl += 0.5 * h * (wl + nwl - vh - nvh)
            dh += 0.5 * h * (wh + nwh - vl - nvl)
            vl, vh, wl, wh = nvl, nvh, nwl, nwh
            good &= (dl >= DMIN - TOL) & (vh <= VMAX + TOL)
        a = [np.clip(np.searchsorted(D_EDGES, dl + TOL, "right") - 1, 0, 10)]
        b = [np.clip(np.searchsorted(D_EDGES, dh - TOL, "left") - 1, 0, 10)]
        a += [index(V_EDGES, vl, False), index(W_EDGES, wl, False)]
        b += [index(V_EDGES, vh, True), index(W_EDGES, wh, True)]
        ok.append(good)
        first.append(np.stack(a, 1))
        last.append(np.maximum(np.stack(b, 1), first[-1]))
    T = IndexBoxTransitions(shape, np.stack(ok, 1), np.stack(first, 1), np.stack(last, 1))
    r = T.safety(np.ones(len(q), bool))
    return np.asarray(r.allowed).reshape(*shape, len(FORCES))


def force(allowed, d, v, w):
    """The largest allowed force ("the vehicles drive as fast as possible")."""
    k = min(int(np.searchsorted(D_EDGES, d, "right")) - 1, 10)
    row = allowed[k, int(index(V_EDGES, v, True)), int(index(W_EDGES, w, True))]
    if not row.any():
        raise RuntimeError("left the winning set")
    return FORCES[np.flatnonzero(row)[-1]]


def drive(periods, seconds=300.0, h=0.01, seed=0):
    """20 vehicles in a ring, vehicle i sampled with periods[i]. Start: 5 m/s, distances between
    30 m and 70 m (the paper does not print its start)."""
    made = {}
    C = [made.setdefault(p, vehicle_controller(p)) for p in periods]
    n, rng = len(periods), np.random.default_rng(seed)
    d, v, F = rng.uniform(30, 70, n), np.full(n, 5.0), np.zeros(n)
    due, D, V = np.zeros(n), [], []
    for k in range(int(round(seconds / h))):
        w = np.roll(v, 1)
        for i in np.flatnonzero(due <= k * h + 1e-9):
            F[i] = force(C[i], d[i], v[i], w[i])
            due[i] += periods[i]
        new = speed(v, F, h)
        d = d + 0.5 * h * (np.roll(v + new, 1) - v - new)
        v = new
        D.append(d)
        V.append(v)
    return np.array(D), np.array(V), {p: c.any(axis=-1).mean() for p, c in made.items()}


# ------------------------------------------------------------------------------------- report


def main(plot=True):
    with Timer() as t:
        C, PD, TD, pd, td = table_ii()
    print(f"Table II, four rooms: controllable cells ({t.dt:.1f}s)")
    print(f"  C : {100 * C.mean():5.1f}%   paper 99%")
    each = ", ".join(f"{100 * p.mean():.1f}" for p in PD)
    print(f"  PD: {100 * pd.mean():5.1f}%   paper 98%   (single rooms: {each})")
    for least in (0.1, 0.2):
        share = 100 * table_ii(least)[3].mean()
        print(f"      if the neighbours always heat at least {least}: {share:.1f}%")
    each = ", ".join(f"{100 * p.mean():.1f}" for p in TD)
    print(f"  TD: {100 * td.mean():5.1f}%   paper  0%   (single rooms: {each})")

    net, goals = held_rooms(), [Box([lo], [hi]) for lo, hi in GOALS]
    heat = [np.linspace(0, 0.6, 13)[:, None]] * 4
    print("ddma, every room sees only itself, neighbours held for a step, 50 cells, 13 inputs:")
    r = one_pass(net, goals, heat, cells=50)
    won = ", ".join(f"{100 * c.winning.mean():.0f}" for c in r.controllers)
    print(f"  one pass: found {r.found}; good start cells per room in %: {won}")
    r = find_promises(net, goals, heat, cells=50, sizes=40)
    print(f"  search over the sizes: found and proven {r.found}; {r.reason}")
    if r.found:
        for nm, P, s in zip(net.names, r.promises, r.shares):
            print(f"    {nm}: [{P.lo[0]:.3f}, {P.hi[0]:.3f}], share {s:.3f}")

    runs = {}
    for name, periods in (
        ("period 2 s", [2.0] * 20),
        (
            "periods 1.9 to 5.8 s",
            [*np.linspace(1.9, 2.02, 7), *np.linspace(3.4, 3.52, 7), *np.linspace(5.7, 5.8, 6)],
        ),
    ):
        with Timer() as t:
            D, V, won = drive([float(p) for p in periods])
        runs[name] = D, V
        end, last = D[-3000:].mean(axis=0), V[-3000:].mean()
        share = [100 * f(won.values()) for f in (min, max)]
        print(f"20 vehicles, {name} ({t.dt:.0f}s):")
        print(f"  controllable cells: {share[0]:.1f}% to {share[1]:.1f}%")
        print(f"  distances {D.min():.1f} to {D.max():.1f} m (at least 10 wanted)")
        print(f"  speeds {V.min():.2f} to {V.max():.2f} m/s (0 to 15 wanted)")
        print(f"  last 30 s: distances {end.min():.1f} to {end.max():.1f} m, mean {last:.2f} m/s")
    save("tac2021_saoud", {"C": C.mean(), "PD": pd.mean(), "TD": td.mean()})
    if plot:
        figure(runs)


def figure(runs):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(10, 6), layout="constrained", sharex=True)
    for j, (name, (D, V)) in enumerate(runs.items()):
        t = 0.01 * np.arange(len(D))
        ax[0, j].plot(t[::20], D[::20], lw=0.7)
        ax[0, j].axhline(10, color="r")
        ax[0, j].set(title=name, ylabel="distance [m]")
        ax[1, j].plot(t[::20], V[::20], lw=0.7)
        ax[1, j].set(xlabel="time [s]", ylabel="speed [m/s]")
    fig.savefig(RESULTS / "tac2021_saoud_vehicles.png", dpi=120)


if __name__ == "__main__":
    main(plot="--no-plot" not in sys.argv)
