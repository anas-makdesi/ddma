"""Apaza-Perez and Girard (IEEE CDC 2021), Section V and Figure 1: four rooms, two parts.

    T_i' = alpha (T_j + T_k - 2 T_i) + beta (T_e - T_i) + gamma u_i (T_h,i - T_i)
    alpha = 1/20, beta = 1/200, gamma = 1/100, T_e = 10, T_h = (50, 80, 70, 100), one step = 5 min

Part 1 holds the rooms 1 and 2, part 2 the rooms 3 and 4 (a ring 1-2-3-4: room 1 also touches
room 4, room 2 touches room 3). All temperatures must stay in [16, 24]; the goal is to bring them
into [19, 21] and keep them there. Grid: 100 cells per room and 5 inputs per heater.

Paper: the algorithm stops after 6 rounds with the attractor inside the target; Figure 1 shows the
nested attractors and a run from x1 = (16, 23), x2 = (16.5, 22.5). The paper prints no sizes; the
numbers "Fig. 1" below are read from its axes (about +-0.05).

Result: with the two parts of the paper ddma needs only 3 rounds and wins more start states. The
sets of Figure 1 come out, all seven and the basin, when **every room is a part of its own**, so
that also the other room of the same part is only known to be in its current attractor. The last
set of the figure is smaller than the target allows; it comes out when the distance is measured to
20 degrees instead of to [19, 21]. The paper says neither; it takes its abstractions from Meyer,
Girard and Witrant 2018, and asks for a distance that is zero in all of [19, 21].

ddma holds the temperatures of the other parts constant during one step, as a discrete-time network
does. The model (12) of the paper is in continuous time; the last block simulates it too.

ddma adds the promises with a time limit, "in the k-th attractor from step T_k on", and checks them.

Run:  python reproductions/cdc2021_apazaperez.py [--no-plot]
"""

import sys

import numpy as np
from common import RESULTS, Timer, save
from scipy.linalg import expm

from ddma.core import (
    Box,
    DiscreteTimeSystem,
    LinearCoupling,
    check_contracts,
    falsify_contracts,
    interconnect,
)
from ddma.methods.attractivity_contracts import attractivity_contracts

ALPHA, BETA, GAMMA, TE, STEP = 1 / 20, 1 / 200, 1 / 100, 10.0, 5.0
HEAT = np.array([50.0, 80.0, 70.0, 100.0])
TOUCH = np.array([[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]], float)
AXIS = np.linspace(0, 1, 5)
FIG1 = [(16.64, 23.36), (17.12, 22.9), (17.6, 22.4), (18.0, 22.0), (18.4, 21.6), (18.8, 21.2)]
FIG1 += [(19.17, 20.85)]
TWO_PARTS, ONE_ROOM_EACH = [[0, 1], [2, 3]], [[0], [1], [2], [3]]


def one_step(rooms, u):
    """x+ = P x + Q w + r: the exact solution over one step for ``rooms`` under the constant input
    ``u``, with the total temperature w of the touching rooms outside held constant."""
    n = len(rooms)
    M = ALPHA * TOUCH[np.ix_(rooms, rooms)] - np.diag(2 * ALPHA + BETA + GAMMA * np.asarray(u))
    big = np.zeros((2 * n + 1, 2 * n + 1))
    big[:n, :n], big[:n, n : 2 * n] = M, ALPHA * np.eye(n)
    big[:n, -1] = BETA * TE + GAMMA * u * HEAT[rooms]
    E = expm(STEP * big)
    return E[:n, :n], E[:n, n : 2 * n], E[:n, -1]


class Rooms(DiscreteTimeSystem):
    """Some rooms as one part; a step is increasing in the own and in the received temperatures."""

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        """Exact bounds for one input value (P and Q have no negative entry)."""
        if not np.array_equal(u_lo, u_hi):
            raise ValueError("one input value at a time")
        W = self.disturbance.support.box_hull()
        return self.dynamics(x_lo, u_lo, W.lo), self.dynamics(x_hi, u_lo, W.hi)


def heater_inputs(n):
    return np.stack(np.meshgrid(*[AXIS] * n, indexing="ij"), -1).reshape(-1, n)


def part(rooms) -> Rooms:
    n = len(rooms)
    table = {tuple(u): one_step(rooms, u) for u in heater_inputs(n)}
    outside = TOUCH.sum(1)[rooms] - TOUCH[np.ix_(rooms, rooms)].sum(1)

    def dynamics(x, u, w):
        x = np.atleast_2d(x)
        u, w = (np.broadcast_to(np.atleast_2d(v), x.shape) for v in (u, w))
        out = np.empty_like(x, dtype=float)
        for v in np.unique(u, axis=0):
            P, Q, r = table[tuple(v)]
            at = np.all(u == v, axis=1)
            out[at] = x[at] @ P.T + w[at] @ Q.T + r
        return out

    return Rooms(
        dynamics=dynamics,
        state_space=Box([16.0] * n, [24.0] * n),
        input_space=Box([0.0] * n, [1.0] * n),
        disturbance=Box(16 * outside, 24 * outside),
        n_w=n,
        name="rooms " + ", ".join(str(i + 1) for i in rooms),
    )


def coupling(groups) -> LinearCoupling:
    """Every room receives the sum of the temperatures of the touching rooms outside its part."""
    F = TOUCH.copy()
    for g in groups:
        F[np.ix_(g, g)] = 0
    return LinearCoupling(F)


def building(groups):
    parts = [part(g) for g in groups]
    names = [p.name for p in parts]
    return interconnect(parts, names=names, disturbance_coupling=coupling(groups), reads="state")


def true_step(x, u):
    """The model (12) of the paper over one step: all four rooms move together."""
    P, _, r = one_step([0, 1, 2, 3], u)
    return P @ x + r


def solve(groups, cells, middle=False):
    boxes = [Box([19.0] * len(g), [21.0] * len(g)) for g in groups]
    aims = [Box([20.0] * len(g), [20.0] * len(g)) for g in groups] if middle else None
    inputs = [heater_inputs(len(g)) for g in groups]
    return attractivity_contracts(building(groups), boxes, [cells] * len(groups), inputs, aims=aims)


def report(r, groups, compare=False):
    print(f"  rounds after round 0: {r.rounds} (paper: 6); {r.reason}; promises proven: {r.found}")
    hull = [c.grid.cell_boxes(np.flatnonzero(b)) for c, b in zip(r.controllers, r.basins)]
    share = np.prod([b.mean() for b in r.basins])
    top = ", ".join(f"{h.max():.2f}" for _, h in hull)
    print(f"  basin: {100 * share:.1f}% of all start states, up to {top} per part")
    print("  round  from step  attractors (every room of the part)" + "   Fig. 1" * compare)
    for k in range(len(r.attractors)):
        b = [r.attractor_box(i, k) for i in range(len(groups))]
        txt = " ".join(f"[{c.lo.min():.2f}, {c.hi.max():.2f}]" for c in b)
        fig = f"   [{FIG1[k][0]:.2f}, {FIG1[k][1]:.2f}]" if compare and k < len(FIG1) else ""
        print(f"  {k:5d}  {r.steps[k]:9d}  {txt}{fig}")


def run(r, groups, step, x):
    xs, us = [], []
    for _ in range(41):
        u = np.concatenate([c.act((0, 0), x[g])[0] for c, g in zip(r.controllers, groups)])
        xs.append(x)
        us.append(u)
        x = step(x, u)
    return np.array(xs), np.array(us)


def main(cells=100, plot=True):
    x0 = np.array([16.0, 23.0, 16.5, 22.5])
    with Timer() as t:
        r = solve(TWO_PARTS, cells)
    print(f"two parts, as in the paper ({t.dt:.1f}s; paper: 45 s)")
    report(r, TWO_PARTS)
    with Timer() as t:
        single = solve(ONE_ROOM_EACH, cells, middle=True)
    print(f"every room a part of its own, distance measured to 20 ({t.dt:.1f}s)")
    report(single, ONE_ROOM_EACH, compare=True)

    print("network check of the promises, from the start of Fig. 1:")
    for res, groups in ((r, TWO_PARTS), (single, ONE_ROOM_EACH)):
        loops = res.closed_loops([Box(x0[g], x0[g]) for g in groups])
        net = interconnect(
            loops,
            names=[c.system.name for c in res.controllers],
            disturbance_coupling=coupling(groups),
            reads="output",
            contracts=res.contracts,
        )
        c = check_contracts(net)
        bad = falsify_contracts(net, runs=1, steps=60)
        print(f"  {len(groups)} parts: holds {c.holds}, proven {c.proven}; broken in a run: {bad}")

    net = building(TWO_PARTS)

    def held(x, u):
        w = net.disturbance_coupling.F_y @ x
        parts = zip(net.components, TWO_PARTS)
        return np.concatenate([p.dynamics(x[g], u[g], w[g])[0] for p, g in parts])

    print("run of 200 min, two parts:")
    for name, step in (
        ("other part held for a step", held),
        ("model (12) of the paper", true_step),
    ):
        xs, us = run(r, TWO_PARTS, step, x0)
        ok = np.all((xs >= 19) & (xs <= 21), axis=1)
        first = 1 + int(np.flatnonzero(~ok).max())
        print(f"  {name}: all rooms in [19, 21] from {5 * first} min on")
    save(
        "cdc2021_apazaperez",
        {"rounds": r.rounds, "steps": r.steps, "rounds_one_room": single.rounds},
    )
    if plot:
        figure(r, single, xs)


def figure(r, single, xs):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")

    def draw(a, basin, sets, title):
        a.imshow(
            (basin + np.sum(sets, axis=0, dtype=float)).T,
            origin="lower",
            extent=(16, 24, 16, 24),
            cmap="viridis",
        )
        a.plot([19, 21, 21, 19, 19], [19, 19, 21, 21, 19], "r")
        a.set(xlabel="$T_1$", ylabel="$T_2$", title=title)

    shape = tuple(r.controllers[0].grid.shape)
    sets = [A[0].reshape(shape) for A in r.attractors]
    draw(ax[0], r.basins[0].reshape(shape), sets, "two parts")
    sets = [np.outer(A[0], A[1]) for A in single.attractors]
    draw(ax[1], np.outer(*single.basins[:2]), sets, "every room a part (as Fig. 1)")
    ax[2].plot(5 * np.arange(len(xs)), xs, label=[f"$T_{j}$" for j in (1, 2, 3, 4)])
    ax[2].axhspan(19, 21, color="0.9")
    ax[2].set(xlabel="time [min]", ylabel="temperature", title="two parts, model (12)")
    ax[2].legend()
    fig.savefig(RESULTS / "cdc2021_apazaperez_fig1.png", dpi=150)


if __name__ == "__main__":
    main(plot="--no-plot" not in sys.argv)
