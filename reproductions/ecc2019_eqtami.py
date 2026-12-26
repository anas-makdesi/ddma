"""Eqtami and Girard (ECC 2019), Section V: two rooms, the smallest promises that fit together.

    T_1' = T_1 + alpha (T_2 - T_1) + beta (T_e - T_1) + gamma (T_h - T_1) u_1,   u_1 in [0, 1]
    (room 2 the same); alpha = 0.45, beta = 0.045, gamma = 0.09, T_e = -1, T_h = 50

Goals: room 1 in [22, 25], room 2 in [20, 23]. The promise of room i is its goal with the same
distance delta_i cut off on both sides (written delta_i < 0 in the paper). Grid: 1000 cells on
[10, 35] and on [10, 33], 21 inputs. The promises of the paper are unions of cells, so room 2 gets
the 130 cells inside its goal, [20.005, 22.995].

Paper: Algorithm 2 stops at delta = (-1.3750, -1.3620), k = 5, that is room 1 in
[23.3750, 23.6250] and room 2 in [21.3620, 21.6380].

The paper looks for the *smallest* promises. ddma adds the largest equal shares.

Run:  python reproductions/ecc2019_eqtami.py
"""

import numpy as np
from common import Timer, save

from ddma.core import Box, DiscreteTimeSystem, LinearCoupling, falsify_contracts, interconnect
from ddma.methods.promise_search import PromiseFamily, find_promises

ALPHA, BETA, GAMMA, TE, TH = 0.45, 0.045, 0.09, -1.0, 50.0
HEAT = np.linspace(0, 1, 21)[:, None]


class Room(DiscreteTimeSystem):
    """One room; a step is increasing in the own and in the received temperature."""

    def successor_box(self, x_lo, x_hi, u_lo, u_hi):
        """Exact bounds for one input value (temperatures below T_h)."""
        if not np.array_equal(u_lo, u_hi):
            raise ValueError("one input value at a time")
        W = self.disturbance.support.box_hull()
        return self.dynamics(x_lo, u_lo, W.lo), self.dynamics(x_hi, u_lo, W.hi)


def step(x, u, w):
    return x + ALPHA * (w - x) + BETA * (TE - x) + GAMMA * (TH - x) * u


def rooms():
    parts = [
        Room(
            dynamics=step,
            state_space=Box([lo], [hi]),
            input_space=Box([0.0], [1.0]),
            disturbance=Box([10.0], [35.0]),
            n_w=1,
            name=name,
        )
        for name, lo, hi in (("room 1", 10.0, 35.0), ("room 2", 10.0, 33.0))
    ]
    return interconnect(
        parts,
        names=["room 1", "room 2"],
        reads="state",
        disturbance_coupling=LinearCoupling([[0, 1], [1, 0]]),
    )


def families():
    return [
        PromiseFamily.layers(Box([22.0], [25.0]), 120),
        PromiseFamily.layers(Box([20.005], [22.995]), 130),
    ]


GOAL_LOW = (22.0, 20.0)


def delta(family, i, k):
    """The paper's delta_i of promise number ``k``."""
    return GOAL_LOW[i] - family[i].promises[k].lo[0]


def main():
    net, F = rooms(), families()
    out = {}
    for prefer in ("small", "large"):
        with Timer() as t:
            r = find_promises(net, F, [HEAT] * 2, prefer=prefer)
        print(f"{r.reason} ({t.dt:.1f}s): found and proven {r.found}")
        if prefer == "small":
            for k, s in enumerate(r.trail):
                d = [delta(F, i, s[i]) for i in range(2)]
                print(f"  round {k}: delta = ({d[0]:.4f}, {d[1]:.4f})")
            print("  paper:   delta = (-1.3750, -1.3620)")
        for i, P in enumerate(r.promises):
            print(f"  {net.names[i]} promises [{P.lo[0]:.4f}, {P.hi[0]:.4f}]")
        print(f"  shares of the goals: {r.shares[0]:.3f}, {r.shares[1]:.3f}")
        out[prefer] = [[float(P.lo[0]), float(P.hi[0])] for P in r.promises]
        broken = falsify_contracts(r.closed_network(), runs=20, steps=200)
        print(f"  broken in 20 runs of 200 steps: {broken}")
    small = find_promises(net, F, [HEAT] * 2, prefer="small")
    x = np.array([23.4, 21.4])  # the start of Fig. 2
    run = [x]
    for _ in range(100):
        u = [c.act(c.initial, x[i : i + 1])[0][0] for i, c in enumerate(small.controllers)]
        x = step(x, np.array(u), x[::-1])
        run.append(x)
    run = np.array(run)
    lo, hi = run.min(axis=0), run.max(axis=0)
    print("run of Fig. 2, from (23.4, 21.4), 100 steps:")
    print(f"  room 1 in [{lo[0]:.3f}, {hi[0]:.3f}], room 2 in [{lo[1]:.3f}, {hi[1]:.3f}]")
    save("ecc2019_eqtami", out)


if __name__ == "__main__":
    main()
