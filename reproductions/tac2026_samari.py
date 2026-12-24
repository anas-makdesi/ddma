"""Samari, Nejati and Lavaei, "Data-driven control of large-scale networks with formal guarantees: a
small-gain-free approach", IEEE TAC 71(8), 2026 (read as arXiv:2411.06743v2), Sec. VII, recomputed
with ``ddma.methods.sampled_network``.

1. The printed functions (21)-(23): which level of the relation they allow, and what it says.
2. The printed Lipschitz constants against lower bounds of the exact ones, and condition (16) with those.
3. The condition of Theorem 2 is met by a constant function for every agent.
4. The sampled program (14) on the third case study.
5. The assumption f(X, U, W) in X on the three case studies.
6. Third case study: symbolic model of an agent, the price of unknown neighbours, and 1000
   agents in closed loop.
7. Second case study: two runs with the same inputs drift apart, so no model with one successor
   per input helps; a feedback refinement relation, 5000 vehicles in closed loop.
8. Runs needed against the number of agents (Fig. 6).

The rooms of the first case study cannot be simulated: their thermal coefficients are not printed.

Run: ``python reproductions/tac2026_samari.py``.
"""

from __future__ import annotations

import numpy as np

from ddma.benchmarks.ring_samari import agent, coupling, coupling_range, ring
from ddma.core import Box
from ddma.methods.mixed_monotone import safety_controller
from ddma.methods.sampled_network import (
    NetworkModel,
    build_agent_model,
    constant_certificate,
    coupling_floor,
    source_precision,
    source_program,
)
from ddma.methods.symbolic import build_abstraction

VARPI = 1e-6


def even(q6, q4, q2, q0):
    """A function of the difference d (rows) and its gradient."""

    def V(d):
        e = d[..., 0]
        return q6 * e**6 + q4 * e**4 + q2 * e**2 + q0

    def dV(d):
        e = d[..., :1]
        return 6 * q6 * e**5 + 4 * q4 * e**3 + 2 * q2 * e

    return V, dV


def vehicle_V(x):
    d, v = x[..., 0], x[..., 1]
    return (
        0.008 * d**4 - 0.0203 * d**3 + 0.0235 * d**2 + 0.008 * d
        + 0.3458 * v**4 + 0.008 * v**3 + 0.008 * v**2 - 0.01 * v + 2
    )  # fmt: skip


def vehicle_dV(x):
    d, v = x[..., 0], x[..., 1]
    return np.stack(
        [
            0.032 * d**3 - 0.0609 * d**2 + 0.047 * d + 0.008,
            1.3832 * v**3 + 0.024 * v**2 + 0.016 * v - 0.01,
        ],
        -1,
    )


def axis(b, n):
    return np.linspace(-b, b, n)


line = axis(1.0, 200_001)[:, None]
plane = np.stack(np.meshgrid(axis(1.0, 801), axis(0.7, 561), indexing="ij"), -1).reshape(-1, 2)
ROOM, NONLIN = even(0.4949, -0.25, 0.001, 0.8), even(0.5, 1.5, -0.0564, 0.1796)
# name: (V, differences of two states in X, diameter of X, gamma, mu, sigma)
PRINTED = {
    "rooms    ": (ROOM[0], line, 1.0, 0.985, -0.0496, 0.05),
    "vehicles ": (vehicle_V, plane, float(np.hypot(1, 0.7)), 0.99, -0.7717, 0.3),
    "nonlinear": (NONLIN[0], line[np.abs(line[:, 0]) <= 0.5], 0.5, 0.91, -0.0233, 0.05),
}


def item_1():
    for name, (V, d, diam, gamma, mu, sigma) in PRINTED.items():
        v = V(d)
        # every symbolic state has a sample within sigma, by (13); (14c) at that pair:
        near = v[np.linalg.norm(d, axis=1) <= sigma].max()
        psi = v.min() - gamma * near - mu - VARPI
        level = psi / (1 - gamma)
        print(
            f"1. {name}: psi >= {psi:.4f}, so the level of the relation is at least {level:.3f}; "
            f"the largest value of the function on X is {v.max():.3f}: every pair of states is "
            f"related: {bool(level >= v.max())}. Precision (10) with alpha = 1: at least "
            f"{source_precision(1.0, gamma, psi):.2f}, diameter of X {diam:.2f}"
        )


def item_2():
    # (V, its gradient, differences, printed L, printed constant of (15), mu, sigma)
    for name, V, dV, d, printed, first in (
        ("rooms    ", *ROOM, line, 0.9675, 0.9675),
        ("vehicles ", vehicle_V, vehicle_dV, plane, 1.5753, 1.5753),
        ("nonlinear", *NONLIN, PRINTED["nonlinear"][1], 0.3133, 0.1754),
    ):
        _, _, _, _, mu, sigma = PRINTED[name]
        d = d[np.linalg.norm(d, axis=1) > 1e-6]
        # psi is free, so the least mu for a given alpha makes (14a) or (14b) active: here (14b)
        first_slack = float(-V(d).min() - mu)
        alpha = float(np.min((V(d) + mu) / np.sum(d**2, axis=1)))
        L = [float(np.linalg.norm(2 * a * d - dV(d), axis=1).max()) for a in (alpha, 1.0)]
        print(
            f"2. {name}: (14a) is not active ({first_slack:.2f} < 0), so alpha >= {alpha:.3f}; the "
            f"constant of (15) is {L[0]:.4f} for this alpha and {L[1]:.4f} for alpha = 1 (printed "
            f"{first}, and {printed} for both constraints); mu + varpi + L sigma is at least "
            f"{mu + VARPI + L[0] * sigma:+.4f} and {mu + VARPI + L[1] * sigma:+.4f} (printed "
            f"{mu + VARPI + printed * sigma:+.4f})"
        )


def item_3():
    for name, (_, _, diam, gamma, _, sigma) in PRINTED.items():
        c = constant_certificate(diam, sigma, gamma)
        print(
            f"3. {name}: V = {c['c']:.3f} (constant), mu = {c['mu']:.3f}, Lipschitz constant "
            f"{c['lipschitz']:.2f}: mu + varpi + L sigma = "
            f"{c['mu'] + c['varpi'] + c['lipschitz'] * sigma + 0.0:.1e}, precision "
            f"{c['epsilon']:.2f}"
        )


INPUTS = np.arange(-2, 2.1, 0.5)[:, None]
W = Box(*([v] for v in coupling_range()))
X = Box([-0.25], [0.25])


def item_4():
    rng = np.random.default_rng(0)
    x, w = rng.uniform(-0.25, 0.25, 60), rng.uniform(W.lo[0], W.hi[0], 60)
    q = np.linspace(-0.25, 0.25, 11)
    i, j, k = (a.ravel() for a in np.meshgrid(range(60), range(11), range(9), indexing="ij"))
    u = INPUTS[k, 0]
    nxt = q[np.abs(np.clip(agent(q[j], u, 0.0), -0.25, 0.25)[:, None] - q).argmin(axis=1)]
    args = (x[i] - q[j])[:, None], (agent(x[i], u, w[i]) - nxt)[:, None], w[i][:, None]
    terms, gamma = [(0, 6), (0, 4), (0, 2)], 0.91
    print(f"4. the program (14) as printed has a minimum: {source_program(*args, terms, gamma)}")
    for bound in (1.0, 10.0):
        r = source_program(*args, terms, gamma, coef_bound=bound)
        print(
            f"   constants at most {bound:4.0f}: mu = {r['mu']:.3f}, constant term "
            f"{r['constant']:.1f}, precision (10) {r['epsilon']:.2f}"
        )


A_CAR, TAU = np.array([[1.0, -1.0], [0.0, 1.0]]), 0.005
CAR = Box([0.0, -0.15], [1.0, 0.55])


def item_5():
    lam, beta = 0.01, 0.1
    room = (1 - 2 * beta - lam) * -0.5 + 2 * beta * -0.5 + lam * -2
    print(
        f"5. rooms: at -0.5 with neighbours at -0.5 and the cooler off, the next temperature is "
        f"-0.5 - 1.5 lambda, outside X for every lambda > 0 (lambda = {lam}: {room:.3f})"
    )
    car = A_CAR @ [1.0, -0.15] + [1.0, 0.0]
    print(f"   vehicles: (1, -0.15) goes to ({car[0]:.2f}, {car[1]:.2f}) under the input (1, 0)")
    print(f"   nonlinear: 0.25 goes to {agent(0.25, 2.0, 0.0):.3f} under the input 2")


def item_6():
    for cells in (20, 50, 200):
        m = build_agent_model(agent, X, W, INPUTS, cells, [[0.66]], [[1.0]], samples=5)
        c = NetworkModel((m,), np.zeros(1000, int)).safety()
        print(
            f"6. {cells} cells: precision {m.eps:.4f} for every agent, {c.n_winning} winning "
            f"cells, {m.n_simulations} runs of one agent"
        )
    # one agent from 0 with input 0 and the two extreme signals: a model that does not see the
    # signal answers both runs with the same state
    y = np.zeros(2)
    for _ in range(100):
        y = agent(y, 0.0, np.array([W.lo[0], W.hi[0]]))
    print(
        f"   no model with one successor per input that ignores the neighbours has a "
        f"precision below {(y[1] - y[0]) / 2:.4f}; "
        f"formula for a linear agent with rate 0.66: "
        f"{coupling_floor(0.66, 1.0, (W.hi[0] - W.lo[0]) / 2):.4f}"
    )
    mid, rad = (W.lo[0] + W.hi[0]) / 2, (W.hi[0] - W.lo[0]) / 2
    a = build_abstraction(
        lambda x, u, w: agent(x, u, mid), X, INPUTS, (100,), lambda r, u: 0.66 * r + rad,
        how="Lipschitz constant 0.66 of the agent",
    )  # fmt: skip
    won = safety_controller(a, X.lo, X.hi).winning_fraction()
    print(
        f"   with sets of successors (feedback refinement, 100 cells): {won:.2f} of the cells win"
    )
    x = np.random.default_rng(1).uniform(-0.245, 0.245, (1, 1000))
    start, worst = bool(c.contains(x)[0]), 0.0
    for _ in range(100):
        x = ring(x, c.safe_input(x))
        worst = max(worst, float(np.abs(x).max()))
    print(f"   1000 agents, start certified: {start}; largest |x| in 100 steps {worst:.3f}")
    x = np.random.default_rng(1).uniform(-0.25, 0.25, (1, 1000))
    for _ in range(100):
        x = ring(x, 0 * x)
        worst = max(worst, float(np.abs(x).max()))
    top = agent(0.25, 0.0, W.hi[0])
    print(f"   input 0 alone also keeps X: from X the next state is at most {top:.3f}")


def item_7():
    x, y = np.array([0.6, 0.1]), np.array([0.6, 0.15])
    for _ in range(9):
        u = np.array([0.1, 0.0])
        x, y = A_CAR @ x + u, A_CAR @ y + u
    print(
        f"7. two vehicles that start 0.05 apart in the second state and get the same inputs are "
        f"{abs(x - y)[0]:.2f} apart in the first after 9 steps (both in X: "
        f"{bool(np.all((x >= CAR.lo) & (x <= CAR.hi) & (y >= CAR.lo) & (y <= CAR.hi)))})"
    )
    axis_u = np.arange(-5, 6) / 5
    U = np.stack(np.meshgrid(axis_u, axis_u, indexing="ij"), -1).reshape(-1, 2)
    mid, rad = TAU * 0.2, np.array([TAU * 0.35, 0.0])
    a = build_abstraction(
        lambda x, u, w: x @ A_CAR.T + u + np.array([mid, 0.0]),
        CAR, U, (40, 28), lambda r, u: np.abs(A_CAR) @ r + rad, how="exact image of a cell",
    )  # fmt: skip
    ctrl = safety_controller(a, CAR.lo, CAR.hi)
    first = np.array(
        [(ctrl.allowed_inputs(q)[0] if ctrl.domain[q] else -1) for q in range(a.n_states)]
    )
    n = 5000
    x = np.random.default_rng(2).uniform(CAR.lo, CAR.hi, (n, 2))
    won, ok = float(np.mean(first[a.cell_of(x)] >= 0)), True
    for _ in range(100):
        p = first[a.cell_of(x)]
        ok &= bool(np.all(p >= 0))
        lead = np.concatenate([[0.0], x[:-1, 1]])  # the first vehicle has nobody in front
        x = x @ A_CAR.T + U[p]
        x[:, 0] += TAU * lead
        ok &= bool(np.all((x >= CAR.lo) & (x <= CAR.hi)))
    print(
        f"   feedback refinement on 40 x 28 cells: {won:.3f} of the states certified; {n} vehicles "
        f"stay in X for 100 steps: {ok}"
    )


def item_8():
    m = build_agent_model(agent, X, W, INPUTS, 20, [[0.66]], [[1.0]])
    one = m.n_states * m.n_inputs
    print(
        "8. pairs (state, input) to try for M = 1, 10, 100 agents, one model per agent: "
        + ", ".join(f"{k * one}" for k in (1, 10, 100))
        + "; one model of the network: "
        + ", ".join(f"1e{k * np.log10(one):.0f}" for k in (1, 10, 100))
    )


if __name__ == "__main__":
    assert coupling(0.25, 0.25) == W.hi[0]
    for item in (item_1, item_2, item_3, item_4, item_5, item_6, item_7, item_8):
        item()
