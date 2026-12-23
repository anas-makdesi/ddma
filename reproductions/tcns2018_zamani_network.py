"""Zamani, Mazo, Khaled, Abate: Symbolic Abstractions of Networked Control Systems (IEEE TCNS
5(4), 2018; read as arXiv:1401.6396v4), with ddma.methods.networked_control.

1. Table 1, rows Robot and SM: the sizes of the models for ten pairs of delays, counted from the
   plant's finite model.
2. Fig. 7: the robot over a network with delays of up to 2 periods on both channels, two targets
   visited again and again, nine obstacles; random delays and lost packets in ddma's simulation.
3. Fig. 6: the size formulas (7.1) and (7.2) at the corners of the two panels.
4. Two places where the paper is corrected (R-0149): the instant at which a state packet can be
   used, and the inputs that depend on the state in Thm. 5.1.

Not reproduced (docs/REPRODUCTION.md): the rows DI and Vehicle1 to Vehicle3 of Table 1, all times
and memory sizes, the comparison with Borri et al. 2012 and the OMNeT++ run (Fig. 8).

Run:  python reproductions/tcns2018_zamani_network.py [--plot FILE]
"""

import sys

import numpy as np

import ddma
from ddma.core import Box, ExplicitTransitions, FinitePointPartition
from ddma.methods.networked_control import (
    NetworkDelays,
    network_model,
    network_recurrence,
    network_transition_count,
    simulate_network,
)
from ddma.methods.symbolic import GridAbstraction, grid_partition

# Sec. 8.2: index boxes [x1 range] x [x2 range]
OBSTACLES = (
    ((5, 15), (20, 22)), ((15, 17), (5, 22)), ((48, 50), (45, 60)), ((51, 58), (45, 47)),
    ((27, 36), (20, 45)), ((44, 49), (27, 36)), ((27, 36), (52, 57)), ((27, 36), (5, 10)),
    ((14, 19), (27, 36)),
)  # fmt: skip
TARGETS = (((5, 15), (45, 55)), ((45, 55), (5, 15)))
DELAYS = ((2, 2), (2, 3), (2, 4), (2, 5), (3, 2), (3, 3), (3, 4), (3, 5), (4, 2), (4, 3))
ROBOT = (6.4e7, 1.0e9, 1.6e10, 2.6e11, 5.6e8, 9.0e9, 3.4e11, 2.3e12, 4.9e9, 7.8e10)
SM = (214, 422, 838, 1670, 430, 846, 1678, 3342, 862, 1694)


def cells(box):
    """Mask of the 64 x 64 cells in an index box."""
    i, j = np.divmod(np.arange(64 * 64), 64)
    (a, b), (c, d) = box
    return (i >= a) & (i <= b) & (j >= c) & (j <= d)


def robot():
    """The robot x+ = x + u on the grid [0; 63]^2 (one cell around each point), inputs
    {-1, 0, 1}^2; pairs that start in or lead into an obstacle or off the grid are removed."""
    hole = np.any([cells(b) for b in OBSTACLES], axis=0)
    U = np.array([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)])
    q = np.stack(np.divmod(np.arange(64 * 64), 64), axis=1)
    nxt = q[:, None] + U[None]
    ok = np.all((nxt >= 0) & (nxt < 64), axis=2)
    nxt = np.where(ok[..., None], nxt, 0)
    ok &= ~hole[:, None] & ~hole[nxt[..., 0] * 64 + nxt[..., 1]]
    X = grid_partition(Box([-0.5, -0.5], [63.5, 63.5]), [64, 64])
    return GridAbstraction(
        X, FinitePointPartition(U.astype(float)), ok, nxt, nxt, None, None, None, None,
        "integer steps: the image of a cell is a cell",
    ), hole  # fmt: skip


def item1(A):
    print("1. Table 1")
    print(f"  Robot: {A.n_transitions()} transitions of the plant's model (paper: 29280)")
    print("  delays   ddma, 16 input codes   paper     ddma, the 9 inputs")
    for d, p in zip(DELAYS, ROBOT):
        n16, n9 = network_transition_count(A, *d, input_codes=16), network_transition_count(A, *d)
        digits = 10.0 ** (np.floor(np.log10(n16)) - 1)
        same = "same" if np.isclose(np.floor(n16 / digits) * digits, p) or np.isclose(
            np.round(n16 / digits) * digits, p) else "differs"  # fmt: skip
        print(f"  {d}  {n16:20.4e}   {p:.1e}   {n9:12.4e}   {same}")
    # any plant with 13 states, 2 inputs and 26 distinct transitions has the same count
    ring = ddma.core.DeterministicTransitions(
        np.stack([(np.arange(13) + 1) % 13, (np.arange(13) + 2) % 13], axis=1)
    )
    print("  SM (13 states, 26 transitions; its graph is not printed, here a ring):")
    n = [network_transition_count(ring, *d) for d in DELAYS]
    print("    ddma ", n)
    print("    paper", list(SM))
    print(
        "    paper - ddma",
        [p - k for p, k in zip(SM, n)],
        "= 2^(N_sc + 1) - 2; the paper does not",
        "explain it, ddma does not count start tuples with the dummy symbol",
    )


def item2(A, hole, plot):
    print("2. Robot, both delays up to 2, targets visited again and again (Sec. 8.2)")
    goals = [cells(b) for b in TARGETS]
    rng = np.random.default_rng(0)
    still = 4  # the input (0, 0), held until the first input arrives
    runs = {}
    for name, d in (
        ("delays 1 to 2", NetworkDelays((1, 2), (1, 2))),
        ("delays 1 to 2 and 1, one loss in a row", NetworkDelays((1, 2), 1, 1, 1)),
    ):
        c = network_recurrence(A, d, goals, hole, initial_input=still)
        assert set(c.guarantee.results) == {"R-0149"}
        run = simulate_network(c, lambda x, u: x + u, [10.0, 10.0], 600, rng=rng, pick="random")
        q = c.cell_of(run["x"])
        seen = [("1" if goals[0][k] else "2") for k in q if goals[0][k] or goals[1][k]]
        visits = 1 + sum(a != b for a, b in zip(seen, seen[1:]))
        print(
            f"  {name}: {c.game.n_states} states of the game, start cells {c.start_cells.sum()} "
            f"of {np.sum(~hole)} free ones; from (10, 10), 600 periods: {visits} changes of "
            f"target, obstacle hits {hole[q].sum()}, oldest packet used {run['ages'].max()} periods"
        )
        runs[name] = run["x"]
    if plot:
        _plot(runs["delays 1 to 2"][:200], plot)


def sizes(D, U, s, a):
    """log10 of (7.1), the size of the model of Borri et al. 2012, and of (7.2), with K = 1;
    s, a = (least, largest) delay."""
    lo, hi = s[0] + a[0], s[1] + a[1]
    s1 = sum(D**i for i in {1} | set(range(lo, hi + 1))) * U * (hi - lo + 1)
    ds, da = s[1] - s[0] + 1, a[1] - a[0] + 1
    s2 = (D + 1) ** s[1] * U ** (a[1] + 1) * ds ** (s[1] + 1) * da ** (a[1] + 1)
    return tuple(len(str(v)) - 1 + np.log10(float(str(v)[:15]) / 10 ** (len(str(v)[:15]) - 1))
                 for v in (s1, s2))  # fmt: skip


def item3():
    print("3. Fig. 6, log10 of the two size bounds (7.1) and (7.2) at the corners")
    for D in (0, 20):
        for U in (0, 7):
            v = sizes(10**D, 10**U, (1, 6), (1, 6))
            print(f"  upper, |D| = 1e{D}, |U| = 1e{U}: S1 {v[0]:.1f}, S2 {v[1]:.1f}")
    for n in (0, 15):
        for U in (0, 7):
            v = sizes(10**7, 10**U, (1, 1 + n), (1, 1 + n))
            print(f"  lower, delays 1 to {1 + n}, |U| = 1e{U}: S1 {v[0]:.1f}, S2 {v[1]:.1f}")


def table(succ):
    rows = [np.array(s) for row in succ for s in row]
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    en = np.array([[len(s) > 0 for s in row] for row in succ])
    return ExplicitTransitions(en, ptr, np.concatenate(rows))


def item4():
    print("4. Corrections")
    # x+ = 2 x + u, x in {-1, -1/2, 0, 1/2, 1}, u in {-1, 0, 1}; state 5: outside
    val = [-1, -0.5, 0, 0.5, 1]
    P = table([[[val.index(2 * x + u)] if abs(2 * x + u) <= 1 else [5] for u in (-1, 0, 1)] for x in val]
              + [[[5]] * 3])  # fmt: skip
    for timing in ("source", "received"):
        M = network_model(P, NetworkDelays(1, 1), initial=range(5), initial_inputs=[1],
                          timing=timing)  # fmt: skip
        ctrl = ddma.safety(M, M.plant_state < 5)
        won = [val[M.plant_state[s]] for s in M.initial if ctrl.domain[s]]
        print(f"  x+ = 2x + u, stay in [-1, 1], all packets take 1 period, tuple '{timing}': "
              f"possible from {won}")  # fmt: skip
    print(
        "  The input held is 0. The first input chosen must be -1 from 1/2 and 1 from -1/2, but no"
    )
    print(
        "  packet has arrived when it is sent, so both starts get the same input and one run leaves."
    )


def _plot(x, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for boxes, colour, label in (
        (OBSTACLES, "0.6", "obstacles"),
        (TARGETS, "tab:orange", "targets"),
    ):
        for i, ((a, b), (c, d)) in enumerate(boxes):
            ax.fill([a - 0.5, b + 0.5, b + 0.5, a - 0.5], [c - 0.5, c - 0.5, d + 0.5, d + 0.5],
                    color=colour, lw=0, label=label if i == 0 else None)  # fmt: skip
    ax.plot(x[:, 0], x[:, 1], ".-", color="tab:blue", lw=1, ms=3, label="robot")
    ax.plot(*x[0], "o", color="black", label="start")
    ax.set(xlim=(-0.5, 63.5), ylim=(-0.5, 63.5), xlabel="$x_1$", ylabel="$x_2$", aspect="equal")
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.12), ncol=4, frameon=False, fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main(argv):
    plot = argv[argv.index("--plot") + 1] if "--plot" in argv else None
    A, hole = robot()
    item1(A)
    item2(A, hole, plot)
    item3()
    item4()


if __name__ == "__main__":
    main(sys.argv[1:])
