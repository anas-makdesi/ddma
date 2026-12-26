"""Networks of general Markov decision processes compared part by part (Lavaei, Soudjani and Zamani
2021, Nonlinear Analysis: Hybrid Systems, read in arXiv v1), Sec. 6.

1. The printed matrices of both examples against the matching equations (5.5b) to (5.5f).
2. The matrix inequality (6.2) with the printed multipliers: which multipliers its blocks allow.
3. The printed radii 1.25 and 5: checked with the bound of R-0162. Then ddma's own radii.
4. epsilon, delta and gamma of the two networks.
5. What the source does not do: a finite model of a ring of two parts, a controller found on it,
   and simulated runs.
6. With --full: the same for the whole first network of the source, four parts with 40 cells each
   (2.56 million states), kept as one small table per part (R-0227).

Not reproduced (docs/REPRODUCTION.md): the 87.94, 0.0117 and 0.8911 of the two earlier methods in
the comparison of Sec. 6.1, for which no matrices are printed.

Run: python reproductions/nahs2021_lavaei.py        (about 10 seconds; --full: 2 minutes)
"""

import sys

import numpy as np
from scipy.stats import chi2

import ddma
from ddma import benchmarks, core
from ddma.methods.coupling_compensator import robust_bounds
from ddma.methods.lifted_network import (
    SlopeSystem,
    failure_probability,
    reduce_part,
    relate_network,
)

CELL = 0.1  # the source gives beta = 0.1, the diameter of a cell (Remark 5.4)


def row(v):
    # + 0.0 turns a rounded -0 into 0
    return " ".join(f"{x:.4f}" for x in np.round(np.ravel(v), 4) + 0.0)


def grid(n, width=CELL):
    return ddma.RectangularPartition.uniform([-n * width / 2], [n * width / 2], [n])


def the_part(b):
    given = {"phi": np.sin, "slope": (-1, 1)} if "E" in b.setup["part"] else {}
    return SlopeSystem(**b.setup["part"], **given)


def pairs(b, cells, **changes):
    s = b.setup
    given = {**s["small"], "K": s["K"], "L1": s.get("L1"), **changes}
    return [reduce_part(the_part(b), s["P"], cells=cells, **given)] * 4


def matching(b):
    p = b.setup["part"]
    a, P, v = b.setup["small"], b.setup["P"], {k: np.array(x) for k, x in b.reported.items()}
    Q, S = v["Q"][:, None], v["S"][:, None]
    print(f"  C P = {(p['C'] @ P).item():.5f}, printed {v['C_small']}")
    left = {
        "A P - (P A_r - B Q)": p["A"] @ P - P * a["A"] + p["B"] @ Q,
        "D P_w - (P D_r - B S)": p["D"] - P * a["D"] + p["B"] @ S,
    }
    if "E" in p:
        gap = b.setup["L1"] - v["L2"][:, None]
        left["E - (P E_r - B (L1 - L2))"] = p["E"] - P * a["E"] + p["B"] @ gap
        left["F P - F_r"] = p["F"] @ P - v["F_small"]
    print("  largest entry left over by the printed matrices:")
    for name, X in left.items():
        print(f"    {name:26s} {np.abs(X).max() + 0.0:.4f}")
    ours = pairs(b, None)[0]
    print(f"  Q computed {row(ours.Q)}, printed {row(Q)}")
    print(f"  R computed {row(ours.R)}, printed {row(v['R'])}")


def multipliers(b):
    """The two sides of (6.2) as printed in (9.1), (9.2): lambda F1 - F2 >= 0 (without the zero
    block that belongs to the nonlinear term, which makes it worse) and the constant."""
    s = b.setup
    p, a, P = s["part"], s["small"], s["P"]
    R = np.array(b.reported["R"])[:, None]
    terms = [p["A"] + p["B"] @ s["K"], p["D"], p["B"] @ R - P * a["B"], P, p["G"] - P * a["G"]]
    low = np.linalg.eigvalsh(np.hstack(terms).T @ np.hstack(terms))[-1]
    noise = chi2.isf(s["delta"], 2)
    total = s["radius"] ** 2 + s["signal_radius"] ** 2 + s["input_square"] + noise + s["beta"]
    high = s["radius"] ** 2 / total
    print(f"  lambda >= {low:.3f} and lambda <= {high:.3f} needed, printed {s['multiplier']}")


def show(net):
    print(f"  radius {net.radii[0]:.3g}, output error per part {net.errors[0]:.3g}, "
          f"of the network {net.epsilon:.3g}")  # fmt: skip


def radii(b):
    wiring, r = b.setup["wiring"], b.setup["radius"]
    net = relate_network(pairs(b, grid(60)), wiring, delta=b.setup["delta"], radii=r)
    print(f"  radius {r} holds: after a step at most {net.after[0]:.3f}")
    show(net)
    print("  smallest radius found, cells of width 0.1:")
    show(relate_network(pairs(b, grid(60)), wiring, delta=b.setup["delta"]))
    print("  the same with ddma's K, L1:")
    show(relate_network(pairs(b, grid(60), K=None, L1=None), wiring, delta=b.setup["delta"]))
    print("  the same without a grid:")
    show(relate_network(pairs(b, None, K=None, L1=None), wiring, delta=b.setup["delta"]))


def closeness(b):
    s, v = b.setup, b.reported
    delta = 1 - (1 - s["delta"]) ** 4
    T = s["horizon"]
    print(f"  sum of the radii {4 * s['radius']:g}, printed epsilon {v['epsilon']:g}")
    print(f"  delta {delta:.6f}, printed {v['delta']}")
    own, printed = (failure_probability(d, T, True) for d in (delta, v["delta"]))
    print(f"  gamma for {T} steps {own:.4f}, with the printed delta {printed:.4f}, "
          f"printed {v['failure']}")  # fmt: skip


def controller(runs=200):
    b = benchmarks.get("gmdp_network_lavaei")
    C, limit, steps = b.setup["part"]["C"], 0.04, 10
    part = pairs(b, grid(40, 0.15), K=None, L1=None)[0]
    net = relate_network([part] * 2, {(0, 1): C, (1, 0): C}, delta=1e-4)
    show(net)
    a = net.as_abstraction([[-0.5, 0.0, 0.5]] * 2, drop=1e-9)
    safe = core.Box([-limit] * 2, [limit] * 2)
    bounds = robust_bounds(a, steps, safe=safe, recovery=lambda x, t: np.zeros(6))
    low, high = bounds.at(np.zeros(6))
    rng = np.random.default_rng(0)
    good = [
        np.all(
            np.abs(a.concrete.output(bounds.controller.closed_loop(np.zeros(6), rng)[0])) <= limit
        )
        for _ in range(runs)
    ]
    print(f"  both outputs within {limit} for {steps} steps from 0: at least {low:.4f}, "
          f"at most {high:.4f}")  # fmt: skip
    print(f"  simulated {np.mean(good):.2f} ({runs} runs)")


def whole_network(runs=100):
    b = benchmarks.get("gmdp_network_lavaei")
    limit, steps = 0.04, 10
    part = pairs(b, grid(40, 0.15), K=None, L1=None)[0]
    net = relate_network([part] * 4, b.setup["wiring"], delta=1e-4)
    show(net)
    a = net.as_abstraction([[-0.5, 0.0, 0.5]] * 4)
    model = a.abstract.stochastic_transitions()
    full = float(model.n_states) ** 2 * model.n_inputs
    print(f"  {model.n_states} states, {model.n_inputs} inputs: {model.n_numbers()} numbers "
          f"stored, {full:.1e} in the full table")  # fmt: skip
    safe = core.Box([-limit] * 4, [limit] * 4)
    bounds = robust_bounds(a, steps, safe=safe, recovery=lambda x, t: np.zeros(12))
    low, high = bounds.at(np.zeros(12))
    print(f"  all four outputs within {limit} for {steps} steps from 0: at least {low:.4f}, "
          f"at most {high:.4f}")  # fmt: skip
    rng = np.random.default_rng(0)
    good = [
        np.all(
            np.abs(a.concrete.output(bounds.controller.closed_loop(np.zeros(12), rng)[0])) <= limit
        )
        for _ in range(runs)
    ]
    print(f"  the share of {runs} simulated runs is above the lower bound: {np.mean(good) >= low}")


def main():
    for name, bid in (
        ("nonlinear, 4 x 3 states", "gmdp_network_lavaei"),
        ("linear, 4 x 5 states", "gmdp_network_lavaei_linear"),
    ):
        b = benchmarks.get(bid)
        for title, part in (
            ("1. Matching equations", matching),
            ("2. Multiplier of (6.2)", multipliers),
            ("3. Radii", radii),
            ("4. The network", closeness),
        ):
            print(f"{title}, {name}")
            part(b)
    print("5. A ring of two parts of the first example, 1600 states")
    controller()
    if "--full" in sys.argv:
        print("6. The whole first network, a ring of four parts")
        whole_network()


if __name__ == "__main__":
    main()
