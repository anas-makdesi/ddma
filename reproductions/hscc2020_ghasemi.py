"""Ghasemi, Sadraddini and Belta, "Compositional synthesis via a convex parameterization of
assume-guarantee contracts", HSCC 2020, Sec. 7, rebuilt with ``ddma.methods.contract_search``; with
the changed Case Study 3 of the longer version (Automatica 169:111816, 2024, read as
arXiv:2208.01701v1).

1. Case Study 1: which weights give contracts that fit (Fig. 1). The paper does not print the
   disturbance and input sets; ddma takes boxes, with the size of the disturbance fitted to Fig. 1.
2. Case Study 2: three parts with state sets that change over 14 steps (Fig. 2). The text prints
   the first set without its sines; the figure has them.
3. Case Study 3: random networks (Table 1). The paper compares run times, which depend on the
   machine; here: contracts found and proven, sum of the weights, steps of the descent.
4. The same with the numbers of the 2024 version: how many generators are needed.
5. Two remarks: the factor 1 / (1 - beta) must not reach the centres (Theorem 2 of the 2020 paper),
   and more generators do not always help (R-0167, items 5, 6).

Run: ``python reproductions/hscc2020_ghasemi.py`` (add ``--full`` for up to 5000 parts, or
``--times`` to print run times).
"""

from __future__ import annotations

import sys
import time

import numpy as np

from ddma.benchmarks.linear_network import (
    PAPER_2020,
    PAPER_2024,
    random_network,
    three_parts,
    time_varying,
)
from ddma.core import Box, LinearSystem, Zonotope, interconnect
from ddma.methods.contract_search import LinearNetwork, find_contracts

#: the ways to solve: one controller for the whole state (first column of Table 1), one program for
#: all parts (second column), the same with boxes for what a part receives (ddma), and the
#: compositional method (third column)
WAYS = {
    "one controller": ("single", "full"),
    "one program": ("single", "full"),
    "the same, boxes": ("single", "box"),
    "compositional": ("compositional", "box"),
}


def edges(d: float, u: float = 100.0):
    """Corners of the set of correct ``(alpha_1[1], alpha_2[1])`` in Case Study 1: lowest left,
    right end of the lower edge, end of the upper edge."""
    net, e = three_parts(d, u), np.eye(6)
    out = []
    for cost in (e[2] + 0.01 * e[0], e[2] - e[0], -e[2] + e[0]):
        r = find_contracts(net, "single", k=8, weight_cost=cost)
        out.append((r.weights[0], r.weights[2]) if r.found else (np.nan, np.nan))
    return np.array(out)


def slopes(c):
    return (c[1] - c[0])[1] / (c[1] - c[0])[0], (c[2] - c[0])[1] / (c[2] - c[0])[0]


def solve_all(net, times=False, ways=tuple(WAYS)[1:], **settings):
    """One line per way."""
    for name in ways:
        method, assumed = WAYS[name]
        if name == "one controller":
            net_, given = LinearNetwork(net).merged(), {"k": 3 * net.system.n_x}
        else:
            net_, given = net, settings
        start = time.perf_counter()
        r = find_contracts(net_, method, assumed=assumed, **given)
        spent = f", {time.perf_counter() - start:.2f} s" if times else ""
        steps = f", {r.iterations} evaluations" if method == "compositional" else ""
        total = f", sum of weights {r.weights.sum():.2f}" if r.found else ""
        print(
            f"    {name:15s} {'proven' if r.found else 'not found'}, k = {r.k}{total}{steps}{spent}"
        )


def centre_example(beta: float):
    """One part with a state set that is not centred at 0, without input: x+ = 0.5 x + 2 + d."""
    part = LinearSystem(
        [[0.5]],
        np.zeros((1, 0)),
        state_space=Zonotope([4.0], [[1.0]]),
        input_space=Box([], []),
        E=[[1.0]],
        disturbance=Zonotope([2.0], [[0.1]]),
    )
    net = interconnect([part])
    return find_contracts(net, "single", assumed="full", beta=beta, k=1, k_max=12)


def main(full=False, times=False):
    print("1. Case Study 1: correct weights in the plane (alpha_1[1], alpha_2[1])")
    print("   d       corners                                        slopes of the two edges")
    for d in (0.01, 0.02, 0.0295, 0.04):
        c = edges(d)
        low, high = slopes(c)
        text = " ".join(f"({a:.3f}, {b:.3f})" for a, b in c)
        print(f"   {d:.4f}  {text}   {low:.3f} {high:.3f}")
    print("   Fig. 1  (0.78, 0.555) (1, 0.644) (1, 1)                 0.42  2.05  (measured)")
    r = find_contracts(three_parts(0.0295, 100.0), k=8, alpha0=np.full(6, 0.3), keep_path=True)
    print(
        f"   descent from 0.3: proven {r.found} after {r.iterations} evaluations, "
        f"end ({r.weights[0]:.3f}, {r.weights[2]:.3f}), V from {r.potential[0]:.3f}"
    )

    print("2. Case Study 2: 14 steps, sets of the figure")
    solve_all(time_varying(), times)
    try:
        found = find_contracts(time_varying(reading="printed"), "single").found
    except ValueError as error:
        found = f"refused ({error})"
    print(f"    sets as printed in the text: {found}")

    print("3. Case Study 3, 2020: rows of Table 1 (dimension = 2 x parts)")
    rows = [(5, 1.0), (10, 0.1), (20, 0.1), (30, 0.1), (40, 0.1), (50, 0.1)]
    if full:
        rows += [(100, 0.05), (200, 0.05), (250, 0.05), (500, 0.01), (1000, 0.001), (2000, 0.001)]
    for n, lam in rows:
        print(f"  dimension {2 * n}, lambda = {lam}")
        ways = tuple(WAYS)[0 if n <= 20 else 1 if n <= 50 else 2 if n <= 250 else 3 :]
        solve_all(random_network(n, lam, np.random.default_rng(n), PAPER_2020), times, ways)

    print("4. Case Study 3, 2024: numbers of generators")
    for n, lam in ((5, 0.1), (15, 0.1), (50, 0.01)):
        net = random_network(n, lam, np.random.default_rng(n), PAPER_2024)
        found = [k for k in range(4, 13) if find_contracts(net, "single", k=k)]
        print(f"  {n} parts, lambda = {lam}: contracts with k in {found}")
    if full:
        print("  5000 parts, lambda = 0.0001")
        net = random_network(5000, 1e-4, np.random.default_rng(5000), PAPER_2024)
        solve_all(net, times, ("compositional",), k=6)

    print("5. Remarks: x+ = 0.5 x + 2 + d, |d| <= 0.1, x to stay in [3, 5], no input")
    for beta in (0.0, 0.5):
        r = centre_example(beta)
        if r.found:
            Z = r.contracts[0].viable[0]
            lo, hi = Z.center[0] - Z.radius()[0], Z.center[0] + Z.radius()[0]
            print(
                f"  beta = {beta}: k = {r.k}, x stays in [{lo:.3f}, {hi:.3f}] "
                f"around {Z.center[0]:.1f}; "
                f"as printed the centre would be {Z.center[0] / (1 - beta):.1f}, outside [3, 5]"
            )
        else:
            print(f"  beta = {beta}: nothing for k = 1 to 12")


if __name__ == "__main__":
    main("--full" in sys.argv, "--times" in sys.argv)
