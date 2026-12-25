"""Reproduce the experiments of Habeeb, Gupta and Prabhakar (IEEE TCAD 2024): do two neural
controllers of one plant behave almost the same?

Source: `habeeb2024approximate`, read in full on 2026-12-25 (Table I to VIII, Figs. 2, 5, 6). Its
networks are not published. So the script does two things:

1. *Regenerated from the printed numbers*: every theoretical bound (Table III, last rows of Tables
   VI and VII, Table VIII), the sizes of the merged networks (Table IV) and the example of Figs. 2,
   5 and 6.
2. *Same questions, own networks*: Tables I, IV, V and VI with networks of the sizes in the
   source, trained here to imitate one landing law (the source trains by reinforcement learning).

What does not agree with the source is printed as such and explained on the method page: two rows of
Table III, one row of Table VIII, the example value of Fig. 2, and the use of the bound outside the
box on which the controllers were compared (Table VI).

Not reproduced: the yes/no answers and times of Tables I, II, IV and V and the measured
distances of Tables VI to VIII for the source's networks; the aircraft networks of Tables II, III.

Run: python reproductions/tcad2024_habeeb.py   (half a minute; ``--full``: the 500-node
pairs of Table IV and all ten pairs of Table I, about three minutes)
"""

from __future__ import annotations

import argparse
import itertools

import numpy as np

from ddma.core import Box
from ddma.methods.controller_conformance import (
    append_layers,
    compare_closed_loops,
    conformance_gap,
    conformance_gaps,
    deviation_bound,
    merge_networks,
)
from ddma.methods.neural_network import NeuralNetwork, fit_network

TAU = 0.001
PLANT4 = np.array([[1.0, -TAU], [0.0, 1.0]]), np.array([[0.0], [-100 * TAU]])
PLANT5 = np.array([[0.8, -TAU], [0.0, 0.8]]), PLANT4[1]
PLANT6 = np.array([[0.3, -0.1], [0.2, 0.3]]), np.array([[0.0], [-0.4]])
BOX = Box([0.0, 0.0], [60.0, 40.0])

# Table III: L, smallest epsilon that was conformant, bound after 100 steps for plants (4), (5)
TABLE3 = [
    (0.0001, 2.85, 29.973, 1.432),
    (0.001, 2.84, 30.003, 1.427),
    (0.01, 2.81, 31.072, 1.419),
    (0.1, 2.80, 50.557, 1.481),
    (1, 2.80, 50.557, 1.481),
    (2, 2.80, 50.557, 1.481),
]
STEPS = (10, 100, 200, 400, 600)
TABLE6 = (3.20e0, 2.99e4, 4.51e8, 1.03e17, 2.34e25)
TABLE7 = (1.3079, 2.0201, 2.0202, 2.0202, 2.0202)
TABLE8 = [  # L, epsilon, bounds after STEPS
    (0.001, 1190, (9.52e2, 9.53e2, 9.53e2, 9.53e2, 9.53e2)),
    (0.01, 1180, (9.51e2, 9.52e2, 9.52e2, 9.52e2, 9.52e2)),
    (0.1, 1180, (1.02e3, 1.03e3, 1.03e3, 1.03e3, 1.03e3)),
    (1, 1200, (3.13e3, 4.80e3, 4.80e3, 4.80e3, 4.80e3)),
    (2, 1200, (2.05e4, 3.97e14, 9.84e25, 6.05e48, 3.72e71)),
    (10, 1200, (4.67e8, 2.87e67, 6.02e132, 2.64e263, np.inf)),
    (100, 500, (6.01e16, 2.82e161, np.inf, np.inf, np.inf)),
    (1000, 400, (4.81e16, 2.25e161, np.inf, np.inf, np.inf)),
]
# Table IV: nodes per hidden layer of the two networks (five layers each), nodes of the merged one
TABLE4 = [
    (5, 10, (4, 19, 16, 16, 16, 16, 3, 3, 2)),
    (5, 50, (4, 59, 56, 56, 56, 56, 3, 3, 2)),
    (10, 50, (4, 64, 61, 61, 61, 61, 3, 3, 2)),
    (5, 100, (4, 109, 106, 106, 106, 106, 3, 3, 2)),
    (10, 100, (4, 114, 111, 111, 111, 111, 3, 3, 2)),
    (5, 500, (4, 509, 506, 506, 506, 506, 3, 3, 2)),
    (50, 500, (4, 554, 551, 551, 551, 551, 3, 3, 2)),
    (100, 500, (4, 604, 601, 601, 601, 601, 3, 3, 2)),
]
# Table VI: the measured distance of N_1 and N_5 after 600 steps
FARTHEST = 69.4564


def same_digits(got: float, printed: float, digits: int) -> bool:
    """True when ``got`` is within one unit of the last of ``digits`` printed digits."""
    if not np.isfinite(printed) or not np.isfinite(got):
        return bool(got == printed)
    unit = 10.0 ** (np.floor(np.log10(abs(printed))) - digits + 1)
    return bool(abs(got - printed) <= 1.001 * unit)


def bounds() -> dict:
    """The printed bounds and those of Theorem 1; per table a list (row, got, printed, equal)."""
    out = {"III": [], "VI": [], "VII": [], "VIII": []}
    for L, eps, p4, p5 in TABLE3:
        for name, plant, want in (("4", PLANT4, p4), ("5", PLANT5, p5)):
            got = deviation_bound(*plant, L, eps, 100)[-1]
            # the printed epsilon has two decimals, the bound is proportional to it
            ok = abs(got - want) <= 0.0011 * want
            out["III"].append((f"L = {L:g}, plant ({name})", got, want, ok))
    for t, plant, row, digits in (("VI", PLANT4, TABLE6, 3), ("VII", PLANT5, TABLE7, 5)):
        d = deviation_bound(*plant, 1, 2, STEPS[-1])
        for k, want in zip(STEPS, row):
            out[t].append((f"k = {k}", d[k], want, same_digits(d[k], want, digits)))
    for L, eps, row in TABLE8:
        d = deviation_bound(*PLANT6, L, eps, STEPS[-1])
        for k, want in zip(STEPS, row):
            out["VIII"].append((f"L = {L:g}, k = {k}", d[k], want, same_digits(d[k], want, 3)))
    return out


def example() -> tuple:
    """The networks of Figs. 2 and 5(a), weights read from the figures, no biases."""
    W1 = [
        [[1, 1], [2, 1], [1, 1]],
        [[1, 2, 1], [1, 1, 1], [1, 1, 0]],
        [[1, 2, 1], [2, 1, 0], [1, 1, 1]],
        [[1, 1, -1], [2, 1, 1]],
    ]
    W2 = [[[1, 0.1], [0.2, 1], [0.1, 0.1]], [[1, 2, 1], [2, 1, 2]], [[1, 1], [1, 1]]]
    return tuple(NeuralNetwork(W, [np.zeros(len(w)) for w in W]) for W in (W1, W2))


def landing_law(x):
    """A thrust that brings the speed v down to a value that falls with the height p."""
    return 4.0 / (1.0 + np.exp(-0.5 * (x[:, 1:] - 5.0 - 0.4 * x[:, :1])))


def imitate(hidden, seed: int, iterations: int = 300) -> NeuralNetwork:
    """A network that is trained shortly on the landing law."""
    rng = np.random.default_rng(seed)
    return fit_network(
        landing_law, BOX.lo, BOX.hi, hidden, rng=rng, iterations=iterations, batch=256
    )


ROCKET = {
    "N_1": (500, 400, 300),
    "N_2": (500, 400),
    "N_3": (500, 400, 300, 200),
    "N_4": (500, 400, 300, 200, 100),
    "N_5": (500, 400, 300, 200, 100, 100),
}


def perturbed(size: float, seed: int = 0) -> tuple:
    """Table V: a network of four layers with two nodes each, and the same network with ``size``
    added to or subtracted from every weight and bias."""
    rng = np.random.default_rng(seed)
    W = [rng.integers(1, 3, (2, 2)).astype(float) for _ in range(4)]
    b = [np.zeros(2)] * 4
    change = [size * rng.choice([-1.0, 1.0], (2, 3)) for _ in range(4)]
    return NeuralNetwork(W, b), NeuralNetwork(
        [w + c[:, :2] for w, c in zip(W, change)], [c[:, 2] for c in change]
    )


def main(argv=None):
    """Print all results."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--full", action="store_true", help="also the slow pairs of Tables I and IV")
    full = ap.parse_args(argv).full
    print("== Theorem 1 with the printed L and epsilon ==")
    for t, rows in bounds().items():
        bad = [r for r in rows if not r[3]]
        print(f"Table {t}: {len(rows) - len(bad)} of {len(rows)} printed bounds agree")
        for name, got, want, _ in bad:
            print(f"  {name}: printed {want:g}, Theorem 1 gives {got:.4g}")
    d3, d8 = deviation_bound(*PLANT4, 0.1, 2.8, 100), deviation_bound(*PLANT6, 100, 400, 100)
    print(f"  Table III, rows L = 1 and 2: the bound of the row L = 0.1 is {d3[-1]:.5g}")
    print(f"  Table VIII, row L = 1000: L = 100 would give {d8[10]:.3g} and {d8[100]:.3g}")

    print("\n== The example of Figs. 2, 5 and 6 ==")
    N1, N2 = example()
    y = N1(np.array([[1.0, -1.0]]))[0]
    print(f"N1(1, -1) = ({y[0]:g}, {y[1]:g}); the source prints 8 and 24")
    M = merge_networks(N1, append_layers(N2, 1), relu_outputs=True)
    print(f"merged network of Fig. 6, nodes per layer: {(M.n_in, *M.hidden, M.n_out)}")
    g = conformance_gap(N1, N2, 1, ([0, 0], [1, 1]), tol=1e-6)
    at = M(np.concatenate([g.x1, g.x2])[None])[0]
    print(
        f"on [0, 1]^2 with L = 1 the smallest epsilon is {g.upper:.4f}, attained at "
        f"distance {at[0]:.4f} of the inputs and {at[1]:.4f} of the outputs"
    )

    print("\n== Table IV: sizes of the merged networks (L = 1, box [0, 60] x [0, 40]) ==")
    nets = {q: imitate((q,) * 5, q) for q in (5, 10, 50, 100, 500)}
    print("pair      nodes as printed   smallest epsilon, own networks")
    for a, b, want in TABLE4:
        M = merge_networks(nets[a], nets[b], relu_outputs=True)
        ok = (M.n_in, *M.hidden, M.n_out) == want
        line = f"{a:3d}/{b:<3d}   {ok!s:16}"
        if b < 500 or full:
            g = conformance_gap(nets[a], nets[b], 1, BOX, tol=0.1)
            line += f"   {g.lower:.2f} to {g.upper:.2f}"
        print(line.rstrip())

    print("\n== Table I: the five sizes of rocket controllers, own networks ==")
    nets = {k: imitate(h, i) for i, (k, h) in enumerate(ROCKET.items())}
    print("pair        smallest epsilon at L = 0        L = 1            L = 10")
    gaps = {}
    pairs = itertools.combinations(nets, 2) if full else (("N_1", "N_2"), ("N_1", "N_5"))
    for a, b in pairs:
        row = conformance_gaps(nets[a], nets[b], (0, 1, 10), BOX, tol=0.2)
        gaps[a, b] = row
        print(f"{a}/{b}   " + "  ".join(f"{g.lower:6.2f} to {g.upper:5.2f}" for g in row))
        assert row[1].conformant(0.5) and row[0].conformant(0.5) is False

    print("\n== Table VI: distance of the closed loops ==")
    speed, height = 40.0, TAU * 600 * 40.0
    print(
        f"In the source N_1 and N_5 are {FARTHEST} apart after 600 steps. Two runs with speeds in\n"
        f"[0, 40] differ by at most {speed:g} in speed and {height:g} in height, together "
        f"{speed + height:g}.\nSo a run is outside the box on which epsilon was found: "
        f"{FARTHEST > speed + height}"
    )
    print("own networks, start (50, 30), up to 600 steps:")
    for a, b in (("N_1", "N_2"), ("N_1", "N_5")):
        r = compare_closed_loops(*PLANT4, nets[a], nets[b], [50, 30], BOX, 600, gaps=gaps[a, b])
        x1, x2 = r.simulate([50, 30])
        far, k = np.abs(x1 - x2).sum(axis=1), r.valid
        one = deviation_bound(*PLANT4, 1, gaps[a, b][1].upper, 600)
        print(
            f"  {a}/{b}: a bound is proven up to step {k}: {r.delta[k]:.3g}, measured below 0.1: "
            f"{far[k] < 0.1}\n"
            f"           after 600 steps: measured below 1: {far[-1] < 1}, Theorem 1 with L = 1 "
            f"says {one[-1]:.2g}"
        )

    print("\n== Table V: a small network and a changed copy, box [0, 10]^2 ==")
    print("change    smallest epsilon at L = 1    at L = 10000    (largest slope of the network)")
    for size in (0.0001, 0.1, 1.0, 5.0):
        N, P = perturbed(size)
        g = [conformance_gap(N, P, L, ([0, 0], [10, 10]), tol=0.01) for L in (1, 1e4)]
        slope = np.abs(N.weights[3] @ N.weights[2] @ N.weights[1] @ N.weights[0]).sum(0).max()
        print(f"{size:<8g}  {g[0].upper:<24.6g}  {g[1].upper:<14.4g}  {slope:g}")


if __name__ == "__main__":
    main()
