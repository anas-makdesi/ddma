"""Kawano, Besselink, Scherpen and Cao, "Data-driven model reduction of monotone systems by
nonlinear DC gains", IEEE Transactions on Automatic Control 65(5), 2094-2106, 2020, Sec. V,
recomputed with ``ddma.methods.dc_gain_reduction``.

The example is a network of 50 genes with 5 inputs,

    x_i' = r_i g(sum of the regulators of gene i, and u_i for i <= 5) - lambda_i x_i,
    g(z) = z / (1 + z).

The paper prints neither the regulators nor r_i and lambda_i. ``data/kawano2020_network.csv`` is
ddma's reconstruction, not the authors' data. It was fitted, gene by gene over all sets of up to
3 regulators (4 for gene 8, 5 for gene 2), to the curves of the published Figs. 2 to 4, which are
vector graphics. It has 107 edges, the paper counts 100; for some genes with little influence
(for example 2, 18, 25, 28, 35, 36) other regulators fit almost as well.
``data/kawano2020_gains.csv`` holds values read from Figs. 3 and 4.

Figs. 3 and 4 show the amplitudes 0.50, 0.51, ..., 1.49, drawn over the axis from 0.5 to 1.5: with
these the equations of the genes agree with the curves, with 0.51, ..., 1.50 they do not. Fig. 5
fits 0.51, ..., 1.50, the amplitudes of the text.

1. The dc gains and the warm start.
2. Truncation to 26 and 38 states (Figs. 4 and 5), and the rule that the paper states.
3. Clusters (Figs. 7 and 8), with the interpolation of ddma in place of a neural network.
4. (Not in the paper.) Proven bounds on the runs of the clustered model.
5. (Not in the paper.) Thm. 3.5, "only if", fails: every level is reached although the steady
   state jumps.

Run: ``python reproductions/tac2020_kawano.py`` (needs SciPy).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from ddma.core import Box, ContinuousTimeSystem
from ddma.methods.dc_gain_reduction import (
    SteadyStates,
    cluster_model,
    cluster_states,
    nonlinear_dc_gain,
    select_states,
    steady_upper_bounds,
    truncate,
)

DATA = Path(__file__).resolve().parent / "data"
AMPLITUDES = np.round(0.5 + 0.01 * np.arange(100), 2)


def orthant(n):
    return Box(np.zeros(n), np.full(n, np.inf))


def gene_network():
    """The reconstructed network of the paper's Sec. V."""
    with open(DATA / "kawano2020_network.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    r = np.array([float(q["r"]) for q in rows])
    lam = np.array([float(q["lambda"]) for q in rows])
    W = np.zeros((50, 50))
    for i, q in enumerate(rows):
        W[i, [int(j) - 1 for j in q["regulators"].split()]] = 1
    V = np.eye(50)[:, :5]

    def f(x, u, w=None):
        z = x @ W.T + u @ V.T
        return r * z / (1 + z) - lam * x

    return ContinuousTimeSystem(f, orthant(50), orthant(5), name="gene network")


def figure_values():
    """Gains read from Figs. 3 and 4: amplitudes (K,), full (K, 50), truncated (K, 50)."""
    with open(DATA / "kawano2020_gains.csv", newline="") as f:
        head, *rows = list(csv.reader(f))
    v = np.array(rows, float)[:, 1:].T
    k = len(v) // 2
    return np.array([float(h.split()[1]) for h in head[1 : k + 1]]), v[:k], v[k:]


def row(values, digits=3):
    return " ".join(f"{v:.{digits}f}" for v in values)


def main():
    s, a = gene_network(), AMPLITUDES
    some = [0, 25, 50, 75, 99]
    G = nonlinear_dc_gain(s, a, 50.0)
    at, fig3, fig4 = figure_values()
    assert np.allclose(at, a[some])

    print("1. gains of the 50 genes")
    print(f"   mean of all gains {G.average.mean():.4f} (paper 0.8567)")
    print(f"   largest distance to Fig. 3: {np.abs(G.gains[some] - fig3).max():.3f}")
    warm = nonlinear_dc_gain(s, a, 50.0, next_horizon=5.0)
    err = np.max(np.abs(warm.states - G.states).max(axis=1) / a)
    print(f"   warm start, 50 and then 5 time units: error {err:.4f} (paper 0.0022)")

    print("2. truncation, at the amplitudes " + row(a[some], 2))
    n = select_states(G.average).size
    print(f"   genes whose mean gain reaches 0.8567: {n}; the paper says 26")
    for k in (n, 26, 38):
        keep = select_states(G.average, k)
        model = truncate(s, keep)
        small = model.lift(nonlinear_dc_gain(model.reduced, a, 50.0).states)
        error = np.abs(G.states - small).max(axis=1) / a
        lower = np.delete(G.states, keep, axis=1).max(axis=1) / a
        print(f"   {k} genes: error {row(error[some])}, lower bound {row(lower[some])}")
        if k == 26:
            ends = nonlinear_dc_gain(s, [0.51, 1.5], 50.0)
            red = nonlinear_dc_gain(model.reduced, [0.51, 1.5], 50.0)
            e = np.abs(ends.states - model.lift(red.states)).max(axis=1) / ends.amplitudes
            q = np.delete(ends.gains, keep, axis=1).max(axis=1)
            print(f"      at 0.51 and 1.50: error {row(e)}, lower bound {row(q)}")
            print("      paper, Fig. 5:    error 1.764 0.607, lower bound 0.943 0.334")
            d = np.abs(small / a[:, None])[some] - fig4
            print(f"      largest distance to Fig. 4: {np.abs(d).max():.3f}")
            print(f"      smallest mean gain that is kept: {G.average[keep].min():.3f}")

    print("3. clusters")
    counts = [len(set(cluster_states(G, distance=d))) for d in (0.0575, 0.06, 0.0625)]
    print(f"   cut at the distance 0.0575, 0.06, 0.0625: {counts} clusters")
    print("   (paper: 13 in the text, 10 below the dashed line of Fig. 8 at 0.06)")
    for k in (10, 13):
        labels = cluster_states(G, clusters=k)
        model = cluster_model(s, G, labels)
        small = model.lift(nonlinear_dc_gain(model.reduced, a, 50.0).states)
        error = np.abs(G.states - small).max(axis=1) / a
        print(f"   {k} clusters: error {row(error[some], 4)}, largest {error.max():.4f}")
    print("   (paper, Fig. 7, 13 clusters and a trained network: 0.235 at 0.5, 0.056 at 1.5)")
    few = SteadyStates(a[some], G.states[some])
    model = cluster_model(s, few, labels)
    small = model.lift(nonlinear_dc_gain(model.reduced, a, 50.0).states)
    error = np.abs(G.states - small).max(axis=1) / a
    print(f"   13 clusters, interpolation from {len(some)} amplitudes only: {error.max():.4f}")

    print("4. proven bounds on the runs of the model with 13 clusters")
    low = cluster_model(s, G, labels)
    Z = steady_upper_bounds(s, G, 200.0)
    high = cluster_model(s, Z, labels)
    ok = [sum(m.bounded_by(b, x) for b, x in zip(a, S.states, strict=True))
          for m, S in ((low, G), (high, Z))]  # fmt: skip
    print(f"   points that bound the runs: {ok[0]} of 100 from finite runs, {ok[1]} from above")
    gap = np.max((Z.states - G.states) / a[:, None])
    print(f"   largest gap between the two: {gap:.4f} times the amplitude")

    print("5. x' = -x + 1.8 x^2 / (1 + x^2) + u")
    c = 1.8
    fold = ContinuousTimeSystem(
        lambda x, u, w=None: -x + c * x**2 / (1 + x**2) + u, orthant(1), orthant(1)
    )
    b = np.linspace(0.01, 0.4, 196)
    w = nonlinear_dc_gain(fold, b, 3000.0, step=0.1).states[:, 0]
    k = int(np.argmax(np.diff(w)))
    z = np.linspace(w[k], w[k + 1], 50)
    hold = z - c * z**2 / (1 + z**2)
    print(f"   steady state {w[k]:.3f} for u = {b[k]:.3f}, {w[k + 1]:.3f} for u = {b[k + 1]:.3f}")
    print(f"   inputs that hold the states in between: from {hold.min():.3f} to {hold.max():.3f}")


if __name__ == "__main__":
    main()
