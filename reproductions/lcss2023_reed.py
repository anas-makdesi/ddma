"""Reed, Laurenti, Lahijanian, IEEE L-CSS 7, 2023: deep kernels for control synthesis (wave 9).

Source: `reed2023promises`, read in arXiv 2309.06569 (both versions). The dynamics are not
printed; they and the settings of the training are taken from the authors' program
(github.com/aria-systems-group/Formal-Deep-Kernel-Synthesis, commit ff829ac; nothing is copied
from it). Networks and data are our own, so the numbers can only agree roughly. What runs here:

1. Table II, planar system: errors of the learned models, with the short kernel training of the
   authors' program and with the likelihood maximised;
2. how often the true function leaves the bounds that should contain it everywhere with
   probability 0.99;
3. the planar control example: rule of the source, and the corrected rule;
4. Fig. 1 as numbers;
5. with --table: parts 1 and 2 for the car and for the five states (about 4 min);
6. with --car, --five: Table III and the five-state example (about two hours each, up to
   12 GB of memory; not checked in CI).

Theorem 2 of the source is false (R-0133, item 3; example in tests/test_deep_kernel.py), so the
percentages of the rule of the source are no guarantees for the real system.

The networks of parts 1 to 5 are stored in data/lcss2023_reed_networks.npz (see `network`);
--train, with or without --table, trains them again and stores them.

Run:  python reproductions/lcss2023_reed.py            (about 2 min)
      (set OPENBLAS_NUM_THREADS=1 when other work runs beside it)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg.lapack import dpotrf, dpotri

from ddma import RectangularPartition, core
from ddma.benchmarks import switched_jackson
from ddma.methods.deep_kernel import (
    DeepKernelModel,
    fit_deep_kernel,
    fixed_error_system,
    redrawn_error_system,
    split_axis,
)
from ddma.methods.neural_network import NeuralNetwork, fit_network
from ddma.methods.sparse_traces import sparse_trace_bounds

NETWORKS = Path(__file__).resolve().parent / "data" / "lcss2023_reed_networks.npz"


# ------------------------------------------------------------------ the three systems
def planar(x, a):
    """Four modes, `jackson2021strategy`, Sec. 6.3."""
    return switched_jackson.step(x, np.full((len(x), 1), a + 1.0))


HEADINGS = (-0.3, -0.15, 0.0, 0.3, 0.15, 0.45, -0.45)


def car(x, a):
    """A car with seven steering goals (authors' code: speed 10, turning rate 5, step 0.1)."""
    th = x[:, 2]
    return np.stack([x[:, 0] + np.cos(th), x[:, 1] + np.sin(th), th + 0.5 * (HEADINGS[a] - th)], 1)


def five(x, a):
    """Five states, three modes (authors' code)."""
    x1, x2, x3, x4, x5 = x.T
    if a < 2:
        first = x1 + 0.35 * (1 - 2 * a) + 0.1 * np.sin(x2)
        second = x2 + 0.15 * np.cos(x1) + 0.05 * x3
    else:
        first = x1 + 0.15 * np.cos(x2)
        second = x2 + 0.35 + 0.1 * np.sin(x1) + 0.05 * x3
    return np.stack([first, second, 0.3 * x3 + 0.4 * x4, 0.4 * x4 + 0.05 * x5, 0.5 * x5], 1)


@dataclass
class Case:
    """One system with the sizes of Table I and the settings of the authors' code."""

    step: object
    X: core.Box
    std: np.ndarray
    actions: int
    n_data: int
    n_cond: int
    hidden: tuple
    cells: tuple
    b: list
    a: list
    kernel_steps: tuple  # (steps, rate) for the plain process and for the deep kernels
    scale: tuple | None  # the outputs are divided by these before the network is trained


def box(*sides):
    return core.Box([s[0] for s in sides], [s[1] for s in sides])


_REST = ((-0.3, 0.3),) * 3
CASES = {
    "2D": Case(planar, switched_jackson.X, np.full(2, 0.01), 4, 1000, 100, (64, 64), (32, 32),
               [box((-1.75, -1.25), (-0.75, 1.0)), box((-1.0, -0.5), (-1.25, -0.875)),
                box((0.5, 1.125), (-1.75, -1.25)), box((0.75, 1.0), (-0.5, 0.5)),
                box((0.75, 1.75), (0.75, 1.75))],
               [box((-0.75, 0.75), (-0.75, 0.75))], ((600, 1e-3), (400, 1e-3)), None),
    "3D": Case(car, box((0, 10), (0, 2), (-0.5, 0.5)), np.full(3, 0.01), 7, 10_000, 400,
               (128, 128), (80, 16, 20), [box((4, 6), (0, 1), (-0.5, 0.5))],
               [box((8, 10), (0, 1), (-0.5, 0.5))], ((600, 1e-3), (600, 1e-4)), (10, 2, 1)),
    "5D": Case(five, box((-2, 2), (-2, 2), *_REST), np.array([0.05, 0.05, 0.01, 0.01, 0.01]), 3,
               50_000, 250, (64, 64, 64), (32, 32, 3, 3, 3),
               [box((-0.75, 0), (0.5, 2), *_REST), box((0.5, 2), (-0.75, 0), *_REST)],
               [box((1, 2), (0.5, 2), *_REST)], ((400, 1e-3), (400, 1e-3)), (10, 10, 4, 4, 4)),
}  # fmt: skip
#: Fig. 4(a) of `adams2022formal`; the third region of the planar system
C = [
    box((-1.75, 0.0), (-2.0, -1.5)),
    box((1.125, 2.0), (-1.75, 0.0)),
    box((-1.25, 0.0), (1.0, 1.875)),
]


def draws(case: Case, a: int, n: int, rng):
    """``n`` transitions of input ``a`` from states drawn uniformly in X."""
    x = case.X.lo + (case.X.hi - case.X.lo) * rng.random((n, case.X.dim))
    return x, case.step(x, a) + case.std * rng.normal(size=x.shape)


def network(case: Case, x, y, rng, iterations: int = 6000, key: str | None = None):
    """A network for the next state, trained on the transitions. With a ``key`` the network and the
    state of the random generator after the training are read from ``NETWORKS``: training amplifies
    rounding, and on another processor it ends at a network that differs in the fourth digit, which
    moved one share of Table II from 8 % to 51 %. With --train it is trained again and stored."""
    stored = dict(np.load(NETWORKS)) if key and NETWORKS.exists() else {}
    if key and "--train" not in sys.argv:
        layers = range(len(case.hidden) + 1)
        rng.bit_generator.state = json.loads(str(stored[f"{key}_rng"]))
        return NeuralNetwork(*([stored[f"{key}_{part}{k}"] for k in layers] for part in "Wb"))

    def pick(r, k):
        i = r.integers(0, len(x), k)
        return x[i], y[i]

    net = fit_network(None, case.X.lo, case.X.hi, case.hidden, rng=rng, draw=pick,
                      iterations=iterations, batch=256)  # fmt: skip
    if key:
        for k, (W, b) in enumerate(zip(net.weights, net.biases)):
            stored[f"{key}_W{k}"], stored[f"{key}_b{k}"] = W, b
        stored[f"{key}_rng"] = np.array(json.dumps(rng.bit_generator.state))
        np.savez_compressed(NETWORKS, **stored)
    return net


def scaled(case: Case, net: NeuralNetwork, y) -> NeuralNetwork:
    """The features of the source: outputs divided per coordinate, then (2D, 5D) mapped into
    [-0.95, 0.95] by one common factor and shift."""
    W, b = list(net.weights), list(net.biases)
    s = np.ones(y.shape[1]) if case.scale is None else np.asarray(case.scale, float)
    lo, hi = (y / s).min(), (y / s).max()
    f, shift = (1.0, 0.0) if len(s) == 3 else (1.9 / (hi - lo), 0.5 * (lo + hi))
    W[-1], b[-1] = W[-1] * (f / s)[:, None], (b[-1] / s - shift) * f
    return NeuralNetwork(W, b)


# ------------------------------------------------------------------ Table II
def short_training(Z, y, steps: int, rate: float) -> tuple:
    """``(lengthscale, signal, noise)`` after ``steps`` steps of Adam from the starting values of
    the authors' code: length scale and signal variance log 2 (GPyTorch's defaults), noise
    *variance* 0.01, a prior exp(-2 l) on the length scale, positive numbers as log(1 + e^r)."""
    N = len(y)
    sq = np.maximum((Z * Z).sum(1)[:, None] + (Z * Z).sum(1) - 2 * Z @ Z.T, 0.0)
    r = np.array([0.0, 0.0, np.log(np.expm1(0.01 - 1e-4))])
    m, v = np.zeros(3), np.zeros(3)
    for t in range(1, steps + 1):
        ell, var, sn2 = np.log1p(np.exp(r)) + [0, 0, 1e-4]
        E = np.exp(-0.5 * sq / ell**2)
        inv = dpotri(dpotrf(var * E + sn2 * np.eye(N), lower=1)[0], lower=1)[0]
        inv = np.tril(inv) + np.tril(inv, -1).T
        a = inv @ y
        M = 0.5 * (inv - np.outer(a, a))
        g = np.array([np.sum(M * E * sq) * var / ell**3 + 2, np.sum(M * E), np.trace(M)]) / N
        g = g / (1 + np.exp(-r))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        r = r - rate * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    ell, var, sn2 = np.log1p(np.exp(r)) + [0, 0, 1e-4]
    return ell, np.sqrt(var), np.sqrt(sn2)


KINDS = ("GP", "NN-GP", "DKL^F", "DKL^S")


def models_of_the_source(case: Case, x, y, net, names=KINDS) -> dict:
    """The kinds of models of the source with the short training: name -> model."""
    feature = scaled(case, net, y)
    kinds = {"GP": (None, "all", None, 0), "NN-GP": (None, "all", net, 0),
             "DKL^F": (feature, "all", None, 1), "DKL^S": (feature, "own", None, 1)}  # fmt: skip
    out = {}
    for name in names:
        g, use, prior, which = kinds[name]
        Z, rest = x if g is None else g(x), y if prior is None else y - prior(x)
        steps = case.kernel_steps[which]
        par = [
            short_training(Z if use == "all" else Z[:, [j]], rest[:, j], *steps)
            for j in range(y.shape[1])
        ]
        out[name] = DeepKernelModel(x, y, *zip(*par), features=g, use=use, prior_mean=prior)
    return out


def best_models(case: Case, x, y, net) -> dict:
    """The same with the likelihood maximised and the noise fitted."""
    kinds = {"GP": {}, "NN-GP": {"prior_mean": net}, "DKL^F": {"features": net},
             "DKL^S": {"features": net, "use": "own"}}  # fmt: skip
    return {name: fit_deep_kernel(x, y, **kw) for name, kw in kinds.items()}


def errors(case: Case, a: int, model, T) -> tuple:
    """Table II: the largest error of the mean and the largest posterior deviation (Euclidean norms)
    over the points T; and the share of coordinates within two standard deviations."""
    e = model.mean(T) - case.step(T, a)
    s = model.std(T)
    return (np.linalg.norm(e, axis=1).max(), np.linalg.norm(s, axis=1).max(),
            float(np.mean(np.abs(e) <= 2 * s)))  # fmt: skip


TABLE2 = {
    "2D": {"GP": (0.6777, 0.3473), "NN-GP": (0.0591, 0.3215),
           "DKL^F": (0.2575, 0.1817), "DKL^S": (0.1716, 0.1276)},
    "3D": {"GP": (1.8517, 0.5261), "NN-GP": (0.1158, 0.5209),
           "DKL^F": (0.2141, 0.1643), "DKL^S": (0.0856, 0.1545)},
    "5D": {"GP": (0.7479, 0.7825), "NN-GP": (0.2856, 0.7797),
           "DKL^F": (0.1909, 0.2626), "DKL^S": (0.1294, 0.1778)},
}  # fmt: skip


def data_and_networks(case: Case, rng, actions=None, key=None) -> list:
    """Per input ``(x, y, network)``: the first ``n_cond`` transitions are for the process, the
    others train the network (``key``: see :func:`network`)."""
    out = []
    for a in range(case.actions if actions is None else actions):
        x, y = draws(case, a, case.n_data, rng)
        out.append(
            (x, y, network(case, x[case.n_cond :], y[case.n_cond :], rng, key=key and f"{key}_{a}"))
        )
    return out


def table_2(name: str) -> None:
    """Parts 1 and 2 for the first input."""
    case, rng, n = CASES[name], np.random.default_rng(1), CASES[name].n_cond
    ((x, y, net),) = data_and_networks(case, rng, 1, key=f"table_{name}")
    T = draws(case, 0, 100_000, rng)[0]
    print(f"Table II, {name}: largest error of the mean, largest deviation (100,000 points); share")
    print("  of the coordinates within two standard deviations")
    print("          printed        short training       likelihood maximised")
    short = models_of_the_source(case, x[:n], y[:n], net)
    best = best_models(case, x[:n], y[:n], net)
    for k in KINDS:
        p, a, b = TABLE2[name][k], errors(case, 0, short[k], T), errors(case, 0, best[k], T)
        print(f"  {k:6s} {p[0]:.3f} {p[1]:.3f}   {a[0]:.2f} {a[1]:.2f} {a[2]:6.1%}   "
              f"{b[0]:.3f} {b[1]:.3f} {b[2]:6.1%}")  # fmt: skip
    cover = first_cells(case)
    q = cover.index_of(T[:50_000])
    lo, hi = cover.cell_boxes(np.unique(q))
    at = np.unique(q, return_inverse=True)[1]
    share = 0.01 / cover.n_cells / (case.actions * len(case.std))
    print("  outside the bound that holds everywhere with probability 0.99, per coordinate")
    for k, kw in (
        ("GP", {}),
        ("DKL^F", {"features": net}),
        ("DKL^S", {"features": net, "use": "own"}),
    ):
        m = fit_deep_kernel(x[:n], y[:n], noise=case.std, **kw)
        gap = np.abs(m.mean(T[:50_000]) - case.step(T[:50_000], 0))
        out = (gap > m.error_bound(lo, hi, share)[at]).mean(axis=0)
        print(f"  {k:6s}", " ".join(f"{v:6.1%}" for v in out))


# ------------------------------------------------------------------ control
def first_cells(case: Case) -> RectangularPartition:
    return RectangularPartition.uniform(case.X.lo, case.X.hi, case.cells)


def control(name: str, runs, rounds: int = 2) -> None:
    """The percentages of the volume that are yes, no and undecided at 0.95."""
    case, rng, n = CASES[name], np.random.default_rng(1), CASES[name].n_cond
    learned = data_and_networks(case, rng, key="control_2D" if name == "2D" else None)
    grid, noise = first_cells(case), core.GaussianNoise(0.0, std=case.std)
    sets = {"b": case.b, "a": case.a, "c": C} if name == "2D" else {"b": case.b, "a": case.a}
    goal = "G !b & F a & F c" if name == "2D" else "G !b & F a"
    merge = ("b",) if name == "2D" else ("b", "a")
    print(f"{name}: {goal}; states, then % yes, no, undecided")
    for training, kind, rule in runs:
        start = time.time()
        models = []
        for x, y, net in learned:
            if training == "short":
                m = models_of_the_source(case, x[:n], y[:n], net, (kind,))[kind]
            else:
                kw = {"GP": {}, "DKL^F": {"features": net},
                      "DKL^S": {"features": net, "use": "own"}}[kind]  # fmt: skip
                m = fit_deep_kernel(x[:n], y[:n], noise=case.std, **kw)
            if name == "5D":
                m.cuts = (1, 1, 2, 2, 2)
            models.append(m)
        pieces = 4 if kind == "DKL^S" else 2 if name == "2D" else 1
        if rule != "corrected":
            system = redrawn_error_system(models, case.X, noise, pieces=pieces)
        else:
            system = fixed_error_system(
                models, case.X, noise, cover=grid, delta=0.01, pieces=pieces
            )
        r = sparse_trace_bounds(
            system, grid, goal, sets, merge=merge, rounds=rounds, per_round=10_000,
            score="lowest" if rule == "program" else "highest",
            split_axis=split_axis(models), reach=5.0, drop=1e-6 if name == "5D" else 1e-7,
        )  # fmt: skip
        rule = {
            "source": "rule of the source",
            "program": "rule of the source, lowest scores cut first as in the authors' program",
            "corrected": "corrected, 99 %",
        }[rule]
        print(f"  {kind}, {training} training, {rule}")
        for i, (states, yes, no, rest) in enumerate(r.history):
            print(f"    {i} {states:6d} {yes:6.1%} {no:6.1%} {rest:6.1%}")
        check(case, r, rng)
        if name != "2D":
            print(f"    took {time.time() - start:.0f} s", flush=True)


def check(case: Case, r, rng) -> None:
    """Runs of the true system from 200 states of the yes part."""
    x = case.X.lo + (case.X.hi - case.X.lo) * rng.random((4000, case.X.dim))
    x = x[r.classify(0.95)[0][r.index_of(x)]][:200]
    if not len(x):
        return

    def step(z, a, rng):
        out = np.empty_like(z)
        for i in np.unique(a):
            out[a == i] = case.step(z[a == i], i)
        return out + case.std * rng.normal(size=z.shape)

    ok, _ = r.simulate(step, np.repeat(x, 20, axis=0), rng, 200)
    print(f"    runs of the true system from the yes part that meet the goal: {ok.mean():.1%}")


def figure_1() -> None:
    """The field of Fig. 1 at the 25 points of the picture: largest error of the mean and largest
    radius of the 95 % circle."""

    def field(x):
        return np.stack([np.sin(x[:, 0] + x[:, 1]), np.cos(x[:, 0] - x[:, 1])], axis=1)

    rng = np.random.default_rng(1)
    X = box((-2, 2), (-2, 2))
    case = Case(None, X, np.full(2, 0.1), 1, 1000, 100, (64, 64), (1, 1), [], [],
                ((600, 1e-3), (400, 1e-3)), None)  # fmt: skip
    x = -2 + 4 * rng.random((1000, 2))
    y = field(x) + 0.1 * rng.normal(size=(1000, 2))
    net = network(case, x[100:], y[100:], rng, key="figure_1")
    g = np.stack(np.meshgrid(*[np.arange(-2.0, 3.0)] * 2), -1).reshape(-1, 2)
    print("Fig. 1, noise of variance 0.01: largest error, largest 95 % radius at 25 points")
    short = models_of_the_source(case, x[:100], y[:100], net, ("GP", "DKL^F"))
    best = best_models(case, x[:100], y[:100], net)
    for title, models in (("short training", short), ("likelihood maximised", best)):
        for k in ("GP", "DKL^F"):
            m = models[k]
            e = np.linalg.norm(m.mean(g) - field(g), axis=1).max()
            print(f"  {title:20s} {k:6s} {e:.2f} {1.96 * m.std(g).max():.2f}")


if __name__ == "__main__":
    if "--table" in sys.argv:
        table_2("3D")
        table_2("5D")
    elif "--car" in sys.argv:
        control("3D", [("short", "DKL^S", "source"), ("short", "DKL^S", "program"),
                       ("short", "DKL^F", "source"), ("short", "DKL^F", "program"),
                       ("full", "GP", "source"),
                       ("full", "GP", "program"),
                       ("full", "GP", "corrected")])  # fmt: skip
        control("3D", [("short", "GP", "source")], rounds=0)  # more rounds need over 15 GB
    elif "--five" in sys.argv:
        control("5D", [("short", "DKL^S", "source"), ("short", "DKL^S", "program"),
                       ("full", "GP", "corrected")])  # fmt: skip
    else:
        table_2("2D")
        control("2D", [("short", "DKL^F", "source"), ("full", "GP", "source"),
                       ("full", "GP", "corrected")])  # fmt: skip
        figure_1()
