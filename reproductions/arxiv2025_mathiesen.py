"""Certified neural approximations (Mathiesen, Vertovec, Fabiano, Laurenti and Abate 2025).

Table 1 of the source: ten systems, 16 networks that replace the vector field f, each
certified to satisfy |f(x) - N(x)| <= eps on all of X (App. A: f, X and eps). The authors'
networks are published with their code (github.com/Zinoex/certified-neural-approximations)
as Git LFS files that ddma does not copy (no licence); the networks here are trained by
ddma with the source's loss, architecture and number of iterations (App. B) and kept in
``data/arxiv2025_mathiesen.npz``.

Sec. 4.2: the predictor of 51-point trajectories of the quadratic system of App. A.12 at
eps = 0.1. The published code trains dlkoopman's autoencoder with no hidden layers, which is
an affine map; the stored maps come from that library with the source's settings (App. B) on
trajectories drawn by ddma from the exact solution.

Not regenerated: the dReal columns of Table 1, the authors' own networks, and Sec. 4.3 (see
docs/REPRODUCTION.md).

    python reproductions/arxiv2025_mathiesen.py                  # certify (about 1 min)
    python reproductions/arxiv2025_mathiesen.py --train FOLDER   # train the 16 networks again

Source: `mathiesen2025certified`, Secs. 4.1-4.2, Table 1, Apps. A, B, E.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ddma.methods.neural_abstraction import certify_error
from ddma.methods.neural_network import NeuralNetwork, fit_network

DATA = Path(__file__).resolve().parent / "data" / "arxiv2025_mathiesen.npz"
PI = np.pi


def _rows(*columns):
    return np.stack(columns, axis=1)


def water_tank(x):
    """App. A.1."""
    return _rows(1.5 - np.sqrt(x[:, 0]))


def jet_engine(x):
    """App. A.2."""
    return _rows(-x[:, 1] - 1.5 * x[:, 0] ** 2 - 0.5 * x[:, 0] ** 3 - 0.1, 3 * x[:, 0] - x[:, 1])


def steam_governor(x):
    """App. A.3, with sin x cos x = sin(2x)/2 as in the source."""
    a, b, c = x[:, 0], x[:, 1], x[:, 2]
    return _rows(b, 0.5 * c**2 * np.sin(2 * a) - np.sin(a) - 3 * b, 1 - np.cos(a))


def exponential(x):
    """App. A.4."""
    return _rows(-np.sin(np.exp(x[:, 1] ** 3 + 1)) - x[:, 1] ** 2, -x[:, 0])


def non_lipschitz_1(x):
    """App. A.5."""
    return _rows(x[:, 1], np.sqrt(x[:, 0]))


def non_lipschitz_2(x):
    """App. A.6."""
    return _rows(x[:, 0] ** 2 + x[:, 1], np.cbrt(x[:, 0] ** 2) - x[:, 0])


def van_der_pol(x):
    """App. A.7 with mu = 1 (the authors' code)."""
    return _rows(x[:, 1], (1 - x[:, 0] ** 2) * x[:, 1] - x[:, 0])


def sine_2d(x):
    """App. A.8."""
    return _rows(np.sin(0.5 * x[:, 1]), -np.sin(x[:, 0]))


def nonlinear_oscillator(x):
    """App. A.9."""
    return _rows(-x[:, 0] - 0.5 * x[:, 0] ** 3 + 0.3 * np.sin(x[:, 0]))


def low_thrust_spacecraft(z):
    """App. A.11: z = (r, theta, v_r, v_theta, dm, T, alpha). The constants, the domain and
    the units (r in 1000 km, speeds in m/s) are not printed; they are those of the authors'
    code."""
    r, v_r, v_t = 1000.0 * z[:, 0], 1e-3 * z[:, 2], 1e-3 * z[:, 3]
    k = 1.0 / (750.0 + z[:, 4])
    T, a = z[:, 5], z[:, 6]
    return _rows(
        v_r,
        v_t / r,
        -3.986e5 / r**2 + v_t**2 / r + T * np.cos(a) * k,
        -v_r * v_t / r + T * np.sin(a) * k,
        -T / 40.0,
    )


BIG = (64, 64, 64)
#: name: (f, lo, hi, [(hidden layers, eps, seconds in Table 1), ...], leaky slope)
SYSTEMS = {
    "WaterTank": (water_tank, [0.1], [10.0], [((12,), 0.097, 0.02), (BIG, 0.007, 0.56)], 0),
    "JetEngine": (
        jet_engine, [-1, -1], [1, 1], [((10, 16), 0.039, 4.35), (BIG, 0.012, 19.27)], 0,
    ),
    "SteamGovernor": (
        steam_governor, [-1] * 3, [1] * 3, [((12,), 0.105, 0.18), (BIG, 0.06, 69.47)], 0,
    ),
    "Exponential": (
        exponential, [-1, -1], [1, 1], [((14, 14), 0.112, 0.23), (BIG, 0.04, 3.92)], 0,
    ),
    "NonLipschitzVectorField1": (
        non_lipschitz_1, [0, -1], [1, 1], [((10,), 0.11, 0.03), (BIG, 0.03, 2.14)], 0,
    ),
    "NonLipschitzVectorField2": (
        non_lipschitz_2, [-1, -1], [1, 1], [((12, 10), 0.081, 0.08), (BIG, 0.02, 11.93)], 0,
    ),
    "VanDerPolOscillator": (van_der_pol, [-3, -3], [3, 3], [(BIG, 0.25, 48.76)], 0),
    "Sine2D": (sine_2d, [-PI, -PI], [PI, PI], [(BIG, 0.02, 69.06)], 0.01),
    # printed eps 0.165; the authors' code has 0.003 (55 - sin 3) = 0.16458
    "NonlinearOscillator": (nonlinear_oscillator, [-3], [3], [(BIG, 0.1645, 0.35)], 0),
    # eps is not printed (0.01 in the authors' code)
    "LowThrustSpacecraft": (
        low_thrust_spacecraft, [6.378, 0, -5, -5, 0, 0, 0], [10, 2 * PI, 5, 5, 10, 0.75, 2 * PI],
        [(BIG, 0.01, 94.51)], 0,
    ),
}  # fmt: skip


def cases():
    """``(key, name, hidden, eps, seconds of Table 1)`` of the 16 rows of Table 1."""
    for name, (_, _, _, nets, _) in SYSTEMS.items():
        for hidden, eps, sec in nets:
            yield f"{name}/{'64' if hidden == BIG else 'small'}", name, hidden, eps, sec


def load(path=DATA) -> dict:
    """The stored networks, by case key."""
    out = {}
    with np.load(path) as d:
        for key, name, hidden, _, _ in cases():
            L = len(hidden) + 1
            out[key] = NeuralNetwork(
                [d[f"{key}/W{k}"] for k in range(L)],
                [d[f"{key}/b{k}"] for k in range(L)],
                slope=SYSTEMS[name][4],
            )
    return out


def train_case(key, seeds=(0, 1, 2, 3, 4, 5, 6, 7), iterations=50_000):
    """Train the network of one case: the first seed whose sampled error is below 0.9 eps,
    else the best seed. (The source trains one seed per network.)"""
    name, hidden, eps = next((n, h, e) for k, n, h, e, _ in cases() if k == key)
    f, lo, hi, _, slope = SYSTEMS[name]
    test = np.random.default_rng(99).uniform(lo, hi, (200_000, len(lo)))
    best = (np.inf, None, None)
    for s in seeds:
        net = fit_network(
            f, lo, hi, hidden, rng=np.random.default_rng(s), slope=slope,
            iterations=iterations, batch=4096, scale="common",
        )  # fmt: skip
        # single precision, as stored
        net = NeuralNetwork(
            [W.astype(np.float32) for W in net.weights],
            [b.astype(np.float32) for b in net.biases],
            slope=slope,
        )
        err = float(np.abs(f(test) - net(test)).max())
        print(f"{key}: seed {s}, sampled error {err:.4g}, eps {eps:g}", flush=True)
        if err < best[0]:
            best = (err, s, net)
        if err < 0.9 * eps:
            break
    return best


def train_all(folder, only=None):
    """Train the cases (all, or the keys in ``only``), one file each, into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for key, *_ in cases():
        if only is None or key in only:
            _, seed, net = train_case(key)
            save({key: net}, folder / (key.replace("/", "_") + ".npz"))
            print(f"{key}: kept seed {seed}", flush=True)


def save(networks, path):
    """Store networks (single precision) by case key."""
    arrays = {}
    for key, net in networks.items():
        for k, (W, b) in enumerate(zip(net.weights, net.biases)):
            arrays[f"{key}/W{k}"], arrays[f"{key}/b{k}"] = W.astype("f4"), b.astype("f4")
    np.savez_compressed(path, **arrays)


def table_1(networks) -> list:
    """Certify every network at the error bound of App. A: Table 1, columns "Certified" and
    "Time" of the source next to ddma's."""
    print("Table 1: certified part of the domain at the error bound of App. A")
    print(f"{'system':25} {'hidden':12} {'n':>2} {'eps':>6} {'source %':>8} {'ddma %':>7}")
    out = []
    for key, name, hidden, eps, sec in cases():
        f, lo, hi, _, _ = SYSTEMS[name]
        t = time.perf_counter()
        c = certify_error(f, networks[key], lo, hi, eps)
        t = time.perf_counter() - t
        shape = "3x[64]" if hidden == BIG else str(list(hidden))
        print(
            f"{name:25} {shape:12} {len(lo):2d} {eps:6g} {100.0:8.1f} {100 * c.fraction:7.1f}"
            f"{'' if c.holds else '  NOT CERTIFIED'}"
        )
        print(f"(timing) {key}: {t:.2f} s, {c.n_boxes} boxes; source {sec} s")
        out.append(c)
    return out


# --------------------------------------------------------------- Sec. 4.2, trajectories

MU, LAMBDA, DT, STEPS = -0.05, -1.0, 0.02, 50


def quadratic_trajectory(x):
    """App. A.12: the exact states at 0, dt, ..., 50 dt of x1' = mu x1,
    x2' = lambda (x2 - x1^2) from x (rows), as (k, 102) (x1, x2 at each time)."""
    out = []
    for s in DT * np.arange(STEPS + 1):
        out += [x[:, 0] * np.exp(MU * s), x[:, 1] * np.exp(LAMBDA * s) + x[:, 0] ** 2 * kappa(s)]
    return np.stack(out, axis=1)


def kappa(s):
    """The factor of x1(0)^2 in x2(s)."""
    return LAMBDA / (2 * MU - LAMBDA) * (np.exp(LAMBDA * s) - np.exp(2 * MU * s))


def best_affine_predictor():
    """The affine map closest to the trajectory in mean square for uniform x in
    [-0.5, 0.5]^2: x1^2 is replaced by its mean 1/12 (x1^2 is uncorrelated with x1, x2)."""
    s = DT * np.arange(STEPS + 1)
    W, b = np.zeros((2 * s.size, 2)), np.zeros(2 * s.size)
    W[0::2, 0], W[1::2, 1], b[1::2] = np.exp(MU * s), np.exp(LAMBDA * s), kappa(s) / 12
    return NeuralNetwork([W], [b])


def koopman(path=DATA):
    """Sec. 4.2: the 51-point trajectory predictor of the quadratic system, eps = 0.1. With
    the settings of the published code (no hidden layers) the Koopman autoencoder is an
    affine map, so its mean squared error is at least that of the best affine map."""
    lo, hi, eps = [-0.5, -0.5], [0.5, 0.5], 0.1
    print("\nSec. 4.2: trajectory predictor, eps = 0.1 (source: 99.03 % certified)")
    print(f"largest error of the least squares affine predictor: {abs(kappa(1.0)) / 6:.4f}")
    with np.load(path) as d:
        nets = {"least squares affine predictor": best_affine_predictor()}
        for k in sorted(k for k in d.files if k.startswith("Koopman/") and k.endswith("/W")):
            nets[f"trained, seed {k.split('/')[1]}"] = NeuralNetwork([d[k]], [d[k[:-1] + "b"]])
    z = np.random.default_rng(0).uniform(lo, hi, (20_000, 2))
    y = quadratic_trajectory(z)
    out = {}
    for name, net in nets.items():
        e = y - net(z)
        c = certify_error(quadratic_trajectory, net, lo, hi, eps)
        fine = certify_error(quadratic_trajectory, net, lo, hi, eps, cells=16)
        print(
            f"{name}: mean squared error {np.mean(e**2) / 0.25:.4f} (states scaled to [-1, 1]), "
            f"largest {np.abs(e).max():.3f}; within eps on {100 * np.mean(np.abs(e) <= eps):.1f} % "
            f"of the samples\n  certified {100 * c.fraction:.2f} %, {c.outputs.size} "
            f"counterexamples at {len(np.unique(c.counterexamples, axis=0))} points; "
            f"from a 16 x 16 grid {100 * fine.fraction:.2f} %"
        )
        out[name] = c
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", metavar="FOLDER", help="train the networks into FOLDER (hours)")
    ap.add_argument("--only", nargs="+", metavar="CASE", help="with --train: these cases")
    a = ap.parse_args()
    if a.train:
        train_all(a.train, a.only)
        return
    table_1(load())
    koopman()


if __name__ == "__main__":
    main()
