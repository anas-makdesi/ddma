"""Networks that store a grid abstraction and its controller (Majumdar, Salamati and
Soudjani 2023).

Tables 2 and 3 of the source: six systems whose grid abstraction is replaced by a network,
forward and backward in time, with the regression method (Sec. 3.1) and the classification
method (Sec. 3.2). Table 4: controllers replaced by a network and a table (Sec. 4). The
networks are trained by ddma (ReLU, much smaller than the source's) and kept in
``data/tecs2023_majumdar.npz``; this script checks every one of them at **every** pair of
cell and input, which is what the guarantee rests on.

Grids, sampling times and growth matrices are those of the authors' code
(github.com/msalamati/Neural-Representation, commit a89ab44), which give the numbers of
pairs printed in the tables; Table 1 of the source prints other cell sizes, input spacings,
sampling times and angle ranges for some systems (see docs/methods/majumdar2023neural.md).

    python reproductions/tecs2023_majumdar.py            # 2D and 3D car, pendulum (1 min)
    python reproductions/tecs2023_majumdar.py --full     # all six (the 5D car: 30.7 million pairs)
    python reproductions/tecs2023_majumdar.py --train KEY FOLDER   # train one network again
    python reproductions/tecs2023_majumdar.py --collect FOLDER     # pack them into the data file

Source: `majumdar2023neural`, Sec. 5, Tables 1-4.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import ddma
from ddma.core import Assumption, Box, Citation
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.network_compression import (
    CompressedAbstraction,
    OracleBoxes,
    PredecessorBoxes,
    candidate_reach_avoid,
    compress_controller,
    compress_corners,
    compress_indices,
    mismatch_rate,
)
from ddma.methods.neural_network import NeuralNetwork

DATA = Path(__file__).resolve().parent / "data" / "tecs2023_majumdar.npz"
PI = np.pi


def _car3(z, u):
    return [u[:, 0] * np.cos(z[:, 2]), u[:, 0] * np.sin(z[:, 2]), u[:, 1]]


def _car4(z, u):
    return [z[:, 3] * np.cos(z[:, 2]), z[:, 3] * np.sin(z[:, 2]), u[:, 0], u[:, 1]]


def _car5(z, u):
    return [z[:, 3] * np.cos(z[:, 2]), z[:, 3] * np.sin(z[:, 2]), z[:, 4], u[:, 0], u[:, 1]]


def _tora(z, u):
    return [z[:, 1], -z[:, 0] + 0.1 * np.sin(z[:, 2]), z[:, 3], u[:, 0]]


def _growth3(u):
    return [[0, 0, abs(u[0])], [0, 0, abs(u[0])], [0, 0, 0]]


#: dynamics f(x, u) and the growth matrix of the authors' code
MODELS = {
    "2D car": (lambda z, u: [u[:, 0], u[:, 1]], lambda u: np.zeros((2, 2))),
    "3D car": (_car3, _growth3),
    "4D car": (_car4, lambda u: [[0, 0, 1, 1], [0, 0, 1, 1], [0] * 4, [0] * 4]),
    "5D car": (
        _car5,
        lambda u: [[0, 0, 1, 1, 0], [0, 0, 1, 1, 0], [0, 0, 0, 0, 1], [0] * 5, [0] * 5],
    ),
    "Inverted pendulum": (
        lambda z, u: [z[:, 1], np.sin(z[:, 0]) + 8 * u[:, 0]],
        lambda u: [[0, 1], [1, 0]],
    ),
    "TORA": (_tora, lambda u: [[0, 1, 0, 0], [1, 0, 0.1, 0], [0, 0, 1, 0], [0] * 4]),
}  # fmt: skip

ROAD, ONE, TWO = [(0, 5)] * 2, [(-1.1, 1.1)], [(-1.1, 1.1)] * 2
GOAL = [(3.2, 4.8)] * 2
ANY = (-np.inf, np.inf)
#: X, U, cell size, input spacing, sampling time, target
SYNTHESIS = {
    "2D car": (ROAD, TWO, 0.05, 0.23, 0.4, GOAL),
    "3D car": ([*ROAD, (-1.6, 1.6)], TWO, 0.2, 0.3, 0.3, [*GOAL, (-PI / 4 - 0.5, PI / 4 + 0.5)]),
    "4D car": ([*ROAD, (-1.6, 1.6), (-1.1, 1.1)], TWO, 0.2, 0.3, 0.3, [*GOAL, ANY, ANY]),
    "5D car": ([*ROAD, (-0.9, 0.9), *TWO], TWO, 0.2, 0.3, 0.5, [*GOAL, ANY, ANY, ANY]),
    "Inverted pendulum": ([(-PI, PI), (-2, 2)], ONE, 0.1, 0.3, 0.05, [(-0.5, 0.5), (-1, 1)]),
    "TORA": ([(-2, 2)] * 4, ONE, 0.2, 0.2, 0.5, [(-1, 1)] * 4),
}
#: the same for Table 4, and the number of parts into which the code cuts each cell's side
DEPLOYMENT = {
    "2D car": ([(-0.025, 10.025)] * 2, [(-1.2, 1.2)] * 2, 0.05, 0.3, 0.4, GOAL, 2),
    "3D car": (
        [(-0.1, 10.1)] * 2 + [(-3.6, 3.6)], [(-1.2, 1.2)] * 2, 0.2, 0.3, 0.3, [*GOAL, ANY], 2,
    ),
    "Inverted pendulum": (
        [(-3.505, 3.505), (-2.005, 2.005)], [(-1.15, 1.15)], 0.01, 0.3, 0.01,
        [(-0.5, 0.5), (-1, 1)], 1,
    ),
    # the target of the authors' synthesis code; the paper prints [-1, 1]^4
    "TORA": (
        [(-2.05, 2.05)] * 4, [(-1.15, 1.15)], 0.1, 0.3, 0.5, [(-1, 1), ANY, ANY, ANY], 2,
    ),
}  # fmt: skip

#: printed: pairs, d_F, d_B and M_T (kB) of Table 2; the largest entry of e_F and e_B
TABLE2 = {
    "2D car": (810000, 0.681, 0.964, 7.76e4, 0.0158, 0.0281),
    "3D car": (451584, 0.711, 0.785, 1.35e5, 0.0226, 0.0248),
    "4D car": (4967424, 0.424, 0.287, 5.58e6, 0.0240, 0.0205),
    "5D car": (30735936, 0.534, 0.425, 3.64e8, 0.0222, 0.0245),
    "Inverted pendulum": (17360, 0.650, 0.561, 2.27e4, 0.0344, 0.0297),
    "TORA": (1433531, 0.434, 0.415, 1.57e7, 0.0267, 0.0303),
}
#: printed: err_F, err_B, d_F, d_B, M_F + M_B (kB) of Table 3
TABLE3 = {
    "2D car": (2.75e-2, 3.27e-2, 2.65e-2, 2.93e-2, 1.33e4),
    "3D car": (2.71e-4, 2.21e-6, 3.71e-5, 9.47e-7, 1.91e4),
    "4D car": (6.24e-4, 0, 2.84e-4, 0, 2.37e4),
    "5D car": (3.41e-5, 5.33e-8, 3.21e-5, 2.19e-8, 3.27e4),
    "Inverted pendulum": (6.03e-2, 5.85e-2, 0, 0, 2.08e4),
    "TORA": (1.27e-1, 1.26e-1, 1.55e-1, 1.48e-1, 2.38e4),
}
#: printed: |C|, err_C, M_C and the compressed size (kB) of Table 4, and n + m
TABLE4 = {
    "2D car": (2.15e6, 1.85e-5, 2.75e5, 1.21e3, 4),
    "3D car": (2.87e6, 2.16e-3, 4.65e5, 1.05e3, 5),
    "4D car": (9.35e7, 3.63e-2, 2.24e6, 1.35e3, 6),
    "5D car": (1.69e9, 4.51e-3, 4.71e7, 1.48e3, 7),
    "Inverted pendulum": (8.16e5, 1.08e-3, 7.83e4, 8.92e2, 3),
    "TORA": (4.78e7, 3.78e-4, 7.65e6, 8.92e2, 5),
}
#: hidden layers and iterations: regression, classification, controller
TRAINING = {
    "2D car": (((16,), 20000), ((8,), 20000), ((64, 64, 64), 40000)),
    "3D car": (((48, 48, 48), 60000), ((64, 64), 60000), ((96, 96, 96), 60000)),
    "4D car": (((64, 64), 60000), ((64, 64), 60000), None),
    "5D car": (((64, 64), 60000), ((64, 64), 60000), None),
    "Inverted pendulum": (((64, 64), 60000), ((64, 64), 60000), ((64, 64, 64), 40000)),
    "TORA": (((64, 64), 60000), ((64, 64), 60000), ((64, 64, 64), 20000)),
}


class ReachBoxes:
    """The authors' boxes: the state reached from the cell centre, plus and minus
    ``expm(|L| tau) eta / 2`` (``sign`` -1: backwards in time). Runge-Kutta, four steps."""

    name = "centre trajectory and growth matrix"
    sources = (Citation("majumdar2023neural", "Sec. 5"),)

    def __init__(self, model, eta, tau, sign=1):
        self.f, self.L = MODELS[model]
        self.eta, self.tau, self.sign = eta, tau, sign

    def assumption(self):
        return Assumption("growth_inequality", self.sources[0])

    def box_image(self, lo, hi, u):
        def f(z):
            return self.sign * np.stack(self.f(z, u), axis=1)

        z, h = 0.5 * (lo + hi), self.tau / 4
        for _ in range(4):
            a = f(z)
            b = f(z + 0.5 * h * a)
            c = f(z + 0.5 * h * b)
            z = z + h / 6 * (a + 2 * b + 2 * c + f(z + h * c))
        points, at = np.unique(u, axis=0, return_inverse=True)
        half = np.full(z.shape[1], 0.5 * self.eta)
        r = np.stack([expm(np.asarray(self.L(v), float) * self.tau) @ half for v in points])
        r = r[np.ravel(at)]
        return z - r, z + r


def pairs(name, setting=None, sign=1):
    """The boxes of all pairs of a system, forward or backward in time."""
    X, U, eta, eta_u, tau, *_ = (setting or SYNTHESIS)[name]
    # the code's number of cells, with its rounding (24 cells of 0.2 on [0, 5], 19 on [-2, 2]):
    # what is left at the upper end is dropped
    K = [int(np.floor((b - a - eta) / eta + 1)) for a, b in X]
    lo = np.array([a for a, _ in X], float)
    grid = RectangularPartition.uniform(lo, lo + eta * np.array(K), K)
    axes = [a + eta_u * (np.arange(int(np.floor((b - a - eta_u) / eta_u + 1))) + 0.5) for a, b in U]
    points = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)
    return OracleBoxes(ReachBoxes(name, eta, tau, sign), grid, points)


def target(data, goal):
    """Cells inside the target box."""
    lo, hi = data.cells(np.arange(data.n_q))
    g = np.array(goal, float)
    return np.all((lo >= g[:, 0] - 1e-9) & (hi <= g[:, 1] + 1e-9), axis=1)


def controller(name):
    """The reach controller of Table 4 on the uncut cells (the target of the synthesis
    experiments; the source does not state the one of Table 4)."""
    d = pairs(name, DEPLOYMENT)
    grid = d.grid
    A = build_oracle_abstraction(d.oracle, Box(grid.lo, grid.hi), d.points, list(grid.shape))
    return ddma.reach_avoid(A, target(d, DEPLOYMENT[name][5]))


def cells_counted(data, boxes, clamp=False):
    """Transitions of all pairs as the source counts them, half-open cells. For the memory
    M_T: all grid cells that a box reaches, also those outside X. ``clamp``: indices
    clamped to X, as the authors' script for the mismatch rates does."""
    eta = data.grid.edges[0][1] - data.grid.edges[0][0]
    total = 0
    for _, q, p in data.chunks():
        lo, hi = boxes(q, p)
        f = np.floor((lo - data.grid.lo) / eta + 1e-9)
        g = np.floor((hi - data.grid.lo) / eta + 1e-9)
        if clamp:
            f, g = np.clip(f, 0, data.shape - 1), np.clip(g, 0, data.shape - 1)
        total += int(np.prod(g - f + 1, axis=1).sum())
    return total


def keys():
    """One key per network: method (R, I, C), direction (F, B) and system."""
    out = [f"{a}{b} {n}" for n in SYNTHESIS for a in "RI" for b in "FB"]
    return out + [f"C {n}" for n in DEPLOYMENT]


def train(key):
    """Train the network of one key."""
    kind, name = key.split(" ", 1)
    rng = np.random.default_rng(2023)
    hidden, iterations = TRAINING[name]["RIC".index(kind[0])]
    how = {"rng": rng, "hidden": hidden, "iterations": iterations, "batch": 512, "rate": 0.01}
    if kind == "C":
        return compress_controller(controller(name), **{**how, "rate": 0.005}).network
    d = pairs(name, sign=1 if kind[1] == "F" else -1)
    if kind[0] == "R":
        return compress_corners(d, **how).network
    return compress_indices(d, head="nearest", **how).network


def load(key):
    """A stored network."""
    with np.load(DATA) as f:
        L = sum(k.startswith(f"{key}/W") for k in f.files)
        return NeuralNetwork(*([f[f"{key}/{a}{i}"] for i in range(L)] for a in "Wb"))


def check(key):
    """The numbers of one network, from all pairs."""
    kind, name = key.split(" ", 1)
    net = load(key)
    if kind == "C":
        c = controller(name)
        s = compress_controller(c, network=net)
        return key, s.error_rate, int(c.allowed.sum()), s.n_bytes / 1e3, s.n_defined
    d = pairs(name, sign=1 if kind[1] == "F" else -1)
    if kind[0] == "I":
        s = compress_indices(d, network=net)
        return key, s.error_rate, mismatch_rate(d, s), s.n_bytes / 1e3
    s = compress_corners(d, network=net)

    def true(q, p):
        return d.boxes(q, p)[1:]

    extra = cells_counted(d, s.boxes, clamp=True) / cells_counted(d, true, clamp=True) - 1
    memory = 4e-3 * cells_counted(d, true) * (2 * len(d.shape) + d.points.shape[1])
    size = s.n_bytes / 1e3
    return key, float(s.error.max()), extra, size, d.n_pairs, memory, mismatch_rate(d, s)


def synthesis(name):
    """Alg. 3 on the regression networks: winning cells of the abstraction itself, of the
    network by the fixed point, by Alg. 3 with all candidates kept, and as printed."""
    d = pairs(name)
    grid = d.grid
    A = build_oracle_abstraction(d.oracle, Box(grid.lo, grid.hi), d.points, list(grid.shape))
    goal = target(d, SYNTHESIS[name][5])
    out = [int(ddma.reach_avoid(A, goal).domain.sum())]
    forward = compress_corners(d, network=load(f"RF {name}"))
    back = PredecessorBoxes(d)
    backward = compress_corners(back, network=load(f"RB {name}"))
    small = CompressedAbstraction(forward, A)
    out.append(int(ddma.reach_avoid(small.expand(), goal).domain.sum()))
    for keep in (True, False):
        c = candidate_reach_avoid(small, backward, goal, keep_candidates=keep)
        out.append(int(c.domain.sum()))
    return name, d.n_q, *out


def leaving():
    """What eqs. (9), (19) of the source allow, on its 3D car: only the cells of X that a box
    meets are compared with the cells won so far, so the part of a box outside X is ignored. The
    authors' regression code accepts boxes that stick out by up to about one cell; that rule
    is used here, on the abstraction itself (no network) and on all 25 x 25 x 16 cells of X. One
    noise-free run starts at a random point of each winning cell outside the target and
    takes the first allowed input. Returns the number of cells, the winning cells, the runs, the
    runs that leave X, and those that leave the road [0, 5]^2."""
    name = "3D car"
    X, *rest = SYNTHESIS[name]
    d = pairs(name, {name: ([(a, b + 1e-9) for a, b in X], *rest)})
    grid, K = d.grid, d.shape
    A = build_oracle_abstraction(d.oracle, Box(grid.lo, grid.hi), d.points, list(grid.shape))
    eta = (grid.hi - grid.lo) / K
    for _, q, p in d.chunks():
        _, lo, hi = d.boxes(q, p)
        _, A.first[q, p], A.last[q, p] = d.cells_met(lo, hi)
        near = (np.floor((lo - grid.lo) / eta) >= -1) & (np.floor((hi - grid.lo) / eta) <= K)
        A.enabled[q, p] = np.all(near & (hi > grid.lo) & (lo < grid.hi), axis=1)
    goal = target(d, SYNTHESIS[name][5])
    ctrl = ddma.reach_avoid(A, goal)
    lo, hi = d.cells(np.flatnonzero(ctrl.domain & ~goal))
    x = lo + (hi - lo) * np.random.default_rng(0).random(lo.shape)
    n, left, road = len(x), 0, 0
    for _ in range(int(ctrl.value[ctrl.domain].max())):
        q = np.ravel_multi_index(tuple(((x - grid.lo) / eta).astype(int).T), tuple(K))
        x, q = x[~goal[q]], q[~goal[q]]
        if not len(x):
            break
        a, b = d.oracle.box_image(x, x, d.points[ctrl.allowed[q].argmax(axis=1)])
        x = 0.5 * (a + b)
        out = (x < grid.lo) | (x >= grid.hi)
        left += int(out.any(axis=1).sum())
        road += int(out[:, :2].any(axis=1).sum())
        x = x[~out.any(axis=1)]
    return d.n_q, int(ctrl.domain.sum()), n, left, road


def report(full=False, jobs=2):
    small = ["2D car", "3D car", "Inverted pendulum"]
    names = list(SYNTHESIS) if full else small
    todo = [k for k in keys() if k.split(" ", 1)[1] in names]
    with ProcessPoolExecutor(jobs) as pool:
        res = {r[0]: r[1:] for r in pool.map(check, todo[::-1])}
        syn = list(pool.map(synthesis, [*small, "TORA"] if full else small))
        cells, won, runs, left, road = pool.submit(leaving).result()
    print("Table 2, regression: e = largest entry of the error, d = extra / true transitions")
    print("(printed values in brackets; M_T in kB, networks in kB, forward + backward)")
    for n in names:
        f, b, t = res[f"RF {n}"], res[f"RB {n}"], TABLE2[n]
        assert f[3] == t[0]
        print(
            f"  {n:18s} pairs {f[3]:8d}  e_F {f[0]:.4f} ({t[4]:.4f})  e_B {b[0]:.4f} ({t[5]:.4f})"
            f"  d_F {f[1]:.3f} ({t[1]:.3f})  d_B {b[1]:.3f} ({t[2]:.3f})"
            f"  M_T {f[4]:.3g} ({t[3]:.3g})  networks {f[2] + b[2]:.1f} (488)"
        )
    print("  the same measure as in Table 3 below (enabled pairs, closed cells): d_F, d_B")
    for n in names:
        print(f"  {n:18s} {res[f'RF {n}'][5]:.3f}  {res[f'RB {n}'][5]:.3f}")
    print("\nTable 3, classification: err = part of the pairs in the table")
    print("(size in kB with the tables, which the source leaves out)")
    for n in names:
        f, b, t = res[f"IF {n}"], res[f"IB {n}"], TABLE3[n]
        print(
            f"  {n:18s} err_F {f[0]:.2e} ({t[0]:.2e})  err_B {b[0]:.2e} ({t[1]:.2e})"
            f"  d_F {f[1]:.2e} ({t[2]:.2e})  d_B {b[1]:.2e} ({t[3]:.2e})"
            f"  size {f[2] + b[2]:.1f} ({t[4]:.3g})"
        )
    print("\nTable 4, controllers: |C| pairs, err_C = part of the cells in the table")
    for n, t in TABLE4.items():
        unit = t[2] * 1e3 / (t[0] * t[4])
        print(f"  {n:18s} printed M_C is {unit:5.2f} bytes per number", end="")
        if f"C {n}" in res:
            r, k = res[f"C {n}"], DEPLOYMENT[n][6] ** len(DEPLOYMENT[n][0])
            print(
                f"  |C| {r[1] * k:.3g} ({t[0]:.3g})  err_C {r[0]:.2e} ({t[1]:.2e})"
                f"  size {r[2]:.0f} kB ({t[3]:.3g})",
                end="",
            )
        print()
    print("\nReach synthesis (Alg. 3) on the regression networks: winning cells")
    for n, q, a, b, c, e in syn:
        print(f"  {n:18s} of {q}: abstraction {a}, network {b}, Alg. 3 {c}, as printed {e}")
    print("\nThe source's rule for boxes that stick out of X, on the abstraction itself")
    print(f"  3D car: {won} of {cells} cells win; of {runs} runs {left} leave X, {road} the road")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="all six systems")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--train", nargs=2, metavar=("KEY", "FOLDER"))
    ap.add_argument("--collect", metavar="FOLDER")
    args = ap.parse_args()
    if args.train:
        key, folder = args.train
        net = train(key)
        arrays = {f"{key}/W{i}": W.astype(np.float32) for i, W in enumerate(net.weights)}
        arrays |= {f"{key}/b{i}": b.astype(np.float32) for i, b in enumerate(net.biases)}
        np.savez(Path(folder) / f"{key.replace(' ', '_')}.npz", **arrays)
    elif args.collect:
        arrays = {}
        for p in sorted(Path(args.collect).glob("*.npz")):
            with np.load(p) as f:
                arrays |= {k: f[k] for k in f.files}
        np.savez_compressed(DATA, **arrays)
    else:
        report(args.full, args.jobs)


if __name__ == "__main__":
    main()
