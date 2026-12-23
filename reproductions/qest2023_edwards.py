"""Three shapes of neural abstractions (Edwards, Giacobbe and Abate, QEST 2023, arXiv:2307.15546).

- Table 1: size and error of piecewise constant (a step layer), piecewise affine (ReLU) and
  sigmoid networks on six systems, 10 networks each. ddma trains its own networks with the
  source's layers and proves the errors. Piecewise constant networks appear twice: as found by the
  particle swarm of the source, and with the output layer replaced by the best one. The baseline
  (not in the source) has constant pieces on a plain grid, with no more pieces in 1-D and 2-D.
- Table 3 (App. B): error averaged over the pieces against one error for the whole domain.
- Fig. 3 and the task of Table 2: sets reached within 1 time unit through each shape. The source
  runs PHAVer, SpaceEx and Flow*; ddma follows the sets itself (``ddma.methods.inclusion_tube``).

The errors of the source are the largest sampled ones divided by 0.8 (authors' code); those of ddma
are proven and at most 2 % (10 % in 4-D) above the largest error met.

Not reproduced: Table 2 (times), the runs of the three tools, the success rates of Table 3.

Run:  python reproductions/qest2023_edwards.py          (about 30 s, 2 networks per row)
      python reproductions/qest2023_edwards.py --full   (10 networks, also 4-D and 6-D, 4 min)
      python reproductions/qest2023_edwards.py --train  (networks, about 5 min on 4 cores)
      python reproductions/qest2023_edwards.py --node FILE   (read the authors' node1.model)

``data/qest2023_edwards_node1.npz`` holds the weights of the authors' neural ODE NODE1, read from
the formula in ``experiments/node1/node1.model`` (github.com/aleccedwards/qest-na, MPL-2.0; the file
stays under that licence).
"""

import argparse
import ast
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from arxiv2025_mathiesen import _rows, non_lipschitz_1, non_lipschitz_2, water_tank  # noqa: E402

from ddma.core import Box  # noqa: E402
from ddma.methods.inclusion_tube import TubeFailure, inclusion_tube  # noqa: E402
from ddma.methods.neural_abstraction import (  # noqa: E402
    NeuralAbstraction,
    TaylorBounds,
    certify_error,
)
from ddma.methods.neural_network import (  # noqa: E402
    NeuralNetwork,
    fit_network,
    fit_step_network,
)
from ddma.methods.neural_regions import (  # noqa: E402
    PiecewiseAffineAbstraction,
    certify_region_errors,
    grid_regions,
    linear_regions,
    mesh_regions,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "qest2023_edwards_networks.npz"
NODE = HERE / "data" / "qest2023_edwards_node1.npz"


def tank(n):
    """The water tank with n tanks, App. A, eqs. (15) and (16)."""

    def f(x):
        y = [0.2 - np.sqrt(x[:, 0]), *(-x[:, i] for i in range(1, n - 1))]
        return _rows(*y, -sum(x[:, i] for i in range(n)) / n)

    return f


def node1():
    """The authors' neural ODE NODE1: tanh layers of 2, 10 and 2 neurons."""
    with np.load(NODE) as d:
        return NeuralNetwork(
            [d[f"W{k}"] for k in range(4)], [d[f"b{k}"] for k in range(4)], activation="tanh"
        )


X4 = ([0, 0.8, 0.8, 0.8], [0.01, 0.81, 0.81, 0.81])
X6 = ([0, 0.8, 0.8, 0.8, 0.7, 0.65], [0.01, 0.81, 0.81, 0.81, 0.71, 0.66])
#: name: (f, X, X0); X and X0 of NODE1 from the authors' code (not in the paper)
SYSTEMS = {
    "Water Tank": (water_tank, ([0], [2]), ([0], [0.01])),
    "Non-Lipschitz1": (non_lipschitz_1, ([0, -1], [1, 1]), ([0, 0], [0.01, 0.01])),
    "Non-Lipschitz2": (non_lipschitz_2, ([-1, -1], [1, 1]), ([-0.005, -0.5], [0.005, -0.49])),
    "Water Tank 4D": (tank(4), ([0] * 4, [1] * 4), X4),
    "Water Tank 6D": (tank(6), ([0] * 6, [1] * 6), X6),
    "NODE1": (node1() if NODE.exists() else None, ([-1, -1], [1, 1]), ([0.5, 0.5], [0.51, 0.51])),
}
#: (system, shape): (hidden layers, error min mean max (1-norm), pieces min mean max) in Table 1
TABLE_1 = {
    ("Water Tank", "PWC"): ((15,), (0.16, 0.22, 0.27), (4, 5.3, 6)),
    ("Water Tank", "PWA"): ((12,), (0.08, 0.09, 0.10), (6, 7.0, 8)),
    ("Water Tank", "Sig"): ((4,), (0.07, 0.07, 0.07), (1, 1, 1)),
    ("Non-Lipschitz1", "PWC"): ((20,), (0.97, 1.21, 1.47), (14, 26.5, 45)),
    ("Non-Lipschitz1", "PWA"): ((10,), (0.10, 0.12, 0.14), (6, 14.0, 20)),
    ("Non-Lipschitz1", "Sig"): ((4,), (0.05, 0.08, 0.10), (1, 1, 1)),
    ("Non-Lipschitz2", "PWC"): ((24,), (1.58, 1.97, 2.25), (55, 73.4, 94)),
    ("Non-Lipschitz2", "PWA"): ((12, 10), (0.11, 0.12, 0.13), (11, 23.8, 62)),
    ("Non-Lipschitz2", "Sig"): ((10,), (0.06, 0.08, 0.10), (1, 1, 1)),
    ("Water Tank 4D", "PWC"): ((25,), (2.47, 2.57, 2.69), (1, 1.5, 4)),
    ("Water Tank 4D", "PWA"): ((12,), (0.80, 0.80, 0.80), (4, 8.1, 18)),
    ("Water Tank 4D", "Sig"): ((7,), (0.35, 0.35, 0.35), (1, 1, 1)),
    ("Water Tank 6D", "PWA"): ((16,), (1.30, 1.30, 1.30), (11, 16.0, 25)),
    ("NODE1", "PWC"): ((20,), (1.59, 1.83, 2.12), (33, 63.1, 86)),
    ("NODE1", "PWA"): ((5,), (0.20, 0.20, 0.20), (4, 5.8, 7)),
    ("NODE1", "Sig"): ((3,), (0.20, 0.20, 0.20), (1, 1, 1)),
}
#: shape: (hidden layers, one error for all pieces, mean over the pieces) in Table 3
TABLE_3 = {"PWC": ((20,), 1.89, 1.20), "PWA": ((14, 12), 0.14, 0.07)}
#: training points of the piecewise constant networks, as in the authors' settings
SAMPLES = {"Water Tank": 1000, "Non-Lipschitz1": 2000, "Non-Lipschitz2": 1250,
           "Water Tank 4D": 15000, "NODE1": 1000}  # fmt: skip
SEEDS = range(10)
#: cells per axis of the grids with constant pieces: at most the printed mean number of pieces,
#: except for Water Tank 4D, where that is 1.5
GRIDS = {"Water Tank": (5,), "Non-Lipschitz1": (4, 6), "Non-Lipschitz2": (8, 9),
         "Water Tank 4D": (2, 2, 2, 2), "NODE1": (7, 9)}  # fmt: skip


# ------------------------------------------------------------------------------ networks


def jobs():
    """``(system, shape, hidden layers, seed)`` of every network; ``PWC*``: with the best output
    layer. One network of the 4-D system with a step layer (thousands of pieces)."""
    rows = [(name, shape, row[0]) for (name, shape), row in TABLE_1.items()]
    rows += [("Non-Lipschitz2", shape, row[0]) for shape, row in TABLE_3.items()]
    for name, shape, hidden in rows:
        for seed in SEEDS[:1] if (name, shape) == ("Water Tank 4D", "PWC") else SEEDS:
            yield name, shape, hidden, seed
            if shape == "PWC":
                yield name, "PWC*", hidden, seed


def _key(job):
    name, shape, hidden, seed = job
    return f"{name}/{shape}/{'x'.join(map(str, hidden))}/{seed}"


def _train(job):
    name, shape, hidden, seed = job
    f, X, _ = SYSTEMS[name]
    rng = np.random.default_rng(seed)
    if shape in ("PWC", "PWC*"):
        return fit_step_network(
            f, *X, hidden, rng=rng, samples=SAMPLES[name], refit=shape == "PWC*"
        )
    if shape == "Sig":
        return fit_network(
            f, *X, hidden, rng=rng, iterations=20_000, batch=512, rate=1e-2, scale="common",
            activation="sigmoid",
        )  # fmt: skip
    return fit_network(f, *X, hidden, rng=rng, iterations=20_000, batch=512, scale="common")


def train():
    from concurrent.futures import ProcessPoolExecutor

    todo, arrays = list(jobs()), {}
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for job, net in zip(todo, pool.map(_train, todo)):
            for k, (W, b) in enumerate(zip(net.weights, net.biases)):
                arrays[f"{_key(job)}/W{k}"] = W.astype("f4")
                arrays[f"{_key(job)}/b{k}"] = b.astype("f4")
    np.savez_compressed(DATA, **arrays)


def load_networks():
    """``{(system, shape, hidden layers, seed): network}`` as stored."""
    kind = {"PWC": "step", "PWC*": "step", "PWA": "relu", "Sig": "sigmoid"}
    out = {}
    with np.load(DATA) as d:
        for job in jobs():
            q = range(len(job[2]) + 1)
            out[job] = NeuralNetwork(
                [d[f"{_key(job)}/W{k}"] for k in q],
                [d[f"{_key(job)}/b{k}"] for k in q],
                activation=kind[job[1]],
            )
    return out


def store_node(path):
    """Read the weights of NODE1 from the formula in the authors' Flow* file."""
    sys.setrecursionlimit(100_000)
    text = Path(path).read_text()
    nodes = [
        ast.parse(re.search(rf"^x{i}' = (.*)$", text, re.M)[1], mode="eval").body for i in range(2)
    ]

    def linear(node):
        """A sum of numbers times variables or tanh terms: (constant, {term: (factor, node)})."""
        if isinstance(node, ast.List):  # the disturbance interval [-0, 0]
            return 0.0, {}
        if isinstance(node, ast.Constant):
            return float(node.value), {}
        if isinstance(node, ast.Name) or isinstance(getattr(node, "op", None), ast.Div):
            return 0.0, {ast.dump(node): (1.0, node)}
        if isinstance(node, ast.UnaryOp):
            c, d = linear(node.operand)
            return -c, {k: (-a, m) for k, (a, m) in d.items()}
        (c, d), (e, g) = linear(node.left), linear(node.right)
        if isinstance(node.op, ast.Mult):
            (c, d), (e, g) = ((e, g), (c, d)) if d else ((c, d), (e, g))
            assert not d
            return c * e, {k: (c * a, m) for k, (a, m) in g.items()}
        s = {ast.Add: 1, ast.Sub: -1}[type(node.op)]
        assert not set(d) & set(g)
        return c + s * e, {**d, **{k: (s * a, m) for k, (a, m) in g.items()}}

    def argument(node):
        """E of (-1 + exp(2 E)) / (1 + exp(2 E)) = tanh(E)."""
        up, down = (
            next(m for m in ast.walk(part) if isinstance(m, ast.Call))
            for part in (node.left, node.right)
        )
        assert ast.dump(up) == ast.dump(down) and up.args[0].left.value == 2
        return up.args[0].right

    weights, biases = [], []
    while True:
        rows = [linear(m) for m in nodes]
        terms = {k: m for _, d in rows for k, (_, m) in d.items()}
        last = all(isinstance(m, ast.Name) for m in terms.values())
        order = sorted(terms, key=lambda k: terms[k].id) if last else list(terms)
        weights.insert(0, np.array([[d.get(k, (0.0,))[0] for k in order] for _, d in rows]))
        biases.insert(0, np.array([c for c, _ in rows]))
        if last:
            break
        nodes = [argument(terms[k]) for k in order]
    np.savez(NODE, **{f"W{k}": W for k, W in enumerate(weights)},
             **{f"b{k}": b for k, b in enumerate(biases)})  # fmt: skip


# ----------------------------------------------------------------------------- the errors


def bounds_of(name):
    """Affine bounds of the system: of a network for NODE1, else Taylor models."""
    f = SYSTEMS[name][0]
    return f.linear_bounds if isinstance(f, NeuralNetwork) else TaylorBounds(f)


def slack(name):
    """Proven errors are at most this fraction above the largest error met."""
    return 0.1 if name.endswith("D") else 0.02


def sampled_bound(name, net):
    """The source's rule for one bound per output: the largest sampled error divided by 0.8. A
    part of the points has coordinates on the border of X."""
    f, (lo, hi), _ = SYSTEMS[name]
    rng = np.random.default_rng(0)
    x, s = rng.random((2, 400_000, len(lo)))
    x = np.where(s < 0.2, 0.0, np.where(s > 0.8, 1.0, x))
    x = np.asarray(lo) + x * (np.asarray(hi) - lo)
    return np.abs(net(x) - f(x)).max(axis=0) / 0.8


def pieces(name, regions, epsilon=None):
    """The abstraction with proven errors from given pieces."""
    f, X, _ = SYSTEMS[name]
    E = certify_region_errors(
        f, regions, epsilon, bounds=bounds_of(name), slack=slack(name), max_boxes=5_000_000
    )
    if not E.holds:
        raise RuntimeError(f"{name}: errors not proven")
    return PiecewiseAffineAbstraction(regions, E, *X, check_cover=False)


def prove(name, net):
    """The network with its proven error, per piece where it has pieces."""
    f, X, _ = SYSTEMS[name]
    if net.activation == "sigmoid":
        cert = certify_error(
            f, net, *X, bounds=bounds_of(name), slack=slack(name), max_boxes=5_000_000
        )
        if not cert.holds:
            raise RuntimeError(f"{name}: error not proven")
        return NeuralAbstraction(net, cert, continuous=True)
    # in 6 dimensions one given bound for all pieces: the search for the smallest takes hours
    eps = sampled_bound(name, net) if name == "Water Tank 6D" else None
    return pieces(name, linear_regions(net, *X), eps)


def size_and_errors(A):
    """``(pieces, largest error, mean error over the pieces)``, 1-norms over the outputs."""
    if isinstance(A, NeuralAbstraction):
        e = float(A.epsilon.sum())
        return 1, e, e
    return len(A.regions), float(A.errors.largest.sum()), float(A.epsilon.mean(axis=0).sum())


def best_constant(name):
    """1-norm of the error of the best single constant: half the range of every output, on a
    fine sample with the corners (exact for these systems up to the sample)."""
    f, (lo, hi), _ = SYSTEMS[name]
    q = {1: 100_001, 2: 401, 4: 17, 6: 5}[len(lo)]
    axes = np.meshgrid(*[np.linspace(a, b, q) for a, b in zip(lo, hi)], indexing="ij")
    y = np.asarray(f(np.stack([a.ravel() for a in axes], axis=1)))
    return float(0.5 * (y.max(axis=0) - y.min(axis=0)).sum())


def _prove_job(args):
    job, net = args
    t = time.perf_counter()
    A = prove(job[0], net)
    t = time.perf_counter() - t
    print(f"proved {_key(job)} in {t:.1f} s", file=sys.stderr, flush=True)
    return job, A, t


def abstractions(networks, full, workers):
    """Every abstraction of the run: ``{job: (abstraction, seconds)}``."""
    from concurrent.futures import ProcessPoolExecutor

    todo = [
        (job, net)
        for job, net in networks.items()
        if full or (job[3] < 2 and not job[0].endswith("D"))
    ]
    todo.sort(key=lambda j: not j[0][0].endswith("D"))  # the long ones first
    with ProcessPoolExecutor(workers) as pool:
        done = {job: (A, t) for job, A, t in pool.map(_prove_job, todo)}
    return {job: done[job] for job in networks if job in done}


def _spread(v):
    return min(v), sum(v) / len(v), max(v)


def _row(v, digits):
    return " ".join(f"{x:.{digits}f}".rjust(5) for x in v)


def table_1(done):
    print("Table 1: error bound (1-norm; min, mean, max) and number of pieces M (min, mean, max)")
    print("PWC*: PWC with the best output layer (ddma). Networks per row in the last column")
    print(
        f"{'system':15}{'shape':5}{'W':>6} |{'source: error':^19}{'M':^19}|{'ddma: error':^19}"
        f"{'M':^19}| n"
    )
    out = {}
    for (name, shape), (hidden, err, count) in TABLE_1.items():
        for s in (shape, "PWC*") if shape == "PWC" else (shape,):
            rows = [
                size_and_errors(A)
                for (n, k, h, _), (A, _) in done.items()
                if (n, k, h) == (name, s, hidden)
            ]
            if not rows:
                continue
            M, E, _ = zip(*rows)
            print(
                f"{name:15}{s:5}{'x'.join(map(str, hidden)):>6} | {_row(err, 2)} "
                f"{_row(count, 1)} | {_row(_spread(E), 2)} {_row(_spread(M), 1)} | {len(E)}"
            )
            out[name, s] = (E, M)
    return out


def baselines(full):
    print("\nConstant pieces without a network (ddma): largest error, 1-norm")
    print(f"{'system':15}{'one piece':>10} |{'grid, pieces':>13}{'error':>7}")
    out = {}
    for name, cells in GRIDS.items():
        if name.endswith("D") and not full:
            continue
        f, X, _ = SYSTEMS[name]
        M, e, _ = size_and_errors(pieces(name, grid_regions(f, *X, cells)))
        one = best_constant(name)
        print(f"{name:15}{one:10.2f} |{M:13d}{e:7.2f}")
        out[name] = (one, M, e)
    _, e, _ = size_and_errors(pieces("NODE1", mesh_regions(node1(), [-1, -1], [1, 1], 1)))
    print(
        f"NODE1 by interpolation on 2 triangles: error {e:.3f} (Table 1: 0.20 with 4 to 7 pieces)"
    )
    out["NODE1 mesh"] = e
    return out


def table_3(done):
    print("\nTable 3 (App. B), Non-Lipschitz2: one error for all pieces, and mean over the pieces")
    print(f"{'shape':6}{'W':>6} |{'source':^15}|{'ddma':^15}| ratio source, ddma")
    out = {}
    for shape, (hidden, one, mean) in TABLE_3.items():
        for s in (shape, "PWC*") if shape == "PWC" else (shape,):
            rows = [
                size_and_errors(A)[1:]
                for (n, k, h, _), (A, _) in done.items()
                if (n, k, h) == ("Non-Lipschitz2", s, hidden)
            ]
            a, b = np.mean(rows, axis=0)
            print(
                f"{s:6}{'x'.join(map(str, hidden)):>6} | {one:5.2f} {mean:6.2f}  | {a:5.2f} "
                f"{b:6.2f}  | {mean / one:.2f}, {b / a:.2f}"
            )
            out[s] = (a, b)
    return out


# ------------------------------------------------------------------------- reachable sets


def reach(name, bounds, step=0.01):
    """The sets reached up to time 1, or None when the search for them fails."""
    _, X, X0 = SYSTEMS[name]
    try:
        return inclusion_tube(bounds, Box(*X0), Box(*X), 1.0, step=step)
    except TubeFailure:
        return None


def reachable_sets(done):
    print("\nSets reached within 1 time unit (network 0 of each row): box around all of them")
    out = {}
    for name in SYSTEMS:
        cases = {
            s: next((A for (n, k, h, i), (A, _) in done.items() if (n, k, i) == (name, s, 0)), None)
            for s in ("PWC", "PWC*", "PWA", "Sig")
        }
        if not any(cases.values()):
            continue
        cases = {s: A.linear_bounds for s, A in cases.items() if A is not None}
        if name in GRIDS:
            f, X, _ = SYSTEMS[name]
            cases["grid"] = pieces(name, grid_regions(f, *X, GRIDS[name])).linear_bounds
        cases["no network"] = bounds_of(name)
        for s, bounds in cases.items():
            t = time.perf_counter()
            tube = reach(name, bounds)
            t = time.perf_counter() - t
            if tube is None:
                print(f"{name:15}{s:11} no result")
                out[name, s] = None
                continue
            lo, hi = tube.hull()
            lo, hi = np.nanmin(lo, axis=0), np.nanmax(hi, axis=0)
            box = " x ".join(f"[{a:.2f}, {b:.2f}]" for a, b in zip(lo, hi))
            print(f"{name:15}{s:11} {box}{'' if tube.inside else '  (meets the border of X)'}")
            print(f"(timing) {name} {s}: {t:.2f} s")
            out[name, s] = (lo, hi, tube.inside)
    print("Fig. 3, Non-Lipschitz2, read off the pictures: PWC [-0.6, 0.45] x [-0.8, 0.65],")
    print("PWA [-0.3, 0] x [-0.5, 0.2], Sig [-0.3, 0] x [-0.5, 0.1]")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true", help="train the stored networks again")
    ap.add_argument("--node", metavar="FILE", help="read the authors' node1.model")
    ap.add_argument("--full", action="store_true", help="all networks, also in 4 and 6 dimensions")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.node:
        store_node(a.node)
    if a.train:
        train()
    if a.node or a.train:
        return
    done = abstractions(load_networks(), a.full, a.workers)
    table_1(done)
    baselines(a.full)
    table_3(done)
    reachable_sets(done)
    print(f"(timing) longest proof: {max(t for _, t in done.values()):.1f} s")


if __name__ == "__main__":
    main()
