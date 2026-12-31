"""Neural abstractions (Abate, Edwards and Giacobbe, NeurIPS 2022, arXiv:2301.11683).

- Table 1: six systems, safety up to time T proven through a ReLU network, its linear pieces
  and an error per piece. ddma's own networks (the source's layers), and
  the six models the authors publish. The source runs SpaceEx on a hybrid automaton; ddma
  follows the sets itself (``ddma.methods.inclusion_tube``). The last column gives ddma's
  answer without any network.
- A run of the published exponential model that reaches the unsafe set, and what is wrong in
  the published steam governor model.
- Table 2 (App. B.1): largest error (2-norm) of networks and of interpolation on a simplicial
  mesh, with the source's formula and with the error ddma proves for the same mesh.

Not reproduced: every column of SpaceEx and Flow*, all times, the dReal proofs, Table 3.

Run:  python reproductions/neurips2022_abate.py          (about 40 s, Table 2: meshes only)
      python reproductions/neurips2022_abate.py --full    (about 2.5 min, all of Table 2)
      python reproductions/neurips2022_abate.py --train   (networks, about 10 min on 4 cores)
      python reproductions/neurips2022_abate.py --models FOLDER   (read the authors' XML files)

``data/neurips2022_abate_models.npz`` holds the numbers of the authors' model files
``experiments/*/*-model.xml`` (github.com/aleccedwards/neural-abstractions-nips22, MPL-2.0; the
file stays under that licence).
"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from arxiv2025_mathiesen import (  # noqa: E402
    exponential,
    jet_engine,
    non_lipschitz_1,
    non_lipschitz_2,
    steam_governor,
    water_tank,
)
from arxiv2025_mathiesen import load as load_2025  # noqa: E402

from ddma.core import Box  # noqa: E402
from ddma.core.geometry.polytope import Polytope  # noqa: E402
from ddma.methods.inclusion_tube import TubeFailure, inclusion_tube  # noqa: E402
from ddma.methods.neural_abstraction import TaylorBounds, certify_error  # noqa: E402
from ddma.methods.neural_network import NeuralNetwork, fit_network  # noqa: E402
from ddma.methods.neural_regions import (  # noqa: E402
    LinearRegion,
    PiecewiseAffineAbstraction,
    certify_region_errors,
    linear_regions,
    mesh_regions,
    read_spaceex,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "neurips2022_abate_networks.npz"
MODELS = HERE / "data" / "neurips2022_abate_models.npz"

#: name: (f, X, X0, unsafe set, T, hidden layers, pieces in Table 1, name of the authors' folder,
#: key of the network of the 2025 reproduction)
TABLE_1 = {
    "Jet Engine": (
        jet_engine, ([-1, -1], [1, 1]), ([0.45, -0.60], [0.50, -0.55]),
        ([0.3, 0.5], [0.35, 0.6]), 1.5, (10, 16), 8, "jet", "JetEngine/small",
    ),
    "Steam Governor": (
        steam_governor, ([-1] * 3, [1] * 3), ([0.70, -0.05, 0.70], [0.75, 0.05, 0.75]),
        ([0.5, -0.4, 0.7], [0.6, -0.3, 0.8]), 2.0, (12,), 29, "steam", "SteamGovernor/small",
    ),
    "Exponential": (
        exponential, ([-1, -1], [1, 1]), ([0.45, 0.86], [0.50, 0.91]),
        ([0.3, 0.5], [0.4, 0.6]), 1.0, (14, 14), 12, "nest", "Exponential/small",
    ),
    "Water Tank": (
        water_tank, ([0], [2]), ([0], [0.01]), ([2], [np.inf]), 2.0, (12,), 6, "watertank", None,
    ),
    "Non-Lipschitz 1": (
        non_lipschitz_1, ([0, -1], [1, 1]), ([0, 0], [0.05, 0.10]),
        ([0.35, 0.1], [0.45, 0.2]), 1.4, (10,), 12, "nl1", "NonLipschitzVectorField1/small",
    ),
    "Non-Lipschitz 2": (
        non_lipschitz_2, ([-1, -1], [1, 1]), ([-0.025, -0.9], [0.025, -0.85]),
        ([-0.05, -0.8], [0.05, -0.7]), 1.5, (12, 10), 32, "nl2", "NonLipschitzVectorField2/small",
    ),
}  # fmt: skip

#: (system, hidden layers): (pieces, mean, largest, smallest error, success ratio) in Table 2
TABLE_2 = {
    ("Jet Engine", (10,)): (9, 0.11, 0.22, 0.040, 1.0),
    ("Jet Engine", (10, 10)): (27, 0.077, 0.17, 0.040, 1.0),
    ("Jet Engine", (15, 15)): (61, 0.058, 0.071, 0.053, 1.0),
    ("Steam Governor", (10,)): (27, 0.27, 0.37, 0.21, 1.0),
    ("Steam Governor", (20,)): (236, 0.18, 0.27, 0.15, 1.0),
    ("Exponential", (10,)): (9, 0.29, 0.40, 0.22, 0.5),
    ("Exponential", (20,)): (30, 0.19, 0.22, 0.13, 0.9),
    ("Exponential", (20, 20)): (75, 0.15, 0.22, 0.071, 1.0),
}
#: (system, cells per axis): (pieces, error) in Table 2
MESH = {
    ("Jet Engine", 2): (8, 1.33),
    ("Jet Engine", 4): (32, 0.33),
    ("Jet Engine", 8): (128, 0.083),
    ("Steam Governor", 2): (24, 3.58),
    ("Steam Governor", 4): (192, 0.89),
    ("Exponential", 2): (8, 13.7),
    ("Exponential", 4): (32, 3.44),
    ("Exponential", 8): (128, 0.86),
}
SEEDS = range(10)


# ------------------------------------------------------------------------------ networks


def _key(name, hidden, seed):
    return f"{name}/{'x'.join(map(str, hidden))}/{seed}"


def _train(job):
    name, hidden, seed = job
    f, (lo, hi) = TABLE_1[name][:2]
    net = fit_network(
        f, lo, hi, hidden, rng=np.random.default_rng(seed), iterations=40_000, scale="common"
    )
    print("trained", *job, flush=True)
    return net


def train():
    """Train the water tank network of Table 1 and the 80 networks of Table 2."""
    from concurrent.futures import ProcessPoolExecutor

    jobs = [("Water Tank", (12,), 0)]
    jobs += [(name, hidden, s) for name, hidden in TABLE_2 for s in SEEDS]
    arrays = {}
    with ProcessPoolExecutor(os.cpu_count()) as pool:
        for job, net in zip(jobs, pool.map(_train, jobs)):
            for k, (W, b) in enumerate(zip(net.weights, net.biases)):
                arrays[f"{_key(*job)}/W{k}"] = W.astype("f4")
                arrays[f"{_key(*job)}/b{k}"] = b.astype("f4")
    np.savez_compressed(DATA, **arrays)


def load_networks():
    """``{(system, hidden layers, seed): network}`` as stored."""
    with np.load(DATA) as d:
        jobs = [("Water Tank", (12,), 0), *((*c, s) for c in TABLE_2 for s in SEEDS)]
        return {
            job: NeuralNetwork(
                [d[f"{_key(*job)}/W{k}"] for k in range(len(job[1]) + 1)],
                [d[f"{_key(*job)}/b{k}"] for k in range(len(job[1]) + 1)],
            )
            for job in jobs
        }


def store_models(folder):
    """Keep the numbers of the authors' XML files."""
    arrays = {}
    for name, (_, X, *_, key, _) in TABLE_1.items():
        regions, eps, switches = read_spaceex(Path(folder) / key / f"{key}-model.xml", *X)
        arrays[f"{name}/eps"], arrays[f"{name}/switches"] = eps, np.array(switches)
        for i, r in enumerate(regions):
            for part, v in (("H", r.polytope.H), ("k", r.polytope.k), ("A", r.A), ("b", r.b)):
                arrays[f"{name}/{i}/{part}"] = v
    np.savez_compressed(MODELS, **arrays)


def load_models():
    """``{system: (regions, error bounds)}`` of the authors' models, cut to X."""
    out = {}
    with np.load(MODELS) as d:
        for name in TABLE_1:
            eps = d[f"{name}/eps"]
            regions = []
            for i in range(len(eps)):
                P = Polytope(d[f"{name}/{i}/H"], d[f"{name}/{i}/k"])
                A, b = d[f"{name}/{i}/A"], d[f"{name}/{i}/b"]
                regions.append(LinearRegion(P, A, b, (), *P.chebyshev_ball()))
            out[name] = regions, eps
    return out


# ------------------------------------------------------------------------------- Table 1

#: time step and parts of the initial set per axis, tried in this order
STEPS = ((0.02, 1), (0.01, 1), (0.005, 2), (0.0025, 4))


def safe(name, bounds):
    """``(proven, step, parts)``: the first setting that proves safety, else the last one."""
    _, X, X0, bad, T, *_ = TABLE_1[name]
    for step, parts in STEPS:
        try:
            tube = inclusion_tube(bounds, Box(*X0), Box(*X), T, step=step, parts=parts)
        except TubeFailure:
            continue
        if tube.misses(Box(*bad)):
            return True, step, parts
    return False, step, parts


def _answer(result):
    return "yes" if result[0] else "not proven"


def table_1(networks, models):
    print("Table 1: no run from X0 meets the unsafe set up to time T while it stays in X")
    print(
        f"{'':16}|{'source':^13}|{'own network':^38}|{'published model':^38}|{'no network':^10}\n"
        f"{'system':16}|{'pieces':>6} {'safe':>5} |{'pieces':>6} {'largest errors':>19} "
        f"{'safe':>10} |{'pieces':>6} {'errors as printed':>19} {'safe':>10} | safe"
    )
    stored = load_2025()
    out = {}
    for name, (f, X, _, _, _, hidden, pieces, _, key) in TABLE_1.items():
        t = time.perf_counter()
        net = networks[name, hidden, 0] if key is None else stored[key]
        own = PiecewiseAffineAbstraction.from_network(f, net, *X)
        t1 = time.perf_counter()
        r_own = safe(name, own.linear_bounds)
        t2 = time.perf_counter()
        regions, eps = models[name]
        errors = certify_region_errors(f, regions, eps)
        if errors.holds:
            theirs = PiecewiseAffineAbstraction(regions, errors, *X)
            r_model = safe(name, theirs.linear_bounds)
            text = _answer(r_model)
        else:
            r_model, text = None, "wrong"
        t3 = time.perf_counter()
        r_f = safe(name, TaylorBounds(f))
        t4 = time.perf_counter()

        def short(e):
            return " ".join(f"{v:.3f}" for v in e)

        print(
            f"{name:16}|{pieces:6d} {'yes':>5} |{len(own.regions):6d} "
            f"{short(own.errors.largest):>19} {_answer(r_own):>10} |{len(regions):6d} "
            f"{short(eps.max(axis=0)):>19} {text:>10} | {_answer(r_f)}"
        )
        print(
            f"(timing) {name}: pieces and errors {t1 - t:.2f} s, sets {t2 - t1:.2f} s; "
            f"published model {t3 - t2:.2f} s; without network {t4 - t3:.2f} s"
        )
        out[name] = {"own": r_own, "model": r_model, "f": r_f, "abstraction": own}
    return out


# ------------------------------------------------------------- the two published models


def exponential_run(models, dt=1e-3):
    """A run of the published exponential model (in floating point, Runge-Kutta 4 with a
    constant disturbance inside the printed bounds) into the unsafe set:
    ``(times, states, piece at each time)``."""
    regions, eps = models["Exponential"]
    _, _, X0, bad, T, *_ = TABLE_1["Exponential"]
    d = np.array([-eps[0, 0], 0.0])

    def piece(x):
        return next(i for i, r in enumerate(regions) if r.polytope.contains(x))

    def rate(x):
        r = regions[piece(x)]
        return r.A @ x + r.b + d

    x = np.array([X0[0][0], X0[1][1]])
    ts, xs, ps = [0.0], [x], [piece(x)]
    while ts[-1] < T - 1e-9:
        a = rate(x)
        b = rate(x + dt / 2 * a)
        c = rate(x + dt / 2 * b)
        x = x + dt / 6 * (a + 2 * b + 2 * c + rate(x + dt * c))
        ts.append(ts[-1] + dt)
        xs.append(x)
        ps.append(piece(x))
    return np.array(ts), np.array(xs), np.array(ps)


def published_models(models):
    print("\nThe published exponential model (errors 0.113, 0.005; Table 1: safe up to T = 1)")
    t, x, p = exponential_run(models)
    lo, hi = map(np.array, TABLE_1["Exponential"][3])
    depth = np.minimum(x - lo, hi - x).min(axis=1)
    inside = depth >= 0
    k = int(depth.argmax())
    print(
        f"run from ({x[0, 0]:.2f}, {x[0, 1]:.2f}) with the constant disturbance (-0.113, 0): "
        f"inside the unsafe set from t = {t[inside][0]:.2f} to {t[inside][-1]:.2f}, e.g. "
        f"({x[k, 0]:.3f}, {x[k, 1]:.3f}) at t = {t[k]:.2f}"
    )
    last = p[k]
    stay = t[k] - t[np.flatnonzero(p[: k + 1] != last)[-1]]
    print(
        f"it is by then {stay:.2f} time units in one piece; the published SpaceEx settings "
        f"have time-horizon 0.5"
    )

    print("\nThe published steam governor model (errors 0.013, 0.105, 0.064)")
    f, X = TABLE_1["Steam Governor"][:2]
    regions, eps = models["Steam Governor"]
    z = np.random.default_rng(0).uniform(*X, (200_000, 3))
    inside = np.array([r.polytope.contains(z) for r in regions])
    print(f"share of X in no piece: {100 * np.mean(~inside.any(axis=0)):.1f} % (200000 samples)")
    rng = np.random.default_rng(1)
    for i, r in enumerate(regions):
        hull = r.polytope.box_hull()
        y = rng.uniform(hull.lo, hull.hi, (400_000, 3))
        y = y[r.polytope.contains(y)]
        e = np.abs(r(y) - f(y))
        wrong = np.any(e > eps[i], axis=1)
        if wrong.any():
            print(
                f"piece {i}: error above the printed bound on {100 * wrong.mean():.0f} % of its "
                f"samples, largest {np.array2string(e.max(axis=0), precision=2)}"
            )
    return t[inside_first(x, lo, hi)]


def inside_first(x, lo, hi):
    """Index of the first row of ``x`` in the box."""
    return int(np.flatnonzero(np.all((x >= lo) & (x <= hi), axis=1))[0])


# ------------------------------------------------------------------------------- Table 2


def second_derivative_bound(name):
    """The constant K of the source's mesh formula: an upper bound, by interval arithmetic,
    of the sum of the absolute second derivatives of an output, for the largest output. By
    hand from App. A, with every term bounded on its own as in the authors' code. For the
    exponential system also the value of the function that code differentiates instead
    (sin(exp(y + 1)), exp(sin(x + 1)))."""
    s = np.sin(1.0)
    if name == "Jet Engine":  # x'' of -y - 1.5 x^2 - 0.5 x^3 - 0.1: 3 + 3 |x|
        return 6.0, None
    if name == "Steam Governor":  # of z^2 sin x cos x - sin x - 3 y
        return (4 * s + s) + 2 * (2 * (1 + s**2)) + 2 * s, None
    u = np.exp(2.0)  # exp(y^3 + 1) at y = 1; -sin(u(y)) - y^2
    return (6 + 9) * u + (3 * u) ** 2 + 2, u + u**2


def mesh_formula(K, n, cells):
    """[asarin2007hybridization]: :math:`K n^2 / (2 (n+1)^2) h^2`, h the side of a cell."""
    return K * n**2 / (2 * (n + 1) ** 2) * (2 / cells) ** 2


def proven_error(f, net, X):
    """A proven error bound per output over the domain: 1.1 times the largest error of 100,000
    samples (for outputs that matter in the 2-norm), raised until the proof succeeds."""
    z = np.random.default_rng(7).uniform(*X, (100_000, len(X[0])))
    eps = 1.1 * np.abs(f(z) - net(z)).max(axis=0)
    eps = np.maximum(eps, 0.03 * eps.max())
    while not certify_error(f, net, *X, eps).holds:
        eps = 1.1 * eps
    return eps


def table_2(networks, full=True):
    print("\nTable 2: largest error over the domain, 2-norm of the bounds per output")
    print("Interpolation on a mesh")
    print(
        f"{'system':16}{'cells':>6} |{'pieces':>7}{'formula':>9} (source) |{'pieces':>7}"
        f"{'formula':>9}{'proven':>9} (ddma)"
    )
    out = {"mesh": {}, "networks": {}}
    for (name, cells), (pieces, err) in MESH.items():
        f, X = TABLE_1[name][:2]
        n = len(X[0])
        K, other = second_derivative_bound(name)
        regions = mesh_regions(f, *X, cells)
        t = time.perf_counter()
        proof = certify_region_errors(f, regions)
        t = time.perf_counter() - t
        assert proof.holds
        proven = float(np.linalg.norm(proof.largest))
        note = "" if other is None else f"  ({mesh_formula(other, n, cells):.3g} for the code's f)"
        print(
            f"{name:16}{cells:6d} |{pieces:7d}{err:9.3g}          |{len(regions):7d}"
            f"{mesh_formula(K, n, cells):9.3g}{proven:9.3g}{note}"
        )
        print(f"(timing) {name} {cells}: {t:.2f} s")
        out["mesh"][name, cells] = (len(regions), mesh_formula(K, n, cells), other, proven)
    if not full:
        return out
    print("Networks, 10 seeds (source: mean, largest, smallest over the successful seeds)")
    print(
        f"{'system':16}{'layers':>9} |{'pieces':>7}{'mean':>7}{'max':>7}{'min':>7}{'ok':>5} "
        f"(source) |{'pieces':>7}{'mean':>7}{'max':>7}{'min':>7}{'ok':>5} (ddma)"
    )
    for (name, hidden), row in TABLE_2.items():
        f, X = TABLE_1[name][:2]
        t = time.perf_counter()
        err, count = [], []
        for s in SEEDS:
            net = networks[name, hidden, s]
            e = float(np.linalg.norm(proven_error(f, net, X)))
            if e <= 0.5:  # the source's first target
                err.append(e)
                count.append(len(linear_regions(net, *X)))
        t = time.perf_counter() - t
        ok = len(err) / len(SEEDS)
        ours = (np.mean(count), np.mean(err), max(err), min(err), ok) if err else (0,) * 5
        print(
            f"{name:16}{'x'.join(map(str, hidden)):>9} |{row[0]:7d}{row[1]:7.2g}{row[2]:7.2g}"
            f"{row[3]:7.2g}{row[4]:5.1f}          |{ours[0]:7.0f}{ours[1]:7.2g}{ours[2]:7.2g}"
            f"{ours[3]:7.2g}{ours[4]:5.1f}"
        )
        print(f"(timing) {name} {hidden}: {t:.2f} s")
        out["networks"][name, hidden] = ours
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", action="store_true", help="train the stored networks again")
    ap.add_argument("--models", metavar="FOLDER", help="read the authors' experiments folder")
    ap.add_argument("--full", action="store_true", help="with the 80 networks of Table 2")
    a = ap.parse_args()
    if a.models:
        store_models(a.models)
    if a.train:
        train()
    if a.models or a.train:
        return
    networks, models = load_networks(), load_models()
    table_1(networks, models)
    published_models(models)
    table_2(networks, a.full)


if __name__ == "__main__":
    main()
