"""Verification through a latent space (Reed, Laurenti and Lahijanian 2025, arXiv:2512.13593v5).

- Table 1, last column (share of the latent volume from which the goal is proven to be reached), for
  the examples with 3, 6 and 26 states, in the source's reading of the goal region and in
  the sound one (R-0120, items 3 and 5), with ddma's own small encoders and known dynamics.
- A state outside the goal set that the source's reading takes for a goal state.
- The same three problems on a grid of the state itself, without an encoder.
- Prop. 3 (App. B.1): the printed sampling radius against the true gap, and Lemma 1: a network that
  meets its conditions and has a fibre in two pieces.
- App. B.3: the latent inclusion of the linear example, and an abstraction from data with an
  inclusion GP (Sec. 4.4) on a small example of ddma.
- Table 2 (App. B.8): the domain of the latent space without some of the loss terms.

Not reproduced: every time in Table 1, the source's networks (not published), the learned
kernels of the three examples and the PPO controller of the third.

Run:  python reproductions/arxiv2025_reed.py             (about 40 s: without 6 and 26 states)
      python reproductions/arxiv2025_reed.py --full      (about 3 min)
      python reproductions/arxiv2025_reed.py --train     (the stored networks, about 1 min)
      python reproductions/arxiv2025_reed.py --ablation  (Table 2, about 1 min on 4 cores)
"""

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from ddma.benchmarks.latent_examples import (  # noqa: E402
    OBSTACLE,
    ROTATION_GOAL,
    LidarRoom,
    rotation_3d,
    rotation_6d_step,
    rotation_observation,
)
from ddma.core import Box, DiscreteTimeSystem  # noqa: E402
from ddma.core.finite_model.rectangular import RectangularPartition  # noqa: E402
from ddma.methods.latent_abstraction import (  # noqa: E402
    encoder_image,
    inclusion_transitions,
    latent_abstraction,
)
from ddma.methods.latent_encoder import SkipNetwork, fit_encoder  # noqa: E402
from ddma.methods.neural_network import NeuralNetwork, fit_network  # noqa: E402
from ddma.numerics.gaussian_process import GaussianProcess  # noqa: E402
from ddma.numerics.taylor import taylor_variables  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "arxiv2025_reed_networks.npz"
S3 = rotation_3d()
#: Table 1, "%Vol" of the yes cells: mean and standard deviation over five trials
TABLE_1 = {"3D": "99.999 +- 0.002", "6D": "100 +- 0", "6D Obs": "47.29 +- 11.25",
           "26D": "48.15 +- 3.55"}  # fmt: skip


def step3(s):
    """The first example on rows of states."""
    return S3.dynamics(s, None, None)


def in_box(s, B):
    return np.all((s >= B.lo) & (s <= B.hi), axis=1)


# ---------------------------------------------------------------------------------- training
def goal_draw(rng, k):
    """States of the first example, half of them closer to the goal."""
    x = rng.uniform(-1, 1, (k, 3))
    x[: k // 2] *= rng.choice([0.2, 0.3, 0.5], (k // 2, 1))
    return x


def train():
    """Train the controller of the 26D example and the four encoders, and store them."""
    nets = {}
    nets["3D"] = fit_encoder(
        step3, lambda r, k: r.uniform(-1, 1, (k, 3)), 2, rng=np.random.default_rng(0), keep=(0,),
        iterations=3000,
    ).encoder  # fmt: skip
    nets["3D goal"] = fit_encoder(
        step3, goal_draw, 2, rng=np.random.default_rng(3), weights=(1, 0.7, 0.1, 0.1, 0.2),
        goal=lambda x: in_box(x, ROTATION_GOAL), goal_weight=20, goal_margin=0.1,
        progress_weight=20, progress_margin=0.15, iterations=5000, rate=5e-3,
    ).encoder  # fmt: skip
    nets["6D"] = fit_encoder(
        rotation_6d_step, lambda r, k: rotation_observation(r.uniform(-1, 1, (k, 3))), 2, (64, 64),
        rng=np.random.default_rng(0), iterations=4000,
    ).encoder  # fmt: skip
    room, rng = LidarRoom(), np.random.default_rng(0)
    teacher = room.expert()
    s = rng.uniform(0, room.side, (20000, 2))
    o, v = room.observe(s), teacher(s)

    def pairs(r, k):
        i = r.integers(0, len(s), k)
        return o[i], v[i]

    room.controller = nets["controller"] = fit_network(
        None,
        o.min(0),
        o.max(0),
        (64, 64),
        rng=rng,
        iterations=8000,
        batch=256,
        rate=2e-3,
        draw=pairs,
    )
    after = room.observe(np.clip(room.step(s), 0, room.side))
    row = {}

    def draw(r, k):
        row["i"] = r.integers(0, len(s), k)
        return o[row["i"]]

    nets["26D"] = fit_encoder(  # App. B.7: alpha_5 = 5, no weight on the ranges
        lambda x: after[row["i"]], draw, 2, (64, 64), rng=np.random.default_rng(0), iterations=4000,
        weights=(1, 0.7, 0.5, 0.5, 5), pair_scale=np.r_[1.0, 1.0, np.zeros(24)],
    ).encoder  # fmt: skip
    arrays = {}
    for name, net in nets.items():
        d = net.to_dict()
        for key in ("weights", "biases", "W", "S", "b"):
            for i, M in enumerate(d.get(key, ())):
                arrays[f"{name}/{key}{i}"] = np.asarray(M, np.float32)
    np.savez_compressed(DATA, **arrays)


def load():
    """The stored networks by name."""
    with np.load(DATA) as f:
        arrays = {k: f[k].astype(float) for k in f.files}

    def part(name, key):
        return [arrays[f"{name}/{key}{i}"] for i in range(9) if f"{name}/{key}{i}" in arrays]

    out = {k: SkipNetwork(part(k, "W"), part(k, "S"), part(k, "b"))
           for k in ("3D", "3D goal", "6D", "26D")}  # fmt: skip
    out["controller"] = NeuralNetwork(part("controller", "weights"), part("controller", "biases"))
    return out


# ------------------------------------------------------------------------------------ Table 1
def outcome(step, s, X, goal, unsafe, steps):
    """Per row of ``s``: whether the run reaches the goal before the unsafe set or the outside."""
    done, lost = np.zeros(len(s), bool), np.zeros(len(s), bool)
    for _ in range(steps):
        bad = ~in_box(s, X)
        for B in unsafe:
            bad |= in_box(s, B)
        lost |= bad & ~done
        done |= in_box(s, goal) & ~lost
        s = np.clip(step(s), X.lo, X.hi)
    return done


def report(name, reading, A, s, truth, t):
    a = A.answers()
    y = a[A.abstract_state(s)]
    wrong = int(((y == 1) & ~truth).sum() + ((y == -1) & truth).sum())
    print(
        f"{name:7} {reading:22} {A.cover.n_cells:7d} {'x'.join(map(str, A.partition.shape)):>8}"
        f" {100 * A.share(A.goal):6.2f} {100 * A.share(a == 1):7.2f} {100 * A.share(a == -1):6.2f}"
        f" {wrong:6d}   {TABLE_1[name]:>16}"
    )
    print(f"(timing) {name} {reading}: {time.perf_counter() - t:.1f} s")


def graded(half, inner, ratio, n):
    """Edges on [-half, half]: ``n`` equal cells on [-inner, inner], then growing by ``ratio``."""
    e = [inner]
    while e[-1] < half:
        e.append(e[-1] * ratio)
    e[-1] = half
    e = np.array(e)
    return np.r_[-e[::-1], np.linspace(-inner, inner, n + 1)[1:-1], e]


def goal_encoder_abstraction(h):
    """The sound abstraction of the first example: grids finer near the goal."""
    z = h(np.random.default_rng(0).uniform(-1, 1, (200000, 3)))
    lo, hi = z.min(0) - 0.06, z.max(0) + 0.3
    low = h(np.zeros((1, 3)))[0, 1]
    up = [low + 0.05]
    while up[-1] < hi[1]:
        up.append(low + (up[-1] - low) * 1.04)
    E2 = np.r_[lo[1], np.linspace(low, low + 0.05, 6)[1:-1], up]
    E1 = graded(max(-lo[0], hi[0]) + 0.05, 0.12, 1.08, 12)
    return latent_abstraction(
        S3, h, None, [graded(1.0, 0.12, 1.08, 24)] * 3, goal=ROTATION_GOAL, latent_edges=[E1, E2]
    )


def table_1(nets, full):
    print("Table 1: share of the latent volume (%)")
    print("example goal region             cover    cells   goal     yes     no  wrong  "
          " source, yes")  # fmt: skip
    rng = np.random.default_rng(5)
    s = rng.uniform(-1, 1, (20000, 3))
    truth = outcome(step3, s, S3.state_space, ROTATION_GOAL, (), 40)
    for reading, cells, cover in (("image", 60, 70), ("all states", 60, 40)):
        t = time.perf_counter()
        A = latent_abstraction(
            S3, nets["3D"], (cells, cells), cover, goal=ROTATION_GOAL, goal_reading=reading
        )
        report("3D", reading, A, s, truth, t)
    if not full:
        return
    t = time.perf_counter()
    report("3D", "all, ddma's encoder", goal_encoder_abstraction(nets["3D goal"]), s, truth, t)
    for name, unsafe in (("6D", ()), ("6D Obs", (OBSTACLE,))):
        truth = outcome(step3, s, S3.state_space, ROTATION_GOAL, unsafe, 40)
        for reading, cells, cover in (("image", 80, 80), ("all states", 80, 40)):
            t = time.perf_counter()
            A = latent_abstraction(
                S3, nets["6D"], (cells, cells), cover, goal=ROTATION_GOAL, unsafe=unsafe,
                observe=rotation_observation, goal_reading=reading,
            )  # fmt: skip
            report(name, reading, A, s, truth, t)
    t, room, h = time.perf_counter(), LidarRoom(nets["controller"]), nets["26D"]
    s = rng.uniform(0, room.side, (5000, 2))
    truth = outcome(room.step, s, room.X, room.goal, room.obstacles, 120)
    A = latent_abstraction(
        room.system(), h, (100, 100), 200, goal=room.goal, unsafe=room.obstacles,
        observe=room.observe, image=encoder_image(h, room.observe_model), step=room.step_model,
    )  # fmt: skip
    report("26D", "all states", A, s, truth, t)
    print(f"26D: {100 * truth.mean():.1f} % of 5000 simulated runs reach the goal")


def direct(step_box, X, edges, goal, unsafe):
    """Share of X from which the goal is proven to be reached on a grid of the states
    themselves (every cell is related to itself only; same Taylor images)."""
    P = RectangularPartition(
        [np.unique(np.r_[e, [v for B in (goal, *unsafe) for v in (B.lo[i], B.hi[i])
                             if X.lo[i] < v < X.hi[i]]]) for i, e in enumerate(edges)]
    )  # fmt: skip
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    first, last, out = [], [], []
    for i in range(0, len(lo), 50_000):
        a, b = step_box(lo[i : i + 50_000], hi[i : i + 50_000]).range()
        out.append(np.any((a < X.lo) | (b > X.hi), axis=1))
        f, la = P.box_to_cells(np.clip(a, X.lo, X.hi), np.clip(b, X.lo, X.hi))
        first.append(f)
        last.append(la)
    first, last, out = np.concatenate(first), np.concatenate(last), np.concatenate(out)
    bad = np.any([np.all((lo < B.hi) & (hi > B.lo), axis=1) for B in unsafe], axis=0) | out
    yes = np.all((lo >= goal.lo) & (hi <= goal.hi), axis=1)
    if unsafe:
        yes &= ~np.any([np.all((lo < B.hi) & (hi > B.lo), axis=1) for B in unsafe], axis=0)
    d = P.ndim
    while True:
        T = np.zeros(np.add(P.shape, 1), int)
        C = (~yes).reshape(P.shape)
        for i in range(d):
            C = C.cumsum(axis=i)
        T[(slice(1, None),) * d] = C
        n = 0
        for m in range(2**d):
            pick = [last[:, i] + 1 if m >> i & 1 else first[:, i] for i in range(d)]
            n = n + (-1) ** (d - bin(m).count("1")) * T[tuple(pick)]
        new = yes | ((n == 0) & ~bad)
        if np.array_equal(new, yes):
            break
        yes = new
    v = np.prod(hi - lo, axis=1)
    return P.shape, 100 * v[yes].sum() / v.sum()


def without_encoder(nets, full):
    print("\nThe same problems on a grid of the states (for 6D and 26D: of the 3 or 2 numbers that "
          "fix the state)")  # fmt: skip

    def step(lo, hi):
        return S3.dynamics(taylor_variables(lo, hi), None, None)

    e = 0.2 * np.exp(np.linspace(0, math.log(5), 21))
    e[-1] = 1.0
    E = [np.r_[-e[::-1], np.linspace(-0.2, 0.2, 5)[1:-1], e]] * 3
    for name, unsafe in (("3D, 6D", ()), ("6D Obs", (OBSTACLE,))):
        shape, yes = direct(step, S3.state_space, E, ROTATION_GOAL, unsafe)
        print(f"{name:7} {'x'.join(map(str, shape)):>9} cells: yes {yes:.2f} % of X")
    if full:
        room = LidarRoom(nets["controller"])
        E = [np.linspace(0, room.side, 241)] * 2
        shape, yes = direct(room.step_model, room.X, E, room.goal, room.obstacles)
        print(f"{'26D':7} {'x'.join(map(str, shape)):>9} cells: yes {yes:.2f} % of X")


def hidden_state(h):
    """The state farthest from the goal set (of 200,000 drawn) whose latent point is also that of a
    goal state, with that goal state (both have the same first coordinate)."""
    y = np.random.default_rng(1).uniform(-1, 1, (200000, 3))
    y[:, 0] *= 0.2
    z = h(y)[:, 1]
    # along the diagonal of the goal set at the same first coordinate
    a, b = np.zeros(len(y)), np.full(len(y), 0.2)
    side = np.array([1.0, 1.0])

    def at(t):
        return h(np.column_stack([y[:, 0], t[:, None] * side]))[:, 1] - z

    ok = (at(a) * at(b) < 0) & (np.abs(y).max(1) > 0.2)
    sign = np.sign(at(a))
    for _ in range(60):
        m = 0.5 * (a + b)
        left = np.sign(at(m)) == sign
        a, b = np.where(left, m, a), np.where(left, b, m)
    i = np.flatnonzero(ok)[np.argmax(np.abs(y[ok]).max(1))]
    x = np.r_[y[i, 0], a[i], a[i]]
    print("\nTwo states with one latent point (3D encoder)")
    for name, p in (("goal state", x), ("other state", y[i])):
        print(f"{name:12} ({', '.join(f'{v:.3f}' for v in p)}) -> "
              f"({', '.join(f'{v:.4f}' for v in h(p[None])[0])})")  # fmt: skip


# ----------------------------------------------------------------------- the two statements
def ball(n):
    return math.pi ** (n / 2) / math.gamma(n / 2 + 1)


def printed_radius(L, nx, n_p, N, delta):
    """The radius of Prop. 3 as printed (App. B.1)."""
    log = nx * math.log(4 * L * math.sqrt(nx)) - math.log(delta)
    return L * (ball(nx) / (N * ball(n_p)) * log) ** (1 / n_p)


def sampling_radius():
    print("\nProp. 3: h = first n_p coordinates on the unit ball, L = 1, N = 200000, delta = 1e-4")
    print(" n_x n_p | printed radius | radius needed (5 trials)")
    rng, N = np.random.default_rng(0), 200_000
    a = np.arange(720) * 2 * np.pi / 720
    for nx, n_p in ((3, 1), (6, 1), (6, 2), (26, 1), (26, 2)):
        d = np.array([[1.0], [-1.0]]) if n_p == 1 else np.column_stack([np.cos(a), np.sin(a)])
        need = []
        for _ in range(5):
            g = rng.standard_normal((N, nx))
            g *= (rng.random(N) ** (1 / nx) / np.linalg.norm(g, axis=1))[:, None]
            # the hull enlarged by r contains the ball only if every support value is >= 1 - r
            need.append(1 - (g[:, :n_p] @ d.T).max(axis=0).min())
        print(f"{nx:4d}{n_p:4d} | {printed_radius(1, nx, n_p, N, 1e-4):14.1e} | "
              f"{min(need):.1e} to {max(need):.1e}")  # fmt: skip


def two_pieces():
    """Lemma 1: positive full-rank W, injective first layer and skip, one fibre in two pieces."""
    # hidden 1: sp(x1), sp(-x1), sp(x2), sp(x3); hidden 2: sp(sp(+-x_i) +- x_i)
    A = np.array([[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    out = np.array([[1.0, 1, 0, 0], [0, 0, 1, 1]])
    h = SkipNetwork([np.eye(4), out], [A, A, None], [np.zeros(4), np.zeros(4), np.zeros(2)])
    p, q = np.array([[1.0, 0.2, 0.3]]), np.array([[-1.0, 0.2, 0.3]])
    t = np.linspace(-1, 1, 201)
    first = h(np.column_stack([t, 0 * t, 0 * t]))[:, 0]
    print("\nLemma 1: ranks", *(np.linalg.matrix_rank(M) for M in (A, np.eye(4), out)))
    print(f"h(1, 0.2, 0.3) = ({', '.join(f'{v:.4f}' for v in h(p)[0])}), "
          f"h(-1, 0.2, 0.3) = ({', '.join(f'{v:.4f}' for v in h(q)[0])})")  # fmt: skip
    print(f"first output: smallest at x1 = {abs(t[first.argmin()]):.1f} ({first.min():.4f}), so no "
          "path in the fibre passes x1 = 0")  # fmt: skip


# -------------------------------------------------------------------------- inclusion GP
def linear_inclusion():
    """App. B.3 on |x|, |y| <= 1: z = x + y, z+ = 1.1 x, with the auxiliary coordinate c = x."""
    rng = np.random.default_rng(0)
    s = rng.uniform(-1, 1, (60, 2))
    gp = GaussianProcess(np.column_stack([s.sum(1), s[:, 0]]), 1.1 * s[:, 0], 2.0, noise=1e-4)
    c = np.linspace(-1, 1, 201)
    print("\nApp. B.3: z+ for x + y = z, |x|, |y| <= 1: exact set, and mean of the inclusion GP "
          "over all c")  # fmt: skip
    for z in (-1.0, 0.0, 0.5):
        m = gp.mean(np.column_stack([np.full(201, z), c]))[:, 0]
        a, b = 1.1 * max(-1, z - 1), 1.1 * min(1, z + 1)
        print(f"z = {z:4.1f}: [{a:5.2f}, {b:5.2f}]   [{m.min():5.2f}, {m.max():5.2f}]")


def from_data():
    """A small example of ddma: two states, one latent coordinate, transitions from data."""

    def f(x, u, w):
        return np.stack(
            [0.5 * np.sin(x[:, 0]) + 0.25 * x[:, 0] * np.cos(3 * x[:, 1]), 0.9 * x[:, 1]], axis=1
        )

    X, goal = Box([-1.0, -1.0], [1.0, 1.0]), Box([-0.3, -1.0], [0.3, 1.0])
    system = DiscreteTimeSystem(f, X, Box(np.zeros(0), np.zeros(0)))
    h = SkipNetwork([[[0.0]]], [[[0.0, 0.0]], [[1.0, 0.0]]], [[0.0], [0.0]])
    A = latent_abstraction(system, h, (60,), (240, 40), goal=goal)
    x = np.random.default_rng(0).uniform(-1, 1, (40, 2))
    gp = GaussianProcess(x, f(x, None, None)[:, :1], (1.0, 0.6), noise=1e-4)
    print("\nTwo states, one latent coordinate z = x1, goal |x1| <= 0.3: share of 'yes' (%)")
    print(f"known dynamics                          {100 * A.share(A.answers() == 1):6.2f}")
    for factor in (1.5, 5, 20):
        B = inclusion_transitions(
            A, gp, Box([-1.0], [1.0]), 60, factor * gp.norm()
        )  # the norm is assumed, not known
        yes = 100 * B.share(B.answers() == 1)
        print(f"40 transitions, norm bound  {factor:4.1f} x lowest  {yes:6.2f}")


# ------------------------------------------------------------------------------------ Table 2
#: weights switched on (L1..L5) per test, and the source's two latent domains
TABLE_2 = {
    1: ((0, 0, 1, 0, 0), "[0, 1600] x [0, 800]", "[0, 1000] x [0, 1400]"),
    3: ((1, 1, 1, 0, 0), "collapsed", "collapsed"),
    4: ((1, 1, 1, 0, 1), "[-0.7, 1.6] x [-0.3, 1.6]", "collapsed"),
    5: ((1, 1, 1, 1, 0), "collapsed", "collapsed"),
    6: ((0, 0, 1, 1, 1), "[-1, 1] x [-1, 1]", "[-1, 1.2] x [-1, 1.2]"),
    7: ((0, 0, 1, 0, 1), "[6.2, 8.5] x [3, 5.5]", "[7.5, 10] x [3.3, 6]"),
    8: ((0, 0, 1, 1, 0), "collapsed", "collapsed"),
    9: ((1, 1, 0, 1, 1), "[-1, 1] x [-0.7, 1]", "[-0.7, 1.2] x [-0.7, 1.2]"),
    10: ((1, 1, 0, 0, 1), "collapsed", "[-0.5, 1.6] x [-1, 1.6]"),
    11: ((1, 1, 0, 1, 0), "collapsed", "collapsed"),
    12: ((1, 1, 0, 0, 0), "collapsed", "collapsed"),
    0: ((1, 1, 1, 1, 1), "(the full loss)", ""),
}


def ablation_run(job):
    test, seed = job
    on = np.array(TABLE_2[test][0]) * (1, 0.7, 0.5, 0.5, 0.8)
    rng = np.random.default_rng([test, seed])
    h = fit_encoder(
        rotation_6d_step, lambda r, k: rotation_observation(r.uniform(-1, 1, (k, 3))), 2, (32, 32),
        rng=rng, weights=on, iterations=2500,
    ).encoder  # fmt: skip
    z = h(rotation_observation(rng.uniform(-1, 1, (20000, 3))))
    sd = np.linalg.svd(z - z.mean(0), compute_uv=False) / math.sqrt(len(z))
    a, b = z.min(0), z.max(0)
    return f"[{a[0]:.2g}, {b[0]:.2g}] x [{a[1]:.2g}, {b[1]:.2g}]  {sd[1]:.2g}/{sd[0]:.2g}"


def ablation():
    from multiprocessing import Pool

    jobs = [(test, seed) for test in TABLE_2 for seed in (0, 1)]
    with Pool() as pool:
        rows = dict(zip(jobs, pool.map(ablation_run, jobs, chunksize=1)))
    print("Table 2: latent domain, and its smallest / largest standard deviation")
    for test, (on, *source) in TABLE_2.items():
        print(f"test {test:2d} {on}")
        for seed in (0, 1):
            print(f"   source {source[seed]:28} ddma {rows[test, seed]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="with the examples of 6 and 26 states")
    ap.add_argument("--train", action="store_true", help="train the stored networks again")
    ap.add_argument("--ablation", action="store_true", help="Table 2 only")
    a = ap.parse_args()
    if a.train:
        return train()
    if a.ablation:
        return ablation()
    nets = load()
    table_1(nets, a.full)
    without_encoder(nets, a.full)
    hidden_state(nets["3D"])
    sampling_radius()
    two_pieces()
    linear_inclusion()
    from_data()


if __name__ == "__main__":
    main()
