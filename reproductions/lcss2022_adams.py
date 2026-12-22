"""Adams, Lahijanian, Laurenti, IEEE L-CSS 6, 2022: networks with noise as dynamics (wave 8).

Source: `adams2022formal`, read in arXiv 2203.05903v2. The paper has three experiments, shows only
pictures and publishes neither the networks nor code. What runs here:

1. Experiment 2 (Fig. 4(a)): four networks with three layers of 20 neurons, trained here on the
   system of `jackson2021strategy`, on the 32 x 32 cells of the finest printed grid. Table I
   prints the covariance 0.2 I; the picture is compared with ours for that noise and for the
   standard deviation 0.2.
2. The same with cells split where it matters (Sec. V-A), with the rules of the source and of ddma.
3. Experiment 3 (Fig. 4(b)): the system is not given. A bound that holds for every system with
   the printed noise is compared with the picture.
4. With --own: Experiments 1 and 3 with systems of our own of the same size (a car with seven
   steering goals; five states, networks with five layers of 100 neurons). They show what the
   method gives with about 1,000 cells, not whether the printed pictures are right.

The lower bounds of Fig. 4 were read off the colours of the page at the centres of 32 x 32 squares
(data/lcss2022_adams.npz: fig4a, fig4b, first row at the bottom), which also holds the networks.
Reading a colour is good to about 0.03.

Run:  python reproductions/lcss2022_adams.py          (about 1 min)
      python reproductions/lcss2022_adams.py --own    (about 3 min more, not checked in CI)
      (set OPENBLAS_NUM_THREADS=1 when other work runs beside it)
      python reproductions/lcss2022_adams.py --train  (trains the networks of part 1 again)
"""

from __future__ import annotations

import sys
import time
from math import erf, sqrt
from pathlib import Path

import numpy as np

from ddma import RectangularPartition, core
from ddma.benchmarks import switched_jackson as sj
from ddma.methods.formula_refinement import aligned_masks
from ddma.methods.neural_network import NeuralNetwork, fit_network
from ddma.methods.stochastic_network import network_system, refine_for_trace, trace_bounds

DATA = Path(__file__).parent / "data" / "lcss2022_adams.npz"
PHI2 = "G !o & F d1 & F d2"
PHI1 = "G !o & F d"


# ------------------------------------------------------------------ Experiment 2
def networks() -> list:
    """The four networks of part 1."""
    with np.load(DATA) as f:
        return [NeuralNetwork([f[f"W{m}_{k}"].astype(float) for k in range(4)],
                              [f[f"b{m}_{k}"].astype(float) for k in range(4)])
                for m in range(4)]  # fmt: skip


def train() -> None:
    """Train them again and store them beside the pictures."""
    with np.load(DATA) as f:
        out = {k: f[k] for k in ("fig4a", "fig4b")}
    rng = np.random.default_rng(0)
    for m in range(4):

        def f(x, m=m):
            return sj.step(x, np.full((len(x), 1), m + 1.0))

        net = fit_network(f, sj.X.lo, sj.X.hi, (20, 20, 20), rng=rng, iterations=3000, batch=512)
        for k, (W, b) in enumerate(zip(net.weights, net.biases)):
            out[f"W{m}_{k}"], out[f"b{m}_{k}"] = W.astype(np.float32), b.astype(np.float32)
    np.savez_compressed(DATA, **out)


def largest_error(nets) -> float:
    """Largest difference to the system on a grid of 101 x 101 points."""
    x = np.stack(np.meshgrid(*[np.linspace(-2, 2, 101)] * 2), axis=-1).reshape(-1, 2)
    return max(
        float(np.abs(net(x) - sj.step(x, np.full((len(x), 1), m + 1.0))).max())
        for m, net in enumerate(nets)
    )


def grid(n: int) -> core.AdaptiveBoxPartition:
    """n x n cells on the square."""
    return core.AdaptiveBoxPartition(RectangularPartition.uniform(sj.X.lo, sj.X.hi, [n, n]))


def experiment_2(system, n: int):
    """``(lower, own_upper, upper)`` at the centres of the 32 x 32 squares of the picture."""
    P = grid(n)
    A = core.interval_abstraction(system, P, core.FinitePointPartition(system.input_space))
    sets = {k: np.append(v, False) for k, v in aligned_masks(P, sj.SETS).items()}
    r = trace_bounds(A, PHI2, sets)
    return tuple(v[P.index_of(centres())].reshape(32, 32) for v in (r.lower, r.own_upper, r.upper))


def centres() -> np.ndarray:
    """The points at which the pictures were read."""
    g = -2 + (np.arange(32) + 0.5) / 8
    return np.stack(np.meshgrid(g, g), axis=-1).reshape(-1, 2)


def noise(std: float) -> core.GaussianNoise:
    """The same standard deviation in both coordinates."""
    return core.GaussianNoise(0.0, std=np.full(2, std))


def compare() -> None:
    """Part 1."""
    nets, printed = networks(), np.load(DATA)["fig4a"]
    print(f"Experiment 2, own networks 2-20-20-20-2, largest error {largest_error(nets):.2f}")
    print(f"  printed lower bound (Fig. 4(a)): mean {printed.mean():.3f}")
    for label, std in (("covariance 0.2 (as printed)", sqrt(0.2)), ("standard deviation 0.2", 0.2)):
        low, own, best = experiment_2(network_system(nets, sj.X, noise(std)), 32)
        above = np.mean(printed > best + 0.03)
        print(f"  {label}, 32 x 32 cells")
        print(f"    mean lower {low.mean():.3f}, upper of the controller {own.mean():.3f}, "
              f"upper of every controller {best.mean():.3f}")  # fmt: skip
        print(f"    printed value above what any controller can reach: {above:.0%} of the square")
        print(f"    mean difference to the printed lower bound {np.abs(printed - low).mean():.3f}")


def refine() -> None:
    """Part 2: 16 x 16 cells, then the 64 most important ones halved in each round."""
    system = network_system(networks(), sj.X, noise(0.2))
    print("Experiment 2 with split cells: cells, mean lower, mean upper of the controller")
    for score, axis in (("into", "source"), ("into", "longest_image")):
        r = refine_for_trace(system, grid(16), PHI2, aligned_masks(grid(16), sj.SETS), rounds=4,
                             per_round=64, score=score, axis=axis)  # fmt: skip
        print(f"  axis {axis}")
        for n, low, high in r.history:
            print(f"    {n:5d} {low:.3f} {high:.3f}")


# ------------------------------------------------------------------ Experiment 3
def stay(limit: float, std: float) -> float:
    """Largest probability over all means that N(mean, std^2) lies in [-limit, limit]."""
    return erf(limit / (std * sqrt(2)))


def experiment_3() -> None:
    """Part 3: a state outside D needs at least one step, and in it x3, x4 and x5 have to stay in
    [-0.4, 0.4], whatever the networks are."""
    printed = np.load(DATA)["fig4b"]
    g = centres().reshape(32, 32, 2)
    away = ~((g[..., 0] > 1) & (g[..., 1] > 0.5))
    print("Experiment 3 (Fig. 4(b)), noise 0.05 in x3, x4, x5, which stay in [-0.4, 0.4]")
    print(f"  printed lower bound outside D: up to {printed[away].max():.2f}, above 0.95 on "
          f"{np.mean(printed[away] > 0.95):.0%} of it")  # fmt: skip
    for label, std in (("covariance", sqrt(0.05)), ("standard deviation", 0.05)):
        print(f"  0.05 as {label}: no system does better than {stay(0.4, std) ** 3:.3f}")


# ------------------------------------------------------------------ systems of our own
def own(name, f, modes, X, first, sets, std, layers, rounds, per_round) -> None:
    """Train one network per mode and refine for phi_1."""
    rng, t = np.random.default_rng(1), time.perf_counter()
    nets = [fit_network(lambda x, m=m: f(x, m), X.lo, X.hi, layers, rng=rng, iterations=2000,
                        batch=512) for m in range(modes)]  # fmt: skip
    x = rng.uniform(X.lo, X.hi, (4000, X.dim))
    error = max(float(np.abs(net(x) - f(x, m)).max()) for m, net in enumerate(nets))
    print(f"{name}: {modes} networks with layers {layers}, largest error {error:.2f}, "
          f"trained in {time.perf_counter() - t:.0f} s")  # fmt: skip
    t = time.perf_counter()
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform(X.lo, X.hi, first))
    system = network_system(nets, X, core.GaussianNoise(0.0, std=np.asarray(std)))
    r = refine_for_trace(system, P, PHI1, aligned_masks(P, sets), rounds=rounds,
                         per_round=per_round)  # fmt: skip
    for n, low, high in r.history:
        print(f"    {n:5d} cells: mean lower {low:.3f}, upper of the controller {high:.3f}")
    print(f"    {time.perf_counter() - t:.0f} s")


def car(x, m):
    """Position and heading; mode m steers the heading to one of seven values."""
    goal = np.linspace(-0.45, 0.45, 7)[m]
    return np.stack([x[:, 0] + np.cos(x[:, 2]), x[:, 1] + np.sin(x[:, 2]),
                     x[:, 2] + 0.8 * (goal - x[:, 2])], axis=1)  # fmt: skip


def five(x, m):
    """A move in the plane to the right, up or down; three more states go to 0."""
    move = np.array([[0.5, 0.0], [0.0, 0.5], [0.0, -0.5]])[m]
    y = 0.5 * x
    y[:, :2] = x[:, :2] + move + 0.1 * np.sin(x[:, 2:4])
    return y


def own_systems() -> None:
    """Part 4."""
    B = core.Box
    own("Experiment 1, own car", car, 7, B([0, 0, -0.5], [10, 2, 0.5]), [20, 8, 4],
        {"o": [B([4, 0, -0.5], [6, 1, 0.5])], "d": [B([8, 0, -0.5], [10, 1, 0.5])]},
        [0.1, 0.1, 0.01], (50,) * 4, 3, 200)  # fmt: skip
    a = [-0.4] * 3, [0.4] * 3
    own("Experiment 3, own system", five, 3, B([-2, -2, *a[0]], [2, 2, *a[1]]),
        [16, 16, 1, 1, 1],
        {"o": [B([-0.75, 0.5, *a[0]], [0, 2, *a[1]]), B([0.5, -0.75, *a[0]], [2, 0, *a[1]])],
         "d": [B([1, 0.5, *a[0]], [2, 2, *a[1]])]},
        [0.05] * 5, (100,) * 5, 3, 200)  # fmt: skip


if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    compare()
    refine()
    experiment_3()
    if "--own" in sys.argv:
        own_systems()
