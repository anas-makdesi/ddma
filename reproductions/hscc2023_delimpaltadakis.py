"""Delimpaltadakis, Lahijanian, Mazo and Laurenti, "Interval Markov decision processes with
continuous action-spaces", HSCC 2023 (``delimpaltadakis2023interval``, read as arXiv 2211.01231v2),
with ``ddma.methods.continuous_inputs``.

What is regenerated: Sec. 4, Fig. 1 and Table 1. A random model with 25 states and three inputs from
a cylinder, 10 steps, lower bounds concave and upper bounds convex in the input: the best guaranteed
reward over the whole cylinder, against the best over s inputs drawn from it.

The paper does not say how its random model was made (its code is on Code Ocean, which ddma could
not reach), so the model here is ddma's own: lower bounds p (1 - |a - c|^2 / r), upper bounds
p (1 + 3 |a - c'|^2) around random distributions p, with centres that are close to each other for
one state, and rewards from 0 to 25. The factor 3 and the range of the centres were chosen so that
one random input loses about as much as in the paper (16.5 %). Only the comparison is reproduced,
not the printed numbers.

Also printed: whether few of the 25 programs per state and step had to be solved, the proven bound
on what the optimiser missed, and the upper values of Sec. 5.2; and the example of Sec. 5.1, inputs
that only change the probabilities of modes.

Run:  python reproductions/hscc2023_delimpaltadakis.py [--no-plot]     (about 10 s)
"""

import argparse
import time

import numpy as np
from common import RESULTS

from ddma import core
from ddma.core import Box, IntervalTransitions, Polytope, ProductSet
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.continuous_inputs import (
    MixedInputs,
    QuadraticBounds,
    expected_reward,
    mixture_bounds,
    safety_probability,
)
from ddma.methods.pwa_control import EuclideanBall

STATES, STEPS = 25, 10
CYLINDER = ProductSet([EuclideanBall(np.array([0.5, 0.5]), np.sqrt(0.2)), Box([0], [1])])
RUNS = {1: 20, 8: 11, 27: 9, 64: 6, 125: 3, 1000: 3, 10000: 1}  # up to 125 as in the paper
PRINTED = {1: 16.51, 8: 7.86, 27: 5.17, 64: 4.59, 125: 4.32}


def around(c0, amplitude, centre):
    """Coefficients of c0 + amplitude * |a - centre|^2."""
    c1 = -2 * amplitude[..., None] * centre
    c2 = np.repeat(2 * amplitude[..., None], centre.shape[-1], axis=-1)
    return c0 + amplitude * np.sum(centre**2, axis=-1), c1, c2


def random_model(rng):
    """The random model of the file header, and its rewards."""
    n = STATES
    p = rng.dirichlet(np.ones(n), n)
    c = rng.uniform(-1, 2, (n, 1, 3)) + rng.uniform(-0.1, 0.1, (2, n, n, 3))
    r = np.maximum(c**2, (1 - c) ** 2).sum(-1).max()  # keeps the lower bounds >= 0
    lower, upper = around(p, -p / r, c[0]), around(p, 3 * p, c[1])
    return QuadraticBounds(CYLINDER, lower, upper), 25 * rng.random(n)


def sampled(model, reward, points):
    """The best guaranteed reward with the inputs ``points`` only, on an ordinary interval model."""
    n, s = STATES, len(points)
    q = np.repeat(np.arange(n), s)
    lo, hi = model.bounds(q, np.tile(points, (n, 1)))
    T = IntervalTransitions.from_dense(
        np.maximum(lo, 0).reshape(n, s, n), np.minimum(hi, 1).reshape(n, s, n)
    )
    V = reward
    for _ in range(STEPS):
        V = reward + T.mean(V).reshape(n, s).max(axis=1)
    return V


def loss(best, V):
    """The measure of Table 1, in percent."""
    return 100 * np.max((best - V) / best)


def table(seeds=3):
    print("Table 1: loss of s random inputs against the whole cylinder, 100 max_q (R* - R_s) / R*")
    rows, shown, clock = [], None, {}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        model, reward = random_model(rng)
        start = time.perf_counter()
        r = expected_reward(model, reward, STEPS, upper=False)
        clock.setdefault("cylinder", []).append(time.perf_counter() - start)
        curves, row = {}, []
        for s, runs in RUNS.items():
            start = time.perf_counter()
            V = [sampled(model, reward, CYLINDER.sample(rng, s)) for _ in range(runs)]
            clock.setdefault(s, []).append((time.perf_counter() - start) / runs)
            assert np.all(np.max(V, axis=0) <= r.limit + 1e-9)
            row.append(np.mean([loss(r.lower, v) for v in V]))
            curves[s] = V[0]
        rows.append(row)
        shown = shown or (r, curves)
        up = expected_reward(model, reward, STEPS).upper
        print(
            f"  model {seed}: R* from {r.lower.min():.1f} to {r.lower.max():.1f}, missed less than "
            f"1e-4: {np.max(r.limit - r.lower) < 1e-4}; less than 10 % of the {STATES**2 * STEPS} "
            f"programs solved: {r.solved < 0.1 * STATES**2 * STEPS}; "
            f"largest gap to the upper value {np.max(up - r.lower):.0f}"
        )
    print(f"  {'inputs s':>9} {'paper':>8} {'ddma, mean of ' + str(seeds) + ' models':>24}")
    for i, s in enumerate(RUNS):
        paper = f"{PRINTED[s]:.2f} %" if s in PRINTED else "-"
        print(f"  {s:>9} {paper:>8} {np.mean([row[i] for row in rows]):>22.1f} %")
    return shown, {k: float(np.mean(v)) for k, v in clock.items()}


def modes():
    """Sec. 5.1: the input is the probability of each mode, and every mode keeps at least 0.1."""
    print("Sec. 5.1: a system that switches at random, 5 steps inside [-1, 1]")
    nominal = core.LinearSystem([[1.1]], [[1.0]], Box([-1], [1]), Box([-0.4], [0.4]))
    system = core.StochasticSystem.from_nominal(nominal, core.GaussianNoise(0.0, [[0.04]]))
    X = RectangularPartition.uniform([-1], [1], [40])
    U = core.FinitePointPartition([[-0.4], [0.0], [0.4]])
    model = core.interval_abstraction(system, X, U).abstract.stochastic_transitions()
    weights = Polytope.from_vertices(0.1 + 0.7 * np.eye(3))
    safe = np.append(np.ones(40, bool), False)
    free = model.safety_probability(safe, 5)
    mixed = MixedInputs.from_polytope(model, weights).safety_probability(safe, 5)
    linear = safety_probability(mixture_bounds(model, weights, ~safe), safe, 5)
    for name, r in (
        ("one mode chosen for sure", free),
        ("probabilities, mixed sets (ddma)", mixed),
        ("probabilities, averaged bounds", linear),
    ):
        print(f"  {name:<34} average {r.lower[:40].mean():.4f} to {r.upper[:40].mean():.4f}")


def plot(r, curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    q = np.arange(1, STATES + 1)
    ax.plot(q, r.lower, "-o", color="black", label="whole cylinder")
    for s, colour in zip((125, 27, 8, 1), plt.cm.viridis(np.linspace(0.1, 0.85, 4)), strict=True):
        ax.plot(q, curves[s], ":s", ms=3, color=colour, label=f"{s} random input{'s' * (s > 1)}")
    ax.set(xlabel="state", ylabel="guaranteed expected reward, 10 steps")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "hscc2023_delimpaltadakis_fig1.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--times", action="store_true", help="also print seconds per run")
    args = parser.parse_args()
    shown, clock = table()
    modes()
    if args.times:
        print("seconds:", {k: round(v, 4) for k, v in clock.items()})
    if not args.no_plot:
        plot(*shown)
