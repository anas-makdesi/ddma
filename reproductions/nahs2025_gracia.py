"""Reproduce the experiments of Gracia, Boskos, Lahijanian, Laurenti and Mazo 2025
(Nonlinear Analysis: Hybrid Systems 55, 101554; read as arXiv:2212.14260v3), Table 1 and Figs. 1-4,
the journal version of the method of Gracia, Boskos, Laurenti and Mazo (HSCC 2023).

Each system is x+ = f_u(x) + noise with a noise law within the distance eps (Wasserstein, order 2)
of a nominal law. The goal is to reach the target and to stay off the obstacles and inside the
square. The script prints the average gap between the upper and the lower probability (e_avg of
Table 1, both for the controller found) and compares every cell with the colours of the figures.

Differences from the source (docs/REPRODUCTION.md):

- The noise samples of Experiments 1-10 are not published; new ones are drawn from the mixtures that
  the text gives, so these numbers agree only up to the draw. ``--draws`` shows how much it matters.
- The text gives the unicycle a step of length 1 on a square of side 1. The runs in the paper's
  figures have steps of length 0.1, which is used here.
- The sets are read from the lines of the figures; the text does not give them.
- Experiments 11 and 12 have no time limit. The source iterates until the values stop changing;
  here the bounds are checked afterwards (R-0095).
- Upper bounds: ddma also gives the bound for every controller, not only for the one found.

    python reproductions/nahs2025_gracia.py             # Experiments 1-6, 9, 10 (seconds)
    python reproductions/nahs2025_gracia.py --full      # also 7, 8, 11-13 (minutes)
    python reproductions/nahs2025_gracia.py --draws     # Experiments 1 and 9 for 20 draws
"""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from ddma.core import (
    Box,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    StochasticSystem,
)
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.wasserstein_abstraction import (
    TransportTransitions,
    WassersteinBall,
    wasserstein_abstraction,
)

FIGURES = Path(__file__).resolve().parent / "data" / "nahs2025_gracia_figures.npz"


# ------------------------------------------------------------------ the three systems
def linear_modes(matrices, shifts):
    """x+ = A_u x + b_u for the modes u = 1, 2, ..., and the box around a cell's image."""
    A, b = np.asarray(matrices, float), np.asarray(shifts, float)

    def step(x, u, w=None):
        k = np.asarray(u)[:, 0].astype(int) - 1
        return np.einsum("kij,kj->ki", A[k], x) + b[k]

    def box(xl, xh, ul, uh):
        k = np.asarray(ul)[:, 0].astype(int) - 1
        mid = step((xl + xh) / 2, ul)
        half = np.einsum("kij,kj->ki", np.abs(A[k]), (xh - xl) / 2)
        return mid - half, mid + half

    return step, box, len(A)


def jackson_modes():
    """The nonlinear system (7.4), (7.5): modes 1 to 4."""
    from ddma.benchmarks.switched_jackson import step, step_box

    return step, step_box, 4


def unicycle(length):
    angle = np.arange(8) * np.pi / 4
    move = length * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return linear_modes(np.repeat(np.eye(2)[None], 8, axis=0), move)


FIVE = linear_modes(
    [
        [[0.79, 0.035], [0, 0.825]],
        [[0.79, 0.175], [0, 0.825]],
        [[0.79, 0], [0.175, 0.825]],
        [[1, 0.2], [-0.2, 1]],
        [[1, -0.2], [0.2, 1]],
    ],
    np.zeros((5, 2)),
)


def mixture(rng, n, centre, variance):
    """``n`` draws from two Gaussians at (+-centre, 0)."""
    side = np.where(rng.random(n) < 0.5, centre, -centre)
    return np.stack([side, np.zeros(n)], axis=1) + rng.normal(0, np.sqrt(variance), (n, 2))


def boxes(*rows):
    return [Box([a, c], [b, d]) for a, b, c, d in rows]


def truncated(variance, sigmas):
    std = np.sqrt(variance)
    return GaussianNoise(0.0, std=[std, std], support=Box([-sigmas * std] * 2, [sigmas * std] * 2))


UNICYCLE = dict(
    side=(0, 1), cells=40, target=boxes((0, 0.2, 0, 0.2)), horizon=40,
    obstacles=boxes((0.2, 0.3, 0.9, 1), (0.3, 0.5, 0.5, 0.6), (0.7, 0.8, 0.8, 0.9),
                    (0.5, 0.6, 0, 0.2)),
)  # fmt: skip
NONLINEAR = dict(
    side=(-2, 2), cells=40, target=boxes((-0.6, 0.6, -0.6, 0.6)), horizon=15,
    obstacles=boxes((-1.6, -1.1, -0.6, 0.8), (0.6, 1.0, -0.4, 0.4), (-0.8, 0, -2, -1.2),
                    (0.9, 1.3, 0.8, 1.6)),
)  # fmt: skip
LINEAR = dict(
    side=(-2, 2), cells=60, target=boxes((-1, 0, -1, 0), (0, 1, 0, 1)), horizon=None,
    obstacles=boxes((-2, -1, -2, -1), (0, 1, -1, 0), (-1, 0, 0, 1), (1, 2, 1, 2)),
)  # fmt: skip


# ------------------------------------------------------------------ one experiment
def build(modes, nominal, eps, side, cells, **_):
    step, box, n = modes
    X = RectangularPartition([np.linspace(*side, cells + 1)] * 2)
    inputs = np.arange(1.0, n + 1)[:, None]
    square = Box([side[0]] * 2, [side[1]] * 2)
    plant = DiscreteTimeSystem(step, square, FiniteSet(inputs))
    noise = WassersteinBall(nominal, eps, order=2)
    system = StochasticSystem.from_nominal(plant, noise, nominal_box=box)
    a = wasserstein_abstraction(system, X, FinitePointPartition(inputs))
    return X, a.abstract.stochastic_transitions()


def cells_in(X, sets):
    """The cells whose centre lies in one of the boxes (the boxes are unions of cells)."""
    c = X.cell_centers(X.all_indices())
    hit = np.zeros(X.n_cells + 1, bool)
    for b in sets:
        hit[:-1] |= np.all((c > b.lo) & (c < b.hi), axis=1)
    return hit


def goal_and_failure(X, target, obstacles, **_):
    bad = cells_in(X, obstacles)
    bad[-1] = True  # leaving the square
    return cells_in(X, target), bad


def solve(model, X, target, obstacles, horizon, **_):
    """Lower bound with its controller, the upper bound for that controller, and for all."""
    T, bad = goal_and_failure(X, target, obstacles)
    best = model.reach_avoid_probability(T, bad, horizon)
    own = model.reach_avoid_probability(T, bad, horizon, policy=best.policy)
    return best.lower, own.upper, best.upper, T | bad, best.policy


def one_way(model, X):
    """The same model, except that mass outside the square stays there."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    far = 1e3 * np.ones(2)
    return TransportTransitions(model.nominal, lo, hi, -far, far, 2, model.budget)


def compare(name, got, figures=None):
    figures = np.load(FIGURES) if figures is None else figures
    seen = figures[name] / 255.0
    got = got[:-1].reshape(seen.shape)
    gap = np.abs(got - seen)
    return (
        f"mean {got.mean():.3f}, figure {seen.mean():.3f}; cells differ by {gap.mean():.3f} on "
        f"average, {gap.max():.2f} at most"
    )


def report(label, printed, lower, upper, every, settled, names, seconds):
    gap = np.mean(upper - lower)
    open_gap = np.mean((upper - lower)[~settled])
    print(
        f"{label}: e_avg {gap:.3f} (paper {printed}); without target and obstacles {open_gap:.3f}"
    )
    print(f"  bound for all controllers: mean gap {np.mean(every - lower):.3f}")
    figures = np.load(FIGURES)
    for what, value, name in zip(("lower", "upper"), (lower, upper), names):
        if name:
            print(f"  {what}: {compare(name, value, figures)}")
    print(f"  [{seconds[0]:.1f} s model, {seconds[1]:.1f} s bounds]")


def run(label, printed, modes, nominal, eps, setup, names, looser=False, stay=False):
    t0 = perf_counter()
    X, model = build(modes, nominal, eps, **setup)
    if looser:
        model = model.to_intervals()[0]
    t1 = perf_counter()
    result = solve(model, X, **setup)
    report(label, printed, *result[:-1], names, (t1 - t0, perf_counter() - t1))
    if stay:
        T, bad = goal_and_failure(X, **setup)
        kept = one_way(model, X).reach_avoid_probability(
            T, bad, setup["horizon"], policy=result[-1]
        )
        print("  if mass outside the square may not come back (not the definition in the text):")
        print(
            f"  upper: {compare(names[1], kept.upper)}; e_avg {np.mean(kept.upper - result[0]):.3f}"
        )


def formula():
    """Experiment 13: reach "charge" with no obstacle on the way, and after "water" visit "carpet"
    before. One bit of memory: is the robot wet?"""
    t0 = perf_counter()
    X, model = build(unicycle(0.15), unicycle_samples(np.random.default_rng(SEED)), 5e-3, (0, 1),
                     60)  # fmt: skip
    t1 = perf_counter()
    third = 1 / 60
    walls = boxes((0.4, 46 * third, 0.6, 0.7), (26 * third, 34 * third, 0, 0.25),
                  (35 * third, 41 * third, 0.7, 46 * third))  # fmt: skip
    obstacle, water = cells_in(X, walls), cells_in(X, boxes((0, 0.4, 0.6, 1)))
    carpet, charge = cells_in(X, boxes((0.8, 1, 0, 0.2))), cells_in(X, boxes((0, 0.2, 0, 0.2)))
    obstacle[-1] = True
    n, P = model.n_states, model.n_inputs
    q, wet = np.divmod(np.arange(2 * n), 2)
    wet = np.where(water[q], 1, np.where(carpet[q], 0, wet))  # after the visit of q
    done, failed = charge[q] & (wet == 0), obstacle[q] | (charge[q] & (wet == 1))
    pair = np.arange(2 * n * P)
    base = q[pair // P] * P + pair % P
    on = model.enabled_mask.ravel()[base]
    product = model.embedded(P, pair[on], base[on], 2, wet[pair[on] // P])
    # any controller gives a valid lower bound: the first inputs for 80 steps, used for ever
    policy = product.reach_avoid_probability(done, failed, 80).policy[0]
    ever = product.reach_avoid_probability(done, failed, None, policy=policy)
    lower, upper = ever.lower[::2], ever.upper[::2]  # runs start dry
    print(f"Experiment 13 (formula, eps 0.005): e_avg {np.mean(upper - lower):.3f} (paper 0.01)")
    figures = np.load(FIGURES)
    print(f"  lower: {compare('formula_lower', lower, figures)}")
    print(f"  upper: {compare('formula_upper', upper, figures)}")
    gap = (figures["formula_upper"] / 255.0 - figures["formula_lower"] / 255.0).mean()
    print(f"  e_avg of the paper's own figures: {gap:.3f}")
    print(f"  [{t1 - t0:.1f} s model, {perf_counter() - t1:.1f} s bounds]")


SEED = 1


def unicycle_samples(rng):
    return mixture(rng, 10, 0.01, 2.5e-5)


def nonlinear_samples(rng):
    return mixture(rng, 20, 0.05, 4e-4)


def draws(n=20):
    """How much the numbers depend on the unpublished samples."""
    for label, sample, modes, eps, setup, name in (
        ("Experiment 1", unicycle_samples, unicycle(0.1), 5e-3, UNICYCLE, "unicycle_5e-3_lower"),
        ("Experiment 9", nonlinear_samples, jackson_modes(), 5e-2, NONLINEAR, "nonlinear_lower"),
    ):
        means = []
        for seed in range(n):
            X, model = build(modes, sample(np.random.default_rng(seed)), eps, **setup)
            T, bad = goal_and_failure(X, **setup)
            means.append(model.reach_avoid_probability(T, bad, setup["horizon"]).lower[:-1].mean())
        seen = np.load(FIGURES)[name].mean() / 255
        print(f"{label}, {n} draws: mean lower bound {min(means):.3f} to {max(means):.3f}, figure "
              f"{seen:.3f}")  # fmt: skip


def main():
    if "--draws" in sys.argv:
        return draws()
    full = "--full" in sys.argv
    few = unicycle_samples(np.random.default_rng(SEED))
    for label, printed, eps, lower in (
        ("Experiments 1, 2 (unicycle, eps 0.005)", 0.05, 5e-3, "unicycle_5e-3_lower"),
        ("Experiments 3, 4 (unicycle, eps 0.01)", 0.18, 1e-2, "unicycle_1e-2_lower"),
        ("Experiments 5, 6 (unicycle, eps 0.015)", 0.33, 1.5e-2, "unicycle_15e-3_lower"),
    ):
        upper = "unicycle_upper" if eps == 5e-3 else None
        run(label, printed, unicycle(0.1), few, eps, UNICYCLE, (lower, upper))
    if full:
        run("Experiments 7, 8 (interval model, eps 0.005)", 0.83, unicycle(0.1), few, 5e-3,
            UNICYCLE, ("unicycle_interval_lower", None), looser=True)  # fmt: skip
    more = nonlinear_samples(np.random.default_rng(SEED))
    run("Experiments 9, 10 (four nonlinear modes, eps 0.05)", 0.25, jackson_modes(), more, 5e-2,
        NONLINEAR, ("nonlinear_lower", "nonlinear_upper"), stay=True)  # fmt: skip
    if full:
        run("Experiment 11 (five linear modes, eps 0.0127)", 0.13, FIVE, truncated(9e-4, 4),
            0.0127, LINEAR, ("linear_small_lower", "linear_small_upper"))  # fmt: skip
        run("Experiment 12 (more noise, eps 0.0013)", 0.47, FIVE, truncated(0.04, 3), 1.3e-3,
            LINEAR, ("linear_large_lower", "linear_large_upper"), stay=True)  # fmt: skip
        formula()


if __name__ == "__main__":
    main()
