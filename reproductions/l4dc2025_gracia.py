"""Reproduce the case studies of three papers on finite models with pieces of the noise:

- Gracia, Laurenti, Mazo, Abate and Lahijanian 2025 (L4DC; read as arXiv:2412.11343v3), Table 1:
  models with clusters of cells, built from noise samples;
- Gracia and Lahijanian 2025 (arXiv:2507.02213v1), Table 1, 2-D unicycle: interval, cluster and
  set-valued models of a known noise law;
- Gracia and Lahijanian 2026 (arXiv:2604.13377v1), Fig. 3: the gap on finer grids.

The script prints e_avg, the average gap between the upper and the lower probability of reaching the
target without touching an unsafe cell, both for the controller found: over all states, as the
papers define it, and without the target and unsafe cells, whose gap is 0.

Differences from the sources (docs/REPRODUCTION.md):

- The noise samples are not published; ddma draws its own.
- ddma counts all bounds that could be needed, not only those of the cells that the samples reach
  (R-0138, item 1), and sends escaping mass to the best state for upper bounds (item 3).
- The pendulum's length is not printed (here 1). Its rows with N = 5000 and 10,000 use a smaller
  escaping mass (0.001) than Prop. 4.4 of the paper allows; ddma takes the allowed one.
- Regions that the text does not give are read from the figures.
- The temperature example prints exp(h / CR) in the source it cites; it has to be exp(-h / CR).

    python reproductions/l4dc2025_gracia.py             # a minute
    python reproductions/l4dc2025_gracia.py --full      # also the 3-D and 200 x 200 grids
                                                        # (about 15 minutes, 6 GB of memory)
"""

import sys
from time import perf_counter

import numpy as np

from ddma.core import (
    Box,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    StochasticSystem,
)
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.methods.polytopic_abstraction import (
    ClusteredTransitions,
    NoisePieces,
    polytopic_abstraction,
    set_valued_abstraction,
)

ALPHA = 1e-9
PI = np.pi


# ------------------------------------------------------------------ interval arithmetic
def cos_range(a, b):
    """Smallest and largest cosine over the intervals [a, b]."""

    def holds(c):  # some c + 2 k pi lies in [a, b]
        return np.floor((b - c) / (2 * PI)) >= np.ceil((a - c) / (2 * PI))

    low, high = np.minimum(np.cos(a), np.cos(b)), np.maximum(np.cos(a), np.cos(b))
    return np.where(holds(PI), -1.0, low), np.where(holds(0.0), 1.0, high)


def sin_range(a, b):
    return cos_range(a - PI / 2, b - PI / 2)


def times(a, b, c, d):
    """Range of the product of [a, b] and [c, d]."""
    p = np.stack([a * c, a * d, b * c, b * d])
    return p.min(axis=0), p.max(axis=0)


# ------------------------------------------------------------------ the systems
def pendulum(dt, drag, variance, cut, v_max, u_max, cells):
    """Pendulum with wind: x = (angle from the bottom, speed)."""

    def step(x, u, w, s):
        r = x[:, 1] - s[:, 0] * np.cos(x[:, 0])
        v = x[:, 1] + dt * (-drag * np.sign(r) * r * r - np.sin(x[:, 0]) + u[:, 0])
        return np.column_stack([np.mod(x[:, 0] + dt * x[:, 1] + PI, 2 * PI) - PI, v])

    def image(xl, xh, ul, uh, wl, wh):
        wind = times(wl[:, 0], wh[:, 0], *cos_range(xl[:, 0], xh[:, 0]))
        push = sin_range(xl[:, 0], xh[:, 0])

        def speed(v, q):  # rises with v (the steps are small enough) and with q
            return v - dt * drag * np.sign(v - q) * (v - q) ** 2

        lo = speed(xl[:, 1], wind[0]) + dt * (ul[:, 0] - push[1])
        hi = speed(xh[:, 1], wind[1]) + dt * (uh[:, 0] - push[0])
        return (
            np.column_stack([xl[:, 0] + dt * xl[:, 1], lo]),
            np.column_stack([xh[:, 0] + dt * xh[:, 1], hi]),
        )

    assert 2 * dt * drag * (v_max + cut) <= 1  # so that speed() rises with v
    X = RectangularPartition.uniform([-PI, -v_max], [PI, v_max], [cells, cells])
    law = GaussianNoise(0.0, std=[np.sqrt(variance)], support=Box([-cut], [cut]))
    U = np.linspace(-u_max, u_max, 5)[:, None]
    c = X.cell_centers(X.all_indices())
    target = (PI - np.abs(c[:, 0]) <= 0.6284) & (np.abs(c[:, 1]) <= 0.6)
    return make(step, X, U, law), image, target, np.zeros(X.n_cells, bool)


def product_noise(cells):
    """Linear system whose noise multiplies the state (Skovbekk et al. 2023, Fig. 3)."""
    A = np.array([[0.7, 0.1], [0.1, 0.8]])
    law = GaussianNoise([1.0, 1.0], std=[0.1, 0.1], support=Box([0.9, 0.9], [1.1, 1.1]))
    X = RectangularPartition.uniform([0, 0], [2, 2], [cells, cells])
    c = X.cell_centers(X.all_indices())

    def covered(corners):
        return np.any([np.all((c > p) & (c < np.add(p, 0.5)), axis=1) for p in corners], axis=0)

    def step(x, u, w, s):
        return (x @ A.T) * s

    def image(xl, xh, ul, uh, wl, wh):
        return (xl @ A.T) * wl, (xh @ A.T) * wh

    target = covered([(0, 0), (1, 0), (1, 1)])
    unsafe = covered([(0.5, 0.5), (0.5, 1.5), (1.5, 1.5)])
    return make(step, X, np.zeros((1, 1)), law), image, target, unsafe


def unicycle(speeds, std, goal, cells=39):
    """Position and heading; friction noise on both inputs."""
    dt, c1, c2 = 0.5, 0.1, 0.05

    def step(x, u, w, s):
        r = dt * (u[:, 0] - c1 * s[:, 0])
        turn = x[:, 2] + dt * (u[:, 1] + c2 * s[:, 1])
        move = r[:, None] * np.column_stack([np.cos(x[:, 2]), np.sin(x[:, 2])])
        return np.column_stack([x[:, :2] + move, np.mod(turn, 2 * PI)])

    def image(xl, xh, ul, uh, wl, wh):
        r = dt * (ul[:, 0] - c1 * wh[:, 0]), dt * (uh[:, 0] - c1 * wl[:, 0])
        x = times(*r, *cos_range(xl[:, 2], xh[:, 2]))
        y = times(*r, *sin_range(xl[:, 2], xh[:, 2]))
        turn = dt * (ul[:, 1] + c2 * wl[:, 1]), dt * (uh[:, 1] + c2 * wh[:, 1])
        return tuple(e + np.column_stack(m) for e, *m in zip((xl, xh), x, y, turn))

    X = RectangularPartition.uniform([0, 0, 0], [1, 1, 2 * PI], [cells] * 3)
    U = np.array([[v, q] for v in speeds for q in (-2, -1, 0, 1, 2)], float)
    law = GaussianNoise([0.4, 0.0], std=[std] * 2)
    c = X.cell_centers(X.all_indices())[:, :2]
    target = np.all(c < goal, axis=1)
    return make(step, X, U, law), image, target, np.all(np.abs(c - 0.5) < 0.077, axis=1)


def flat_unicycle(cells):
    """Position only, 8 headings, added Gaussian noise that is cut off at 7 standard deviations."""
    X = RectangularPartition.uniform([0, 0], [1, 1], [cells, cells])
    law = GaussianNoise(0.0, std=[0.3, 0.3], support=Box([-2.1, -2.1], [2.1, 2.1]))

    def heading(u):
        return np.column_stack([np.cos(u[:, 0]), np.sin(u[:, 0])])

    def step(x, u, w, s):
        return x + 0.1 * heading(u) + 0.1 * s

    def image(xl, xh, ul, uh, wl, wh):  # touching a cell has probability 0: leave the sides out
        return xl + 0.1 * heading(ul) + 0.1 * wl + 1e-12, xh + 0.1 * heading(uh) + 0.1 * wh - 1e-12

    c = X.cell_centers(X.all_indices()) * 30  # regions in cells of the 30 x 30 grid
    target = np.all(c < 6, axis=1)
    unsafe = np.any(
        [
            (c[:, 0] > a) & (c[:, 0] < b) & (c[:, 1] > lo) & (c[:, 1] < hi)
            for a, b, lo, hi in ((6, 10, 27, 30), (9, 16, 15, 19), (21, 25, 24, 28), (16, 20, 0, 7))
        ],
        axis=0,
    )
    return make(step, X, (np.arange(8) * PI / 4)[:, None], law), image, target, unsafe


def room(cells):
    """Temperature of one room with a heater that is on or off."""
    keep = np.exp(-(5 / 60) / 4)
    law = GaussianNoise(0.0, std=[0.15], support=Box([-0.75], [0.75]))

    def drift(x, u):
        return keep * x + (1 - keep) * (32 - 0.7 * 2 * 14 * u)

    def step(x, u, w, s):
        return drift(x, u) + s

    def image(xl, xh, ul, uh, wl, wh):
        return drift(xl, uh) + wl, drift(xh, ul) + wh

    X = RectangularPartition.uniform([19], [22], [cells])
    c = X.cell_centers(X.all_indices())[:, 0]
    target = (c > 20.25) & (c < 20.75)
    return make(step, X, np.array([[0.0], [1.0]]), law), image, target, np.zeros(cells, bool)


def make(step, X, inputs, law):
    system = StochasticSystem(step, Box(X.lo, X.hi), FiniteSet(inputs), noise=law)
    return system, X, FinitePointPartition(inputs), law


# ------------------------------------------------------------------ the numbers
def regions(target, unsafe):
    """The target, and all that is unsafe: one cluster each. (The unsafe set is one state in the
    papers; the target seems to be one in the first of them.)"""
    return np.append(target, False), np.append(unsafe, True)


def solve(abstraction, target, unsafe, horizon):
    """Lower and upper probability for the controller found, and the mask of the other cells."""
    model = abstraction.abstract.stochastic_transitions()
    goal, bad = np.append(target, False), np.append(unsafe, True)  # outside: unsafe
    r = model.reach_avoid_probability(goal, bad, horizon)
    own = model.reach_avoid_probability(goal, bad, horizon, policy=r.policy)
    return r.lower, own.upper, r.upper, ~(goal | bad)


def report(name, abstraction, target, unsafe, horizon, printed, start):
    built = perf_counter() - start
    lower, upper, _, free = solve(abstraction, target, unsafe, horizon)
    gap = upper - lower
    print(
        f"  {name}: e_avg {gap.mean():.3f}, without target and unsafe cells {gap[free].mean():.3f} "
        f"(paper {printed}); mean lower bound {lower[free].mean():.3f}\n"
        f"    [{built:.1f} s model, {perf_counter() - start - built:.1f} s bounds]",
        flush=True,
    )
    return gap[free].mean()


def sampled(case, n, printed, *, block, parts, horizon=None, escape=None, bounds="hoeffding",
            draw=None, support=None, centre=0.0, periodic=()):  # fmt: skip
    (system, X, U, law), image, target, unsafe = case
    rng = np.random.default_rng(0)
    w = (law.sample if draw is None else draw)(rng, n)
    start = perf_counter()
    if support is not None:
        pieces = NoisePieces.from_samples(w, parts, support=support)
    else:
        pieces = NoisePieces.from_samples(w, parts, centre=centre)
    a = polytopic_abstraction(
        system, X, U, pieces, block=block, alpha=ALPHA, escape=escape, bounds=bounds,
        image=image, periodic=periodic, apart=regions(target, unsafe),
    )  # fmt: skip
    size = "x".join(map(str, X.shape))
    kind = "intervals" if block == 1 else "clusters"
    name = f"{size} cells, N = {n}, {kind}, {bounds}"
    return report(name, a, target, unsafe, horizon, printed, start)


def fewest_steps(case, n):
    """The gap that is left when 0.001 is lost at each step and all else goes as well as it can: a
    lower limit for e_avg of the pendulum with the escaping mass of the paper."""
    (system, X, U, law), image, target, unsafe = case
    pieces = NoisePieces.from_samples(law.sample(np.random.default_rng(0), n), 100)
    a = polytopic_abstraction(system, X, U, pieces, block=1, alpha=ALPHA, escape=1e-3,
                              bounds="hoeffding", image=image, periodic=[0])  # fmt: skip
    model = a.abstract.stochastic_transitions()
    model = ClusteredTransitions(model.n_inputs, *model.table())  # no escape
    goal, bad = np.append(target, False), np.append(unsafe, True)
    steps, h = np.where(goal, 0, -1), 0
    while np.any(steps[~bad] < 0) and h < 50:
        h += 1
        best = model.reach_avoid_probability(goal, bad, h).upper
        steps[(steps < 0) & (best > 0)] = h
    gap = 1 - 0.999 ** steps[~bad]
    print(
        f"  fewest steps to the target, any luck: {steps[~(goal | bad)].mean():.1f} on average, "
        f"{steps[~bad].max()} at most; so e_avg is at least {gap.mean():.4f} "
        "when 0.001 is lost at each step"
    )


def ball_noise(std, radius):
    """Draws of a Gaussian around (0.4, 0) that is cut off at a circle."""

    def draw(rng, n):
        w = rng.normal(0, std, (2 * n + 100, 2))
        return w[np.linalg.norm(w, axis=1) <= radius][:n] + [0.4, 0.0]

    return draw


def table_1(full):
    print("Gracia, Laurenti, Mazo, Abate, Lahijanian 2025, Table 1 (samples drawn here)")
    print("Pendulum, no time limit")
    case = pendulum(0.25, 0.3, 0.04, 1, 3, 0.8, 100)
    for n, printed in ((5_000, "0.552"), (10_000, "0.007"), (100_000, "0.003")):
        if n == 10_000 and not full:
            continue
        sampled(case, n, printed, block=2, parts=100, periodic=[0],
                escape=1e-3 if n >= 30_000 else None)  # fmt: skip
    if full:
        sampled(case, 5_000, "0.552", block=2, parts=100, periodic=[0], bounds="clopper-pearson")
    fewest_steps(case, 100_000)
    print("Noise that multiplies the state, no time limit")
    case = product_noise(60)
    known = dict(parts=17, support=case[0][3].support)
    sampled(case, 4_705, "0.369", block=3, **known)
    sampled(case, 4_371, "0.377", block=1, **known)
    sampled(case, 47_250, "0.296", block=3, **known)
    sampled(case, 472_200, "0.258", block=3, **known)
    sampled(case, 4_705, "0.369", block=3, bounds="clopper-pearson", **known)
    if not full:
        return
    case = product_noise(96)
    sampled(case, 472_200, "0.243", block=3, **known)
    sampled(case, 472_200, "0.256", block=1, **known)
    print("2-D unicycle with a temporal goal")
    drying(((5_000, "0.087"), (10_000, "0.038")), (30, 60))
    print("Pendulum with less torque, 300 steps")
    case = pendulum(0.3, 0.2, 0.049, 3, 4, 0.415, 200)
    known = dict(parts=200, horizon=300, periodic=[0], escape=1e-3)
    for n, printed in ((50_000, "0.440"), (1_000_000, "0.048"), (10_000_000, "0.033")):
        sampled(case, n, printed, block=2, **known)
    sampled(case, 10_000_000, "0.164", block=1, **known)
    print("3-D unicycle, 100 steps")
    case = unicycle((0.21, 0.3), 0.067, 0.359)
    known = dict(parts=24, support=Box([-0.6, -1], [1.4, 1]), draw=ball_noise(0.067, 1.0),
                 horizon=100, block=3, periodic=[2])  # fmt: skip
    for n, printed in ((10_000, "0.579"), (100_000, "0.267"), (1_000_000, "0.156")):
        sampled(case, n, printed, **known)
    sampled(case, 10_000, "0.579", bounds="clopper-pearson", **known)
    print("3-D unicycle, difficult version, 100 steps")
    case = unicycle((0.15, 0.3), 0.2, 0.2565)
    learned = dict(parts=12, centre=[0.4, 0.0], escape=1e-3, horizon=100, periodic=[2])
    sampled(case, 1_000_000, "0.241", block=3, **learned)
    sampled(case, 1_000_000, "not given for this size", block=1, **learned)


def drying(sizes, horizons):
    """The 2-D unicycle with a temporal goal: reach the charging station (lower left corner); once
    wet from the water, first dry on the carpet (lower right corner). The state of the product
    is the cell and whether the robot is wet."""
    dt, drag, cells = 0.5, 0.1 * 2, 60
    X = RectangularPartition.uniform([0, 0], [1, 1], [cells, cells])
    lo, hi = X.cell_boxes(np.arange(X.n_cells))

    def meets(*boxes):
        return np.any([np.all((lo < np.array(b) - 1e-9) & (hi > np.array(a) + 1e-9), axis=1)
                       for a, b in boxes], axis=0)  # fmt: skip

    obstacles = meets(
        ((0.4167, 0.6), (0.7667, 0.7)),
        ((0.5833, 0.7), (0.6833, 0.7667)),
        ((0.4333, 0), (0.5667, 0.25)),
    )
    water, carpet = meets(((0, 0.6), (0.4, 1))), meets(((0.8, 0), (1, 0.2)))
    station = meets(((0, 0), (0.2, 0.2)))

    def move(x, u, r):
        return x + dt * r[:, None] * np.column_stack([np.cos(u[:, 0]), np.sin(u[:, 0])])

    def step(x, u, w, s):
        return move(x, u, 0.3 - drag * s[:, 0])

    def image(xl, xh, ul, uh, wl, wh):
        r = 0.3 - drag * wh[:, 0], 0.3 - drag * wl[:, 0]
        ends = [times(*r, g(ul[:, 0]), g(ul[:, 0])) for g in (np.cos, np.sin)]
        return tuple(x + dt * np.column_stack([e[i] for e in ends]) for i, x in enumerate((xl, xh)))

    law = GaussianNoise([0.4], std=[0.067], support=Box([-0.6], [1.4]))
    system, X, U, law = make(step, X, (np.arange(8) * PI / 4 - PI)[:, None], law)
    n, m = X.n_cells + 1, 8
    # two states per cell: dry and wet; the label of the next cell decides which
    wet = np.column_stack([water & ~carpet, ~carpet])
    wet = np.vstack([wet, [False, True]])
    outside = np.append(obstacles, True)
    station = np.append(station, False)
    q = np.repeat(np.arange(n), 2)
    target, unsafe = (station[q] & ~wet.ravel()), outside[q] | (station[q] & wet.ravel())
    for samples, printed in sizes:
        w = law.sample(np.random.default_rng(0), samples)
        pieces = NoisePieces.from_samples(w, 40, support=law.support)
        a = polytopic_abstraction(system, X, U, pieces, block=2, alpha=ALPHA, bounds="hoeffding",
                                  image=image, apart=regions(station[:-1], obstacles))  # fmt: skip
        model = a.abstract.stochastic_transitions()
        at = np.flatnonzero(np.repeat(model.enabled_mask[q], 1, axis=0).ravel())
        model = model.embedded(m, at, q[at // m] * m + at % m, 2, wet.ravel()[at // m].astype(int))
        for h in horizons:
            r = model.reach_avoid_probability(target, unsafe, h)
            own = model.reach_avoid_probability(target, unsafe, h, policy=r.policy)
            gap = (own.upper - r.lower)[::2]
            print(
                f"  60x60 cells, N = {samples}, {h or 'no'} step limit: e_avg {gap.mean():.3f}, "
                f"largest {gap.max():.3f} (paper {printed})",
                flush=True,
            )


def beyond(full):
    print("Gracia, Lahijanian 2025, Table 1, 2-D unicycle, known law, 300 steps")
    rows = [
        (30, "intervals", 1, "0.156"),
        (30, "clusters 2 x 2", 2, "0.129"),
        (30, "set-valued", None, "0.083"),
    ]
    if full:
        rows += [(60, "intervals", 1, "0.064"), (60, "clusters 2 x 2", 2, "0.044")]
        rows += [(60, "set-valued", None, "0.027")]
    for cells, name, block, printed in rows:
        (system, X, U, law), image, target, unsafe = flat_unicycle(cells)
        start = perf_counter()
        pieces = NoisePieces.from_law(law, law.support, 12)
        if block is None:
            a = set_valued_abstraction(system, X, U, pieces, image=image)
        else:
            a = polytopic_abstraction(
                system, X, U, pieces, block=block, image=image, apart=regions(target, unsafe)
            )
        report(f"{cells}x{cells} cells, {name}", a, target, unsafe, 300, printed, start)


def finer_grids():
    print("Gracia, Lahijanian 2026, Fig. 3 (b): largest gap, room temperature, 20 steps")
    print("  round  cells  pieces  set-valued (figure)  intervals (figure)")
    figure = ("1", "0.88", "0.51", "0.25", "0.13", "0.06", "0.03", "0.02")
    for k, read in enumerate(figure, 1):
        cells, parts, gap = 12 * 2 ** (k - 1), 2**k, []
        (system, X, U, law), image, target, unsafe = room(cells)
        pieces = NoisePieces.from_law(law, law.support, parts)
        for a in (
            set_valued_abstraction(system, X, U, pieces, image=image),
            polytopic_abstraction(system, X, U, pieces, block=1, image=image),
        ):
            lower, _, upper, _ = solve(a, target, unsafe, 20)
            gap.append((upper - lower).max())
        print(f"  {k}  {cells:5d}  {parts:4d}  {gap[0]:.3f} ({read})  {gap[1]:.3f} (1)", flush=True)


if __name__ == "__main__":
    full = "--full" in sys.argv[1:]
    table_1(full)
    beyond(full)
    finer_grids()
