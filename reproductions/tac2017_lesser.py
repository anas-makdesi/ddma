"""Lesser and Oishi, IEEE TAC 62(1), 81-96 (2017), Sec. V: a heated room whose temperature is seen
only through a noisy thermometer (``lesser2017approximate``, read as arXiv:1410.8054v3).

    x+ = (1 - b) x + c q+ + b xa + v,    y = x + w,    b = 0.0167, c = 0.8, xa = 6,

q in {0, 1}: heater off or on, seen exactly; the command u in {0, 1} is carried out only with some
probability. Goal: 17.5 <= x <= 22 at the steps 0 to 5. The start is normal around mu0 with variance
1, with the heater off. Fig. 1(a) shows the best probability on a grid of temperatures (step 0.1 and
0.01), Fig. 2 the first input: on for mu0 below about 18.7.

**Not printed:** the variances of v and w and the probability that a command is carried out.

- v: 0.06, the value of the two-room benchmark that the paper cites and whose b, c, xa and band it
  uses (Abate, Prandini, Lygeros and Sastry 2008, Sec. 5; ``abate2008probabilistic``).
- A command changes the heater with probability 0.1 and otherwise the heater stays as it is. This
  is fitted to Fig. 1(a) and an inference of ddma. (In the cited benchmark a command works with
  probability 0.8; that puts the curve more than 0.2 too high.)
- w: standard deviation 1. The curve hardly depends on it (0.5 to 2 all stay within 0.015).

What is compared:

1. a grid with one state per cell (the middle; the paper takes end points) against the red curve of
   Fig. 1(a) (read from the picture inside the PDF, about 0.003 accurate), and the first input
   against Fig. 2;
2. what ddma *proves* for the plan it finds (R-0233), and how often the plan succeeds in simulated
   runs. The paper has no such number: it warns that its grid values may lie above the truth.

The second part has the room without the heater's delay and with noise sizes chosen here (0.5 in the
room, 1 in the thermometer), on five grids: the example of the guide on noisy readings.

Run:  python reproductions/tac2017_lesser.py
"""

import numpy as np

from ddma import RectangularPartition
from ddma.core import (
    Box,
    DiscreteTimeSystem,
    FinitePointPartition,
    FiniteSet,
    GaussianNoise,
    IntervalReadings,
    IntervalTransitions,
    MarkovTransitions,
    NoisySensor,
    ReadingModel,
    StochasticSystem,
    interval_abstraction,
    reading_ranges,
    sensed_abstraction,
)
from ddma.synthesis.noisy_readings import safety_plan
from ddma.synthesis.noisy_systems import plan_bounds

B, C, XA, N = 0.0167, 0.8, 6.0, 5
LOW, HIGH = 17.5, 22.0
HEATER = FinitePointPartition([[0.0], [1.0]])
WORKS = 0.1  # fitted
STD_V, STD_W = np.sqrt(0.06), 1.0
MU = np.array([17.5, 18.0, 18.5, 19.0, 19.5, 20.0, 20.5, 21.0, 21.5, 22.0])
# Fig. 1(a), red curve (step 0.01), at MU
FIGURE = np.array([0.247, 0.391, 0.546, 0.691, 0.811, 0.879, 0.882, 0.811, 0.668, 0.488])


def room(std):
    """The room when the heater does what it is told."""
    nominal = DiscreteTimeSystem(
        lambda x, u, w=None: (1 - B) * x + C * u + B * XA,
        state_space=Box([-np.inf], [np.inf]),
        input_space=FiniteSet([[0.0], [1.0]]),
    )
    return StochasticSystem.from_nominal(
        nominal,
        GaussianNoise(0.0, std=[std]),
        nominal_box=lambda lo, hi, u_lo, u_hi: (
            (1 - B) * lo + C * u_lo + B * XA,
            (1 - B) * hi + C * u_hi + B * XA,
        ),
    )


def switching(works=WORKS):
    """T[q, u, q+]: the heater goes to u with probability ``works`` and else stays."""
    return np.array(
        [[[(works if u == r else 0) + (1 - works) * (q == r) for r in (0, 1)] for u in (0, 1)]
         for q in (0, 1)]
    )  # fmt: skip


def with_heater(move, seen, T):
    """Bounds for the states (heater, cell) and one state outside, from ``move`` (cells, heater
    after the step, cells + 1) and ``seen`` (cells + 1, readings). The heater is part of the
    reading. The law of the pair is the exact law of the heater times a law inside the bounds."""
    n, Z = move.shape[0], seen.shape[1]
    trans = np.zeros((2 * n + 1, 2, 2 * n + 1))
    for q, u, r in np.ndindex(2, 2, 2):
        at = slice(q * n, (q + 1) * n)
        trans[at, u, r * n : (r + 1) * n] = T[q, u, r] * move[:, r, :n]
        trans[at, u, -1] += T[q, u, r] * move[:, r, n]
    read = np.zeros((2 * n + 1, 2 * Z))
    read[:n, :Z] = read[n : 2 * n, Z:] = seen[:n]
    return trans, read


def interval_table(lower, upper):
    """The bounds (states, inputs, states) as an IntervalTransitions."""
    pair, to = np.nonzero(upper.reshape(-1, upper.shape[2]))
    ptr = np.append(0, np.cumsum(np.bincount(pair, minlength=upper.shape[0] * 2)))
    k = pair * upper.shape[2] + to
    return IntervalTransitions(2, ptr, to, lower.ravel()[k], upper.ravel()[k])


def readings_grid(step):
    return RectangularPartition([np.arange(16.0, 24.0 + step / 2, step)])


def start_law(X, mu):
    """Heater off, temperature normal around ``mu`` with variance 1."""
    n = X.n_cells
    inside = GaussianNoise(mu, std=[1.0]).box_probability(*X.cell_boxes(np.arange(n))).ravel()
    return np.concatenate([inside, np.zeros(n), [1.0 - inside.sum()]])


def one_state_per_cell(X, sensor, Y):
    """The model of the paper: the middle of each cell stands for all of it."""
    n = X.n_cells
    lo, hi = X.cell_boxes(np.arange(n))
    middle = 0.5 * (lo + hi)
    move = np.zeros((n, 2, n + 1))
    for r in (0, 1):
        move[:, r, :n] = room(STD_V).landing_probability(middle, np.full((n, 1), r), (lo, hi))
    move[..., n] = 1.0 - move[..., :n].sum(axis=-1)
    y_lo, y_hi = Y.cell_boxes(np.arange(Y.n_cells))
    y_lo[0], y_hi[-1] = -np.inf, np.inf
    trans, read = with_heater(move, sensor.box_probability(middle, y_lo, y_hi), switching())
    trans[-1, :, -1] = read[-1, 0] = 1.0
    return ReadingModel(MarkovTransitions.from_dense(trans), IntervalReadings(read))


def proven_model(X, sensor, Y):
    """Bounds that hold for every temperature of a cell."""
    n = X.n_cells
    T = interval_abstraction(room(STD_V), X, HEATER).abstract.stochastic_transitions()
    ptr, idx, lower, upper = T.table()
    seen = reading_ranges(sensor, X, Y).bounds(0)
    out = []
    for side, value in enumerate((lower, upper)):
        dense = np.zeros((2 * n, n + 1))
        row = np.repeat(np.arange(2 * n), np.diff(ptr)[: 2 * n])
        dense[row, idx[: row.size]] = value[: row.size]
        trans, read = with_heater(dense.reshape(n, 2, n + 1), seen[side], switching())
        trans[-1], read[-1] = side, side
        out.append((trans, read))
    return ReadingModel(
        interval_table(out[0][0], out[1][0]), IntervalReadings(out[0][1], out[1][1])
    )


def simulated(plan, Y, mu, rng, runs=200_000):
    """How often the plan keeps the real room in the band."""
    x, q = rng.normal(mu, 1.0, runs), np.zeros(runs, int)
    line, ok = np.full(runs, plan.start), (x >= LOW) & (x <= HIGH)
    for _ in range(N):
        q = np.where(rng.random(runs) < WORKS, plan.inputs[line], q)
        x = (1 - B) * x + C * q + B * XA + rng.normal(0.0, STD_V, runs)
        ok &= (x >= LOW) & (x <= HIGH)
        y = np.clip(x + rng.normal(0.0, STD_W, runs), Y.lo[0], Y.hi[0])
        line = plan.following[line, Y.index_of(y[:, None]) + q * Y.n_cells]
    return ok.mean()


def paper_example():
    sensor, Y = NoisySensor(GaussianNoise(0.0, std=[STD_W])), readings_grid(0.5)
    X = RectangularPartition.uniform([LOW], [HIGH], [45])
    fine = RectangularPartition.uniform([LOW], [HIGH], [450])
    grid, proven, sharp = (
        one_state_per_cell(X, sensor, Y),
        proven_model(X, sensor, Y),
        proven_model(fine, sensor, Y),
    )
    rng = np.random.default_rng(0)
    print("heated room of Lesser and Oishi 2017, start with the heater off")
    print("  mu0   Fig. 1(a)  grid    proven, 45 cells  450 cells  simulated  first input")
    gap, order = 0.0, True
    for mu, figure in zip(MU, FIGURE):
        b = start_law(X, mu)
        safe = np.arange(b.size) < b.size - 1
        r = safety_plan(grid, safe, N, b, search="beliefs", limit=60)
        low = safety_plan(proven, safe, N, b, plan=r.plan).average
        b = start_law(fine, mu)
        safe = np.arange(b.size) < b.size - 1
        close = safety_plan(sharp, safe, N, b, plan=r.plan).average
        runs = simulated(r.plan, Y, mu, rng)
        first = "on" if r.plan.inputs[r.plan.start] else "off"
        gap = max(gap, abs(r.average - figure))
        order &= low <= close <= runs + 0.004  # three standard deviations of 200,000 runs
        print(
            f"  {mu:4.1f}  {figure:.3f}      {r.average:.3f}   {low:.3f}             {close:.3f}"
            f"      {runs:.3f}      {first}"
        )
    print(f"  largest distance between the grid and the figure at most 0.015: {gap <= 0.015}")
    print(f"  proven numbers never above the simulated ones: {order}")
    last_on = 0.0
    for mu in np.arange(18.0, 19.55, 0.1):
        b = start_law(X, mu)
        r = safety_plan(grid, np.arange(b.size) < b.size - 1, N, b, search="beliefs", limit=60)
        if r.plan.inputs[r.plan.start] == 1:
            last_on = mu
    print(f"  heater on at first up to mu0 = {last_on:.1f} (paper: about 18.7)")


def own_noise():
    print("room whose heater obeys, noise 0.5 in the room and 1 in the thermometer, start 20 +- 1")
    print("  cells  proven  simulated  same plan at most  sees the temperature, at most")
    start = GaussianNoise(20.0, std=[1.0])
    sensor = NoisySensor(GaussianNoise(0.0, std=[1.0]))
    Y = RectangularPartition.uniform([13.5], [26.0], [25])
    rng = np.random.default_rng(1)
    for n in (9, 18, 45, 90, 180):
        X = RectangularPartition.uniform([LOW], [HIGH], [n])
        model = sensed_abstraction(interval_abstraction(room(0.5), X, HEATER), sensor, Y)
        r = plan_bounds(model, N, safe=Box([LOW], [HIGH]), start=start, search="beliefs", limit=300)
        x, _ = r.controller.simulate(rng.normal(20.0, 1.0, (200_000, 1)), rng)
        runs = np.all((x >= LOW) & (x <= HIGH), axis=(1, 2)).mean()
        print(
            f"  {n:5d}  {r.average:.3f}   {runs:.3f}      {float(r.start @ r.upper):.3f}"
            f"              {r.average_ceiling:.3f}"
        )


if __name__ == "__main__":
    paper_example()
    own_noise()
