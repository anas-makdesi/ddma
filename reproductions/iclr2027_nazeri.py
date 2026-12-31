"""Nazeri, Badings, Katoen, Trimpe, Soudjani, Schmuck and Abate, "Learning-guided formal
abstractions for policy synthesis in stochastic systems", ICLR 2027 (``nazeri2026learning``, read as
arXiv:2612.29810v1), with ``ddma.methods.guided_abstraction``.

What is regenerated:

- Table 1: size of the model and guaranteed probability, on the full grid ("dense") and on the tube
  around a controller trained with PPO, for the systems that fit into about 10 GB;
- Table 2: the four systems of the comparison with neural certificates (the paper stops at 0.99);
- Table 4: the full grid with as many pairs as the tube has;
- Table 5: the effect of the two tube sizes;
- the simulated success rate of the controllers (Fig. 3 shows the runs);
- how much the input with the best value can lose against the number (R-0139, item 3).

Not here: SAC, CartPole, Quadcopter6D with and without battery, Crossroads, Fig. 4 to 6, the RRT
guides of Tables 6 and 7, and all times (see docs/REPRODUCTION.md).

The trained controllers are ours, one per system, stored in ``data/iclr2027_nazeri.npz``;
``--train`` trains them again (about 40 min). The paper gives the median of 5 trained controllers.
Settings are those of App. G.2, with these choices from the authors' code (tbadings/LGA, commit
ad45267; no licence, nothing copied): simulated runs start in the cell of the first state,
widened by 10 % of a cell per side; 100 runs for MountainCar instead of 25,000. Where a set only
touches a cell, both the code and we ignore the contact. Unlike the paper, CollisionAvoidance,
PlanarRobot and Drone4D are trained without the penalty near unsafe sets: with it our controller for
PlanarRobot reaches the target in 86 % of the simulated runs only and nothing is proven. The
battery has one more layer of cells, which holds only the full battery: with the 20 layers of the
paper a full battery (100) falls to 95, still in the top cell [95, 100]. So the model must allow
that it stays full away from the pad, where the tube has no such cells, and nothing is proven for
the first state. The smaller boxes of the authors' code leave this step out.

Run:  python reproductions/iclr2027_nazeri.py            (seconds: two small systems)
      python reproductions/iclr2027_nazeri.py --full     (minutes: the small and medium ones)
      python reproductions/iclr2027_nazeri.py --large    (about an hour, 6 GB: all of the above)
      python reproductions/iclr2027_nazeri.py --train    (train again first)
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ddma import core
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import GaussianNoise
from ddma.methods import guided_abstraction as ga
from ddma.methods.neural_network import NeuralNetwork
from ddma.methods.policy_training import PolicyOptions, TrainedPolicy, train_policy
from ddma.numerics.interval import natural_bounds

DATA = Path(__file__).resolve().parent / "data" / "iclr2027_nazeri.npz"
TOUCH = 1e-6  # sets that only touch a cell do not count
SHRINK = 1e-4  # the code of the authors makes every box around f smaller by this on each side
PI = np.pi


# ------------------------------------------------------------------------- the systems
@dataclass
class Case:
    """One system of App. G.2. Boxes of sets are ``{axis: (lo, hi)}``; missing axes are free."""

    f: object  # next state without noise, on rows
    std: list
    lo: list
    hi: list
    u: float  # inputs in [-u, u] per axis
    x0: list  # first states: boxes (lo, hi)
    target: dict
    avoid: list
    shape: list  # N
    n_u: tuple  # M
    noise: list  # Y
    margin: list  # beta
    k: int  # kappa
    steps: int  # training steps
    near: tuple  # axes of the proximity penalty
    periodic: tuple = ()
    open_axes: tuple = ()  # axes without noise with x_i+ = x_i + g(x, u): R-0139, item 5
    runs: int = 25_000
    bounds: object = None  # box around f over a cell; default: interval arithmetic
    widen: float = 0.1
    grid_hi: list = None  # upper end of the grid if it is not that of the states
    options: dict = field(default_factory=dict)

    def box(self, sides, slack):
        lo, hi = np.full(len(self.lo), -1e3), np.full(len(self.lo), 1e3)
        for i, (a, b) in sides.items():
            lo[i], hi[i] = a - slack, b + slack
        return core.Box(lo, hi)

    def sets(self):
        avoid = [self.box(b, -TOUCH) for b in self.avoid]
        return self.box(self.target, TOUCH), core.UnionSet(avoid) if avoid else None

    def system(self, shrink=0.0):
        X, U = (
            core.Box(self.lo, self.grid_hi or self.hi),
            core.Box([-self.u] * len(self.n_u), [self.u] * len(self.n_u)),
        )
        bounds = self.bounds or (lambda a, b, c, d: natural_bounds(self.f, (a, b), (c, d)))
        if shrink:
            exact = bounds

            def bounds(*boxes):
                lo, hi = exact(*boxes)
                mid = 0.5 * (lo + hi)
                return np.minimum(lo + shrink, mid), np.maximum(hi - shrink, mid)

        nominal = core.DiscreteTimeSystem(lambda x, u, w: self.f(x, u), X, U)
        return core.StochasticSystem.from_nominal(
            nominal, GaussianNoise(std=self.std), nominal_box=bounds
        )

    def points(self, n_u=None):
        axes = [np.linspace(-self.u, self.u, n) for n in (n_u or self.n_u)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))

    def grid(self, shape=None):
        return RectangularPartition.uniform(self.lo, self.grid_hi or self.hi, shape or self.shape)

    def distance(self, x):
        """To the nearest unsafe box or side of the grid, in the axes ``near``."""
        near = list(self.near)
        lo, hi = np.array(self.lo)[near], np.array(self.hi)[near]
        d = np.minimum(x[:, near] - lo, hi - x[:, near]).min(axis=1)
        for b in self.avoid:
            gap = [np.maximum(np.maximum(a - x[:, i], x[:, i] - c), 0) for i, (a, c) in b.items()]
            d = np.minimum(d, np.sqrt(np.sum(np.square(gap), axis=0)))
        return np.maximum(d, 0)

    def starts(self, grid, rng):
        """First states of the simulated runs."""
        width = grid.lattice()[1]
        parts = []
        for a, b in self.x0:
            lo, hi = np.array(a, float), np.array(b, float)
            if np.all(lo == hi):
                q = grid.locate(lo[None])
                lo, hi = (c[0] for c in grid.cell_bounds(q))
                lo, hi = lo - self.widen * width, hi + self.widen * width
            parts.append(rng.uniform(lo, hi, (self.runs // len(self.x0), len(lo))))
        return np.vstack(parts)

    def train(self, seed):
        inside, unsafe = self.sets()
        return train_policy(
            self.system(), core.Box(self.lo, self.hi), self.system().input_space,
            lambda x: inside.contains(x),
            (lambda x: unsafe.contains(x)) if unsafe else (lambda x: np.zeros(len(x), bool)),
            np.random.default_rng(seed), PolicyOptions(steps=self.steps, **self.options),
            extra=(lambda x: -0.5 * np.maximum(1 - self.distance(x), 0)) if self.near else None,
            periodic=self.periodic,
        )  # fmt: skip


def rows(*columns):
    return np.stack(columns, axis=1)


def clip(v, a, b):
    """``np.clip`` in a form that interval arithmetic knows."""
    return np.minimum(np.maximum(v, a), b)


def mountain_car(x, u):
    p, v = x.T
    v = clip(v + 0.0015 * u[:, 0] - 0.0025 * np.cos(3 * p), -0.07, 0.07)
    return rows(p + v, v)


def pendulum(x, u):
    th, v = x.T
    v = v + (15 * np.sin(th) + 3 * u[:, 0]) * 0.05
    return rows(th + 0.05 * v, v)


def dubins3(x, u):
    px, py, th = x.T
    return rows(px + u[:, 1] * np.cos(th), py + u[:, 1] * np.sin(th), th + 0.85 * u[:, 0])


def dubins4(x, u):
    px, py, th, v = x.T
    return rows(px + v * np.cos(th), py + v * np.sin(th), th + 0.85 * u[:, 0],
                clip(v + 0.2 * u[:, 1], -0.5, 0.5))  # fmt: skip


def one_axis(p, v, u, damping=0.0):
    fall = v * np.abs(v) * damping if damping else 0.0
    return p + v + 0.5 * u, clip(v + u - fall, -2, 2)


def quad4(x, u, damping=0.0):
    a = one_axis(x[:, 0], x[:, 1], u[:, 0], damping)
    return rows(*a, *one_axis(x[:, 2], x[:, 3], u[:, 1], damping))


PAD = {0: (-9, -6), 2: (-5, 5)}


def quad4_battery(x, u):
    pad = np.all([(x[:, i] >= a) & (x[:, i] < b) for i, (a, b) in PAD.items()], axis=0)
    q = np.where(pad, np.minimum(x[:, 4] + 10, 100), x[:, 4] - 5)
    return np.column_stack([quad4(x[:, :4], u, 0.1), q])


def quad4_battery_box(a, b, c, d):
    lo, hi = natural_bounds(lambda x, u: quad4(x, u, 0.1), (a[:, :4], b[:, :4]), (c, d))
    # the pad ends at edges of cells: a cell lies on it or not
    on = np.all([(a[:, i] >= p - TOUCH) & (b[:, i] <= r + TOUCH) for i, (p, r) in PAD.items()], 0)
    # a battery is never above 100: the last cell [100, 105] stands for the full battery only. Every
    # step is a whole number of cells, so a box that ends at 100 is a point or never takes its end
    full = [np.minimum(e[:, 4], 100) for e in (a, b)]
    q = [np.where(on, np.minimum(e + 10, 100), e - 5) for e in full]
    return np.column_stack([lo, q[0]]), np.column_stack([hi, q[1]])


def collision(x, u):
    r = [clip(np.sqrt(x[:, 0] ** 2 + (x[:, 1] - c) ** 2) / 0.3, 0, 1) for c in (1.0, -1.0)]
    up = r[1] * (1 - r[0]) - (1 - r[1])
    return rows(x[:, 0] + 0.2 * r[1] * r[0] * u[:, 0],
                x[:, 1] + 0.2 * (r[1] * r[0] * u[:, 1] + up))  # fmt: skip


def triple(x, u):
    a, b, c = x.T
    u = u[:, 0]
    return rows(a + 0.045 * b + 0.35 * u, b + 0.045 * c + 0.45 * u, 0.9 * c + 0.5 * u)


def planar(x, u):
    v = x[:, 2] + 0.4 * u[:, 0]
    return rows(
        x[:, 0] + 0.2 * v * np.cos(PI * u[:, 1]), x[:, 1] + 0.2 * v * np.sin(PI * u[:, 1]), v
    )


def drone(x, u):
    a, v, b, w = x.T
    return rows(a + 0.5 * v + 0.125 * u[:, 0], v - 0.01 * v**3 + 0.5 * u[:, 0],
                b + 0.5 * w + 0.125 * u[:, 1],
                w - 0.005 * w**3 + 0.5 * u[:, 1] - 0.05 * np.sin(PI * a))  # fmt: skip


def one(*x):
    return [(x, x)]


CASES = {
    "MountainCar": Case(
        mountain_car, [0.005, 0.0005], [-1.2, -0.07], [0.6, 0.07], 1, one(-0.6, 0),
        {0: (0.45, 0.6), 1: (0, 0.07)}, [], [180, 280], (3,), [10, 10], [50, 50], 3, 1_000_000,
        (), runs=100),
    "Pendulum": Case(
        pendulum, [0.03, 0.1], [-PI, -8], [PI, 8], 2, one(0.99 * PI, 0),
        {0: (-0.1 * PI, 0.1 * PI), 1: (-1, 1)}, [], [300, 300], (11,), [25, 25], [5, 5], 5,
        1_000_000, (), (0,)),
    "Dubins3D": Case(
        dubins3, [0, 0, 0.25], [-10, -10, -PI], [10, 10, PI], 0.5, one(-7.5, -7.5, 0),
        {0: (-10, -5), 1: (5, 10)}, [{0: (-10, -1), 1: (-1, 1)}, {0: (-1, 1), 1: (-5, 5)}],
        [100] * 3, (5, 5), [1, 1, 10], [5] * 3, 9, 5_000_000, (0, 1), (2,),
        open_axes=(0, 1)),
    "Dubins4D": Case(
        dubins4, [0, 0, 0.1, 0], [-10, 0, -PI, -0.5], [10, 10, PI, 0.5], 0.5, one(-3, 2, PI / 2, 0),
        {0: (6, 9), 1: (6, 9)},
        [{0: (4, 5), 1: (5, 10)}, {0: (-1, 0), 1: (0, 5)}, {0: (-5, -1), 1: (4, 5)}],
        [100, 50, 100, 100], (5, 5), [1, 1, 25, 1], [5] * 4, 9, 20_000_000, (0, 1), (2,),
        open_axes=(0, 1, 3)),
    "Quadcopter4D": Case(
        quad4, [0.15, 0, 0.15, 0], [-20, -2, -20, -2], [20, 2, 20, 2], 1,
        one(-15, 0.01, -15, 0.01), {0: (12, 18), 2: (12, 18)},
        [{0: (-20, 8), 2: (-7, -4)}, {0: (-8, 20), 2: (4, 7)}, {0: (-4, 4), 2: (-14, -10)},
         {0: (-4, 4), 2: (10, 14)}],
        [80, 10, 80, 10], (5, 5), [10, 1, 10, 1], [4, 2, 4, 2], 9, 3_000_000, (0, 2),
        open_axes=(1, 3)),
    "Quadcopter4D+battery": Case(
        quad4_battery, [0.15, 0, 0.15, 0, 0], [-10, -2, -10, -2, 0], [10, 2, 10, 2, 100], 1,
        one(0.01, 0.01, -9, 0.01, 50), {0: (6, 10), 2: (6, 10), 4: (50, 105)},
        [{0: (-5, 5), 2: (-1, 1)}, {0: (-1, 1), 2: (-5, 5)}],
        [40, 10, 40, 10, 21], (5, 5), [10, 1, 10, 1, 1], [4, 2, 4, 2, 2], 25, 1_000_000, (0, 2),
        bounds=quad4_battery_box, grid_hi=[10, 2, 10, 2, 105],
        open_axes=(1, 3, 4)),
    "CollisionAvoidance": Case(
        collision, [0.05, 0.05], [-1, -1], [1, 1], 1,
        [((-1, -0.6), (-0.9, 0.6)), ((0.9, -0.6), (1, 0.6))], {0: (-0.2, 0.2), 1: (-0.2, 0.2)},
        [{0: (-0.3, 0.3), 1: (0.7, 1)}, {0: (-0.3, 0.3), 1: (-1, -0.7)}],
        [50, 50], (7, 7), [10, 10], [2, 2], 9, 100_000, ()),
    "TripleIntegrator": Case(
        triple, [0.01, 0.01, 0.005], [-1] * 3, [1] * 3, 1,
        [((-0.25, -0.25, -0.1), (-0.2, -0.2, 0.1)), ((0.2, 0.2, -0.1), (0.25, 0.25, 0.1))],
        {0: (-0.2, 0.2), 1: (-0.2, 0.2), 2: (-0.2, 0.2)},
        [{0: (-1, -0.9), 1: (-1, -0.9), 2: (-1, 0)}, {0: (0.9, 1), 1: (0.9, 1), 2: (0, 1)}],
        [100] * 3, (11,), [10] * 3, [5] * 3, 5, 500_000, ()),
    "PlanarRobot": Case(
        planar, [0.01, 0.01, 0], [-1] * 3, [1] * 3, 1, [((0.4, -0.8, -0.1), (0.6, -0.6, 0.1))],
        {0: (-1, -0.6), 1: (0.6, 1)},
        [{0: (-1, -0.8), 1: (-1, 0)}, {0: (-0.1, 1), 1: (0.8, 1)}, {0: (0.8, 1), 1: (0, 0.8)},
         {0: (-0.4, 0), 1: (-0.4, 0.1)}],
        [50] * 3, (5, 5), [10, 10, 1], [2] * 3, 9, 2_000_000, (),
        open_axes=(2,)),
    "Drone4D": Case(
        drone, [0, 0.01, 0, 0.01], [-0.5] * 4, [0.5] * 4, 0.5,
        [((-0.45, -0.1, -0.45, 0.25), (-0.35, 0.1, -0.35, 0.35))], {0: (0.3, 0.5), 2: (0.3, 0.5)},
        [{0: (0.2, 0.5), 2: (-0.5, -0.3)}, {0: (0, 0.2), 2: (-0.5, -0.1)},
         {0: (-0.5, 0), 2: (0.4, 0.5)}],
        [50, 20, 50, 20], (5, 5), [1, 10, 1, 10], [4] * 4, 9, 1_000_000, (),
        open_axes=(0, 2)),
}  # fmt: skip

# what the paper prints: dense, PPO median, (smallest, largest) of 5 seeds; cells of the PPO tube
TABLE_1 = {
    "MountainCar": (0.977, 0.963, (0.962, 0.964), 3.6e4),
    "Pendulum": (0.991, 0.979, (0.968, 0.986), 6.4e4),
    "Dubins3D": (0.994, 0.993, (0.992, 0.993), 2.9e5),
    "Quadcopter4D": (0.993, 0.990, (0.963, 0.991), 9.4e4),
    "Quadcopter4D+battery": (0.996, 0.987, (0.977, 0.987), 5.0e5),
    "Dubins4D": (None, 0.987, (0.904, 0.992), 2.3e6),
}
TABLE_2 = {"CollisionAvoidance": 0.999, "TripleIntegrator": 0.996, "PlanarRobot": 0.994,
           "Drone4D": 0.999}  # fmt: skip
# all inputs; as many inputs as the tube
TABLE_4 = {"MountainCar": (0.964, 0.964), "Pendulum": (0.987, 0.990), "Dubins3D": (0.978, 0.991),
           "Quadcopter4D": (0.0, 0.001)}  # fmt: skip
TABLE_5 = {
    "Dubins3D": ((1, 3, 5, 7), (1, 4, 9, 16, 25),
                 ((0, 0.002, 0.965, 0.972, 0.974), (0, 0.174, 0.990, 0.991, 0.991),
                  (0, 0.231, 0.993, 0.993, 0.993), (0, 0.246, 0.993, 0.993, 0.993))),
    "Quadcopter4D": (((1, 1, 1, 1), (2, 1, 2, 1), (4, 2, 4, 2), (6, 3, 6, 3)), (1, 4, 9, 16, 25),
                     ((0, 0, 0.006, 0.012, 0.012), (0, 0, 0.334, 0.476, 0.477),
                      (0, 0, 0.985, 0.993, 0.993), (0, 0, 0.992, 0.993, 0.993))),
}  # fmt: skip


# ------------------------------------------------------------------------- the runs
def stored(name):
    with np.load(DATA) as d:
        n = int(d[f"{name}/layers"])
        net = NeuralNetwork([d[f"{name}/W{i}"].astype(float) for i in range(n)],
                            [d[f"{name}/b{i}"].astype(float) for i in range(n)])  # fmt: skip
    c = CASES[name]
    U = c.system().input_space
    return TrainedPolicy(
        net, np.array(c.lo), np.array(c.hi), U.lo, U.hi, np.zeros((0, 3)), c.periodic
    )


def store(policies):
    out = dict(np.load(DATA)) if DATA.exists() else {}
    for name, p in policies.items():
        out[f"{name}/layers"] = np.array(len(p.network.weights))
        for i, (W, b) in enumerate(zip(p.network.weights, p.network.biases)):
            out[f"{name}/W{i}"], out[f"{name}/b{i}"] = W.astype(np.float32), b.astype(np.float32)
    np.savez_compressed(DATA, **out)


def tube_of(c, guide, margin=None, k=None):
    grid, rng = c.grid(), np.random.default_rng(0)
    target, avoid = c.sets()
    lo, hi = grid.cell_boxes(np.arange(grid.n_cells))
    stop = core.goal.labels.box_tests(target, lo, hi)[0]
    if avoid is not None:
        stop |= core.goal.labels.box_tests(avoid, lo, hi)[1]
    return ga.guided_tube(
        c.system(), grid, c.points(), guide, c.starts(grid, rng), margin=margin or c.margin,
        n_inputs=k or c.k, steps=128, rng=rng, stop=stop, periodic=c.periodic,
    )  # fmt: skip


def solve(c, tube, change=1e-4, shrink=0.0):
    a = ga.guided_abstraction(c.system(shrink), tube, noise_cells=c.noise, open_axes=c.open_axes)
    return a, ga.guided_reach_avoid(a, *c.sets(), change=change)


def first_value(c, r):
    """The smallest guaranteed probability over the cells of the first states."""
    tube, worst = r.controller.abstraction.relation.witness.tube, 1.0
    lo, hi = tube.grid.cell_boxes(tube.cells)
    for a, b in c.x0:
        if np.array_equal(a, b):
            worst = min(worst, float(r.at(np.array(a, float))))
            continue
        a, b = np.array(a) + TOUCH, np.array(b) - TOUCH
        first, last = tube.grid.box_to_cells(a[None], b[None])
        hit = np.all((lo < b) & (hi > a), axis=1)
        if hit.sum() < np.prod(last - first + 1):
            return 0.0  # a first state outside the tube
        worst = min(worst, float(r.lower[:-1][hit].min()))
    return worst


def simulate(c, r, n=1000, steps=1000):
    """The share of ``n`` runs from the first states that reach the target first."""
    rng = np.random.default_rng(1)
    system, (target, avoid) = c.system(), c.sets()
    tube = r.controller.abstraction.relation.witness.tube
    x = np.vstack([rng.uniform(a, b, (n // len(c.x0), len(a))) for a, b in c.x0])
    won, total = 0, len(x)
    for _ in range(steps):
        y = np.array(x)
        for i in c.periodic:
            y[:, i] = c.lo[i] + np.mod(x[:, i] - c.lo[i], c.hi[i] - c.lo[i])
        done = target.contains(y)
        bad = np.zeros(len(x), bool) if avoid is None else avoid.contains(y)
        won += int((done & ~bad).sum())
        q = tube.state_of(x)
        go = ~done & ~bad & (r.policy[q] >= 0)
        x, q = x[go], q[go]
        if not len(x):
            break
        x = system.sample_step(rng, x, tube.points[tube.choices[q, r.policy[q]]])
    return won / total


def values(c, tube, change=1e-4):
    """The guaranteed probability with boxes as they are and with boxes shrunk as in the code of the
    authors, and the simulated success rate of the first controller."""
    _, r = solve(c, tube, change)
    out = [first_value(c, r), simulate(c, r)]
    del r
    return out[0], first_value(c, solve(c, tube, change, shrink=SHRINK)[1]), out[1]


def table_1(names, dense):
    print("Table 1: guaranteed probability of the first state")
    print("  system                 model  cells x inputs    ddma  as code  simulated  paper")
    for name in names:
        c, (p_dense, p_ppo, (low, high), cells) = CASES[name], TABLE_1[name]
        if name in dense:
            tube = ga.full_tube(c.grid(), c.points(), c.periodic)
            v, code, share = values(c, tube)
            size = f"{tube.n_cells:8} x {len(tube.points):2}"
            print(f"  {name:22} dense {size}    {v:.3f}  {code:.3f}    {share:.3f}      "
                  f"{p_dense:.3f}", flush=True)  # fmt: skip
        tube = tube_of(c, stored(name))
        v, code, share = values(c, tube)
        print(f"  {name:22} PPO   {tube.n_cells:8} x {c.k:2}    {v:.3f}  {code:.3f}    {share:.3f}"
              f"      {p_ppo:.3f} [{low:.3f}, {high:.3f}], {cells:.1e} cells",
              flush=True)  # fmt: skip


def table_2(names):
    print("Table 2: smallest guaranteed probability over the set of first states")
    print("  (the paper stops once it passes 0.99)       ddma  as code  simulated  paper")
    for name in names:
        c = CASES[name]
        tube = tube_of(c, stored(name))
        v, code, share = values(c, tube)
        print(f"  {name:22} PPO   {tube.n_cells:8} x {c.k:2}    {v:.3f}  {code:.3f}    {share:.3f}"
              f"      {TABLE_2[name]:.3f}", flush=True)  # fmt: skip


def table_4(names):
    print("Table 4: the full grid with about as many pairs as the tube (as code)")
    print("  system                 all inputs: grid, value (paper)   as many inputs as the tube")
    for name in names:
        c, out = CASES[name], []
        pairs = tube_of(c, stored(name)).n_pairs
        few = {3: (3,), 5: (5,), 9: (3, 3)}[c.k]
        for n_u, paper in zip((c.n_u, few), TABLE_4[name]):
            scale = (pairs / (np.prod(c.shape) * np.prod(n_u))) ** (1 / len(c.shape))
            shape = [max(1, round(n * scale)) for n in c.shape]
            tube = ga.full_tube(c.grid(shape), c.points(n_u), c.periodic)
            v = first_value(c, solve(c, tube, shrink=SHRINK)[1])
            out.append(f"{'x'.join(map(str, shape)):14} {v:.3f} ({paper:.3f})")
        print(f"  {name:22} {out[0]:32}   {out[1]}", flush=True)


def table_5():
    print("Table 5: size of the tube, one trained controller (as code; paper: mean of 5)")
    for name, (margins, inputs, paper) in TABLE_5.items():
        c = CASES[name]
        guide = stored(name)
        print(f"  {name}: margin, then value (paper) for {', '.join(map(str, inputs))} inputs")
        for margin, row in zip(margins, paper):
            out = []
            for k, p in zip(inputs, row):
                tube = tube_of(c, guide, margin, k)
                v = first_value(c, solve(c, tube, 1e-3, shrink=SHRINK)[1])
                out.append(f"{v:.3f} ({p:.3f})")
            print(f"    {margin}  {'  '.join(out)}", flush=True)


def best_input_part():
    """R-0139, item 3: in each cell the input with the best final value, as in the source."""
    print(
        "The input with the best final value instead of the one that raised it last (first states)"
    )
    for name in ("CollisionAvoidance", "PlanarRobot"):
        c = CASES[name]
        a, r = solve(c, tube_of(c, stored(name)))
        model, V = a.abstract.stochastic_transitions(), r.lower
        P, rows = model.n_inputs, np.flatnonzero(r.policy >= 0)
        table = model.mean(V, pairs=(rows[:, None] * P + np.arange(P)).ravel()).reshape(-1, P)
        for label, chosen in (("best final value", table.argmax(axis=1)), ("kept", r.policy[rows])):
            W = ga.tube_masks(a.relation.witness.tube, *c.sets())[0].astype(float)
            for _ in range(5000):
                new = np.maximum(model.mean(W, pairs=rows * P + chosen), W[rows])
                rise = np.max(new - W[rows])
                W[rows] = new
                if rise < 1e-9:
                    break
            lost = np.max(V[rows] - W[rows])
            print(f"  {name:20} {label:17} largest loss of any cell {max(lost, 0):.6f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--train", nargs="*", metavar="SYSTEM")
    parser.add_argument("--only", nargs="*", metavar="SYSTEM", help="Tables 1 and 2, these systems")
    args = parser.parse_args()
    if args.train is not None:
        for name in args.train or CASES:
            p = CASES[name].train(0)
            store({name: p})
            won, lost = p.record[-20:, 1:].mean(axis=0)
            print(f"trained {name}: {won:.2f} of the last runs reached the target, "
                  f"{lost:.2f} failed", flush=True)  # fmt: skip
        return
    dense = ["MountainCar", "Pendulum", "Dubins3D", "Quadcopter4D"]
    quick = ["CollisionAvoidance", "PlanarRobot"]
    medium = ["MountainCar", "Pendulum", *TABLE_2]
    names = args.only or ([*TABLE_1, *TABLE_2] if args.large else medium if args.full else quick)
    if any(n in TABLE_1 for n in names):
        table_1([n for n in names if n in TABLE_1], dense)
    if any(n in TABLE_2 for n in names):
        table_2([n for n in names if n in TABLE_2])
    if args.only is None:
        best_input_part()
    if args.full or args.large:
        table_4(TABLE_4 if args.large else ["MountainCar", "Pendulum"])
    if args.large:
        table_5()


if __name__ == "__main__":
    main()
