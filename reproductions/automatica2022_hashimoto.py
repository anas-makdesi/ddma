"""Hashimoto, Saoud, Kishida, Ushio, Dimarogonas, Automatica 146 (2022), 110646, Sec. 6
(read as arXiv:2004.01879v4): cruise control with friction learned by a Gaussian process.

    x1+ = x1 + a          leader's speed, |a| <= 0.2, 15 <= x1 <= 25 assumed
    x2+ = x2 + u + d(x2)  own speed, d(x2) = -(60 + 1.2 x2 + x2^2) / 1000 unknown, |u| <= 1
    x3+ = x3 + x1 - x2    distance; safe: x3 >= 2 x2

The printed settings admit no invariant set, for any data (parts 1 to 3), so the paper's
numbers cannot be regenerated from them. Parts 4 to 8 run the paper's algorithms with settings
under which the example is solvable:

- a kernel whose function space contains d (Matern 3/2, length scale 1; the paper's B = 2 is
  then a true bound) in place of the squared exponential one, for which no bound exists;
- cells and one margin per coordinate (ddma.methods.gp_abstraction.GPOracle) in place of
  Def. 5, and exact observations of d (the leader's acceleration does not act on x2);
- the leader stays in [17, 25] in place of [15, 25] (on a grid the car cannot keep its distance
  to a leader that drives at the car's own lowest speed for ever; 17 is a
  round choice, 16 works too);
- a distance above 80 m counts as 80 m (x3 = 80 stands for x3 >= 80).

Run: python reproductions/automatica2022_hashimoto.py [--full]
(about 40 s; --full adds longer explorations and parts 6 and 7, about 2.5 min more)
"""

import argparse

import numpy as np

from ddma import RectangularPartition
from ddma.core import Box
from ddma.core.finite_model.finite import as_finite
from ddma.methods.bounded_derivatives import BoundedDerivativeModel
from ddma.methods.gp_abstraction import (
    AffineImage,
    GPOracle,
    Residual,
    definition5_margin,
    gp_safety,
    safe_exploration,
)
from ddma.methods.symbolic import grid_partition
from ddma.numerics.rkhs_regression import (
    NoisyGaussianProcess,
    RadialKernel,
    polynomial_rkhs_norm,
    rkhs_norm_lower_bound,
)

COEF = -np.array([60.0, 1.2, 1.0]) / 1000
LEAD, SPEED, DIST = (17.0, 25.0), (15.0, 25.0), (30.0, 80.0)
ETA = 0.2
INPUTS = np.linspace(-1, 1, 11)[:, None]
X = Box([LEAD[0], SPEED[0], DIST[0]], [LEAD[1], SPEED[1], DIST[1]])
AFFINE = AffineImage(
    np.array([[1.0, 0, 0], [0, 1, 0], [1, -1, 1]]), np.array([[0.0], [1], [0]]), np.zeros(3)
)
MATERN = RadialKernel("matern32", 1.0)
B2 = 2.0


def d(v):
    """The friction term, unknown to the learner."""
    return np.polynomial.polynomial.polyval(v, COEF)


def f(x, u):
    """The known part."""
    return x @ AFFINE.A.T + u @ AFFINE.B.T


def known_box(lo, hi, u):
    """Box image of the known part; the top distance cell stands for every distance above."""
    a, b = AFFINE(lo, hi, u)
    top = DIST[1]
    b[:, 2] = np.where(hi[:, 2] >= top - 1e-9, top, np.minimum(b[:, 2], top))
    a[:, 2] = np.minimum(a[:, 2], b[:, 2])
    return a, b


def safe(lo, hi):
    """Cells inside {x3 >= 2 x2}."""
    return lo[:, 2] >= 2 * hi[:, 1] - 1e-9


class KnownRange:
    """A given range of d over boxes of x2, in place of a Gaussian process (baselines)."""

    dim, sources = 1, ()

    def __init__(self, box_range):
        self.box_range = box_range

    def assumption(self):
        """Stated by the caller."""
        from ddma.core import Assumption

        return Assumption(name="range", statement="d lies in the given range")


def grid():
    """The 0.2 grid on X."""
    return grid_partition(X, np.round((X.hi - X.lo) / ETA).astype(int))


def oracle(gp, freeze=0.0, parts=20, lead=LEAD):
    """The successor oracle with friction model ``gp``."""
    return GPOracle(
        known_box, [Residual(1, (1,), gp)], [0.2, 0, 0], parts=parts, clip={0: lead}, freeze=freeze
    )


def solve(gp, parts=20):
    """The safety game with friction model ``gp``."""
    return gp_safety(oracle(gp, parts=parts), X, INPUTS, grid(), safe)


def count(gp, parts=20):
    """Winning cells with friction model ``gp``."""
    return int(solve(gp, parts).domain.sum())


def part1():
    """The RKHS norm of d on [15, 25] and the paper's estimate of it (App. A)."""
    print("1. RKHS norm of d on [15, 25] (paper: estimate 1.67, B = 2)")
    v = np.linspace(*SPEED, 500)
    for name, kernel in (
        ("squared exponential exp(-|x-y|^2)", RadialKernel("squared_exponential", 0.5**0.5)),
        ("exponential exp(-|x-y|), as printed", RadialKernel("exponential", 1.0)),
        ("Matern 3/2, length scale 1", MATERN),
    ):
        exact = polynomial_rkhs_norm(COEF, *SPEED, kernel)
        low = [rkhs_norm_lower_bound(kernel, v, d(v), s) for s in (1e-2, 1e-3, 1e-4)]
        print(
            f"   {name:38s} exact {exact:6.3f}, App. A with 500 points, regulariser 1e-2, "
            f"1e-3, 1e-4: {low[0]:.3f} {low[1]:.3f} {low[2]:.3f}"
        )


def part2():
    """Def. 5 with the printed settings: the game on x2 alone, d known exactly."""
    print(
        "2. Def. 5 as printed (eps = eta_x = sigma_v = 0.2, B = 2; L_f = 3, the smallest valid one)"
    )
    v = np.round(np.arange(SPEED[0], SPEED[1] + ETA / 2, ETA), 10)
    for name, kernel in (
        ("squared exponential", RadialKernel("squared_exponential", 0.5**0.5)),
        ("exponential", RadialKernel("exponential", 1.0)),
        ("no margin for d at all", None),
    ):
        holder = 0.0 if kernel is None else kernel.holder_constant(B2)
        m = float(definition5_margin(ETA, ETA, 3.0, holder, 0.2))
        y = v[:, None] + INPUTS[:, 0] + d(v)[:, None]
        first = np.ceil((y - m - SPEED[0]) / ETA - 1e-9)
        last = np.floor((y + m - SPEED[0]) / ETA + 1e-9)
        win = np.ones(v.size, bool)
        while True:
            total = np.concatenate([[0], np.cumsum(win)])
            inside = (first >= 0) & (last < v.size)
            a = np.clip(first, 0, v.size - 1).astype(int)
            b = np.clip(last, 0, v.size - 1).astype(int)
            new = win & np.any(inside & (total[b + 1] - total[a] == b - a + 1), axis=1)
            if np.array_equal(new, win):
                break
            win = new
        print(f"   {name:24s} margin on x2 {m:.3f} per side, winning speeds {int(win.sum())} of 51")
    print("   (d known exactly; with learned bounds the sets are smaller still)")


def part3():
    """What data can teach when every observation may be off by 0.2."""
    print("3. Mean half width of the bound on d, 300 points on [15, 25], B = 2, Matern 3/2")
    rng = np.random.default_rng(0)
    x, q = rng.uniform(*SPEED, 300), np.linspace(*SPEED, 401)
    e = rng.uniform(-1, 1, 300)
    for noise in (0.2, 0.02, 0.0):
        w = []
        for bound in ("last", "prefixes", "reed"):
            gp = NoisyGaussianProcess(MATERN, x, d(x) + noise * e, B2, noise, bound=bound)
            lo, hi = gp.interval(q)
            assert np.all((lo <= d(q) + 1e-9) & (d(q) <= hi + 1e-9))
            w.append(gp.half_width(q).mean())
        print(
            f"   observation error {noise:4.2f}: Lemma 2 {w[0]:.4f}, over all prefixes {w[1]:.4f}, "
            f"bound of Reed et al. 2025 {w[2]:.4f}"
        )
    for name, kernel in (("Matern 3/2", MATERN), ("exponential", RadialKernel("exponential", 1.0))):
        shift = polynomial_rkhs_norm([0.2], *SPEED, kernel) + polynomial_rkhs_norm(
            COEF, *SPEED, kernel
        )
        print(f"   {name}: the norms of d and of the constant 0.2 add up to {shift:.3f} <= 2, so")
        print(
            "   no sound bound for errors up to 0.2 goes below 0.2 if they happen to be 0, as here"
        )
    print(f"   without data, the paper's uniform range: {(0.71 - 0.30) / 2:.4f}")


def first_phase(rng, steps=30):
    """The initial controller: follow a slow speed profile below the leader's speed."""
    x, xs, ys = np.array([20.0, 20.0, 60.0]), [], []
    for t in range(steps):
        goal = 17.4 + 1.7 * np.cos(2 * np.pi * t / steps) + rng.uniform(-0.1, 0.1)
        u = np.array([np.clip(np.round(5 * (0.5 + goal - x[1])) / 5, -1, 1)])
        new = plant(x, u, rng)
        xs.append(x[1])
        ys.append(new[1] - x[1] - u[0])
        x = new
    return x, np.array(xs), np.array(ys)


def plant(x, u, rng, lead=LEAD):
    """One step of the real system."""
    a = rng.uniform(-0.2, 0.2)
    return np.array(
        [
            np.clip(x[0] + a, *lead),
            x[1] + u[0] + d(x[1]),
            min(x[2] + x[0] - x[1], DIST[1]),
        ]
    )


def part4(rounds, patience, freeze=0.0):
    """Algs. 2 to 5: explore inside the invariant set, learn, repeat."""
    rng = np.random.default_rng(0)
    x, xs, ys = first_phase(rng)
    gp = NoisyGaussianProcess(MATERN, xs, ys, B2, 0.0)
    r = safe_exploration(
        lambda x, u: plant(x, u, rng), f, oracle(gp, freeze), X, INPUTS, grid(), safe, x,
        steps=30, max_rounds=rounds, patience=patience,
    )  # fmt: skip
    states = np.vstack([q.states for q in r.rounds])
    ok = np.all(states[:, 2] >= 2 * states[:, 1])
    print(f"   rho = {freeze}: winning cells per round {r.sizes} ({r.stopped})")
    print(
        f"   {len(states)} visited states, all safe: {bool(ok)}; ranges of d computed: "
        f"{r.rounds[-1].n_ranges_computed} (50 per round without Alg. 4)"
    )
    return xs, ys


def derivative_ranges(xs, ys):
    """d from the same data and bounds on its derivative instead of its norm: the
    bounded-derivative model of [makdesi2023bounded] in one variable."""
    edges = np.round(SPEED[0] + ETA * np.arange(51), 10)
    part = RectangularPartition([edges, np.array([-1.0, 1.0])])
    slope = [COEF[1] + 2 * COEF[2] * v for v in (SPEED[1], SPEED[0])]
    model = BoundedDerivativeModel.from_data(
        xs[:, None], np.zeros((len(xs), 1)), ys[:, None], part,
        [[slope[0]]], [[slope[1]]], [[0.0]], [[0.0]], method="growth",
    )  # fmt: skip

    def box_range(lo, hi, parts):
        a, b = model.bounds((lo + hi) / 2, np.zeros((len(lo), 1)))
        return a[:, 0], b[:, 0]

    return KnownRange(box_range)


def part5(xs, ys):
    """Baselines: uniform range (the paper's comparison), exact d, derivative bounds."""
    n = int(np.prod(np.round((X.hi - X.lo) / ETA)))
    print(f"5. Winning cells of {n}, by what is known about d")
    # the paper's rounded range; d(25) = -0.715 lies just outside, and [-0.715, -0.303] wins the
    # same number of cells
    uniform = KnownRange(lambda a, b, p: (np.full(len(a), -0.71), np.full(len(a), -0.30)))
    exact = KnownRange(lambda a, b, p: (d(b[:, 0]), d(a[:, 0])))
    print(f"   uniform range [-0.71, -0.30], no data      {count(uniform)}")
    floor = KnownRange(lambda a, b, p: (d(b[:, 0]) - 0.2, d(a[:, 0]) + 0.2))
    print(f"   d within 0.2, the limit of part 3          {count(floor)}")
    gp = NoisyGaussianProcess(MATERN, xs, ys, B2, 0.0)
    print(f"   30 observations, RKHS norm <= 2            {count(gp)}")
    print(f"   30 observations, bounds on the derivative  {count(derivative_ranges(xs, ys))}")
    rng = np.random.default_rng(1)
    v = rng.uniform(*SPEED, 300)
    gp = NoisyGaussianProcess(MATERN, v, d(v), B2, 0.0)
    print(f"   300 observations on all of [15, 25], RKHS  {count(gp)}")
    print(f"   300 observations, derivative               {count(derivative_ranges(v, d(v)))}")
    print(f"   d known exactly                            {count(exact)}")
    return v


def part6(v):
    """Table 1: the influence of B, with 300 random and 1000 equally spaced observations.

    The second column also uses a smaller regulariser (1e-5 for 1e-3) and more parts per cell (400
    for 20); neither changes the zeros of the first. B = 100 is left out."""
    print("6. Table 1 (paper: 41033, 40210, 39117, 32617 for B = 2, 50, 100, 200)")
    q, even = np.linspace(*SPEED, 401), np.linspace(*SPEED, 1000)
    for b in (2.0, 5.0, 50.0, 200.0):
        gp = NoisyGaussianProcess(MATERN, v, d(v), b, 0.0)
        fine = NoisyGaussianProcess(MATERN, even, d(even), b, 0.0, regulariser=1e-5)
        print(
            f"   B = {b:3.0f}: 300 random {count(gp):6d} cells (mean half width "
            f"{gp.half_width(q).mean():.3f}), 1000 equally spaced {count(fine, 400):6d} "
            f"({fine.half_width(q).mean():.4f})"
        )


def part7(v):
    """The temporal logic goal of Sec. 6: always safe, and mode i now means spec i in two steps.

    mode 1 (keep 22 m/s within 0.2): x3 >= 60; mode 2 (distance / speed = 2.4 within 0.2):
    x3 < 60, as in the paper's figure (its text prints x3 <= 60 for mode 1). The leader stays in
    [17, 23]: up to 25 m/s ddma finds no controller on this grid. The state of the
    game is the cell and the mode one step ago, so two sets of cells suffice."""
    print("7. always safe, and mode_i implies spec_i two steps later (1000 observations)")
    inputs = np.linspace(-1, 1, 21)[:, None]
    box = Box([17.0, X.lo[1], X.lo[2]], [23.0, X.hi[1], X.hi[2]])
    cells = grid_partition(box, np.round((box.hi - box.lo) / [0.5, 0.1, 0.25]).astype(int))
    gp = NoisyGaussianProcess(MATERN, v, d(v), B2, 0.0)
    ctrl = gp_safety(oracle(gp, parts=100, lead=(17.0, 23.0)), box, inputs, cells, safe)
    abst = ctrl.abstraction
    game = as_finite(abst)
    lo, hi = abst.X.cell_boxes(np.arange(abst.n_states))
    mode = np.where(lo[:, 2] >= 60 - 1e-9, 0, 1)
    spec = [
        (lo[:, 1] >= 21.8 - 1e-9) & (hi[:, 1] <= 22.2 + 1e-9),
        (lo[:, 2] / hi[:, 1] >= 2.2 - 1e-9) & (hi[:, 2] / lo[:, 1] <= 2.6 + 1e-9),
    ]
    # win[m]: cells from which the goal can be kept when the mode one step ago was m. The next
    # cell must meet spec[m] and lie in win[mode of the present cell].
    win = [ctrl.domain.copy(), ctrl.domain.copy()]
    while True:
        new = []
        for m in (0, 1):
            keep = np.zeros(abst.n_states, bool)
            for now in (0, 1):
                goal, ask = spec[m] & win[now], win[m] & (mode == now)
                if goal.any() and ask.any():
                    keep |= np.asarray(game.pre(goal, among=ask), bool) & ask
            new.append(keep)
        if all(np.array_equal(a, b) for a, b in zip(new, win)):
            break
        win = new
    print(
        f"   {abst.n_states} cells, {abst.n_inputs} inputs: {int(win[0].sum())} winning cells "
        f"after mode 1, {int(win[1].sum())} after mode 2"
    )
    start = np.zeros(abst.n_states, bool)
    for now in (0, 1):
        ask = ctrl.domain & (mode == now)
        start |= np.asarray(game.pre(win[now], among=ask), bool) & ask
    print(f"   {int(start.sum())} winning cells at the start, when no mode came before")
    if not win[0].any():
        return
    rng, runs, worst = np.random.default_rng(2), 0, [0.0, 0.0]
    for m0 in (0, 1):
        for q in rng.choice(np.flatnonzero(win[m0]), 25):
            x, last = rng.uniform(lo[q], hi[q]), m0
            for _ in range(200):
                q = int(abst.cell_of(np.minimum(x, box.hi - 1e-9)[None])[0])
                goal = spec[last] & win[mode[q]]
                ps = np.flatnonzero(game.all_in_row(q, goal))
                due, last = last, mode[q]
                x = plant(x, inputs[rng.choice(ps)], rng, (17.0, 23.0))
                error = abs(x[1] - 22) if due == 0 else abs(x[2] / x[1] - 2.4)
                worst[due] = max(worst[due], error)
                assert x[2] >= 2 * x[1] - 1e-9
            runs += 1
    print(
        f"   {runs} simulated runs of 200 steps: always safe, largest error {worst[0]:.3f} in "
        f"speed (mode 1) and {worst[1]:.3f} in distance over speed (mode 2), both allowed up to 0.2"
    )


def main():
    """Run all parts."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="also the long runs, parts 6 and 7")
    full = ap.parse_args().full
    part1()
    part2()
    part3()
    print("4. Safe exploration, 30 steps per round, B = 2, exact observations of d")
    xs, ys = part4(10, 1)
    if full:
        print("   the same, stopping after 5 rounds without a new cell")
        part4(20, 5)
        part4(20, 5, freeze=0.05)
    v = part5(xs, ys)
    if full:
        part6(v)
        part7(np.random.default_rng(1).uniform(*SPEED, 1000))


if __name__ == "__main__":
    main()
