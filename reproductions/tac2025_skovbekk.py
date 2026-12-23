"""Skovbekk, Laurenti, Frew, Lahijanian, "Formal Verification of Unknown Dynamical Systems via
Gaussian Process Regression", IEEE TAC 70(8), 2025, Sec. VI (read as arXiv:2201.00655v2).

    x+ = f(x, a),  y = x + v,  v normal with standard deviation 0.01;  f unknown, learned from
    data (x, a, f(x, a) + v) with the squared exponential kernel (length scale 1, variance 1)

The paper gives every cell of a grid a lower and an upper probability for a formula. Two steps
of its argument do not hold (theory page R-0124):

- part 1: the norm bound of Prop. 2 is false, and none exists for the paper's own examples;
- part 2: Thms. 1 and 2 multiply the probability of a small learning error over the steps of a run,
  as if the error were drawn anew each time. A cell can get 0.96 although the answer is wrong for
  20 % of the data sets. (The two small examples use the exact law of the error.)

Parts 3 to 7 redo the figures with the corrected method (one confidence, 0.95, for all errors at
once; ddma.methods.gp_verification). The paper's counts were read off the pixels of its figures.
Its norm bounds are not printed ("we selected an upper-bound for the numerator for each example");
here B and the misfit are computed from the true f, which only an experiment can do.

Not redone: the barrier functions of Fig. 3, the Dubins car of Fig. 8 (controller, speed and
time step not printed; 35 h), computation times as such, and the factors 48, 24, 16 of Sec. VI-A
(widths of the printed model).

Run: python reproductions/tac2025_skovbekk.py [--full]
(--full adds 2,000 data in Fig. 2, the finest grids of Fig. 4, more data for Fig. 5 and the grid of
Fig. 7 as printed)
"""

import argparse

import numpy as np

from ddma import RectangularPartition
from ddma.core import Assumption, Box
from ddma.methods.gp_verification import LearnedMap, learned_transitions, printed_model
from ddma.numerics.gp_confidence import ConfidentGaussianProcess, rkhs_approximation
from ddma.numerics.rkhs_regression import RadialKernel
from ddma.synthesis.pctl import check_formula

KERNEL = RadialKernel("squared_exponential", 1.0, 1.0)
NOISE = 0.01
DELTA = 0.05
A_UNTIL = np.array([[0.4, 0.1], [0.0, 0.5]])  # Sec. VI-A
A_STAY = np.array([[0.8, 0.5], [0.0, 0.5]])  # Sec. VI-B, also mode 1 of Sec. VI-C
A_MODE2 = np.array([[0.5, 0.0], [-0.5, 0.8]])
SQUARE1, SQUARE2 = Box([-1, -1], [1, 1]), Box([-2, -2], [2, 2])


class Linear:
    """Known linear maps, one per action, as a successor oracle (the paper's baseline)."""

    def __init__(self, *matrices):
        self.matrices, self.n_actions = matrices, len(matrices)

    def box_image(self, lo, hi, u):
        """Exact range of every coordinate over the boxes."""
        A = self.matrices[int(u[0])]
        c, r = (lo + hi) / 2 @ A.T, (hi - lo) / 2 @ np.abs(A).T
        return c - r, c + r

    def assumption(self):
        """The map is known."""
        return Assumption("known_map", "the map is linear with the given matrix")


def linear_prior(A, box, centres):
    """``(B, misfit)`` that are true for the rows of A on the box."""
    return [
        rkhs_approximation(
            KERNEL, lambda x, a=a: x @ a, lambda x, a=a: np.tile(a, (len(x), 1)), 0.0,
            box.lo, box.hi, centres=centres, ridge=1e-8, points=600,
        )
        for a in A
    ]  # fmt: skip


def learn(f, box, T, prior, delta, rng, regulariser=(1.0, 1.0)):
    """One process per coordinate from T uniform points; ``regulariser`` in units of the noise."""
    x = rng.uniform(box.lo, box.hi, (T, 2))
    y = f(x) + NOISE * rng.normal(size=(T, 2))
    return [
        ConfidentGaussianProcess(
            KERNEL, x, y[:, i], B, NOISE, delta / 2, regulariser=regulariser[i] * NOISE, misfit=z
        )
        for i, (B, z) in enumerate(prior)
    ]


def grid(box, m):
    """The grid with m by m cells."""
    return RectangularPartition.uniform(box.lo, box.hi, [m, m])


def counts(found):
    """``yes / no / undecided`` as text, without the state outside."""
    y, n = int(found.yes[:-1].sum()), int(found.no[:-1].sum())
    return f"{y:5d} / {n:4d} / {len(found.yes) - 1 - y - n:4d}"


def wrong_answers(found, partition, f, holds, rng, runs=20_000):
    """Number of random states whose true run contradicts the answer of their cell."""
    x = rng.uniform(partition.lo, partition.hi, (runs, 2))
    q, true = partition.index_of(x), holds(x, f)
    return int(np.sum(found.yes[q] & ~true) + np.sum(found.no[q] & true))


def until(avoid, goal, box, steps):
    """The true answer of "in the goal within ``steps`` steps, until then in the box and out of
    ``avoid``"."""

    def member(x, sets):
        return np.any([np.all((x >= s.lo) & (x <= s.hi), axis=1) for s in sets], axis=0)

    def holds(x, f):
        done, alive = np.zeros(len(x), bool), np.ones(len(x), bool)
        for t in range(steps + 1):
            done |= alive & member(x, goal)
            alive &= ~done & ~member(x, avoid) & member(x, [box])
            if t < steps:
                x = np.where(alive[:, None], f(np.where(alive[:, None], x, 0.0)), x)
        return done

    return holds


def part1():
    """Proposition 2 and Assumption 1."""
    print("1. The norm bound (Prop. 2): |f| <= sup |f| / inf k^(1/2)")
    x = np.linspace(0, 1, 1001)[:, None]
    k = KERNEL(x, np.array([[0.0], [1.0]]))
    norm = np.sqrt(2 - 2 * np.exp(-0.5))
    bound = np.abs(k[:, 0] - k[:, 1]).max() / np.sqrt(np.exp(-0.5))
    print(f"   f = k(0, .) - k(1, .) on [0, 1]: norm {norm:.3f}, bound {bound:.3f}")
    print("   f(x) = x on [-1, 1], functions with norm B at distance zeta:")
    for ridge in (1e-2, 1e-4, 1e-6, 1e-8):
        B, zeta = rkhs_approximation(
            KERNEL, lambda x: x[:, 0], np.ones_like, 0.0, [-1.0], [1.0], ridge=ridge, points=20_001
        )
        print(f"   B = {B:6.3f}   zeta = {zeta:.1e}")
    print("   zeta = 0 is impossible for every B")


def part2():
    """The probability of an error is not a probability per step."""
    print("2. The learning error does not change from step to step (Thms. 1 and 2)")
    ridge = 0.6 / 6.9
    noise, chance = 1.5 * ridge * np.array([1.0, -4.0]), np.array([0.8, 0.2])
    gains = (1.5 + noise) / (1 + ridge)  # learned from f(1) = 1.5 with the kernel k(x, y) = x y
    X = RectangularPartition([np.array([-2, -1.2, 1.2, 2.0])])
    lo, hi = X.cell_boxes(np.arange(3))
    far = np.maximum(np.abs(lo), np.abs(hi))
    print(f"   f(x) = 1.5 x, one datum at x = 1 with zero-mean error {noise.round(3)}")

    def failure(i, a, eps):
        """The exact probability that the error exceeds eps somewhere in the cell."""
        return sum(p * (np.abs(1.5 - g) * far > eps) for p, g in zip(chance, gains))

    for g, p in zip(gains, chance):
        image = np.sort(np.stack([g * lo, g * hi]), axis=0)
        model = printed_model(image[0][:, None], image[1][:, None], failure, X)
        out = np.arange(4) == 3
        found = check_formula(model, "P<=0.05 [ F<=2 out ]", {"out": out})
        print(
            f"   with probability {p:.1f} the learned gain is {g:.1f} and the printed lower bound "
            f"for staying two steps is {1 - found.upper[1]:.2f} on [-1.2, 1.2]"
        )
    print(
        "   but 1 -> 1.5 -> 2.25 leaves [-2, 2]: a wrong answer 'yes at 0.95' for 20 % of the data"
    )
    print("   f(x) = 0, kernel 1, sigma^2 = 3, one datum with error 0, 4, -4 (0.9, 0.05, 0.05)")
    X = RectangularPartition([np.array([-3, -0.25, 0.25, 3.0])])
    ones = np.ones((3, 1, 1))  # the learned map when the error is 4
    model = printed_model(ones, ones, lambda i, a, eps: 0.1 * (eps < 1), X)
    last = np.arange(4) == 2
    lows = [
        check_formula(model, f"P>=0.95 [ F<={k} last ]", {"last": last}).lower[1] for k in (1, 2, 3)
    ]
    print(
        "   for 5 % of the data the learned map is 1 and the printed lower bounds for reaching "
        f"[0.25, 3]\n   within 1, 2, 3 steps are {', '.join(f'{v:.3f}' for v in lows)}; "
        "the system goes to 0 and stays there"
    )


AVOID1 = [
    Box([-0.5, 0], [0, 0.5]), Box([0, -0.5], [0.5, 0]),
    Box([0.5, 0.5], [1, 1]), Box([-1, -1], [-0.5, -0.5]),
]  # fmt: skip
GOAL1 = [Box([0, 0], [0.5, 0.5]), Box([-0.5, -0.5], [0, 0])]


def error_as_printed(g, B, x):
    """Mean over the points of the error bound of Prop. 1 with norm bound B."""
    k = KERNEL(g.x, x)
    G = np.linalg.solve(KERNEL(g.x, g.x) + g.regulariser**2 * np.eye(len(g)), k)
    sd = np.sqrt(np.maximum(1 - np.sum(k * G, axis=0), 0))
    return (g.printed_beta(DELTA) - g.norm_bound + B) * sd.mean()


def part3(full):
    """Fig. 2: reach D and avoid O, linear system."""
    print("3. Fig. 2, P>=0.95 [!O U D], 1024 cells: yes / no / undecided")
    X, f = grid(SQUARE1, 32), lambda x: x @ A_UNTIL.T
    formula, sets = "P>=0.95 [ (!O & inside) U D ]", {"O": AVOID1, "D": GOAL1}
    print(f"   known system {counts(learned_transitions(Linear(A_UNTIL), X).check(formula, sets))}"
          "   paper   422 /  583 /   19")  # fmt: skip
    prior = linear_prior(A_UNTIL, SQUARE1, 10)
    paper = {
        100: "  198 /  328 /  498",
        500: "  281 /  423 /  320",
        2000: "  317 /  447 /  260",
    }
    truth = until(AVOID1, GOAL1, SQUARE1, 60)
    for T in (100, 500, 2000) if full else (100, 500):
        gs = learn(f, SQUARE1, T, prior, DELTA, np.random.default_rng(0))
        found = learned_transitions(LearnedMap([gs], parts=2), X).check(formula, sets)
        bad = wrong_answers(found, X, f, truth, np.random.default_rng(1))
        print(f"   {T:5d} data   {counts(found)}   paper {paper[T]}   wrong answers {bad}")
    print(
        "   Prop. 1 as printed (sigma^2 = 1 + 2/T, delta = 0.05): mean of beta sigma_T on the box"
    )
    x = np.random.default_rng(2).uniform(-1, 1, (500, 2))
    for T in (100, 500, 2000) if full else (100, 500):
        s = np.sqrt(1 + 2 / T)
        g = learn(f, SQUARE1, T, prior, DELTA, np.random.default_rng(0), (s / NOISE,) * 2)[0]
        for B in (g.norm_bound, 0.5):
            print(f"   {T:5d} data   B = {B:.2f}: {error_as_printed(g, B, x):.3f}")


def part4():
    """Fig. 3: stay in [-1, 0.5]^2 and avoid O for 1 and 5 steps."""
    print("4. Fig. 3, stay in [-1, 0.5]^2 and avoid O for k steps, 36 cells")
    box = Box([-1, -1], [0.5, 0.5])
    X, sets = grid(box, 6), {"O": Box([-0.5, -0.5], [-0.25, -0.25])}
    gs = learn(lambda x: x @ A_UNTIL.T, SQUARE1, 500, linear_prior(A_UNTIL, SQUARE1, 10), DELTA,
               np.random.default_rng(0))  # fmt: skip
    for name, oracle, k, paper in (
        ("known, k = 1", Linear(A_UNTIL), 1, "   29 /    5 /    2"),
        ("500 data, k = 1", LearnedMap([gs], parts=4), 1, "   27 /    1 /    8"),
        ("500 data, k = 5", LearnedMap([gs], parts=4), 5, "   26 /    1 /    9"),
    ):
        found = learned_transitions(oracle, X).check(f"P<=0.05 [ F<={k} (O | !inside) ]", sets)
        print(f"   {name:16s} {counts(found)}   paper {paper}")


def part5(full):
    """Fig. 4: how undecided the answers are for finer grids."""
    print("5. Fig. 4, stay in the box for ever, 200 data, box [-2, 2]^2 assumed (not printed)")
    print("   number of states: mean of upper minus lower probability (paper: its best choice)")
    prior = linear_prior(A_STAY, SQUARE2, 12)
    gs = learn(lambda x: x @ A_STAY.T, SQUARE2, 200, prior, DELTA, np.random.default_rng(0),
               (2.0, 2.0))  # fmt: skip
    paper = {4: 1.0, 8: 0.45, 20: 0.25, 40: 0.195, 100: 0.165}
    for m in (4, 8, 20, 40, 100) if full else (4, 8, 20, 40):
        gap = []
        for oracle in (Linear(A_STAY), LearnedMap([gs], parts=2)):
            found = learned_transitions(oracle, grid(SQUARE2, m)).check("P<=0.05 [ F !inside ]", {})
            gap.append(np.mean((found.upper - found.lower)[:-1]))
        print(f"   {m * m + 1:6d}: known {gap[0]:.3f}, learned {gap[1]:.3f}, paper {paper[m]:.3f}")


def leaves(model, steps):
    """The cells where some choice of actions leads out of the box for sure within ``steps``."""
    ptr, idx = model.transitions.rows()
    won = np.arange(model.outside + 1) == model.outside
    for _ in range(steps):
        sure = np.logical_and.reduceat(won[idx], ptr[:-1]).reshape(len(won), -1).any(axis=1)
        if np.array_equal(sure | won, won):
            break
        won = won | sure
    return won[:-1]


def part6(full):
    """Fig. 5: two modes, stay in the box whatever mode is chosen."""
    print("6. Fig. 5, two modes, stay for k steps whatever is chosen, 1024 cells")
    print("   'no': some choice of modes leads out")
    X, prior = grid(SQUARE2, 32), [linear_prior(A, SQUARE2, 12) for A in (A_STAY, A_MODE2)]
    paper = {400: {1: "820 / 27", None: "720 / 27"}}
    for T in (None, 400, 4000) if full else (None, 400):
        if T is None:
            oracle, name = Linear(A_STAY, A_MODE2), "known"
        else:
            rng, name = np.random.default_rng(0), f"{T} data per mode"
            oracle = LearnedMap(
                [
                    learn(lambda x, A=A: x @ A.T, SQUARE2, T, p, DELTA / 2, rng, (2.0, 2.0))
                    for A, p in zip((A_STAY, A_MODE2), prior)
                ],
                parts=2,
            )
        model = learned_transitions(oracle, X)
        for k in (1, None):
            until_k = "" if k is None else f"<={k}"
            yes = model.check(f"P<=0.05 [ F{until_k} !inside ]", {}).yes[:-1]
            no = leaves(model, 1024 if k is None else k)
            printed = paper.get(T, {}).get(k)
            print(
                f"   {name:19s} k = {'inf' if k is None else k:3} yes {yes.sum():4d}, no "
                f"{no.sum():3d}" + (f"   paper {printed}" if printed else "")
            )


def nonlinear(x):
    """The map of Sec. VI-D."""
    return np.stack(
        [
            x[:, 0] + 0.2 * (x[:, 1] + x[:, 1] ** 2 * np.exp(x[:, 0])),
            x[:, 1] + 0.2 * x[:, 0],
        ],
        axis=1,
    )


def part7(full):
    """Fig. 7: the nonlinear system."""
    m = 128 if full else 64
    print(f"7. Fig. 7, nonlinear, P>=0.95 [!O U<=k G], 2000 data, {m} x {m} cells, in per cent")
    print("   (the paper has 128 x 128 cells)")

    def slope(x):
        e = np.exp(x[:, 0])
        return np.stack([1 + 0.2 * x[:, 1] ** 2 * e, 0.2 * (1 + 2 * x[:, 1] * e)], axis=1)

    # |v' H v| <= largest row sum of |H| for |v| <= 1, H = 0.2 e^x1 [[x2^2, 2 x2], [2 x2, 2]]
    curvature = 0.2 * np.exp(2) * (4 + 4)
    prior = [
        rkhs_approximation(KERNEL, lambda x: nonlinear(x)[:, 0], slope, curvature,
                           [-2, -2], [2, 2], centres=16, ridge=1e-10, points=600),
        linear_prior(np.array([[0.2, 1.0]]), SQUARE2, 12)[0],
    ]  # fmt: skip
    print("   B and misfit: " + ", ".join(f"{B:.1f} and {z:.1e}" for B, z in prior))
    gs = learn(nonlinear, SQUARE2, 2000, prior, DELTA, np.random.default_rng(0), (0.2, 1.0))
    X = grid(SQUARE2, m)
    model = learned_transitions(LearnedMap([gs]), X)
    goal = [Box([0.75, 0.75], [2, 2]), Box([-2, -2], [-0.75, -0.75]), Box([0.75, -2], [2, -0.75])]
    avoid = [Box([-0.5, -0.5], [0.125, 0.125]), Box([-0.5, -1.5], [0.125, -0.875])]
    paper = {1: PAPER7[0], 2: PAPER7[1], 3: PAPER7[2], None: PAPER7[3]}
    for k in (1, 2, 3, None):
        until_k = "" if k is None else f"<={k}"
        found = model.check(f"P>=0.95 [ (!O & inside) U{until_k} G ]", {"O": avoid, "G": goal})
        bad = wrong_answers(found, X, nonlinear, until(avoid, goal, SQUARE2, k or 200),
                            np.random.default_rng(1))  # fmt: skip
        yes, no = 100 * found.yes[:-1].mean(), 100 * found.no[:-1].mean()
        print(
            f"   k = {'inf' if k is None else k:3} yes {yes:4.1f}, no {no:4.1f}   paper yes "
            f"{paper[k][0]:4.1f}, no {paper[k][1]:4.1f}   wrong answers {bad}"
        )


#: Fig. 7, read off its pixels: per cent yes and no for k = 1, 2, 3, inf
PAPER7 = [(35.2, 55.9), (37.8, 40.4), (38.9, 26.6), (40.1, 7.1)]


def main():
    """Run all parts."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--full", action="store_true", help="also the slow settings")
    full = ap.parse_args().full
    part1()
    part2()
    part3(full)
    part4()
    part5(full)
    part6(full)
    part7(full)


if __name__ == "__main__":
    main()
