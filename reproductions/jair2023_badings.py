"""Badings, Romao, Abate, Parker, Poonawala, Stoelinga and Jansen, "Robust control for dynamical
systems with non-Gaussian noise via formal abstractions", JAIR 76 (2023) (``badings2023robust``),
with ``ddma.methods.target_point_abstraction``.

What is regenerated:

- Fig. 7: the three intervals for N = 100 (printed numbers);
- Table 2: states and choices of the three models (equal to the printed ones, up to one row the
  source adds for the outside), and the number of transitions, which depends on the noise draw;
- Table 3, "our method": the guarantee for the spacecraft docking problem, two noise levels;
- Fig. 13, Fig. 15 (averages): one-zone temperature control;
- Sec. 6.2 (``--uav``): the drone under turbulence, with the authors' noise file.

Every guarantee is computed in four ways:

1. "source": the paper's rule (a cell that no sample reached gets the probability 0) and the
   intervals of its Thm. 1. This is what the paper reports. The rule breaks the proof of Thm. 2
   (theory page R-0101, item 3); the last two parts show how often, and that the guaranteed
   number can be too high.
2. "kept": ddma's default. Such a cell keeps its upper bound; Clopper-Pearson intervals.
3. "pilot": a quarter of the samples chooses the cells that get an interval each, and all other
   cells share one bound (the idea of Badings et al. 2026, arXiv 2611.25654, Remark 3).
4. "whole": as 3, with alpha = 0.05 for the whole model. Only this one has a confidence for
   the guarantee itself, 95 %. The paper's beta = 0.01, used in 1 to 3, is per interval, and with
   thousands of intervals nothing is left of it (Thm. 2: alpha = 0.01 times their number).

The noise samples are ours: the paper's draws are not published, so numbers that depend on them
agree only within their spread over draws.

Run:  python reproductions/jair2023_badings.py             (about 1 min)
      python reproductions/jair2023_badings.py --sizes     (Table 2, larger models, 1 min)
      python reproductions/jair2023_badings.py --uav FILE  (input/TurbulenceNoise_N=1000.csv of
                                                            github.com/LAVA-LAB/DynAbs)
"""

import argparse

import numpy as np

from ddma.core import Box, LinearSystem, StochasticSystem, probability_bounds
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods.target_point_abstraction import (
    group_steps,
    landing_interval,
    target_point_abstraction,
)

BETA = 0.01  # per interval, in all experiments below
SAMPLES = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800)
SOURCE = {"beta": BETA, "interval": "scenario", "unseen": "zero"}  # the paper's model


def variants(system, X, n, seed):
    """The four abstractions of the file header, from the same ``n`` samples."""
    s = draw(system, n, seed)
    for options in (
        SOURCE, {"beta": BETA}, {"beta": BETA, "pilot": n // 4}, {"alpha": 0.05, "pilot": n // 4}
    ):  # fmt: skip
        yield target_point_abstraction(s, X, **options)


# ----------------------------------------------------------------------------- the systems
def one_zone():
    """Temperature of one room and its radiator (App. F.1; the parameters are those of the
    authors' code, which the printed matrices round)."""
    C, R, P, alpha2, alpha1 = 51.5203, 5.4176, 0.8, 0.025, -0.02399
    air, k1, boiler = 10 / 60 * 1.204, 8.9e-4, 0.0193 * 5 / 60
    A = np.array([[-(1 / R + P * alpha2 + air) / C, P * alpha2 / C], [k1, -boiler - k1]])
    q = np.array([(18 / R + alpha1) / C, boiler * 55])
    X = RectangularPartition.uniform([19.1, 36], [22.9, 40], [19, 20])
    system = LinearSystem(
        np.eye(2) + 15 * A, 15 * np.diag([air / C, boiler]), Box(X.lo, X.hi),
        Box([14, -10], [28, 10]), c=15 * q,
    )  # fmt: skip
    return StochasticSystem.from_nominal(system, GaussianNoise(0.0, np.diag([0.02, 0.1]))), X


def two_zones():
    """Two rooms and their radiators (App. E.1; parameters of the authors' code). The coupling
    from radiator to room is negative there and in the printed matrix, although eq. (50) makes
    it positive: the code uses the coefficient alpha1 = -0.02399 where alpha2 = 0.025 belongs."""
    C, R, P = np.array([51.5203, 50.2437]), np.array([5.4176, 5.7952]), np.array([1.2, 0.9])
    alpha, air, k1, boiler = -0.02399, 10 / 60 * 1.204, 5 * 8.9e-4, 0.0193 * 7.5 / 60
    A = np.zeros((4, 4))
    for i in range(2):
        A[i, i] = -(2 / R[i] + P[i] * alpha + air) / C[i]
        A[i, 1 - i], A[i, i + 2] = 1 / (R[i] * C[i]), P[i] * alpha / C[i]
        A[i + 2, i], A[i + 2, i + 2] = k1, -boiler - k1
    q = np.array([23 / (R[0] * C[0]) + alpha / C[0], 21 / (R[1] * C[1]) + alpha / C[0], 0, 0])
    B = np.diag([air / C[0], air / C[1], boiler, boiler])
    X = RectangularPartition.uniform([17.9, 17.9, 37.4, 37.4], [22.1, 22.1, 39.2, 39.2],
                                     [21, 21, 9, 9])  # fmt: skip
    system = LinearSystem(np.eye(4) + 15 * A, 15 * B, Box(X.lo, X.hi),
                          Box([14, 14, 65, 65], [26, 26, 85, 85]), c=15 * q)  # fmt: skip
    return StochasticSystem.from_nominal(system, GaussianNoise(0.0, 0.01 * np.eye(4))), X


def docking(noise_factor=1.0):
    """The spacecraft docking problem of SReachTools (App. F.2), two steps as one."""
    A = np.array(
        [
            [1.000631, 0, 19.9986, 0.410039],
            [8.62e-6, 1, -0.41004, 19.9944],
            [6.30e-05, 0, 0.99979, 0.041002],
            [-1.29e-6, 0, -0.041, 0.999159],
        ]
    )
    B = np.array(
        [[0.666643, 0.009112], [-0.00911, 0.666573], [0.66662, 0.001367], [-0.00137, 0.66648]]
    )
    X = RectangularPartition.uniform([-1, -1, -0.02, -0.02], [1, 0, 0.02, 0.02], [20, 10, 4, 4])
    system = LinearSystem((A + np.eye(4)) / 2, B / 2, Box(X.lo, X.hi), Box([-0.1] * 2, [0.1] * 2))
    noise = GaussianNoise(0.0, noise_factor * np.diag([1e-4, 1e-4, 5e-8, 5e-8]))
    return group_steps(StochasticSystem.from_nominal(system, noise), 2), X


def drone(noise):
    """Three double integrators (App. D.1), two steps as one, with ``noise`` on the pair of
    steps."""
    one = LinearSystem(
        np.kron(np.eye(3), [[1, 1], [0, 1]]), np.kron(np.eye(3), [[0.5], [1]]),
        Box([-15, -2.25, -9, -2.25, -7, -2.25], [15, 2.25, 9, 2.25, 7, 2.25]),
        Box([-4] * 3, [4] * 3),
    )  # fmt: skip
    pair = group_steps(StochasticSystem.from_nominal(one, GaussianNoise(0.0, np.eye(6))), 2)
    X = RectangularPartition.uniform(one.state_space.lo, one.state_space.hi, [15, 3, 9, 3, 7, 3])
    return StochasticSystem.from_nominal(pair.noise_form.nominal.__self__, noise), X


def cells_in(X, boxes, coordinates):
    """The cells whose centre lies in one of ``boxes`` (given on some coordinates), with a last
    entry False for the outside."""
    c = X.cell_centers(X.all_indices())[:, coordinates]
    boxes = np.asarray(boxes, float)
    return np.append(np.any([np.all((c > b[:, 0]) & (c < b[:, 1]), axis=1) for b in boxes], 0),
                     False)  # fmt: skip


def draw(system, n, seed):
    """The system with ``n`` samples of its noise instead of the law."""
    samples = system.law.sample(np.random.default_rng(seed), n)
    return StochasticSystem.from_nominal(system.noise_form.nominal.__self__, SampledNoise(samples))


def outside(mask):
    """The mask with the state outside the grid added."""
    return np.append(mask[:-1], True)


# ----------------------------------------------------------------------------- the parts
def fig7():
    print("Fig. 7: intervals for 34, 18 and 42 of 100 samples, beta = 0.01")
    k = np.array([34, 18, 42])
    lo, hi = landing_interval(k, 100, BETA, "scenario")
    printed = np.array([[0.174, 0.538], [0.063, 0.363], [0.239, 0.617]])
    assert np.abs(np.stack([lo, hi], 1) - printed).max() < 1e-3
    cp = np.stack(landing_interval(k, 100, BETA), 1)
    for row, a, b, c in zip(k, lo, hi, cp):
        print(f"  {row}: Thm. 1 [{a:.3f}, {b:.3f}] as printed; "
              f"Clopper-Pearson [{c[0]:.3f}, {c[1]:.3f}]")  # fmt: skip


def sizes(name, system, X, removed, printed, n_samples):
    """Table 2 for one model. ``removed``: cells in which the source keeps only one choice."""
    states, choices, transitions = printed
    print(f"Table 2, {name}")
    for n, want in zip(n_samples, transitions):
        m = target_point_abstraction(draw(system, n, 1), X, **SOURCE)
        model = m.abstract.model
        inputs = model.enabled_mask.sum(axis=1)
        entries = np.zeros(model.n_states, np.int64)
        per_row = np.diff(model.table()[0])
        np.add.at(entries, np.repeat(np.arange(model.n_states), inputs), per_row[model.input_rows])
        got_choices = int(inputs[~removed].sum() + removed.sum())
        got = int(entries[~removed].sum() + removed.sum() + 1)
        assert (model.n_states, got_choices) == (states, choices), (model.n_states, got_choices)
        note = f" (printed {want}, ratio {got / want:.2f})" if want else ""
        print(f"  N = {n:5d}: {states} states, {choices} choices as printed; {got} transitions"
              + note)  # fmt: skip


def one_zone_part():
    system, X = one_zone()
    printed = (20494, 27327, 33871, 40368, 47333, 54155, 59686, 65122, 70245, 76076)
    sizes("one zone", system, X, np.zeros(381, bool), (381, 1511, printed), SAMPLES)
    goal = cells_in(X, [[[20.9, 21.1]]], [0])
    print("Figs. 13 and 15: probability to reach 21 C within K steps, average over the cells")
    print("      N    K   source   kept    pilot   whole   known law")
    exact = target_point_abstraction(system, X)
    for n, horizons in ((3200, (4, 8, 16, 64)), (12800, (64,))):
        models = [*variants(system, X, n, 1), exact]
        for K in horizons:
            v = [
                probability_bounds(a, K, target=goal, avoid=outside(~goal & False)).lower[:-1]
                for a in models
            ]
            print(f"  {n:5d}   {K:2d}   " + "   ".join(f"{x.mean():.3f}" for x in v))
    # no time limit: as plain interval models, which cannot hold the common bound of the pilot
    shown = []
    for a in models:
        table, looser = a.abstract.model.to_intervals()
        low = None if looser else table.reach_avoid_probability(goal, None, None).lower[:-1]
        shown.append("  -  " if looser else f"{low.mean():.3f}")
    print(f"  {n:5d}  inf   " + "   ".join(shown))
    model = target_point_abstraction(draw(system, 3200, 1), X, beta=BETA)
    M = model.method.parameters["intervals"]
    print(f"  confidence of the whole model at beta = 0.01: {model.guarantees[0].confidence:.0%} "
          f"({M} intervals, so alpha of Thm. 2 is {BETA * M:.1f})")  # fmt: skip


def docking_sets(X):
    """Goal and critical cells. The source's goal is [-0.05, 0.05] x [-0.05, -0.04]; its code
    marks every cell that meets it, which makes the goal 20 times as large in position. (The goal's
    numbers are only in the code; the paper gives none.)"""
    goal = cells_in(X, [[[-0.1, 0.1], [-0.1, 0]]], [0, 1])
    boxes = [[[-1, -0.1], [-0.2, 0]], [[0.1, 1], [-0.2, 0]]]
    for i in range(2, 10):
        y = [-(i + 1) / 10, -i / 10]
        boxes += [[[-1, -i / 10], y], [[i / 10, 1], y]]
    return goal, cells_in(X, boxes, [0, 1])


def success_rate(abstraction, bounds, x0, goal, avoid, law, runs, seed):
    """Share of ``runs`` simulated runs that succeed: the successor is target plus noise."""
    rng, interface = np.random.default_rng(seed), abstraction.relation.interface
    q = np.full(runs, abstraction.relation.witness.abstract_state(np.asarray(x0, float)))
    done = goal[q].copy()
    for t in range(bounds.horizon):
        p = bounds.controller.policy[t, q]
        go = np.flatnonzero(~done & ~avoid[q] & (p >= 0))
        if not go.size:
            break
        target = interface.targets[interface.row[interface.first[q[go]] + p[go]]]
        x = target + law.sample(rng, go.size)
        q[go] = abstraction.relation.witness.abstract_state(x)
        done[go] = goal[q[go]] & ~avoid[q[go]]
    return done.mean()


def docking_part():
    """The first two printed values at the low noise level fit two pairs of steps (0.905^2 = 0.82
    for N = 100); from the start in the authors' script three are needed (0.905^3 = 0.74)."""
    x0 = np.array([-0.75, -0.85, 0.005, 0.005])
    printed = {1: (0.44, 0.81, 0.95, 0.98), 10: (0.19, 0.36, 0.52, 0.62)}
    print("Table 3: guaranteed probability to dock within 16 steps (8 pairs), 3 noise draws")
    print("  noise     N   paper   source (range)        simulated   kept   pilot   whole")
    for factor, values in printed.items():
        system, X = docking(factor)
        goal, critical = docking_sets(X)
        avoid = outside(critical)
        for n, want in zip((25, 100, 400, 1600), values):
            table, rate = [], []
            for seed in range(3):
                row = []
                for a in variants(system, X, n, seed):
                    b = probability_bounds(a, 8, target=goal, avoid=avoid)
                    if not row:
                        rate.append(success_rate(a, b, x0, goal, avoid, system.law, 2000, seed))
                    row.append(b.at(x0)[0])
                table.append(row)
            low, mid = np.min(table, axis=0), np.median(table, axis=0)
            print(
                f"  x{factor:<3d} {n:6d}   {want:.2f}    {mid[0]:.2f} ({low[0]:.2f} to "
                f"{np.max(table, axis=0)[0]:.2f})   {np.median(rate):.2f}        "
                + "   ".join(f"{v:.2f}" for v in mid[1:])
            )


def zero_rule():
    """One step on three cells. The noise moves the target point one cell on, into the goal, with
    probability 0.05, and leaves it where it is otherwise."""
    system = LinearSystem([[1.0]], [[1.0]], Box([0], [3]), Box([-3], [3]))
    X, n, draws, alpha = RectangularPartition.uniform([0], [3], [3]), 25, 2000, 0.05
    goal = np.array([False, False, True, False])
    rng = np.random.default_rng(0)
    outside_model, impossible = {"zero": 0, "bounded": 0}, {"zero": 0, "bounded": 0}
    for _ in range(draws):
        noise = SampledNoise((rng.random(n) < 0.05).astype(float))
        s = StochasticSystem.from_nominal(system, noise)
        for unseen in ("zero", "bounded"):
            a = target_point_abstraction(s, X, targets=[[1.5]], alpha=alpha, unseen=unseen)
            law = np.array([0, 0.95, 0.05, 0])
            outside_model[unseen] += not a.abstract.model.contains(0, law)
            impossible[unseen] += probability_bounds(a, 1, target=goal).upper[0] < 0.05
    print("The rule 'no sample, probability 0': the true law is 0.95 and 0.05 on two cells")
    print(f"  {n} samples, alpha = {alpha}, {draws} draws; no sample in the second cell has the "
          f"probability {0.95**n:.1%}")  # fmt: skip
    for unseen, label in (("zero", "with the rule"), ("bounded", "bound kept")):
        print(f"  {label}: the model excludes the true law in {outside_model[unseen] / draws:.1%} "
              f"of the draws, and puts the best probability to reach the second cell below its "
              f"true value 0.05 in {impossible[unseen] / draws:.1%}")  # fmt: skip


def two_step_example(C, N):
    """The example of R-0101, item 3 (c): x+ = -x + u + 2 C + noise, cells of width 1 around
    0, ..., 2 C + 1, noise 2 J + (at most 0.4), J uniform on 0, ..., C - 1; reach cell 2 C from
    cell 2 C + 1 in two steps, with ``N`` different values of J sampled. Returns the lower value of
    the source's model and the true probability of its controller."""
    K, goal = 2 * C + 2, 2 * C
    X = RectangularPartition.uniform([-0.5], [K - 0.5], [K])
    nominal = LinearSystem([[-1.0]], [[1.0]], Box(X.lo, X.hi), Box([-1.6], [1.6]), c=[goal])
    J = np.random.default_rng(0).choice(C, N, replace=False)
    s = StochasticSystem.from_nominal(nominal, SampledNoise(2.0 * J))
    a = target_point_abstraction(s, X, beta=0.05 / (3 * K - 1), unseen="zero")
    b = probability_bounds(a, 2, target=np.arange(K + 1) == goal)
    f, policy = a.relation.interface, b.controller.policy
    first = 2 * np.arange(C)  # the cells the first step reaches, each with probability 1 / C
    assert f.target(goal + 1, policy[0, goal + 1]) == 0
    offset = goal - f.targets[f.row[f.first[first] + policy[1, first]], 0]
    return b.lower[goal + 1], np.isin(offset, first).sum() / C**2


def zero_rule_two_steps():
    print("The same rule over two steps: the guaranteed number against the controller found")
    N = 9
    for C in (100, 2000, 400_000):
        beta = 0.05 / (6 * C + 5)
        value = landing_interval(1, N, beta)[0] * (beta / 2) ** (1 / N)
        true = N / C**2
        if C <= 2000:
            assert np.allclose(two_step_example(C, N), (value, true), rtol=1e-6)
        print(f"  C = {C:6d}, N = {N}, 95 % for the model: guaranteed {value:.2e}, "
              f"true {true:.2e}, ratio {value / true:.2f}")  # fmt: skip


def larger_sizes():
    system, X = two_zones()
    printed = (24929617, 37692421, 53815543, 72588298, 91960970)
    sizes("two zones", system, X, np.zeros(35722, bool), (35722, 1611162, printed),
          SAMPLES[:5])  # fmt: skip


#: goal and obstacles of the drone problem in the three positions (App. D; authors' code)
DRONE_GOAL = [[[11, 15], [1, 5], [-7, -3]]]
DRONE_AVOID = [
    [[-11, -5], [-1, 9], [-7, -5]], [[-11, -5], [5, 9], [-5, 5]], [[-11, -5], [-1, 3], [-5, 3]],
    [[-1, 3], [1, 9], [-7, -1]], [[-1, 3], [1, 9], [3, 5]], [[-1, 3], [1, 3], [-1, 3]],
    [[-1, 3], [7, 9], [-1, 3]], [[-1, 3], [-3, 1], [-7, 7]], [[3, 9], [-3, 1], [-7, -1]],
    [[-11, -7], [-5, -1], [-7, 1]], [[-1, 3], [-9, -3], [-7, -5]], [[-1, 3], [-9, -3], [3, 7]],
    [[11, 15], [-9, -5], [-7, -5]], [[9, 15], [5, 9], [-7, 1]],
]  # fmt: skip


def drone_part(path, factor=1.0, n_samples=(25, 100, 400, 1600, 3200, 12800)):
    """Sec. 6.2. As in the authors' code, one sample of the file is the noise of a *pair* of
    steps, and samples are drawn from the 1000 of the file with replacement: a confidence is then
    about the law of the file, not about turbulence. 64 steps (32 pairs) as in the paper; the
    start is that of the code (p_z = -2; the caption of Fig. 10 has -6, printed as well)."""
    s = np.genfromtxt(path, delimiter=",")
    law = SampledNoise(factor * np.kron(s, [2.0, 0.2]))
    system, X = drone(law)
    goal = cells_in(X, DRONE_GOAL, [0, 2, 4])
    critical = cells_in(X, DRONE_AVOID, [0, 2, 4])
    printed = {25: 9477795, 100: 13108282, 400: 17203829, 1600: 22419161, 3200: 23691107,
               6400: 23958183, 12800: 23969028}  # fmt: skip
    sizes("drone", system, X, critical, (25516, 1228749, [printed.get(n) for n in n_samples]),
          n_samples)  # fmt: skip
    x0 = np.array([-14, 0, 6, 0, -2, 0.0])
    print(f"Sec. 6.2, turbulence factor {factor}: guaranteed (simulated) probability "
          "to reach the goal in 32 pairs")  # fmt: skip
    print("      N   source          kept            pilot           whole")
    for n in n_samples:
        out = []
        for a in variants(system, X, n, 1):
            b = probability_bounds(a, 32, target=goal, avoid=outside(critical))
            rate = success_rate(a, b, x0, goal, outside(critical), law, 10000, 1)
            out.append(f"{b.at(x0)[0]:.3f} ({rate:.3f})")
            if len(out) == 1:
                low_start = b.at(np.array([-14, 0, 6, 0, -6, 0.0]))[0]
        print(f"  {n:5d}   " + "   ".join(out) + f"   (source from p_z = -6: {low_start:.3f})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--sizes", action="store_true", help="Table 2 for two zones only")
    parser.add_argument("--uav", metavar="FILE", help="the drone problem only")
    parser.add_argument("--samples", type=int, nargs="+", help="with --uav: sample sizes")
    parser.add_argument("--factor", type=float, default=1.0, help="with --uav: turbulence")
    a = parser.parse_args()
    if a.sizes:
        larger_sizes()
    elif a.uav:
        drone_part(a.uav, a.factor, *([a.samples] if a.samples else []))
    else:
        fig7()
        one_zone_part()
        docking_part()
        zero_rule()
        zero_rule_two_steps()


if __name__ == "__main__":
    main()
