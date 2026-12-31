"""Rickard, Badings, Romao and Abate, "Formal controller synthesis for Markov jump linear systems
with uncertain dynamics", QEST 2023 (``rickard2023formal``; read as arXiv:2212.00679v5), with
``ddma.methods.jump_abstraction``.

What is regenerated:

- the temperature of two rooms with a heater that moves between them (Figs. 4, 5, 7 and 9): average
  guarantee over the 1,600 cells and both modes, against the averages of the printed maps;
- the general formula (17) (Figs. 6 and 8): share of the initial states that satisfy it;
- the size of the drone model (Sec. 6.1), with ``--sizes``.

The paper does not print the number of samples, the confidence, the constant a_21, or how often a
switching action fails. Used here: 6,400 samples (chosen because Fig. 5 fits), 1 % per interval,
a_21 = a_12, success with probability 0.9. So the agreement below is a fit, not a check of these
numbers. The upper bounds are about controllers that steer to target points.

It also shows, on small examples, three points of the theory page R-0135: one controller per part
of a conjunction does not satisfy the conjunction (item 5), and steps can only be grouped in
pairs when the mode cannot jump in between (item 7); the sharper product is in the tables.

Run:  python reproductions/qest2023_rickard.py            (about 1.5 min)
      python reproductions/qest2023_rickard.py --quick    (fewer models, about 45 s)
      python reproductions/qest2023_rickard.py --sizes    (the drone, about 1 min)
"""

import sys

import numpy as np

from ddma.core import (
    Box,
    IntervalTransitions,
    LinearSystem,
    MarkovTransitions,
    StochasticSystem,
    probability_bounds,
)
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods.jump_abstraction import (
    JumpSystem,
    jump_target_abstraction,
    mode_blind_abstraction,
)
from ddma.methods.target_point_abstraction import group_steps, target_point_abstraction

K = 32
N = 6400
SOURCE = {"beta": 0.01, "interval": "scenario", "unseen": "zero"}
DDMA = {"alpha": 0.05, "pilot": N // 4}
#: averages of the printed maps over the cells, from the colours of the figures
PRINTED = {"Fig. 5": 0.259, "Fig. 7": 0.932, "Fig. 9": 0.885}
#: the white cells of Fig. 8 for the initial modes 1 and 2, as bits: rows of 40 cells of room 1,
#: from the lowest to the highest temperature of room 2
FIG_8 = (
    ("00000000000000000000000000000000000000000000000000000000000000000000000000000000"
     "000003fffefffffffffffffffffffffffffffffefffffffffffffffffffffffffffffffffffffffe"
     "fffffffffefffffffffefffffffffefffffffffefffffffffefffffffffefffffffffefffffffffe"
     "fffffffffcfffffffff8ffffffffc0fffffffe00fffffff800fffffff000fffffff000ffffffe000"
     "ffffffe000ffffffe000ffffffc000ffffffc000ffffffc000ffffff8000ffffff000000ff800000"),
    ("00000000000000000000000000000000000000000000000000000003fffe003ffffffe3ffffffffe"
     "3ffffffffe3ffffffffe7fffffffff7fffffffff7fffffffff7fffffffff7fffffffff7fffffffff"
     "7fffffffff7fffffffff7ffffffffe7ffffffffe7ffffffffe7ffffffffe7ffffffffe7ffffffffe"
     "7ffffffffe7ffffffff87fffffffc07ffffffe007ffffff8007ffffff0007ffffff0007fffffe000"
     "7fffffe0007fffffe0007fffffc0007fffffc0007fffffc0007fffff80003fffff80000000000000"),
)  # fmt: skip


# ------------------------------------------------------------------ two rooms
def rooms(switching, samples=True, seed=0):
    """Eq. (2) with the constants of Sec. 6.2, on 40 x 40 cells. Both modes use one sample set."""
    a, b, strong, weak, ambient = 0.022, 0.0167, 0.8, 0.4, 6.0
    A = [[1 - b - a, a], [a, 1 - b - a]]
    X = RectangularPartition.uniform([20, 20], [25, 25], [40, 40])
    law = GaussianNoise(0.0, 0.2**2 * np.eye(2))
    noise = SampledNoise(law.sample(np.random.default_rng(seed), N)) if samples else law
    modes = [
        StochasticSystem.from_nominal(
            LinearSystem(A, B, Box(X.lo, X.hi), Box([0, 0], [1, 1]), c=[b * ambient] * 2), noise
        )
        for B in (np.diag([strong, weak]), np.diag([weak, strong]))
    ]
    return JumpSystem(modes, switching, modes=["fan in room 1", "fan in room 2"]), X


def steered(lo, hi):
    """Actions "stay" and "switch", which succeed with a probability in [lo, hi]."""
    lower, upper = np.full((2, 2, 2), 1 - hi), np.full((2, 2, 2), 1 - lo)
    for z in range(2):
        for b, to in ((0, z), (1, 1 - z)):
            lower[z, b, to], upper[z, b, to] = lo, hi
    return IntervalTransitions.from_dense(lower, upper)


UNSTEERED = IntervalTransitions.from_dense(np.full((2, 1, 2), 0.4), np.full((2, 1, 2), 0.6))


def goal_and_outside(abstraction, X):
    w, c = abstraction.relation.witness, X.cell_centers(X.all_indices())
    return w.lift(np.all((c > 22) & (c < 23), axis=1)), ~w.lift(np.ones(X.n_cells, bool))


def average(abstraction, X):
    """Guarantee and upper bound for controllers that steer to target points, averaged."""
    goal, outside = goal_and_outside(abstraction, X)
    b = probability_bounds(abstraction, K, target=goal, avoid=outside)
    return b.lower[~outside].mean(), b.upper[~outside].mean()


def heater(quick=False):
    print("Two rooms: both between 22 and 23 degrees within 32 steps, never below 20 or above 25")
    print("  average over the cells and modes        guarantee      upper bound        confidence")
    exact, between = steered(0.9, 0.9), steered(0.8, 0.9)
    rows = [
        ("Fig. 5", "nothing known, mode not recorded", None, "blind", SOURCE),
        ("Fig. 7", "steered, success 0.9", exact, "factored", SOURCE),
        ("Fig. 9", "not steered, [0.4, 0.6], factored", UNSTEERED, "factored", SOURCE),
        ("Fig. 9", "not steered, [0.4, 0.6], intervals", UNSTEERED, "intervals", SOURCE),
        ("", "steered, [0.8, 0.9], factored", between, "factored", SOURCE),
        ("", "steered, [0.8, 0.9], intervals", between, "intervals", SOURCE),
        ("", "nothing known, mode recorded", None, "factored", SOURCE),
        ("", "ddma: steered, [0.8, 0.9]", between, "factored", DDMA),
        ("", "ddma: nothing known", None, "factored", DDMA),
    ]
    for figure, name, switching, product, options in rows[:3] if quick else rows:
        system, X = rooms(switching)
        if product == "blind":
            a = mode_blind_abstraction(system, X, **options)
        else:
            a = jump_target_abstraction(system, X, product=product, **options)
        low, high = average(a, X)
        printed = f"   printed {PRINTED[figure]:.3f} ({figure})" if figure else ""
        sure = a.guarantees[0].overall_confidence()
        print(f"  {name:38s}{low:9.3f}{high:18.3f}{sure:18.2f}{printed}")


# ------------------------------------------------------------------ the general formula
def formula_sets(room=2):
    """Masks (mode, room 1, room 2) of the initial states that satisfy (17): as the paper reads it
    (one controller for each part), and with one controller for both parts at once. ``room``: the
    room that T_L keeps from being below 21 degrees: 1 in the text and by the labels of Fig. 6, 2 by
    those of Fig. 8, which fit Example 1."""
    system, X = rooms(steered(0.9, 0.9))
    a = jump_target_abstraction(system, X, **SOURCE)
    goal, outside = goal_and_outside(a, X)
    model, w = a.abstract.stochastic_transitions(), a.relation.witness
    cold = w.lift(X.cell_centers(X.all_indices())[:, room - 1] < 21)  # T_L
    fine = ~(cold | outside)
    # right part, and the inner formula "leaves the fine states with probability at most 0.5"
    right = model.reach_avoid_probability(goal, outside, K)
    inner = model.safety_probability(fine, K - 1)
    pairs = np.flatnonzero(model.enabled_mask)
    means = np.full(model.enabled_mask.shape, -np.inf)
    means.ravel()[pairs] = model.mean((inner.lower >= 0.5).astype(float), False, pairs)
    each = (means.max(axis=1) >= 0.6) & (right.lower >= 0.9)
    # one controller: head for the goal; in goal cells stay fine (right part already done)
    one = np.where(right.policy < 0, model.enabled_mask.argmax(axis=1), right.policy)
    one[0, goal] = means.argmax(axis=1)[goal]
    one[1:, goal] = np.where(inner.policy < 0, one[1:], inner.policy)[:, goal]
    good = model.safety_probability(fine, K - 1, policy=one[1:]).lower >= 0.5
    left = model.mean(good.astype(float), False, np.arange(goal.size) * model.n_inputs + one[0])
    both = (left >= 0.6) & (model.reach_avoid_probability(goal, outside, K, one).lower >= 0.9)
    return [m.reshape(2, -1)[:, :-1].reshape(2, 40, 40) for m in (each, both)]


def formula():
    print(
        "Formula (17), T_L for room 2 (labels of Fig. 8; text and Fig. 6: room 1): "
        "share of the states"
    )
    print("that satisfy it, with the fan in room 1 and in room 2")
    white = [np.unpackbits(np.frombuffer(bytes.fromhex(h), np.uint8)) for h in FIG_8]
    white = np.array(white, bool).reshape(2, 40, 40).transpose(0, 2, 1)
    each, both = formula_sets()

    def show(m):
        return "{:.3f}, {:.3f}".format(*m.mean(axis=(1, 2)))

    print("  white in Fig. 8:                              ", show(white))
    print("  one controller for each part, as in the paper:", show(each))
    print("    the same answer as in Fig. 8 in this share: ", show(each == white))
    print("  one controller found for both parts:          ", show(both))


# ------------------------------------------------------------------ small examples
def conjunction():
    """R-0135, item 5: x+ = u + noise, cells a = [0, 1] and b = [1, 2]."""
    line = LinearSystem([[0.0]], [[1.0]], Box([0], [2]), Box([0], [2]))
    system = JumpSystem([StochasticSystem.from_nominal(line, GaussianNoise(std=[0.05]))])
    X = RectangularPartition.uniform([0], [2], [2])
    model = jump_target_abstraction(system, X).abstract.stochastic_transitions()
    to = np.array([[model.mean(np.eye(3)[c], True, [p])[0] for c in (0, 1)] for p in (0, 1)])
    print("P>=0.9 [X a] and P>=0.9 [X b], x+ = u + noise:")
    print(f"  best controller for a alone {to[:, 0].max():.3f}, for b alone {to[:, 1].max():.3f}")
    print(f"  one input for both: the smaller one is at most {to.min(axis=1).max():.3f}")


def grouping(runs=200_000):
    """R-0135, item 7: a double integrator with calm (0.15) and strong (1.5) noise; the jump
    probabilities are the drone's. Two steps are grouped as in eq. (30)."""
    A, B = np.array([[1.0, 1], [0, 1]]), np.array([[0.5], [1.0]])
    std, jump = (0.15, 1.5), np.array([[0.9, 0.1], [0.3, 0.7]])
    one = LinearSystem(A, B, Box([-3, -3], [3, 3]), Box([-6], [6]))
    pairs, rng = [], np.random.default_rng(1)
    for s in std:
        law = GaussianNoise(0.0, s**2 * np.eye(2))
        pair = group_steps(StochasticSystem.from_nominal(one, law), 2)
        noise = SampledNoise(pair.law.sample(rng, 20_000))
        pairs.append(StochasticSystem.from_nominal(pair.noise_form.nominal.__self__, noise))
    two = np.linalg.matrix_power(jump, 2)
    system = JumpSystem(pairs, MarkovTransitions.from_dense(two[:, None, :]))
    X = RectangularPartition.uniform([-3, -3], [3, 3], [3, 3])
    a = jump_target_abstraction(system, X, alpha=0.001)
    goal = a.relation.witness.lift(np.arange(9) == 4)
    x0 = np.array([1.5, 0.0])
    promised = probability_bounds(a, 1, target=goal, avoid=np.zeros(20, bool))
    _, u = promised.controller.closed_loop(system.state(0, x0), np.random.default_rng(0))
    x, z = np.tile(x0, (runs, 1)), np.zeros(runs, int)
    for step in range(2):
        noise = rng.standard_normal((runs, 2)) * np.array(std)[z][:, None]
        x = x @ A.T + np.outer(np.full(runs, u[0][1 + step]), B[:, 0]) + noise
        z = np.where(rng.random(runs) < jump[z, 1], 1, 0)
    hit = np.mean(np.all(np.abs(x) < 1, axis=1))
    print("Two steps grouped into one, start in the calm mode, goal [-1, 1]^2 after the pair:")
    print(f"  guarantee of the grouped model (mode fixed during the pair, confidence 0.999) "
          f"{promised.at(system.state(0, x0))[0]:.3f}")  # fmt: skip
    print(f"  share of {runs} runs in which the mode may jump at every step {hit:.3f}")


# ------------------------------------------------------------------ the drone
def drone():
    print("Drone, both modes: transitions in millions, without goal and obstacles (not printed)")
    one = LinearSystem(
        np.kron(np.eye(3), [[1, 1], [0, 1]]), np.kron(np.eye(3), [[0.5], [1]]),
        Box([-15, -2.25, -9, -2.25, -7, -2.25], [15, 2.25, 9, 2.25, 7, 2.25]),
        Box([-4] * 3, [4] * 3),
    )  # fmt: skip
    X = RectangularPartition.uniform(one.state_space.lo, one.state_space.hi, [15, 3, 9, 3, 7, 3])
    print(f"  states without the outside: {2 * X.n_cells} (printed 51030)")
    for n, printed in ((100, 92.7), (200, 154.0)):
        total = [0, 0]
        for std in (0.15, 1.5):
            law = GaussianNoise(0.0, std**2 * np.eye(6))
            pair = group_steps(StochasticSystem.from_nominal(one, law), 2)
            nominal = pair.noise_form.nominal.__self__
            for i, noise in enumerate((pair.law, law)):
                samples = SampledNoise(noise.sample(np.random.default_rng(1), n))
                sampled = StochasticSystem.from_nominal(nominal, samples)
                model = target_point_abstraction(sampled, X, **SOURCE).abstract.model
                total[i] += 2 * model.n_transitions()
        print(f"  {n} samples: {total[0] / 1e6:.1f} with noise at both steps, "
              f"{total[1] / 1e6:.1f} with one noise per pair (printed {printed})")  # fmt: skip


if __name__ == "__main__":
    if "--sizes" in sys.argv[1:]:
        drone()
    else:
        heater(quick="--quick" in sys.argv[1:])
        formula()
        conjunction()
        grouping()
