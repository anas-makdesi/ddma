"""Nilsson and Ozay, "Control Synthesis for Permutation-Symmetric High-Dimensional Systems With
Counting Constraints", IEEE TAC 65(2), 2020 (``nilsson2020control``, read as
arXiv:1706.07863v2), with ``ddma.methods.counting_control``.

What is regenerated:

- Sec. VIII-A: up to 10^9 copies of a nonlinear switched system with two states. At most 55 %
  may use the same mode, at most 55 % may be in the same half of the plane, and every one
  visits both halves again and again, for the paper's eight numbers of subsystems (Table II;
  ``--quick``: three of them);
- Sec. VIII-B: 20,000 air conditioners of two slightly mixed kinds. All rooms stay between 21.3
  and 23.7 degrees while at most 6,000, or at least 6,700, compressors run (Figs. 8 and 9), and
  the printed fundamental limits 5,595 and 7,045 (``--quick``: the limits only);
- the examples about cycle lengths in Sec. V, the claim about scaled problems at the end of
  Sec. V-D (false, R-0163 item 6) and a step in the proof of Lemma 1 (R-0163 item 7).

Table III of the paper lists the thermal resistance and capacitance (2, 2) and (2.2, 2.2) under
the names a and b of eq. (30). With a = 1/(RC) and b = 2.5/C the printed limits come out exactly, so
these values are used (2.5 is the coefficient of performance in Table I of Sanandaji, Hao, Poolla and
Vincent 2014, whose first class has the same R, C and power; Nilsson and Ozay 2017 print a = 0.25 and
b = 1.25 for it). First states and cycles are random here as in the paper, but not the same ones. The
solver is HiGHS instead of Gurobi. The cycles of the air conditioners have lengths that divide 240
(our choice), so that the counts repeat after 240 steps. The printed lines do not depend on which of
the many plans it finds.

Run:  python reproductions/tac2020_nilsson.py            (5 to 10 min)
      python reproductions/tac2020_nilsson.py --quick     (about 1 min)
"""

import argparse
import math
import time

import numpy as np

from ddma.core import Box
from ddma.methods.counting_control import (
    CountingConstraint,
    CountingProblem,
    NoPlanProof,
    build_population_model,
    count_on_cycle,
    deviation_bound,
    least_bound,
    sample_cycles,
    solve_counting,
)


# ------------------------------------------------------------------ Sec. VIII-A
def field(x, u):
    """Eq. (29)."""
    a, b = x[:, 0], x[:, 1]
    return np.stack([-2 * (a - u) + b, -(a - u) - 2 * b - b**3], axis=1)


def flow(u, tau=0.32, steps=128):
    """One period of eq. (29) by the classical Runge-Kutta method."""

    def step(x):
        h = tau / steps
        for _ in range(steps):
            k1 = field(x, u)
            k2 = field(x + h / 2 * k1, u)
            k3 = field(x + h / 2 * k2, u)
            k4 = field(x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x

    return step


def planar_model():
    """The abstraction with eta = 0.05, tau = 0.32 and precision 0.1. Trajectories approach each
    other like exp(-2 t) in the 2-norm, which costs a factor sqrt(2) in the infinity norm."""
    flows = [flow(-1.0), flow(1.0)]
    x = np.random.default_rng(1).uniform([-2.1, -1.6], [2.1, 1.6], (500, 2))
    error = max(np.abs(f(x) - flow(u, steps=256)(x)).max() for f, u in zip(flows, (-1.0, 1.0)))
    assert error < 1e-9
    return build_population_model(
        flows, Box([-2, -1.5], [2, 1.5]), 0.05, 0.1,
        lambda r: math.sqrt(2) * r * math.exp(-0.64), flow_error=1e-8, tau=0.32,
    )  # fmt: skip


def random_counts(rng, total, cells):
    """``total`` subsystems in cells drawn uniformly."""
    n, left = np.zeros(cells, np.int64), total
    for i in range(cells - 1):
        n[i] = rng.binomial(left, 1 / (cells - i))
        left -= n[i]
    n[-1] = left
    return n


def planar_problem(model, N, rng):
    """The four constraints, with first states drawn again until they respect them."""
    inf = np.inf
    right = model.counting_set(Box([0, -inf], [inf, inf]))
    left = model.counting_set(Box([-inf, -inf], [0, inf]))
    b = 55 * N // 100
    cons = (
        CountingConstraint(model.counting_set(inputs=[0]), b, "mode 1"),
        CountingConstraint(model.counting_set(inputs=[1]), b, "mode 2"),
        CountingConstraint(right, b, "right half"),
        CountingConstraint(left, b, "left half"),
    )
    draws = 0
    while True:
        draws += 1
        n = random_counts(rng, N, model.n_states)
        if max(n[right[:, 0]].sum(), n[left[:, 0]].sum()) <= b:
            return CountingProblem(model, n, cons), right, left, draws


def planar(sizes):
    print("== Sec. VIII-A: many copies of a nonlinear switched system ==")
    model = planar_model()
    print(f"states: {model.n_states} (paper 4,941); precision 0.1 holds: {model.slack >= 0}")
    for k in sizes:
        N, rng = 10**k, np.random.default_rng(k)
        problem, right, left, _ = planar_problem(model, N, rng)
        cycles = sample_cycles(
            problem, 200, rng,
            accept=lambda c, right=right, left=left: not c.on(right).all() and not c.on(left).all(),
        )  # fmt: skip
        t = time.time()
        got = solve_counting(
            problem, 10, cycles, method="select" if N == 100 else "round", time_limit=60
        )
        seconds = time.time() - t
        assert got.answer == "yes" and got.plan.violations() == []
        within = all(v <= c.bound for (v, _), c in
                     zip(got.plan.largest_suffix_counts(), problem.constraints))  # fmt: skip
        print(f"N = 10^{k}: {got.answer}, all four counts at most 55 % for ever: {within}")
        print(f"   solved in {seconds:.1f} s")
        if N <= 1000:
            simulate_planar(model, problem, got.plan, rng)


def simulate_planar(model, problem, plan, rng, steps=200):
    """Real states in the cells, each following its own schedule."""
    sched = plan.schedules()
    q = np.array([s[0] for s in sched])
    x = model.points[q] + rng.uniform(-0.025, 0.025, (len(q), 2))
    x = np.clip(x, [-2, -1.5], [2, 1.5])
    both, far, worst = np.zeros((2, len(q)), bool), 0.0, 0
    S, F = model.successor, [flow(-1.0), flow(1.0)]
    for k in range(steps):
        p = np.array([plan.input_at(s, k) for s in sched])
        far = max(far, np.abs(x - model.points[q]).max())
        sides = [(x[:, 0] >= 0), (x[:, 0] <= 0)]
        worst = max(worst, *(int(s.sum()) for s in sides), int(p.sum()), int((1 - p).sum()))
        both |= np.array(sides)
        x = np.where(p[:, None] == 0, F[0](x), F[1](x))
        q = S[q, p]
    limit = problem.constraints[0].bound
    print(f"   {steps} steps with real states: counts within {limit}: {worst <= limit}, "
          f"distance to the model at most 0.1: {far <= 0.1}, "
          f"all visit both halves: {bool(both.all())}")  # fmt: skip


# ------------------------------------------------------------------ Sec. VIII-B
TAU, DELTA, OUTSIDE, EPS = 0.05, 0.025, 32.0, 0.2
#: R, C, P of Table III, then the cell size eta
CLASSES = ((2.0, 2.0, 5.6, 0.002), (2.2, 2.2, 5.9, 0.0015))
COP = 2.5


def rates(R, C, P):
    """``(a, b P)`` of eq. (30)."""
    return 1 / (R * C), COP / C * P


def room_flow(a, cooling, d=0.0):
    """One period of eq. (30) with an added constant ``d``."""
    rest = OUTSIDE + (d - cooling) / a
    return lambda x: rest + (x - rest) * math.exp(-a * TAU)


def room_models(lo, hi):
    out = []
    for R, C, P, eta in CLASSES:
        a, cool = rates(R, C, P)
        out.append(
            build_population_model(
                [room_flow(a, 0.0), room_flow(a, cool)], Box([lo], [hi]), eta, EPS,
                lambda r, a=a: r * math.exp(-a * TAU),
                deviation=deviation_bound(DELTA, a, TAU), tau=TAU,
            )
        )  # fmt: skip
    return out


def printed_limits():
    """Share of time that the compressor must run at the upper and may run at the lower end,
    with the least favourable constant deviation (Nilsson and Ozay 2017)."""
    low = high = 0.0
    for R, C, P, _ in CLASSES:
        a, cool = rates(R, C, P)
        low += 10_000 * (a * (OUTSIDE - 23.7) + DELTA) / cool
        high += 10_000 * (a * (OUTSIDE - 21.3) - DELTA) / cool
    return low, high


def room_problem(models, first, constraints, inner=False):
    """20,000 rooms; the temperature range as a constraint with bound 0."""
    out = [m.counting_set(Box([21.3], [23.7]), outside=True, inner=inner) for m in models]
    on = [m.counting_set(inputs=[1]) for m in models]
    cons = [CountingConstraint(out, 0, "temperature")]
    if "most" in constraints:
        cons.append(CountingConstraint(on, constraints["most"], "running"))
    if "least" in constraints:
        cons.append(CountingConstraint.at_least(on, constraints["least"], 20_000, "running"))
    return CountingProblem(models, first, cons)


def rooms(plans=True):
    print("\n== Sec. VIII-B: 20,000 air conditioners ==")
    models = room_models(21.3, 23.7)
    print("states:", " and ".join(f"{m.n_states:,}" for m in models),
          "(paper: 1,600 and 1,200, the other way round)")  # fmt: skip
    for m, name in zip(models, ("1", "2")):
        print(f"class {name}: left side of the condition for the precision {EPS - m.slack:.5f} "
              f"<= {EPS}")  # fmt: skip
    low, high = printed_limits()
    print(f"limits with fast switching: {low:,.1f} and {high:,.1f} (paper 5,595 and 7,045)")
    rng = np.random.default_rng(3)
    first = []
    for m in models:
        ok = np.flatnonzero((m.points[:, 0] > 21.5 + 1e-6) & (m.points[:, 0] < 23.5 - 1e-6))
        first.append(np.bincount(rng.choice(ok, 10_000), minlength=m.n_states))
    for kind, bound in (("most", 6_000), ("least", 6_700)) if plans else ():
        problem = room_problem(models, first, {kind: bound})
        cycles = [
            c
            for h in (0, 1)
            for c in sample_cycles(problem, 50, rng, cls=h, accept=lambda c: 240 % len(c) == 0)
        ]
        t = time.time()
        got = solve_counting(problem, 20, cycles, method="round")
        seconds = time.time() - t
        assert got.answer == "yes" and got.plan.violations() == []
        print(f"at {kind} {bound:,} running: {got.answer}")
        print(f"   solved in {seconds:.1f} s")
        simulate_rooms(models, problem, got.plan, kind, bound, rng)
    for kind in ("most", "least"):
        print(f"no plan on these models when {smallest(models, first, kind)}")
    wide = room_models(20.9, 24.1)  # holds every state within 0.2 of the range, see R-0163 item 2
    start = []
    for m in wide:
        ok = np.flatnonzero(np.abs(m.points[:, 0] - 22.5) < 1)
        start.append(np.bincount(rng.choice(ok, 10_000), minlength=m.n_states))
    for kind in ("most", "least"):
        print(f"no controller of the real rooms when {smallest(wide, start, kind, inner=True)}")


def smallest(models, first, kind, inner=False):
    """The strongest demand that averages over time rule out, with its proof checked."""
    b, proof = least_bound(room_problem(models, first, {kind: 1}, inner), 1)
    value = b - 1 if kind == "most" else 20_000 - b + 1
    problem = room_problem(models, first, {kind: value}, inner)
    assert NoPlanProof(problem, proof.weights, proof.potentials).check()
    verb = "may" if kind == "most" else "must"
    return f"at {kind} {value:,} {verb} run"


def simulate_rooms(models, problem, plan, kind, bound, rng, hours=5):
    """Every room with its own constant deviation; temperatures are monotone within a period, so
    the sampling instants show the extremes."""
    steps, on, lo, hi = round(hours / TAU), np.zeros(round(hours / TAU), int), np.inf, -np.inf
    for h, (R, C, P, eta) in enumerate(CLASSES):
        a, cool = rates(R, C, P)
        sched = plan.schedules(h)
        q = np.array([s[0] for s in sched])
        x = models[h].points[q, 0] + rng.uniform(-eta / 2, eta / 2, len(q))
        d = DELTA * rng.choice([-1.0, 0.0, 1.0], len(q))
        for k in range(steps):
            p = np.array([plan.input_at(s, k) for s in sched])
            on[k] += p.sum()
            lo, hi = min(lo, x.min()), max(hi, x.max())
            x = room_flow(a, cool * p, d)(x)
        lo, hi = min(lo, x.min()), max(hi, x.max())
    ok = on.max() <= bound if kind == "most" else on.min() >= bound
    print(f"   {hours} h with different rooms: bound holds: {bool(ok)}, "
          f"all between 21.3 and 23.7: {bool(lo >= 21.3 and hi <= 23.7)}")  # fmt: skip


# ------------------------------------------------------------------ Secs. V and VI, appendix
def small_examples():
    print("\n== Small examples ==")
    long = math.lcm(*range(1, 21))
    alone = (11, 13, 17, 19)
    split = math.lcm(*(n for n in range(1, 21) if n not in alone)) + sum(alone)
    print(f"cycles of lengths 1 to 20: {long:,} rows, or {split:,} with the lengths 11, 13, 17 and "
          "19 counted on their own (paper 232,792,560 and 5,100)")  # fmt: skip
    # end of Sec. V-D: four modes in one state, at most 2 of 4 subsystems in any two modes
    one_state = np.zeros((1, 4), int)
    pairs = [np.isin(np.arange(4), (i, j))[None, :] for i in range(4) for j in range(i)]
    cons = [CountingConstraint(M, 2) for M in pairs]
    full = CountingProblem(one_state, [4], cons)
    got = solve_counting(full, 0, sample_cycles(full, 4, np.random.default_rng(0)))
    possible = any(
        all(sum(M[0, m] for m in modes) <= 1 for M in pairs)
        for modes in ((i, j) for i in range(4) for j in range(4))
    )
    print(f"scaled problems: 4 subsystems with bounds 2: {got.answer}; "
          f"2 subsystems with bounds 1: {'yes' if possible else 'no'}")  # fmt: skip
    # Lemma 1: a sum over one phase only is not enough
    count = count_on_cycle([True, True, False, False], [4, 0, 0, 0])
    print(f"Lemma 1, a = (4, 0, 0, 0), two counted places: largest count {count.max()}, "
          f"average {count.mean():g}")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true")
    quick = ap.parse_args().quick
    planar((2, 3, 9) if quick else range(2, 10))
    rooms(plans=not quick)
    small_examples()
