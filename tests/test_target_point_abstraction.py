"""Target points and probabilities counted from noise samples (Badings et al. 2023, R-0101)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.system.noise import GaussianNoise, SampledNoise, UniformNoise
from ddma.methods.target_point_abstraction import (
    SharedRowTransitions,
    group_steps,
    landing_interval,
    target_point_abstraction,
)

pytest.importorskip("scipy")

A = np.array([[0.9, 0.1], [0.0, 0.8]])
B = np.diag([1.0, 0.5])
C = np.array([0.05, 0.02])
STD = 0.15
GRID = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [6, 5])
LAW = GaussianNoise(std=[STD, STD])


def _system(noise=LAW, B=B, U=None):
    U = core.Box([-0.6] * np.shape(B)[1], [0.6] * np.shape(B)[1]) if U is None else U
    nominal = core.LinearSystem(A, B, core.Box([-1, -1], [1, 1]), U, c=C)
    return core.StochasticSystem.from_nominal(nominal, noise)


def _sampled(n, seed=0):
    return _system(SampledNoise(LAW.sample(np.random.default_rng(seed), n)))


def _model(abstraction):
    return abstraction.abstract.stochastic_transitions()


# ------------------------------------------------------------------ the form of the model
def _random_model(rng, joint):
    n, m = rng.integers(1, 8), 0
    ptr, idx, lower, upper, rest, laws = [0], [], [], [], [], []
    for _ in range(3):
        m = rng.integers(0, n + 1)
        at = np.sort(rng.choice(n, m, replace=False))
        law = rng.dirichlet(np.full(n, 0.5))
        others = np.delete(law, at)
        idx += at.tolist()
        lower += (law[at] * rng.choice([0, 0.5, 1], m)).tolist()
        upper += np.minimum(1, law[at] + rng.choice([0, 0.2], m) * rng.random(m)).tolist()
        base = others.sum() if joint else others.max(initial=0.0)
        rest.append(min(1.0, base + rng.choice([0, 0.1])))
        ptr.append(len(idx))
        laws.append(law)
    first = np.append(0, np.cumsum(rng.integers(0, 4, n)))
    row = rng.integers(0, 3, first[-1])
    return SharedRowTransitions(n, ptr, idx, lower, upper, rest, first, row, joint), laws


def test_means_of_separate_bounds_are_those_of_the_interval_model():
    rng = np.random.default_rng(1)
    for _ in range(200):
        m, _ = _random_model(rng, False)
        same, looser = m.to_intervals()
        assert not looser
        V = rng.random(m.n_states) if rng.random() < 0.5 else rng.integers(0, 3, m.n_states) / 2
        np.testing.assert_array_equal(same.enabled_mask[:, : m.n_inputs], m.enabled_mask)
        for highest in (False, True):
            np.testing.assert_allclose(m.mean(V, highest), same.mean(V, highest), atol=1e-12)


def test_means_of_a_joint_bound_solve_the_linear_program():
    from scipy.optimize import linprog

    rng = np.random.default_rng(2)
    for _ in range(80):
        m, laws = _random_model(rng, True)
        V = rng.random(m.n_states)
        pairs = np.flatnonzero(m.enabled_mask)
        ptr, idx, *_, rest = m.table()
        for pair in pairs[:2]:
            r = int(m.rows_of(pair))
            assert m.contains(pair, laws[r])
            lower, upper = m.row_bounds(r)
            outside = np.ones((1, m.n_states))
            outside[0, idx[ptr[r] : ptr[r + 1]]] = 0
            for sign, highest in ((1, False), (-1, True)):
                best = linprog(
                    sign * V, outside, [rest[r]], np.ones((1, m.n_states)), [1],
                    bounds=np.stack([lower, upper], 1),
                )  # fmt: skip
                assert m.mean(V, highest, [pair])[0] == pytest.approx(sign * best.fun, abs=1e-9)


def _largest_mass(m, r, inside, target=None):
    """Largest probability of the state ``target`` over the laws of row ``r`` (joint bound) that
    stay in the set ``inside``, None without such a law."""
    from scipy.optimize import linprog

    n = m.n_states
    ptr, idx, *_, rest = m.table()
    lower, upper = m.row_bounds(r)
    block = np.ones((1, n))
    block[0, idx[ptr[r] : ptr[r + 1]]] = 0
    cost = np.zeros(n)
    if target is not None:
        cost[target] = -1
    best = linprog(cost, block, [rest[r]], np.ones((1, n)), [1],
                   bounds=np.stack([lower, np.where(inside, upper, 0)], 1))  # fmt: skip
    return -best.fun if best.status == 0 else None


def test_extreme_laws_of_a_joint_bound_attain_the_mean():
    rng = np.random.default_rng(12)
    for _ in range(150):
        m, _ = _random_model(rng, True)
        V = rng.random(m.n_states) if rng.random() < 0.5 else rng.integers(0, 3, m.n_states) / 2
        pairs = rng.permutation(np.flatnonzero(m.enabled_mask))
        for highest in (False, True):
            ptr, state, prob = m.extreme(V, highest, pairs)
            for i, pair in enumerate(pairs):
                part = slice(ptr[i], ptr[i + 1])
                law = np.bincount(state[part], prob[part], m.n_states)
                assert m.contains(pair, law, tol=1e-9)
                assert law @ V == pytest.approx(m.mean(V, highest, [pair])[0], abs=1e-9)


def test_confined_moves_of_a_joint_bound_agree_with_linear_programs():
    rng = np.random.default_rng(13)
    seen = set()
    for _ in range(60):
        m, _ = _random_model(rng, True)
        label = rng.integers(0, 2, m.n_states)
        pairs = np.flatnonzero(m.enabled_mask)
        can, ptr, idx = m.confined(label, pairs)
        assert can.shape == pairs.shape and len(ptr) == can.sum() + 1
        rows = iter(np.split(idx, ptr[1:-1]))
        for pair, yes in zip(pairs, can):
            r, own = int(m.rows_of(pair)), label == label[pair // m.n_inputs]
            assert yes == (_largest_mass(m, r, own) is not None)
            if yes:
                mass = [_largest_mass(m, r, own, t) if own[t] else 0 for t in range(m.n_states)]
                np.testing.assert_array_equal(
                    np.sort(next(rows)), np.flatnonzero(np.array(mass) > 1e-9)
                )
            seen.add(bool(yes))
    assert seen == {True, False}


def test_long_lists_of_moves_come_in_parts_and_have_a_limit(monkeypatch):
    from ddma.methods import target_point_abstraction as module

    rng = np.random.default_rng(14)
    m = next(
        m
        for m, _ in (_random_model(rng, True) for _ in range(1000))
        if m.n_states > 5 and m.enabled_mask.sum() > 9 and m.confined(np.zeros(m.n_states))[1][-1]
    )
    whole = m.confined(np.zeros(m.n_states, int))
    for some in (1, 7):
        monkeypatch.setattr(module, "_AT_ONCE", some)
        for a, b in zip(whole, m.confined(np.zeros(m.n_states, int))):
            np.testing.assert_array_equal(a, b)
    monkeypatch.setattr(module, "_MOST_LISTED", 3)
    with pytest.raises(ValueError, match="coarser grid"):
        m.confined(np.zeros(m.n_states, int))


def test_rounding_errors_of_extreme_do_not_grow_with_the_model():
    rng = np.random.default_rng(15)
    rows, size, n = 20_000, 20, 50
    idx = np.sort(np.argsort(rng.random((rows, n)), axis=1)[:, :size], axis=1)
    law = rng.dirichlet(np.ones(size), rows)
    lower, upper = 0.7 * law, np.minimum(1, 1.4 * law)
    m = SharedRowTransitions(
        n, np.arange(rows + 1) * size, idx.ravel(), lower.ravel(), upper.ravel(),
        rest=np.full(rows, 0.1), first=np.arange(n + 1) * (rows // n), row=np.arange(rows),
        joint=True,
    )  # fmt: skip
    ptr, _, prob = m.extreme(rng.random(n))
    assert np.abs(np.add.reduceat(prob, ptr[:-1]) - 1).max() < 5e-15


def test_without_a_time_limit_separate_bounds_need_the_written_out_model():
    row = dict(ptr=[0, 1], idx=[0], lower=[0.5], upper=[1.0], rest=[0.2])
    m = SharedRowTransitions(3, **row, first=[0, 1, 1, 1], row=[0])
    with pytest.raises(NotImplementedError, match="pilot"):
        m.extreme(np.zeros(3))
    # with rest 0 (or 1, no information) the two readings agree
    for rest in (0.0, 1.0):
        row["rest"] = [rest]
        a, b = (SharedRowTransitions(3, **row, first=[0, 1, 1, 1], row=[0], joint=joint)
                for joint in (False, True))  # fmt: skip
        V = np.array([1.0, 0.0, 0.5])
        for x, y in zip(a.extreme(V), b.extreme(V)):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("bad", [False, True])
def test_goals_without_a_time_limit_on_a_model_with_a_common_bound(bad):
    """The limit of longer and longer runs, on the shared rows as they are."""
    a = target_point_abstraction(_sampled(3000), GRID, alpha=0.05, pilot=750)
    m = _model(a)
    assert isinstance(m, SharedRowTransitions) and m.joint
    goal = core.Box([-0.334, -0.201], [0.334, 0.201])
    options = {"avoid": core.Box([1 / 3, 0.6], [1, 1])} if bad else {}
    ever = core.probability_bounds(a, None, target=goal, **options)
    long = core.probability_bounds(a, 400, target=goal, **options)
    assert np.all(ever.lower[:-1] >= long.lower[:-1] - 1e-6)
    np.testing.assert_allclose(ever.lower[:-1], long.lower[:-1], atol=1e-4)
    assert ever.lower[:-1].max() > 0.5


def test_joint_bound_limits_the_sum():
    row = dict(ptr=[0, 1], idx=[0], lower=[0.5], upper=[1.0], rest=[0.2])
    each = SharedRowTransitions(3, **row, first=[0, 1, 1, 1], row=[0])
    joint = SharedRowTransitions(3, **row, first=[0, 1, 1, 1], row=[0], joint=True)
    assert each.contains(0, [0.6, 0.2, 0.2]) and not joint.contains(0, [0.6, 0.2, 0.2])
    assert joint.contains(0, [0.8, 0.1, 0.1]) and joint.to_intervals()[1]
    V = np.array([1.0, 0.0, 0.5])
    assert each.mean(V)[0] == pytest.approx(0.6 + 0.1)
    assert joint.mean(V)[0] == pytest.approx(0.8)
    assert joint.support().successors(0, 0).tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "change, message",
    [
        ({"idx": [3]}, "state numbers"),
        ({"ptr": [0, 2]}, "ptr"),
        ({"row": [1]}, "not a row"),
        ({"lower": [1.1]}, "bounds must"),
        ({"upper": [0.5], "rest": [0.1]}, "no distribution"),
        ({"upper": [0.5, 0.2]}, "same length"),
    ],
)
def test_model_refuses_bad_tables(change, message):
    good = dict(ptr=[0, 1], idx=[0], lower=[0.5], upper=[1.0], rest=[0.2], first=[0, 1, 1, 1],
                row=[0])  # fmt: skip
    with pytest.raises(ValueError, match=message):
        SharedRowTransitions(3, **{**good, **change})


# ------------------------------------------------------------------ intervals
def test_interval_of_theorem_1_solves_its_equations_and_is_never_tighter():
    from scipy.stats import binom

    n, beta = 60, 0.01
    k = np.arange(n + 1)
    lo, hi = landing_interval(k, n, beta, "scenario")
    # eqs. (19), (20) with N_out = n - k and successes counted with probability 1 - p
    np.testing.assert_allclose(binom.cdf(n - k[1:], n, 1 - lo[1:]), beta / (2 * n), rtol=1e-6)
    np.testing.assert_allclose(1 - binom.cdf(n - k[:-1] - 1, n, 1 - hi[:-1]), beta / (2 * n),
                               rtol=1e-6)  # fmt: skip
    assert lo[0] == 0 and hi[-1] == 1
    a, b = landing_interval(k, n, beta)
    assert np.all(lo <= a) and np.all(b <= hi)
    printed = [[0.174, 0.538], [0.063, 0.363], [0.239, 0.617]]  # Fig. 7
    got = np.stack(landing_interval([34, 18, 42], 100, 0.01, "scenario"), 1)
    np.testing.assert_allclose(got, printed, atol=1e-3)
    with pytest.raises(ValueError):
        landing_interval(1, 10, 0.0)
    with pytest.raises(ValueError):
        landing_interval(1, 10, 0.1, "hoeffding")


# ------------------------------------------------------------------ the abstraction
def test_input_hits_the_target_point_from_the_whole_cell():
    a = target_point_abstraction(_system(), GRID)
    r, model, rng = a.relation, _model(a), np.random.default_rng(3)
    hit = np.zeros(model.enabled_mask.shape, bool)
    for q in range(GRID.n_cells):
        X = GRID.cell(q).sample(rng, 5)
        for p in np.flatnonzero(model.enabled_mask[q]):
            d = r.interface.target(q, p)
            for x in X:
                u = r.interface.concrete_inputs(x, q, p).points[0]
                assert a.concrete.input_space.contains(u)
                np.testing.assert_allclose(A @ x + B @ u + C, d, atol=1e-12)
            hit[q, p] = True
        # every other target point needs a forbidden input from some corner of the cell
        lo, hi = (v[0] for v in GRID.cell_boxes([q]))
        corners = np.array(np.meshgrid(*zip(lo, hi))).reshape(2, -1).T
        targets = GRID.cell_centers(GRID.all_indices())
        u = (targets[:, None] - C - corners @ A.T) @ np.linalg.inv(B).T
        assert np.all(np.abs(u) <= 0.6 + 1e-12, axis=(1, 2)).sum() == hit[q].sum()
    assert 0 < hit.sum() < GRID.n_cells**2
    with pytest.raises(ValueError, match="not enabled"):
        r.interface.target(0, 10**6)
    json.dumps(a.to_dict())


def test_known_law_gives_the_true_probabilities_and_passes_the_relation_check():
    s = _system()
    a = target_point_abstraction(s, GRID)
    assert a.guarantees[0].confidence == 1.0
    report = core.check_relation(a, n=40, rng=np.random.default_rng(0))
    assert report.n_moves > 0 and not report.refuted
    model = _model(a)
    lo, hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    true = LAW.box_probability(lo, hi, GRID.cell_centers(GRID.all_indices()), None)
    for r in range(GRID.n_cells):
        low, high = model.row_bounds(r)
        assert np.all(low[:-1] <= true[r]) and np.all(true[r] <= high[:-1])
        assert np.max(high - low) < 1e-7


@pytest.mark.parametrize("pilot", [0, 60])
def test_model_contains_the_true_law_at_the_stated_confidence(pilot):
    exact = _model(target_point_abstraction(_system(), GRID))
    laws = [0.5 * np.sum(exact.row_bounds(r), axis=0) for r in range(GRID.n_cells)]
    laws = [p / p.sum() for p in laws]
    wrong = 0
    for seed in range(60):
        a = target_point_abstraction(_sampled(300, seed), GRID, alpha=0.2, pilot=pilot)
        m = _model(a)
        pair_of = {int(m.rows_of(p)): p for p in np.flatnonzero(m.enabled_mask[:-1])}
        wrong += not all(m.contains(p, laws[r]) for r, p in pair_of.items())
    assert a.guarantees[0].confidence == pytest.approx(0.8)
    assert wrong <= 20  # at most 0.2 * 60 = 12 expected; 20 has probability below 1 %


def test_zero_for_unseen_cells_excludes_the_true_law_and_misjudges_goals():
    """R-0101, item 3: the noise reaches the goal cell with probability 0.05, but none of the 25
    samples does (which happens in 28 % of the draws)."""
    nominal = core.LinearSystem([[1.0]], [[1.0]], core.Box([0], [3]), core.Box([-3], [3]))
    X = ddma.RectangularPartition.uniform([0], [3], [3])
    s = core.StochasticSystem.from_nominal(nominal, SampledNoise(np.zeros(25)))
    goal, law = np.array([False, False, True, False]), [0, 0.95, 0.05, 0]
    for unseen, contained in (("zero", False), ("bounded", True)):
        a = target_point_abstraction(s, X, targets=[[1.5]], alpha=0.05, unseen=unseen)
        assert a.guarantees[0].confidence == (0.95 if contained else 0.0)
        assert _model(a).contains(0, law) == contained
        assert (core.probability_bounds(a, 1, target=goal).upper[0] >= 0.05) == contained


def test_zero_rule_keeps_one_step_lower_bounds_for_fixed_sets():
    """R-0101, item 3 (c): with the outside among the bad states, the lowest probability of a
    fixed set of good cells is at most its Clopper-Pearson lower bound, or a little less."""
    rng = np.random.default_rng(4)
    s = _sampled(40)
    zero = _model(target_point_abstraction(s, GRID, beta=0.05, unseen="zero"))
    samples = s.law.samples
    pairs = {int(zero.rows_of(p)): p for p in np.flatnonzero(zero.enabled_mask[:-1])}
    centres = GRID.cell_centers(GRID.all_indices())
    for _ in range(20):
        good = np.append(rng.random(GRID.n_cells) < 0.5, False)
        for r, p in pairs.items():
            x = centres[r] + samples
            inside = np.all(np.abs(x) < 1, axis=1)
            hits = good[:-1][GRID.index_of(x[inside])].sum()
            limit = landing_interval(hits, 40, 0.05)[0]
            assert zero.mean(good.astype(float), pairs=[p])[0] <= limit + 1e-12


def test_counts_agree_for_the_lattice_and_the_general_path():
    s = _sampled(150)
    centres = GRID.cell_centers(GRID.all_indices())
    a = _model(target_point_abstraction(s, GRID, beta=0.01))
    # one target off the centre by more than the tolerance switches to the general path
    moved = np.vstack([centres, centres[0] + 0.05])
    b = _model(target_point_abstraction(s, GRID, targets=moved, beta=0.01))
    for r in range(GRID.n_cells):
        np.testing.assert_allclose(a.row_bounds(r), b.row_bounds(r), atol=1e-12)
    a = _model(target_point_abstraction(s, GRID, beta=0.01, pilot=50))
    b = _model(target_point_abstraction(s, GRID, targets=moved, beta=0.01, pilot=50))
    for r in range(GRID.n_cells):
        # the lattice path bounds "an offset not seen", which may also leave the grid
        low_a, high_a = a.row_bounds(r)
        low_b, high_b = b.row_bounds(r)
        np.testing.assert_allclose(low_a, low_b, atol=1e-12)
        assert np.all(high_a >= high_b - 1e-12)


def test_samples_on_a_boundary_count_for_both_sides():
    X = ddma.RectangularPartition.uniform([0], [4], [4])
    nominal = core.LinearSystem([[1.0]], [[1.0]], core.Box([0], [4]), core.Box([-5], [5]))
    # from the centre 0.5 the noise 0.5 lands on the edge 1 between two cells
    s = core.StochasticSystem.from_nominal(nominal, SampledNoise([0.5, 0.5, 0.0, 10.0]))
    for targets in (None, [[0.5]]):
        m = _model(target_point_abstraction(s, X, targets=targets, beta=0.1))
        table = landing_interval(np.arange(5), 4, 0.1)
        lower, upper = m.row_bounds(0)
        np.testing.assert_allclose(lower, table[0][[1, 0, 0, 0, 1]])
        np.testing.assert_allclose(upper, table[1][[3, 2, 0, 0, 1]])


def test_number_of_intervals_and_confidence():
    s, K = _sampled(100), GRID.n_cells
    a = target_point_abstraction(s, GRID, beta=1e-5)
    M = 11 * 9 + K  # Cor. 3
    assert a.method.parameters["intervals"] == M
    assert a.guarantees[0].confidence == pytest.approx(1 - 1e-5 * M)
    assert target_point_abstraction(s, GRID, beta=0.01).guarantees[0].confidence == 0.0
    b = target_point_abstraction(s, GRID, targets=[[0.0, 0.0], [0.1, 0.0]], alpha=0.1)
    assert b.method.parameters["intervals"] == 2 * (K + 1)
    assert b.method.parameters["beta"] == pytest.approx(0.1 / (2 * (K + 1)))
    c = target_point_abstraction(s, GRID, alpha=0.1, pilot=40)
    assert c.method.parameters["samples"] == 60
    assert c.method.parameters["intervals"] < M


def test_bounds_hold_in_simulation_and_policy_runs():
    rng = np.random.default_rng(5)
    a = target_point_abstraction(_sampled(3000), GRID, alpha=0.05, pilot=500)
    goal, bad = core.Box([-0.34, -0.21], [0.34, 0.21]), core.Box([0.67, -1], [1, 1])
    b = core.probability_bounds(a, 6, target=goal, avoid=bad, safe=core.Box([-1, -1], [1, 1]))
    assert "answers an abstract input" in b.guarantee.claim.conditions
    x0 = np.array([-0.5, 0.5])
    low, high = b.at(x0)
    assert 0.15 < low <= high
    true = _system()
    wins = 0
    for _ in range(400):
        x = x0
        for t in range(7):
            if goal.contains(x):
                wins += 1
                break
            if t == 6 or bad.contains(x) or np.any(np.abs(x) > 1):
                break
            x = np.ravel(true.sample_step(rng, x, b.controller.choose(x, t)))
    assert low - 0.07 <= wins / 400 <= high + 0.07


def test_grouped_steps_match_a_simulation():
    b = np.array([[0.0], [1.0]])
    U = core.Box([-1], [1])
    s = _system(B=b, U=U)
    with pytest.raises(ValueError, match="group_steps"):
        target_point_abstraction(s, GRID)
    g = group_steps(s, 2)
    x, u, w = np.array([0.3, -0.2]), np.array([[0.4], [-0.7]]), np.array([[0.1, 0.2], [0.0, -0.1]])
    y = x
    for i in range(2):
        y = A @ y + b @ u[i] + C + w[i]
    total = A @ w[0] + w[1]
    nominal = g.noise_form.nominal.__self__
    np.testing.assert_allclose(nominal.A @ x + nominal.B @ u.ravel() + nominal.c + total, y)
    np.testing.assert_allclose(g.law.cov, STD**2 * (A @ A.T + np.eye(2)))
    samples = group_steps(_system(SampledNoise(np.vstack([w, [9, 9]])), B=b, U=U), 2).law.samples
    np.testing.assert_allclose(samples, [total])  # the odd sample is dropped
    integrator = core.LinearSystem([[1, 1], [0, 1]], [[0.5], [1]], core.Box([-1, -1], [1, 1]), U)
    g = group_steps(core.StochasticSystem.from_nominal(integrator, LAW), 2)
    noise = SampledNoise(g.law.sample(np.random.default_rng(0), 60))
    g = core.StochasticSystem.from_nominal(g.noise_form.nominal.__self__, noise)
    assert _model(target_point_abstraction(g, GRID, beta=0.01)).enabled_mask[:-1].any()
    with pytest.raises(ValueError):
        group_steps(s, 0)
    with pytest.raises(ValueError, match="fewer samples"):
        group_steps(_system(SampledNoise([[0, 0]]), B=b, U=U), 2)
    with pytest.raises(TypeError, match="Gaussian"):
        group_steps(_system(UniformNoise([-1, -1], [1, 1])), 2)


def test_wide_input_matrix():
    wide = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5]])
    a = target_point_abstraction(_system(B=wide), GRID)
    x = np.array([0.1, 0.1])
    q = a.relation.witness.abstract_state(x)
    u = a.relation.interface.concrete_inputs(x, q, 0).points[0]
    np.testing.assert_allclose(A @ x + wide @ u + C, a.relation.interface.target(q, 0), atol=1e-12)


def test_badly_scaled_input_matrix_stays_within_the_band():
    """The computed inverse misses the target by about 1e-7 here, more than 1e-9 of a cell."""
    from ddma.methods.target_point_abstraction import _rounding

    bad = np.array([[5.094e-4, -277.90, -1.2309e-3], [-2.3611e-3, -462.33, 4.763e-4]])
    X = ddma.RectangularPartition.uniform([1e4, 1e4], [1e4 + 3, 1e4 + 3], [3, 3])
    d, x = X.cell_centers(X.all_indices()), np.array([1e4 + 0.3, 1e4 + 2.1])
    inverse = np.linalg.pinv(bad)
    miss = np.abs((d - A @ x) @ inverse.T @ bad.T + A @ x - d).max(axis=0)
    assert np.all(miss <= _rounding(X, d, A, bad, inverse, np.zeros(2), None))


def test_refusals():
    s = _sampled(50)
    for kwargs, message in (
        ({}, "exactly one"),
        ({"alpha": 0.1, "beta": 0.1}, "exactly one"),
        ({"alpha": 1.5}, "strictly between"),
        ({"beta": 0.1, "unseen": "maybe"}, "unseen"),
        ({"beta": 0.1, "interval": "wald"}, "interval"),
        ({"beta": 0.1, "pilot": 50}, "pilot"),
        ({"beta": 0.1, "pilot": 5, "unseen": "zero"}, "pilot"),
        ({"beta": 0.1, "targets": [[np.nan, 0]]}, "targets"),
    ):
        with pytest.raises(ValueError, match=message):
            target_point_abstraction(s, GRID, **kwargs)
    with pytest.raises(ValueError, match="known from samples"):
        target_point_abstraction(_system(), GRID, alpha=0.1)
    with pytest.raises(ValueError, match="coordinates"):
        target_point_abstraction(s, ddma.RectangularPartition.uniform([0], [1], [2]), beta=0.1)
    with pytest.raises(TypeError, match="RectangularPartition"):
        target_point_abstraction(s, core.FinitePointPartition([[0, 0]]), beta=0.1)
    with pytest.raises(TypeError, match="random linear system"):
        target_point_abstraction(s.noise_form.nominal.__self__, GRID, beta=0.1)
    with pytest.raises(TypeError, match="box probabilities"):
        target_point_abstraction(_system(GaussianNoise(0.0, [[1, 0.5], [0.5, 1]])), GRID)
    box = core.LinearSystem(A, B, core.Box([-1, -1], [1, 1]), core.Box([-1, -1], [1, 1]),
                            E=np.eye(2), disturbance=core.Box([-1, -1], [1, 1]))  # fmt: skip
    with pytest.raises(TypeError, match="worst-case"):
        target_point_abstraction(core.StochasticSystem.from_nominal(box, LAW), GRID)


# ------------------------------------------------------------------ the paper's numbers
def _reproduction():
    path = Path(__file__).parent.parent / "reproductions" / "jair2023_badings.py"
    spec = importlib.util.spec_from_file_location("jair2023_badings", path)
    paper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(paper)
    return paper


def test_one_zone_model_has_the_printed_size():
    paper = _reproduction()
    system, X = paper.one_zone()
    got = [
        _model(target_point_abstraction(paper.draw(system, 200, seed), X, **paper.SOURCE))
        for seed in range(6)
    ]
    assert got[0].n_states == 381 and got[0].enabled_mask.sum() == 1511  # Table 2
    sizes = [m.n_transitions() + 1 for m in got]
    assert min(sizes) < 40368 < max(sizes)


def test_zero_rule_promises_too_much_for_two_steps():
    """R-0101, item 3 (c): the model's lower value and the true probability of its controller,
    against their closed forms, which cross as the example grows."""
    r = _reproduction()
    N = 9
    for C in (40, 300):
        beta = 0.05 / (6 * C + 5)
        value = landing_interval(1, N, beta)[0] * (beta / 2) ** (1 / N)
        assert np.allclose(r.two_step_example(C, N), (value, N / C**2), rtol=1e-6)
    beta = 0.05 / (6 * 400_000 + 5)
    value = landing_interval(1, N, beta)[0] * (beta / 2) ** (1 / N)
    assert value > 2.6 * N / 400_000**2


def test_the_sets_of_the_random_system_are_used():
    s = _sampled(50)
    small = replace(s, input_space=core.Box([-0.1] * 2, [0.1] * 2))
    a, b = (target_point_abstraction(x, GRID, alpha=0.1) for x in (s, small))
    assert _model(b).enabled_mask.sum() < _model(a).enabled_mask.sum()
    assert np.array_equal(group_steps(small, 2).input_space.hi, [0.1] * 4)


def test_grouping_keeps_time_and_start_and_refuses_what_it_would_lose():
    s = replace(_sampled(50), time=core.DiscreteTime(0.1), initial=core.Box([0, 0], [0.1, 0.1]))
    g = group_steps(s, 2)
    assert np.isclose(g.time.period, 0.2) and np.array_equal(g.initial.hi, [0.1, 0.1])
    noisy = replace(s, measurement_noise=core.Box([-0.01] * 2, [0.01] * 2))
    for call in (lambda: group_steps(noisy, 2), lambda: target_point_abstraction(noisy, GRID)):
        with pytest.raises(TypeError, match="exact state"):
            call()


def test_targets_in_the_wrong_shape_are_refused():
    for targets in (np.zeros((2, 3)), np.zeros(4), np.zeros((0, 2))):
        with pytest.raises(ValueError, match="targets"):
            target_point_abstraction(_sampled(50), GRID, targets=targets, alpha=0.1)


def test_a_law_without_ranges_is_refused():
    class Law:
        dim = 2

        def sample(self, rng, n):
            return np.zeros((n, 2))

        def box_probability(self, lo, hi, shift, scale):
            return np.zeros((len(lo), len(shift)))

    with pytest.raises(TypeError, match="box_range"):
        target_point_abstraction(_system(Law()), GRID)


def test_edges_that_drift_away_from_an_even_grid():
    # every width is even up to 4e-11, but in the middle the edges are off by 8e-9 cells
    width = 1 + 4e-11 * np.where(np.arange(400) < 200, -1.0, 1.0)
    edges = np.concatenate([[0.0], np.cumsum(width)])
    X = core.finite_model.rectangular.RectangularPartition([edges])
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.0]], [[1.0]], core.Box([0], [401]), core.Box([-1e3], [1e3])),
        SampledNoise(np.full((2000, 1), 199.5 - 3e-9)),
    )
    a = target_point_abstraction(system, X, targets=X.cell_centers([[0]]), alpha=0.05)
    point = X.cell_centers([[0]])[0] + 199.5 - 3e-9
    lands = int(np.ravel_multi_index(tuple(X.locate(point[None])[0]), X.shape))
    assert _model(a).row_bounds(0)[1][lands] > 0.99


def test_numbers_that_overflow_are_refused():
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[1e200]], [[1.0]], core.Box([0], [3e200]), core.Box([-1], [1])),
        SampledNoise(np.zeros((50, 1))),
    )
    X = core.finite_model.rectangular.RectangularPartition([1e200 * np.arange(4.0)])
    with pytest.raises(ValueError, match="too large"):
        target_point_abstraction(system, X, alpha=0.05)
