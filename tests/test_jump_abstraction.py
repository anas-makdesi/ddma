"""Systems with random jumps between modes (Rickard et al. 2023, R-0135)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.core.finite_model.finite_stochastic import IntervalTransitions, MarkovTransitions
from ddma.core.system.noise import GaussianNoise, SampledNoise
from ddma.methods.jump_abstraction import (
    JumpSystem,
    JumpTransitions,
    ModeAndCell,
    jump_abstraction,
    jump_target_abstraction,
    mode_blind_abstraction,
)
from ddma.methods.target_point_abstraction import SharedRowTransitions, target_point_abstraction
from ddma.synthesis.pctl import synthesize_formula

linprog = pytest.importorskip("scipy.optimize").linprog

A = (np.array([[0.9, 0.1], [0.0, 0.8]]), np.array([[0.7, 0.0], [0.2, 0.9]]))
B = (np.diag([1.0, 0.5]), np.diag([0.5, 1.0]))
LAWS = (GaussianNoise(std=[0.1, 0.15]), GaussianNoise(std=[0.3, 0.2]))
GRID = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [5, 4])
TRUE = np.array([[[0.8, 0.2], [0.25, 0.75]], [[0.3, 0.7], [0.9, 0.1]]])
KNOWN = MarkovTransitions.from_dense(TRUE)
SOME = IntervalTransitions.from_dense(np.maximum(TRUE - 0.1, 0), np.minimum(TRUE + 0.1, 1))


def _modes(n=None, seed=0):
    rng = np.random.default_rng(seed)
    unit, U = core.Box([-1, -1], [1, 1]), core.Box([-0.6, -0.6], [0.6, 0.6])
    out = []
    for i in range(2):
        noise = LAWS[i] if n is None else SampledNoise(LAWS[i].sample(rng, n))
        nominal = core.LinearSystem(A[i], B[i], unit, U, c=[0.05, 0.0])
        out.append(core.StochasticSystem.from_nominal(nominal, noise))
    return out


def _system(switching=SOME, law=KNOWN, **kwargs):
    return JumpSystem(_modes(**kwargs), switching, law)


def _model(abstraction):
    return abstraction.abstract.stochastic_transitions()


def _true_law(x_next_mean, z, b):
    """The law of (mode, cell or outside) after a step in mode ``z`` that aims at the mean."""
    lo, hi = GRID.cell_boxes(np.arange(GRID.n_cells))
    p = np.ravel(LAWS[z].box_probability(lo - x_next_mean, hi - x_next_mean))
    return np.outer(TRUE[z, b], np.append(p, 1 - p.sum())).ravel()


# ------------------------------------------------------------------ the form of the model
def _random_rows(rng, n, joint):
    """A SharedRowTransitions with 3 rows, and one distribution in each row."""
    ptr, idx, lower, upper, rest, laws = [0], [], [], [], [], []
    for _ in range(3):
        at = np.sort(rng.choice(n, rng.integers(1, n), replace=False))
        law = rng.dirichlet(np.full(n, 0.5))
        others = np.delete(law, at)
        idx += at.tolist()
        lower += (law[at] * rng.random(at.size)).tolist()
        upper += (law[at] + (1 - law[at]) * rng.random(at.size) ** 2).tolist()
        rest.append(min(1.0, (others.sum() if joint else others.max()) + 0.1 * rng.random()))
        ptr.append(len(idx))
        laws.append(law)
    count = rng.integers(1, 3, n)
    row = rng.integers(0, 3, count.sum())
    first = np.append(0, np.cumsum(count))
    return SharedRowTransitions(n, ptr, idx, lower, upper, rest, first, row, joint=joint), laws


def _random_model(rng, product, joint=False):
    M, n = int(rng.integers(1, 4)), int(rng.integers(2, 5))
    t = rng.dirichlet(np.ones(M), (M, 2))
    enabled = rng.random((M, 2)) < 0.7
    enabled[:, 0] = True
    lo = t * rng.random(t.shape) * enabled[..., None]
    hi = (t + (1 - t) * rng.random(t.shape) ** 2) * enabled[..., None]
    parts, laws = zip(*[_random_rows(rng, n, joint) for _ in range(M)])
    model = JumpTransitions(IntervalTransitions.from_dense(lo, hi), parts, product)
    return model, t, lo, hi, laws


def _row(model, laws, z, k):
    part = model.parts[z]
    r = int(part.rows_of([k])[0])
    return (*part.row_bounds(r), laws[z][r])


def _factored_lp(V, t_lo, t_hi, lower, upper, sign):
    """The extreme mean over q(z', s') = t(z') g(s' | z') as a linear program in (q, t)."""
    M, S = V.shape
    n = M * S
    A_ub, b_ub, A_eq, b_eq = [], [], [], []
    for m in range(M):
        for s in range(S):
            for side, bound in ((-1, lower[s]), (1, upper[s])):
                row = np.zeros(n + M)
                row[m * S + s], row[n + m] = side, -side * bound
                A_ub.append(row)
                b_ub.append(0)
        row = np.zeros(n + M)
        row[m * S : (m + 1) * S], row[n + m] = 1, -1
        A_eq.append(row)
        b_eq.append(0)
    A_eq.append(np.append(np.zeros(n), np.ones(M)))
    b_eq.append(1)
    r = linprog(sign * np.append(V.ravel(), np.zeros(M)), A_ub, b_ub, A_eq, b_eq,
                [(0, 1)] * n + list(zip(t_lo, t_hi)))  # fmt: skip
    assert r.status == 0
    return sign * r.fun


@pytest.mark.parametrize("seed", range(6))
def test_factored_mean_is_the_extreme_over_all_products(seed):
    rng = np.random.default_rng(seed)
    model, t, lo, hi, laws = _random_model(rng, "factored")
    V = rng.random(model.n_states)
    for highest in (False, True):
        got = model.mean(V, highest)
        for value, pair in zip(got, np.flatnonzero(model.enabled_mask)):
            z, b, k = (int(v[0]) for v in model.split([pair]))
            low, up, _ = _row(model, laws, z, k)
            want = _factored_lp(
                V.reshape(model.M, -1), lo[z, b], hi[z, b], low, up, -1 if highest else 1
            )
            assert value == pytest.approx(want, abs=1e-8)


@pytest.mark.parametrize("joint", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_both_products_contain_the_law_and_the_factored_one_is_sharper(seed, joint):
    rng = np.random.default_rng(100 + seed)
    model, t, lo, hi, laws = _random_model(rng, "factored", joint)
    source = JumpTransitions(model.switching, model.parts, "intervals")
    assert np.array_equal(model.enabled_mask, source.enabled_mask)
    pairs = np.flatnonzero(model.enabled_mask)
    for pair in pairs:
        z, b, k = (int(v[0]) for v in model.split([pair]))
        law = np.outer(t[z, b], _row(model, laws, z, k)[2]).ravel()
        assert model.contains(int(pair), law)
        assert source.contains(int(pair), law)
    for _ in range(3):
        V = rng.random(model.n_states)
        assert np.all(model.mean(V) >= source.mean(V) - 1e-12)
        assert np.all(model.mean(V, True) <= source.mean(V, True) + 1e-12)


def test_intervals_are_those_of_the_source():
    rng = np.random.default_rng(7)
    law = rng.dirichlet(np.ones(4), (2, 4, 2))
    parts = [IntervalTransitions.from_dense(0.6 * p, np.minimum(1.5 * p, 1)) for p in law]
    source = JumpTransitions(SOME, parts, "intervals")
    lo, hi = np.maximum(TRUE - 0.1, 0), np.minimum(TRUE + 0.1, 1)
    lower = np.einsum("zbt,zsan->zsbatn", lo, 0.6 * law).reshape(8, 4, 8)
    upper = np.einsum("zbt,zsan->zsbatn", hi, np.minimum(1.5 * law, 1)).reshape(8, 4, 8)
    want = IntervalTransitions.from_dense(lower, upper)
    written = JumpTransitions(SOME, parts).to_intervals()
    assert written[1]
    for highest in (False, True):
        V = rng.random(8)
        assert np.allclose(source.mean(V, highest), want.mean(V, highest), atol=1e-12)
        assert np.allclose(written[0].mean(V, highest), want.mean(V, highest), atol=1e-12)
    assert source.n_transitions() == 8 * 4 * 8
    assert written[0].support().n_states == 8
    with pytest.raises(TypeError, match="intervals"):
        JumpTransitions(SOME, parts).n_transitions()


def test_example_where_the_product_of_intervals_is_worse():
    """R-0135, item 2: the jump is a fair coin, landing in the good cell has a probability in
    [0.4, 0.6]. The good cell is good in both modes: 0.4 against 0.4, but a goal that is a mode
    has probability 0.5 exactly, and only 0.4 for the source."""
    coin = MarkovTransitions.from_dense(np.full((2, 1, 2), 0.5))
    part = IntervalTransitions.from_dense(np.full((2, 1, 2), 0.4), np.full((2, 1, 2), 0.6))
    goal = np.array([1.0, 1.0, 0.0, 0.0])
    assert JumpTransitions(coin, [part] * 2).mean(goal) == pytest.approx([0.5] * 4)
    assert JumpTransitions(coin, [part] * 2, "intervals").mean(goal) == pytest.approx([0.4] * 4)


# ------------------------------------------------------------------ the relation
@pytest.mark.parametrize("product", ["factored", "intervals"])
def test_true_law_lies_in_the_model(product):
    s = _system()
    a = jump_target_abstraction(s, GRID, product=product)
    r, model, rng = a.relation, _model(a), np.random.default_rng(1)
    seen = 0
    for _ in range(12):
        z, x = int(rng.integers(2)), rng.uniform(-1, 1, 2)
        full = s.state(z, x)
        q = r.witness.abstract_state(full)
        assert q == z * (GRID.n_cells + 1) + GRID.index_of(x[None])[0]
        assert r.witness.contains(full, q)
        for u_a in a.abstract.enabled(q):
            b, *u = r.interface.concrete_inputs(full, q, u_a).points[0]
            assert np.all(np.abs(u) <= 0.6 + 1e-12)
            law = _true_law(A[z] @ x + B[z] @ u + [0.05, 0.0], z, int(b))
            assert model.contains(q * model.n_inputs + int(u_a), law, 1e-9)
            seen += 1
    assert seen > 20
    outside = r.witness.abstract_state(s.state(1, [3.0, 0.0]))
    assert outside == 2 * GRID.n_cells + 1
    assert model.contains(
        outside * model.n_inputs + int(a.abstract.enabled(outside)[0]),
        np.outer(TRUE[1, 0], np.eye(GRID.n_cells + 1)[3]).ravel(),
    )


@pytest.mark.parametrize("product", ["factored", "intervals"])
def test_modes_abstracted_by_another_method(product):
    s = _system()
    U = ddma.RectangularPartition.uniform([-0.6, -0.6], [0.6, 0.6], [2, 2])
    parts = [core.interval_abstraction(m, GRID, U) for m in s.systems]
    a = jump_abstraction(s, parts, product=product)
    model, rng = _model(a), np.random.default_rng(2)
    for _ in range(10):
        z, x = int(rng.integers(2)), rng.uniform(-1, 1, 2)
        full = s.state(z, x)
        q = a.relation.witness.abstract_state(full)
        u_a = int(rng.choice(a.abstract.enabled(q)))
        b, *u = a.relation.interface.concrete_inputs(full, q, u_a).sample(rng, 1)[0]
        law = _true_law(A[z] @ x + B[z] @ u + [0.05, 0.0], z, int(b))
        assert model.contains(q * model.n_inputs + u_a, law, 1e-9)
    # one mode by one method, the other by the other
    parts = [parts[0], target_point_abstraction(s.systems[1], GRID)]
    mixed = jump_abstraction(s, parts, product=product)
    safe = mixed.relation.witness.lift(np.ones(GRID.n_cells, bool))
    b = core.probability_bounds(mixed, 3, safe=safe)
    assert np.all(b.lower <= b.upper + 1e-12) and b.lower.max() > 0.3


def test_simulated_runs_reach_the_guaranteed_number():
    s = _system()
    a = jump_target_abstraction(s, GRID)
    centres = GRID.cell_centers(GRID.all_indices())
    goal = a.relation.witness.lift(np.all(np.abs(centres) < 0.45, axis=1), modes=[0])
    assert goal.sum() > 0 and not goal[GRID.n_cells + 1 :].any()
    avoid = ~a.relation.witness.lift(np.ones(GRID.n_cells, bool))
    bounds = core.probability_bounds(a, 4, target=goal, avoid=avoid)
    x0, rng, runs, hits = s.state(1, [-0.8, -0.25]), np.random.default_rng(3), 600, 0
    for _ in range(runs):
        xs, us = bounds.controller.closed_loop(x0, rng)
        assert {float(u[0]) for u in us} <= {0.0, 1.0}
        hits += goal[a.relation.witness.abstract_state(xs[-1])]
    low, high = bounds.at(x0)
    assert 0.6 < low < high < 0.9
    assert low - 4 * np.sqrt(0.25 / runs) < hits / runs < high + 4 * np.sqrt(0.25 / runs)


# ------------------------------------------------------------------ samples and confidence
def test_confidence_adds_up_over_the_modes():
    s = _system(n=400)
    a = jump_target_abstraction(s, GRID, alpha=0.1, pilot=100)
    assert a.guarantees[0].overall_confidence() == pytest.approx(0.9)
    assert [g.confidence for g in a.guarantees[0].depends_on] == pytest.approx([0.95, 0.95])
    zero = jump_target_abstraction(
        s, GRID, beta=0.01, interval="scenario", unseen="zero", product="intervals"
    )
    assert zero.guarantees[0].overall_confidence() == 0
    safe = a.relation.witness.lift(np.ones(GRID.n_cells, bool))
    exact = core.probability_bounds(jump_target_abstraction(_system(KNOWN), GRID), 3, safe=safe)
    sampled = core.probability_bounds(a, 3, safe=safe)
    # holds for this draw: every interval of the model contains the true probability
    assert np.all(sampled.lower <= exact.lower + 1e-9)
    assert np.all(sampled.upper >= exact.upper - 1e-9)
    # the failure probability of a mode is counted once
    assert a.guarantees[0].confidence == 1
    assert sampled.guarantee.overall_confidence() == pytest.approx(0.9)
    json.dumps(a.to_dict())


@pytest.mark.parametrize("options", [{}, {"pilot": 100}])
def test_one_noise_law_known_and_one_from_samples(options):
    systems = [_modes()[0], _modes(400)[1]]
    s = JumpSystem(systems, SOME, KNOWN)
    safe, low = np.ones(GRID.n_cells, bool), []
    for product in ("factored", "intervals"):
        a = jump_target_abstraction(s, GRID, alpha=0.1, product=product, **options)
        assert a.guarantees[0].overall_confidence() == pytest.approx(0.9)
        assert [g.confidence for g in a.guarantees[0].depends_on] == pytest.approx([1.0, 0.9])
        low.append(core.probability_bounds(a, 3, safe=a.relation.witness.lift(safe)).lower)
    assert np.all(low[0] >= low[1] - 1e-9)
    # without the mode: every pair contains the rows of both modes
    blind = _model(mode_blind_abstraction(JumpSystem(systems), GRID, alpha=0.1, **options))
    V = np.random.default_rng(0).random(GRID.n_cells + 1)
    for z, mode in enumerate(systems):
        own = {"alpha": 0.1, **options} if z else {}
        part = target_point_abstraction(mode, GRID, **own)
        interface = part.relation.interface
        for q in range(GRID.n_cells):
            shared = blind.input_rows[blind._first[q] : blind._first[q + 1]]
            rows = interface.row[interface.first[q] : interface.first[q + 1]]
            assert set(shared) <= set(rows)
        used = np.unique(blind.input_rows)
        for highest, sign in ((False, 1), (True, -1)):
            wide = blind._row_means(V, highest, used)
            assert np.all(
                sign * wide <= sign * part.abstract.model._row_means(V, highest, used) + 1e-9
            )


# ------------------------------------------------------------------ unknown jumps
@pytest.mark.parametrize("options", [{}, {"alpha": 0.05}, {"alpha": 0.05, "pilot": 100}])
def test_unknown_jumps_watching_the_mode_is_never_worse(options):
    s = _system(None, None, n=500 if options else None)
    aware = jump_target_abstraction(s, GRID, **options)
    blind = mode_blind_abstraction(s, GRID, **options)
    assert _model(blind).n_states * 2 == _model(aware).n_states
    assert blind.guarantees[0].overall_confidence() == pytest.approx(
        aware.guarantees[0].overall_confidence()
    )
    cells = np.ones(GRID.n_cells, bool)
    low = [
        core.probability_bounds(a, 4, safe=a.relation.witness.lift(cells)).lower
        for a in (aware, blind)
    ]
    assert np.all(low[0].reshape(2, -1) >= low[1] - 1e-9)
    assert low[0].max() > low[1].max() + 0.01 or options


def test_blind_model_contains_the_law_of_every_mode():
    s = _system(None, None)
    a = mode_blind_abstraction(s, GRID)
    model, rng = _model(a), np.random.default_rng(4)
    seen = 0
    for _ in range(60):
        x = rng.uniform(-1, 1, 2)
        q = a.relation.witness.abstract_state(s.state(0, x))
        assert q == a.relation.witness.abstract_state(s.state(1, x))
        for u_a in a.abstract.enabled(q):
            for z in (0, 1):
                u = a.relation.interface.concrete_inputs(s.state(z, x), q, u_a).points[0]
                assert u[0] == 0 and np.all(np.abs(u[1:]) <= 0.6 + 1e-12)
                law = _true_law(A[z] @ x + B[z] @ u[1:] + [0.05, 0.0], z, 0)
                law = law.reshape(2, -1).sum(axis=0)
                assert model.contains(q * model.n_inputs + int(u_a), law, 1e-9)
                seen += 1
    assert seen > 10


# ------------------------------------------------------------------ remarks on the source
def test_one_controller_per_part_does_not_satisfy_a_conjunction():
    """R-0135, item 5: input 1 leads to a, input 2 to b. Each part of
    P>=0.9 [X a] & P>=0.9 [X b] has a controller, both together have none."""
    nominal = core.LinearSystem([[0.0]], [[1.0]], core.Box([0], [2]), core.Box([0], [2]))
    noise = GaussianNoise(std=[0.05])
    s = JumpSystem([core.StochasticSystem.from_nominal(nominal, noise)])
    a = jump_target_abstraction(s, ddma.RectangularPartition.uniform([0], [2], [2]))
    w = a.relation.witness
    sets = {"a": w.lift(np.array([True, False])), "b": w.lift(np.array([False, True]))}
    parts = [synthesize_formula(a, f"P>=0.9 [ X {name} ]", sets) for name in "ab"]
    assert all(p.yes[:2].all() for p in parts)
    model = _model(a)
    for p in (0, 1):  # whatever the one controller does at this step
        values = [model.mean(sets[name].astype(float), True, [p])[0] for name in "ab"]
        assert min(values) < 0.1


def test_pseudo_inverse_can_leave_the_input_set():
    """R-0135, item 6: B = (1, 1/2), U = [0, 1]^2, target 1.5 from 0. The input (1, 1) hits it,
    that of the source's controller has the first entry 1.2. ddma does not enable the target."""
    nominal = core.LinearSystem(
        [[0.0]], [[1.0, 0.5]], core.Box([-1], [2]), core.Box([0, 0], [1, 1])
    )
    assert (np.linalg.pinv(nominal.B) @ [1.5])[0] == pytest.approx(1.2)
    s = JumpSystem([core.StochasticSystem.from_nominal(nominal, GaussianNoise(std=[0.1]))])
    X = ddma.RectangularPartition.uniform([-1], [2], [3])
    a = jump_target_abstraction(s, X, targets=[[1.5], [0.5]])
    assert _model(a).enabled_mask[:3].sum(axis=1).tolist() == [1, 1, 1]


# ------------------------------------------------------------------ the records
def test_jump_system():
    s = JumpSystem(_modes(), KNOWN, modes=["calm", "windy"])
    assert (s.n_modes, s.n_x, s.n_u) == (2, 3, 3)
    assert core.has(s, core.StochasticDynamics)
    assert s.state("windy", [0.1, 0.2]).tolist() == [1, 0.1, 0.2]
    assert s.state_space.contains([1, 0.1, 0.2]) and not s.state_space.contains([2, 0.1, 0.2])
    assert s.input_space.contains([1, 0.1, 0.2])
    rng = np.random.default_rng(5)
    xs = np.array([s.sample_step(rng, [1, 0.5, 0.5], [0, 0.1, 0]) for _ in range(4000)])
    assert xs[:, 0].mean() == pytest.approx(0.7, abs=0.04)
    assert xs[:, 1:].mean(axis=0) == pytest.approx([0.45, 0.55], abs=0.03)
    assert xs[:, 1:].std(axis=0) == pytest.approx([0.3, 0.2], abs=0.02)
    # jump and landing are independent
    assert abs(np.corrcoef(xs[:, 0], xs[:, 1])[0, 1]) < 0.07
    json.dumps(s.to_dict())
    for x, u in (([2, 0, 0], [0, 0, 0]), ([0.5, 0, 0], [0, 0, 0]), ([0, 0, 0], [2, 0, 0])):
        with pytest.raises(ValueError):
            s.sample_step(rng, x, u)
    with pytest.raises(TypeError, match="law"):
        JumpSystem(_modes()).sample_step(rng, [0, 0, 0], [0, 0, 0])


def test_wrong_arguments():
    modes = _modes()
    with pytest.raises(ValueError, match="at least one"):
        JumpSystem([])
    with pytest.raises(TypeError, match="StochasticSystem"):
        JumpSystem([modes[0].noise_form.nominal.__self__])
    nominal = core.LinearSystem(A[1], B[1], core.Box([-1, -1], [1, 1]), core.Box([-2, -2], [2, 2]))
    wide = core.StochasticSystem.from_nominal(nominal, LAWS[1])
    with pytest.raises(ValueError, match="different sets input_space"):
        JumpSystem([modes[0], wide])
    JumpSystem([modes[0], wide], input_space=core.Box([0, -2, -2], [0, 2, 2]))

    class Ball:  # a set without a plain-data form
        dim = 2

        def contains(self, u, tol=0.0):
            return bool(np.linalg.norm(u) <= 1 + tol)

    ball, other = Ball(), Ball()
    a, b = (
        core.StochasticSystem.from_nominal(replace(nominal, input_space=U), LAWS[1])
        for U in (ball, other)
    )
    JumpSystem([a]), JumpSystem([a, a])
    with pytest.raises(ValueError, match="different sets input_space"):
        JumpSystem([a, b])
    JumpSystem([a, b], input_space=core.Box([0, -1, -1], [0, 1, 1]))
    with pytest.raises(ValueError, match="mode names"):
        JumpSystem(modes, modes=["one"])
    with pytest.raises(TypeError, match="switching"):
        JumpSystem(modes, np.eye(2))
    with pytest.raises(ValueError, match="2 states"):
        JumpSystem(modes, MarkovTransitions.from_dense(np.ones((1, 1, 1))))
    with pytest.raises(ValueError, match="not one of"):
        JumpSystem(modes, SOME, MarkovTransitions.from_dense(np.full((2, 2, 2), 0.5)))
    s = _system()
    parts = [target_point_abstraction(m, GRID) for m in s.systems]
    with pytest.raises(TypeError, match="JumpSystem"):
        jump_abstraction(modes[0], parts)
    with pytest.raises(TypeError, match="JumpSystem"):
        jump_target_abstraction(modes[0], GRID)
    with pytest.raises(ValueError, match="each of the 2"):
        jump_abstraction(s, parts[:1])
    with pytest.raises(ValueError, match="another system"):
        jump_abstraction(s, parts[::-1])
    other = ddma.RectangularPartition.uniform([-1, -1], [1, 1], [4, 5])
    with pytest.raises(ValueError, match="same cells"):
        jump_abstraction(s, [parts[0], target_point_abstraction(s.systems[1], other)])
    with pytest.raises(ValueError, match="product"):
        jump_abstraction(s, parts, product="sum")
    with pytest.raises(ValueError, match="alpha"):
        jump_target_abstraction(_system(n=50), GRID, alpha=2)
    with pytest.raises(ValueError, match="no meaning"):
        mode_blind_abstraction(s, GRID)
    w = ModeAndCell(GRID, 2)
    with pytest.raises(ValueError, match="booleans"):
        w.lift(np.ones(3, bool))
    with pytest.raises(ValueError, match="mode number"):
        w.abstract_state([0.5, 0, 0])
    with pytest.raises(ValueError, match="does not record"):
        ModeAndCell(GRID, 2, see_mode=False).lift(np.ones(GRID.n_cells, bool), modes=[0])


# ------------------------------------------------------------------ late review of PR 271
def test_a_part_for_another_input_set_is_refused():
    modes = _modes()
    wide = [replace(m, input_space=core.Box([-5, -5], [5, 5])) for m in modes]
    parts = [target_point_abstraction(m, GRID) for m in wide]
    with pytest.raises(ValueError, match="another input set"):
        jump_abstraction(JumpSystem(modes, SOME, KNOWN), parts)
    equal = [replace(m, input_space=core.Box([-0.6, -0.6], [0.6, 0.6])) for m in modes]
    parts = [target_point_abstraction(m, GRID) for m in equal]
    jump_abstraction(JumpSystem(modes, SOME, KNOWN), parts)


def test_an_input_set_that_misses_inputs_of_a_mode_is_refused():
    modes, Box = _modes(), core.Box
    s = JumpSystem(modes, SOME, KNOWN)
    parts = [target_point_abstraction(m, GRID) for m in modes]
    corners = [[b, x, y] for b in (0, 1) for x in (-0.6, 0.6) for y in (-0.6, 0.6)]
    numbers, U = core.FiniteSet([[0.0], [1.0]]), Box([-0.6, -0.6], [0.6, 0.6])
    for wrong in (
        Box([0, -0.1, -0.1], [1, 0.1, 0.1]),
        Box([0, -0.6, -0.6], [0, 0.6, 0.6]),  # one action only
        core.FiniteSet(corners),
        core.UnionSet([Box([0, -0.6, -0.6], [1, -0.5, 0.6]), Box([0, 0.5, -0.6], [1, 0.6, 0.6])]),
        core.ProductSet((core.FiniteSet([[0.0]]), U)),
        core.ProductSet((numbers, Box([-0.6, -0.6], [0.6, 0.5]))),
        core.ProductSet((numbers, Box([-0.6], [0.6]))),  # one input too few
        core.IndexSet(5),
    ):
        for bad in (
            JumpSystem(modes, SOME, KNOWN, input_space=wrong),
            replace(s, input_space=wrong),
        ):
            with pytest.raises(ValueError, match="not known to hold"):
                jump_abstraction(bad, parts)
            with pytest.raises(ValueError, match="not known to hold"):
                jump_target_abstraction(bad, GRID)
    with pytest.raises(ValueError, match="not known to hold"):
        mode_blind_abstraction(JumpSystem(modes, input_space=Box([0, -0.1, -0.1], [0, 1, 1])), GRID)
    for right in (
        None,
        Box([0, -0.6, -0.6], [1, 0.6, 0.6]),
        core.ProductSet((numbers, U)),
        core.ProductSet((Box([0], [1]), Box([-1, -1], [1, 1]))),
        core.ProductSet((numbers, Box([-0.6], [0.6]), Box([-1], [1]))),
        core.ProductSet((numbers, core.ProductSet((Box([-0.6], [0.6]), Box([-1], [1]))))),
        core.UnionSet([Box([b, -0.6, -0.6], [b, 0.6, 0.6]) for b in (0, 1)]),
    ):
        jump_abstraction(JumpSystem(modes, SOME, KNOWN, input_space=right), parts)
    jump_abstraction(replace(s, name="copy"), parts)


def test_lower_bounds_above_one_count_against_the_side_asked_for():
    t = np.full((3, 1, 3), 1 / 3 + 1e-10)  # the sum is above 1, within the tolerance
    stay = MarkovTransitions.from_dense(np.ones((1, 1, 1)))
    model = JumpTransitions(IntervalTransitions.from_dense(t, t), [stay] * 3)
    for V in ([0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.2, 0.5, 0.9]):
        assert np.all(model.mean(np.array(V)) <= np.mean(V) + 1e-15)
        assert np.all(model.mean(np.array(V), highest=True) >= np.mean(V) - 1e-15)


def test_modes_are_given_as_numbers():
    lift = ModeAndCell(GRID, 2).lift
    cells = np.ones(GRID.n_cells, bool)
    assert lift(cells, modes=[1]).sum() == GRID.n_cells
    assert lift(cells, modes=[]).sum() == 0
    for wrong in (np.array([True, False]), [-1], [2], [0.7]):
        with pytest.raises(ValueError, match="mode numbers"):
            lift(cells, modes=wrong)


def test_what_is_known_about_sets():
    from ddma.core.finite_model.random_modes import _equal_sets, _surely_holds
    from ddma.core.geometry.frames import Frame, FrameCell

    class Ball:
        dim = 2

        def contains(self, u):
            return True

    a, b, unit = Ball(), Ball(), core.Box([-1, -1], [1, 1])
    assert _equal_sets(core.UnionSet([a]), core.UnionSet([a]))
    assert not _equal_sets(core.UnionSet([a]), core.UnionSet([b]))
    assert not _equal_sets(core.ProductSet((a, unit)), core.ProductSet((b, unit)))
    # sets whose plain form does not say everything
    small = core.Box([0, 0], [1, 1])
    cells = [FrameCell(Frame.identity(2), unit, domain=d) for d in (unit, small)]
    assert not _equal_sets(*cells)
    # finitely many inputs are compared without the tolerance of ``contains``
    flat = core.Polytope([[1e-10], [-1.0]], [1e-10, 1.0])  # the interval [-1, 1]
    numbers = core.FiniteSet([[0.0]])
    assert not _surely_holds(core.ProductSet((numbers, flat)), 0, core.FiniteSet([[5.0]]))
    # this polytope reaches 2 in its first coordinate, but a linear program finds only 1
    long = core.Polytope([[1, 1e-10], [-1, 0], [0, 1], [0, -1]], [1, 1, 0, 1e10])
    assert not _surely_holds(core.Box([0, -1, -1e10], [1, 1.0001, 0]), 0, long)
    assert _surely_holds(core.ProductSet((numbers, long)), 0, long)
    ball = core.Zonotope([0, 0], [[1, 0], [0, 1]])
    assert _surely_holds(core.Box([0, -1.1, -1.1], [1, 1.1, 1.1]), 1, ball)
    assert not _surely_holds(core.Box([0, -0.9, -1.1], [1, 1.1, 1.1]), 1, ball)

    class Punctured(core.Box):
        def contains(self, u):
            return False

    assert not _surely_holds(Punctured([0, -2, -2], [1, 2, 2]), 0, unit)
    two = core.FiniteSet([[0.0, 0.0], [1.0, 1.0]])
    assert _surely_holds(core.ProductSet((numbers, unit)), 0, two)
    assert not _surely_holds(core.ProductSet((numbers, unit)), 1, two)
    assert not _surely_holds(core.Box([0, 0], [1, 1]), 0, two)


def test_a_hull_that_needs_a_missing_solver_is_not_decided(monkeypatch):
    from ddma.core.finite_model.random_modes import _surely_holds

    def missing(self):
        raise ImportError("SciPy is missing")

    cut = core.ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0])
    box = core.Box([0, -2, -2], [1, 2, 2])
    assert _surely_holds(box, 0, cut)
    monkeypatch.setattr(core.ConstrainedZonotope, "box_hull", missing)
    assert not _surely_holds(box, 0, cut)
