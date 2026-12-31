"""Conformant identification (Lützow, Kochenderfer and Althoff 2026; Lützow and Althoff 2026)."""

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from scipy.optimize import linprog  # noqa: E402

from ddma.core.bound.oracles import build_oracle_abstraction  # noqa: E402
from ddma.methods import conformant_identification as ci  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))

from conformance_systems import MODELS, draw_runs, nominal  # noqa: E402

RNG = np.random.default_rng


def linear_model():
    return ci.LinearModel([[0.9, 0.2], [0.0, 0.8]], [[0.0, 1.0], [1.0, 0.0]], [[1.0, 0.0]])


def linear_runs(rng, M=30, S=1, N=6, sx=(0.1, 0.05), su=(0.2, 0.02), centre=(0, 0, 0, 0)):
    model, c = linear_model(), np.asarray(centre, float)
    x0, u = rng.normal(size=(M, 2)), rng.normal(size=(M, N, 2))
    x = np.repeat(x0, S, 0) + c[:2] + rng.uniform(-1, 1, (M * S, 2)) * sx
    uu = np.repeat(u, S, 0) + c[2:] + rng.uniform(-1, 1, (M * S, N, 2)) * su
    xs, ys = [x], []
    for k in range(N):
        ys.append(model.output(x, uu[:, k]))
        x = model.step(x, uu[:, k])
        xs.append(x)
    return model, ci.Runs(
        u, np.stack(ys, 1).reshape(M, S, N, 1), x0, np.stack(xs, 1).reshape(M, S, N + 1, 2)
    )


def in_zonotope(d, G):
    """Independent membership test: is there beta with |beta| <= 1 and G beta = d (to 1e-7)?"""
    p, q = G.shape
    res = linprog(
        np.r_[np.zeros(q), np.ones(2 * p)],
        A_eq=np.hstack([G, np.eye(p), -np.eye(p)]), b_eq=d,
        bounds=[(-1, 1)] * q + [(0, None)] * (2 * p),
    )  # fmt: skip
    return res.fun <= 1e-7


# ---------------------------------------------------------------------- the linear program


@pytest.mark.parametrize("relation", ci.RELATIONS)
@pytest.mark.parametrize("S", [1, 4])
def test_identified_model_conforms_and_is_not_larger_than_the_truth(relation, S):
    model, runs = linear_runs(RNG(0), S=S, sx=(0, 0) if relation == "simulation" else (0.1, 0.05))
    got = ci.identify(model, runs, relation)
    assert got.conforms(runs).all()
    # the true sets conform too, so the smallest cost is at most theirs
    truth = np.array([0.0 if relation == "simulation" else v for v in (0.1, 0.05)] + [0.2, 0.02])
    cost = ci.width_cost(ci.linearise(model, runs.x0, runs.u))
    assert got.cost <= cost @ truth + 1e-9
    assert np.all(got.scales >= 0)
    # nothing smaller conforms: shrunk by one per cent some run is lost
    assert not got.scaled(0.99).conforms(runs).all()
    assert got.n_decision == (2 if relation == "simulation" else 4)


def test_containment_agrees_with_an_independent_membership_test():
    model, runs = linear_runs(RNG(1), M=8, S=3)
    got = ci.identify(model, runs[:4], "reachset")
    sets = got.output_sets(runs.x0, runs.u)
    want = [
        all(
            in_zonotope(runs.y[m, s, k] - sets[m][k].center, sets[m][k].generators)
            for s in range(3)
            for k in range(6)
        )
        for m in range(8)
    ]
    assert got.conforms(runs).tolist() == want
    assert all(want[:4])


@pytest.mark.parametrize("seed", range(5))
def test_facets_and_factors_give_the_same_program(seed):
    """Lemmas 3 and 4 of the TAC paper describe the same constraints (two outputs)."""
    rng = RNG(seed)
    n, q, nf = 12, 7, 4
    con = ci.Conditions(
        rng.normal(size=(n, 2)), rng.integers(0, 3, n), np.arange(n), rng.normal(size=(3, 2, q)),
        rng.normal(size=(3, 2, 2)), np.array([0, 1, 2, 3, 0, 1, 2]), nf, n,
    )  # fmt: skip
    cost = rng.uniform(0.5, 2, nf)
    a, b = np.full(nf, 0.0) + cost, np.full(2, 0.01)
    H, W, h = ci._facets(con)
    s1, c1 = ci._solve_facets(a, b, np.zeros(2), H, W, h)
    s2, c2 = ci._solve_factors(a, b, np.zeros(2), con)
    assert a @ s1 + b @ np.abs(c1) == pytest.approx(a @ s2 + b @ np.abs(c2), rel=1e-6)
    s = rng.uniform(0, 1, nf)
    s[seed % nf] = 0.0
    d = con.d - np.einsum("npc,c->np", con.Q[con.block], c1)
    lp = [ci._gauge_lp(con.G[b] * s[con.factor], v) for b, v in zip(con.block, d)]
    assert ci.gauges(con, s, c1) == pytest.approx(lp, rel=1e-6)


@pytest.mark.parametrize("relation", ["reachset", "trace"])
@pytest.mark.parametrize("size", [1e-3, 1e-8, 1e-12])
@pytest.mark.parametrize("offset", [0.0, 1e6])
def test_outputs_of_very_different_sizes(relation, size, offset):
    """Maths review of R-0153: one tolerance for all outputs gave the small output a scale 0."""
    rng, true = RNG(0), np.array([1.0, size])
    zero = np.zeros((1, 1))
    model = ci.LinearModel(zero, np.zeros((1, 2)), np.zeros((2, 1)), np.eye(2))
    y = (offset + rng.uniform(-1, 1, (100, 3, 2))) * true
    runs = ci.Runs(np.zeros((100, 3, 2)), y, np.zeros((100, 1)))
    got = ci.identify(model, runs, relation, np.zeros((1, 0)), centre=offset > 0)
    half = (y.max(axis=(0, 1)) - y.min(axis=(0, 1))) / 2 if offset else np.abs(y).max(axis=(0, 1))
    assert got.conforms(runs).all()
    if size < 1e-10:  # its share of the cost is below the tolerance: large enough, maybe not least
        assert np.all(got.scales_u >= half * (1 - 1e-6))
        return
    assert got.scales_u / true == pytest.approx(half / true, rel=1e-6)
    assert not got.scaled(0.999).conforms(runs).all()


def test_result_does_not_depend_on_the_order_of_the_runs():
    """Many scales of the quadrotor cost the same; the tie must be broken the same way."""
    rng = RNG(3)
    for seed in range(4):
        runs = draw_runs("quadrotor", 40, RNG([8, seed]))
        cost_runs = nominal("quadrotor", 5, 10, RNG(9))
        model = MODELS["quadrotor"][0]
        a = ci.identify(model, runs, "trace", cost_runs=cost_runs).scales
        b = ci.identify(model, runs[rng.permutation(40)], "trace", cost_runs=cost_runs).scales
        assert a == pytest.approx(b, abs=1e-7 * a.max())


def test_parallel_and_missing_generators():
    """All generators on one line: only the axes see a point further out on that line; a point
    off the line has no scale at all."""
    G = np.array([[[1.0, 2.0], [1.0, 2.0]]])
    on = ci.Conditions(
        np.array([[3.0, 3.0], [-6.0, -6.0]]), np.zeros(2, int), np.arange(2), G,
        np.zeros((1, 2, 1)), np.array([0, 1]), 2, 2,
    )  # fmt: skip
    s, _ = ci.smallest_scales(on, [1.0, 10.0])
    assert s == pytest.approx([6.0, 0.0], abs=1e-9)
    assert ci.gauges(on, s) == pytest.approx([0.5, 1.0])
    off = ci.replace(on, d=np.array([[3.0, 3.0], [1.0, 0.0]]))
    assert ci.gauges(off, s) == pytest.approx([0.5, np.inf])
    with pytest.raises(ValueError, match="add generators"):
        ci.smallest_scales(off, [1.0, 1.0])


def test_centre_is_found_and_only_for_linear_models():
    c = (0.0, 0.0, 0.5, -0.3)
    model, runs = linear_runs(RNG(2), M=60, S=5, sx=(0, 0), centre=c)
    free = ci.identify(model, runs, "reachset", centre=True)
    assert free.conforms(runs).all()
    assert free.n_decision == 8
    assert free.cost < 0.5 * ci.identify(model, runs, "reachset").cost
    step = ci.identify(model, runs, "simulation", centre=True)
    assert step.centre_u == pytest.approx([0.5, -0.3], abs=0.02)
    assert step.scales_u == pytest.approx([0.2, 0.02], rel=0.05)
    assert not step.centre_x.any()
    with pytest.raises(ValueError, match="linear"):
        ci.identify(MODELS["pendulum"][0], draw_runs("pendulum", 5, RNG(0)), centre=True)


def test_relations_are_ordered():
    """Simulation implies trace implies reachset conformance of the same sets."""
    model, runs = linear_runs(RNG(3), sx=(0, 0))
    sim = ci.identify(model, runs, "simulation")
    trace = ci.identify(model, runs, "trace")
    assert sim.conforms(runs, "trace").all() and sim.conforms(runs, "reachset").all()
    assert trace.conforms(runs, "reachset").all()
    assert not trace.conforms(runs, "simulation").all()
    reach = ci.identify(model, runs, "reachset")
    assert reach.cost <= trace.cost + 1e-9 and trace.cost <= sim.cost + 1e-9
    assert not reach.conforms(runs, "trace").all()


def test_zero_deviation_and_bad_input():
    model, runs = linear_runs(RNG(4), sx=(0, 0), su=(0, 0))
    got = ci.identify(model, runs, "trace")
    assert got.scales == pytest.approx(np.zeros(4), abs=1e-12)
    with pytest.raises(ValueError, match="relation"):
        ci.identify(model, runs, "bisimulation")
    with pytest.raises(ValueError, match="states"):
        ci.identify(model, ci.Runs(runs.u, runs.y, runs.x0), "simulation")
    with pytest.raises(ValueError, match="shape"):
        ci.Runs(runs.u, runs.y[:, :, :-1], runs.x0)
    with pytest.raises(ValueError, match="rows"):
        ci.identify(model, runs, Gu=np.eye(3))
    with pytest.raises(ValueError, match="fit together"):
        ci.LinearModel(np.eye(2), np.eye(3), np.eye(2))


# --------------------------------------------------------------------------------- guarantees


def test_bounds_for_new_runs():
    model, runs = linear_runs(RNG(5), M=500)
    got = ci.identify(model, runs, "reachset")
    assert got.expected_coverage() == pytest.approx(1 - 4 / 501)
    g = got.guarantee(1e-6)
    from ddma.methods.scenario_growth import binomial_tail

    zeta = got.violation(1e-6)
    assert binomial_tail(500, zeta, 4) == pytest.approx(1e-6, rel=1e-3)
    assert g.claim.probability == pytest.approx(1 - zeta) and g.confidence == 1 - 1e-6
    assert g.claim.to_dict()["relation"] == "reachset"
    assert {a.name for a in g.assumptions} == {"iid_runs", "chosen_without_the_runs"}
    _, new = linear_runs(RNG(6), M=2000)
    assert got.conforms(new).mean() >= 1 - zeta


def test_no_bound_when_the_cost_saw_the_runs():
    runs, rng = draw_runs("pendulum", 20, RNG(0)), RNG(1)
    pendulum = MODELS["pendulum"][0]
    seen = ci.identify(pendulum, runs, "reachset")
    with pytest.raises(ValueError, match="cost_runs"):
        seen.guarantee()
    fresh = ci.identify(pendulum, runs, "reachset", cost_runs=nominal("pendulum", 10, 10, rng))
    assert "linearisation_errors_paid" in {a.name for a in fresh.guarantee().assumptions}
    with pytest.raises(ValueError):
        fresh.scaled(1.1).guarantee()


def test_sizes_of_the_split():
    assert [ci.calibration_size(200, d) for d in (5, 3, 16, 10)] == [40, 66, 12, 20]


# ------------------------------------------------------------------------- nonlinear models


@pytest.mark.parametrize("system", ["pendulum", "quadrotor"])
def test_models_of_the_paper_have_right_derivatives(system):
    model, rng = MODELS[system][0], RNG(0)
    n, m, p = model.dims
    x0, u = nominal(system, 4, 1, rng)
    z = np.hstack([x0, u[:, 0]]) + rng.normal(0, 0.1, (4, n + m))

    def step(z):
        return np.hstack([model.step(z[:, :n], z[:, n:]), model.output(z[:, :n], z[:, n:])])

    def jac(z):
        A, B, C, D = model.jacobians(z[:, :n], z[:, n:])
        return np.concatenate([np.concatenate([A, B], 2), np.concatenate([C, D], 2)], 1)

    h = 1e-6 * np.eye(n + m)
    assert np.stack([(step(z + e) - step(z - e)) / 2e-6 for e in h], 2) == pytest.approx(
        jac(z), abs=1e-7
    )
    lo, hi = model.hessian_bounds(z - 0.3, z + 0.3)
    for _ in range(20):
        v = z + rng.uniform(-0.3, 0.3, z.shape)
        H = np.stack([(jac(v + e) - jac(v - e)) / 2e-6 for e in h], 3)
        assert np.all(H >= lo - 1e-6) and np.all(H <= hi + 1e-6)


@pytest.mark.parametrize("system", ["pendulum", "quadrotor"])
def test_errors_make_the_nonlinear_model_conform(system):
    """Thm. 2: the witness is a run of the nonlinear model with admissible deviations and model
    errors, and it has the recorded outputs."""
    model = MODELS[system][0]
    runs = draw_runs(system, 25, RNG(3), scale=4.0)
    got = ci.identify(model, runs, "trace")
    E = ci.error_bounds(got, runs.x0, runs.u)
    largest = 0.0
    for m in range(6):
        w = ci.witness(got, runs, m)
        tol = 1e-6 * (1 + got.scales.max())
        assert np.all(np.abs(w["x"][0] - runs.x0[m]) <= got.scales_x + tol)
        assert np.all(np.abs(w["u"] - runs.u[m]) <= got.scales_u + tol)
        assert np.all((w["e_x"] >= E.x_lo[m] - 1e-9) & (w["e_x"] <= E.x_hi[m] + 1e-9))
        assert np.all((w["e_y"] >= E.y_lo[m] - 1e-9) & (w["e_y"] <= E.y_hi[m] + 1e-9))
        assert model.step(w["x"][:-1], w["u"]) + w["e_x"] == pytest.approx(w["x"][1:], abs=1e-12)
        y = model.output(w["x"][:-1], w["u"]) + w["e_y"]
        assert y == pytest.approx(runs.y[m, 0], abs=1e-6)
        largest = max(largest, np.abs(w["e_x"]).max())
    assert largest > 1e-6  # the errors matter here


def test_radius_contains_simulated_outputs():
    model, rng = MODELS["quadrotor"][0], RNG(4)
    runs = draw_runs("quadrotor", 20, rng, scale=3.0)
    got = ci.identify(model, runs, "trace")
    E = ci.error_bounds(got, runs.x0, runs.u)
    centre = ci.linearise(model, runs.x0, runs.u).reference
    for _ in range(50):
        x = runs.x0 + rng.choice([-1, 1], (20, 6)) * got.scales_x
        for k in range(10):
            u = runs.u[:, k] + rng.choice([-1, 1], (20, 10)) * got.scales_u
            pick = rng.random((20, 1)) < 0.5
            y = model.output(x, u) + np.where(pick, E.y_lo[:, k], E.y_hi[:, k])
            assert np.all(np.abs(y - centre[:, k]) <= E.radius[:, k] + 1e-12)
            x = model.step(x, u) + np.where(pick, E.x_lo[:, k], E.x_hi[:, k])


def test_diverging_errors_are_refused():
    def f(x, u):
        return x + 5 * x**2 + u

    def derivatives(x, u):
        one = np.ones((len(x), 1, 1))
        return one + 10 * x[:, :, None], one, one, 0 * one

    def hessian(lo, hi):
        H = np.zeros((len(lo), 2, 2, 2))
        H[:, 0, 0, 0] = 10.0
        return H, H

    model = ci.SmoothModel(f, lambda x, u: x, derivatives, 1, 1, 1, hessian)
    u = np.zeros((1, 12, 1))
    got = ci.identify(model, ci.Runs(u, u + 1.0, np.zeros((1, 1))), "reachset")
    with pytest.raises(OverflowError):
        ci.error_bounds(got, np.zeros((1, 1)), u)
    with pytest.raises(ValueError, match="hessian"):
        ci.error_bounds(ci.identify(*linear_runs(RNG(0))), np.zeros((1, 2)), np.zeros((1, 2, 2)))


# --------------------------------------------------------------------- input-output models


def test_arx_form_has_the_reachable_sets_of_its_recursion():
    """Generators of an ARX model against finite differences of the recursion."""
    rng = RNG(5)
    A, B = 0.3 * rng.normal(size=(2, 2, 2)), rng.normal(size=(3, 2, 1))
    model = ci.InputOutputModel.arx(A, B)
    y0, u = rng.normal(size=(1, 2, 2)), rng.normal(size=(1, 7, 1))
    lin = ci.linearise(model, None, u, y0=y0)
    for k in range(7):
        v = u.copy()
        v[0, k] += 1.0
        change = ci.linearise(model, None, v, y0=y0).reference - lin.reference
        assert change[0] == pytest.approx(lin.generators[0, :, :, k])
    moved = ci.linearise(model, None, u, y0=y0, centre=[0.7])
    assert moved.reference[0] - lin.reference[0] == pytest.approx(lin.shifts[0, :, :, 0] * 0.7)


def test_arx_identification_with_several_executions():
    rng = RNG(6)
    model = ci.InputOutputModel.arx([[[0.5]], [[0.2]]], [[[1.0]], [[0.4]], [[0.0]]])
    u, noise = rng.normal(size=(10, 8, 1)), rng.uniform(-0.1, 0.1, (10, 3, 8, 1))
    y = np.zeros((10, 3, 8, 1))
    y[:, :, :2] = rng.normal(size=(10, 3, 2, 1))
    for k in range(2, 8):
        v = u[:, None] + noise
        y[:, :, k] = 0.5 * y[:, :, k - 1] + 0.2 * y[:, :, k - 2] + v[:, :, k] + 0.4 * v[:, :, k - 1]
    runs = ci.Runs(u, y)
    got = ci.identify(model, runs, "trace")
    assert got.conforms(runs).all()
    assert 0.05 < got.scales_u[0] <= 0.1 + 1e-9
    with pytest.raises(ValueError, match="state-space"):
        ci.identify(model, runs, "simulation")


@pytest.mark.parametrize("loss", ["max", "squares"])
def test_fit_parameters_finds_the_model(loss):
    def family(p):
        return ci.LinearModel([[p[0], 0.1], [0.0, 0.9]], [[0.0], [p[1]]], [[1.0, 0.0]])

    rng = RNG(7)
    x0, u = rng.normal(size=(20, 2)), rng.normal(size=(20, 10, 1))
    true = family([0.8, 1.5])
    x, ys = np.repeat(x0, 4, 0), []
    for k in range(10):
        v = np.repeat(u[:, k], 4, 0) + 0.3 + rng.uniform(-0.05, 0.05, (80, 1))
        ys.append(true.output(x, v))
        x = true.step(x, v)
    runs = ci.Runs(u, np.stack(ys, 1).reshape(20, 4, 10, 1), x0)
    p = ci.fit_parameters(
        lambda p: family(p[:2]), [0.0, 0.1, 0.0], runs, loss, lambda p: [0, 0, p[2]]
    )
    assert p == pytest.approx([0.8, 1.5, 0.3], abs=0.02)
    # the cost of the largest errors is a lower bound on the identified cost (Prop. 1)
    moved = ci.Runs(runs.u + p[2], runs.y, runs.x0)
    got = ci.identify(family(p[:2]), moved)
    e = runs.y - ci.linearise(family(p[:2]), x0, moved.u).reference[:, None]
    assert np.abs(e).max(axis=1).sum() <= got.cost + 1e-9


# ----------------------------------------------------------------------------- one step


def transitions(rng, M):
    A, B = np.array([[0.9, 0.1], [0.0, 0.7]]), np.array([[0.0], [0.5]])
    X, U = rng.uniform(-1, 1, (M, 2)), rng.uniform(-1, 1, (M, 1))
    W = np.array([0.1, 0.02]) + rng.uniform(-1, 1, (M, 2)) * [0.03, 0.05]
    return X, U, X @ A.T + U @ B.T + W


def test_step_oracle_from_transitions():
    oracle = ci.identify_step(*transitions(RNG(8), 400))
    assert oracle.A == pytest.approx(np.array([[0.9, 0.1], [0.0, 0.7]]), abs=0.01)
    s = oracle.identified.scales_u
    assert np.all(s <= [0.03, 0.05]) and np.all(s >= 0.9 * np.array([0.03, 0.05]))
    X, U, Xn = transitions(RNG(8), 400)
    lo, hi = oracle.box_image(X, X, U)
    assert np.all((Xn >= lo - 1e-12) & (Xn <= hi + 1e-12))
    # d = n (n + m + 2) numbers were chosen
    assert oracle.identified.n_decision == 10
    zeta = oracle.identified.violation(0.01)
    X, U, Xn = transitions(RNG(9), 5000)
    lo, hi = oracle.box_image(X, X, U)
    assert np.mean(np.any((Xn < lo) | (Xn > hi), axis=1)) <= zeta
    names = {a.name for a in oracle.identified.guarantee().assumptions}
    assert names == {"iid_runs", "unique_solution"}
    a = oracle.assumption()
    assert not a.certified and a.violation == zeta and a.confidence == 0.99
    with pytest.raises(ValueError, match="determine"):
        ci.identify_step(np.zeros((20, 2)), U[:20], Xn[:20])


def test_step_oracle_builds_an_abstraction():
    from ddma.core import Box

    oracle = ci.identify_step(*transitions(RNG(10), 300))
    abst = build_oracle_abstraction(oracle, Box([-1, -1], [1, 1]), [[-1.0], [0.0], [1.0]], [8, 8])
    assert abst.n_states == 64 and abst.n_transitions() > 0


def test_exact_transitions_give_an_empty_disturbance():
    X, U, _ = transitions(RNG(11), 50)
    oracle = ci.identify_step(X, U, X @ np.diag([0.5, 0.6]) + U + 1.0)
    assert np.all(oracle.identified.scales_u < 1e-12)
    assert oracle.a == pytest.approx([1.0, 1.0])


# --------------------------------------------------------------------- code review of PR 301


def test_verdict_does_not_depend_on_the_other_runs():
    model, runs = linear_runs(RNG(12), M=40)
    y = runs.y[:2].copy()
    y[0, 0, 2] += 5.0
    y[1] += 1e10
    bad = ci.Runs(runs.u[:2], y, runs.x0[:2])
    for relation in ("reachset", "trace"):
        got = ci.identify(model, runs, relation)
        assert got.conforms(bad).tolist() == [False, False]
        assert got.conforms(bad[[0]]).tolist() == [False]


def test_many_new_runs_against_another_relation():
    """One large program for all runs was sometimes not solved at all."""
    rng = RNG(13)
    got = ci.identify(MODELS["pendulum"][0], draw_runs("pendulum", 100, rng), "reachset")
    for _ in range(5):
        assert got.conforms(draw_runs("pendulum", 60, rng), "trace").mean() < 0.2


@pytest.mark.parametrize("growth", [6.0, 8.0, 10.0])
@pytest.mark.parametrize("relation", ["reachset", "trace"])
def test_fast_growing_models(growth, relation):
    rng = RNG(14)
    model = ci.LinearModel([[growth]], [[1.0, 0.0]], [[1.0]], [[0.0, 1.0]])
    noise, x, ys = rng.uniform(-1, 1, (100, 12, 2)), np.zeros((100, 1)), []
    for k in range(12):
        ys.append(model.output(x, noise[:, k]))
        x = model.step(x, noise[:, k])
    runs = ci.Runs(np.zeros_like(noise), np.stack(ys, 1), np.zeros((100, 1)))
    got = ci.identify(model, runs, relation, np.zeros((1, 0)))
    assert got.conforms(runs).all()
    cost = ci.width_cost(ci.linearise(model, runs.x0, runs.u, np.zeros((1, 0))))
    assert 0.8 * cost.sum() < got.cost <= cost.sum()


def test_witness_of_the_nominal_run():
    model, runs = linear_runs(RNG(15), M=10)
    got = ci.identify(model, runs, "trace")
    y = ci.linearise(model, runs.x0, runs.u).reference
    w = ci.witness(got, ci.Runs(runs.u, y, runs.x0), 3)
    assert w["y"] == pytest.approx(y[3]) and w["u"] == pytest.approx(runs.u[3])


def test_more_refused_input():
    model, runs = linear_runs(RNG(16), M=10)
    with pytest.raises(ValueError, match="tie"):
        ci.identify(model, runs, tie=0)
    X = np.zeros((50, 1))
    with pytest.raises(ValueError, match="one row per transition"):
        ci.identify_step(X, np.zeros(100), X)


def test_linear_input_output_model_with_derivatives_per_row():
    def derivatives(Y, U):
        return np.full((len(Y), 1, 1, 1), 0.5), np.ones((len(Y), 2, 1, 1)) * [[[1.0]], [[0.0]]]

    model = ci.InputOutputModel(
        lambda Y, U: 0.5 * Y[:, 0] + U[:, 0], derivatives, 1, 1, 1, linear=True
    )
    arx = ci.InputOutputModel.arx([[[0.5]]], [[[1.0]], [[0.0]]])
    runs = ci.Runs(np.zeros((5, 4, 1)), RNG(17).normal(size=(5, 4, 1)))
    assert ci.identify(model, runs).scales == pytest.approx(ci.identify(arx, runs).scales)


# ------------------------------------------------------------ check of the repairs of PR 301


def by_hand(rng, A, B, C, D, half, M=30, N=8):
    """Runs from plain matrix products, one run after the other: other rounding than ddma's."""
    A, B, C, D = (np.asarray(V, float) for V in (A, B, C, D))
    x0 = rng.uniform(4, 6, (M, 2))
    X, Y = np.zeros((M, N + 1, 2)), np.zeros((M, N, len(C)))
    for m in range(M):
        x = x0[m].copy()
        X[m, 0] = x
        for k in range(N):
            w = rng.uniform(-1, 1, B.shape[1]) * half
            Y[m, k] = [sum(c * v for c, v in zip(row, x)) for row in C] + D @ w
            x = np.array([sum(c * v for c, v in zip(row, x)) for row in A]) + B @ w
            X[m, k + 1] = x
    return ci.LinearModel(A, B, C, D), ci.Runs(np.zeros((M, N, B.shape[1])), Y, x0, X)


@pytest.mark.parametrize("relation", ci.RELATIONS)
def test_rounding_of_exactly_known_outputs(relation):
    if relation == "simulation":
        model = [[1, 0.1], [0, 1]], [[0, 0], [0.1, 0]], [[1, 0]], [[0, 1]]
    else:
        model = [[0.9, 0.2], [-0.1, 0.8]], np.eye(2), [[0.3, 0.7], [1, -0.4]], np.zeros((2, 2))
    for seed in range(5):
        system, runs = by_hand(RNG(seed), *model, [0.1, 0.02])
        got = ci.identify(system, runs, relation, np.zeros((2, 0)))
        assert got.conforms(runs).all()
        assert np.all(got.scales_u <= np.array([0.1, 0.02]) * (1 + 1e-6))


@pytest.mark.parametrize("size", [1e-3, 1.0, 1e5, 1e7])
def test_centre_does_not_depend_on_the_unit_of_the_template(size):
    y = 5 + RNG(18).uniform(-1, 1, (50, 1, 1))
    model = ci.LinearModel([[0.0]], [[0.0]], [[0.0]], [[1.0]])
    runs = ci.Runs(np.zeros((50, 1, 1)), y, np.zeros((50, 1)))
    got = ci.identify(model, runs, "reachset", np.zeros((1, 0)), [[size]], centre=True)
    assert got.scales_u[0] * size == pytest.approx(np.ptp(y) / 2)


def test_uniqueness_is_an_assumption_when_costs_are_too_different():
    rng = RNG(19)
    for size, sure in ((1e-2, True), (1e-6, False)):
        D = np.array([[1, 0, 0, 0], [0, size, size, 0.6 * size]])
        model = ci.LinearModel([[0.0]], np.zeros((1, 4)), np.zeros((2, 1)), D)
        noise = rng.uniform(-1, 1, (40, 3, 4))
        runs = ci.Runs(np.zeros_like(noise), noise @ D.T, np.zeros((40, 1)))
        got = ci.identify(model, runs, "trace", np.zeros((1, 0)))
        names = {a.name for a in got.guarantee().assumptions}
        assert ("unique_solution" not in names) == sure == got.unique
    assert ci.identify(MODELS["quadrotor"][0], draw_runs("quadrotor", 20, rng), "trace").unique


@pytest.mark.parametrize("growth", [1.0, 6.0, 10.0])
def test_witness_of_growing_models_and_small_outputs(growth):
    rng, size = RNG(20), np.array([1.0, 1e-10])
    model = ci.LinearModel([[growth]], [[1.0, 0.0]], [[1.0], [0.0]], [[0.0, 0.0], [0.0, 1e-10]])
    noise, x, ys = rng.uniform(-1, 1, (30, 12, 2)), np.zeros((30, 1)), []
    for k in range(12):
        ys.append(model.output(x, noise[:, k]))
        x = model.step(x, noise[:, k])
    runs = ci.Runs(np.zeros_like(noise), np.stack(ys, 1), np.zeros((30, 1)))
    got = ci.identify(model, runs, "trace", np.zeros((1, 0)))
    assert got.conforms(runs).all()
    for m in range(30):
        gap = np.abs(ci.witness(got, runs, m)["y"] - runs.y[m, 0])
        reach = np.maximum(growth ** np.arange(12.0), 1)[:, None] * size
        assert np.all(gap <= 1e-7 * 12 * reach)


@pytest.mark.parametrize("offset", [0.0, 1e4, 1e7])
def test_step_with_an_offset(offset):
    rng = RNG(21)
    x, u = offset + rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200)
    xn = 0.5 * x + u + rng.uniform(-0.1, 0.1, 200)
    oracle = ci.identify_step(x, u, xn)
    assert oracle.A[0, 0] == pytest.approx(0.5, abs=0.01)
    assert 0.09 < oracle.identified.scales_u[0] <= 0.1 + 1e-6


def test_uniqueness_with_centres_zero_costs_and_small_ties():
    rng = RNG(22)

    def static(D, y, full=False, **kw):
        q = len(D[0])
        model = ci.LinearModel([[0.0]], np.zeros((1, q)), np.zeros((2, 1)), D)
        runs = ci.Runs(np.zeros((len(y), 1, q)), y[:, None], np.zeros((len(y), 1)))
        got = ci.identify(model, runs, "trace", np.zeros((1, 0)), **kw)
        return got if full else got.unique

    e, twice = rng.uniform(-1, 1, (50, 2)), [[1, 0, 0], [0, 1, 1]]
    assert static(twice, e + [0, 1], centre=True)
    # the two equal inputs share a tiny output: not certain, or the cheaper one alone
    best = np.argmax(static(twice, e + [0, 1], full=True, centre=True).scales_u[1:])
    for _ in range(10):
        small = rng.uniform(-1, 1, (50, 2)) * [1, 1e-7] + [0, 1]
        got = static(twice, small, full=True, centre=True)
        assert not got.unique or got.scales_u[2 - best] < 1e-3 * got.scales_u[1 + best]
    assert static([[1, 1, 0], [0, 0, 1]], e)
    assert not static([[1, 1, 0], [0, 0, 1]], e, tie=1e-10)
    many = np.zeros((2, 13))  # twelve equal generators
    many[0, 12] = many[1, :12] = 1
    assert static(many, e)
    assert not static(many, e * [1, 1e-5])
    # a state that no output sees, in simulation conformance
    for size, sure in ((1.0, True), (1e-7, False)):
        w, x = rng.uniform(-1, 1, (50, 4, 2)) * [1, size], np.zeros((50, 5, 2))
        for k in range(4):
            x[:, k + 1] = 0.5 * x[:, k] + w[:, k]
        model = ci.LinearModel(0.5 * np.eye(2), twice, [[1, 0]], np.zeros((1, 3)))
        runs = ci.Runs(np.zeros((50, 4, 3)), x[:, :4, :1], x[:, 0], x)
        assert ci.identify(model, runs, "simulation", np.zeros((2, 0))).unique == sure


@pytest.mark.parametrize("offset", [0.0, 300.0, 1e4, 1e6])
def test_step_refuses_inputs_that_follow_the_state(offset):
    rng = RNG(23)
    for _ in range(10):
        X = offset + rng.uniform(-1, 1, (200, 2))
        U = X @ rng.uniform(-1, 1, (2, 1))
        with pytest.raises(ValueError, match="do not determine"):
            ci.identify_step(X, U, 0.5 * X + U + 0.01 * rng.uniform(-1, 1, (200, 2)))


@pytest.mark.parametrize("value", [0.0, 0.1, 0.3, 100.1])
def test_step_refuses_a_constant_input(value):
    for seed in range(20):
        X = RNG(seed).uniform(-1, 1, (50, 2))
        with pytest.raises(ValueError, match="do not determine"):
            ci.identify_step(X, np.full((50, 1), value), 0.5 * X)


# ----------------------------------------------------- repairs after the late review of PR 301


def shared_input(ratio, seed, m=5):
    """y1 = w_i + w_k, y2 = w_j + w_k and an unrelated third output of size ``ratio``. The costs of
    (s_i, s_j) and of s_k differ only by the small additions."""
    i, j, k, other = 1, 3, 0, 2
    D = np.zeros((3, m))
    D[0, [i, k]] = D[1, [j, k]] = D[2, other] = 1
    rng = RNG(seed)
    z, e, y3 = rng.uniform(-1, 1, 100), rng.uniform(-0.1, 0.1, (100, 2)), rng.uniform(-1, 1, 100)
    y = np.c_[z + e[:, 0], z + e[:, 1], ratio * y3][:, None]
    model = ci.LinearModel([[0.0]], np.zeros((1, m)), np.zeros((3, 1)), D)
    runs = ci.Runs(np.zeros((100, 1, m)), y, np.zeros((100, 1)))
    return ci.identify(model, runs, "trace", np.zeros((1, 0)))


def test_uniqueness_sees_combinations_of_scales():
    for seed in range(3):
        right, wrong = shared_input(1, seed), shared_input(3000, seed)
        assert right.unique and right.scales_u[0] == pytest.approx(0, abs=1e-6)
        # here the solver takes the two costs for equal, so the guarantee must say so
        assert not wrong.unique
        assert "unique_solution" in {a.name for a in wrong.guarantee().assumptions}


@pytest.mark.parametrize("gain", [1.0, 1e2, 1e4])
def test_witness_is_as_exact_as_the_recorded_deviations(gain):
    # large sets that cancel in the third output
    rng = RNG(30)
    w, v = rng.uniform(-1, 1, 10), rng.uniform(-1e-3, 1e-3, 10)
    D = [[1, 0, 0], [0, 1, 0], [gain, gain, 1.0]]
    model = ci.LinearModel([[0.0]], np.zeros((1, 3)), np.zeros((3, 1)), D)
    runs = ci.Runs(np.zeros((10, 1, 3)), np.c_[w, -w, v][:, None], np.zeros((10, 1)))
    got = ci.identify(model, runs, "trace", np.zeros((1, 0)))
    for m in range(10):
        gap = np.abs(ci.witness(got, runs, m)["y"][0] - runs.y[m, 0, 0])
        # the third output is a difference of terms gain * |w|, whose last bits cannot be better
        last_bits = 4 * np.finfo(float).eps * np.array([1, 1, gain]) * np.abs(w[m])
        assert np.all(gap <= 1e-8 * np.abs(runs.y[m, 0, 0]) + last_bits)


def test_witness_needs_a_state_space_model():
    rng = RNG(31)
    model = ci.InputOutputModel.arx(np.array([[[0.5]]]), np.array([[[1.0]], [[0.0]]]))
    runs = ci.Runs(rng.normal(size=(5, 4, 1)), rng.normal(size=(5, 4, 1)))
    with pytest.raises(ValueError, match="state-space"):
        ci.witness(ci.identify(model, runs, "trace"), runs)


def test_centres_from_a_single_run():
    # the centres explain some outputs exactly; what is left there is rounding
    for seed in range(30):
        rng = RNG(seed)
        B = np.hstack([rng.normal(size=(2, 3)), np.zeros((2, 2))])
        D = np.hstack([np.zeros((2, 3)), np.eye(2)])
        model = ci.LinearModel(0.5 * rng.normal(size=(2, 2)), B, rng.normal(size=(2, 2)), D)
        x0, u, x, y = rng.normal(size=(1, 2)), rng.normal(size=(1, 4, 5)), None, []
        for k in range(4):
            x = x0 if x is None else x
            real = u[:, k] + rng.uniform(-0.1, 0.1, (1, 5))
            y.append(model.output(x, real))
            x = model.step(x, real)
        runs = ci.Runs(u, np.stack(y, 1), x0)
        assert ci.identify(model, runs, "trace", centre=True).conforms(runs).all()


@pytest.mark.parametrize("size", [1e3, 1e5, 1e6])
def test_rounding_of_states_that_cancel(size):
    # x1+ = 0.1 x2 - 0.3 x3 is small, its terms are not; the runs are exact up to rounding
    rng = RNG(1)
    A = np.array([[0, 0.1, -0.3], [0, 0.7, 0], [0, 0, 0.7]])
    x2 = 3 * size * (1 + rng.random(30))
    # outputs of at least 1: rounding is accepted up to 1e-9 of the largest output of a run
    x0 = np.c_[1 + rng.random(30), x2, x2 / 3 + rng.normal(size=30)]
    y = np.zeros((30, 3, 1))
    for m in range(30):
        x = x0[m].copy()
        for k in range(3):
            y[m, k, 0] = x[0]
            x = np.array([sum((A[i, j] * x[j] for j in (2, 1, 0)), 0.0) for i in range(3)])
    model = ci.LinearModel(A, np.zeros((3, 1)), [[1.0, 0, 0]])
    got = ci.identify(model, ci.Runs(np.zeros((30, 3, 1)), y, x0), Gx=np.zeros((3, 0)))
    assert got.scales == pytest.approx([0.0])


def test_uniqueness_sees_equal_inputs_next_to_a_large_output():
    D = np.zeros((3, 4))
    D[0, [1, 3]] = D[1, 0] = 1  # inputs 1 and 3 act alike
    model = ci.LinearModel([[0.0]], np.zeros((1, 4)), np.zeros((3, 1)), D)
    for ratio in (1.0, 1e4, 1e5, 1e6):
        for seed in range(3):
            y = np.zeros((30, 1, 3))
            y[:, 0, :2] = RNG(seed).uniform(-1, 1, (30, 2)) * [1, ratio]
            runs = ci.Runs(np.zeros((30, 1, 4)), y, np.zeros((30, 1)))
            got = ci.identify(model, runs, "trace", np.zeros((1, 0)))
            assert not got.unique or got.scales_u[[1, 3]].min() < 1e-6
            assert got.unique or ratio > 1


def test_growing_rounding_never_hides_deviations():
    # chaotic: after 80 steps the nominal run itself is only rounding, and the data say so
    rng = RNG(32)
    model = ci.SmoothModel(
        lambda x, u: 3.9 * x * (1 - x),
        lambda x, u: x + u,
        lambda x, u: (
            3.9 * (1 - 2 * x)[:, :, None],
            np.zeros((len(x), 1, 1)),
            np.ones((len(x), 1, 1)),
            np.ones((len(x), 1, 1)),
        ),
        1, 1, 1,
    )  # fmt: skip
    x0, u = rng.uniform(0.1, 0.9, (20, 1)), np.zeros((20, 80, 1))
    con = ci.conditions(model, ci.Runs(u, np.zeros((20, 80, 1)), x0), "reachset")
    assert con.rounding.max() <= 1.1e-9
    # an unstable model that the recorded input holds near 0
    x, u = rng.normal(size=(20, 1)), np.zeros((20, 120, 1))
    x0 = x
    for k in range(120):
        u[:, k] = -0.8 * x
        x = 1.3 * x + u[:, k]
    runs = ci.Runs(u, np.zeros((20, 120, 1)), x0)
    con = ci.conditions(ci.LinearModel([[1.3]], [[1.0]], [[1.0]]), runs, "reachset")
    assert con.rounding.max() <= 1e-8


@pytest.mark.parametrize("relation", ["reachset", "trace"])
def test_accepted_runs_conform_to_the_identified_model(relation):
    # y_0 is known exactly but recorded with a tiny error, y_1 is a disturbance
    model = ci.LinearModel([[0.0]], [[1.0]], [[1.0]])
    for size in (1e-12, 1e-11, 1e-10):
        rng = RNG(33)
        y = rng.uniform(-1, 1, (20, 2, 1)) * np.array([size, 1.0])[:, None]
        runs = ci.Runs(np.zeros((20, 2, 1)), y, np.zeros((20, 1)))
        try:
            got = ci.identify(model, runs, relation, np.zeros((1, 0)))
        except ValueError:  # refusing is right too: no scale explains y_0
            continue
        assert got.conforms(runs).all()


def test_rounding_carried_by_an_arx_model():
    # y2 is a small difference of large terms, y1 the value of y2 one step earlier
    rng = RNG(34)
    A = np.array([[[0, 1.0], [0, 0]]])
    B = np.array([[[0, 0], [0.1, -0.3]], [[0, 0], [0, 0]]])
    model = ci.InputOutputModel.arx(A, B)
    u1 = 3e6 * (1 + rng.random((30, 4)))
    u = np.stack([u1, u1 / 3 + rng.normal(size=(30, 4))], 2)
    y = np.zeros((30, 4, 2))
    y[:, 0] = rng.normal(size=(30, 2))
    for m in range(30):
        for k in range(1, 4):
            y[m, k] = (
                y[m, k - 1, 1],
                float(Fraction(0.1) * Fraction(u[m, k, 0]) - Fraction(0.3) * Fraction(u[m, k, 1])),
            )
    got = ci.identify(model, ci.Runs(u, y), "trace", None, [[1.0], [0.0]])
    assert got.scales == pytest.approx([0.0])


@pytest.mark.parametrize("pole", [0.1, 0.5])
def test_outputs_that_shrink_to_rounding(pole):
    # only the first state is uncertain; late outputs are smaller than their rounding
    rng = RNG(35)
    model = ci.LinearModel([[pole]], [[0.0]], [[1.0]])
    for steps in (10, 20, 40, 80):
        nominal_x, real = rng.uniform(-1, 1, (20, 1)), rng.uniform(-0.1, 0.1, (20, 1))
        y = (nominal_x + real)[:, None] * pole ** np.arange(steps)[None, :, None]
        runs = ci.Runs(np.zeros((20, steps, 1)), y, nominal_x)
        got = ci.identify(model, runs, "trace", None, np.zeros((1, 0)))
        assert got.scales == pytest.approx([np.abs(real).max()], rel=1e-5)
        assert got.conforms(runs).all()


def test_the_verdict_on_a_run_does_not_depend_on_the_others():
    rng = RNG(36)
    A = np.array([[0, 0.1, -0.3], [0, 0.7, 0], [0, 0, 0.7]])
    model = ci.LinearModel(A, np.zeros((3, 1)), [[1.0, 0, 0]])
    x2 = 3e7 * (1 + rng.random(30))
    x0 = np.c_[rng.normal(size=30) * 10.0 ** rng.integers(-3, 3, 30), x2, x2 / 3]
    y = np.zeros((30, 3, 1))
    x = x0
    for k in range(3):
        y[:, k] = x[:, :1]
        x = (x[:, None, ::-1] * A[None, :, ::-1]).sum(axis=2)
    runs = ci.Runs(np.zeros((30, 3, 1)), y, x0)
    con = ci.conditions(model, runs, "trace", np.zeros((3, 0)))
    for m in range(30):
        alone = ci.conditions(model, runs[[m]], "trace", np.zeros((3, 0)))
        # the last bits may differ: BLAS uses other kernels for one run than for thirty (macOS).
        # The large states cancel up to such bits, about 1e-9, and what is left counts as output
        np.testing.assert_allclose(alone.rounding[0], con.rounding[m], rtol=1e-9)


def test_one_run_with_centres_gives_the_smallest_sets():
    # the centres explain some outputs exactly; compare the cost with a plain linear program
    worst = 0.0
    for seed in range(60):
        rng = RNG(seed)
        model = ci.LinearModel([[rng.uniform(-0.9, 0.9)]], [[1.0, 0.0]], [[1.0]], [[0.0, 1.0]])
        u, x0 = rng.normal(size=(1, 5, 2)), rng.normal(size=(1, 1))
        real, x, y = u + rng.uniform(-0.1, 0.1, u.shape), x0, []
        for k in range(5):
            y.append(model.output(x, real[:, k]))
            x = model.step(x, real[:, k])
        runs = ci.Runs(u, np.stack(y, 1), x0)
        got = ci.identify(model, runs, "trace", np.zeros((1, 0)), centre=True)
        con = ci.conditions(model, runs, "trace", np.zeros((1, 0)))
        cost = ci.width_cost(ci.linearise(model, x0, u, np.zeros((1, 0))))
        q, nc, nf = len(con.factor), con.Q.shape[2], con.n_factors
        pick = np.eye(nf)[con.factor]
        res = linprog(
            np.r_[cost, np.zeros(nc + q)],
            A_ub=np.block(
                [[-pick, np.zeros((q, nc)), np.eye(q)], [-pick, np.zeros((q, nc)), -np.eye(q)]]
            ),
            b_ub=np.zeros(2 * q),
            A_eq=np.hstack([np.zeros((len(con.d[0]), nf)), con.Q[0], con.G[0]]),
            b_eq=con.d[0],
            bounds=[(0, None)] * nf + [(None, None)] * (nc + q),
        )
        assert got.conforms(runs).all()
        worst = max(worst, got.cost - res.fun)
    assert worst < 1e-3
