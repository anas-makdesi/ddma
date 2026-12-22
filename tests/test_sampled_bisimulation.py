"""Alternating bisimulation functions from sampled data (Lavaei and Frazzoli 2023; R-0091)."""

import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.core import Box, UnknownSystem
from ddma.methods import sampled_bisimulation as sb

X = Box([-0.5, -0.5], [0.5, 0.5])


def _rotation(x, u):
    """A contraction whose best quadratic function is not a multiple of the identity."""
    A = np.array([[0.35, 0.5], [-0.05, 0.3]])
    return x @ A.T + 0.05 * np.sin(x[:, ::-1]) + 0.1 * np.asarray(u)


L_ROT = float(np.linalg.norm([[0.35, 0.5], [-0.05, 0.3]], 2)) + 0.05
U_ROT = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 1.0]])


@pytest.fixture(scope="module")
def models():
    kw = {"gammas": (0.4, 0.7), "p_max": (1.0, 4.0)}
    return {
        "grid": sb.build_sampled_model(_rotation, X, U_ROT, 12, L_ROT, samples=60, **kw),
        "iid": sb.build_sampled_model(
            _rotation, X, U_ROT, 12, L_ROT, sampling="iid", samples=4000,
            rng=np.random.default_rng(2), **kw,
        ),
    }  # fmt: skip


# ---------------------------------------------------------------- the source's formulas
def test_printed_sample_sizes_need_two_terms():
    # (5.1) with the three printed values of gamma~ gives more samples than printed; with two
    # equal terms it gives the printed numbers exactly
    assert sb.source_sample_size(0.013, (1.55, 1.55), 0.01, 2, 4) == 156052
    assert sb.source_sample_size(0.013, (1.55,) * 3, 0.01, 2, 4) == 163652
    assert sb.source_sample_size(0.006, (1.9, 1.9), 0.01, 2, 4) == 1100794
    assert sb.source_sample_size(0.006, (1.8, 1.9, 2.02), 0.01, 2, 4) == 1197941
    with pytest.raises(ValueError):
        sb.source_sample_size(2.0, 1.0, 0.01, 2, 4)
    with pytest.raises(ValueError):
        sb.source_sample_size(0.1, 1.0, 1.5, 2, 4)


def test_source_sample_size_is_the_least():
    from scipy.stats import binom

    N = sb.source_sample_size(0.1, 1.0, 0.05, 2, 3)
    assert binom.cdf(2, N, 0.01) <= 0.05 < binom.cdf(2, N - 1, 0.01)


def test_source_lipschitz_constants():
    # Lemma 5.4: I_1 = 4 a (p_min + p_max); Lemma 5.6 with ||f|| <= f_max
    assert sb.source_lipschitz_linear(0, 0, 0.5, 0, 0, 0.0, 0.1, 0.4) == pytest.approx(1.0)
    v = 2 * 0.4 * (2 * 1 * 0.7 + 2 * 1 * 0.1 * 0.3 + 1 * 0.05 + 2 * 0.7 * 0.3)
    assert sb.source_lipschitz_linear(1, 0.1, 0.7, 0.3, 0.05, 0.3, 0, 0.4) == pytest.approx(v)
    v = 2 * 0.4 * (2 * 0.7 * 1 + 0.7 * 0.05 + 2 * 0.7 * 0.3)
    assert sb.source_lipschitz_nonlinear(0.7, 1, 0.7, 0.05, 0.3, 0, 0.4) == pytest.approx(v)


@pytest.mark.parametrize(
    ("bid", "terms", "eta", "gamma", "rho_tilde", "rho", "eps", "needed"),
    [
        ("dc_motor_lavaei", ((0, 4), (1, 4)), (0.2, 0.01), 0.3, 0.015, 0.021, 0.37, -0.013),
        ("jet_engine_lavaei", ((0, 2), (1, 2)), (4e-4, 1.6e-3), 0.3, 0.01, 0.012, 0.35, -0.006),
    ],
)
def test_printed_certificates_fail_and_cannot_exist(
    bid, terms, eta, gamma, rho_tilde, rho, eps, needed
):
    b = benchmarks.get(bid)
    rng = np.random.default_rng(0)
    n_u = b.system.n_u
    U = np.array([[-0.3] * n_u, [0.0] * n_u, [0.3] * n_u])
    x = rng.uniform(-0.5, 0.5, (400, 2))
    n = 20
    C = sb._grid_points(X, (n, n))
    step = lambda z, u: b.system.step(z, np.tile(u, (len(z), 1)))  # noqa: E731
    succ = np.stack([sb._cell_index(step(C, u), X.lo, 1.0, (n, n)) for u in U], 1)
    xp = np.stack([step(x, u) for u in U], 1)
    r = sb.check_source_certificate(
        x, xp, C, succ, terms, eta, 0.2, rho / eps**2, gamma, rho_tilde, rho
    )
    assert r["phi_1"] <= 0 < r["phi_2"] and r["violated"] == 1.0
    assert r["min_V"] >= 0.2 > rho and not r["relation_nonempty"]
    # the best mu* of (4.3) is at least -rho~/(2 - gamma~), above the needed -eps_k
    (best,) = sb.source_program(x, xp, C, succ, terms, (gamma,), rho_tilde, 0.2)
    assert best.mu == pytest.approx(-rho_tilde / (2 - gamma), abs=2e-4)
    assert best.mu > needed
    # the program's solution meets its own constraints at every triple (brute force)
    c = sb.check_source_certificate(
        x, xp, C, succ, terms, best.eta, best.const, best.sigma, gamma, rho_tilde, rho
    )
    assert max(c["phi_1"], c["phi_2"]) <= best.mu + 1e-6


def test_jet_engine_cells_are_self_loops():
    b = benchmarks.get("jet_engine_lavaei")
    C = sb._grid_points(X, (20, 20))
    for u in np.linspace(-0.5, 0.5, 21):
        y = b.system.step(C, np.full((len(C), 1), u))
        assert np.array_equal(sb._cell_index(y, X.lo, 1.0, (20, 20)), np.arange(400))


# ---------------------------------------------------------------- margins
def test_corner_ball_probability():
    rng = np.random.default_rng(0)
    w = np.array([1.0, 2.0])
    p = rng.random((400_000, 2)) * w
    for r in (0.3, 0.9):
        v = sb.corner_ball_probability(r, w)
        assert np.mean(np.linalg.norm(p, axis=1) < r) == pytest.approx(v, rel=0.03)
        assert sb.iid_radius(v, w) == pytest.approx(r)
    assert sb.corner_ball_probability(5.0, w) == sb.corner_ball_probability(1.0, w)
    with pytest.raises(ValueError, match="more samples"):
        sb.iid_radius(0.9, w)


def test_violation_level_inverts_the_binomial_tail():
    from scipy.stats import beta, binom

    z = sb.violation_level(500, 0.01, 4)
    assert z == pytest.approx(beta.ppf(0.99, 4, 497), rel=1e-6)  # survey's I^{-1}(1-b, v+1, N-v)
    assert binom.cdf(3, 500, z) <= 0.01 * (1 + 1e-9)
    assert sb.violation_level(500, 0.01, 4, 30) == pytest.approx(
        beta.ppf(1 - 0.01 / 30, 4, 497), rel=1e-6
    )
    with pytest.raises(ValueError):
        sb.violation_level(4, 0.01, 4)


def test_covering_radius_covers():
    P = sb._grid_points(Box([0, 0], [1, 2]), (5, 7))
    x = np.random.default_rng(0).random((20_000, 2)) * [1, 2]
    d = np.sqrt(((x[:, None] - P[None]) ** 2).sum(-1)).min(1).max()
    r = sb.covering_radius([1, 2], (5, 7))
    assert 0.9 * r < d <= r


# ---------------------------------------------------------------- the model
def test_separation_oracle_equals_brute_force():
    rng = np.random.default_rng(1)
    x = rng.uniform(-0.5, 0.5, (700, 2))
    C = sb._grid_points(X, (6, 6))
    xp = np.stack([_rotation(x, u) for u in U_ROT], 1)
    succ = np.stack([sb._cell_index(_rotation(C, u), X.lo, 1.0, (6, 6)) for u in U_ROT], 1)
    S = sb._Samples(x, xp, C, succ)
    for V in (
        sb._Quadratic([[1.3, 0.2], [0.2, 1.1]]),
        sb._Separable([(0, 4), (1, 2)], [0.3, -0.2], 0.1),
    ):
        worst = -np.inf
        for p in range(3):
            on = succ[:, p] >= 0
            v = V.value(xp[:, p][:, None] - C[succ[on, p]][None])
            worst = max(worst, float((v - 0.5 * V.value(x[:, None] - C[on][None])).max()))
        assert S.violations(V, 0.5, worst - 1e-9)[0][0] == pytest.approx(worst)
        assert not S.violations(V, 0.5, worst + 1e-9)


@pytest.mark.parametrize("sampling", ["grid", "iid"])
def test_inequality_and_relation_hold_on_fresh_states(models, sampling):
    m = models[sampling]
    x = np.random.default_rng(5).uniform(-0.5, 0.5, (3000, 2))
    lam = np.linalg.eigvalsh(m.P)
    assert 1 - 1e-6 <= lam[0] and lam[1] <= m.p_max + 1e-6
    V = sb._Quadratic(m.P)
    v = V.value(x[:, None] - m.points[None])
    assert np.all(v.min(1) <= m.rho)  # every state is related to a cell
    dist = np.linalg.norm(x[:, None] - m.points[None], axis=-1)
    assert dist[v <= m.rho].max() <= m.eps + 1e-12
    for p, u in enumerate(m.inputs):
        on = m.successor[:, p] >= 0
        vp = V.value(_rotation(x, u)[:, None] - m.points[m.successor[on, p]][None])
        assert np.all(vp <= m.gamma * v[:, on] + m.rho_tilde + 1e-12)
        assert np.all(vp[v[:, on] <= m.rho] <= m.rho + 1e-12)


def test_margin_is_the_lipschitz_constant_times_the_radius(models):
    m = models["grid"]
    assert m.beta == 0 and m.radius == pytest.approx(math.sqrt(2) / 120)
    half = 1 / 24
    D = np.linalg.norm([1 - half, 1 - half])
    Dp = L_ROT * D + np.linalg.norm([half, half])
    assert m.margin == pytest.approx(2 * m.p_max * (L_ROT * Dp + m.gamma * D) * m.radius)
    i = models["iid"]
    assert i.beta == 0.01 and i.n_programs == 4 and i.margin > m.margin


def test_a_shaped_function_beats_the_identity():
    # ||A|| is about 1, so V = |d|^2 cannot contract; V = d1^2 + 2 d2^2 or 4 d2^2 does
    A = np.array([[0.3, 0.9], [0.0, 0.3]])
    kw = {"samples": 100, "gammas": (0.5, 0.7)}
    eps = [
        sb.build_sampled_model(
            lambda x, u: x @ A.T, X, [[0.0]], 20, np.linalg.norm(A, 2), p_max=p, **kw
        ).eps
        for p in (1.0, (1.0, 2.0, 4.0))
    ]
    assert eps[1] < 0.5 < 1.0 < eps[0]


def test_more_samples_give_a_smaller_precision():
    eps = [
        sb.build_sampled_model(_rotation, X, U_ROT, 10, L_ROT, samples=s, gammas=0.5, p_max=1.0).eps
        for s in (20, 40, 80)
    ]
    assert eps[0] > eps[1] > eps[2]


def test_dc_motor_controller_keeps_the_safe_set():
    b = benchmarks.get("dc_motor_lavaei")
    U = np.array([[-0.3, 0.3], [0.0, 0.0], [0.3, -0.3]])
    step = lambda z, u: b.system.step(z, np.tile(u, (len(z), 1)))  # noqa: E731
    m = sb.build_sampled_model(
        step, X, U, 20, np.linalg.norm(b.system.A, 2), samples=60, gammas=0.05, p_max=1.0
    )
    c = sb.safety_controller(m, X)
    x = np.random.default_rng(0).uniform(-0.5, 0.5, (2000, 2))
    on = c.contains(x)
    assert m.eps < 0.07 and on.mean() > 0.85
    assert np.all(np.isnan(c(x)[~on])) and np.all(np.isfinite(c(x)[on]))
    x = x[on]
    for _ in range(30):
        x = b.system.step(x, c.safe_input(x))
        assert np.all(c.contains(x)) and np.all(np.abs(x) <= 0.5)
    assert c.guarantee.depends_on == (m.guarantee,) or c.guarantee.depends_on[0].claim


def test_leaving_centres_are_disabled():
    def push(x, u):
        return 0.5 * x + np.asarray(u)

    m = sb.build_sampled_model(
        push, X, [[0.0, 0.0], [0.4, 0.0]], 10, 0.5, samples=60, gammas=0.4, p_max=1.0
    )
    assert np.all(m.successor[:, 0] >= 0) and np.any(m.successor[:, 1] < 0)
    assert not m.relation().two_sided
    c = sb.safety_controller(m, X)
    assert not np.any(c.allowed & (m.successor < 0))


def test_record_and_guarantee(models):
    s = UnknownSystem(X, Box([-1, -1], [1, 1]))
    for how, m in models.items():
        a = m.as_abstraction(s)
        assert a.relation.kind == "alternating_simulation"
        g = m.guarantee
        assert g.results == ("R-0091",)
        names = {x.name for x in g.assumptions}
        assert ("uniform_iid_samples" in names) == (how == "iid")
        assert g.confidence == (0.99 if how == "iid" else 1.0)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"sampling": "sobol"}, "sampling"),
        ({"L_f": -1.0}, "L_f"),
        ({"gammas": (1.0,)}, "gamma"),
        ({"p_max": 0.5}, "p_max"),
        ({"sampling": "iid", "samples": 100}, "rng"),
        ({"sampling": "iid", "samples": 5, "rng": np.random.default_rng(0)}, "more samples"),
        ({"max_pairs": 10}, "max_pairs"),
        ({"inputs": [0.0, 1.0]}, "one row per input"),
        ({"cells": 400, "samples": 1200}, "memory"),
        ({"step": lambda x, u: x + 5.0}, "leaves X"),
        ({"X": Box([0, 0], [np.inf, 1])}, "bounded"),
    ],
)
def test_refusals(change, match):
    kw = {"step": _rotation, "X": X, "inputs": U_ROT, "cells": 4, "L_f": L_ROT, "samples": 20}
    with pytest.raises(ValueError, match=match):
        sb.build_sampled_model(**{**kw, **change})


# ---------------------------------------------------------------- comparison harness
@pytest.mark.parametrize("name", ["grid", "iid"])
def test_recipes(name):
    full = f"ddma.sampled_bisimulation.{name}.safety"
    run = cmp.run_method(full, benchmarks.get("dc_motor_lavaei"))
    assert run.status == "ok" and run.metrics["invariance_violation_rate"] == 0
    assert run.metrics["safe_set_fraction"] > (0.9 if name == "grid" else 0.8)
    jet = cmp.run_method(full, benchmarks.get("jet_engine_lavaei"))
    assert jet.status == "ok" and jet.metrics["safe_set_fraction"] == 0
    assert cmp.run_method(full, benchmarks.get("thermal_two_zone")).status != "ok"
