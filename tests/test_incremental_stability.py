"""Tests of ddma.methods.incremental_stability (Pola-Girard-Tabuada 2008; Tabuada 2009 Thm.
11.26)."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box
from ddma.methods.incremental_stability import (
    build_symbolic_model,
    incremental_certificate,
    interval_vertices,
    safety_controller,
)
from ddma.numerics.certificates import sdp_available

ROOT = Path(__file__).resolve().parent.parent
needs_sdp = pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("automatica2008_pola")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


# a nonlinear contracting step map with additive disturbance: x+ = A x + 0.2 sin(x) + B u + w
A = np.array([[0.5, 0.2], [-0.1, 0.4]])
B = np.array([[0.3], [0.1]])
JLO, JHI = A - 0.2 * np.eye(2), A + 0.2 * np.eye(2)  # d/dx 0.2 sin(x) in [-0.2, 0.2] diag


def F(X, u):
    X = np.atleast_2d(X)
    return X @ A.T + 0.2 * np.sin(X) + np.atleast_1d(u) @ B.T


def test_interval_vertices():
    V = interval_vertices([[0, 1], [2, 3]], [[1, 1], [2, 4]])
    assert V.shape == (4, 2, 2)
    assert {tuple(v.ravel()) for v in V} == {
        (0, 1, 2, 3), (1, 1, 2, 3), (0, 1, 2, 4), (1, 1, 2, 4)
    }  # fmt: skip
    with pytest.raises(ValueError, match="vertices"):
        interval_vertices(np.zeros((4, 4)), np.ones((4, 4)), max_vertices=100)


def test_given_P_rates_by_eigenvalues():
    Ac = np.array([[-7.0, 1.0], [8.0, -10.0]])
    c = incremental_certificate(Ac, Ac, time="continuous", P=np.eye(2))
    assert c.rate == pytest.approx(-np.linalg.eigvalsh((Ac + Ac.T) / 2)[-1])
    Ad = np.array([[0.5, 0.3], [0.0, 0.6]])
    c = incremental_certificate(Ad, Ad, time="discrete", P=np.eye(2))
    assert c.rate == pytest.approx(np.linalg.norm(Ad, 2))
    with pytest.raises(ValueError, match="contraction"):
        incremental_certificate(2 * np.eye(2), 2 * np.eye(2), time="discrete", P=np.eye(2))


def test_eta_and_epsilon_are_inverse():
    Ac = np.array([[-1.0, 1.0], [-1.0, -1.0]])
    c = incremental_certificate(Ac, Ac, np.ones((2, 1)), np.ones((2, 1)), time="continuous",
                                P=np.array([[1, 1 / 16], [1 / 16, 1.0]]))  # fmt: skip
    for omega, d in ((0.0, 0.0), (0.01, 0.0)):
        eta = c.max_eta(0.3, tau=0.5, omega=omega, disturbance=d)
        assert eta > 0
        assert c.min_epsilon(eta, tau=0.5, omega=omega, disturbance=d) == pytest.approx(0.3)


@needs_sdp
def test_sdp_certificate_contracts_on_samples():
    c = incremental_certificate(JLO, JHI, B, B, time="discrete")
    assert c.method == "sdp" and 0 < c.rate < 1 and c.n_vertices == 4
    rng = np.random.default_rng(0)
    X, Y = rng.uniform(-3, 3, (2000, 2)), rng.uniform(-3, 3, (2000, 2))
    u, v = rng.uniform(-1, 1, (2000, 1)), rng.uniform(-1, 1, (2000, 1))
    lhs = c.norm(np.array([F(x, a)[0] - F(y, b)[0] for x, y, a, b in zip(X, Y, u, v)]))
    rhs = c.rate * c.norm(X - Y) + c.input_gain * np.abs(u - v)[:, 0]
    assert np.all(lhs <= rhs * (1 + 1e-9) + 1e-12)


@needs_sdp
def test_safety_controller_closed_loop_with_disturbance():
    c = incremental_certificate(JLO, JHI, B, B, time="discrete", region=Box([-2, -2], [2, 2]))
    W = Box([-0.02, -0.02], [0.02, 0.02])
    m = build_symbolic_model(
        F, c, np.linspace(-1, 1, 5)[:, None], Box([-2, -2], [2, 2]), eta=0.03, disturbance=W
    )
    assert m.eps == pytest.approx(c.min_epsilon(0.03, disturbance=m.disturbance))
    safe = Box([-1.5, -1.5], [1.5, 1.5])
    ctrl = safety_controller(m, safe)
    assert ctrl.n_winning > 0
    rng = np.random.default_rng(1)
    x = rng.uniform(-1.5, 1.5, (4000, 2))
    x = x[ctrl.contains(x)]
    assert len(x) > 100
    for _ in range(15):
        u = ctrl.safe_input(x)
        assert not np.isnan(u).any()
        x = np.array([F(xi, ui)[0] for xi, ui in zip(x, u)]) + rng.uniform(-0.02, 0.02, x.shape)
        assert np.all(safe.contains(x))
        assert np.all(ctrl.contains(x))
    g = ctrl.guarantee
    assert g.status == "new_unproven" and "R-0042" in g.results


def test_published_only_in_the_source_setting(repro):
    cert, book_eta, model = repro.example_10_9()
    assert book_eta == pytest.approx(0.08027, abs=5e-6)
    assert model.guarantee.status == "published" and model.is_published()
    rel = model.relation()
    assert rel.kind == "alternating_simulation" and rel.left == "abstract"
    # the same model with an uncertified flow error is not published
    m2 = build_symbolic_model(
        lambda X, u: X, cert, np.zeros((1, 1)), Box([0, 0], [1, 1]), eps=0.5, tau=0.05
    )
    assert m2.guarantee.status == "new_unproven"


@pytest.mark.parametrize("distance, order", [("2", 2), ("inf", np.inf)])
def test_nearest_point_transitions_within_eta(distance, order):
    Ad = np.array([[0.5, 0.1], [0.0, 0.5]])
    c = incremental_certificate(Ad, Ad, time="discrete", P=np.eye(2), distance=distance)

    def step(X, u):
        return np.atleast_2d(X) @ Ad.T + 0.1

    m = build_symbolic_model(step, c, np.zeros((1, 1)), Box([-1, -1], [1, 1]), eps=0.4)
    ok = m.successor[:, 0] >= 0
    dist = np.linalg.norm(m.points[m.successor[ok, 0]] - step(m.points[ok], 0), order, axis=1)
    assert np.all(dist <= m.eta + 1e-12)
    assert m.relation().output_match.norm == distance


def test_reproduction_pendulum_constants(repro):
    pc = repro.pendulum_paper_constants()
    assert pc["alpha_1"] == pytest.approx(0.486, abs=1e-3)
    assert pc["alpha_2"] == pytest.approx(18.51, abs=1e-2)
    assert pc["a"] == pytest.approx(4.04, abs=5e-3) and pc["b"] == 8
    assert pc["beta_const"] == pytest.approx(6.17, abs=5e-3)
    assert pc["rate_paper_formula"] == pytest.approx(2.08, abs=5e-3)  # erratum 71
    assert repro.pendulum_counterexample() > 6.17 * np.exp(-2.08 * 2)


def test_certified_set_invariant_review_counterexample():
    """Independent review (PR 92): x+ = 0.5 x + 0.09 + w, |w| <= 0.025, eps = 0.25,
    eta = 0.1, safe [-0.25, 0.25]: the successor of x = 0.0999 must be certified."""
    c = incremental_certificate([[0.5]], [[0.5]], time="discrete", P=np.eye(1))
    m = build_symbolic_model(
        lambda X, u: 0.5 * np.atleast_2d(X) + 0.09, c, np.zeros((1, 1)), Box([-1], [1]),
        eps=0.25, eta=0.1, disturbance=Box([-0.025], [0.025]),
    )  # fmt: skip
    ctrl = safety_controller(m, Box([-0.25], [0.25]))
    xs = np.linspace(-0.25, 0.25, 2001)[:, None]
    xs = xs[ctrl.contains(xs)]
    assert np.any(np.isclose(xs[:, 0], 0.0999, atol=1e-3))
    for w in (-0.025, 0.0, 0.025):
        nxt = 0.5 * xs + 0.09 + w
        assert np.all(ctrl.contains(nxt)) and not np.isnan(ctrl.safe_input(nxt)).any()


def test_narrow_axis_and_region():
    """Large cover radius on a narrow lattice axis (review: slice crash), and the eps-balls
    must stay in the certificate's region."""
    Ad = np.diag([0.5, 0.5])
    c = incremental_certificate(Ad, Ad, time="discrete", P=np.eye(2), region=Box([-1, -1], [1, 1]))
    m = build_symbolic_model(
        lambda X, u: np.atleast_2d(X) @ Ad.T, c, np.zeros((1, 1)), Box([-2, -0.05], [2, 0.05]),
        eta=0.05, eps=0.3,
    )  # fmt: skip
    ctrl = safety_controller(m, Box([-2, -2], [2, 2]))
    assert ctrl.n_winning > 0
    assert np.all(np.abs(m.points[ctrl.winning]) + m.eps <= 1 + 1e-12)
    with pytest.raises(ValueError, match="input Jacobian"):
        build_symbolic_model(lambda X, u: X, c, np.zeros((1, 1)), Box([0, 0], [1, 1]),
                             eps=0.5, omega=0.1)  # fmt: skip


def test_model_is_a_finite_contract_and_supports_reach():
    """The lattice model offers the shared finite contract: the safety controller is its
    fixed point (same sets and round count as the source's loop), and reach-avoid and
    Büchi goals run on it too."""
    from ddma import generalized_buchi, reach_avoid
    from ddma.core import FiniteTransitions, as_finite

    c = incremental_certificate(JLO, JHI, B, B, time="discrete", region=Box([-2, -2], [2, 2]))
    m = build_symbolic_model(F, c, np.linspace(-1, 1, 5)[:, None], Box([-2, -2], [2, 2]), eta=0.05)
    T = as_finite(m)
    assert isinstance(T, FiniteTransitions) and T.n_states == m.n_states
    safe = Box([-1.5, -1.5], [1.5, 1.5])
    ctrl = safety_controller(m, safe)
    # reference: the greatest fixed point written out on the successor array
    pts, e, S = m.points, m.eps, m.successor
    W = np.all((pts - e >= safe.lo) & (pts + e <= safe.hi), 1)
    W &= np.all((pts - e >= -2) & (pts + e <= 2), 1)
    it = 0
    while True:
        it += 1
        ok = (S >= 0) & np.where(S >= 0, W[np.maximum(S, 0)], False)
        if np.array_equal(W & ok.any(1), W):
            break
        W = W & ok.any(1)
    assert np.array_equal(ctrl.winning, W) and ctrl.iterations == it
    assert np.array_equal(ctrl.allowed, ok & W[:, None])
    target = np.linalg.norm(pts, axis=1) < 0.3
    r = reach_avoid(m, target)
    assert r.domain[target].all() and r.domain.sum() > target.sum()
    g = generalized_buchi(m, target, safe=W)
    assert g.domain.any() and np.all(g.domain <= W)


def test_maximum_norm_constants():
    """alpha_lo, alpha_hi and the input gain in the maximum norm bound ||e||_P (and
    ||P^1/2 J e||) on the unit cube's boundary, checked on random points [elementary]."""
    from ddma.methods.incremental_stability import _alphas, _gain

    rng = np.random.default_rng(3)
    for n in (1, 2, 3, 4):
        Q = rng.normal(size=(n, n))
        P = Q @ Q.T + 0.1 * np.eye(n)
        e = rng.normal(size=(20000, n))
        e /= np.abs(e).max(1, keepdims=True)
        v = np.sqrt(np.einsum("ij,jk,ik->i", e, P, e))
        lo, hi = _alphas(P, "inf")
        assert lo <= v.min() + 1e-12 and v.max() <= hi + 1e-12
        assert hi == pytest.approx(v.max(), rel=0.2)
        J = rng.normal(size=(1, n, 2))
        g = _gain(P, J, "inf")
        L = np.linalg.cholesky(P).T  # ||L y||_2 = ||y||_P
        u = rng.uniform(-1, 1, size=(5000, 2))
        assert np.max(np.linalg.norm(u @ (L @ J[0]).T, axis=1)) <= g + 1e-12
        assert g <= np.sqrt(2) * _gain(P, J, "2") + 1e-12


def test_distance_option():
    Ad = np.array([[0.5, 0.1], [0.0, 0.5]])
    c2 = incremental_certificate(Ad, Ad, time="discrete", P=np.eye(2), distance="2")
    ci = incremental_certificate(Ad, Ad, time="discrete", P=np.eye(2))
    assert ci.distance == "inf" and ci.to_dict()["distance"] == "inf"
    assert c2.alpha_hi == pytest.approx(1.0) and ci.alpha_hi == pytest.approx(np.sqrt(2))
    m = build_symbolic_model(lambda X, u: X @ Ad.T, ci, np.zeros((1, 1)), Box([-1, -1], [1, 1]),
                             eta=0.1)  # fmt: skip
    assert m.spacing == pytest.approx(0.2)
    with pytest.raises(ValueError, match="distance"):
        incremental_certificate(Ad, Ad, time="discrete", P=np.eye(2), distance="1")


def test_maximum_norm_relation_along_runs():
    """With a non-identity metric, related pairs stay within eps in the maximum norm along
    runs of the refined safety controller (disturbance included); the Euclidean form of the
    same certificate is published only for distance "2"."""
    c = incremental_certificate(JLO, JHI, B, B, time="discrete", region=Box([-2, -2], [2, 2]))
    assert c.distance == "inf"
    m = build_symbolic_model(F, c, np.linspace(-1, 1, 5)[:, None], Box([-2, -2], [2, 2]), eta=0.05)
    assert m.relation().output_match.norm == "inf" and not m.is_published()
    safe = Box([-1.5, -1.5], [1.5, 1.5])
    ctrl = safety_controller(m, safe)
    rng = np.random.default_rng(11)
    x = rng.uniform(-1.5, 1.5, size=(400, 2))
    x = x[ctrl.contains(x)]
    assert len(x)
    for _ in range(10):
        q = ctrl._witness(x)
        assert np.all(q >= 0)
        assert np.all(np.abs(x - m.points[q]).max(1) <= m.eps + 1e-12)
        u = ctrl.safe_input(x)
        x = np.array([F(xi[None], ui)[0] for xi, ui in zip(x, u)])
        assert np.all((x >= safe.lo) & (x <= safe.hi))
