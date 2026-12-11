"""Tests of ddma.methods.linear_symbolic (Pola and Tabuada 2009, Def. 5.1, Thm. 5.2)."""

import numpy as np
import pytest

pytest.importorskip("scipy")
from scipy.linalg import expm  # noqa: E402

from ddma.core import Box  # noqa: E402
from ddma.methods.linear_symbolic import (  # noqa: E402
    build_linear_symbolic_model,
    contraction_factor,
    disturbance_box,
    linear_safety_controller,
    one_step_controller,
    perron_scale,
)

# the DC motor of pola2009symbolic Sec. 6, as printed
A_M = np.array([[-4.0, -0.02], [2.5, -0.5]])
B_M = np.array([[0.2], [0.0]])
G_M = np.array([[0.0], [2.5]])
U_M, V_M = Box([0.3], [0.7]), Box([-0.02], [0.02])
X_M = Box([0.0, 0.0], [0.6, 0.6])

A_T = np.array([[0.85, -0.25], [0.05, 0.60]])
B_T = np.diag([0.15, 0.10])
E_T = 0.1 * np.eye(2)
BOX1 = Box([-1.0, -1.0], [1.0, 1.0])
W_T = Box([-0.4, -0.4], [0.4, 0.4])


def test_contraction_and_perron_scale():
    s = perron_scale(A_T)
    rho = np.max(np.abs(np.linalg.eigvals(np.abs(A_T))))
    assert contraction_factor(A_T) == pytest.approx(1.1)
    assert contraction_factor(A_T, s) == pytest.approx(rho)
    assert np.all(s > 0) and s.max() == pytest.approx(1.0)


def test_disturbance_box_bounds_the_integral():
    c, r = disturbance_box(A_M, G_M, V_M, 5.0)
    t = np.linspace(0, 5, 20001)
    vals = np.array([np.abs(expm(A_M * s) @ G_M)[:, 0] for s in t])
    exact = np.trapezoid(vals, t, axis=0) * 0.02
    assert np.all(r >= exact - 1e-9)
    assert np.all(r <= exact * 1.02 + 1e-9)
    assert np.allclose(c, 0)
    c, r = disturbance_box(A_T, E_T, W_T, None)
    assert np.allclose(c, 0) and np.allclose(r, 0.04)


def test_paper_parameters_dc_motor():
    m = build_linear_symbolic_model(
        A_M, B_M, G_M, U_M, V_M, X_M, eta_x=0.3, eta_u=0.15, eps=0.5, tau=5.0
    )
    assert m.n_states == 9
    assert m.contraction == pytest.approx(0.13174, abs=1e-4)
    assert m.is_published() and m.guarantee.status == "published"
    assert m.relation().kind == "alternating_simulation" and not m.relation().two_sided
    c = one_step_controller(m, Box([-np.inf, 0.1], [np.inf, np.inf]))
    assert c.n_winning == 0  # (6.2) has no solution from x = 0 (literature errata)
    assert c.guarantee.status == "new_unproven"
    with pytest.raises(ValueError, match="5.5"):
        build_linear_symbolic_model(
            A_M, B_M, G_M, U_M, V_M, X_M, eta_x=0.3, eta_u=0.15, eps=0.3, tau=5.0
        )


def _flow(A, B, x, seq, tau):
    K = seq.shape[1]
    h = tau / K
    Phi = expm(A * h)
    Gam = np.linalg.solve(A, Phi - np.eye(len(A))) @ B
    for k in range(K):
        x = x @ Phi.T + seq[:, k, :] @ Gam.T
    return x


@pytest.mark.parametrize("pieces", [1, 3])
def test_condition_iii_by_simulation(pieces):
    """For every symbolic control label at q, the label's concrete inputs take every x
    related to q, under every (sampled) disturbance, to a point related to a symbolic
    successor of (q, a)."""
    tau = 2.0
    m = build_linear_symbolic_model(
        A_M, B_M, G_M, U_M, V_M, X_M, eta_x=0.05, eta_u=0.02, tau=tau, pieces=pieces
    )
    rng = np.random.default_rng(0)
    for q in rng.choice(m.n_states, 15, replace=False):
        for a in range(m.n_controls):
            if not m.enabled[q, a]:
                continue
            succ = m.successors(q, a)
            assert np.all(succ >= 0)
            P = m.points[succ]
            x = m.points[q] + rng.uniform(-m.eps, m.eps, (40, 2))
            y = _flow(A_M, B_M, x, np.repeat(m.inputs[a][None], len(x), 0), tau)
            # piecewise-constant disturbance, extreme values
            hv = tau / 20
            Phv = expm(A_M * hv)
            Gv = np.linalg.solve(A_M, Phv - np.eye(2)) @ G_M
            d = np.zeros_like(y)
            for _ in range(20):
                d = d @ Phv.T + rng.choice([-0.02, 0.02], (len(x), 1)) @ Gv.T
            y = y + d
            dist = np.max(np.abs(y[:, None, :] - P[None]), axis=2).min(1)
            assert np.all(dist <= m.eps + 1e-9)
    assert np.all(np.abs(m.inputs) <= 0.7 + 1e-12) and np.all(m.inputs >= 0.3 - 1e-12)


def test_thermal_safety_invariant_by_simulation():
    m = build_linear_symbolic_model(
        A_T, B_T, E_T, BOX1, W_T, BOX1, eta_x=0.08, eta_u=0.04, scale="perron"
    )
    assert not m.is_published() and m.guarantee.status == "new_unproven"
    ctrl = linear_safety_controller(m, BOX1)
    assert ctrl.n_winning > 0
    rng = np.random.default_rng(1)
    x = rng.uniform(-1, 1, (20000, 2))
    inside = ctrl.contains(x)
    assert inside.mean() > 0.9
    x = x[inside][:2000]
    for _ in range(30):
        u = ctrl.safe_input(x)
        assert np.all(np.abs(u) <= 1 + 1e-12)
        x = x @ A_T.T + u @ B_T.T + rng.choice([-0.4, 0.4], x.shape) @ E_T.T
        assert ctrl.contains(x).all() and np.all(np.abs(x) <= 1)
    assert ctrl.guarantee.status == "new_unproven"


def test_per_label_boxes_match_the_union():
    """eta_w > eta_x keeps one successor box per disturbance label; the safety controller
    must not depend on how the boxes are stored when they describe the same successors."""
    kw = dict(eta_x=0.1, eta_u=0.05, scale="perron")
    m1 = build_linear_symbolic_model(A_T, B_T, E_T, BOX1, W_T, BOX1, eta_w=0.1, **kw)
    m2 = build_linear_symbolic_model(A_T, B_T, E_T, BOX1, W_T, BOX1, eta_w=0.1 * (1 + 1e-6), **kw)
    assert m1.succ_lo.shape[2] == 1 and m2.succ_lo.shape[2] == m2.n_disturbances
    q, a = 100, 3
    assert set(m1.successors(q, a)) == set(m2.successors(q, a))


def test_errors():
    with pytest.raises(ValueError, match="contraction"):
        build_linear_symbolic_model(A_T, B_T, E_T, BOX1, W_T, BOX1, eta_x=0.1, eta_u=0.05)
    with pytest.raises(ValueError, match="scale"):
        build_linear_symbolic_model(
            A_T, B_T, E_T, BOX1, W_T, BOX1, eta_x=0.1, eta_u=0.05, scale="other"
        )
    with pytest.raises(ValueError, match="positive"):
        build_linear_symbolic_model(A_T, B_T, E_T, BOX1, W_T, BOX1, eta_x=0.0, eta_u=0.05)
    m = build_linear_symbolic_model(
        A_M, B_M, G_M, U_M, V_M, X_M, eta_x=0.05, eta_u=0.02, tau=2.0, pieces=2
    )
    ctrl = linear_safety_controller(m, X_M)
    with pytest.raises(ValueError, match="input_sequence"):
        ctrl.safe_input(np.array([[0.3, 0.3]]))


def test_perron_scale_falls_back_for_reducible_matrices():
    assert np.allclose(perron_scale(np.diag([0.8, 0.5])), 1.0)
    assert np.allclose(perron_scale(np.array([[0.5, 0.3], [0.0, 0.4]])), 1.0)


def test_constant_term_is_not_published():
    kw = dict(eta_x=0.3, eta_u=0.15, eps=0.5, tau=5.0)
    m0 = build_linear_symbolic_model(A_M, B_M, G_M, U_M, V_M, X_M, **kw)
    m1 = build_linear_symbolic_model(A_M, B_M, G_M, U_M, V_M, X_M, c=[0.1, 0.0], **kw)
    assert m0.is_published() and not m1.is_published()
    assert m1.guarantee.status == "new_unproven"
    # the control labels stay on their lattice; the drift moves the successors
    assert np.allclose(m1.controls / 0.15, np.rint(m1.controls / 0.15))
    assert np.any(m1.drift) and not np.any(m0.drift)


def test_harness_caps_the_lattice():
    from ddma.methods.linear_symbolic_recipe import MAX_STATES

    assert MAX_STATES ** (1 / 4) < 80


def _all_in_reference(model, W):
    """The source's check written out: every candidate of every disturbance label is in
    the domain and in W (enumerated, no box counting)."""
    N, k = model.enabled.shape
    out = np.zeros((N, k), bool)
    for q in range(N):
        for a in range(k):
            s = model.successors(q, a)
            out[q, a] = model.enabled[q, a] and s.size > 0 and np.all(s >= 0) and W[s].all()
    return out


@pytest.mark.parametrize("eta_w", [None, 0.1, 0.3])
def test_model_is_a_finite_contract_and_supports_reach(eta_w):
    from ddma import reach_avoid
    from ddma.core import as_finite
    from ddma.methods.linear_symbolic import _balls_in

    kw = {} if eta_w is None else {"eta_w": eta_w}
    m = build_linear_symbolic_model(
        A_T, B_T, E_T, BOX1, W_T, BOX1, eta_x=0.2, eta_u=0.1, scale="perron", **kw
    )
    T = as_finite(m)
    rng = np.random.default_rng(0)
    for _ in range(3):
        W = rng.random(m.n_states) < 0.9
        assert np.array_equal(T.all_in(W), _all_in_reference(m, W))
    ctrl = linear_safety_controller(m, BOX1)
    W = _balls_in(m, BOX1)
    it = 0
    while True:
        it += 1
        Wn = W & _all_in_reference(m, W).any(1)
        if np.array_equal(Wn, W):
            break
        W = Wn
    assert np.array_equal(ctrl.winning, W) and ctrl.iterations == it
    target = np.linalg.norm(m.points * m.scale, axis=1) < 0.4
    r = reach_avoid(m, target)
    assert r.domain[target].all()


def test_model_and_its_contract_give_the_same_synthesis():
    from ddma import safety

    m = build_linear_symbolic_model(
        A_T, B_T, E_T, BOX1, W_T, BOX1, eta_x=0.2, eta_u=0.1, scale="perron", eta_w=0.3
    )
    assert m.succ_lo.shape[2] > 1
    safe = np.ones(m.n_states, bool)
    assert np.array_equal(safety(m, safe).domain, safety(m.finite_transitions(), safe).domain)
