"""Tests of ddma.methods.input_sequences (Zamani, Tkachev and Abate 2017)."""

from __future__ import annotations

import numpy as np
import pytest

from ddma.core import Box
from ddma.methods.input_sequences import (
    build_sequence_model,
    sequence_reach_controller,
    sequence_safety_controller,
    source_state,
)
from ddma.methods.switched_symbolic import affine_flow, switched_certificate

A = [np.array([[-1.0, 0.5], [0.0, -1.2]]), np.array([[-0.8, 0.0], [0.4, -1.0]])]
B = [np.array([1.0, 0.0]), np.array([-1.0, 0.5])]
TAU = 0.5
FLOWS = [affine_flow(a, b, TAU) for a, b in zip(A, B)]
CERT = switched_certificate(A, P=np.eye(2))


def run(word, x):
    for p in word:
        x = FLOWS[p - 1](x[None])[0]
    return x


def test_points_and_shift():
    m = build_sequence_model(FLOWS, CERT, [0.3, -0.2], depth=5, tau=TAU)
    assert m.n_states == 32
    words = m.sequence(np.arange(32))
    assert len({tuple(w) for w in words}) == 32
    for s in (0, 1, 6, 21, 31):
        assert np.allclose(m.points[s], run(words[s], np.array([0.3, -0.2])), atol=1e-12)
        for p in range(2):
            t = m.successor[s, p]
            assert tuple(words[t]) == (*words[s][1:], p + 1)


def test_gap_is_the_largest_and_below_the_bound():
    m = build_sequence_model(FLOWS, CERT, [0.3, -0.2], depth=6, tau=TAU)
    gaps = [
        np.linalg.norm(FLOWS[p](m.points[s][None])[0] - m.points[m.successor[s, p]])
        for s in range(m.n_states)
        for p in range(2)
    ]
    assert m.gap == pytest.approx(max(gaps), rel=1e-12)
    assert m.gap <= m.gap_bound() * (1 + 1e-12)
    f = CERT.step_factor(TAU)
    assert f * m.eps + m.gap == pytest.approx(m.eps)


def test_runs_stay_within_eps():
    m = build_sequence_model(FLOWS, CERT, [0.3, -0.2], depth=4, tau=TAU)
    rng = np.random.default_rng(1)
    for _ in range(20):
        s = int(rng.integers(m.n_states))
        d = rng.normal(size=2)
        x = m.points[s] + m.eps * d / np.linalg.norm(d)
        for p in rng.integers(2, size=40):
            x, s = FLOWS[p](x[None])[0], m.successor[s, p]
            assert np.linalg.norm(x - m.points[s]) <= m.eps * (1 + 1e-9)


def test_eps_gives_the_shortest_sequences():
    m = build_sequence_model(FLOWS, CERT, [0.0, 0.0], eps=0.2, tau=TAU)
    shorter = build_sequence_model(FLOWS, CERT, [0.0, 0.0], depth=m.depth - 1, tau=TAU)
    assert shorter.eps > 0.2
    assert build_sequence_model(FLOWS, CERT, [0.0, 0.0], depth=m.depth, tau=TAU).eps <= 0.2
    with pytest.raises(ValueError, match="above eps"):
        build_sequence_model(FLOWS, CERT, [0.0, 0.0], eps=0.2, depth=m.depth - 1, tau=TAU)


def test_source_state_lowers_the_first_step():
    x = source_state(FLOWS, CERT, [2.0, 2.0])

    def worst(y):
        return max(np.linalg.norm(F(y[None])[0] - y) for F in FLOWS)

    assert worst(x) < worst(np.array([2.0, 2.0]))
    near = x + 1e-3 * np.random.default_rng(0).normal(size=(200, 2))
    assert worst(x) <= min(worst(y) for y in near) + 1e-7


def test_flow_error_and_status():
    kw = dict(depth=5, tau=TAU)
    exact = build_sequence_model(FLOWS, CERT, [0.0, 0.0], flow_error_certified=True, **kw)
    assert exact.guarantee.status == "published"
    assert build_sequence_model(FLOWS, CERT, [0.0, 0.0], **kw).guarantee.status == "new_unproven"
    rough = build_sequence_model(FLOWS, CERT, [0.0, 0.0], flow_error=0.01, **kw)
    assert rough.gap == pytest.approx(exact.gap + 0.01)


def test_refusals():
    with pytest.raises(ValueError, match="common"):
        two = switched_certificate(A, P=[np.eye(2), np.diag([1.0, 1.1])])
        build_sequence_model(FLOWS, two, [0, 0], depth=2, tau=TAU)
    for kw in ({}, {"depth": 0}, {"eps": -1.0}, {"depth": 2, "flow_error": float("nan")}):
        with pytest.raises(ValueError):
            build_sequence_model(FLOWS, CERT, [0, 0], tau=TAU, **kw)
    with pytest.raises(ValueError, match="max_states"):
        build_sequence_model(FLOWS, CERT, [0, 0], depth=8, tau=TAU, max_states=100)
    m = build_sequence_model(FLOWS, CERT, [0, 0], depth=3, tau=TAU)
    with pytest.raises(ValueError):
        m.sequence(8)


def test_six_rooms_gap_is_larger_than_printed():
    """zamani2015switched Sec. 6.1 prints eta <= 0.1144 for sequences of length 13; the
    gap after 13 equal modes alone is already four times as large."""
    a, ae, af = 5e-2, [5e-3, 3.3e-3, 3.3e-3, 5e-3, 3.3e-3, 3.3e-3], 3.6e-3
    M = np.zeros((6, 6))
    for i, j in [(0, 1), (0, 2), (0, 4), (1, 3), (2, 3), (3, 5)]:
        M[i, j] += a
        M[j, i] += a
    M -= np.diag(M.sum(1) + ae)
    flows = []
    for h in (None, 0, 3):
        Mh, b = M.copy(), 10 * np.array(ae)
        if h is not None:
            Mh[h, h] -= af
            b[h] += 100 * af
        flows.append(affine_flow(Mh, b, 30.0))
    xs = np.array([18, 17.72, 17.72, 18, 17.46, 17.46])
    worst = 0.0
    for F in flows:
        for G in flows:
            y, z = xs[None], G(xs[None])
            for _ in range(13):
                y, z = F(y), F(z)
            worst = max(worst, float(np.linalg.norm(y - z)))
    assert worst == pytest.approx(0.459, abs=1e-3)


def test_safety_controller_and_plan():
    m = build_sequence_model(FLOWS, CERT, [0.0, 0.0], depth=9, tau=TAU)
    safe = Box([-0.75, -0.4], [0.75, 0.5])
    ctrl = sequence_safety_controller(m, safe)
    assert 0 < ctrl.n_winning < m.n_states
    assert ctrl.guarantee.status == "new_unproven"
    rng = np.random.default_rng(2)
    for s in rng.choice(np.flatnonzero(ctrl.winning), 15):
        d = rng.normal(size=2)
        x0 = m.points[s] + 0.999 * m.eps * d / np.linalg.norm(d)
        assert ctrl.contains(x0[None])[0]
        x, y = x0, x0
        for p in ctrl.plan(x0, 60):
            x = FLOWS[p - 1](x[None])[0]
            y = FLOWS[int(ctrl.safe_input(y[None])[0, 0]) - 1](y[None])[0]
            for z in (x, y):
                assert np.all((z >= safe.lo) & (z <= safe.hi))


def test_limit_on_switching():
    m = build_sequence_model(FLOWS, CERT, [0.0, 0.0], depth=9, tau=TAU)
    words = m.sequence(np.arange(m.n_states))
    ok = m.without_runs(2, 3)
    assert np.array_equal(ok, ["222" not in "".join(map(str, w)) for w in words])
    big = Box([-9, -9], [9, 9])
    ctrl = sequence_safety_controller(m, big, admissible=ok & m.without_runs(1, 2))
    s = int(np.flatnonzero(ctrl.winning)[0])
    text = "".join(map(str, ctrl.plan(m.points[s], 80)))
    assert len(text) == 80 and "222" not in text and "11" not in text
    with pytest.raises(ValueError, match="cannot show"):
        m.without_runs(1, 10)
    with pytest.raises(ValueError, match="admissible"):
        sequence_safety_controller(m, big, admissible=np.arange(5))


def test_reach_controller_and_plan():
    m = build_sequence_model(FLOWS, CERT, [0.0, 0.0], depth=9, tau=TAU)
    safe, target = Box([-2, -2], [2, 2]), Box([0.5, -0.1], [1.1, 0.3])
    ctrl = sequence_reach_controller(m, safe, target)
    assert ctrl.winning.all()
    x0 = m.points[m.n_states - 1] + np.array([0.0, 0.5 * m.eps])
    plan = ctrl.plan(x0)
    assert 0 < len(plan) == ctrl.entry_bound(x0[None])[0]
    x = run(plan, x0)
    assert np.all((x >= target.lo) & (x <= target.hi))
    with pytest.raises(ValueError, match="not related"):
        ctrl.plan([50.0, 50.0])


def test_record_needs_a_state_set_that_holds_the_points():
    from ddma.core import DiscreteTimeSystem, FiniteSet

    m = build_sequence_model(FLOWS, CERT, [0.3, -0.2], depth=4, tau=TAU)

    def step(x, u, w):
        return np.where(u == 1, FLOWS[0](x), FLOWS[1](x))

    top = float(np.abs(m.points).max())
    modes = FiniteSet([[1.0], [2.0]])
    rec = m.as_abstraction(DiscreteTimeSystem(step, Box([-top] * 2, [top] * 2), modes))
    assert rec.relation.kind == "alternating_simulation"
    with pytest.raises(ValueError, match="outside"):
        m.as_abstraction(DiscreteTimeSystem(step, Box([-top / 2] * 2, [top / 2] * 2), modes))
