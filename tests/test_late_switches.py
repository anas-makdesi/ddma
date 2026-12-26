"""Switched systems whose switches come late (Kido, Sedwards and Hasuo 2018), R-0292."""

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma.benchmarks import get
from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core import Box, TimedError, TimeTolerance, always, carry_over, eventually
from ddma.methods.late_switches import build_late_switch_model, late_switch_error, mode_gap
from ddma.methods.switched_symbolic import (
    switched_certificate,
    switched_reach_controller,
    switched_safety_controller,
)
from ddma.numerics.certificates import sdp_available

pytest.importorskip("scipy")

TAU = 0.5
M = np.array([[1.0224, 0.0084], [0.0084, 1.0031]])
BOOST = [(A1, B), (A2, B)]
SAFE = Box([1.3, 5.7], [1.7, 5.8])
CERT = switched_certificate([A1, A2], P=M)
#: two modes on a line, x' = -x + 1 and x' = -x - 1: the speeds always differ by 2
LINE = [([[-1.0]], [1.0]), ([[-1.0]], [-1.0])]
ONE = switched_certificate([[[-1.0]], [[-1.0]]], P=np.eye(1))


def line_model(compare, delta0=0.1, eta=0.01, half=0.9):
    return build_late_switch_model(
        LINE, Box([-half], [half]), 0.5, delta0, eta=eta, certificate=ONE, compare=compare,
        flow_error_certified=True,
    )  # fmt: skip


# ------------------------------------------------------------------ the bound of the source


def test_printed_bounds_and_the_recursion():
    assert late_switch_error(0.41, 0.0005, 0.5, 0.014) == pytest.approx(0.0294176, abs=5e-8)
    mu = 2 * np.sqrt(6) / 3
    assert late_switch_error(2.94, 0.1, 10, 0.1, mu=mu) == pytest.approx(0.747678, abs=1e-6)
    # V <- mu e^(-kappa (tau - delta0)) V + nu delta0, also where it grows without limit
    for mu in (1.0, 1.3, 9.0):
        V, args = 0.0, (2.0, 0.1, 1.0, 0.7)
        for k in range(8):
            assert late_switch_error(*args, mu=mu, alpha=0.5, switches=k) == pytest.approx(2 * V)
            V = mu * np.exp(-0.7 * 0.9) * V + 0.2
    assert late_switch_error(*args, mu=9.0) == np.inf
    assert late_switch_error(2.0, 0.0, 1.0, 0.7, mu=9.0) == 0


def test_the_printed_formula_for_k_switches_is_too_small():
    """x' = -x + 1 and x' = -x - 1 with V_1 = |e|, V_2 = 4 |e|, so mu = 4 and nu' = 8: Thm. A.5
    prints mu r^k where its recursion gives (mu r)^k, and is negative after two switches (F-942)."""
    r, mu, nu = np.exp(-0.9), 4.0, 8.0
    b = nu * 0.1 / (1 - mu * r)
    assert b - mu * r**2 * b < 0
    step = line_model("same_time").late_system().dynamics  # tau = 0.5; two halves make one period
    x, y, old = np.zeros((1, 1)), np.zeros((1, 1)), 1.0
    for new in (2.0, 1.0):
        x = step(x, np.array([[new]]), np.array([[0.1, old]]))
        x = step(x, np.array([[new]]), np.array([[0.0, new]]))
        for _ in range(2):
            y = step(y, np.array([[new]]), np.array([[0.0, new]]))
        old = new
    error = abs(x - y).item()
    assert 0.04 < error <= late_switch_error(nu, 0.1, 1.0, 1.0, mu=mu, switches=2)


def test_mode_gap_bounds_the_growth():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(SAFE.lo, SAFE.hi, (2, 20000, 2))
    e, gap = x - y, mode_gap(BOOST, M, SAFE)
    V = np.sqrt(np.einsum("ij,jk,ik->i", e, M, e))
    for P, Q in ((A1, A2), (A2, A1)):
        growth = np.einsum("ij,jk,ik->i", e, M, x @ P.T - y @ Q.T) / V
        assert growth.max() <= gap
    near = mode_gap(BOOST, M, SAFE, same_state=True)
    assert 0.409 < near < 0.41 < gap < 0.416
    two = mode_gap(BOOST, [M, 4 * M], SAFE)
    assert two == pytest.approx(2 * gap)
    with pytest.raises(ValueError, match="one matrix"):
        mode_gap(BOOST, [M, 4 * M], SAFE, same_state=True)
    with pytest.raises(ValueError, match="bounded"):
        mode_gap(BOOST, M, Box([0, 0], [1, np.inf]))


def test_same_sequence_of_modes_stays_within_the_bound():
    """Late and punctual line system, modes in turn: the error comes close to the bound."""
    m = line_model("same_time")
    step, delta0 = m.late_system().dynamics, 0.1
    bound = late_switch_error(2.0, delta0, 0.5, 1.0)
    rng = np.random.default_rng(1)
    for extreme in (False, True):
        x, y, old, worst = np.zeros((500, 1)), np.zeros((500, 1)), np.ones(500), 0.0
        for _ in range(40):
            new = rng.integers(1, 3, 500).astype(float)
            late = np.full(500, delta0) if extreme else rng.uniform(0, delta0, 500)
            x = step(x, new[:, None], np.column_stack([late, old]))
            y = step(y, new[:, None], np.column_stack([0 * late, old]))
            old, worst = new, max(worst, float(np.abs(x - y).max()))
        assert worst <= bound


# ------------------------------------------------------------------------- the relations


def play(m, steps, rng):
    """Play the relation move by move, plant against lattice model; the largest distance."""
    a, far = m.as_abstraction(), 0.0
    r, n, event = a.relation, len(m.domain.lo), m.compare == "by_event"
    q = int(rng.integers(m.n_points))
    x = m.points[q].copy()
    z, s = ((0.0, np.append(x, 0.0)), (0.0, q)) if event else (x, q)
    for _ in range(steps):
        assert r.witness.contains(z, s)
        out = a.abstract.output(s) if event else m.points[s]
        assert r.output_match.matches(a.concrete.output(z), out, r.precision)
        q = s[1] if event else s
        far = max(far, float(np.linalg.norm((z[1][:n] if event else z) - m.points[q])))
        ways = np.flatnonzero(m.successor[q] >= 0)
        if not len(ways):
            break
        u = int(rng.choice(ways))
        late = rng.choice([0.0, m.delta0, rng.uniform(0, m.delta0)])
        old = rng.integers(1, m.n_modes + 1)
        w = np.array([late] if event else [late, old], float)
        z = a.concrete.step(z, m.inputs[u], w)
        nxt = int(m.successor[q, u])
        s = (round(s[0] + m.tau, 9), nxt) if event else nxt
    return far


@pytest.mark.parametrize("compare", ["same_time", "by_event"])
def test_relation_holds_on_random_and_extreme_runs(compare):
    rng = np.random.default_rng(2)
    boost = build_late_switch_model(
        BOOST, SAFE, TAU, 0.02, eta=1e-3, certificate=CERT, compare=compare,
        flow_error_certified=True,
    )  # fmt: skip
    thirds = line_model(compare, delta0=0.2 / 3)
    assert thirds.delta0 >= 0.2 / 3
    for m, runs in ((boost, 40), (line_model(compare), 60), (thirds, 60)):
        far = [play(m, 40, rng) for _ in range(runs)]
        assert 0 < max(far) <= m.eps
        assert m.eps == pytest.approx(m.eps_delay + m.eps_grid)


def test_the_delay_part_is_reached_on_the_line():
    """Mode 1 chosen every time, mode 2 still running for the whole delay: the state tends to the
    model's minus exactly ``eps_delay``. Half of that part would be refuted."""
    m = line_model("same_time", eta=1e-4)
    step, x, y = m.late_system().dynamics, np.zeros((1, 1)), np.zeros((1, 1))
    for _ in range(60):
        x = step(x, np.array([[1.0]]), np.array([[m.delta0, 2.0]]))
        y = step(y, np.array([[1.0]]), np.array([[0.0, 2.0]]))
    assert abs(x - y).item() == pytest.approx(m.eps_delay, rel=1e-6)
    assert m.eps_delay <= late_switch_error(2.0, 0.1, 0.5, 1.0)


def test_without_delay_it_is_the_model_of_girard_pola_tabuada():
    for compare in ("same_time", "by_event"):
        m = line_model(compare, delta0=0.0)
        assert m.eps == pytest.approx(ONE.min_epsilon(0.01, 0.5)) and m.eps_delay == 0


def test_eps_and_eta_give_the_same_model():
    for compare in ("same_time", "by_event"):
        m = line_model(compare)
        args = (LINE, m.domain, 0.5, 0.1)
        back = build_late_switch_model(*args, eps=m.eps, certificate=ONE, compare=compare)
        assert back.eta == pytest.approx(m.eta)
        with pytest.raises(ValueError, match="alone need a precision above"):
            build_late_switch_model(*args, eps=0.9 * m.eps_delay, certificate=ONE, compare=compare)


# ------------------------------------------------------------------ controllers and goals


def test_safety_controller_with_late_switches():
    m = line_model("same_time")
    S = Box([-0.7], [0.7])
    ctrl = switched_safety_controller(m, S)
    assert ctrl.n_winning and ctrl.guarantee.status == "new_unproven"
    assert "R-0292" in str(ctrl.guarantee.to_dict())
    rng, step = np.random.default_rng(3), m.late_system().dynamics
    X = m.points[ctrl.winning].repeat(5, axis=0) + m.eps * 0.99 * rng.uniform(-1, 1)
    for _ in range(60):
        u, ok = ctrl.safe_inputs(X)
        assert ok.all() and S.contains(X).all()
        late = rng.choice([0.0, m.delta0], len(X))
        X = step(X, u, np.column_stack([late, 3 - u[:, 0]]))  # the other mode runs on


def test_reach_controller_meets_the_deadline_although_it_is_late():
    m = line_model("by_event", delta0=0.02)
    target = Box([0.4], [0.9])
    ctrl = switched_reach_controller(m, Box([-0.9], [0.9]), target)
    X = m.points[ctrl.winning]
    steps, rng = ctrl.entry_bound(X), np.random.default_rng(4)
    assert steps.max() >= 2
    plant = m.as_abstraction().concrete
    for x, J in zip(X, steps):
        z = (0.0, np.append(x, 0.0))
        while not target.contains(z[1][:1]):
            z = plant.step(z, ctrl.reach_input(z[1][None, :1])[0], rng.choice([[0.0], [0.02]]))
            assert z[0] <= J * m.tau + m.delta0 + 1e-9


def test_records_and_deadlines():
    same, event = (line_model(c).as_abstraction() for c in ("same_time", "by_event"))
    assert event.relation.precision.epsilon == TimedError(
        event.relation.precision.epsilon.value, TimeTolerance(late=0.1)
    )
    goal = eventually("target", 0, 5)
    assert carry_over(goal, event, inputs=()).on_model.specification == eventually("target", 0, 4.9)
    assert carry_over(goal, same, inputs=()).on_model is None  # both states at k tau
    nested = carry_over(always(eventually("target", 0, 5)), event, inputs=())
    assert nested.on_model.specification == always(eventually("target", 0, 4.9))
    assert {a.guarantees[0].status for a in (same, event)} == {"new_unproven"}
    assert "late_switch" in event.describe() and same.describe()
    for a in (same, event):
        assert not a.relation.two_sided and a.to_dict()
    assert not event.relation.witness.contains((0.3, np.array([0.0, 0.1])), (0.0, 90))


def test_refusals():
    args = (LINE, Box([-0.9], [0.9]), 0.5)
    for bad, match in (
        ({"delta0": 0.5, "eta": 0.01}, "shorter than the period"),
        ({"delta0": 0.1}, "give eps or eta"),
        ({"delta0": 0.1, "eta": 0.01, "eps": 1.0}, "give eps or eta"),
        ({"delta0": 0.1, "eta": 0.01, "compare": "later"}, "compare"),
        ({"delta0": 0.5 - 1e-14, "eta": 0.01, "compare": "by_event"}, "shorter"),
    ):
        with pytest.raises(ValueError, match=match):
            build_late_switch_model(*args, **bad, certificate=ONE)
    with pytest.raises(ValueError, match="12 decimals"):
        build_late_switch_model(*args[:2], 1 / 3, 0.1, eta=0.01, certificate=ONE,
                                compare="by_event")  # fmt: skip
    two = switched_certificate([A1, A2], P=[M, 2 * M])
    with pytest.raises(ValueError, match="one common function"):
        build_late_switch_model(BOOST, SAFE, TAU, 1e-4, eta=1e-3, certificate=two)
    with pytest.raises(ValueError, match="too long"):
        build_late_switch_model(
            [([[-30.0]], [0.0])] * 2, *args[1:], 0.4, eta=0.01,
            certificate=switched_certificate([[[-30.0]]] * 2, P=np.eye(1)),
        )  # fmt: skip
    for kw in ({"mu": 0.5}, {"alpha": 0}, {"switches": -1}, {"switches": 1.5}):
        with pytest.raises(ValueError):
            late_switch_error(1.0, 0.1, 0.5, 1.0, **kw)
    with pytest.raises(ValueError, match="give nothing"):
        line_model("same_time").as_abstraction(object())


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")
def test_comparison_entry():
    run = cmp.run_method("ddma.late_switches.safety", get("dcdc_boost"))
    assert run.status == "ok", run.message
    m = run.metrics
    assert 0 < m["safe_set_fraction"] < 0.339  # 33.9 % without delay
    assert m["invariance_violation_rate"] == 0
    assert 0 < m["precision_eps_delay"] < 0.004
