"""Plans for a system with an unknown push that changes slowly (ddma.methods.drifting_offset)."""

import itertools
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    AffineFeedback,
    Box,
    CertificateNotProven,
    LinearSystem,
    NoSafePlan,
    Polytope,
    SetPlan,
    Uncertainty,
    UniformNoise,
    check_plan,
)
from ddma.methods.drifting_offset import (
    OffsetAlarm,
    OffsetController,
    OffsetModel,
    OffsetPlanner,
    _share_risk,
)

pytest.importorskip("cvxpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import tac2021_bujarbaruah as paper  # noqa: E402


def line(change=(-0.05, 0.05), noise=0.1, offsets=(-0.5, 0.5), x=1.0, u=1.0, c=None):
    """x+ = x + u + offset + w, |x| <= 1, |u| <= 1."""
    s = LinearSystem(
        [[1.0]], [[1.0]], Box([-x], [x]), Box([-u], [u]), E=[[1.0]], c=c,
        disturbance=UniformNoise([-noise], [noise]),
    )  # fmt: skip
    return OffsetModel(s, Box([offsets[0]], [offsets[1]]), Box([change[0]], [change[1]]))


def ends(known, j=0):
    b = known.offsets(j).box_hull()
    return [float(b.lo[0]), float(b.hi[0])]


# ---------------------------------------------------------------- what is known of the offset


def test_the_example_by_hand():
    """0 + 0 + offset + w = 0.45, so the offset was in [0.35, 0.55]; with the limit 0.5 and a change
    of 0.05 it is in [0.30, 0.5] now and in [0.25, 0.5] one step later."""
    known = line().start()
    assert ends(known) == pytest.approx([-0.5, 0.5])
    known = known.after([0.0], [0.0], [0.45])
    assert ends(known) == pytest.approx([0.30, 0.5], abs=1e-12)
    assert ends(known, 1) == pytest.approx([0.25, 0.5], abs=1e-12)
    # the next push is 0.25: offset in [0.15, 0.35], with the old limit in [0.30, 0.35]
    known = known.after([0.2], [-0.3], [0.15])
    assert ends(known) == pytest.approx([0.25, 0.40], abs=1e-12)
    assert known.steps == 2 and len(known.sides) == 4  # the number of rows never grows


def test_an_offset_that_can_only_fall():
    known = line(change=(-0.05, 0.0)).start().after([0.0], [0.0], [0.2])  # in [0.1, 0.3]
    assert ends(known) == pytest.approx([0.05, 0.3], abs=1e-12)
    assert ends(known, 3) == pytest.approx([-0.1, 0.3], abs=1e-12)


def test_the_border_is_no_alarm_and_beyond_it_is():
    start = line().start()
    known = start.after([0.0], [0.0], [0.6])  # offset 0.5 and noise 0.1, both at their limits
    assert ends(known)[0] == pytest.approx(0.45, abs=1e-12)
    with pytest.raises(OffsetAlarm):
        start.after([0.0], [0.0], [0.6 + 1e-9])
    known.after([0.0], [0.0], [0.35])  # 0.45 - 0.1
    with pytest.raises(OffsetAlarm):
        known.after([0.0], [0.0], [0.35 - 1e-9])
    with pytest.raises(OffsetAlarm):
        start.after([0.0], [0.0], [np.nan])


def test_the_true_offset_is_always_in_the_set():
    """A polytope of offsets, a sheared change, an offset that enters one of two states."""
    rng = np.random.default_rng(1)
    omega = Polytope([[1, 1], [-1, 0], [0, -1]], [1.0, 0.5, 0.5])
    change = Polytope.from_vertices([[0.05, 0.0], [-0.05, 0.02], [0.0, -0.05]])
    E = np.array([[1.0, -0.5], [0.0, 0.0]])
    s = LinearSystem(np.eye(2) * 0.9, [[1.0], [0.5]], Box([-9, -9], [9, 9]), Box([-1], [1]),
                     E=np.eye(2), disturbance=Box([-0.1, 0.0], [0.05, 0.1]))  # fmt: skip
    m = OffsetModel(s, omega, change, E)
    corners = change.vertices()
    for _ in range(5):
        known, x, th = m.start(), np.zeros(2), np.array([0.2, 0.1])
        for _ in range(15):
            u, w = rng.uniform(-1, 1, 1), np.where(rng.random(2) < 0.5, [-0.1, 0.0], [0.05, 0.1])
            x_next = s.A @ x + s.B @ u + E @ th + w
            known, x = known.after(x, u, x_next), x_next
            while True:  # at a corner of the change set, as long as the offset stays allowed
                new = th + corners[rng.integers(len(corners))] * rng.choice([0.0, 1.0])
                if omega.contains(new):
                    th = new
                    break
            assert np.all(m._known[0] @ th <= known.sides + 1e-12)
    with pytest.raises(OffsetAlarm):  # the second state sees no offset, only the noise
        m.start().after([0.0, 0.0], [0.0], [0.0, 0.2])


# ------------------------------------------------------------------------------------ plans


def test_the_first_input_by_hand():
    """At x = 1 the next state is at most 1 + u + 0.5 + 0.1, so u <= -0.6; after a step that shows
    an offset of at most -0.3, u <= 0.2 is enough."""
    m = line()
    p = OffsetPlanner(m, steps=1, K=[[-1.0]], R=[[1e4]])  # inputs are expensive: brake little
    assert p.plan([1.0]).v[0, 0] == pytest.approx(-0.6, abs=1e-4)
    known = m.start().after([0.0], [0.0], [-0.45])  # now in [-0.5, -0.3]
    assert p.plan([1.0], known).v[0, 0] == pytest.approx(-0.5, abs=1e-3)  # half of the way
    assert p.plan([1.0 + 1e-9]) is None and p.plan([-1.0]) is not None


def test_no_end_set_and_other_refusals():
    with pytest.raises(CertificateNotProven, match="no set"):
        OffsetPlanner(line(x=0.55), K=[[-1.0]])  # the push alone takes 0.6
    with pytest.raises(CertificateNotProven, match="stabilise"):
        OffsetPlanner(line(), K=[[0.5]])
    with pytest.raises(ValueError, match="rest"):
        OffsetPlanner(line(), x_s=[0.5], u_s=[0.1])
    with pytest.raises(ValueError, match="bounded"):
        line(offsets=(-np.inf, 0.5))
    with pytest.raises(ValueError, match="stay"):  # it would leave every bounded set
        line(change=(0.1, 0.2))
    line(change=(0.0, 0.2))
    with pytest.raises(ValueError, match="risk"):
        OffsetPlanner(line(), risk=1.0)
    with pytest.raises(ValueError, match="fit"):
        OffsetModel(line().system, Box([0, 0], [1, 1]), Box([0], [1]))


def test_the_end_set_can_be_touched_exactly():
    """|x| <= 0.6 is kept by u = -x exactly; there is no room at all, so it is refused, and with a
    little room it is found."""
    with pytest.raises(CertificateNotProven):
        OffsetPlanner(line(x=0.6), K=[[-1.0]])
    assert OffsetPlanner(line(x=0.601), K=[[-1.0]]).plan([0.0]) is not None


def _corners(s):
    """Corners of a box or a polytope."""
    if isinstance(s, Box):
        return np.array(list(itertools.product(*zip(s.lo, s.hi, strict=True))))
    return s.vertices()


def _worst(p, x, plan, known, trials=None):
    """The largest violation of any limit over the corners of noise and offsets."""
    m, s, worst = p.model, p.model.system, -np.inf
    sets = [[E @ t + s.E @ w for E in [m.E] for t in _corners(known.offsets(j))
             for w in _corners(m.noise)] for j in range(plan.steps)]  # fmt: skip
    if trials is None:
        runs = itertools.product(*sets)
    else:
        rng = np.random.default_rng(0)
        runs = ([S[rng.integers(len(S))] for S in sets] for _ in range(trials))
    (Hx, kx), (Hu, ku), (He, ke) = p._x_rows, p._u_rows, p._end_rows
    for d in runs:
        z = np.asarray(x, float)
        for k in range(plan.steps):
            u = plan.v[k] + sum((plan.M[k, i] @ d[i] for i in range(k)), np.zeros(s.n_u))
            worst = max(worst, np.max(Hu @ u - ku))
            z = s.A @ z + s.B @ u + s.c + d[k]
            worst = max(worst, np.max(Hx @ z - kx))
        worst = max(worst, np.max(He @ z - ke))
    return worst


def test_a_plan_holds_at_every_corner_and_a_changed_one_is_refused():
    p = paper.planner()
    p = OffsetPlanner(p.model, steps=2, K=p.K, R=[[10.0]])
    known = p.model.start().after([0, 0], [0], [0.45, 0.3])
    x = [-3.0, 0.2]
    plan = p.plan(x, known)
    top = _worst(p, x, plan, known)
    assert top <= 0
    known = p.model.start()
    far = p.plan([-3.2, -0.25], known)  # a limit is touched here up to the room
    assert -1e-4 < _worst(p, [-3.2, -0.25], far, known) <= 0
    sides = np.array([known.ahead(j) for j in range(2)])
    # recover multipliers from the last solve, then push the first input over the limit
    Y = [[np.maximum(y.value, 0) * r[:, None] / p._problem["norm"] for y in ys]
         for ys, r in p._problem["weights"]]  # fmt: skip
    assert p._check(np.array([-3.2, -0.25]), far.v, far.M, Y, sides) == pytest.approx(far.slack)
    for change in (0.01, -0.01):
        v = far.v + [[change], [0.0]]
        refused = p._check(np.array([-3.2, -0.25]), v, far.M, Y, sides) < 0
        moved = type(far)(v, far.M)
        assert refused or _worst(p, [-3.2, -0.25], moved, known) <= 0
    assert p._check(np.array([-3.2, -0.25]), far.v - 0.1, far.M, Y, sides) < 0
    bad = [[1.5 * y for y in ys] for ys in Y]  # wrong multipliers make the bound larger
    assert p._check(np.array([-3.2, -0.25]), far.v, far.M, bad, sides) < 0
    assert p._check(np.array([-3.2, -0.25]), far.v * np.nan, far.M, Y, sides) == -np.inf


def test_a_long_plan_with_a_polytope_of_offsets_a_constant_and_another_aim():
    omega = Polytope([[1, 1], [-1, 0], [0, -1]], [0.3, 0.2, 0.2])
    s = LinearSystem([[1.0, 0.5], [0.0, 1.0]], [[0.0], [1.0]], Box([-4, -2], [6, 2]),
                     Box([-2], [2]), E=[[0.0], [1.0]], c=[0.1, 0.0],
                     disturbance=Box([-0.05], [0.1]))  # fmt: skip
    m = OffsetModel(s, omega, Box([-0.02] * 2, [0.02] * 2), [[0.5, 0.0], [0.0, 1.0]])
    p = OffsetPlanner(m, steps=5, x_s=[1.0, -0.2], u_s=[0.0])
    known = m.start().after([0, 0], [0], [0.12, 0.1])
    for x in ([-3.5, 0.5], [5.5, 0.0], [1.0, -0.2]):
        plan = p.plan(x, known)
        assert _worst(p, x, plan, known, trials=300) <= 0
    # without disturbance the run ends near the aim
    control, x = OffsetController(p), np.array([-3.0, 0.0])
    for _ in range(40):
        x = s.A @ x + s.B @ control.act(x) + s.c
    assert np.allclose(x, [1.0, -0.2], atol=0.05)


def test_other_units_give_the_same_plan():
    p = paper.planner()
    s, T, su = p.model.system, np.array([1e3, 1e-2]), 1e2
    big = LinearSystem(
        s.A * T[:, None] / T, s.B * T[:, None] / su, Box([-5, -2.5] * T, [5, 2.5] * T),
        Box([-4 * su], [4 * su]), E=np.diag(T), disturbance=UniformNoise([-0.1] * 2, [0.1] * 2),
    )  # fmt: skip
    m = OffsetModel(big, p.model.offsets, p.model.change, np.diag(T))
    q = OffsetPlanner(m, steps=6, Q=np.diag(T**-2.0), R=[[10 / su**2]], K=p.K * su / T)
    a, b = p.plan(paper.START), q.plan(paper.START * T)
    assert np.allclose(a.v, b.v / su, atol=1e-3) and a.cost == pytest.approx(b.cost, rel=1e-4)


# ------------------------------------------------------------------------------------- runs


@pytest.mark.parametrize("fails", ["never", "later", "raises"])
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_safe_for_ever_against_the_worst_push(fails, sign, monkeypatch):
    """With the solver, without it after the first step, and with one that raises."""
    p = paper.planner()
    s, control, x = p.model.system, OffsetController(p), paper.START * sign
    solve, th, seen = p.plan, -0.5 * sign * np.ones(2), []
    for t in range(30):
        if fails != "never" and t == 1:

            def none(*_):
                if fails == "raises":
                    raise RuntimeError("no licence")

            monkeypatch.setattr(p, "plan", none)
        r = control.step(x)
        seen.append(r.source)
        assert s.input_space.contains(r.input) and not r.unexpected
        assert r.known.offsets().contains(th, tol=1e-9)
        x = s.A @ x + s.B @ r.input + th + 0.1 * np.sign(th)
        assert paper.X.contains(x)
        if t > 15:  # the push turns around as fast as it can
            th = np.clip(th + 0.05 * sign, -0.5, 0.5)
    if fails == "never":
        assert set(seen) == {"new"}
    else:
        assert seen == ["new"] + ["old"] * 5 + ["end"] * 24
    monkeypatch.setattr(p, "plan", solve)
    assert control.step(x).source == "new"


def test_a_broken_limit_is_reported_and_the_controller_starts_again():
    p = OffsetPlanner(line(), steps=3, K=[[-1.0]])
    control = OffsetController(p)
    r = control.step([0.0])
    control.step([r.input[0] + 0.45])
    r = control.step([-0.9])  # no offset within 0.05 of the last one explains this
    assert r.unexpected and r.source == "new" and ends(r.known) == pytest.approx([-0.5, 0.5])
    with pytest.raises(NoSafePlan):
        control.step([3.0])
    control.reset()
    with pytest.raises(NoSafePlan, match="no old one"):
        control.step([1.5])
    assert control.step([0.5]).source == "new"  # the step without an input is not counted
    with pytest.raises(ValueError, match="finite"):
        control.step([np.nan])


def test_the_end_rule_has_no_allowance_at_the_first_step():
    """x_2+ = 2 x_2 + u + offset + w with |u| <= 1.2 is kept from |x_2| <= 0.6 only. The other
    state is near a million; a tolerance that grows with it would accept 0.6005, and the run would
    leave after some steps."""
    for risk in (None, 0.2):
        s = LinearSystem(
            np.diag([0.5, 2.0]), [[0.0], [1.0]], Box([9e5, -10], [1.1e6, 10]),
            Box([-1.20001], [1.20001]), E=[[0.0], [1.0]], c=[5e5, 0.0],
            disturbance=UniformNoise([-0.1], [0.1]),
        )  # fmt: skip
        m = OffsetModel(s, Box([-0.5], [0.5]), Box([-0.05], [0.05]), [[0.0], [1.0]])
        p = OffsetPlanner(m, steps=3, K=[[0.0, -2.0]], x_s=[1e6, 0.0], risk=risk)
        control = OffsetController(p)
        with pytest.raises(NoSafePlan):
            control.step([1e6, 0.6005])
        assert control.step([1e6, 0.5999]).source in ("new", "end")


def test_a_lost_measurement_starts_a_new_run():
    """Two steps must not be read as one: 0.45 after two steps says little about the offset."""
    control = OffsetController(OffsetPlanner(line(), steps=2, K=[[-1.0]]))
    u = control.step([0.0]).input[0]
    for wrong in ([np.nan], ["n/a"], [10**400], [0.0, 0.0]):
        with pytest.raises((ValueError, OverflowError)):
            control.step(wrong)
        assert ends(control.step([u + 0.45]).known) == pytest.approx([-0.5, 0.5])

    def stop(*_):
        raise KeyboardInterrupt

    solve, control.planner.plan = control.planner.plan, stop
    with pytest.raises(KeyboardInterrupt):
        control.step([0.4])
    control.planner.plan = solve
    assert ends(control.step([0.4]).known) == pytest.approx([-0.5, 0.5])


def test_a_change_with_0_at_its_border():
    """Corners give rows with rounding errors such as -7e-18; 0 still belongs to the set."""
    s = LinearSystem(np.eye(2) * 0.5, np.eye(2), Box([-9, -9], [9, 9]), Box([-1, -1], [1, 1]),
                     E=np.eye(2), disturbance=Box([-0.1] * 2, [0.1] * 2))  # fmt: skip
    omega, rng = Box([-0.5] * 2, [0.5] * 2), np.random.default_rng(0)
    sets = [[[0, 0], [0.05, 0.02]], [[0, 0], [0.05, 0.03], [0.02, 0.07]]]
    sets += [np.vstack([[0, 0], rng.uniform(-0.1, 0.1, (n, 2))]) for n in (1, 2) for _ in range(20)]
    for corners in sets:
        m = OffsetModel(s, omega, Polytope.from_vertices(np.array(corners, float)))
        assert np.all(m._known[2] >= 0)
    for corners in ([[1e-6, 0], [0.05, 0.02]], [[0.01, 0.01], [0.05, 0.03], [0.02, 0.07]]):
        with pytest.raises(ValueError, match="stay"):
            OffsetModel(s, omega, Polytope.from_vertices(np.array(corners, float)))
    free = LinearSystem([[0.5]], [[1.0]], Box([-np.inf], [np.inf]), Box([-np.inf], [np.inf]),
                        E=[[1.0]], disturbance=Box([-0.1], [0.1]))  # fmt: skip
    with pytest.raises(CertificateNotProven, match="no limits"):
        OffsetPlanner(OffsetModel(free, Box([0], [1]), Box([0], [0.1])))


def test_limits_on_one_side_only():
    s = LinearSystem([[1.0]], [[1.0]], Box([-np.inf], [1.0]), Box([-np.inf], [np.inf]), E=[[1.0]],
                     disturbance=Box([-0.1], [0.1]))  # fmt: skip
    p = OffsetPlanner(OffsetModel(s, Box([-0.5], [0.5]), Box([-0.05], [0.0])), K=[[-0.8]])
    assert p.plan([1.0]).v[0, 0] <= -0.6 + 1e-9 and p.plan([-50.0]) is not None


def test_weights():
    m = paper.model()
    p = OffsetPlanner(m, Q=np.diag([1.0, 0.0]), R=[[1.0]], K=paper.gain(2.0))  # only x_1 counts
    assert p.plan(paper.START) is not None
    for Q in ([[1.0, 0.5], [0.0, 1.0]], np.diag([1.0, -1.0]), [[1.0]]):
        with pytest.raises(ValueError, match="Q"):
            OffsetPlanner(m, Q=Q, K=paper.gain(2.0))


def test_the_guarantee():
    g = paper.planner().guarantee
    assert g.claim.kind == "specification_satisfied" and "R-0406" in g.results
    assert {a.name for a in g.assumptions} == {"offset", "noise"} and not g.conditional()
    h = paper.planner(0.4).guarantee
    assert (h.claim.probability, h.claim.horizon) == (0.6, 1)
    assert "noise law" in {a.name for a in h.assumptions}


def test_a_planner_can_be_stored():
    p = paper.planner()
    a = p.plan(paper.START)
    b = pickle.loads(pickle.dumps(p)).plan(paper.START)
    assert np.allclose(a.v, b.v, atol=1e-6)


def test_the_knowledge_as_a_schedule_for_check_plan():
    """From x = 1 with the input -0.1 per step: too little for every offset, enough for one that
    was measured to be in [-0.5, -0.3] and rises by 0.05 per step at most."""
    m = line(x=1.0)
    known = m.start().after([0.0], [0.0], [-0.45])
    end = OffsetPlanner(m, steps=1, K=[[-1.0]]).end
    rules = [AffineFeedback([[-1.0]], [0.4])] * 2  # next state 0.4 + offset + w
    for k, good in ((known.schedule(2), True), (m.start().schedule(2), False)):
        plan = SetPlan.forward(k, Box([1.0], [1.0]), rules, first_step=k.first)
        top = float(plan.sets[1].hi[0])
        assert top == pytest.approx(0.2 if good else 1.0, abs=1e-9)
        safe = Box([-1.0], [0.9 + 1e-9]) if not good else Box([-1.0], [1.0])
        if good:
            proven = check_plan(k, plan, safe, end, first_step=k.first)
            assert proven.guarantee.claim.kind == "specification_satisfied"
        else:
            with pytest.raises(CertificateNotProven):
                check_plan(k, plan, safe, first_step=k.first)


# ------------------------------------------------------------------------- with a small risk


def test_how_the_risk_is_shared():
    """Two opposite limits can't both be in reach of one step, so a coordinate counts once."""
    m = paper.model()
    H, k = np.vstack([np.eye(2), -np.eye(2)]), np.array([5, 2.5, 5, 2.5])
    assert np.allclose(_share_risk(H, k, m.noise_push, 0.4), 0.2)
    k[1] = k[3] = 0.09  # the strip is narrower than the noise: both can be broken
    assert np.allclose(_share_risk(H, k, m.noise_push, 0.3), 0.1)
    p = OffsetPlanner(m, paper.X, K=paper.gain(2.0), risk=0.4)  # the same limits given twice
    assert np.allclose(p._last, 0.06) and len(p.risks) == 4  # 0.1 - 0.2 * 0.2


def test_the_risk_is_kept_at_every_step_and_used():
    """The chance of a miss at each step, computed from the true offset and the known law."""
    p, used = paper.planner(0.4, weight=0.01), 0.0
    s, rng = p.model.system, np.random.default_rng(3)
    H, k = np.vstack([np.eye(2), -np.eye(2)]), np.r_[paper.X.hi, -paper.X.lo]
    for _ in range(4):
        control, x, th = OffsetController(p), paper.START, np.array([0.5, 0.5])
        for _ in range(8):
            u = control.step(x).input
            assert abs(u[0]) <= 4
            mean = s.A @ x + s.B @ u + th
            miss = np.clip((H @ mean + 0.1 - k) / 0.2, 0, 1)
            assert miss.max() <= 0.2 + 1e-9 and miss.sum() <= 0.4
            used = max(used, miss.max())
            x = mean + rng.uniform(-0.1, 0.1, 2)
            th = np.maximum(th - 0.05, -0.5)
    assert used > 0.19  # at the first step the offset is at its limit
    # by hand: x_2 = 1.3 * (-0.25) + u + 0.5 + 0.06 <= 2.5
    assert p.plan(paper.START).v[0, 0] == pytest.approx(2.265, abs=1e-3)


def test_a_risk_needs_the_law_of_the_noise():
    m = line()
    s = LinearSystem([[1.0]], [[1.0]], Box([-1], [1]), Box([-1], [1]), E=[[1.0]],
                     disturbance=Box([-0.1], [0.1]))  # fmt: skip
    boxed = OffsetModel(s, m.offsets, m.change)
    with pytest.raises(TypeError, match="law"):
        OffsetPlanner(boxed, K=[[-1.0]], risk=0.1)
    known = OffsetPlanner(boxed, K=[[-1.0]], risk=0.1, quantile=lambda a, q: abs(a[0]) * 0.02)
    assert np.allclose(known._last, 0.02)


def test_the_law_given_next_to_its_box():
    s, box = paper.model().system, Box([-0.1] * 2, [0.1] * 2)

    def planner(law):
        d = Uncertainty(support=box, distribution=law)
        q = LinearSystem(s.A, s.B, s.state_space, s.input_space, E=np.eye(2), disturbance=d)
        m = OffsetModel(q, paper.model().offsets, paper.model().change)
        return OffsetPlanner(m, K=paper.gain(2.0), risk=0.4)

    assert np.allclose(planner(UniformNoise(box))._last, 0.06)
    with pytest.raises(TypeError, match="law"):  # the law and the box contradict each other
        planner(UniformNoise([-0.2] * 2, [0.2] * 2))


# ----------------------------------------------------------------------------- the paper


def test_the_printed_example():
    """Three checks by hand; see the script and docs/methods/bujarbaruah2019adaptive.md."""
    q = paper.printed_numbers()
    # rest under u = K x: x = (I - A_K)^-1 (0.5, 0.5)
    K = paper.gain(10.0)
    assert np.allclose(K, [[-0.29907, -1.36205]], atol=1e-5)
    a, b, c, d = -0.2, -1.5, 0.29907, 1.06205
    assert q["rest"][0] == pytest.approx(0.5 * (d - b) / (a * d - b * c), abs=1e-3) and a < 0
    assert q["rest"][0] > 5.4 and q["least"] == pytest.approx(1.8533, abs=1e-3)
    assert q["second"] > 1.9 and q["most"] == 191.25
    for risk in (None, 0.4):
        with pytest.raises(CertificateNotProven, match="no set"):
            paper.planner(risk, r=10.0)
    assert paper.planner().plan(paper.START).v[0, 0] >= q["least"]


def test_runs_of_the_printed_system():
    p = paper.planner()
    for seed in range(2):
        r = paper.run(p, seed)
        assert r["known"] and r["outside"] == 0 and r["sources"] == {"new"}
