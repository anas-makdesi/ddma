"""Hybrid systems with steps of fixed length (ddma.core.system.hybrid,
ddma.core.finite_model.hybrid_finite)."""

import numpy as np
import pytest

import ddma
from ddma import RectangularPartition, UnboundedGrid
from ddma.core import (
    AffineReset,
    Box,
    HybridStep,
    HybridSystem,
    ModeJump,
    OracleFlow,
    PiecewiseSystem,
    RateFlow,
    StepRule,
    SwitchedSystem,
    TimeScope,
    UnionSet,
    build_hybrid_abstraction,
    time_scope,
)
from ddma.core.system.statespace import DiscreteTimeSystem, LinearSystem

OFF, ON = 0, 1
INF = np.inf


# ---------------------------------------------------------------------- the heater
def heater(order="jump_first"):
    """Temperature +1 degree per minute when on, -1 when off; a timer that must reach two
    minutes before the next switch; the temperature must stay in 18..22; one step a minute."""
    region = Box([18, 0], [22, INF])
    guard = Box([-INF, 2], [INF, INF])
    zero = AffineReset.assign(2, {1: 0.0})
    flows = (RateFlow([-1, 1]), RateFlow([1, 1]))
    H = HybridSystem(
        modes=["off", "on"],
        systems=tuple(f.system(region) for f in flows),
        jumps=(ModeJump("off", "on", guard, zero), ModeJump("on", "off", guard, zero)),
        flows=tuple(f.flow for f in flows),
        name="heater",
    )
    S = HybridStep(H, StepRule(order, period=1.0))
    X = UnboundedGrid([[18, 19, 20, 21, 22], [0, 1, 2, INF]])
    return S, flows, X


def run(S, z, orders):
    out = [(z[0], *z[1])]
    for a in orders:
        z = S.step(z, [a])
        out.append((z[0], *z[1]))
    return out


def test_heater_runs_in_both_orders():
    S, _, _ = heater()
    z = (OFF, np.array([19.0, 2.0]))
    assert run(S, z, [1, 0, 2, 0]) == [
        (OFF, 19, 2), (ON, 20, 1), (ON, 21, 2), (OFF, 20, 1), (OFF, 19, 2),
    ]  # fmt: skip
    S, _, _ = heater("flow_first")
    assert run(S, z, [0]) == [(OFF, 19, 2), (OFF, 18, 3)]
    assert run(S, z, [1]) == [(OFF, 19, 2), (ON, 18, 0)]
    with pytest.raises(ValueError, match="leaves the region"):
        S.step((OFF, np.array([18.0, 3.0])), [1])  # flow first: it is too late to switch


def test_heater_has_24_states_and_18_winning():
    S, flows, X = heater()
    A = build_hybrid_abstraction(S, X, flows=flows)
    assert (A.n_states, A.n_inputs) == (24, 3)
    C = ddma.safety(A, np.ones(24, bool))
    assert C.domain.sum() == 18
    lost = {(m, int(lo[0]), int(lo[1])) for m, lo, _ in map(A.cell_of, np.flatnonzero(~C.domain))}
    assert lost == {(ON, 20, 0), (ON, 21, 0), (ON, 21, 1), (OFF, 18, 0), (OFF, 19, 0), (OFF, 18, 1)}
    # brute force on points: the winning states are exactly the winnable ones
    pts = [
        (m, np.array([t + 0.5, c + 0.5]))
        for m in (0, 1)
        for t in (18, 19, 20, 21)
        for c in range(3)
    ]

    def survives(z, k):
        if k == 0:
            return True
        for a in (0, 1, 2):
            try:
                if survives(S.step(z, [a]), k - 1):
                    return True
            except ValueError:
                pass
        return False

    for z in pts:
        assert survives(z, 8) == C.domain[A.state_of(*z)]


def test_heater_closed_loop_and_all_times():
    S, flows, X = heater()
    A = build_hybrid_abstraction(S, X, flows=flows)
    goal = Box([18, -INF], [22, INF])
    B, scope = A.restrict(goal, "all_times")
    assert scope.all_times and np.array_equal(
        B.transitions.enabled_mask, A.transitions.enabled_mask
    )
    C = ddma.safety(B, B.states_inside(goal))
    assert C.domain.sum() == 18
    rng = np.random.default_rng(0)
    for q in np.flatnonzero(C.domain):
        m, lo, hi = A.cell_of(q)
        z = (m, rng.uniform(lo, np.minimum(hi, lo + 1)))
        for _ in range(20):
            p = rng.choice(C.allowed_inputs(A.state_of(*z)))
            z2 = S.step(z, A.rows[p])
            assert A.state_of(*z2) in A.transitions.successors(A.state_of(*z), p)
            z = z2
    # a tighter goal is met at the step instants of fewer steps than at all times
    B, scope = A.restrict(Box([19, -INF], [21, INF]), "jump_sides")
    assert scope.describe() == "at sampling instants (tau = 1) and on both sides of every jump"
    assert B.transitions.enabled_mask.sum() < A.transitions.enabled_mask.sum()


def test_heater_flow_first():
    S, flows, X = heater("flow_first")
    A = build_hybrid_abstraction(S, X, flows=flows)
    C = ddma.safety(A, np.ones(24, bool))
    # the timer may run up during the flow, so a jump ordered at timer 1 is possible, and the
    # corner cells where only an immediate switch helps are lost
    p = A.rows[:, 0].tolist().index(1)
    q = A.state_of("off", [20.5, 1.5])
    assert A.transitions.enabled_mask[q, p]
    assert not C.domain[A.state_of("off", [18.5, 2.5])]
    _check_random(A, 400)


def test_heater_record():
    S, flows, X = heater()
    ab = build_hybrid_abstraction(S, X, flows=flows).as_abstraction()
    assert ab.relation.kind == "feedback_refinement"
    g = ab.guarantees[0]
    assert g.status == "new_unproven" and g.results == ("R-0181",)
    assert ab.time_scope.kind == "sampling_instants" and ab.time_scope.period == 1.0
    assert ab.abstract.state_space.n == 24
    w = ab.relation.witness
    assert w.contains((ON, [20.5, 0.5]), w.abstract_state((ON, [20.5, 0.5])))
    assert not w.contains((ON, [30, 0.5]), 0)
    d = ab.to_dict()
    assert d["concrete"]["rule"]["order"] == "jump_first"


# ------------------------------------------------------- random check of the relation
def _check_random(A, n, events=None, seed=0):
    """Tries to refute the relation: from random states and enabled inputs, every run that the
    simulation finds must end in a successor cell."""
    rng = np.random.default_rng(seed)
    pairs = np.argwhere(A.transitions.enabled_mask)
    H = A.step.hybrid
    ends = 0
    for q, p in pairs[rng.integers(len(pairs), size=n)]:
        m, lo, hi = A.cell_of(q)
        R = H.regions[m]
        if hasattr(R, "lo"):
            lo, hi = np.maximum(lo, R.lo), np.minimum(hi, R.hi)
        lo = np.where(np.isfinite(lo), lo, np.minimum(hi, 0) - 5)
        x = rng.uniform(lo, np.minimum(hi, lo + 10))
        if A.state_of(m, x) != q:
            continue
        for ev in [None] + ([] if events is None else events(rng)):
            try:
                z = A.step.step((m, x), A.rows[p], event=ev)
            except ValueError:  # this run is not one of the system
                continue
            ends += 1
            assert A.state_of(*z) in A.transitions.successors(q, p)
    assert ends > n // 3


# -------------------------------------------------------------- jumps inside a step
def safety_switch():
    """A heater that a safety switch turns off at 21.5 degrees; nothing for the controller."""
    on, off = Box([15], [21.5]), Box([15], [25])
    flows = (RateFlow([-1.0]), RateFlow([1.0]))
    H = HybridSystem(
        modes=["off", "on"],
        systems=(flows[0].system(off), flows[1].system(on)),
        jumps=(ModeJump("on", "off", Box([21.5], [INF]), chosen_by="environment"),),
        flows=tuple(f.flow for f in flows),
    )
    X = (
        RectangularPartition([np.arange(15, 25.5, 0.5)]),
        RectangularPartition([np.arange(15, 22, 0.5)]),
    )
    return HybridStep(H, StepRule(period=1.0)), flows, X


def test_jump_inside_a_step_is_refused_or_computed():
    S, flows, X = safety_switch()
    A = build_hybrid_abstraction(S, X, flows=flows)
    q = A.state_of("on", [21.0])
    assert not A.transitions.enabled_mask[q, 0]
    assert "leave the region" in A.reasons[A.reason[q, 0]]
    assert A.transitions.enabled_mask[A.state_of("on", [19.0]), 0]
    B = build_hybrid_abstraction(S, X, flows=flows, inside="tubes")
    succ = B.transitions.successors(q, 0)
    # true end from 21: up to 21.5 after half a minute, then down to 21
    z = S.step((ON, np.array([21.0])), [0], event=(0, 0.5))
    assert z[0] == OFF and z[1] == pytest.approx([21.0])
    assert B.state_of(*z) in succ
    assert all(B.cell_of(s)[0] == OFF for s in succ)
    assert max(B.cell_of(s)[2][0] for s in succ) <= 22
    _check_random(B, 200, lambda rng: [(0, t) for t in np.linspace(0, 1, 41)])
    # the plain step without the switch would end at 22, outside the region
    with pytest.raises(ValueError, match="leaves the region"):
        S.step((ON, np.array([21.0])), [0])


def test_exit_without_an_open_jump_is_refused_even_with_tubes():
    S, flows, X = safety_switch()
    H = S.hybrid
    shut = ModeJump("on", "off", Box([-INF], [16.0]), chosen_by="environment")
    H2 = HybridSystem(H.modes, H.systems, H.regions, (shut,), H.flows)
    B = build_hybrid_abstraction(HybridStep(H2, S.rule), X, flows=flows, inside="tubes")
    assert not B.transitions.enabled_mask[B.state_of("on", [21.0]), 0]


def test_two_jumps_of_the_surroundings_are_refused():
    S, flows, X = safety_switch()
    H = S.hybrid
    back = ModeJump("off", "on", Box([-INF], [21.2]), chosen_by="environment")
    H2 = HybridSystem(H.modes, H.systems, H.regions, H.jumps + (back,), H.flows)
    step = HybridStep(H2, S.rule)
    with pytest.raises(ValueError, match="could jump twice in one step"):
        build_hybrid_abstraction(step, X, flows=flows, inside="tubes")
    A = build_hybrid_abstraction(step, X, flows=flows)  # refuses every such pair instead
    assert not A.transitions.enabled_mask[A.state_of("off", [18.0]), 0]
    low = ModeJump("off", "on", Box([-INF], [16.0]), chosen_by="environment")
    H3 = HybridSystem(H.modes, H.systems, H.regions, H.jumps + (low,), H.flows)
    B = build_hybrid_abstraction(HybridStep(H3, S.rule), X, flows=flows, inside="tubes")
    _check_random(B, 400, lambda rng: [(e, t) for e in (0, 1) for t in np.linspace(0, 1, 21)])


def test_controller_and_surroundings_in_one_step_are_refused():
    S, flows, X = safety_switch()
    H = S.hybrid
    order = ModeJump("off", "on")
    step = HybridStep(
        HybridSystem(H.modes, H.systems, H.regions, H.jumps + (order,), H.flows), S.rule
    )
    for inside in ("refuse", "tubes"):
        A = build_hybrid_abstraction(step, X, flows=flows, inside=inside)
        p = A.rows[:, 0].tolist().index(2)
        assert A.transitions.enabled_mask[A.state_of("off", [19.0]), p]
        q = A.state_of("off", [20.2])  # on, it reaches 21.5 within the minute
        assert "same step" in A.reasons[A.reason[q, p]]


# ------------------------------------------------- old mode records read both ways
def two_mode_switched(chosen_by):
    X = Box([-1, -1], [1, 1])
    U = Box([-1], [1])
    A = [np.array([[0.7, 0.2], [0.0, 0.6]]), np.array([[0.5, 0.0], [-0.4, 0.8]])]
    c = np.array([[0.13, -0.21], [-0.27, 0.11]]) * (1.5 if chosen_by == "control" else 0.3)
    systems = tuple(LinearSystem(A[i], np.array([[0.093], [0.051]]), X, U, c=c[i]) for i in (0, 1))
    return SwitchedSystem(2, systems, chosen_by=chosen_by), X


@pytest.mark.parametrize("chosen_by", ["control", "environment"])
def test_switched_system_both_ways(chosen_by):
    sw, X = two_mode_switched(chosen_by)
    step = HybridStep(HybridSystem.from_switched(sw))
    grid = RectangularPartition.uniform(X.lo, X.hi, [15, 15])
    us = np.linspace(-1, 1, 5)[:, None]
    A = build_hybrid_abstraction(step, grid, us)
    # the old way: one grid model per mode, the mode an input or a disturbance
    lo, hi = grid.cell_boxes(np.arange(225))
    n = 225
    good = Box([-0.65, -0.65], [0.65, 0.65])
    safe = np.all((lo >= -0.65) & (hi <= 0.65), axis=1)
    rows = {}
    for m, s in enumerate(sw.systems):
        for j, u in enumerate(us):
            a, b = s.successor_box(lo, hi, np.tile(u, (n, 1)), np.tile(u, (n, 1)))
            inside = np.all((a >= X.lo) & (b <= X.hi), axis=1)
            first, last = grid.box_to_cells(np.clip(a, -1, 1), np.clip(b, -1, 1))
            for q in range(n):
                rows[q, m, j] = (
                    {i * 15 + k for i in range(first[q, 0], last[q, 0] + 1)
                     for k in range(first[q, 1], last[q, 1] + 1)} if inside[q] else None
                )  # fmt: skip
    W = safe.copy()
    while True:

        def ok(q, m, j, W=W):
            return rows[q, m, j] is not None and all(W[s] for s in rows[q, m, j])

        if chosen_by == "control":
            new = [W[q] and any(ok(q, m, j) for m in (0, 1) for j in range(5)) for q in range(n)]
        else:
            new = [
                W[q] and any(all(ok(q, m, j) for m in (0, 1)) for j in range(5)) for q in range(n)
            ]
        if np.array_equal(new, W):
            break
        W = np.array(new)
    C = ddma.safety(A, A.states_inside(good))
    assert safe.sum() > W.sum() > 0
    assert np.array_equal(C.domain, np.concatenate([W, W]))
    # and point by point
    rng = np.random.default_rng(1)
    for _ in range(50):
        x, u = rng.uniform(-0.5, 0.5, 2), rng.uniform(-1, 1, 1)
        a, b = rng.integers(2, size=2)
        jump = next(
            (i for i, e in enumerate(step.hybrid.jumps) if (e.source, e.target) == (a, b)), None
        )
        if chosen_by == "control":
            z = step.step((a, x), [0 if jump is None else jump + 1, *u])
            y = sw.step(x, (b, u))
        else:
            z = step.step((a, x), [0, *u], event=None if jump is None else (jump, 0))
            y = sw.step(x, u, b)
        assert z[0] == b and np.array_equal(z[1], y)


def test_dcdc_grid_both_ways():
    from ddma.benchmarks import dcdc_boost as dc
    from ddma.core.bound.oracles import build_oracle_abstraction

    sw = dc.switched_system()
    X = Box([1.15, 5.45], [1.55, 5.85])
    x = np.array([1.35, 5.65])

    class Mode:
        """The affine step of one mode, read off the benchmark's own flow."""

        name, sources, margin = "mode", (), 1e-12

        def __init__(self, m):
            d = sw.systems[m].discretize(dc.TAU, substeps=20)
            f = lambda z: d.step(np.atleast_2d(z), np.zeros((1, 0)), np.zeros((1, 0)))[0]  # noqa: E731
            self.b = f(x)
            self.A = np.stack([f(x + e) - self.b for e in np.eye(2)], 1)

        def box_image(self, lo, hi, u):
            c, r = 0.5 * (lo + hi) - x, 0.5 * (hi - lo)
            y, s = c @ self.A.T + self.b, r @ np.abs(self.A).T
            return ddma.core.geometry.sets.widen(y - s, y + s, 1e-12)

        def assumption(self):
            return ddma.core.Assumption("mode_step")

    class Both(Mode):
        """The same two steps with the mode as an input value 0 or 1."""

        def __init__(self):
            self.parts = (Mode(0), Mode(1))

        def box_image(self, lo, hi, u):
            two = [p.box_image(lo, hi, u) for p in self.parts]
            pick = (np.asarray(u)[:, :1] == 1).astype(bool)
            return tuple(np.where(pick, two[1][i], two[0][i]) for i in (0, 1))

    grid = RectangularPartition.uniform(X.lo, X.hi, [100, 100])
    old = ddma.safety(
        build_oracle_abstraction(Both(), X, [[0.0], [1.0]], [100, 100]), np.ones(10_000, bool)
    )
    H = HybridSystem.from_switched(sw)
    H = HybridSystem(H.modes, H.systems, (X, X), H.jumps)
    tube = lambda lo, hi, u: (np.tile(X.lo, (len(lo), 1)), np.tile(X.hi, (len(lo), 1)))  # noqa: E731
    # the old method makes no claim between the instants: a tube that claims nothing new
    A = build_hybrid_abstraction(
        HybridStep(H, StepRule(period=dc.TAU)), grid,
        flows=[OracleFlow(Mode(m), tube) for m in (0, 1)],
    )  # fmt: skip
    new = ddma.safety(A, np.ones(20_000, bool))
    assert old.domain.sum() > 0
    assert np.array_equal(new.domain, np.concatenate([old.domain, old.domain]))


def piecewise():
    left, right = Box([-1.0], [0.05]), Box([0.05], [1.0])
    U = Box([-1], [1])
    systems = (
        LinearSystem([[0.5]], [[0.2]], left, U, c=[0.31]),
        LinearSystem([[-0.7]], [[0.2]], right, U, c=[0.13]),
    )
    return PiecewiseSystem(2, (left, right), systems, domain=Box([-1], [1]))


def test_piecewise_system_both_ways():
    P = piecewise()
    step = HybridStep(HybridSystem.from_piecewise(P), StepRule("flow_first"))
    X = [
        RectangularPartition([np.linspace(-1, 0.05, 8)]),
        RectangularPartition([np.linspace(0.05, 1, 8)]),
    ]
    us = np.array([[-1.0], [0.0], [0.9]])
    A = build_hybrid_abstraction(step, X, us)
    rng = np.random.default_rng(2)
    for _ in range(100):
        x, u = rng.uniform(-1, 1, 1), us[rng.integers(3)]
        m = int(P.region_of(x)[0])
        y = P.step(x, u)
        b = int(P.region_of(y)[0])
        jump = next(
            (i for i, e in enumerate(step.hybrid.jumps) if (e.source, e.target) == (m, b)), None
        )
        z = step.step((m, x), [0, *u], event=None if jump is None else (jump, 0))
        assert z[0] == b and np.array_equal(z[1], y)
        p = int(np.flatnonzero(us[:, 0] == u[0])[0])
        q = A.state_of(m, x)
        assert A.transitions.enabled_mask[q, p]
        assert A.state_of(*z) in A.transitions.successors(q, p)
    # the old finite model: all cells of the line in one grid, the mode read off the cell
    edges = np.concatenate([X[0].edges[0], X[1].edges[0][1:]])
    G = RectangularPartition([edges])
    lo, hi = G.cell_boxes(np.arange(14))
    for q in range(14):
        s = P.systems[int(q >= 7)]
        for p, u in enumerate(us):
            a, b = s.successor_box(lo[q], hi[q], u, u)
            first, last = G.box_to_cells(a, b)
            assert set(A.transitions.successors(q, p)) == set(range(first[0, 0], last[0, 0] + 1))


def test_piecewise_gap_blocks():
    P = piecewise()
    gap = PiecewiseSystem(2, (Box([-1.0], [0.05]), Box([0.4], [1.0])), P.systems, domain=P.domain)
    step = HybridStep(HybridSystem.from_piecewise(gap), StepRule("flow_first"))
    X = [
        RectangularPartition([np.linspace(-1, 0.05, 8)]),
        RectangularPartition([np.linspace(0.4, 1, 8)]),
    ]
    A = build_hybrid_abstraction(step, X, [[0.0]])
    q = A.state_of(0, [-0.3])  # ends near 0.16, in no region
    assert not A.transitions.enabled_mask[q, 0]
    assert A.transitions.enabled_mask[A.state_of(0, [-0.9]), 0]


def test_step_instants_are_an_assumption_in_continuous_time():
    S, flows, X = safety_switch()
    H = HybridSystem(
        S.hybrid.modes, S.hybrid.systems, (Box([15], [25]),) * 2, S.hybrid.jumps, S.hybrid.flows
    )
    step = HybridStep(H, StepRule(period=1.0, environment="step_instants"))
    A = build_hybrid_abstraction(step, X[0], flows=flows)
    names = {a.name: a for a in A.guarantee.assumptions}
    assert not names["synchronous_switching"].certified and A.guarantee.conditional()
    q = A.state_of("on", [21.7])
    assert {A.cell_of(s)[0] for s in A.transitions.successors(q, 0)} == {OFF, ON}
    _check_random(A, 200, lambda rng: [(0, 0.0)])
    B = build_hybrid_abstraction(HybridStep(H, StepRule(period=1.0)), X[0], flows=flows)
    assert all(a.certified for a in B.guarantee.assumptions)
    assert not B.transitions.enabled_mask[B.state_of("on", [21.0]), 0]


# ------------------------------------------------------------------------ the pieces
def test_unbounded_grid():
    X = UnboundedGrid([[0, 1, 2, INF], [-INF, 0, INF]])
    assert X.shape == (3, 2)
    assert X.index_of([[1.5, -7], [1e9, 3]]).tolist() == [2, 5]
    assert X.project([0]).hi.tolist() == [INF]
    assert X.cells_meeting(Box([1.5, -3], [INF, -1])).tolist() == [2, 4]
    for call in (X.lattice, lambda: X.cell_centers([[2, 0]])):
        with pytest.raises(ValueError):
            call()
    for bad in ([[0, INF, INF]], [[0, np.nan]], [[INF, 0]], [[2, 1, INF]]):
        with pytest.raises(ValueError):
            UnboundedGrid(bad)
    Y = UnboundedGrid([[0, 1, 2]])
    assert Y.lattice()[1].tolist() == [1.0] and Y.cell_centers([[0]]).tolist() == [[0.5]]


def test_rate_flow_rounds_outward():
    from fractions import Fraction as F

    rng = np.random.default_rng(3)
    for _ in range(200):
        x, r, t = rng.uniform(-3, 3), rng.uniform(-2, 2), rng.uniform(0.01, 2)
        b = np.array([[x]])
        f = RateFlow([r]).flow_box(b, b, np.zeros((1, 1), bool), None, t)
        exact = F(x) + F(t) * F(r)
        assert F(float(f.lo[0, 0])) <= exact <= F(float(f.hi[0, 0]))
        assert f.hi[0, 0] - f.lo[0, 0] < 1e-14
    f = RateFlow(([-1.0], [2.0])).flow_box(
        np.zeros((1, 1)), np.ones((1, 1)), np.ones((1, 1), bool), None, 0.5
    )
    assert (f.lo, f.hi, f.tube_lo, f.tube_hi) == (-0.5, 2, -0.5, 2) and f.open_hi.all()


def test_affine_reset():
    R = AffineReset([[1, 0], [0.1, -0.3]], [0, 0.7])
    rng = np.random.default_rng(4)
    lo, hi = np.array([[-1.0, 0.5]]), np.array([[2.0, 0.9]])
    a, b = R.box_image(lo, hi)
    y = R(rng.uniform(lo, hi, (500, 2)))
    assert np.all((y >= a) & (y <= b)) and a[0, 0] == -1 and b[0, 0] == 2
    assert R.open_image([[True, True]]).tolist() == [[True, False]]
    a, b = AffineReset.assign(2, {1: 0}).box_image([[1.0, 2.0]], [[3.0, INF]])
    assert (a.tolist(), b.tolist()) == ([[1, 0]], [[3, 0]])


def test_covered():
    from ddma.core.finite_model.hybrid_finite import _covered

    a, b = np.array([0.0, 0.0]), np.array([2.0, 1.0])
    left, right = Box([0, 0], [1, 1]), Box([1, 0], [2, 1])
    assert _covered(a, b, [left, right]) and _covered(a, b, [UnionSet([left, right])])
    assert not _covered(a, b, [left, Box([1.01, 0], [2, 1])])
    assert not _covered(a, b, [left])
    assert _covered(np.array([1.0, 0.0]), np.array([1.0, 1.0]), [left])


def test_time_scopes():
    S, _, _ = heater()
    assert time_scope(S).kind == "sampling_instants"
    assert time_scope(S.hybrid) is None
    assert "both sides" in TimeScope("jump_sides").describe()
    assert "order of events" in TimeScope("event_order").describe()


def test_refusals():
    S, flows, X = heater()
    H = S.hybrid
    with pytest.raises(ValueError, match="need a period"):
        HybridStep(H)
    until = HybridStep(H, StepRule("until_event"))
    with pytest.raises(NotImplementedError, match="until_event"):
        build_hybrid_abstraction(until, X, flows=flows)
    assert not until.rule.assumptions(H)[0].certified
    for bad in (0, 1.5):
        with pytest.raises(ValueError, match="max_jumps"):
            StepRule(period=1, max_jumps=bad)
    chance = HybridSystem(H.modes, H.systems, H.regions, (ModeJump(0, 1, chosen_by="chance"),))
    with pytest.raises(NotImplementedError, match="chance"):
        build_hybrid_abstraction(HybridStep(chance, S.rule), X, flows=flows)
    with pytest.raises(ValueError, match="does not cover"):
        build_hybrid_abstraction(S, RectangularPartition([[18, 22], [0, 5]]), flows=flows)
    with pytest.raises(ValueError, match="flows"):
        build_hybrid_abstraction(S, X)

    class Plain:
        def box_image(self, lo, hi, u):
            return lo, hi

    with pytest.raises(ValueError, match="no tube"):
        build_hybrid_abstraction(S, X, flows=OracleFlow(Plain()))
    d = DiscreteTimeSystem(lambda x, u, w: x, Box([0], [1]), Box(np.zeros(0), np.zeros(0)))
    with pytest.raises(TypeError):
        HybridSystem(2, (d, H.systems[0]))
    with pytest.raises(ValueError, match="two jumps"):
        T = safety_switch()[0]
        G = HybridSystem(
            T.hybrid.modes,
            T.hybrid.systems,
            T.hybrid.regions,
            T.hybrid.jumps + (ModeJump(0, 1),),
            T.hybrid.flows,
        )
        HybridStep(G, T.rule).step((0, np.array([19.0])), [2], event=(0, 0.1))


# ------------------------------------------------- cases found by the reviews (PR 330)
def _discrete(c, X, U=None, A=1.0):
    U = Box(np.zeros(0), np.zeros(0)) if U is None else U
    n_u = U.lo.size
    return LinearSystem([[A]], np.ones((1, n_u)) * 0.1, X, U, c=[c])


def test_two_jumps_at_one_instant_of_discrete_modes():
    X = Box([0.0], [3.0])
    s = _discrete(0.0, X)
    jumps = (ModeJump(0, 1, chosen_by="environment"), ModeJump(1, 2, chosen_by="environment"))
    H = HybridSystem(3, (s, s, s), jumps=jumps)
    grid = RectangularPartition([[0, 1, 2, 3]])
    for order in ("jump_first", "flow_first"):
        with pytest.raises(ValueError, match="twice in one step"):
            build_hybrid_abstraction(HybridStep(H, StepRule(order)), grid)
        rule = StepRule(order, environment="step_instants")
        A = build_hybrid_abstraction(HybridStep(H, rule), grid)
        assert A.guarantee.conditional()
    sw = SwitchedSystem(2, (s, s), chosen_by="environment")
    A = build_hybrid_abstraction(HybridStep(HybridSystem.from_switched(sw)), grid)
    assert not A.guarantee.conditional()  # it picks one mode per step by definition


def test_declared_inputs_and_disturbance_of_a_switched_system_are_kept():
    from ddma.core import Uncertainty

    X, U = Box([0.0], [3.0]), Box([-1.0], [1.0])
    s = _discrete(0.0, X, U)
    H = HybridSystem.from_switched(SwitchedSystem(2, (s, s), control_space=Box([-0.1], [0.1])))
    step = HybridStep(H)
    with pytest.raises(ValueError, match="not an input of any mode"):
        build_hybrid_abstraction(step, RectangularPartition([[0, 1, 2, 3]]), [[0.0], [1.0]])
    A = build_hybrid_abstraction(step, RectangularPartition([[0, 1, 2, 3]]), [[0.0], [0.1]])
    assert A.transitions.enabled_mask.any()
    assert not step.input_space.contains([0, 1.0])
    A.as_abstraction()

    def noisy(w):
        return LinearSystem([[1.0]], np.zeros((1, 0)), X, Box(np.zeros(0), np.zeros(0)),
                            E=[[1.0]], disturbance=Box([-w], [w]))  # fmt: skip

    s = noisy(0.01)
    wide = Uncertainty(support=Box([-1.5], [1.5]))
    H = HybridSystem.from_switched(SwitchedSystem(2, (s, s), mode_disturbance=wide))
    A = build_hybrid_abstraction(HybridStep(H), RectangularPartition([[0, 1, 2, 3]]))
    assert not A.transitions.enabled_mask.any()


def test_simulation_refuses_inputs_of_another_mode():
    X = Box([0.0], [3.0])
    s = (_discrete(0, X, Box([-1.0], [1.0])), _discrete(0, X, Box([5.0], [6.0])))
    S = HybridStep(HybridSystem(2, s, jumps=(ModeJump(0, 1),)))
    with pytest.raises(ValueError, match="not an input of mode 0"):
        S.step((0, [0.0]), [0, 5.5])
    assert S.step((0, [0.0]), [1, 5.5])[0] == 1


def test_oracle_period_and_tube_are_accounted_for():
    from ddma.core import DiscreteTime

    region = Box([0.0], [1.0])
    H = HybridSystem(1, (RateFlow([0.0]).system(region),))
    S = HybridStep(H, StepRule(period=1.0))
    grid = RectangularPartition.uniform([0], [1], [4])
    half = LinearSystem([[1.0]], np.zeros((1, 0)), region, Box(np.zeros(0), np.zeros(0)),
                        time=DiscreteTime(0.5))  # fmt: skip
    with pytest.raises(ValueError, match="step of 0.5"):
        build_hybrid_abstraction(S, grid, flows=OracleFlow(half, lambda lo, hi, u: (lo, hi)))

    class Wide:
        margin = 1e-2

        def box_image(self, lo, hi, u):
            return ddma.core.geometry.sets.widen(lo, hi, self.margin)

    A = build_hybrid_abstraction(S, grid, flows=OracleFlow(Wide(), lambda lo, hi, u: (lo, hi)))
    assert A.transitions.enabled_mask.all() and A.guarantee.conditional()
    names = {a.name for a in A.guarantee.assumptions}
    assert {"mode_tube", "oracle_period"} <= names
    # the margin of the end box is not taken off the tube
    B = build_hybrid_abstraction(
        S, grid, flows=OracleFlow(Wide(), lambda lo, hi, u: (lo, hi + 0.015))
    )
    assert B.transitions.enabled_mask[:, 0].tolist() == [True, True, True, False]


def test_bounds_are_asked_only_where_the_state_can_be():
    X = Box([0.0], [2.0])

    class Square:
        """x+ = x^2 / 2, valid on [0, 2] only."""

        def box_image(self, lo, hi, u):
            if np.any(lo < 0):
                raise ValueError("not valid here")
            return lo**2 / 2, hi**2 / 2

    s = DiscreteTimeSystem(lambda x, u, w: x**2 / 2, X, Box(np.zeros(0), np.zeros(0)))
    H = HybridSystem(2, (s, s), jumps=(ModeJump(0, 1, Box([1], [2]), AffineReset([[1]], [-1])),))
    A = build_hybrid_abstraction(
        HybridStep(H), RectangularPartition([[0, 1, 2]]), flows=OracleFlow(Square())
    )
    assert A.transitions.enabled_mask.astype(int).tolist() == [[1, 0], [1, 1], [1, 0], [1, 0]]


def test_dimensions_are_checked():
    X = Box([0, 0], [1, 1])
    f = RateFlow([1.0, 0.0])
    s = (f.system(X), f.system(X))
    with pytest.raises(ValueError, match="guard of jump 0"):
        HybridSystem(2, s, jumps=(ModeJump(0, 1, Box([0], [1])),))
    with pytest.raises(ValueError, match="reset of jump 0"):
        HybridSystem(2, s, jumps=(ModeJump(0, 1, None, AffineReset([[1.0]])),))


def test_old_grid_builder_refuses_unbounded_cells():
    from ddma.core.bound.oracles import build_oracle_abstraction

    class One:
        name, sources = "one", ()

        def box_image(self, lo, hi, u):
            return lo + 1, hi + 1

        def assumption(self):
            return ddma.core.Assumption("one")

    X = Box([0, 0], [5, INF])
    with pytest.raises(ValueError, match="bounded cells"):
        build_oracle_abstraction(One(), X, [[0.0]], UnboundedGrid([[0, 1, INF], [0, 1, INF]]))
    assert UnboundedGrid([[0, 2.0**60, INF]]).shape == (2,)


# ------------------------------------------------------- several jumps in one step (R-0230)
def thermostat(max_jumps, period=2.0, h=0.25):
    """A heater whose thermostat turns it off at 21.5 degrees and on again at 20.5; one degree
    per minute both ways. Nothing for the controller."""
    on, off = Box([18], [21.5]), Box([20.5], [23])
    flows = (RateFlow([-1.0]), RateFlow([1.0]))
    H = HybridSystem(
        modes=["off", "on"],
        systems=(flows[0].system(off), flows[1].system(on)),
        jumps=(
            ModeJump("on", "off", Box([21.5], [INF]), chosen_by="environment"),
            ModeJump("off", "on", Box([-INF], [20.5]), chosen_by="environment"),
        ),
        flows=tuple(f.flow for f in flows),
    )
    X = (
        RectangularPartition([np.arange(20.5, 23 + h / 2, h)]),
        RectangularPartition([np.arange(18, 21.5 + h / 2, h)]),
    )
    return HybridStep(H, StepRule(period=period, max_jumps=max_jumps)), flows, X


def test_thermostat_off_and_on_again_in_one_step():
    S, flows, X = thermostat(3)
    A = build_hybrid_abstraction(S, X, flows=flows, inside="tubes")
    assert A.transitions.enabled_mask.all()
    # on at 21: off after half a minute, on again one minute later, and back at 21
    z = S.step((ON, np.array([21.0])), [0], event=[(0, 0.5), (1, 1.5)])
    assert z[0] == ON and z[1] == pytest.approx([21.0])
    # the start cell 21 to 21.25 comes back to itself, up to the cell that touches it
    succ = A.transitions.successors(A.state_of("on", [21.1]), 0)
    assert [(m, lo[0], hi[0]) for m, lo, hi in map(A.cell_of, succ)] == [
        (ON, 21.0, 21.25), (ON, 21.25, 21.5),
    ]  # fmt: skip
    assert A.guarantee.results == ("R-0181", "R-0230") and not A.guarantee.conditional()
    # a goal that holds at all times from every state in it; off at exactly 21.5 is a state
    # too, so the goal goes one cell further than the thermostat
    goal = Box([20.5], [21.75])
    B, scope = A.restrict(goal, "all_times")
    C = ddma.safety(B, B.states_inside(goal))
    assert scope.all_times and np.array_equal(C.domain, A.states_inside(goal))
    # at 21.5 degrees the switch falls on the start, the middle and the end of the step
    assert S.step((ON, np.array([21.5])), [0], event=[(0, 0), (1, 1), (0, 2)])[0] == OFF
    with pytest.raises(ValueError, match="give the time"):
        S.step((ON, np.array([21.0])), [0], event=(0, None))
    for K, many in ((1, "twice"), (2, "more than 2 times")):
        S, flows, X = thermostat(K)
        with pytest.raises(ValueError, match=f"could jump {many} in one step.*Raise max_jumps"):
            build_hybrid_abstraction(S, X, flows=flows, inside="tubes")
    with pytest.raises(ValueError, match="3 jumps in one step, but max_jumps is 2"):
        S.step((ON, np.array([21.5])), [0], event=[(0, 0), (1, 1), (0, 2)])


def test_controller_and_thermostat_in_one_step():
    """The controller may turn the heater on early; the thermostat then turns it off, and on."""
    S, flows, X = thermostat(3)
    H = S.hybrid
    H = HybridSystem(H.modes, H.systems, H.regions, H.jumps + (ModeJump("off", "on"),), H.flows)
    for K, possible in ((1, False), (2, True)):
        A = build_hybrid_abstraction(
            HybridStep(H, StepRule(period=0.75, max_jumps=K)), X, flows=flows, inside="tubes"
        )
        p, q = A.rows[:, 0].tolist().index(3), A.state_of("off", [21.1])
        assert A.transitions.enabled_mask[q, p] == possible
        if not possible:
            assert "same step" in A.reasons[A.reason[q, p]]
    z = A.step.step((OFF, np.array([21.1])), [3], event=(0, 0.4))
    assert z[0] == OFF and z[1] == pytest.approx([21.15])
    assert A.state_of(*z) in A.transitions.successors(q, p)
    # at 20.5 the thermostat may be faster, and then the order cannot be carried out
    low = A.state_of("off", [20.6])
    assert not A.transitions.enabled_mask[low, p]


def test_jumps_without_end_stop_the_build():
    """Two modes that hand the state to each other at once: no max_jumps is enough."""
    X = Box([0.0], [1.0])
    f = RateFlow([0.0])
    jumps = (ModeJump(0, 1, chosen_by="environment"), ModeJump(1, 0, chosen_by="environment"))
    H = HybridSystem(2, (f.system(X),) * 2, jumps=jumps)
    for K in (1, 2, 5):
        with pytest.raises(ValueError, match="one too many"):
            build_hybrid_abstraction(
                HybridStep(H, StepRule(period=1.0, max_jumps=K)),
                RectangularPartition([[0, 1]]), flows=f, inside="tubes",
            )  # fmt: skip


def test_several_jumps_at_one_instant_of_discrete_modes():
    X = Box([0.0], [4.0])
    s = _discrete(0.0, X)
    up = AffineReset([[1.0]], [1.0])
    jumps = tuple(ModeJump(i, i + 1, Box([0], [3]), up, "environment") for i in (0, 1))
    H = HybridSystem(3, (s,) * 3, jumps=jumps)
    grid = RectangularPartition([[0, 1, 2, 3, 4]])
    for order in ("jump_first", "flow_first"):
        A = build_hybrid_abstraction(HybridStep(H, StepRule(order, max_jumps=2)), grid)
        succ = A.transitions.successors(A.state_of(0, [0.5]), 0)
        assert {A.cell_of(q)[0] for q in succ} == {0, 1, 2}
        z = A.step.step((0, [0.5]), [0], event=[(0, 0), (1, 0)])
        assert z[0] == 2 and z[1].tolist() == [2.5]
        assert A.step.step((0, [0.5]), [0], event=(0, None))[0] == 1  # no time is needed here
        assert A.step.disturbance.support.contains(((0,), None))
        once = StepRule(order, max_jumps=2, environment="step_instants")
        B = build_hybrid_abstraction(HybridStep(H, once), grid)
        succ = B.transitions.successors(B.state_of(0, [0.5]), 0)
        assert {B.cell_of(q)[0] for q in succ} == {0, 1}
        with pytest.raises(ValueError, match="at most once at an instant"):
            B.step.step((0, [0.5]), [0], event=[(0, 0), (1, 0)])


# -- all runs on a grid of points: rates -1, 0, 1 and everything else a multiple of 1/4
TICK = 0.25


class Plain:
    """Bounds that know the end and the tube of the whole step only."""

    def __init__(self, f):
        self.flow_box, self.assumptions = f.flow_box, f.assumptions


class Pieces(Plain):
    """Bounds that also know the tube between two times, but not when a set is met."""

    def __init__(self, f):
        super().__init__(f)
        self.tube_between = f.tube_between


def random_hybrid(rng, n):
    """A random system with two or three modes in the box from 0 to 3."""
    M = int(rng.integers(2, 4))

    def box(least):
        lo = rng.integers(0, 13 - least, n)
        return Box(lo * TICK, np.minimum(lo + least + rng.integers(0, 9, n), 12) * TICK)

    regions = [
        Box(np.zeros(n), np.full(n, 3.0)) if rng.random() < 0.5 else box(6) for _ in range(M)
    ]
    flows = [RateFlow(rng.integers(-1, 2, n).astype(float)) for _ in range(M)]
    jumps = []
    for _ in range(int(rng.integers(1, 5))):
        a, b = rng.choice(M, 2, replace=rng.random() < 0.2)
        guard = box(0)
        if rng.random() < 0.7:  # a wall of the region
            i, R = int(rng.integers(n)), regions[a]
            lo, hi = R.lo.copy(), R.hi.copy()
            lo[i] = hi[i] = (lo if rng.random() < 0.5 else hi)[i]
            guard = Box(lo, hi)
        reset = None
        if rng.random() < 0.6:
            reset = AffineReset.assign(n, {int(rng.integers(n)): float(rng.integers(13) * TICK)})
        by = "control" if rng.random() < 0.35 else "environment"
        jumps.append(ModeJump(int(a), int(b), guard, reset, by))
    H = HybridSystem(
        M, tuple(f.system(R) for f, R in zip(flows, regions)), tuple(regions), tuple(jumps),
        flows=tuple(f.flow for f in flows),
    )  # fmt: skip
    return H, flows


def all_runs(S, z, a):
    """The ends of all runs from the point ``z`` under the order ``a`` whose jumps fall on
    multiples of 1/4, or None when one of them blocks, lands outside a region or could make
    more than ``max_jumps`` jumps (R-0230, "possible")."""
    H, rule = S.hybrid, S.rule
    N, K, first = round(rule.period / TICK), rule.max_jumps, rule.order == "jump_first"
    anytime = rule.environment == "anytime"
    rate = [H.flow((m, np.zeros(H.systems[m].n_x)), None, 1.0)[1] for m in range(H.modes.n)]
    ends, seen = set(), set()

    class Bad(Exception):
        pass

    def go(m, x, k, used, theirs, ordered):
        """At tick ``k``; ``theirs``: jumps of the surroundings at the step instant."""
        if (m, x, k, used, theirs, ordered) in seen:
            return
        seen.add((m, x, k, used, theirs, ordered))
        p = np.array(x)
        at_instant = k == (0 if first else N)
        open_ = [
            i for i, e in enumerate(H.jumps)
            if e.chosen_by == "environment" and e.source == m and e.in_guard(p)
            and (anytime or (at_instant and theirs == 0))
        ]  # fmt: skip

        def jump(i, ordered):
            e = H.jumps[i]
            y = e.apply(p)
            if used == K or not H.regions[e.target].contains(y):
                raise Bad
            go(e.target, tuple(y), k, used + 1, theirs + (i in open_), ordered)

        for i in open_:
            jump(i, ordered)
        if a and not ordered and at_instant:  # now the order must be possible
            e = H.jumps[a - 1]
            if e.source != m or not e.in_guard(p):
                raise Bad
            jump(a - 1, True)
            return
        if k == N:
            ends.add((m, x))
            return
        y = p + TICK * rate[m]
        if H.regions[m].contains(y):
            go(m, tuple(y), k + 1, used, theirs, ordered)
        elif not open_:
            raise Bad

    try:
        go(z[0], tuple(z[1]), 0, 0, 0, False)
    except Bad:
        return None
    return ends


def check_all_runs(A, rng, n):
    """Every enabled pair is possible at the points tried, and all ends lie in successors.
    Returns the number of ends checked."""
    pairs = np.argwhere(A.transitions.enabled_mask)
    count = 0
    for q, p in pairs[rng.permutation(len(pairs))[:n]]:
        m, lo, hi = A.cell_of(q)
        R = A.step.hybrid.regions[m]
        lo, hi = np.maximum(lo, R.lo), np.minimum(hi, R.hi)
        x = lo + TICK * np.array([rng.integers(0, round(w / TICK) + 1) for w in hi - lo])
        if A.state_of(m, x) != q:
            continue
        ends = all_runs(A.step, (m, x), int(A.rows[p, 0]))
        assert ends is not None, (m, x, A.rows[p])
        succ = set(A.transitions.successors(q, p).tolist())
        for z in ends:
            assert A.state_of(*z) in succ, (m, x, A.rows[p], z)
        count += len(ends)
    return count


def random_case(rng):
    """A random step (rule and system) with its grid and bounds."""
    n = int(rng.integers(1, 3))
    H, flows = random_hybrid(rng, n)
    rule = StepRule(
        "jump_first" if rng.random() < 0.6 else "flow_first",
        period=float(rng.integers(2, 9) * TICK),
        max_jumps=int(rng.integers(1, 5)),
        environment="anytime" if rng.random() < 0.8 else "step_instants",
    )
    return HybridStep(H, rule), RectangularPartition([np.arange(0, 3.5, 0.5)] * n), flows


def test_all_runs_of_random_systems():
    rng = np.random.default_rng(5)
    built = ends = 0
    for _ in range(150):
        S, X, flows = random_case(rng)
        models = []
        for bounds in (flows, [Pieces(f) for f in flows], [Plain(f) for f in flows]):
            try:
                A = build_hybrid_abstraction(S, X, flows=bounds, inside="tubes")
            except ValueError as err:
                assert "one too many" in str(err)
                break
            ends += check_all_runs(A, rng, 15)
            models.append(A)
        built += len(models)
        for fine, coarse in zip(models, models[1:]):  # knowing less never gives a smaller model
            on = coarse.transitions.enabled_mask
            assert np.all(fine.transitions.enabled_mask[on])
            for q, p in np.argwhere(on)[::7]:
                assert np.isin(
                    fine.transitions.successors(q, p), coarse.transitions.successors(q, p)
                ).all()
    assert built > 150 and ends > 1500


def test_rate_flow_times():
    from fractions import Fraction as F

    f = RateFlow([1.0, -2.0])
    lo, hi = np.array([[0.0, 3.0]]), np.array([[0.5, 4.0]])
    hit, a, b = f.times_in(lo, hi, None, np.array([1.0, -INF]), np.array([1.25, 2.0]), 5.0)
    assert hit[0] and (a[0], b[0]) == (0.5, 1.25)  # the slow coordinate decides here
    assert not f.times_in(lo, hi, None, np.array([1.0, 3.5]), np.array([INF, INF]), 5.0)[0][0]
    T = f.tube_between(lo, hi, None, [0.5], [1.0])
    assert (T[0].tolist(), T[1].tolist()) == ([[0.5, 1.0]], [[1.5, 3.0]])
    rng = np.random.default_rng(6)
    for _ in range(300):  # rounded outward: compared with exact fractions
        r, x, s = rng.uniform(-3, 3, 3)
        f, z = RateFlow([r]), np.array([[x]])
        hit, a, b = f.times_in(z, z, None, np.array([s]), np.array([s]), 50.0)
        t = (F(s) - F(x)) / F(r)
        if 0 <= t <= 50:
            assert hit[0] and F(float(a[0])) <= t <= F(float(b[0])) and b[0] - a[0] < 1e-12 * b[0]
            c, d = f.tube_between(z, z, None, a, b)
            assert c[0, 0] <= s <= d[0, 0]
        elif t < -1e-9 or t > 50.1:
            assert not hit[0]


def test_oracle_flow_between():
    S, flows, X = thermostat(3)

    def flow(f, between):
        class End:
            tau = 2.0

            def box_image(self, lo, hi, u):
                F = f.flow_box(lo, hi, np.zeros(lo.shape, bool), None, 2.0)
                return F.lo, F.hi

        zeros = lambda lo: np.zeros(len(lo))  # noqa: E731
        return OracleFlow(
            End(),
            tube=lambda lo, hi, u: f.tube_between(lo, hi, None, zeros(lo), zeros(lo) + 2.0),
            between=(lambda lo, hi, u, a, b: f.tube_between(lo, hi, None, a, b))
            if between
            else None,
        )

    A = build_hybrid_abstraction(S, X, flows=[flow(f, True) for f in flows], inside="tubes")
    assert A.transitions.enabled_mask.all() and A.guarantee.conditional()
    # bounds of the whole step only: a next jump could always follow, so nothing is left
    A = build_hybrid_abstraction(S, X, flows=[flow(f, False) for f in flows], inside="tubes")
    q = A.state_of("on", [21.1])
    assert not A.transitions.enabled_mask[q, 0]
    assert "more than max_jumps" in A.reasons[A.reason[q, 0]]
    with pytest.raises(ValueError, match="beside a tube"):
        OracleFlow(flow(flows[0], False).oracle, between=lambda *a: None)
