"""Steps of different length chosen by the controller (core change CR-7): the time domain,
the system with durations, stacked finite systems, grid abstractions with durations, time
costs and the per-step margin between the chosen instants (R-0073, R-0074)."""

import numpy as np
import pytest

import ddma
from ddma.core import (
    Box,
    DiscreteTime,
    Durations,
    ExplicitTransitions,
    LinearSystem,
    SampledFrom,
    StackedTransitions,
    TimeScope,
    duration_choosers,
    input_durations,
    keep_clear,
    register_duration_chooser,
    time_scope,
    with_durations,
)
from ddma.core.system.timedomain import ContinuousTime
from ddma.methods.durations import (
    DurationGridAbstraction,
    build_duration_abstraction,
    clear_between_instants,
    stack_durations,
)
from ddma.methods.symbolic import build_abstraction

# ----------------------------------------------------------------------------- records


def test_durations_record_sorted_and_checked():
    d = Durations((0.3, 0.2))
    assert d.values == (0.2, 0.3) and len(d) == 2
    assert d.describe() == "tau in {0.2, 0.3}, chosen by the controller"
    assert d.to_dict() == {"type": "durations", "values": [0.2, 0.3], "chooser": "controller"}
    for bad in ((), (0.0,), (-1.0,), (np.inf,), (0.2, 0.2)):
        with pytest.raises(ValueError):
            Durations(bad)
    with pytest.raises(ValueError):
        Durations((0.2,), chooser="nobody")


def test_system_chooser_has_its_own_builder():
    assert set(duration_choosers()) >= {"controller", "system"}
    assert duration_choosers()["controller"][0] and not duration_choosers()["system"][0]
    d = Durations((0.1, 0.2), chooser="system")
    with pytest.raises(NotImplementedError, match="cannot be part of the input"):
        d.require_built()
    with pytest.raises(NotImplementedError):
        stack_durations([_grid_part(0.1), _grid_part(0.2)], d)
    with pytest.raises(ValueError, match="already registered"):
        register_duration_chooser("controller", True, "again")


def test_discrete_time_durations():
    t = DiscreteTime(durations=(0.3, 0.2))
    assert t.durations == (0.2, 0.3) and t.period is None
    assert t.to_dict() == {"type": "discrete_time", "period": None, "durations": [0.2, 0.3]}
    assert DiscreteTime().to_dict() == {"type": "discrete_time", "period": None}
    assert t != DiscreteTime() and t == DiscreteTime(durations=(0.2, 0.3))
    assert repr(t) == repr(DiscreteTime())  # stored run keys hash repr strings
    with pytest.raises(ValueError):
        DiscreteTime(period=0.3, durations=(0.3,))
    with pytest.raises(ValueError):
        DiscreteTime(durations=(0.0,))


def test_time_scope_chosen_instants():
    t = DiscreteTime(durations=(0.2, 0.3), sampled_from=SampledFrom("exact", disturbance="none"))
    s = time_scope(t)
    assert s.kind == "chosen_instants" and s.durations == (0.2, 0.3) and s.period is None
    assert s.describe() == "at chosen instants (tau_k in {0.2, 0.3})"
    assert not s.all_times
    assert s.to_dict()["durations"] == [0.2, 0.3]
    assert "durations" not in TimeScope("sampling_instants", 0.3).to_dict()
    # an approximation is "steps", still with its durations
    approx = DiscreteTime(durations=(0.2,), sampled_from=SampledFrom("approximation"))
    assert time_scope(approx).kind == "steps" and time_scope(approx).durations == (0.2,)


# ----------------------------------------------------------------------------- the system

INTEGRATOR = LinearSystem(
    A=[[0.0]],
    B=[[1.0]],
    state_space=Box([0.0], [10.0]),
    input_space=Box([-1.0], [1.0]),
    time=ContinuousTime(),
    name="integrator",
)


def test_with_durations_steps_and_records():
    S = with_durations(INTEGRATOR, (1.0, 2.0))
    assert S.n_u == 2 and S.input_space.names == ("u", "tau")
    x = np.array([[1.0], [1.0], [3.0]])
    v = np.array([[1.0, 1.0], [1.0, 2.0], [-0.5, 2.0]])
    assert np.allclose(S.step(x, v), [[2.0], [3.0], [2.0]])
    assert S.time.durations == (1.0, 2.0)
    assert time_scope(S).kind == "chosen_instants"
    assert S.time.sampled_from.scheme == "numerical"
    with pytest.raises(ValueError, match="not one of"):
        S.step(np.array([1.0]), np.array([1.0, 1.5]))
    with pytest.raises(ValueError, match="continuous-time"):
        with_durations(S, (1.0,))


def test_with_durations_exact_flow():
    def flow(x, u, tau, w=None):
        return x + tau * u

    S = with_durations(INTEGRATOR, Durations((0.5,)), flow=flow)
    assert S.time.sampled_from.scheme == "exact"
    assert np.allclose(S.step(np.array([1.0]), np.array([1.0, 0.5])), [1.5])
    with pytest.raises(TypeError):
        with_durations(INTEGRATOR, (0.5,), flow=1.0)


# ----------------------------------------------------------------------------- stacked


def _explicit(rows, n_states, n_inputs):
    en = np.zeros((n_states, n_inputs), bool)
    lens = np.zeros(n_states * n_inputs, np.int64)
    idx = []
    for (q, p), succ in sorted(rows.items()):
        en[q, p] = True
        lens[q * n_inputs + p] = len(succ)
    for k in range(n_states * n_inputs):
        q, p = divmod(k, n_inputs)
        idx.extend(sorted(rows.get((q, p), ())))
    ptr = np.concatenate([[0], np.cumsum(lens)])
    return ExplicitTransitions(en, ptr, np.asarray(idx, np.int64))


def test_stacked_transitions_union_of_inputs():
    A = _explicit({(0, 0): [1], (1, 0): [2], (2, 0): [2]}, 3, 1)  # short steps
    B = _explicit({(0, 0): [2], (0, 1): [0, 1], (1, 1): [1]}, 3, 2)  # long steps
    S = StackedTransitions([A, B], durations=(0.2, 0.5))
    assert S.n_inputs == 3 and S.n_states == 3
    assert np.array_equal(S.input_durations, [0.2, 0.5, 0.5])
    assert S.part_of(2) == (1, 1)
    assert list(S.successors(0, 1)) == [2] and list(S.successors(0, 2)) == [0, 1]
    S.validate()
    ptr, idx = S.rows()
    for q in range(3):
        for p in range(3):
            assert list(idx[ptr[q * 3 + p] : ptr[q * 3 + p + 1]]) == list(S.successors(q, p))
    W = np.array([False, True, True])
    assert np.array_equal(S.all_in(W), np.hstack([A.all_in(W), B.all_in(W)]))
    target = np.array([False, False, True])
    win = S.reach_avoid(target)
    assert win.winning.all()  # 0 -> 2 by the long step, 1 -> 2 by the short one
    with pytest.raises(IndexError):
        S.part_of(3)
    with pytest.raises(ValueError):
        StackedTransitions([A, _explicit({(0, 0): [0]}, 1, 1)])
    with pytest.raises(ValueError):
        StackedTransitions([A, B], durations=(0.2,))
    assert StackedTransitions([A]).input_durations is None
    with pytest.raises(ValueError, match="no durations"):
        input_durations(StackedTransitions([A]))


def test_keep_clear():
    A = _explicit({(0, 0): [1], (1, 0): [2], (2, 0): [2], (0, 1): [2]}, 3, 2)
    unsafe = np.array([False, True, False])
    k = keep_clear(A, unsafe)
    assert k.tolist() == [[False, True], [False, False], [True, False]]
    with pytest.raises(ValueError):
        keep_clear(A, np.zeros(2, bool))


# ----------------------------------------------------------------------------- grids

X2 = Box([0.0, 0.0], [8.0, 8.0])
U2 = np.array([[u1, u2] for u1 in (-1.0, 0.0, 1.0) for u2 in (-1.0, 0.0, 1.0)])


def _grid_part(tau, X=X2, cells=(20, 20)):
    """Grid abstraction of the time-tau sampled planar integrator dx/dt = u (exact flow,
    growth bound r: the dynamics do not depend on the state)."""
    return build_abstraction(
        lambda x, u, w=None: x + tau * u, X, U2, cells, lambda r, u: np.asarray(r, float)
    )


def _cells_meeting(A, lo, hi):
    clo, chi = A.X.cell_boxes(np.arange(A.n_states))
    return np.all((clo <= hi) & (chi >= lo), axis=1)


def test_stack_durations_grid_matches_parts():
    parts = {t: _grid_part(t) for t in (0.5, 1.5)}
    A = stack_durations([parts[1.5], parts[0.5]], (1.5, 0.5))  # reordered by duration
    assert isinstance(A, DurationGridAbstraction)
    assert A.durations.values == (0.5, 1.5)
    assert A.n_inputs == 18 and A.U.points.shape == (18, 3)
    assert np.array_equal(input_durations(A), [0.5] * 9 + [1.5] * 9)
    assert A.n_transitions() == parts[0.5].n_transitions() + parts[1.5].n_transitions()
    for q in (0, 37, 200):
        for p in range(9):
            assert np.array_equal(A.successor_cells(q, p), parts[0.5].successor_cells(q, p))
            assert np.array_equal(A.successor_cells(q, 9 + p), parts[1.5].successor_cells(q, p))
    g = A.guarantee
    # no concrete record: nothing says the steps are values at the instants
    assert g.time_scope.kind == "steps" and g.time_scope.durations == (0.5, 1.5)
    assert "R-0073" in g.results and g.status == "published"
    assert len(g.depends_on) == 2  # each part's own guarantee is kept
    assert any(c.key == "janssens2025agile" for c in g.sources)
    with pytest.raises(ValueError, match="same grid"):
        stack_durations([parts[0.5], _grid_part(1.0, cells=(8, 8))], (0.5, 1.0))
    with pytest.raises(ValueError, match="one part per duration"):
        stack_durations([parts[0.5]], (0.5, 1.0))
    # a part that knows its period is checked against its duration
    timed = _grid_part(0.5)
    timed.time = DiscreteTime(0.5)
    with pytest.raises(ValueError, match="period 0.5 is paired with duration 1.5"):
        stack_durations([parts[0.5], timed], (0.5, 1.5))


def test_time_to_target_is_sum_of_durations():
    """Mixed durations never do worse than one duration alone (every single-duration
    controller is one of the mixed ones) [elementary]; here the long steps alone cannot land
    in the target, the mixed controller can."""
    T = (0.5, 1.5)
    parts = {t: _grid_part(t, cells=(20, 20)) for t in T}
    target = parts[0.5].cells_inside([6.0, 6.0], [7.2, 7.2])
    x0 = np.array([[0.3, 0.3]])
    values = {}
    for name, A in (
        ("0.5", stack_durations([parts[0.5]], (0.5,))),
        ("1.5", stack_durations([parts[1.5]], (1.5,))),
        ("both", stack_durations([parts[0.5], parts[1.5]], T)),
    ):
        C = ddma.optimal_control(
            A, ddma.cell_costs(A, target, step=input_durations(A)), "minimum_time"
        )
        values[name] = float(C.cost_bound(x0)[0])
        assert C.guarantee.status == "new_unproven"  # R-0068 (input cells, grids)
    assert values == {"0.5": 7.5, "1.5": np.inf, "both": 7.5}
    # the same value with a constant step on a one-duration abstraction
    A1 = stack_durations([parts[0.5]], (0.5,))
    C1 = ddma.optimal_control(A1, ddma.cell_costs(A1, target, step=0.5), "minimum_time")
    assert float(C1.cost_bound(x0)[0]) == values["0.5"]


def test_cell_costs_step_per_input_checked():
    A = stack_durations([_grid_part(0.5)], (0.5,))
    t = np.zeros(A.n_states, bool)
    t[-1] = True
    with pytest.raises(ValueError):
        ddma.cell_costs(A, t, step=np.ones(A.n_inputs + 1))
    with pytest.raises(ValueError):
        ddma.cell_costs(A, t, step=-np.ones(A.n_inputs))
    c = ddma.cell_costs(A, t, step=input_durations(A))
    assert c.checked and np.allclose(c.running[0], 0.5)
    # any other array is the user's own: recorded as given, not certified
    wrong = ddma.cell_costs(A, t, step=np.full(A.n_inputs, 0.1))
    assert not wrong.checked and "given by the user" in wrong.origin


def test_record_with_durations_system():
    flow = lambda x, u, tau, w=None: x + tau * u  # noqa: E731
    plane = LinearSystem(
        A=np.zeros((2, 2)),
        B=np.eye(2),
        state_space=X2,
        input_space=Box([-1.0, -1.0], [1.0, 1.0]),
        time=ContinuousTime(),
    )
    S = with_durations(plane, (0.5, 1.5), flow=flow)
    A = build_duration_abstraction(_grid_part, (0.5, 1.5), system=S)
    rec = A.as_abstraction()
    assert rec.concrete is S
    assert rec.time_scope.kind == "chosen_instants"
    assert rec.method.parameters["durations"] == [0.5, 1.5]
    with pytest.raises(ValueError, match="with these durations"):
        stack_durations([_grid_part(0.5)], (0.5,), system=with_durations(plane, (1.0,)))


def test_clear_between_instants_blocks_jumps_over_obstacles():
    """A step of 1.5 s at speed 1 jumps over a thin wall: safe at both instants, not in
    between. The per-step margin (R-0074) disables it; short steps keep more pairs."""
    plane = LinearSystem(
        A=np.zeros((2, 2)),
        B=np.eye(2),
        state_space=X2,
        input_space=Box([-1.0, -1.0], [1.0, 1.0]),
        time=ContinuousTime(),
    )
    wall = Box([3.9, 0.0], [4.1, 8.0])
    S = with_durations(plane, (0.5, 1.5), flow=lambda x, u, t, w=None: x + t * u)
    rule = clear_between_instants(plane, X2, wall)
    A = build_duration_abstraction(_grid_part, (0.5, 1.5), keep=rule, system=S)
    plain = build_duration_abstraction(_grid_part, (0.5, 1.5))
    assert set(rule.margins) == {0.5, 1.5}
    assert np.allclose(rule.margins[1.5].margin, 0.75)
    assert np.allclose(rule.margins[0.5].margin, 0.25)
    # from the cell [3, 3.5] x [2, 2.5], input (1, 0) for 1.5 s lands beyond the wall
    q = int(A.cell_of(np.array([[3.25, 2.25]]))[0])
    p_long = int(np.flatnonzero((A.U.points == [1.0, 0.0, 1.5]).all(axis=1))[0])
    assert plain.enabled[q, p_long]
    succ = plain.successor_cells(q, p_long)
    assert not _cells_meeting(plain, wall.lo, wall.hi)[succ].any()  # safe at the instants
    assert not A.enabled[q, p_long]
    en = A.enabled.reshape(A.n_states, 2, 9)
    assert en[:, 0].sum() > en[:, 1].sum()  # long steps need more room
    g = A.guarantee
    assert g.time_scope.between_samples is not None and g.time_scope.all_times
    assert "R-0074" in g.time_scope.between_samples.results
    assert g.time_scope.between_samples.status == "new_unproven"
    assert "between them" in g.time_scope.describe()
    # the all-times claim rests on R-0074 (new): the outer status says so
    assert "R-0074" in g.results and g.status == "new_unproven"
    # without a record linking the steps to the continuous-time system: no all-times claim
    bare = build_duration_abstraction(_grid_part, (0.5, 1.5), keep=rule).guarantee
    assert bare.time_scope.kind == "steps" and not bare.time_scope.all_times


def test_closed_loop_with_margin_stays_clear_between_instants():
    plane = LinearSystem(
        A=np.zeros((2, 2)),
        B=np.eye(2),
        state_space=X2,
        input_space=Box([-1.0, -1.0], [1.0, 1.0]),
        time=ContinuousTime(),
    )
    flow = lambda x, u, tau, w=None: x + tau * u  # noqa: E731
    S = with_durations(plane, (0.5, 1.5), flow=flow)
    wall = Box([3.9, 0.0], [4.1, 6.0])
    A = build_duration_abstraction(
        _grid_part, (0.5, 1.5), keep=clear_between_instants(plane, X2, wall), system=S
    )
    avoid = _cells_meeting(A, wall.lo, wall.hi)
    target = A.cells_inside([6.4, 0.0], [8.0, 1.6]) & ~avoid
    C = ddma.optimal_control(
        A, ddma.cell_costs(A, target, avoid, step=input_durations(A)), "minimum_time"
    )
    x = np.array([0.25, 0.25])
    assert C.cost_bound(x[None])[0] == 17.0  # 15.5 without the margin: the price of it
    elapsed = 0.0
    for _ in range(200):
        if C.stops_at(x):
            break
        q = int(A.cell_of(x[None])[0])
        v = A.U.points[C.policy[q]]
        for s in np.linspace(0.0, v[2], 31):  # dense check between the instants
            assert not wall.contains((x + s * v[:2])[None])[0]
        x = S.step(x, v)
        elapsed += v[2]
    assert C.stops_at(x) and elapsed <= 17.0 + 1e-9
