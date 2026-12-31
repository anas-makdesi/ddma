"""System in, record out (core change 2): ddma.core.guarantee.builders."""

import numpy as np
import pytest

from ddma.core import (
    Abstraction,
    Box,
    ContinuousTime,
    ContinuousTimeSystem,
    DiscreteTime,
    DiscreteTimeSystem,
    NoRecord,
    PointDynamics,
    Scope,
    Uncertainty,
    UnknownSystem,
    VectorField,
    as_system,
    is_system,
    no_record_kinds,
    record_of,
    register_no_record_kind,
    restrict,
    summarize_record,
)
from ddma.methods.symbolic import build_abstraction


def _f(x, u, w):
    return 0.5 * x + u + w


X, U = Box([-1.0], [1.0]), Box([-0.1], [0.1])


def test_bare_function_is_wrapped_and_a_record_is_kept():
    s = as_system(_f, state_space=X, input_space=U, disturbance=Box([-0.01], [0.01]))
    assert isinstance(s, DiscreteTimeSystem) and is_system(s) and not is_system(_f)
    assert s.n_w == 1 and np.allclose(s.step([0.2], [0.1], [0.0]), [0.2])
    assert as_system(s) is s and as_system(s, state_space=Box([-1.0], [1.0])) is s
    with pytest.raises(ValueError, match="differs"):
        as_system(s, state_space=Box([-2.0], [2.0]))
    with pytest.raises(ValueError, match="disturbance differs"):
        as_system(s, disturbance=Box([-1.0], [1.0]))
    assert as_system(s, disturbance=Uncertainty(Box([-0.01], [0.01])), n_w=1) is s
    with pytest.raises(ValueError, match="n_w"):
        as_system(s, n_w=2)
    with pytest.raises(ValueError, match="time"):
        as_system(s, time=DiscreteTime(0.5))
    with pytest.raises(ValueError, match="needs state_space"):
        as_system(_f, state_space=X)
    with pytest.raises(ValueError, match="discrete-time"):
        as_system(_f, state_space=X, input_space=U, time=ContinuousTime())
    with pytest.raises(TypeError):
        as_system(3.0)


def test_scope_refuses_what_a_method_does_not_cover():
    plain = DiscreteTimeSystem(_f, X, U, n_w=0)
    w_slot = DiscreteTimeSystem(_f, X, U, n_w=1)  # disturbance input, no stated bound
    unbounded = DiscreteTimeSystem(_f, X, U, disturbance=Box([-np.inf], [np.inf]))
    noisy = DiscreteTimeSystem(_f, X, U, n_w=0, measurement_noise=Box([-0.1], [0.1]))
    disturbed = DiscreteTimeSystem(_f, X, U, disturbance=Box([-0.01], [0.01]))
    lawonly = DiscreteTimeSystem(_f, X, U, n_w=1, disturbance=Uncertainty(distribution=object()))
    ct = ContinuousTimeSystem(_f, X, U, n_w=0)
    assert Scope().check(plain) is None and Scope().check(disturbed) is None
    assert "measurement noise" in Scope().check(noisy)
    assert "does not account" in Scope(disturbance="none").check(w_slot)
    assert "support set" in Scope().check(w_slot)
    assert Scope(disturbance="any").check(w_slot) is None
    assert "unbounded" in Scope().check(unbounded)
    assert Scope(measurement_noise="any").check(noisy) is None
    assert "does not account" in Scope(disturbance="none").check(disturbed)
    assert "support set" in Scope().check(lawonly)
    assert Scope(disturbance="any").check(lawonly) is None
    assert "discrete" in Scope().check(ct)
    assert Scope(time=("continuous",), needs=(VectorField,)).check(ct) is None
    assert "PointDynamics" in Scope(time=("continuous",), needs=(PointDynamics,)).check(ct)
    out = DiscreteTimeSystem(_f, X, U, n_w=0, output_space=X, output_map=lambda x: 2 * x)
    assert "output" in Scope(outputs="state").check(out)
    assert Scope(outputs="state").check(plain) is None
    from ddma.core import LinearSystem

    lin = dict(A=np.eye(2), B=np.eye(2), state_space=Box([-1.0] * 2, [1.0] * 2),
               input_space=Box([-1.0] * 2, [1.0] * 2))  # fmt: skip
    assert Scope(outputs="state").check(LinearSystem(**lin, C=np.eye(2))) is None
    zero_e = LinearSystem(**lin, E=np.zeros((2, 1)))  # a disturbance input that does not act
    assert zero_e.n_w == 1 and Scope(disturbance="none").check(zero_e) is None
    assert "output" in Scope(outputs="state").check(LinearSystem(**lin, C=np.eye(2)[:1]))
    with pytest.raises(ValueError, match="does not account"):
        as_system(disturbed, scope=Scope(disturbance="none"))
    for bad in ({"time": ("hybrid",)}, {"disturbance": "x"}, {"measurement_noise": "x"},
                {"outputs": "x"}):  # fmt: skip
        with pytest.raises(ValueError):
            Scope(**bad)
    assert Scope().frame is None and Scope().order is None  # reserved slots


def test_no_record_kinds_are_an_open_list():
    assert {"pending", "no_abstract_system", "design_helper"} <= set(no_record_kinds())
    with pytest.raises(ValueError, match="unknown no-record kind"):
        NoRecord("whatever", "x")
    with pytest.raises(ValueError, match="needs a reason"):
        NoRecord("pending", " ")
    with pytest.raises(ValueError, match="already registered"):
        register_no_record_kind("pending", "again")
    register_no_record_kind("test_kind_only", "for this test")
    try:
        assert NoRecord("test_kind_only", "r").describe() == "no record (test_kind_only): r"
    finally:
        from ddma.core.guarantee import builders

        builders._NO_RECORD_KINDS.pop("test_kind_only")


def _grid(system):
    def beta(r, u):  # x+ = x / 2 + u + w: the growth bound is r / 2 [elementary]
        return 0.5 * np.asarray(r, float)

    return build_abstraction(system, X, [[-0.1], [0.0], [0.1]], [8], beta)


def test_a_grid_builder_takes_the_system_and_gives_the_full_record():
    s = DiscreteTimeSystem(_f, X, U, n_w=1)
    abst = _grid(s)
    rec = record_of(abst)
    assert isinstance(rec, Abstraction) and rec.concrete is s
    assert rec.relation.kind == "feedback_refinement"
    summ = summarize_record(lambda: rec)  # a callable is called
    assert summ.full and summ.relations == ("feedback_refinement",)
    assert summ.describe() == "abstraction record (feedback_refinement)"
    fam = summarize_record((rec, rec))
    assert fam.describe() == "family of records (feedback_refinement, feedback_refinement)"
    assert record_of((rec,)) == (rec,)


def test_record_of_needs_a_record_or_a_reason():
    class Bare:
        pass

    class Stated:
        no_record = NoRecord("design_helper", "chooses cell widths only")

    with pytest.raises(TypeError, match="no Abstraction record"):
        record_of(Bare())
    assert record_of(Stated()).kind == "design_helper"
    assert summarize_record(Stated.no_record).describe().startswith("no record (design_helper)")
    with pytest.raises(TypeError):
        summarize_record("nothing")


def test_restrict_keeps_the_dynamics_on_a_smaller_state_set():
    s = DiscreteTimeSystem(_f, Box([-5.0], [5.0]), U, n_w=1, time=DiscreteTime(0.1))
    r = restrict(s, X)
    assert r.dynamics is s.dynamics and r.time == s.time and r.state_space is X
    assert r.initial is X and r.output_space is X
    assert restrict(s, Box([-5.0], [5.0])) is s
    with pytest.raises(ValueError, match="not inside"):
        restrict(s, Box([-6.0], [0.0]))
    assert restrict(s, Box([-6.0], [0.0]), allow_larger=True).state_space.lo[0] == -6.0
    s0 = DiscreteTimeSystem(_f, Box([-5.0], [5.0]), U, n_w=1, initial=Box([-0.5], [0.5]))
    assert restrict(s0, X).initial is s0.initial  # a start set inside the new set is kept
    s1 = DiscreteTimeSystem(_f, Box([-5.0], [5.0]), U, n_w=1, initial=Box([-3.0], [0.5]))
    assert restrict(s1, X).initial is X
    with pytest.raises(TypeError):
        restrict(type("S", (), {"state_space": Box([0.0], [1.0])})(), X)
    # an unknown system restricts the same way
    u = UnknownSystem(Box([-5.0], [5.0]), U)
    assert restrict(u, X).state_space is X
