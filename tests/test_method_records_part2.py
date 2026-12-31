"""System in, record out, part 2 (core change 2): the records of the static-map models, the
lattice models and the full-plant horizon grid, and the new core records they use."""

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma import benchmarks
from ddma.comparison._core import Context, _run_method, default_budget
from ddma.core import (
    Abstraction,
    Box,
    ContinuousTime,
    DeterministicTransitions,
    DiscreteTimeSystem,
    FiniteSet,
    FiniteTransitionSystem,
    IndexSet,
    InputPoints,
    ModelMap,
    PointOutput,
    ScaledOutput,
    SetValuedMap,
    UnknownMap,
    UnknownSystem,
    summarize_record,
)
from ddma.core.guarantee._views import lattice_as_abstraction


def _record(method, entry):
    """Run ``method`` on ``entry`` (quick budget) and return (run, record)."""
    b = benchmarks.get(entry)
    m = cmp.get_method(method)
    if m.access == "model":
        b = cmp.sampled_entry(b)
    run, out = _run_method(m, Context(b, default_budget(b.id)), True)
    assert run.status == "ok", run.message
    rec = out.record() if callable(out.record) else out.record
    return run, out, rec


# ----------------------------------------------------------------------------- core records


def test_unknown_map_and_model_map_are_static_records():
    Z = Box([0.0, 0.0], [1.0, 1.0])
    F = UnknownMap(Z, 1, Box([-0.1], [0.1]), name="F")
    assert F.n_z == 2 and F.capabilities() == () and F.disturbance.support.dim == 1
    d = F.to_dict()
    assert d["type"] == "unknown_map" and d["n_r"] == 1 and d["disturbance"] is not None

    class _M:
        def bounds(self, z):
            z = np.atleast_2d(z)
            return z[:, :1] - 1, z[:, :1] + 1

    S = ModelMap(Z, _M(), 1, name="S")
    lo, hi = S.bounds([0.5, 0.2])
    assert lo.shape == (1, 1) and float(hi[0, 0]) == 1.5
    assert S.to_dict()["model"] == "_M"
    with pytest.raises(TypeError):
        ModelMap(Z, object(), 1)
    with pytest.raises(ValueError):
        UnknownMap(None, 1)


def test_finite_transition_system_reads_the_finite_contract():
    succ = np.array([[1, -1], [0, 1]])
    pts = np.array([[0.0], [1.0]])
    T = FiniteTransitionSystem(
        DeterministicTransitions(succ), output_space=Box([0.0], [1.0]), output_map=PointOutput(pts)
    )
    assert isinstance(T.state_space, IndexSet) and len(T.state_space) == 2
    assert list(T.enabled(0)) == [0] and list(T.successors(1, 1)) == [1]
    assert np.array_equal(T.output(1), [1.0])
    assert T.to_dict()["model"] == "DeterministicTransitions"
    assert T.to_dict()["output"] == "point_output"


def test_input_points_and_scaled_output():
    ip = InputPoints([[0.5], [0.5], [1.0]])  # repeated points are allowed
    a = ip.concrete_inputs(None, None, 1)
    assert isinstance(a, FiniteSet) and np.array_equal(a.points, [[0.5]])
    assert ip.to_dict()["n_inputs"] == 3
    H = ScaledOutput([2.0, 4.0])
    assert np.allclose(H(np.array([[2.0, 2.0]])), [[1.0, 0.5]])


def test_summary_names_the_claim_of_a_record_without_relation():
    run, out, rec = _record("ddma.partitioned_simulating_map", "scalar_map_tac")
    s = summarize_record(rec)
    assert s.full and s.relations == ("",) and s.claims == ("model_containment",)
    assert s.describe() == "abstraction record (no relation, model_containment)"


# ----------------------------------------------------------------------------- static maps


@pytest.mark.parametrize(
    "method",
    [
        "ddma.minimal_simulating_map",
        "ddma.partitioned_simulating_map",
        "ddma.growth_map",
        "ddma.bounded_derivatives.two_matrix",
        "ddma.bounded_derivatives.lin_growth",
    ],
)
def test_map_models_relate_the_unknown_map_to_the_model(method):
    run, out, rec = _record(method, "scalar_map_tac")
    assert isinstance(rec, Abstraction) and rec.relation is None
    assert rec.guarantee.claim.kind == "model_containment"
    assert isinstance(rec.concrete, UnknownMap) and isinstance(rec.abstract, ModelMap)
    assert rec.abstract.model is out.result
    Z = benchmarks.get("scalar_map_tac").sets["Z"]
    assert np.array_equal(rec.concrete.domain.lo, Z.lo)
    # the abstract side gives the run's own bounds
    z = np.atleast_2d((np.asarray(Z.lo) + np.asarray(Z.hi)) / 2)
    lo, hi = rec.abstract.bounds(z)
    lo0, hi0 = out.result.bounds(z)
    assert np.allclose(lo.ravel(), np.ravel(lo0)) and np.allclose(hi.ravel(), np.ravel(hi0))
    rec.to_dict()


def test_model_track_map_record_has_the_entry_map_as_concrete():
    run, out, rec = _record("ddma.jacobian_image.points", "scalar_map_tac")
    assert isinstance(rec.concrete, SetValuedMap)
    assert rec.method.name == "ddma.JacobianBoundImage"
    assert rec.guarantee is out.result.guarantee


# ----------------------------------------------------------------------------- lattice models


def _check_lattice(rec, model_points):
    assert rec.relation.kind == "alternating_simulation" and rec.relation.left == "abstract"
    assert isinstance(rec.relation.interface, InputPoints)
    assert rec.guarantee.claim.relation is rec.relation
    T = rec.abstract
    assert isinstance(T, FiniteTransitionSystem) and isinstance(T.output_map, PointOutput)
    assert np.array_equal(T.output_map.points, model_points)
    rec.to_dict()


def test_pgt08_record():
    run, out, rec = _record("ddma.incremental_stability.safety", "thermal_two_zone")
    _check_lattice(rec, rec.abstract.model.points)
    assert rec.concrete.output_space is rec.abstract.output_space
    m = rec.abstract.model
    assert np.array_equal(rec.relation.interface.points, m.inputs)


def test_pt09_record_compares_scaled_outputs():
    run, out, rec = _record("ddma.linear_symbolic.safety", "thermal_two_zone")
    m = rec.abstract.model
    _check_lattice(rec, m.points)
    assert np.array_equal(rec.relation.interface.points, m.inputs[:, 0, :])
    if not np.all(m.scale == 1.0):
        assert isinstance(rec.concrete.output_map, ScaledOutput)
        x = np.atleast_2d(rec.concrete.state_space.lo)
        assert np.allclose(rec.concrete.output(x), x / m.scale)


def test_gpt10_record_answers_modes_with_the_entry_inputs():
    """The concrete side is the sampled entry as a core switched system (FP-6): symbolic mode
    p is answered by mode number p, which holds the entry's p-th input value."""
    from ddma.core import SwitchedSystem

    pytest.importorskip("cvxpy")
    run, out, rec = _record("ddma.switched_symbolic.safety", "dcdc_boost")
    _check_lattice(rec, rec.abstract.model.points)
    U = benchmarks.get("dcdc_boost").sets["U"]
    assert isinstance(rec.concrete, SwitchedSystem) and rec.concrete.n_u == 0
    assert np.array_equal(rec.relation.interface.points, [[0.0], [1.0]])
    assert np.array_equal(rec.concrete.mode_values, U.points)


def test_lattice_record_refuses_what_it_cannot_relate():
    from ddma.methods.incremental_stability import build_symbolic_model, incremental_certificate

    A = np.array([[0.5, 0.0], [0.0, 0.5]])
    c = incremental_certificate(A, A, time="discrete", P=np.eye(2))
    X = Box([-1.0, -1.0], [1.0, 1.0])
    m = build_symbolic_model(lambda P, u: P @ A.T, c, np.zeros((1, 1)), X, eps=0.4)
    sys_ = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x @ A.T, state_space=X, input_space=Box([0.0], [0.0])
    )
    rec = m.as_abstraction(sys_)
    assert rec.concrete is sys_
    with pytest.raises(ValueError, match="sampled"):
        m.as_abstraction(UnknownSystem(X, Box([0.0], [0.0]), time=ContinuousTime()))
    with pytest.raises(ValueError, match="outside"):
        m.as_abstraction(UnknownSystem(Box([-0.1, -0.1], [0.1, 0.1]), Box([0.0], [0.0])))
    with pytest.raises(ValueError, match="one concrete input"):
        lattice_as_abstraction(m, sys_, points=m.points, inputs=np.zeros((2, 1)), name="x")
    with pytest.raises(ValueError, match="needs the concrete system"):
        m.as_abstraction(None)


# ----------------------------------------------------------------------------- grids


def test_full_plant_horizon_grid_record():
    run, out, rec = _record("ddma.jacobian_image.full_state.horizon", "bas7_control")
    assert rec.relation.kind == "feedback_refinement"
    Xg = out.result.grid_box
    assert np.array_equal(rec.concrete.state_space.lo, Xg.lo)
    assert np.array_equal(rec.concrete.state_space.hi, Xg.hi)
    assert rec.abstract.abstraction is out.result.abstraction


def test_data_track_grid_records_state_the_entry_input_set():
    run, out, rec = _record("ddma.symbolic.flow_bound", "vehicle_reach_course")
    U = benchmarks.get("vehicle_reach_course").sets["U"]
    assert rec.concrete.input_space is U or np.array_equal(rec.concrete.input_space.lo, U.lo)


def test_review_fixes_tolerance_one_dimensional_points_and_scalar_modes():
    from ddma.methods.incremental_stability import build_symbolic_model, incremental_certificate

    A = np.array([[0.5, 0.0], [0.0, 0.5]])
    c = incremental_certificate(A, A, time="discrete", P=np.eye(2))
    X = Box([-1.0, -1.0], [1.0, 1.0])
    m = build_symbolic_model(lambda P, u: P @ A.T, c, np.zeros((1, 1)), X, eps=0.4)
    # a box that misses the end lattice points by rounding only still takes the record
    tiny = 1e-12
    Xs = Box([-1.0 + tiny, -1.0 + tiny], [1.0 - tiny, 1.0 - tiny])
    sys_ = DiscreteTimeSystem(
        dynamics=lambda x, u, w: x @ A.T, state_space=Xs, input_space=Box([0.0], [0.0])
    )
    rec = m.as_abstraction(sys_)
    assert rec.relation.interface.points.shape == (1, 1)
    # scalar inputs given as a 1-D array: one per symbolic input
    rec = lattice_as_abstraction(m, sys_, points=m.points, inputs=np.zeros(1), name="x")
    assert rec.relation.interface.points.shape == (1, 1)

    class _M:
        def bounds(self, z):
            assert z.shape[1] == 1
            return z - 1, z + 1

    S = ModelMap(Box([0.0], [1.0]), _M(), 1)
    lo, hi = S.bounds(np.array([0.1, 0.5, 0.9]))
    assert lo.shape == (3, 1)
