"""One grid-abstraction class for every grid method (core-usage audit, 2026-12-08; final
pass FP-4, 2026-12-12: SymbolicAbstraction and the bounded-derivative grid are forms too).

The data-driven grid abstractions of Ajeleye et al. 2023 and Kazemi et al. 2024 are
subclasses of :class:`ddma.methods.symbolic.GridAbstraction`, so code written for one grid
abstraction (cell masks, successor cells, the finite system, the relation) works for all.
"""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, FiniteDynamics, has  # noqa: E402
from ddma.core.finite_model.rectangular import RectangularPartition  # noqa: E402
from ddma.methods.growth_bound import (  # noqa: E402
    GrowthBoundAbstraction,
    LipschitzBounds,
    build_growth_bound_abstraction,
)
from ddma.methods.scenario_growth import (  # noqa: E402
    FlowLipschitz,
    ScenarioGrowthAbstraction,
    build_scenario_abstraction,
)
from ddma.methods.symbolic import (  # noqa: E402
    GridAbstraction,
    LipschitzGrowthBound,
    build_abstraction,
)

P = np.array([[0.9, 0.05], [0.0, 0.8]])
TAU = 0.1


def _sim3(x, u, w):
    return x @ P.T + u + 0.1 * w


def _ajeleye():
    from scipy.linalg import expm

    A = np.array([[-0.5, 0.3], [0.1, -0.4]])
    Pa = expm(A * 0.2)
    G = np.linalg.solve(A, Pa - np.eye(2))
    lip = LipschitzBounds(np.abs(Pa).sum(1).max(), np.abs(G).sum(1).max())
    X = RectangularPartition.uniform([-1, -1], [1, 1], [20, 20])
    return build_growth_bound_abstraction(
        lambda x, u: x @ Pa.T + u, X, [[0.0, 0.0], [0.05, 0.0]], [0.1, 0.1], 0.2, lip, k=4
    )


def _grids():
    X = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    inputs = np.array([[0.0, 0.0], [0.05, 0.0]])
    a = _ajeleye()
    s = build_scenario_abstraction(
        _sim3, X, inputs, [0.01, 0.01], TAU, FlowLipschitz(1.0), 0.1, 0.1,
        rng=np.random.default_rng(0), n_samples=30,
    )  # fmt: skip
    r = build_abstraction(
        lambda x, u, w: x @ P.T + u,
        Box([0, 0], [1, 1]),
        inputs,
        [4, 4],
        LipschitzGrowthBound(np.zeros((2, 2)), TAU),
    )
    return a, s, r


def test_every_grid_method_returns_a_grid_abstraction():
    a, s, r = _grids()
    assert isinstance(a, GrowthBoundAbstraction) and isinstance(a, GridAbstraction)
    assert isinstance(s, ScenarioGrowthAbstraction) and isinstance(s, GridAbstraction)
    assert isinstance(r, GridAbstraction)
    for g in (a, s, r):
        T = g.finite_system()
        assert has(T, FiniteDynamics)
        # the shared successor-cell and mask methods agree with the index boxes
        q, p = map(int, np.argwhere(g.enabled)[0])
        cells = g.successor_cells(q, p)
        assert np.array_equal(cells, np.sort(T.successors(q, p)))
        assert g.n_transitions() == sum(
            g.successor_cells(i, j).size for i, j in zip(*np.nonzero(g.enabled))
        )
        lo, hi = g.X.cell_boxes([0])
        assert g.cells_inside(g.X.lo, g.X.hi).all() and g.cells_inside(lo[0], hi[0]).sum() == 1
        # the relation is one object, so a guarantee and an abstraction record can share it
        assert g.relation is g.relation
        assert g.guarantee.claim.relation is g.relation
    # per-pair radii stay under the subclasses' own names; the shared (p, n) radius is unset
    assert a.radius is None and s.radius is None and r.radius.shape == (2, 2)
    assert a.reach.shape == (400, 2, 2) and a.assumption is None and s.how == ""
    # the sampling period is kept by the data-driven classes
    assert a.finite_system().time.period == 0.2 and s.finite_system().time.period == TAU


# ------------------------------------------------------------------ the record view


def test_every_grid_abstraction_has_a_record_view():
    from ddma import core

    for g in _grids():
        rec = g.as_abstraction()
        assert isinstance(rec, core.Abstraction)
        assert rec.relation is g.relation and rec.relation.kind == "feedback_refinement"
        assert rec.guarantee is not None and rec.guarantee.claim.relation is rec.relation
        assert has(rec.abstract, FiniteDynamics)
        assert rec.method.name == g.method_name
        d = rec.to_dict()  # plain data (MATLAB parity of the record)
        assert d["relation"]["kind"] == "feedback_refinement"
        assert d["concrete"]["input_space"]["type"] == "finite_set"
    names = {type(g).__name__: g.as_abstraction().method.name for g in _grids()}
    assert names == {
        "GrowthBoundAbstraction": "ddma.growth_bound",
        "ScenarioGrowthAbstraction": "ddma.scenario_growth",
        "GridAbstraction": "ddma.symbolic",
    }


def _system(lo=(0, 0), hi=(1, 1), u_lo=(-1, -1), u_hi=(1, 1)):
    from ddma import core

    return core.DiscreteTimeSystem(
        dynamics=lambda x, u, w: x @ P.T + u,
        state_space=Box(lo, hi),
        input_space=Box(u_lo, u_hi),
        n_w=2,
        name="toy",
    )


def test_builders_accept_a_core_system_and_keep_the_numbers():
    from ddma import core

    sys = _system()
    inputs = np.array([[0.0, 0.0], [0.05, 0.0]])
    gb = LipschitzGrowthBound(np.zeros((2, 2)), TAU)
    by_fn = build_abstraction(lambda x, u, w: x @ P.T + u, Box([0, 0], [1, 1]), inputs, [4, 4], gb)
    by_sys = build_abstraction(sys, Box([0, 0], [1, 1]), inputs, [4, 4], gb)
    for name in ("enabled", "first", "last", "radius", "centre_successors"):
        assert np.array_equal(getattr(by_fn, name), getattr(by_sys, name))
    assert by_sys.concrete is sys and by_fn.concrete is None
    rec = by_sys.as_abstraction()
    assert rec.concrete is sys
    # an explicit system overrides the default record
    assert by_fn.as_abstraction(sys).concrete is sys
    with pytest.raises(ValueError, match="enabled"):  # state space too large: not strict
        by_fn.as_abstraction(_system(hi=(2, 1)))
    # a smaller state space would break condition (i) of Def. V.2 (math review, MAJOR-1)
    with pytest.raises(ValueError, match="enabled"):
        by_fn.as_abstraction(_system(hi=(0.3, 0.3)))
    with pytest.raises(core.RelationError, match="not in the concrete input set"):
        by_fn.as_abstraction(_system(u_lo=(0.01, -1)))
    ct = core.ContinuousTimeSystem(
        vector_field=lambda x, u, w: -x, state_space=Box([0, 0], [1, 1]),
        input_space=Box([-1, -1], [1, 1]), n_w=2,
    )  # fmt: skip
    with pytest.raises(ValueError, match="sampled"):
        by_fn.as_abstraction(ct)
    with pytest.raises(ValueError, match="sampled"):
        build_abstraction(ct, Box([0, 0], [1, 1]), inputs, [4, 4], gb)


def test_feedback_refinement_side_conditions():
    from ddma import RectangularPartition as RP
    from ddma import core

    sys = _system()
    T = _grids()[2].finite_system()
    cells = core.CellMembership(RP.uniform([0, 0], [1, 1], [4, 4]))
    g = core.Guarantee  # noqa: N806

    def build(r):
        return core.Abstraction(sys, T, r, (g(core.RelationHolds(r)),), core.Method("t"))

    # input cells (boxes of inputs) are not a subset of U_c: an alternating simulation
    in_cells = core.CellInputs(RP.uniform([-1], [1], [2]))
    T1 = core.GridFiniteSystem(abstraction=_grids()[2], input_space=core.IndexSet(2))
    r = core.Relation("feedback_refinement", "concrete", witness=cells, interface=in_cells)
    with pytest.raises(core.RelationError, match="several concrete inputs"):
        core.Abstraction(sys, T1, r, (g(core.RelationHolds(r)),), core.Method("t"))
    r = core.Relation(
        "feedback_refinement", "abstract", witness=cells,
        interface=core.CellInputs(core.FinitePointPartition([[0.0, 0.0], [0.05, 0.0]])),
    )  # fmt: skip
    with pytest.raises(core.RelationError, match="on the left"):
        build(r)
    r = core.Relation("feedback_refinement", "concrete", core.Equal(), witness=cells)
    with pytest.raises(core.RelationError, match="no output condition"):
        build(r)


def test_strictness_is_checked_in_the_core():
    from ddma import core

    sys = _system(hi=(2, 1))
    a = _grids()[2]
    r = a.relation
    with pytest.raises(core.RelationError, match="not strict"):
        core.Abstraction(sys, a.finite_system(), r, (a.guarantee,), core.Method("t"))


def test_record_edge_cases():
    """Code review of the record view: other disturbance dimensions, periods, domains."""
    from ddma import core

    gb = LipschitzGrowthBound(np.zeros((2, 2)), TAU)
    inputs = np.array([[0.0, 0.0]])
    sys1 = core.DiscreteTimeSystem(
        dynamics=lambda x, u, w: x @ P.T + u, state_space=Box([0, 0], [1, 1]),
        input_space=Box([-1, -1], [1, 1]), n_w=1,
    )  # fmt: skip
    a = build_abstraction(sys1, Box([0, 0], [1, 1]), inputs, [4, 4], gb)
    assert a.as_abstraction().concrete is sys1
    # a system sampled at another period than the data-driven abstraction is refused
    other = core.DiscreteTimeSystem(
        dynamics=lambda x, u, w: x, state_space=Box([-1, -1], [1, 1]),
        input_space=Box([-1, -1], [1, 1]), n_w=2, time=core.DiscreteTime(period=0.05),
    )  # fmt: skip
    X = RectangularPartition.uniform([-1, -1], [1, 1], [2, 2])
    with pytest.raises(ValueError, match="period"):
        build_scenario_abstraction(
            _sim3, X, inputs, [0.01, 0.01], TAU, FlowLipschitz(1.0), 0.1, 0.1,
            rng=np.random.default_rng(0), n_samples=5, system=other,
        )  # fmt: skip
    # a domain that misses the grid: every pair disabled, no crash
    s = build_scenario_abstraction(
        _sim3, X, inputs, [0.01, 0.01], TAU, FlowLipschitz(1.0), 0.1, 0.1,
        rng=np.random.default_rng(0), n_samples=5, domain=([2, 0], [3, 1]),
    )  # fmt: skip
    assert not s.enabled.any() and s.domain is None
    with pytest.raises(core.RelationError, match="interface"):  # indices need an interface
        r = core.Relation("feedback_refinement", "concrete", witness=core.CellMembership(X))
        core.Abstraction(
            other, s.finite_system(), r, (core.Guarantee(core.RelationHolds(r)),), core.Method("t")
        )


def test_matlab_grid_record_reference_is_current():
    """matlab/tests/reference_grid_records.json matches the record view Python gives now
    (run_grid_record_tests.m compares MATLAB's ddma.as_abstraction with it)."""
    import json
    import sys
    from importlib import util
    from pathlib import Path

    ref = Path(__file__).resolve().parents[1] / "matlab" / "tests"
    saved_path = sys.path[:]
    sys.path.insert(0, str(ref))
    try:
        spec = util.spec_from_file_location(
            "make_reference_grid_records", ref / "make_reference_grid_records.py"
        )
        mod = util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        new = json.loads(json.dumps(mod.reference()))
    finally:
        sys.path[:] = saved_path
    saved = json.loads((ref / "reference_grid_records.json").read_text())
    assert new == saved


# ------------------------------------------------------------------ FP-4: one grid class


def _symbolic(lazy=False):
    """A SymbolicAbstraction (Makdesi's data-driven abstraction) of a small affine map."""
    from ddma import SymbolicAbstraction, affine_bounds

    X = RectangularPartition.uniform([0, 0], [1, 1], [5, 5])
    U = RectangularPartition.uniform([-0.1], [0.1], [2])
    g = affine_bounds([[0.8, 0.1], [0.0, 0.7]], [[0.1], [0.05]], [0.1, 0.1])

    class Model:  # a model of the successor-box contract (exact box image of g + [0, 0.05])
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            lo, hi = g(x_lo, x_hi, u_lo, u_hi)
            return lo, hi + 0.05

    return SymbolicAbstraction(X, U, Model(), lazy=lazy)


def test_every_grid_class_is_a_form_of_the_shared_one():
    """Final pass FP-4: SymbolicAbstraction and the bounded-derivative grid class are forms
    of GridAbstraction; shared code (successor cells, the finite system, cell masks, the
    record's input-set rule) works on all of them and gives what the old classes gave."""
    from ddma import SymbolicAbstraction
    from ddma.core.finite_model.finite import as_finite
    from ddma.methods.grid_reach import ModelGridAbstraction

    assert issubclass(SymbolicAbstraction, GridAbstraction)
    assert issubclass(ModelGridAbstraction, GridAbstraction)
    eager, lazy = _symbolic(), _symbolic(lazy=True)
    T = eager.finite_system()
    assert has(T, FiniteDynamics)
    for q in range(eager.n_states):
        for p in range(eager.n_inputs):
            cells = eager.successor_cells(q, p)
            assert np.array_equal(cells, np.sort(eager.successors(q, p)))
            assert np.array_equal(cells, lazy.successor_cells(q, p))
    assert eager.n_transitions() == as_finite(eager).n_transitions()
    with pytest.raises(ValueError, match="lazy"):
        lazy.n_transitions()
    # the shared cell mask matches the old one (closed cells inside a box)
    lo, hi = eager.X.cell_bounds(eager.X.all_indices())
    S_lo, S_hi = np.array([0.2, 0.0]), np.array([0.8, 0.6])
    old = np.all((lo >= S_lo) & (hi <= S_hi), axis=1)
    assert np.array_equal(eager.cells_inside(S_lo, S_hi), old)
    # relation and guarantee are those of its own record (the chain of thesis Thm. 3)
    rec = eager.as_abstraction()
    assert eager.relation.kind == rec.relation.kind == "alternating_simulation"
    assert eager.guarantee.claim.kind == "relation_holds"
    assert eager.guarantee.claim.kind == rec.guarantees[0].claim.kind
    assert rec.method.name == eager.method_name == "ddma.SymbolicAbstraction"


def test_model_grid_abstraction_uses_the_shared_record():
    """The bounded-derivative grid: domain = state set, input set = U, shared record."""
    from ddma import core
    from ddma.core import FinitePointPartition
    from ddma.core.relation.relations import CellInputs, CellMembership, Relation
    from ddma.methods.grid_reach import ModelGridAbstraction

    class _Model:
        guarantee = core.Guarantee(core.ModelContainment(), sources=())

    Xp = RectangularPartition.uniform([-0.25, -0.25], [1.25, 1.25], [3, 3])
    U = FinitePointPartition([[0.0], [0.5]])
    en = np.ones((9, 2), bool)
    first = np.zeros((9, 2, 2), int)
    last = np.ones((9, 2, 2), int)
    rel = Relation("feedback_refinement", "concrete", None, witness=CellMembership(Xp),
                   interface=CellInputs(U))  # fmt: skip
    X, Ubox = Box([0, 0], [1, 1]), Box([-1], [1])
    m = ModelGridAbstraction(Xp, U, en, first, last, _Model(), rel, domain=X, input_set=Ubox,
                             time=core.DiscreteTime(period=0.1))  # fmt: skip
    assert isinstance(m, GridAbstraction) and m.state_set == m.domain
    rec = m.as_abstraction()
    assert rec.concrete.input_space is Ubox
    assert np.array_equal(rec.concrete.state_space.lo, X.lo)
    assert rec.abstract.time.period == 0.1 and rec.relation is rel
    assert rec.method.parameters == {"cells": [3, 3], "n_inputs": 2}
    # without an input set the abstract inputs are the concrete input set
    m.input_set = None
    assert m.as_abstraction().concrete.input_space == U.set


def test_input_set_rule_of_the_default_record():
    """GridAbstraction.input_set is the concrete input set of the default record."""
    a = _grids()[2]
    assert a.as_abstraction().concrete.input_space == a.U.set
    a.input_set = Box([-1, -1], [1, 1])
    assert a.as_abstraction().concrete.input_space is a.input_set


def test_simulator_track_builders_record_their_draws():
    """Ajeleye et al. 2023 (sub-cell points) and Kazemi et al. 2024 (N i.i.d. points per
    pair) record how they drew their data, and keep the drawn transitions on request
    without changing the abstraction."""
    from ddma.core import PerCellLaw, TransitionData

    X = RectangularPartition.uniform([0, 0], [1, 1], [3, 3])
    inputs = np.array([[0.0, 0.0], [0.05, 0.0]])
    lip = LipschitzBounds(1.0, 1.0)

    def sim2(x, u):
        return x @ P.T + u

    centres = build_growth_bound_abstraction(sim2, X, inputs, [0.01, 0.01], TAU, lip, k=2)
    assert centres.sampling.scheme == "designed" and centres.draws is None
    law = centres.sampling.laws["x_per_cell"]
    assert isinstance(law, PerCellLaw) and law.placement == "centres" and not law.per_input
    a0 = build_growth_bound_abstraction(sim2, X, inputs, [0.01, 0.01], TAU, lip, k=2,
                                        rng=np.random.default_rng(3))  # fmt: skip
    a1 = build_growth_bound_abstraction(sim2, X, inputs, [0.01, 0.01], TAU, lip, k=2,
                                        rng=np.random.default_rng(3), keep_draws=True)  # fmt: skip
    assert a1.sampling.scheme == "stratified" and a1.sampling.period == TAU
    for name in ("enabled", "first", "last", "theta", "reach"):
        assert np.array_equal(getattr(a0, name), getattr(a1, name))
    d = a1.draws
    assert isinstance(d, TransitionData) and d.sampling is a1.sampling
    assert len(d.states) == X.n_cells * len(inputs) * 2**2
    assert np.allclose(d.successors, sim2(d.states, d.inputs))
    q = X.locate(d.states)  # every point lies in its own sub-cell order: cell by cell
    flat = np.ravel_multi_index(tuple(q.T), X.shape)
    assert np.array_equal(flat, np.repeat(np.arange(X.n_cells), len(inputs) * 4))
    # the record names the draw
    assert a1.as_abstraction().method.parameters["sampling"]["scheme"] == "stratified"

    args = (_sim3, X, inputs, [0.01, 0.01], TAU, FlowLipschitz(1.0), 0.1, 0.1)
    s0 = build_scenario_abstraction(*args, rng=np.random.default_rng(0), n_samples=7)
    s1 = build_scenario_abstraction(
        *args, rng=np.random.default_rng(0), n_samples=7, keep_draws=True
    )
    for name in ("enabled", "first", "last", "theta", "offset", "reach"):
        assert np.array_equal(getattr(s0, name), getattr(s1, name))
    smp = s1.sampling
    assert smp.scheme == "per_cell" and not smp.independent
    assert smp.laws["x_per_cell"].per_input and smp.laws["x_per_cell"].n_per_cell == 7
    assert np.array_equal(smp.disturbance.support.hi, [0.01, 0.01])
    assert len(s1.draws.states) == X.n_cells * len(inputs) * 7
    assert s0.draws is None and s0.sampling.to_dict()["scheme"] == "per_cell"


def test_per_cell_law():
    from ddma.core import PerCellLaw, Sampling
    from ddma.methods.growth_bound import subcell_points

    X = RectangularPartition.uniform([0, 0], [1, 2], [2, 2])
    rng = np.random.default_rng(0)
    c = PerCellLaw(X, "centres", 9, k=3, per_input=False)
    lo, hi = X.cell_boxes([3])
    assert np.allclose(c.sample(rng, 3), subcell_points(lo[0], hi[0], 3))
    assert c.law(3) is None
    st = PerCellLaw(X, "stratified", 4, k=2).sample(rng, 1)
    lo, hi = X.cell_boxes([1])
    assert st.shape == (4, 2) and np.all((st >= lo) & (st <= hi))
    u = PerCellLaw(X, "uniform", 5)
    pts = u.sample(rng, 2)
    lo, hi = X.cell_boxes([2])
    assert pts.shape == (5, 2) and np.all((pts >= lo) & (pts <= hi))
    assert np.array_equal(u.law(2).set.lo, lo[0])
    assert u.to_dict()["cells"] == [2, 2]
    with pytest.raises(ValueError, match="placement"):
        PerCellLaw(X, "grid", 4)
    with pytest.raises(ValueError, match="k >= 1"):
        PerCellLaw(X, "stratified", 4)
    # a coordinate change drops the per-cell law with a note (not one law of z)
    s = Sampling("per_cell", laws={"x_per_cell": u})
    t = s.transformed(lambda x: 2 * x, None, "double", 2)
    assert "x_per_cell" not in t.laws and "x_per_cell" in t.note


def test_review_fixes_fp4():
    """Code review of FP-4: 256-cell axes (uint8 indices), fresh guarantees, the abstract
    time domain of a model grid, scalar w_bar, PerCellLaw counts, state_set setter."""
    from ddma import SymbolicAbstraction, core
    from ddma.core.finite_model.finite import as_finite
    from ddma.methods.scenario_growth import scenario_sampling

    X = RectangularPartition.uniform([0], [1], [256])
    U = RectangularPartition.uniform([0], [1], [1])

    class Whole:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return np.zeros_like(x_lo), np.ones_like(x_hi)

    a = SymbolicAbstraction(X, U, Whole())
    assert a.index_dtype == np.uint8
    assert a.successor_cells(0, 0).size == 256
    assert as_finite(a).successors(0, 0).size == 256
    assert a.finite_system().successors(0, 0).size == 256
    # the guarantee is built from the model as it is now
    assert a.guarantee is not a.guarantee
    # scalar w_bar is broadcast to the state dimension
    X2 = RectangularPartition.uniform([0, 0], [1, 1], [2, 2])
    assert scenario_sampling(X2, 5, 0.01).disturbance.support.lo.shape == (2,)
    from ddma.core import PerCellLaw

    with pytest.raises(ValueError, match="k\\^n"):
        PerCellLaw(X2, "stratified", 5, k=2)
    # a model grid without time takes the given system's time domain on the abstract side
    from ddma.core.relation.relations import CellInputs, CellMembership, Relation
    from ddma.methods.grid_reach import ModelGridAbstraction

    class _Model:
        guarantee = core.Guarantee(core.ModelContainment(), sources=())

    P1 = core.FinitePointPartition([[0.0, 0.0]])
    rel = Relation("feedback_refinement", "concrete", None, witness=CellMembership(X2),
                   interface=CellInputs(P1))  # fmt: skip
    m = ModelGridAbstraction(X2, P1, np.ones((4, 1), bool), np.zeros((4, 1, 2), int),
                             np.ones((4, 1, 2), int), _Model(), rel)  # fmt: skip
    m.state_set = Box([0, 0], [1, 1])
    assert isinstance(m.domain, Box)
    sysd = core.DiscreteTimeSystem(
        dynamics=lambda x, u, w: x, state_space=Box([0, 0], [1, 1]),
        input_space=Box([-1, -1], [1, 1]), n_w=2, time=core.DiscreteTime(period=0.1),
    )  # fmt: skip
    rec = m.as_abstraction(sysd)
    assert rec.abstract.time.period == 0.1 and m.time is None
