"""One grid-abstraction class for every grid method (core-usage audit, 2026-12-08).

The data-driven grid abstractions of Ajeleye et al. 2023 and Kazemi et al. 2024 are
subclasses of :class:`ddma.methods.symbolic.GridAbstraction`, so code written for one grid
abstraction (cell masks, successor cells, the finite system, the relation) works for all.
"""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, FiniteDynamics, has  # noqa: E402
from ddma.core.rectangular import RectangularPartition  # noqa: E402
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
