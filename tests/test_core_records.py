"""Core records of roadmap M1.1: sets, time, guarantees, relations, abstractions, and the
record views of the existing classes (no computed result changes)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import (
    BoundedDerivativeModel,
    FinitePointPartition,
    GrowthMap,
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    affine_bounds,
    benchmarks,
    core,
    embedding_envelope,
    monotone_envelope,
    reach_avoid,
    safety,
)
from ddma import comparison as cmp

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (600, 2))
    U = rng.uniform(0, 1, (600, 1))
    Xn = 0.5 * X + 0.3 * U + 0.05
    Px = RectangularPartition.uniform([0, 0], [1, 1], [5, 4])
    Pu = RectangularPartition.uniform([0], [1], [3])
    J = RectangularPartition.product(Px, Pu)
    S = PartitionedSimulatingMap.from_data(np.hstack([X, U]), Xn, J, 0.0, 0.01)
    return dict(X=X, U=U, Xn=Xn, Px=Px, Pu=Pu, J=J, S=S, A=SymbolicAbstraction(Px, Pu, S))


# ----------------------------------------------------------------------------- sets, time


def test_box_and_index_set_capabilities():
    B = core.Box([0, -1], [1, 1])
    assert isinstance(B, core.SetLike) and isinstance(B, core.Euclidean)
    assert isinstance(B, core.BoxBounded) and isinstance(B, core.Sampleable)
    assert not isinstance(B, core.Enumerable)
    assert B.dim == 2 and B.contains([0.5, 0.0]) is True
    assert list(B.contains([[0.5, 0.0], [2.0, 0.0]])) == [True, False]
    assert B.box_hull() is B and B == core.Box([0, -1], [1, 1])
    assert np.all(B.contains(B.sample(np.random.default_rng(0), 50)))
    with pytest.raises(ValueError):
        core.Box([1], [0])
    with pytest.raises(ValueError):
        core.Box([0], [np.inf]).sample(np.random.default_rng(0), 3)
    Q = core.IndexSet(4)
    assert isinstance(Q, core.Enumerable) and isinstance(Q, core.SetLike)
    assert not isinstance(Q, core.Euclidean)
    assert len(Q) == 4 and Q.contains(3) and not Q.contains(4) and not Q.contains(-1)
    assert list(Q.contains(np.array([0, 4]))) == [True, False]
    assert Q == core.IndexSet(4) and Q != core.IndexSet(5)
    # the provisional benchmark Box and the core Box have the same members
    b = benchmarks.Box([0, -1], [1, 1])
    assert np.array_equal(b.lo, B.lo) and b.dim == B.dim


def test_time_domains_accept_objects_and_strings():
    assert core.is_discrete_time(core.DiscreteTime(0.1))
    assert core.is_discrete_time("discrete") and not core.is_discrete_time("continuous")
    assert core.is_continuous_time(core.ContinuousTime()) and core.is_continuous_time("continuous")
    assert core.is_static_map("map") and core.is_static_map(core.StaticMap())
    assert core.as_time_domain("discrete", 0.5) == core.DiscreteTime(0.5)
    with pytest.raises(ValueError):
        core.as_time_domain("discret")  # a typo is an error, never "not applicable"
    with pytest.raises(TypeError):
        core.as_time_domain(3)
    # benchmarks (core records since M1.5): a benchmark and its system answer the same way
    kinds = {core.DiscreteTime: "discrete", core.ContinuousTime: "continuous"}
    kinds[core.StaticMap] = "map"
    for b in benchmarks.all_benchmarks():
        t = kinds[type(b.system.time)]
        assert core.is_discrete_time(b) == core.is_discrete_time(t) == (t == "discrete")
        assert core.is_static_map(b) == core.is_static_map(b.system) == (t == "map")
        assert core.is_continuous_time(b.system) == (t == "continuous")
    sys = core.UnknownSystem(core.Box([0], [1]), core.Box([0], [1]))
    assert core.is_discrete_time(sys)


def test_uncertainty_and_unknown_system_defaults():
    W = core.Uncertainty(support=core.Box([0], [0.1]))
    s = core.UnknownSystem(core.Box([0], [1]), core.Box([-1], [1]), disturbance=W)
    assert isinstance(s, core.System)
    assert s.output_space is s.state_space and s.initial is s.state_space
    assert s.output(np.array([0.3])) == 0.3 and s.measurement_noise is None
    d = s.to_dict()
    assert d["disturbance"]["support"]["type"] == "box" and d["time"]["type"] == "discrete_time"
    json.dumps(d)


# ----------------------------------------------------------------------------- guarantees


def test_guarantee_status_confidence_and_conditional():
    c = core.Citation("makdesi2024datadriven", "Thm. 2")
    g = core.Guarantee(core.ModelContainment(), sources=(c,))
    assert g.status == "published" and g.overall_confidence() == 1.0 and not g.conditional()
    assert core.Guarantee(core.ControlledInvariance()).status == "new_unproven"
    with pytest.raises(ValueError):
        core.Guarantee(core.ModelContainment(), status="published")
    with pytest.raises(TypeError):
        core.Guarantee("not a claim")
    # union bound over the chain; a shared assumption is counted once
    a = core.Assumption("lipschitz", origin="estimated", confidence=0.98)
    g1 = core.Guarantee(core.ModelContainment(), assumptions=(a,), confidence=0.95, sources=(c,))
    g2 = core.Guarantee(core.ValueBounds(), assumptions=(a,), confidence=0.99, depends_on=(g1,))
    assert g2.overall_confidence() == pytest.approx(1 - 0.05 - 0.01 - 0.02)
    assert g2.all_assumptions() == (a,)
    # an uncertified assumption anywhere in the chain: conditional, no number
    u = core.Assumption("growth_inequality", origin="estimated", certified=False)
    g3 = core.Guarantee(core.RelationHolds(None), depends_on=(g2, core.Guarantee(
        core.ModelContainment(), assumptions=(u,))))  # fmt: skip
    assert g3.conditional() and g3.overall_confidence() is None
    with pytest.raises(ValueError):
        core.Assumption("x", origin="guessed")
    # a result is only as proven as its weakest step
    weak = core.Guarantee(core.ModelContainment(), note="no source")
    on_weak = core.Guarantee(core.ValueBounds(), sources=(c,), depends_on=(weak,))
    assert on_weak.status == "new_unproven"
    with pytest.raises(ValueError):
        core.Guarantee(core.ValueBounds(), sources=(c,), depends_on=(weak,), status="published")


def test_estimated_bounds_assumptions_follow_prop_9():
    (a,) = core.estimated_bounds_assumptions(
        1000, 0.01, 3, np.zeros((3, 4)), np.ones((3, 4)), [1, 1, 1]
    )
    assert a.origin == "estimated" and not a.certified
    assert a.confidence == pytest.approx(1 - 3 * 0.01)
    assert a.violation == pytest.approx(3 * (1 - ddma.scenario_confidence(1000, 0.01)))
    assert a.source.key == "makdesi2024datadriven" and a.source.location == "Prop. 9"


# ----------------------------------------------------------------------------- relations


def test_registry_holds_the_cited_kinds_and_both_sides():
    kinds = core.relation_kinds()
    assert set(kinds) >= {
        "simulation", "alternating_simulation", "feedback_refinement",
        "upper_alternating_simulation", "upper_simulation", "stochastic_simulation",
        "behaviour_inclusion",
    }  # fmt: skip
    for k in kinds.values():
        assert k.sources and all(s.key and s.location for s in k.sources)
    AS = core.relation_kind("alternating_simulation")
    assert AS.transfers["abstract"] == {"control"} and AS.transfers["concrete"] == {"negative"}
    assert AS.compose is not None and AS.compose_sources[0].location == "Prop. 4.23"
    r = core.Relation("alternating_simulation", "concrete", core.Equal(),
                      interface=core.SameInput())  # fmt: skip
    assert r.transfers == {"negative"}  # what transfers depends on the side
    with pytest.raises(KeyError):
        core.Relation("bisimulation_of_my_own", "abstract")
    with pytest.raises(ValueError):
        core.Relation("simulation", "left")
    with pytest.raises(ValueError):
        core.Precision(epsilon=-1.0)
    assert core.Precision().exact and not core.Precision(epsilon=[0.0, 0.1]).exact


def test_registry_is_open_but_needs_citations():
    base = core.relation_kind("simulation")
    with pytest.raises(ValueError):
        core.register_relation_kind(base)  # already registered
    from dataclasses import replace

    with pytest.raises(ValueError):
        core.register_relation_kind(replace(base, key="tmp_kind", sources=()))
    with pytest.raises(ValueError):
        core.register_relation_kind(replace(base, key="tmp_kind", check=None))
    k = core.register_relation_kind(replace(base, key="tmp_kind"))
    try:
        assert core.relation_kind("tmp_kind") is k
    finally:
        from ddma.core.relation import relations

        relations._REGISTRY.pop("tmp_kind")


def test_registry_table_is_shared_with_matlab():
    py = (ROOT / "src" / "ddma" / "core" / "relation" / "relation_kinds.json").read_text()
    ml = (ROOT / "matlab" / "+ddma" / "relation_kinds.json").read_text()
    assert py == ml
    keys = [e["key"] for e in json.loads(py)["kinds"]]
    # a method module may add its own kind (register_relation_kind): not in the core's table
    own = {
        k
        for k, v in core.relation_kinds().items()
        if not v.check.__module__.startswith("ddma.methods.")
    }
    assert sorted(keys) == sorted(own - {"tmp_kind"})
    bib = (ROOT / "docs" / "references.bib").read_text()
    for k in core.relation_kinds().values():
        for s in k.sources + k.compose_sources:
            assert "{" + s.key + "," in bib, s.key


def _guar(rel):
    return core.Guarantee(core.RelationHolds(rel), sources=(core.Citation("makdesi2023thesis"),))


def test_abstraction_invariants():
    X = core.Box([0], [1])
    c = core.UnknownSystem(X, X)
    a = core.UnknownSystem(X, X, name="other")
    rel = core.Relation("simulation", "concrete", core.Equal(), witness=core.Identity())
    m = core.Method("test")
    ab = core.Abstraction(c, a, rel, (_guar(rel),), m)
    assert ab.guarantee.claim.relation is rel and not ab.conditional()
    with pytest.raises(ValueError):
        core.Abstraction(c, a, rel, (), m)
    with pytest.raises(ValueError):  # the guarantee states another relation
        core.Abstraction(
            c, a, rel, (_guar(core.Relation("simulation", "concrete", core.Equal())),), m
        )
    with pytest.raises(ValueError):  # no relation and no other claim
        core.Abstraction(c, a, None, (_guar(rel),), m)
    ok = core.Abstraction(c, a, None, (core.Guarantee(core.ReachSetInclusion(5)),), m)
    assert ok.relation is None and ok.guarantee.status == "new_unproven"
    # side conditions of the kind
    with pytest.raises(core.RelationError):  # no output match for a kind with outputs
        r = core.Relation("simulation", "concrete")
        core.Abstraction(c, a, r, (_guar(r),), m)
    with pytest.raises(core.RelationError):  # equal outputs need epsilon = 0
        r = core.Relation("simulation", "concrete", core.Equal(), core.Precision(0.1))
        core.Abstraction(c, a, r, (_guar(r),), m)
    with pytest.raises(core.RelationError):  # delta only for stochastic relations
        r = core.Relation("simulation", "concrete", core.Equal(), core.Precision(0, 0.1))
        core.Abstraction(c, a, r, (_guar(r),), m)
    with pytest.raises(core.RelationError):  # one common output set
        r = core.Relation("simulation", "concrete", core.Equal())
        core.Abstraction(c, core.with_output(a, core.IndexSet(2), int), r, (_guar(r),), m)
    with pytest.raises(core.RelationError):  # alternating simulation needs an interface
        r = core.Relation("alternating_simulation", "abstract", core.Equal())
        core.Abstraction(c, a, r, (_guar(r),), m)
    with pytest.raises(NotImplementedError):  # unchecked kinds are refused
        r = core.Relation("upper_simulation", "concrete", core.Equal())
        core.Abstraction(c, a, r, (_guar(r),), m)


def test_compose_mixed_kinds_is_refused_or_kept_without_relation():
    X = core.Box([0], [1])
    s1, s2, s3 = (core.UnknownSystem(X, X, name=n) for n in "abc")
    sim = core.Relation("simulation", "concrete", core.Equal(), witness=core.Identity())
    alt = core.Relation("alternating_simulation", "abstract", core.Equal(),
                        witness=core.Identity(), interface=core.SameInput())  # fmt: skip
    st1 = core.Abstraction(s1, s2, sim, (_guar(sim),), core.Method("one"))
    st2 = core.Abstraction(s2, s3, alt, (_guar(alt),), core.Method("two"))
    with pytest.raises(core.ChainError):  # verification then control: nothing transfers
        core.compose(st1, st2)
    ch = core.compose(st1, st2, strict=False)
    assert ch.relation is None and ch.steps == (st1, st2)
    assert ch.guarantees == st1.guarantees + st2.guarantees
    with pytest.raises(ValueError):
        core.compose(st2, st1)  # st2.abstract is not st1.concrete


# ----------------------------------------------------------------------------- the grid chain


def test_chain_of_thesis_theorem_3(example):
    A, Px = example["A"], example["Px"]
    a = A.as_abstraction()
    r = a.relation
    assert (r.kind, r.left, r.two_sided) == ("alternating_simulation", "abstract", False)
    assert isinstance(r.witness, core.CellMembership) and isinstance(r.interface, core.CellInputs)
    assert r.transfers == {"control"}
    assert a.guarantee.sources[0].location == "Prop. 4.23"
    step1, step2 = a.steps
    assert isinstance(step1.relation.witness, core.Identity)
    assert isinstance(step1.relation.interface, core.SameInput)
    assert step1.guarantee.sources[0].location == "Prop. 15"
    assert step2.relation.two_sided  # g = 0, partitioned simulating map, no assumption box
    assert step2.relation.transfers == {"control", "negative"}  # two-sided: both directions
    assert a.guarantee.status == "published"
    assert step2.guarantee.sources[0].location == "Thm. 3, item 2"
    assert step1.abstract is step2.concrete
    assert isinstance(a.concrete, core.UnknownSystem)
    assert isinstance(step1.abstract, core.DataDrivenSystem)
    assert isinstance(a.abstract, core.GridFiniteSystem)
    assert len(a.abstract.output_space) == Px.n_cells
    names = [x.name for x in a.all_assumptions()]
    assert names == ["monotone", "disturbance_bounds"]
    assert a.overall_confidence() == 1.0 and not a.conditional()
    assert a.concrete.disturbance.support == core.Box([0, 0], [0.01, 0.01])
    json.dumps(a.to_dict())
    assert "alternating_simulation" in a.describe()
    # the witness is the partition's cell map, the interface gives the input cell
    x = np.array([0.33, 0.71])
    q = r.witness.abstract_state(x)
    assert q == np.ravel_multi_index(tuple(Px.locate(x[None])[0]), Px.shape)
    assert r.witness.contains(x, q) and not r.witness.contains(x, q + 1)
    assert a.concrete.output(x) == q
    cell = r.interface.concrete_inputs(x, q, 2)
    assert np.allclose([cell.lo, cell.hi], [[2 / 3], [1.0]])


def test_chain_with_g_assumption_and_features(example):
    Px, Pu, S = example["Px"], example["Pu"], example["S"]
    G = affine_bounds(0.1 * np.eye(2), np.zeros((2, 1)))
    a = SymbolicAbstraction(Px, Pu, S, g_bounds=G).as_abstraction()
    assert not a.steps[1].relation.two_sided  # g != 0
    assert "known_part" in [x.name for x in a.all_assumptions()]
    b = SymbolicAbstraction(Px, Pu, S, assumption=([0.2, -np.inf], [1.0, np.inf]))
    ab = b.as_abstraction()
    assert not ab.steps[1].relation.two_sided and ab.conditional()
    assert ab.overall_confidence() is None
    # clipped successors are not (4.13): the step and everything on it are unproven
    assert ab.steps[1].guarantee.status == "new_unproven" and ab.guarantee.status == "new_unproven"
    assert safety(b, np.ones(Px.n_cells, bool)).guarantee.status == "new_unproven"
    env = [x for x in ab.all_assumptions() if x.name == "environment"]
    assert env and not env[0].certified
    # a map on fewer coordinates states sparsity
    X, U, Xn = example["X"], example["U"], example["Xn"]
    J0 = example["J"].project([0, 2])
    S0 = PartitionedSimulatingMap.from_data(np.hstack([X, U])[:, [0, 2]], Xn, J0, 0.0, 0.01)
    c = SymbolicAbstraction(Px, Pu, S0, features=[0, 2]).as_abstraction()
    assert "sparsity" in [x.name for x in c.all_assumptions()]


def test_successor_bounds_model_is_one_unproven_step(example):
    X, U, Xn, J, Px, Pu = (example[k] for k in ("X", "U", "Xn", "J", "Px", "Pu"))
    bdm = BoundedDerivativeModel.from_data(
        X, U, Xn, J, np.zeros((2, 2)), np.eye(2), np.zeros((2, 1)), np.ones((2, 1)),
        0.0, 0.01, method="growth",
    )  # fmt: skip
    a = SymbolicAbstraction(Px, Pu, bdm).as_abstraction()
    assert not a.steps and a.relation.kind == "alternating_simulation"
    assert a.guarantee.status == "new_unproven" and a.guarantee.results == ("R-0010",)
    assert a.guarantee.depends_on[0].claim.kind == "model_containment"
    # a controller on it is no more proven than the step it rests on
    assert safety(SymbolicAbstraction(Px, Pu, bdm), np.ones(Px.n_cells, bool)).guarantee.status == (
        "new_unproven"
    )


def test_finite_system_reads_the_abstraction(example):
    A, Px, Pu, S = example["A"], example["Px"], example["Pu"], example["S"]
    lazy = SymbolicAbstraction(Px, Pu, S, lazy=True)
    T, Tl = core.GridFiniteSystem(abstraction=A), core.GridFiniteSystem(abstraction=lazy)
    for q in range(Px.n_cells):
        en = T.enabled(q)
        assert np.array_equal(en, np.flatnonzero(A.enabled[q]))
        assert np.array_equal(en, Tl.enabled(q))
        for p in en:
            succ = T.successors(q, p)
            assert np.array_equal(succ, Tl.successors(q, p))
            lo, hi = A.first[q, p], A.last[q, p]
            assert succ.size == int(np.prod(hi.astype(int) - lo.astype(int) + 1))
    p_off = [p for p in range(Pu.n_cells) if not A.enabled[0, p]]
    if p_off:
        assert T.successors(0, p_off[0]).size == 0


# ----------------------------------------------------------------------- guarantees of results


def test_every_model_reports_its_guarantee(example):
    X, U, Xn, J = example["X"], example["U"], example["Xn"], example["J"]
    Z = np.hstack([X, U])
    msm = MinimalSimulatingMap(Z, Xn, 0.0, 0.01)
    gm = GrowthMap.from_data(Z, Xn[:, 0], J, [0, 0, 0], [1, 1, 1], 0.0, 0.01)
    bdm = BoundedDerivativeModel.from_data(
        X, U, Xn, J, np.zeros((2, 2)), np.eye(2), np.zeros((2, 1)), np.ones((2, 1)),
        0.0, 0.01, method="lin_growth",
    )  # fmt: skip
    expect = {
        msm: ("makdesi2024datadriven", "Thm. 1", "monotone"),
        example["S"]: ("makdesi2024datadriven", "Thm. 2", "monotone"),
        gm: ("makdesi2023thesis", "Sec. 3.1, Prop. 7; Sec. 3.1.2, Prop. 10", "jacobian_bounds"),
        bdm: ("makdesi2023thesis", "Sec. 3.1.2, Prop. 10, Prop. 11, eqs. (3.24)-(3.25)",
              "jacobian_bounds"),
    }  # fmt: skip
    for model, (key, loc, first) in expect.items():
        g = model.guarantee
        assert g.claim.kind == "model_containment" and g.status == "published"
        assert (g.sources[0].key, g.sources[0].location) == (key, loc)
        assert g.assumptions[0].name == first and g.assumptions[0].origin == "given"
        assert g.overall_confidence() == 1.0
    # estimated bounds: conditional, no confidence number
    est = PartitionedSimulatingMap.from_data(Z, Xn, J, 0.0, 0.01)
    est.assumption_records = core.estimated_bounds_assumptions(
        100, 0.05, 2, np.zeros((2, 3)), np.ones((2, 3)), [0.01, 0.01]
    )
    assert est.guarantee.conditional() and est.guarantee.overall_confidence() is None
    a = SymbolicAbstraction(example["Px"], example["Pu"], est).as_abstraction()
    assert a.conditional() and a.overall_confidence() is None
    assert "growth_inequality" in [x.name for x in a.all_assumptions()]


def test_controller_and_envelope_guarantees(example):
    A, Px = example["A"], example["Px"]
    c = safety(A, np.ones(Px.n_cells, bool))
    g = c.guarantee
    assert g.claim.kind == "specification_satisfied" and g.claim.specification == "safety"
    assert g.depends_on[0].claim.kind == "relation_holds" and g.overall_confidence() == 1.0
    target = np.zeros(Px.n_cells, bool)
    target[0] = True
    gr = reach_avoid(A, target).guarantee
    assert gr.claim.specification == "reach_avoid" and gr.status == "published"
    assert "R-0014" not in gr.results and "R-0006" in gr.results
    assert g.status == "published"
    X, U, Xn = example["X"], example["U"], example["Xn"]
    em = monotone_envelope(X, Xn, U, [0, 0], [0.01, 0.01], x_hi=[1, 1])
    c = em.guarantee.claim  # one claim key for every safety result (2026-12-07)
    assert c.kind == "specification_satisfied" and c.specification == "safety"
    assert em.guarantee.sources[0].key == "makdesi2026synthesis"
    args = (0.5 * np.eye(2), 0.5 * np.eye(2), 0.3 * np.ones((2, 1)), 0.3 * np.ones((2, 1)))
    e0 = embedding_envelope(X, Xn, U, *args, x_lo=[0, 0], x_hi=[1, 1])
    e1 = embedding_envelope(X, Xn, U, *args, [0, 0], [0.01, 0.01], x_lo=[0, 0], x_hi=[1, 1])
    assert not e0.disturbed and e0.guarantee.status == "published"
    assert e1.disturbed and e1.guarantee.status == "new_unproven"
    assert e0.guarantee.claim.kind == e1.guarantee.claim.kind == "specification_satisfied"


# ----------------------------------------------------------------------------- harness and parity


def test_guarantee_summary_carries_direction_and_precision(example):
    a = example["A"].as_abstraction()
    s = cmp.GuaranteeSummary.from_guarantee(a.guarantee)
    assert (s.claim, s.relation, s.relation_left) == (
        "relation_holds",
        "alternating_simulation",
        "abstract",
    )
    assert s.epsilon == 0.0 and s.delta == 0.0 and not s.two_sided and s.confidence == 1.0
    assert s.status == "published"
    # an unproven core guarantee stays unproven in the summary, sources or not
    # (finite input points rest on the new result R-0011)
    A = example["A"]
    B = SymbolicAbstraction(A.X, FinitePointPartition([[0.2], [0.7]]), A.sim_map)
    su = cmp.GuaranteeSummary.from_guarantee(safety(B, np.ones(B.n_states, bool)).guarantee)
    assert su.sources and su.status == "new_unproven" and "new, unproven" in su.describe()
    with pytest.raises(ValueError):
        cmp.GuaranteeSummary("x", relation_left="abstract")  # direction without a relation
    with pytest.raises(ValueError):
        cmp.GuaranteeSummary("x", relation="simulation", relation_left="up")
    q = cmp.compare(["acc2d_l4dc"], methods=["ddma.symbolic.monotone"])
    d = q.ok()[0].as_dict()["guarantee"]
    assert d["relation_left"] == "abstract" and d["two_sided"] is False
    q = cmp.compare(["lorenz_tac"], methods=["ddma.symbolic.bounded_derivatives"])
    assert q.ok()[0].guarantee.status == "new_unproven"  # successor_bounds: R-0010


def test_every_builtin_method_runs_somewhere():
    """Counts the ok runs per method on the quick preset, so that a predicate that silently
    turns false (e.g. a string time check after M1.5) fails here (M0 review, finding M4)."""
    applicable = {m.name: 0 for m in cmp.methods()}
    from ddma.comparison._core import _TASKS

    for b in map(cmp.sampled_entry, benchmarks.all_benchmarks()):
        for m in cmp.methods():
            # as the harness does: the task's own check first (methods may assume it)
            task_applies = _TASKS[m.task].applies
            if task_applies is not None and task_applies(b) is not None:
                continue
            if m.applies is None or m.applies(cmp.MethodView(b, m.access)) is None:
                applicable[m.name] += 1
    expected_min = {name: 1 for name in applicable}
    expected_min["ddma.monotone_envelope"] = 0  # no quick entry has a lower-closed safe set
    # no shipped entry has flow bounds and a bounded safe set yet (the sampled
    # vehicle-following entry has flow bounds, but its safe set is unbounded in distance);
    # tests/test_comparison_sampled.py runs them on a test entry
    expected_min["ddma.symbolic.growth_bound"] = 0
    expected_min["ddma.symbolic.growth_bound.paper_bias"] = 0
    # no shipped entry is a switched system with a reach-avoid specification yet;
    # tests/test_switched_symbolic.py runs it on a test entry
    expected_min["ddma.switched_symbolic.reach"] = 0
    # no shipped reach-avoid entry is incrementally stable or a discrete-time linear system;
    # tests/test_tracking_controllers.py runs them on a test entry
    expected_min["ddma.incremental_stability.reach"] = 0
    expected_min["ddma.linear_symbolic.reach"] = 0
    # SCOTS runs only where its drivers are built (outside-tools-scots.yml, tests/test_scots.py)
    from ddma.tools.abstraction.scots import driver_path

    if driver_path("ddma_scots_abstract") is None:
        expected_min["ddma.abstraction_tools.scots.reach"] = 0
        expected_min["ddma.abstraction_tools.scots.safety"] = 0
    for name, n in applicable.items():
        assert n >= expected_min[name], f"{name} applies to no benchmark"


def test_capability_protocols(example):
    assert isinstance(example["S"], cmp.BoxBounds)
    X, U, Xn = example["X"], example["U"], example["Xn"]
    em = monotone_envelope(X, Xn, U, [0, 0], [0.01, 0.01], x_hi=[1, 1])
    assert isinstance(em, cmp.Membership) and isinstance(em, cmp.StaticController)
    assert not isinstance(em, cmp.ValueSet) and not isinstance(em, cmp.ControllerProvider)


def test_matlab_reference_is_current():
    path = ROOT / "matlab" / "tests" / "make_reference_core.py"
    spec = importlib.util.spec_from_file_location("make_reference_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    saved = json.loads((ROOT / "matlab" / "tests" / "reference_core.json").read_text())
    import io
    from contextlib import redirect_stdout
    from unittest import mock

    written = {}
    with mock.patch.object(Path, "write_text", lambda self, t: written.setdefault("t", t)):
        with redirect_stdout(io.StringIO()):
            mod.main()
    assert json.loads(written["t"]) == saved
