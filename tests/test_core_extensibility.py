"""Core extensibility (follow-up 2 of the M1 milestone review): capabilities (D2),
relation-kind hooks (D5), the partition protocol (D6), open benchmark records (D4, D10) and
the code minors C11 to C16. No computed result changes; these tests pin the new behaviour."""

import copy
import dataclasses
import pickle
import warnings
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np
import pytest

import ddma
from ddma import (
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    benchmarks,
    core,
)
from ddma.core import (
    Abstraction,
    Box,
    BoxDynamics,
    CellMembership,
    ClosedLoopSimulated,
    EmptySet,
    Enumerable,
    Equal,
    FiniteDynamics,
    FinitePointPartition,
    FiniteSet,
    Guarantee,
    IndexSet,
    LinearSystem,
    Method,
    Player,
    PointDynamics,
    Precision,
    Relation,
    RelationError,
    RelationHolds,
    RelationKind,
    SameInput,
    Sampleable,
    SetDynamics,
    VectorField,
    check_relation,
    has,
    refine,
)
from ddma.core.guarantee.guarantees import Citation
from ddma.core.relation.relations import _generic_check


@pytest.fixture(autouse=True)
def _clean_registries():
    """Every registry these tests extend is restored afterwards."""
    from ddma.benchmarks import _record
    from ddma.core import capability as capabilities
    from ddma.core.relation import relations

    saved = (
        dict(relations._REGISTRY),
        dict(relations._TRANSFERS),
        dict(_record._SPEC_KINDS),
        list(capabilities._CAPABILITIES),
    )
    yield
    for live, old in zip(
        (relations._REGISTRY, relations._TRANSFERS, _record._SPEC_KINDS), saved[:3]
    ):
        live.clear()
        live.update(old)
    capabilities._CAPABILITIES[:] = saved[3]


# ----------------------------------------------------------------------------- D2


def _lin(time=None, **kw):
    X, U = Box([0, 0], [1, 1]), Box([0], [1])
    A, B = [[0.5, 0.1], [0.0, 0.5]], [[0.2], [0.1]]
    return LinearSystem(A, B, X, U, time=time or core.DiscreteTime(), **kw)


def test_has_reads_declared_capabilities_by_time_domain():
    dt = _lin()
    ct = _lin(core.ContinuousTime())
    for cap in (PointDynamics, BoxDynamics, SetDynamics):
        assert has(dt, cap) and not has(ct, cap)
        assert isinstance(ct, cap)  # the structural check is what was wrong (D2)
    assert has(ct, VectorField) and not has(dt, VectorField)
    v = core.ContinuousTimeSystem(lambda x, u, w: -x, Box([0], [1]), Box([0], [1]))
    assert not has(v, Sampleable)  # sample(tau) was a name clash with Sampleable
    assert core.capabilities(v) == (VectorField,)


def test_has_for_data_driven_and_unknown_systems():
    X, U = Box([0], [1]), Box([0], [1])
    assert not has(core.DataDrivenSystem(X, U), BoxDynamics)
    assert not has(core.UnknownSystem(X, U), PointDynamics)
    msm = MinimalSimulatingMap(np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([[0.0], [1.0]]))
    t = core.DataDrivenSystem(X, U, model=msm)
    assert has(t, BoxDynamics) and has(t, SetDynamics)


def test_has_falls_back_to_isinstance_and_registry_is_open():
    class Stub:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return x_lo, x_hi

    assert has(Stub(), BoxDynamics)  # no declaration: structural answer, as before

    @core.register_capability
    @runtime_checkable
    class Kernel(Protocol):
        def kernel(self, x, u): ...

    class Declared:
        def kernel(self, x, u):
            return None

        def capabilities(self):
            return ()

    assert Kernel in core.registered_capabilities()
    assert not has(Declared(), Kernel)
    assert has(Declared(), Enumerable) is False


def test_subclass_that_adds_a_capability_keeps_it():
    @dataclasses.dataclass(frozen=True, eq=False)
    class Mono(core.DiscreteTimeSystem):
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return x_lo, x_hi

    m = Mono(lambda x, u, w: x, Box([0], [1]), Box([0], [1]))
    assert has(m, BoxDynamics) and has(m, PointDynamics) and not has(m, VectorField)
    d = core.DataDrivenSystem(Box([0, 0], [1, 1]), Box([0], [1]), model=_lin(core.ContinuousTime()))
    assert not has(d, BoxDynamics)


def test_discretize_and_deprecated_sample():
    ct = _lin(core.ContinuousTime())
    x, u = np.array([0.3, 0.4]), np.array([0.5])
    d = ct.discretize(0.1, 4)
    with pytest.warns(DeprecationWarning, match="discretize"):
        old = ct.sample(0.1, 4)
    np.testing.assert_array_equal(d.step(x, u), old.step(x, u))
    assert has(d, PointDynamics) and d.time.period == 0.1


def test_continuous_time_model_is_refused_by_the_abstraction():
    Px = RectangularPartition.uniform([0, 0], [1, 1], [2, 2])
    Pu = RectangularPartition.uniform([0], [1], [2])
    with pytest.raises(TypeError, match="discretize"):
        SymbolicAbstraction(Px, Pu, _lin(core.ContinuousTime()))


# ----------------------------------------------------------------------------- D5


@dataclass(frozen=True, eq=False)
class Table:
    """A finite system given by a successor function, with one output (Y = {0})."""

    n: int
    m: int
    step: object
    state_space: object = None
    input_space: object = None
    output_space: object = field(default_factory=lambda: IndexSet(1))
    initial: object = None
    name: str = "table"

    def __post_init__(self):
        object.__setattr__(self, "state_space", IndexSet(self.n))
        object.__setattr__(self, "input_space", IndexSet(self.m))
        if self.initial is None:
            object.__setattr__(self, "initial", self.state_space)

    def enabled(self, x):
        return [u for u in range(self.m) if len(self.step(int(x), u)) > 0]

    def successors(self, x, u):
        return list(self.step(int(x), int(u)))

    def output(self, x):
        return 0


def _custom_kind(key, **kw):
    base = dict(
        key=key,
        symbol="T_a \\preceq T_c",
        usual_left="abstract",
        transfers={"abstract": frozenset({"control"}), "concrete": frozenset()},
        start="initial_states",
        output_condition=True,
        needs_interface=False,
        sources=(Citation("test", "none"),),
        check=_generic_check,
    )
    base.update(kw)
    return core.register_relation_kind(RelationKind(**base), replace=True)


def _custom_abstraction(key, delta=0.0):
    conc, abst = Table(4, 2, lambda x, u: [(x + u) % 4]), Table(2, 2, lambda x, u: [x])
    match = Equal() if core.relation_kind(key).output_condition else None
    r = Relation(key, "abstract", match, precision=Precision(0.0, delta), witness=None)
    g = Guarantee(RelationHolds(r), status="new_unproven")
    return Abstraction(conc, abst, r, (g,), Method("custom"))


def test_delta_follows_the_stochastic_flag_not_the_key():
    _custom_kind(
        "test_stochastic_kind",
        stochastic=True,
        output_condition=False,
        transfer_conditions="up to the probability error delta",
    )
    _custom_kind("test_exact_kind", output_condition=False)
    assert _custom_abstraction("test_stochastic_kind", 0.1).relation.precision.delta == 0.1
    with pytest.raises(RelationError, match="stochastic"):
        _custom_abstraction("test_exact_kind", 0.1)
    assert core.relation_kind("stochastic_simulation").stochastic
    assert not core.relation_kind("alternating_simulation").stochastic
    assert core.relation_kind("stochastic_simulation").to_dict()["stochastic"] is True


def test_registered_kind_brings_refinement_and_falsifier():
    calls = {}

    def my_refine(controller, abstraction):
        calls["refine"] = (controller, abstraction.relation.kind)
        return "refined"

    def my_moves(game, x_c, x_a):
        calls.setdefault("moves", 0)
        calls["moves"] += 1

    _custom_kind(
        "test_hooked_kind",
        refine=my_refine,
        play={"abstract": Player(my_moves)},
    )
    a = _custom_abstraction("test_hooked_kind")
    assert refine("ctrl", a) == "refined" and calls["refine"] == ("ctrl", "test_hooked_kind")
    assert "test_hooked_kind" in core.refinable_kinds()

    @dataclass(frozen=True)
    class Mod2:
        name: str = "mod2"

        def abstract_state(self, x_c):
            return int(np.asarray(x_c)) % 2

        def contains(self, x_c, x_a):
            return int(np.asarray(x_c)) % 2 == int(x_a)

    r = dataclasses.replace(a.relation, witness=Mod2())
    a2 = Abstraction(a.concrete, a.abstract, r, (Guarantee(RelationHolds(r)),), Method("m"))
    rep = check_relation(
        a2, lambda x, u, rng: x, states=np.arange(4.0), rng=np.random.default_rng(0)
    )
    assert calls["moves"] == 4 and rep.n_pairs == 4

    _custom_kind("test_bare_kind")
    bare = _custom_abstraction("test_bare_kind")
    with pytest.raises(NotImplementedError, match="refinement rule"):
        refine("ctrl", bare)


def test_builtin_hooks_and_open_transfers():
    k = core.relation_kind("alternating_simulation")
    assert k.refine is not None and set(k.play) == {"abstract"}
    assert set(core.relation_kind("simulation").play) == {"concrete"}
    assert core.relation_kind("feedback_refinement").refine is not None
    assert core.relation_kind("behaviour_inclusion").refine is None
    with pytest.raises(ValueError, match="drawn from"):
        _custom_kind("test_bad_transfer", transfers={"abstract": frozenset({"probability"})})
    core.register_transfer("test_probability", "a probability bound transfers")
    _custom_kind("test_good_transfer", transfers={"abstract": frozenset({"test_probability"})})
    assert "test_probability" in core.registered_transfers()
    with pytest.raises(ValueError, match="another meaning"):
        core.register_transfer("control", "something else")
    with pytest.raises(ValueError, match="identifier"):
        core.register_transfer("pctl-bound", "a bound")
    with pytest.raises(ValueError, match="transfer_conditions"):
        _custom_kind("test_stochastic_no_conditions", stochastic=True)
    with pytest.raises(ValueError, match="play"):
        _custom_kind("test_bad_play", play={"left": Player(lambda g, x, a: None)})


# ----------------------------------------------------------------------------- D6


class ListPartition:
    """A partition of a few points with no ``covers``, ``shape``, ``lo`` or ``hi``: only the
    protocol members and BoxCells."""

    def __init__(self, points):
        self.points = np.atleast_2d(np.asarray(points, dtype=float))

    @property
    def n_cells(self):
        return self.points.shape[0]

    @property
    def ndim(self):
        return self.points.shape[1]

    def index_of(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        out = []
        for row in x:
            hit = np.flatnonzero(np.all(self.points == row, axis=1))
            if hit.size == 0:
                raise ValueError("a point outside the partition")
            out.append(int(hit[0]))
        return np.array(out)

    def cell(self, q):
        return FiniteSet(self.points[int(q)][None, :])

    def cells_meeting(self, S):
        return np.flatnonzero(np.asarray(S.contains(self.points)).reshape(-1))

    def cell_boxes(self, q):
        q = np.asarray(q, dtype=np.intp).reshape(-1)
        return self.points[q].copy(), self.points[q].copy()


def test_cell_membership_on_any_partition():
    P = FinitePointPartition([[0.0], [0.5], [1.0]])
    w = CellMembership(P)  # was AttributeError: no locate (D6)
    assert w.abstract_state([0.5]) == 1 and w.contains([1.0], 2) and not w.contains([0.3], 0)
    assert w.to_dict()["shape"] == [3]
    L = ListPartition([[0.0], [2.0]])
    wl = CellMembership(L)
    assert wl.abstract_state([2.0]) == 1 and not wl.contains([1.0], 0)
    assert wl.to_dict()["shape"] == [2]
    assert core.relation.relations.functional_image(wl, [1.0]) is None
    with pytest.raises(ValueError, match="dimension"):
        wl.contains([1.0, 2.0], 0)
    assert core.CellInputs(L).to_dict()["shape"] == [2]


def test_grid_witness_unchanged():
    Px = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    w = CellMembership(Px)
    x = np.random.default_rng(1).uniform(0, 1, (50, 2))
    np.testing.assert_array_equal(w.abstract_state(x), Px.index_of(x))
    assert not w.contains([1.5, 0.5], 0)
    with pytest.raises(ValueError, match="dimension"):
        w.abstract_state(np.zeros((1, 3)))


def test_abstraction_accepts_any_point_partition():
    Px = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    pts = [[0.1], [0.6]]
    L = _lin()
    a = SymbolicAbstraction(Px, ListPartition(pts), L)
    b = SymbolicAbstraction(Px, FinitePointPartition(pts), L)
    np.testing.assert_array_equal(a.enabled, b.enabled)
    np.testing.assert_array_equal(a.first, b.first)
    rec = a.as_abstraction()
    assert isinstance(rec.concrete.input_space, FiniteSet)

    class Boxes(ListPartition):
        def cell_boxes(self, q):
            lo, hi = super().cell_boxes(q)
            return lo, hi + 0.1

    with pytest.raises(NotImplementedError, match="point cells"):
        SymbolicAbstraction(Px, Boxes(pts), L)
    with pytest.raises(TypeError, match="box cells"):
        SymbolicAbstraction(Px, object(), L)


def test_grid_finite_system_and_deprecated_alias():
    Px = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    Pu = RectangularPartition.uniform([0], [1], [2])
    T = SymbolicAbstraction(Px, Pu, _lin()).as_abstraction().abstract
    assert isinstance(T, core.GridFiniteSystem) and has(T, FiniteDynamics)
    assert T.to_dict()["class"] == "GridFiniteSystem"
    with pytest.warns(DeprecationWarning, match="GridFiniteSystem"):
        assert core.FiniteSystem is core.GridFiniteSystem


# ----------------------------------------------------------------------------- D4, D10


def _entry(system, spec="none"):
    return benchmarks.Benchmark(
        id="t",
        catalogue_id="T",
        title="t",
        system=system,
        sets={},
        spec=benchmarks.Specification(spec),
        tags=(),
        source=benchmarks.Source("makdesi2023thesis", "test"),
    )


def test_benchmark_takes_any_core_system():
    X, U = Box([0, 0], [1, 1]), Box([0], [1])
    b = _entry(core.UnknownSystem(X, U))
    assert b.sets["X"] is X
    with pytest.raises(NotImplementedError, match="does not produce data"):
        b.sample_data(np.random.default_rng(0), 3)

    @dataclass(frozen=True)
    class Outside:  # a system of another package with the core signature
        state_space: object = field(default_factory=lambda: X)
        input_space: object = field(default_factory=lambda: U)
        output_space: object = field(default_factory=lambda: X)
        initial: object = field(default_factory=lambda: X)
        time: object = field(default_factory=core.DiscreteTime)
        disturbance: object = None
        measurement_noise: object = None

        def output(self, x):
            return x

    assert _entry(Outside()).sets["U"] is U


def test_spec_kinds_are_open():
    with pytest.raises(ValueError, match="register_spec_kind"):
        benchmarks.Specification("pctl")
    benchmarks.register_spec_kind("test_pctl", "a PCTL formula over the named sets")
    assert benchmarks.Specification("test_pctl").kind == "test_pctl"
    assert "safety" in benchmarks.spec_kinds()
    with pytest.raises(ValueError, match="already registered"):
        benchmarks.register_spec_kind("safety", "something else")


def test_source_is_a_core_citation():
    s = benchmarks.Source("makdesi2023thesis", "Sec. 5", notes="n")
    assert isinstance(s, Citation) and str(s) == "makdesi2023thesis, Sec. 5"
    assert s.to_dict() == {"key": "makdesi2023thesis", "location": "Sec. 5", "notes": "n"}
    for b in benchmarks.all_benchmarks():
        assert isinstance(b.source, Citation)


# ----------------------------------------------------------------------------- C11-C16


def test_linear_output_survives_replace_and_pickle():
    X, U = Box([0], [1]), Box([0], [1])
    L = LinearSystem([[1.0]], [[1.0]], X, U, C=[[2.0]], D=[[1.0]])
    x, u = np.array([[1.0]]), np.array([[1.0]])
    np.testing.assert_allclose(dataclasses.replace(L, name="r").output(x, u), [[3.0]])
    L2 = LinearSystem([[1.0]], [[1.0]], X, U, C=[[2.0]])
    P = pickle.loads(pickle.dumps(L2))
    np.testing.assert_allclose(P.output(x), [[2.0]])
    assert P.to_dict() == L2.to_dict()
    with pytest.raises(TypeError, match="D != 0"):
        L.output_map(x)
    L3 = LinearSystem([[1.0, 0.0], [0.0, 1.0]], [[1.0], [0.0]], Box([0, 0], [1, 1]), U)
    L4 = dataclasses.replace(L3, C=[[1.0, 0.0]], D=[[0.0]])
    assert L3.output_space is L3.state_space and L4.output_space is None
    np.testing.assert_allclose(L4.output(np.array([[2.0, 3.0]])), [[2.0]])


def test_empty_successor_set():
    class Empty:
        def successor_box(self, x_lo, x_hi, u_lo, u_hi):
            return np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])

    e = core.box_successors(Empty(), Box([0, 0], [1, 1]), Box([0], [1]))
    assert isinstance(e, EmptySet) and e.dim == 2 and e.is_empty
    assert e.contains([0.5, 0.5]) is False
    assert not e.contains(np.zeros((3, 2))).any()
    assert e.to_dict() == {"type": "empty_set", "dim": 2}
    again = _lin().successors(e, Box([0], [1]))  # Post of the empty set is empty
    assert isinstance(again, EmptySet) and again.dim == 2


def test_old_pickles_load_under_the_new_names():
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (30, 2))
    R = Z[:, :1] + 0.5 * Z[:, 1:]
    m = MinimalSimulatingMap(Z, R, w_lo=-0.01, w_hi=0.02)
    old_state = dict(m.__dict__)
    for new, old in (("R", "Y"), ("w_lo", "d_lo"), ("w_hi", "d_hi")):
        old_state[old] = old_state.pop(new)
    restored = object.__new__(MinimalSimulatingMap)
    with pytest.warns(DeprecationWarning, match="pickled with the old attribute names"):
        restored.__setstate__(old_state)
    z = np.array([[0.2, 0.3]])
    np.testing.assert_array_equal(restored.bounds(z)[0], m.bounds(z)[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        again = pickle.loads(pickle.dumps(m))  # a new pickle: no warning
    np.testing.assert_array_equal(again.bounds(z)[1], m.bounds(z)[1])


def test_copies_of_sets_stay_read_only():
    for s in (Box([0, 0], [1, 1]), FiniteSet([[0.0, 1.0], [2.0, 3.0]])):
        for c in (copy.deepcopy(s), pickle.loads(pickle.dumps(s)), copy.copy(s)):
            arrays = (c.lo, c.hi) if isinstance(c, Box) else (c.points,)
            assert not any(a.flags.writeable for a in arrays) and c == s


def test_linear_model_keeps_its_disturbance_in_t_sys():
    W = Box([-0.01], [0.01])
    L = _lin(E=[[1.0], [0.0]], disturbance=W)
    Px = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    Pu = RectangularPartition.uniform([0], [1], [2])
    rec = SymbolicAbstraction(Px, Pu, L).as_abstraction()
    assert rec.concrete.disturbance is L.disturbance


def test_unused_names_still_importable():
    # names other modules may import keep working
    assert ddma.core.controller.refinement.REFINABLE_KINDS == (
        "alternating_simulation",
        "feedback_refinement",
    )
    assert PartitionedSimulatingMap and ClosedLoopSimulated and SameInput


def test_registered_player_runs_for_a_stochastic_relation():
    seen = []

    @dataclass(frozen=True)
    class Mod2:
        name: str = "mod2"

        def abstract_state(self, x_c):
            return int(np.asarray(x_c)) % 2

        def contains(self, x_c, x_a):
            return int(np.asarray(x_c)) % 2 == int(x_a)

    _custom_kind(
        "test_stochastic_played",
        stochastic=True,
        output_condition=False,
        transfer_conditions="up to delta",
        play={"abstract": Player(lambda game, x_c, x_a: seen.append(x_a))},
    )
    conc, abst = Table(4, 2, lambda x, u: [(x + u) % 4]), Table(2, 2, lambda x, u: [x])
    r = Relation("test_stochastic_played", "abstract", None, Precision(0.0, 0.05), Mod2())
    a = Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("m"))
    rep = check_relation(a, lambda x, u, rng: x, states=np.arange(4.0))
    assert seen == [0, 1, 0, 1] and rep.n_pairs == 4
