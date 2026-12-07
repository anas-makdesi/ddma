"""Controller refinement and the relation falsifier (roadmap M1.1b)."""

from dataclasses import dataclass, field

import numpy as np
import pytest

from ddma import (
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    core,
    safety,
)
from ddma.core import (
    Abstraction,
    Citation,
    ClosedLoopSimulated,
    Equal,
    Guarantee,
    IndexSet,
    Method,
    Precision,
    Relation,
    RelationError,
    RelationHolds,
    SameInput,
    check_relation,
    refine,
)

W_HI = 0.01


def true_step(x, u, rng):
    """The system the example's data come from, with w uniform in [0, W_HI]."""
    return 0.5 * np.asarray(x) + 0.2 * np.asarray(u)[0] + 0.25 + rng.uniform(0, W_HI, 2)


def wrong_step(x, u, rng):
    """Not the system the abstraction was learned from: it moves further."""
    return 0.5 * np.asarray(x) + 0.2 * np.asarray(u)[0] + 0.4


@pytest.fixture(scope="module")
def example():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (3000, 2))
    U = rng.uniform(0, 1, (3000, 1))
    Xn = 0.5 * X + 0.2 * U + 0.25
    Px = RectangularPartition.uniform([0, 0], [1, 1], [8, 8])
    Pu = RectangularPartition.uniform([0], [1], [3])
    J = RectangularPartition.product(Px, Pu)
    S = PartitionedSimulatingMap.from_data(np.hstack([X, U]), Xn, J, 0.0, W_HI)
    A = SymbolicAbstraction(Px, Pu, S)
    ctrl = safety(A, np.ones(Px.n_cells, bool))
    return dict(Px=Px, A=A, a=A.as_abstraction(), ctrl=ctrl)


# ----------------------------------------------------------------------------- toy systems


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

    def output(self, x):
        return 0

    def enabled(self, x):
        return np.arange(self.m)

    def successors(self, x, u):
        return np.asarray(self.step(int(x), int(u)), dtype=int)

    def to_dict(self):
        return {"type": "system", "name": self.name}


@dataclass(frozen=True)
class Pairs:
    """A witness given by its pairs (not functional)."""

    pairs: frozenset
    name: str = "pairs"

    def contains(self, x_c, x_a):
        return (int(np.asarray(x_c)), int(x_a)) in self.pairs

    def to_dict(self):
        return {"type": "witness", "name": self.name}


@dataclass(frozen=True)
class Parity:
    """A functional witness: x -> x mod 2."""

    name: str = "parity"

    def abstract_state(self, x_c):
        return int(np.asarray(x_c)) % 2

    def contains(self, x_c, x_a):
        return int(np.asarray(x_c)) % 2 == int(x_a)

    def to_dict(self):
        return {"type": "witness", "name": self.name}


def toy(kind, left, witness, abstract_step, concrete_step=lambda x, u: [(x + 1 + u) % 4]):
    conc = Table(4, 2, concrete_step, name="T_c")
    abst = Table(2, 2, abstract_step, name="T_a")
    iface = SameInput() if kind == "alternating_simulation" else None
    r = Relation(kind, left, Equal(), witness=witness, interface=iface)
    g = Guarantee(RelationHolds(r), status="new_unproven")
    return Abstraction(conc, abst, r, (g,), Method("toy"))


def table_sim(abstraction):
    """Simulator of a Table: a random successor; None for a disabled input."""

    def sim(x, u, rng):
        succ = abstraction.concrete.successors(x, u)
        return None if len(succ) == 0 else succ[int(rng.integers(len(succ)))]

    return sim


class AllowState:
    """Abstract controller: input = abstract state."""

    def allowed_inputs(self, x_a):
        return [int(x_a)]


# ----------------------------------------------------------------------------- refine


def test_static_refinement_equals_the_symbolic_controller(example):
    rc = refine(example["ctrl"], example["a"])
    assert rc.static and rc.start([0.1, 0.1]) is None
    rng = np.random.default_rng(1)
    for x in np.vstack([rng.uniform(-0.1, 1.1, (300, 2)), [[1.0, 1.0], [0.0, 0.0]]]):
        u, u_ref = rc(x), example["ctrl"](x)
        if u_ref is None:
            assert u is None
        else:
            np.testing.assert_array_equal(u, u_ref)
    q = example["a"].relation.witness.abstract_state([0.1, 0.1])
    assert list(rc.controller.allowed_inputs(q)) == list(example["ctrl"].input_cells([0.1, 0.1]))


def test_refined_guarantee_and_closed_loop(example):
    a, rc = example["a"], refine(example["ctrl"], example["a"])
    g = rc.guarantee
    assert isinstance(g.claim, ClosedLoopSimulated) and g.claim.kind == "closed_loop_simulated"
    # ddma's own cells: the static case rests on the proof of thesis Thm. 3 [elementary]
    assert a.guarantee.status == "published" and g.status == "published"
    assert {s.key for s in g.sources} == {"tabuada2009verification", "makdesi2023thesis"}
    assert g.results == ("R-0002", "R-0004")
    assert all(d in g.depends_on for d in a.guarantees)
    assert g.to_dict()["claim"]["kind"] == "closed_loop_simulated"
    # the winning set is kept by the true system under the refined controller
    rng = np.random.default_rng(2)
    dom = example["ctrl"].domain
    starts = [x for x in rng.uniform(0, 1, (40, 2)) if example["ctrl"](x) is not None]
    assert starts
    for x0 in starts:
        xs, us = rc.closed_loop(x0, true_step, 30, pick="random", rng=rng)
        assert len(xs) == 31 and len(us) == 30
        q = np.ravel_multi_index(tuple(example["Px"].locate(xs).T), example["Px"].shape)
        assert dom[q].all()


def test_static_refinement_through_another_witness_is_new():
    """A functional witness other than ddma's cells: static refinement is R-0013."""
    ab = toy("alternating_simulation", "abstract", Parity(), lambda q, u: [(q + 1 + u) % 2])
    ab = Abstraction(
        ab.concrete, ab.abstract, ab.relation, (Guarantee(RelationHolds(ab.relation), sources=(
            Citation("tabuada2009verification"),)),), Method("toy"),
    )  # fmt: skip
    rc = refine(AllowState(), ab)
    assert rc.static and rc.guarantee.status == "new_unproven"
    assert rc.guarantee.results == ("R-0004", "R-0013") and "R-0013" in rc.guarantee.note


def test_cells_asserted_by_hand_stay_new(example):
    """ddma's cell witness and interface, but a relation asserted by hand (not the thesis
    Thm. 3 chain): an alternating simulation only gives some answering input, so R-0013."""
    a = example["a"]
    g = Guarantee(RelationHolds(a.relation), sources=(Citation("tabuada2009verification"),))
    ab = Abstraction(a.concrete, a.abstract, a.relation, (g,), Method("user"))
    rc = refine(example["ctrl"], ab)
    assert rc.static and rc.guarantee.status == "new_unproven"
    assert rc.guarantee.results == ("R-0004", "R-0013")


def test_refine_refuses_relations_that_do_not_transfer_control(example):
    with pytest.raises(TypeError):
        refine(example["ctrl"], object())
    # a lower abstraction: alternating simulation with the concrete system on the left
    lower = toy("alternating_simulation", "concrete", Parity(), lambda a, u: [1 - a])
    assert lower.relation.transfers == {"negative"}
    with pytest.raises(ValueError, match="does not transfer controllers"):
        refine(AllowState(), lower)
    # simulation (concrete left) transfers verification only
    sim = toy("simulation", "concrete", Parity(), lambda a, u: [0, 1])
    with pytest.raises(ValueError, match="does not transfer controllers"):
        refine(AllowState(), sim)
    # no relation
    g = Guarantee(core.ValueBounds("safety", 3), sources=(core.Citation("x"),))
    none = Abstraction(sim.concrete, sim.abstract, None, (g,), Method("m"))
    with pytest.raises(ValueError, match="no relation"):
        refine(AllowState(), none)
    # not an abstract controller
    up = toy("alternating_simulation", "abstract", Parity(), lambda a, u: [0, 1])
    with pytest.raises(TypeError, match="allowed_inputs"):
        refine(object(), up)


def test_refine_refuses_approximate_relations():
    @dataclass(frozen=True)
    class Within:
        name: str = "within"

        def matches(self, y_left, y_right, precision):
            return True

        def to_dict(self):
            return {"type": "output_match", "name": self.name}

    conc = Table(4, 2, lambda x, u: [x], name="T_c")
    abst = Table(2, 2, lambda a, u: [a], name="T_a")
    r = Relation(
        "alternating_simulation", "abstract", Within(), Precision(0.1), Parity(), SameInput()
    )
    a = Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("toy"))
    with pytest.raises(NotImplementedError, match="approximate"):
        refine(AllowState(), a)
    with pytest.raises(NotImplementedError, match="approximate"):
        check_relation(a, table_sim(a), np.random.default_rng(0))


def test_dynamic_refinement_tracks_the_abstract_state():
    # every abstract successor is possible, so R holds; R is not functional (0 ~ 0 and 1)
    R = Pairs(frozenset({(0, 0), (0, 1), (1, 1), (2, 0), (3, 1)}))
    a = toy("alternating_simulation", "abstract", R, lambda q, u: [0, 1])
    rc = refine(AllowState(), a)
    assert not rc.static and rc.guarantee.status == "new_unproven"  # rests on a toy
    assert rc.guarantee.note.startswith("refined controller S_cont x_F S_abs")
    assert rc.start(0) == 0 and rc.start(3) == 1
    assert rc.abstract_state(2, memory=0) == 0
    xs, us = rc.closed_loop(0, table_sim(a), 10, rng=np.random.default_rng(0))
    assert len(xs) == 11
    mem = rc.start(0)
    u, u_a = rc.choose(0, mem)
    assert u == u_a == 0
    assert rc.update(mem, u_a, 1) == 1
    # an abstraction that cannot follow the concrete system: the update finds no successor
    bad = toy("alternating_simulation", "abstract", R, lambda q, u: [q])
    rb = refine(AllowState(), bad)
    with pytest.raises(RelationError, match="counterexample"):
        rb.update(rb.start(2), 0, 3)  # 2 ~ 0 only, 0 stays 0, but 3 ~ 1 only
    with pytest.raises(ValueError):
        rc.choose(0, 0, pick="nearest")


def test_dynamic_published_when_the_abstraction_is():
    R = Pairs(frozenset({(0, 0), (1, 1), (2, 0), (3, 1)}))
    conc = Table(4, 2, lambda x, u: [(x + 1 + u) % 4], name="T_c")
    abst = Table(2, 2, lambda q, u: [0, 1], name="T_a")
    r = Relation("alternating_simulation", "abstract", Equal(), witness=R, interface=SameInput())
    g = Guarantee(RelationHolds(r), sources=(core.Citation("k", "Thm. 1"),))
    rc = refine(AllowState(), Abstraction(conc, abst, r, (g,), Method("toy")))
    assert rc.guarantee.status == "published"


# ----------------------------------------------------------------------------- falsifier


def test_falsifier_finds_nothing_for_the_true_system(example):
    rep = check_relation(example["a"], true_step, np.random.default_rng(3), n=150, successors=2)
    assert not rep.refuted and rep.n_pairs == 150 and rep.n_moves > 50
    assert "not a proof" in rep.describe()


def test_falsifier_refutes_a_wrong_system(example):
    a = example["a"]
    rep = check_relation(a, wrong_step, np.random.default_rng(3), n=150)
    assert rep.refuted and rep.n_violations["move"] > 0
    assert len(rep.counterexamples) == 10 and "refuted" in rep.describe()
    cx = rep.counterexamples[0]
    q_next = a.relation.witness.abstract_state(cx.x_c_next)
    in_x = example["Px"].contains(np.atleast_2d(cx.x_c_next))[0]
    assert not in_x or q_next not in a.abstract.successors(cx.x_a, cx.u_a)
    assert cx.to_dict()["condition"] == "move"


def test_falsifier_is_deterministic_with_given_states(example):
    states = np.random.default_rng(5).uniform(0, 1, (40, 2))

    def det(x, u, rng):
        return 0.5 * x + 0.2 * u[0] + 0.4

    counts = [
        check_relation(example["a"], det, np.random.default_rng(s), states=states).n_violations
        for s in (0, 1)
    ]
    assert counts[0] == counts[1] and counts[0]["move"] > 0


def test_falsifier_plays_simulation_and_its_start_condition():
    ok = toy("simulation", "concrete", Parity(), lambda a, u: [1 - a],
             concrete_step=lambda x, u: [(x + 1) % 4])  # fmt: skip
    rep = check_relation(ok, table_sim(ok), np.random.default_rng(0), n=50, concrete_inputs=2)
    assert not rep.refuted and rep.n_moves == 100
    bad = toy("simulation", "concrete", Parity(), lambda a, u: [a],
              concrete_step=lambda x, u: [(x + 1) % 4])  # fmt: skip
    rep = check_relation(bad, table_sim(bad), np.random.default_rng(0), n=50)
    assert rep.refuted and rep.n_violations["move"] == 50
    # start condition: abstract initial set {0} misses the odd concrete states
    conc = Table(4, 2, lambda x, u: [(x + 1) % 4], name="T_c")
    abst = Table(2, 2, lambda a, u: [1 - a], initial=IndexSet(1), name="T_a")
    r = Relation("simulation", "concrete", Equal(), witness=Parity())
    a = Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("toy"))
    rep = check_relation(a, table_sim(a), states=[0, 1, 2, 3])
    assert rep.n_violations["start"] == 2


def test_falsifier_non_functional_witness_and_not_enabled():
    R = Pairs(frozenset({(0, 0), (0, 1), (1, 1), (2, 0), (3, 1)}))
    a = toy("alternating_simulation", "abstract", R, lambda q, u: [0, 1])
    rep = check_relation(a, table_sim(a), np.random.default_rng(0), states=[0, 1, 2, 3])
    assert not rep.refuted and rep.n_pairs == 4 and rep.n_moves == 8
    bad = toy("alternating_simulation", "abstract", R, lambda q, u: [q])
    assert check_relation(bad, table_sim(bad), np.random.default_rng(0), n=30).refuted
    rep = check_relation(a, lambda x, u, rng: None, states=[0])
    assert rep.n_violations["not_enabled"] == 2
    # a pair outside the relation's domain is skipped
    part = Pairs(frozenset({(0, 0)}))
    b = toy("alternating_simulation", "abstract", part, lambda q, u: [0, 1])
    rep = check_relation(b, table_sim(b), states=[0, 1])
    assert rep.skipped == 1 and rep.n_pairs == 1


def test_falsifier_refuses_what_it_cannot_play(example):
    lower = toy("alternating_simulation", "concrete", Parity(), lambda a, u: [1 - a])
    with pytest.raises(NotImplementedError, match="no falsifier"):
        check_relation(lower, table_sim(lower))
    g = Guarantee(core.ValueBounds("safety", 3), sources=(core.Citation("x"),))
    none = Abstraction(lower.concrete, lower.abstract, None, (g,), Method("m"))
    with pytest.raises(ValueError, match="no relation"):
        check_relation(none, table_sim(lower))


def test_refine_drops_disabled_inputs_and_starts_from_initial_states():
    R = Pairs(frozenset({(0, 0), (0, 1), (1, 1), (2, 0), (3, 1)}))
    conc = Table(4, 2, lambda x, u: [(x + 1 + u) % 4], name="T_c")

    @dataclass(frozen=True, eq=False)
    class OnlyZero(Table):
        def enabled(self, x):
            return np.array([0])

    abst = OnlyZero(2, 2, lambda q, u: [0, 1], initial=IndexSet(1), name="T_a")
    r = Relation("alternating_simulation", "abstract", Equal(), witness=R, interface=SameInput())
    a = Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("toy"))

    class Both:
        def allowed_inputs(self, x_a):
            return [1, 0]  # input 1 is not enabled at any abstract state

    rc = refine(Both(), a)
    assert [u for u, _ in rc.answers(0, 1)] == [0]
    assert rc.start(0) == 0  # 0 ~ 0 and 1, but only abstract state 0 is initial
    assert rc.start(1) is None  # 1 ~ 1 only, which is not initial


def test_refine_needs_equal_outputs_and_a_point_for_center():
    @dataclass(frozen=True)
    class Any_:
        name: str = "any"

        def matches(self, y_left, y_right, precision):
            return True

        def to_dict(self):
            return {"type": "output_match", "name": self.name}

    conc = Table(4, 2, lambda x, u: [x], name="T_c")
    abst = Table(2, 2, lambda a, u: [a], name="T_a")
    r = Relation(
        "alternating_simulation", "abstract", Any_(), witness=Parity(), interface=SameInput()
    )
    a = Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("toy"))
    with pytest.raises(NotImplementedError, match="equal outputs"):
        refine(AllowState(), a)

    @dataclass(frozen=True)
    class SetAnswer:
        name: str = "set_answer"

        def concrete_inputs(self, x_c, x_a, u_a):
            return IndexSet(2)

        def to_dict(self):
            return {"type": "interface", "name": self.name}

    r = Relation(
        "alternating_simulation", "abstract", Equal(), witness=Parity(), interface=SetAnswer()
    )
    rc = refine(
        AllowState(), Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("t"))
    )
    with pytest.raises(NotImplementedError, match="box answer"):
        rc(0)
    assert rc(0, pick="random", rng=np.random.default_rng(0)) in (0, 1)


def test_review_fixes_shapes_vectors_and_mismatched_controllers(example):
    a, rc = example["a"], refine(example["ctrl"], example["a"])
    # a simulator returning a column is read as one state, not as a refutation
    col = check_relation(
        a, lambda x, u, rng: (0.5 * x + 0.2 * u[0] + 0.255)[:, None], states=[[0.5, 0.5]]
    )
    assert not col.refuted and col.n_moves > 0
    # a state of the wrong dimension is an error, not a skipped pair
    with pytest.raises(ValueError, match="dimension"):
        check_relation(a, true_step, states=np.zeros((2, 5)))
    # a simulator that refuses the input stops the closed loop with a clear error
    with pytest.raises(RelationError, match="not enabled"):
        rc.closed_loop([0.5, 0.5], lambda x, u, rng: None, 3)
    # a controller synthesised on another abstraction is refused
    other = SymbolicAbstraction(
        example["Px"], example["A"].U, example["A"].sim_map
    )  # same grid, different object
    with pytest.raises(ValueError, match="another abstraction"):
        refine(safety(other, np.ones(example["Px"].n_cells, bool)), a)


def test_vector_states_and_inputs_compare_as_whole_points():
    @dataclass(frozen=True, eq=False)
    class Vec:
        """Two abstract states (0,0) and (1,0) in R^2, identity witness on them."""

        state_space: object = None
        input_space: object = None
        output_space: object = field(default_factory=lambda: IndexSet(1))
        initial: object = None
        name: str = "vec"
        succ: tuple = ((0.0, 1.0), (2.0, 3.0))

        def output(self, x):
            return 0

        def enabled(self, x):
            return np.array([[0.0, 0.0], [1.0, 0.0]])

        def successors(self, x, u):
            return np.array(self.succ)

        def to_dict(self):
            return {"type": "system", "name": self.name}

    conc, abst = Vec(name="T_c"), Vec(name="T_a")
    r = Relation(
        "alternating_simulation", "abstract", Equal(), witness=core.Identity(),
        interface=SameInput(),
    )  # fmt: skip
    a = Abstraction(conc, abst, r, (Guarantee(RelationHolds(r)),), Method("toy"))
    # (0, 5) shares a coordinate with (0, 1) but is no successor: refuted
    rep = check_relation(a, lambda x, u, rng: np.array([0.0, 5.0]), states=[[0.0, 0.0]])
    assert rep.n_violations["move"] == 2

    class Vin:
        def allowed_inputs(self, x_a):
            return [np.array([1.0, 0.0]), np.array([5.0, 5.0])]

    rc = refine(Vin(), a)
    assert [list(u) for u, _ in rc.answers([0.0, 0.0])] == [[1.0, 0.0]]
