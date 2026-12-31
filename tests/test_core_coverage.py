"""Relations that hold for most states of a cell (ddma.core.relation.coverage, R-0097)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

import ddma
from ddma import comparison as cmp
from ddma import core

PAC = "pac_alternating_simulation"
RUNS = "sampled_run_alternating_simulation"
Z = 0.1


def _step(x):
    """The example of R-0097, item 3: cells A = [0, 1), B = [1, 2), C = [2, 3)."""
    x = np.asarray(x, float)
    return np.where(x < 1, 2 - Z / 2, np.where(x < 2 - Z, 1.5, 2.5))


def _parts(points=((0.0,),), **system):
    grid = ddma.RectangularPartition.uniform([0.0], [3.0], [3])
    U = core.Box([0.0], [1.0])
    concrete = core.UnknownSystem(core.Box([0.0], [3.0]), U, **system)
    T = core.ExplicitTransitions(np.ones((3, 1), bool), [0, 1, 2, 3], [1, 1, 2])
    abstract = core.FiniteTransitionSystem(
        T, output_space=concrete.state_space, output_map=core.PointOutput([[0.5], [1.5], [2.5]])
    )
    relation = core.Relation(
        PAC,
        "abstract",
        core.Distance("2"),
        core.Precision(0.5),
        core.CellMembership(grid),
        core.InputPoints(np.asarray(points, float)),
        coverage=core.MostStates(Z),
    )
    return concrete, abstract, relation


def _abstraction(relation=None, beta=0.01, **kw):
    c, a, r = _parts(**kw)
    r = r if relation is None else relation
    g = core.Guarantee(
        core.RelationHolds(r),
        confidence=1 - beta,
        sources=(core.Citation("devonport2021symbolic", "Thm. 2"),),
    )
    return core.Abstraction(c, a, r, (g,), core.Method("test"))


def test_kind_is_partial_and_transfers_no_answer_for_every_state():
    k = core.relation_kind(PAC)
    assert k.partial and not k.stochastic and k.compose is None and k.refine is None
    assert k.transfers == {"abstract": {"control_most_states"}, "concrete": frozenset()}
    assert "control_most_states" in core.registered_transfers()
    entry = [e for e in core.relation.relations.builtin_table()["kinds"] if e["key"] == PAC][0]
    assert k.to_dict() == entry
    assert [q for q, v in core.relation_kinds().items() if v.partial] == [PAC, RUNS]
    for t in ("control", "verification", "negative"):
        bad = replace(k, key="tmp", transfers={"abstract": {t}, "concrete": set()})
        with pytest.raises(ValueError, match="partial kind"):
            core.register_relation_kind(bad)


def test_relation_record_and_side_conditions():
    A = _abstraction()
    assert A.relation.transfers == {"control_most_states"}
    d = json.loads(json.dumps(A.relation.to_dict()))
    assert d["coverage"] == {
        "type": "most_states", "violation": Z, "law": "uniform on each cell", "moves": 1,
    }  # fmt: skip
    r = A.relation
    for change, why in [
        ({"coverage": None}, "give a coverage"),
        ({"left": "concrete"}, "on the left"),
        ({"two_sided": True}, "one-sided"),
        ({"interface": None}, "interface"),
        ({"interface": core.InputPoints([[2.0]])}, "not in the concrete input set"),
        ({"witness": None}, "functional witness"),
        ({"witness": core.BoxMembership(1)}, "functional witness"),
        ({"witness": core.ComposedWitness(core.Identity(), core.BoxMembership(1))}, "functional"),
        ({"output_match": core.Deviation()}, "error range"),
    ]:
        with pytest.raises(core.RelationError, match=why):
            _abstraction(replace(r, **change))
    W = core.Uncertainty(core.Box([0.0], [0.1]))
    with pytest.raises(core.RelationError, match="deterministic system"):
        _abstraction(disturbance=W)
    with pytest.raises(core.RelationError, match="deterministic system"):
        _abstraction(measurement_noise=W)


def test_random_system_is_refused():
    c, a, r = _parts()
    noisy = core.StochasticSystem(
        dynamics=lambda x, u, w, e: x + e,
        state_space=c.state_space,
        input_space=c.input_space,
        noise=core.GaussianNoise([0.0], [[0.01]]),
    )
    with pytest.raises(core.RelationError, match="has noise"):
        r.kind_record.check(noisy, a, r)


def test_other_kinds_refuse_a_coverage():
    c, a, r = _parts()
    with pytest.raises(core.RelationError, match="every related pair"):
        replace(r, kind="alternating_simulation")  # so it cannot reach answer_finite either
    r = replace(r, kind="alternating_simulation", coverage=None)
    r.kind_record.check(c, a, r)
    assert "coverage" not in r.to_dict()


def test_concrete_system_with_successor_sets_is_refused():
    _, a, r = _parts()
    same = replace(r, witness=core.Identity(), interface=core.SameInput())
    with pytest.raises(core.RelationError, match="sets of successors"):
        same.kind_record.check(a, a, same)


def test_summary_shows_the_probability():
    A = _abstraction(beta=0.0)
    G = cmp.GuaranteeSummary.from_guarantee
    s = G(core.most_states_guarantee(A, "safety", 1))
    assert s.confidence == 1.0 and s.probability == pytest.approx(0.9)
    assert s.kind == "probabilistic" and "probability 0.9 over the state" in s.describe()
    s = G(A.guarantee)
    assert s.probability == pytest.approx(0.9) and s.kind == "probabilistic"
    assert cmp.GuaranteeSummary("model_containment").probability == 1.0


def test_refine_check_and_compose_refuse():
    A = _abstraction()
    with pytest.raises(ValueError, match="most states"):
        core.refine(None, A)
    with pytest.raises(NotImplementedError):
        core.check_relation(A, lambda x, u: _step(x))
    step = core.Relation("alternating_simulation", "abstract", core.Distance("2"),
                         core.Precision(0.0), core.Identity(), core.SameInput())  # fmt: skip
    g = core.Guarantee(core.RelationHolds(step), sources=(core.Citation("makdesi2023thesis"),))
    second = core.Abstraction(A.abstract, A.abstract, step, (g,), core.Method("same"))
    with pytest.raises(core.ChainError):
        core.compose(A, second)


def test_most_states_record():
    for v in (-0.1, 1.0, np.nan):
        with pytest.raises(ValueError):
            core.MostStates(v)
    with pytest.raises(ValueError):
        core.MostStates(0.1, moves=0)
    grid = ddma.RectangularPartition.uniform([0.0], [3.0], [3])
    law = core.PerCellLaw(grid, "uniform", 5)
    assert core.MostStates(0.1, law).to_dict()["law"]["placement"] == "uniform"
    for placement in ("centres", "stratified"):
        with pytest.raises(ValueError, match="one law"):
            core.MostStates(0.1, core.PerCellLaw(grid, placement, 2, k=2))
    with pytest.raises(TypeError):
        core.MostStates(0.1, moves=1.5)


def test_success_probability():
    p, c = core.success_probability, core.MostStates(Z)
    assert p(c, 1) == pytest.approx(0.9)
    assert p(c, 1, redrawn=True) == p(c, 1, density_ratio=5) == p(c, 1)
    assert p(c, 2, redrawn=True) == pytest.approx(0.81)
    assert p(c, 3, density_ratio=1) == p(c, 3, redrawn=True)
    assert p(c, 3, density_ratio=2) == pytest.approx(0.9 * 0.8**2)
    assert p(c, 2, density_ratio=20) == 0.0
    with pytest.raises(ValueError, match="covers 1 move"):
        p(c, 2)
    # violation 0: a set of probability 0 can still be visited at every run
    with pytest.raises(ValueError):
        p(core.MostStates(0.0), 2)
    assert p(core.MostStates(0.0), 9, density_ratio=3) == 1.0
    # a relation learned from runs of 4 moves
    h = core.MostStates(Z, moves=4)
    assert p(h, 4) == pytest.approx(0.9)
    assert p(h, 6, density_ratio=2) == pytest.approx(0.9 * 0.8**2)
    with pytest.raises(ValueError):
        p(h, 5)
    for bad in ({"density_ratio": 0.5}, {"density_ratio": np.inf}, {"density_ratio": np.nan},
                {"density_ratio": 1, "redrawn": True}):  # fmt: skip
        with pytest.raises(ValueError):
            p(c, 2, **bad)
    with pytest.raises(ValueError):
        p(c, 0)


def test_example_where_every_real_run_fails():
    """R-0097, item 3: the relation holds with violation 0.1 and the redrawn bound is 0.81,
    but every run from A is in C after two moves."""
    rng = np.random.default_rng(0)
    A = _abstraction()
    T = A.abstract.finite_transitions()
    for q in range(3):  # the share of each cell whose successor is not an abstract one
        x = q + (np.arange(1000) + 0.5) / 1000
        missed = ~np.isin(_step(x).astype(int), T.successors(q, 0))
        assert missed.mean() <= Z + 1e-12
    x0 = rng.random(2000)
    assert np.all(_step(_step(x0)) >= 2)
    x1 = 1 + rng.random(20000)  # drawn again in B after the first move
    assert np.mean(_step(x1) < 2) == pytest.approx(0.9, abs=0.01)


def test_density_bound_is_attained_by_a_real_run():
    """R-0097, item 4: A = [0, 1) misses its last tenth and spreads the rest evenly over
    [1, 1 + 1/k), so the density of x_1 is k times the uniform one; B misses [1, 1 + Z)."""
    for k in (1.0, 2.0, 4.0):
        x0 = (np.arange(200000) + 0.5) / 200000
        matched = x0 < 1 - Z
        x1 = 1 + x0 / (1 - Z) / k
        ok = np.mean(matched & (x1 >= 1 + Z))
        bound = core.success_probability(core.MostStates(Z), 2, density_ratio=k)
        assert ok == pytest.approx(bound, abs=1e-4)


def test_fixed_sequences_do_not_cover_a_controller_that_reacts():
    """R-0097, several moves per draw: every fixed input sequence fails on a tenth of the
    first states, the controller that applies input i in cell B_i fails on all of them."""
    x0 = (np.arange(10000) + 0.5) / 10000
    cell = np.floor(10 * x0).astype(int)  # the cell B_i reached from x_0

    def missed(chosen):  # the uncovered part of B_i is where the runs land, for input i only
        return np.mean(chosen(cell) == cell)

    for i in range(10):
        assert missed(lambda b, i=i: np.full_like(b, i)) == pytest.approx(0.1)
    assert missed(lambda b: b) == 1.0


def test_guarantee():
    A = _abstraction()
    g = core.most_states_guarantee(A, "reach_avoid", 1)
    assert g.claim.kind == "satisfied_for_most_states" and g.claim.reading == "drawn_start"
    assert g.claim.probability == pytest.approx(0.9) and g.status == "published"
    assert not g.conditional() and g.overall_confidence() == pytest.approx(0.99)
    assert g.depends_on == A.guarantees and g.results == ("R-0097",)
    assert g.sources == A.guarantee.sources

    g = core.most_states_guarantee(A, "reach_avoid", 2, redrawn=True)
    assert g.claim.reading == "redrawn" and g.claim.probability == pytest.approx(0.81)
    assert g.conditional() and g.overall_confidence() is None
    assert [a.name for a in g.assumptions] == ["state_redrawn"]

    g = core.most_states_guarantee(A, "reach_avoid", 3, density_ratio=2)
    assert g.claim.reading == "density" and g.claim.probability == pytest.approx(0.9 * 0.8**2)
    assert g.conditional() and g.status == "new_unproven"
    assert g.assumptions[0].parameters == {"density_ratio": 2.0, "moves": 1}
    d = json.loads(json.dumps(g.to_dict()))
    assert d["claim"]["steps"] == 3 and d["claim"]["law"] == "uniform on each cell"

    with pytest.raises(ValueError, match="density_ratio"):
        core.most_states_guarantee(A, "reach_avoid", 2)
    with pytest.raises(ValueError, match="no coverage"):
        core.most_states_guarantee(object(), "safety", 1)
    with pytest.raises(ValueError):
        core.SatisfiedForMostStates("safety", 1.2, 1)
    with pytest.raises(ValueError):
        core.SatisfiedForMostStates("safety", 0.5, 1, reading="always")
