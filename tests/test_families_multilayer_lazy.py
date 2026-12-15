"""The multi-layered method (Hsu et al. 2018) and the lazy monotone method (Ivanova et al.
2022) on the CR-8 families: answers, family records, family controllers and the refine
step. The methods' own results (domains, inputs, holding times) must not change: the
family forms are compared with them state by state."""

import numpy as np
import pytest
from test_lazy_monotone import _solver
from test_multilayer import _integrator, _reach_problem

from ddma import RectangularPartition, core
from ddma.core import YES, Box, DiscreteTimeSystem, PartitionHierarchy, Uncertainty
from ddma.methods.lazy_monotone import UpperFaceCells, refine_lazy_monotone
from ddma.methods.multilayer import (
    ENDS_ONLY,
    MultiLayerAbstraction,
    MultiLayerController,
    multilayer_reach_avoid,
    multilayer_safety,
    refine_multilayer,
)


def _notch(P):
    c = P.cell_boxes(np.arange(P.n_cells))[0]
    return ~((c[:, 0] >= 0.75) & (c[:, 0] < 1.25) & (c[:, 1] < 1.0))


def _safety(L=3):
    step, inputs, gb = _integrator()
    h = PartitionHierarchy.dyadic([0, 0], [2, 2], 0.0625, L)
    A = MultiLayerAbstraction(h, step, inputs, gb)
    return A, multilayer_safety(A, _notch(h.layers[0]))


def _states(P, rng, n=1500):
    """Random states plus every cell's lower corner and centre (grid lines included)."""
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    x = rng.uniform(P.lo, P.hi, (n, P.ndim))
    return np.vstack([x, lo, (lo + hi) / 2, [P.hi]])


def _same_inputs(ctrl, fc, X):
    for x in X:
        u, n = ctrl.hold(x)
        v, m, name = fc.step(x)
        if u is None:
            assert v is None and m == 0 and name is None
        else:
            assert v is not None and np.array_equal(u, v) and n == m
            assert name == f"layer{int(np.log2(n))}"


def test_safety_family_controller_gives_the_multilayer_inputs():
    A, ctrl = _safety()
    fc = ctrl.family_controller()
    assert fc.switching == "any" and fc.guarantee.note.startswith(ctrl.guarantee.note)
    assert [m.name for m in fc.family] == ["layer2", "layer1", "layer0"]
    assert [m.steps for m in fc.family] == [4, 2, 1]
    _same_inputs(ctrl, fc, _states(A.layers[0], np.random.default_rng(0)))


@pytest.mark.parametrize("avoid_check", [False, True])
def test_reach_family_controller_switches_by_rank_like_the_multilayer_controller(avoid_check):
    A, target, avoid = _reach_problem(3, avoid_check)
    ctrl = multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=True)
    fc = ctrl.family_controller()
    assert fc.switching == "rank" and fc.guarantee.note.startswith(ctrl.guarantee.note)
    _same_inputs(ctrl, fc, _states(A.layers[0], np.random.default_rng(1)))
    coarse = MultiLayerController(
        A, ctrl.domains, ctrl.inputs, ctrl.ranks, "reach_avoid", target=target, select="coarsest"
    )
    with pytest.raises(ValueError, match="erratum 89"):
        coarse.family_controller()


def test_answers_count_for_the_base_system_only_when_checked_at_every_step():
    A, ctrl = _safety()
    assert not ctrl.every_step
    a = ctrl.answers()
    assert a.system == ENDS_ONLY and a.pieces[0].system == ENDS_ONLY
    base = core.Answers("safety") | a
    assert base.counts(A.layers[0])["yes"] == 0  # not counted for the base system
    A2, target, avoid = _reach_problem(3, avoid_check=True)
    ml = multilayer_reach_avoid(A2, target, ~avoid, m=2)
    assert ml.every_step and ml.answers().system == ""
    assert A2.family(safe=~avoid).member("layer2").system == core.held_system(4)
    assert A2.family().member("layer2").system == ENDS_ONLY  # safe set unknown
    part = avoid.copy()
    part[np.flatnonzero(avoid)[0]] = False  # an unsafe cell outside the avoid mask
    A4 = MultiLayerAbstraction(A2.hierarchy, A2.step, A2.inputs, A2.growth_bound, avoid=part)
    assert A4.family(safe=~avoid).member("layer2").system == ENDS_ONLY
    A3, target, avoid = _reach_problem(3, avoid_check=False)
    assert multilayer_reach_avoid(A3, target, ~avoid, m=2).answers().system == ENDS_ONLY


def test_multilayer_answers_are_the_domain():
    A, ctrl = _safety()
    a = ctrl.answers()
    P0 = A.layers[0]
    assert a.on(P0).tolist() == np.where(ctrl.domain, YES, 0).tolist()
    assert a.counts(P0) == {"yes": int(ctrl.domain.sum()), "no": 0,
                            "undecided": int((~ctrl.domain).sum())}  # fmt: skip
    X = _states(P0, np.random.default_rng(2))
    sets_yes = a.at(X) == YES
    in_dom = np.array([ctrl.hold(x)[0] is not None for x in X])
    assert np.array_equal(sets_yes, in_dom)
    assert a.pieces[0].guarantee.note == ctrl.guarantee.note


def test_answers_refused_for_an_unproven_coarsest_reach_controller():
    """The 1-D cycle of literature erratum 89 (as in test_multilayer): the coarsest choice
    has a guarantee marked new_unproven, so it gives no yes answers; the rank choice does."""
    h = PartitionHierarchy.dyadic([0.0], [8.0], 1.0, 2)
    A = MultiLayerAbstraction(h, lambda x, u, w: x, np.array([[0.0]]), lambda r, u: np.asarray(r))
    for k in range(2):
        A.computed[k][:] = True
        A.enabled[k][:] = False

    def edge(k, cell, f, g):
        A.enabled[k][cell, 0] = True
        A.first[k][cell, 0], A.last[k][cell, 0] = f, g

    for c, t in ((1, 0), (4, 0), (2, 4), (3, 1)):
        edge(0, c, t, t)
    for c, f, g in ((0, 0, 0), (1, 0, 2), (2, 0, 1)):
        edge(1, c, f, g)
    target = np.zeros(8, bool)
    target[0] = True
    ml = multilayer_reach_avoid(A, target, np.ones(8, bool), m=1, lazy=False)
    co = MultiLayerController(
        A, ml.domains, ml.inputs, ml.ranks, "reach_avoid", target=ml.target, select="coarsest"
    )
    assert co.guarantee.status == "new_unproven"
    with pytest.raises(ValueError, match="erratum 89"):
        co.answers()
    assert ml.answers().counts(A.layers[0])["yes"] == int(ml.domain.sum())


def test_layers_as_a_family_answer_yes_each_on_its_own():
    """Each layer solved alone with the shared fixed point answers yes (a feedback
    refinement of the held system) and never no; the union lies in the multi-layered
    domain, and layer 0 alone is the single-layer domain (Thms. 1, 3 of hsu2018lazy)."""
    A, ctrl = _safety()
    A.compute_all()  # the lazy run left cells uncomputed: they have no enabled input
    step, _, _ = _integrator()
    base = DiscreteTimeSystem(
        step, Box([0, 0], [2, 2]), Box([-1, -1], [1, 1]),
        disturbance=Uncertainty(Box([-0.05, -0.05], [0.05, 0.05])),
    )  # fmt: skip
    fam = A.family(base)
    assert all(m.gives == frozenset({"yes"}) for m in fam)
    # no avoid mask: coarse layers check the safe set only at the end of their held inputs
    assert fam.member("layer1").system == ENDS_ONLY and fam.member("layer0").system == ""
    safe0 = _notch(A.layers[0])
    ans, res = fam.answers("safety", lambda m: {"safe": A.up(m.parameters["layer"], safe0)})
    P0 = A.layers[0]
    on = ans.on(P0)
    assert not np.any(on == -1)
    assert np.array_equal(on == YES, res["layer0"].winning)  # only layer 0 counts here
    for k in range(3):  # each layer's own winning set lies in the multi-layered domain
        assert np.all(A.down(k, res[f"layer{k}"].winning) <= ctrl.domain)
    _, single = _safety(1)
    assert np.array_equal(res["layer0"].winning, single.domain)


def test_refine_multilayer_keeps_every_round():
    step, inputs, gb = _integrator()

    def build(h):
        return MultiLayerAbstraction(h, step, inputs, gb)

    run = refine_multilayer(
        RectangularPartition.uniform([0, 0], [2, 2], [8, 8]), 2, build, "safety",
        lambda P: {"safe": _notch(P)}, max_rounds=3,
    )  # fmt: skip
    assert [r.n_cells for r in run.rounds] == [64, 256, 1024]
    assert run.stopped == "max_rounds" and len(run.results) == 3
    assert all(r.n_no == 0 for r in run.rounds)
    # each round's own result is the method's result on that grid, unchanged
    for ctrl in run.results:
        h = ctrl.abstraction.hierarchy
        A = MultiLayerAbstraction(h, step, inputs, gb)
        assert np.array_equal(multilayer_safety(A, _notch(h.layers[0])).domain, ctrl.domain)
    # answers of earlier rounds are kept: a yes stays a yes on the finer grids
    yes = [r.n_yes for r in run.rounds]
    assert yes[0] * 4 <= yes[1] and yes[1] * 4 <= yes[2]


def test_family_controller_rank_rules():
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [2.0], 2))
    fam = core.AbstractionFamily([core.FamilyMember("a", P), core.FamilyMember("b", P)])

    class C:
        def __init__(self, r, u):
            self.domain, self.r, self.u = np.array([True, True]), r, u
            self.guarantee = core.Guarantee(core.SpecificationSatisfied("reach_avoid"))

        def rank(self, x):
            return self.r

        def __call__(self, x):
            return self.u

    joint = core.Guarantee(core.SpecificationSatisfied("reach_avoid"), note="joint")
    fc = core.FamilyController(fam, {"a": C(2.0, 1), "b": C(1.0, 2)}, "reach_avoid", "rank",
                               guarantee=joint)  # fmt: skip
    assert fc.step([0.5]) == (2, 1, "b")
    tie = core.FamilyController(fam, {"a": C(1.0, 1), "b": C(1.0, 2)}, "reach_avoid", "rank",
                                guarantee=joint)  # fmt: skip
    assert tie.step([0.5])[2] == "a"  # ties: family order
    assert fc.guarantee.note.startswith("joint") and "'rank'" in fc.guarantee.note
    with pytest.raises(ValueError, match="joint guarantee"):
        core.FamilyController(fam, {"a": C(1.0, 1)}, "reach_avoid", "rank")
    with pytest.raises(ValueError, match="must claim"):
        core.FamilyController(fam, {"a": C(1.0, 1)}, "safety", guarantee=joint)

    class NoRank(C):
        rank = None

    with pytest.raises(ValueError, match="needs rank"):
        core.FamilyController(fam, {"a": NoRank(1.0, 1)}, "reach_avoid", "rank", guarantee=joint)


# ------------------------------------------------------------------------- lazy monotone


def test_lazy_answers_are_the_domain_and_the_member_agrees():
    """The lazy domain as yes answers; the box abstraction as a family member, solved with
    the shared fixed point, gives the same yes cells (ivanova2022lazy, Prop. 8)."""
    s = _solver()
    r = s.solve()
    a = r.answers()
    assert a.system == s.system_label and core.Answers("safety", a.pieces).counted() == ()
    assert a.counts(s.cells) == {"yes": int(r.domain.sum()), "no": 0,
                                 "undecided": int((~r.domain).sum())}  # fmt: skip
    rng = np.random.default_rng(3)
    X = rng.uniform(s.X.lo, s.X.hi, (2000, 2))
    assert np.array_equal(a.at(X) == YES, r.contains(X))
    m = s.member()
    assert m.system == s.system_label and s.member(system=s.concrete_system()).system == m.system
    assert m.gives == frozenset({"yes"}) and m.partition is s.cells
    am, res = m.answers("safety", safe=s.safe_cells())
    assert np.array_equal(res.winning, r.domain)
    assert np.array_equal(am.on(s.cells), a.on(s.cells))


def test_upper_face_cells_split_and_parent_cells():
    s = _solver(n=4)
    P = s.cells
    assert P.same_as(UpperFaceCells(grid=s.X, signs=s.sigma))
    Q = P.split([0])  # the first cell: one interval on each axis is halved
    assert Q.shape == (5, 5) and P.parent_cells(Q) is None
    par = Q.parent_cells(P)
    lo, hi = Q.cell_boxes(np.arange(Q.n_cells))
    plo, phi = P.cell_boxes(par)
    assert np.all((plo <= lo) & (hi <= phi))  # each fine cell lies in its parent
    # upper faces belong to the same cell under both rules
    X = np.vstack([hi * np.where(s.sigma > 0, 1, 0) + lo * np.where(s.sigma > 0, 0, 1)])
    inside = P.covers(X)
    assert np.array_equal(par[Q.index_of(X[inside])], P.index_of(X[inside]))
    other = UpperFaceCells(grid=s.X, signs=-s.sigma)
    assert Q.parent_cells(other) is None


def test_split_grid():
    G = RectangularPartition.uniform([0, 0], [4, 2], [4, 2])
    H = core.split_grid(G, [0])
    assert H.shape == (5, 3)
    assert np.allclose(H.edges[0], [0, 0.5, 1, 2, 3, 4])
    assert core.split_grid(G, [0], axes=[1]).shape == (4, 3)
    assert core.split_grid(G, None).shape == (8, 4)
    assert core.split_grid(G, [0], everywhere=True).shape == (8, 4)
    with pytest.raises(TypeError):
        core.split_grid(core.AdaptiveBoxPartition.from_box([0.0], [1.0]), [0])


def test_refine_lazy_monotone_keeps_answers_and_each_round_is_the_method():
    s = _solver(n=6)
    run = refine_lazy_monotone(s.model, s.X, s.inputs, s.safe_lo, s.safe_hi, max_rounds=3)
    assert len(run.rounds) == 3 and all(r.n_no == 0 for r in run.rounds)
    for res in run.results:  # each round is the method's own result on its grid
        again = type(s)(s.model, res.solver.X, s.inputs, s.safe_lo, s.safe_hi).solve()
        assert np.array_equal(again.domain, res.domain)
    rng = np.random.default_rng(4)
    X = rng.uniform(s.X.lo, s.X.hi, (3000, 2))
    first = run.results[0].contains(X)
    assert np.all(run.answers.at(X)[first] == YES)  # a yes stays a yes
    assert run.rounds[0].n_yes == int(run.results[0].domain.sum())
    assert run.rounds[-1].n_undecided <= run.partition.n_cells


def test_refine_multilayer_accepts_bound_methods_and_refuses_another_system():
    step, inputs, gb = _integrator()

    class Model:
        def step(self, x, u, w):
            return step(x, u, w)

        def gb(self, r, u):
            return gb(r, u)

    mdl = Model()
    grid = RectangularPartition.uniform([0, 0], [2, 2], [8, 8])
    run = refine_multilayer(grid, 2, lambda h: MultiLayerAbstraction(h, mdl.step, inputs, mdl.gb),
                            "safety", lambda P: {"safe": _notch(P)}, max_rounds=2)  # fmt: skip
    assert len(run.rounds) == 2
    calls = []

    def build(h):  # a different input set in the second round
        calls.append(1)
        return MultiLayerAbstraction(h, mdl.step, inputs[: 9 - len(calls)], mdl.gb)

    with pytest.raises(ValueError, match="same step"):
        refine_multilayer(grid, 2, build, "safety", lambda P: {"safe": _notch(P)}, max_rounds=2)
