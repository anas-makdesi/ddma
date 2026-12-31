"""Memoryless concretization relations (Calbert, Mattenet, Girard and Jungers, HSCC 2024;
ddma.methods.memoryless_concretization, theory page R-0147)."""

import itertools
import pickle
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from ddma import core
from ddma.comparison import codecs
from ddma.core.finite_model.rectangular import ClippedGrid, RectangularPartition
from ddma.methods import memoryless_concretization as mc
from ddma.methods.jacobian_image import JacobianBoundImage, build_jacobian_bound_abstraction

ASR, MCR, FRR = mc.FINITE_KINDS
a, b, c, d, e, f = range(6)


def finite(n, m, moves):
    table = np.zeros((n, m, n), bool)
    for q, p, r in moves:
        table[q, p, r] = True
    return mc._explicit(table.any(axis=2), table.reshape(n * m, n))


@pytest.fixture(scope="module")
def fig5():
    """The systems and the relation of Fig. 5 of the source (concrete states 1..5 as 0..4)."""
    s1 = finite(5, 2, [(0, 0, 1), (0, 1, 3), (1, 1, 2), (1, 0, 4), (2, 0, 4), (3, 0, 4), (4, 0, 4)])
    moves = [(a, 0, b), (a, 1, e), (b, 1, d), (b, 0, f), (c, 0, d), (d, 0, f), (e, 0, f), (f, 0, f)]
    R = np.zeros((5, 6), bool)
    for pair in [(0, a), (1, b), (1, c), (2, d), (3, e), (4, f)]:
        R[pair] = True
    return s1, finite(6, 2, moves), finite(6, 2, [*moves, (a, 0, c)]), R


def test_finite_tools_on_figure_5(fig5):
    s1, s2, s2x, R = fig5
    assert mc.relation_counterexample(s1, s2, R, ASR) is None
    assert mc.relation_counterexample(s1, s2, R) == (0, a, 0)  # the source's reason
    assert mc.relation_counterexample(s1, s2x, R) is None
    ext = mc.memoryless_extension(s1, s2, R)
    for x, y in zip(ext.rows(), s2x.rows()):
        assert np.array_equal(x, y)
    # C_2 = alpha everywhere: solves the abstract problem, its memoryless version fails
    alpha = np.zeros((6, 2), bool)
    alpha[:, 0] = True
    E = mc.extended_relation(s1, s2, R, ASR)
    assert mc.memoryless_inputs(E, alpha)[:2].tolist() == [[True, False], [True, True]]
    for reading in ("controller", "any"):
        cx = mc.quantization_counterexample(s1, s2, alpha, R, E, [0], reading)
        assert cx == (0, 0, 1, a, c)
    # on the extension the state read by the controller always moves on, for every controller
    for pick in itertools.product(range(2), repeat=2):
        C2 = alpha.copy()
        for q, p in zip((a, b), pick):
            C2[q] = [p == 0, p == 1]
        assert mc.quantization_counterexample(s1, s2x, C2, R) is None
    # but Thm. 4 as printed fails: state 2 is steered by cell b (input 0, to 5) and read as
    # cell c, whose only successor is d
    cx = mc.quantization_counterexample(s1, s2x, alpha, R, None, [0], "any")
    assert cx == (1, 0, 4, c, f)
    with pytest.raises(ValueError):
        mc.quantization_counterexample(s1, s2x, alpha, R, reading="all")
    not_strict = R.copy()
    not_strict[4] = False
    assert mc.relation_counterexample(s1, s2x, not_strict) == (4, None, None)
    with pytest.raises(ValueError):
        mc.extended_relation(s1, s2, R, "bisimulation")
    with pytest.raises(ValueError):
        mc.extended_relation(s1, s2, R[:4])


def _random_pair(rng):
    def system(n, m):
        t = rng.random((n, m, n)) < 0.3
        return t, mc._explicit(t.any(axis=2), t.reshape(n * m, n))

    t1, s1 = system(4, 3)
    t2, s2 = system(3, 2)
    R = rng.random((4, 3)) < 0.5
    R[np.arange(4), rng.integers(3, size=4)] = True
    return t1, s1, t2, s2, R


def test_extended_relation_is_the_definition():
    rng = np.random.default_rng(0)
    seen = {k: 0 for k in mc.FINITE_KINDS}
    for _ in range(30):
        t1, s1, t2, s2, R = _random_pair(rng)
        E = {k: mc.extended_relation(s1, s2, R, k) for k in mc.FINITE_KINDS}
        for x, q, u, p in np.ndindex(4, 3, 3, 2):
            y1, y2 = np.flatnonzero(t1[x, u]), set(np.flatnonzero(t2[q, p]))
            base = R[x, q] and len(y1) and len(y2)
            read = [set(np.flatnonzero(R[y])) for y in y1]
            assert E[ASR][x, q, u, p] == bool(base and all(r & y2 for r in read))
            assert E[MCR][x, q, u, p] == bool(base and all(r and r <= y2 for r in read))
            assert E[FRR][x, q, u, p] == (E[MCR][x, q, u, p] and u == p)
        for k in mc.FINITE_KINDS:
            seen[k] += int(E[k].sum())
    assert all(seen.values())


def test_extension_and_sufficiency_on_random_systems():
    """Prop. 2: the extension of an alternating simulation relation is a memoryless
    concretization relation, so every abstract controller passes; when it is not one, some
    controller fails (R-0147, Thms. 4 and 5 corrected)."""
    rng = np.random.default_rng(1)
    n_asr = n_fail = 0
    for _ in range(300):
        _, s1, _, s2, R = _random_pair(rng)
        if mc.relation_counterexample(s1, s2, R, ASR) is not None:
            with pytest.raises(core.RelationError):
                mc.memoryless_extension(s1, s2, R)
            continue
        n_asr += 1
        s2x = mc.memoryless_extension(s1, s2, R)
        assert mc.relation_counterexample(s1, s2x, R) is None
        C2 = (rng.random((3, 2)) < 0.7) & s2.enabled_mask
        assert mc.quantization_counterexample(s1, s2x, C2, R) is None
        cx = mc.relation_counterexample(s1, s2, R)
        if cx is not None:
            n_fail += 1
            x, q, p = cx
            C2 = s2.enabled_mask.copy()
            C2[q] = np.arange(2) == p  # the proof of Thm. 5: only u_a at x_a
            E = mc.extended_relation(s1, s2, R, ASR)
            assert mc.quantization_counterexample(s1, s2, C2, R, E, [x]) is not None
    assert n_asr > 10 and n_fail > 5


def test_extension_with_fewer_answers(fig5):
    s1, s2, s2x, R = fig5
    E = mc.extended_relation(s1, s2, R, ASR)
    same = mc.memoryless_extension(s1, s2, R, answers=E)
    assert same.n_transitions() == s2x.n_transitions()
    with pytest.raises(ValueError):
        mc.memoryless_extension(s1, s2, R, answers=np.zeros_like(E))


def test_record_of_finite_systems_refines_without_memory(fig5):
    s1, s2, s2x, R = fig5
    with pytest.raises(core.RelationError):
        mc.finite_abstraction(s1, s2, R)
    rec = mc.finite_abstraction(s1, s2x, R)
    assert rec.relation.transfers == {"control"} and rec.guarantee.status == "published"
    rec.to_dict()

    class Alpha:
        def __init__(self, first):
            self.first = first

        def allowed_inputs(self, q):
            return [self.first if q == a else 0]

    ctrl = core.refine(Alpha(1), rec)
    assert ctrl.static and ctrl.start(0) is None

    def sim(x, u, rng):
        return s1.successors(int(x), int(u))[0]

    xs, _ = ctrl.closed_loop(0, sim, 4)
    assert xs.ravel().tolist() == [0, 3, 4, 4, 4]
    # state 2 of the source is read as b and as c: both answers are offered (Def. 7)
    assert sorted(u for _, u in ctrl.answers(1)) == [0, 1]
    # not a concretization relation: the falsifier finds the pair
    bad = core.Relation(MCR, "concrete", witness=rec.relation.witness,
                        interface=rec.relation.interface)  # fmt: skip
    g = core.Guarantee(core.RelationHolds(bad), sources=(core.Citation(mc.CALBERT),))
    wrong = core.Abstraction(
        rec.concrete, core.FiniteTransitionSystem(model=s2), bad, (g,), core.Method("test")
    )
    states = np.arange(5)
    rep = core.check_relation(wrong, sim, rng=np.random.default_rng(0), states=states)
    assert rep.refuted and rep.counterexamples[0].condition == "move"
    assert not core.check_relation(rec, sim, rng=np.random.default_rng(0), states=states).refuted


# ------------------------------------------------------------------ cells and feedbacks


def test_cover_lookups_match_brute_force():
    rng = np.random.default_rng(2)
    edges = [np.array([0.0, 0.1, 0.9, 1.0]), np.linspace(-1, 1, 6)]
    X = core.Box([0, -1], [1, 1])
    parts = [
        RectangularPartition(edges),
        RectangularPartition.uniform([0, -1], [1, 1], [5, 4]),
        ClippedGrid.centred(X, [4, 5]),
    ]
    for part, overlap in itertools.product(parts, (0.0, 0.3, 1.0)):
        cover = mc.BoxCover(part, overlap)
        lo, hi = cover.cell_boxes()
        p_lo, p_hi = part.cell_boxes(np.arange(part.n_cells))
        assert np.all(lo <= p_lo) and np.all(hi >= p_hi)  # still a cover
        assert np.all(lo >= X.lo) and np.all(hi <= X.hi)
        pts = np.vstack([X.sample(rng, 30), lo[:5], hi[-5:]])
        for x in pts:
            want = np.flatnonzero(np.all((x >= lo) & (x <= hi), axis=1))
            assert np.array_equal(cover.related(x), want) and want.size
            assert all(cover.contains(x, q) for q in want)
            assert cover.sample_related(rng, x) in want
        y = np.sort(X.sample(rng, 60).reshape(30, 2, 2), axis=1)
        first, last = cover.index_boxes(y[:, 0], y[:, 1])
        for k in range(30):
            meet = np.all((lo <= y[k, 1] + 1e-12) & (hi >= y[k, 0] - 1e-12), axis=1)
            idx = np.stack(np.unravel_index(np.flatnonzero(meet), cover.shape), axis=1)
            assert np.all(first[k] <= idx.min(axis=0)) and np.all(last[k] >= idx.max(axis=0))
    assert mc.BoxCover(parts[1]).related([2.0, 0.0]).size == 0
    with pytest.raises(ValueError):
        mc.BoxCover(parts[1], -0.1)
    with pytest.raises(ValueError):
        mc.BoxCover(parts[1], X=core.Box([0, 0], [2, 1]))


A = np.array([[1.2, 0.3], [-0.2, 1.1]])
B = np.array([[0.0, 0.4], [1.0, 0.2]])
X = core.Box([-1, -1], [1, 1])
U = core.Box([-1, -1], [1, 1])
W = 0.01
_J = np.array([[0, 0.05], [0.05, 0]])
JAC = (A - _J, A + _J, B, B)
INPUTS = np.array(np.meshgrid(*[np.linspace(-1, 1, 5)] * 2)).reshape(2, -1).T


def step(x, u):
    return x @ A.T + u @ B.T + 0.05 * np.sin(x[:, ::-1])


def _build(**kw):
    return mc.feedback_abstraction(step, JAC, X, U, 12, INPUTS, w_lo=-W, w_hi=W, **kw)


def test_constant_inputs_give_the_jacobian_image_abstraction():
    ref = build_jacobian_bound_abstraction(
        JacobianBoundImage(step, JAC[0], JAC[1], B, B, -W, W), X, INPUTS, [12, 12]
    )
    T = _build(gains=np.zeros((1, 2, 2))).transitions
    on = ref.enabled
    assert np.array_equal(T.enabled_arr, on) and on.any()
    assert np.array_equal(T.first[on], ref.first[on])
    assert np.array_equal(T.last[on], ref.last[on])
    # and they are the first inputs of the default gains
    D = _build()
    assert D.n_inputs == 3 * len(INPUTS)
    assert np.array_equal(D.transitions.enabled_arr[:, : len(INPUTS)], on)


@pytest.mark.parametrize("overlap", [0.0, 0.4])
def test_feedback_abstraction_is_sound(overlap):
    """Def. 8 on random states of random enabled pairs, with the extreme disturbances."""
    ab = _build(overlap=overlap)
    rng = np.random.default_rng(3)
    T, cover = ab.transitions, ab.cover
    q, p = np.nonzero(T.enabled_arr)
    pick = rng.integers(len(q), size=3000)
    q, p = q[pick], p[pick]
    lo, hi = cover.cell_boxes(q)
    x = np.where(rng.random(lo.shape) < 0.3, lo, lo + rng.random(lo.shape) * (hi - lo))
    u = ab.interface.evaluate(x, q, p)
    assert np.all(U.contains(u))
    y = step(x, u) + rng.choice([-W, W], x.shape)
    first, last, inside = cover.related_ranges(y)
    assert inside.all()
    assert np.all(first >= T.first[q, p]) and np.all(last <= T.last[q, p])


def test_feedback_reaches_more_and_keeps_its_bound():
    target = core.Box([-0.2, -0.2], [0.2, 0.2])
    x0 = np.random.default_rng(4).uniform(-1, 1, (4000, 2))
    avoid = [core.Box([-0.95, 0.4], [-0.7, 0.5])]
    const = _build(gains=np.zeros((1, 2, 2))).reach_avoid(target, avoid)
    ctrl = _build().reach_avoid(target, avoid)
    assert np.all(ctrl.contains(x0) >= const.contains(x0))
    assert const.contains(x0).mean() < 0.1 and ctrl.contains(x0).mean() > 0.8
    assert not ctrl.contains(avoid[0].sample(np.random.default_rng(0), 50)).any()
    x = x0[ctrl.contains(x0)]
    n = ctrl.steps_bound(x)
    rng = np.random.default_rng(5)
    for k in range(int(n.max())):
        go = ctrl.steps_bound(x) > 0
        u, has = ctrl.safe_inputs(x[go])
        assert has.all() and np.all(U.contains(u))
        x[go] = step(x[go], u) + rng.choice([-W, W], (go.sum(), 2))
        assert not np.any(avoid[0].contains(x))
        assert np.all(ctrl.steps_bound(x) <= np.maximum(n - k - 1, 0))
    assert np.all(target.contains(x))
    assert ctrl.safe_input([5.0, 0.0]) is None
    assert ctrl.guarantee.status == "published"


def test_record_checks_composes_and_is_not_refuted():
    system = core.DiscreteTimeSystem(
        lambda x, u, w: step(x, u) + w, X, U, core.Box([-W] * 2, [W] * 2)
    )
    ab = _build(overlap=0.25)
    rec = ab.as_abstraction(system)
    rec.to_dict()

    def sim(x, u, rng):
        return step(np.reshape(x, (1, -1)), np.reshape(u, (1, -1)))[0] + rng.uniform(-W, W, 2)

    rep = core.check_relation(rec, sim, np.random.default_rng(0), n=60, abstract_inputs=5)
    assert rep.n_moves > 100 and not rep.refuted
    # the generic refinement offers the inputs of all related cells
    ctrl = ab.safety(X)
    ref = core.refine(ctrl, rec)
    x = X.sample(np.random.default_rng(1), 200)
    x = x[ctrl.contains(x)][0]
    offered = [u for _, u in ref.answers(x)]
    assert any(np.allclose(ctrl.safe_input(x), u) for u in offered)
    # a coarser system on top: pairs of neighbouring cells on the first axis (Prop. 1)
    T = ab.transitions
    group = np.ravel_multi_index((np.arange(144) // 12 // 2, np.arange(144) % 12), (6, 12))
    R = np.zeros((144, 72), bool)
    R[np.arange(144), group] = True
    table = mc._table(T).reshape(144, T.n_inputs, 144)
    coarse = np.zeros((72, T.n_inputs, 72), bool)
    on = np.ones((72, T.n_inputs), bool)
    for q in range(144):
        on[group[q]] &= T.enabled_arr[q]
        coarse[group[q]] |= (table[q].astype(int) @ R.astype(int)) > 0
    coarse &= on[:, :, None]
    top = mc.finite_abstraction(rec.abstract, mc._explicit(on, coarse.reshape(-1, 72)), R)
    chain = core.compose(rec, top)
    assert chain.relation.kind == MCR
    chain.to_dict()
    rep = core.check_relation(chain, sim, np.random.default_rng(0), n=20, abstract_inputs=3)
    assert rep.n_moves > 20 and not rep.refuted


def test_feedback_refinement_is_one():
    ref = build_jacobian_bound_abstraction(
        JacobianBoundImage(step, JAC[0], JAC[1], B, B, -W, W), X, INPUTS, [6, 6]
    )
    rec = mc.from_feedback_refinement(ref.as_abstraction())
    assert rec.relation.kind == MCR and rec.guarantee.depends_on
    with pytest.raises(ValueError):
        mc.from_feedback_refinement(rec)


def test_side_conditions_of_the_kind():
    cover = mc.BoxCover(RectangularPartition.uniform([-1, -1], [1, 1], [3, 3]))
    iface = mc.CellFeedbacks(cover, INPUTS, np.zeros((1, 2, 2)))
    a_sys = core.FiniteTransitionSystem(model=finite(9, 25, []))

    def make(X1, left="concrete", witness=cover, interface=iface, **kw):
        r = core.Relation(MCR, left, witness=witness, interface=interface, **kw)
        g = core.Guarantee(core.RelationHolds(r), sources=(core.Citation(mc.CALBERT),))
        return core.Abstraction(core.UnknownSystem(X1, U), a_sys, r, (g,), core.Method("t"))

    make(X)
    for bad in (
        lambda: make(core.Box([-2, -1], [1, 1])),  # not strict
        lambda: make(X, "abstract"),
        lambda: make(X, interface=None),
        lambda: make(X, two_sided=True),
    ):
        with pytest.raises(core.RelationError):
            bad()


def test_gains_and_inputs():
    K = mc.cancelling_gains(A, B, [0.1, 0.2])
    assert K.shape == (3, 2, 2) and not K[0].any()
    assert np.allclose(A + B @ K[2], 0) and np.allclose(K[1], K[2] / 2)
    small = core.Box([-0.01, -1], [0.01, 1])
    K = mc.cancelling_gains(A, B, [0.1, 0.2], small)[-1]
    assert np.abs(K[0]) @ [0.1, 0.2] <= 0.01 * (1 + 1e-12)
    assert len(mc.cancelling_gains(np.zeros((2, 2)), B, [1, 1])) == 1  # nothing to cancel
    ab = _build(gains=[np.zeros((2, 2)), 1e3 * np.ones((2, 2))])
    assert not ab.transitions.enabled_arr[:, len(INPUTS) :].any()  # does not fit in U
    with pytest.raises(ValueError):  # an input point outside U
        mc.feedback_abstraction(step, JAC, X, U, 4, [[2.0, 0.0]])
    # a finite input set: constant inputs only
    modes = core.FiniteSet([[0.0, 0.0], [0.5, -0.5]])
    ab = mc.feedback_abstraction(step, JAC, X, modes, 4, modes.points)
    assert ab.n_inputs == 2
    with pytest.raises(ValueError):
        mc.feedback_abstraction(step, JAC, X, modes, 4, modes.points, gains=np.ones((1, 2, 2)))


def test_figure_9_needs_a_feedback():
    """The integrator of Fig. 9 on a grid: no constant input moves a cell into the target
    cell, a feedback moves every cell there in one step."""
    box, target = core.Box([-2.5], [2.5]), core.Box([-0.5], [0.5])
    one = np.ones((1, 1))
    points = np.linspace(-2, 2, 5)[:, None]
    args = (lambda x, u: x + u, (one, one, one, one), box, box, 5, points)
    x = np.linspace(-2.5, 2.5, 101)[:, None]
    const = mc.feedback_abstraction(*args, gains=[0.0 * one]).reach_avoid(target)
    assert np.array_equal(const.contains(x), target.contains(x))
    ctrl = mc.feedback_abstraction(*args, gains=[0.0 * one, -0.9 * one]).reach_avoid(target)
    assert ctrl.contains(x).all() and ctrl.steps_bound(x).max() == 1


def test_harness_wins_at_least_as_much_as_constant_inputs_here():
    from ddma import comparison as cmp

    names = ["ddma.jacobian_image", "ddma.memoryless_concretization"]
    res = cmp.compare(
        ["jet_engine_lavaei", "marine_vessel"],
        [f"{n}.{t}" for n in names for t in ("safety", "reach")],
    )
    by = {(r.method, r.benchmark): r.metrics for r in res.ok()}
    for t, entry, key in (
        ("safety", "jet_engine_lavaei", "safe_set_fraction"),
        ("reach", "marine_vessel", "winning_fraction"),
    ):
        old, new = (by[(f"{n}.{t}", entry)] for n in names)
        assert new[key] >= old[key] > 0


def test_no_step_leaves_the_grid_by_rounding():
    # x+ = 1.2 x + u from the corner -0.7: with the usual tolerance at the border of X the
    # step ended at -0.7000000000000001, in no cell
    Y = core.Box([-0.7], [0.7])
    jac = ([[1.2]], [[1.2]], [[1.0]], [[1.0]])
    pts = np.linspace(-0.7, 0.7, 6)[:, None]
    ctrl = mc.feedback_abstraction(lambda x, u: 1.2 * x + u, jac, Y, Y, 11, pts).safety(Y)
    x = np.array([[-0.7], [0.7], [0.0]])
    assert ctrl.contains(x).all()
    for _ in range(50):
        x = 1.2 * x + ctrl.safe_inputs(x)[0]
        assert ctrl.contains(x).all()
    # an image that ends exactly on the border, or just behind it, is refused
    for w in (0.0, 9e-13):
        ab = mc.feedback_abstraction(
            lambda x, u: u, ([[0.0]], [[0.0]], [[1.0]], [[1.0]]), U1, U1, 4, [[1.0]], w_hi=w
        )
        assert not ab.transitions.enabled_arr.any()


U1 = core.Box([-1], [1])


def _shift(cells, box=U1, points=((-0.5,), (0.0,), (0.5,)), w=0.0):
    one = np.ones((1, 1))
    jac = (one, one, one, one)
    return mc.feedback_abstraction(lambda x, u: x + u, jac, U1, box, cells, points, w_hi=w)


def test_refinement_refuses_the_controller_of_another_abstraction():
    system = core.DiscreteTimeSystem(lambda x, u, w: x + u, U1, U1, None)
    coarse, fine = _shift(5), _shift(20)
    ctrl = fine.safety(U1)
    assert core.refine(ctrl, fine.as_abstraction(system)).answers([0.1])
    with pytest.raises(ValueError, match="another abstraction"):
        core.refine(ctrl, coarse.as_abstraction(system))
    # equal content is enough: the same grid built again, a pickled controller
    assert core.refine(ctrl, _shift(20).as_abstraction(system)).answers([0.1])
    back = pickle.loads(pickle.dumps(ctrl))
    assert core.refine(back, fine.as_abstraction(system)).answers([0.1])
    # the same grid for another system, and a stored set, which lost its abstraction
    with pytest.raises(ValueError, match="another abstraction"):
        core.refine(ctrl, _shift(20, w=0.1).as_abstraction(system))
    codec = codecs()["cell_feedbacks"]
    with pytest.raises(ValueError, match="stored set"):
        core.refine(codec.decode(*codec.encode(ctrl, "set")), coarse.as_abstraction(system))


def test_chain_accepts_a_set_of_answers():
    # one state, two inputs that do the same: the outer interface answers with both
    T = finite(1, 2, [(0, 0, 0), (0, 1, 0)])
    rec = mc.finite_abstraction(T, T, np.eye(1, dtype=bool))
    both = SimpleNamespace(
        concrete_inputs=lambda x, q, p: core.FiniteSet([[0], [1]]), to_dict=lambda: {}
    )
    outer = mc.finite_abstraction(rec.abstract, T, np.eye(1, dtype=bool))
    relation = replace(outer.relation, interface=both)
    claim = replace(outer.guarantees[0], claim=core.RelationHolds(relation))
    outer = replace(outer, relation=relation, guarantees=(claim,))
    ref = core.refine(SimpleNamespace(allowed_inputs=lambda q: [0]), core.compose(rec, outer))
    assert len(ref.answers(0)) == 1


def test_unbounded_input_box():
    ab = _shift(5, core.Box([-np.inf], [np.inf]))
    assert ab.n_inputs == 9 and ab.safety(U1).domain.all()


@pytest.mark.parametrize("overlap", [0.0, 0.25])
def test_stored_controller_answers_like_the_original(overlap):
    codec = codecs()["cell_feedbacks"]
    ab = _build(overlap=overlap)
    x = X.sample(np.random.default_rng(3), 500)
    for ctrl in (ab.safety(X), ab.reach_avoid(core.Box([-0.4] * 2, [0.4] * 2))):
        assert codec.matches(ctrl)
        back = codec.decode(*codec.encode(ctrl, "set"))
        assert np.array_equal(back.cells(x), ctrl.cells(x))
        assert np.array_equal(back.steps_bound(x), ctrl.steps_bound(x))
        for u, v in zip(back.safe_inputs(x), ctrl.safe_inputs(x)):
            assert np.array_equal(u, v, equal_nan=u.dtype.kind == "f")
    assert {"enabled", "first", "last"} <= set(codec.encode(ctrl, "full")[0])


def test_a_new_process_loads_the_stored_controller(tmp_path):
    from ddma import comparison as cmp

    name = "ddma.memoryless_concretization.safety"
    cmp.compare(["jet_engine_lavaei"], [name], store=cmp.ResultStore(tmp_path), workers=1)
    code = (
        "import sys; from ddma.comparison import ResultStore; "
        "e = ResultStore(sys.argv[1]).entries()[0]; print(type(e.set()).__name__)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "MemorylessController"
