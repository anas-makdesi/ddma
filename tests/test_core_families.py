"""Families of abstractions, yes/no/undecided answers and the refine step (CR-8).

The main check is brute force: a random finite "concrete" system whose states are points on
a line, an upper abstraction on cells (feedback refinement: answers yes) and a lower
abstraction on the same cells (concrete system on the left of an alternating simulation:
answers no). Every yes must be a true winning state and every no a true losing state; with
one point per cell both are exact.
"""

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.core import NO, UNDECIDED, YES

SRC = (core.Citation("tabuada2009verification", "Def. 4.19"),)


def _explicit(succ, enabled):
    """ExplicitTransitions from a dict (q, p) -> list of successors."""
    n, m = enabled.shape
    ptr, idx = [0], []
    for q in range(n):
        for p in range(m):
            s = sorted(set(succ.get((q, p), ()))) if enabled[q, p] else []
            idx.extend(s)
            ptr.append(len(idx))
    return core.ExplicitTransitions(enabled, np.array(ptr), np.array(idx, dtype=np.intp))


def _concrete(rng, n, m, k_max=2):
    """A random finite system on states 0..n-1 (points i + 0.5 on [0, n])."""
    enabled = rng.random((n, m)) < 0.8
    enabled[:, 0] |= ~enabled.any(axis=1)
    succ = {}
    for q in range(n):
        for p in range(m):
            if enabled[q, p]:
                c = np.clip(q + rng.integers(-3, 4), 0, n - 1)
                succ[q, p] = list(np.clip(c + rng.integers(0, 2, size=rng.integers(1, k_max + 1)),
                                          0, n - 1))  # fmt: skip
    return succ, enabled


def _points(n):
    return (np.arange(n) + 0.5).reshape(-1, 1)


def _cells_of_points(P, n):
    return np.asarray(P.index_of(_points(n))).reshape(-1)


def _upper(P, succ, enabled):
    """Feedback refinement abstraction on cells of P: a pair is enabled when every point of
    the cell enables the input; its successors are the cells of all concrete successors."""
    n, m = enabled.shape
    cell = _cells_of_points(P, n)
    en = np.zeros((P.n_cells, m), bool)
    s = {}
    for q in range(P.n_cells):
        pts = np.flatnonzero(cell == q)
        for p in range(m):
            if pts.size and enabled[pts, p].all():
                en[q, p] = True
                s[q, p] = [cell[y] for x in pts for y in succ[x, p]]
    return _explicit(s, en)


def _lower(P, succ, enabled, rng=None):
    """Lower abstraction on cells of P: abstract input j = (i, p) lets the controller also
    pick the point i of the cell; its successors are the cells of that point's successors.
    Then for every point x of q and input p, the input (x, p) has successors that are all
    cells of successors of x: the concrete system is on the left of an alternating
    simulation (Tabuada 2009, Def. 4.19) with cell membership. With ``rng``, each pair keeps
    only a random nonempty subset of those cells (still an alternating simulation: every
    abstract successor is the cell of some concrete successor)."""
    n, m = enabled.shape
    cell = _cells_of_points(P, n)
    k = int(np.bincount(cell, minlength=P.n_cells).max())
    en = np.zeros((P.n_cells, k * m), bool)
    s = {}
    for q in range(P.n_cells):
        for i, x in enumerate(np.flatnonzero(cell == q)):
            for p in range(m):
                if enabled[x, p]:
                    en[q, i * m + p] = True
                    cells = sorted({int(cell[y]) for y in succ[x, p]})
                    if rng is not None:
                        k = int(rng.integers(1, len(cells) + 1))
                        cells = list(rng.choice(cells, size=k, replace=False))
                    s[q, i * m + p] = cells
    return _explicit(s, en)


def _rel(kind, left, P, eps=0.0, two_sided=False, interface=None):
    """A relation with cell membership; the lower abstraction of the tests has inputs (point,
    input), so no interface is given for it (the negative answer needs none)."""
    match = core.Equal() if eps == 0 else core.Distance()
    r = core.Relation(kind, left, match, core.Precision(eps), witness=core.CellMembership(P),
                      interface=interface, two_sided=two_sided)  # fmt: skip
    return r, core.Guarantee(core.RelationHolds(r), sources=SRC)


def _frr(P):
    r = core.Relation("feedback_refinement", "concrete", witness=core.CellMembership(P),
                      interface=core.SameInput())  # fmt: skip
    return r, core.Guarantee(core.RelationHolds(r), sources=SRC)


def _masks_up(P, n, safe):
    cell = _cells_of_points(P, n)
    return np.array([safe[cell == q].all() for q in range(P.n_cells)])


def _masks_low(P, n, safe):
    cell = _cells_of_points(P, n)
    return np.array([safe[cell == q].any() for q in range(P.n_cells)])


def _family_answers(P, succ, enabled, spec, safe=None, target=None, avoid=None, rng=None):
    n = enabled.shape[0]
    U, L = _upper(P, succ, enabled), _lower(P, succ, enabled, rng)
    ru, gu = _frr(P)
    rl, gl = _rel("alternating_simulation", "concrete", P)
    fam = core.AbstractionFamily([
        core.FamilyMember("upper", P, finite=U, relation=ru, guarantee=gu),
        core.FamilyMember("lower", P, finite=L, relation=rl, guarantee=gl),
    ])  # fmt: skip

    def masks(m):
        up = m.name == "upper"
        if spec == "safety":
            return {"safe": (_masks_up if up else _masks_low)(P, n, safe)}
        return {
            "target": (_masks_up if up else _masks_low)(P, n, target),
            "avoid": (_masks_low if up else _masks_up)(P, n, avoid),
        }

    return fam.answers(spec, masks)[0]


def _truth(succ, enabled, spec, safe=None, target=None, avoid=None):
    T = _explicit(succ, enabled)
    if spec == "safety":
        return T.safety(safe).winning
    return T.reach_avoid(target, avoid).winning


@pytest.mark.parametrize("spec", ["safety", "reach_avoid"])
@pytest.mark.parametrize("seed", range(12))
def test_yes_and_no_are_sound_and_exact_on_points(spec, seed):
    rng = np.random.default_rng(seed)
    n, m = 32, 3
    succ, enabled = _concrete(rng, n, m)
    safe = rng.random(n) < 0.8
    target = rng.random(n) < 0.15
    avoid = rng.random(n) < 0.1
    win = _truth(succ, enabled, spec, safe, target, avoid)
    for n_cells in (1, 2, 4, 8, 32):
        P = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [n], n_cells))
        ans = _family_answers(P, succ, enabled, spec, safe, target, avoid)
        a = ans.at(_points(n))
        assert np.all(win[a == YES]), "a yes state is not winning"
        assert not np.any(win[a == NO]), "a no state is winning"
        if n_cells == n:  # one point per cell: both abstractions are exact
            assert np.all(a != UNDECIDED)
            np.testing.assert_array_equal(a == YES, win)
        # a lower abstraction with fewer successors is still a lower abstraction
        sub = _family_answers(P, succ, enabled, spec, safe, target, avoid, rng=rng)
        assert not np.any(win[sub.at(_points(n)) == NO]), "a no state is winning"


def test_two_sided_needs_both_masks():
    """One cell holding a safe point (0.5) and an unsafe point (1.5), every state staying
    where it is: the cell-membership relation is a two-sided alternating simulation. Inner
    masks (cell safe only if all its states are) lose the cell, outer masks win it; with one
    mask for both directions a winning or an unsafe state would get a wrong answer."""
    P = core.AdaptiveBoxPartition.from_box([0.0], [2.0])
    T = _explicit({(0, 0): [0]}, np.ones((1, 1), bool))
    r, g = _rel("alternating_simulation", "abstract", P, two_sided=True,
                interface=core.SameInput())  # fmt: skip
    with pytest.raises(ValueError, match="outer"):
        core.answer_finite(T, P, "safety", relation=r, guarantee=g, safe=[False])
    ans, _ = core.answer_finite(T, P, "safety", relation=r, guarantee=g, safe=[False],
                                outer={"safe": [True]})  # fmt: skip
    np.testing.assert_array_equal(ans.at([[0.5], [1.5]]), [UNDECIDED, UNDECIDED])
    ru, gu = _frr(P)
    with pytest.raises(ValueError, match="only for relations that answer both"):
        core.answer_finite(T, P, "safety", relation=ru, guarantee=gu, safe=[True],
                           outer={"safe": [True]})  # fmt: skip


def test_no_from_a_held_input_member_does_not_count_for_the_base_system():
    """States 0, 1, 2 (2 unsafe and absorbing); 0 -a-> 1, 0 -b-> 2, 1 -a-> 2, 1 -b-> 0. The
    base system wins from 0 and 1 by alternating a and b; holding each input for 2 steps
    loses everywhere. The held member's no is about the held system: kept, not counted."""
    succ = {(0, 0): [1], (0, 1): [2], (1, 0): [2], (1, 1): [0], (2, 0): [2], (2, 1): [2]}
    en = np.ones((3, 2), bool)
    held = {k: [w for v in succ[k] for w in succ[v, k[1]]] for k in succ}
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [3.0], 3))
    safe = np.array([True, True, False])
    ru, gu = _frr(P)
    rl, gl = _rel("alternating_simulation", "concrete", P)
    fam = core.AbstractionFamily([
        core.FamilyMember("base", P, finite=_upper(P, succ, en), relation=ru, guarantee=gu),
        core.FamilyMember("held", P, finite=_lower(P, held, en), relation=rl, guarantee=gl,
                          steps=2),
    ])  # fmt: skip
    assert fam.member("held").system == "held for 2 base steps"
    ans, _ = fam.answers("safety", lambda m: {"safe": safe})
    np.testing.assert_array_equal(ans.at(_points(3)), [YES, YES, UNDECIDED])
    assert len(ans.counted()) == 1 and "not counted" in ans.describe()
    held_only = core.Answers("safety", ans.pieces, system="held for 2 base steps")
    np.testing.assert_array_equal(held_only.at(_points(3)), [NO, NO, NO])
    no = [p for p in ans.pieces if p.value == NO][0]
    assert "held for 2 base steps" in no.guarantee.claim.conditions


def test_refine_until_decided_reaches_the_exact_answer():
    rng = np.random.default_rng(3)
    n, m = 32, 3
    succ, enabled = _concrete(rng, n, m)
    safe = rng.random(n) < 0.8
    win = _truth(succ, enabled, "safety", safe)

    def solve(P):
        return _family_answers(P, succ, enabled, "safety", safe)

    run = core.refine_until_decided(core.AdaptiveBoxPartition.from_box([0.0], [n]), solve,
                                    max_rounds=10)  # fmt: skip
    assert run.stopped == "decided"
    a = run.answers.at(_points(n))
    np.testing.assert_array_equal(a == YES, win)
    np.testing.assert_array_equal(a == NO, ~win)
    # decided states stay decided from round to round (answers are kept)
    decided = [r.n_yes + r.n_no for r in run.rounds]
    assert run.rounds[-1].n_undecided == 0 and run.rounds[0].n_cells == 1
    assert all(r.n_cells <= run.partition.n_cells for r in run.rounds) and len(decided) >= 2
    with pytest.raises(ValueError, match="max_rounds"):
        core.refine_until_decided(run.partition, solve, max_rounds=0)


def test_refine_budget_stops_the_loop():
    rng = np.random.default_rng(5)
    succ, enabled = _concrete(rng, 32, 2)
    safe = rng.random(32) < 0.7

    def solve(P):
        return _family_answers(P, succ, enabled, "safety", safe)

    P0 = core.AdaptiveBoxPartition.from_box([0.0], [32.0])
    run = core.refine_until_decided(P0, solve, max_rounds=3)
    assert run.stopped in ("max_rounds", "decided") and len(run.rounds) <= 3
    run = core.refine_until_decided(P0, solve, max_cells=3)
    assert run.stopped in ("max_cells", "decided") and run.partition.n_cells <= 3
    run = core.refine_until_decided(P0, solve, max_seconds=0.0)
    assert run.stopped in ("max_seconds", "decided") and len(run.rounds) == 1
    run = core.refine_until_decided(P0, solve, split=lambda P, u: P)
    assert run.stopped in ("no_split", "decided")


def _one_point_member(rng, relation_maker):
    n, m = 8, 2
    succ, enabled = _concrete(rng, n, m)
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [n], n))
    return P, _upper(P, succ, enabled), relation_maker(P)


def test_who_may_answer_no():
    rng = np.random.default_rng(0)
    safe = np.ones(8, bool)
    safe[0] = False
    cases = {
        "frr": (lambda P: _frr(P), {"yes"}),
        "alt_abstract_left": (lambda P: _rel("alternating_simulation", "abstract", P), {"yes"}),
        "alt_concrete_left": (lambda P: _rel("alternating_simulation", "concrete", P), {"no"}),
        "alt_concrete_left_eps": (
            lambda P: _rel("alternating_simulation", "concrete", P, eps=0.1),
            set(),
        ),
        "two_sided": (
            lambda P: _rel("alternating_simulation", "abstract", P, two_sided=True),
            {"yes", "no"},
        ),  # the specification is a union of cells here, so outer = inner
    }
    for name, (make, gives) in cases.items():
        P, T, (r, g) = _one_point_member(rng, make)
        mem = core.FamilyMember(name, P, finite=T, relation=r, guarantee=g)
        assert set(mem.gives) == gives, name
        extra = {"outer": {"safe": safe}} if gives == {"yes", "no"} else {}
        ans, res = mem.answers("safety", safe=safe, **extra)
        values = {core.ANSWER_NAMES[p.value] for p in ans.pieces}
        assert values == gives, name
        for piece in ans.pieces:
            claim = piece.guarantee.claim
            assert claim.specification == "safety"
            if piece.value == NO:
                assert isinstance(claim, core.NoController) and claim.conditions
                np.testing.assert_array_equal(piece.cells, ~res.winning)
                assert piece.guarantee.status == "published"


def test_answer_finite_refuses_other_witnesses_and_bad_input():
    rng = np.random.default_rng(1)
    P, T, (r, g) = _one_point_member(rng, _frr)
    bad = core.Relation("feedback_refinement", "concrete", witness=core.Identity())
    gb = core.Guarantee(core.RelationHolds(bad), sources=SRC)
    with pytest.raises(ValueError, match="cell membership"):
        core.answer_finite(T, P, "safety", relation=bad, guarantee=gb, safe=np.ones(8, bool))
    with pytest.raises(ValueError, match="specification"):
        core.answer_finite(T, P, "buchi", relation=r, guarantee=g)
    with pytest.raises(ValueError, match="RelationHolds"):
        core.answer_finite(T, P, "safety", relation=r, guarantee=gb, safe=np.ones(8, bool))
    with pytest.raises(ValueError, match="safe"):
        core.answer_finite(T, P, "safety", relation=r, guarantee=g)
    with pytest.raises(ValueError, match="target"):
        core.answer_finite(T, P, "reach_avoid", relation=r, guarantee=g)
    with pytest.raises(ValueError, match="relation"):
        core.answer_finite(T, P, "safety", safe=np.ones(8, bool))


def test_conflicting_answers_raise():
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [4.0], 4))
    yes_g = core.Guarantee(core.SpecificationSatisfied("safety"), sources=SRC)
    no_g = core.Guarantee(core.NoController("safety"), sources=SRC)
    a = core.Answers("safety", [core.AnswerPiece(P, [1, 1, 0, 0], YES, yes_g, "up")])
    b = core.Answers("safety", [core.AnswerPiece(P, [0, 1, 1, 0], NO, no_g, "low")])
    with pytest.raises(core.AnswerConflict):
        (a | b).on(P)
    with pytest.raises(core.AnswerConflict):
        (a | b).at([[1.5]])
    np.testing.assert_array_equal((a | b).at([[0.5], [2.5], [3.5]]), [YES, NO, UNDECIDED])
    with pytest.raises(TypeError, match="NoController"):
        core.AnswerPiece(P, [1, 0, 0, 0], NO, yes_g)
    with pytest.raises(ValueError, match="yes or a no"):
        core.AnswerPiece(P, [1, 0, 0, 0], UNDECIDED, yes_g)
    with pytest.raises(ValueError, match="cannot answer"):
        core.Answers("reach_avoid", a.pieces)
    with pytest.raises(ValueError, match="different specifications"):
        a.combine(core.Answers("reach_avoid"))
    assert "1 yes pieces" in repr(a) and "up" in a.describe(P)
    d = (a | core.Answers("safety", [core.AnswerPiece(P, [0, 0, 0, 1], NO, no_g)])).to_dict()
    assert [p["value"] for p in d["pieces"]] == ["yes", "no"] and d["pieces"][0]["n_cells"] == 2


def test_answers_move_between_partitions():
    coarse = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [4.0], 2))
    fine = coarse.split([0, 1])  # 4 cells of width 1
    g = core.Guarantee(core.SpecificationSatisfied("safety"), sources=SRC)
    a = core.Answers("safety", [core.AnswerPiece(coarse, [True, False], YES, g)])
    np.testing.assert_array_equal(a.on(fine), [YES, YES, UNDECIDED, UNDECIDED])
    b = core.Answers("safety", [core.AnswerPiece(fine, [True, True, True, False], YES, g)])
    np.testing.assert_array_equal(b.on(coarse), [YES, UNDECIDED])
    assert b.counts(coarse) == {"yes": 1, "undecided": 1, "no": 0}
    np.testing.assert_array_equal(b.undecided(fine), [False, False, False, True])
    # a piece on a smaller box decides nothing outside it
    small = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [2.0], 1))
    c = core.Answers("safety", [core.AnswerPiece(small, [True], YES, g)])
    np.testing.assert_array_equal(c.on(coarse), [YES, UNDECIDED])
    np.testing.assert_array_equal(c.at([[1.0], [3.0]]), [YES, UNDECIDED])


# ------------------------------------------------------------------ continuous example


def _doubling_upper(P, inputs=(-0.5, 0.0, 0.5)):
    """Feedback refinement abstraction of x+ = 2x + u on [-1, 1] over the cells of P."""
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    en = np.zeros((P.n_cells, len(inputs)), bool)
    s = {}
    for q in range(P.n_cells):
        for p, u in enumerate(inputs):
            a, b = 2 * lo[q, 0] + u, 2 * hi[q, 0] + u
            if a >= -1.0 and b <= 1.0:
                en[q, p] = True
                s[q, p] = list(P.cells_meeting(core.Box([a], [b])))
    return _explicit(s, en)


def test_upper_only_family_never_says_no():
    """x+ = 2x + u, u in {-0.5, 0, 0.5}, safe set [-1, 1]: the maximal controlled invariant
    set is [-0.5, 0.5] (for x > 0.5 every input gives x+ - 0.5 >= 2 (x - 0.5), so the
    distance to 0.5 doubles until the state leaves; symmetric below -0.5). Refining finds
    more yes states, all inside it, and never a no: the cells outside stay undecided and
    keep being cut until the budget stops the loop."""

    def solve(P):
        r, g = _frr(P)
        T = _doubling_upper(P)
        return core.answer_finite(T, P, "safety", relation=r, guarantee=g,
                                  safe=np.ones(P.n_cells, bool), name="grid")  # fmt: skip

    P0 = core.AdaptiveBoxPartition(RectangularPartition.uniform([-1.0], [1.0], 8))
    run = core.refine_until_decided(P0, solve, max_rounds=6)
    assert run.stopped == "max_rounds" and len(run.results) == 6
    x = np.linspace(-1, 1, 2001).reshape(-1, 1)
    a = run.answers.at(x)
    assert not np.any(a == NO)
    assert np.all(np.abs(x[a == YES, 0]) <= 0.5 + 1e-12)
    assert np.mean(np.abs(x[:, 0]) <= 0.5) - np.mean(a == YES) < 0.01  # all of it is found
    assert all(r.n_no == 0 for r in run.rounds)
    assert run.rounds[-1].n_undecided > run.rounds[0].n_undecided  # cut, never decided


# ------------------------------------------------------------------ family controller


class _Ctrl:
    def __init__(self, P, domain, u, spec="safety"):
        self.domain = np.asarray(domain, bool)
        self.u = u
        self.P = P
        self.guarantee = core.Guarantee(core.SpecificationSatisfied(spec), sources=SRC)

    def __call__(self, x):
        q = int(np.asarray(self.P.index_of(np.atleast_2d(x))).reshape(-1)[0])
        return self.u if self.domain[q] else None


def test_family_controller_switching_rules():
    coarse = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [4.0], 2))
    fine = coarse.split([0, 1])
    fam = core.AbstractionFamily([
        core.FamilyMember("coarse", coarse, steps=2),
        core.FamilyMember("fine", fine),
    ])  # fmt: skip
    ctrls = {
        "coarse": _Ctrl(coarse, [True, False], 1.0),
        "fine": _Ctrl(fine, [False, True, True, False], 2.0),
    }
    fc = core.FamilyController(fam, ctrls, "safety")
    assert fc.switching == "any"
    assert fc.candidates([[0.5]]) == ["coarse"] and fc.candidates([[1.5]]) == ["coarse", "fine"]
    assert fc.step([1.5]) == (1.0, 2, "coarse")
    assert fc.step([2.5]) == (2.0, 1, "fine")
    assert fc.step([3.5]) == (None, 0, None) and not fc.domain_at([3.5])
    g = fc.guarantee
    assert g.claim.specification == "safety" and len(g.depends_on) == 2
    assert "different numbers of base steps" in g.note

    rctrls = {n: _Ctrl(c.P, c.domain, c.u, "reach_avoid") for n, c in ctrls.items()}
    fr = core.FamilyController(fam, rctrls, "reach_avoid")
    assert fr.switching == "never"
    assert fr.step([2.5])[2] == "fine"
    assert fr.step([1.5])[2] == "fine"  # stays with the member chosen at the start
    assert fr.step([0.5])[2] == "coarse"  # left the fine domain (target reached): new run
    fr.reset()
    assert fr.active is None and fr.step([2.5])[2] == "fine"
    with pytest.raises(ValueError, match="proven for safety only"):
        core.FamilyController(fam, rctrls, "reach_avoid", switching="any")
    with pytest.raises(ValueError, match="needs a guarantee for"):
        _ = core.FamilyController(fam, ctrls, "reach_avoid").guarantee
    with pytest.raises(ValueError, match="unknown members"):
        core.FamilyController(fam, {"nope": ctrls["fine"]}, "safety")
    with pytest.raises(ValueError, match="one domain entry"):
        core.FamilyController(fam, {"fine": ctrls["coarse"]}, "safety")
    with pytest.raises(ValueError, match="switching"):
        core.FamilyController(fam, ctrls, "safety", switching="sometimes")


def test_family_controller_reads_domains_through_the_controller_and_refuses_other_systems():
    P = core.AdaptiveBoxPartition(RectangularPartition.uniform([0.0], [4.0], 4))

    class Periodic(_Ctrl):
        def input_cells(self, x):  # wraps x modulo 4, as a periodic grid would
            q = int(np.asarray(self.P.index_of([[float(x[0]) % 4.0]])).reshape(-1)[0])
            return np.array([0]) if self.domain[q] else np.array([], int)

        def __call__(self, x):
            return self.u if self.input_cells(np.asarray(x).reshape(-1)).size else None

    fam = core.AbstractionFamily([core.FamilyMember("grid", P)])
    fc = core.FamilyController(fam, {"grid": Periodic(P, [True, False, False, False], 1.0)},
                               "safety")  # fmt: skip
    assert fc.candidates([[4.5]]) == ["grid"] and fc.step([4.5]) == (1.0, 1, "grid")
    other = core.AbstractionFamily([core.FamilyMember("grid", P, system="extra inputs")])
    with pytest.raises(ValueError, match="another system"):
        core.FamilyController(other, {"grid": _Ctrl(P, [True] * 4, 1.0)}, "safety")
    assert core.held_system(1) == "" and core.held_system(3) == "held for 3 base steps"
    with pytest.raises(ValueError):
        core.held_system(0)


def test_yes_about_another_system_never_counts():
    P = core.AdaptiveBoxPartition.from_box([0.0], [1.0])
    g = core.Guarantee(core.SpecificationSatisfied("safety"), sources=SRC)
    pieces = [
        core.AnswerPiece(P, [True], YES, g, system="extra inputs"),
        core.AnswerPiece(P, [True], YES, g, system="held for 2 base steps"),
    ]
    a = core.Answers("safety", pieces[:1])
    assert a.counted() == () and a.at([[0.5]])[0] == UNDECIDED
    assert core.Answers("safety", pieces).at([[0.5]])[0] == YES
    assert core.Answers("safety", pieces[1:], system="extra inputs").counted() == ()


def test_refine_stops_when_a_cell_cannot_be_cut():
    P = core.AdaptiveBoxPartition.from_box([0.0], [1.0])

    def bad_split(P, und):
        raise ValueError("cut position is not inside cell")

    run = core.refine_until_decided(P, lambda P: core.Answers("safety"), split=bad_split)
    assert run.stopped == "no_split" and len(run.rounds) == 1


def test_family_record():
    P = core.AdaptiveBoxPartition.from_box([0.0], [1.0])
    a, b = core.FamilyMember("a", P), core.FamilyMember("b", P)
    fam = core.AbstractionFamily([a]).add(b)
    assert len(fam) == 2 and fam.member("b") is b and [m.name for m in fam] == ["a", "b"]
    assert "a" in repr(fam) and a.gives == frozenset()
    with pytest.raises(KeyError):
        fam.member("c")
    with pytest.raises(ValueError, match="unique"):
        core.AbstractionFamily([a, a])
    with pytest.raises(ValueError, match="name"):
        core.FamilyMember("", P)
    with pytest.raises(ValueError, match="steps"):
        core.FamilyMember("x", P, steps=0)
    with pytest.raises(ValueError, match="no finite"):
        a.answers("safety", safe=[True])
    assert fam.answers("safety", lambda m: {})[0].pieces == ()
    with pytest.raises(TypeError, match="split"):
        core.split_cells(core.FinitePointPartition([[0.0], [1.0]]), [True, False])
    with pytest.raises(TypeError, match="Answers"):
        core.refine_until_decided(P, lambda P: 3)
