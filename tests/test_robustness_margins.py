"""Ait Si, Girard and Saoud 2026: how much extra disturbance a grid controller tolerates
(ddma.methods.robustness_margins, R-0148)."""

import itertools

import numpy as np
import pytest

import ddma
from ddma.core import Box, ExplicitTransitions
from ddma.core.finite_model.finite import as_finite
from ddma.methods.frame_abstraction import FrameSymbolicAbstraction
from ddma.methods.robustness_margins import (
    GOALS,
    ReachBoxes,
    abstraction_margins,
    layered_controller,
    robustness_margins,
)
from ddma.methods.symbolic import build_abstraction, build_box_abstraction

RP = ddma.RectangularPartition
#: share of target cells in the random games
SHARE = {"safety": 0.85, "reachability": 0.35, "persistence": 0.7, "recurrence": 0.35}


# ---------------------------------------------------------------- brute force, by definition
def _bad_boxes(R, W):
    """Closed forbidden cells, with periodic copies, and slabs outside the grid."""
    lo, hi = R.X.cell_boxes(np.flatnonzero(~W))
    out = [(a, b) for a, b in zip(lo, hi)]
    for j in R.periodic:
        P = R.X.edges[j][-1] - R.X.edges[j][0]
        shift = P * np.eye(R.X.ndim)[j]
        out = [(a + k * shift, b + k * shift) for a, b in out for k in (-1, 0, 1)]
    for j, e in enumerate(R.X.edges):
        if j not in R.periodic:
            for x, y in ((-np.inf, e[0]), (e[-1], np.inf)):
                a, b = np.full(R.X.ndim, -np.inf), np.full(R.X.ndim, np.inf)
                a[j], b[j] = x, y
                out.append((a, b))
    return out


def brute_eta(R, q, p, W):
    """Smallest scaled maximum-norm distance from the boxes of a pair to a forbidden cell."""
    if not R.enabled_mask[q, p]:
        return 0.0
    best = np.inf
    for lo, hi in zip(R._lo[q, p], R._hi[q, p]):
        for a, b in _bad_boxes(R, W):
            gap = np.maximum(np.maximum(a - hi, lo - b), 0.0) / R.scale
            best = min(best, gap.max())
    return best


def random_reach(seed, n=2, parts=1, periodic=(), scale=None, step=0.6):
    rng = np.random.default_rng(seed)
    edges = [np.concatenate([[0.0], np.cumsum(rng.uniform(0.3, 1.0, 5))]) for _ in range(n)]
    X = RP(edges)
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    c = (lo + hi)[:, None, None] / 2 + rng.uniform(-step, step, (X.n_cells, 4, parts, n))
    r = rng.uniform(0.0, 0.5, c.shape)
    return ReachBoxes(X, c - r, c + r, periodic=periodic, scale=scale)


@pytest.mark.parametrize(
    "kw",
    [
        dict(),
        dict(parts=2),
        dict(scale=[1.0, 0.3]),
        dict(periodic=(1,)),
        dict(periodic=(0, 1), scale=[0.5, 1.0]),
        dict(n=1),
        dict(n=3, step=0.3),
    ],
)
def test_eta_equals_the_distance_to_the_forbidden_cells(kw):
    for seed in range(3):
        R = random_reach(seed, **kw)
        rng = np.random.default_rng(seed + 100)
        for density in (0.5, 0.9, 1.0):
            W = rng.random(R.n_states) < density
            q = rng.integers(R.n_states, size=60)
            p = rng.integers(R.n_inputs, size=60)
            got = R.distance(q, p, W)
            want = [brute_eta(R, a, b, W) for a, b in zip(q, p)]
            np.testing.assert_allclose(got, want, atol=1e-9)
            ok = R.all_in_rows(q, W)[np.arange(60), p]
            np.testing.assert_array_equal(
                ok, [R.enabled_mask[a, b] and W[R.successors(a, b)].all() for a, b in zip(q, p)]
            )


def test_abstraction_margin_is_eta_of_the_successors():
    R = random_reach(5)
    got = abstraction_margins(R)
    for q, p in itertools.product(range(R.n_states), range(R.n_inputs)):
        W = np.zeros(R.n_states, bool)
        W[R.successors(q, p)] = True
        assert got[q, p] == pytest.approx(brute_eta(R, q, p, W), abs=1e-9)
    # a union of boxes: never more than eta of all successors
    R = random_reach(6, parts=2)
    got = abstraction_margins(R)
    for q, p in zip(*np.nonzero(R.enabled_mask)):
        W = np.zeros(R.n_states, bool)
        W[R.successors(q, p)] = True
        assert got[q, p] <= brute_eta(R, q, p, W) + 1e-9


# ---------------------------------------------------------------- the four fixed points
def _table(R):
    """R as an explicit finite system."""
    rows = [[R.successors(q, p) for p in range(R.n_inputs)] for q in range(R.n_states)]
    sizes = [len(s) for r in rows for s in r]
    flat = [s for r in rows for s in r if len(s)]
    succ = np.concatenate(flat) if flat else np.zeros(0, int)
    ptr = np.concatenate([[0], np.cumsum(sizes)])
    return ExplicitTransitions(R.enabled_mask, ptr, succ)


def _pre(R, S):
    """Pairs whose successors all lie in S (pairs without successors: no)."""
    out = np.zeros((R.n_states, R.n_inputs), bool)
    for q, p in zip(*np.nonzero(R.enabled_mask)):
        out[q, p] = S[R.successors(q, p)].all()
    return out


def textbook(R, goal, W, safe):
    """Algorithms 1 to 4 on sets of pairs, as printed; pairs of unsafe cells left out."""
    ok = safe[:, None]
    WU = np.broadcast_to((W & safe)[:, None], (R.n_states, R.n_inputs))

    def pre(Z):
        return _pre(R, Z.any(axis=1)) & ok

    empty, full = np.zeros_like(WU), np.broadcast_to(ok, WU.shape).copy()

    def up(G):
        L = [empty]
        while True:
            Z = G(L[-1])
            if np.array_equal(Z, L[-1]):
                return L
            L.append(Z)

    def down(G):
        L = [full]
        while True:
            Z = G(L[-1])
            if np.array_equal(Z, L[-1]):
                return L
            L.append(Z)

    if goal == "safety":
        lists = [down(lambda Z: pre(Z) & WU)]
        last = [empty, lists[0][-1]]
    elif goal == "reachability":
        lists = [up(lambda Z: pre(Z) | WU)]
        last = lists[0]
    elif goal == "persistence":
        lists = [up(lambda Y: down(lambda Z: (pre(Z) & WU) | pre(Y))[-1])]
        last = lists[0]
    else:
        lists = []

        def outer(Z):
            lists.append(up(lambda Y: (pre(Z) & WU) | pre(Y)))
            return lists[-1][-1]

        down(outer)
        last = lists[-1]
    allowed, layer = np.zeros_like(empty), np.full(R.n_states, np.inf)
    for i in range(len(last) - 1, 0, -1):
        won = last[i].any(axis=1)
        allowed[won], layer[won] = last[i][won], i
    if goal == "reachability":
        allowed[W & safe] = False
    return allowed, layer, lists


def gamma(R, lists, q, p):
    """Eq. (5) by definition: eta of the intersection of all sets with the successors."""
    succ, inter = R.successors(q, p), np.ones(R.n_states, bool)
    for L in lists:
        for Z in L:
            if len(succ) and Z.any(axis=1)[succ].all():
                inter &= Z.any(axis=1)
    return brute_eta(R, q, p, inter)


@pytest.mark.parametrize("goal", GOALS)
def test_controllers_and_margins_are_those_of_the_source(goal):
    seen = 0
    for seed in range(30):
        R = random_reach(seed, step=1.0)
        rng = np.random.default_rng(seed)
        W = rng.random(R.n_states) < SHARE[goal]
        safe = rng.random(R.n_states) < 0.9
        c = layered_controller(R, goal, W, safe)
        allowed, layer, lists = textbook(R, goal, W, safe)
        np.testing.assert_array_equal(c.allowed, allowed)
        np.testing.assert_array_equal(c.layer, layer)
        c2 = layered_controller(_table(R), goal, W, safe)
        np.testing.assert_array_equal(c2.allowed, allowed)
        m = robustness_margins(R, c)
        assert not m.margin[~allowed].any()
        for q, p in zip(*np.nonzero(allowed)):
            seen += 1
            assert m.margin[q, p] == pytest.approx(gamma(R, lists, q, p), abs=1e-9)
        # Prop. 9: at least the margin of the abstraction
        assert np.all(m.margin[allowed] >= abstraction_margins(R)[allowed] - 1e-9)
    assert seen > 100


# ---------------------------------------------------------------- what the margin means
def _grown(R, m, factor):
    """The boxes of the perturbed system: controller pairs grown by factor * margin."""
    eps = np.where(np.isfinite(m.margin), m.margin, 0.0) * factor
    g = eps[:, :, None, None] * R.scale
    return ReachBoxes(R.X, R._lo - g, R._hi + g, R.enabled_mask, periodic=R.periodic, scale=R.scale)


@pytest.mark.parametrize("goal", GOALS)
@pytest.mark.parametrize("periodic", [(), (1,)])
def test_below_the_margin_the_controller_stays_the_same(goal, periodic):
    """Thms. 4 to 7 with extra disturbance on the controller's pairs only (R-0148)."""
    moved = 0
    for seed in range(8):
        R = random_reach(seed, periodic=periodic, step=1.0)
        rng = np.random.default_rng(seed)
        W = rng.random(R.n_states) < SHARE[goal]
        c = layered_controller(R, goal, W)
        m = robustness_margins(R, c)
        big = _grown(R, m, 0.999)
        c2 = layered_controller(big, goal, W)
        np.testing.assert_array_equal(c2.allowed, c.allowed)
        np.testing.assert_array_equal(c2.layer, c.layer)
        moved += sum(
            len(big.successors(q, p)) > len(R.successors(q, p))
            for q, p in zip(*np.nonzero(c.allowed))
        )
    assert moved > 0  # the abstraction itself did change


def test_above_the_safety_margin_the_pair_is_lost():
    """Thm. 3 for safety: just above the margin some successor leaves the set."""
    R = random_reach(3, step=1.0)
    c = layered_controller(R, "safety", np.random.default_rng(3).random(R.n_states) < 0.85)
    m = robustness_margins(R, c)
    big = _grown(R, m, 1.0)
    big = ReachBoxes(R.X, big._lo - 1e-6, big._hi + 1e-6)
    q, p = np.nonzero(c.allowed)
    assert q.size and not big.all_in_rows(q, c.domain)[np.arange(q.size), p].any()


def _line(boxes, n):
    """n unit cells on a line; boxes[q] = list of (lo, hi), one per input."""
    k = max(len(b) for b in boxes)
    lo, hi, en = np.zeros((n, k, 1)), np.zeros((n, k, 1)), np.zeros((n, k), bool)
    for q, b in enumerate(boxes):
        for p, (x, y) in enumerate(b):
            lo[q, p], hi[q, p], en[q, p] = x, y, True
    return ReachBoxes(RP([np.arange(n + 1.0)]), lo, hi, en)


def test_counterexample_to_propositions_5_and_7_as_printed():
    """R-0148: an input that wins, but later than the best one, is not covered by the printed
    formula eta(q, v, Z_{j(q) - 1}) of Prop. 5 (Prop. 7: Z_{j(q)})."""
    # cells 0 (outside every goal), 1 (target, kept by input 0), 2 and 3
    boxes = [[], [(1.4, 1.6)], [(1.4, 1.6), (3.4, 3.6)], [(1.4, 1.6)], []]
    R = _line(boxes, 5)
    W = np.arange(5) == 1
    for goal, j in (("reachability", 2), ("persistence", 2)):
        allowed, layer, lists = textbook(R, goal, W, np.ones(5, bool))
        L = lists[0]
        assert layer[2] == j and L[-1][2, 1]  # the pair (2, second input) wins ...
        assert not allowed[2, 1]  # ... in a later layer, so it is not in the controller
        assert gamma(R, lists, 2, 1) == pytest.approx(0.4)  # its margin by eq. (5)
        printed = L[j - 1] if goal == "reachability" else L[j]
        value = brute_eta(R, 2, 1, printed.any(axis=1))
        assert value == pytest.approx(0.0 if goal == "reachability" else 0.4)
    # Prop. 7 fails one layer further on
    boxes = [[], [(1.4, 1.6)], [(1.4, 1.6), (4.4, 4.6)], [(1.4, 1.6)], [(3.4, 3.6)], []]
    R = _line(boxes, 6)
    allowed, layer, lists = textbook(R, "persistence", np.arange(6) == 1, np.ones(6, bool))
    L = lists[0]
    assert layer[2] == 2 and layer[4] == 3 and L[-1][2, 1] and not allowed[2, 1]
    assert gamma(R, lists, 2, 1) == pytest.approx(0.4)
    assert brute_eta(R, 2, 1, L[2].any(axis=1)) == 0.0


def test_random_runs_meet_the_goal_with_added_disturbance():
    """Double integrator of the source: runs with a disturbance just below the margin."""
    R, step = _double_integrator((40, 40), 5)
    lo, hi = R.X.cell_boxes(np.arange(R.n_states))
    W = np.all((lo >= [2, -2 - 1e-9]) & (hi <= [4 + 1e-9, 2 + 1e-9]), axis=1)
    rng = np.random.default_rng(0)
    for goal in GOALS:
        c = layered_controller(R, goal, np.ones(R.n_states, bool) if goal == "safety" else W)
        m = robustness_margins(R, c)
        q = rng.choice(np.flatnonzero(c.domain & (c.layer > 0)), 200)
        x = rng.uniform(lo[q], hi[q])
        visits, grown = np.zeros(200, int), 0
        inside = np.zeros((60, 200), bool)
        done = np.zeros(200, bool)
        for k in range(60):
            q = R.cell_of(x)
            assert np.all(c.domain[q] | done)
            inside[k] = W[q]
            visits += W[q]
            if goal == "reachability":
                done |= W[q]
            p = np.where(m.best_input[q] < 0, 0, m.best_input[q])
            eps = np.where(np.isfinite(m.margin[q, p]), 0.999 * m.margin[q, p], 0.0)
            grown = max(grown, eps.max())
            e = eps[:, None] * rng.choice([-1.0, 1.0], x.shape)
            y = step(x, R.inputs[p], rng.uniform(-0.01, 0.01, (200, 1))) + e
            x = np.where(done[:, None], x, y)
        assert grown > 0.1
        if goal == "reachability":
            assert done.all()
        if goal == "persistence":
            assert inside[-20:].all()
        if goal == "recurrence":
            assert inside[-20:].any(axis=0).all() and np.all(visits >= 2)


# ---------------------------------------------------------------- ddma's own controllers
def _double_integrator(cells, n_u):
    X, t, w = RP.uniform([0, -6], [6, 6], cells), 0.5, 0.01

    def step(x, u, d):
        a = u[:, :1] + d
        return np.concatenate([x[:, :1] + t * x[:, 1:] + t * t / 2 * a, x[:, 1:] + t * a], axis=1)

    def image(lo, hi, u):
        return step(lo, u, -w), step(hi, u, w)

    return ReachBoxes.from_box_image(image, X, np.linspace(-1, 1, n_u)[:, None]), step


def test_controllers_of_ddma_on_a_growth_bound_abstraction():
    A, B = np.array([[1.0, 0.5], [0.0, 1.0]]), np.array([[0.125], [0.5]])
    X = RP.uniform([0, -3], [6, 3], [24, 24])
    abst = build_abstraction(
        lambda x, u, w: x @ A.T + u @ B.T,
        Box([0, -3], [6, 3]),
        np.linspace(-1, 1, 5)[:, None],
        [24, 24],
        lambda r, u: np.abs(A) @ r + 0.01,
    )
    R = ReachBoxes.from_abstraction(abst)
    safe = np.ones(R.n_states, bool)
    c = ddma.safety(abst, safe)
    assert c.domain.any()
    m = robustness_margins(R, c)
    c2 = layered_controller(R, "safety", safe)
    np.testing.assert_array_equal(c.domain, c2.domain)
    np.testing.assert_allclose(m.margin, robustness_margins(R, c2).margin)
    # without the boxes: measured from the successor cells, never larger
    m3 = robustness_margins(R.on_cells(), c)
    assert np.all(m3.margin <= m.margin + 1e-12) and m3.margin.max() > 0
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    T = np.all((lo >= [2, -1]) & (hi <= [4, 1]), axis=1)
    c, c2 = ddma.reach_avoid(abst, T), layered_controller(R, "reachability", T)
    m, m2 = robustness_margins(R, c), robustness_margins(R, c2)
    np.testing.assert_array_equal(m.margin, m2.margin)
    np.testing.assert_array_equal(m.controller.layer, c2.layer)
    with pytest.raises(TypeError):
        robustness_margins(R, ddma.generalized_buchi(abst, T))


def test_abstraction_that_stores_only_cells():
    X, U = RP.uniform([0, 0], [4, 4], [8, 8]), [[-1.0], [0.0], [1.0]]

    def image(lo, hi, u):
        return lo + 0.3 * u, hi + 0.3 * u

    abst = build_box_abstraction(image, Box([0, 0], [4, 4]), U, [8, 8])
    R = ReachBoxes.from_abstraction(abst)
    np.testing.assert_array_equal(R.enabled_mask, abst.enabled)
    T = as_finite(abst)
    for q, p in zip(*np.nonzero(abst.enabled)):
        np.testing.assert_array_equal(R.successors(q, p), np.sort(T.successors(q, p)))
    c = ddma.safety(abst, np.ones(64, bool))
    m = robustness_margins(R, c)
    exact = ReachBoxes.from_box_image(image, X, U)
    assert np.all(m.margin <= robustness_margins(exact, c).margin + 1e-12)


def test_data_driven_abstraction():
    """A monotone abstraction from data: the boxes are its successor cells."""
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 1, (4000, 3))  # states and input
    z[:2] = [[0, 0, 0], [1, 1, 1]]  # bounds for the cells at the border
    y = 0.1 + 0.4 * z[:, :2] + 0.1 * z[:, 1::-1] + 0.2 * z[:, 2:] + rng.uniform(0, 0.02, (4000, 2))
    X, U = RP.uniform([0, 0], [1, 1], [10, 10]), RP.uniform([0], [1], [3])
    model = ddma.PartitionedSimulatingMap.from_data(z, y, RP.product(X, U), [0, 0], [0.02, 0.02])
    abst = ddma.SymbolicAbstraction(X, U, model)
    R = ReachBoxes.from_abstraction(abst)
    T = as_finite(abst)
    np.testing.assert_array_equal(R.enabled_mask, T.enabled_mask)
    for q, p in zip(*np.nonzero(R.enabled_mask)):
        np.testing.assert_array_equal(R.successors(q, p), np.sort(T.successors(q, p)))
    c = ddma.safety(abst, np.ones(100, bool))
    m = robustness_margins(R, c)
    assert m.margin.max() > 0 and m.guarantee.depends_on
    # the same grid with other input cells
    U2 = RP.uniform([-0.5], [1.5], [3])
    joint = RP.product(X, U2)
    model2 = ddma.PartitionedSimulatingMap.from_data(z, y, joint, [0, 0], [0.02, 0.02])
    other = ddma.safety(ddma.SymbolicAbstraction(X, U2, model2), np.ones(100, bool))
    with pytest.raises(ValueError, match="other inputs"):
        robustness_margins(R, other)
    # a controller solved on the boxes themselves rests on them only
    for S in (R, R.on_cells()):
        g = robustness_margins(R, ddma.safety(S, np.ones(100, bool))).guarantee
        assert len(g.depends_on) == 1


def test_no_margin_without_progress_to_the_target():
    """reach has more successors than the controller was solved with: a pair that may stay
    where it is gets no margin, although all its successors can reach the target."""
    R = _line([[(1.4, 1.6)], [(1.4, 1.6)], [(1.4, 2.6)], []], 4)
    table = ExplicitTransitions(R.enabled_mask, [0, 1, 2, 3, 3], [1, 1, 1])
    c = ddma.reach_avoid(table, [False, True, False, False])
    assert list(c.value[:3]) == [1, 0, 1]
    m = robustness_margins(R, c)
    assert list(m.margin[:, 0]) == [pytest.approx(0.4, abs=1e-9), 0, 0, 0]
    with pytest.raises(ValueError, match="no guarantee"):  # cell 2 rests on the table
        _ = m.guarantee


def test_periodic_growth_bound_abstraction():
    """Rows are stored for periodic axes, but the boxes are known."""

    def step(x, u, w):
        return np.stack([0.5 * x[:, 0] + 0.1 * np.sin(x[:, 1]), x[:, 1] + u[:, 0]], axis=1)

    def beta(r, u):
        return np.stack([0.5 * r[..., 0] + 0.1 * r[..., 1], r[..., 1]], axis=-1)

    X, U = Box([-1, 0], [1, 2 * np.pi]), [[-1.0], [0.0], [1.0]]
    abst = build_abstraction(step, X, U, [10, 12], beta, periodic=(1,))
    R = ReachBoxes.from_abstraction(abst)
    T = as_finite(abst)
    for q, p in zip(*np.nonzero(R.enabled_mask)):
        np.testing.assert_array_equal(R.successors(q, p), np.sort(T.successors(q, p)))
    m = robustness_margins(R, ddma.safety(abst, np.ones(120, bool)))
    assert m.uniform > 0.1


def test_abstractions_whose_grid_distance_is_no_state_disturbance_are_refused():
    def halve(x, u, w):
        return 0.5 * x + 0.25

    def beta(r, u):
        return 0.5 * r

    X, U = Box([0, 0], [1, 1]), [[0.0]]
    centred = build_abstraction(halve, X, U, [5, 5], beta, centred=True)
    clipped = build_abstraction(halve, X, U, [5, 5], beta, centred=True, clip=True)
    # one axis far away and one narrow: the tolerance is per axis
    far = Box([5e6, 0], [5e6 + 100, 0.02])
    mixed = build_abstraction(
        lambda x, u, w: x, far, U, [5, 5], lambda r, u: 0 * r, centred=(False, True)
    )
    for a in (centred, clipped, mixed):
        with pytest.raises(ValueError):
            ReachBoxes.from_abstraction(a)
    frame = object.__new__(FrameSymbolicAbstraction)  # distances are in frame coordinates
    with pytest.raises(TypeError):
        ReachBoxes.from_abstraction(frame)
    plain = build_abstraction(halve, X, U, [5, 5], beta)
    R = ReachBoxes.from_abstraction(plain)
    c = ddma.safety(plain, np.ones(25, bool))
    g = robustness_margins(R, c).guarantee
    assert [d.claim.kind for d in g.depends_on] == ["relation_holds"]
    other = build_abstraction(halve, Box([0, 0], [2, 2]), U, [5, 5], beta)
    with pytest.raises(ValueError, match="another grid"):
        robustness_margins(R, ddma.safety(other, np.ones(25, bool)))
    plain.coverage = object()  # a relation that holds for most states only
    with pytest.raises(ValueError, match="every state"):
        ReachBoxes.from_abstraction(plain)
    with pytest.raises(ValueError, match="every state"):
        robustness_margins(R, c)


def test_results_and_guarantee():
    R, _ = _double_integrator((40, 40), 5)
    c = layered_controller(R, "safety", np.ones(R.n_states, bool))
    m = robustness_margins(R, c)
    q = int(np.flatnonzero(c.domain)[0])
    lo, hi = R.X.cell_boxes([q])
    x = (lo + hi)[0] / 2
    assert m.at(x)[0] == m.per_state[q] == m.margin[q].max() > 0
    assert np.isnan(m.at([-1.0, 0.0])[0]) and m([-1.0, 0.0]) is None
    np.testing.assert_array_equal(m(x), R.inputs[m.best_input[q]])
    assert m.uniform == np.nanmin(m.per_state) > 0
    assert m.guarantee.results == ("R-0148",)
    assert "Thm. 4" in m.guarantee.sources[0].location
    c = layered_controller(R, "reachability", R.X.contains(np.zeros((1, 2)))[0] & c.domain)
    m = robustness_margins(R, c)
    assert np.all(np.isinf(m.per_state[c.layer == 1])) and np.all(m.best_input[c.layer == 1] < 0)


def test_empty_domain():
    R = _line([[(1.4, 1.6)], [(2.4, 2.6)], [(0.4, 2.6)]], 3)
    for goal in GOALS:
        m = robustness_margins(R, layered_controller(R, goal, np.zeros(3, bool)))
        assert not m.margin.any() and m.uniform == 0.0


def test_wrong_arguments():
    R = _line([[(1.4, 1.6)], [(1.4, 1.6)], []], 3)
    with pytest.raises(ValueError, match="goal"):
        layered_controller(R, "liveness", np.ones(3, bool))
    c = layered_controller(R, "safety", np.ones(3, bool))
    with pytest.raises(ValueError, match="another"):
        robustness_margins(_line([[(1.4, 1.6)]] * 3, 3), c)
    with pytest.raises(TypeError):
        robustness_margins(c, c)
    X = R.X
    z = np.zeros((3, 1, 1))
    for kw in (
        dict(scale=[0.0]),
        dict(periodic=(1,)),
        dict(enabled=[True]),
        dict(inputs=[[1]] * 2),
    ):
        with pytest.raises(ValueError):
            ReachBoxes(X, z, z, **kw)
    with pytest.raises(ValueError):
        ReachBoxes(X, z + 1, z)
    with pytest.raises(ValueError):
        ReachBoxes(X, z[:2], z[:2])


def test_controllers_of_other_inputs_are_refused():
    X, ok = ddma.RectangularPartition.uniform([0], [4], [8]), np.ones(8, bool)
    U = np.array([[-1.0], [0.0], [1.0]])

    def image(lo, hi, u):
        return 0.5 * lo + 1 + 0.3 * u, 0.5 * hi + 1 + 0.3 * u

    def learned(a, b):
        P = ddma.RectangularPartition.uniform([a], [b], [3])
        z = np.random.default_rng(0).uniform([0, a], [4, b], (4000, 2))
        z[:2] = [0, a], [4, b]
        y = 0.5 * z[:, :1] + 1 + 0.3 * z[:, 1:]
        f = ddma.PartitionedSimulatingMap.from_data(
            z, y, ddma.RectangularPartition.product(X, P), [0], [0.02]
        )
        return ddma.SymbolicAbstraction(X, P, f)

    A = build_box_abstraction(image, Box([0], [4]), U, [8])
    R, far = ReachBoxes.from_abstraction(A), learned(1.5, 2.5)
    for reach, source in (
        (R, far),  # points against cells that do not hold them
        (ReachBoxes.from_abstraction(far), A),
        (R, ReachBoxes.from_box_image(image, X, U / 2)),
        (R, ReachBoxes.from_abstraction(far)),
    ):
        with pytest.raises(ValueError, match="other inputs"):
            robustness_margins(reach, ddma.safety(source, ok))
    # the same abstraction read twice, and points inside the cells
    m = robustness_margins(R, ddma.safety(ReachBoxes.from_abstraction(A), ok))
    assert len(m.guarantee.depends_on) == 1
    assert len(robustness_margins(R, ddma.safety(learned(-1, 1), ok)).guarantee.depends_on) == 2
