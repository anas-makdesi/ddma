"""Cells of any size and place for systems without noise (roadmap M3.2): BoxPartition,
boxes_to_cells, the grid builders and the hybrid builder on cells that form no grid, and
refinement near the decided cells. Each against brute force or against the full grid."""

import numpy as np
import pytest
from test_core_hybrid import _check_random, check_all_runs, heater, random_case
from test_multiresolution import _in_cell, _points, _random_adaptive

import ddma
from ddma import AdaptiveBoxPartition, BoxPartition, RectangularPartition, UnboundedGrid, core
from ddma.core import Box, adjacent_cells, boxes_to_cells, refinement_map
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.core.controller.measurement import BoxMeasurement, build_measured_abstraction
from ddma.methods.durations import stack_durations
from ddma.methods.symbolic import (
    LipschitzGrowthBound,
    build_abstraction,
    build_box_abstraction,
)

PINWHEEL = (
    [[0, 0], [2, 0], [1, 2], [0, 1], [1, 1]],
    [[2, 1], [3, 2], [3, 3], [1, 3], [2, 2]],
)


class Foreign:
    """A partition of someone else: only the protocol and ``cells_are_boxes``."""

    cells_are_boxes = True

    def __init__(self, P):
        self.P, self.ndim, self.n_cells, self.lo, self.hi = P, P.ndim, P.n_cells, P.lo, P.hi
        self.shape = (P.n_cells,)

    def __getattr__(self, name):
        if name in ("index_of", "cell", "cells_meeting", "cell_boxes", "covers", "contains"):
            return getattr(self.P, name)
        raise AttributeError(name)


def _partitions(rng, n=2):
    """One partition of each kind of the box [0, 3]^n."""
    uneven = [np.concatenate([[0], np.sort(rng.uniform(0.1, 2.9, 3)), [3]]) for _ in range(n)]
    grid = RectangularPartition(uneven)
    P = AdaptiveBoxPartition(grid)
    for _ in range(4):
        P = P.split(rng.integers(P.n_cells), axes=rng.integers(n))
    out = [grid, RectangularPartition.uniform(np.zeros(n), np.full(n, 3.0), 5), P, Foreign(P)]
    order = rng.permutation(P.n_cells)
    out.append(BoxPartition(*(c[order] for c in P.cell_boxes(np.arange(P.n_cells)))))
    if n == 2:
        W = BoxPartition(*PINWHEEL)
        out += [W, W.split([4, 0]).split(2, axes=[1], at=[0.3])]
    return out


# ------------------------------------------------------------------ boxes against cells
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [1, 2, 3])
def test_boxes_to_cells_is_exact(seed, n):
    rng = np.random.default_rng(seed)
    for P in _partitions(rng, n):
        lo, hi = P.cell_boxes(np.arange(P.n_cells))
        faces = np.unique(np.concatenate([lo, hi, [np.full(n, -0.5)], [np.full(n, 3.5)]]))
        k = 150
        a = np.where(
            rng.random((k, n)) < 0.5, rng.choice(faces, (k, n)), rng.uniform(-1, 4, (k, n))
        )
        b = a + rng.uniform(0, 1.5, (k, n))
        b = np.where(rng.random((k, n)) < 0.4, np.maximum(a, rng.choice(faces, (k, n))), b)
        b[:5] = a[:5]  # points
        b[5] = a[5] - 1  # an empty box
        op = rng.random((k, n)) < 0.5
        L, H, A, B = lo[None], hi[None], a[:, None], b[:, None]
        some = np.all(a <= b, axis=1)[:, None]
        # interval arithmetic by cases, from the definition of each set
        top = H == P.hi
        below = np.where(op[:, None] & (A < B), L < B, L <= B)
        above = np.where(top, A <= H, A < H)
        wants = {
            "half-open": some & np.all((L <= B) & above, axis=2),
            "open end": some & np.all(below & above, axis=2),
            "closed": some & np.all((L <= B) & (A <= H), axis=2),
        }
        for (name, want), kw in zip(wants.items(), ({}, {"open_hi": op}, {"closed": True})):
            ptr, idx = boxes_to_cells(P, a, b, **kw)
            got = np.zeros_like(want)
            got[np.repeat(np.arange(k), np.diff(ptr)), idx] = True
            assert np.array_equal(got, want), (type(P).__name__, name)
            assert ptr[-1] == idx.size == want.sum()
            assert all(np.all(np.diff(idx[i:j]) > 0) for i, j in zip(ptr, ptr[1:]))


def test_boxes_to_cells_refuses_bad_input():
    P = BoxPartition(*PINWHEEL)
    with pytest.raises(ValueError, match="same shape"):
        boxes_to_cells(P, [[0]], [[1]])
    with pytest.raises(ValueError, match="not a number"):
        boxes_to_cells(P, [[0, np.nan]], [[1, 1]])
    with pytest.raises(ValueError, match="exclude"):
        boxes_to_cells(P, [[0, 0]], [[1, 1]], open_hi=[[True, False]], closed=True)
    with pytest.raises(TypeError, match="exactly boxes"):
        boxes_to_cells(ddma.FinitePointPartition([[0.0]]), [[0]], [[1]])


def test_adjacent_cells():
    P = BoxPartition(*PINWHEEL)
    assert np.flatnonzero(adjacent_cells(P, [4])).tolist() == [0, 1, 2, 3]
    assert np.flatnonzero(adjacent_cells(P, [0])).tolist() == [1, 3, 4]
    G = RectangularPartition.uniform([0, 0], [4, 4], 4)
    assert np.flatnonzero(adjacent_cells(G, [0])).tolist() == [1, 4, 5]
    assert not adjacent_cells(G, []).any()


# ------------------------------------------------------------------ any list of boxes
@pytest.mark.parametrize("seed", range(4))
def test_box_partition_is_a_partition(seed):
    rng = np.random.default_rng(seed)
    P0 = _random_adaptive(rng, n=1 + seed % 3, n_splits=20)
    order = rng.permutation(P0.n_cells)
    P = BoxPartition(*(c[order] for c in P0.cell_boxes(np.arange(P0.n_cells))))
    for Q in (P, BoxPartition(*PINWHEEL), BoxPartition([[0.0]], [[1.0]])):
        assert isinstance(Q, core.Partition) and core.has(Q, core.BoxCells)
        x = _points(rng, Q)
        inside = _in_cell(Q, x)
        assert np.all(inside.sum(axis=1) == 1)
        assert np.array_equal(Q.index_of(x), np.argmax(inside, axis=1))
        assert Q.covers(x).all() and not Q.covers(Q.hi[None] + 0.1).any()
        with pytest.raises(ValueError):
            Q.index_of(Q.hi[None] + 0.1)
    assert np.array_equal(refinement_map(P, P0), order)
    assert P.same_as(P) and not P.same_as(BoxPartition(*PINWHEEL))
    assert P.to_dict()["type"] == "box_partition"
    assert P.cells_meeting(Box(P.lo, P.hi)).size == P.n_cells
    assert P.cell(0).contains(0.5 * sum(P.cell_boxes([0])))


def test_box_partition_refuses_lists_that_do_not_tile():
    lo, hi = (np.array(c, float) for c in PINWHEEL)
    with pytest.raises(ValueError, match="do not fill"):
        BoxPartition(lo[:4], hi[:4])  # the hole of the pinwheel
    big = hi.copy()
    big[0, 0] = 2.5
    with pytest.raises(ValueError, match="cells 0 and 1 overlap"):
        BoxPartition(lo, big)
    # a gap or an overlap of one rounding error is found
    for side in (-np.inf, np.inf):
        off = hi.copy()
        off[4, 0] = np.nextafter(2.0, side)
        with pytest.raises(ValueError, match="fill|overlap"):
            BoxPartition(lo, off)
    # an overlap that makes up for the volume of a hole
    with pytest.raises(ValueError, match="overlap"):
        BoxPartition([[0], [0], [2]], [[1], [1], [3]])
    for bad in (([[0, 0]], [[1, 0]]), ([[0]], [[np.inf]]), ([[0, 1]], [[1]]), ([], [])):
        with pytest.raises(ValueError):
            BoxPartition(*bad)


def test_cutting_a_list_of_boxes():
    W = BoxPartition(*PINWHEEL)
    P = W.split([4, 0], axes=[0])
    assert P.n_cells == 7 and P.root is W
    assert P.root_of(np.arange(7)).tolist() == [0, 0, 1, 2, 3, 4, 4]
    assert P.depth([0, 2]).tolist() == [1, 0]
    assert P.to_dict()["root"]["type"] == "box_partition"
    assert P.same_as(W.split([0, 4], axes=[0])) and not P.same_as(W.split([0, 4]))
    one = RectangularPartition.uniform([0, 0], [3, 3], 1)
    assert not AdaptiveBoxPartition(one).same_as(
        AdaptiveBoxPartition(BoxPartition([[0, 0]], [[3, 3]]))
    )
    with pytest.raises(TypeError):
        AdaptiveBoxPartition(P)
    # roots without end can be cut at a given place
    U = AdaptiveBoxPartition(UnboundedGrid([[0, 1, np.inf]])).split(1, at=[5.0])
    assert U.index_of([[0.5], [3], [1e9]]).tolist() == [0, 1, 2]
    assert U.root_of([0, 1, 2]).tolist() == [0, 1, 1]


# ------------------------------------------------------------- finite models without noise
A = np.array([[0.9, 0.3], [-0.2, 0.8]])
B = np.array([0.2, 0.3])
W_BAR = np.array([0.02, 0.05])
X2 = Box([0.0, 0.0], [3.0, 3.0])
U3 = np.array([[-1.0], [0.0], [1.0]])
SHIFT = np.array([1.5, 1.5])


def _step(x, u, w):
    return (x - SHIFT) @ A.T + u * B + SHIFT + w


def _image(lo, hi, u):
    c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
    c, r = _step(c, u, 0.0), r @ np.abs(A).T + W_BAR
    return c - r, c + r


def _inner(lo, hi, u):  # every image meets X, some stick out
    return _image(1.5 + 0.8 * (lo - 1.5), 1.5 + 0.8 * (hi - 1.5), u)


def _beta(r, u):
    return np.abs(A) @ r + W_BAR


def _two_images(lo, hi, u):
    ylo, yhi = _image(lo, hi, u)
    off = np.array([0.9, 0.0])
    return np.stack([ylo, np.minimum(ylo + off, 2.9)]), np.stack([yhi, np.minimum(yhi + off, 2.95)])


def _swirl(lo, hi, u):  # the first coordinate is an angle: any real number may come out
    ylo, yhi = _image(lo, hi, u)
    return ylo + [2.2, 0.0], yhi + [2.2, 0.0]


def _pairs(abst, name=lambda q: q):
    """The set of transitions (cell, input, successor) with renamed cells, and the enabled pairs."""
    T = core.as_finite(abst)
    ptr, idx = T.rows()
    pair = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    q, p = np.divmod(pair, T.n_inputs)
    on = {(int(name(a)), int(b)) for a, b in np.argwhere(np.asarray(abst.enabled))}
    return {(int(name(a)), int(b), int(name(c))) for a, b, c in zip(q, p, idx)}, on


def _as_free(G, seed=0):
    """The cells of a grid as an adaptive partition and as a shuffled list of boxes."""
    order = np.random.default_rng(seed).permutation(G.n_cells)
    listed = BoxPartition(*(c[order] for c in G.cell_boxes(np.arange(G.n_cells))))
    return [AdaptiveBoxPartition(G), listed, Foreign(listed)]


@pytest.mark.parametrize(
    "image, kw",
    [
        (_image, {}),
        (_inner, {"assume_invariant": True}),
        (_two_images, {}),
        (_two_images, {"successor_sets": "hull"}),
        (_swirl, {"periodic": [0]}),
        (_swirl, {"periodic": [0, 1]}),
    ],
)
def test_box_builder_gives_the_grid_result_on_the_cells_of_a_grid(image, kw):
    G = RectangularPartition.uniform([0, 0], [3, 3], [9, 12])
    ref = build_box_abstraction(image, X2, U3, [9, 12], **kw)
    want = _pairs(ref)
    assert 0 < len(want[1])
    for P in _as_free(G):
        got = build_box_abstraction(image, X2, U3, P, **kw)
        name = np.asarray(G.index_of(P.cell_boxes(np.arange(P.n_cells))[0]))
        assert _pairs(got, name.__getitem__) == want
        assert got.first is None and got.has_exact_successors
        n_tr = sum(got.successor_cells(q, p).size for q, p in np.argwhere(got.enabled))
        assert got.n_transitions() == n_tr
        assert got.periodic == ref.periodic


def test_uneven_grid_and_growth_bound_builder_agree_with_free_cells():
    uneven = RectangularPartition([[0, 0.5, 1.0, 1.75, 3], [0, 1.2, 1.5, 3]])
    even = RectangularPartition.uniform([0, 0], [3, 3], [9, 12])
    for G, cells in ((uneven, uneven), (even, even), (even, [9, 12])):
        ref = build_abstraction(lambda x, u, w: _step(x, u, 0), X2, U3, cells, _beta)
        box = build_box_abstraction(_image, X2, U3, G)
        assert ref.first is not None and ref.X.shape == G.shape
        want = _pairs(ref)
        assert want[1] == _pairs(box)[1]
        for P in _as_free(G):
            got = build_abstraction(lambda x, u, w: _step(x, u, 0), X2, U3, P, _beta)
            name = np.asarray(G.index_of(P.cell_boxes(np.arange(P.n_cells))[0]))
            assert _pairs(got, name.__getitem__) == want
            # every cell has its own radius; `radius` is the largest
            half = np.subtract(*P.cell_boxes(np.arange(P.n_cells))[::-1]) / 2
            r = got.radius_patterns[got.radius_pattern]
            assert np.allclose(r[:, 0], half @ np.abs(A).T + W_BAR, rtol=1e-8)
            assert np.array_equal(got.radius, r.max(axis=0))
            assert len(got.radius_patterns) <= len(np.unique(np.round(half, 9), axis=0))


@pytest.mark.parametrize("periodic", [[], [0]])
def test_periodic_growth_bound_on_cells_of_different_sizes(periodic):
    """With an angle, from random states, every simulated step ends in a successor cell."""
    rng = np.random.default_rng(3)
    P = BoxPartition(*PINWHEEL).split(np.arange(5)).split(np.arange(0, 20, 3))
    turn = np.array([2.5, 0.0]) if periodic else np.zeros(2)
    beta = LipschitzGrowthBound([[-0.1, 0.3], [0.2, -0.2]], 1.0, w_bar=[0.02, 0.05])
    L = np.array([[-0.1, 0.0], [0.2, -0.2]])  # x' = L (x - shift) + u B + turn + w
    E, _, _ = core.linear_flow(L, 1.0, c=np.zeros(2))
    F = np.linalg.solve(L, E - np.eye(2))

    def step(x, u, w):
        return SHIFT + (x - SHIFT) @ E.T + (u * B + turn + w) @ F.T

    a = build_abstraction(step, X2, U3, P, beta, periodic=periodic)
    assert a.enabled.any(axis=0).all() and a.periodic == tuple(periodic)
    pairs = np.argwhere(a.enabled)
    pairs = pairs[rng.integers(len(pairs), size=3000)]
    lo, hi = P.cell_boxes(pairs[:, 0])
    x = np.where(rng.random(lo.shape) < 0.3, lo, rng.uniform(lo, hi))
    y = step(x, U3[pairs[:, 1]], rng.choice([-1, 1], x.shape) * [0.02, 0.05])
    to = a.cell_of(y)
    assert np.all(to >= 0)
    for (q, p), r in zip(pairs, to):
        assert r in a.successor_cells(q, p)
    assert a.relation.witness.contains(y[0], to[0])


@pytest.mark.parametrize("seed", range(3))
def test_relation_controller_and_guarantee_on_random_cells(seed):
    rng = np.random.default_rng(seed)
    P = _random_adaptive(rng, n=2, n_splits=40, root_cells=3)
    X = Box([0, 0], [1, 1])

    def step(x, u, w=0.0):
        return (x - 0.5) @ (0.9 * A).T + 0.5 * u * B + 0.5 + w

    def image(lo, hi, u):
        r = 0.45 * (hi - lo) @ np.abs(A).T + 0.01
        c = step(0.5 * (lo + hi), u)
        return c - r, c + r

    system = core.DiscreteTimeSystem(
        step, X, core.FiniteSet(U3), disturbance=core.Uncertainty(Box([-0.01] * 2, [0.01] * 2))
    )
    a = build_box_abstraction(image, X, U3, P, system=system)
    # every simulated step from a cell ends in one of its listed successors
    pairs = np.argwhere(a.enabled)
    lo, hi = P.cell_boxes(pairs[:, 0])
    x = np.where(rng.random(lo.shape) < 0.3, lo, rng.uniform(lo, hi))
    to = P.index_of(step(x, U3[pairs[:, 1]], rng.choice([-0.01, 0.01], x.shape)))
    assert all(r in a.successor_cells(q, p) for (q, p), r in zip(pairs, to))
    assert a.guarantee.status == "proven" or a.guarantee.assumptions
    assert a.as_abstraction().relation.to_dict()["witness"]["shape"] == [P.n_cells]
    c = ddma.safety(a, np.ones(P.n_cells, bool))
    assert c.domain.any() and c.domain_grid().shape == (P.n_cells,)
    target = a.cells_inside([0.2, 0.2], [0.8, 0.8])
    r = ddma.reach_avoid(a, target)
    for ctrl in (c, r):
        lo, hi = P.cell_boxes(np.flatnonzero(ctrl.domain))
        x = rng.uniform(lo, hi)
        u, has = ctrl.inputs_at(x)
        if ctrl is r:  # inside the target there is nothing left to do
            old = ctrl.steps_bound(x)
            assert np.array_equal(has, old > 0) and has.any()
            x, u, old = x[has], u[has], old[has]
        assert ctrl is r or has.all()
        y = step(x, u, rng.uniform(-0.01, 0.01, x.shape))
        assert ctrl.domain[P.index_of(y)].all()
        assert ctrl is c or np.all(ctrl.steps_bound(y) < old)


def test_builders_refuse_what_they_cannot_read():
    W = BoxPartition(*PINWHEEL)
    small = Box([0, 0], [2.5, 3])
    with pytest.raises(ValueError, match="must be X"):
        build_box_abstraction(_image, small, U3, W)
    a = build_box_abstraction(_image, small, U3, W.split(np.arange(5)), cells_may_leave_X=True)
    assert np.array_equal(a.domain.hi, [2.5, 3])
    with pytest.raises(ValueError, match="must contain X"):
        build_abstraction(_step, Box([0, 0], [4, 3]), U3, W, _beta)
    for kw in ({"centred": True}, {"clip": True}):
        with pytest.raises(ValueError, match="counts per axis"):
            build_abstraction(_step, X2, U3, W, _beta, **kw)
    uneven = RectangularPartition([[0, 1, 3], [0, 1, 3]])
    with pytest.raises(ValueError, match="AdaptiveBoxPartition"):
        build_abstraction(_step, X2, U3, uneven, _beta, periodic=[0])
    with pytest.raises(ValueError, match="AdaptiveBoxPartition"):
        build_box_abstraction(_image, X2, U3, uneven, periodic=[0])
    U = AdaptiveBoxPartition(UnboundedGrid([[0, 3, np.inf], [0, 3]]))
    with pytest.raises(ValueError, match="bounded"):
        build_box_abstraction(_image, X2, U3, U)
    # cells that leave a hole: a successor in it would be lost
    hole = Foreign(W)
    hole.cell_boxes = lambda q: tuple(c[np.asarray(q)] for c in map(np.array, PINWHEEL))
    hole.n_cells = 4
    with pytest.raises(ValueError, match="do not fill"):
        build_box_abstraction(_image, X2, U3, hole)
    with pytest.raises(ValueError, match="no index boxes"):
        a.pair_boxes([0], [0])


def test_a_corner_with_small_cells():
    """The example of the plan: a space of 10 x 10 x 10 with cells of size 1, where one corner
    needs cells of size 0.1. Grid lines give 6859 cells, splitting the corner 1999."""
    lines = np.concatenate([np.linspace(0, 1, 11), np.arange(2, 11)])
    G = RectangularPartition([lines] * 3)
    coarse = RectangularPartition.uniform([0] * 3, [10] * 3, 10)
    lo, hi = coarse.cell_boxes(np.arange(1000))
    fine_lo, fine_hi = RectangularPartition([lines[:11]] * 3).grid_bounds()
    P = BoxPartition(
        np.vstack([fine_lo.reshape(-1, 3), lo[1:]]), np.vstack([fine_hi.reshape(-1, 3), hi[1:]])
    )
    assert (G.n_cells, P.n_cells) == (6859, 1999)

    def image(lo, hi, u):  # contracts to the corner
        return 0.4 * lo, 0.4 * hi + 0.02

    X, U = Box([0] * 3, [10] * 3), [[0.0]]
    a, b = (build_box_abstraction(image, X, U, C) for C in (P, G))
    goal = [0.2] * 3
    reach = [ddma.reach_avoid(m, m.cells_inside([0] * 3, goal)) for m in (a, b)]
    assert reach[0].domain.all() and reach[1].domain.all()
    assert a.n_transitions() < b.n_transitions() / 3


def test_tiny_cells_next_to_large_ones_on_an_angle():
    """A box that ends on the border of the period also meets the cell on its other side,
    also when the tolerance of the smallest cell is below one rounding error."""
    for lo, hi, cut, eps in ((0.0, 1.0, 0.5, 2.0**-26), (-180.0, 180.0, 0.0, 1e-5)):
        P = AdaptiveBoxPartition(RectangularPartition([[lo, cut, cut + eps, hi]]))
        far = 100 * (hi - lo)
        for a, b in (((cut + hi) / 2, hi), (lo, (lo + cut) / 2), (hi, hi)):
            for off in (0.0, far):
                m = build_box_abstraction(
                    lambda c, d, u, a=a + off, b=b + off: (np.full_like(c, a), np.full_like(d, b)),
                    Box([lo], [hi]),
                    [[0.0]],
                    P,
                    periodic=[0],
                )
                assert {0, 2} <= set(m.successor_cells(0, 0).tolist())


def test_grid_with_widths_that_drift_uses_its_own_edges():
    """Widths that differ by a relative 9e-10: their sum is off by thousands of tolerances."""
    e = np.concatenate([[0.0, 1.0], 1 + np.cumsum(np.full(999, 1 + 9e-10))])
    G, y = RectangularPartition([e]), e[800] - 3e-7
    X, one = Box([0.0], [e[-1]]), [[0.0]]
    a = build_abstraction(lambda x, u, w: np.full_like(x, y), X, one, G, lambda r, u: 0 * r)
    assert a.successor_cells(0, 0).tolist() == [799] == G.index_of([[y]]).tolist()
    for build in (
        lambda: build_abstraction(lambda x, u, w: x, X, one, G, lambda r, u: r, periodic=[0]),
        lambda: build_box_abstraction(lambda c, d, u: (c, d), X, one, G, periodic=[0]),
    ):
        with pytest.raises(ValueError, match="AdaptiveBoxPartition"):
            build()


def test_an_overlap_does_not_hide_a_hole():
    hole = Foreign(BoxPartition([[0], [1], [2]], [[1], [2], [3]]))
    hole.cell_boxes = lambda q: (
        np.array([[0.0], [0], [2]])[q],
        np.array([[1.0], [1], [3]])[q],
    )
    with pytest.raises(ValueError, match="do not fill"):
        build_box_abstraction(lambda c, d, u: (c, d), Box([0], [3]), [[0.0]], hole)


def test_stored_winning_set_on_free_cells():
    from types import SimpleNamespace

    from ddma.comparison import codecs

    P = BoxPartition(*PINWHEEL).split(np.arange(5)).split([0, 3])
    a = build_box_abstraction(
        lambda c, d, u: _image(0.75 + 0.5 * c, 0.75 + 0.5 * d, u), X2, U3[:2], P
    )
    c = ddma.safety(a, a.cells_inside([0, 0], [2.6, 2.6]))
    codec = codecs()["grid_cells"]
    arrays, meta = codec.encode(SimpleNamespace(controller=c), "full")
    assert arrays["succ_ptr"][-1] == a.n_transitions()
    back = codec.decode(arrays, meta)
    x = np.random.default_rng(0).uniform(-0.2, 3.2, (500, 2))
    want = np.zeros(500, bool)
    q = a.cell_of(x)
    want[q >= 0] = c.domain[q[q >= 0]]
    assert want.any() and not want.all()
    assert np.array_equal(back.contains(x), want)
    for y in x[want][:20]:
        assert np.array_equal(back.safe_input(y), c.inputs_at(y[None])[0][0])


# ------------------------------------------------------- other builders on the same cells
class _Oracle:
    name, sources = "test", ()

    def box_image(self, lo, hi, u):
        return _image(lo, hi, u)

    def set_image(self, lo, hi, u):
        ylo, yhi = _image(lo, hi, u)
        return ylo, yhi, [[Box(p, q)] for p, q in zip(ylo, yhi)]

    def assumption(self):
        return core.Assumption("test", "given")


class _HalfBox:
    """The part of a box below its middle on the first axis (it meets boxes exactly)."""

    def __init__(self, lo, hi):
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.hi[0] = 0.5 * (lo[0] + hi[0])

    def meets_boxes(self, lo, hi):
        return np.all((lo <= self.hi) & (hi >= self.lo), axis=1)


def test_oracles_measurements_and_durations_take_free_cells():
    G = RectangularPartition.uniform([0, 0], [3, 3], [9, 12])
    P = AdaptiveBoxPartition(G)
    oracle = _Oracle()
    oracle.set_image = lambda lo, hi, u: (
        *_image(lo, hi, u),
        [[_HalfBox(p, q)] for p, q in zip(*_image(lo, hi, u))],
    )
    for sets in (False, True):
        a, b = (build_oracle_abstraction(oracle, X2, U3, C, use_sets=sets) for C in (P, G))
        assert _pairs(a) == _pairs(b)
    m = BoxMeasurement(2, 0.1)
    R = RectangularPartition.uniform([-0.1, -0.1], [3.1, 3.1], [16, 16])
    a, b = (
        build_measured_abstraction(_Oracle(), m, X2, U3, C) for C in (AdaptiveBoxPartition(R), R)
    )
    assert a.enabled.any() and _pairs(a) == _pairs(b)
    parts = [[build_box_abstraction(_image, X2, U3[:k], C) for k in (2, 3)] for C in (P, G)]
    a, b = (stack_durations(p, [1.0, 2.0]) for p in parts)
    assert a.first is None and _pairs(a) == _pairs(b)
    with pytest.raises(ValueError, match="same grid"):
        stack_durations([parts[0][0], parts[1][1]], [1.0, 2.0])
    other = build_box_abstraction(_image, X2, U3[:2], _as_free(G)[1])
    with pytest.raises(ValueError, match="same grid"):
        stack_durations([parts[0][0], other], [1.0, 2.0])


def test_monotone_model_from_data_on_free_cells():
    """The minimal simulating map (Makdesi, Girard, Fribourg 2024) bounds any box, so it needs
    no grid either: finite model from data on a pinwheel with cut cells."""
    rng = np.random.default_rng(0)
    M = np.array([[0.7, 0.2], [0.1, 0.6]])

    def f(x, u):
        return x @ M.T + u * 0.2 + 0.3

    x, u = rng.uniform(0, 3, (3000, 2)), rng.uniform(-1, 1, (3000, 1))
    w = rng.uniform(-0.02, 0.02, x.shape)
    msm = ddma.MinimalSimulatingMap(np.hstack([x, u]), f(x, u) + w, -0.02, 0.02)

    def image(lo, hi, u):
        return msm.box_bounds(np.hstack([lo, u]), np.hstack([hi, u]))

    P = BoxPartition(*PINWHEEL).split(np.arange(5)).split(np.arange(20))
    a = build_box_abstraction(image, X2, [[-0.5], [0.5]], P)
    c = ddma.safety(a, np.ones(P.n_cells, bool))
    assert c.domain.any()
    lo, hi = P.cell_boxes(np.flatnonzero(c.domain))
    x = rng.uniform(lo, hi)
    for _ in range(10):
        q = P.index_of(x)
        v, has = c.inputs_at(x)
        assert has.all()
        x = f(x, v) + rng.uniform(-0.02, 0.02, x.shape)
        for i, r in enumerate(P.index_of(x)):
            assert r in a.successor_cells(q[i], int(v[i, 0] > 0))


# ---------------------------------------------------------------------- hybrid systems
def test_heater_on_free_cells():
    for order in ("jump_first", "flow_first"):
        S, flows, G = heater(order)
        ref = core.build_hybrid_abstraction(S, G, flows=flows)
        P = AdaptiveBoxPartition(G)
        got = core.build_hybrid_abstraction(S, [P, G], flows=flows)
        assert np.array_equal(got.reason, ref.reason)
        for x, y in zip(got.transitions.rows(), ref.transitions.rows()):
            assert np.array_equal(x, y)
        # finer temperatures near the lower limit only, and a cut timer cell without end
        Q = P.split(P.index_of([[18.5, 0.5], [18.5, 1.5], [18.5, 9]]), axes=[0])
        Q = Q.split(Q.index_of([[21.5, 9]]), axes=[1], at=[4.0])
        fine = core.build_hybrid_abstraction(S, [Q, G], flows=flows)
        assert fine.n_states == 24 + 4
        _check_random(fine, 600)
        assert ddma.safety(fine, np.ones(fine.n_states, bool)).domain.any()
        assert fine.as_abstraction().to_dict()["relation"]["witness"]["shapes"] == [[16], [4, 3]]
    with pytest.raises(TypeError, match="must be boxes"):
        core.build_hybrid_abstraction(S, ddma.FinitePointPartition([[0.0, 0.0]]), flows=flows)


def test_several_jumps_in_one_step_on_free_cells():
    """The cells of a grid give the grid's model; on cells of different sizes all runs of
    random systems with up to four jumps per step end in the named successors."""
    rng = np.random.default_rng(8)
    built = several = ends = 0
    for k in range(120):
        S, G, flows = random_case(rng)
        P = AdaptiveBoxPartition(G)
        for _ in range(5):  # cells of 1/2 are cut to 1/4, where the runs are tried
            q = rng.integers(P.n_cells)
            wide = np.flatnonzero(np.diff(P.cell_boxes([q]), axis=0)[0, 0] > 0.3)
            if wide.size:
                P = P.split(q, axes=[int(rng.choice(wide))])
        models = []
        for X in (G, _as_free(G, k)[1], P):
            try:
                A = core.build_hybrid_abstraction(S, X, flows=flows, inside="tubes")
            except ValueError as err:
                assert "one too many" in str(err)
                A = None
            models.append(A)
        ref, listed, free = models
        assert (ref is None) == (listed is None)
        if ref is not None:
            at = [listed.cell_of(q)[:2] for q in range(listed.n_states)]
            same = np.array([ref.state_of(m, lo + 1e-6) for m, lo in at])  # state of the grid
            on = listed.transitions.enabled_mask
            assert np.array_equal(on, ref.transitions.enabled_mask[same])
            for q, p in np.argwhere(on)[::3]:
                got = np.sort(same[listed.transitions.successors(q, p)])
                assert np.array_equal(got, np.sort(ref.transitions.successors(same[q], p)))
        if free is not None:
            ends += check_all_runs(free, rng, 30)
            built += 1
            several += S.rule.max_jumps > 1
    assert built > 40 and several > 25 and ends > 1000


# ------------------------------------------------------------ small cells where needed
TAU = 0.25


def _car(lo, hi, u):
    """Position and speed, x1' = x2, x2' = u + w: the exact box image."""
    M, N, w = np.array([[1, TAU], [0, 1]]), np.array([TAU**2 / 2, TAU]), np.array([0, 0.01])
    return lo @ M.T + u * N - w, hi @ M.T + u * N + w


def _solve_car(P):
    a = build_box_abstraction(_car, Box([-1, -1], [1, 1]), np.linspace(-1, 1, 5)[:, None], P)
    safe = np.ones(P.n_cells, bool)
    T = core.as_finite(a)
    ans, _ = core.answer_finite(
        T, P, "safety", relation=a.relation, guarantee=a.guarantee, safe=safe
    )
    return ans, a


def test_small_cells_only_where_the_goal_needs_them():
    """A car that must stay within [-1, 1] in position and speed (numbers of the guide
    page on families)."""
    uniform = RectangularPartition.uniform([-1, -1], [1, 1], [128, 128])
    full, a = _solve_car(uniform)
    start = AdaptiveBoxPartition(RectangularPartition.uniform([-1, -1], [1, 1], [16, 16]))
    every = core.refine_until_decided(start, _solve_car, max_rounds=4)
    near = core.refine_until_decided(start, _solve_car, max_rounds=4, split=core.split_near_decided)

    def area(ans, P):
        size = np.prod(np.subtract(*P.cell_boxes(np.arange(P.n_cells))[::-1]), axis=1)
        return size[ans.on(P) == core.YES].sum()

    assert (uniform.n_cells, a.n_transitions()) == (16384, 526602)
    assert (every.partition.n_cells, every.results[-1].n_transitions()) == (2362, 45998)
    assert (near.partition.n_cells, near.results[-1].n_transitions()) == (646, 14694)
    # the same proven set as on the full grid, cell by cell
    assert np.array_equal(every.answers.on(uniform), full.on(uniform))
    assert np.isclose(area(full, uniform), 3.6138, atol=1e-4)
    assert np.isclose(area(near.answers, near.partition), 3.5776, atol=1e-4)
    won = near.answers.on(uniform) == core.YES
    assert not np.any(won & (full.on(uniform) != core.YES))
    # every proven state of the last round has a controller that keeps it safe
    abst = every.results[-1]
    ctrl = ddma.safety(abst, np.ones(abst.n_states, bool))
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (2000, 2))
    x = x[ctrl.domain[abst.cell_of(x)]]
    for _ in range(30):
        u, has = ctrl.inputs_at(x)
        assert has.all()
        x = _car(x, x, u)[0] + [0, 0.01] + rng.uniform(-0.01, 0.01, x.shape) * [0, 1]


def test_split_near_decided():
    P = AdaptiveBoxPartition(RectangularPartition.uniform([0], [4], 4))
    und = np.array([False, True, True, True])
    assert core.split_near_decided(P, und).n_cells == 5
    assert core.split_near_decided(P, [1, 2, 3]).same_as(P.split(1))
    assert core.split_near_decided(P, np.ones(4, bool)).n_cells == 8  # nothing decided yet
