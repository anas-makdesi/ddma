"""Partitions at several resolutions (roadmap M3.2): AdaptiveBoxPartition, cell_overlaps,
refinement_map and PartitionHierarchy, each against brute force on the definitions."""

import numpy as np
import pytest

from ddma import AdaptiveBoxPartition, PartitionHierarchy, RectangularPartition
from ddma.core import (
    Box,
    BoxCells,
    CellMembership,
    Partition,
    cell_overlaps,
    has,
    refinement_map,
)


def _in_cell(P, x):
    """Brute force: per point, the cells whose half-open box (closed at the top) contains it."""
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    top = np.asarray(P.hi)
    x = np.atleast_2d(x)[:, None, :]
    upper = (x < hi) | ((hi >= top) & (x <= hi))
    return np.all((lo <= x) & upper, axis=-1)


def _random_adaptive(rng, n=2, n_splits=12, root_cells=2):
    P = AdaptiveBoxPartition(RectangularPartition.uniform(np.zeros(n), np.ones(n), root_cells))
    for _ in range(n_splits):
        q = rng.integers(P.n_cells)
        lo, hi = P.cell_boxes([q])
        ax = rng.choice(n, size=rng.integers(1, n + 1), replace=False)
        at = lo[0, ax] + rng.uniform(0.2, 0.8, ax.size) * (hi[0, ax] - lo[0, ax])
        P = P.split(q, axes=ax, at=at)
    return P


def _points(rng, P, k=400):
    """Random points plus points on cell corners and edges (the boundary cases)."""
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    corners = np.concatenate([lo, hi, 0.5 * (lo + hi)])
    mixed = np.where(rng.random(lo.shape) < 0.5, lo, hi)
    return np.concatenate([rng.uniform(P.lo, P.hi, (k, P.ndim)), corners, mixed])


# ----------------------------------------------------------------------- adaptive partition
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("n", [1, 2, 3])
def test_adaptive_is_a_partition(seed, n):
    rng = np.random.default_rng(seed)
    P = _random_adaptive(rng, n=n)
    assert isinstance(P, Partition) and has(P, BoxCells)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    assert np.isclose(np.prod(hi - lo, axis=1).sum(), 1.0)  # cells tile the box
    x = _points(rng, P)
    inside = _in_cell(P, x)
    assert np.all(inside.sum(axis=1) == 1)  # every point in exactly one cell
    assert np.array_equal(P.index_of(x), np.argmax(inside, axis=1))
    with pytest.raises(ValueError):
        P.index_of(np.full((1, n), 1.5))


@pytest.mark.parametrize("seed", range(5))
def test_adaptive_cells_meeting_is_exact(seed):
    rng = np.random.default_rng(seed)
    P = _random_adaptive(rng, n=2, n_splits=15)
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    edges = np.unique(np.concatenate([lo, hi]))
    for _ in range(60):
        a = rng.choice(edges, 2) if rng.random() < 0.5 else rng.uniform(-0.2, 1.0, 2)
        b = a + rng.uniform(0, 0.6, 2)
        got = P.cells_meeting(Box(a, b))
        a2, b2 = np.maximum(a, P.lo), np.minimum(b, P.hi)
        if np.any(a2 > b2):
            assert got.size == 0
            continue
        upper = (a2 < hi) | ((hi >= P.hi) & (a2 <= hi))
        want = np.flatnonzero(np.all((lo <= b2) & upper, axis=1))
        assert np.array_equal(got, want)


def test_dyadic_splits_reproduce_the_uniform_grid():
    G = RectangularPartition.uniform([0, 0], [2, 1], [4, 2])
    P = AdaptiveBoxPartition.from_box([0, 0], [2, 1]).split(0)  # 2 x 2 cells
    assert P.split(np.arange(P.n_cells)).n_cells == 16  # every cell into 2^2
    Q = AdaptiveBoxPartition.from_box([0, 0], [2, 1]).split(0, axes=[0]).split([0, 1], axes=[0])
    Q = Q.split(np.arange(4), axes=[1])
    assert Q.n_cells == G.n_cells
    rng = np.random.default_rng(0)
    x = _points(rng, G)
    m = refinement_map(Q, G)  # same cells: a bijection
    assert np.array_equal(np.sort(m), np.arange(G.n_cells))
    assert np.array_equal(m[Q.index_of(x)], G.index_of(x))
    for _ in range(30):
        a = rng.uniform(-0.1, 2.0, 2)
        b = a + rng.uniform(0, 1, 2)
        assert np.array_equal(np.sort(m[Q.cells_meeting(Box(a, b))]), G.cells_meeting(Box(a, b)))


def test_split_validation_and_numbering():
    P = AdaptiveBoxPartition.from_box([0.0], [1.0]).split(0, at=[0.25])
    assert np.array_equal(P.cell_boxes([0, 1])[0].ravel(), [0.0, 0.25])
    P2 = P.split(0, at=[0.1])  # the new cells take the place of cell 0
    assert np.allclose(P2.cell_boxes(np.arange(3))[0].ravel(), [0.0, 0.1, 0.25])
    assert np.array_equal(P2.depth([0, 1, 2]), [2, 2, 1])
    assert np.array_equal(P2.root_of([0, 1, 2]), [0, 0, 0])
    for q, bad in ((2, 0.25), (1, 0.1), (1, 0.25), (0, np.nan)):  # on or outside the cell
        with pytest.raises(ValueError):
            P2.split(q, at=[bad])
    with pytest.raises(ValueError):
        P.split(0, axes=[1])
    with pytest.raises(ValueError):
        P.split(5)
    # the caller's order is kept; repeated, negative and mask inputs
    P3 = P2.split([2, 0], at=[[0.9], [0.05]])
    assert np.allclose(P3.cell_boxes(np.arange(5))[0].ravel(), [0.0, 0.05, 0.1, 0.25, 0.9])
    assert np.array_equal(P2.depth([2, 0]), [1, 2])
    assert np.array_equal(P2.depth(np.array([False, False, True])), [1])
    with pytest.raises(ValueError):
        P2.split([1, 1])
    with pytest.raises(ValueError):
        P2.depth(-1)
    assert np.array_equal(P2.cell_boxes(np.array([True, False, False]))[0], [[0.0]])
    assert P.same_as(AdaptiveBoxPartition.from_box([0.0], [1.0]).split(0, at=[0.25]))
    assert not P.same_as(P2)
    d = P2.to_dict()
    assert d["type"] == "adaptive_box_partition" and len(d["cell_lo"]) == 3


def test_cell_membership_takes_an_adaptive_partition():
    P = AdaptiveBoxPartition.from_box([0, 0], [1, 1]).split(0).split(3)
    R = CellMembership(P)
    x = np.array([[0.9, 0.9], [0.1, 0.1], [0.6, 0.6]])
    q = R.abstract_state(x)
    for xi, qi in zip(x, q):
        assert P.cell(qi).contains(xi)
        assert R.contains(xi, qi)
    assert not R.contains([2.0, 0.0], 0)


# ----------------------------------------------------------------------- relations
def _overlap_brute(A, B):
    a_lo, a_hi = A.cell_boxes(np.arange(A.n_cells))
    b_lo, b_hi = B.cell_boxes(np.arange(B.n_cells))
    lo = np.maximum(a_lo[:, None, :], b_lo[None, :, :])
    hi = np.minimum(a_hi[:, None, :], b_hi[None, :, :])
    return np.all(lo < hi, axis=-1)  # nondegenerate half-open boxes meet iff interiors do


@pytest.mark.parametrize("seed", range(4))
def test_cell_overlaps_against_brute_force(seed):
    rng = np.random.default_rng(seed)
    A = _random_adaptive(rng, n=2, n_splits=10)
    B = RectangularPartition([np.sort(np.r_[0, rng.uniform(0, 1, 3), 1]) for _ in range(2)])
    for X, Y in [(A, B), (B, A), (A, A), (B, B)]:
        ptr, idx = cell_overlaps(X, Y)
        M = np.zeros((X.n_cells, Y.n_cells), bool)
        for q in range(X.n_cells):
            M[q, idx[ptr[q] : ptr[q + 1]]] = True
        assert np.array_equal(M, _overlap_brute(X, Y))


def test_refinement_map():
    rng = np.random.default_rng(3)
    A = _random_adaptive(rng, n=2, n_splits=8, root_cells=3)
    B = A.split(np.arange(A.n_cells))
    m = refinement_map(B, A)
    lo, hi = B.cell_boxes(np.arange(B.n_cells))
    assert np.array_equal(m, A.index_of(0.5 * (lo + hi)))
    assert np.array_equal(refinement_map(A, A.root), A.root_of(np.arange(A.n_cells)))
    with pytest.raises(ValueError, match="not a refinement"):
        refinement_map(A, B)
    with pytest.raises(ValueError, match="different boxes"):
        refinement_map(
            RectangularPartition.uniform([0, 0], [1, 1], 2),
            RectangularPartition.uniform([0, 0], [2, 1], 1),
        )
    from ddma import FinitePointPartition

    with pytest.raises(TypeError):
        cell_overlaps(FinitePointPartition([[0.0], [1.0]]), RectangularPartition.uniform(0, 1, 2))


# ----------------------------------------------------------------------- hierarchy
def _under_over_brute(H, k, kp, cells):
    """Eqs. (13), (18) of Hsu et al. written out on the overlap matrix."""
    M = _overlap_brute(H.layers[k], H.layers[kp])  # rows layer k, cols layer kp
    S = np.zeros(H.layers[kp].n_cells, bool)
    S[cells] = True
    if k <= kp:
        r = np.flatnonzero(M[:, S].any(axis=1))
        return r, r
    under = np.flatnonzero(np.all(~M | S[None, :], axis=1))
    over = np.flatnonzero(M[:, S].any(axis=1))
    return under, over


def test_dyadic_hierarchy():
    H = PartitionHierarchy.dyadic([0, 0], [4, 2], 0.5, 3)
    assert H.n_layers == 3 and H.nested
    assert [L.shape for L in H.layers] == [(8, 4), (4, 2), (2, 1)]
    assert np.array_equal(H.scales, [1, 2, 4])
    # parent / children agree with point location
    G0, G1 = H.layers[0], H.layers[1]
    lo, hi = G0.cell_boxes(np.arange(G0.n_cells))
    assert np.array_equal(H.parent(0, np.arange(G0.n_cells)), G1.index_of(0.5 * (lo + hi)))
    for q in range(G1.n_cells):
        ch = H.children(1, q)
        assert ch.size == 4 and np.all(H.parent(0, ch) == q)
    with pytest.raises(ValueError):
        H.parent(2, 0)
    with pytest.raises(ValueError):
        H.parent(0, -1)
    ptr, idx = H.relation(0, 1)
    with pytest.raises(ValueError):
        idx[:] = 0  # the cache is read-only
    with pytest.raises(ValueError):
        H.children(0, 0)
    with pytest.raises(ValueError):
        PartitionHierarchy.dyadic([0, 0], [3, 2], 0.5, 3)  # 3 is not a multiple of 2


@pytest.mark.parametrize("seed", range(3))
def test_under_over_against_the_definitions(seed):
    rng = np.random.default_rng(seed)
    for H in (
        PartitionHierarchy.dyadic([0, 0], [2, 2], 0.25, 3),
        # layers that are not nested: the maps rest on the overlap relation alone
        PartitionHierarchy(
            [
                _random_adaptive(rng, n=2, n_splits=14),
                RectangularPartition.uniform([0, 0], [1, 1], 3),
                RectangularPartition.uniform([0, 0], [1, 1], 2),
            ]
        ),
    ):
        for k in range(H.n_layers):
            for kp in range(H.n_layers):
                cells = np.flatnonzero(rng.random(H.layers[kp].n_cells) < 0.6)
                u, o = _under_over_brute(H, k, kp, cells)
                assert np.array_equal(H.under(k, kp, cells), u)
                assert np.array_equal(H.over(k, kp, cells), o)
                mask = np.zeros(H.layers[kp].n_cells, bool)
                mask[cells] = True
                assert np.array_equal(H.under(k, kp, mask), u)
    # the non-nested hierarchy has no parent map
    assert not H.nested
    with pytest.raises(ValueError):
        H.parent(0, 0)


def test_under_and_over_bracket_the_set():
    """Coarsening: the union of Gamma-down cells lies in the union of the set, which lies in
    the union of Gamma-up cells (checked on random points)."""
    rng = np.random.default_rng(7)
    H = PartitionHierarchy.dyadic([0, 0], [1, 1], 1 / 8, 3)
    cells = np.flatnonzero(rng.random(H.layers[0].n_cells) < 0.7)
    x = rng.uniform(0, 1, (2000, 2))
    in_set = np.isin(H.layers[0].index_of(x), cells)
    for k in (1, 2):
        in_under = np.isin(H.layers[k].index_of(x), H.under(k, 0, cells))
        in_over = np.isin(H.layers[k].index_of(x), H.over(k, 0, cells))
        assert np.all(~in_under | in_set) and np.all(~in_set | in_over)
    # down to the finest layer and back up is exact on a nested hierarchy
    c2 = np.array([0, 3])
    assert np.array_equal(H.under(2, 0, H.under(0, 2, c2)), c2)


def test_hierarchy_validation():
    with pytest.raises(ValueError):
        PartitionHierarchy([])
    with pytest.raises(ValueError):
        PartitionHierarchy(
            [
                RectangularPartition.uniform([0, 0], [1, 1], 2),
                RectangularPartition.uniform([0, 0], [2, 1], 1),
            ]
        )
    with pytest.raises(ValueError, match="finest first"):
        PartitionHierarchy(
            [
                RectangularPartition.uniform([0, 0], [1, 1], 2),
                RectangularPartition.uniform([0, 0], [1, 1], 4),
            ]
        )
    H = PartitionHierarchy([RectangularPartition.uniform([0], [1], 4)])
    with pytest.raises(ValueError):
        H.under(0, 1, [0])


def test_cell_overlaps_with_partitions_of_different_boxes():
    """Cells of A outside B's box get empty rows; the grid fast path agrees with the loop."""
    A = AdaptiveBoxPartition(RectangularPartition.uniform([0, 0], [2, 1], [4, 2])).split(5)
    B = RectangularPartition.uniform([0.3, 0], [1, 1.5], [3, 5])
    for X, Y in [(A, B), (B, A), (A.root, B)]:
        ptr, idx = cell_overlaps(X, Y)
        M = np.zeros((X.n_cells, Y.n_cells), bool)
        for q in range(X.n_cells):
            M[q, idx[ptr[q] : ptr[q + 1]]] = True
        assert np.array_equal(M, _meet_brute(X, Y))
    assert np.any(np.diff(cell_overlaps(A, B)[0]) == 0)
    # a cell of A starting at x = 1 meets the cells of B closed at B's top x = 1
    ptr, idx = cell_overlaps(A, B)
    q = A.index_of([[1.2, 0.1]])[0]
    assert B.index_of([[1.0, 0.1]])[0] in idx[ptr[q] : ptr[q + 1]]


def _meet_brute(A, B):
    """Per axis: the intervals [a, b) (closed at the partition's top) share a point."""
    a_lo, a_hi = A.cell_boxes(np.arange(A.n_cells))
    b_lo, b_hi = B.cell_boxes(np.arange(B.n_cells))
    a_cl = (a_hi >= np.asarray(A.hi))[:, None, :]
    b_cl = (b_hi >= np.asarray(B.hi))[None, :, :]
    lo = np.maximum(a_lo[:, None, :], b_lo[None, :, :])
    hi = np.minimum(a_hi[:, None, :], b_hi[None, :, :])
    # the common upper end belongs to both only if each interval that ends there is closed
    end_in_a = (a_hi[:, None, :] > hi) | a_cl
    end_in_b = (b_hi[None, :, :] > hi) | b_cl
    return np.all((lo < hi) | ((lo == hi) & end_in_a & end_in_b), axis=-1)
