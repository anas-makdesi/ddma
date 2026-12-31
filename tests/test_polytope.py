"""Polytopes in the core (roadmap M3.1b): exact cases, identities of the operations, and
comparisons with linear programs and brute-force point tests.

Identities used (each elementary or from belta2017formal, App. A): the support function of a
Minkowski sum is the sum of the support functions; the support function of a zonotope is
d'c + sum |d'g_i|; a point is in the pre-image iff its image is in the set; the vertices of a
hull are among the points; (X - W) + W lies in X.
"""

from __future__ import annotations

import math
import pickle

import numpy as np
import pytest

from ddma.core import (
    Box,
    BoxBounded,
    Euclidean,
    MeetsBoxes,
    Polytope,
    Sampleable,
    SupportFunction,
    Zonotope,
    as_polytope,
    capabilities,
    has,
)

scipy = pytest.importorskip("scipy")


def random_polytope(rng, n, m=8):
    """Hull of m random points (full-dimensional with probability 1)."""
    return Polytope.from_vertices(rng.normal(size=(m, n)))


def same_set(P, Q):
    return P.contains_set(Q) and Q.contains_set(P)


# ------------------------------------------------------------------ representations


def test_triangle_both_representations():
    P = Polytope.from_vertices([[0, 0], [1, 0], [0, 1], [0.2, 0.2]])
    assert P.vertices().shape == (3, 2)  # interior point dropped
    assert P.contains([0.25, 0.25]) and not P.contains([0.6, 0.6])
    Q = Polytope(P.H, P.k)  # H-representation only: vertices recomputed
    V = Q.vertices()
    assert sorted(map(tuple, np.round(V, 12) + 0.0)) == [(0, 0), (0, 1), (1, 0)]
    assert Q.volume() == pytest.approx(0.5)
    c, r = Q.chebyshev_ball()
    assert r == pytest.approx(1 / (2 + np.sqrt(2)))
    assert np.allclose(c, r)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_round_trip_v_to_h_to_v(n):
    rng = np.random.default_rng(n)
    P = random_polytope(rng, n)
    Q = Polytope(P.H, P.k)
    assert same_set(P, Q)
    Vp = np.unique(np.round(P.vertices(), 8), axis=0)
    Vq = np.unique(np.round(Q.vertices(), 8), axis=0)
    assert np.allclose(Vp, Vq)
    assert Q.volume() == pytest.approx(
        scipy.spatial.ConvexHull(P.vertices()).volume if n > 1 else np.ptp(P.vertices())
    )


def test_lower_dimensional_sets():
    seg = Polytope.from_vertices([[0, 0, 0], [1, 1, 1], [0.5, 0.5, 0.5]])
    assert seg.H_eq.shape == (2, 3)
    assert seg.contains([0.3, 0.3, 0.3]) and not seg.contains([0.3, 0.3, 0.4])
    assert seg.vertices().shape == (2, 3)
    assert seg.volume() == 0.0
    assert seg.chebyshev_ball()[1] == 0.0
    # implicit equality: x3 <= 0 and -x3 <= 0 given as inequalities
    sq = Polytope(np.vstack([np.eye(3), -np.eye(3)]), [1, 1, 0, 0, 0, 0])
    V = np.unique(np.round(sq.vertices(), 12) + 0.0, axis=0)
    assert V.tolist() == [[0, 0, 0], [0, 1, 0], [1, 0, 0], [1, 1, 0]]
    point = Polytope.from_vertices([[1.0, 2.0]])
    assert point.contains([1, 2]) and not point.contains([1, 2.1])
    assert point.vertices().tolist() == [[1.0, 2.0]]


def test_unbounded_polyhedron():
    half = Polytope([[1.0, 0.0]], [1.0])
    assert not half.is_empty() and not half.is_bounded()
    b = half.box_hull()
    assert b.hi[0] == 1 and np.isinf(b.lo[0]) and np.all(np.isinf([b.lo[1], b.hi[1]]))
    assert np.isinf(half.support([[0, 1]])[0])
    with pytest.raises(ValueError, match="bounded"):
        half.vertices()
    with pytest.raises(ValueError, match="bounded"):
        half.minkowski_sum(Box([0, 0], [1, 1]))
    rot = half.affine_image([[0, -1], [1, 0]])  # invertible: exact on unbounded sets
    assert rot.contains([0, 0.9]) and not rot.contains([0, 1.1])
    assert Sampleable not in capabilities(half) and BoxBounded in capabilities(half)
    assert Polytope.full(2).contains([1e9, -1e9])
    assert Polytope.from_box(Box([0, -np.inf], [1, np.inf])).n_rows == 2


def test_empty_set():
    E = Polytope.from_box(Box([0, 0], [1, 1])).intersection(Box([2, 2], [3, 3]))
    assert E.is_empty() and Polytope.empty(3).is_empty()
    assert np.all(E.support(np.eye(2)) == -np.inf)
    assert E.vertices().shape == (0, 2)
    assert not E.meets_boxes([[0, 0]], [[5, 5]])[0]
    assert Polytope.from_box(Box([0, 0], [1, 1])).contains_set(E)
    with pytest.raises(ValueError):
        E.box_hull()
    assert BoxBounded not in capabilities(E) and Euclidean in capabilities(E)


def test_minimal_and_facets():
    sq = Polytope.from_box(Box([0, 0], [1, 1]))
    red = Polytope(np.vstack([sq.H, [[1, 1]], sq.H]), np.concatenate([sq.k, [5], sq.k]))
    m = red.minimal()
    assert m.n_rows == 4 and same_set(m, sq)
    F = sq.facets()
    assert len(F) == 4 and all(V.shape == (2, 2) for _, _, V in F)
    for h, k, V in F:
        assert np.allclose(V @ h, k)


# ------------------------------------------------------------------ conversions


@pytest.mark.parametrize("n,p", [(1, 2), (2, 3), (3, 4)])
def test_zonotope_and_box_conversion_exact(n, p):
    rng = np.random.default_rng(10 * n + p)
    Z = Zonotope(rng.normal(size=n), rng.normal(size=(n, p)))
    P = as_polytope(Z)
    D = rng.normal(size=(20, n))
    assert np.allclose(P.support(D), Z.support(D))
    B = Box(-rng.random(n), rng.random(n))
    assert np.allclose(as_polytope(B).support(D), B.support(D))
    assert np.allclose(B.support(D), [max(d @ v for v in P_box_vertices(B)) for d in D])


def P_box_vertices(B):
    import itertools

    return [np.array(v) for v in itertools.product(*zip(B.lo, B.hi))]


def test_as_polytope_refuses_inexact():
    from ddma.core import FiniteSet

    with pytest.raises(TypeError):
        as_polytope(FiniteSet([[0.0, 0.0], [1.0, 1.0]]))


# ------------------------------------------------------------------ operations


@pytest.mark.parametrize("n", [2, 3])
def test_affine_image_and_preimage(n):
    rng = np.random.default_rng(n)
    P = random_polytope(rng, n)
    A, b = rng.normal(size=(n, n)), rng.normal(size=n)
    img = P.affine_image(A, b)  # invertible: H-rep route
    img_v = Polytope.from_vertices(P.vertices() @ A.T + b)  # (A.4) route
    assert same_set(img, img_v)
    pts = P.sample(rng, 200)
    assert np.all(img.contains(pts @ A.T + b))
    pre = img.affine_preimage(A, b)
    assert same_set(pre, P)
    # pre-image of a non-square map: x in pre iff A x + b in P
    A2 = rng.normal(size=(n, n + 1))
    pre2 = P.affine_preimage(A2, b)
    X = rng.normal(size=(500, n + 1))
    assert np.array_equal(pre2.contains(X, tol=0), P.contains(X @ A2.T + b, tol=0))
    # singular map to R^1, and a projection
    line = P.affine_image(np.ones((1, n)))
    V = P.vertices()
    assert np.allclose(line.box_hull().lo, V.sum(1).min()) and np.allclose(
        line.box_hull().hi, V.sum(1).max()
    )
    proj = P.projection([0])
    assert np.allclose(
        [proj.box_hull().lo[0], proj.box_hull().hi[0]], [V[:, 0].min(), V[:, 0].max()]
    )


@pytest.mark.parametrize("n", [2, 3])
def test_minkowski_sum_support_is_additive(n):
    rng = np.random.default_rng(20 + n)
    P, Q = random_polytope(rng, n, 6), random_polytope(rng, n, 5)
    S = P.minkowski_sum(Q)
    D = rng.normal(size=(30, n))
    assert np.allclose(S.support(D), P.support(D) + Q.support(D))
    Z = Zonotope(np.zeros(n), rng.normal(size=(n, 2)))
    assert np.allclose(P.minkowski_sum(Z).support(D), P.support(D) + Z.support(D))
    # belta2017formal Def. A.8: X (-) Y = X + (-Y)
    M = P.minkowski_sum(Q.reflect())
    assert np.allclose(M.support(D), P.support(D) + Q.support(-D))
    assert same_set(P.minkowski_sum(np.ones(n)), P.translate(np.ones(n)))


def test_pontryagin_difference():
    X = Polytope.from_box(Box([0, 0], [2, 2]))
    W = Box([-0.5, -0.5], [0.5, 0.5])
    D = X.pontryagin_difference(W)
    assert same_set(D, Polytope.from_box(Box([0.5, 0.5], [1.5, 1.5])))
    rng = np.random.default_rng(3)
    P = random_polytope(rng, 3, 10)
    Wz = Zonotope(np.zeros(3), 0.05 * rng.normal(size=(3, 2)))
    R = P.pontryagin_difference(Wz)
    assert not R.is_empty()
    assert P.contains_set(R.minkowski_sum(Wz))
    # too large a disturbance leaves nothing
    assert X.pontryagin_difference(Box([-2, -2], [2, 2])).is_empty()
    # equality rows: a segment minus a disturbance across it is empty, along it is shorter
    seg = Polytope.from_vertices([[0, 0], [2, 0]])
    assert seg.pontryagin_difference(Box([0, -0.1], [0, 0.1])).is_empty()
    short = seg.pontryagin_difference(Box([-0.5, 0], [0.5, 0]))
    assert same_set(short, Polytope.from_vertices([[0.5, 0], [1.5, 0]]))


def test_contains_set():
    P = Polytope.from_vertices([[0, 0], [1, 0], [0, 1]])
    assert P.contains_set(Box([0.1, 0.1], [0.2, 0.2]))
    assert not P.contains_set(Box([0.1, 0.1], [0.6, 0.6]))
    assert P.contains_set(Zonotope([0.2, 0.2], [[0.1], [0.1]]))
    assert not P.contains_set(Polytope.full(2))


@pytest.mark.parametrize("n", [2, 3])
def test_difference_pieces(n):
    rng = np.random.default_rng(40 + n)
    P, Q = random_polytope(rng, n, 9), random_polytope(rng, n, 7).translate(0.3 * np.ones(n))
    pieces = P.difference(Q)
    X = P.box_hull().sample(rng, 4000)
    inside = P.contains(X, tol=0) & ~Q.contains(X, tol=0)
    covered = np.zeros(len(X), bool)
    for R in pieces:
        assert P.contains_set(R)
        covered |= R.contains(X, tol=1e-9)
        # a piece meets Q only on its boundary: their intersection has no interior
        meet = R.intersection(Q)
        assert meet.is_empty() or meet.chebyshev_ball()[1] < 1e-7
    assert np.all(covered[inside])
    assert P.difference(P.minkowski_sum(Box(-np.ones(n), np.ones(n)))) == []
    sq = Polytope.from_box(Box([0, 0], [2, 2]))
    hole = sq.difference(Box([0.5, 0.5], [1.0, 1.0]))
    assert sum(R.volume() for R in hole) == pytest.approx(4 - 0.25)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_meets_boxes_matches_linear_programming(n):
    rng = np.random.default_rng(60 + n)
    P = random_polytope(rng, n, 2 + 3 * n)
    lo = rng.normal(size=(150, n)) * 1.5
    hi = lo + rng.random((150, n)) * 0.7
    got = P.meets_boxes(lo, hi)
    want = [not P.intersection(Box(a, b)).is_empty() for a, b in zip(lo, hi)]
    assert got.tolist() == want
    assert has(P, MeetsBoxes) and has(P, SupportFunction)
    assert P.meets_boxes([[-np.inf] * n], [[np.inf] * n])[0]


def test_records():
    P = Polytope.from_vertices([[0, 0], [1, 0], [0, 1]]).intersection(Polytope([[1, 1]], [0.8]))
    Q = Polytope.from_dict(P.to_dict())
    assert Q == P and same_set(P, Q)
    R = pickle.loads(pickle.dumps(P))
    assert R == P and not R.H.flags.writeable
    with pytest.raises(ValueError):
        Polytope([[1.0, 0.0]], [np.inf])
    with pytest.raises(ValueError):
        Polytope(np.ones((2, 2)), [1.0])
    assert repr(P).startswith("Polytope(dim=2")


def test_box_support_function():
    B = Box([0, -1], [1, np.inf])
    assert B.support([[1, 1], [-1, -1], [1, 0], [0, 0]]).tolist() == [np.inf, 1.0, 1.0, 0.0]
    assert has(B, SupportFunction) and has(Zonotope([0.0], [[1.0]]), SupportFunction)


# ------------------------------------------------------------------ review findings (PR 120)


@pytest.mark.parametrize(
    "H,k,ends",
    [
        ([[1, 0, 0], [-1, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], [0, 0, 0, 1, 1], [-1, 1]),
        ([[1, 0, 0], [0, 1, 0], [-1, -1, 0], [0, 0, 1], [0, 0, -1]], [0, 0, 0, 1, 0], [0, 1]),
    ],
)
def test_hidden_equalities_found_in_stages(H, k, ends):
    P = Polytope(H, k)
    V = P.vertices()
    assert np.allclose(np.sort(V[:, 2]), ends) and np.allclose(V[:, :2], 0)
    assert P.volume() == 0.0


def test_difference_of_a_set_with_itself_is_empty():
    X = Polytope.from_vertices(np.random.default_rng(0).normal(size=(12, 3)))
    assert X.difference(X) == []
    assert X.difference(X.minkowski_sum(Box(-0.1 * np.ones(3), 0.1 * np.ones(3)))) == []


def test_contains_tolerance_is_per_row():
    assert not Polytope.empty(2).contains([1e10, 0])
    assert not Polytope([[1, 0], [-1, 0]], [0, -1]).contains([0.5, 1e9])
    S = Polytope.from_vertices([[0, 0], [1, 0]])
    assert S.contains([0.5, 1e-12]) and not S.contains([0.5, 1e-12], tol=-1e-9)
    assert S.contains([0.5, 0.0], tol=-1e-9)
    Y = Polytope.from_vertices([[0, 1e-12], [0.5, 1e-12]])
    assert S.contains_set(Y) and not S.contains_set(Y, tol=-1e-9)


def test_chebyshev_ball_of_flat_and_strip_sets():
    assert Polytope(np.zeros((0, 2)), [], [[1, 0]], [0]).chebyshev_ball()[1] == 0.0
    strip = Polytope.from_vertices([[0, 0], [1, 0]]).affine_preimage(np.diag([1.0, 0.0]))
    assert strip.chebyshev_ball()[1] == pytest.approx(0.5)


def test_pontryagin_difference_errors_and_read_only_cache():
    S = Polytope.from_vertices([[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="bounded"):
        S.pontryagin_difference(Box([0, -np.inf], [0, np.inf]))
    assert not S.vertices().flags.writeable
    assert not Polytope.empty(2).vertices().flags.writeable


# ------------------------------------------------------------------ sides of very different length
def _same_points(A, B, size):
    """The same points up to order, each coordinate compared with the size of the set in it."""
    A, B, size = np.asarray(A, float), np.asarray(B, float), np.asarray(size, float)
    assert A.shape == B.shape
    d = np.abs(A[:, None] - B[None]) / size
    assert np.all(d.max(axis=2).min(axis=1) < 1e-6) and np.all(d.max(axis=2).min(axis=0) < 1e-6)


@pytest.mark.parametrize("long", [1e3, 1e6, 1e9, 1e10])
def test_a_box_keeps_its_corners_whatever_its_sides(long):
    P = Polytope([[1, 0], [-1, 0], [0, 1], [0, -1]], [1, 0, long, 0])
    want = [[0, 0], [1, 0], [0, long], [1, long]]
    _same_points(P.vertices(), want, [1, long])
    _same_points(Polytope.from_vertices(want).vertices(), want, [1, long])
    assert P.volume() == pytest.approx(long)
    assert len(P.facets()) == 4 and all(len(V) == 2 for _, _, V in P.facets())
    assert P.triangulation().shape == (2, 3)
    assert P.minimal().n_rows == 4
    assert P.chebyshev_ball()[1] == pytest.approx(0.5)


def test_a_long_triangle_keeps_its_short_side():
    V = [[0, 0], [1e10, 0], [0, 1]]
    P = Polytope.from_vertices(V)
    _same_points(P.vertices(), V, [1e10, 1])
    assert P.H.shape[0] == 3 and not P.H_eq.shape[0]
    assert P.contains(V).all() and not P.contains([0, 1.001]) and not P.contains([-0.001, 0.5])
    _same_points(Polytope(P.H, P.k).vertices(), V, [1e10, 1])


@pytest.mark.parametrize("s", [1e-12, 1e-9, 1e9, 1e12])
def test_a_scaled_square_keeps_its_corners(s):
    """Scaled by 1e9 the rows have length 1e-9, which the solver took for zero rows."""
    V = np.array([[1.0, 0], [-1, 0], [0, 1], [0, -1]])
    P = Polytope.from_vertices(V).affine_preimage(np.eye(2) / s)
    _same_points(P.vertices(), s * V, [s, s])
    assert P.volume() == pytest.approx(2 * s**2)


def test_small_sets_far_from_the_origin_are_not_flat():
    rng = np.random.default_rng(0)
    for _ in range(100):
        angle = rng.uniform(0, 2 * np.pi)
        c = 10 ** rng.uniform(7, 9) * np.array([np.cos(angle), np.sin(angle)])
        V = c + rng.uniform(-0.5, 0.5, (5, 2))
        P = Polytope.from_vertices(V)
        assert P.H_eq.shape[0] == 0 and P.contains(V).all()
    line = np.array([[1e8, 1e8], [1e8 + 1, 1e8 + 1], [1e8 + 3, 1e8 + 3]])
    assert Polytope.from_vertices(line).H_eq.shape[0] == 1  # points on a line stay flat


def test_contains_set_sees_the_short_side_of_a_long_set():
    P = Polytope.from_box(Box([0, 0], [1, 1e9]))
    assert P.contains_set(Box([0, 0], [1, 1e9])) and P.contains_set(Box([0.2, 5], [0.9, 1e8]))
    assert not P.contains_set(Box([0, 0], [1.9, 1]))
    assert not P.contains_set(Box([0, 0], [1.001, 1e9]))


def test_random_long_sets_keep_corners_from_both_descriptions():
    """The corners of a hull scaled per coordinate are the scaled corners [elementary]."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        n = int(rng.integers(2, 4))
        size = 10 ** rng.uniform(-4, 5, n)
        V = rng.normal(size=(n + 4, n))
        V /= np.linalg.norm(V, axis=1, keepdims=True)  # on a sphere: every point is a corner
        P = Polytope.from_vertices(V * size)
        _same_points(P.vertices(), V * size, size)
        _same_points(Polytope(P.H, P.k).vertices(), V * size, size)
        assert P.volume() == pytest.approx(Polytope.from_vertices(V).volume() * np.prod(size))


def test_flat_sets_with_rounding_noise_stay_flat():
    """A planar polygon in space, moved by a map and back, or with noise of 1e-12."""
    rng = np.random.default_rng(5)
    for _ in range(40):
        V = np.hstack([rng.normal(size=(6, 2)), np.zeros((6, 1))])
        Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        M = rng.normal(size=(3, 3)) @ np.diag([1, 1, 1e-3]) @ Q
        moved = np.linalg.solve(M, (V @ Q @ M.T).T).T
        assert Polytope.from_vertices(moved).H_eq.shape[0] == 1
        P = Polytope.from_vertices(V + 1e-12 * rng.normal(size=V.shape))
        assert P.H_eq.shape[0] == 1
        assert len(Polytope(P.H, P.k, P.H_eq, P.k_eq).vertices()) == len(P.vertices())


@pytest.mark.parametrize("at", [1e5, 1e6, 1e8])
def test_the_common_side_of_two_far_cells_with_a_rounding_gap(at):
    """The two right sides differ in the last digit, so the rows as written contradict."""
    H = [[1, 0], [-1, 0], [0, 1], [0, -1]]
    P = Polytope(H, [1, 0, at, -np.nextafter(at, np.inf)])
    _same_points(P.vertices(), [[0, at], [1, at]], [1, 1])


def test_slanted_thin_sets_are_triangulated_and_measured():
    c, s = np.cos(0.5), np.sin(0.5)
    for long in (1e5, 1e8, 1e9):
        V = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * [long, 1] @ [[c, s], [-s, c]]
        P = Polytope.from_vertices(V)
        assert P.volume() == pytest.approx(4 * long, rel=1e-5)
        assert P.triangulation().shape == (2, 3)
        assert [len(f[2]) for f in P.facets()] == [2] * 4
    V = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * [1e11, 1] @ [[c, s], [-s, c]]
    with pytest.raises(ValueError, match="full-dimensional"):  # thinner than can be told from flat
        Polytope.from_vertices(V).triangulation()


@pytest.mark.parametrize("thin", [1e-8, 1e-9, 5e-10, 1.5e-10])
def test_slanted_thin_sets_given_by_rows_are_not_flat(thin):
    """F-765: a slanted rectangle of 3e9 x 1 had volume 0, one of 1e9 x 1 raised an error."""
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, s], [-s, c]])
    for long in (1.0, 3e9):
        half = np.array([long, long * thin]) / 2
        P = Polytope(np.vstack([R, -R]), np.r_[half, half])
        V = P.vertices()
        want = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]]) * half @ R
        assert V.shape == (4, 2)
        for v in want:  # up to a small part of the thickness
            assert np.linalg.norm(V - v, axis=1).min() < 1e-4 * half[1]
        assert P.volume() == pytest.approx(4 * half.prod(), rel=1e-5)
    # a triangle has no two parallel sides
    if thin > 3e-10:  # below, the solver finds no bound and the set is refused as unbounded
        P = Polytope([-R[0], -R[1], R[1] + thin * R[0]], [0.0, 0.0, thin])
        assert P.vertices().shape == (3, 2)
        assert P.volume() == pytest.approx(thin / 2, rel=1e-4)


def test_slanted_plates_and_needles_given_by_rows():
    Q = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    for size in ([1, 1, 3e-10], [1, 3e-10, 3e-10], [1, 1e-3, 3e-10], [1, 1e-5, 2e-10]):
        P = Polytope(np.vstack([Q.T, -Q.T]), np.r_[size, size])
        assert P.vertices().shape == (8, 3)
        assert P.volume() == pytest.approx(8 * np.prod(size), rel=1e-5)


def test_rows_that_differ_by_rounding_stay_flat():
    """Two opposite sides 1e-12 apart are one side, computed twice."""
    c, s = np.cos(0.7), np.sin(0.7)
    R = np.array([[c, s], [-s, c]])
    P = Polytope(np.vstack([R, -R]), [1.0, 1e-12, 1.0, 0.0])
    assert P.vertices().shape == (2, 2) and P.volume() == 0.0


def test_long_boxes_in_space_have_six_facets():
    rng = np.random.default_rng(2)
    B = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T
    for _ in range(20):
        Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        P = Polytope.from_vertices(B * [1e7, 1, 1] @ Q)
        assert P.H.shape[0] == 6 and len(P.facets()) == 6


def test_facets_with_a_row_of_another_length():
    P = Polytope([[1e9, 0], [-1, 0], [0, 1], [0, -1]], [1e9, 0, 1, 0])
    assert [len(V) for _, _, V in P.facets()] == [2] * 4


@pytest.mark.parametrize("factor", [1e5, 1e-5, 1e9])
@pytest.mark.parametrize("k", [[0.1 + 0.2, -0.3], [1.0, -1.0], [np.nextafter(1, 2), -1.0]])
def test_a_side_of_a_cell_with_a_row_of_another_length(factor, k):
    """The second coordinate is constant, or one rounding error wide."""
    P = Polytope([[factor, 0], [-1, 0], [0, 1], [0, -1]], [factor, 0, *k])
    _same_points(P.vertices(), [[0, k[0]], [1, k[0]]], [1, 1])


@pytest.mark.parametrize("n, at", [(3, 1e7), (4, 1e6)])
def test_triangulations_far_from_the_origin_fill_the_set(n, at):
    rng = np.random.default_rng(0)
    for _ in range(10):
        c = at * rng.normal(size=n)
        A = rng.normal(size=(3, n))
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        E = np.eye(n)
        P = Polytope(np.vstack([E, -E, A]), np.r_[c + 1, 1 - c, A @ c + 0.8])
        V, S = P.vertices(), P.triangulation()
        parts = np.abs(np.linalg.det(V[S[:, 1:]] - V[S[:, :1]])).sum() / math.factorial(n)
        assert parts == pytest.approx(P.volume(), rel=1e-5)


def test_equality_rows_of_a_long_segment_are_orthonormal():
    V = np.array([[0, 0, 0], [1, 3e9, 7e9]])
    P = Polytope.from_vertices(V)
    np.testing.assert_allclose(P.H_eq @ P.H_eq.T, np.eye(2), atol=1e-12)
    assert np.all(np.abs(P.H_eq @ V.T - P.k_eq[:, None]) < 1e-5)


@pytest.mark.parametrize("centre", [(0, 0), (10, -13), (100, -130)])
def test_volume_of_a_thin_slanted_set_far_from_the_origin(centre):
    c, s = np.cos(0.7), np.sin(0.7)
    D = np.array([[c, s], [-s, c], [-c, -s], [s, -c]])
    P = Polytope(D, D @ centre + np.array([0.5, 5e-9, 0.5, 5e-9]))
    assert P.volume() == pytest.approx(1e-8, rel=1e-4)
    line = Polytope.from_vertices([np.add(centre, D[0]), centre, np.subtract(centre, D[0] / 3)])
    assert line.volume() == 0
