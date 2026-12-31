"""Constrained zonotopes in the core (roadmap M3.3 prerequisite) and the new zonotope
operations.

Each operation is checked against an independent route: the same set built as a
:class:`~ddma.core.Polytope` (H-representation, Qhull) must have the same support function in
random directions, and the same points (brute-force tests on random points). Exact cases
from the sources: Raghuraman and Koeln 2022, Example 1 (half-space intersection).
"""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from ddma.core import (
    Box,
    BoxBounded,
    ConstrainedZonotope,
    Euclidean,
    MeetsBoxes,
    Polytope,
    SupportFunction,
    Zonotope,
    as_constrained_zonotope,
    as_polytope,
    has,
)

pytest.importorskip("scipy")


def random_zonotope(rng, n, p):
    return Zonotope(rng.normal(size=n), rng.normal(size=(n, p)))


def random_cz(rng, n=2, p=4, nc=1):
    """A non-empty constrained zonotope: constraints satisfied by a random interior factor."""
    G = rng.normal(size=(n, p))
    A = rng.normal(size=(nc, p))
    xi0 = rng.uniform(-0.5, 0.5, size=p)
    return ConstrainedZonotope(rng.normal(size=n), G, A, A @ xi0)


def directions(rng, n, k=12):
    D = rng.normal(size=(k, n))
    return np.vstack([np.eye(n), -np.eye(n), D])


def assert_same_support(S, T, D, atol=1e-6):
    np.testing.assert_allclose(S.support(D), T.support(D), atol=atol, rtol=1e-6)


# ---------------------------------------------------------------------- representation
def test_construction_and_checks():
    Z = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0.5])
    assert Z.dim == 2 and Z.n_generators == 2 and Z.n_constraints == 1
    assert Z.order == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ConstrainedZonotope([0, 0], np.eye(3))
    with pytest.raises(ValueError):
        ConstrainedZonotope([0, 0], np.eye(2), [[1, 1, 1]], [0])
    with pytest.raises(ValueError):
        ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0, 1])
    with pytest.raises(ValueError):
        ConstrainedZonotope([np.inf, 0], np.eye(2))


def test_membership_exact_cases():
    # the square [-1,1]^2 cut by xi1 + xi2 = 0.5: the segment from (-0.5, 1) to (1, -0.5)
    Z = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0.5])
    assert Z.contains([0.25, 0.25])
    assert Z.contains([1.0, -0.5]) and Z.contains([-0.5, 1.0])
    assert not Z.contains([0.0, 0.0])
    assert not Z.contains([1.1, -0.6])
    np.testing.assert_array_equal(Z.contains([[0.25, 0.25], [0, 0]]), [True, False])
    assert Z.box_hull() == Box([-0.5, -0.5], [1.0, 1.0]) or np.allclose(
        [Z.box_hull().lo, Z.box_hull().hi], [[-0.5, -0.5], [1, 1]], atol=1e-8
    )


def test_empty_sets():
    E = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [3.0])  # |xi| <= 1 cannot reach 3
    assert E.is_empty()
    assert not E.contains([0, 0])
    assert np.all(E.support(np.eye(2)) == -np.inf)
    assert E.factor_bounds() is None
    assert not E.meets_boxes([[-9, -9]], [[9, 9]])[0]
    with pytest.raises(ValueError):
        E.box_hull()
    assert E.to_polytope().is_empty()
    assert ConstrainedZonotope.empty(3).is_empty()
    assert not has(E, BoxBounded)
    W = random_cz(np.random.default_rng(0))
    assert W.minkowski_sum(E).is_empty()


def test_capabilities():
    Z = random_cz(np.random.default_rng(1))
    for cap in (Euclidean, SupportFunction, MeetsBoxes, BoxBounded):
        assert has(Z, cap)


@pytest.mark.parametrize("seed", range(4))
def test_membership_matches_polytope(seed):
    rng = np.random.default_rng(seed)
    Z = random_cz(rng, n=2, p=4, nc=1)
    P = Z.to_polytope()
    pts = rng.normal(scale=2.0, size=(60, 2))
    # points well inside or well outside agree; skip the band of the tolerance
    inside_P = P.contains(pts)
    np.testing.assert_array_equal(Z.contains(pts), inside_P)


def scaled_member(rng, kind, s):
    """A constrained zonotope with badly scaled numbers, a member of it by construction (many
    factors at +-1), and a point outside, beyond a supporting plane by 1e-3 of the width."""
    n, p = rng.integers(1, 6), rng.integers(6, 12)
    m = rng.integers(1, 5)
    c, G, A = rng.normal(size=n), rng.normal(size=(n, p)), rng.normal(size=(m, p))
    xi = np.where(rng.random(p) < 0.5, rng.choice([-1.0, 1.0], p), rng.uniform(-1, 1, p))
    span = np.log10(s)
    if kind == "all":
        c, G, A = s * c, s * G, s * A
    elif kind == "small":
        c, G, A = c / s, G / s, A / s
    elif kind == "rows":
        G = G * 10 ** rng.uniform(-span, span, (n, 1))
        A = A * 10 ** rng.uniform(-span, span, (m, 1))
    elif kind == "columns":
        k = 10 ** rng.uniform(-span, span, p)
        G, A = G * k, A * k
    else:  # dependent constraints: consistent only up to rounding
        A = s * np.vstack([A, rng.normal(size=(2, m)) @ A])
    x = c + G @ xi
    d = rng.normal(size=n) / np.abs(G).sum(axis=1)
    width = np.abs(d @ G).sum()
    out = x + (d @ c + (1 + 1e-3) * width - d @ x) * d / (d @ d)
    return ConstrainedZonotope(c, G, A, A @ xi), x, out


@pytest.mark.parametrize("kind", ["all", "small", "rows", "columns", "dependent"])
@pytest.mark.parametrize("s", [1e4, 1e8])
def test_membership_with_badly_scaled_numbers(kind, s):
    """No wrong no (F-241): the former test called up to a third of such members outside."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        Z, x, out = scaled_member(rng, kind, s)
        assert Z.contains(x)
        if kind != "small" and (kind, s) != ("rows", 1e8):  # numbers below the slack
            assert not Z.contains(out)


@pytest.mark.parametrize("kind", ["all", "small", "rows", "columns", "dependent"])
@pytest.mark.parametrize("s", [1e4, 1e8])
def test_emptiness_and_boxes_with_badly_scaled_numbers(kind, s):
    """A set with a known member is not empty and meets every box around the member (F-281),
    alone and after a Minkowski sum."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        Z, x, out = scaled_member(rng, kind, s)
        assert not Z.is_empty()
        w = 1e-3 * np.abs(Z.generators).sum(axis=1)
        inf = np.full(Z.dim, np.inf)
        assert np.all(Z.meets_boxes([x, x - w, x, -inf, -inf], [x, x + w, inf, x, inf]))
        assert Z.minkowski_sum(np.zeros(Z.dim)).contains(x)
        assert Z.minkowski_sum(Z.reflect()).contains(np.zeros(Z.dim))
        if kind != "small" and (kind, s) != ("rows", 1e8):  # numbers below the slack
            assert not Z.meets_boxes([out], [out])[0]


@pytest.mark.parametrize("seed", range(3))
def test_meets_boxes_matches_polytope(seed):
    rng = np.random.default_rng(seed)
    Z = random_cz(rng, n=2, p=4, nc=1)
    P = Z.to_polytope()
    mid = rng.normal(scale=2.0, size=(60, 2))
    lo, hi = mid - rng.uniform(0, 0.5, (60, 2)), mid + rng.uniform(0, 0.5, (60, 2))
    lo[::7, 0], hi[::5, 1] = -np.inf, np.inf
    want = P.meets_boxes(lo, hi)
    assert want.any() and not want.all()
    np.testing.assert_array_equal(Z.meets_boxes(lo, hi), want)


def test_meets_boxes_edge_cases():
    Z = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0.5])  # (-0.5, 1) to (1, -0.5)
    inf = np.inf
    lo = [[1.0, -9], [1.0 + 1e-5, -9], [-inf, -inf], [-inf, 1.1], [0.3, 0.3], [2, 0]]
    hi = [[9, 9], [9, 9], [inf, inf], [inf, inf], [inf, inf], [1, 1]]
    np.testing.assert_array_equal(Z.meets_boxes(lo, hi), [True, False, True, False, False, False])
    P = ConstrainedZonotope([1.0, 2.0])  # a point
    np.testing.assert_array_equal(P.meets_boxes([[1, 2], [1.1, 2]], [[1, 3], [2, 3]]), [1, 0])


def test_emptiness_needs_a_proof(monkeypatch):
    """Near-dependent constraints that the plain linear program called infeasible: the set
    has the member xi = (-1, -1, 0.5) and must survive a Minkowski sum."""
    A = np.array([[-3, 1, 2.0**-8], [-15 + 3 * 2.0**-21, 5, 5 * 2.0**-8]])
    xi = np.array([-1.0, -1.0, 0.5])
    Z = ConstrainedZonotope(np.zeros(3), np.eye(3), A, A @ xi)
    assert not Z.is_empty() and Z.factor_bounds() is not None
    assert Z.minkowski_sum(Box([-1, -1, -1], [1, 1, 1])).contains(xi)
    # clearly and slightly empty sets are still recognized
    for b in (3.0, 2.0 + 1e-5):
        E = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [b])
        assert E.is_empty() and E.factor_bounds() is None
        assert not E.meets_boxes([[-np.inf] * 2], [[np.inf] * 2])[0]
    # no proof, no "empty"
    import ddma.core.geometry.constrained_zonotope as module

    monkeypatch.setattr(module, "_separating_row", lambda *a: None)
    assert not ConstrainedZonotope([0], [[1]], [[1]], [3.0]).is_empty()


def test_membership_in_larger_units():
    """The same set and points in other units (and each constraint in its own) give the same
    answers."""
    rng = np.random.default_rng(3)
    for _ in range(15):
        Z = random_cz(rng, n=2, p=5, nc=2)
        pts = rng.normal(scale=2.0, size=(10, 2))
        want = Z.contains(pts)
        for s in (1e-2, 1e5, 1e9):
            k = s * 10 ** rng.uniform(0, 3, 2)
            S = ConstrainedZonotope(s * Z.center, s * Z.generators, k[:, None] * Z.A, k * Z.b)
            np.testing.assert_array_equal(S.contains(s * pts), want)


def test_membership_slack_stays_local():
    """Cases where a slack chosen badly accepts far points or rejects a member."""
    # flat in x1, whose centre 0.1 + 0.2 differs from 0.3 by rounding
    Z = ConstrainedZonotope([0.1 + 0.2, 0], [[0], [1]])
    np.testing.assert_array_equal(
        Z.contains([[0.3, 1.0], [0.3, 1.01], [0.3, 1e6]]), [True, False, False]
    )
    # the same rounding left in a constraint 0 * xi = -5.5e-17
    cut = Z.intersection(Box([0.3, -1], [0.3, 1]))
    assert cut.contains(Z.center) and not cut.contains([0.3, 1.01])
    # and after a translation that hides the numbers it came from
    Z = ConstrainedZonotope([700.1 + 0.2, 0], [[0], [1]])
    moved = Z.intersection(Box([700.3, -1], [700.3, 1])).translate([-700, 0])
    assert moved.contains(moved.center) and not moved.contains(moved.center + [0, 1.01])
    # a segment mapped to a point up to rounding, and cut along its own direction
    Z = ConstrainedZonotope([1.1, 3.3], [[0.1], [0.3]])
    R, p = np.array([[3.0, -1.0]]), Z.center - Z.generators[:, 0]
    assert Z.contains(p) and Z.linear_map(R).contains(R @ p)
    Z = ConstrainedZonotope([0.7, 0.2], [[0.1], [0.3]])
    h, p = np.array([3e6, -1e6]), Z.center + Z.generators[:, 0]
    assert Z.intersect_halfspace(h, h @ p).contains(p)
    # cut by a box much wider than the set: [-1, 0.5]
    W = ConstrainedZonotope([0.0], [[1.0]]).intersection(Box([-1e6], [0.5]))
    assert W.contains([0.5]) and not W.contains([0.501])
    assert not W.contains([0.5 + 1e-5], tol=0)
    # empty by 5e-8 of its numbers
    E = ConstrainedZonotope([0], [[1, 0]], [[1e4, 1e4], [1e4, 1e4]], [1e4, 1e4 + 5e-4])
    assert E.is_empty() and not E.contains([0.5])


def test_membership_needs_the_best_row():
    """A point 1 % outside; with the solver's default tolerance its row y was no proof."""
    G = [
        [0.001638626071489804, -0.0011405684122456122, 0.002955876134848597],
        [0.0012915560212706774, -0.0014468144625771472, 0.0015653956678306383],
    ]
    A = [[-892.5730520704045, -658.4365205830368, 889.4087169703254]]
    Z = ConstrainedZonotope([0, 0], G, A, [463.82394376050036])
    assert not Z.contains([0.005460787506987021, 0.0038830876560297925])


def test_membership_when_the_solver_fails(monkeypatch):
    """No proof, no "no"."""
    import ddma.core.geometry.constrained_zonotope as module

    Z = ConstrainedZonotope([0.0], [[1.0]])
    assert not Z.contains([2.0])
    monkeypatch.setattr(module, "_separating_row", lambda *a: None)
    assert Z.contains([2.0])


def test_membership_tolerances():
    Z = ConstrainedZonotope([0.0], [[1.0]])
    assert Z.contains([1.0]) and Z.contains([1.0 + 1e-8]) and not Z.contains([1.0 + 1e-6])
    assert Z.contains([1.01], tol=0.02) and not Z.contains([1.03], tol=0.02)
    assert Z.contains([0.4], tol=-0.5) and not Z.contains([0.6], tol=-0.5)
    for bad in (-2.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            Z.contains([0.0], tol=bad)
    # a point set and a constraint without factors
    P = ConstrainedZonotope([1e6, 0.0])
    assert P.contains([1e6, 0.0]) and not P.contains([1e6 + 1, 0.0])
    assert not ConstrainedZonotope.empty(2).contains([0.0, 0.0])


@pytest.mark.parametrize("seed", range(4))
def test_support_and_box_hull_match_polytope(seed):
    rng = np.random.default_rng(seed)
    Z = random_cz(rng, n=3, p=5, nc=2)
    P = Z.to_polytope()
    assert_same_support(Z, P, directions(rng, 3))
    B = Z.box_hull()
    np.testing.assert_allclose(B.lo, P.box_hull().lo, atol=1e-7)
    np.testing.assert_allclose(B.hi, P.box_hull().hi, atol=1e-7)


def test_factor_bounds():
    Z = ConstrainedZonotope([0], [[1, 1]], [[1, 1]], [1.5])
    lo, hi = Z.factor_bounds()
    np.testing.assert_allclose(lo, [0.5, 0.5], atol=1e-9)
    np.testing.assert_allclose(hi, [1.0, 1.0], atol=1e-9)
    lo, hi = ConstrainedZonotope([0], [[1, 1]]).factor_bounds()
    np.testing.assert_array_equal(lo, [-1, -1])


# ---------------------------------------------------------------------- operations
@pytest.mark.parametrize("seed", range(3))
def test_linear_map_and_translation(seed):
    rng = np.random.default_rng(seed)
    Z = random_cz(rng, n=2, p=4, nc=1)
    R = rng.normal(size=(2, 2))
    t = rng.normal(size=2)
    D = directions(rng, 2)
    assert_same_support(Z.affine_map(R, t), Z.to_polytope().affine_image(R, t), D)
    # a map to another dimension: support of R Z in d is support of Z in R' d
    R3 = rng.normal(size=(3, 2))
    D3 = directions(rng, 3)
    np.testing.assert_allclose(Z.linear_map(R3).support(D3), Z.support(D3 @ R3), atol=1e-7)
    assert_same_support(Z.reflect(), Z.to_polytope().reflect(), D)


@pytest.mark.parametrize("seed", range(3))
def test_minkowski_sum(seed):
    rng = np.random.default_rng(seed)
    Z, W = random_cz(rng, 2, 3, 1), random_cz(rng, 2, 4, 2)
    S = Z.minkowski_sum(W)
    D = directions(rng, 2)
    # support of a Minkowski sum is the sum of supports [elementary]
    np.testing.assert_allclose(S.support(D), Z.support(D) + W.support(D), atol=1e-7)
    assert_same_support(S, Z.to_polytope().minkowski_sum(W.to_polytope()), D)
    Zo = random_zonotope(rng, 2, 3)
    np.testing.assert_allclose(
        Z.minkowski_sum(Zo).support(D), Z.support(D) + Zo.support(D), atol=1e-7
    )
    v = rng.normal(size=2)
    np.testing.assert_allclose(Z.minkowski_sum(v).support(D), Z.support(D) + D @ v, atol=1e-7)


@pytest.mark.parametrize("seed", range(3))
def test_intersection_matches_polytope(seed):
    rng = np.random.default_rng(seed)
    Z = random_cz(rng, 2, 4, 1)
    Y = Zonotope(Z.center + 0.3 * rng.normal(size=2), rng.normal(size=(2, 3)))
    X = Z.intersection(Y)
    PX = Z.to_polytope().intersection(as_polytope(Y))
    assert X.is_empty() == PX.is_empty()
    if not PX.is_empty():
        assert_same_support(X, PX, directions(rng, 2))
    pts = rng.normal(scale=2.0, size=(50, 2))
    np.testing.assert_array_equal(X.contains(pts), PX.contains(pts))


def test_generalized_intersection():
    # Z = [-1,1]^2, R = [1 1], Y = [0.5, 2]: {z in Z : z1 + z2 in [0.5, 2]}
    Z = ConstrainedZonotope.from_box(Box([-1, -1], [1, 1]))
    Y = Zonotope([1.25], [[0.75]])
    X = Z.intersection(Y, R=[[1.0, 1.0]])
    assert X.contains([0.25, 0.25]) and X.contains([1, 1])
    assert not X.contains([0, 0]) and not X.contains([-1, 1])
    np.testing.assert_allclose(X.support([[-1, -1]]), [-0.5], atol=1e-7)


def test_halfspace_intersection_raghuraman_example1():
    """Raghuraman and Koeln 2022, Example 1: Z = {[1 1; 0 2], 0}, H- = {[3 1] x <= 3}
    gives Zh = {[1 1 0; 0 2 0], 0, [3 5 5.5], -2.5}."""
    Z = Zonotope([0, 0], [[1, 1], [0, 2]])
    Zh = Z.intersect_halfspace([3, 1], 3)
    np.testing.assert_allclose(Zh.generators, [[1, 1, 0], [0, 2, 0]])
    np.testing.assert_allclose(Zh.center, [0, 0])
    np.testing.assert_allclose(Zh.A, [[3, 5, 5.5]])
    np.testing.assert_allclose(Zh.b, [-2.5])
    P = Z.to_polytope().intersection(Polytope([[3, 1]], [3]))
    assert_same_support(Zh, P, directions(np.random.default_rng(0), 2))


def test_halfspace_cases():
    Z = Zonotope([0, 0], np.eye(2))
    assert Z.intersect_halfspace([1, 0], -2).is_empty()  # whole set beyond the plane
    full = Z.intersect_halfspace([1, 0], 5)  # whole set inside: same set
    assert_same_support(full, Z, directions(np.random.default_rng(1), 2))
    touch = Z.intersect_halfspace([1, 0], -1)  # d_m = 0: the face x1 = -1
    assert touch.contains([-1, 0.5]) and not touch.contains([-0.9, 0])


def test_plane_that_touches_a_flat_set_keeps_it():
    """F-282: h c is a sum of large terms that cancel; its rounding must not make the set
    empty."""
    point = ConstrainedZonotope([127.1, 129.4])
    assert point.intersect_halfspace([129.4, -127.1], 0.0).contains([127.1, 129.4])
    rng = np.random.default_rng(0)
    for _ in range(60):
        x = rng.normal(size=2) * 10 ** rng.uniform(0, 4)
        h = np.array([x[1], -x[0]]) * 10 ** rng.uniform(-6, 4)  # h x = 0 exactly
        cut = ConstrainedZonotope(x).intersect_halfspace(h, 0.0)
        assert not cut.is_empty() and cut.contains(x)
        # the same segment, clearly beyond the plane
        beyond = ConstrainedZonotope(x - 1e-3 * h / np.abs(h).max() * np.abs(x).max())
        away = beyond.intersect_halfspace(-h, 0.0)
        assert away.is_empty()


def test_cut_with_a_direction_that_is_rounding_only():
    """R^T h = 0 up to rounding: the half-space holds everywhere and must not cut."""
    Z = ConstrainedZonotope([0.0], [[1.0]])
    R = np.array([[0.1], [0.3]])
    C = Z.intersection(Polytope([[3.0, -1.0], [-3.0, 1.0]], [0.0, 0.0]), R)
    assert np.all(C.contains([[-1.0], [0.5], [1.0]]))
    B = C.box_hull()
    assert B.lo[0] <= -1 + 1e-9 and B.hi[0] >= 1 - 1e-9
    # a huge f stands for no bound
    assert np.all(Z.intersect_halfspace([1e-10], 1e300).contains([[-1.0], [1.0]]))


def test_rounding_of_constraints_is_carried():
    """Two nearly parallel cuts far from the origin, then a shift back: the constraints keep
    the rounding of the large numbers, which their own entries no longer show."""
    rng = np.random.default_rng(1)
    for _ in range(40):
        x = rng.normal(size=2) * 10 ** rng.uniform(2, 6)
        h = rng.normal(size=2)
        H = np.array([h, h + 10 ** rng.uniform(-7, -3) * rng.normal(size=2)])
        Z = ConstrainedZonotope(x + rng.uniform(-0.5, 0.5, 2), np.eye(2))
        Z = Z.intersection(Polytope(np.zeros((0, 2)), [], H, H @ x)).translate(-x)
        for S in (Z, Z.reduce(), Z.reduce(max_constraints=1), pickle.loads(pickle.dumps(Z))):
            S = ConstrainedZonotope.from_dict(S.to_dict())
            B = S.box_hull()
            assert S.contains([0.0, 0.0])
            assert np.all(B.lo <= 1e-7) and np.all(B.hi >= -1e-7)


def test_box_hull_of_a_point_like_set():
    """F-285: the two sides of the box crossed by rounding, which raised an error."""
    Z = ConstrainedZonotope([0, 0], np.eye(2), [[0.3, 0.8]], [1.1])  # the point (1, 1)
    B = Z.box_hull()
    np.testing.assert_allclose([B.lo, B.hi], 1.0, atol=1e-9)
    for A, b in ((None, None), ([[]], [0.0])):  # no generators, constraint 0 = 0
        B = ConstrainedZonotope([1, 2], np.zeros((2, 0)), A, b).box_hull()
        np.testing.assert_array_equal([B.lo, B.hi], [[1, 2], [1, 2]])
    rng = np.random.default_rng(5)
    for _ in range(80):
        n, p = rng.integers(1, 4), rng.integers(3, 7)
        m = rng.integers(1, 4)
        G, A = rng.normal(size=(n, p)), rng.normal(size=(m, p))
        xi = np.where(rng.random(p) < 0.8, rng.choice([-1.0, 1.0], p), rng.uniform(-1, 1, p))
        c = rng.normal(size=n)
        B, x = ConstrainedZonotope(c, G, A, A @ xi).box_hull(), c + G @ xi
        assert np.all(B.lo <= x + 1e-12) and np.all(x <= B.hi + 1e-12)


def test_box_hull_is_a_bound_whatever_the_solver_says(monkeypatch):
    import scipy.optimize

    import ddma.core.geometry.constrained_zonotope as cz

    Z = random_cz(np.random.default_rng(2), 2, 5, 2)
    exact = Z.box_hull()
    Z.is_empty()

    def wrong(*args, **kw):
        res = scipy.optimize.linprog(*args, **kw)
        res.eqlin.marginals = res.eqlin.marginals + 0.1
        return res

    monkeypatch.setattr(cz, "_scipy_linprog", lambda: wrong)
    B = Z.box_hull()
    assert np.all(B.lo <= exact.lo + 1e-9) and np.all(B.hi >= exact.hi - 1e-9)
    assert np.any(B.hi > exact.hi + 1e-3)


def test_intersection_with_polytope_rows_and_equalities():
    rng = np.random.default_rng(3)
    Z = random_cz(rng, 2, 4, 1)
    P = Polytope([[1, 0], [0, 1]], [Z.center[0] + 0.2, Z.center[1] + 0.1])
    X = Z.intersection(P)
    PX = Z.to_polytope().intersection(P)
    assert X.is_empty() == PX.is_empty()
    if not PX.is_empty():
        assert_same_support(X, PX, directions(rng, 2))
    Q = Polytope(np.zeros((0, 2)), [], [[1, -1]], [0.0])  # the line x1 = x2
    L = ConstrainedZonotope.from_box(Box([-1, -1], [1, 1])).intersection(Q)
    assert L.contains([0.3, 0.3]) and not L.contains([0.3, 0.2])


@pytest.mark.parametrize("seed", range(3))
def test_from_polytope_round_trip(seed):
    rng = np.random.default_rng(seed)
    P = Polytope.from_vertices(rng.normal(size=(7, 2)))
    Z = ConstrainedZonotope.from_polytope(P)
    D = directions(rng, 2)
    assert_same_support(Z, P, D)
    assert_same_support(Z.to_polytope(), P, D)
    # lower-dimensional: a segment in R^2 (equality row)
    S = Polytope.from_vertices([[0, 0], [1, 1]])
    Zs = ConstrainedZonotope.from_polytope(S)
    assert Zs.contains([0.5, 0.5]) and not Zs.contains([0.5, 0.4])
    assert ConstrainedZonotope.from_polytope(Polytope.empty(2)).is_empty()
    with pytest.raises(ValueError):
        ConstrainedZonotope.from_polytope(Polytope([[1, 0]], [1]))


def test_cartesian_product():
    Z = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0.5])
    W = Zonotope([3], [[2]])
    X = Z.cartesian_product(W)
    assert X.dim == 3
    assert X.contains([0.25, 0.25, 4.5]) and not X.contains([0, 0, 3])
    assert not X.contains([0.25, 0.25, 5.5])


def test_meets_boxes():
    Z = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0.5])  # segment x1 + x2 = 0.5
    lo = np.array([[0.0, 0.0], [-1, -1], [0.3, 0.3], [-np.inf, 0.9]])
    hi = np.array([[0.3, 0.3], [0.1, 0.1], [2, 2], [np.inf, 2]])
    np.testing.assert_array_equal(Z.meets_boxes(lo, hi), [True, False, False, True])


def test_conversions_and_plain_data():
    rng = np.random.default_rng(4)
    Z = random_cz(rng)
    assert ConstrainedZonotope.from_dict(Z.to_dict()) == Z
    assert pickle.loads(pickle.dumps(Z)) == Z
    Zo = random_zonotope(rng, 2, 3)
    assert as_constrained_zonotope(Zo).n_constraints == 0
    assert as_constrained_zonotope(Box([0, 0], [1, 2])).contains([0.5, 1.5])
    with pytest.raises(TypeError):
        as_constrained_zonotope("not a set")
    with pytest.raises(ValueError):
        as_constrained_zonotope(Zo, dim=3)
    # as_polytope accepts constrained zonotopes
    assert_same_support(as_polytope(Z), Z, directions(rng, 2))
    assert "n_constraints=1" in repr(Z)


# ---------------------------------------------------------------------- zonotope operations
@pytest.mark.parametrize("seed", range(3))
def test_zonotope_operations_match_polytopes(seed):
    rng = np.random.default_rng(seed)
    Z, W = random_zonotope(rng, 2, 3), random_zonotope(rng, 2, 2)
    D = directions(rng, 2)
    L = rng.normal(size=(2, 2))
    assert_same_support(Z.linear_map(L), Z.to_polytope().affine_image(L), D)
    assert_same_support(Z.linear_map(2.0), Z.to_polytope().affine_image(2 * np.eye(2)), D)
    assert_same_support(Z.minkowski_sum(W), Z.to_polytope().minkowski_sum(W.to_polytope()), D)
    assert_same_support(Z.reflect(), Z.to_polytope().reflect(), D)
    t = rng.normal(size=2)
    assert_same_support(Z.affine_map(L, t), Z.to_polytope().affine_image(L, t), D)
    assert isinstance(Z.minkowski_sum(random_cz(rng)), ConstrainedZonotope)
    assert_same_support(
        Z.minkowski_sum(Box([0, 0], [1, 2])),
        Z.minkowski_sum(Zonotope([0.5, 1], [[0.5, 0], [0, 1]])),
        D,
    )
    X = Z.intersection(W)
    PX = Z.to_polytope().intersection(W.to_polytope())
    assert X.is_empty() == PX.is_empty()
    pts = Z.sample(rng, 40)
    np.testing.assert_array_equal(Z.contains(pts, exact=True), np.ones(40, bool))
    with pytest.raises(TypeError):
        Z.minkowski_sum(np.zeros((2, 2)))


def test_zonotope_from_box_and_product():
    Z = Zonotope.from_box(Box([0, 1, 2], [2, 1, 4]))  # zero width in the middle
    np.testing.assert_allclose(Z.center, [1, 1, 3])
    assert Z.n_generators == 2
    with pytest.raises(ValueError):
        Zonotope.from_box(Box([0], [np.inf]))
    P = Zonotope([0], [[1]]).cartesian_product(Zonotope([5, 5], np.eye(2)))
    assert P.dim == 3 and P.contains([1, 6, 4])
    C = ConstrainedZonotope([0, 0], np.eye(2), [[1, 1]], [0.5])
    PC = Zonotope([0], [[1]]).cartesian_product(C)  # constraints kept
    assert isinstance(PC, ConstrainedZonotope)
    assert PC.contains([0.5, 0.25, 0.25]) and not PC.contains([0.5, 0, 0])
    with pytest.raises(TypeError):
        Zonotope([0], [[1]]).cartesian_product(np.ones(2))
    assert not Zonotope([0], [[1]]).is_empty()


def test_zonotope_exact_membership():
    Z = Zonotope([0, 0], [[1, 1], [0, 2]])
    assert Z.contains([2, 2], exact=True)
    assert not Z.contains([2, 2.5], exact=True)
    np.testing.assert_array_equal(
        Z.contains([[0, 0], [5, 5]], exact=True), Z.contains([[0, 0], [5, 5]])
    )


def test_review_findings_edge_cases():
    # plane through a vertex: the vertex stays (rounding of d_m must not empty the set)
    rng = np.random.default_rng(7)
    for _ in range(200):
        Z = random_zonotope(rng, 2, 3)
        h = rng.normal(size=2)
        f = h @ Z.center - np.abs(h @ Z.generators).sum()
        X = Z.intersect_halfspace(h, f)
        assert not X.is_empty()
    # a point (no generators)
    P = ConstrainedZonotope([1.0, 2.0])
    lo, hi = P.factor_bounds()
    assert lo.size == 0 and P.contains([1, 2]) and not P.contains([1, 2.1])
    # shifts must have the right length
    with pytest.raises(ValueError):
        Zonotope([0, 0, 0], np.eye(3)).minkowski_sum(5.0)
    with pytest.raises(ValueError):
        random_cz(rng).translate([1.0])


@pytest.mark.parametrize("miss", [0.0, 1e-13, 1e-10, 1e-8])
def test_a_touching_cut_becomes_a_polytope(miss):
    Z = ConstrainedZonotope([0, 0], np.eye(2)).intersect_halfspace([1, 0], -1 - miss)
    P = Z.to_polytope()
    assert P.contains([-1.0, 0.5]) and not P.contains([-0.9, 0.5])


def test_support_of_a_tiny_set():
    """The solver's tolerance is absolute: with generators of size 1e-7 its answer was 3 percent
    too small (F-1073, F-1187)."""
    rng = np.random.default_rng(0)
    G, A = rng.standard_normal((2, 2, 6))
    b, D = A @ rng.uniform(-0.5, 0.5, 6), rng.standard_normal((5, 2))
    size = ConstrainedZonotope(np.zeros(2), G, A, b).support(D)
    for s in (1e-7, 1e-9):
        tiny = ConstrainedZonotope(np.zeros(2), s * G, A, b).support(D)
        np.testing.assert_allclose(tiny / s, size, rtol=1e-7)
