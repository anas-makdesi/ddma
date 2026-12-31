"""The box around a polytope is proven large enough (finding F-510): points of a set, checked
in exact arithmetic, never lie outside its box, whatever the size of the coefficients."""

from __future__ import annotations

import copy
import itertools
import pickle
from fractions import Fraction

import numpy as np
import pytest

from ddma import RectangularPartition
from ddma.core import (
    Box,
    Frame,
    LinearSystem,
    Polytope,
    ProductSet,
    Uncertainty,
    UnionSet,
)
from ddma.core.certificate.supermartingale import _corners
from ddma.core.geometry import _lp_bounds as lp_bounds
from ddma.core.geometry import polytope as polytope_module
from ddma.core.geometry.frames import FramePartition, _add_up
from ddma.core.geometry.sets import fixed_coordinates

pytest.importorskip("scipy")


def tiny_coefficient():
    """u1 + 1e-10 u2 <= 1, -1 <= u1, -1e10 <= u2 <= 0: u1 reaches 2 at u2 = -1e10."""
    return Polytope([[1, 1e-10], [-1, 0], [0, -1], [0, 1]], [1, 1, 1e10, 0])


def above(values):
    """The largest of exact ``values`` as a float, rounded up."""
    v = max(values)
    f = float(v)
    return f if Fraction(f) >= v else float(np.nextafter(f, np.inf))


def exact_dot(a, b):
    return sum((Fraction(float(p)) * Fraction(float(q)) for p, q in zip(a, b)), Fraction(0))


def test_tiny_coefficient():
    P = tiny_coefficient()
    assert P.contains([1.9, -9.5e9], tol=0)
    B = P.box_hull()
    assert np.array_equal(B.lo, [-1, -1e10])
    assert 2 <= B.hi[0] <= 2 + 1e-9 and B.hi[1] == 0
    assert P.box_hull() is B and P.is_bounded()


def test_every_side_is_exact_for_boxes_and_simple_rows():
    B = Box([-0.1, 0.3, -7.7], [0.7, 0.3, 1e-3])
    assert Polytope.from_box(B).box_hull() == B
    T = Polytope([[1, 1], [-1, 0], [0, -1]], [1, 0, 0]).box_hull()
    assert T == Box([0, 0], [1, 1])


@pytest.mark.parametrize("seed", range(4))
def test_points_of_badly_scaled_sets_stay_inside(seed):
    rng = np.random.default_rng(seed)
    checked = 0
    for _ in range(40):
        n = int(rng.integers(1, 5))
        size = 10.0 ** rng.uniform(-10, 10, n)
        points = rng.normal(size=(6, n)) * size
        m = int(rng.integers(n + 1, 4 * n + 4))
        H = rng.normal(size=(m, n)) / size * 10.0 ** rng.uniform(-3, 3, (m, 1))
        k = np.array([above([exact_dot(h, p) for p in points]) for h in H])
        try:
            B = Polytope(H, k).box_hull()
        except (ValueError, RuntimeError):
            continue  # the emptiness test, another linear program, gave up on this set
        checked += 1
        assert np.all((points >= B.lo) & (points <= B.hi))
    assert checked > 30


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_ordinary_sets_keep_their_box(n):
    """Up to rounding the box is the one from the support function."""
    rng = np.random.default_rng(n)
    for _ in range(10):
        P = Polytope(rng.normal(size=(6 * n, n)), rng.uniform(0.5, 2, 6 * n))
        B, eye = P.box_hull(), np.eye(n)
        hi, lo = P.support(eye), -P.support(-eye)
        for ours, theirs in ((B.hi, hi), (B.lo, lo)):
            inf = np.isinf(theirs)
            assert np.array_equal(ours[inf], theirs[inf])
            assert np.allclose(ours[~inf], theirs[~inf], rtol=1e-9, atol=1e-9)


def test_equalities_and_flat_sets():
    P = Polytope([[1, 0], [-1, 0]], [1, 0], [[1, 3]], [0.3])
    B = P.box_hull()
    for x in (0.0, 0.5, 1.0):
        assert B.lo[1] <= (0.3 - x) / 3 + 1e-16 and (0.3 - x) / 3 - 1e-16 <= B.hi[1]
    assert np.allclose(B.lo, [0, -0.7 / 3]) and np.allclose(B.hi, [1, 0.1])


def test_unbounded_directions_do_not_spoil_the_others():
    """The bound of x1 needs multipliers whose remainder on the free x2 is exactly 0; with
    floats it is about 1e-17, which gives no bound."""
    P = Polytope([[1, 0.1], [1, -0.3], [-1, 0.1], [-1, -0.3]], np.ones(4))
    full = Polytope(np.hstack([P.H, np.zeros((4, 1))]), P.k).box_hull()
    assert np.all(np.isinf([full.lo[2], full.hi[2]]))
    assert np.allclose(full.hi[:2], [1, 10]) and np.allclose(full.lo[:2], [-1, -10 / 3])
    slab = Polytope([[1, 0.1], [1, -0.3]], [1, 1]).box_hull()
    assert slab.hi[0] == pytest.approx(1) and slab.hi[0] >= 1
    assert slab.lo[0] == -np.inf and slab.lo[1] == -np.inf and slab.hi[1] == np.inf
    assert Polytope.full(2).box_hull() == Box([-np.inf] * 2, [np.inf] * 2)


def test_tiny_sets_keep_their_shape():
    """All numbers below the solver's tolerance."""
    B = Polytope([[1, 2.0], [-1, 0], [0, -1]], [1e-9, 0, 0]).box_hull()
    assert np.allclose(B.hi, [1e-9, 5e-10], rtol=1e-6, atol=0) and np.all(np.abs(B.lo) < 1e-15)


def test_a_wrong_solver_cannot_make_the_box_too_small(monkeypatch):
    real = lp_bounds._solve
    rng = np.random.default_rng(0)

    def wrong(rows, d, scaled):
        state, y, value = real(rows, d, scaled)
        return (
            (state, y * rng.uniform(0.8, 1.2, y.size), value)
            if y is not None
            else (state, y, value)
        )

    H, k = rng.normal(size=(12, 2)), np.ones(12)
    want = Polytope(H, k).box_hull()
    monkeypatch.setattr(lp_bounds, "_solve", wrong)
    got = Polytope(H, k).box_hull()
    assert np.all(got.lo <= want.lo) and np.all(got.hi >= want.hi)
    monkeypatch.setattr(lp_bounds, "_solve", lambda *a: ("failed: test", None, None))
    with pytest.raises(RuntimeError, match="failed: test"):
        Polytope(H, k).box_hull()


def test_box_around_given_points():
    """The box holds every point given, also when the hull is taken for flat."""
    V = np.array([[0, 0], [1e10, 0], [0, 1.0]])
    P = Polytope.from_vertices(V)
    assert P.box_hull() == Box([0, 0], [1e10, 1])
    assert np.all(P._upper_bounds([[0, 1.0], [1e-10, 1]]) >= [1, 1])


# ------------------------------------------------------------------ where the box is used


def test_cells_met_by_a_set_with_a_tiny_coefficient():
    P = tiny_coefficient()
    G = RectangularPartition([np.linspace(-1, 3, 9), [-1e10, 0]])
    cell = int(np.flatnonzero(G.cell_boxes(np.arange(8))[0][:, 0] == 1.5)[0])
    assert cell in G.cells_meeting(P)  # holds (1.9, -9.5e9)
    assert cell in G.cells_meeting(UnionSet((P,)))


def test_cells_of_a_lifted_frame():
    """The box around a set in the coordinates of a frame that is no bijection."""
    P = tiny_coefficient()
    f = Frame.linear([[1.0, 0], [0, 1], [1, 0]])
    edges = np.linspace(-1, 3, 9)
    G = FramePartition(f, RectangularPartition([edges, [-1e10, 0], edges]))
    lo, hi = G.partition.cell_boxes(G.cells_meeting(P))
    z = np.array([1.9, -9.5e9, 1.9])
    assert np.any(np.all((lo <= z) & (z <= hi), axis=1))


def test_successor_box_with_a_polytope_of_disturbances():
    S = LinearSystem(
        A=[[0.0]],
        B=[[0.0]],
        E=[[1.0, 0.0]],
        state_space=Box([-3], [3]),
        input_space=Box([0], [1]),
        disturbance=Uncertainty(tiny_coefficient()),
    )
    _, hi = S.successor_box([[0.0]], [[0.0]], [[0.0]], [[0.0]])
    assert hi[0, 0] >= 1.9


# ------------------------------------------------------------------ found by the reviews


def test_points_survive_copies_and_images():
    P = Polytope.from_vertices([[0, 0], [1e10, 0], [0, 1.0]])
    want = P.box_hull()
    same = [copy.copy(P), copy.deepcopy(P), pickle.loads(pickle.dumps(P)), P.translate([0, 0])]
    same += [P.affine_image(np.eye(2)), P.reflect().reflect()]
    assert all(Q.box_hull() == want for Q in same)
    G = RectangularPartition([[-1, 1e9, 1.1e10], [0, 0.4, 0.8, 1.2]])
    for part in (G, FramePartition(Frame.linear(np.eye(2)), G)):
        assert 2 in part.cells_meeting(P)  # holds (0, 1)


def test_cells_of_a_nearly_singular_frame():
    """The bounds are taken in the directions of the frame, without its rounded inverse."""
    M = [
        [-0.7819084623568421, -0.2571922406188707],
        [-0.7819084724752365, -0.25719224320808753],
    ]
    e = 1.0391006979907655  # (-1, -1) is mapped just beyond it
    G = RectangularPartition([[-10, e, 2 * e + 10], [-10, 10]])
    S = Polytope.from_box(Box([-1, -1], [1, 1]))
    assert list(FramePartition(Frame.linear(M), G).cells_meeting(S)) == [0, 1]


def test_a_coordinate_with_one_value_stays_fixed():
    """x_j = 0.1 / 3 is no float, so its box has a tiny width; it is still no free coordinate."""
    n = 17
    P = Polytope([np.eye(n)[0], -np.eye(n)[0]], [1, 0], 3 * np.eye(n)[1:], np.full(n - 1, 0.1))
    B = P.box_hull()
    value = Fraction(0.1) / 3
    assert Fraction(float(B.lo[1])) <= value <= Fraction(float(B.hi[1]))
    assert list(np.flatnonzero(~fixed_coordinates(P, B))) == [0]
    assert _corners(P, n, "u").shape == (2, n)


def test_a_thin_box_keeps_its_coordinate():
    """Only the rounding of a proven box is ignored, never a width that the user gave."""
    thin = Box([1e15, 1], [1e15 + 2, np.nextafter(1, 2)])
    assert not fixed_coordinates(thin, thin).any()
    product = ProductSet([thin, Box([0], [1])])
    assert not fixed_coordinates(product, product.box_hull()).any()
    rows = Polytope([[1], [-1]], [1e16 + 4, -1e16])
    assert not fixed_coordinates(rows, rows.box_hull()).any()
    assert _corners(thin, 2, "u").shape == (4, 2)


def test_singular_images_and_sums_keep_the_points():
    P = Polytope.from_vertices([[0, 0], [1e10, 0], [0, 1.0]])
    assert P.projection([1]).box_hull() == Box([0], [1])
    assert P.minkowski_sum(Box([0, 0], [0, 0])).box_hull() == Box([0, 0], [1e10, 1])
    # a corner dropped in a slanted direction
    T = Polytope.from_vertices([[0, 0], [1e10, 1e10], [5e9, 5e9 + 0.6]])
    for S in (T, T.minkowski_sum(Box([0, 0], [0, 0]))):
        assert S.affine_image([[1, -1]]).box_hull().lo[0] <= -0.5
    Q = Polytope.from_vertices([[1e20], [2e20]])
    assert copy.copy(Q).box_hull() == Q.box_hull() == Box([1e20], [2e20])


def test_frames_do_not_add_cells():
    G = RectangularPartition([np.arange(-3.0, 4)] * 2)
    unit = Polytope.from_box(Box([0, 0], [1, 1]))
    same = FramePartition(Frame.identity(2), G)
    assert np.array_equal(same.cells_meeting(unit), G.cells_meeting(unit))
    # an unbounded strip along a direction that the frame has only up to rounding
    c = np.cos(np.pi / 4)
    G = RectangularPartition([np.linspace(-5, 5, 11)] * 2)
    turned = FramePartition(Frame.linear([[c, np.sin(np.pi / 4)], [-np.sin(np.pi / 4), c]]), G)
    cells = turned.cells_meeting(Polytope([[1, 1], [-1, -1]], [1, 1]))
    assert len(cells) == 20


def test_numbers_near_the_end_of_the_range():
    B = Polytope([[1e-310], [1], [-1]], [1, 1, 1]).box_hull()
    assert B == Box([-1], [1])
    P = Polytope.from_vertices([[1e-200], [2e-200]])
    assert P._upper_bounds([[1e-200]])[0] > 0
    assert Polytope.from_vertices([[1e200], [2e200]])._upper_bounds([[-1e200]])[0] < -1e300


def test_sums_are_rounded_up_to_the_end_of_the_range():
    top = np.finfo(float).max
    a, b = np.array([1.5 * 2.0**971, -top, 1.0, np.inf]), np.array([-top, -top, 1e-20, 1.0])
    s = _add_up(a, b)
    assert all(Fraction(z) >= Fraction(x) + Fraction(y) for x, y, z in zip(a[:3], b[:3], s[:3]))
    assert s[1] == -top and s[3] == np.inf
    assert _add_up(np.array([1.0]), np.array([2.0]))[0] == 3.0


# ------------------------------------------------------------ emptiness and support function
def far_interval():
    """1e-10 x <= -1, -x <= 1e11: the interval [-1e11, -1e10]."""
    return Polytope([[1e-10], [-1]], [-1, 1e11])


def test_a_set_with_points_is_not_called_empty():
    P = far_interval()
    assert not P.is_empty()
    B = P.box_hull()
    assert B.lo[0] == -1e11 and -1.0000001e10 <= -1e10 <= B.hi[0] < -0.9999999e10
    assert P.meets_boxes([[-1e11], [-2e10]], [[-9e10], [-1.5e10]]).all()
    G = RectangularPartition([[-1e11, -5e10, 0, 5e10]])
    assert list(FramePartition(Frame.identity(1), G).cells_meeting(P)) == [0, 1]
    assert P.difference(Box([0], [1]))
    assert not Polytope.from_box(Box([-1], [1])).contains_set(P)


@pytest.mark.parametrize("seed", range(3))
def test_empty_only_with_a_proof(seed):
    """Random sets of very different scales: never empty with a point inside (exact), and the
    empty ones are still recognised."""
    rng = np.random.default_rng(seed)
    points = proven = 0
    for _ in range(120):
        n = int(rng.integers(1, 5))
        m = int(rng.integers(n + 1, 3 * n + 5))
        units = 10.0 ** rng.uniform(-6, 6, n)
        H = rng.normal(size=(m, n)) / units * 10.0 ** rng.uniform(-3, 3, (m, 1))
        x = rng.normal(size=n) * units
        size = np.abs(H) @ np.abs(x)
        k = H @ x + (rng.exponential(size=m) * (rng.random(m) < 0.5) + 1e-12) * size
        assert not Polytope(H, k).is_empty()
        assert np.all(Polytope(H, k).meets_boxes([x], [x]))
        points += 1
        # one more row that contradicts a positive combination of the others by 10 %
        y = rng.exponential(size=m)
        E = Polytope(np.vstack([H, -(y @ H)]), np.append(k, -(y @ k) - 0.1 * (y @ np.abs(k))))
        proven += E.is_empty()
    assert points == 120 and proven >= 117


def test_flat_and_empty_sets_with_ordinary_numbers():
    assert Polytope([[1, 0], [-1, 0]], [-1, -1]).is_empty()
    assert Polytope(np.zeros((0, 2)), [], [[1, 1], [1, 1]], [0, 1]).is_empty()
    assert Polytope([[0.0, 0.0]], [-1.0]).is_empty()
    assert Polytope(np.zeros((0, 2)), [], [[0, 0]], [1]).is_empty()
    assert not Polytope(np.zeros((0, 2)), [], [[1 / 3, 0.1], [1, 0.3]], [0.1, 0.3]).is_empty()
    # rows that are parallel only up to rounding meet far away, beyond the other rows
    X = Polytope.from_vertices(np.random.default_rng(0).normal(size=(12, 3)))
    wide = X.minkowski_sum(Box(-0.1 * np.ones(3), 0.1 * np.ones(3)))
    assert X.difference(wide) == []


def test_empty_when_the_solver_fails(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("linear program failed: test")

    monkeypatch.setattr(polytope_module, "_lp", broken)
    assert not Polytope([[1], [-1]], [1, 1]).is_empty()
    assert Polytope([[1], [-1]], [-2, 1]).is_empty()


def test_support_is_never_too_small():
    P = tiny_coefficient()
    assert 2 <= P.support([[1, 0]])[0] < 2 + 1e-12 and P.support([[-1, 0]])[0] == 1
    # so the set is not called part of a smaller one, and shrinking leaves enough room
    assert not Polytope([[1, 0]], [1]).contains_set(P)
    small = Polytope([[1, 0]], [3]).pontryagin_difference(P)
    assert 1 - 1e-12 < small.k[0] <= 1
    assert Polytope.full(1).support([[1]])[0] == np.inf
    assert Polytope.empty(1).support([[1]])[0] == -np.inf


def test_a_needed_row_is_not_removed():
    """u1 <= 1.5 cuts the set of ``tiny_coefficient``, although the solver sees u1 <= 1."""
    P = tiny_coefficient()
    Q = Polytope(np.vstack([P.H, [1, 0]]), np.append(P.k, 1.5))
    assert any(np.array_equal(h, [1, 0]) for h in Q.minimal().H)
    # and the part beyond it is not missing from the difference
    assert P.difference(Polytope([[1, 0]], [1.5]))


def test_a_clear_gap_is_seen_next_to_large_numbers():
    """The solver's tolerance is absolute: with right sides of 1e8 its first proposal
    overlooks a gap of 1, and the proof needs the refined one."""
    assert Polytope([[1, 0], [-1, 0], [0, 1], [0, -1]], [0, -1, 1e8, 1e8]).is_empty()
    assert Polytope([[1.0], [-1.0]], [1e5, -1e5 - 0.01]).is_empty()
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(1, 4))
        H = np.vstack([rng.normal(size=(5, n)), np.eye(n), -np.eye(n)])
        c = rng.normal(size=n) * 10.0 ** rng.uniform(3, 7)
        X = Polytope(H, H @ c + 1.0)
        g = rng.normal(size=n)
        g /= np.linalg.norm(g)
        top = X.support(g)[0]
        assert X.intersection(Polytope(-g[None], [-(top + 1e-3)])).is_empty()
        assert not X.intersection(Polytope(-g[None], [-(top - 1e-3)])).is_empty()


def test_operations_on_a_set_the_solver_calls_empty():
    """{1e-10 x <= -1, -x <= 1e11}, the interval [-1e11, -1e10]."""
    P = Polytope([[1e-10], [-1.0]], [-1.0, 1e11])
    np.testing.assert_allclose(np.sort(P.vertices()[:, 0]), [-1e11, -1e10])
    c, r = P.chebyshev_ball()
    np.testing.assert_allclose([c[0], r], [-5.5e10, 4.5e10])
    np.testing.assert_allclose(P.volume(), 9e10)
    B = P.affine_image([[1.0], [1.0]]).box_hull()
    np.testing.assert_allclose([B.lo, B.hi], [[-1e11] * 2, [-1e10] * 2])


def test_cutting_beside_a_large_polytope():
    """A hyperplane that misses the set by little leaves one cell, without an error."""
    rng = np.random.default_rng(4)
    for _ in range(10):
        n = int(rng.integers(2, 5))
        s = 10.0 ** rng.uniform(2, 5)
        H = np.vstack([rng.normal(size=(6, n)), np.eye(n), -np.eye(n)])
        X = Polytope(H, H @ (rng.normal(size=n) * s) + s)
        g = rng.normal(size=n)
        cells, _ = polytope_module.arrangement_cells(
            X, g[None], [-(X.support(g)[0] + 10.0 ** rng.uniform(-7, -1))]
        )
        assert len(cells) == 1


def test_unbounded_sets_whose_rows_differ_by_rounding():
    """0.3 is not three times 0.1 in floating point, so the support function is infinite;
    the tests with a tolerance still take the two half-planes for equal."""
    X, Y = Polytope([[0.1, 0.3]], [1.0]), Polytope([[0.3, 0.9]], [3.0])
    assert Y.contains_set(X) and X.contains_set(Y)
    assert X.difference(Y) == [] and Y.difference(X) == []
    assert X.intersection(Y).minimal().n_rows == 1
    assert not Polytope([[0.1, 0.31]], [1.0]).contains_set(X)


def test_difference_with_a_slightly_larger_set_is_empty():
    rng = np.random.default_rng(5)
    for _ in range(10):
        n = int(rng.integers(3, 5))
        H = np.vstack([rng.normal(size=(6, n)), np.eye(n), -np.eye(n)])
        X = Polytope(H, np.ones(len(H)))
        assert X.difference(Polytope(H, 1 + 2e-7 * np.linalg.norm(H, axis=1))) == []


def test_nearly_parallel_rows_do_not_count_as_parallel():
    """Two rows with an angle of 1e-12 have multipliers near 1e12; what they leave over is not
    rounding."""
    X = Polytope([[-0.7000000000001999, 0.4999999999995, -8e-13], [0.7, -0.5, 0]], [1e-12, 0])
    x = np.array([-7.142857142857143, -10, 6.7851400136688005])
    Y = Polytope([[-0.2, -0.5, -0.8]], [1.0004])
    assert X.contains(x) and not Y.contains(x)
    assert not Y.contains_set(X)


def test_minimal_keeps_a_row_with_tiny_numbers():
    P = Polytope([[1e-15], [-1.0]], [1.0, 0.0]).minimal()
    np.testing.assert_allclose([P.box_hull().lo[0], P.box_hull().hi[0]], [0, 1e15])
    Q = Polytope(np.zeros((0, 2)), [], [[1.0, 0], [0, 1e-11]], [1.0, 1e-11]).minimal()
    np.testing.assert_allclose(Q.box_hull().hi, [1, 1])


# ------------------------------------------------------------------ hulls of large sets (F-522)


@pytest.mark.parametrize("size", [1.0, 1e4, 1e8, 1e11, 1e15])
def test_a_hull_keeps_its_sides_at_every_size(size):
    """The rows alone (without the points given) must hold the set in, in every direction."""
    a = 2 * np.pi * np.arange(1000) / 1000
    turn = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    cube = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    square = cube[::2, :2]
    for V, sides in (
        (square, 4),
        (square * [1, 1e-6], 4),
        (np.c_[np.cos(a), np.sin(a)], 1000),
        (cube, 6),
        (cube @ turn, 6),
    ):
        V = size * V
        P = Polytope.from_vertices(V)
        assert P.n_rows == sides
        D = np.random.default_rng(1).normal(size=(4, V.shape[1]))
        rows = Polytope(P.H, P.k, P.H_eq, P.k_eq).support(D)
        np.testing.assert_allclose(rows, (D @ V.T).max(axis=1), rtol=1e-9)


def test_inclusion_in_a_large_square():
    """One of the four sides was left, so a segment at height 1e13 counted as inside."""
    P = Polytope.from_vertices(1e11 * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]))
    assert P.contains_set(Box([-1e11, -1e11], [1e11, 1e11]))
    assert not P.contains_set(Polytope.from_vertices([[0, 1e13], [1, 1e13]]))
    for x in ([0, 1.001e11], [0, -1.001e11], [1.001e11, 0], [-1.001e11, 0]):
        assert not P.contains(x)
        assert not P.contains_set(Box(x, x))


def test_a_large_polygon_has_all_its_corners():
    """1000 corners at radius 1e8: 324 sides were lost, and points 490 and more outside accepted."""
    a = 2 * np.pi * np.arange(1000) / 1000
    P = Polytope.from_vertices(1e8 * np.c_[np.cos(a), np.sin(a)])
    b = a + np.pi / 1000  # the middle of each side, at radius 1e8 * cos(pi / 1000)
    middle = 1e8 * np.cos(np.pi / 1000) * np.c_[np.cos(b), np.sin(b)]
    assert P.contains(middle * (1 - 1e-8)).all()
    assert not P.contains(middle * (1 + 1e-8)).any()


@pytest.mark.parametrize("length, width", [(1e4, 0.003), (1e5, 0.3), (1e6, 30)])
def test_a_flat_rhombus_keeps_its_sides(length, width):
    """Sides at a small angle were taken for one already at sizes of 1e4."""
    P = Polytope.from_vertices([[length, 0], [-length, 0], [0, width], [0, -width]])
    assert P.n_rows == 4
    assert not P.contains([-10 * length, 10 * width])
