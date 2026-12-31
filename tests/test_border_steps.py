"""Steps that end at the border of the state set X (finding F-525): a pair whose computed step
ends outside X is refused, also when only the last digit is outside, and a step that ends
exactly on the border is kept."""

import numpy as np
import pytest

from ddma import RectangularPartition, safety
from ddma.core import Box, BoxMeasurement, build_knowledge_abstraction, build_measured_abstraction
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.core.geometry.sets import boxes_inside, unwiden, widen
from ddma.core.system.symmetry import PlanarRigidSymmetry, SymmetricOracle, TranslationSymmetry
from ddma.methods.embedding import (
    EmbeddingSystem,
    build_embedding_abstraction,
    jacobian_bound_inclusion,
    natural_inclusion,
)
from ddma.methods.gp_abstraction import AffineImage, GPOracle
from ddma.methods.interval_reachability import MixedMonotoneReachability, MonotoneReachability
from ddma.methods.jacobian_image import JacobianBoundImage, build_jacobian_bound_abstraction
from ddma.methods.mixed_monotone import build_mixed_monotone_abstraction, sign_stable_decomposition
from ddma.methods.symbolic import build_box_abstraction


def linear(a):
    """x+ = a x + u."""
    return lambda x, u, w=None: a * x + u


def _mixed(a, X, U, cells):
    d = sign_stable_decomposition(linear(a), np.eye(1))
    return build_mixed_monotone_abstraction(d, X, U, [cells])


def _jacobian(a, X, U, cells):
    return build_jacobian_bound_abstraction(
        JacobianBoundImage(linear(a), [[a]], [[a]]),
        X,
        U,
        cells if isinstance(cells, RectangularPartition) else [cells],
    )


def _programs(a, X, U, cells):
    image = JacobianBoundImage(linear(a), [[a]], [[a]], final="lp")
    return build_jacobian_bound_abstraction(image, X, U, [cells])


def _embedded_jacobian(a, X, U, cells):
    F = jacobian_bound_inclusion(JacobianBoundImage(linear(a), [[a]], [[a]]), n_u=1)
    return build_embedding_abstraction(EmbeddingSystem(F, X=X), X, U, [cells])


def _monotone(a, X, U, cells):
    return build_oracle_abstraction(MonotoneReachability(linear(a), eps=[0]), X, U, [cells])


def _tira(a, X, U, cells):
    from ddma.methods.interval_reachability import JacobianBounds

    b = JacobianBounds([[a]], [[a]])
    return build_oracle_abstraction(MixedMonotoneReachability(linear(a), b), X, U, [cells])


def _embedding(a, X, U, cells):
    E = EmbeddingSystem(natural_inclusion(linear(a), 1, 1), X=X)
    return build_embedding_abstraction(E, X, U, [cells])


def _gaussian(a, X, U, cells):
    known = AffineImage(np.array([[a]]), np.array([[1.0]]), np.zeros(1))
    return build_oracle_abstraction(GPOracle(known, [], [0.0]), X, U, [cells])


BUILDERS = [_mixed, _jacobian, _programs, _embedded_jacobian, _monotone, _tira, _embedding]


@pytest.mark.parametrize("build", BUILDERS)
def test_no_enabled_corner_leaves_X(build):
    """Random growing maps whose inputs just hold the border: no corner of an enabled cell is
    computed outside X. With the old tolerance (a relative 2e-12) this fails."""
    rng = np.random.default_rng(1)
    border = 0
    for _ in range(60):
        a, L = round(rng.uniform(0.8, 1.5), 2), round(rng.uniform(0.3, 3.0), 1)
        U = np.unique(np.round(np.linspace(-1, 1, 5) * (a - 1) * L, 3) + 0.0)[:, None]
        A = build(a, Box([-L], [L]), U, int(rng.integers(5, 30)))
        e = A.X.edges[0]
        for corner in (e[:-1], e[1:]):
            y = a * corner[:, None] + U[:, 0]
            assert np.all(np.abs(y[A.enabled]) <= L)
            border += np.sum((np.abs(y) > L) & (np.abs(y) <= L + 1e-12))
    assert border > 5  # the case occurs


@pytest.mark.parametrize("build", BUILDERS + [_gaussian])
def test_a_step_that_ends_on_the_border_is_kept(build):
    """x+ = x: every step ends in its own cell, so all of X can be kept safe."""
    A = build(1.0, Box([0.0], [1.0]), np.zeros((1, 1)), 4)
    assert A.enabled.all()
    assert safety(A, np.ones(4, bool)).domain.all()


def test_the_state_that_left():
    """x+ = 1.3 x + u on [-0.3, 0.3] with u = 0.09: exactly, -0.3 stays where it is, but it is
    computed one digit outside, where the controller has no input."""
    assert 1.3 * -0.3 + 0.09 == -0.30000000000000004
    for build in BUILDERS:
        assert not build(1.3, Box([-0.3], [0.3]), np.array([[0.09]]), 6).enabled[0, 0]


def test_a_box_image_without_a_margin_gets_no_tolerance():
    """Boxes that are not said to be widened must lie in X as they are."""
    X, u = Box([0.0], [1.0]), np.zeros((1, 1))

    def image(lo, hi, u):
        return widen(lo, hi, 1e-12)

    assert not build_box_abstraction(image, X, u, [4]).enabled[[0, 3], 0].any()
    assert build_box_abstraction(image, X, u, [4], margin=1e-12).enabled.all()
    # a partition whose edges miss X by rounding: the successors must lie in the cells
    P = RectangularPartition([[0.0, 0.5, 1.0 - 5e-13]])
    A = build_box_abstraction(lambda lo, hi, u: (lo, np.where(hi > 0.6, 1.0, hi)), X, u, P)
    assert A.enabled[0, 0] and not A.enabled[1, 0]


def test_measured_states_and_memory():
    """The two builders for states read with an error use the same test."""
    X, U = Box([-0.3], [0.3]), np.array([[0.09], [0.0]])
    grow = MonotoneReachability(linear(1.3), eps=[0])
    hold = MonotoneReachability(linear(1.0), eps=[0])
    m = BoxMeasurement(1, 0.0)
    assert not build_measured_abstraction(grow, m, X, U, [6]).enabled[0, 0]
    assert build_measured_abstraction(hold, m, X, U, [6]).enabled[:, 1].all()
    for oracle, p, kept in ((grow, 0, False), (hold, 1, True)):
        A = build_knowledge_abstraction(oracle, m, X, U, [6], [6])
        lo, _ = A.boxes(np.arange(A.n_states))
        first = np.flatnonzero(lo[:, 0] == -0.3)
        assert first.size and np.all(A.enabled[first, p] == kept)


def test_margin_of_moved_boxes():
    """A symmetric oracle takes the margin off, moves the box and puts it on again: cells far
    from the representative keep the exact border."""

    def image(step):
        o = MonotoneReachability(step, eps=[0, 0])
        t = TranslationSymmetry(2, axes=[0], step=0.25)
        return SymmetricOracle(o, t)

    def drift(x, u, w=None):
        return np.stack([x[:, 0] + u[:, 0], x[:, 1]], axis=1)

    X = Box([0.0, 0.0], [4.0, 1.0])
    A = build_oracle_abstraction(image(drift), X, np.array([[0.0], [0.25]]), [16, 4])
    col = np.arange(64).reshape(16, 4)
    assert A.enabled[:, 0].all()
    assert A.enabled[col[:15].ravel(), 1].all() and not A.enabled[col[15], 1].any()


def test_widen_and_unwiden():
    """``unwiden`` gives back the box, exactly for numbers above 1e-3 and never a smaller box
    beyond 1e-27; the border test separates neighbouring floating-point numbers."""
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(size=20_000) * 10 ** rng.uniform(-20, 6, 20_000), 0, 1, 2, 0.7, -0.7]
    x = x[:, None]
    lo, hi = unwiden(*widen(x, x, 1e-12), 1e-12)
    big = np.abs(x) > 1e-3
    assert np.array_equal(lo[big], x[big]) and np.array_equal(hi[big], x[big])
    assert np.all(lo <= x + 1e-27) and np.all(hi >= x - 1e-27)
    a, b = unwiden([-np.inf], [np.inf], 1e-12)
    assert a[0] == -np.inf and b[0] == np.inf
    X = x[big][:, None]
    assert boxes_inside(*widen(X, X, 1e-12), X, X, 1e-12).all()
    above, below = np.nextafter(X, np.inf), np.nextafter(X, -np.inf)
    assert not boxes_inside(*widen(X, above, 1e-12), X, X, 1e-12).any()
    assert not boxes_inside(*widen(below, X, 1e-12), X, X, 1e-12).any()
    assert not boxes_inside([[np.nan]], [[0.0]], [0.0], [1.0]).any()
    # the inverse is a closed form, so it holds for large margins too
    for m in (1e-5, 1e-3, 0.1):
        lo, hi = unwiden(*widen(X, X, m), m)
        assert np.allclose(lo, X, rtol=1e-14, atol=1e-16) and np.allclose(
            hi, X, rtol=1e-14, atol=1e-16
        )


def test_wrong_derivative_bounds_are_still_noticed():
    """f = 10 x with stated slopes in [0, 1]: the values found contradict the bounds."""
    image = JacobianBoundImage(linear(10.0), [[0.0]], [[1.0]])
    with pytest.raises(ValueError, match="empty or undefined"):
        build_jacobian_bound_abstraction(image, Box([-1.0], [1.0]), np.zeros((1, 1)), [40])


def test_partition_whose_edges_miss_X_by_rounding():
    """Edges i * (b / c) can end one digit past b: the cells' end is then the border."""
    for b, c in ((0.7, 3), (1.1, 6), (2.3, 11), (0.3, 7), (1.3, 14)):
        P = RectangularPartition([[i * (b / c) for i in range(c + 1)]])
        assert _jacobian(1.0, Box([0.0], [b]), np.zeros((1, 1)), P).enabled.all()


def test_clipped_range_of_a_learned_map_gets_the_margin_last():
    known = AffineImage(np.eye(1), np.eye(1), np.zeros(1))
    oracle = GPOracle(known, [], [0.0], clip={0: (0.0, 1 + 9e-13)})
    X = Box([0.0], [1.0])
    assert not build_oracle_abstraction(oracle, X, np.array([[0.1]]), [4]).enabled[3, 0]


def test_moved_boxes_far_from_their_representative():
    """The representative cell lies at 1e6, so its box carries a rounding error of 1e-10: the
    moved box near 0 still contains the exact successor."""
    from fractions import Fraction

    def step(x, u, w=None):
        return x + u

    rng = np.random.default_rng(3)
    lo, u = rng.uniform(0, 1, (200, 1)), rng.uniform(0, 1, (200, 1))
    oracle = SymmetricOracle(
        MonotoneReachability(step, eps=[0]), TranslationSymmetry(1, axes=[0], anchor=[1e6])
    )
    ylo, yhi = oracle.box_image(lo, lo, u)
    exact = [Fraction(a) + Fraction(b) for a, b in zip(lo[:, 0], u[:, 0])]
    assert all(Fraction(a) <= y <= Fraction(b) for a, y, b in zip(ylo[:, 0], exact, yhi[:, 0]))


def test_unbounded_and_mixed_axes_keep_their_own_border():
    """An unbounded or very long axis of X does not loosen the border of another axis."""
    U = np.array([[0.0], [0.9]])

    def shift(x, u, w=None):
        return x + u

    image = JacobianBoundImage(shift, np.eye(2), np.eye(2))
    for lo, hi, first in ((-np.inf, np.inf, [-1.0, 1.0]), (0.0, 1e6, [0.0, 1e6])):
        P = RectangularPartition([first, [-1.0, 0.0, 1.0, 2.0]])
        X = Box([lo, 0.0], [hi, 1.0])
        A = build_jacobian_bound_abstraction(image, X, U, P, cells_may_leave_X=True)
        assert not A.enabled[:, 1].any()


def test_large_terms_that_cancel():
    """Corner values near 1 from terms near 5e4: the box still holds the value found."""

    def f(x, u, w=None):
        return np.stack([83194.3 * x[:, 0] - 92148.0 * x[:, 1] + u[:, 0], 0 * x[:, 0]], axis=1)

    A = np.array([[83194.3, -92148.0], [0.0, 0.0]])
    lo, hi, u = np.zeros((1, 2)), np.full((1, 2), 0.59), np.array([[-49083.636999999995]])
    for final in ("vertices", "lp"):
        _, yhi = JacobianBoundImage(f, A, A, final=final).computed_box(lo, hi, u)
        assert yhi[0, 0] >= f(np.array([[0.59, 0.0]]), u)[0, 0]


def test_moved_boxes_with_a_large_fixed_coordinate():
    """A large coordinate that the translation leaves alone does not cost border cells."""

    def stay(x, u, w=None):
        return x + 0 * u

    oracle = SymmetricOracle(
        MonotoneReachability(stay, eps=[0, 0]), TranslationSymmetry(2, axes=[0], step=0.25)
    )
    X = Box([0.0, 3000.0], [1.0, 3001.0])
    assert build_oracle_abstraction(oracle, X, np.zeros((1, 1)), [4, 2]).enabled.all()


def test_learned_map_at_the_end_of_its_clipped_range():
    """0.1 + 0.2 passes the clip bound 0.3 by rounding: no error."""
    known = AffineImage(np.zeros((1, 1)), np.eye(1), np.zeros(1))
    oracle = GPOracle(known, [], [0.0], clip={0: (0.0, 0.3)})
    _, yhi = oracle.box_image([[0.0]], [[0.1]], [[0.1 + 0.2]])
    assert abs(yhi[0, 0] - 0.3) < 1e-11


def test_turned_boxes_with_large_positions():
    """Positions above 100 cost no border cells of a coordinate that the turn leaves alone."""

    def fly(x, u, w=None):
        step = 250 * np.stack([np.cos(x[:, 2]), np.sin(x[:, 2])], axis=1)
        return np.hstack([x[:, :2] + step, x[:, 2:]])

    def bounds(symmetric):
        J = np.zeros((4, 4))
        J[:2, 2] = 250.0
        image = JacobianBoundImage(fly, np.eye(4) - J, np.eye(4) + J)
        if symmetric:
            image = SymmetricOracle(image, PlanarRigidSymmetry(4, heading_step=np.pi / 4))
        lo = np.array([[1000.0, 1000.0, np.pi / 2, 0.1]])
        hi = np.array([[1500.0, 1500.0, 3 * np.pi / 4, 0.2]])
        lo, hi = image.box_image(lo, hi, np.zeros((1, 1)))
        return unwiden(lo, hi, 1e-12)[1][0, 3]

    assert bounds(False) == bounds(True) == 0.2
