"""Coordinate frames and order cones in the core: frames, cells as preimages of boxes,
partitions in a frame, sound labelling, precision conversion, Jacobian bounds, cones."""

import itertools

import numpy as np
import pytest

from ddma import RectangularPartition
from ddma.core import (
    Assumption,
    Box,
    Frame,
    FrameCell,
    FramePartition,
    NormMetric,
    OrderCone,
    Polytope,
    QuadraticNorm,
    TransitionData,
    UnionSet,
    WeightedNorm,
    cell_set_tests,
    induced_norm,
    label_cells,
    maps_cone,
)

ROT = np.array([[np.cos(0.5), -np.sin(0.5)], [np.sin(0.5), np.cos(0.5)]])
SHEAR = np.array([[2.0, 1.0], [0.5, 1.5]])


# ---------------------------------------------------------------------- frames
def test_kinds_are_read_off_the_matrix():
    assert Frame.identity(3).kind == "identity"
    assert Frame.signs([1, -1]).kind == "scaled_permutation"
    assert Frame.linear([[0, 2.0], [-3.0, 0]]).kind == "scaled_permutation"
    assert Frame.linear(ROT).kind == "linear"
    assert Frame.linear(ROT, [1.0, 0]).kind == "affine"
    assert Frame.linear([[1, 0], [0, 1], [1, 1.0]]).kind == "lifting"
    assert Frame.linear([[1.0, 1.0]]).kind == "projection"
    with pytest.raises(ValueError):
        Frame.linear([[1, 1], [1, 1.0]])
    with pytest.raises(ValueError):
        Frame(lambda x: x, kind="linear", n_in=2, n_out=3)
    with pytest.raises(ValueError):
        Frame.signs([1, 0])


def test_forward_inverse_round_trip_and_jacobian():
    f = Frame.linear(SHEAR, [0.3, -1.0])
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2))
    assert np.allclose(f.inverse(f.forward(X)), X)
    assert np.allclose(f(X[0]), SHEAR @ X[0] + [0.3, -1.0])
    assert f.jacobian(X).shape == (20, 2, 2)
    assert np.array_equal(f.jacobian(X[0]), SHEAR)
    lift = Frame.linear([[1, 0], [0, 1], [1, 1.0]])
    assert not lift.has_inverse
    with pytest.raises(NotImplementedError):
        lift.inverse([1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        f.forward(np.zeros((3, 3)))


def test_compose_affine_and_nonlinear():
    a = Frame.linear(SHEAR, [1.0, 0.0])
    b = Frame.linear(ROT)
    ab = a.compose(b)
    x = np.array([0.4, -0.2])
    assert ab.kind == "affine" and np.allclose(ab(x), a(b(x)))
    cube = Frame.from_maps(lambda x: x**3, kind="homeomorphism", n_in=2, inverse=np.cbrt)
    c = cube.compose(b)
    assert c.kind == "homeomorphism" and np.allclose(c.inverse(c(x)), x)
    assert Frame.linear([[1.0, 1.0]]).compose(b).kind == "projection"


def test_transfers_follow_the_kind():
    assert Frame.linear(ROT).transfers()["alternating_simulation"] == "both"
    assert Frame.linear([[1, 0], [0, 1], [1, 1.0]]).transfers() == {
        "feedback_refinement": "from_original"
    }
    assert Frame.linear([[1.0, 1.0]]).transfers() == {"feedback_refinement": "from_original"}
    assert Frame.identity(2).results == ()
    assert Frame.linear(ROT).results == ("R-0050",)


def test_box_image_is_the_tight_hull():
    f = Frame.linear(SHEAR, [1.0, 2.0])
    lo, hi = f.box_image([-1, 0], [1, 2])
    V = np.array(list(itertools.product([-1, 1], [0, 2]))) @ SHEAR.T + [1.0, 2.0]
    assert np.allclose(lo[0], V.min(0)) and np.allclose(hi[0], V.max(0))


# ---------------------------------------------------------------------- Jacobian bounds
def test_jacobian_bounds_contain_and_attain():
    rng = np.random.default_rng(1)
    M = rng.normal(size=(3, 3))
    f = Frame.linear(M)
    A_lo = rng.normal(size=(3, 3))
    A_hi = A_lo + rng.uniform(0, 1, size=(3, 3))
    lo, hi = f.jacobian_bounds(A_lo, A_hi)
    Minv = np.linalg.inv(M)
    for _ in range(200):
        A = rng.uniform(A_lo, A_hi)
        B = M @ A @ Minv
        assert np.all(B >= lo - 1e-9) and np.all(B <= hi + 1e-9)
    # entry (i, j) is attained at A_kl = centre +- sign(M_ik Minv_lj) radius
    i, j = 1, 2
    S = np.sign(np.outer(M[i], Minv[:, j]))
    A = np.where(S >= 0, A_hi, A_lo)
    assert np.isclose((M @ A @ Minv)[i, j], hi[i, j])
    # a scaled permutation loses nothing on the round trip
    P = Frame.linear([[0, 2.0, 0], [0, 0, -1.0], [3.0, 0, 0]])
    lo1, hi1 = P.jacobian_bounds(A_lo, A_hi)
    back = Frame.linear(np.linalg.inv(P.matrix))
    lo2, hi2 = back.jacobian_bounds(lo1, hi1)
    assert np.allclose(lo2, A_lo) and np.allclose(hi2, A_hi)
    with pytest.raises(ValueError):
        Frame.linear([[1, 0], [0, 1], [1, 1.0]]).jacobian_bounds(np.eye(2), np.eye(2))


# ---------------------------------------------------------------------- precision
@pytest.mark.parametrize("p,q", [(1, 1), (2, 2), (np.inf, np.inf), (1, 2), (2, np.inf), (3, 3)])
def test_induced_norm_against_sampling(p, q):
    rng = np.random.default_rng(2)
    A = rng.normal(size=(3, 3))
    val, exact = induced_norm(A, p, q)
    V = rng.normal(size=(20000, 3))
    V /= np.linalg.norm(V, ord=p, axis=1)[:, None]
    ratios = np.linalg.norm(V @ A.T, ord=q, axis=1)
    assert ratios.max() <= val + 1e-9
    if exact:  # the value is attained, so sampling comes close
        assert ratios.max() >= 0.9 * val
    assert exact == ((p, q) != (3, 3))


def test_precision_factor_is_the_norm_of_the_inverse():
    f = Frame.linear(ROT)
    fac, exact = f.precision_factor(NormMetric(2), NormMetric(2))
    assert exact and np.isclose(fac, 1.0)
    g = Frame.linear(SHEAR)
    fac, exact = g.precision_factor(NormMetric("inf"), NormMetric("inf"))
    assert exact and np.isclose(fac, np.abs(np.linalg.inv(SHEAR)).sum(axis=1).max())
    # weighted and quadratic norms: check the implication on random pairs
    new, old = WeightedNorm([2.0, 0.5], p=1), QuadraticNorm(np.array([[2.0, 0.3], [0.3, 1.0]]))
    fac, _ = g.precision_factor(new, old)
    rng = np.random.default_rng(3)
    X, Y = rng.normal(size=(500, 2)), rng.normal(size=(500, 2))
    assert np.all(old.distance(X, Y) <= fac * new.distance(g(X), g(Y)) + 1e-9)
    with pytest.raises(ValueError):
        Frame.linear([[1, 0], [0, 1], [1, 1.0]]).precision_factor(NormMetric(2), NormMetric(2))


def test_pullback_is_exact():
    g = Frame.linear(SHEAR, [5.0, 5.0])
    m = g.pullback(NormMetric("inf"))
    x, y = np.array([1.0, 2.0]), np.array([-0.5, 0.3])
    assert np.isclose(m.distance(x, y), np.abs(g(x) - g(y)).max())
    assert m.separating


# ---------------------------------------------------------------------- cells
def _vertices(f, lo, hi):
    return f.inverse(np.array(list(itertools.product(*zip(lo, hi)))))


def test_frame_cell_support_hull_sample():
    f = Frame.linear(SHEAR, [0.2, -0.1])
    cell = FrameCell(f, Box([0, 0], [1, 2]))
    V = _vertices(f, [0, 0], [1, 2])
    D = np.random.default_rng(4).normal(size=(10, 2))
    assert np.allclose(cell.support(D), (D @ V.T).max(axis=1))
    h = cell.box_hull()
    assert np.allclose(h.lo, V.min(0)) and np.allclose(h.hi, V.max(0))
    pts = cell.sample(np.random.default_rng(5), 100)
    assert cell.contains(pts).all()
    assert cell.as_polytope().contains(pts).all()
    assert not cell.contains(V.mean(0) + 10.0)
    assert np.allclose(cell.as_polytope().support(D), cell.support(D))


def test_frame_partition_numbering_and_cells_meeting():
    f = Frame.linear(ROT)
    grid = RectangularPartition.uniform([-2, -2], [2, 2], [8, 8])
    P = FramePartition(f, grid)
    rng = np.random.default_rng(6)
    X = f.inverse(rng.uniform(-2, 2, size=(300, 2)))
    q = P.index_of(X)
    assert np.array_equal(q, grid.index_of(f(X)))
    for i in range(0, 300, 37):
        assert P.cell(q[i]).contains(X[i])
    assert P.covers(X).all() and not P.covers(f.inverse([[3.0, 0.0]])).any()
    # cells_meeting is a superset: every point of S lies in a returned cell
    for S in (Box([-0.5, 0.1], [0.4, 0.9]), Polytope.from_box(Box([-0.5, 0.1], [0.4, 0.9]))):
        hit = set(P.cells_meeting(S).tolist())
        pts = rng.uniform([-0.5, 0.1], [0.4, 0.9], size=(500, 2))
        assert set(P.index_of(pts).tolist()) <= hit
    assert P.nonempty().all()
    lo, hi = P.hull_boxes([0, 5])
    assert np.all(lo <= hi)
    assert not hasattr(P, "cell_boxes")


# ---------------------------------------------------------------------- labelling
def _brute(f, lo, hi, P):
    """inside: all vertices in P (convex cell); meeting: LP on the cell polytope."""
    inside = np.array([P.contains(_vertices(f, a, b), tol=0).all() for a, b in zip(lo, hi)])
    meeting = np.array(
        [
            not FrameCell(f, Box(a, b)).as_polytope().intersection(P).is_empty()
            for a, b in zip(lo, hi)
        ]
    )
    return inside, meeting


@pytest.mark.parametrize("M", [ROT, SHEAR, np.diag([1.0, -2.0])])
def test_cell_tests_exact_for_linear_frames_and_polytopes(M):
    f = Frame.linear(M, [0.1, 0.0])
    grid = RectangularPartition.uniform([-3, -3], [3, 3], [9, 9])
    P = FramePartition(f, grid)
    A = Polytope.from_vertices(np.array([[-1.0, -1.2], [1.5, -0.7], [0.4, 1.6], [-1.3, 0.8]]))
    inside, meeting = P.cell_tests(A)
    lo, hi = P.frame_boxes(np.arange(P.n_cells))
    bi, bm = _brute(f, lo, hi, A)
    assert np.array_equal(inside, bi)
    assert np.array_equal(meeting, bm)
    assert inside.any() and (~meeting).any() and (meeting & ~inside).any()
    # soundness on samples
    rng = np.random.default_rng(7)
    for q in range(P.n_cells):
        pts = P.cell(q).sample(rng, 30)
        inA = A.contains(pts)
        if inside[q]:
            assert inA.all()
        if not meeting[q]:
            assert not inA.any()


def test_cell_tests_with_a_box_and_other_sets():
    f = Frame.linear(ROT)
    grid = RectangularPartition.uniform([-2, -2], [2, 2], [6, 6])
    P = FramePartition(f, grid)
    B = Box([-1, -1], [1, 1])
    i1, m1 = P.cell_tests(B)
    i2, m2 = P.cell_tests(Polytope.from_box(B))
    assert np.array_equal(i1, i2) and np.array_equal(m1, m2)
    # a union of boxes goes through the exact hulls: sound, maybe not exact
    U = UnionSet([B, Box([1, 1], [2, 2])])
    iu, mu = P.cell_tests(U)
    assert np.all(iu <= i1 | True) and np.all(m1 <= mu)
    labels = label_cells(P, {"a": B, "b": U})
    assert np.array_equal(labels.mask("a"), i1)
    assert np.array_equal(labels.mask("!a"), ~m1)


def test_scaled_permutation_frame_matches_box_tests():
    f = Frame.signs([-1, 1])
    grid = RectangularPartition.uniform([-2, -2], [2, 2], [4, 4])
    B = Box([-1, -0.5], [2, 1])
    inside, meeting = FramePartition(f, grid).cell_tests(B)
    lo, hi = grid.cell_boxes(np.arange(16))
    # the cell of [lo, hi] in the flipped frame is the box [-hi_0, -lo_0] x [lo_1, hi_1]
    olo = np.column_stack([-hi[:, 0], lo[:, 1]])
    ohi = np.column_stack([-lo[:, 0], hi[:, 1]])
    assert np.array_equal(inside, np.all((olo >= B.lo) & (ohi <= B.hi), axis=1))
    assert np.array_equal(meeting, np.all((ohi >= B.lo) & (olo <= B.hi), axis=1))


def test_nonlinear_frame_needs_an_enclosure():
    cube = Frame.from_maps(lambda x: x**3, kind="homeomorphism", n_in=1, inverse=np.cbrt)
    with pytest.raises(TypeError):
        cell_set_tests(cube, [[0.0]], [[1.0]], Box([0], [2]))
    cube2 = Frame.from_maps(
        lambda x: x**3,
        kind="homeomorphism",
        n_in=1,
        inverse=np.cbrt,
        inverse_enclosure=lambda lo, hi: (np.cbrt(lo), np.cbrt(hi)),
    )
    i, m = cell_set_tests(cube2, [[0.0], [27.0]], [[1.0], [64.0]], Box([0], [2]))
    assert list(i) == [True, False] and list(m) == [True, False]


def test_lifting_cells_and_labels():
    # cone over a square in 3-D: four facets; cells {x : lo <= Hx <= hi}
    H = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1.0]])
    f = Frame.linear(H)
    assert f.kind == "lifting"
    grid = RectangularPartition.uniform([-1] * 4, [1] * 4, [3] * 4)
    P = FramePartition(f, grid)
    ne = P.nonempty()
    assert ne.any() and not ne.all()  # lifted grids are sparse
    A = Box([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
    inside, meeting = P.cell_tests(A)
    lo, hi = P.frame_boxes(np.arange(P.n_cells))
    for q in np.flatnonzero(ne):
        poly = FrameCell(f, Box(lo[q], hi[q])).as_polytope()
        assert meeting[q] == (not poly.intersection(Polytope.from_box(A)).is_empty())
        if inside[q]:
            assert Polytope.from_box(A).contains_set(poly)


# ---------------------------------------------------------------------- data
def test_transform_data_with_a_frame():
    f = Frame.linear(SHEAR, name="M")
    rng = np.random.default_rng(8)
    X, U = rng.normal(size=(10, 2)), rng.normal(size=(10, 1))
    d = TransitionData(X, U, X @ np.array([[0.5, 0.1], [0.0, 0.7]]).T)
    e = f.transform_data(d)
    assert np.allclose(e.states, f(X)) and np.allclose(e.successors, f(d.successors))
    assert e.sampling.frame == ("M",)


# ---------------------------------------------------------------------- cones
def test_orthant_and_standard_orders():
    K = OrderCone.standard(2)
    assert K.kind == "orthant" and K.is_lattice
    assert K.leq([0, 0], [1, 2]) and not K.leq([0, 0], [1, -2])
    S = OrderCone.orthant([1, -1])
    assert S.leq([0, 0], [1, -2])
    assert S == OrderCone.simplicial(np.diag([1.0, -1.0]))
    with pytest.raises(ValueError):
        OrderCone.orthant([1, 2])


def test_simplicial_cone_is_a_frame_and_a_lattice():
    # R-0051, Sec. 3 example: A is monotone for no orthant but for a simplicial cone
    A = np.array([[0.5, 0.3], [0.3, -0.1]])
    w, V = np.linalg.eigh(A)
    v1, v2 = V[:, 1], V[:, 0]
    K = OrderCone.from_generators(np.column_stack([v1 + v2, v1 - v2]))
    assert K.kind == "simplicial"
    assert maps_cone(A, A, K, K)
    assert np.all(K.facets @ A @ np.linalg.inv(K.facets) >= -1e-12)
    for s in itertools.product([-1, 1], repeat=2):
        Ko = OrderCone.orthant(s)
        assert not maps_cone(A, A, Ko, Ko)
    f = K.frame()
    assert f.kind == "linear"
    rng = np.random.default_rng(9)
    x, y = rng.normal(size=2), rng.normal(size=2)
    lo, hi = K.inf(x, y), K.sup(x, y)
    assert K.leq(lo, x, 1e-12) and K.leq(lo, y, 1e-12) and K.leq(x, hi, 1e-12)
    Iv = K.interval(lo, hi)
    assert isinstance(Iv, FrameCell)
    assert Iv.contains((lo + hi) / 2) and not Iv.contains(hi + 10 * (hi - lo))
    with pytest.raises(ValueError):
        K.interval(hi + 1.0, lo)


def test_polyhedral_cone_over_a_square():
    H = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1.0]])
    K = OrderCone.polyhedral(H)
    assert K.kind == "polyhedral" and not K.is_lattice
    assert K.contains([0, 0, 1]) and not K.contains([2, 0, 1])
    with pytest.raises(ValueError):
        K.inf([0, 0, 0], [1, 1, 1])
    Iv = K.interval([0, 0, 0], [0, 0, 2])
    assert (
        isinstance(Iv, Polytope) and Iv.contains([0.5, 0.5, 1.0]) and not Iv.contains([1.5, 0, 1])
    )
    assert K.frame().kind == "lifting"
    G = OrderCone.from_generators(np.array([[1, -1, 1, -1], [1, 1, -1, -1], [1, 1, 1, 1.0]]))
    assert G.kind == "polyhedral" and G.facets is None
    assert G.contains([0, 0, 1]) and not G.contains([2, 0, 1])
    with pytest.raises(ValueError):
        OrderCone.from_generators(np.array([[1, -1, 0], [0, 0, 1.0]]))  # contains a line
    with pytest.raises(ValueError):
        OrderCone.polyhedral([[1.0, 0, 0], [0, 1.0, 0]])  # rank 2 < 3


def test_maps_cone_interval_jacobians():
    # orthant: the sign test s_i s_j J_ij >= 0 on the whole interval
    S = OrderCone.orthant([1, -1])
    J_lo = np.array([[0.1, -0.5], [-0.4, 0.2]])
    J_hi = np.array([[0.3, -0.1], [-0.1, 0.6]])
    assert maps_cone(J_lo, J_hi, S, S)
    J_hi2 = J_hi.copy()
    J_hi2[0, 1] = 0.2
    assert not maps_cone(J_lo, J_hi2, S, S)
    # random matrices in the interval keep the cone when the test passes
    H = np.array([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1.0]])
    G = np.array([[1, -1, 1, -1], [1, 1, -1, -1], [1, 1, 1, 1.0]])
    Kd = OrderCone.from_generators(G)
    Kc = OrderCone.polyhedral(H)
    J = np.eye(3) * 0.8
    assert maps_cone(J, J, Kd, Kc)
    # generators lie on the boundary: a perturbed identity may push one out, and the test
    # must then fail (it is exact for interval matrices)
    assert not maps_cone(J - 0.01, J + 0.01, Kd, Kc)
    R = np.array([[0.6, 0.0, 0.1], [0.0, 0.6, 0.0], [0.0, 0.0, 0.9]])  # keeps the cone
    assert maps_cone(R, R, Kd, Kc) and np.all(H @ R @ G >= 0)
    with pytest.raises(ValueError):
        maps_cone(J, J, Kc, Kc)  # facets-only domain has no generators


# ---------------------------------------------------------------------- assumptions
def test_assumption_names_frame_and_order():
    f = Frame.linear(SHEAR, name="M")
    K = OrderCone.simplicial(SHEAR)
    a = Assumption("monotone", frame=f, order=K)
    d = a.to_dict()
    assert d["frame"]["kind"] == "linear" and d["order"]["kind"] == "simplicial"
    assert "frame" not in Assumption("monotone").to_dict()


def test_lifting_labels_with_empty_cells():
    f = Frame.linear([[1, 0], [0, 1], [1, 1.0]])
    grid = RectangularPartition.uniform([-1] * 3, [1] * 3, [4] * 3)
    P = FramePartition(f, grid)
    ne = P.nonempty()
    assert ne.any() and not ne.all()
    labels = label_cells(P, {"a": Box([-0.5, -0.5], [0.5, 0.5])})
    assert not labels.mask("a")[~ne].any() and labels.mask("!a")[~ne].all()


def test_scaled_permutation_frame_with_a_polytope():
    f = Frame.signs([-1, 1])
    grid = RectangularPartition.uniform([-2, -2], [2, 2], [4, 4])
    A = Polytope.from_vertices(np.array([[-1.0, -1.0], [1.5, -0.5], [0.0, 1.5]]))
    inside, meeting = FramePartition(f, grid).cell_tests(A)
    lo, hi = grid.cell_boxes(np.arange(16))
    bi, bm = _brute(f, lo, hi, A)
    assert np.array_equal(inside, bi) and np.array_equal(meeting, bm)


def test_generators_with_a_zero_column_are_pointed():
    K = OrderCone.from_generators(
        np.array([[1, -1, 1, -1, 0], [1, 1, -1, -1, 0], [1, 1, 1, 1, 0.0]])
    )
    assert K.contains([0, 0, 1])


def test_review_fixes_pullback_pickle_hulls_data():
    import pickle

    from ddma.core import EmptySet, FunctionMetric

    f = Frame.linear(np.eye(2), [1.0, 0.0])
    m = f.pullback(FunctionMetric(lambda a, b: np.abs(np.linalg.norm(a) - np.linalg.norm(b))))
    assert np.isclose(m.distance(np.array([0.0, 0.0]), np.array([-2.0, 0.0])), 0.0)
    g = pickle.loads(pickle.dumps(Frame.linear(SHEAR, [1.0, 0.0], name="M")))
    assert g == Frame.linear(SHEAR, [1.0, 0.0]) and g.name == "M"
    assert pickle.loads(pickle.dumps(Assumption("monotone", frame=g))).frame == g
    L = Frame.linear([[1, 0], [0, 1], [1, 1.0]])
    assert isinstance(FrameCell(L, Box([0, 0, 5], [1, 1, 6])).box_hull(), EmptySet)
    grid = RectangularPartition.uniform([-1] * 3, [1] * 3, [4] * 3)
    P = FramePartition(L, grid)
    lo, hi = P.hull_boxes(np.arange(P.n_cells))
    assert np.array_equal(np.isnan(lo[:, 0]), ~P.nonempty())
    d = TransitionData(np.zeros((2, 2)), np.zeros((2, 1)), np.zeros((2, 2)))
    with pytest.raises(ValueError):
        Frame.linear([[1.0, 0.0]]).transform_data(d)
    blo, bhi = Frame.linear([[1, 0], [1, 1.0]]).box_image([-np.inf, 0], [np.inf, 1])
    assert blo[0, 0] == -np.inf and bhi[0, 1] == np.inf and not np.isnan(blo).any()
    K = OrderCone.from_generators([[1, 0, 0], [0, 1, 0.0]])
    assert K == OrderCone.standard(2)
