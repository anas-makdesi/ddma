"""Order reduction of zonotopes and constrained zonotopes (ddma.core.geometry.zonotope_reduction).

Soundness (the reduced set contains the original) is checked through support functions in
random directions; for constrained zonotopes also against the H-polytope of the original.
Exact cases from the sources: the box method on Girard 2005, Sec. 3.4 (2n smallest
generators replaced by their interval hull), Kopetzki et al. 2017, Algorithm 2 (PCA), and
Scott et al. 2016, Sec. 4 (rescaling is exact, elimination with r_j = 0 is exact).
The Table I reproduction (Kopetzki et al. 2017) is checked on a small subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import (
    ZONOTOPE_REDUCTION_METHODS,
    ConstrainedZonotope,
    Polytope,
    Zonotope,
    eliminate_constraints,
    reduce_constrained_zonotope,
    reduce_zonotope,
    register_zonotope_reduction,
    zonotope_volume,
)
from ddma.core.geometry.zonotope_reduction import factor_intervals, rescale_constrained_zonotope

pytest.importorskip("scipy")

METHODS = ["girard", "combastel", "pca"]


def random_zonotope(rng, n, p):
    return Zonotope(rng.normal(size=n), rng.normal(size=(n, p)))


def random_cz(rng, n=2, p=6, nc=2):
    """A non-empty constrained zonotope: constraints satisfied by a random interior factor."""
    G = rng.normal(size=(n, p))
    A = rng.normal(size=(nc, p))
    xi = rng.uniform(-0.6, 0.6, size=p)
    return ConstrainedZonotope(rng.normal(size=n), G, A, A @ xi)


def directions(rng, n, k=300):
    D = rng.normal(size=(k, n))
    return D / np.linalg.norm(D, axis=1, keepdims=True)


# --------------------------------------------------------------------- zonotopes
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "n,p,m", [(1, 5, 1), (2, 9, 2), (2, 9, 5), (3, 12, 3), (4, 20, 10), (5, 30, 7)]
)
def test_zonotope_reduction_is_sound(method, n, p, m):
    rng = np.random.default_rng(n * 100 + p + m)
    for _ in range(5):
        Z = random_zonotope(rng, n, p)
        R = reduce_zonotope(Z, max_generators=m, method=method)
        assert R.n_generators <= m
        np.testing.assert_array_equal(R.center, Z.center)
        D = directions(rng, n)
        assert np.all(Z.support(D) <= R.support(D) + 1e-9 * (1 + np.abs(R.support(D))))


@pytest.mark.parametrize("method", METHODS)
def test_reduction_points_inside(method):
    """Vertices-like points c + G a, a in {-1, 1}^p, lie in the reduced set (exact LP)."""
    rng = np.random.default_rng(3)
    Z = random_zonotope(rng, 3, 9)
    R = Z.reduce(1.0, method=method)
    a = rng.choice([-1.0, 1.0], size=(30, 9))
    pts = Z.center + a @ Z.generators.T
    assert np.all(R.contains(pts, exact=True))


def test_girard_one_step_matches_source():
    """Girard 2005, Sec. 3.4: from order m + 1 to order m the 2n generators with the smallest
    ||g||_1 - ||g||_inf are replaced by diag(sum |h_i|)."""
    G = np.array([[1.0, 0.0, 3.0, 0.1, 2.0, -0.5], [0.0, 1.0, 3.0, 0.2, -2.0, 0.5]])
    # keys ||g||_1 - ||g||_inf: 0, 0, 3, 0.1, 2, 0.5 -> boxed: columns 0, 1, 3, 5
    Z = Zonotope([0.0, 0.0], G)
    R = Z.reduce(order=2)  # 6 generators (order 3) -> 4 (order 2)
    box = np.diag(np.abs(G[:, [0, 1, 3, 5]]).sum(axis=1))
    np.testing.assert_allclose(R.generators, np.hstack([box, G[:, [4, 2]]]))


def test_combastel_sorts_by_euclidean_norm():
    G = np.array([[3.0, 0.0, 0.1, 1.0], [0.0, 2.9, 0.1, 1.0]])
    # norms 3, 2.9, 0.14, 1.41; keep the m - n = 1 largest (column 0)
    R = Zonotope([0.0, 0.0], G).reduce(max_generators=3, method="combastel")
    np.testing.assert_allclose(R.generators[:, -1], G[:, 0])
    np.testing.assert_allclose(R.generators[:, :2], np.diag(np.abs(G[:, 1:]).sum(axis=1)))


def test_pca_algorithm_2():
    """Kopetzki et al. 2017, Algorithm 2 at order 1: U IH(U^T Z), U from the SVD of X^T X."""
    rng = np.random.default_rng(5)
    Z = random_zonotope(rng, 3, 10)
    R = Z.reduce(1, method="pca")
    U = np.linalg.svd(2 * Z.generators @ Z.generators.T)[0]
    want = U @ np.diag(np.abs(U.T @ Z.generators).sum(axis=1))
    np.testing.assert_allclose(np.abs(R.generators), np.abs(want), atol=1e-10)


def test_pca_is_rotation_invariant_box_is_not():
    """An elongated zonotope turned by 45 degrees: PCA follows it, the box method cannot."""
    G = np.diag([10.0, 0.1]) @ np.ones((2, 6)) * np.linspace(0.5, 1.5, 6)
    th = np.pi / 4
    Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Z = Zonotope([0.0, 0.0], Q @ G)
    assert Z.reduce(1, method="pca").volume() < 0.2 * Z.reduce(1, method="girard").volume()


def test_no_reduction_needed_and_zero_generators():
    Z = Zonotope([1.0, 2.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    assert reduce_zonotope(Z, max_generators=3) is Z
    R = reduce_zonotope(Z, max_generators=2)
    assert R.n_generators == 2  # the zero column is dropped, nothing boxed
    np.testing.assert_allclose(R.generators, np.eye(2))


def test_bad_targets_and_unknown_method():
    Z = Zonotope([0.0, 0.0], np.ones((2, 5)))
    with pytest.raises(ValueError):
        Z.reduce(0.5)
    with pytest.raises(ValueError):
        reduce_zonotope(Z)
    with pytest.raises(ValueError):
        reduce_zonotope(Z, 1, max_generators=2)
    with pytest.raises(ValueError, match="unknown"):
        Z.reduce(1, method="nope")


def test_register_new_method():
    def to_box(G, m):
        return np.diag(np.abs(G).sum(axis=1))

    register_zonotope_reduction("test-box", to_box, "elementary")
    try:
        Z = Zonotope([0.0, 0.0], np.ones((2, 5)))
        assert Z.reduce(1, method="test-box").n_generators == 2
    finally:
        del ZONOTOPE_REDUCTION_METHODS["test-box"]


def test_volume_against_polygon_area():
    """Gover 2014, Prop. 3.1 (times 2^n) against the shoelace area of the 2-D zonotope."""
    rng = np.random.default_rng(9)
    Z = random_zonotope(rng, 2, 5)
    P = Z.to_polytope()
    V = P.vertices()
    c = V.mean(axis=0)
    V = V[np.argsort(np.arctan2(V[:, 1] - c[1], V[:, 0] - c[0]))]
    area = 0.5 * abs(np.dot(V[:, 0], np.roll(V[:, 1], -1)) - np.dot(V[:, 1], np.roll(V[:, 0], -1)))
    assert zonotope_volume(Z) == pytest.approx(area, rel=1e-9)
    # parallelotope: 2^n |det G| (Kopetzki et al. 2017, eq. (7))
    G = rng.normal(size=(3, 3))
    assert Zonotope(np.zeros(3), G).volume() == pytest.approx(8 * abs(np.linalg.det(G)))
    assert Zonotope(np.zeros(3), G[:, :2]).volume() == 0.0


# --------------------------------------------------------------- constrained zonotopes
def test_factor_intervals_enclose_lp_bounds():
    """Algorithm 1 of Scott et al. 2016 gives enclosures of the exact factor bounds."""
    rng = np.random.default_rng(11)
    for _ in range(10):
        Z = random_cz(rng, n=2, p=6, nc=2)
        E, R = factor_intervals(Z.A, Z.b)
        lo, hi = Z.factor_bounds()
        assert np.all(E[:, 0] <= lo + 1e-7) and np.all(E[:, 1] >= hi - 1e-7)


def test_factor_intervals_detect_empty():
    A = np.array([[1.0, 1.0]])
    assert factor_intervals(A, [3.0]) is None  # xi1 + xi2 = 3 has no solution in [-1, 1]^2


@pytest.mark.parametrize("seed", range(6))
def test_rescaling_is_exact(seed):
    rng = np.random.default_rng(seed)
    Z = random_cz(rng, n=2, p=6, nc=2)
    S = rescale_constrained_zonotope(Z)
    D = directions(rng, 2, 60)
    np.testing.assert_allclose(S.support(D), Z.support(D), atol=1e-6)


@pytest.mark.parametrize("seed", range(6))
def test_elimination_is_sound(seed):
    rng = np.random.default_rng(100 + seed)
    Z = random_cz(rng, n=2, p=7, nc=3)
    D = directions(rng, 2, 60)
    h = Z.support(D)
    for k in (2, 1, 0):
        R = eliminate_constraints(Z, k)
        assert R.n_constraints <= k
        assert R.n_generators == Z.n_generators - (Z.n_constraints - R.n_constraints)
        assert np.all(h <= R.support(D) + 1e-6)


def test_elimination_exact_when_bound_implied():
    """Scott et al. 2016, Appendix: r_j = 0 gives the same set. The constraint
    xi_3 = 0.5 (xi_1 + xi_2) implies |xi_3| <= 1, so eliminating xi_3 is exact."""
    G = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 1.0]])
    Z = ConstrainedZonotope([0.0, 0.0], G, [[0.5, 0.5, -1.0]], [0.0])
    R = eliminate_constraints(Z, 0)
    assert R.n_constraints == 0 and R.n_generators == 2
    D = directions(np.random.default_rng(0), 2, 80)
    np.testing.assert_allclose(R.support(D), Z.support(D), atol=1e-7)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("seed", range(4))
def test_constrained_reduction_is_sound(method, seed):
    rng = np.random.default_rng(200 + seed)
    Z = random_cz(rng, n=3, p=12, nc=2)
    D = directions(rng, 3, 60)
    h = Z.support(D)
    for kw in (dict(order=1), dict(max_constraints=1, order=1), dict(max_generators=7)):
        R = Z.reduce(method=method, **kw)
        assert np.all(h <= R.support(D) + 1e-6), kw
        if "order" in kw:
            assert R.order <= kw["order"] + 1e-12
    # against the polytope of a small one: every vertex lies in the reduction
    S = random_cz(rng, n=2, p=5, nc=1)
    V = S.to_polytope().vertices()
    assert np.all(S.reduce(1, max_constraints=0, method=method).contains(V, tol=1e-6))


def test_constrained_reduction_limits_and_empty():
    rng = np.random.default_rng(1)
    Z = random_cz(rng, n=2, p=6, nc=2)
    with pytest.raises(ValueError):
        reduce_constrained_zonotope(Z, order=0.5)
    with pytest.raises(ValueError):
        reduce_constrained_zonotope(Z, order=1, max_generators=4)
    assert reduce_constrained_zonotope(Z).n_generators <= Z.n_generators
    E = ConstrainedZonotope([0.0], [[1.0, 1.0]], [[1.0, 1.0]], [3.0])
    assert E.reduce(order=1).is_empty()


def test_zonotope_as_constrained_reduces_like_zonotope():
    rng = np.random.default_rng(4)
    Z = random_zonotope(rng, 2, 8)
    a = Z.reduce(1).generators
    b = Z.to_constrained().reduce(1).generators
    np.testing.assert_allclose(a, b)


# --------------------------------------------------------------- reproduction subset
def test_kopetzki_table_i_subset():
    """Table I means (100 random zonotopes per row): box and PCA within 0.05 of the printed
    means in dimension 3, order 4 and dimension 10, order 5 (sampling error about 0.01)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reproductions"))
    import cdc2017_kopetzki as k

    rng = np.random.default_rng(34)
    r = {"girard": [], "pca": []}
    for _ in range(100):
        Z = k.random_zonotope(rng, 3, 4)
        lv = np.log(zonotope_volume(Z))
        for m in r:
            r[m].append(np.exp((k.logvol_parallelotope(reduce_zonotope(Z, 1, method=m)) - lv) / 3))
    assert np.mean(r["girard"]) == pytest.approx(1.387, abs=0.05)
    assert np.mean(r["pca"]) == pytest.approx(1.302, abs=0.05)
    rng = np.random.default_rng(105)
    rg = []
    for _ in range(100):
        Z = k.random_zonotope(rng, 10, 5)
        lb = k.logvol_parallelotope(reduce_zonotope(Z, 1))
        rg.append(np.exp((k.logvol_parallelotope(reduce_zonotope(Z, 1, method="pca")) - lb) / 10))
    assert np.mean(rg) == pytest.approx(0.933, abs=0.02)


# --------------------------------------------------------------- review regressions
def test_tiny_constraints_are_not_called_empty():
    """Constraints written at a tiny scale (entries 9e-11) are feasible and must not make
    the reduction return the empty set (code review of PR 204)."""
    G = np.array([[1.0, 0, 0], [0, 1.0, 0]])
    Z = ConstrainedZonotope([0.0, 0.0], G, 9e-11 * np.ones((1, 3)), [2.5e-10])
    assert not Z.is_empty()
    for kw in (dict(), dict(max_constraints=0), dict(order=1)):
        assert not Z.reduce(**kw).is_empty(), kw
    Z2 = ConstrainedZonotope([0.0, 0.0], G, [[1.0, 0, 0], [1.0, 9e-11, 9e-11]], [0.0, 1.8e-10])
    assert not Z2.reduce().is_empty()
    assert not Z2.reduce(rescale=False, max_constraints=0).is_empty()


def test_r_encloses_a1_and_exactness_is_not_claimed_wrongly():
    """xi_1 + xi_3 = 0.5: with the bound of xi_3 dropped, xi_3 ranges over [-0.5, 1.5]
    (eq. (A.1)); the set G = (0, 0, 1) is [-0.5, 1] and eliminating xi_3 is not exact."""
    A = np.array([[1.0, 0.0, 1.0]])
    E, R = factor_intervals(A, [0.5])
    assert R[2, 0] <= -0.5 and R[2, 1] >= 1.5
    assert E[2, 0] <= -0.5 and E[2, 1] >= 1.0 - 1e-9
    Z = ConstrainedZonotope([0.0], [[0.0, 0.0, 1.0]], A, [0.5])
    R0 = eliminate_constraints(Z, 0)
    D = np.array([[1.0], [-1.0]])
    assert np.all(Z.support(D) <= R0.support(D) + 1e-9)


def test_exact_elimination_is_detected_with_padding():
    """xi_1 + xi_3 = 0 implies |xi_3| <= 1 exactly; r_j sits at the padding level (about
    1e-12) and must still count as zero."""
    A = np.array([[1.0, 0.0, 1.0]])
    _, R = factor_intervals(A, [0.0])
    rj = max(0.0, max(abs(R[2, 0]), abs(R[2, 1])) - 1.0)
    assert 0 < rj <= 1e-9
    Z = ConstrainedZonotope([0.0, 0.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 2.0]], A, [0.0])
    R0 = eliminate_constraints(Z, 0)
    D = directions(np.random.default_rng(2), 2, 60)
    np.testing.assert_allclose(R0.support(D), Z.support(D), atol=1e-7)


def test_reduction_keeps_points_when_constraints_nearly_depend():
    """F-284: the second constraint is half the first up to 1e-9; dividing by what is left of
    it moved the set by 0.003."""
    A = [[4, 1, 0.0029296875], [2.000000001862645, 0.5, 0.00146484375]]
    xi = np.array([0.5, 1.0, -1.0])
    Z = ConstrainedZonotope(np.zeros(3), np.eye(3), A, [2.9970703125, 1.4985351571813226])
    assert Z.contains(xi)
    for kw in ({}, dict(max_constraints=1), dict(max_constraints=0), dict(rescale=False)):
        assert Z.reduce(**kw).contains(xi), kw


@pytest.mark.parametrize("seed", range(3))
def test_reduction_keeps_points_random_near_dependence(seed):
    rng = np.random.default_rng(seed)
    for _ in range(25):
        n, p, m = rng.integers(1, 4), rng.integers(4, 9), rng.integers(1, 4)
        G, A, c = rng.normal(size=(n, p)), rng.normal(size=(m, p)), rng.normal(size=n)
        near = rng.normal(size=(2, m)) @ A + 10 ** rng.uniform(-12, -3) * rng.normal(size=(2, p))
        A = np.vstack([A, near])
        xi = rng.uniform(-1, 1, p)
        xi[rng.random(p) < 0.5] = 1.0
        Z, x = ConstrainedZonotope(c, G, A, A @ xi), c + G @ xi
        for kw in (
            {},
            dict(max_constraints=m, rescale=False),
            dict(max_constraints=0),
            dict(max_constraints=1, order=1),
        ):
            R = Z.reduce(**kw)
            assert R.contains(x), kw
            assert R.n_constraints <= kw.get("max_constraints", m + 2)


def test_rescaling_removes_fixed_factors():
    """A constraint with one factor fixes it: the factor and the constraint disappear."""
    G = np.array([[1.0, 0.5, 0.2], [0.0, 1.0, -0.3]])
    Z = ConstrainedZonotope([0, 0], G, [[1.0, 0.0, 0.0]], [0.25])
    S = rescale_constrained_zonotope(Z)
    assert (S.n_generators, S.n_constraints) == (2, 0)
    np.testing.assert_allclose(S.center, [0.25, 0.0], atol=1e-12)


def test_small_generator_survives_large_constraints():
    """Columns are dropped by the size of their own rows, not of the largest number."""
    Z = ConstrainedZonotope([0.0], [[1e-3, 0, 0]], [[0, 1e10, 1e10]], [1e9])
    assert Z.reduce().contains([1e-3])


def test_box_of_a_reduced_set_keeps_its_points():
    """Solved constraints carry the rounding they were divided by; a later box must not take
    it for information."""
    r = np.array([0.2, 0.2, 0.7, -0.6])
    s = r + 1e-5 * np.array([0.2, 0.9, 0.7, 0.8])
    w = -0.4 * r - 0.1 * s + 1e-13 * np.array([0, -0.8, 0.3, 0.7])
    xi = np.array([-0.4, -0.6, 0.7, 0.4])
    A = np.array([w, r, s])
    Z = ConstrainedZonotope(np.zeros(4), np.eye(4), A, A @ xi)
    for kw in ({}, dict(max_constraints=2), dict(max_constraints=2, rescale=False)):
        B = Z.reduce(**kw).box_hull()
        assert np.all(B.lo <= xi + 1e-7) and np.all(B.hi >= xi - 1e-7), kw


def test_generator_reduction_keeps_a_small_generator_beside_large_constraints():
    Z = ConstrainedZonotope(
        [0.0], [[1e-3, 0, 0, 0, 0]], [[0, 1, 1, 1, 0], [0, 1e10, 1e10, 1e10, 1]], [1.5, 1.5e10]
    )
    assert Z.reduce(max_generators=3).contains([1e-3])
    Z = ConstrainedZonotope([0.0], [[1e-3, 0, 0, 0]], [[0, 1e10, 1e10, 1e10]], [1e9])
    assert Z.reduce(max_generators=2, rescale=False).contains([1e-3])


def test_many_almost_fixed_factors_do_not_add_up():
    m = 1000
    A = np.hstack([np.eye(m), np.eye(m)])
    Z = ConstrainedZonotope(
        [0.0], np.r_[np.full(m, 2.0), np.zeros(m)][None], A, np.full(m, 2 - 1e-9)
    )
    x = [2.0 * m]
    assert Z.contains(x) and Z.reduce().contains(x)


def test_elimination_stays_exact_far_from_the_origin():
    Z = ConstrainedZonotope([0.0, 2e4], np.eye(2), [[1e-4, -1e-4]], [0.0])  # a segment
    S = Z.reduce(max_constraints=0)
    assert S.contains([1.0, 2e4 + 1]) and not S.contains([1.0, 2e4 - 1])


def test_near_dependent_pair_does_not_stop_rescaling_of_other_factors():
    A = np.zeros((3, 7))
    A[0, :3] = 1.0
    A[1, 3:] = [0.5, -0.3, 0.8, 0.2]
    A[2, 3:] = A[1, 3:] + 1e-6 * np.array([1, -1, 0.5, 0.3])
    Z = ConstrainedZonotope(np.zeros(2), np.ones((2, 7)), A, [2.9, 0.1, 0.1])
    S = Z.reduce()
    assert np.sum(np.abs(S.generators[0]) <= 0.05 + 1e-9) >= 3  # xi_1..xi_3 in [0.9, 1]


@pytest.mark.parametrize("size", [1.0, 1e4, 1e5, 1e8])
def test_elimination_does_not_depend_on_the_size_of_the_generators(size):
    """Well-conditioned constraints are solved for a factor at every size of the set."""
    G = np.array([[3.0, 1, 2, 0, 1], [0, 2, -1, 3, 1]])
    A, b = [[1, 2, 1, 0, -1], [2, -1, 0, 1, 1]], [0.5, 0.25]
    B = ConstrainedZonotope([0, 0], size * G, A, b).reduce(max_constraints=0).box_hull()
    np.testing.assert_allclose(B.lo / size, [-2.25, -7.1], rtol=1e-9)
    np.testing.assert_allclose(B.hi / size, [3.75, 7.7], rtol=1e-9)


@pytest.mark.parametrize("off", [0.0, 1e-13, 1e-11, 1e-9])
def test_repeated_constraints_with_a_small_disagreement_are_merged(off):
    Z = ConstrainedZonotope([0, 0], np.eye(2, 3), [[1, 1, 0.5], [1, 1, 0.5]], [0.5, 0.5 + off])
    assert Z.reduce().n_constraints == 1
    assert Z.reduce(max_generators=3).n_generators == 3
    assert Z.reduce().contains([0.25, 0.25])


def test_many_tiny_generators_together_are_not_dropped():
    """Each generator is rounding beside the first one, but all together are not."""
    G = np.r_[1e6, np.full(2000, 0.9e-8)][None]
    R = Zonotope([0.0], G).reduce(max_generators=1)
    assert np.abs(R.generators).sum() >= G.sum() * (1 - 2e-14)
    # the same in a constraint: xi_1 is known, so xi_2 is known from the second one
    A = np.zeros((2, 2002))
    A[0, 0], A[0, 2:], A[1, :2] = 1.0, 0.9e-14, [1.0, 1e-8]
    x = np.r_[0.3, 0.4, np.ones(2000)]
    Z = ConstrainedZonotope([0.0], np.r_[0.0, 1.0, np.zeros(2000)][None], A, A @ x)
    B = Z.reduce(max_generators=3, rescale=False).box_hull()
    assert B.lo[0] <= 0.4 <= B.hi[0]


@pytest.mark.parametrize("offset", [0.0, 1e4, 1e5, 1e6])
def test_elimination_after_a_cut_far_from_the_origin(offset):
    """The diagonal of a box far from the origin stays a segment, up to the rounding there."""
    line = Polytope(np.zeros((0, 2)), np.zeros(0), [[1, -1]], [0.0])
    Z = ConstrainedZonotope([offset, offset], np.eye(2)).intersection(line)
    Z = Z.translate([-offset, -offset])
    R = Z.reduce(max_constraints=0)
    assert R.n_constraints == 0
    assert R.support([[1.0, -1.0]])[0] <= 1e-9 + 1e-13 * offset
    for t in (-1.0, 0.3, 1.0):
        assert R.contains([t, t])


@pytest.mark.parametrize("seed", [40, 84, 166, 206])
def test_elimination_of_an_almost_point_stays_small(seed):
    """Enclosures that miss each other by rounding do not make the elimination throw the
    constraints away."""
    rng = np.random.default_rng(seed)
    p, m = int(rng.integers(3, 8)), int(rng.integers(0, 3))
    A = rng.normal(size=(m, p))
    xi = np.sign(rng.normal(size=p))
    Z = ConstrainedZonotope([0, 0], rng.normal(size=(2, p)), A, A @ xi)
    h = np.random.default_rng(seed + 10**6).normal(size=2)
    Z = Z.intersect_halfspace(h, -Z.support([-h])[0])  # a plane that touches the set
    for S in (Z, Z.reduce(max_constraints=0)):
        B = S.box_hull()
        assert (B.hi - B.lo).max() < 1e-9


def test_rounding_does_not_choose_the_pivot():
    """Entries that are equal up to rounding: the first one is the pivot, in both orders."""
    from ddma.core.geometry.zonotope_reduction import _rref

    A = np.array([[0.5, 1.0, -1.0, 0.3], [0.2, 0.7, 0.4, 0.7]])
    b = np.array([0.1, -0.2])
    first = _rref(A, b, np.zeros(2))
    for sign in (1, -1):
        noise = sign * 1e-13 * np.array([[0, 1, 1, 0], [0, -1, 0, 1]])
        other = _rref(A + noise, b, np.zeros(2))
        np.testing.assert_allclose(other[0], first[0], atol=1e-11)
        np.testing.assert_allclose(other[1], first[1], atol=1e-11)
