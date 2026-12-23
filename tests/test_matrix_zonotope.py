"""Matrix zonotopes and constrained matrix zonotopes (Alanwar et al. 2023, Defs. 2 and 5,
Props. 1 and 2).

Soundness of the product with a set (Prop. 2) is checked by sampling matrices and points and
testing that every product lies in the result; exactness of the linear operations (Prop. 1)
by membership of transformed samples and support functions of the vectorised sets.
"""

from __future__ import annotations

import pickle
from fractions import Fraction

import numpy as np
import pytest

from ddma.core import (
    Box,
    ConstrainedMatrixZonotope,
    ConstrainedZonotope,
    MatrixZonotope,
    Polytope,
    Zonotope,
)

pytest.importorskip("scipy")


def random_mz(rng, n=2, m=2, q=3):
    return MatrixZonotope(rng.normal(size=(n, m)), rng.normal(size=(q, n, m)))


def random_cmz(rng, n=2, m=2, q=4, k=1):
    A = rng.normal(size=(k, q))
    beta0 = rng.uniform(-0.5, 0.5, size=q)
    return ConstrainedMatrixZonotope(
        rng.normal(size=(n, m)), rng.normal(size=(q, n, m)), A, A @ beta0
    )


def sample_matrices(M, rng, k):
    """Matrices of the set: unconstrained factors uniform in [-1,1]; constrained ones from the
    factor polytope."""
    if M.n_constraints == 0:
        beta = rng.uniform(-1, 1, size=(k, M.n_generators))
    else:
        F = ConstrainedZonotope(np.zeros(M.n_generators), np.eye(M.n_generators), M.A, M.b)
        beta = F.to_polytope().sample(rng, k)
    return M.center + np.einsum("kq,qnm->knm", beta, M.generators)


def sample_set(S, rng, k):
    if isinstance(S, Zonotope):
        return S.sample(rng, k)
    return S.to_polytope().sample(rng, k)


def test_construction():
    M = MatrixZonotope(np.zeros((2, 3)), [np.ones((2, 3)), np.eye(2, 3)])
    assert M.shape == (2, 3) and M.n_generators == 2 and M.n_constraints == 0
    assert isinstance(M, ConstrainedMatrixZonotope)
    assert MatrixZonotope(np.eye(2), np.eye(2)).n_generators == 1
    assert MatrixZonotope(np.eye(2)).n_generators == 0
    with pytest.raises(ValueError):
        MatrixZonotope(np.zeros((2, 2)), np.zeros((1, 3, 2)))
    with pytest.raises(ValueError):
        ConstrainedMatrixZonotope(np.zeros((2, 2)), np.zeros((2, 2, 2)), [[1, 1, 1]], [0])
    with pytest.raises(ValueError):
        ConstrainedMatrixZonotope(np.zeros((2, 2)), np.zeros((2, 2, 2)), [[1, 1]], [0, 0])
    assert "shape=(2, 3)" in repr(M)


def test_from_matrix_constraints_is_vectorised_def5():
    rng = np.random.default_rng(0)
    A_list = [rng.normal(size=(2, 3)) for _ in range(4)]
    beta = rng.uniform(-0.5, 0.5, size=4)
    B = sum(b * Ai for b, Ai in zip(beta, A_list))
    N = ConstrainedMatrixZonotope.from_matrix_constraints(
        np.zeros((2, 2)), rng.normal(size=(4, 2, 2)), A_list, B
    )
    assert N.n_constraints == 6
    np.testing.assert_allclose(N.A @ beta, N.b)
    X = N.center + np.einsum("q,qnm->nm", beta, N.generators)
    assert N.contains(X)


def test_membership_and_interval_matrix():
    M = MatrixZonotope(np.zeros((1, 2)), [[[1, 0]], [[1, 1]]])
    assert M.contains(np.array([[2, 1]])) and M.contains(np.array([[0, 0.5]]))
    assert not M.contains(np.array([[0, 1.5]]))
    np.testing.assert_array_equal(M.contains(np.array([[[2, 1]], [[3, 0]]])), [True, False])
    lo, hi = M.interval_matrix()
    np.testing.assert_allclose(lo, [[-2, -1]])
    np.testing.assert_allclose(hi, [[2, 1]])
    N = ConstrainedMatrixZonotope(np.zeros((1, 1)), [[[1]], [[1]]], [[1, 0]], [0.5])
    lo, hi = N.interval_matrix()
    np.testing.assert_allclose([lo[0, 0], hi[0, 0]], [-0.5, 1.5], atol=1e-5)
    assert lo[0, 0] <= -0.5 and hi[0, 0] >= 1.5  # widened outward, never inward
    E = ConstrainedMatrixZonotope(np.zeros((1, 1)), [[[1]]], [[1]], [3])
    assert E.is_empty() and not E.contains(np.zeros((1, 1)))
    with pytest.raises(ValueError):
        E.interval_matrix()


@pytest.mark.parametrize("cls", ["mz", "cmz"])
def test_linear_operations_are_exact_on_samples(cls):
    rng = np.random.default_rng(1)
    M = random_mz(rng) if cls == "mz" else random_cmz(rng)
    L, R = rng.normal(size=(3, 2)), rng.normal(size=(2, 4))
    Xs = sample_matrices(M, rng, 15)
    LM, MR = M.left_multiply(L), M.right_multiply(R)
    assert type(LM) is type(M) and LM.shape == (3, 2) and MR.shape == (2, 4)
    for X in Xs:
        assert LM.contains(L @ X) and MR.contains(X @ R)
        assert M.reflect().contains(-X)
        assert M.minkowski_sum(np.ones((2, 2))).contains(X + 1)
    # exact, not only sound: vectorised supports agree with the transformed factor set
    D = rng.normal(size=(5, 6))
    Zl = LM.as_constrained_zonotope()
    Kl = np.kron(np.eye(2), L)  # vec(L X) = (I kron L) vec(X)
    np.testing.assert_allclose(
        Zl.support(D), M.as_constrained_zonotope().linear_map(Kl).support(D), atol=1e-7
    )


def test_minkowski_sum_of_matrix_zonotopes():
    rng = np.random.default_rng(2)
    M, N = random_mz(rng), random_cmz(rng)
    S = M.minkowski_sum(N)
    assert isinstance(S, ConstrainedMatrixZonotope) and S.n_generators == 7
    for X, Y in zip(sample_matrices(M, rng, 10), sample_matrices(N, rng, 10)):
        assert S.contains(X + Y)
    D = rng.normal(size=(6, 4))
    np.testing.assert_allclose(
        S.as_constrained_zonotope().support(D),
        M.as_constrained_zonotope().support(D) + N.as_constrained_zonotope().support(D),
        atol=1e-7,
    )
    with pytest.raises(ValueError):
        M.minkowski_sum(random_mz(rng, 3, 2))
    assert isinstance(M.minkowski_sum(random_mz(rng)), MatrixZonotope)


@pytest.mark.parametrize(
    "case", ["mz-zonotope", "mz-cz", "cmz-zonotope", "cmz-cz", "mz-box", "mz-vector"]
)
def test_product_with_a_set_is_sound(case):
    """Alanwar et al. 2023, Prop. 2: every X s with X in N and s in S lies in the result."""
    rng = np.random.default_rng(3)
    Mk, Sk = case.split("-")
    M = random_mz(rng, 2, 3) if Mk == "mz" else random_cmz(rng, 2, 3, q=4, k=1)
    if Sk == "zonotope":
        S = Zonotope(rng.normal(size=3), rng.normal(size=(3, 2)))
    elif Sk == "cz":
        A = rng.normal(size=(1, 3))
        S = ConstrainedZonotope(
            rng.normal(size=3), rng.normal(size=(3, 3)), A, A @ [0.2, -0.3, 0.1]
        )
    elif Sk == "box":
        S = Box([0, -1, 1], [1, 1, 2])
    else:
        S = rng.normal(size=3)
    P = M.times(S)
    if Mk == "mz" and Sk in ("zonotope", "box", "vector"):
        assert isinstance(P, Zonotope)
    else:
        assert isinstance(P, ConstrainedZonotope)
    Xs = sample_matrices(M, rng, 25)
    if Sk == "box":
        ss = rng.uniform(S.lo, S.hi, size=(25, 3))
    elif Sk == "vector":
        ss = np.repeat(S[None], 25, axis=0)
    else:
        ss = sample_set(S, rng, 25)
    pts = np.einsum("knm,km->kn", Xs, ss)
    assert np.all(P.contains(pts, exact=True) if isinstance(P, Zonotope) else P.contains(pts))


def test_product_is_an_enclosure_not_exact():
    """M = {1 + b}, Z = {1 + x}: products fill [0, 4]; the result is <1, [1 1 1]> = [-2, 4]
    (Alanwar et al. 2023, Remark 4 calls the product exact; it is an enclosure)."""
    M = MatrixZonotope([[1.0]], [[[1.0]]])
    Z = Zonotope([1.0], [[1.0]])
    P = M.times(Z)
    np.testing.assert_allclose(P.center, [1.0])
    np.testing.assert_allclose(np.sort(P.generators.ravel()), [1, 1, 1])
    B = P.box_hull()
    assert (B.lo[0], B.hi[0]) == (-2.0, 4.0)


def test_product_uses_factor_bounds():
    """With constrained factors, the product generators are scaled by max|beta| max|xi|
    (Alanwar et al. 2023, eq. (17))."""
    N = ConstrainedMatrixZonotope([[0.0]], [[[1.0]]], [[2.0]], [1.0])  # beta = 0.5
    S = ConstrainedZonotope([0.0], [[1.0, 1.0]], [[1.0, -1.0]], [0.0])  # xi1 = xi2
    P = N.times(S)
    # generators: [G_1 c = 0 (kept: its factor is constrained), C G = 0 0, products 0.5 0.5]
    prod_cols = P.generators[:, -2:]
    np.testing.assert_allclose(prod_cols, [[0.5, 0.5]], atol=1e-5)
    assert np.all(prod_cols >= 0.5)  # factor bounds widened outward
    assert P.contains([1.0]) and not P.contains([1.01])
    E = ConstrainedMatrixZonotope([[0.0]], [[[1.0]]], [[1.0]], [3.0])
    assert E.times(S).is_empty()
    with pytest.raises(ValueError):
        N.times(np.ones(2))


def test_from_zonotope_columns_alanwar_eq_8_10():
    Zw = Zonotope([0.1, -0.2], [[1, 0.5], [0, 1]])
    T = 3
    Mw = MatrixZonotope.from_zonotope_columns(Zw, T)
    assert Mw.shape == (2, T) and Mw.n_generators == 2 * T
    np.testing.assert_allclose(Mw.center, np.repeat([[0.1], [-0.2]], T, axis=1))
    # generator 1 + (i-1) T (1-based) holds g_i in column 1; generator j + (i-1) T in column j
    np.testing.assert_allclose(Mw.generators[0], [[1, 0, 0], [0, 0, 0]])
    np.testing.assert_allclose(Mw.generators[T + 2], [[0, 0, 0.5], [0, 0, 1]])
    rng = np.random.default_rng(5)
    W = np.stack([Zw.sample(rng, 1)[0] for _ in range(T)], axis=1)
    assert Mw.contains(W)
    # exactly the product of T copies: the vectorised set is Zw x Zw x Zw
    P = Zw.cartesian_product(Zw).cartesian_product(Zw)
    D = rng.normal(size=(8, 6))
    np.testing.assert_allclose(Mw.as_zonotope().support(D), P.support(D), atol=1e-12)


def test_plain_data_and_polytope():
    rng = np.random.default_rng(6)
    M, N = random_mz(rng, q=2), random_cmz(rng)
    for S in (M, N):
        T = ConstrainedMatrixZonotope.from_dict(S.to_dict())
        assert T == S and type(T) is type(S)
        assert pickle.loads(pickle.dumps(S)) == S
    P = M.to_polytope()
    assert P.dim == 4
    X = sample_matrices(M, rng, 1)[0]
    assert P.contains(X.reshape(-1, order="F"))


def test_generator_free_and_vector_products():
    M = MatrixZonotope(np.eye(2))
    lo, hi = M.interval_matrix()
    np.testing.assert_array_equal(lo, np.eye(2))
    N = ConstrainedMatrixZonotope(np.eye(2), [np.eye(2), np.ones((2, 2))], [[1, 1]], [0.5])
    P = N.times([1.0, 2.0])
    rng = np.random.default_rng(8)
    for X in sample_matrices(N, rng, 10):
        assert P.contains(X @ [1.0, 2.0])
    C = ConstrainedZonotope([0.0, 1.0], np.eye(2), [[1, -1]], [0.0])
    assert M.times(C).contains([0.5, 1.5])


def test_product_allows_for_the_rounding_of_the_set():
    """A cut far from the origin leaves a constraint with rounding far above the margin of the
    factor bounds; the product still contains every product."""
    c = np.array([3e12, -1e12]) + [[-17, 5], [123, 456], [-789, 20], [4, -31], [555, 1]]
    h = np.array([0.1, 0.3])
    for ci in c:
        x = [Fraction(ci[0]) + Fraction(1, 2), Fraction(ci[1])]  # a point, exactly
        k = float(Fraction(h[0]) * x[0] + Fraction(h[1]) * x[1])
        line = Polytope(np.zeros((0, 2)), np.zeros(0), h[None], [k])
        S = ConstrainedZonotope(ci, [[1.0], [0.0]]).intersection(line).translate(-ci)
        P = MatrixZonotope([[0, 0]], [[[1.0, 0.0]]]).times(S)
        B = P.box_hull()
        assert P.contains([0.5]) and B.lo[0] <= 0.5 <= B.hi[0]
