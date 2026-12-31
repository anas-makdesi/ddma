"""Tests of data-driven reachability from noisy measurements (Alanwar et al. 2023, Props. 3-4,
Alg. 4; ddma.methods.matrix_zonotope_measurement_noise)."""

from __future__ import annotations

import numpy as np
import pytest

from ddma.core import ConstrainedMatrixZonotope, MatrixZonotope, Zonotope
from ddma.core.bound.data import TransitionData
from ddma.methods.matrix_zonotope_measurement_noise import (
    consistent_models_measured,
    consistent_models_measured_constrained,
    measured_columns,
    measurement_error_zonotope,
    practical_model,
    practical_reachable_sets,
)
from ddma.methods.matrix_zonotope_reachability import (
    ConstrainedMatrixZonotopeOracle,
    consistent_models,
    consistent_models_constrained,
    reachable_sets,
    with_side_information,
)

A = np.array([[0.9, 0.2], [-0.1, 0.8]])
B = np.array([[0.1], [0.3]])
AB = np.hstack([A, B])
W = Zonotope(np.array([0.002, 0.0]), 0.01 * np.eye(2))
V = Zonotope(np.array([0.0, -0.001]), 0.004 * np.array([[1.0, 0.5], [0.0, 1.0]]))
X0 = Zonotope(np.array([1.0, -1.0]), 0.1 * np.eye(2))
U0 = Zonotope(np.array([0.5]), np.array([[0.2]]))


def _measured(rng, T=30, extreme=False):
    """Measured transitions (y, u, y+) of the true system, noise inside W and V (or at
    their vertices)."""

    def draw(Z):
        if not extreme:
            return Z.sample(rng, T)
        xi = rng.choice([-1.0, 1.0], size=(T, Z.n_generators))
        return Z.center + xi @ Z.generators.T

    X = rng.uniform(-2, 2, size=(T, 2))
    U = rng.uniform(-1, 1, size=(T, 1))
    Xn = X @ A.T + U @ B.T + draw(W)
    return X + draw(V), U, Xn + draw(V)


def test_measurement_error_zonotope_contains_the_term():
    """v+ - A v lies in it for A given exactly, by an interval, or by a matrix zonotope."""
    rng = np.random.default_rng(0)
    v, vp = V.sample(rng, 400), V.sample(rng, 400)
    o = vp - v @ A.T
    exact = measurement_error_zonotope(V, A)
    assert np.all(exact.contains(o, exact=True))
    # the source's M_v - A M_v (Sec. VI-A), column by column
    D = rng.normal(size=(40, 2))
    np.testing.assert_allclose(exact.support(D), V.support(D) + V.support(-D @ A), atol=1e-12)
    R = np.array([[0.1, 0.0], [0.05, 0.2]])
    interval = measurement_error_zonotope(V, (A - R, A + R))
    gens = np.zeros((1, 2, 2))
    gens[0, 0, 1] = 0.3
    mz = measurement_error_zonotope(V, MatrixZonotope(A, gens))
    for Z in (interval, mz):
        assert np.all(Z.support(D) >= exact.support(D) - 1e-12)
    for t in (-1, 1):  # other matrices of the interval
        assert np.all(interval.contains(vp - v @ (A + t * R).T, exact=True))
    with pytest.raises(ValueError, match="square"):
        measurement_error_zonotope(V, AB)
    with pytest.raises(ValueError, match="A_lo"):
        measurement_error_zonotope(V, (A + R, A - R))


@pytest.mark.parametrize("extreme", [False, True])
@pytest.mark.parametrize("seed", range(4))
def test_true_model_in_the_sets_of_props_3_and_4(seed, extreme):
    rng = np.random.default_rng(seed)
    Y, U, Yn = _measured(rng, extreme=extreme)
    Zo = measurement_error_zonotope(V, A)
    M = consistent_models_measured(Y, W, Zo, U, Yn)
    N = consistent_models_measured_constrained(Y, W, Zo, U, Yn)
    assert M.contains(AB) and N.contains(AB, tol=1e-7)
    np.testing.assert_array_equal(N.generators, M.generators)
    # the same sets from the matrix zonotope M_o of Assumption 1
    Mo = MatrixZonotope.from_zonotope_columns(Zo, len(Y))
    assert consistent_models_measured(Y, W, Mo, U, Yn) == M


def test_sign_of_the_constraints_of_prop_4():
    """The generators opposite to the constraints (the authors' code, F-238) lose the true
    model for some data; Prop. 4 as printed never does."""
    lost = 0
    for seed in range(6):
        Y, U, Yn = _measured(np.random.default_rng(seed), extreme=True)
        N = consistent_models_measured_constrained(Y, W, measurement_error_zonotope(V, A), U, Yn)
        assert N.contains(AB, tol=1e-7)
        lost += not ConstrainedMatrixZonotope(N.center, -N.generators, N.A, N.b).contains(AB)
    assert lost > 0


def test_without_measurement_noise_the_sets_are_those_of_algs_1_and_2():
    rng = np.random.default_rng(1)
    X = rng.uniform(-2, 2, size=(20, 2))
    U = rng.uniform(-1, 1, size=(20, 1))
    Xn = X @ A.T + U @ B.T + W.sample(rng, 20)
    assert consistent_models_measured(X, W, None, U, Xn) == consistent_models(X, W, U, Xn)
    N = consistent_models_measured_constrained(X, W, None, U, Xn)
    assert N == consistent_models_constrained(X, W, U, Xn)


def test_ignoring_the_measurement_noise_loses_the_true_model():
    """Algs. 1-2 on measured data (a misuse) miss the true model or refuse the data."""
    big = Zonotope(np.zeros(2), 0.2 * np.eye(2))
    rng = np.random.default_rng(2)
    X = rng.uniform(-2, 2, size=(30, 2))
    U = rng.uniform(-1, 1, size=(30, 1))
    Xn = X @ A.T + U @ B.T + W.sample(rng, 30)
    Y, Yn = X + big.sample(rng, 30), Xn + big.sample(rng, 30)
    with pytest.raises(ValueError, match="inconsistent"):
        consistent_models_constrained(Y, W, U, Yn)
    Zo = measurement_error_zonotope(big, A)
    assert consistent_models_measured_constrained(Y, W, Zo, U, Yn).contains(AB)


@pytest.mark.parametrize("which", ["P3", "P4", "3"])
def test_reachable_sets_contain_the_exact_ones(which):
    rng = np.random.default_rng(3)
    Y, U, Yn = _measured(rng, 20)
    Zo = measurement_error_zonotope(V, (A - 0.1, A + 0.1))
    if which == "P3":
        S = consistent_models_measured(Y, W, Zo, U, Yn)
    else:
        S = consistent_models_measured_constrained(Y, W, Zo, U, Yn)
        if which == "3":
            S = with_side_information(S, np.eye(2), np.zeros((2, 3)), np.ones((2, 3)))
    out = reachable_sets(S, X0, U0, W, 2, order=20)
    assert out.info["algorithm"] == which
    D = np.vstack([np.eye(2), -np.eye(2), rng.normal(size=(8, 2))])
    exact = X0
    for k in range(1, 3):
        exact = exact.linear_map(A).minkowski_sum(U0.linear_map(B)).minkowski_sum(W)
        assert np.all(out.sets[k].support(D) >= exact.support(D) - 1e-7)
    g = out.guarantee
    names = [a.name for a in g.assumptions]
    assert "measurement_noise_term" in names and ("side_information" in names) == (which == "3")
    assert g.results == ("R-0088", "R-0093")
    cited = " ".join(str(c) for c in g.sources)
    assert ("Prop. 3" if which == "P3" else "Prop. 4") in cited
    assert "[Y_-; U_-]" in g.note
    if which == "P4":
        oracle = ConstrainedMatrixZonotopeOracle(S, W, [-1] * 3, [1] * 3, nodes=2)
        given = oracle.assumption()
        assert "measurement" in given.parameters and "R-0093" in given.results
        assert "y = x + v" in given.statement and "eq. (37), Prop. 4" in str(given.source)


def test_practical_model_is_algorithm_4():
    """Lines 2-5 and 7 against a direct computation; every residual is explained (eq. (46))."""
    rng = np.random.default_rng(4)
    Y, U, Yn = _measured(rng, 25)
    P = practical_model(Y, W, V, U, Yn)
    H = np.vstack([Y.T, U.T])
    M = (Yn.T - (W.center + V.center)[:, None]) @ np.linalg.pinv(H)
    np.testing.assert_allclose(P.matrix, M, atol=1e-12)
    res = Yn.T - M @ H
    lo, hi = res.min(axis=1), res.max(axis=1)
    D = rng.normal(size=(30, 2))
    h = D @ (lo + hi) / 2 + np.abs(D) @ (hi - lo) / 2 + W.support(-D) + V.support(-D)
    np.testing.assert_allclose(P.mismatch.support(D), h, atol=1e-12)
    S = P.step(X0, U0)
    sup = X0.support(D @ M[:, :2]) + V.support(D @ M[:, :2]) + U0.support(D @ M[:, 2:])
    np.testing.assert_allclose(S.support(D), sup + h + W.support(D), atol=1e-12)
    w = V.support(D @ M[:, :2])
    np.testing.assert_allclose(P.step(X0, U0, inflate=False).support(D), S.support(D) - w)


def test_practical_sets_carry_the_unchecked_assumption():
    rng = np.random.default_rng(5)
    Y, U, Yn = _measured(rng, 25)
    P = practical_model(Y, W, V, U, Yn)
    out = practical_reachable_sets(P, X0, [U0, U0, U0], 3, order=5)
    assert out.steps == 3 and all(S.order <= 5 for S in out.sets[1:])
    assert out.sets[1].dim == 2 and out.info["algorithm"] == "4"
    g = out.guarantee
    (a,) = [a for a in g.assumptions if a.name == "mismatch_covered"]
    assert not a.certified and g.conditional
    lo, hi = out.interval_hulls()
    assert lo.shape == (4, 2) and np.all(lo <= hi)
    with pytest.raises(ValueError, match="steps"):
        practical_reachable_sets(P, X0, U0, -1)
    with pytest.raises(ValueError, match="zonotope"):
        practical_reachable_sets(P, X0.to_constrained(), U0, 1)


def test_practical_approach_can_miss_the_exact_set():
    """Alg. 4 has no guarantee (Remark 6): with little data the exact one-step set leaves the
    computed one for some draws."""
    D = np.vstack([np.eye(2), -np.eye(2)])
    exact = X0.linear_map(A).minkowski_sum(U0.linear_map(B)).minkowski_sum(W)
    missed = 0
    for seed in range(40):
        Y, U, Yn = _measured(np.random.default_rng(seed), T=4)
        S = practical_reachable_sets(practical_model(Y, W, V, U, Yn), X0, U0, 1).sets[1]
        missed += bool(np.any(exact.support(D) > S.support(D) + 1e-9))
    assert missed > 0


def test_transition_data_with_measured_outputs():
    rng = np.random.default_rng(6)
    Y, U, Yn = _measured(rng, 20)
    data = TransitionData(inputs=U, outputs=Y, successor_outputs=Yn)
    for a, b in zip(measured_columns(data), measured_columns(Y, U, Yn)):
        np.testing.assert_array_equal(a, b)
    Zo = measurement_error_zonotope(V, A)
    assert consistent_models_measured(data, W, Zo) == consistent_models_measured(Y, W, Zo, U, Yn)
    with pytest.raises(ValueError, match="no measured outputs"):
        measured_columns(TransitionData(Y, U, Yn))


def test_arguments_are_checked():
    rng = np.random.default_rng(7)
    Y, U, Yn = _measured(rng, 20)
    Zo = measurement_error_zonotope(V, A)
    with pytest.raises(ValueError, match=r"\[Y_-; U_-\] has rank"):
        consistent_models_measured(Y, W, Zo, np.zeros_like(U), Yn)
    with pytest.raises(ValueError, match="M_o must hold"):
        consistent_models_measured(Y, W, MatrixZonotope.from_zonotope_columns(Zo, 3), U, Yn)
    with pytest.raises(ValueError, match="live in"):
        consistent_models_measured(Y, W, Zonotope(np.zeros(3), np.eye(3)), U, Yn)
