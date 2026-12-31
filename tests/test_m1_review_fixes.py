"""Regression tests for the clear fixes of the M1 milestone review (2026-12-06).

Finding IDs refer to /reviews/2026-12-06-m1/ (code review C3-C10, design review D3).
"""

from dataclasses import dataclass

import numpy as np
import pytest

import ddma
from ddma.core import (
    Abstraction,
    Box,
    ControlledInvariance,
    DiscreteTime,
    FiniteSet,
    Guarantee,
    Precision,
    TimeDomain,
    TransitionData,
    Uncertainty,
    UnknownSystem,
    as_time_domain,
    compose,
    is_continuous_time,
    is_discrete_time,
    is_static_map,
)
from ddma.core.guarantee.abstractions import Method


# --------------------------------------------------------------------- D3: open time domains
@dataclass(frozen=True)
class _HybridTime(TimeDomain):
    def to_dict(self):
        return {"type": "hybrid_time"}


def test_new_time_domain_is_accepted_and_answers_false():
    h = _HybridTime()
    assert as_time_domain(h) is h
    assert not is_discrete_time(h)
    assert not is_continuous_time(h)
    assert not is_static_map(h)
    assert isinstance(DiscreteTime(), TimeDomain)


def test_non_time_domain_still_raises():
    with pytest.raises(TypeError):
        as_time_domain(3.0)


# --------------------------------------------------------------------- C3, C8: Box
def test_box_contains_rejects_wrong_dimension():
    B = Box([0, 0], [1, 1])
    assert B.contains([0.5, 0.5]) is True
    assert list(B.contains([[0.5, 0.5], [2, 0]])) == [True, False]
    with pytest.raises(ValueError):
        B.contains([0.5, 0.5, 99, 99])
    with pytest.raises(ValueError):
        B.contains(np.full((3, 4), 0.5))


def test_box_contains_scalar_in_one_dimension():
    B = Box([0], [1])
    assert B.contains(0.5) is True
    assert B.contains([0.5]) is True
    assert list(B.contains([[0.5], [2.0]])) == [True, False]
    # a 1-D array of values is that many points, as for FiniteSet
    assert list(B.contains(np.array([0.5, 2.0]))) == [True, False]
    assert list(FiniteSet([0.0, 1.0]).contains(np.array([0.0, 5.0]))) == [True, False]


def test_box_rejects_nan():
    with pytest.raises(ValueError):
        Box([np.nan], [1])
    with pytest.raises(ValueError):
        Box([0], [np.nan])


# --------------------------------------------------------------------- C6, C7: copies
def test_finite_set_copies_a_1d_array():
    p = np.array([0.0, 1.0, 2.0])
    S = FiniteSet(p)
    p[0] = 5.0
    assert S.points.ravel().tolist() == [0.0, 1.0, 2.0]
    assert not S.contains(5.0)


def test_precision_copies_epsilon():
    e = np.array([0.1, 0.2])
    P = Precision(e)
    e[0] = -1.0
    assert P.epsilon.tolist() == [0.1, 0.2]
    with pytest.raises(ValueError):
        P.epsilon[0] = -1.0
    assert isinstance(Precision(0.5).epsilon, float)


# --------------------------------------------------------------------- C4: known part shape
def _data():
    X = np.array([[0.0], [1.0], [2.0]])
    return X, np.zeros((3, 1)), X + 1.0


def test_known_part_1d_is_one_column():
    X, U, Xn = _data()
    g = lambda X, U: 0.5 * X[:, 0]  # noqa: E731
    Z, R = TransitionData(X, U, Xn).regression(g)
    assert R.shape == (3, 1)
    np.testing.assert_allclose(R[:, 0], Xn[:, 0] - 0.5 * X[:, 0])
    Z2, R2 = ddma.transitions_to_data(X, U, Xn, g)
    np.testing.assert_array_equal(R, R2)
    back = TransitionData.from_regression(Z, R, 1, g)
    np.testing.assert_allclose(back.successors, Xn)


def test_known_part_wrong_shape_raises():
    X, U, Xn = _data()
    with pytest.raises(ValueError):
        TransitionData(X, U, Xn).regression(lambda X, U: np.zeros((3, 2)))
    with pytest.raises(ValueError):
        ddma.transitions_to_data(X, U, Xn, lambda X, U: np.zeros(4))


def test_known_part_constant_broadcasts():
    X, U, Xn = _data()
    for c in (1.0, np.array([1.0]), np.ones((1, 1))):
        _, R = TransitionData(X, U, Xn).regression(lambda X, U, c=c: c)
        np.testing.assert_allclose(R, X)


def test_known_part_ambiguous_1d_raises():
    X = np.array([[0.0, 1.0], [2.0, 3.0]])
    U = np.zeros((2, 1))
    with pytest.raises(ValueError):  # one value per sample, or a constant row?
        TransitionData(X, U, X).regression(lambda X, U: X[:, 0])
    _, R = TransitionData(X, U, X).regression(lambda X, U: np.ones((1, 2)))
    np.testing.assert_allclose(R, X - 1.0)


# --------------------------------------------------------------------- C5: compose
def test_compose_refuses_a_different_middle_system():
    X = Box([0], [1])
    A = UnknownSystem(X, Box([0], [1]), name="A")
    C = UnknownSystem(X, Box([0], [1]), name="C")
    B1 = UnknownSystem(X, Box([0], [1]), name="B")
    m = Method("test")
    gs = (Guarantee(ControlledInvariance()),)

    def record(concrete, abstract, method):  # an abstraction without a relation
        return Abstraction(concrete, abstract, None, gs, method)

    a1 = record(concrete=A, abstract=B1, method=m)
    for B2 in (
        UnknownSystem(X, Box([10], [20]), name="B"),
        UnknownSystem(X, Box([0], [1]), name="B", disturbance=Uncertainty(Box([-5], [5]))),
        UnknownSystem(X, Box([0], [1]), name="B", initial=Box([0], [0.5])),
    ):
        with pytest.raises(ValueError):
            compose(a1, record(concrete=B2, abstract=C, method=m), strict=False)
    same = UnknownSystem(X, Box([0], [1]), name="B")
    assert compose(a1, record(concrete=same, abstract=C, method=m), strict=False).concrete is A


# --------------------------------------------------------------------- C2: n_w_pairs refused
def test_n_w_pairs_is_refused_with_an_explanation():
    with pytest.raises(TypeError, match="independent pairs"):
        ddma.scenario_confidence(n_w_pairs=1_000_000, beta=1e-6)
    with pytest.raises(TypeError, match="n_scenarios"):
        ddma.core.estimated_bounds_assumptions(
            n_w_pairs=100, beta=0.01, m=1, J_lo=np.zeros((1, 2)), J_hi=np.ones((1, 2)), w=[0.1]
        )
    assert ddma.scenario_confidence(n_scenarios=500, beta=1e-6) == pytest.approx(1e-6 ** (1 / 500))


# --------------------------------------------------------------------- C1: infinite bounds
def test_linear_successor_box_with_infinite_bounds():
    from ddma.core import LinearSystem

    inf = np.inf
    L = LinearSystem(
        A=np.array([[1.0, 2.0], [0.0, -1.0]]),
        B=np.array([[1.0], [0.0]]),
        state_space=Box([-inf, -inf], [inf, inf]),
        input_space=Box([0], [1]),
    )
    lo, hi = L.successor_box([[-1, 0]], [[1, inf]], [[0]], [[1]])
    assert not np.any(np.isnan(lo)) and not np.any(np.isnan(hi))
    np.testing.assert_array_equal(lo, [[-1, -inf]])
    np.testing.assert_array_equal(hi, [[inf, 0]])
    # a coordinate that does not depend on the unbounded one stays bounded
    lo, hi = L.successor_box([[-inf, 0]], [[inf, 1]], [[0]], [[1]])
    np.testing.assert_array_equal(lo, [[-inf, -1]])
    np.testing.assert_array_equal(hi, [[inf, 0]])
    # finite boxes: the same numbers as before (centre and radius form)
    lo, hi = L.successor_box([[-1, 0]], [[1, 2]], [[0]], [[1]])
    np.testing.assert_array_equal(lo, [[-1, -2]])
    np.testing.assert_array_equal(hi, [[6, 0]])


def test_linear_successor_box_degenerate_and_per_row():
    from ddma.core import LinearSystem

    inf = np.inf
    rng = np.random.default_rng(0)
    L = LinearSystem(
        A=rng.normal(size=(3, 3)),
        B=np.zeros((3, 1)),
        state_space=Box([-inf] * 3, [inf] * 3),
        input_space=Box([0], [1]),
    )
    with pytest.raises(ValueError):
        L.successor_box([[inf, 0, 0]], [[inf, 1, 1]], [[0]], [[1]])
    xl = rng.normal(size=(1, 3))
    alone = L.successor_box(xl, xl + 1, [[0]], [[1]])
    batch = L.successor_box(
        np.vstack([xl, xl]), np.vstack([xl + 1, [[inf, 1, 1]]]), [[0], [0]], [[1], [1]]
    )
    # finite row unchanged, up to the last bit: BLAS multiplies one row with other kernels than
    # two (Linux ARM)
    np.testing.assert_allclose(alone[0][0], batch[0][0], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(alone[1][0], batch[1][0], rtol=1e-14, atol=1e-14)
