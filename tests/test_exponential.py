"""The matrix exponential, the covariance and the drift (ddma.core.system.exponential)."""

import re
from math import lgamma
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma.benchmarks import arch_linear
from ddma.core import (
    Box,
    ExponentialOutOfRange,
    LinearJumpDiffusion,
    linear_flow,
    matrix_exponential,
)
from ddma.methods.forward_complete import linear_beta, linear_gamma
from ddma.methods.symbolic import LipschitzGrowthBound


@pytest.mark.parametrize("f", [3.0, -2.0])
@pytest.mark.parametrize("gap", [0.0, 4.4e-16, 1e-14, 1e-12, 1e-8, 1e-3, 0.5])
def test_nearly_equal_diagonal_entries(f, gap):
    """SciPy 1.18.1 returns 128.0 in place of 8 e^3 = 160.7 for [[3, 8], [0, 3 + 4.4e-16]]."""
    a, b = f, f + gap
    E, C, d = linear_flow([[a, 8.0], [0.0, b]], 1.0, Q=np.diag([1.0, 1e-4]), c=[1.0, 0.0])
    off = 8 * np.exp(a) * (np.expm1(b - a) / (b - a) if b > a else 1.0)
    exact = np.array([[np.exp(a), off], [0.0, np.exp(b)]])
    np.testing.assert_allclose(E, exact, rtol=1e-12)
    lower = [[np.exp(a), 0.0], [off, np.exp(b)]]
    np.testing.assert_allclose(matrix_exponential([[a, 0.0], [8.0, b]]), lower, rtol=1e-12)
    np.testing.assert_allclose(d, [np.expm1(a) / a, 0.0], rtol=1e-12)
    np.testing.assert_allclose(C[1, 1], 1e-4 * np.expm1(2 * b) / (2 * b), rtol=1e-12)
    # C[0, 0] = int e^{2as} + 1e-4 (8 s)^2 e^{2as} ds for equal entries
    if gap < 1e-8:
        s, w = np.polynomial.legendre.leggauss(60)
        s, w = (s + 1) / 2, w / 2
        exact = np.sum(w * np.exp(2 * a * s) * (1 + 1e-4 * (8 * s) ** 2))
        np.testing.assert_allclose(C[0, 0], exact, rtol=1e-7)


@pytest.mark.parametrize("n, rate", [(10, 3.0), (60, 3.0), (60, 40.0)])
def test_a_long_chain_with_nearly_equal_rates(n, rate):
    """A chain of n states that decay at the same rate r up to rounding: entry (i, i + k) of
    e^{At} is e^{-r} r^k / k!, the probability of k events of a Poisson process."""
    ulp = np.spacing(rate) * (np.arange(n) % 3 - 1)
    E = matrix_exponential(np.diag(-rate + ulp) + np.diag(np.full(n - 1, rate), 1))
    k = np.arange(n)
    exact = np.exp(k * np.log(rate) - rate - np.array([lgamma(j + 1.0) for j in k]))
    np.testing.assert_allclose(E[0], exact, rtol=1e-11)
    np.testing.assert_allclose(E[:, -1], exact[::-1], rtol=1e-11)


@pytest.mark.parametrize("name, n", [("building", 48), ("pde", 84), ("iss", 270)])
@pytest.mark.parametrize("tau", [0.01, 1.0])
def test_the_large_systems(name, n, tau):
    """The largest linear systems in ddma. They are not triangular, so SciPy's fault does not
    touch them; on 2026-12-23 SciPy and ddma both agreed with the enclosures of Arb (300 bits,
    python-flint) within 6e-13 of the largest entry."""
    expm = pytest.importorskip("scipy.linalg").expm
    A, B, _ = arch_linear.load(name)
    assert len(A) == n
    M = np.zeros((n + B.shape[1],) * 2)
    M[:n, :n], M[:n, n:] = A, B
    ref = expm(M * tau)
    E, C, d = linear_flow(A, tau, Q=B @ B.T, c=B)
    assert np.abs(E - ref[:n, :n]).max() <= 2e-12 * np.abs(ref[:n, :n]).max()
    assert np.abs(d - ref[:n, n:]).max() <= 2e-12 * np.abs(ref[:n, n:]).max()
    # the covariance solves A C + C A^T + Q = e^{At} Q e^{A^T t}
    rest = A @ C + C @ A.T + B @ B.T - E @ B @ B.T @ E.T
    assert np.abs(rest).max() <= 1e-11 * (np.abs(A) @ np.abs(C)).max()


def test_a_large_input_does_not_cost_accuracy():
    """An augmented matrix [[A, b], [0, 0]] with a large b: halving by its norm would lose
    digits."""
    A = np.array([[-1.0, 2.0], [0.3, -2.0]])
    M = np.block([[A, 1e9 * np.eye(2)], [np.zeros((2, 4))]])
    P = matrix_exponential(M)
    E, _, d = linear_flow(A, 1.0, c=1e9 * np.eye(2))
    np.testing.assert_allclose(P[:2, :2], E, rtol=1e-12)
    np.testing.assert_allclose(P[:2, 2:], d, rtol=1e-12)
    np.testing.assert_allclose(A @ d, 1e9 * (E - np.eye(2)), rtol=1e-12)


def test_special_cases():
    np.testing.assert_array_equal(matrix_exponential(np.zeros((3, 3))), np.eye(3))
    np.testing.assert_allclose(matrix_exponential([[-700.0]]), [[np.exp(-700.0)]], rtol=1e-12)
    N = np.diag([1e5, 1e5], 1)  # nilpotent: 1 + N + N^2 / 2
    np.testing.assert_array_equal(matrix_exponential(N), np.eye(3) + N + N @ N / 2)
    A = np.array([[0.0, 5.0], [-5.0, 0.0]])
    E, _, d = linear_flow(A, -2.0, c=[1.0, 0.0])  # backwards
    np.testing.assert_allclose(E, [[np.cos(10), -np.sin(10)], [np.sin(10), np.cos(10)]], rtol=1e-12)
    np.testing.assert_allclose(d, [-np.sin(10) / 5, (np.cos(10) - 1) / 5], rtol=1e-12)
    E, C, d = linear_flow(A, 0.0, Q=np.eye(2), c=np.eye(2))
    assert np.array_equal(E, np.eye(2)) and not C.any() and not d.any()
    assert linear_flow(A, 1.0)[1:] == (None, None)


def test_wrong_arguments():
    for F, t, kw in [
        (np.ones((2, 3)), 1.0, {}),
        ([[np.nan]], 1.0, {}),
        ([[1.0]], np.inf, {}),
        (np.eye(2), 1.0, {"Q": np.eye(3)}),
        (np.eye(2), 1.0, {"c": np.ones(3)}),
    ]:
        with pytest.raises(ValueError):
            linear_flow(F, t, **kw)


@pytest.mark.parametrize(
    "F, t", [([[1e300]], 1e300), ([[1e300]], 1.0), ([[800.0]], 1.0), ([[800.0, 0], [0, -1]], 1.0)]
)
def test_an_overflow_is_refused(F, t):
    """Not infinite or undefined entries, which a later comparison could let pass."""
    with pytest.raises(OverflowError):
        linear_flow(F, t, c=np.ones(len(F)))


def test_no_other_matrix_exponential_in_ddma():
    """SciPy's expm must not come back."""
    root = Path(ddma.__file__).parent
    found = [
        f"{p.relative_to(root)}: {line.strip()}"
        for p in root.rglob("*.py")
        if p.name != "exponential.py"
        for line in p.read_text(encoding="utf-8").splitlines()
        if re.search(r"\bexpm\b|\bexpm_multiply\b|cont2discrete|\bc2d\(", line)
    ]
    assert found == []


def test_extreme_sizes_are_right_or_refused():
    # the products that measure F underflow here; a plain power series would give -1e7
    with pytest.raises(ValueError):  # ExponentialOutOfRange is a ValueError too
        matrix_exponential(np.array([[0, 1e82], [-1e-82, 0]]) * 20)
    with pytest.raises(ExponentialOutOfRange):
        matrix_exponential([[-1.0, 1e80], [0.0, -1.0]])
    with pytest.raises(ExponentialOutOfRange):
        linear_flow(np.diag([-1e12, -1.0]), 1.0)
    E = matrix_exponential([[0.0, 1e200], [0.0, 0.0]])
    np.testing.assert_array_equal(E, [[1.0, 1e200], [0.0, 1.0]])


@pytest.mark.parametrize("a", [1e3, 1e6, 1.9e7, 1e8])
def test_growth_bound_of_a_stiff_system(a):
    """The slow entry loses about 2^k eps in k doublings: the fixed margin 1e-9 did not cover it
    for a = 1.9e7."""
    for y in np.linspace(1.0, 2.0, 40):
        slow = 2.376923076923077 * y
        r = LipschitzGrowthBound(np.diag([-a * y, -slow]), 1.0)([0.0, 1.0])
        assert np.exp(-slow) <= r[1] <= np.exp(-slow) * (1 + 1e-4)


def test_other_bounds_of_stiff_systems():
    # 6.5e-9 too small with the fixed margin
    beta = linear_beta(np.diag([-1.67794178976349e7, 1.0]))
    assert beta(0.2, 1.0) >= 0.2 * np.e
    assert linear_beta([[1.0]])(0.2, 1.0) == pytest.approx(0.2 * np.e, rel=1e-14)


def test_bounds_out_of_range_are_infinite():
    assert np.all(np.isinf(LipschitzGrowthBound([[800.0]], 1.0)([1.0])))
    assert linear_beta([[800.0]])(1.0, 1.0) == np.inf
    assert linear_gamma([[800.0]], [[1.0]])(1.0, 1.0) == np.inf


def test_moments_name_the_time_that_is_out_of_range():
    s = LinearJumpDiffusion(
        A=[[1.0]], G=[[1.0]], state_space=Box([-9.0], [9.0]), input_space=Box([], [])
    )
    with pytest.raises(ExponentialOutOfRange, match="t = 400"):
        s.moments([1.0], [1.0, 400.0])
