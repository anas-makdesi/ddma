"""Tests of ddma.numerics.polynomials (exact polynomials, Bernstein bounds)."""

from fractions import Fraction

import numpy as np
import pytest

from ddma.numerics.polynomials import (
    Polynomial,
    polynomial_range,
    polynomial_variables,
    round_down,
    round_up,
)


def test_arithmetic_is_exact():
    x, y = polynomial_variables(2)
    p = (x + 0.1 * y) ** 2 - x * x - 0.2 * x * y
    # 0.2 is twice 0.1 as floats, so only y^2 with the exact square of the float 0.1 is left
    assert p.terms == {(0, 2): Fraction(0.1) ** 2}
    assert (1 - x).terms == {(0, 0): 1, (1, 0): -1}
    assert (x / 4).terms == {(1, 0): Fraction(1, 4)}
    assert (np.float64(2) * x).terms == {(1, 0): 2}
    assert p.degree == 2 and Polynomial(2, {}).degree == 0


def test_values_and_composition():
    x, y = polynomial_variables(2)
    p = x**3 - 2 * x * y + 0.5
    q = p.compose([x + y, x * y])
    pts = np.random.default_rng(0).uniform(-2, 2, (20, 2))
    a, b = pts.T
    np.testing.assert_allclose(p(pts), a**3 - 2 * a * b + 0.5)
    np.testing.assert_allclose(q(pts), (a + b) ** 3 - 2 * (a + b) * a * b + 0.5, atol=1e-12)
    assert p.exact([1, 0.25]) == Fraction(1)


def test_refused_operations():
    x = polynomial_variables(1)[0]
    with pytest.raises(TypeError):
        x**0.5
    with pytest.raises(TypeError):
        x**-1
    with pytest.raises(TypeError):
        x * np.ones(2)
    with pytest.raises(ValueError):
        x * np.inf
    with pytest.raises(ValueError):
        x + polynomial_variables(2)[0]


def test_range_against_known_extrema():
    x = polynomial_variables(1)[0]
    # x^3 - 3 x on [-2, 2]: -2 and 2, taken at the ends and inside
    assert polynomial_range(x**3 - 3 * x, [-2], [2]) == (-2, 2)
    lo, hi, a, b = polynomial_range(x * x - x, [0], [1], points=True)
    assert lo <= -0.25 <= lo + 1e-8 and hi == 0
    assert abs(a[0] - 0.5) < 1e-3 and b[0] in (0, 1)
    assert polynomial_range(0 * x + 3, [0], [1]) == (3, 3)
    assert polynomial_range(x, [0.3], [0.3]) == (0.3, 0.3)


def test_range_contains_samples_and_is_tight():
    rng = np.random.default_rng(1)
    v = polynomial_variables(3)
    for _ in range(5):
        p = sum(float(rng.normal()) * v[0] ** int(i) * v[1] ** int(j) * v[2] ** int(k)
                for i, j, k in rng.integers(0, 4, (6, 3)))  # fmt: skip
        lo, hi = [-1.5, 0.2, -1], [1, 2, 0.7]
        a, b, xa, xb = polynomial_range(p, lo, hi, tol=1e-6, points=True)
        w = p(rng.uniform(lo, hi, (20000, 3)))
        assert a <= w.min() and w.max() <= b
        assert abs(p(xa)[0] - a) <= 2e-6 and abs(p(xb)[0] - b) <= 2e-6


def test_range_stays_valid_when_boxes_run_out():
    x, y = polynomial_variables(2)
    p = (x - y) ** 4 - (x - y) ** 2
    a, b = polynomial_range(p, [-1, -1], [1, 1], max_boxes=3)
    assert a <= -0.25 and b >= 12


def test_rounding_goes_outwards():
    q = Fraction(1, 3)
    assert Fraction(round_down(q)) < q < Fraction(round_up(q))
    assert round_up(Fraction(1, 2)) == round_down(Fraction(1, 2)) == 0.5
