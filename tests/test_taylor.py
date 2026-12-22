"""First-order Taylor models: the models contain the functions, and their remainders shrink
quadratically (Mathiesen et al. 2025, Prop. 1, App. D.1)."""

import numpy as np
import pytest

from ddma.numerics.taylor import TaylorModel, taylor_variables

FUNCTIONS = {
    "polynomial": lambda z: np.stack([z[:, 0] ** 2 * z[:, 1] - 3 * z[:, 2] ** 3, z[:, 0]], 1),
    "trigonometric": lambda z: np.stack([np.sin(3 * z[:, 0]) * np.cos(z[:, 1] * z[:, 2])], 1),
    "quotient": lambda z: np.stack([(1 + z[:, 0]) / (4 + z[:, 1] * z[:, 2]), 2 / (3 + z[:, 0])], 1),
    "exp and log": lambda z: np.stack([np.exp(-z[:, 0] ** 2) * np.log(3 + z[:, 1])], 1),
    "roots": lambda z: np.stack(
        [np.sqrt(1.5 + z[:, 0]) + np.cbrt(z[:, 1]), (2 + z[:, 2]) ** 1.5, np.sqrt(z[:, 0] ** 2)], 1
    ),
    "saturations": lambda z: np.stack(
        [np.tanh(2 * z[:, 0]) + np.arctan(z[:, 1]), np.abs(z[:, 2] - 0.1)], 1
    ),
    "pieces": lambda z: np.stack(
        [np.maximum(z[:, 0], z[:, 1] ** 2), np.minimum(z[:, 2], 0.2), np.square(z[:, 1])], 1
    ),
    "matrix": lambda z: np.hstack([z @ np.array([[1.0, -2], [0, 3], [4, 0]]), np.sin(z[:, :1])]),
}  # fmt: skip


def _boxes(rng, k, width):
    c = rng.uniform(-1, 1, (k, 3))
    r = width * rng.uniform(0, 1, (k, 3))
    return np.maximum(c - r, -1), np.minimum(c + r, 1)


@pytest.mark.parametrize("name", FUNCTIONS)
@pytest.mark.parametrize("width", [1.0, 0.1, 1e-3])
def test_models_contain_the_function(name, width):
    f = FUNCTIONS[name]
    rng = np.random.default_rng(0)
    lo, hi = _boxes(rng, 40, width)
    m = f(taylor_variables(lo, hi))
    assert isinstance(m, TaylorModel) and np.all(m.r_lo <= m.r_hi)
    a, b = m.range()
    t = np.concatenate([rng.uniform(-1, 1, (60, 3)), np.sign(rng.uniform(-1, 1, (20, 3)))])
    for s in t:
        y = f(0.5 * (lo + hi) + 0.5 * (hi - lo) * s)
        rest = y - m.value - m.linear @ s
        assert np.all(rest >= m.r_lo - 1e-13) and np.all(rest <= m.r_hi + 1e-13)
        assert np.all(y >= a - 1e-13) and np.all(y <= b + 1e-13)


def test_the_value_and_slope_are_those_of_the_function():
    f = FUNCTIONS["trigonometric"]
    c, r = np.array([[0.2, -0.3, 0.7]]), 1e-3
    m = f(taylor_variables(c - r, c + r))
    h = 1e-6
    grad = [(f(c + h * e) - f(c - h * e))[0, 0] / (2 * h) for e in np.eye(3)]
    assert m.value[0, 0] == pytest.approx(f(c)[0, 0])
    assert np.allclose(m.linear[0, 0] / r, grad, atol=1e-7)


def test_remainders_shrink_quadratically():
    f = FUNCTIONS["quotient"]
    c = np.array([[0.2, -0.3, 0.7]])
    gaps = []
    for r in (0.1, 0.05):
        m = f(taylor_variables(c - r, c + r))
        gaps.append((m.r_hi - m.r_lo)[0, 0])
    assert 3.5 < gaps[0] / gaps[1] < 4.5


def test_the_remainder_of_one_function_is_exact():
    """x^3 on [-1, 1]: the tangent at 0 is 0, so the remainder is the range [-1, 1]; sin on
    a whole period keeps the largest gap to its tangent."""
    m = taylor_variables([[-1.0]], [[1.0]]) ** 3
    assert (m.r_lo[0, 0], m.r_hi[0, 0]) == (-1.0, 1.0)
    m = np.sin(taylor_variables([[-4.0]], [[4.0]]))
    y = np.linspace(-4, 4, 100_001)
    gap = np.sin(y) - y
    assert m.r_hi[0, 0] == pytest.approx(gap.max(), abs=1e-9)
    assert m.r_lo[0, 0] == pytest.approx(gap.min(), abs=1e-9)


def test_what_is_not_supported_raises():
    z = taylor_variables([[-1.0, -1.0]], [[1.0, 1.0]])
    with pytest.raises(TypeError):
        np.arcsinh(z)
    with pytest.raises(TypeError):
        np.where(z.value > 0, z, 0)  # no pointwise branches
    with pytest.raises(TypeError):
        _ = z[:, 0] > 0
    with pytest.raises(TypeError):
        bool(z)
    with pytest.raises(TypeError):
        np.sort(z)
    with pytest.raises(ValueError, match="contains 0"):
        1 / z
    with pytest.raises(ValueError, match="domain"):
        np.log(z)
    with pytest.raises(ValueError, match="different boxes"):
        z[:, 0] + taylor_variables([[0.0]], [[1.0]])[:, 0]
    with pytest.raises(ValueError):
        taylor_variables([[1.0]], [[0.0]])


def test_sums_over_any_form_of_axis():
    """Regression: an axis given as a tuple or a NumPy integer must not reach the variables."""
    P = np.array([[1.0, 0.0], [5.0, 0.0]])
    z = taylor_variables([[-1.0, -1.0]], [[1.0, 1.0]]) @ P
    for axis in (1, -1, (-1,), (1,), np.int64(-1)):
        assert np.allclose(np.sum(z, axis=axis).linear, [[1.0, 5.0]])
    assert np.allclose(np.sum(z).linear, [1.0, 5.0])
    with pytest.raises(ValueError):
        z.sum(axis=2)
    with pytest.raises(TypeError):
        _ = 2.0**z
    with pytest.raises(TypeError, match="exponent"):
        _ = np.array([2.0]) ** z
