"""Gaussian process regression with sure bounds (Hashimoto et al. 2022, R-0123 items 1 to 4)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.numerics.rkhs_regression import (  # noqa: E402
    KERNELS,
    NoisyGaussianProcess,
    RadialKernel,
    polynomial_rkhs_norm,
    rkhs_norm_lower_bound,
)


def combination(kernel, rng, m=8, n=1, norm=1.0):
    """A function sum_i a_i k(c_i, .) with a known norm, which is exactly ``norm``."""
    c = rng.uniform(-2, 2, (m, n))
    a = rng.normal(size=m)
    a *= norm / np.sqrt(a @ kernel(c, c) @ a)
    return lambda x: kernel(np.asarray(x).reshape(-1, n), c) @ a


@pytest.mark.parametrize("name", KERNELS)
@pytest.mark.parametrize("bound", ["last", "prefixes", "reed", "both"])
@pytest.mark.parametrize("noise, reg", [(0.0, None), (0.05, None), (0.05, 0.3), (0.05, 0.005)])
def test_bounds_contain_every_function_of_known_norm(name, bound, noise, reg):
    kernel = RadialKernel(name, 0.8, 1.7)
    q = np.linspace(-2, 2, 101)
    for seed in range(6):
        rng = np.random.default_rng(seed)
        f = combination(kernel, rng, norm=1.5)
        x = rng.uniform(-2, 2, 25)
        # the worst noise is at the ends of its range
        y = f(x) + noise * rng.choice([-1.0, 1.0], 25)
        gp = NoisyGaussianProcess(kernel, x, y, 1.5, noise, reg, bound)
        lo, hi = gp.interval(q)
        assert np.all(lo <= f(q) + 1e-7) and np.all(f(q) <= hi + 1e-7)


def test_prefixes_equal_separate_fits_and_only_tighten():
    kernel = RadialKernel("matern32", 0.7)
    rng = np.random.default_rng(0)
    f = combination(kernel, rng)
    x, q = rng.uniform(-2, 2, 12), np.linspace(-2, 2, 40)
    y = f(x) + rng.uniform(-0.1, 0.1, 12)
    lo, hi = np.full(40, -1.0), np.full(40, 1.0)  # no data: |f| <= B sqrt(k(x, x))
    old = NoisyGaussianProcess(kernel, x[:0], y[:0], 1.0, 0.1)
    np.testing.assert_allclose(old.interval(q), (lo, hi))
    for t in range(1, 13):
        a, b = NoisyGaussianProcess(kernel, x[:t], y[:t], 1.0, 0.1, bound="last").interval(q)
        lo, hi = np.maximum(lo, a), np.minimum(hi, b)
        gp = old.add(x[t - 1 : t], y[t - 1 : t])
        np.testing.assert_allclose(gp.interval(q), (lo, hi), atol=1e-9)
        assert np.all(gp.half_width(q) <= old.half_width(q) + 1e-12)
        old = gp


def test_lemma_2_by_hand():
    """One observation y = 0.6 at 0 with k(0, 0) = 1, sigma = v = 0.5, B = 1: mean 0.6 / 1.25,
    variance 1 - 1 / 1.25, beta^2 = 1 - 0.36 / 1.25 + 1."""
    gp = NoisyGaussianProcess(RadialKernel(), [0.0], [0.6], 1.0, 0.5, bound="last")
    mean, var = gp.posterior([0.0])
    np.testing.assert_allclose([mean[0], var[0], gp.beta**2], [0.48, 0.2, 1.712])
    lo, hi = gp.interval([0.0])
    r = np.sqrt(1.712 * 0.2)
    np.testing.assert_allclose([lo[0], hi[0]], [0.48 - r, 1.0])  # cut by |d| <= B


def test_data_that_contradict_the_prior_are_refused():
    kernel = RadialKernel("matern32")
    with pytest.raises(ValueError, match="contradict"):
        NoisyGaussianProcess(kernel, [0.0, 1.0], [0.1, 3.0], 1.0, 0.1)
    with pytest.raises(ValueError, match="contradict"):  # two values at one point
        NoisyGaussianProcess(kernel, np.zeros(2), [0.5, -0.5], 1.0, 0.01, 1e-3)


@pytest.mark.parametrize("name", KERNELS)
def test_box_range_and_lemma_1(name):
    kernel = RadialKernel(name, (0.6, 1.4))
    rng = np.random.default_rng(3)
    f = combination(kernel, rng, n=2)
    x = rng.uniform(-2, 2, (30, 2))
    gp = NoisyGaussianProcess(kernel, x, f(x), 1.0)
    lo = rng.uniform(-2, 1.7, (40, 2))
    hi = lo + rng.uniform(0, 0.3, (40, 2))
    last = np.inf
    one = gp.box_range(lo, hi, 1)
    for parts in (1, 4):
        a, b = gp.box_range(lo, hi, parts)
        assert np.all((one[0] <= a) & (b <= one[1]))
        for _ in range(50):
            y = f(lo + rng.uniform(size=lo.shape) * (hi - lo))
            assert np.all((a <= y + 1e-9) & (y <= b + 1e-9))
        assert np.mean(b - a) < last
        last = np.mean(b - a)
    # the RKHS distance bounds the change of f and is at most Lemma 1's square root
    u, v = rng.uniform(-2, 2, (2, 500, 2))
    dist = kernel.distance(u - v)
    assert np.all(np.abs(f(u) - f(v)) <= dist + 1e-12)
    root = kernel.holder_constant(1.0, 2) * np.sqrt(np.max(np.abs(u - v), axis=1))
    assert np.all(dist <= root + 1e-12)


@pytest.mark.parametrize("name", KERNELS)
def test_slope_is_the_largest_derivative(name):
    kernel = RadialKernel(name, 0.7, 2.0)
    r = np.linspace(1e-6, 8, 200_001)
    k = kernel(np.zeros((1, 1)), r[:, None])[0]
    assert np.max(np.abs(np.diff(k) / np.diff(r))) == pytest.approx(kernel.slope(), rel=1e-4)


@pytest.mark.parametrize("name", ["exponential", "matern32"])
def test_polynomial_norm_is_the_limit_of_the_interpolants(name):
    kernel = RadialKernel(name, 1.3, 0.6)
    coef = [0.3, -1.0, 0.5, 0.2]
    exact = polynomial_rkhs_norm(coef, -1.0, 2.0, kernel)
    x = np.linspace(-1, 2, 600)
    y = np.polynomial.polynomial.polyval(x, coef)
    low = [rkhs_norm_lower_bound(kernel, x[::s], y[::s], 1e-6) for s in (100, 10, 1)]
    assert low[0] < low[1] < low[2] <= exact * (1 + 1e-9)
    assert low[2] == pytest.approx(exact, rel=3e-3)


def test_no_polynomial_in_the_gaussian_space():
    kernel = RadialKernel("squared_exponential")
    assert polynomial_rkhs_norm([1.0], 0, 1, kernel) == np.inf
    assert polynomial_rkhs_norm([0.0, 0.0], 0, 1, kernel) == 0.0
    with pytest.raises(ValueError, match="no formula"):
        polynomial_rkhs_norm([1.0], 0, 1, RadialKernel("matern52"))


def test_norm_estimate_with_noise_is_still_a_lower_bound():
    kernel = RadialKernel("matern52")
    rng = np.random.default_rng(5)
    f = combination(kernel, rng, norm=2.0)
    x = np.linspace(-2, 2, 40)
    y = f(x) + rng.uniform(-0.05, 0.05, 40)
    assert rkhs_norm_lower_bound(kernel, x, y, 1.0, 0.05) <= 2.0


@pytest.mark.parametrize("bound", ["last", "prefixes", "both"])
def test_repeated_points_and_small_regularisers_are_not_refused(bound):
    """Data that agree with the bounds are never called contradictory (rounding margin)."""
    kernel = RadialKernel("matern32")
    q = np.linspace(-1, 1, 21)
    for noise, reg in ((0.1, 1e-3), (0.1, 1e-4), (1e-4, None), (1e-6, None)):
        for seed in range(25):
            rng = np.random.default_rng(seed)
            f = combination(kernel, rng)
            x = np.repeat(rng.uniform(-1, 1, 6), 10)
            y = f(x) + noise * rng.choice([-1.0, 1.0], 60)
            lo, hi = NoisyGaussianProcess(kernel, x, y, 1.0, noise, reg, bound).interval(q)
            assert np.all((lo <= f(q) + 1e-9) & (f(q) <= hi + 1e-9))


@pytest.mark.parametrize("bound", ["last", "prefixes", "reed", "both"])
def test_an_impossible_value_is_noticed(bound):
    with pytest.raises(ValueError, match="contradict"):
        NoisyGaussianProcess(RadialKernel(), [0.0], [10.0], 1.0, 1.0, 0.1, bound).box_range(
            [0.0], [0.1]
        )


def test_bad_arguments():
    kernel = RadialKernel()
    for bad in (dict(name="rbf"), dict(lengthscale=0.0), dict(variance=-1.0)):
        with pytest.raises(ValueError):
            RadialKernel(**bad)
    with pytest.raises(ValueError, match="one value"):
        NoisyGaussianProcess(kernel, [0.0, 1.0], [1.0], 2.0)
    with pytest.raises(ValueError, match="too small"):
        NoisyGaussianProcess(kernel, [0.0], [1.0], 2.0, 0.0, 1e-9)
    with pytest.raises(ValueError, match="norm_bound"):
        NoisyGaussianProcess(kernel, [0.0], [1.0], np.inf)
    with pytest.raises(ValueError, match="bound must"):
        NoisyGaussianProcess(kernel, [0.0], [1.0], 2.0, bound="best")
