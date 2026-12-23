"""Gaussian process bounds with a confidence (R-0124, items 1 to 3)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.numerics.gp_confidence import (  # noqa: E402
    ConfidentGaussianProcess,
    rkhs_approximation,
)
from ddma.numerics.rkhs_regression import RadialKernel  # noqa: E402

SE = RadialKernel("squared_exponential", (0.8, 1.3), 1.7)
Z = np.array([[-0.5, 0.2], [0.3, -0.9], [0.9, 0.8]])
C = np.array([0.7, -0.5, 0.4])
B = float(np.sqrt(C @ SE(Z, Z) @ C))  # the exact norm of f
R = 0.1


def f(x):
    return SE(x, Z) @ C


def data(rng, T=40, noise=R):
    x = rng.uniform(-1, 1, (T, 2))
    return x, f(x) + noise * rng.normal(size=T)


def test_posterior_and_beta_against_the_formulas():
    x, y = data(np.random.default_rng(0))
    g = ConfidentGaussianProcess(SE, x, y, B, R, 0.1, regulariser=0.3)
    K, q = SE(x, x), np.random.default_rng(1).uniform(-1, 1, (7, 2))
    G = np.linalg.inv(K + 0.09 * np.eye(40))
    mean = SE(q, x) @ G @ y
    sd = np.sqrt(1.7 - np.einsum("qi,ij,qj->q", SE(q, x), G, SE(q, x)))
    beta = B + R / 0.3 * np.sqrt(2 * np.log(10) + np.linalg.slogdet(np.eye(40) + K / 0.09)[1])
    assert np.isclose(g.beta, beta, rtol=1e-9)
    lo, hi = g.interval(q)
    top = B * np.sqrt(1.7)
    assert np.allclose(lo, np.maximum(mean - beta * sd, -top), atol=1e-9)
    assert np.allclose(hi, np.minimum(mean + beta * sd, top), atol=1e-9)


def test_derivatives_of_the_posterior():
    x, y = data(np.random.default_rng(0))
    g = ConfidentGaussianProcess(SE, x, y, B, R, 0.1)
    q, e = np.random.default_rng(1).uniform(-1, 1, (5, 2)), 1e-4
    mean, sd, _ = g._functionals(q, True)
    G = np.linalg.inv(SE(x, x) + R**2 * np.eye(40))

    def cov(a, b):
        return SE(a, b) - SE(a, x) @ G @ SE(x, b)

    for j in range(2):
        d = e * np.eye(2)[j]
        slope = (g._functionals(q + d, False)[0] - g._functionals(q - d, False)[0])[:, 0] / (2 * e)
        assert np.allclose(mean[:, 1 + j], slope, atol=1e-5)
        var = np.diag(cov(q + d, q + d) - 2 * cov(q + d, q - d) + cov(q - d, q - d)) / (4 * e**2)
        assert np.allclose(sd[:, 1 + j], np.sqrt(var), rtol=1e-3)


@pytest.mark.parametrize("delta", [0.5, 0.05])
def test_the_bound_holds_often_enough(delta):
    """All points and all boxes at once, over random data sets with points that depend on the past
    values (every second point repeats the best one so far, moved a little)."""
    q = np.random.default_rng(5).uniform(-1, 1, (60, 2))
    lo, hi = q, np.minimum(q + 0.2, 1)
    inner = lo[:, None] + np.random.default_rng(6).uniform(0, 1, (60, 30, 2)) * (hi - lo)[:, None]
    values = f(inner.reshape(-1, 2)).reshape(60, 30)
    failures = 0
    for seed in range(60):
        rng = np.random.default_rng(seed)
        x, y = np.empty((0, 2)), np.empty(0)
        for t in range(30):
            new = rng.uniform(-1, 1, 2)
            if t % 2:
                new = np.clip(x[np.argmax(y)] + 0.05 * rng.normal(size=2), -1, 1)
            x, y = np.vstack([x, new]), np.append(y, f(new[None]) + R * rng.normal())
        g = ConfidentGaussianProcess(SE, x, y, B, R, delta)
        try:
            a, b = g.interval(q)
            c, d = g.box_range(lo, hi)
        except ValueError:
            failures += 1
            continue
        good = np.all((a <= f(q)) & (f(q) <= b)) and np.all(
            (c[:, None] <= values) & (values <= d[:, None])
        )
        failures += not good
    assert failures <= delta * 60


def test_exact_data_and_boxes():
    x, y = data(np.random.default_rng(0), noise=0.0)
    g = ConfidentGaussianProcess(SE, x, y, B, 0.0, 0.05)
    assert g.beta == B and g.assumption().confidence == 1.0
    lo = np.random.default_rng(2).uniform(-1, 0.8, (50, 2))
    hi = lo + [0.2, 0.0]  # one axis without width
    points = lo[:, None] + np.linspace(0, 1, 41)[None, :, None] * (hi - lo)[:, None]
    v = f(points.reshape(-1, 2)).reshape(50, 41)
    widths = []
    for parts in (1, 3):
        a, b = g.box_range(lo, hi, parts)
        assert np.all(a <= v.min(1)) and np.all(v.max(1) <= b)
        widths.append(np.mean(b - a - np.ptp(v, axis=1)))
    assert widths[1] < widths[0] < 0.2


@pytest.mark.parametrize("name", ["squared_exponential", "matern32"])
def test_no_data_and_other_kernels(name):
    k = RadialKernel(name, 0.7)
    z = np.array([[0.1], [0.6]])
    c = np.array([1.0, -0.4])
    norm = float(np.sqrt(c @ k(z, z) @ c))
    x = np.linspace(-1, 1, 15)[:, None]
    lo, hi = np.linspace(-1, 0.9, 20)[:, None], np.linspace(-0.9, 1, 20)[:, None]
    v = k(np.linspace(lo[:, 0], hi[:, 0], 21).T.reshape(-1, 1), z) @ c
    v = v.reshape(20, 21)
    for t in (0, 15):
        g = ConfidentGaussianProcess(k, x[:t], (k(x, z) @ c)[:t], norm, 0.0, 0.1)
        a, b = g.box_range(lo, hi)
        assert np.all(a <= v.min(1)) and np.all(v.max(1) <= b)
        if t == 0:
            assert np.all(b <= norm + 1e-12)


def test_add_gives_the_same_as_all_data_at_once():
    x, y = data(np.random.default_rng(0))
    all_ = ConfidentGaussianProcess(SE, x, y, B, R, 0.1, misfit=0.01)
    two = ConfidentGaussianProcess(SE, x[:25], y[:25], B, R, 0.1, misfit=0.01).add(x[25:], y[25:])
    assert np.isclose(all_.beta, two.beta)
    q = np.random.default_rng(1).uniform(-1, 1, (9, 2))
    assert np.allclose(all_.interval(q), two.interval(q))


def test_misfit_covers_a_linear_map():
    k, a = RadialKernel(), np.array([0.6, -0.3])
    norm, zeta = rkhs_approximation(
        k, lambda x: x @ a, lambda x: np.tile(a, (len(x), 1)), 0.0, [-1, -1], [1, 1], centres=8
    )
    assert 1 < norm < 4 and zeta < 2e-3
    x = np.random.default_rng(0).uniform(-1, 1, (60, 2))
    g = ConfidentGaussianProcess(k, x, x @ a, norm, 0.0, 0.05, misfit=zeta)
    lo = np.random.default_rng(1).uniform(-1, 0.9, (80, 2))
    mid, r = (lo + 0.05) @ a, 0.05 * np.abs(a).sum()
    c, d = g.box_range(lo, lo + 0.1)
    assert np.all(c <= mid - r) and np.all(mid + r <= d) and np.mean(d - c) < 0.2
    # the misfit enters with the sum of the absolute weights of the data
    w = np.linalg.solve(k(x, x) + g.regulariser**2 * np.eye(60), k(x, lo))
    m, sd, weight = g._functionals(lo, False)
    assert np.allclose(weight[:, 0], np.abs(w).sum(0), rtol=1e-3)


def test_approximation_is_checked_between_the_points():
    """zeta from a coarse check still covers the gap on a fine grid, also for a curved function."""
    k = RadialKernel()
    norm, zeta = rkhs_approximation(
        k, lambda x: x[:, 0] ** 3, lambda x: 3 * x**2, 6.0, [-1], [1], centres=5, points=9
    )
    z = np.linspace(-1, 1, 5)[:, None]
    c = np.linalg.solve(k(z, z) + 1e-8 * np.eye(5), z[:, 0] ** 3)
    x = np.linspace(-1, 1, 4001)[:, None]
    assert np.abs(x[:, 0] ** 3 - k(x, z) @ c).max() <= zeta
    assert np.isclose(norm, np.sqrt(c @ k(z, z) @ c))
    with pytest.raises(ValueError, match="squared exponential"):
        rkhs_approximation(RadialKernel("matern32"), None, None, 0, [0], [1])


def test_approximation_with_a_tiny_ridge_stays_true():
    """Rounding must not make the norm too small (3.24 is needed for this misfit; found by the
    maths review), and a function with a gap is refused."""
    k = RadialKernel()

    def pair(f, c, r):
        return rkhs_approximation(k, f, np.ones_like, 0.0, [-1], [1], centres=c, ridge=r)

    for ridge in (1e-15, 0.0):
        B, zeta = pair(lambda x: x[:, 0], 30, ridge)
        assert B >= 3.24 or zeta > 1e-5
    with pytest.raises(ValueError, match="not finite"):
        pair(lambda x: np.where(np.abs(x[:, 0]) < 0.001, np.nan, x[:, 0]), 4, 1e-8)


def test_other_methods_keep_the_confidence():
    """A process that is right with a probability only, in the abstraction of R-0123."""
    from ddma.core import Box
    from ddma.methods.gp_abstraction import AffineImage, GPOracle, Residual, safe_exploration

    k = RadialKernel("matern32", 1.0)
    known = AffineImage(np.eye(1) * 0.5, np.eye(1), np.zeros(1))
    g = ConfidentGaussianProcess(k, np.empty((0, 1)), np.empty(0), 0.2, 0.01, 0.1)
    oracle = GPOracle(known, [Residual(0, (0,), g)], [0.1])
    assert np.isclose(oracle.assumption().confidence, 0.9)
    X = Box([-1.0], [1.0])
    with pytest.raises(ValueError, match="random errors"):
        safe_exploration(None, None, oracle, X, [[0.0]], [4], X, [0.0], steps=1)


def test_printed_factor():
    """Prop. 1 with its regulariser 1 + 2/T and Prop. 3 (without the factor 1/2 of the usual
    definition of the information gain)."""
    x, y = data(np.random.default_rng(0))
    g = ConfidentGaussianProcess(SE, x, y, B, R, 0.1, regulariser=np.sqrt(1.05))
    gain = 40 * np.log(1 + 1.7 / 1.05)
    assert np.isclose(g.printed_beta(0.05), B + R * np.sqrt(2 * (gain + 1 + np.log(20))))
    assert g.printed_beta(0.1) > g.beta
    with pytest.raises(ValueError, match="1 \\+ 2/T"):
        ConfidentGaussianProcess(SE, x, y, B, R, 0.1).printed_beta(0.1)


def test_records_and_refusals():
    x, y = data(np.random.default_rng(0))
    g = ConfidentGaussianProcess(SE, x, y, B, R, 0.1, misfit=0.02)
    a = g.assumption()
    assert np.isclose(a.confidence, 0.9) and a.results == ("R-0124",)
    assert a.parameters["norm_bound"] == B and "0.02" in a.statement
    assert {c.key for c in g.sources} == {"whitehouse2023sublinear", "abbasiyadkori2013online"}
    for bad in (dict(noise_scale=-1), dict(delta=0), dict(delta=1), dict(misfit=np.inf)):
        kw = dict(norm_bound=B, noise_scale=R, delta=0.1) | bad
        with pytest.raises(ValueError):
            ConfidentGaussianProcess(SE, x, y, **kw)
    with pytest.raises(ValueError, match="contradict"):
        ConfidentGaussianProcess(SE, x, y + 50, 0.1, 0.001, 0.1).interval(x)
    with pytest.raises(ValueError, match="same shape"):
        g.box_range([[0.0, 0.0]], [[-1.0, 0.0]])
    with pytest.raises(ValueError, match="parts"):
        g.box_range([[0.0, 0.0]], [[1.0, 0.0]], parts=0)


def test_bounds_do_not_depend_on_the_place_of_the_data():
    """Moving data and points far from 0 changes no standard deviation (found by a late review:
    it was more than 50 times too small for derivatives at 1e6 length scales)."""
    t = np.linspace(-1, 1, 40)[:, None]
    p = np.array([[0.0], [0.25], [0.75]])
    out = []
    for far in (0.0, 2.0**20, 2.0**30):
        # multiples of 2^-20 are moved without rounding
        x, q = np.round(t * 2**20) / 2**20 + far, p + far
        y = np.exp(-((x[:, 0] - far) ** 2) / 2)
        gp = ConfidentGaussianProcess(
            RadialKernel(lengthscale=0.7), x, y, 1.0, 0.0, 0.05, regulariser=4e-6
        )
        assert np.array_equal(gp.x, x)
        mean, sd, _ = gp._functionals(q, True)
        again, var = gp.posterior(q)
        np.testing.assert_allclose(again, mean[:, 0], atol=1e-9)
        out.append((mean, sd, var, *gp.interval(q), gp.add(x[:1], y[:1]).interval(q)[0]))
    for other in out[1:]:
        for a, b in zip(out[0], other):
            np.testing.assert_array_equal(a, b)


def test_one_data_point_far_from_the_others():
    """A far point says nothing about f near 0, wherever it stands in the data (measuring all
    points from the first one would fail here)."""
    x = np.linspace(-1, 1, 25)[:, None]
    q = np.linspace(-0.9, 0.9, 7)[:, None]
    kernel = RadialKernel(lengthscale=0.7)

    def process(points):
        y = np.exp(-(points[:, 0] ** 2) / 2)
        return ConfidentGaussianProcess(kernel, points, y, 1.0, 0.0, 0.05, regulariser=1e-3)

    near = process(x)._functionals(q, True)
    for far in (1e3, 1e6, 1e12):
        for points in (np.vstack([[[far]], x]), np.vstack([x, [[far]]])):
            mean, sd, _ = process(points)._functionals(q, True)
            np.testing.assert_allclose(mean, near[0], rtol=1e-6, atol=1e-7)
            np.testing.assert_allclose(sd, near[1], rtol=1e-3)


def test_known_function_of_tiny_size_or_on_a_fine_grid():
    kernel = RadialKernel()
    f = lambda x: 1e-170 * np.exp(-(x[:, 0] ** 2) / 2)  # noqa: E731
    slope = lambda x: -x * f(x)[:, None]  # noqa: E731
    B, zeta = rkhs_approximation(kernel, f, slope, 1e-170, [-1], [1])
    assert B > 0.9e-170 and zeta < 1e-172
    # the points of the check are coarser than asked for near 2^50 (spacing 1/4)
    far = 2.0**50
    g = lambda x: np.sin(8 * np.pi * (x[:, 0] - far))  # noqa: E731, 0 at every such number
    dg = lambda x: 8 * np.pi * np.cos(8 * np.pi * (x - far))  # noqa: E731
    _, zeta = rkhs_approximation(kernel, g, dg, (8 * np.pi) ** 2, [far], [far + 1])
    assert zeta >= 1  # g(far + 1/16) = 1, between the numbers
