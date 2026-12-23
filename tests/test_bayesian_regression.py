"""Bayesian linear regression and its credible set (schoen2024bayesian, R-0145)."""

import numpy as np
import pytest

from ddma.numerics.bayesian_regression import BayesianLinearModel

chi2 = pytest.importorskip("scipy.stats").chi2

THETA = np.array([[0.6, 0.2], [0.3, 0.7], [1.2, 0.0], [0.0, 1.4]])
NOISE = np.sqrt(0.1) * np.eye(2)
SKEW = np.array([[0.5, 0.2], [0.2, 0.3]])


def _data(rng, N, noise=NOISE, theta=THETA, scale=1.0):
    F = rng.uniform(-1, 1, (N, len(theta))) * scale
    w = rng.multivariate_normal(np.zeros(theta.shape[1]), noise, N)
    return F, F @ theta + w


def _fit(rng, N=50, noise=NOISE, **kw):
    kw.setdefault("prior_variance", 10.0)
    return BayesianLinearModel.fit(*_data(rng, N, noise), noise, **kw)


def test_posterior_equals_the_textbook_formula():
    rng = np.random.default_rng(0)
    F, Y = _data(rng, 30, SKEW)
    prior = rng.normal(size=(8, 8))
    prior = prior @ prior.T + np.eye(8)
    before, start = np.linalg.inv(prior), rng.normal(size=(4, 2))
    model = BayesianLinearModel.fit(F, Y, SKEW, prior_mean=start, prior_covariance=prior)
    inverse = np.linalg.inv(SKEW)
    after = np.linalg.inv(before + np.kron(inverse, F.T @ F))
    mean = after @ (before @ start.T.ravel() + (F.T @ Y @ inverse).T.ravel())
    np.testing.assert_allclose(model.covariance, after, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(model.mean.T.ravel(), mean, rtol=1e-9)


def test_known_entries_are_a_prior_without_variance():
    rng = np.random.default_rng(1)
    F, Y = _data(rng, 40, SKEW)
    unknown = np.array([[1, 0], [1, 1], [0, 0], [0, 1]], bool)
    model = BayesianLinearModel.fit(
        F, Y, SKEW, prior_mean=np.where(unknown, 0.0, THETA), prior_variance=2.0, unknown=unknown
    )
    tiny = BayesianLinearModel.fit(
        F, Y, SKEW, prior_mean=np.where(unknown, 0.0, THETA),
        prior_variance=np.where(unknown, 2.0, 1e-12),
    )  # fmt: skip
    assert model.d == 4 and tiny.d == 8
    np.testing.assert_array_equal(model.mean[~unknown], THETA[~unknown])
    np.testing.assert_allclose(model.mean, tiny.mean, atol=1e-6)
    keep = np.flatnonzero(unknown.T.ravel())
    np.testing.assert_allclose(model.covariance, tiny.covariance[np.ix_(keep, keep)], rtol=1e-6)


def test_credible_set_has_the_stated_probability_and_the_printed_one_has_not():
    model = _fit(np.random.default_rng(2))
    draws = model.sample(np.random.default_rng(3), 4000)
    share = np.mean([model.contains(t, 0.1) for t in draws])
    assert share == pytest.approx(0.9, abs=0.02)
    # eq. (7) of the source: n times the quantile with n degrees of freedom, n = 2, 8 unknowns
    printed = 2 * chi2.isf(0.1, 2)
    gap = np.linalg.solve(model._root, (draws - model.mean).transpose(0, 2, 1).reshape(-1, 8).T)
    inside = np.mean((gap**2).sum(0) <= printed)
    assert inside == pytest.approx(chi2.cdf(printed, 8), abs=0.03)
    assert chi2.cdf(printed, 8) == pytest.approx(0.6749, abs=1e-3)


def test_credible_set_covers_parameters_drawn_from_the_prior():
    rng = np.random.default_rng(4)
    hit = 0
    for _ in range(600):
        theta = rng.normal(0, 1.5, (4, 2))
        F, Y = _data(rng, 6, SKEW, theta)
        hit += BayesianLinearModel.fit(F, Y, SKEW, prior_variance=2.25).contains(theta, 0.2)
    assert hit / 600 == pytest.approx(0.8, abs=0.05)


def _gaps(model, thetas, f):
    root = np.linalg.cholesky(model.noise_cov)
    move = np.einsum("tij,i->tj", thetas - model.mean, f)
    return np.linalg.norm(np.linalg.solve(root, move.T), axis=0)


@pytest.mark.parametrize("noise", [NOISE, SKEW])
def test_gap_is_the_maximum_over_the_credible_set(noise):
    rng = np.random.default_rng(5)
    model = _fit(rng, noise=noise)
    rho = model.radius(0.1)
    z = rng.normal(size=(20_000, model.d))
    on = model.at(rho * z / np.linalg.norm(z, axis=1, keepdims=True))
    for f in rng.normal(size=(3, 4)):
        gap = model.gap(f, 0.1)[0]
        assert _gaps(model, on, f).max() <= gap
        # and one parameter attains it: along the largest singular direction
        _, _, right = np.linalg.svd(np.einsum("i,ijd->jd", f, model._moves))
        best = model.at(rho * right[:1] * (1 - 1e-12))
        assert model.contains(best[0], 0.1)
        assert _gaps(model, best, f)[0] == pytest.approx(gap, rel=1e-6)
        # the product of norms of the source is larger
        norms = np.linalg.norm(np.linalg.inv(noise), 2) * np.linalg.norm(model.covariance, 2)
        assert gap <= rho * np.sqrt(norms) * np.linalg.norm(f) * (1 + 1e-6)


@pytest.mark.parametrize("m", [3, 11])
def test_ranges_over_boxes_contain_all_points(m):
    rng = np.random.default_rng(6)
    F, Y = _data(rng, 60, theta=rng.normal(size=(m, 2)))
    model = BayesianLinearModel.fit(F, Y, NOISE, prior_variance=1.0)
    lo = rng.normal(size=(5, m))
    hi = lo + rng.random((5, m))
    gap, wide = model.gap_range(lo, hi, 0.05), model.state_range(lo, hi, 0.05)
    low, high = model.mean_range(lo, hi)
    f = lo[:, None] + (hi - lo)[:, None] * rng.random((5, 400, m))
    corner = lo[:, None] + (hi - lo)[:, None] * rng.integers(0, 2, (5, 400, m))
    for points in (f, corner):
        for k in range(5):
            assert model.gap(points[k], 0.05).max() <= gap[k] * (1 + 1e-12)
            y = points[k] @ model.mean
            assert (y >= low[k] - 1e-12).all() and (y <= high[k] + 1e-12).all()
            each = np.abs(np.einsum("ki,tij->tkj", points[k], model.at(
                model.radius(0.05) * _unit(rng, 200, model.d)) - model.mean))  # fmt: skip
            assert (each.max((0, 1)) <= wide[k]).all()
    if m == 3:  # all corners are tried, so the bound is attained
        every = np.array(np.meshgrid(*[[0, 1]] * m)).reshape(m, -1).T
        top = [model.gap(lo[k] + every * (hi - lo)[k], 0.05).max() for k in range(5)]
        np.testing.assert_allclose(gap, top, rtol=1e-12)


def _unit(rng, k, d):
    z = rng.normal(size=(k, d))
    return z / np.linalg.norm(z, axis=1, keepdims=True)


@pytest.mark.parametrize("scale", [1e-7, 1e9])
def test_units_of_the_features_do_not_matter(scale):
    F, Y = _data(np.random.default_rng(7), 80)
    size = np.array([1.0, scale, 1.0, 1 / scale])
    a = BayesianLinearModel.fit(F, Y, NOISE, prior_variance=4.0)
    b = BayesianLinearModel.fit(F * size, Y, NOISE, prior_variance=4.0 / size[:, None] ** 2)
    f = np.array([[0.3, -0.2, 0.9, 0.1]])
    np.testing.assert_allclose(b.mean * size[:, None], a.mean, rtol=1e-9)
    np.testing.assert_allclose(b.gap(f * size, 0.1), a.gap(f, 0.1), rtol=1e-9)


def test_large_states_do_not_spoil_the_estimate():
    rng = np.random.default_rng(8)
    F, Y = _data(rng, 200, scale=np.array([1e6, 1e6, 1.0, 1.0]))
    model = BayesianLinearModel.fit(F, Y, NOISE, prior_variance=10.0)
    assert model.contains(THETA, 1e-4)


def test_features_that_say_the_same_are_refused():
    F, Y = _data(np.random.default_rng(9), 50)
    F = np.column_stack([F, F[:, 0] * (1 + 1e-9 * F[:, 1])]) * 1e7
    with pytest.raises(ValueError, match="precisely|positive definite"):
        BayesianLinearModel.fit(F, Y, NOISE, prior_variance=1e6)


@pytest.mark.parametrize("small", [1e-9, 1e-12, 1e-14])
def test_covariance_given_directly_that_is_almost_singular(small):
    """The gap along the weak direction may not come out too small: compared with exact
    rational arithmetic on the same numbers."""
    turn = np.linalg.qr(np.random.default_rng(12).normal(size=(4, 4)))[0]
    cov = turn @ np.diag([1, 1, 1, small]) @ turn.T
    cov = 0.5 * (cov + cov.T)
    f = turn[:, 3] * 500
    try:
        model = BayesianLinearModel(np.zeros((4, 1)), cov, [[1.0]])
    except ValueError:
        assert small < 1e-11
        return
    from fractions import Fraction

    a, b = [[Fraction(v) for v in row] for row in cov], [Fraction(v) for v in f]
    square = float(sum(x * a[i][j] * y for i, x in enumerate(b) for j, y in enumerate(b)))
    assert model.gap(f, 0.1)[0] >= model.radius(0.1) * np.sqrt(square)


def test_nothing_unknown():
    F, Y = _data(np.random.default_rng(10), 5)
    model = BayesianLinearModel.fit(
        F, Y, NOISE, prior_mean=THETA, prior_variance=1.0, unknown=np.zeros((4, 2), bool)
    )
    assert model.d == 0 and model.contains(THETA, 0.1)
    assert model.gap(F, 0.1).max() == 0 and model.state_range(F, F, 0.1).max() == 0
    np.testing.assert_array_equal(model.sample(np.random.default_rng(0), 2)[1], THETA)


def test_direct_construction_and_refusals():
    rng = np.random.default_rng(11)
    model = _fit(rng)
    same = BayesianLinearModel(model.mean, model.covariance, NOISE)
    f = rng.normal(size=(4, 4))
    np.testing.assert_allclose(same.gap(f, 0.1), model.gap(f, 0.1), rtol=1e-7)
    assert model.to_dict()["n_data"] == 50
    F, Y = _data(rng, 10)
    with pytest.raises(ValueError, match="alpha"):
        model.radius(1.0)
    with pytest.raises(ValueError, match="either"):
        BayesianLinearModel.fit(F, Y, NOISE)
    with pytest.raises(ValueError, match="one row"):
        BayesianLinearModel.fit(F[1:], Y, NOISE, prior_variance=1.0)
    with pytest.raises(ValueError, match="noise"):
        BayesianLinearModel.fit(F, Y, np.diag([1.0, 0.0]), prior_variance=1.0)
    with pytest.raises(ValueError, match="prior variances"):
        BayesianLinearModel.fit(F, Y, NOISE, prior_variance=0.0)
    with pytest.raises(ValueError, match="finite"):
        BayesianLinearModel.fit(F * np.nan, Y, NOISE, prior_variance=1.0)
    with pytest.raises(ValueError, match="lo <= hi"):
        model.gap_range(f + 1, f, 0.1)
    with pytest.raises(ValueError, match="positive definite"):
        BayesianLinearModel(model.mean, -np.ones((8, 8)) + 2 * np.eye(8), NOISE)


@pytest.mark.parametrize(
    "prior", [[[1, 0.9], [0, 1]], [[1, np.nan], [np.nan, 1]], [[1, np.nan], [0, 1]]]
)
def test_prior_covariance_that_is_no_covariance_is_refused(prior):
    z = np.random.default_rng(0).normal(size=(5, 2))
    with pytest.raises(ValueError, match="prior_covariance must be"):
        BayesianLinearModel.fit(z, z[:, :1], [[1.0]], prior_covariance=prior)


def test_prior_covariance_with_rounding_next_to_a_zero_is_accepted():
    z = np.random.default_rng(0).normal(size=(5, 2))
    a = BayesianLinearModel.fit(z, z[:, :1], [[1.0]], prior_covariance=[[1, 1e-20], [0, 1]])
    b = BayesianLinearModel.fit(z, z[:, :1], [[1.0]], prior_variance=1.0)
    np.testing.assert_allclose(a.mean, b.mean, rtol=1e-12)


def test_singular_prior_covariance_is_refused():
    prior = [[34, -49, 15], [-49, 73, -33], [15, -33, 61]]  # determinant 0
    z = 1e4 * np.random.default_rng(0).normal(size=(20, 3))
    with pytest.raises(ValueError, match="prior.covariance"):
        BayesianLinearModel.fit(z, z[:, :1], [[1.0]], prior_covariance=prior)


def test_small_asymmetry_is_averaged_before_the_check():
    prior = [[1, 1 + 9e-10], [1 - 1e-11, 1]]  # the symmetric part has a negative eigenvalue
    z = np.random.default_rng(0).normal(size=(6, 2))
    for p in (prior, np.transpose(prior)):
        with pytest.raises(ValueError, match="positive definite"):
            BayesianLinearModel.fit(z, z[:, :1], [[1.0]], prior_covariance=p)
        with pytest.raises(ValueError, match="positive definite"):
            BayesianLinearModel(np.zeros((2, 1)), p, [[1.0]])
