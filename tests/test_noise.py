"""Laws of random noise: landing probabilities and their range (theory register R-0090)."""

import builtins
import math

import numpy as np
import pytest

from ddma.core import (
    Box,
    BoxProbability,
    BoxProbabilityRange,
    GaussianNoise,
    IndependentNoise,
    NoiseLaw,
    Normal1D,
    SampledNoise,
    Uniform1D,
    UniformNoise,
    clopper_pearson,
    has,
)
from ddma.core.system.noise import coordinate_range

scipy_stats = pytest.importorskip("scipy.stats")
from scipy.integrate import quad  # noqa: E402


# ------------------------------------------------------------------ exact values
def test_gaussian_box_probability_matches_the_normal_distribution_function():
    rng = np.random.default_rng(0)
    mean, std = np.array([0.3, -1.0]), np.array([0.5, 2.0])
    law = GaussianNoise(mean, std=std)
    lo = rng.uniform(-3, 2, (40, 2))
    hi = lo + rng.uniform(0, 3, (40, 2))
    m, s = rng.uniform(-1, 1, (7, 2)), rng.uniform(0.2, 2, (7, 2))
    p = law.box_probability(lo, hi, m, s)
    c = scipy_stats.norm.cdf
    want = np.prod(
        c(hi[None], m[:, None] + s[:, None] * mean, s[:, None] * std)
        - c(lo[None], m[:, None] + s[:, None] * mean, s[:, None] * std),
        axis=2,
    )
    np.testing.assert_allclose(p, want, atol=1e-14)


def test_cut_off_gaussian_matches_numerical_integration():
    rng = np.random.default_rng(1)
    for _ in range(40):
        mean, std = rng.uniform(-1, 1), rng.uniform(0.2, 1.5)
        lower = rng.uniform(-1.5, 0.5)
        upper = lower + rng.uniform(0.2, 2)
        a = rng.uniform(-2, 1)
        b = a + rng.uniform(0, 2)

        def density(t, mean=mean, std=std):
            return math.exp(-0.5 * ((t - mean) / std) ** 2)

        total = quad(density, lower, upper)[0]
        ca, cb = max(a, lower), min(b, upper)
        want = quad(density, ca, cb)[0] / total if ca < cb else 0.0
        p, err = Normal1D(mean, std, lower, upper).mass(a, b)
        assert abs(p - want) < 1e-9 and err < 1e-12


def test_tails_keep_relative_accuracy_and_never_become_certain():
    law = Normal1D()
    p, err = law.mass(10.0, 11.0)
    assert p == pytest.approx(scipy_stats.norm.sf(10) - scipy_stats.norm.sf(11), rel=1e-11)
    assert 0 < err < 1e-12 * p + 1e-300
    one = GaussianNoise(0.0, std=[1.0])
    lo, hi = one.box_range([[-40.0]], [[40.0]], [[0.0]], [[0.0]])
    assert lo[0, 0] < 1.0 and hi[0, 0] == 1.0
    lo, hi = one.box_range([[60.0]], [[61.0]], [[0.0]], [[0.0]])
    assert lo[0, 0] == 0.0 and hi[0, 0] > 0.0
    # in many coordinates the product underflows, the upper end still stays above zero
    many = GaussianNoise(0.0, std=np.ones(4))
    hi = many.box_range([[30.0] * 4], [[31.0] * 4], [[0.0] * 4], [[0.0] * 4])[1]
    assert hi[0, 0] > 0.0
    # exactly 0 and 1 only when the window misses or covers the support
    cut = UniformNoise([-1.0, -1.0], [1.0, 1.0])
    lo, hi = cut.box_range([[-2, -2], [3, -2]], [[2, 2], [4, 2]], [[-0.5, 0]], [[0.5, 0]])
    np.testing.assert_array_equal(lo, [[1.0, 0.0]])
    np.testing.assert_array_equal(hi, [[1.0, 0.0]])


def test_probabilities_without_scipy(monkeypatch):
    law = Normal1D(0.2, 0.7, -1.0, 2.0)
    want = law.mass(np.array([-0.5, 1.0]), np.array([0.3, 5.0]))[0]
    real = builtins.__import__

    def no_scipy(name, *args, **kwargs):
        if name.startswith("scipy"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_scipy)
    got = Normal1D(0.2, 0.7, -1.0, 2.0).mass(np.array([-0.5, 1.0]), np.array([0.3, 5.0]))[0]
    np.testing.assert_allclose(got, want, rtol=1e-13)


# ------------------------------------------------------------------ the range
def _random_law(rng):
    kind = rng.integers(5)
    if kind == 0:
        return Normal1D(rng.uniform(-2, 2), rng.uniform(0.1, 2))
    if kind == 1:  # cut off, in general not symmetric, the mean possibly outside
        lower = rng.uniform(-2, 1.5)
        return Normal1D(rng.uniform(-1, 1), rng.uniform(0.3, 2), lower, lower + rng.uniform(0.3, 2))
    if kind == 2:  # cut off on one side
        a = rng.uniform(-1, 1)
        cut = (a, np.inf) if rng.integers(2) else (-np.inf, a)
        return Normal1D(rng.uniform(-1, 1), rng.uniform(0.5, 1.5), *cut)
    if kind == 3:
        lower = rng.uniform(-2, 1.5)
        return Uniform1D(lower, lower + rng.uniform(0.3, 2))
    return Normal1D(rng.uniform(-1, 1), 0.0)


def _random_case(rng):
    law = _random_law(rng)
    a = rng.uniform(-3, 2)
    b = a + rng.choice([0.05, 0.5, 2.0, 5.0]) * rng.uniform(0.2, 1)
    if rng.uniform() < 0.1:
        a = -np.inf
    if rng.uniform() < 0.1:
        b = np.inf
    m1 = rng.uniform(-2, 2)
    m2 = m1 + rng.choice([0.0, 0.3, 2.0])
    s1 = rng.choice([0.0, rng.uniform(0.02, 2)])
    s2 = s1 + rng.choice([0.0, 0.3, 3.0])
    return law, a, b, m1, m2, s1, s2


def _grid_values(law, a, b, m, s):
    M, S = np.meshgrid(m, s)
    still = S == 0
    d = np.where(still, 1.0, S)
    p = law.mass((a - M) / d, (b - M) / d)[0]
    return M, S, np.where(still, (a <= M) & (M <= b), p)


def test_range_encloses_and_is_attained_on_a_grid():
    """Every value on a grid of shifts and scales lies in the range, and the ends are
    attained (the maximum is searched again around the best grid point)."""
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(600):
        law, a, b, m1, m2, s1, s2 = _random_case(rng)
        lo, hi = coordinate_range(law, a, b, m1, m2, s1, s2)
        case = (law.__dict__, a, b, m1, m2, s1, s2)
        M, S, p = _grid_values(law, a, b, np.linspace(m1, m2, 41), np.linspace(s1, s2, 41))
        assert p.min() >= lo - 1e-12, case
        assert p.max() <= hi + 1e-12, case
        assert lo == pytest.approx(p[[0, 0, -1, -1], [0, -1, 0, -1]].min(), abs=1e-11), case
        if getattr(law, "std", 1.0) == 0:  # a fixed value: 1 iff some successor is in the target
            ends = np.array([m1 + s1 * law.mean, m1 + s2 * law.mean])
            assert hi == float(ends.max() + m2 - m1 >= a and ends.min() <= b), case
            continue
        if s1 == 0 and m1 <= b and m2 >= a:  # the noise-free successor can be in the target
            assert hi == 1.0, case
            continue
        # along each of three segments the probability has one peak: a ternary search there
        best = p.max()
        segments = [((m1, s1), (m2, s1)), ((m1, s1), (m1, s2)), ((m2, s1), (m2, s2))]
        for start, end in np.array(segments):

            def value(v, start=start, step=end - start, law=law, a=a, b=b):
                m, s = start + v * step
                return float(_grid_values(law, a, b, m, s)[2][0, 0])

            grid = np.linspace(0, 1, 201)
            k = int(np.argmax([value(v) for v in grid]))
            left, right = grid[max(k - 1, 0)], grid[min(k + 1, 200)]
            for _ in range(60):
                v1, v2 = left + (right - left) / 3, right - (right - left) / 3
                left, right = (v1, right) if value(v1) < value(v2) else (left, v2)
            best = max(best, value(left), value(right))
            assert best <= hi + 1e-12, case
        worst = max(worst, hi - best)
    assert worst < 1e-9


def test_edge_cases_of_the_range():
    # a one-point target and a coordinate without randomness
    lo, hi = coordinate_range(Normal1D(1.0, 0.0), 1.0, 1.0, 0.0, 0.0, 0.5, 2.0)
    assert (lo, hi) == (0.0, 1.0)
    # a fixed value on the edge of the target to within rounding stays undecided
    b = 1.19 + 1.21 * 3.69
    lo, hi = coordinate_range(Normal1D(3.69, 0.0), b - 1, b, 1.19, 1.19, 1.21, 1.21)
    assert (lo, hi) == (0.0, 1.0)
    # scales so small that the window length overflows
    for s in (0.0, 1e-300, 1e-307, 1e-310):
        assert coordinate_range(Normal1D(), 0.0, 1000.0, -1.0, 1.0, s, 1.0)[1] == 1.0
    # far in the tail the error of the argument counts too
    t = np.linspace(30, 37, 50)
    p, err = Normal1D().mass(t, np.inf)
    exact = scipy_stats.norm.logsf(t)
    assert np.all(np.abs(p - np.exp(exact)) <= 1e-10 * p) and np.all(err >= 8e-13 * p)


def test_range_for_a_gaussian_agrees_with_blaas_et_al():
    """Blaas et al. 2020, Prop. 2: means and variances in intervals. The largest value for a
    mean outside [a, b] is attained at the variance (their Sigma^m)
    ((mu - a)^2 - (mu - b)^2) / (2 log((mu - a) / (mu - b)))."""
    a, b = 1.0, 2.0
    m1, m2, s1, s2 = -0.5, 0.4, 0.2, 5.0
    var = ((m2 - a) ** 2 - (m2 - b) ** 2) / (2 * math.log((m2 - a) / (m2 - b)))
    s = min(max(math.sqrt(var), s1), s2)
    want = scipy_stats.norm.cdf((b - m2) / s) - scipy_stats.norm.cdf((a - m2) / s)
    lo, hi = coordinate_range(Normal1D(), a, b, m1, m2, s1, s2)
    assert hi == pytest.approx(want, abs=1e-12)
    corners = [
        scipy_stats.norm.cdf((b - m) / s) - scipy_stats.norm.cdf((a - m) / s)
        for m in (m1, m2)
        for s in (s1, s2)
    ]
    assert lo == pytest.approx(min(corners), abs=1e-12)


def test_range_for_a_fixed_scale_agrees_with_dutreix_and_coogan():
    """Dutreix and Coogan (arXiv 1903.02191v2), Thm. 1: for a symmetric density with one peak
    c, the best shift is the one closest to the midpoint of the target minus c, the worst the
    one farthest from it."""
    rng = np.random.default_rng(3)
    for _ in range(200):
        c, w = rng.uniform(-1, 1), rng.uniform(0.1, 1)
        law = Normal1D(c, rng.uniform(0.1, 1), c - w, c + w)
        a = rng.uniform(-2, 1)
        b = a + rng.uniform(0.1, 2)
        m1 = rng.uniform(-2, 2)
        m2 = m1 + rng.uniform(0, 1)
        mid = 0.5 * (a + b) - c
        best = min(max(mid, m1), m2)
        far = m1 if mid > 0.5 * (m1 + m2) else m2
        lo, hi = coordinate_range(law, a, b, m1, m2, 1.0, 1.0)
        assert hi == pytest.approx(float(law.mass(a - best, b - best)[0]), abs=1e-11)
        assert lo == pytest.approx(float(law.mass(a - far, b - far)[0]), abs=1e-11)


def test_range_is_the_product_of_the_coordinates_and_is_vectorised():
    rng = np.random.default_rng(4)
    law = IndependentNoise([Normal1D(0, 0.5), Uniform1D(-1, 0.5), Normal1D(0.1, 1, -0.3, 1)])
    lo = rng.uniform(-1, 0, (5, 3))
    hi = lo + rng.uniform(0, 1.5, (5, 3))
    m1 = rng.uniform(-1, 0, (4, 3))
    m2 = m1 + rng.uniform(0, 1, (4, 3))
    s1 = rng.uniform(0, 1, (4, 3))
    s2 = s1 + rng.uniform(0, 1, (4, 3))
    p_lo, p_hi = law.box_range(lo, hi, m1, m2, s1, s2)
    assert p_lo.shape == p_hi.shape == (4, 5)
    for k in range(4):
        for j in range(5):
            each = [
                coordinate_range(c, lo[j, i], hi[j, i], m1[k, i], m2[k, i], s1[k, i], s2[k, i])
                for i, c in enumerate(law.components)
            ]
            assert p_lo[k, j] == pytest.approx(np.prod([e[0] for e in each]), rel=1e-12)
            assert p_hi[k, j] == pytest.approx(np.prod([e[1] for e in each]), rel=1e-12)


# ------------------------------------------------------------------ laws
def test_sampling_follows_the_laws():
    rng = np.random.default_rng(5)
    laws = [
        Normal1D(0.5, 2.0),
        Normal1D(0, 1, -0.5, 1.5),
        Normal1D(0, 1, 3.0, 4.0),
        Normal1D(0, 1, 1.0, np.inf),
        Uniform1D(-2, 1),
    ]
    for law in laws:
        x = law.sample(rng, 4000)
        assert x.shape == (4000,) and x.min() >= law.lower and x.max() <= law.upper
        cdf = lambda t, law=law: law.mass(-np.inf, t)[0]  # noqa: E731
        assert scipy_stats.kstest(x, cdf).pvalue > 1e-3
    assert np.all(Normal1D(0.7, 0.0).sample(rng, 3) == 0.7)
    with pytest.raises(ValueError, match="tail"):
        Normal1D(0, 1, 5.0, np.inf).sample(rng, 1)


def test_gaussian_with_correlation_or_another_cut_off_set_samples_only():
    rng = np.random.default_rng(6)
    cov = np.array([[1.0, 0.6], [0.6, 2.0]])
    law = GaussianNoise([1.0, 0.0], cov)
    assert not has(law, BoxProbability) and not has(law, BoxProbabilityRange)
    assert isinstance(law, NoiseLaw) and law.components is None
    x = law.sample(rng, 40000)
    np.testing.assert_allclose(np.cov(x.T), cov, atol=0.06)
    with pytest.raises(TypeError, match="not independent|not\\s+independent"):
        law.box_probability([[0, 0]], [[1, 1]])

    class Disc:
        dim = 2

        def contains(self, x):
            return np.sum(np.asarray(x) ** 2, axis=-1) <= 1

    cut = GaussianNoise(0.0, std=[1.0, 1.0], support=Disc())
    assert not has(cut, BoxProbability)
    assert np.all(np.sum(cut.sample(rng, 500) ** 2, axis=1) <= 1)
    assert has(GaussianNoise(0.0, std=[1.0, 1.0], support=Box([-1, -1], [1, 1])), BoxProbability)


def test_image_of_a_gaussian():
    cov = np.array([[1.0, 0.6], [0.6, 2.0]])
    law = GaussianNoise([1.0, 0.0], cov)
    _, V = np.linalg.eigh(cov)
    turned = law.image(V.T)  # coordinates in which the noise is independent
    assert has(turned, BoxProbability)
    np.testing.assert_allclose(np.diag(turned.cov), np.linalg.eigvalsh(cov), rtol=1e-12)
    np.testing.assert_allclose(turned.mean, V.T @ [1.0, 0.0])
    # a covariance computed in floating point: rounding off the diagonal is not a correlation
    for angle in (0.3, 1.0, 2.0):
        R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        assert has(GaussianNoise(0.0, R @ (0.09 * np.eye(2)) @ R.T), BoxProbability)
    with pytest.raises(TypeError):
        GaussianNoise(0.0, std=[1.0], support=Box([-1], [1])).image([[2.0]])


def test_bad_laws_are_refused():
    for bad in (
        lambda: Normal1D(0, -1),
        lambda: Normal1D(np.nan, 1),
        lambda: Normal1D(0, 1, 1, 1),
        lambda: Normal1D(0, 0, 1, 2),
        lambda: Normal1D(0, 1, 60, 61),
        lambda: Uniform1D(1, 0),
        lambda: Uniform1D(0, np.inf),
        lambda: IndependentNoise([]),
        lambda: GaussianNoise(0.0),
        lambda: GaussianNoise([np.nan, 0], [[1, 0.5], [0.5, 1]]),
        lambda: GaussianNoise(0.0, [[1, 2], [2, 1]]),
        lambda: GaussianNoise(0.0, [[1, 0.5], [0, 1]]),
        lambda: SampledNoise([[np.nan]]),
        lambda: clopper_pearson(1, 2, 0.0),
        lambda: UniformNoise([0], [1]).box_range([[0]], [[1]], [[0]], [[1]], [[-1]], [[1]]),
        lambda: UniformNoise([0], [1]).box_range([[0]], [[1]], [[1]], [[0]]),
        lambda: UniformNoise([0], [1]).box_probability([[1]], [[0]]),
    ):
        with pytest.raises(ValueError):
            bad()


# ------------------------------------------------------------------ samples
def test_clopper_pearson_matches_its_definition_and_covers():
    n, beta = 30, 0.1
    lo, hi = clopper_pearson(np.arange(n + 1), n, beta)
    assert lo[0] == 0 and hi[-1] == 1
    for k in range(1, n):
        assert scipy_stats.binom.sf(k - 1, n, lo[k]) == pytest.approx(beta / 2, rel=1e-8)
        assert scipy_stats.binom.cdf(k, n, hi[k]) == pytest.approx(beta / 2, rel=1e-8)
    for p in np.linspace(0.01, 0.99, 25):
        inside = (lo <= p) & (p <= hi)
        assert scipy_stats.binom.pmf(np.arange(n + 1), n, p)[inside].sum() >= 1 - beta


def test_clopper_pearson_with_a_tiny_error_probability():
    """No success in n trials: the upper limit p has (1 - p)^n = beta / 2. With 1 - beta / 2,
    which is 1 in floating point, it came out as 1 whatever the data."""
    n, beta = 100, 1e-20
    lo, hi = clopper_pearson(np.array([0, 50, n]), n, beta)
    assert hi[0] == pytest.approx(-np.expm1(np.log(beta / 2) / n), rel=1e-12)
    assert lo[2] == pytest.approx((beta / 2) ** (1 / n), rel=1e-12)
    assert lo[1] == pytest.approx(1 - hi[1], rel=1e-9) and 0.5 < hi[1] < 0.95
    # where SciPy finds no value the limits are 0 and 1
    lo, hi = clopper_pearson(np.array([2, 98]), n, 1e-300)
    assert np.all((0 <= lo) & (lo < [0.02, 0.98])) and np.all((hi > [0.02, 0.98]) & (hi <= 1))


def test_sampled_noise_bounds_hold_with_the_confidence():
    rng = np.random.default_rng(7)
    true = GaussianNoise(0.0, std=[0.5, 0.3])
    lo, hi = np.array([[-0.5, -0.4]]), np.array([[0.6, 0.5]])
    m1, m2 = np.array([[-0.2, 0.0]]), np.array([[0.1, 0.2]])
    s1, s2 = np.array([[0.8, 1.0]]), np.array([[1.1, 1.0]])
    a, b = true.box_range(lo, hi, m1, m2, s1, s2)
    beta, bad = 0.1, 0
    for _ in range(300):
        law = SampledNoise(true.sample(rng, 200))
        c, d = law.box_range(lo, hi, m1, m2, s1, s2, beta=beta)
        bad += bool(c[0, 0] > a[0, 0] or d[0, 0] < b[0, 0])
    assert bad <= 300 * beta
    law = SampledNoise(true.sample(rng, 200))
    assert not has(law, BoxProbability) and has(law, BoxProbabilityRange)
    with pytest.raises((TypeError, ValueError), match="beta"):
        law.box_range(lo, hi, m1, m2, s1, s2)
    sure, possible = law.counts(lo, hi, m1, m2, s1, s2)
    for _ in range(50):
        m, s = rng.uniform(m1, m2), rng.uniform(s1, s2)
        x = m + s * law.samples
        count = np.sum(np.all((x >= lo) & (x <= hi), axis=1))
        assert sure[0, 0] <= count <= possible[0, 0]


def test_plain_data_forms():
    import json

    for law in (
        GaussianNoise(0.0, std=[1.0, 2.0], support=Box([-1, -1], [1, 1])),
        UniformNoise([0.0], [1.0]),
        SampledNoise([[0.1], [0.2]]),
    ):
        assert json.loads(json.dumps(law.to_dict()))["type"]
        assert law.dim == law.sample(np.random.default_rng(0), 3).shape[1]
