"""Deep kernels as models of an unknown system (Reed, Laurenti and Lahijanian 2023)."""

import numpy as np
import pytest
from scipy.stats import norm

from ddma import RectangularPartition, core
from ddma.core.system.noise import Normal1D, coordinate_range
from ddma.methods.deep_kernel import (
    DeepKernelModel,
    _ErrorTable,
    fit_deep_kernel,
    fit_hyperparameters,
    fixed_error_system,
    model_assumption,
    redrawn_error_system,
    split_axis,
)
from ddma.methods.neural_network import NeuralNetwork
from ddma.methods.sparse_traces import sparse_trace_bounds
from ddma.methods.stochastic_network import trace_bounds
from ddma.numerics.gaussian_process import GaussianProcess

X = core.Box([-1.0, -1.0], [1.0, 1.0])
STD = np.array([0.1, 0.1])


def network(rng, n=2, size=8):
    W = [rng.normal(0, 0.7, (size, n)), rng.normal(0, 0.5, (n, size))]
    return NeuralNetwork(W, [rng.normal(0, 0.4, size), rng.normal(0, 0.2, n)])


def model(rng, N=25, **kw):
    x = rng.uniform(-1, 1, (N, 2))
    y = np.stack([0.6 * np.sin(2 * x[:, 0]), 0.5 * x[:, 1]], 1) + 0.1 * rng.normal(size=(N, 2))
    return DeepKernelModel(x, y, [0.8, 1.1], [0.7, 0.6], 0.1, **kw)


# ------------------------------------------------------------------ one process
@pytest.mark.parametrize("d", [1, 2, 3])
def test_moments_on_boxes(d):
    rng = np.random.default_rng(d)
    Z = rng.uniform(-2, 2, (40, d))
    g = GaussianProcess(
        Z, np.sin(Z).sum(1) + 0.05 * rng.normal(size=40), 1.1, signal=1.3, noise=0.05
    )
    c, h = rng.uniform(-2.5, 2.5, (60, d)), rng.uniform(0, 0.3, (60, d))
    lo, hi, s_lo, s_hi = g.box_moments(c - h, c + h)
    corners = 1.0 - 2.0 * ((np.arange(2**d)[:, None] >> np.arange(d)) & 1)
    for i in range(60):
        z = c[i] + h[i] * np.vstack([rng.uniform(-1, 1, (100, d)), corners])
        m, s = g.mean(z), g.std(z)
        assert np.all((m >= lo[i] - 1e-9) & (m <= hi[i] + 1e-9))
        assert np.all((s >= s_lo[i] - 1e-7) & (s <= s_hi[i] + 1e-7))
    m, m2, s, s2 = g.box_moments(c, c)  # on a point nothing is lost
    np.testing.assert_allclose(m, m2, atol=1e-9)
    np.testing.assert_allclose(s, s2, atol=1e-9)
    np.testing.assert_allclose(s, g.std(c), atol=1e-7)


@pytest.mark.parametrize("d", [1, 2])
def test_error_of_a_draw_on_a_whole_box(d):
    """Draws of the unknown function given the data: the share that leaves the bound somewhere in
    the box is at most beta, also for a wide box."""
    rng = np.random.default_rng(10 + d)
    Z = rng.uniform(-1, 1, (6, d))
    g = GaussianProcess(Z, np.sin(2 * Z).sum(1), 0.9, signal=1.2, noise=0.1)
    grid = np.linspace(-1, 1, 41 if d == 1 else 11)
    unit = np.stack(np.meshgrid(*[grid] * d, indexing="ij"), -1).reshape(-1, d)
    for half in (0.05, 0.5, 1.5):
        c = np.full(d, 0.4)
        z = c + half * unit
        K = g.kernel(z, g.Z)
        V = np.linalg.solve(g._L, K.T)
        cov = g.kernel(z, z) - V.T @ V
        E = rng.multivariate_normal(np.zeros(len(z)), cov, size=4000, method="eigh")
        largest = np.abs(E).max(axis=1)
        for beta in (0.3, 0.02):
            e = g.sample_error([c - half], [c + half], beta)[0, 0]
            assert np.mean(largest > e) <= beta
            if half <= 0.05:  # not much wider than needed
                assert e <= 2.2 * np.quantile(largest, 1 - beta)
    assert np.all(g.sample_error([c], [c], [0.05]) < g.sample_error([c], [c], [0.01]))
    with pytest.raises(ValueError, match="beta"):
        g.sample_error([c], [c], 0.0)
    with pytest.raises(ValueError, match="lo <= hi"):
        g.sample_error([c + 1], [c], 0.1)


def test_hyperparameters():
    """A clear signal is recovered; the likelihood found is at least that of the true values."""
    rng = np.random.default_rng(3)
    z = np.sort(rng.uniform(0, 10, 150))[:, None]
    K = 4 * np.exp(-0.5 * (z - z.T) ** 2) + 1e-10 * np.eye(150)
    y = np.linalg.cholesky(K) @ rng.normal(size=150) + 0.1 * rng.normal(size=150)
    ell, s, sn = fit_hyperparameters(z, y)
    assert 0.7 < ell < 1.4 and 1 < s < 4 and 0.07 < sn < 0.14
    assert fit_hyperparameters(z, y, noise=0.1)[2] == 0.1

    def likelihood(ell, s, sn):
        g = GaussianProcess(z, y, ell, signal=s, noise=sn)
        return -0.5 * g.data_term()[0] - np.log(np.diag(g._L)).sum()

    assert likelihood(ell, s, sn) >= likelihood(1.0, 2.0, 0.1)


# ------------------------------------------------------------------ the model
@pytest.mark.parametrize("kind", ["plain", "all", "own", "prior"])
def test_model_bounds_contain_the_model(kind):
    rng = np.random.default_rng(4)
    net = network(rng)
    kw = {"plain": {}, "all": {"features": net}, "own": {"features": net, "use": "own"},
          "prior": {"prior_mean": net}}[kind]  # fmt: skip
    m = model(rng, **kw)
    c, h = rng.uniform(-0.9, 0.9, (30, 2)), rng.uniform(0.01, 0.15, (30, 2))
    one, four = m.box_moments(c - h, c + h), m.box_moments(c - h, c + h, pieces=4)
    assert np.mean(four[1] - four[0]) < np.mean(one[1] - one[0])
    m.cuts = (2, 3)  # parts of the box of states
    more = m.box_moments(c - h, c + h, pieces=4)
    assert kind in ("plain", "prior") or np.mean(more[1] - more[0]) < np.mean(four[1] - four[0])
    for i in range(30):
        x = rng.uniform(c[i] - h[i], c[i] + h[i], (100, 2))
        for lo, hi, s_lo, s_hi in (one, four, more):
            assert np.all((m.mean(x) >= lo[i] - 1e-9) & (m.mean(x) <= hi[i] + 1e-9))
            assert np.all((m.std(x) >= s_lo[i] - 1e-7) & (m.std(x) <= s_hi[i] + 1e-7))
    e = m.error_bound(c - h, c + h, 0.01)
    assert e.shape == (30, 2) and np.all(e > 2 * m.std(c))


def test_fit_uses_other_data_for_the_kernel():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, (80, 2))
    y = np.sin(x) + 0.1 * rng.normal(size=x.shape)
    a = fit_deep_kernel(x[:40], y[:40], noise=STD)
    b = fit_deep_kernel(x[:40], y[:40], noise=STD, hyper_data=(x[40:], y[40:]))
    c = fit_deep_kernel(x[:40], y[:40])
    assert a.n_data == b.n_data == 40
    assert a.processes[0].ell[0] != b.processes[0].ell[0]
    assert all(g.noise == 0.1 for g in a.processes) and c.processes[0].noise != 0.1
    with pytest.raises(ValueError, match="use must be"):
        DeepKernelModel(x, y, 1, 1, 0.1, use="some")
    with pytest.raises(ValueError, match="one feature per output"):
        DeepKernelModel(x, y[:, :1], 1, 1, 0.1, features=network(rng), use="own")


# ------------------------------------------------------------------ the claims of the source
def test_theorem_1_upper_bound_fails():
    """The largest probability over the variance is not at one of its two ends: mean 0, target
    [1, 2], variance between 0.25 and 25."""

    def p(s):
        return norm.cdf(2 / s) - norm.cdf(1 / s)

    printed = max(p(0.5), p(5.0))
    inside = np.sqrt(3 / (2 * np.log(2)))  # the variance (b^2 - a^2) / (2 log(b / a))
    assert printed < 0.08 and p(inside) > 0.16
    _, top = coordinate_range(Normal1D(), 1.0, 2.0, 0.0, 0.0, 0.5, 5.0)
    assert top == pytest.approx(p(inside), abs=1e-9)


def constant_on_the_grid():
    """A deep kernel whose network is constant for x <= 3, conditioned on one transition from
    x = 4: on [-3, 3] the unknown function is a constant with law N(0, 1)."""
    g = NeuralNetwork([[[1.0]], [[100.0]]], [[-3.0], [0.0]])
    return DeepKernelModel([[4.0]], [[0.0]], 1.0, 1.0, 0.02, features=g)


OBSTACLES = [core.Box([0.95], [1.0]), core.Box([2.0], [2.05])]
GOAL = [core.Box([1.0], [2.0])]


def reach(mean, std):
    """Probability that independent draws from N(mean, std^2) meet the goal before they meet an
    obstacle or leave [-3, 3]."""

    def p(a, b):
        return norm.cdf(b, mean, std) - norm.cdf(a, mean, std)

    good = p(1, 2)
    bad = p(0.95, 1) + p(2, 2.05) + norm.sf(3, mean, std) + norm.cdf(-3, mean, std)
    return good / np.maximum(good + bad, 1e-300)


def test_theorem_2_fails():
    """The source's lower bound is 0.88, the true probability over function and noise is 0.14."""
    m = constant_on_the_grid()
    states, noise = core.Box([-3.0], [3.0]), core.GaussianNoise(0.0, std=[0.02])
    np.testing.assert_allclose(m.std([[-3.0], [0.0], [2.9]]), 1.0)
    grid = RectangularPartition([[-3.0, 0.95, 1.0, 2.0, 2.05, 3.0]])
    sets = {"b": OBSTACLES, "a": GOAL}
    masks = {"b": np.array([0, 1, 0, 1, 0, 0], bool), "a": np.array([0, 0, 1, 0, 0, 0], bool)}

    def lower(system):
        A = core.interval_abstraction(system, grid, core.FinitePointPartition(system.input_space))
        r = trace_bounds(A, "G !b & F a", masks)
        s = sparse_trace_bounds(system, grid, "G !b & F a", sets)
        np.testing.assert_allclose(s.lower, r.lower[:-1], atol=1e-6)
        return r.lower[0]

    claimed = lower(redrawn_error_system([m], states, noise))
    assert claimed == pytest.approx(reach(0.0, np.sqrt(1 + 0.02**2)), abs=1e-3)
    assert claimed > 0.88
    # the unknown constant is drawn once
    c = np.linspace(-6, 6, 60001)
    truth = np.sum(reach(c, 0.02) * norm.pdf(c)) * (c[1] - c[0])
    assert truth == pytest.approx(0.136, abs=1e-3)
    # the corrected system promises no more than the truth
    fixed = fixed_error_system([m], states, noise, cover=grid, delta=0.05)
    assert (1 - 0.05) * lower(fixed) <= truth


# ------------------------------------------------------------------ systems
def test_redrawn_system_has_the_kernel_of_the_source():
    rng = np.random.default_rng(6)
    m = [model(rng, features=network(rng)), model(rng)]
    s = redrawn_error_system(m, X, core.GaussianNoise(0.0, std=STD))
    x, target = np.array([0.2, -0.3]), core.Box([0.0, -0.4], [0.3, 0.2])
    for a in (0, 1):
        mu, sd = m[a].mean(x)[0], np.sqrt(m[a].std(x)[0] ** 2 + STD**2)
        p = np.prod(norm.cdf(target.hi, mu, sd) - norm.cdf(target.lo, mu, sd))
        assert s.landing_probability(x, [float(a)], target) == pytest.approx(p)
        r = s.landing_range(x - 0.1, x + 0.1, [[a]], [[a]], target)
        assert r.lo[0, 0] <= p <= r.hi[0, 0]


def test_fixed_error_system():
    rng = np.random.default_rng(7)
    m = [model(rng), model(rng, features=network(rng))]
    noise = core.GaussianNoise(0.0, std=STD)
    cover = RectangularPartition.uniform(X.lo, X.hi, [6, 5])
    s = fixed_error_system(m, X, noise, cover=cover, delta=0.05)
    x, u = rng.uniform(-1, 1, (200, 2)), rng.integers(0, 2, (200, 1)).astype(float)
    top = s.step(x, u, np.ones((200, 2)), np.zeros((200, 2)))
    mean = s.step(x, u, np.zeros((200, 2)), np.zeros((200, 2)))
    # the bound of a cell has the share of delta of its volume, per input and output
    q = cover.index_of(x)
    lo, hi = cover.cell_boxes(q)
    for a in (0, 1):
        k = u[:, 0] == a
        e = m[a].error_bound(lo[k], hi[k], 0.05 / 30 / 4)
        np.testing.assert_allclose(top[k] - mean[k], e, rtol=1e-9)
    # boxes that meet several cells of the cover, or end on their sides
    for a_lo, a_hi in ((x - 0.3, x + 0.4), (lo, hi)):
        a_lo, a_hi = np.clip(a_lo, -1, 1), np.clip(a_hi, -1, 1)
        b_lo, b_hi = s.noise_form.nominal_box(a_lo, a_hi, u, u)
        z = a_lo + (a_hi - a_lo) * rng.random((200, 2))
        for w in (-1.0, 1.0):
            y = s.step(z, u, np.full((200, 2), w), np.zeros((200, 2)))
            assert np.all((y >= b_lo - 1e-9) & (y <= b_hi + 1e-9))
    grid = RectangularPartition.uniform(X.lo, X.hi, [6, 5])
    A = core.interval_abstraction(s, grid, core.FinitePointPartition(s.input_space))
    assert not core.check_relation(A, rng=np.random.default_rng(0)).counterexamples
    t = model_assumption(m, 0.05)
    assert t.confidence == 0.95 and not t.certified
    with pytest.raises(ValueError, match="delta"):
        fixed_error_system(m, X, noise, cover=cover, delta=0.0)
    with pytest.raises(ValueError, match="standard deviation of the noise"):
        fixed_error_system(m, X, core.GaussianNoise(0.0, std=[0.2, 0.1]), cover=cover, delta=0.1)
    with pytest.raises(ValueError, match="contain the states"):
        small = RectangularPartition.uniform([-1, -1], [1, 0.5], [2, 2])
        fixed_error_system(m, X, noise, cover=small, delta=0.1)
    with pytest.raises(TypeError, match="independent"):
        full = core.GaussianNoise(0.0, cov=[[0.01, 0.005], [0.005, 0.01]])
        redrawn_error_system(m, X, full)


def test_split_axis_takes_the_smaller_feature_box():
    stretch = NeuralNetwork([[[3.0, 0.0], [0.0, 1.0]]], [[0.0, 0.0]])
    turn = NeuralNetwork([[[1.0, 1.0], [0.0, 0.1]]], [[0.0, 0.0]])
    rng = np.random.default_rng(8)
    lo, hi = np.array([[0.0, 0.0]]), np.array([[0.2, 0.2]])
    # a diagonal map: both halves have half the volume; (x1 + x2, 0.1 x2): cut x2
    assert split_axis([model(rng, features=stretch)])(lo, hi)[0] in (0, 1)
    assert split_axis([model(rng, features=turn)])(lo, hi)[0] == 1
    assert split_axis([model(rng)])(lo, np.array([[0.2, 0.3]]))[0] == 1


def test_wide_boxes_do_not_spoil_the_others():
    g = GaussianProcess(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]), 1.0, signal=1.0, noise=0.1)
    lo, hi = np.array([[-1.0], [-0.01], [0.0]]), np.array([[1.0], [0.01], [24.0]])
    e = g.sample_error(lo, hi, 0.05)
    assert np.allclose(e[:2], g.sample_error(lo[:2], hi[:2], 0.05)) and np.isinf(e[2, 0])


def test_error_on_a_common_side_is_the_smaller_one():
    X = core.Box([-1.0], [1.0])
    x = np.array([[0.5], [0.8]])
    m = DeepKernelModel(x, x, [0.5], [1.0], [0.1])
    cover = RectangularPartition.uniform(X.lo, X.hi, [2])
    table = _ErrorTable((m,), cover, 0.05, 1)
    at = table.at(np.array([[-0.5], [0.0], [0.5]]), np.zeros((3, 1)))[:, 0]
    assert at[1] == min(at[0], at[2]) and at[0] != at[2]


def test_no_statement_outside_the_cover_and_a_trivial_one_without_a_bound():
    states = core.Box([-1.0], [1.0])
    x = np.array([[0.5], [0.8]])
    noise = core.GaussianNoise(0.0, std=[0.1])
    cover = RectangularPartition.uniform(states.lo, states.hi, [4])
    kw = {"cover": cover, "delta": 0.05}
    system = fixed_error_system([DeepKernelModel(x, x, [0.5], [1.0], [0.1])], states, noise, **kw)
    wide = RectangularPartition.uniform([-2.0], [2.0], [8])
    goal = {"d": [core.Box([0.5], [1.0])]}
    with pytest.raises(ValueError, match="cover"):
        sparse_trace_bounds(system, wide, "F d", goal)
    # a length scale far below the cells: no finite bound, so nothing is guaranteed
    m = DeepKernelModel(x, x, [0.01], [1.0], [0.1])
    assert np.all(np.isinf(m.error_bound(*cover.cell_boxes(np.arange(4)), 0.05)))
    r = sparse_trace_bounds(fixed_error_system([m], states, noise, **kw), cover, "F d", goal)
    q = r.index_of(np.array([[-0.9], [0.9]]))
    assert np.allclose(r.lower[q], [0, 1]) and np.allclose(r.upper[q], 1)
    # also when the mean is huge between the centres of the cells, or the noise is
    fine = RectangularPartition.uniform(states.lo, states.hi, [200])
    kw["cover"] = RectangularPartition.uniform(states.lo, states.hi, [1])
    huge = DeepKernelModel(np.array([[0.5]]), np.array([[1e8]]), [0.01], [1e8], [0.1])
    system = fixed_error_system([huge], states, noise, **kw)
    r = sparse_trace_bounds(system, fine, "F d", {"d": [core.Box([-1.0], [-0.5])]})
    q = r.index_of(np.array([[0.4995]]))
    assert r.lower[q] == 0 and r.upper[q] > 0.99
    loud = core.GaussianNoise(0.0, std=[1e7])
    m = DeepKernelModel(x, 0 * x, [0.01], [1.0], [1e7])
    r = sparse_trace_bounds(fixed_error_system([m], states, loud, **kw), cover, "F d", goal)
    assert r.lower[r.index_of(np.array([[-0.9]]))] == 0


def test_many_features():
    d = 12
    g = GaussianProcess(np.zeros((1, d)), np.zeros(1), 1.0, signal=1.0, noise=0.1)
    e = g.sample_error(np.full((1, d), -1.8), np.full((1, d), 1.8), 0.05)
    assert np.isfinite(e).all() and e[0, 0] > 1


def test_data_far_from_the_origin_give_the_same_bounds():
    """Distances between points far from the origin used to cancel: at 1e7 length scales the bound
    was 0.0075 where the error was 0.118."""
    x, lo = np.linspace(-3, 3, 13)[:, None], np.linspace(-3, 3, 61)[:-1, None]
    for off in (2.0**20, 2.0**24, 2.0**30):  # sums with these numbers are exact enough
        q = np.round(lo * 2**20) / 2**20
        d = np.round(x * 2**20) / 2**20
        near = GaussianProcess(d, np.sin(d), 1.0, noise=0.01)
        far = GaussianProcess(d + off, np.sin(d), 1.0, noise=0.01)
        assert np.allclose(far.mean(q + off), near.mean(q), atol=1e-7)
        assert np.allclose(far.std(q + off), near.std(q), atol=1e-7)
        assert np.allclose(far.mean_jacobian(q + off), near.mean_jacobian(q), atol=1e-6)
        a = far.sample_error(q + off, q + 0.125 + off, 0.01)
        assert np.allclose(a, near.sample_error(q, q + 0.125, 0.01), rtol=1e-4)


def test_two_groups_of_data_far_apart():
    """The same for data that are spread widely, so that no centre helps."""
    x = np.linspace(-3, 3, 13)[:, None]
    near = GaussianProcess(x, np.sin(x), 1.0, noise=0.01)
    both = np.vstack([x - 2.0**26, x + 2.0**26])
    far = GaussianProcess(both, np.sin(np.vstack([x, x])), 1.0, noise=0.01)
    q = np.arange(-24, 25)[:, None] / 8.0
    for off in (-(2.0**26), 2.0**26):
        assert np.allclose(far.mean(q + off), near.mean(q), atol=1e-6)
        assert np.allclose(far.std(q + off), near.std(q), atol=1e-6)


def test_no_small_bound_when_rounding_hides_the_variance():
    """Signal / noise = 1e8: the variance of 1e-4 at the data point disappears next to 1e12."""
    g = GaussianProcess([[0.5]], [[0.5]], 1.0, signal=1e6, noise=0.01)
    at = [[0.5]]
    assert np.all(np.isinf(g.sample_error(at, at, 0.05)))
    assert [float(v[0]) for v in g.box_moments(at, at)[2:]] == [0.0, 1e6]
    with pytest.raises(ValueError, match="too large next to noise"):
        g.error_bound(at, 1e6)
    with pytest.raises(ValueError, match="too large next to noise"):
        g.box_bounds(at, at, 1e6)
    fine = GaussianProcess([[0.5]], [[0.5]], 1.0, signal=1e4, noise=0.01)
    assert fine.sample_error(at, at, 0.05)[0, 0] >= 1.96 * 0.0099999


def test_no_small_bound_when_rounding_moves_the_mean():
    """Two values 1 and -0.3 at one point: the mean is 0.35, and 0.3516 with noise 2.5e-7."""
    for noise, known in ((2.5e-7, False), (1e-6, False), (1e-4, True)):
        g = GaussianProcess([[0.3], [0.3]], [[1.0, 0.0], [-0.3, 0.0]], 1.0, noise=noise)
        e = g.sample_error([[0.3]], [[0.3]], 0.05)[0]
        assert np.isfinite(e).tolist() == [known, True]  # the second output is zero
        assert abs(g.mean([[0.3]])[0, 0] - 0.35) <= e[0]


def test_far_points_with_a_length_scale_that_is_not_a_power_of_two():
    z = np.array([[2.0**34]])
    q = np.nextafter(z, np.inf)
    g = GaussianProcess(z, [[0.0]], 1.1, noise=1e-6)
    d2 = (float(q[0, 0] - z[0, 0]) / 1.1) ** 2
    exact = np.sqrt(-np.expm1(-d2) + 1e-12)  # 1 - k^2 / (1 + noise^2), to first order
    assert g.std(q)[0] == pytest.approx(exact, rel=1e-3)
    x = np.linspace(-3, 3, 41)[:, None]
    near, far = (fit_hyperparameters(x + off, np.sin(x), noise=0.01) for off in (0, 2.0**30))
    assert far[0] == pytest.approx(near[0], rel=1e-2)


def test_absurd_length_scales_are_refused():
    for ell in (1e-155, 1e155):
        with pytest.raises(ValueError, match="between"):
            GaussianProcess([[0.0, 0.0]], [[1.0]], [ell, 1.0])


def test_nothing_known_on_a_grid_far_larger_than_the_cover():
    """Without a bound the next state can be anywhere, also in an outer cell of a huge grid."""
    X = core.Box([-1.0], [1.0])
    m = DeepKernelModel([[0.5]], [[0.5]], [1e-3], [1e10], [0.1])
    system = fixed_error_system(
        [m], X, core.GaussianNoise(0.0, std=[0.1]), cover=RectangularPartition([[-1.0, 1.0]]),
        delta=0.05,
    )  # fmt: skip
    lo, hi = system.noise_form.nominal_box(
        np.array([[-1.0]]), np.array([[1.0]]), *2 * [np.zeros((1, 1))]
    )
    assert lo[0, 0] < -1e90 and hi[0, 0] > 1e90
    grid = RectangularPartition([[-1e9, -1.0, 1.0, 1e9]])
    sides = [core.Box([-1e9], [-1.0]), core.Box([1.0], [1e9])]
    r = sparse_trace_bounds(system, grid, "F d | X X i", {"d": sides, "i": [X]})
    assert r.lower[1] <= 0.08  # P(|f(0)| < 1e9) for f(0) ~ N(0, 1e20)


def test_fitted_noise_is_the_one_of_the_likelihood():
    """The likelihood adds 1e-10 of the signal variance to the noise variance, so the process must
    get at least that noise; else its matrix can fail to be positive definite in floating point."""
    z = np.linspace(0, 1, 100)[:, None]
    ell, s, sn = fit_hyperparameters(z, z[:, 0] ** 2)  # no noise in the data
    assert sn >= 0.999e-5 * s
    g = GaussianProcess(z, z[:, 0] ** 2, ell, signal=s, noise=sn)
    assert np.abs(g.mean(z)[:, 0] - z[:, 0] ** 2).max() < 1e-3
