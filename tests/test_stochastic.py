"""Random systems: dynamics with noise beside a worst-case disturbance, landing
probabilities and their range over a cell."""

import dataclasses
import json

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.core import (
    AffineNoise,
    Box,
    BoxDynamics,
    ContinuousTimeSystem,
    DiscreteTimeSystem,
    GaussianNoise,
    LandingProbability,
    LandingRanges,
    LinearSystem,
    PointDynamics,
    SampledNoise,
    Scope,
    StochasticDynamics,
    StochasticSystem,
    System,
    Uncertainty,
    UniformNoise,
    clopper_pearson,
    has,
    is_discrete_time,
    with_step_counter,
)
from ddma.core.guarantee.abstractions import _same_signature

scipy_stats = pytest.importorskip("scipy.stats")

X = Box([-2.0, -2.0], [2.0, 2.0])
U = Box([-1.0], [1.0])


def linear(disturbance=None, E=None):
    return LinearSystem(
        [[0.8, 0.2], [-0.1, 0.6]], [[0.5], [1.0]], X, U, E=E, disturbance=disturbance
    )


def in_cells(rng, lo, hi, n):
    return lo + rng.uniform(size=(n, lo.size)) * (hi - lo)


# ------------------------------------------------------------------ landing probabilities
def test_exact_gaussian_values_and_simulation():
    """The plan's test of done: exact Gaussian values, and simulation."""
    std = np.array([0.3, 0.2])
    s = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=std))
    x, u = np.array([0.5, -0.4]), np.array([0.3])
    A = Box([0.1, -0.2], [0.8, 0.3])
    m = np.array([0.8 * 0.5 - 0.2 * 0.4 + 0.15, -0.05 - 0.24 + 0.3])
    c = scipy_stats.norm.cdf
    want = np.prod(c((A.hi - m) / std) - c((A.lo - m) / std))
    p = s.landing_probability(x, u, A)
    assert p == pytest.approx(want, abs=1e-14)
    est = s.estimate_landing(np.random.default_rng(0), x, u, A, 200_000, 1e-6)
    assert est.lo <= p <= est.hi and est.hi - est.lo < 0.012
    assert abs(est.frequency - p) < 0.005


@pytest.mark.parametrize("bid", ["random_linear_lahijanian", "bistable_switch_dutreix"])
def test_benchmark_cells_match_simulation(bid):
    """Cut-off noise and a clipped state against the simulated frequencies, all 16 cells."""
    b = benchmarks.get(bid)
    s, D = b.system, b.sets["X"]
    lo = np.array([[i, j] for i in range(4) for j in range(4)], float) + D.lo
    rng = np.random.default_rng(1)
    n = 40_000
    for x in D.sample(rng, 6):
        p = s.landing_probability(x, [], (lo, lo + 1))
        assert p.sum() == pytest.approx(1.0, abs=1e-12)  # both systems stay in the domain
        got = s.sample_step(rng, np.repeat(x[None], n, 0), np.zeros((n, 0)))
        assert np.all(D.contains(got))
        k = [np.sum(np.all((got >= a) & (got <= a + 1), axis=1)) for a in lo]
        low, high = clopper_pearson(k, n, 1e-6)
        assert np.all((low <= p + 1e-12) & (p <= high + 1e-12))


def test_state_dependent_noise_matches_simulation_and_its_range():
    b = benchmarks.get("gene_regulation_soudjani")
    s, A = b.system, b.sets["X"]
    rng = np.random.default_rng(2)
    n = 40_000
    for x in A.sample(rng, 4):
        p = s.landing_probability(x, [], A)
        est = s.estimate_landing(rng, x, [], A, n, 1e-6)
        assert est.lo <= p <= est.hi
    lo, hi = A.lo + 0.2 * (A.hi - A.lo), A.lo + 0.5 * (A.hi - A.lo)
    r = s.landing_range(lo, hi, [], [], A)
    q = s.landing_probability(in_cells(rng, lo, hi, 2000), np.zeros((2000, 0)), A)
    assert r.lo[0, 0] <= q.min() and q.max() <= r.hi[0, 0]
    assert r.beta is None
    # sizes outside the concentrations are refused, not read as NaN
    with pytest.raises(ValueError, match="scale"):
        s.landing_probability([-1.0, -1.0, 1.0], [], A)


# ------------------------------------------------------------------ range over a cell
@pytest.mark.parametrize("disturbed", [False, True])
@pytest.mark.parametrize("clip", [None, Box([-1.0, -1.0], [1.0, 1.0])])
def test_range_holds_over_cell_and_disturbance(disturbed, clip):
    W = Uncertainty(Box([-0.1], [0.2])) if disturbed else None
    nominal = linear(W, [[1.0], [0.5]] if disturbed else None)
    rng = np.random.default_rng(3)
    for noise in (
        GaussianNoise([0.1, 0.0], std=[0.3, 0.2]),
        GaussianNoise(0.1, std=[0.3, 0.2], support=Box([-0.2, -0.4], [0.5, 0.3])),
        UniformNoise([-0.3, -0.1], [0.2, 0.4]),
    ):
        s = StochasticSystem.from_nominal(nominal, noise, scale=[1.0, 0.7], clip_to=clip)
        lo = rng.uniform(-1, 0.5, (5, 2))
        targets = [Box(a, a + d) for a, d in zip(lo, rng.uniform(0.1, 1, (5, 2)))]
        targets.append(Box([-np.inf, -np.inf], [0.2, np.inf]))
        x_lo, u_lo = rng.uniform(-1, 0.5, 2), np.array([-0.2])
        x_hi, u_hi = x_lo + 0.4, u_lo + 0.3
        r = s.landing_range(x_lo, x_hi, u_lo, u_hi, targets)
        assert r.lo.shape == (1, 6)
        n = 3000
        xs, us = in_cells(rng, x_lo, x_hi, n), in_cells(rng, u_lo, u_hi, n)
        ws = nominal.disturbance.support.sample(rng, n) if disturbed else None
        p = s.landing_probability(xs, us, targets, ws)
        assert np.all(r.lo[0] <= p) and np.all(p <= r.hi[0])


def test_range_is_attained_when_the_successors_fill_a_box():
    """One state, and a disturbance that moves the mean: the ends are attained at the best
    and worst disturbance."""
    s = StochasticSystem.from_nominal(
        LinearSystem([[0.5]], None, Box([-1], [1]), Box([], []), E=[[1.0]],
                     disturbance=Uncertainty(Box([-0.2], [0.2]))),
        GaussianNoise(0.0, std=[0.25]),
    )  # fmt: skip
    A = Box([0.1], [0.4])
    r = s.landing_range([0.0], [0.4], [], [], A)
    g = np.linspace(0, 1, 201)
    xs, ws = (v.ravel()[:, None] for v in np.meshgrid(0.4 * g, -0.2 + 0.4 * g))
    p = s.landing_probability(xs, np.zeros((xs.size, 0)), A, ws)
    assert r.lo[0, 0] == pytest.approx(p.min(), abs=1e-12)
    assert r.hi[0, 0] == pytest.approx(p.max(), abs=1e-6)


def test_learnt_box_model_can_give_the_range():
    """Any BoxDynamics bounds the noise-free part, here a function."""
    f = DiscreteTimeSystem(lambda x, u, w: np.tanh(x) + u, Box([-1], [1]), U)
    s = StochasticSystem.from_nominal(f, UniformNoise([-0.1], [0.1]))
    assert not has(s, LandingRanges) and has(s, LandingProbability)
    with pytest.raises(TypeError, match="nominal_box"):
        s.landing_range([0.0], [0.1], [0.0], [0.0], Box([0], [1]))

    class Oracle:
        def successor_box(self, a, b, c, d):
            return np.tanh(a) + c, np.tanh(b) + d

    assert has(Oracle(), BoxDynamics)
    s = StochasticSystem.from_nominal(f, UniformNoise([-0.1], [0.1]), nominal_box=Oracle())
    r = s.landing_range([0.0], [0.1], [0.0], [0.0], Box([0], [1]))
    assert r.lo[0, 0] == pytest.approx(0.5, abs=1e-12) and r.hi[0, 0] > 0.99


def test_noise_known_from_samples():
    rng = np.random.default_rng(4)
    true = GaussianNoise(0.0, std=[0.3, 0.2])
    s = StochasticSystem.from_nominal(linear(), SampledNoise(true.sample(rng, 5000)))
    t = StochasticSystem.from_nominal(linear(), true)
    A = Box([-0.5, -0.5], [0.5, 0.5])
    cell = ([0.0, 0.0], [0.1, 0.1], [0.0], [0.1])
    r, q = s.landing_range(*cell, A, beta=1e-3), t.landing_range(*cell, A)
    assert r.beta == 1e-3
    assert r.lo[0, 0] <= q.lo[0, 0] and q.hi[0, 0] <= r.hi[0, 0]
    assert not has(s, LandingProbability) and has(s, LandingRanges)
    with pytest.raises(ValueError, match="beta"):
        s.landing_range(*cell, A)
    with pytest.raises(TypeError, match="samples"):
        s.landing_probability([0, 0], [0], A)
    with pytest.raises(TypeError, match="samples"):
        s.estimate_landing(rng, [0, 0], [0], A, 100, 0.1)


def test_noise_matrix():
    rng = np.random.default_rng(5)
    G = np.array([[0.3, 0.0], [0.0, 0.2]]) @ np.array([[0.6, -0.8], [0.8, 0.6]])
    s = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=np.ones(2)), noise_matrix=G)
    want = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=[0.3, 0.2]))
    A = Box([-0.5, -0.5], [0.2, 0.5])
    a, b = (z.landing_probability([0.1, 0.2], [0.0], A) for z in (s, want))
    assert a == pytest.approx(b, abs=1e-13)
    s = StochasticSystem.from_nominal(
        linear(), GaussianNoise(0.0, std=np.ones(1)), noise_matrix=[[1.0], [1.0]]
    )
    assert not has(s, LandingProbability)  # one noise source moves both states
    with pytest.raises(TypeError, match="independent"):
        s.landing_probability([0.1, 0.2], [0.0], A)
    assert 0 < s.estimate_landing(rng, [0.1, 0.2], [0.0], A, 2000, 0.01).frequency < 1


# ------------------------------------------------------------------ published numbers
def test_lahijanian_fig_4b_and_the_covariance():
    """Fig. 4(b) of Lahijanian et al. 2015: the 16 cells of the first partition checked
    against P<0.05 [X obs]. The two quarters [-2, 0] x [0, 2] and [0, 2] x [-2, 0] violate
    it for certain (red), no cell satisfies it for certain (green), the rest is undecided
    (yellow)."""
    b = benchmarks.get("random_linear_lahijanian")
    s = b.system
    lo = np.array([[i, j] for i in range(-2, 2) for j in range(-2, 2)], float)
    obs = [v for k, v in b.spec.sets.items() if k.startswith("obs")]
    e = np.zeros((16, 0))
    r = s.landing_range(lo, lo + 1, e, e, (lo, lo + 1))
    is_obs = np.array([any(np.all(a == o.lo) for o in obs) for a in lo])
    assert is_obs.sum() == 4
    # smallest and largest probability of an obstacle: the interval Markov chain of the
    # source, whose rows also sum to one
    least = np.maximum(r.lo[:, is_obs].sum(1), 1 - r.hi[:, ~is_obs].sum(1))
    most = np.minimum(r.hi[:, is_obs].sum(1), 1 - r.lo[:, ~is_obs].sum(1))
    red = least >= 0.05
    green = most < 0.05
    want = (lo[:, 0] < 0) != (lo[:, 1] < 0)
    np.testing.assert_array_equal(red, want)
    assert not green.any()
    # the covariance the source prints after the cut-off is 0.041; the printed law has 0.042
    law = scipy_stats.truncnorm(-0.4 / 0.091**0.5, 0.4 / 0.091**0.5, scale=0.091**0.5)
    assert law.var() == pytest.approx(0.0420, abs=5e-5)


def test_dutreix_note_on_the_drift():
    """The entry's note: with the printed noise x2 falls by at least 0.15 per step."""
    b = benchmarks.get("bistable_switch_dutreix")
    rng = np.random.default_rng(6)
    x = b.sets["X"].sample(rng, 5000)
    y = b.system.sample_step(rng, x, np.zeros((5000, 0)))
    assert np.all((y[:, 1] <= x[:, 1] - 0.15) | (y[:, 1] == 0))


# ------------------------------------------------------------------ the record
def test_record_and_capabilities():
    s = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=[0.3, 0.2]), name="r")
    assert isinstance(s, System) and is_discrete_time(s)
    assert has(s, StochasticDynamics) and has(s, LandingProbability) and has(s, LandingRanges)
    assert not has(s, PointDynamics) and not has(s, BoxDynamics)
    assert (s.n_x, s.n_u, s.n_w, s.n_noise) == (2, 1, 0, 2)
    d = json.loads(json.dumps(s.to_dict()))
    assert d["noise"]["type"] == "gaussian_noise" and d["n_noise"] == 2
    A = Box([-0.5, -0.5], [0.5, 0.5])
    xs, us = np.zeros((3, 2)), np.zeros((3, 1))
    assert np.ndim(s.landing_probability(xs[0], us[0], A)) == 0
    assert s.landing_probability(xs[0], us[0], [A, A]).shape == (2,)
    assert s.landing_probability(xs, us, A).shape == (3,)
    assert s.landing_probability(xs, us, [A, A]).shape == (3, 2)


def test_general_dynamics_simulate_and_estimate():
    """Noise that does not enter as shift plus scale."""
    s = StochasticSystem(
        lambda x, u, w, e: x * np.exp(e[:, :1]) * np.sign(1 + e[:, 1:]) + u,
        Box([-5], [5]), U, noise=GaussianNoise(0.0, std=[0.1, 0.5]),
    )  # fmt: skip
    assert s.capabilities() == (StochasticDynamics,) and s.noise_form is None
    rng = np.random.default_rng(7)
    est = s.estimate_landing(rng, [1.0], [0.0], Box([-np.inf], [0.0]), 20_000, 1e-6)
    assert est.lo <= scipy_stats.norm.cdf(-2) <= est.hi
    with pytest.raises(TypeError, match="from_nominal"):
        s.landing_probability([1.0], [0.0], Box([0], [1]))
    with pytest.raises(TypeError, match="from_nominal"):
        s.landing_range([1.0], [1.0], [0.0], [0.0], Box([0], [1]))


def test_simulation_and_data():
    s = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=[0.3, 0.2]))
    us = np.zeros((6, 1))
    a = s.simulate([1, 1], us, rng=np.random.default_rng(8))
    e = s.law.sample(np.random.default_rng(8), 6)
    np.testing.assert_array_equal(a, s.simulate([1, 1], us, noise=e))
    np.testing.assert_allclose(a[1], linear().step(a[0], us[0]) + e[0])
    for bad in ({}, {"noise": e, "rng": np.random.default_rng(0)}):
        with pytest.raises(TypeError):
            s.simulate([1, 1], us, **bad)
    data = s.sample_transitions(np.random.default_rng(9), 4000)
    x, u, y = data.arrays()
    res = y - linear().step(x, u)
    np.testing.assert_allclose(res.std(0), [0.3, 0.2], rtol=0.05)
    assert data.sampling.laws["noise"] is s.law
    b = benchmarks.get("random_linear_lahijanian")
    data = b.sample_transitions(np.random.default_rng(9), 3)
    assert data.sampling.laws["noise"].to_dict() == b.system.law.to_dict()


def test_nothing_reads_a_random_system_without_its_noise():
    s = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=[0.3, 0.2]))
    with pytest.raises(TypeError, match="noise"):
        s.step([0, 0], [0])
    assert "random noise" in Scope().check(s)
    assert "random noise" in Scope().check(with_step_counter(s, 3))
    other = StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=[1.0, 0.2]))
    assert not _same_signature(s, other)
    assert _same_signature(s, dataclasses.replace(s, noise=s.noise))
    assert Scope(random_noise="any").check(s) is None
    assert Scope().check(linear()) is None
    assert "random noise allowed" in Scope(random_noise="any").describe()
    with pytest.raises(ValueError):
        Scope(random_noise="some")
    # no method of the comparison harness takes a random benchmark
    for bid in benchmarks.ids(tag="stochastic"):
        b = benchmarks.get(bid)
        for m in cmp.methods():
            task = cmp._core._TASKS[m.task].applies
            ok = task is None or task(b) is None
            ok = ok and (m.applies is None or m.applies(cmp.MethodView(b, m.access)) is None)
            assert not ok, (bid, m.name)


def test_bad_systems_are_refused():
    noise = GaussianNoise(0.0, std=[0.3, 0.2])
    ct = ContinuousTimeSystem(lambda x, u, w: -x, X, U)
    s = StochasticSystem.from_nominal(linear(), noise)
    A = Box([-0.5, -0.5], [0.5, 0.5])
    dist = StochasticSystem.from_nominal(
        linear(Uncertainty(Box([-0.1], [0.1])), [[1.0], [0.0]]), noise
    )

    def make(**k):
        return StochasticSystem(**{"dynamics": lambda x, u, w, e: x + e, "state_space": X,
                                   "input_space": U, "noise": noise, **k})  # fmt: skip

    for bad in (
        lambda: StochasticSystem.from_nominal(ct, noise),
        lambda: StochasticSystem.from_nominal(s, noise),
        lambda: StochasticSystem.from_nominal(linear(), X),
        lambda: StochasticSystem.from_nominal(linear(), UniformNoise(X), noise_matrix=np.eye(2)),
        lambda: make(time=ct.time),
        lambda: make(dynamics=None),
        lambda: s.landing_probability([0, 0], [0], "box"),
        lambda: dist.landing_probability([0, 0], [0], A),
        lambda: dist.estimate_landing(np.random.default_rng(0), [0, 0], [0], A, 10, 0.1),
    ):
        with pytest.raises(TypeError):
            bad()
    for bad in (
        lambda: make(noise=None),
        lambda: make(noise=Uncertainty(X)),
        lambda: StochasticSystem.from_nominal(linear(), GaussianNoise(0.0, std=[1.0])),
        lambda: StochasticSystem.from_nominal(linear(), noise, scale=[1.0, -1.0]),
        lambda: StochasticSystem.from_nominal(linear(), noise, scale=[1.0, 1.0, 1.0]),
        lambda: StochasticSystem.from_nominal(linear(), noise, scale=[1.0], noise_matrix=[[1]]),
        lambda: StochasticSystem.from_nominal(linear(), noise, clip_to=Box([-1], [1])),
        lambda: AffineNoise(lambda x, u, w: x, scale_box=lambda *a: a),
        lambda: s.landing_probability([0, 0], [0], Box([0], [1])),
        lambda: s.landing_range([1, 1], [0, 0], [0], [0], A),
    ):
        with pytest.raises(ValueError):
            bad()
