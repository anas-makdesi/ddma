"""Finite models of random systems from data (Lavaei, Soudjani, Frazzoli and Zamani 2023,
R-0129)."""

import itertools
import math

import numpy as np
import pytest

from ddma import benchmarks, core
from ddma.core import Box, GaussianNoise, SampledNoise, StochasticSystem, UniformNoise
from ddma.core.system.statespace import DiscreteTimeSystem
from ddma.methods import sampled_random_bisimulation as srb
from ddma.methods.sampled_bisimulation import source_lipschitz_nonlinear, source_sample_size

A_JET, L_JET = srb.centred_jacobian([[0.98125, -0.01], [0.01, 1]], [[1.01125, -0.01], [0.01, 1]])


@pytest.fixture(scope="module")
def jet():
    return benchmarks.get("jet_engine_random_lavaei")


def fit(b, cells=30, epsilon=0.2, steps=5, seed=0, inputs=((-0.5,), (0.5,)), **kw):
    kw = {"A": A_JET, "L_e": L_JET, "noise_samples": 20_000, **kw}
    step = srb.repeatable_step(b.system, np.random.default_rng(seed), kw["noise_samples"] + 1)
    return srb.fit_random_model(step, b.sets["X"], inputs, cells, epsilon, steps, **kw)


@pytest.fixture(scope="module")
def model(jet):
    return fit(jet)


# ------------------------------------------------------------------ the source's formulas
def test_the_printed_numbers_of_the_source():
    assert source_sample_size(0.04, 9.39, 0.01, 2, 4) == 553_559  # the printed N
    assert srb.source_noise_samples(783 * 0.01 * 0.005**2, 0.01, 0.005) == 783  # the printed M
    assert srb.source_transition_samples(0.01, 0.01) == 250_000
    # its Lipschitz lemma (9.2) with its own bounds is far from the printed 9.39
    assert source_lipschitz_nonlinear(0.74, 1.02, math.hypot(0.5, 0.5), 0.05, 1, 0, 0.02) < 0.13


def test_the_printed_function_proves_nothing():
    """S = 0.01 |d|^2 + 16: alpha |d|^2 <= S for all pairs limits alpha, and the bound exceeds 1."""
    far = 2 * (1 - 0.025) ** 2  # the farthest pair of a state and a centre of a cell of side 0.05
    alpha = 0.01 + 16 / far
    assert srb.source_gap_bound(16, 0.047, alpha, 0.7, 5) > 3.9
    # and so for every constant and all coefficients in [-0.01, 0.01]
    for const in (0.0, 1e-3, 1.0, 1e6):
        assert srb.source_gap_bound(const, 0.047, 0.01 + const / far, 0.7, 5) > 3.5


@pytest.mark.parametrize("bad", [(-1, 0.1, 0.1), (1, 0, 0.1), (1, 0.1, 0)])
def test_source_formulas_refuse(bad):
    with pytest.raises(ValueError):
        srb.source_noise_samples(*bad)
    with pytest.raises(ValueError):
        srb.source_transition_samples(bad[2], 1.0)
    with pytest.raises(ValueError):
        srb.source_gap_bound(1, 0, 0, 1, 1)


# ------------------------------------------------------------------ the bound over a run
@pytest.mark.parametrize("kappa", [0.6, 1.0, 1.1, 1.4])
def test_gap_probability_against_the_worst_process(kappa):
    """Value iteration for the worst process on [0, 1] with mean at most kappa v + c: from v it
    jumps between two values, so the largest probability is the concave envelope."""
    c, T = 0.03, 6
    grid = np.linspace(0, 1, 401)
    reach = (grid >= 1).astype(float)
    for _ in range(T):
        mean = np.minimum(kappa * grid + c, 1.0)
        # smallest concave non-decreasing function above ``reach``, at ``mean``
        slopes = [np.max(_chord(grid, reach, m)) for m in mean]
        reach = np.where(grid >= 1, 1.0, slopes)
    bound = srb.gap_probability(grid, 1.0, kappa, c, T)
    assert np.all(bound >= reach - 1e-9)
    if kappa >= 1:  # tight while the mean stays below the level
        assert srb.gap_probability(0.0, 1.0, kappa, c, T) == pytest.approx(reach[0], abs=5e-3)


def _chord(x, f, m):
    """The concave envelope of f at m (a mean of at most m), as a table of chords."""
    left, right = x <= m, x >= m
    a, b = x[left][:, None], x[right][None]
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(b > a, (m - a) / (b - a), 0.0)
    return (1 - t) * f[left][:, None] + t * f[right][None]


def test_gap_probability_edges():
    assert srb.gap_probability(0.0, 1.0, 1.5, 0.0, 10) == 0
    assert srb.gap_probability(2.0, 1.0, 1.5, 0.0, 0) == 1
    assert srb.gap_probability(0.1, 1.0, 1.5, 0.1, 10**6) == 1  # overflow is no small number
    assert srb.gap_probability(0.1, 1.0, 1 + 1e-9, 0.01, 5) == pytest.approx(0.15)
    for bad in ((-1, 1, 1.5, 0, 1), (0, 0, 1.5, 0, 1), (0, 1, np.nan, 0, 1), (0, 1, 1.5, -1, 1)):
        with pytest.raises(ValueError):
            srb.gap_probability(*bad)
    with pytest.raises(ValueError):
        srb.gap_probability(0, 1, 1.5, 0, 1.5)


# ------------------------------------------------------------------ the inequality
def true_mean(b, m, x, q, u, noise):
    """E[S(x+ - c+); the model stays in X] with many noise values."""
    f = b.system
    zero = np.zeros((1, 2))
    fx = f.step(x[None], np.atleast_2d(u), noise=zero)[0]
    fc = f.step(m.points[q][None], np.atleast_2d(u), noise=zero)[0]
    y = fc + noise
    cell = m.cell(y)
    on = cell >= 0
    d = fx + noise[on] - m.points[cell[on]]
    return np.sum((d @ m.P) * d) / len(noise)


@pytest.mark.parametrize("P", [np.eye(2), np.array([[1.0, 0.3], [0.3, 2.0]])])
def test_the_inequality_holds_with_fresh_noise(jet, P):
    m = fit(jet, cells=16, P=P)
    rng = np.random.default_rng(3)
    noise = jet.system.law.sample(rng, 40_000)
    slack = []
    for _ in range(150):
        q = rng.integers(m.n_states)
        d = rng.normal(size=2)
        x = m.points[q] + m.epsilon * rng.random() ** 0.5 * d / np.linalg.norm(d)
        if np.any(np.abs(x) > 0.5) or m.value(x, q)[0] >= m.level:
            continue
        for u in m.inputs:
            left = true_mean(jet, m, x, q, u, noise)
            slack += [[k * m.value(x, q)[0] + c - left for k, c in m.rates]]
    slack = np.array(slack)
    assert len(slack) > 150 and slack.min() >= -1e-6
    assert slack.min(0)[8:].max() < 0.01  # and it is not far from equality


def test_the_corners_are_the_worst_states():
    """With an affine system and L_e = 0 the constant is attained up to the noise error."""
    F = np.array([[1.05, 0.1], [-0.1, 0.9]])
    X = Box([-1.0, -1.0], [1.0, 1.0])
    f = DiscreteTimeSystem(lambda x, u, w=None: x @ F.T + 0.02 * u, X, Box([-1.0], [1.0]))
    s = StochasticSystem.from_nominal(f, UniformNoise([-0.05, -0.05], [0.05, 0.05]))
    step = srb.repeatable_step(s, np.random.default_rng(0), 50_001)
    noise = s.law.sample(np.random.default_rng(1), 1000)
    corners = np.array(list(itertools.product((-1, 1), repeat=2)))
    gaps = []
    for n in (10, 30, 90):
        m = srb.fit_random_model(
            step,
            X,
            [[0.0]],
            10,
            0.4,
            5,
            A=F,
            L_e=0.0,
            samples=n,
            noise_samples=50_000,
            kappas=(1.1,),
        )
        states = (np.stack(np.meshgrid(*[np.arange(n)] * 2), -1).reshape(-1, 2) + 0.5) * 2 / n - 1
        worst = -np.inf
        for q, c in itertools.product(range(m.n_states), corners * 0.999 / n):
            x = states + c
            x = x[np.linalg.norm(x - m.points[q], axis=1) < 0.4]
            cell = m.cell(m.points[q] @ F.T + noise)
            on = cell >= 0
            d = (x @ F.T)[:, None] + noise[on] - m.points[cell[on]]
            left = np.sum(d * d, (1, 2)) / len(noise)
            worst = max(worst, np.max(left - 1.1 * m.value(x, q)))
        gaps.append(m.rates[0][1] - worst)
    assert min(gaps) > -2e-3 and gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.01


def test_the_shape_of_the_function_matters():
    """Runs of a sheared system first move apart in the usual norm, though it is stable."""
    F = np.array([[0.7, 1.0], [0.0, 0.7]])
    X = Box([-1.0, -1.0], [1.0, 1.0])
    f = DiscreteTimeSystem(lambda x, u, w=None: x @ F.T, X, Box([], []))
    s = StochasticSystem.from_nominal(f, GaussianNoise(0.0, std=[0.05, 0.05]))
    got = {}
    for name, P in (("round", np.eye(2)), ("fitted", None)):
        step = srb.repeatable_step(s, np.random.default_rng(0), 20_001)
        m = srb.fit_random_model(step, X, np.zeros((1, 0)), 40, 0.8, 20, A=F, L_e=0.0, P=P)
        got[name] = float(m.gap(m.worst_start(), 20))
        assert np.linalg.eigvalsh(m.P)[0] == pytest.approx(1)
    assert got["round"] == 1 and got["fitted"] < 0.25


# ------------------------------------------------------------------ the finite model
def test_the_intervals_hold_the_true_probabilities(jet, model):
    m, T = model, model.transitions
    K, J = m.n_states, len(m.inputs)
    h = 0.5 / 30
    rng = np.random.default_rng(0)
    ptr, idx, lo, hi = T.table()
    for pair in rng.integers(K * J, size=200):
        q, p = divmod(int(pair), J)
        mean = jet.system.step(m.points[q][None], m.inputs[p][None], noise=np.zeros((1, 2)))
        true = jet.system.law.box_probability(m.points - h, m.points + h, mean, np.ones((1, 2)))[0]
        row = slice(ptr[pair], ptr[pair + 1])
        cells, a, b = idx[row], lo[row], hi[row]
        assert cells[-1] == K and a[-1] == 0
        assert np.all(a[:-1] <= true[cells[:-1]] + 1e-12)
        assert np.all(b[:-1] >= true[cells[:-1]] - 1e-12)
        assert 1 - true[cells[:-1]].sum() <= b[-1]  # leaving X, and cells no sample came near


def test_the_confidence_holds_over_many_data_sets():
    """One axis, few samples, beta = 0.3: at most that share of the data sets may be wrong."""
    X = Box([0.0], [1.0])
    f = DiscreteTimeSystem(lambda x, u, w=None: 0.5 * x + 0.25, X, Box([], []))
    s = StochasticSystem.from_nominal(f, GaussianNoise(0.0, std=[0.1]))
    edges = np.linspace(0, 1, 7)
    wrong = 0
    for seed in range(60):
        step = srb.repeatable_step(s, np.random.default_rng(seed), 201)
        m = srb.fit_random_model(
            step, X, np.zeros((1, 0)), 6, 0.3, 3, A=[[0.5]], L_e=0.0, noise_samples=200, beta=0.3
        )
        ptr, idx, low, high = m.transitions.table()
        for q in range(6):
            true = s.law.box_probability(
                edges[:-1, None], edges[1:, None], 0.5 * m.points[q : q + 1] + 0.25, [[1.0]]
            )[0]
            r = slice(ptr[q], ptr[q + 1] - 1)
            c = idx[r]
            if np.any(true[c] < low[r]) or np.any(true[c] > high[r]):
                wrong += 1
                break
    assert wrong <= 0.3 * 60


# ------------------------------------------------------------------ control
def test_the_controller_keeps_its_promise(jet, model):
    c = model.control(jet.sets["X"], 5)
    x0 = np.array([-0.2, 0.2])
    p = c.probability(x0)[0]
    assert 0.85 < p < 1
    g = c.guarantee(x0)
    assert g.claim.probability == p and g.status == "new_unproven" and g.confidence == 0.99
    rng = np.random.default_rng(2)
    twin = srb.repeatable_step(jet.system, np.random.default_rng(7), 1)
    good, gaps = 0, []
    for _ in range(200):
        X, U, C = c.run(x0, lambda x, u: jet.system.sample_step(rng, x, u[None]), twin)
        assert len(X) == len(C) == len(U) + 1
        good += len(X) == 6 and np.all(np.abs(X) <= 0.5)
        gaps.append(np.linalg.norm(X[C >= 0] - model.points[C[C >= 0]], axis=1).max())
    assert good >= p * 200 and np.mean(np.array(gaps) >= model.epsilon) <= model.gap(0.0, 5)


def test_the_followed_model_has_the_law_of_the_model(jet, model):
    """The next cell computed from the measured state and two simulator runs is the one that the
    model takes on the same noise."""
    c = model.control(jet.sets["X"], 5)
    rng = np.random.default_rng(4)
    twin = srb.repeatable_step(jet.system, np.random.default_rng(8), 3)
    for _ in range(100):
        q = int(rng.integers(model.n_states))
        x, u = rng.uniform(-0.5, 0.5, 2), model.inputs[rng.integers(2)]
        s = jet.system.law.sample(rng, 1)
        x_next = jet.system.step(x[None], u[None], noise=s)[0]
        y = jet.system.step(model.points[q][None], u[None], noise=s)
        assert c.next_cell(x_next, x, q, u, twin, z=2) == model.cell(y)[0]


def test_reaching_a_set(jet, model):
    # nothing moves far in 5 steps: a target around the start, one far away
    X = jet.sets["X"]
    near = model.control(X, 3, target=Box([-0.3, -0.3], [0.3, 0.3]))
    far = model.control(X, 3, target=Box([0.0, 0.0], [0.45, 0.45]))
    assert near.probability([0.0, 0.0])[0] > 0.9 and near.result.policy[0, -1] == -1
    assert far.probability([-0.25, -0.25])[0] == 0
    assert near.probability([0.9, 0.0])[0] == 0  # outside X
    with pytest.raises(ValueError, match="safe set"):
        model.control(Box([-1, -1], [1, 1]), 3)


def test_a_gap_wider_than_the_room_proves_nothing(jet):
    """The source's gap 0.7: no cell keeps that distance from the border of X."""
    m = fit(jet, cells=16, epsilon=0.7)
    assert m.gap(0.0, 5) < 0.1  # the gap itself is easy to bound
    assert np.all(m.control(jet.sets["X"], 5).probability(m.points) == 0)


def test_records(jet, model):
    a = model.as_abstraction(jet.system, 5)
    assert a.relation.kind == "stochastic_simulation_function"
    assert a.relation.precision.epsilon == 0.2
    assert a.relation.precision.delta == model.gap(model.worst_start(), 5)
    distance = core.relation_distance(a, 5)  # the bound is for the whole run, up to step 5
    assert distance.claim.value == a.relation.precision.delta and distance.conditional()
    with pytest.raises(ValueError, match="proven for 5 steps"):
        core.relation_distance(a, 6)
    noise = np.array([[0.02, -0.01]])
    x, u = np.array([[0.11, 0.2]]), np.array([[0.5]])
    y = a.abstract.step(x, u, noise=noise)
    c = model.points[model.cell(x)]
    assert np.allclose(y, model.points[model.cell(jet.system.step(c, u, noise=noise))])
    w = a.relation.witness
    assert w.contains(x[0], c[0]) and not w.contains(x[0], x[0] + 0.1)
    with pytest.raises(ValueError, match="nothing"):
        model.as_abstraction(jet.system, 10_000)


# ------------------------------------------------------------------ refusals
def test_refusals(jet):
    with pytest.raises(ValueError, match="contradict"):
        fit(jet, cells=8, L_e=1e-4)
    with pytest.raises(ValueError, match="contradict"):
        fit(jet, cells=8, A=None, L_e=0.5)
    for kw in (
        {"epsilon": 0}, {"epsilon": np.nan}, {"steps": 0}, {"beta": 0}, {"L_e": np.inf},
        {"noise_samples": 1}, {"P": np.eye(3)}, {"P": -np.eye(2)},
        {"P": np.array([[1, 0.1], [0, 1]])}, {"kappas": ()}, {"kappas": (-1,)},
        {"A": np.eye(3)}, {"inputs": np.zeros(3)}, {"inputs": np.zeros((0, 1))},
    ):  # fmt: skip
        with pytest.raises(ValueError):
            fit(jet, cells=8, **kw)


def test_noise_that_is_not_added_is_refused():
    X = Box([-1.0], [1.0])
    f = DiscreteTimeSystem(lambda x, u, w=None: 0.5 * x, X, Box([], []))
    s = StochasticSystem.from_nominal(
        f, GaussianNoise(0.0, std=[0.1]), scale=lambda x, u, w: 0.5 + np.abs(x)
    )
    step = srb.repeatable_step(s, np.random.default_rng(0), 101)
    with pytest.raises(ValueError, match="not added"):
        srb.fit_random_model(step, X, np.zeros((1, 0)), 5, 0.5, 3, L_e=0.5, noise_samples=100)
    nan = lambda x, u, z: np.full_like(x, np.nan)  # noqa: E731
    with pytest.raises(ValueError, match="finite"):
        srb.fit_random_model(nan, X, np.zeros((1, 0)), 5, 0.5, 3, L_e=0.5, noise_samples=100)


# ------------------------------------------------------------------ the source's Sec. 6.2
def test_gaussian_model(jet):
    X = jet.sets["X"]
    c = fit(jet, cells=8, noise_samples=100).points
    U = np.array([[-0.5], [0.5]])
    zero = np.zeros((len(c), 2))
    mean = np.stack([jet.system.step(c, np.tile(u, (len(c), 1)), noise=zero) for u in U], 1)
    M = srb.gaussian_markov_model(mean, np.full_like(mean, 0.01), X, 8)
    law = jet.system.law.box_probability(c - 0.0625, c + 0.0625, mean[:, 0], np.ones((64, 2)))
    for q in (0, 9, 63):
        row = M.row(q * 2)
        assert np.allclose(row[:-1], law[q], atol=1e-12) and row.sum() == pytest.approx(1)
    assert not M.enabled_mask[-1].any()
    with pytest.raises(ValueError):
        srb.gaussian_markov_model(mean, 0 * mean, X, 8)
    with pytest.raises(ValueError):
        srb.gaussian_markov_model(mean, mean * 0 + 1, X, 7)


# ------------------------------------------------------------------ found by the reviews
def scalar_system(noise, f=lambda x, u, w=None: 0.5 * x, **kw):
    X = Box([-1.0], [1.0])
    return StochasticSystem.from_nominal(DiscreteTimeSystem(f, X, Box([], []), **kw), noise)


def fit_scalar(system, cells=20, epsilon=0.3, steps=5, **kw):
    step = srb.repeatable_step(system, np.random.default_rng(0), 2001)
    kw = {"A": [[0.5]], "L_e": 0.0, "noise_samples": 2000, **kw}
    return srb.fit_random_model(
        step, system.state_space, np.zeros((1, 0)), cells, epsilon, steps, **kw
    )


def test_systems_outside_the_method_are_refused():
    g = GaussianNoise(0.0, std=[0.05])
    disturbed = scalar_system(g, lambda x, u, w: 0.5 * x + w, disturbance=Box([-0.3], [0.3]))
    records = scalar_system(SampledNoise(np.random.default_rng(0).normal(size=(20, 1))))
    noisy_sensor = scalar_system(g, measurement_noise=Box([-0.1], [0.1]))
    for system, error in (
        (disturbed, ValueError),
        (records, TypeError),
        (noisy_sensor, ValueError),
    ):
        with pytest.raises(error):
            srb.repeatable_step(system, np.random.default_rng(0), 10)
    clipped = StochasticSystem.from_nominal(
        DiscreteTimeSystem(lambda x, u, w=None: 0.5 * x, Box([-1.0], [1.0]), Box([], [])),
        g,
        clip_to=Box([-1.0], [1.0]),
    )
    with pytest.raises(ValueError, match="clipped"):
        srb.repeatable_step(clipped, np.random.default_rng(0), 10)
    m = fit_scalar(scalar_system(g))
    scaled = scalar_system(g, output_map=lambda x: 10 * x, output_space=Box([-10.0], [10.0]))
    with pytest.raises(ValueError, match="output"):
        m.as_abstraction(scaled, 3)
    with pytest.raises(ValueError):
        m.as_abstraction(disturbed, 3)


def test_noise_values_on_the_borders_are_refused():
    """Next states that lie on a border between cells: rounding would decide the cell."""

    def step(x, u, z):
        s = np.random.default_rng(5).choice([-0.05, 0.05], 201)
        return 1.0 * x + s[np.broadcast_to(z, len(x)), None]

    X = Box([-1.0], [1.0])
    with pytest.raises(ValueError, match="border"):
        srb.fit_random_model(
            step, X, np.zeros((1, 0)), 20, 0.3, 3, A=[[1.0]], L_e=0.0, noise_samples=200
        )


@pytest.mark.parametrize("cells", [8, 16, 20])
def test_borders_outside_the_set_do_no_harm(cells):
    """Atoms that land one cell width below X, on axis 0, and on a border of axis 1."""

    def step(x, u, z):
        up = np.random.default_rng(5).random(201)[np.broadcast_to(z, len(x))] < 0.5
        y = np.full((len(x), 2), 0.03)
        y[~up] = [-1 - 2 / cells, 0.0]
        return y

    X = Box([-1.0, -1.0], [1.0, 1.0])
    m = srb.fit_random_model(step, X, np.zeros((1, 0)), cells, 0.9, 1, L_e=0.0, noise_samples=200)
    assert m.transitions.table()[3].max() > 0.4


@pytest.mark.parametrize(
    "model", [dict(A=np.array([[0.0, 0.6], [0.0, 0.0]]), L_e=0.0), dict(L_e=0.6)]
)
def test_large_terms_that_cancel_count_as_rounding(model):
    """x1+ = 0.6 (x2 - V - 0.5) + (0 or 0.1) lies on a border, up to the rounding of 0.6 V."""
    V = 1e6
    atoms = (np.random.default_rng(5).random(201) < 0.5) * 0.1

    def step(x, u, z):
        up = atoms[np.broadcast_to(z, len(x))]
        return np.stack([0.6 * (x[:, 1] - (V + 0.5)) + up, np.full(len(x), V + 0.5)], 1)

    X = Box([-1.0, V], [1.0, V + 1])
    with pytest.raises(ValueError, match="border between cells"):
        srb.fit_random_model(step, X, np.zeros((1, 0)), (5, 3), 0.9, 1, noise_samples=200, **model)


@pytest.mark.parametrize("size", [1e17, 1e155])
def test_rounding_as_large_as_a_cell_is_refused(size):
    """1e155: the square of the largest state is no float."""
    X = Box([-1.0, size], [1.0, size * (1 + 1e-6)])
    A = np.array([[0.0, 1.0], [0.0, 0.0]])

    def step(x, u, z):
        return np.stack([x[:, 1] - size + 0.5 * (z > 100), np.full(len(x), size * (1 + 5e-7))], 1)

    with pytest.raises(ValueError, match="rounding is as large as a cell"):
        srb.fit_random_model(
            step, X, np.zeros((1, 0)), (2, 1), 0.9, 1, A=A, L_e=0.0, noise_samples=200
        )


def test_no_inputs_and_many_steps():
    s = scalar_system(GaussianNoise(0.0, std=[0.05]))
    m = fit_scalar(s, steps=5000)  # 1.5**5000 is no float
    assert 0 < m.gap(0.0, 5000) <= 1
    a = m.as_abstraction(s, 5)
    assert a.abstract.n_u == 0


def test_the_kept_shape_has_the_least_bound():
    F = np.array([[0.5, 0.4], [0.0, 0.5]])
    X = Box([-1.0, -1.0], [1.0, 1.0])
    f = DiscreteTimeSystem(lambda x, u, w=None: x @ F.T, X, Box([], []))
    s = StochasticSystem.from_nominal(f, GaussianNoise(0.0, std=[0.05, 0.05]))
    step = srb.repeatable_step(s, np.random.default_rng(0), 5001)

    def gap(P):
        m = srb.fit_random_model(
            step, X, np.zeros((1, 0)), 20, 0.5, 20, A=F, L_e=0.0, noise_samples=5000, P=P
        )
        return float(m.gap(m.worst_start(), 20))

    assert gap(None) <= min(gap(P) for P in srb._shapes(F)) + 1e-12
