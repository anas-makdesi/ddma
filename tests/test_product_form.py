"""Product-form random models (ddma.methods.product_form, R-0144)."""

import numpy as np
import pytest
from test_stochastic_synthesis import on_labels

from ddma.core import (
    Box,
    DiscreteTimeSystem,
    GaussianNoise,
    IndependentNoise,
    Normal1D,
    StochasticSystem,
    Uniform1D,
    check_relation,
    interval_abstraction,
    probability_bounds,
)
from ddma.core.finite_model.finite_stochastic import StochasticTransitions
from ddma.core.finite_model.partitions import FinitePointPartition
from ddma.core.finite_model.rectangular import RectangularPartition
from ddma.core.system.noise import coordinate_range
from ddma.methods.product_form import (
    MarginalRows,
    MixtureSystem,
    MixtureTransitions,
    ProductTransitions,
    _grid_states,
    mixture_abstraction,
    product_abstraction,
)
from ddma.synthesis.random_goals import automaton_bounds

SIZES = [(4, 3, 5), (5, 4), (6,), (3, 3, 2, 3)]


def random_rows(rng, R, m, joint=None):
    """Random interval rows, some exact, some with slices that are not listed: impossible
    (``joint`` None), with a bound for each (False), or with one for their sum too (True)."""
    p = rng.dirichlet(np.ones(m) * 0.7, R)
    on = rng.random((R, m)) < 0.75
    on[np.arange(R), p.argmax(axis=1)] = True
    p = p * on / (p * on).sum(axis=1, keepdims=True)
    lo = np.clip(p - 0.2 * rng.random((R, m)), 0, 1) * on
    up = np.clip(p + 0.2 * rng.random((R, m)), 0, 1) * on
    exact = rng.random(R) < 0.2
    lo[exact], up[exact] = p[exact], p[exact]
    r, k = np.nonzero(on)
    rest = None if joint is None else 0.1 * rng.random(R)
    ptr = np.append(0, np.cumsum(on.sum(axis=1)))
    total = 0.15 * rng.random(R) if joint else None
    return MarginalRows(m, ptr, k, lo[r, k], up[r, k], rest, total)


def random_model(seed, joint=None, embed=False):
    rng = np.random.default_rng(seed)
    sizes = SIZES[seed % len(SIZES)]
    n = int(np.prod([s - 1 for s in sizes])) + 1
    pairs = np.sort(rng.choice(2 * n, min(2 * n, 12), replace=False))
    rows = rng.integers(0, 3, (pairs.size, len(sizes)))
    model = ProductTransitions(
        n, 2, [random_rows(rng, 3, m, joint) for m in sizes], pairs, rows,
        _grid_states([s - 1 for s in sizes]), order=rng.permutation(len(sizes)),
    )  # fmt: skip
    if embed:
        at = np.sort(rng.choice(6 * n, pairs.size, replace=False))
        model = model.embedded(3, at, pairs, 2, rng.integers(0, 2, pairs.size))
    return rng, model


def by_linear_programs(model, pair, V, highest):
    """Eq. (15) of the source with a linear program for every distribution of one coordinate."""
    linprog = pytest.importorskip("scipy.optimize").linprog
    e, sign = np.searchsorted(model._at, pair), -1 if highest else 1
    W = V[model._state_of * model._stride + model._shift[e]].reshape(model.sizes)
    for i in range(model.n_dims - 1, -1, -1):
        lo, up, others, total = (v[0] for v in model.marginals[i].dense([model._rows[e, i]]))
        out = np.empty(W.shape[:-1])
        for t in np.ndindex(*out.shape):
            r = linprog(sign * W[t], others[None].astype(float), [min(total, 1.0)],
                        np.ones((1, lo.size)), [1], list(zip(lo, up)))  # fmt: skip
            out[t] = sign * r.fun
        W = out
    return float(W)


CASES = [(s, j, e) for s in range(4) for j in (None, False, True) for e in (False, True)]


@pytest.mark.parametrize("seed, joint, embed", CASES)
def test_mean_and_the_distributions_that_attain_it(seed, joint, embed):
    rng, model = random_model(seed, joint, embed)
    V, pairs = rng.random(model.n_states), np.flatnonzero(model.enabled_mask)
    intervals, looser = model.to_intervals()
    assert looser == (model.n_dims > 1)
    for highest in (False, True):
        mean = model.mean(V, highest)
        np.testing.assert_allclose(mean, model.mean(V, highest, backend="numpy"), atol=1e-13)
        for k in range(3):
            true = by_linear_programs(model, pairs[k], V, highest)
            assert mean[k] == pytest.approx(true, abs=1e-8)
        ptr, idx, prob = model.extreme(V, highest)
        row = np.repeat(np.arange(pairs.size), np.diff(ptr))
        np.testing.assert_allclose(np.bincount(row, prob * V[idx]), mean, atol=1e-12)
        np.testing.assert_allclose(np.bincount(row, prob), 1.0, atol=1e-12)
        gamma = np.zeros(model.n_states)
        np.add.at(gamma, idx[ptr[0] : ptr[1]], prob[ptr[0] : ptr[1]])
        assert model.contains(int(pairs[0]), gamma)
        # the intervals contain the model, so their means are not better (Thm. 4.3, Prop. 6.2)
        other = intervals.mean(V, highest)
        assert np.all(other >= mean - 1e-12 if highest else other <= mean + 1e-12)
        assert intervals.contains(int(pairs[0]), gamma, 1e-9)


@pytest.mark.parametrize("seed, joint, embed", CASES)
def test_intervals_and_certain_moves(seed, joint, embed):
    rng, model = random_model(seed, joint, embed)
    slow, intervals = StochasticTransitions.to_intervals(model)[0], model.to_intervals()[0]
    for V in np.eye(model.n_states)[:: max(1, model.n_states // 8)]:
        for highest in (False, True):
            a, b = slow.mean(V, highest), intervals.mean(V, highest)
            np.testing.assert_allclose(a, b, atol=1e-12)
    # confined(): the same as the highest probability of keeping the label being 1
    label = rng.integers(0, 2, model.n_states)
    pairs = np.flatnonzero(model.enabled_mask)
    can, ptr, idx = model.confined(label)
    for k, pair in enumerate(pairs):
        same = (label == label[pair // model.n_inputs]).astype(float)
        assert can[k] == (model.mean(same, True, [pair])[0] > 1 - 1e-9)
    kept = pairs[can][np.repeat(np.arange(can.sum()), np.diff(ptr))]
    assert np.all(label[kept // model.n_inputs] == label[idx])


def test_many_pairs_are_split_without_changing_the_result(monkeypatch):
    from ddma.methods import product_form

    rng, model = random_model(0)
    V = rng.random(model.n_states)
    whole = model.mean(V)
    model._cache = []
    monkeypatch.setattr(product_form, "_NODES", 30)
    assert len(model._plans(np.flatnonzero(model.enabled_mask))) > 1
    np.testing.assert_array_equal(model.mean(V), whole)


def test_example_of_the_source_and_the_order():
    """Figs. 2 and 6 of mathiesen2025scalable: 2.16 against 2.06."""
    rows = [
        MarginalRows.from_dense([[0.6, 0.2]], [[0.8, 0.4]]),
        MarginalRows.from_dense([[0.4, 0.5]], [[0.5, 0.6]]),
    ]
    V = np.array([1.0, 3.0, 4.0, 2.0])
    model = ProductTransitions(4, 1, rows, [0], [[0, 0]])
    assert model.mean(V)[0] == pytest.approx(2.16)
    assert model.to_intervals()[0].mean(V)[0] == pytest.approx(2.06)
    other = ProductTransitions(4, 1, rows, [0], [[0, 0]], order=[1, 0])
    # both orders bound the product laws, whose lowest mean lies at a corner of the two intervals
    a, b = np.meshgrid(np.linspace(0.6, 0.8, 21), np.linspace(0.4, 0.5, 21))
    law = np.stack([a * b, a * (1 - b), (1 - a) * b, (1 - a) * (1 - b)], axis=-1)
    true = (law @ V).min()
    assert other.mean(V)[0] != pytest.approx(model.mean(V)[0])
    assert max(other.mean(V)[0], model.mean(V)[0]) <= true + 1e-12
    # a product law, and a joint law with these marginals bounds that is no nested one
    assert model.contains(0, law[3, 5])
    assert not model.contains(0, model.to_intervals()[0].extreme(V)[2])


def affine(A, B):
    A, B = np.asarray(A, float), np.asarray(B, float)

    def step(x, u, w=None):
        return x @ A.T + u @ B.T

    def box(x_lo, x_hi, u_lo, u_hi):
        ends = np.stack([x_lo[:, None] * A, x_hi[:, None] * A])
        return ends.min(axis=0).sum(axis=2) + u_lo @ B.T, ends.max(axis=0).sum(axis=2) + u_hi @ B.T

    return step, box


def linear_system(noise, A=((0.8, 0.2), (0.0, 0.7)), **options):
    step, box = affine(A, np.eye(2))
    plane = Box([-np.inf] * 2, [np.inf] * 2)
    return StochasticSystem.from_nominal(
        DiscreteTimeSystem(step, plane, Box([-1, -1], [1, 1])), noise, nominal_box=box, **options
    )


X = RectangularPartition.uniform([-2, -2], [2, 2], [8, 6])
U = FinitePointPartition([[-0.5, 0.0], [0.5, 0.0], [0.0, 0.5]])
POINTS = np.random.default_rng(1).uniform(-2.2, 2.2, (12, 2))


@pytest.mark.parametrize(
    "noise, options",
    [
        (GaussianNoise([0, 0], np.diag([0.3, 0.2]) ** 2), {}),
        (IndependentNoise([Normal1D(0, 0.3), Uniform1D(-0.4, 0.4)]), {}),
        (GaussianNoise([0, 0], np.eye(2) * 0.1), {"clip_to": Box([-2.5, -2], [1.7, 3])}),
        (GaussianNoise([0, 0], np.eye(2)), {
            "scale": lambda x, u, w=None: 0.3 + 0.1 * np.abs(x),
            "scale_box": lambda a, b, c, d: (
                0.3 + 0.1 * np.where((a <= 0) & (b >= 0), 0, np.minimum(abs(a), abs(b))),
                0.3 + 0.1 * np.maximum(abs(a), abs(b)))}),
    ],
)  # fmt: skip
def test_abstraction(noise, options):
    """Its intervals are those of the interval model, its bounds are at least as good, and the
    relation holds at random points."""
    system = linear_system(noise, **options)
    a, b = product_abstraction(system, X, U), interval_abstraction(system, X, U)
    V = np.random.default_rng(0).random(X.n_cells + 1)
    mine, other = a.abstract.model.to_intervals()[0], b.abstract.model
    for highest in (False, True):
        np.testing.assert_allclose(mine.mean(V, highest), other.mean(V, highest), atol=1e-9)
    safe = Box([-2, -2], [2, 2])
    p, q = probability_bounds(a, 5, safe=safe), probability_bounds(b, 5, safe=safe)
    assert np.all(p.lower >= q.lower - 1e-9) and np.all(p.upper <= q.upper + 1e-9)
    assert (p.lower - q.lower).max() > 1e-3
    report = check_relation(a, states=POINTS[:12])
    assert report.n_moves > 0 and not report.refuted
    if not options and isinstance(noise, GaussianNoise):  # a model that is too small is caught
        small = linear_system(GaussianNoise([0, 0], np.eye(2) * 0.04))
        wrong = product_abstraction(small, X, U)
        object.__setattr__(wrong, "concrete", a.concrete)
        assert check_relation(wrong, states=POINTS[:12]).refuted


def one_axis(noise=0.5, box=lambda a, b, c, d: (0.5 * a, 0.5 * b), **options):
    line = Box([-np.inf], [np.inf])
    f = DiscreteTimeSystem(lambda x, u, w=None: 0.5 * x, line, Box([-1], [1]))
    law = GaussianNoise([0], [[noise**2]])
    return StochasticSystem.from_nominal(f, law, nominal_box=box, **options)


@pytest.mark.parametrize("clip", [(0, 1.5), (-1, 1), (-0.5, 0.5), (-2, 2)])
def test_slice_that_ends_where_the_state_is_cut_off(clip):
    """Slices are half-open: the one that ends at the lower end of clip_to is never hit."""
    s = one_axis(clip_to=Box([clip[0]], [clip[1]]))
    grid = RectangularPartition.uniform([-2], [2], [4])
    U1 = FinitePointPartition([[0.0]])
    a, b = product_abstraction(s, grid, U1), interval_abstraction(s, grid, U1)
    for V in np.eye(5):
        mine, other = a.abstract.model, b.abstract.model
        np.testing.assert_allclose(mine.mean(V), other.mean(V), atol=1e-9)
        assert np.all(mine.mean(V, True) <= other.mean(V, True) + 1e-9)
    assert not check_relation(a, states=np.linspace(-1.9, 1.9, 9)[:, None]).refuted


def test_wrong_boxes_of_the_user_are_refused():
    grid, U1 = RectangularPartition.uniform([-2], [2], [4]), FinitePointPartition([[0.0]])
    # one row for all cells is fine
    one = one_axis(box=lambda a, b, c, d: (np.array([[-1.0]]), np.array([[1.0]])))
    a, b = product_abstraction(one, grid, U1), interval_abstraction(one, grid, U1)
    V = np.arange(5.0)
    np.testing.assert_allclose(a.abstract.model.mean(V), b.abstract.model.mean(V), atol=1e-9)
    with pytest.raises(ValueError, match="lo <= hi"):
        product_abstraction(one_axis(box=lambda a, b, c, d: (0.5 * b, 0.5 * a)), grid, U1)
    scale = {"scale": lambda x, u, w=None: 1 + 0 * x}
    for low, high, text in ((-1, 1, "negative"), (2, 1, "lo <= hi")):
        s = one_axis(
            scale_box=lambda a, b, c, d, lo=low, hi=high: (lo + 0 * a, hi + 0 * a), **scale
        )
        with pytest.raises(ValueError, match=text):
            product_abstraction(s, grid, U1)


def test_simulated_runs_respect_the_bounds():
    system = linear_system(GaussianNoise([0, 0], np.eye(2) * 0.16))
    fine = RectangularPartition.uniform([-2, -2], [2, 2], [20, 20])
    result = probability_bounds(product_abstraction(system, fine, U), 5, safe=Box([-2, -2], [2, 2]))
    rng, x0 = np.random.default_rng(3), np.array([0.7, -0.4])
    lower, upper = result.at(x0)[:2]
    runs = [result.controller.closed_loop(x0, rng)[0] for _ in range(1500)]
    stay = np.mean([np.all(np.abs(xs) <= 2) and len(xs) == 6 for xs in runs])
    assert lower - 0.04 <= stay <= upper + 0.04


def test_no_time_limit_and_automata():
    pytest.importorskip("scipy")
    noise = IndependentNoise([Uniform1D(-0.3, 0.3), Uniform1D(-0.3, 0.3)])
    model = product_abstraction(linear_system(noise), X, U).abstract.model
    exact = model.to_intervals()[0]
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    goal = np.append(np.all((lo >= 0) & (hi <= 1.4), axis=1), False)
    safe = np.arange(X.n_cells + 1) < X.n_cells
    for f in (
        lambda m, h: m.reach_avoid_probability(goal, ~safe, h),
        lambda m, h: m.safety_probability(safe, h),
    ):
        ever, long, loose = f(model, None), f(model, 400), f(exact, None)
        assert np.all(ever.lower >= loose.lower - 1e-6)
        assert np.all(ever.upper >= ever.lower - 1e-9)
        np.testing.assert_allclose(ever.lower, long.lower, atol=1e-3)
    assert ever.lower.max() > 0.5


def test_product_with_an_automaton():
    """Again and again in the goal: the bounds enclose those of the interval model."""
    pytest.importorskip("scipy")
    noise = IndependentNoise([Uniform1D(-0.3, 0.3), Uniform1D(-0.3, 0.3)])
    system, goal = linear_system(noise), {"p0": Box([-0.5, -2 / 3], [1, 2 / 3])}
    small = RectangularPartition.uniform([-2, -2], [2, 2], [8, 6])
    again = on_labels("Inf(0)", 1)
    mine = automaton_bounds(product_abstraction(system, small, U), again, goal)
    other = automaton_bounds(interval_abstraction(system, small, U), again, goal)
    assert np.all(mine.lower >= other.lower - 1e-6) and np.all(mine.upper <= other.upper + 1e-6)
    assert mine.lower.max() > 0.5


def test_mixture():
    parts = [
        linear_system(GaussianNoise([0, 0], np.eye(2) * v), A)
        for v, A in ((0.09, ((0.8, 0.2), (0.0, 0.7))), (0.04, ((0.2, 0.8), (0.7, 0.0))))
    ]
    system = MixtureSystem(parts, [0.7, 0.3])
    a = mixture_abstraction(system, X, U)
    assert not check_relation(a, states=POINTS[:8]).refuted
    model, V = a.abstract.model, np.random.default_rng(0).random(X.n_cells + 1)
    inner = [p.mean(V) for p in model.parts]
    np.testing.assert_allclose(model.mean(V), 0.7 * inner[0] + 0.3 * inner[1], atol=1e-12)
    # unknown weights: the worst of the two ends
    loose = mixture_abstraction(system, X, U, weights=([0.6, 0.2], [0.8, 0.4])).abstract.model
    ends = [w * inner[0] + (1 - w) * inner[1] for w in (0.6, 0.8)]
    np.testing.assert_allclose(loose.mean(V), np.minimum(*ends), atol=1e-12)
    ptr, idx, prob = loose.extreme(V)
    row = np.repeat(np.arange(ptr.size - 1), np.diff(ptr))
    np.testing.assert_allclose(np.bincount(row, prob * V[idx]), loose.mean(V), atol=1e-12)
    slow, fast = StochasticTransitions.to_intervals(loose)[0], loose.to_intervals()[0]
    np.testing.assert_allclose(slow.mean(V), fast.mean(V), atol=1e-12)
    label = (np.arange(X.n_cells + 1) % 2).astype(int)
    can = loose.confined(label)[0]
    assert np.all(can <= loose.parts[0].confined(label)[0])
    # simulated next states have the law that landing_probability gives
    rng, x, u = np.random.default_rng(2), np.array([0.5, 0.5]), np.array([0.5, 0.0])
    box = Box([0, 0], [1, 1])
    y = system.sample_step(rng, np.tile(x, (20_000, 1)), np.tile(u, (20_000, 1)))
    p = float(system.landing_probability(x, u, box))
    assert box.contains(y).mean() == pytest.approx(p, abs=0.015)
    assert box.contains(np.atleast_2d(system.sample_step(rng, x, u))).size == 1
    three = [0.7, 0.2, 0.1]  # adds up to 1 - 1e-16: the stored weights differ in the last bit
    mixture_abstraction(MixtureSystem([parts[0]] * 3, three), X, U, weights=(three, three))
    above = [1.0 + 2e-10]
    mixture_abstraction(MixtureSystem(parts[:1], above), X, U, weights=(above, above))
    with pytest.raises(ValueError, match="lie in"):
        mixture_abstraction(system, X, U, weights=([0.7, 0.3], [70, 30]))
    with pytest.raises(ValueError, match="contain the weights"):
        mixture_abstraction(system, X, U, weights=([0.8, 0.1], [0.9, 0.2]))


def test_largest_probability_lies_between_the_ends_of_the_noise_size():
    """R-0144, item 5: eq. (8) of the source tries the sizes 0.1 and 10 and gets 0.04; at 1.47
    the probability of [1, 2] is 0.161."""
    from math import erf, sqrt

    p = [0.5 * (erf(2 / s / sqrt(2)) - erf(1 / s / sqrt(2))) for s in (0.1, 1.471, 10.0)]
    high = coordinate_range(Normal1D(), np.array([1.0]), np.array([2.0]), 0.0, 0.0, 0.1, 10.0)[1][0]
    assert max(p[0], p[2]) < 0.04 < 0.16 < p[1] <= high < 0.1614


def test_wrong_arguments():
    rows = MarginalRows.from_dense([[0.5, 0.5]], [[0.5, 0.5]])
    with pytest.raises(ValueError, match="no distribution"):
        MarginalRows.from_dense([[0.6, 0.6]], [[0.7, 0.7]])
    with pytest.raises(ValueError, match="no distribution"):
        MarginalRows(5, [0, 1], [0], [0.1], [0.5], [0.2], [0.4])
    MarginalRows(5, [0, 1], [0], [0.1], [0.5], [0.2])  # 0.5 + 4 * 0.2 is enough
    with pytest.raises(ValueError, match="permutation"):
        ProductTransitions(4, 1, [rows, rows], [0], [[0, 0]], order=[0, 0])
    with pytest.raises(ValueError, match="row numbers"):
        ProductTransitions(4, 1, [rows, rows], [0], [[0, 1]])
    correlated = linear_system(GaussianNoise([0, 0], [[0.1, 0.05], [0.05, 0.1]]))
    with pytest.raises(TypeError):
        product_abstraction(correlated, X, U)
    one = ProductTransitions(4, 1, [rows, rows], [0], [[0, 0]])
    with pytest.raises(ValueError, match="sum to 1"):
        MixtureTransitions([one, one], [0.1, 0.1], [0.2, 0.2])
