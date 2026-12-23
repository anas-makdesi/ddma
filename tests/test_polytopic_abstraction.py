"""Models with clusters of next states and with noise pieces (ddma.methods.polytopic_abstraction;
R-0138)."""

import numpy as np
import pytest
from scipy.optimize import linprog
from scipy.stats import binom

from ddma import RectangularPartition, core
from ddma.methods.polytopic_abstraction import (
    ClusteredTransitions,
    NoisePieces,
    _fractions,
    polytopic_abstraction,
    set_valued_abstraction,
)

try:
    from ddma import _core  # noqa: F401

    BACKENDS = ("numpy", "cpp")
except ImportError:
    BACKENDS = ("numpy",)

Box = core.Box


# ------------------------------------------------------------------ the form of the model
def random_model(rng, n=7, m=2, escape=0.0, start=0):
    """Random bounds around a random distribution per pair, so that every pair admits one."""
    ptr, cptr, cols = [0], [0], [[] for _ in range(6)]
    for _ in range(n * m):
        k = int(rng.integers(2, n - start))
        idx = start + np.sort(rng.choice(n - start, k, replace=False))
        g = rng.dirichlet(np.ones(k)) * (1 - escape * rng.random())
        slack = rng.random((2, k)) * rng.choice([0, 0.3, 1.0], (2, k))
        c = np.sort(rng.integers(0, 3, k))
        c = np.unique(c, return_inverse=True)[1]
        total = np.bincount(c, g)
        s2 = rng.random((2, total.size)) * 0.2
        new = (idx, g * (1 - slack[0]), np.minimum(g + slack[1], 1), c + cptr[-1],
               total * (1 - s2[0]), np.minimum(total + s2[1], 1))  # fmt: skip
        for col, v in zip(cols, new):
            col.append(v)
        ptr.append(ptr[-1] + k)
        cptr.append(cptr[-1] + total.size)
    idx, lo, hi, c, clo, chi = map(np.concatenate, cols)
    return ClusteredTransitions(m, ptr, idx, lo, hi, cptr, c, clo, chi, escape)


def by_program(model, V, pair):
    """The lowest mean from the definition, with a linear program."""
    ptr, idx, lo, hi, cptr, c, clo, chi = model.table()
    n, at = model.n_states, slice(ptr[pair], ptr[pair + 1])
    low, up = np.zeros(n), np.ones(n)
    low[idx[at]], up[idx[at]] = lo[at], hi[at]
    rows, rhs = [], []
    for q in range(cptr[pair], cptr[pair + 1]):
        a = np.zeros(n)
        a[idx[at][c[at] == q]] = 1
        rows += [a, -a]
        rhs += [chi[q], -clo[q]]
    a = np.ones(n)
    a[idx[at]] = 0
    r = linprog(V, [*rows, a], [*rhs, model.escape], np.ones((1, n)), [1],
                bounds=np.stack([low, up], axis=1))  # fmt: skip
    assert r.status == 0
    return r.fun


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("escape", [0.0, 0.15])
def test_lowest_and_highest_mean_match_a_linear_program(backend, escape):
    rng = np.random.default_rng(1)
    for _ in range(12):
        model = random_model(rng, escape=escape)
        V = rng.integers(0, 5, 7) / 4  # with ties
        low, high = (model.mean(V, side, backend=backend) for side in (False, True))
        pairs = np.arange(14)
        np.testing.assert_allclose(low, [by_program(model, V, k) for k in pairs], atol=1e-9)
        np.testing.assert_allclose(high, [-by_program(model, -V, k) for k in pairs], atol=1e-9)
        for side, value in ((False, low), (True, high)):
            ptr, state, prob = model.extreme(V, side, backend=backend)
            for k in pairs:
                at = slice(ptr[k], ptr[k + 1])
                gamma = np.bincount(state[at], prob[at], 7)
                assert model.contains(k, gamma)
                assert gamma @ V == pytest.approx(value[k], abs=1e-12)


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled kernel")
def test_backends_give_the_same_numbers():
    rng = np.random.default_rng(2)
    for escape in (0.0, 0.1):
        model = random_model(rng, 30, 3, escape)
        V = rng.random(30)
        for side in (False, True):
            a, b = (model.extreme(V, side, backend=x) for x in BACKENDS)
            for v, w in zip(a, b):
                np.testing.assert_array_equal(v, w)
            np.testing.assert_array_equal(*(model.mean(V, side, backend=x) for x in BACKENDS))


def test_listed_model_and_intervals():
    rng = np.random.default_rng(3)
    model = random_model(rng, escape=0.1)
    listed = model.listed()
    assert listed.escape == 0
    for _ in range(5):
        V = rng.random(7)
        for side in (False, True):
            np.testing.assert_allclose(model.mean(V, side), listed.mean(V, side), atol=1e-12)
    for m in (model, random_model(rng)):
        tight, looser = m.to_intervals()
        slow, _ = core.StochasticTransitions.to_intervals(m)
        assert looser
        V = rng.random(7)
        for side in (False, True):
            np.testing.assert_allclose(tight.mean(V, side), slow.mean(V, side), atol=1e-9)


def test_confined_and_support_match_programs():
    rng = np.random.default_rng(4)
    for escape in (0.0, 0.2):
        for _ in range(8):
            model = random_model(rng, escape=escape)
            label = rng.integers(0, 2, 7)
            can, ptr, idx = model.confined(label)
            row = 0
            for k in range(14):
                off = (label != label[k // 2]).astype(float)
                assert can[k] == (by_program(model, off, k) < 1e-9)
                if can[k]:
                    assert set(idx[ptr[row] : ptr[row + 1]]) <= set(np.flatnonzero(off == 0))
                    row += 1
            support = model.support()
            for k in range(14):
                reach = {q for q in range(7) if -by_program(model, -np.eye(7)[q], k) > 1e-9}
                assert reach <= set(np.atleast_1d(support.successors(k // 2, k % 2)))


def test_embedded_model():
    rng = np.random.default_rng(5)
    for escape in (0.0, 0.1):
        model = random_model(rng, escape=escape)
        pairs, at = np.array([3, 0, 5]), np.array([2, 11, 40])
        shift = np.array([1, 0, 1])
        big = model.embedded(3, at, pairs, 2, shift)
        V = rng.random(14)
        for i in range(3):
            want = model.mean(V[shift[i] :: 2], pairs=pairs[[i]])
            np.testing.assert_allclose(big.mean(V, pairs=at[[i]]), want, atol=1e-12)


def reach(model, horizon, policy=None):
    target, avoid = np.arange(7) == 0, np.arange(7) == 1
    return model.reach_avoid_probability(target, avoid, horizon, policy)


def stay(model, horizon, policy=None):
    return model.safety_probability(np.arange(7) != 1, horizon, policy)


@pytest.mark.parametrize("solve", [reach, stay])
def test_goals_without_a_time_limit(solve):
    """The model with two extra states against the model written out in full."""
    rng = np.random.default_rng(6)
    for start in (0, 0, 2, 2):
        model = random_model(rng, escape=0.05, start=start)
        short, full = solve(model, None), solve(model.listed(), None)
        assert np.all(short.lower <= full.limit + 1e-9)
        assert np.all(short.upper >= full.lower - 1e-9)
        if start == 2:  # the goal and the failure lie outside every row: nothing is lost
            assert np.all(short.lower >= full.lower - 1e-6)
            if solve is reach:  # for staying, escaping mass counts as safe for ever: looser
                assert np.all(short.upper <= full.upper + 1e-6)
        fixed = solve(model, None, short.policy)
        assert np.all(fixed.lower >= short.lower - 1e-6)
        assert short.policy.shape == short.lower.shape == (7,)


def test_refusals_of_the_form():
    def make(lower=0.0, upper=1.0, c_lower=0.0, c_upper=1.0, cluster=(0, 0), escape=0.0):
        full = [np.broadcast_to(v, 2).astype(float) for v in (lower, upper)]
        c = np.array(cluster)
        return ClusteredTransitions(
            1, [0, 2, 2], [0, 1], *full, [0, 1, 1], c, [c_lower], [c_upper], escape
        )

    model = make()
    assert model.enabled_mask.ravel().tolist() == [True, False]
    for bad in (dict(lower=0.6), dict(upper=0.4), dict(c_upper=0.9), dict(lower=0.5, upper=0.4),
                dict(cluster=(0, 1)), dict(escape=1.5), dict(c_lower=0.9, upper=0.4)):  # fmt: skip
        with pytest.raises(ValueError):
            make(**bad)
    with pytest.raises(ValueError):  # the row holds every state, so there is nowhere to escape to
        make(c_upper=0.9, escape=0.1)
    # with a third state there is
    more = ClusteredTransitions(1, [0, 2, 2, 2], [0, 1], [0, 0], [1, 1], [0, 1, 1, 1], [0, 0],
                                [0.0], [0.9], 0.1)  # fmt: skip
    assert more.mean([1.0, 1.0, 5.0], pairs=[0])[0] == pytest.approx(1.4)


def test_limit_without_a_time_limit_covers_mass_that_comes_back():
    # state 0 reaches the target 1 with probability 0.9 or more; the rest can go to state 2, from
    # where the target is reached surely
    model = ClusteredTransitions(1, [0, 1, 2, 3], [1, 1, 1], [0.9, 1, 1], [1, 1, 1], [0, 1, 2, 3],
                                 [0, 1, 2], [0.9, 1, 1], [1, 1, 1], 0.1)  # fmt: skip
    r = model.reach_avoid_probability([False, True, False], None, None)
    most = model.reach_avoid_probability([False, True, False], None, 100).lower
    assert most[0] == pytest.approx(1.0)
    assert np.all(r.limit >= most - 1e-9) and r.lower[0] == pytest.approx(0.9)
    # a row that holds every state has nowhere to escape to
    ptr, idx = [0, 3, 4, 5], [0, 1, 2, 1, 2]
    low, up = [0, 0.4, 0, 1, 1], [0.4, 1, 0.2, 1, 1]
    full = ClusteredTransitions(1, ptr, idx, low, up, ptr, np.arange(5), low, up, 0.1)
    target, avoid = [False, True, False], [False, False, True]
    short = full.reach_avoid_probability(target, avoid, None)
    long = full.reach_avoid_probability(target, avoid, 2000)
    np.testing.assert_allclose(short.lower, long.lower, atol=1e-6)


# ------------------------------------------------------------------ pieces of the noise
def test_pieces_of_a_known_law():
    law = core.GaussianNoise(0.0, std=[0.1, 0.2])
    p = NoisePieces.from_law(law, Box([-0.2, -0.4], [0.2, 0.4]), [4, 6])
    assert p.weight.size == 24
    assert p.weight.sum() + p.rest == 1.0
    assert p.rest == pytest.approx(1 - 0.9544997**2, abs=1e-6)
    cut = core.GaussianNoise(0.0, std=[0.1], support=Box([-0.3], [0.3]))
    p = NoisePieces.from_law(cut, Box([-0.3], [0.3]), 7)
    assert p.rest == 0 and p.weight.sum() == 1.0
    with pytest.raises(ValueError):
        NoisePieces.from_law(law, Box([-1], [1]), 3)


def test_pieces_of_samples():
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, (500, 2))
    p = NoisePieces.from_samples(w, 5, centre=[0.5, 0], scale=[1, 2])
    assert p.learned and p.n_samples == 500 and p.weight.sum() == 500
    assert np.all((w >= p.region.lo) & (w <= p.region.hi))
    np.testing.assert_allclose((p.region.lo + p.region.hi) / 2, [0.5, 0], atol=1e-12)
    held = np.all((w[:, None] >= p.lo) & (w[:, None] <= p.hi), axis=2)
    np.testing.assert_array_equal(held.sum(axis=0), p.weight)
    known = NoisePieces.from_samples(w, 5, support=Box([-9, -9], [9, 9]))
    assert not known.learned
    with pytest.raises(ValueError):
        NoisePieces.from_samples(w, 5, support=Box([-1, -1], [1, 1]))
    one = NoisePieces.from_samples(np.full((3, 1), 2.0), 4, centre=2.0)
    assert one.weight.tolist() == [3.0]


@pytest.mark.parametrize("bounds", ["clopper-pearson", "hoeffding"])
def test_fractions_hold_with_the_stated_confidence(bounds):
    n, k = 60, np.arange(61)
    for beta in (0.1, 0.01):
        lo, hi = _fractions(k.astype(float), n, beta, bounds)
        for p in np.linspace(0, 1, 41):
            weight = binom.pmf(k, n, p)
            assert weight[(lo > p)].sum() <= beta / 2 + 1e-12
            assert weight[(hi < p)].sum() <= beta / 2 + 1e-12
    # a tiny beta must not be lost in rounding (1 - beta / 2 == 1)
    lo, hi = _fractions(np.array([0.0, 60.0]), n, 1e-18, "clopper-pearson")
    assert hi[0] == pytest.approx(1 - (0.5e-18) ** (1 / 60)) and hi[0] < 0.6
    assert lo[1] == pytest.approx((0.5e-18) ** (1 / 60))


# ------------------------------------------------------------------ the abstractions
STEP = 0.3


def drift():
    """x+ = 0.8 x + 0.3 u + noise * (1 + x1^2) / 4 on [-1, 1]^2: the state scales the noise."""

    def f(x, u, w, s):
        return 0.8 * x + STEP * u + s * (1 + x[:, :1] ** 2) / 4

    law = core.GaussianNoise(0.0, std=[0.3, 0.3], support=Box([-1, -1], [1, 1]))
    U = core.FiniteSet([[0.0, 0.0], [0.5, -0.5]])
    system = core.StochasticSystem(f, Box([-1, -1], [1, 1]), U, noise=law)

    def image(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        square = np.where((x_lo[:, :1] < 0) & (x_hi[:, :1] > 0), 0.0,
                          np.minimum(x_lo[:, :1] ** 2, x_hi[:, :1] ** 2))  # fmt: skip
        s = (1 + square) / 4, (1 + np.maximum(x_lo[:, :1] ** 2, x_hi[:, :1] ** 2)) / 4
        return (0.8 * x_lo + STEP * u_lo + np.minimum(s[0] * w_lo, s[1] * w_lo),
                0.8 * x_hi + STEP * u_hi + np.maximum(s[0] * w_hi, s[1] * w_hi))  # fmt: skip

    return system, image, core.FinitePointPartition(U)


def frequencies(system, X, q, u, rng, n=20000):
    """The simulated law of the next cell from one point of cell ``q``."""
    lo, hi = X.cell_boxes(np.array([q]))
    x = lo + rng.random((1, X.ndim)) * (hi - lo)
    y = system.step(np.repeat(x, n, axis=0), np.repeat(np.atleast_2d(u), n, axis=0), None,
                    system.law.sample(rng, n))  # fmt: skip
    to = np.full(n, X.n_cells)
    inside = X.contains(y)
    to[inside] = X.index_of(y[inside])
    return np.bincount(to, minlength=X.n_cells + 1) / n


@pytest.mark.parametrize("backend", BACKENDS)
def test_known_law_lies_in_every_model(backend):
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [10, 8])
    pieces = NoisePieces.from_law(system.law, Box([-1, -1], [1, 1]), 6)
    a = polytopic_abstraction(system, X, U, pieces, block=[2, 3], image=image, backend=backend)
    b = set_valued_abstraction(system, X, U, pieces, image=image)
    one = polytopic_abstraction(system, X, U, pieces, block=1, image=image, backend=backend)
    clusters, sets, single = (m.abstract.stochastic_transitions() for m in (a, b, one))
    rng = np.random.default_rng(0)
    for q in (0, 33, 37, 79):
        for p in range(2):
            law = frequencies(system, X, q, U.cell_boxes(np.array([p]))[0], rng)
            for model in (clusters, sets):
                assert model.contains(q * 2 + p, law, 0.02)
    V = rng.random(81)
    low, high = (np.stack([m.mean(V, s) for m in (single, clusters, sets)]) for s in (0, 1))
    assert np.all(np.diff(low, axis=0) >= -1e-12) and np.all(np.diff(high, axis=0) <= 1e-12)
    assert np.max(low[1] - low[0]) > 0.01 and np.max(low[2] - low[1]) > 0.01
    # bounds per cell: the intervals of the set-valued model (R-0138, item 5)
    intervals = sets.to_intervals()[0]
    np.testing.assert_allclose(single.mean(V), intervals.mean(V), atol=1e-12)


@pytest.mark.parametrize("backend", BACKENDS)
def test_sets_of_cells_with_bounds_of_their_own(backend):
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [10, 8])
    pieces = NoisePieces.from_law(system.law, Box([-1, -1], [1, 1]), 6)
    c = X.cell_centers(X.all_indices())
    corner = np.append((c > 0).all(axis=1), False)
    rest = np.append(np.abs(c).max(axis=1) > 0.75, True) & ~corner  # with the outside
    kw = dict(block=2, image=image, backend=backend)
    plain = polytopic_abstraction(system, X, U, pieces, **kw).abstract.stochastic_transitions()
    apart = polytopic_abstraction(
        system, X, U, pieces, apart=(corner, rest), **kw
    ).abstract.stochastic_transitions()
    # the bounds of a set: the weight of the pieces whose whole image, or part of it, lies in it
    lo, hi = X.cell_boxes(np.arange(80))
    for q in (0, 33, 37, 60, 79):
        u = np.repeat(U.cell_boxes(np.array([1]))[0], len(pieces.lo), axis=0)
        box = [np.repeat(v[None, q], len(pieces.lo), axis=0) for v in (lo, hi)]
        a, b = image(*box, u, u, pieces.lo, pieces.hi)
        meets = np.zeros((len(a), 81), bool)
        for i in range(len(a)):
            meets[i, :80] = ((a[i] < hi) & (b[i] >= lo)).all(axis=1)
            meets[i, 80] = (a[i] < -1).any() or (b[i] > 1).any()
        for cells in (corner, rest):
            V = cells.astype(float)
            sure = pieces.weight[~(meets & ~cells).any(axis=1)].sum()
            may = pieces.weight[(meets & cells).any(axis=1)].sum()
            pair = [q * 2 + 1]
            assert apart.mean(V, pairs=pair)[0] == pytest.approx(sure, abs=1e-12)
            assert apart.mean(V, True, pairs=pair)[0] == pytest.approx(may, abs=1e-12)
            assert plain.mean(V, pairs=pair)[0] <= sure + 1e-12
    assert plain.mean(corner.astype(float)).sum() < apart.mean(corner.astype(float)).sum() - 0.5


@pytest.mark.skipif(len(BACKENDS) < 2, reason="needs the compiled kernel")
def test_landing_kernels_agree():
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [9, 8])
    w = system.law.sample(np.random.default_rng(1), 400)
    pieces = NoisePieces.from_samples(w, 7)
    corner = np.arange(72) % 9 < 3
    for periodic, block, apart in (((), 2, ()), ((1,), [2, 4], ()), ((1,), 1, (corner, ~corner))):
        got = [
            polytopic_abstraction(
                system, X, U, pieces, block=block, image=image, alpha=0.01, backend=backend,
                apart=apart,
                periodic=periodic, chunk=chunk,
            ).abstract.stochastic_transitions().table()
            for backend, chunk in (("numpy", 10**7), ("cpp", 10**7), ("cpp", 3000))
        ]  # fmt: skip
        for other in got[1:]:
            for v, w_ in zip(got[0], other):
                np.testing.assert_array_equal(v, w_)


@pytest.mark.parametrize("support", [None, Box([-1, -1], [1, 1])])
@pytest.mark.parametrize("bounds", ["clopper-pearson", "hoeffding"])
def test_measured_noise(support, bounds):
    """The true law lies in the model (alpha is tiny, so a miss would be a bug)."""
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [8, 8])
    exact = NoisePieces.from_law(system.law, Box([-1, -1], [1, 1]), 40)
    truth = set_valued_abstraction(system, X, U, exact, image=image)
    N = 3000
    pieces = NoisePieces.from_samples(system.law.sample(np.random.default_rng(2), N), 12,
                                      support=support)  # fmt: skip
    a = polytopic_abstraction(system, X, U, pieces, alpha=1e-6, bounds=bounds, image=image)
    model = a.abstract.stochastic_transitions()
    if support is None:
        assert model.escape == pytest.approx(1 - (0.5e-6) ** (1 / N))
    else:
        assert model.escape == 0
    assert a.guarantees[0].confidence == 1 - 1e-6
    rng = np.random.default_rng(3)
    for q in (0, 20, 36, 63):
        assert model.contains(q * 2, frequencies(system, X, q, [0, 0], rng), 0.02)
    # safety for 10 steps: the measured model encloses the nearly exact one
    square = Box([-0.75, -0.75], [0.75, 0.75])
    rough, fine = (core.probability_bounds(m, 5, safe=square) for m in (a, truth))
    assert np.all(rough.lower <= fine.upper + 1e-9) and np.all(rough.upper >= fine.lower - 1e-9)
    assert rough.lower.max() > (0.5 if bounds == "clopper-pearson" else 0.15)


def test_default_image_for_added_noise():
    nominal = core.LinearSystem([[0.5]], [[1.0]], Box([-1], [1]), core.FiniteSet([[0.1]]))
    law = core.GaussianNoise(0.0, std=[0.1], support=Box([-0.3], [0.3]))
    system = core.StochasticSystem.from_nominal(nominal, law, scale=[2.0])
    X, U = RectangularPartition.uniform([-1], [1], [20]), core.FinitePointPartition([[0.1]])
    pieces = NoisePieces.from_law(law, Box([-0.3], [0.3]), 30)
    a = set_valued_abstraction(system, X, U, pieces)
    r = core.probability_bounds(a, 5, safe=Box([-0.6], [0.6]))
    exact = core.probability_bounds(core.interval_abstraction(system, X, U), 5,
                                    safe=Box([-0.6], [0.6]))  # fmt: skip
    assert np.all(r.lower <= exact.upper + 1e-9) and np.all(exact.lower <= r.upper + 1e-9)
    assert not core.check_relation(a, rng=np.random.default_rng(0)).refuted


def test_periodic_coordinate():
    """An angle that turns: the model on [0, 1) with wrapping equals the shifted one."""

    def f(x, u, w, s):
        return np.mod(x + u + s, 1.0)

    law = core.UniformNoise(Box([-0.1], [0.1]))
    U = core.FinitePointPartition([[0.13]])
    system = core.StochasticSystem(f, Box([0], [1]), core.FiniteSet([[0.13]]), noise=law)

    def image(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        return x_lo + u_lo + w_lo, x_hi + u_hi + w_hi

    X = RectangularPartition.uniform([0], [1], [10])
    pieces = NoisePieces.from_law(law, Box([-0.1], [0.1]), 8)
    for make in (set_valued_abstraction, polytopic_abstraction):
        model = make(
            system, X, U, pieces, image=image, periodic=[0]
        ).abstract.stochastic_transitions()
        V = np.append(np.arange(10.0), 99.0)
        for q in range(10):
            turned = np.append(np.roll(V[:10], -q), 99.0)
            assert model.mean(V, pairs=[q])[0] == pytest.approx(
                model.mean(turned, pairs=[0])[0]
            ) or (make is polytopic_abstraction and q % 2)
        assert model.mean(V, True)[:10].max() < 10  # nothing leaves the circle
    # blocks of 3 do not divide the circle: the last one is smaller
    assert np.diff(polytopic_abstraction(
        system, X, U, pieces, image=image, periodic=[0], block=3
    ).abstract.stochastic_transitions().table()[4]).max() == 3  # fmt: skip
    with pytest.raises(ValueError):
        wide = NoisePieces.from_law(core.UniformNoise(Box([-1], [1])), Box([-1], [1]), 4)
        set_valued_abstraction(system, X, U, wide, image=image, periodic=[0])


def test_mass_outside_the_pieces_can_land_anywhere():
    nominal = core.LinearSystem([[0.5]], [[1.0]], Box([-1], [1]), core.FiniteSet([[0.0]]))
    law = core.GaussianNoise(0.0, std=[0.1])
    system = core.StochasticSystem.from_nominal(nominal, law)
    X, U = RectangularPartition.uniform([-1], [1], [10]), core.FinitePointPartition([[0.0]])
    pieces = NoisePieces.from_law(law, Box([-0.2], [0.2]), 10)
    V = np.append(np.ones(10), 0.0)
    for make in (set_valued_abstraction, polytopic_abstraction):
        model = make(system, X, U, pieces).abstract.stochastic_transitions()
        assert model.mean(V, pairs=[5])[0] == pytest.approx(1 - pieces.rest)


def test_refusals():
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [4, 4])
    law = NoisePieces.from_law(system.law, Box([-1, -1], [1, 1]), 3)
    w = system.law.sample(np.random.default_rng(0), 50)
    learned = NoisePieces.from_samples(w, 3)
    known = NoisePieces.from_samples(w, 3, support=Box([-1, -1], [1, 1]))
    for pieces, more in ((law, dict(alpha=0.1)), (learned, {}),
                         (known, dict(alpha=0.1, escape=0.1)),
                         (learned, dict(alpha=0.1, escape=1e-6)), (law, dict(block=0)),
                         (law, dict(bounds="none")), (law, dict(periodic=[2]))):  # fmt: skip
        with pytest.raises(ValueError):
            polytopic_abstraction(system, X, U, pieces, image=image, **more)
    with pytest.raises(ValueError):
        set_valued_abstraction(system, X, U, learned, image=image)
    with pytest.raises(TypeError):
        polytopic_abstraction(system, X, U, law)  # no image
    with pytest.raises(ValueError):
        polytopic_abstraction(system, X, U, law, image=lambda *a: (a[1], a[0]))


def test_pieces_must_come_from_the_law_of_the_system():
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [4, 4])
    cut = core.GaussianNoise(0.0, std=[0.3, 0.3], support=Box([-0.2, -0.2], [0.2, 0.2]))
    pieces = NoisePieces.from_law(cut, cut.support, 3)
    for make in (polytopic_abstraction, set_valued_abstraction):
        with pytest.raises(ValueError, match="another law"):
            make(system, X, U, pieces, image=image)
    same = core.GaussianNoise(0.0, std=[0.3, 0.3], support=Box([-1, -1], [1, 1]))
    polytopic_abstraction(system, X, U, NoisePieces.from_law(same, same.support, 3), image=image)


def test_measured_values_are_part_of_the_law():
    from ddma.methods.wasserstein_abstraction import EmpiricalNoise

    rng = np.random.default_rng(0)
    one, other = (EmpiricalNoise(rng.uniform(c, c + 0.1, (50, 1))) for c in (0, 0.5))
    nominal = core.LinearSystem([[0.5]], [[1.0]], Box([0], [1]), core.FiniteSet([[0.0]]))
    system = core.StochasticSystem.from_nominal(nominal, other)
    X, U = RectangularPartition.uniform([0], [1], [5]), core.FinitePointPartition([[0.0]])
    with pytest.raises(ValueError, match="another law"):
        set_valued_abstraction(system, X, U, NoisePieces.from_law(one, Box([0], [1]), 7))
    set_valued_abstraction(system, X, U, NoisePieces.from_law(other, Box([0], [1]), 7))


def test_huge_images_around_a_circle_are_refused():
    law = core.UniformNoise([0], [1])
    U = core.FinitePointPartition([[0.0]])
    system = core.StochasticSystem(
        lambda x, u, w, s: np.mod(x + s, 1.0), Box([0], [1]), core.FiniteSet([[0.0]]), noise=law
    )
    X, pieces = (
        RectangularPartition.uniform([0], [1], [10]),
        NoisePieces.from_law(law, law.support, 2),
    )
    for lo, hi in ((-1e20, 1e20), (1e300, 1e300), (-5e18, 5e18), (0, 1)):
        for make in (polytopic_abstraction, set_valued_abstraction):
            with pytest.raises(ValueError, match="period"):
                make(system, X, U, pieces, periodic=[0],
                     image=lambda a, *_, lo=lo, hi=hi: (a * 0 + lo, a * 0 + hi))  # fmt: skip


def test_a_circle_far_from_zero_and_equal_laws():
    zero, minus = (core.UniformNoise([z], [0.25]) for z in (0.0, -0.0))
    U, start = core.FinitePointPartition([[0.0]]), 2.0**22
    system = core.StochasticSystem(
        lambda x, u, w, s: start + np.mod(x - start + s, 1.0),
        Box([start], [start + 1]), core.FiniteSet([[0.0]]), noise=zero,
    )  # fmt: skip
    X = RectangularPartition.uniform([start], [start + 1], [8])
    model = set_valued_abstraction(
        system, X, U, NoisePieces.from_law(minus, Box([0], [0.25]), 2), periodic=[0],
        image=lambda a, b, ul, uh, wl, wh: (a + wl, b + wh),
    ).abstract.stochastic_transitions()  # fmt: skip
    assert model.mean(np.r_[np.arange(8.0), 9], True)[0] == pytest.approx(2.5)


def test_noise_without_an_end_on_some_coordinates_only():
    nominal = core.LinearSystem(np.eye(2) / 2, [[0.0], [0.0]], Box([0, 0], [1, 1]),
                                core.FiniteSet([[0.0]]))  # fmt: skip
    law = core.GaussianNoise(0.0, std=[0.1, 0.1])
    system = core.StochasticSystem.from_nominal(nominal, law, scale=[1.0, 0.0])
    w = law.sample(np.random.default_rng(0), 300)
    pieces = NoisePieces.from_samples(w, 5, support=Box([-np.inf] * 2, [np.inf] * 2))
    X = RectangularPartition.uniform([0, 0], [1, 1], [4, 4])
    a = polytopic_abstraction(system, X, core.FinitePointPartition([[0.0]]), pieces, alpha=0.1)
    top = np.append(X.cell_centers(X.all_indices())[:, 1] > 0.5, False).astype(float)
    assert np.all(a.abstract.stochastic_transitions().mean(top, True)[:16] <= 0.51 + top[:16])


def test_region_without_probability():
    with pytest.raises(ValueError, match="no probability"):
        NoisePieces.from_law(core.GaussianNoise(0.0, std=[1.0]), Box([50], [51]), 3)


def test_rounding_is_not_mass_outside_the_pieces():
    law = core.GaussianNoise(0.0, std=[0.01, 0.01])
    for n in (20, 21, 23):
        pieces = NoisePieces.from_law(law, Box([-0.15, -0.15], [0.15, 0.15]), n)
        assert pieces.rest == 0 and pieces.weight.sum() == 1
    assert NoisePieces.from_law(law, Box([-0.05, -0.05], [0.05, 0.05]), 5).rest > 1e-7


def test_support_without_an_end():
    w = np.random.default_rng(0).exponential(0.1, (500, 1))
    pieces = NoisePieces.from_samples(w, 50, support=Box([0], [np.inf]))
    assert len(pieces.weight) > 15 and pieces.region.hi[0] == np.inf
    U = core.FinitePointPartition([[0.1]])
    system = core.StochasticSystem(
        lambda x, u, w, s: np.mod(x + u + s, 1.0), Box([0], [1]), core.FiniteSet([[0.1]]),
        noise=core.UniformNoise([0], [2]),
    )  # fmt: skip
    X = RectangularPartition.uniform([0], [1], [10])
    with pytest.raises(ValueError, match="bounded along the periodic"):
        polytopic_abstraction(
            system, X, U, pieces, alpha=0.1, periodic=[0],
            image=lambda a, b, ul, uh, wl, wh: (a + ul + wl, b + uh + wh),
        )  # fmt: skip


def test_cluster_that_is_reached_in_part():
    """R-0138, item 1: the bound of a cluster has to hold for its reached part alone, so every
    reached part counts as an event of its own."""
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [10, 8])
    N, alpha = 500, 0.1
    w = system.law.sample(np.random.default_rng(0), N)
    apart = np.append(X.cell_centers(X.all_indices())[:, 0] > 0, True)
    model = polytopic_abstraction(
        system, X, U, NoisePieces.from_samples(w, 20), alpha=alpha, image=image, apart=(apart,)
    ).abstract.stochastic_transitions()
    ptr, idx, *_, cptr, cluster, c_lower, _ = model.table()
    pair = 2 * X.ravel_index([8, 4]) if hasattr(X, "ravel_index") else 2 * (8 * 8 + 4)
    at = slice(ptr[pair], ptr[pair + 1])
    own = cluster[at][apart[idx[at]]]
    assert 0 < own.size < apart.sum() and np.all(own == own[0])
    beta = alpha / 2 / (2 * 160 * 81)
    counts = np.arange(N + 1.0)
    assert (
        np.min(np.abs(_fractions(counts, N, beta, "clopper-pearson")[0] - c_lower[own[0]])) < 1e-12
    )
    assert c_lower[own[0]] > 0.3


def test_no_enabled_pair():
    system, image, U = drift()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [4, 4])
    law = NoisePieces.from_law(system.law, Box([-1, -1], [1, 1]), 3)
    for make in (set_valued_abstraction, polytopic_abstraction):
        a = make(system, X, U, law, image=image, enabled=np.zeros((16, 2), bool))
        assert a.abstract.stochastic_transitions().enabled_mask.sum() == 1


def test_upper_bound_of_the_best_controller_can_be_higher_in_the_tighter_model():
    """R-0138, item 5: the example against Thm. 4 of gracia2025beyond."""

    def f(x, u, w, s):
        a = np.where(s < 0.5, 0.5 + 2 * s, np.where(s < 0.9, 1.6 + 4.5 * (s - 0.5), 2.5))
        b = np.where((s >= 0.5) & (s < 0.9), 0.5, 2.5)
        return np.where(u == 0, a, b)

    def image(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        part = np.searchsorted([0.5, 0.9], (w_lo + w_hi) / 2).ravel()
        lo = np.array([[0.5, 1.6, 2.5], [2.5, 0.5, 2.5]])
        hi = np.array([[1.5, 3.4, 2.5], [2.5, 0.5, 2.5]])
        u = u_lo.astype(int).ravel()
        return lo[u, part, None], hi[u, part, None]

    U = core.FiniteSet([[0], [1]])
    noise = core.UniformNoise([0], [1])
    system = core.StochasticSystem(f, Box([0], [4]), U, noise=noise)
    pieces = NoisePieces(
        np.array([[0], [0.5], [0.9]]),
        np.array([[0.5], [0.9], [1]]),
        np.array([0.5, 0.4, 0.1]),
        Box([0], [1]),
    )
    X, inputs = RectangularPartition.uniform([0], [4], [4]), core.FinitePointPartition(U.points)
    target = np.array([1, 1, 0, 0, 0], bool)

    def best(model):
        r = model.reach_avoid_probability(target, None, 1)
        own = model.reach_avoid_probability(target, None, 1, policy=r.policy)
        return [r.lower[2], own.upper[2], r.upper[2]]

    def whole(*args):  # blocks() also asks for the image of all the noise
        w_lo, w_hi = args[4:]
        if np.all(w_hi - w_lo == 1):
            return np.full(w_lo.shape, 0.5), np.full(w_lo.shape, 3.4)
        return image(*args)

    interval = polytopic_abstraction(system, X, inputs, pieces, block=1, image=whole)
    tight = set_valued_abstraction(system, X, inputs, pieces, image=whole)
    a, b = (m.abstract.stochastic_transitions() for m in (interval, tight))
    np.testing.assert_allclose(best(a), [0.4, 0.4, 0.9])
    np.testing.assert_allclose(best(b), [0.5, 0.9, 0.9])
