"""Markov chains with an error from the slope of the density (Soudjani and Abate 2013, R-0102)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

import ddma
from ddma import core
from ddma.methods import density_gridding as dg

ROOT = Path(__file__).resolve().parents[1]
S1 = core.Box([-1.0], [1.0])
S2 = core.Box([-1.0, -1.0], [1.0, 1.0])
A2 = np.array([[0.7, 0.2], [-0.3, 0.5]])


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import siads2013_soudjani as module
    finally:
        sys.path.pop(0)
    return module


def linear(A, std, box, mean=0.0):
    A = np.atleast_2d(A)
    nominal = core.LinearSystem(A, np.zeros((len(A), 0)), box, core.Box([], []))
    noise = core.GaussianNoise(mean, std=np.broadcast_to(std, (len(A),)))
    return dg.GaussianSlopes(core.StochasticSystem.from_nominal(nominal, noise), A)


def growing_noise():
    """x+ = 0.8 x + (0.4 + 0.2 x^2) (0.1 + noise): noise size with both signs of slope, a mean of
    the noise that moves with it."""
    nominal = core.DiscreteTimeSystem(lambda x, u, w: 0.8 * x, S1, core.Box([], []))

    def sq(lo, hi):
        a = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(abs(lo), abs(hi)))
        return a**2, np.maximum(abs(lo), abs(hi)) ** 2

    system = core.StochasticSystem.from_nominal(
        nominal, core.GaussianNoise(0.1, std=[1.0]), scale=lambda x, u, w: 0.4 + 0.2 * x**2,
        nominal_box=lambda a, b, u, v: (0.8 * a, 0.8 * b),
        scale_box=lambda a, b, u, v: tuple(0.4 + 0.2 * q for q in sq(a, b)),
    )  # fmt: skip
    return dg.GaussianSlopes(
        system, [[0.8]], lambda lo, hi: (0.4 * lo[:, :, None], 0.4 * hi[:, :, None])
    )


def density(slopes, z, x):
    """t(z | x) from the definition, rows of z and x."""
    form = slopes.system.noise_form
    empty = np.zeros((len(x), 0))
    s = form.scale_at(x, empty, empty)
    m = form.nominal(x, empty, empty) + s * slopes._m0
    s = s * slopes._s0
    return np.prod(np.exp(-0.5 * ((z - m) / s) ** 2) / (s * np.sqrt(2 * np.pi)), axis=1)


def test_one_coordinate_maxima_are_exact():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a1, s1 = rng.uniform(0, 3) * rng.integers(0, 2), rng.uniform(0.2, 2)
        a2, s2 = a1 + rng.uniform(0.01, 3), s1 + rng.uniform(0, 2) * rng.integers(0, 2)
        a = np.linspace(a1, a2, 300)[:, None]
        s = np.linspace(s1, s2, 300)[None]
        p = np.exp(-0.5 * (a / s) ** 2) / (s * np.sqrt(2 * np.pi))
        args = [np.array([v]) for v in (a1, a2, s1, s2)]
        low, high = dg._density_range(*args)
        for got, true in (
            (high[0], p.max()),
            (-low[0], -p.min()),
            (dg._mean_slope(*args)[0], (a / s**2 * p).max()),
            (dg._size_slope(*args)[0], (abs((a / s) ** 2 - 1) / s * p).max()),
        ):
            assert got >= true - 1e-12
            assert got == pytest.approx(true, rel=2e-3)


@pytest.mark.parametrize("name", ["linear", "growing", "gene"])
def test_bounds_hold_and_are_ordered(name, paper):
    slopes, box = {
        "linear": lambda: (linear(A2, [0.3, 0.5], S2, mean=0.2), S2),
        "growing": lambda: (growing_noise(), S1),
        "gene": lambda: (paper.gene_slopes(), paper.gene.SAFE),
    }[name]()
    rng = np.random.default_rng(1)
    n, side = slopes.n, box.hi - box.lo
    for size in (0.5, 0.1):
        lo, to = (box.lo + rng.random((40, n)) * (1 - size) * side for _ in range(2))
        lo[:20] = to[:20]  # likely targets as well
        d = size * side
        k = {kind: np.diag(slopes.change(lo, lo + d, to, to + d, kind)) for kind in dg.KINDS[:4]}
        for _ in range(300):
            x, y, z = (rng.random((40, n)) for _ in range(3))
            if _ % 2:
                x, y, z = (np.round(v) for v in (x, y, z))
            true = abs(density(slopes, to + z * d, lo + x * d) -
                       density(slopes, to + z * d, lo + y * d))  # fmt: skip
            assert np.all(true <= k["range"] * (1 + 1e-9) + 1e-12)
        tol = 1 + 1e-12
        assert np.all(k["range"] <= k["directional"] * tol)
        assert np.all(k["directional"] <= k["cell"] * tol)
        # with P proportional to the edges (3.8) is (6.4)
        P = side / side.max()
        same = np.diag(slopes.change(lo, lo + d, to, to + d, "norm", P))
        np.testing.assert_allclose(same, k["cell"], rtol=1e-9)


@pytest.mark.parametrize("make", [lambda: linear(A2, [0.3, 0.5], S2), growing_noise])
def test_variation_bounds_the_total_variation_distance(make):
    slopes = make()
    n = slopes.n
    axis = np.linspace(-4, 4, 201)
    Z = np.stack(np.meshgrid(*[axis] * n, indexing="ij"), axis=-1).reshape(-1, n)
    dz = (axis[1] - axis[0]) ** n
    lo = np.full(n, -0.9)
    for size in (0.1, 0.6, 1.8):
        bound = slopes.variation(lo, lo + size)[0]
        corners = lo + size * np.array(list(itertools.product([0.0, 0.5, 1.0], repeat=n)))
        p = np.array([density(slopes, Z, np.broadcast_to(c, Z.shape)) for c in corners])
        true = max(0.5 * abs(a - b).sum() * dz for a, b in itertools.combinations(p, 2))
        assert true <= bound <= 1.0
        assert bound <= 2.5 * true + 1e-9


@pytest.mark.parametrize("n, exact, product", [(1, 0.0399, 0.0399), (2, 0.0564, 0.0782),
                                               (3, 0.0690, 0.1149)])  # fmt: skip
def test_variation_is_exact_for_a_diagonal_system_and_constant_noise(n, exact, product):
    """The mean moves by 0.1 noise sizes per coordinate: van Huijgevoort and Haesaert, Lemma 6."""
    slopes = linear(0.5 * np.eye(n), 0.5, core.Box(-np.ones(n), np.ones(n)))
    got = slopes.variation(np.zeros(n), np.full(n, 0.1))[0]
    assert got == pytest.approx(exact, abs=5e-5)
    one = slopes.variation(np.zeros(n), np.eye(n)[0] * 0.1)[0]
    assert 1 - (1 - one) ** n == pytest.approx(product, abs=5e-5)
    # P(the likelier law is right) - P(it is wrong), along the line between the two means
    z = np.random.default_rng(0).standard_normal(400_000)
    g = 0.1 * np.sqrt(n)
    assert np.mean(z < g / 2) - np.mean(z < -g / 2) == pytest.approx(got, abs=2e-3)


@pytest.mark.parametrize("c", [0.02, 0.3, 3.0])
def test_variation_with_noise_sizes_that_vary_in_two_coordinates(c):
    box = core.Box([0.0, 0.0], [1.0, 1.0])
    nominal = core.DiscreteTimeSystem(lambda x, u, w: 0.5 * x, box, core.Box([], []))
    system = core.StochasticSystem.from_nominal(
        nominal, core.GaussianNoise(std=[1.0, 1.0]), scale=lambda x, u, w: 0.4 + c * x[:, ::-1],
        nominal_box=lambda a, b, u, v: (0.5 * a, 0.5 * b),
        scale_box=lambda a, b, u, v: (0.4 + c * a[:, ::-1], 0.4 + c * b[:, ::-1]),
    )  # fmt: skip
    slopes = dg.GaussianSlopes(system, 0.5 * np.eye(2), c * np.eye(2)[::-1])
    axis = np.linspace(-12, 12, 481)
    Z = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
    for size in (0.1, 0.5, 1.0):
        points = size * np.array(list(itertools.product([0.0, 0.5, 1.0], repeat=2)))
        p = np.array([density(slopes, Z, np.broadcast_to(x, Z.shape)) for x in points])
        pairs = itertools.combinations(p, 2)
        true = max(0.5 * abs(a - b).sum() * (axis[1] - axis[0]) ** 2 for a, b in pairs)
        assert true <= slopes.variation(np.zeros(2), np.full(2, size))[0] <= 1.0


def exact_safety(slopes, N, nodes=200):
    """Gauss-Legendre integration of the recursion on [-1, 1]: ``p(x)`` for rows of x."""
    q, w = np.polynomial.legendre.leggauss(nodes)
    T = np.array([density(slopes, q[:, None], np.full((nodes, 1), x)) for x in q]) * w
    V = np.ones(nodes)
    for _ in range(N - 1):
        V = T @ V

    def value(x):
        return np.array([density(slopes, q[:, None], np.full((nodes, 1), v)) @ (w * V) for v in x])

    return value


@pytest.mark.parametrize("make", [lambda: linear(0.8, 0.3, S1, mean=0.05), growing_noise])
@pytest.mark.parametrize("kind", dg.KINDS)
def test_safety_bounds_contain_the_true_probability(make, kind):
    slopes, N = make(), 5
    grid = dg.adaptive_grid(slopes, S1, N, 0.4, kind="directional")
    r = dg.density_abstraction(slopes, grid, kind=kind).safety(N)
    x = np.linspace(-1, 1, 101)
    true, q = exact_safety(slopes, N)(x), grid.index_of(x[:, None])
    assert np.all(r.lower[q] <= true) and np.all(true <= r.upper[q])
    assert r.error > np.abs(r.value[q] - true).max()
    claim = r.guarantee.claim
    assert (claim.kind, claim.horizon, claim.value) == ("probability_error", N, r.error)
    assert r.guarantee.sources[0].key == "soudjani2013adaptive"
    assert bool(r.guarantee.assumptions) == (kind != "variation")


def test_drop_below_is_paid_for():
    slopes = linear(0.5, 0.1, S1)
    grid = ddma.RectangularPartition.uniform([-1], [1], [100])
    full = dg.density_abstraction(slopes, grid)
    small = dg.density_abstraction(slopes, grid, drop_below=1e-3)
    assert full.dropped == 0.0 < small.dropped < 0.1
    assert small.chain.table()[1].size < full.chain.table()[1].size
    a, b = full.safety(10), small.safety(10)
    assert b.error == pytest.approx(a.error + 10 * small.dropped)
    assert np.all(b.value <= a.value + 1e-12)
    assert np.all(a.value - b.value <= 10 * small.dropped)
    # the outside state keeps the run
    assert np.array_equal(full.chain.row(100), np.eye(101)[100])
    assert full.error(0) == 0.0 and np.all(full.safety(0).value == 1.0)


@pytest.mark.parametrize("kind", ["norm", "directional", "range", "variation"])
@pytest.mark.parametrize("pairwise", [True, False])
@pytest.mark.parametrize("cut", ["worst", "above"])
def test_adaptive_grid_reaches_the_error(kind, pairwise, cut):
    slopes = linear(A2, [0.5, 0.9], S2)
    eps = 3.0
    P = dg.adaptive_grid(slopes, S2, 5, eps, kind=kind, pairwise=pairwise, cut=cut)
    e = dg.cell_errors(slopes, P, 5, kind=kind, pairwise=pairwise)
    assert e.max() <= eps and P.n_cells > 1
    lo, hi = P.cell_boxes(np.arange(P.n_cells))
    assert np.prod(hi - lo, axis=1).sum() == pytest.approx(4.0)
    # halving the longest edge keeps cells within a factor 2 of a square
    assert np.all((hi - lo).max(axis=1) <= 2 * (hi - lo).min(axis=1) + 1e-12)


def test_algorithms_compare_as_in_the_source():
    """Alg. 3 needs fewer cells than Alg. 4 (Fig. 6.3); a local error is below a global one."""
    slopes = linear(A2, 0.3, S2)
    three = dg.adaptive_grid(slopes, S2, 5, 6.0, kind="norm")
    four = dg.adaptive_grid(slopes, S2, 5, 6.0, kind="norm", pairwise=False, cut="above")
    uniform = dg.uniform_grid(slopes, S2, 5, 6.0)
    assert three.n_cells < four.n_cells
    assert three.n_cells < uniform.n_cells
    assert dg.cell_errors(slopes, uniform, 5, kind="norm").max() <= 6.0
    h = slopes.change(S2.lo, S2.hi, S2.lo, S2.hi, "norm")[0, 0] / np.sqrt(8)
    assert core.lipschitz_error(uniform, 5, h)[0] <= 6.0 * (1 + 1e-9)


def test_the_core_test_of_a_slope_agrees():
    slopes = linear(A2, 0.3, S2)
    grid = ddma.RectangularPartition.uniform(S2.lo, S2.hi, [8, 8])
    h = slopes.change(S2.lo, S2.hi, S2.lo, S2.hi, "norm")[0, 0] / np.sqrt(8)
    seen = core.density_slope(slopes.system, grid, np.random.default_rng(0))
    assert 0.5 * h < seen <= h


def test_start_grid_and_cell_limit():
    slopes = linear(0.8, 0.3, S1)
    root = ddma.RectangularPartition.uniform([-1], [1], [3])
    P = dg.adaptive_grid(slopes, root, 3, 0.5)
    assert set(np.round(root.cell_boxes(np.arange(3))[0].ravel(), 12)) <= set(
        np.round(P.cell_boxes(np.arange(P.n_cells))[0].ravel(), 12)
    )
    for cut in ("worst", "above"):
        with pytest.raises(ValueError, match="max_cells"):
            dg.adaptive_grid(slopes, S1, 3, 0.01, max_cells=20, cut=cut)
    with pytest.raises(ValueError, match="max_cells"):
        dg.uniform_grid(slopes, S1, 3, 1e-3, max_cells=20)


def test_a_fixed_input_is_part_of_the_chain():
    box_u = core.Box([-1.0], [1.0])
    system = core.StochasticSystem.from_nominal(
        core.LinearSystem([[0.8]], [[1.0]], S1, box_u), core.GaussianNoise(std=[0.3])
    )
    with pytest.raises(ValueError, match="fixed input"):
        dg.GaussianSlopes(system, [[0.8]])
    grid = ddma.RectangularPartition.uniform([-1], [1], [50])
    moved = dg.density_abstraction(dg.GaussianSlopes(system, [[0.8]], u=[0.2]), grid).safety(4)
    same = dg.density_abstraction(linear(0.8, 0.3, S1, mean=0.2), grid).safety(4)
    np.testing.assert_allclose(moved.value, same.value, atol=1e-12)


def test_refusals():
    nominal = core.LinearSystem([[0.8]], np.zeros((1, 0)), S1, core.Box([], []))
    make = core.StochasticSystem.from_nominal
    with pytest.raises(ValueError):
        dg.GaussianSlopes(nominal, [[0.8]])  # no noise, so no density
    with pytest.raises(TypeError, match="Gaussian"):
        dg.GaussianSlopes(make(nominal, core.UniformNoise(S1)), [[0.8]])
    with pytest.raises(TypeError, match="cut-off"):
        dg.GaussianSlopes(make(nominal, core.GaussianNoise(std=[1.0], support=S1)), [[0.8]])
    with pytest.raises(ValueError, match="no density"):
        dg.GaussianSlopes(make(nominal, core.GaussianNoise(std=[0.0])), [[0.8]])
    with pytest.raises(TypeError, match="clipping"):
        dg.GaussianSlopes(make(nominal, core.GaussianNoise(std=[1.0]), clip_to=S1), [[0.8]])
    disturbed = core.LinearSystem(
        [[0.8]], np.zeros((1, 0)), S1, core.Box([], []), E=[[1.0]], disturbance=S1
    )
    with pytest.raises(ValueError, match="disturbance"):
        dg.GaussianSlopes(make(disturbed, core.GaussianNoise(std=[1.0])), [[0.8]])
    with pytest.raises(ValueError, match="scale_slope"):
        dg.GaussianSlopes(growing_noise().system, [[0.8]])
    slopes = linear(0.8, 0.3, S1)
    with pytest.raises(ValueError, match="scaling"):
        dg.cell_errors(slopes, ddma.RectangularPartition.uniform([-1], [1], [5]), 3, scaling=[1.0])
    with pytest.raises(ValueError, match="kind"):
        dg.adaptive_grid(slopes, S1, 3, 1.0, kind="best")
    with pytest.raises(ValueError, match="variation"):
        slopes.change([-1], [1], [-1], [1], "variation")


# ------------------------------------------------------------------ the source's numbers


def test_table_errors_of_the_gene_model(paper):
    slopes, N = paper.gene_slopes(), paper.N
    whole = ddma.RectangularPartition.uniform(paper.LO, paper.HI, [1, 1, 1])
    grid = ddma.RectangularPartition.uniform(paper.LO, paper.HI, (1, 1, 41))
    # E4: 230.9 (global, Table 6.2) and 24.1 (local, Table 6.3)
    assert dg.cell_errors(slopes, whole, N).max() == pytest.approx(230.9, abs=0.05)
    assert dg.cell_errors(slopes, grid, N).max() == pytest.approx(24.1, rel=0.02)
    # E1 to E3 in the global form: printed = half slope from the mean; the true ones are larger
    for name, bins in paper.GRIDS.items():
        d = paper.boxes(bins)[2]
        args = (paper.LO, paper.HI, paper.LO, paper.HI, d)
        scale = N * np.prod(paper.SIDE)
        printed = np.array(paper.PRINTED[name, "global"][:3])
        rng = np.random.default_rng(0)
        half = scale * paper.largest(*args, 0.5, rng, 50_000, 5, 25, 0.8)
        right = scale * paper.largest(*args, 1.0, rng, 50_000, 5, 25, 0.8)
        np.testing.assert_allclose(half, printed, rtol=0.015)
        assert np.all(right > 1.9 * printed)


def test_gradient_of_the_gene_density(paper):
    """The right derivative is the one that finite differences give."""
    rng = np.random.default_rng(3)
    x, z = (paper.LO + rng.random((50, 3)) * paper.SIDE for _ in range(2))
    z[:, 2] = x[:, 2] + 0.3 * rng.normal(size=50)
    slopes = paper.gene_slopes()
    for i in range(3):
        e = np.eye(3)[i] * 1e-6
        numeric = (density(slopes, z, x + e) - density(slopes, z, x - e)) / 2e-6
        np.testing.assert_allclose(paper.gradient(z, x, 1.0)[:, i], numeric, rtol=1e-5, atol=1e-4)


def test_local_errors_of_the_tables(paper):
    """(3.11) gives the printed E4: 24.1 in Table 6.3, and 48.6 in Table 6.2 only without the
    neighbours along x3 (143 with them)."""
    slopes = paper.gene_slopes()
    (_, fine), _ = paper.range_errors(slopes, (1, 1, 41), count=1)
    assert fine == pytest.approx(24.1, abs=0.06)
    (coarse, fine), (_, layer) = paper.range_errors(slopes, (4, 4, 4), count=1)
    assert layer == pytest.approx(48.6, abs=0.06)
    assert 140 < fine <= coarse


def test_refuses_what_has_no_bound():
    slopes = linear([[0.8]], 0.3, S1)
    start = ddma.RectangularPartition.uniform([-1.0], [1.0], [30])
    for cut in ("worst", "above"):
        with pytest.raises(ValueError, match="start grid"):
            dg.adaptive_grid(slopes, start, 10, 1e9, cut=cut, max_cells=20)

    def no_bound(lo, hi):
        return np.full((len(lo), 1, 1), -np.inf), np.full((len(lo), 1, 1), np.inf)

    with pytest.raises(ValueError, match="finite bounds of the slope"):
        dg.adaptive_grid(dg.GaussianSlopes(slopes.system, no_bound), S1, 10, 0.1)

    nominal = core.DiscreteTimeSystem(lambda x, u, w: 0.8 * x, S1, core.Box([], []))
    system = core.StochasticSystem.from_nominal(
        nominal, core.GaussianNoise(std=[0.3]),
        nominal_box=lambda a, b, u, v: (np.full(a.shape, -np.inf), np.full(a.shape, np.inf)),
    )  # fmt: skip
    with pytest.raises(ValueError, match="finite bounds"):
        dg.adaptive_grid(dg.GaussianSlopes(system, [[0.8]]), S1, 10, 0.1)

    class Overlapping:
        n_cells = 2

        def cell_boxes(self, idx):
            return np.array([[-1.0], [-1.0]])[idx], np.array([[1.0], [1.0]])[idx]

    with pytest.raises(ValueError, match="overlap"):
        dg.density_abstraction(slopes, Overlapping())


def test_level_sets_of_fig_6_6(paper, capsys):
    got, V = paper.level_sets(paper.gene_slopes(), eps=200.0)
    assert V.max() == pytest.approx(0.00206, abs=2e-5)
    assert np.abs(got - V).max() < 0.0018  # 0.0009 on the finer grid of the script
    for level in (0.0015, 0.0013, 0.0011):
        assert 0.1 < np.mean(V > level) < 0.5
    capsys.readouterr()


def test_benchmark_and_intervals(paper, capsys):
    uniform, adaptive, least = paper.benchmark(runs=3)
    assert np.all(least <= np.minimum(uniform, adaptive))
    r = paper.beside_intervals()
    for value, *_, lo, hi in r.values():
        assert lo <= r[800][0] <= hi and lo <= value <= hi
    capsys.readouterr()


# ------------------------------------------------------------------ random modes (R-0286)
def two_modes(varies=False, resets=False):
    """Two modes on [-1, 1]; the second starts more often on the right when ``varies``."""

    def chances(z, b, x, u):
        p = 0.3 + 0.2 * x[:, 0] if z == 0 else np.full(len(x), 0.6)
        return np.column_stack([1 - p, p])

    modes = [linear([[0.8]], 0.3, S1), linear([[0.3]], 0.6, S1)]
    after = {(0, 1): linear([[0.1]], 0.4, S1)} if resets else {}
    system = core.JumpSystem(
        [m.system for m in modes],
        core.ModeChances(2, chances, monotone=True)
        if varies
        else core.MarkovTransitions.from_dense([[[0.7, 0.3]], [[0.4, 0.6]]]),
        resets={k: s.system for k, s in after.items()},
    )
    return system, modes, after


@pytest.mark.parametrize("resets", [False, True])
@pytest.mark.parametrize("varies", [False, True])
@pytest.mark.parametrize("kind", ["range", "variation"])
def test_random_modes_error_holds(varies, resets, kind):
    """Against an integration of the recursion with 400 nodes; the difference is at least a tenth of
    the error of one step, so the bound is not empty."""
    system, modes, after = two_modes(varies, resets)
    grid = ddma.RectangularPartition.uniform([-1], [1], [60])
    r = dg.mode_density_abstraction(system, modes, grid, resets=after, kind=kind)
    steps = 3
    answer = r.safety(steps)
    y, w = np.polynomial.legendre.leggauss(400)
    x = y[:, None]
    V = np.ones((2, 400))
    t = np.stack([system.chances([z, a], [0.0]) for z in range(2) for a in y]).reshape(2, 400, 2)
    for _ in range(steps):
        V = np.stack([
            sum(t[z, :, to] * np.array([density(after.get((z, to), modes[z]), x, 0 * x + a)
                                        for a in y]).dot(w * V[to]) for to in range(2))
            for z in range(2)
        ])  # fmt: skip
    cell = r.index_of(x)
    gap = np.abs(answer.value[:, cell] - V).max()
    assert 0.03 * r.error(1) < gap <= r.error(steps)
    assert np.all(answer.lower[:, cell] <= V + 1e-9) and np.all(V <= answer.upper[:, cell] + 1e-9)
    assert "R-0286" in answer.guarantee.results
    alone = [dg.density_abstraction(m, grid, kind=kind) for m in modes]
    if not varies and not resets:  # the landing is counted once
        assert r.error(1) == pytest.approx(max(a.error(1) for a in alone))
    if varies and not resets:  # the chance of a failure moves by at most 0.2 / 60 from the centre
        first = alone[0].cell_error + 0.2 / 60
        np.testing.assert_allclose(r.cell_error[0], first, rtol=1e-9)
        np.testing.assert_allclose(r.cell_error[1], alone[1].cell_error)


def test_random_modes_refusals():
    system, modes, after = two_modes(resets=True)
    grid = ddma.RectangularPartition.uniform([-1], [1], [6])
    with pytest.raises(ValueError, match="every reset"):
        dg.mode_density_abstraction(system, modes, grid)
    with pytest.raises(ValueError, match="made from the systems"):
        dg.mode_density_abstraction(system, two_modes()[1], grid, resets=after)
    unknown = core.JumpSystem([m.system for m in modes])
    with pytest.raises(ValueError, match="must be known"):
        dg.mode_density_abstraction(unknown, modes, grid)


def test_tables_and_figure_of_the_gene_with_two_modes(capsys):
    """Tables 6.4, 6.5 and Fig. 6.7 (a), (c): which printed numbers are met, and how."""
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        import siads2013_soudjani_modes as script
    finally:
        sys.path.pop(0)
    system = script.gene.switching_system()
    slopes = script.mode_slopes(system)
    out = script.tables(slopes)
    row = {k: v for k, v in out.items() if k[2] != "printed"}

    def near(name, form, label, columns, tol, factor=1.0):
        want = np.array(script.PRINTED[name, form])[columns]
        np.testing.assert_allclose(row[name, form, label][columns] * factor, want, rtol=tol)

    for name in script.GRIDS:  # the slope halved, as in Tables 6.2 and 6.3
        near(name, "global", "slope halved", [0, 1, 2], 0.01)
        for form in ("global", "local"):  # E5 is printed without the factor for the two modes
            near(name, form, "ddma", [4], 0.002, 0.5)
    near("Table 6.4", "global", "ddma", [3], 1e-3)
    near("Table 6.4", "local", "same, no x3 neighbours", [0, 1, 2, 3], 0.005)
    near("Table 6.5", "local", "slope halved", [0, 1, 2], 0.005)
    # not met: E4 of Table 6.5. The global one does not depend on the grid.
    assert row["Table 6.5", "global", "ddma"][3] == row["Table 6.4", "global", "ddma"][3]
    r, got, V = script.figure(system, slopes)
    assert np.abs(got - V).max() < 0.005 < 1 < r.error
    np.testing.assert_allclose(r.value.max(axis=1), V.max(axis=1), rtol=0.01)
    np.testing.assert_allclose(V.max(axis=1), [0.0276, 0.0167], atol=2e-4)
    capsys.readouterr()
