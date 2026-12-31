"""Pieces of ReLU networks with an error per piece, and tubes of what they bound (R-0112)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, IntervalMap  # noqa: E402
from ddma.core.bound.oracles import SuccessorOracle  # noqa: E402
from ddma.core.geometry.polytope import Polytope  # noqa: E402
from ddma.methods.inclusion_tube import TubeFailure, inclusion_tube  # noqa: E402
from ddma.methods.neural_abstraction import (  # noqa: E402
    NeuralAbstraction,
    TaylorBounds,
    certify_error,
)
from ddma.methods.neural_network import LinearBounds, NeuralNetwork, fit_network  # noqa: E402
from ddma.methods.neural_regions import (  # noqa: E402
    LinearRegion,
    PiecewiseAffineAbstraction,
    _hull,
    _max_on_cut_box,
    certify_region_errors,
    linear_regions,
    mesh_regions,
    read_spaceex,
    write_spaceex,
)

X2 = ([-1, -1], [1, 1])
REPRO = Path(__file__).resolve().parent.parent / "reproductions"


def _abs_net():
    """|x| = relu(x) + relu(-x)."""
    return NeuralNetwork([[[1.0], [-1.0]], [[1.0, 1.0]]], [[0.0, 0.0], [0.0]])


def square(x):
    return x[:, :1] ** 2


def jet(x):
    a, b = x[:, 0], x[:, 1]
    return np.stack([-b - 1.5 * a**2 - 0.5 * a**3 - 0.1, 3 * a - b], axis=1)


@pytest.fixture(scope="module")
def net():
    return fit_network(jet, [-1, -1], [1, 1], (6, 6), rng=np.random.default_rng(0), iterations=1500)


# ------------------------------------------------------------------------------ regions


def test_the_two_pieces_of_the_absolute_value():
    regions = linear_regions(_abs_net(), [-1], [2])
    assert len(regions) == 2
    by_slope = sorted(regions, key=lambda r: r.A[0, 0])
    assert [r.A[0, 0] for r in by_slope] == [-1.0, 1.0]
    hulls = [r.polytope.box_hull() for r in by_slope]
    np.testing.assert_allclose([h.lo[0] for h in hulls], [-1, 0], atol=1e-12)
    np.testing.assert_allclose([h.hi[0] for h in hulls], [0, 2], atol=1e-12)
    assert by_slope[0].pattern == (False, True) and by_slope[1].pattern == (True, False)


@pytest.mark.parametrize("hidden, slope", [((7,), 0.0), ((5, 4), 0.0), ((4, 4), 0.1)])
def test_regions_cover_the_box_and_carry_the_network(hidden, slope):
    rng = np.random.default_rng(1)
    sizes = [2, *hidden, 2]
    net = NeuralNetwork(
        [rng.normal(size=(b, a)) for a, b in zip(sizes[:-1], sizes[1:])],
        [rng.normal(size=b) * 0.5 for b in sizes[1:]],
        slope=slope,
    )
    lo, hi = np.array([-1.0, -2.0]), np.array([2.0, 1.0])
    regions = linear_regions(net, lo, hi)
    z = rng.uniform(lo, hi, (4000, 2))
    count = np.zeros(len(z), int)
    for r in regions:
        on = r.polytope.contains(z)
        count += on
        np.testing.assert_allclose(r(z[on]), net(z[on]), atol=1e-10)
    assert np.all(count >= 1) and np.mean(count == 1) > 0.999
    assert sum(r.polytope.volume() for r in regions) == pytest.approx(9.0, rel=1e-9)
    assert len({r.pattern for r in regions}) == len(regions)


def test_a_neuron_that_does_not_cut_the_box_adds_no_region():
    net = NeuralNetwork([[[1.0], [1.0]], [[1.0, 1.0]]], [[5.0, -5.0], [0.0]])
    (r,) = linear_regions(net, [-1], [1])
    assert r.pattern == (True, False) and r.b[0] == 5.0
    with pytest.raises(ValueError, match="more than 1 regions"):
        linear_regions(_abs_net(), [-1], [1], max_regions=1)
    with pytest.raises(ValueError, match="no linear pieces"):
        linear_regions(NeuralNetwork(net.weights, net.biases, activation="tanh"), [-1], [1])


def test_mesh_interpolates_and_covers():
    regions = mesh_regions(jet, [-1, -1], [1, 1], (2, 3))
    assert len(regions) == 2 * 3 * 2
    assert sum(r.polytope.volume() for r in regions) == pytest.approx(4.0)
    for r in regions:
        V = r.polytope.vertices()
        assert len(V) == 3
        np.testing.assert_allclose(r(V), jet(V), atol=1e-12)
    assert len(mesh_regions(lambda x: x, [0] * 3, [1] * 3, 1)) == 6


# ------------------------------------------------------------------------ error per region


def test_known_error_per_region():
    regions = linear_regions(_abs_net(), [-1], [2])
    left, right = sorted(range(2), key=lambda i: regions[i].A[0, 0])
    # |x^2 - |x|| is at most 1/4 on [-1, 0] and 2 on [0, 2] (at x = 2)
    eps = np.zeros((2, 1))
    eps[left], eps[right] = 0.2501, 2.0001
    assert certify_region_errors(square, regions, eps).holds
    eps[left] = 0.249
    bad = certify_region_errors(square, regions, eps)
    assert not bad.holds and list(np.unique(bad.regions)) == [left]
    assert np.all(np.abs(np.abs(bad.counterexamples) - 0.5) < 0.05)
    found = certify_region_errors(square, regions)
    assert found.holds
    assert 0.25 <= found.epsilon[left, 0] <= 1.1 * 0.25 + 1e-9
    assert 2 <= found.epsilon[right, 0] <= 2.2 + 1e-9


def test_errors_hold_on_samples_and_are_below_the_global_one(net):
    regions = linear_regions(net, [-1, -1], [1, 1])
    E = certify_region_errors(jet, regions)
    whole = certify_error(jet, net, [-1, -1], [1, 1])
    assert E.holds
    z = np.random.default_rng(0).uniform(-1, 1, (20_000, 2))
    for r, e in zip(regions, E.epsilon):
        on = r.polytope.contains(z, tol=0)
        assert np.all(np.abs(r(z[on]) - jet(z[on])) <= e)
    assert np.all(E.largest <= 1.11 * whole.epsilon)
    assert np.all(E.epsilon.mean(axis=0) < whole.epsilon)


def test_a_thin_slanted_region_needs_few_boxes():
    """A strip of width 1e-5 along the diagonal whose piece is wrong away from it."""
    H = np.array([[1.0, -1], [-1, 1], [1, 0], [-1, 0], [0, 1], [0, -1]])
    H[:2] /= np.sqrt(2)
    P = Polytope(H, np.array([1e-5, 1e-5, 1, 1, 1, 1]))
    piece = LinearRegion(P, np.array([[50.0, -50.0]]), np.zeros(1), (), *P.chebyshev_ball())

    def f(x):  # differs from the piece by 0.1 x^2 on the diagonal
        return 0.1 * x[:, :1] ** 2

    E = certify_region_errors(f, [piece], 0.102)
    assert E.holds and E.n_boxes < 500
    assert not certify_region_errors(f, [piece], 0.09).holds


def test_budget_leaves_bounds_unproven(net):
    regions = linear_regions(net, [-1, -1], [1, 1])
    E = certify_region_errors(jet, regions, max_boxes=10, batch=5)
    assert not E.holds
    with pytest.raises(ValueError, match="not proven"):
        PiecewiseAffineAbstraction(regions, E, [-1, -1], [1, 1])


# -------------------------------------------------------------------------- the abstraction


@pytest.fixture(scope="module")
def pieces(net):
    return PiecewiseAffineAbstraction.from_network(
        jet, net, [-1, -1], [1, 1], w_lo=-0.01, w_hi=0.02
    )


def test_bounds_contain_the_function(pieces):
    rng = np.random.default_rng(2)
    a, b = rng.uniform(-1, 1, (2, 300, 2))
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    lo[:150] = hi[:150] - 0.05 * (hi - lo)[:150]
    B = pieces.linear_bounds(lo, hi)
    y_lo, y_hi = pieces.box_bounds(lo, hi)
    for _ in range(50):
        t = rng.uniform(-1, 1, lo.shape)
        y = jet(0.5 * (lo + hi) + 0.5 * (hi - lo) * t)
        assert np.all(np.einsum("kij,kj->ki", B.A_lo, t) + B.b_lo <= y - 0.01)
        assert np.all(np.einsum("kij,kj->ki", B.A_hi, t) + B.b_hi >= y + 0.02)
        assert np.all(y_lo <= y - 0.01) and np.all(y_hi >= y + 0.02)
    with pytest.raises(ValueError, match="leaves the domain"):
        pieces.box_bounds([[0.0, 0.0]], [[1.1, 0.0]])


def test_contracts_and_record(pieces, net):
    assert isinstance(pieces, IntervalMap)
    assert abs(pieces.volume_gap()) < 1e-9
    assert pieces.guarantee.results == ("R-0112",)
    s = pieces.system()
    x = np.random.default_rng(3).uniform(-1, 1, (200, 2))
    d = np.zeros((200, 2))
    np.testing.assert_allclose(s.rhs(x, np.zeros((200, 0)), d), net(x), atol=1e-9)
    with pytest.raises(ValueError, match="one-step"):
        pieces.box_image(x, x, np.zeros((1, 0)))


def test_pieces_over_states_and_inputs():
    def f(z):
        return 0.5 * z[:, :1] + 0.2 * z[:, 1:] ** 2

    net = fit_network(f, [-1, -1], [1, 1], (6,), rng=np.random.default_rng(0), iterations=500)
    A = PiecewiseAffineAbstraction.from_network(f, net, [-1, -1], [1, 1], continuous=False)
    assert isinstance(A, SuccessorOracle) and (A.n_x, A.n_u) == (1, 1)
    lo, hi = A.box_image([[0.0]], [[0.1]], [[0.5]])
    assert lo[0, 0] <= 0.05 and hi[0, 0] >= 0.1
    with pytest.raises(ValueError, match="no inputs"):
        A.system()


def test_a_gap_between_the_regions_is_noticed():
    regions = linear_regions(_abs_net(), [-1], [2])
    r = min(regions, key=lambda r: r.A[0, 0])
    E = certify_region_errors(square, [r])
    with pytest.raises(ValueError, match="do not cover"):
        PiecewiseAffineAbstraction([r], E, [-1], [2])
    A = PiecewiseAffineAbstraction([r], E, [-1], [2], check_cover=False)
    assert A.volume_gap() == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="do not cover"):
        A.linear_bounds([[1.0]], [[1.5]])


def test_errors_of_other_regions_are_refused():
    regions = linear_regions(_abs_net(), [-1], [2])
    E = certify_region_errors(square, regions)
    with pytest.raises(ValueError, match="other regions"):
        PiecewiseAffineAbstraction(regions[::-1], E, [-1], [2])
    PiecewiseAffineAbstraction(linear_regions(_abs_net(), [-1], [2]), E, [-1], [2])


def test_nearly_parallel_neurons():
    """Cuts that would leave pieces 1e-8 wide are skipped; pieces 1e-6 wide still work."""
    for seed, size in itertools.product(range(4), (1e-8, 1e-5)):
        rng = np.random.default_rng(seed)
        W, b = rng.normal(size=(3, 2)), 0.3 * rng.normal(size=3)
        near = size * rng.normal(size=(3, 2))
        net = NeuralNetwork(
            [np.vstack([W, W + near]), rng.normal(size=(2, 6))],
            [np.r_[b, b + size * rng.normal(size=3)], np.zeros(2)],
        )
        regions = linear_regions(net, *X2)
        assert certify_region_errors(jet, regions).holds


def test_an_empty_cut_box_needs_a_proof():
    g = np.array([1.0, 2.0])
    H = np.array([[1.0, 1.0]])
    assert _max_on_cut_box(g, H, np.array([-2.5])) == (-np.inf, None)
    bound, y = _max_on_cut_box(g, H, np.array([0.0]))
    assert bound == pytest.approx(1.0) and y == pytest.approx([-1.0, 1.0])
    # feasible, but by less than the solver's tolerance: never minus infinity
    for s in np.logspace(-12, -6, 13):
        G = s * np.array([[1.0, 0.3], [-1.0, -0.3]])
        y0 = np.array([0.4, -0.2])
        assert _max_on_cut_box(g, G, G @ y0 + 1e-15)[0] >= g @ y0 - 1e-6


def test_neighbors():
    regions = mesh_regions(square, [0], [3], 3)
    A = PiecewiseAffineAbstraction(regions, certify_region_errors(square, regions), [0], [3])
    assert A.neighbors() == [(0, 1), (1, 2)]


def test_spaceex_file_round_trip(net, tmp_path):
    A = PiecewiseAffineAbstraction.from_network(jet, net, [-1, -1], [1, 1])
    write_spaceex(A, tmp_path / "a.xml", horizon=1.5)
    regions, eps, switches = read_spaceex(tmp_path / "a.xml", [-1, -1], [1, 1])
    assert len(regions) == len(A.regions)
    np.testing.assert_array_equal(eps, A.epsilon)
    x = np.random.default_rng(0).uniform(-1, 1, (500, 2))
    for r, q in zip(A.regions, regions):
        np.testing.assert_array_equal(r.A, q.A)
        np.testing.assert_array_equal(r.b, q.b)
        np.testing.assert_array_equal(r.polytope.contains(x), q.polytope.contains(x))
    part, _, _ = read_spaceex(tmp_path / "a.xml", [0.4, -0.7], [0.6, -0.5])
    assert 1 <= len(part) < len(regions)
    B = PiecewiseAffineAbstraction(A.regions, A.errors, *X2, w_lo=-0.5)
    write_spaceex(B, tmp_path / "b.xml")
    np.testing.assert_allclose(read_spaceex(tmp_path / "b.xml", *X2)[1], A.epsilon + 0.5)
    pairs = A.neighbors()
    assert sorted(switches) == sorted([*pairs, *((j, i) for i, j in pairs)])


# ------------------------------------------------------------------------------------ tubes


def _inside(tube, t, x):
    """Every state x (k, n) at time t lies in a box of the interval of t."""
    k = min(int(np.searchsorted(tube.t1, t)), len(tube.t0) - 1)
    ok = np.zeros(len(x), bool)
    for p in range(tube.lo.shape[1]):
        ok |= np.all((x >= tube.lo[k, p]) & (x <= tube.hi[k, p]), axis=1)
        S = tube.sets[k][p]
        if S is not None:
            on = np.all((x >= tube.lo[k, p]) & (x <= tube.hi[k, p]), axis=1)
            assert np.all(S.contains(x[on])) or tube.lo.shape[1] > 1
    return bool(np.all(ok))


@pytest.mark.parametrize("parts", [1, 2])
def test_tube_contains_simulated_runs(net, parts):
    """Runs of the true system and of the pieces with extreme disturbances."""
    A = PiecewiseAffineAbstraction.from_network(jet, net, [-1, -1], [1, 1])
    X0 = Box([0.45, -0.6], [0.5, -0.55])
    tube = inclusion_tube(A.linear_bounds, X0, Box(*X2), 0.4, step=0.02, parts=parts)
    assert tube.inside and tube.lo.shape == (20, parts**2, 2)
    rng = np.random.default_rng(0)
    x = rng.uniform(X0.lo, X0.hi, (100, 2))
    y = x.copy()
    s = rng.choice([-1.0, 1.0], (100, 2))
    dt = 1e-3
    for k in range(400):
        assert _inside(tube, k * dt, x) and _inside(tube, k * dt, y)
        x = x + dt * jet(x)
        rate = np.zeros_like(y)
        for r, e in zip(A.regions, A.epsilon):
            on = r.polytope.contains(y)
            rate[on] = r(y[on]) + s[on] * e
        y = y + dt * rate


def test_tube_of_a_linear_system_is_close_to_the_exact_set():
    M = np.array([[0.0, 1.0], [-1.0, 0.0]])

    def bounds(lo, hi):
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        A, b = M[None] * r[:, None], c @ M.T
        return LinearBounds(A, b, A, b)

    X0 = Box([0.9, -0.1], [1.1, 0.1])
    tube = inclusion_tube(bounds, X0, Box([-2, -2], [2, 2]), np.pi / 2, step=0.01)
    Z = tube.final[0]
    np.testing.assert_allclose(Z.center, [0, -1], atol=1e-9)
    np.testing.assert_allclose(Z.radius(), [0.1, 0.1], atol=1e-8)
    assert tube.misses(Box([0.9, 0.3], [1.2, 0.5]))
    assert not tube.misses(Box([0.6, -0.8], [0.8, -0.6]))  # crossed at t = pi / 4


def test_disturbance_and_growth_in_closed_form():
    """x' in x + [-0.1, 0.1] from [1, 1]: at time t the set is e^t +- 0.1 (e^t - 1)."""

    def bounds(lo, hi):
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        return LinearBounds(r[..., None], c - 0.1, r[..., None], c + 0.1)

    tube = inclusion_tube(bounds, Box([1], [1]), Box([-9], [9]), 1.0, step=0.1)
    Z = tube.final[0]
    assert Z.center[0] == pytest.approx(np.e)
    assert Z.radius()[0] == pytest.approx(0.1 * (np.e - 1), rel=1e-6)


def test_runs_that_leave_the_domain_are_dropped():
    def bounds(lo, hi):  # x' = 1
        one = np.ones(lo.shape)
        return LinearBounds(np.zeros((len(lo), 1, 1)), one, np.zeros((len(lo), 1, 1)), one)

    tube = inclusion_tube(bounds, Box([0], [0.1]), Box([-1], [0.5]), 2.0, step=0.1)
    assert not tube.inside and tube.final == ()
    assert np.isnan(tube.lo[-1]).all() and np.isnan(tube.hull()[0][-1]).all()
    assert tube.misses(Box([0.6], [1.0]))
    assert not tube.misses(Box([0.4], [0.45]))


def test_non_lipschitz_field_leaves_the_origin():
    """x' = sqrt(x) from 0 also has the solution t^2 / 4: the tube must hold it."""
    tube = inclusion_tube(TaylorBounds(np.sqrt), Box([0], [0]), Box([0], [1]), 1.0, step=0.05)
    lo, hi = tube.hull()
    assert np.all(lo[:, 0] <= 1e-12) and np.all(hi[:, 0] >= tube.t1**2 / 4)


def test_too_fast_growth_is_reported():
    with pytest.raises(TubeFailure):
        inclusion_tube(
            TaylorBounds(lambda x: x**2), Box([1], [2]), Box([-1e9], [1e9]), 5.0, step=0.5, tries=5
        )


def test_wrong_arguments_and_bounds_that_fail():
    X, X0 = Box([-1, -1], [1, 1]), Box([0.45, -0.6], [0.5, -0.55])
    for parts in (0, 0.5, 1.5):
        with pytest.raises(ValueError, match="whole numbers"):
            inclusion_tube(TaylorBounds(jet), X0, X, 0.1, step=0.02, parts=parts)
    tube = inclusion_tube(TaylorBounds(jet), X0, X, 0.1, step=0.02)
    with pytest.raises(ValueError, match="2 coordinates"):
        tube.misses(Box([0.6], [0.9]))

    def f(x):
        return -1 / x

    run = (TaylorBounds(f), Box([0.3], [0.4]), Box([-1], [9]), 0.04)
    with pytest.raises(TubeFailure, match="no bounds"):
        inclusion_tube(*run, step=0.04)
    assert inclusion_tube(*run, step=0.002).inside


@pytest.mark.parametrize("step", [0.02, 0.5])
def test_steep_field_keeps_small_sets(step):
    """x' = -sqrt(x) from 0: slopes near 0 are huge, the sets must stay small."""
    f = TaylorBounds(lambda x: -np.sqrt(x))
    tube = inclusion_tube(f, Box([0], [0]), Box([0], [1]), 1.0, step=step)
    assert tube.hull()[1].max() < 1e-6
    assert max(S.radius()[0] for row in tube.sets for S in row) < 1e-3


def test_tube_from_the_network_bounds(net):
    X = ([-1, -1], [1, 1])
    A = NeuralAbstraction(net, certify_error(jet, net, *X), continuous=True)
    X0 = Box([0.45, -0.6], [0.5, -0.55])
    wide = inclusion_tube(A.linear_bounds, X0, Box(*X), 0.5, step=0.02)
    exact = inclusion_tube(TaylorBounds(jet), X0, Box(*X), 0.5, step=0.02)
    size = [np.nanmax(t.hi[-1] - t.lo[-1]) for t in (exact, wide)]
    assert size[0] < size[1]


# ---------------------------------------------------------------------------- reproduction


@pytest.fixture(scope="module")
def paper():
    sys.path.insert(0, str(REPRO))
    try:
        import neurips2022_abate as module

        yield module
    finally:
        sys.path.remove(str(REPRO))


def test_box_of_a_region_with_a_tiny_coefficient():
    """x1 + 0.9e-9 x2 <= 1 with x2 >= -1e3 reaches 1 + 0.9e-6; the solver alone stops at 1."""
    P = Polytope([[1, 0.9e-9], [-1, 0], [0, 1], [0, -1]], [1, 0, 1e3, 1e3])
    lo, hi = _hull(P)
    assert hi[0] >= 1 + 0.9e-6 - 1e-15 and hi[0] < 1 + 1e-6
    f = lambda x: x[:, :1]  # noqa: E731
    region = LinearRegion(P, np.array([[1.0, 0.0]]), np.zeros(1))
    assert certify_region_errors(f, [region], 1e-3).holds


def test_reproduction_published_models(paper):
    """Piece counts of Table 1; four models are safe, the exponential one is not."""
    models = paper.load_models()
    for name, row in paper.TABLE_1.items():
        assert len(models[name][0]) == row[6]
    assert not certify_region_errors(paper.steam_governor, *models["Steam Governor"]).holds
    for name in ("Jet Engine", "Water Tank", "Non-Lipschitz 2"):
        f, X = paper.TABLE_1[name][:2]
        E = certify_region_errors(f, *models[name])
        A = PiecewiseAffineAbstraction(models[name][0], E, *X)
        assert paper.safe(name, A.linear_bounds)[0]
    t, x, _ = paper.exponential_run(models)
    k = paper.inside_first(x, *map(np.array, paper.TABLE_1["Exponential"][3]))
    assert t[k] == pytest.approx(0.86, abs=0.05)


def test_reproduction_mesh_formula(paper):
    """The mesh errors of Table 2, for the function the authors' code uses."""
    for (name, cells), (_, err) in paper.MESH.items():
        K, other = paper.second_derivative_bound(name)
        n = len(paper.TABLE_1[name][1][0])
        assert paper.mesh_formula(other or K, n, cells) == pytest.approx(err, rel=0.015)
