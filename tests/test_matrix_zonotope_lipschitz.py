"""Data-driven reachability of Lipschitz systems (Alanwar et al. 2023, Alg. 6; R-0099)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, ReachSetInclusion, Zonotope
from ddma.methods.matrix_zonotope_lipschitz import (
    covering_radius,
    lipschitz_reachable_sets,
    nearest_neighbour_radius,
    residual_zonotope,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))


# ---------------------------------------------------------------- covering radius


@pytest.mark.parametrize("norm", [1, 2])
def test_covering_radius_is_an_upper_bound_and_converges(norm):
    P = np.array([[-1.0], [0.0], [1.0]])
    assert covering_radius(P, [-1], [1], norm=norm) == pytest.approx(0.5, abs=1e-3)
    assert covering_radius(P, [1.5], [1.5], norm=norm) == pytest.approx(0.5)
    rng = np.random.default_rng(0)
    P = rng.uniform(-1, 1, (40, 3))
    s = np.array([1.0, 0.2, 3.0])
    z = rng.uniform(-1, 1, (20_000, 3))
    d = np.linalg.norm((z[:, None] - P[None]) * s, ord=norm, axis=2).min(axis=1).max()
    fine = covering_radius(P, -np.ones(3), np.ones(3), weights=s, norm=norm, cells=100_000)
    coarse = covering_radius(P, -np.ones(3), np.ones(3), weights=s, norm=norm, cells=50)
    assert d <= fine <= coarse and fine < 1.25 * d


def test_covering_radius_edge_cases():
    P = np.array([[0.0, 0.0]])
    assert covering_radius(P, [0, -1], [0, 1], cells=1000) == pytest.approx(1, abs=2e-3)
    assert covering_radius(P, [-1, -1], [1, 1], weights=[0, 1], norm=1) == pytest.approx(
        1, abs=0.01
    )
    assert covering_radius(np.zeros((0, 2)), [0, 0], [1, 1]) == np.inf
    assert covering_radius(P, [-1, -1e-6], [1, 1e-6], cells=100) >= 1
    with pytest.raises(ValueError, match="columns"):
        covering_radius(P, [0], [1])
    with pytest.raises(ValueError, match="weights"):
        covering_radius(P, [0, 0], [1, 1], weights=[-1, 1])
    with pytest.raises(ValueError, match="norm"):
        covering_radius(P, [0, 0], [1, 1], norm=3)
    for bad in (
        lambda: covering_radius([[np.nan, 0]], [0, 0], [1, 1]),
        lambda: covering_radius(P, [0, 0], [np.inf, 1]),
        lambda: covering_radius(P, [0, 0], [1, 1], weights=[np.inf, 1]),
    ):
        with pytest.raises(ValueError, match="finite"):
            bad()


@pytest.mark.parametrize("thin", [1e-3, 1e-9, 1e-15, 1e-300])
def test_covering_radius_of_thin_boxes(thin):
    """One cell across a thin axis; the number of cells must not explode on the way."""
    P = np.stack(np.meshgrid([-1.0, 0, 1], [0.0], [0.0], indexing="ij"), -1).reshape(-1, 3)
    d = covering_radius(P, [-1, -thin, 0], [1, thin, thin], cells=1000)
    assert 0.5 <= d < 0.51
    assert covering_radius(P, -np.ones(3), np.ones(3), weights=[1, thin, 0], norm=1) < 0.51 + thin


def test_the_estimate_of_remark_9_is_no_upper_bound():
    P = np.r_[np.linspace(0, 0.01, 5), np.linspace(1, 1.01, 5)][:, None]
    assert nearest_neighbour_radius(P) < 0.003
    assert covering_radius(P, [0], [1]) > 0.49


# ---------------------------------------------------------------- Theorem 5


def test_counterexamples_to_theorem_5():
    """R-0099: the printed margin misses the exact set twice, L delta once, the corrected one
    never."""
    import tac2023_alanwar_lipschitz as rep

    def holds(s, exact):
        return s[0] <= exact[0] + 1e-12 and s[1] >= exact[1] - 1e-12

    (_, half, full, fixed, exact), (_, half2, full2, fixed2, exact2) = rep.counterexamples()
    assert exact == pytest.approx((-1 / np.pi, 1 / np.pi)) and half == pytest.approx((-0.25, 0.25))
    assert not holds(half, exact) and holds(full, exact) and holds(fixed, exact)
    assert exact2 == pytest.approx((0.6, 0.6)) and full2 == pytest.approx((1, 2))
    assert not holds(half2, exact2) and not holds(full2, exact2) and holds(fixed2, exact2)
    # both maps have Lipschitz constant 1 and the second one is twice differentiable
    x = np.linspace(-1, 1.5, 200_001)
    slope = np.gradient(rep.fold(x), x)
    assert np.abs(slope).max() <= 1 + 1e-9
    assert np.abs(np.diff(slope)).max() / (x[1] - x[0]) < 31


def _system(rng):
    """A random smooth system: affine plus sines, with exact derivative bounds."""
    n, m = rng.integers(1, 3), rng.integers(0, 2)
    A = rng.uniform(-0.8, 0.8, (n, n + m))
    B, K, ph = rng.uniform(-0.4, 0.4, (n, 2)), rng.uniform(-2, 2, (2, n + m)), rng.uniform(0, 6, 2)

    def f(z):
        return z @ A.T + np.sin(z @ K.T + ph) @ B.T

    spread = np.abs(B) @ np.abs(K)
    return n, m, f, A - spread, A + spread


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("margin", ["lipschitz", "jacobian"])
def test_sets_contain_simulations(seed, margin):
    rng = np.random.default_rng(seed)
    n, m, f, J_lo, J_hi = _system(rng)
    L = np.linalg.norm(np.maximum(np.abs(J_lo), np.abs(J_hi)), axis=1)
    # noise off centre, with coupled components (one generator)
    W = Zonotope(rng.uniform(-0.05, 0.05, n), rng.uniform(-0.1, 0.1, (n, 1)))
    Z = rng.uniform(-1.5, 1.5, (300, n + m))
    beta = rng.choice([-1.0, 1.0], (300, 1))
    Xn = f(Z) + W.center + beta * W.generators.T
    X0, U = Box(-0.3 * np.ones(n), 0.3 * np.ones(n)), Box(-0.2 * np.ones(m), 0.2 * np.ones(m))
    r = lipschitz_reachable_sets(
        Z[:, :n], X0, U if m else np.zeros(0), W, 2, inputs=Z[:, n:], successors=Xn,
        margin=margin, lipschitz=L, jacobian=(J_lo, J_hi), near=None if seed % 2 else 1.0,
    )  # fmt: skip
    x = X0.sample(rng, 4000)
    dirs = rng.standard_normal((20, n))
    for k in range(1, 3):
        u = rng.uniform(-0.2, 0.2, (4000, m))
        b = rng.choice([-1.0, 1.0], (4000, 1))
        x = f(np.hstack([x, u])) + W.center + b * W.generators.T
        assert np.all((x @ dirs.T).max(axis=0) <= r.sets[k].support(dirs) + 1e-9)


def test_noise_of_different_transitions_mixes_over_the_outputs():
    """R-0099 case 2: each output has its own nearest data point, so -Z_w must become its box.
    f = 0 in two outputs that depend (with slope at most s) on different inputs."""
    W = Zonotope([0.0, 0.0], [[1.0], [1.0]])
    # the four transitions pair u = (+-1, +-1) with noise so that a fit is flat
    U = np.array([[-1.0, -1], [-1, 1], [1, -1], [1, 1]] * 2)
    X = np.zeros((8, 2)) + np.linspace(-1e-3, 1e-3, 8)[:, None] * [1, -1] ** np.arange(8)[:, None]
    X[:, 1] = X[:, 1] ** 2 * 1e3
    w = np.array([1, -1, -1, 1, -1, 1, 1, -1.0])
    Xn = np.repeat(w[:, None], 2, axis=1)
    J = (-0.5 * np.ones((2, 4)), 0.5 * np.ones((2, 4)))
    r = lipschitz_reachable_sets(
        X, np.zeros(2), np.zeros(2), W, 1, inputs=U, successors=Xn, jacobian=J
    )
    res = r.info["steps"][0]["residuals"]
    # support in (1, -1): the coupled -Z_w would contribute 0, its box contributes 2
    M, eps = r.info["steps"][0]["model"], r.info["steps"][0]["margin"]
    want = M[0, 0] - M[1, 0] + res[1][0] - res[0][1] + eps.sum() + 2
    assert r.sets[1].support(np.array([[1.0, -1.0]]))[0] == pytest.approx(want)


def test_residual_zonotope():
    Z = residual_zonotope(np.array([[0.0, 2.0], [1.0, 1.0]]), Zonotope([0.5, 0], [[1.0], [2.0]]))
    np.testing.assert_allclose(Z.center, [0.5, 1])
    b = Z.box_hull()
    np.testing.assert_allclose([b.lo, b.hi], [[-1.5, -1], [2.5, 3]])


# ---------------------------------------------------------------- interface


def _easy(**kw):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, (200, 1))
    kw = {"inputs": np.zeros((200, 0)), "successors": 0.5 * np.sin(X), **kw}
    return lipschitz_reachable_sets(X, Box([-0.2], [0.2]), np.zeros(0), None, 2, **kw)


def test_guarantee_and_info():
    r = _easy(lipschitz=0.5, domain=([-1], [1]))
    assert isinstance(r.guarantee.claim, ReachSetInclusion) and r.guarantee.results == ("R-0099",)
    names = [a.name for a in r.guarantee.assumptions]
    assert names == ["lipschitz_constants", "disturbance_bounds"]
    assert r.guarantee.assumptions[0].parameters["domain"] == {"lo": [-1.0], "hi": [1.0]}
    step = r.info["steps"][0]
    want = (0.5 + abs(step["model"][0, 1])) * step["covering_radius"]
    assert step["margin"][0] == pytest.approx(want) and step["n_data"] == 200
    r = _easy(jacobian=([[0.4]], [[0.5]]), domain=([-1], [1]))
    assert r.info["margin"] == "jacobian"
    assert r.guarantee.assumptions[0].name == "jacobian_bounds"
    printed = _easy(lipschitz=0.5, margin="printed")
    assert printed.guarantee is None
    radii = [s["covering_radius"] for s in printed.info["steps"]]
    assert radii[0] != radii[1]  # computed at every step


def test_refusals():
    with pytest.raises(ValueError, match="leaves the domain"):
        _easy(lipschitz=0.5, domain=([-0.1], [1]))
    with pytest.raises(ValueError, match="needs lipschitz"):
        _easy()
    with pytest.raises(ValueError, match="needs jacobian"):
        _easy(lipschitz=1, margin="jacobian")
    with pytest.raises(ValueError, match="J_lo <= J_hi"):
        _easy(jacobian=([[1.0]], [[0.0]]))
    for bad in (np.inf, np.nan):  # "no knowledge" must not turn into margin 0
        with pytest.raises(ValueError, match="finite"):
            _easy(jacobian=([[-0.5]], [[bad]]))
    with pytest.raises(ValueError, match="printed"):
        _easy(lipschitz=1, delta=0.1)
    with pytest.raises(ValueError, match="margin must"):
        _easy(lipschitz=1, margin="none")
    with pytest.raises(ValueError, match="finite"):
        _easy(lipschitz=np.inf)
    with pytest.raises(ValueError, match="domain must"):
        _easy(lipschitz=1, domain=([0, 0], [1, 1]))


def test_data_outside_the_domain_are_not_used():
    X = np.r_[np.linspace(-1, 1, 50), 5.0][:, None]
    Xn = np.where(X > 1, 100.0, 0.5 * X)
    r = lipschitz_reachable_sets(
        X, Box([-0.2], [0.2]), np.zeros(0), None, 1, inputs=np.zeros((51, 0)), successors=Xn,
        lipschitz=0.5, domain=([-1], [1]),
    )  # fmt: skip
    assert r.info["steps"][0]["n_data"] == 50
    assert r.sets[1].box_hull().hi[0] < 0.2


def test_sets_may_share_a_bound_with_the_domain():
    """The hull of a box turned into a zonotope can exceed the box by one rounding unit."""
    rng = np.random.default_rng(1)
    X, U = rng.uniform(-1, 1, (200, 1)), rng.uniform(-1, 1, (200, 1))
    for a in np.arange(-10, 10) / 10:
        for b in np.arange(int(10 * a) + 1, 11) / 10:
            lipschitz_reachable_sets(
                X, Box([-0.2], [0.2]), Box([a], [b]), None, 1, inputs=np.clip(U, a, b),
                successors=0.5 * X, lipschitz=1, domain=([-1, a], [1, b]), cells=10,
            )  # fmt: skip


def test_near_with_points_and_with_too_few_data():
    rng = np.random.default_rng(2)
    X, U = rng.uniform(-1, 1, (300, 1)), rng.uniform(-1, 1, (300, 1))
    kw = {"inputs": U, "successors": 0.5 * np.sin(X) + 0.1 * U, "lipschitz": 0.6}
    for X0, Uk in ((np.array([0.1]), Box([-0.2], [0.2])), (Box([0], [0.3]), np.array([0.1]))):
        r = lipschitz_reachable_sets(X, X0, Uk, None, 1, near=1.0, **kw)
        assert 3 <= r.info["steps"][0]["n_data"] < 300
        x = np.linspace(0, 0.3, 50) if isinstance(X0, Box) else 0.1
        u = 0.1 if isinstance(X0, Box) else np.linspace(-0.2, 0.2, 50)
        y, b = 0.5 * np.sin(x) + 0.1 * u, r.sets[1].box_hull()
        assert b.lo[0] <= y.min() and y.max() <= b.hi[0]
    with pytest.raises(ValueError, match="raise near"):
        lipschitz_reachable_sets(X, Box([3], [3.1]), Box([-1], [1]), None, 1, near=1.0, **kw)


# ---------------------------------------------------------------- Fig. 3(c)


def test_reactor():
    import tac2023_alanwar_lipschitz as rep

    rng = np.random.default_rng(0)
    # the derivative ranges against finite differences, attained at the corners
    J_lo, J_hi = rep.derivative_ranges()
    x = rng.uniform(rep.D_LO, rep.D_HI, (5000, 2))
    u = rep.U.sample(rng, 5000)
    for q in range(4):
        d = 1e-4 * np.eye(4)[q]
        s = (rep.f(x + d[:2], u + d[2:]) - rep.f(x - d[:2], u - d[2:])) / 2e-4
        assert np.all(s >= J_lo[:, q] - 1e-6) and np.all(s <= J_hi[:, q] + 1e-6)
    assert np.all(J_lo >= 0)  # monotone: the exact hull comes from the corners
    elo, ehi = rep.exact_hulls()
    x = rep.X0.sample(rng, 5000)
    for k in range(1, 4):
        x = rep.f(x, rep.U.sample(rng, 5000)) + rep.W.sample(rng, 5000)
        assert np.all(x >= elo[k]) and np.all(x <= ehi[k])
    # Fig. 3(c) with one fitted number, and the corrected margin with derivative bounds
    X, Uu, Xn = rep.collect(np.random.default_rng(rep.SEED))
    L = np.linalg.norm(np.maximum(np.abs(J_lo), np.abs(J_hi)), axis=1)
    fig = rep.alg6(X, Uu, Xn, margin="printed", lipschitz=L, delta=rep.FIG_DELTA, domain=None)
    lo, hi = fig.interval_hulls()
    got = np.stack([lo[1:, 0], hi[1:, 0], lo[1:, 1], hi[1:, 1]], axis=1)
    ok = np.isfinite(rep.FIG_ALG6)
    assert np.all((np.abs(got - rep.FIG_ALG6) <= [0.002, 0.002, 0.07, 0.07])[ok])
    for near in (None, 0.5):
        lo, hi = rep.alg6(X, Uu, Xn, jacobian=(J_lo, J_hi), near=near).interval_hulls()
        assert np.all(lo <= elo + 1e-12) and np.all(hi >= ehi - 1e-12)
    assert np.all((hi - lo)[-1] < 1.2 * (ehi - elo)[-1])
    assert rep.alg6(X, Uu, Xn, lipschitz=L) is None  # leaves D
