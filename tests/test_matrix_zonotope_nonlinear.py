"""Data-driven reachability of polynomial systems (Alanwar et al. 2023, Sec. V-A, R-0092)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, ConstrainedMatrixZonotope, MatrixZonotope, Zonotope
from ddma.methods.matrix_zonotope_nonlinear import (
    MonomialBasis,
    PolynomialOracle,
    consistent_coefficients,
    consistent_coefficients_constrained,
    contains_coefficients,
    polynomial_guarantee,
    polynomial_reach_step,
    polynomial_reachable_sets,
)
from ddma.methods.matrix_zonotope_reachability import (
    consistent_models,
    reachable_sets,
    with_side_information,
)

pytest.importorskip("scipy")

REPRO = Path(__file__).resolve().parents[1] / "reproductions"


# ---------------------------------------------------------------- a small scalar-input system


def cubic(x, u):
    """x1+ = 0.5 x1 - 0.2 x1^3 + u, x2+ = 0.3 x2 + 0.4 x1 x2 (signs of x mixed)."""
    return np.stack(
        [0.5 * x[:, 0] - 0.2 * x[:, 0] ** 3 + u[:, 0], 0.3 * x[:, 1] + 0.4 * x[:, 0] * x[:, 1]],
        axis=1,
    )


CUBIC_BASIS = MonomialBasis([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [3, 0, 0]], 2)
CUBIC_THETA = np.array([[0, 0.5, 0, 1, 0, -0.2], [0, 0, 0.3, 0, 0.4, 0]])


def cubic_data(rng, T, w):
    X = rng.uniform(-1, 1, (T, 2))
    U = rng.uniform(-0.5, 0.5, (T, 1))
    return X, U, cubic(X, U) + rng.uniform(-w, w, (T, 2))


# ---------------------------------------------------------------- monomials


def test_basis_up_to_degree():
    B = MonomialBasis.up_to_degree(2, 2, 2)
    assert len(B) == 15 and B.degree == 2 and (B.n_x, B.n_u, B.n_z) == (2, 2, 4)
    assert B.names()[:5] == ["1", "x1", "x2", "u1", "u2"]
    assert set(B.names()) == {
        "1", "x1", "x2", "u1", "u2", "x1^2", "x2^2", "u1^2", "u2^2",
        "x1 x2", "u1 u2", "x1 u1", "x1 u2", "x2 u1", "x2 u2",
    }  # fmt: skip
    assert len(MonomialBasis.up_to_degree(3, 1, 3)) == 35  # binom(7, 3)
    assert MonomialBasis.up_to_degree(1, 0, 0).names() == ["1"]


def test_basis_refuses_bad_input():
    with pytest.raises(ValueError, match="twice"):
        MonomialBasis([[0, 1], [0, 1]], 1)
    with pytest.raises(ValueError, match="non-negative integers"):
        MonomialBasis([[0.5, 1]], 1)
    with pytest.raises(ValueError, match="non-negative integers"):
        MonomialBasis([[-1, 1]], 1)
    with pytest.raises(ValueError, match="n_x"):
        MonomialBasis([[1, 1]], 3)
    with pytest.raises(ValueError, match="coordinates"):
        MonomialBasis([[1, 1]], 1).evaluate([[1.0, 2.0, 3.0]])


def test_monomial_values_and_derivatives():
    B = MonomialBasis.up_to_degree(2, 1, 3)
    rng = np.random.default_rng(0)
    z = rng.uniform(-2, 2, (20, 3))
    H = B.evaluate(z)
    j = B.names().index("x1^2 x2")
    np.testing.assert_allclose(H[:, j], z[:, 0] ** 2 * z[:, 1])
    dlo, dhi = B.derivative_interval(z, z)  # degenerate boxes: the derivative itself
    np.testing.assert_allclose(dlo, dhi)
    eps = 1e-6
    for i in range(3):
        e = np.zeros(3)
        e[i] = eps
        fd = (B.evaluate(z + e) - B.evaluate(z - e)) / (2 * eps)
        np.testing.assert_allclose(dlo[:, :, i], fd, atol=1e-7)


def test_monomial_ranges_are_exact():
    """The range of each monomial on a box is attained: a dense grid with the end points and 0
    fills it, whatever the signs."""
    B = MonomialBasis.up_to_degree(2, 0, 4)
    for lo, hi in (([-1.0, 0.5], [2.0, 1.5]), ([-2.0, -1.0], [-0.5, 1.0]), ([0.0, -3.0], [1, -1])):
        a = [np.unique(np.r_[np.linspace(p, q, 41), 0.0 if p <= 0 <= q else p])
             for p, q in zip(lo, hi)]  # fmt: skip
        H = B.evaluate(np.stack(np.meshgrid(*a), axis=-1).reshape(-1, 2))
        hlo, hhi = B.interval(lo, hi)
        np.testing.assert_allclose(hlo[0], H.min(axis=0), atol=1e-12)
        np.testing.assert_allclose(hhi[0], H.max(axis=0), atol=1e-12)


# ---------------------------------------------------------------- coefficients


def test_linear_monomials_give_the_linear_method():
    """h(z) = z is Alg. 1; the sets of models are equal, and the reachable sets of Alg. 5
    contain those of Alg. 1 (Alg. 5 takes interval hulls first)."""
    rng = np.random.default_rng(1)
    A, Bu = np.array([[0.8, 0.2], [-0.1, 0.7]]), np.array([[0.0], [1.0]])
    X, U = rng.uniform(-1, 1, (15, 2)), rng.uniform(-1, 1, (15, 1))
    W = Box([-0.01, -0.01], [0.01, 0.01])
    Xn = X @ A.T + U @ Bu.T + rng.uniform(-0.01, 0.01, (15, 2))
    B = MonomialBasis(np.eye(3, dtype=int), 2)
    M1, M5 = consistent_models(X, W, U, Xn), consistent_coefficients(X, W, B, U, Xn)
    np.testing.assert_allclose(M5.center, M1.center, atol=1e-12)
    np.testing.assert_allclose(M5.generators, M1.generators, atol=1e-12)
    X0, Us = Box([0.4, 0.4], [0.6, 0.6]), Box([-0.1], [0.1])
    lo1, hi1 = reachable_sets(M1, X0, Us, W, 3).interval_hulls()
    lo5, hi5 = polynomial_reachable_sets(M5, B, X0, Us, W, 3).interval_hulls()
    np.testing.assert_allclose([lo5[1], hi5[1]], [lo1[1], hi1[1]], atol=1e-12)  # X0 is a box
    assert np.all(lo5 <= lo1 + 1e-12) and np.all(hi5 >= hi1 - 1e-12)


def test_true_coefficients_in_every_set():
    rng = np.random.default_rng(2)
    X, U, Xn = cubic_data(rng, 25, 0.02)
    W = Box([-0.02, -0.02], [0.02, 0.02])
    M = consistent_coefficients(X, W, CUBIC_BASIS, U, Xn)
    N = consistent_coefficients_constrained(X, W, CUBIC_BASIS, U, Xn)
    R = np.abs(CUBIC_THETA) + 0.01
    Ns = with_side_information(N, np.eye(2), np.zeros((2, 6)), R)
    for S in (M, N, Ns):
        assert contains_coefficients(S, CUBIC_THETA)
        assert not contains_coefficients(S, CUBIC_THETA + 10.0)
    assert isinstance(M, MatrixZonotope) and N.n_constraints > 0
    # the sign slip of the authors' code (F-188) loses the true coefficients
    slip = ConstrainedMatrixZonotope(N.center, -N.generators, N.A, N.b)
    assert not contains_coefficients(slip, CUBIC_THETA)


def test_exact_data_give_the_exact_coefficients():
    rng = np.random.default_rng(3)
    X, U, Xn = cubic_data(rng, 20, 0.0)
    M = consistent_coefficients(X, None, CUBIC_BASIS, U, Xn)
    np.testing.assert_allclose(M.center, CUBIC_THETA, atol=1e-12)
    assert contains_coefficients(M, CUBIC_THETA)
    assert not contains_coefficients(M, CUBIC_THETA + 1e-3)


def test_membership_with_very_small_generators():
    """A member whose entries are known to 1e-8: the test must scale the entries (the linear
    program's own tolerance is about 1e-7)."""
    rng = np.random.default_rng(4)
    G = rng.uniform(-1, 1, (30, 2, 3)) * np.array([1e-9, 1e-4, 1.0])
    A = rng.normal(size=(20, 30))
    beta = rng.uniform(-0.99, 0.99, 30)
    S = ConstrainedMatrixZonotope(np.ones((2, 3)), G, A, A @ beta)
    member = np.ones((2, 3)) + np.einsum("q,qij->ij", beta, G)
    assert contains_coefficients(S, member)
    far = np.zeros((2, 3))
    far[:, 0] = 1e-7  # far outside in units of the spread 1e-9
    assert not contains_coefficients(S, member + far)
    with pytest.raises(ValueError, match="shape"):
        contains_coefficients(S, np.ones((2, 2)))


def test_refusals():
    rng = np.random.default_rng(5)
    X, U, Xn = cubic_data(rng, 25, 0.01)
    W = Box([-0.01, -0.01], [0.01, 0.01])
    with pytest.raises(ValueError, match="Omega.*rank"):
        consistent_coefficients(X[:4], W, CUBIC_BASIS, U[:4], Xn[:4])
    with pytest.raises(ValueError, match="2 states and 1 inputs"):
        consistent_coefficients(X, W, MonomialBasis.up_to_degree(3, 1, 1), U, Xn)
    # a basis without x1^3 cannot explain the data within the noise bound
    B = MonomialBasis(CUBIC_BASIS.exponents[:-1], 2)
    with pytest.raises(ValueError, match="inconsistent with the noise bound"):
        consistent_coefficients_constrained(X, W, B, U, Xn)
    M = consistent_coefficients(X, W, CUBIC_BASIS, U, Xn)
    X0, Us = Box([0, 0], [0.1, 0.1]), Box([0], [0.1])
    with pytest.raises(ValueError, match="columns"):
        polynomial_reachable_sets(M, B, X0, Us, W, 1)
    other = MonomialBasis(CUBIC_BASIS.exponents[::-1], 2)
    with pytest.raises(ValueError, match="other monomials"):
        polynomial_reachable_sets(M, other, X0, Us, W, 1)
    with pytest.raises(ValueError, match="steps"):
        polynomial_reachable_sets(M, CUBIC_BASIS, X0, Us, W, -1)


# ---------------------------------------------------------------- reachable sets


@pytest.mark.parametrize("kind", ["Alg. 5", "Alg. 2", "Alg. 3"])
def test_trajectories_stay_in_the_sets(kind):
    rng = np.random.default_rng(6)
    X, U, Xn = cubic_data(rng, 25, 0.01)
    W = Box([-0.01, -0.01], [0.01, 0.01])
    if kind == "Alg. 5":
        S = consistent_coefficients(X, W, CUBIC_BASIS, U, Xn)
    else:
        S = consistent_coefficients_constrained(X, W, CUBIC_BASIS, U, Xn)
        if kind == "Alg. 3":
            R = np.abs(CUBIC_THETA) + 0.01
            S = with_side_information(S, np.eye(2), np.zeros((2, 6)), R)
    X0, Us = Box([-0.3, 0.2], [0.4, 0.5]), [Box([-0.1], [0.1]), Box([0.2], [0.3])]
    r = polynomial_reachable_sets(S, CUBIC_BASIS, X0, Us, W, 2, order=30)
    lo, hi = r.interval_hulls()
    x = X0.sample(rng, 4000)
    for k in range(2):
        x = cubic(x, Us[k].sample(rng, 4000)) + W.sample(rng, 4000)
        assert np.all(x >= lo[k + 1] - 1e-9) and np.all(x <= hi[k + 1] + 1e-9)
    # points of the sets themselves, not only of their hulls (a few: linear programs)
    assert np.all(r.sets[-1].to_constrained().contains(x[:10]) if kind == "Alg. 5"
                  else r.sets[-1].contains(x[:10]))  # fmt: skip


def test_guarantee():
    rng = np.random.default_rng(7)
    X, U, Xn = cubic_data(rng, 25, 0.01)
    W = Box([-0.01, -0.01], [0.01, 0.01])
    N = consistent_coefficients_constrained(X, W, CUBIC_BASIS, U, Xn)
    Ns = with_side_information(N, np.eye(2), np.zeros((2, 6)), np.abs(CUBIC_THETA) + 0.1)
    X0, Us = Box([0, 0], [0.1, 0.1]), Box([0], [0.1])
    r = polynomial_reachable_sets(Ns, CUBIC_BASIS, X0, Us, W, 1)
    g = r.guarantee
    names = [a.name for a in g.assumptions]
    assert names[0] == "polynomial_system" and "linear_system" not in names
    assert "side_information" in names and g.results == ("R-0092",)
    assert "Algorithm 3" in g.note and r.info["algorithm"] == "3 (polynomial)"
    assert g.claim.horizon == 1
    M = consistent_coefficients(X, W, CUBIC_BASIS, U, Xn)
    wide = Box([-0.05, -0.05], [0.05, 0.05])
    g = polynomial_reachable_sets(M, CUBIC_BASIS, X0, Us, wide, 2).guarantee
    assert "Algorithm 5" in g.note
    assert "data_disturbance_bounds" in [a.name for a in g.assumptions]  # two noise bounds
    again = polynomial_guarantee(M, 2, Zonotope.from_box(wide), CUBIC_BASIS, "1")
    assert again.to_dict() == g.to_dict()


# ---------------------------------------------------------------- oracle


@pytest.mark.parametrize("mean_value", [False, True])
def test_oracle(mean_value):
    rng = np.random.default_rng(8)
    X, U, Xn = cubic_data(rng, 25, 0.01)
    W = Box([-0.01, -0.01], [0.01, 0.01])
    M = consistent_coefficients(X, W, CUBIC_BASIS, U, Xn)
    oracle = PolynomialOracle(M, CUBIC_BASIS, W, mean_value=mean_value)
    lo = rng.uniform(-1, 0.8, (30, 2))
    hi = lo + rng.uniform(0, 0.4, (30, 2))
    u = rng.uniform(-0.5, 0.5, (30, 1))
    ylo, yhi = oracle.box_image(lo, hi, u)
    for i in range(30):
        x = rng.uniform(lo[i], hi[i], (500, 2))
        y = cubic(x, np.repeat(u[i : i + 1], 500, axis=0)) + W.sample(rng, 500)
        assert np.all(y >= ylo[i] - 1e-12) and np.all(y <= yhi[i] + 1e-12)
        # every matrix of the set, not only the true one
        T = M.center + np.einsum("q,qij->ij", rng.choice([-1, 1], M.n_generators), M.generators)
        y = CUBIC_BASIS.evaluate(np.hstack([x, np.repeat(u[i : i + 1], 500, axis=0)])) @ T.T
        assert np.all(y >= ylo[i] - 1e-12) and np.all(y <= yhi[i] + 1e-12)
        if not mean_value:  # the closed form is the hull of the step of Alg. 5
            S = polynomial_reach_step(M, CUBIC_BASIS, Box(lo[i], hi[i]), u[i], W).box_hull()
            np.testing.assert_allclose([ylo[i], yhi[i]], [S.lo, S.hi], atol=1e-12)
    a = oracle.assumption()
    assert "polynomial_system" in a.parameters and not a.certified


def test_mean_value_form_is_never_wider_and_sees_cancellation():
    """x+ = x - x^2 near x = 1/2, where the slope vanishes: the natural form of Alg. 5 bounds
    x and x^2 as if independent (width 2 r + 4 c r), the mean value form is of order r^2."""
    B = MonomialBasis([[1], [2]], 1)
    M = MatrixZonotope(np.array([[1.0, -1.0]]))
    lo, hi = np.array([[0.49]]), np.array([[0.51]])
    u = np.zeros((1, 0))
    nlo, nhi = PolynomialOracle(M, B, None).box_image(lo, hi, u)
    mlo, mhi = PolynomialOracle(M, B, None, mean_value=True).box_image(lo, hi, u)
    assert np.all(mlo >= nlo) and np.all(mhi <= nhi)
    np.testing.assert_allclose((nhi - nlo).item(), 0.04, atol=1e-12)
    np.testing.assert_allclose((mhi - mlo).item(), 4e-4, atol=1e-12)


def test_oracle_chunks_agree(monkeypatch):
    import ddma.methods.matrix_zonotope_nonlinear as mod

    rng = np.random.default_rng(9)
    X, U, Xn = cubic_data(rng, 25, 0.01)
    M = consistent_coefficients(X, Box([-0.01] * 2, [0.01] * 2), CUBIC_BASIS, U, Xn)
    oracle = PolynomialOracle(M, CUBIC_BASIS, None, mean_value=True)
    lo = rng.uniform(-1, 0.8, (17, 2))
    u = rng.uniform(-0.5, 0.5, (17, 1))
    one = oracle.box_image(lo, lo + 0.1, u)
    monkeypatch.setattr(mod, "_CHUNK", 1000)
    np.testing.assert_allclose(oracle.box_image(lo, lo + 0.1, u), one, atol=1e-13)


def test_oracle_needs_an_unconstrained_set():
    rng = np.random.default_rng(10)
    X, U, Xn = cubic_data(rng, 25, 0.01)
    N = consistent_coefficients_constrained(X, Box([-0.01] * 2, [0.01] * 2), CUBIC_BASIS, U, Xn)
    with pytest.raises(ValueError, match="without constraints"):
        PolynomialOracle(N, CUBIC_BASIS, None)


# ---------------------------------------------------------------- the paper's example


def test_paper_example(monkeypatch):
    """Fig. 3(b): Alg. 5 on eq. (57). The exact interval hulls are inside at every step and the
    step-3 set has the figure's size (its random data are the authors')."""
    monkeypatch.syspath_prepend(str(REPRO))
    sys.modules.pop("tac2023_alanwar_polynomial", None)
    import tac2023_alanwar_polynomial as rep

    X, U, Xn = rep.collect(np.random.default_rng(rep.SEED))
    M = consistent_coefficients(X, rep.W, rep.BASIS, U, Xn)
    assert contains_coefficients(M, rep.true_coefficients())
    lo, hi = polynomial_reachable_sets(
        M, rep.BASIS, rep.X0, rep.U, rep.W, 3, order=rep.ORDER
    ).interval_hulls()
    elo, ehi = rep.exact_hulls()
    assert np.all(lo <= elo) and np.all(hi >= ehi)
    fig = np.array(rep.FIG_ALG5).T
    np.testing.assert_allclose([lo[-1], hi[-1]], fig, atol=0.06)
    blo, bhi, _ = rep.bounded_derivative_hulls(X, U, Xn)
    assert np.all(blo <= elo) and np.all(bhi >= ehi)
    # the exact hull against simulations from X0
    rng = np.random.default_rng(0)
    x = rep.X0.sample(rng, 5000)
    for k in range(1, 4):
        x = rep.f_p(x, rep.U.sample(rng, 5000)) + rep.W.sample(rng, 5000)
        assert np.all(x >= elo[k]) and np.all(x <= ehi[k])


def test_mean_value_box_is_never_inverted_by_rounding():
    """Noise-free data and an output that does not depend on the state: both boxes have width
    about 0 and centres that differ by rounding, and their cut could come out empty."""
    basis = MonomialBasis.up_to_degree(2, 1, 2)
    edges = np.linspace(-1, 1, 21)
    lo = np.array([[a, b] for a in edges[:-1] for b in edges[:-1]])
    hi = lo + 0.1
    for seed in range(10):
        rng = np.random.default_rng(seed)
        X, U = rng.uniform(-1, 1, (100, 2)), rng.uniform(-1, 1, (100, 1))
        Xn = np.stack([U[:, 0], 0.5 * X[:, 0] + X[:, 1] ** 2 - 0.5], axis=1)
        M = consistent_coefficients(X, None, basis, U, Xn)
        oracle = PolynomialOracle(M, basis, None, mean_value=True)
        for u in np.linspace(-1, 1, 5):
            ylo, yhi = oracle.box_image(lo, hi, np.full((len(lo), 1), u))
            assert np.all(ylo <= yhi)
            np.testing.assert_allclose(ylo[:, 0], u, atol=1e-12)


def test_noise_free_oracle_works_in_chunks(monkeypatch):
    """Without noise there are no generators; the chunks then follow the monomials."""
    from ddma.methods import matrix_zonotope_nonlinear as mod

    basis = MonomialBasis.up_to_degree(1, 1, 2)
    rng = np.random.default_rng(0)
    X, U = rng.uniform(-1, 1, (30, 1)), rng.uniform(-1, 1, (30, 1))
    M = consistent_coefficients(X, None, basis, U, X**2 + U)
    oracle = PolynomialOracle(M, basis, None, mean_value=True)
    lo = np.linspace(-1, 0.9, 50)[:, None]
    whole = oracle.box_image(lo, lo + 0.1, np.zeros((50, 1)))
    sizes = []
    boxes = PolynomialOracle._boxes
    monkeypatch.setattr(mod, "_CHUNK", 10 * len(basis) * 2)
    monkeypatch.setattr(
        PolynomialOracle,
        "_boxes",
        lambda self, a, b, c: sizes.append(len(a)) or boxes(self, a, b, c),
    )
    parts = oracle.box_image(lo, lo + 0.1, np.zeros((50, 1)))
    assert sizes == [10] * 5
    np.testing.assert_allclose(parts, whole, atol=1e-14)


def test_units_of_the_data_do_not_matter_to_the_rank_check():
    basis = MonomialBasis.up_to_degree(1, 1, 2)
    rng = np.random.default_rng(1)
    X, U = rng.uniform(-1, 1, (50, 1)), rng.uniform(-1e-7, 1e-7, (50, 1))
    Theta = rng.uniform(-1, 1, (1, len(basis)))
    w = rng.uniform(-1e-3, 1e-3, (50, 1))
    Xn = basis.evaluate(np.hstack([X, U])) @ Theta.T + w
    W = ([-1e-3], [1e-3])
    for build in (consistent_coefficients, consistent_coefficients_constrained):
        assert contains_coefficients(build(X, W, basis, U, Xn), Theta)


@pytest.mark.parametrize("compress", [True, False])
def test_constrained_set_without_noise(compress):
    basis = MonomialBasis.up_to_degree(1, 1, 2)
    rng = np.random.default_rng(2)
    X, U = rng.uniform(-1, 1, (30, 1)), rng.uniform(-1, 1, (30, 1))
    Xn = X**2 + U
    M = consistent_coefficients_constrained(X, None, basis, U, Xn, compress=compress)
    np.testing.assert_allclose(basis.evaluate(np.hstack([X, U])) @ M.center.T, Xn, atol=1e-12)
    with pytest.raises(ValueError, match="inconsistent"):
        consistent_coefficients_constrained(X, None, basis, U, X**3 + U, compress=compress)


# ---------------------------------------------------------------- comparison harness


@pytest.mark.parametrize("entry", ["lotka_volterra_2d", "lotka_volterra_2d_euler", "acc2d_l4dc",
                                   "lorenz_tac"])  # fmt: skip
def test_declared_degree_is_right(entry):
    """The degree declared for an entry: a fit with all monomials of that degree is exact, and
    one of degree 1 is not."""
    from ddma import benchmarks
    from ddma.comparison import knowledge

    b = benchmarks.get(entry)
    d = knowledge(b).polynomial_degree
    rng = np.random.default_rng(0)
    X, U = b.sets["X"].sample(rng, 200), b.sets["U"].sample(rng, 200)
    Y = b.system.step(X, U, np.zeros((200, b.system.n_w or 0)))
    for degree, exact in ((d, True), (1, False)):
        H = MonomialBasis.up_to_degree(X.shape[1], U.shape[1], degree).evaluate(np.hstack([X, U]))
        H = H / np.abs(H).max(axis=0)
        fit = H @ np.linalg.lstsq(H, Y, rcond=None)[0]
        assert (np.abs(fit - Y).max() < 1e-9) == exact


def test_harness_run():
    from ddma.comparison import compare

    names = [f"ddma.matrix_zonotope.polynomial{s}.safety" for s in ("", ".mean_value")]
    res = compare(["lotka_volterra_2d"], names)
    natural, mean = (r.metrics for r in res.runs)
    for m in (natural, mean):
        assert m["invariance_violation_rate"] == 0 and m["n_samples"] == 100
    assert 0.3 < natural["safe_set_fraction"] < mean["safe_set_fraction"]


def test_harness_refuses_entries_without_a_degree():
    from ddma.comparison import compare

    res = compare(["thermal_two_zone"], ["ddma.matrix_zonotope.polynomial.safety"])
    assert all(r.status != "ok" for r in res.runs)
