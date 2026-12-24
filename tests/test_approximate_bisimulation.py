"""Tests of ddma.methods.approximate_bisimulation (Girard and Pappas 2007) and its reproduction."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, ContinuousTime, DiscreteTime, Distance, LinearSystem  # noqa: E402
from ddma.methods.approximate_bisimulation import (  # noqa: E402
    LevelSetWitness,
    approximate_bisimulation,
    max_quadratic_on_box,
    projection,
    projection_bisimulation,
    spectral_projection,
)
from ddma.numerics.certificates import CertificateError  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def repro():
    sys.path.insert(0, str(ROOT / "reproductions"))
    try:
        yield importlib.import_module("automatica2007_girard")
    finally:
        sys.path.remove(str(ROOT / "reproductions"))


def _free(n):
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _sys(A, B, C, U, X0, time):
    A = np.atleast_2d(np.asarray(A, float))
    return LinearSystem(
        A=A, B=np.atleast_2d(B), C=np.atleast_2d(C), state_space=_free(A.shape[0]),
        input_space=U, initial=X0, time=time,
    )  # fmt: skip


def _random_dt(seed=0, n=6, m=1, p=1, radius=0.85):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    A = radius * A / np.max(np.abs(np.linalg.eigvals(A)))
    X0 = Box(-np.ones(n), np.ones(n))
    return _sys(A, rng.normal(size=(n, m)), rng.normal(size=(p, n)), Box(-np.ones(m), np.ones(m)),
                X0, DiscreteTime())  # fmt: skip


def test_max_quadratic_on_box_exact_and_bound():
    rng = np.random.default_rng(0)
    R = rng.normal(size=(5, 5))
    Q = R.T @ R
    box = Box([-1, 0, 0.5, -2, 1], [1, 0.3, 0.5, 1, 2])
    val, exact = max_quadratic_on_box(Q, box)
    assert exact
    pts = box.sample(rng, 2000)
    assert np.max(np.einsum("ij,jk,ik->i", pts, Q, pts)) <= val * (1 + 1e-12)
    bound, exact2 = max_quadratic_on_box(Q, box, max_vertices=2)
    assert not exact2 and bound >= val * (1 - 1e-12)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_projection_precision_holds_on_simulated_runs(seed):
    """Discrete time, same input: every simulated output error stays below delta."""
    s = _random_dt(seed)
    proj, ab = projection_bisimulation(s, 3, basis="modal")
    rng = np.random.default_rng(10 + seed)
    H, r = proj.H, proj.reduced
    worst = 0.0
    for _ in range(30):
        x = s.initial.sample(rng, 1)[0]
        xr = H @ x
        for _ in range(60):
            u = s.input_space.sample(rng, 1)[0]
            worst = max(worst, float(np.linalg.norm(s.C @ x - r.C @ xr)))
            x, xr = s.A @ x + s.B @ u, r.A @ xr + r.B @ u
    assert worst <= ab.delta * (1 + 1e-9)
    assert ab.delta == max(ab.alpha, ab.beta)


def test_spectral_projection_commutes():
    s = _random_dt(3)
    H = projection(s, 2, basis="dominant").H
    A2 = H @ s.A @ np.linalg.pinv(H)
    np.testing.assert_allclose(H @ s.A, A2 @ H, atol=1e-10)
    with pytest.raises(ValueError, match="surjective"):
        projection(s, basis=np.vstack([H[0], H[0]]))


def test_game_matching_and_abstraction_record():
    """Example 4.7 of the paper, searched by ddma: inputs ignored by the abstraction."""
    ct = ContinuousTime()
    s1 = _sys([[-1.0]], [[1.0]], [[1.0]], Box([-1], [1]), Box([0], [0.5]), ct)
    s2 = _sys([[-1.0]], [[0.0]], [[1.0]], Box([0], [0]), Box([0], [0.5]), ct)
    ab = approximate_bisimulation(s1, s2)
    assert 1.0 <= ab.delta < 1.1
    a = ab.as_abstraction()
    rel = a.relation
    assert rel.kind == "simulation" and rel.two_sided and rel.interface is None
    assert isinstance(rel.output_match, Distance) and rel.output_match.norm == "2"
    assert isinstance(rel.witness, LevelSetWitness)
    assert rel.witness.contains(np.array([0.3]), np.array([0.2]))
    # two different input sets: the minimax input bound is ddma's elementary step
    assert a.guarantee.status == "new_unproven"
    assert a.conditional()  # floating-point rounding is not certified


def test_continuous_projection_is_published_and_discrete_is_not():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(5, 5))
    A -= (np.max(np.linalg.eigvals(A).real) + 0.5) * np.eye(5)
    s = _sys(A, rng.normal(size=(5, 1)), rng.normal(size=(1, 5)), Box([-1], [1]),
             Box(-np.ones(5), np.ones(5)), ContinuousTime())  # fmt: skip
    _, ab = projection_bisimulation(s, 2, basis="modal")
    g = ab.as_abstraction().guarantee
    assert g.status == "published" and "R-0040" in g.results
    _, abd = projection_bisimulation(_random_dt(1), 2)
    assert abd.as_abstraction().guarantee.status == "new_unproven"


def test_unstable_systems_are_refused():
    ct = ContinuousTime()
    s1 = _sys([[0.5]], [[1.0]], [[1.0]], Box([-1], [1]), Box([0], [1]), ct)
    s2 = _sys([[-1.0]], [[1.0]], [[1.0]], Box([-1], [1]), Box([0], [1]), ct)
    with pytest.raises(CertificateError, match="stable"):
        approximate_bisimulation(s1, s2)


def test_spectral_projection_needs_diagonalisable():
    with pytest.raises(ValueError, match="diagonalisable"):
        spectral_projection(np.array([[-1.0, 1.0], [0.0, -1.0]]), [0])


def test_reproduction_examples(repro):
    r = repro.example_3_4()
    assert r["side1"] == pytest.approx(1 / np.sqrt(2), abs=1e-6)
    assert r["side2"] == pytest.approx(0.5, abs=1e-6)
    assert r["delta"] == pytest.approx(1 / np.sqrt(2), abs=1e-6)  # the paper states 1/2
    r = repro.example_4_7()
    assert r["alpha_printed_M"] == pytest.approx(1.0)
    r = repro.example_8_1(methods=("lyapunov",))
    assert 1.0 <= r["lyapunov"] < 1.05


def test_reproduction_heat_rod(repro):
    r = repro.heat_precisions()
    assert r[10] == pytest.approx(1.27, rel=0.02)
    assert r[20] == pytest.approx(0.32, rel=0.02)


def test_given_certificate_with_inadmissible_rate_is_refused():
    """Math review MAJOR-1: a negative rate must not fall into the rate-0 branch."""
    from ddma.methods.approximate_bisimulation import bisimulation_function
    from ddma.numerics.certificates import QuadraticCertificate

    ct = ContinuousTime()
    s = _sys([[1.0]], [[0.0]], [[1.0]], Box([0], [0]), Box([0], [1]), ct)
    M = np.array([[1.0, -1.0], [-1.0, 1.0]])
    bad = QuadraticCertificate(M, -1.0, "continuous", "given", (0.0, 0.0))
    with pytest.raises(CertificateError, match="rate"):
        bisimulation_function(s, s, certificate=bad)
    dt = _random_dt(0, n=2)
    bad = QuadraticCertificate(np.eye(4), 1.5, "discrete", "given", (0.0, 0.0))
    with pytest.raises(CertificateError, match="rate"):
        bisimulation_function(dt, dt, certificate=bad)


def test_paper_setting_only_is_published():
    """Shared input between two systems that are not a projection: new, not published."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(4, 4))
    A -= (np.max(np.linalg.eigvals(A).real) + 0.5) * np.eye(4)
    U, X0 = Box([-1], [1]), Box(-np.ones(4), np.ones(4))
    s1 = _sys(A, rng.normal(size=(4, 1)), rng.normal(size=(1, 4)), U, X0, ContinuousTime())
    s2 = _sys([[-1.0]], [[1.0]], [[1.0]], U, Box([-1], [1]), ContinuousTime())
    ab = approximate_bisimulation(s1, s2, matching="same_input")
    assert not ab.is_projection()
    assert ab.as_abstraction().guarantee.status == "new_unproven"


def test_rates_array_and_pairing_with_x2():
    s = _random_dt(seed=3, n=4)
    proj, ab = projection_bisimulation(s, 2, basis="modal", rates=np.linspace(0.9, 0.99, 3))
    assert np.isfinite(ab.delta)
    with pytest.raises(ValueError):
        approximate_bisimulation(s, proj.reduced, pairing=proj.H, X2=Box([-1, -1], [1, 1]))


def _ten_dim_pair(repro):
    """The 10-state example of Sec. 6.1 and its recorded projection with 7 states: without the
    modes -0.1 and those with imaginary part 8."""
    s = repro.ten_dim()
    w = np.linalg.eigvals(s.A)
    keep = np.flatnonzero((np.abs(np.abs(w.imag) - 8) > 0.5) & (np.abs(w + 0.1) > 1e-6))
    assert len(keep) == 7
    return s, projection(s, basis=spectral_projection(s.A, keep))


@pytest.mark.parametrize("objective", [None, "precision"])
def test_sdp_on_the_pairs_is_solved_to_the_end(repro, objective):
    """The precision agrees with that of a solver of another kind of accuracy (margin 100 times
    smaller), is no worse than the Lyapunov one, and both blocks hold without tolerance."""
    pytest.importorskip("cvxpy")
    s, proj = _ten_dim_pair(repro)
    kw = {"basis": proj, "rates": [0.05]}
    _, ab = projection_bisimulation(s, method="sdp", objective=objective, **kw)
    _, close = projection_bisimulation(s, method="sdp", objective=objective, margin=1e-9, **kw)
    assert ab.delta == pytest.approx(close.delta, rel=2e-3)
    if objective == "precision":
        assert ab.delta <= projection_bisimulation(s, **kw)[1].delta
    info = ab.function.certificate.info
    assert min(info["pair_margins"]) > 0
    assert info["pair_coupling"] < 1e-6


def test_sdp_on_the_pairs_holds_for_all_pairs(repro):
    """The extended function bounds the output distance and decays for x_2 different from H x_1
    too, and the precision bounds simulated runs."""
    from ddma.core import matrix_exponential

    pytest.importorskip("cvxpy")
    s, proj = _ten_dim_pair(repro)
    r = proj.reduced
    _, ab = projection_bisimulation(
        s, basis=proj, method="sdp", objective="precision", rates=[0.05]
    )
    M, rng = ab.function.certificate.M, np.random.default_rng(0)
    A = np.block([[s.A, np.zeros((10, 7))], [np.zeros((7, 10)), r.A]])
    B, C = np.vstack([s.B, r.B]), np.hstack([s.C, -r.C])
    flow = matrix_exponential(np.block([[A, B], [np.zeros((1, 18))]]) * 0.1)
    for pair in (False, True):
        for _ in range(20):
            x = s.initial.lo + rng.integers(0, 2, 10) * (s.initial.hi - s.initial.lo)
            z = np.r_[x, proj.H @ x if pair else rng.normal(size=7)]
            for _ in range(100):
                bound = max(np.sqrt(z @ M @ z), ab.alpha)
                assert np.linalg.norm(C @ z) <= bound * (1 + 1e-6)
                if pair:
                    assert np.linalg.norm(C @ z) <= ab.delta
                z = (flow @ np.r_[z, rng.choice([-0.05, 0.05])])[:-1]
                assert np.sqrt(z @ M @ z) <= bound * (1 + 1e-6)


def test_sdp_without_invariant_pairs_uses_all_pairs(repro):
    """A projection with H A != A_2 H: the pairs (x, H x) are left, so the joint program runs."""
    pytest.importorskip("cvxpy")
    A = np.array([[-1.0, 0.3], [0.2, -2.0]])
    X0, U = Box([-1, -1], [1, 1]), Box([-1], [1])
    s = _sys(A, [[1.0], [0.5]], [[1.0, 0.2]], U, X0, ContinuousTime())
    _, ab = projection_bisimulation(s, basis=np.array([[1.0, 0.0]]), method="sdp", rates=[0.4])
    assert np.isfinite(ab.delta) and "pair_margins" not in ab.function.certificate.info


def _almost_exact(w):
    """A system whose weakest mode reaches the output with weight w only."""
    T = np.array([[1.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 3.0]])
    A = T @ np.diag([-0.3, -1.0, -2.0]) @ np.linalg.inv(T)
    C = np.array([[1.0, 1.0, w]]) @ np.linalg.inv(T)
    X0, U = Box([-1] * 3, [1] * 3), Box([-1], [1])
    return _sys(A, np.ones((3, 1)), C, U, X0, ContinuousTime())


@pytest.mark.parametrize("w", [1e-2, 1e-5, 1e-6, 3e-7, 1e-8])
def test_sdp_precision_is_not_below_the_error_of_an_almost_exact_projection(w):
    """The large part of the extended matrix cancels on the pairs; its rounding error must not
    make the precision smaller than the error (it was 0 for w = 1e-6). The program on all pairs,
    used for the smallest w, finds no certificate with some solver versions and processors: an
    error is no wrong answer."""
    pytest.importorskip("cvxpy")
    s = _almost_exact(w)
    proj = projection(s, 2)
    try:
        _, ab = projection_bisimulation(
            s, basis=proj, method="sdp", objective="precision", rates=[0.05, 0.2]
        )
    except CertificateError:
        assert w < 1e-2
        return
    at_start = np.abs(s.C - proj.reduced.C @ proj.H).sum()  # largest over the vertices of X0
    assert ab.delta >= at_start
    if w in (1e-2, 3e-7):
        assert ("pair_margins" in ab.function.certificate.info) == (w == 1e-2)


def test_sdp_on_the_pairs_counts_a_coupling():
    """H A_1 = A_2 H up to a relative 1e-10 only: where the error is so small that this matters,
    the pairs are not used."""
    from ddma.methods.approximate_bisimulation import _pair_certificate, _pairs_invariant

    pytest.importorskip("cvxpy")
    H, U, X = np.eye(3)[:2], Box([-1], [1]), Box([-1] * 3, [1] * 3)
    A2 = np.diag([-1e-3, -1e4])
    A1, B = np.diag([-1e-3, -1e4, -1.0]), np.ones((3, 1))
    s = _sys(A1, B, [[1.0, 0.0, 1e-8]], U, X, ContinuousTime())
    A2[0, 1] = 0.99e-6
    r = _sys(A2, H @ B, [[1.0, 0.0]], U, Box([-1] * 2, [1] * 2), ContinuousTime())
    assert _pairs_invariant(s, r, H)
    assert _pair_certificate(s, r, H, X, U, 5e-4, "continuous", True) is None


def test_a_given_certificate_is_used():
    """``certificate`` reaches the function, for both methods."""
    s = _almost_exact(1e-2)
    proj, ab = projection_bisimulation(s, 2, rates=[0.1])
    cert = ab.function.certificate
    for method in ("lyapunov", "sdp"):
        _, again = projection_bisimulation(
            s, basis=proj, rates=[0.1], method=method, certificate=cert
        )
        assert again.function.certificate is cert and again.delta == ab.delta
