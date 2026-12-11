"""Tests of ddma.numerics.certificates (quadratic decay certificates from LMIs)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.numerics.certificates import (  # noqa: E402
    CertificateError,
    check_quadratic_decay,
    positive_part,
    quadratic_decay_certificate,
    sdp_available,
)


def _stable_ct(seed=0, n=5):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return A - (np.max(np.linalg.eigvals(A).real) + 1.0) * np.eye(n), rng.normal(size=(2, n))


def _stable_dt(seed=0, n=5, radius=0.8):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(n, n))
    return radius * A / np.max(np.abs(np.linalg.eigvals(A))), rng.normal(size=(2, n))


def test_positive_part():
    S = np.diag([2.0, -1.0, 0.0])
    np.testing.assert_allclose(positive_part(S), np.diag([2.0, 0.0, 0.0]))


@pytest.mark.parametrize("time", ["continuous", "discrete"])
def test_lyapunov_certificate_holds(time):
    A, C = _stable_ct() if time == "continuous" else _stable_dt()
    margin = -np.max(np.linalg.eigvals(A).real) if time == "continuous" else None
    rate = margin / 2 if time == "continuous" else 0.9
    cert = quadratic_decay_certificate(A, C, rate, time=time)
    ok, (m1, m2) = check_quadratic_decay(cert.M, A, C, rate, time)
    assert ok and cert.method == "lyapunov"
    # the norm bounds the output and decays along trajectories
    rng = np.random.default_rng(3)
    for _ in range(20):
        x = rng.normal(size=A.shape[0])
        assert np.linalg.norm(C @ x) <= cert.norm(x) * (1 + 1e-9)
        if time == "discrete":
            assert cert.norm(A @ x) <= rate * cert.norm(x) * (1 + 1e-9)
    L = cert.factor()
    np.testing.assert_allclose(L.T @ L, cert.M, atol=1e-9 * np.linalg.norm(cert.M))


def test_rate_outside_admissible_interval_is_refused():
    A, C = _stable_ct()
    margin = -np.max(np.linalg.eigvals(A).real)
    with pytest.raises(CertificateError, match="Hurwitz"):
        quadratic_decay_certificate(A, C, 1.01 * margin)
    A, C = _stable_dt(radius=0.8)
    with pytest.raises(CertificateError, match="spectral radius"):
        quadratic_decay_certificate(A, C, 0.5, time="discrete")


def test_check_rejects_a_wrong_matrix():
    A, C = _stable_ct()
    ok, (m1, _) = check_quadratic_decay(0.5 * C.T @ C, A, C, 0.1, "continuous")
    assert not ok and m1 < 0


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")
def test_sdp_certificate_no_larger_trace_than_lyapunov():
    A, C = _stable_ct(seed=4, n=4)
    rate = -np.max(np.linalg.eigvals(A).real) / 2
    lyap = quadratic_decay_certificate(A, C, rate)
    sdp = quadratic_decay_certificate(A, C, rate, method="sdp")
    assert sdp.info["status"].startswith("optimal")
    assert np.trace(sdp.M) <= np.trace(lyap.M) * (1 + 1e-6)


# ----------------------------------------------------------------------------- shared work


def _reference_lyapunov(A, C, rate, time):
    """The Lyapunov certificate as SciPy's own solvers give it (the pre-cache code path)."""
    import scipy.linalg as la

    CtC = C.T @ C
    if time == "continuous":
        As = A + rate * np.eye(A.shape[0])
        N = la.solve_continuous_lyapunov(As.T, -positive_part(As.T @ CtC + CtC @ As))
    else:
        Qp = positive_part(A.T @ CtC @ A - rate**2 * CtC)
        N = la.solve_discrete_lyapunov((A / rate).T, Qp / rate**2)
    return CtC + (N + N.T) / 2


@pytest.mark.parametrize("time", ["continuous", "discrete"])
@pytest.mark.parametrize("n,p", [(12, 1), (12, 3), (5, 2), (4, 3)])
def test_schur_lyapunov_matches_scipy(time, n, p):
    from ddma.numerics.certificates import _lyapunov, _stability_margin

    rng = np.random.default_rng(n + p)
    A = rng.normal(size=(n, n))  # complex eigenvalues: 2 x 2 blocks in the Schur form
    if time == "continuous":
        A = A - (np.max(np.linalg.eigvals(A).real) + 0.5) * np.eye(n)
    else:
        A = 0.9 * A / np.max(np.abs(np.linalg.eigvals(A)))
    C = rng.normal(size=(p, n))
    m = _stability_margin(A, time)
    rates = (
        m * np.array([0.1, 0.5, 0.95])
        if time == "continuous"
        else m + (1 - m) * np.array([0.05, 0.5, 0.95])
    )
    for r in rates:  # the second and later rates reuse the cached Schur form
        M = _lyapunov(A, C, r, time)
        ref = _reference_lyapunov(A, C, r, time)
        assert np.allclose(M, ref, rtol=1e-8, atol=1e-10 * np.abs(ref).max())
        assert check_quadratic_decay(M, A, C, r, time)[0]


def test_lowrank_positive_part_matches_eigen_split():
    from ddma.numerics.certificates import _positive_part_lowrank

    rng = np.random.default_rng(3)
    G = rng.normal(size=(9, 4))
    S = np.diag([1.0, 2.0, -0.5, -3.0])
    assert np.allclose(_positive_part_lowrank(G, S), positive_part(G @ S @ G.T), atol=1e-12)


def test_spectral_cache_is_keyed_by_the_matrix():
    from ddma.numerics import certificates as cert

    A, _ = _stable_ct(4, 6)
    e1 = cert._spectral_entry(A)
    assert cert._spectral_entry(A.copy()) is e1  # equal content: same entry
    B = A.copy()
    B[0, 0] += 1e-12
    assert cert._spectral_entry(B) is not e1  # any change: a new entry
    T, U = cert._schur(A)
    assert np.allclose(U @ T @ U.T, A)
    assert np.allclose(np.sort_complex(cert._eigvals(A)), np.sort_complex(np.linalg.eigvals(A)))
    for k in range(cert._SPECTRAL_SIZE + 2):  # bounded size, oldest dropped first
        cert._spectral_entry(A + k + 1.0)
    assert len(cert._SPECTRAL_CACHE) == cert._SPECTRAL_SIZE
    assert cert._spectral_entry(A) is not e1


def test_schur_lyapunov_near_minus_rate_and_read_only_cache():
    from ddma.numerics import certificates as cert

    rng = np.random.default_rng(11)
    Q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    A = Q @ np.diag(np.r_[-0.95, np.linspace(-0.5, 0.6, 11)]) @ Q.T  # eigenvalue near -rate
    C = rng.normal(size=(1, 12))
    for r in (0.95 + 1e-6, 0.95 + 1e-3):  # ill-conditioned bilinear map, then a mild one
        M = cert._lyapunov(A, C, r, "discrete")
        ref = _reference_lyapunov(A, C, r, "discrete")
        assert np.allclose(M, ref, rtol=1e-6, atol=1e-8 * np.abs(ref).max())
        assert check_quadratic_decay(M, A, C, r, "discrete")[0]
    T, U = cert._schur(A)
    with pytest.raises(ValueError):
        T[0, 0] = 1.0  # shared cached arrays are read-only
