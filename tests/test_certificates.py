"""Tests of ddma.certificates (quadratic decay certificates from LMIs)."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.certificates import (  # noqa: E402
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
