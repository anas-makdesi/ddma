"""Pola, Girard and Tabuada, "Approximately bisimilar symbolic models for nonlinear control
systems", Automatica 44(10), 2508-2516, 2008 (arXiv:0706.0246), and its textbook form
(Tabuada, "Verification and Control of Hybrid Systems", Springer 2009, Sec. 10.3, 11.4,
11.6), recomputed with ``ddma.methods.incremental_stability``.

1. **Book Example 10.9** (linear, no input): x' = [[-7, 1], [8, -10]] x, V(x) = ||x||,
   lambda = 7/2, eps = 0.5, tau = 0.05: (10.7) gives eta <= min{0.08027, 1}. ddma certifies
   a larger rate for the same P = I (3.757 > 3.5, the largest eigenvalue of (A + A^T)/2), so
   a slightly larger eta is allowed. The symbolic model for eta = sqrt(2)/20 on the book's
   box [-0.5, 6.5] x [-1.5, 4.5] with the exact flow (matrix exponential) is built; its
   guarantee is ``published`` (Thm. 10.8/11.14 setting).
2. **Book Example 11.15** (linear, feedback A + CK = [[-1, 1], [-1, -1]]): with the book's
   constants (gamma = 17/(4 sqrt 15), lambda = (16 - sqrt 2)/17, alpha = 15/16) (11.6) gives
   eta < 0.017 (book: "smaller than 0.017"); ddma's own constants for the same P.
3. **Paper Sec. 6, pendulum** x1' = x2, x2' = -(g/l) sin x1 - (k/m) x2 + u, g = 9.8,
   l = 5, m = 0.5, k = 3, X = [-1, 1]^2: the paper's V = 1/2 (x-y)' [[(k/m)^2, k/m],
   [k/m, 2]] (x-y) gives alpha_1 = 0.49, alpha_2 = 18.51, a = 4.04, b = 8 (recomputed), and
   the paper states beta(r, s) = 6.17 e^{-2.08 s} r. The decay rate 2.08 = a / (4 alpha_1)
   uses alpha_1 where the comparison lemma needs alpha_2 (V' <= -a/2 ||e||^2 <=
   -a/(2 alpha_2) V): with (6.2) as quoted (constant read through a text reader) the rate
   that follows is a / (4 alpha_2) = 0.055. In any case no metric can give 2.08: near the
   origin the difference of two trajectories follows the linearisation, whose slow
   eigenvalue is -0.35; ddma's simulation shows ||e(2)|| / ||e(0)|| = 0.56 > 6.17
   e^{-4.16} = 0.096 (literature erratum, MAJOR for the example: (6.3) with the stated
   parameters eps = 0.25, tau = 2, eta = 0.4, mu = 1.5e-4 does not hold with a valid beta).
   ddma's certificate for X (SDP over the vertices of the Jacobian bounds, cos x1 in
   [cos 1, 1]) and the smallest precision for eta = 0.4 and tau = 2 are printed, and a
   symbolic model with the paper's inputs is built (status ``new_unproven``: bounds on X
   only and the numerical flow, R-0042).

Run: ``python reproductions/automatica2008_pola.py`` (CVXPY needed for item 3's SDP:
``pip install ddma[sdp]``).
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from ddma.core import Box
from ddma.methods.incremental_stability import build_symbolic_model, incremental_certificate
from ddma.numerics.certificates import sdp_available

G, L, M, K = 9.8, 5.0, 0.5, 3.0
GL, KM = G / L, K / M


def example_10_9():
    """Book Example 10.9: certificate with P = I and the bound (10.7)."""
    A = np.array([[-7.0, 1.0], [8.0, -10.0]])
    cert = incremental_certificate(A, A, time="continuous", P=np.eye(2), distance="2")
    book_eta = 0.5 * (1 - np.exp(-3.5 * 0.05))  # (10.7) with the book's lambda = 7/2
    eta = np.sqrt(2) / 20
    E = expm(A * 0.05)

    def flow(X, u):
        return X @ E.T

    model = build_symbolic_model(
        flow, cert, np.zeros((1, 1)), Box([-0.5, -1.5], [6.5, 4.5]), eps=0.5, eta=eta,
        tau=0.05, flow_error_certified=True,
    )  # fmt: skip
    return cert, book_eta, model


def example_11_15():
    """Book Example 11.15: (11.6) with the book's constants and with ddma's."""
    gamma = 17 / (4 * np.sqrt(15))
    lam = (16 - np.sqrt(2)) / 17
    alpha = 15 / 16
    book = alpha * 0.1 * (1 - np.exp(-lam * 0.25)) / gamma
    Acl = np.array([[-1.0, 1.0], [-1.0, -1.0]])
    P = np.array([[1.0, 1 / 16], [1 / 16, 1.0]])
    cert = incremental_certificate(Acl, Acl, time="continuous", P=P, distance="2")
    return book, cert, cert.max_eta(0.1, tau=0.25)


def pendulum_paper_constants():
    """alpha_1, alpha_2, a, b, the paper's beta constant and decay, and the decay rate the
    comparison lemma gives."""
    Pq = 0.5 * np.array([[KM**2, KM], [KM, 2.0]])  # the paper's V = (x-y)' Pq (x-y)
    a1, a2 = np.linalg.eigvalsh(Pq)
    zmin, zmax = np.cos(1.0), 1.0
    a = KM * min(GL * zmin, 1.0) - GL * zmax
    b = 2 + KM
    return {
        "alpha_1": a1, "alpha_2": a2, "a": a, "b": b, "beta_const": np.sqrt(a2 / a1),
        "rate_paper_formula": a / (4 * a1), "rate_comparison": a / (4 * a2),
        "slow_eig": np.max(np.linalg.eigvals(np.array([[0, 1], [-GL, -KM]])).real),
    }  # fmt: skip


def pendulum_rhs(t, x, u):
    """The pendulum vector field (paper (6.1))."""
    return [x[1], -GL * np.sin(x[0]) - KM * x[1] + u]


def pendulum_flow(tau, rtol=1e-10, atol=1e-12):
    """The flow over tau with a constant input, rows of X (numerical)."""

    def flow(X, u):
        u = float(np.ravel(u)[0])
        return np.array(
            [
                solve_ivp(pendulum_rhs, (0, tau), x, args=(u,), rtol=rtol, atol=atol).y[:, -1]
                for x in np.atleast_2d(X)
            ]
        )

    return flow


def pendulum_counterexample(t=2.0, x0=(0.01, 0.0)):
    """||e(t)|| / ||e(0)|| for two trajectories from x0 and 0 with u = 0."""
    f = pendulum_flow(t)
    e = f(np.array([x0]), [0.0])[0] - f(np.zeros((1, 2)), [0.0])[0]
    return float(np.linalg.norm(e) / np.linalg.norm(x0))


def pendulum_certificate():
    """ddma's certificate on X = [-1, 1]^2 (SDP over the 2 vertices of the Jacobian bounds),
    scored for tau = 2."""
    Jlo = np.array([[0.0, 1.0], [-GL, -KM]])
    Jhi = np.array([[0.0, 1.0], [-GL * np.cos(1.0), -KM]])
    Ju = np.array([[0.0], [1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return incremental_certificate(
            Jlo, Jhi, Ju, Ju, time="continuous", region=Box([-1, -1], [1, 1]), tau=2.0
        )


def main(argv=()):
    cert, book_eta, model = example_10_9()
    print(
        f"Book Ex. 10.9: (10.7) with lambda = 7/2: eta <= {book_eta:.5f} (book 0.08027); "
        f"ddma's rate for P = I: {cert.rate:.4f} -> eta <= {cert.max_eta(0.5, tau=0.05):.5f}"
    )
    print(
        f"  symbolic model, eta = sqrt(2)/20, exact flow: {model.n_states} lattice points, "
        f"guarantee status {model.guarantee.status}"
    )
    book, c2, ours = example_11_15()
    print(
        f"Book Ex. 11.15: (11.6) with the book's constants: eta < {book:.4f} (book: 0.017); "
        f"ddma for the same P: rate {c2.rate:.4f}, gamma {c2.gamma:.4f}, "
        f"eta <= {ours:.4f}"
    )
    pc = pendulum_paper_constants()
    print(
        f"Paper Sec. 6 pendulum: alpha_1 = {pc['alpha_1']:.3f} (0.49), alpha_2 = "
        f"{pc['alpha_2']:.2f} (18.51), a = {pc['a']:.2f} (4.04), b = {pc['b']:.0f} (8), "
        f"sqrt(alpha_2/alpha_1) = {pc['beta_const']:.2f} (6.17)"
    )
    print(
        f"  decay of beta: a/(4 alpha_1) = {pc['rate_paper_formula']:.2f} (paper 2.08); the "
        f"comparison lemma gives a/(4 alpha_2) = {pc['rate_comparison']:.4f}; slowest "
        f"eigenvalue of the linearisation at 0: {pc['slow_eig']:.3f}"
    )
    ratio = pendulum_counterexample()
    print(
        f"  simulation from (0.01, 0) and 0, u = 0: ||e(2)||/||e(0)|| = {ratio:.3f} > "
        f"6.17 e^(-4.16) = {6.17 * np.exp(-2.08 * 2):.3f}: the stated beta is not valid"
    )
    if not sdp_available():
        print("  (CVXPY not installed: ddma's certificate for the pendulum skipped)")
        return
    pcert = pendulum_certificate()
    eps = pcert.min_epsilon(0.4, tau=2.0)
    print(
        f"  ddma's certificate on X: rate {pcert.rate:.4f}, alpha_lo {pcert.alpha_lo:.3f}, "
        f"alpha_hi {pcert.alpha_hi:.3f}; smallest eps for eta = 0.4, tau = 2 (inputs "
        f"shared): {eps:.3f} (paper 0.25)"
    )
    eta = pcert.max_eta(0.25, tau=2.0)
    print(f"  largest eta for the paper's eps = 0.25, tau = 2: {eta:.4f} (paper 0.4)")
    inputs = np.linspace(-1.5, 1.5, 7)[:, None]
    model = build_symbolic_model(
        pendulum_flow(2.0, 1e-9, 1e-11), pcert, inputs, Box([-1, -1], [1, 1]), eps=0.25,
        tau=2.0, flow_error=1e-6,
    )  # fmt: skip
    stay = np.mean(model.successor >= 0)
    print(
        f"  symbolic model for eps = 0.25 on X: {model.n_states} lattice points, "
        f"{model.n_inputs} inputs, {stay:.2f} of the transitions stay in X; status "
        f"{model.guarantee.status}"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
