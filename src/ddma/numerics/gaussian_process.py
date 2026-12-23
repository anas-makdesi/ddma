"""Gaussian-process regression with bounds that hold for every function of bounded norm.

For the squared-exponential kernel :math:`\\kappa(z, z') = s^2 \\exp(-\\tfrac12 |z - z'|_\\ell^2)`,
:math:`|v|_\\ell^2 = \\sum_i (v_i / \\ell_i)^2`, and data :math:`(z_i, y_i)` without noise,
:class:`GaussianProcess` offers the posterior mean :math:`\\mu` and standard deviation
:math:`\\sigma` (with a small regularisation :math:`\\sigma_n^2` of the kernel matrix), and

- :meth:`GaussianProcess.error_bound`: :math:`|\\Psi(z) - \\mu(z)| \\le \\sigma(z)
  \\sqrt{B^2 - y^\\top (K + \\sigma_n^2 I)^{-1} y}` for every :math:`\\Psi` in the kernel's space
  (RKHS) with norm at most B and :math:`\\Psi(z_i) = y_i` (`reed2025error`, Thm. 2, as quoted in
  `reed2025verification`, Prop. 1; proof in ``R-0120``, item 7);
- :meth:`GaussianProcess.box_bounds`: bounds of all such :math:`\\Psi` on whole boxes
  (``R-0120``, item 8, elementary).

**The norm bound B is an assumption that data cannot prove.** A Lipschitz constant does not give
one for this kernel: its functions are analytic, and most Lipschitz functions are not in the space.
:meth:`GaussianProcess.norm` is the norm of the interpolant, a lower bound on every possible B.

Rounding: floating point; the linear systems are solved by a Cholesky factorisation.
"""

from __future__ import annotations

import numpy as np

__all__ = ["GaussianProcess"]


class GaussianProcess:
    """Posterior of a Gaussian process with the squared-exponential kernel (module docstring).

    Parameters
    ----------
    Z, Y : data, rows (N, d) and (N, m); the outputs share the kernel.
    lengthscales : :math:`\\ell`, one per input or one number.
    signal : s, the kernel's standard deviation.
    noise : :math:`\\sigma_n > 0`, the regularisation. The data are taken as exact.
    """

    def __init__(self, Z, Y, lengthscales, *, signal: float = 1.0, noise: float = 1e-4):
        from scipy.linalg import cho_solve, cholesky  # optional dependency

        self.Z = np.atleast_2d(np.asarray(Z, float))
        self.Y = np.asarray(Y, float).reshape(len(self.Z), -1)
        self.ell = np.broadcast_to(np.asarray(lengthscales, float), (self.Z.shape[1],)).copy()
        self.signal, self.noise = float(signal), float(noise)
        if np.any(self.ell <= 0) or self.signal <= 0 or self.noise <= 0:
            raise ValueError("lengthscales, signal and noise must be positive")
        K = self.kernel(self.Z, self.Z)
        K[np.diag_indices_from(K)] += self.noise**2
        self._L = cholesky(K, lower=True)
        self.alpha = cho_solve((self._L, True), self.Y)

    @property
    def n_in(self) -> int:
        """Number of inputs d."""
        return self.Z.shape[1]

    @property
    def n_out(self) -> int:
        """Number of outputs m."""
        return self.Y.shape[1]

    def kernel(self, a, b) -> np.ndarray:
        """:math:`\\kappa` between the rows of ``a`` and ``b``."""
        a, b = np.asarray(a, float) / self.ell, np.asarray(b, float) / self.ell
        sq = (a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T
        return self.signal**2 * np.exp(-0.5 * np.maximum(sq, 0.0))

    def mean(self, z) -> np.ndarray:
        """:math:`\\mu(z)` (k, m)."""
        return self.kernel(np.atleast_2d(z), self.Z) @ self.alpha

    def std(self, z) -> np.ndarray:
        """:math:`\\sigma(z)` (k,)."""
        from scipy.linalg import solve_triangular

        v = solve_triangular(self._L, self.kernel(self.Z, np.atleast_2d(z)), lower=True)
        return np.sqrt(np.maximum(self.signal**2 - (v * v).sum(0), 0.0))

    def mean_jacobian(self, z) -> np.ndarray:
        """The derivative of :math:`\\mu` (k, m, d)."""
        z = np.atleast_2d(np.asarray(z, float))
        K = self.kernel(z, self.Z)
        first = (
            K @ (self.alpha[:, :, None] * self.Z[:, None, :]).reshape(len(self.Z), -1)
        ).reshape(len(z), self.n_out, self.n_in)
        return (first - (K @ self.alpha)[:, :, None] * z[:, None, :]) / self.ell**2

    def data_term(self) -> np.ndarray:
        """:math:`y^\\top (K + \\sigma_n^2 I)^{-1} y` per output (m,)."""
        return (self.Y * self.alpha).sum(axis=0)

    def norm(self) -> np.ndarray:
        """The square root of :meth:`data_term` (m,): no function through the data has a smaller
        norm, so B must be at least this."""
        return np.sqrt(np.maximum(self.data_term(), 0.0))

    def _radius(self, B) -> np.ndarray:
        B = np.broadcast_to(np.asarray(B, float), (self.n_out,))
        rest = B**2 - self.data_term()
        if np.any(rest < 0):
            raise ValueError(
                f"no function of norm {B.tolist()} fits the data: B must be at least "
                f"{self.norm().tolist()}"
            )
        return np.sqrt(rest)

    def error_bound(self, z, B) -> np.ndarray:
        """The bound on :math:`|\\Psi_j(z) - \\mu_j(z)|` (k, m) for norms at most ``B`` (one per
        output or one number)."""
        return self.std(z)[:, None] * self._radius(B)

    def box_bounds(self, z_lo, z_hi, B) -> tuple:
        """``(lo, hi)`` (k, m) containing :math:`\\Psi(z)` for z in the boxes (rows), for every
        :math:`\\Psi` through the data with norms at most ``B``.

        With c the centre of a box, r its half width, :math:`\\rho = |r|_\\ell` and :math:`t =
        \\tfrac{\\sqrt 3}{2} s \\rho^2`: on the box :math:`\\mu` differs from its tangent at c by
        at most :math:`|\\mu| t`, and :math:`\\sigma \\le \\sigma(c) + \\sum_i r_i \\tau_i(c) + t`,
        where :math:`\\tau_i` is the posterior standard deviation of the i-th partial derivative.
        Also :math:`|\\Psi(z) - \\Psi(c)| \\le s B \\rho`. The smaller of the two boxes is taken for
        every output."""
        from scipy.linalg import solve_triangular

        lo, hi = np.atleast_2d(np.asarray(z_lo, float)), np.atleast_2d(np.asarray(z_hi, float))
        c, r = 0.5 * (lo + hi), 0.5 * (hi - lo)
        s, k = self.signal, len(c)
        rho = np.sqrt(((r / self.ell) ** 2).sum(axis=1))[:, None]
        rest = 0.5 * np.sqrt(3) * s * rho**2
        K = self.kernel(self.Z, c)
        mu = K.T @ self.alpha
        # one solve for the value and one for every partial derivative
        parts = [K] + [
            K * (self.Z[:, i, None] - c[:, i]) / self.ell[i] ** 2 for i in range(self.n_in)
        ]
        slope = sum(np.abs(D.T @ self.alpha) * r[:, i, None] for i, D in enumerate(parts[1:]))
        v = solve_triangular(self._L, np.hstack(parts), lower=True, check_finite=False)
        own = np.r_[1.0, 1.0 / self.ell**2] * s**2
        dev = np.sqrt(np.maximum(own[:, None] - (v * v).sum(0).reshape(-1, k), 0.0))
        size, radius = self.norm(), self._radius(B)
        spread = (dev[0] + (dev[1:].T * r).sum(axis=1))[:, None] + rest
        one = slope + rest * size + spread * radius
        two = dev[0][:, None] * radius + s * np.broadcast_to(np.asarray(B, float), size.shape) * rho
        w = np.minimum(one, two)
        return mu - w, mu + w
