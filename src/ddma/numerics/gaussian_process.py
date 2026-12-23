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

For a function that is itself *drawn* from the process (a Bayesian reading, with Gaussian errors of
variance :math:`\\sigma_n^2` in the data):

- :meth:`GaussianProcess.box_moments`: ranges of :math:`\\mu` and :math:`\\sigma` on boxes;
- :meth:`GaussianProcess.sample_error`: a bound on :math:`|\\Psi - \\mu|` on a whole box that holds
  with a chosen probability, for all points of the box at once (``R-0133``, item 4).

**The norm bound B is an assumption that data cannot prove.** A Lipschitz constant does not give
one for this kernel: its functions are analytic, and most Lipschitz functions are not in the space.
:meth:`GaussianProcess.norm` is the norm of the interpolant, a lower bound on every possible B.

Rounding: floating point, without outward rounding; the linear systems are solved by a Cholesky
factorisation. A signal so much larger than the noise that rounding would hide the posterior
variance is refused by the first two bounds; :meth:`GaussianProcess.box_moments` then gives the
trivial range of :math:`\\sigma`, and :meth:`GaussianProcess.sample_error` infinity. The latter
is infinite too when rounding could move :math:`\\mu` by more than a tenth of :math:`\\sigma`,
which happens for data that do not fit the kernel and a noise below about 1e-5 to 1e-3 signals
(more for more and for larger data).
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
        if np.any(self.ell < 1e-150) or np.any(self.ell > 1e150):
            raise ValueError("lengthscales must lie between 1e-150 and 1e150")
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
        from scipy.spatial.distance import cdist

        # from the differences: |a|^2 + |b|^2 - 2 a.b cancels far from the origin
        a, b = np.asarray(a, float), np.asarray(b, float)
        return self.signal**2 * np.exp(-0.5 * cdist(a, b, "sqeuclidean", w=self.ell**-2.0))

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
        parts = [
            (K * (self.Z[:, i] - z[:, i, None])) @ self.alpha / self.ell[i] ** 2
            for i in range(self.n_in)
        ]
        return np.stack(parts, axis=2)

    def _resolved(self) -> bool:
        """Whether double precision resolves the posterior variance. Rounding changes the kernel
        matrix by about N eps s^2, and with it the variance by at most the N eps (s / noise)^2-th
        part."""
        return len(self.Z) * np.finfo(float).eps * (self.signal / self.noise) ** 2 <= 0.01

    def _mean_resolved(self) -> np.ndarray:
        """Whether rounding moves the mean by about a tenth of sigma at most, per output. The
        change of the kernel matrix moves it by at most N eps s^2 |w| |alpha| with the weights w of
        the data at a point, and sigma >= noise |w|. An estimate: the rounding of the solution
        itself is not in it. In tests the mean moved by at most 0.23 sigma and 0.09 of the bound
        (beta 0.05)."""
        size = np.sqrt((self.alpha**2).sum(axis=0))
        return len(self.Z) * np.finfo(float).eps * self.signal**2 * size <= 0.1 * self.noise

    def _need_resolved(self) -> None:
        if not self._resolved():
            raise ValueError(
                f"signal {self.signal:g} is too large next to noise {self.noise:g}: rounding would "
                "hide the posterior variance and the bounds would be too small"
            )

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
        self._need_resolved()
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

        self._need_resolved()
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

    def _local(self, lo, hi) -> tuple:
        """At the centre c of each box, in the coordinates :math:`v = (z - c) / \\ell`: the half
        widths (k, d), the value and the partial derivatives of :math:`\\mu` (k, 1 + d, m), and the
        posterior covariance matrix of the value and the partial derivatives (k, 1 + d, 1 + d).
        Before any data that matrix is :math:`s^2 I`."""
        from scipy.linalg import solve_triangular

        k, p = len(lo), self.n_in + 1
        c, v = 0.5 * (lo + hi), 0.5 * (hi - lo) / self.ell
        K = self.kernel(c, self.Z)  # (k, N)
        gap = (self.Z[None] - c[:, None]) / self.ell  # (k, N, d)
        rows = np.concatenate([K[:, None], np.moveaxis(K[..., None] * gap, 2, 1)], axis=1)
        value = rows @ self.alpha
        V = solve_triangular(self._L, rows.reshape(k * p, -1).T, lower=True, check_finite=False)
        V = V.T.reshape(k, p, -1)
        J = self.signal**2 * np.eye(p) - V @ np.moveaxis(V, 1, 2)
        return v, value, J

    @staticmethod
    def _corners(v) -> np.ndarray:
        """The corners of the boxes [-v, v]: (k, 2^d, d)."""
        d = v.shape[1]
        return v[:, None] * (1.0 - 2.0 * ((np.arange(2**d)[:, None] >> np.arange(d)) & 1))

    @staticmethod
    def _size(J, w) -> np.ndarray:
        """:math:`\\sqrt{w^\\top J w}` for the rows w (k, corners, p)."""
        return np.sqrt(np.maximum(((w @ J) * w).sum(axis=2), 0.0))

    def _boxes(self, z_lo, z_hi, chunk: int = 4096):
        lo, hi = np.atleast_2d(np.asarray(z_lo, float)), np.atleast_2d(np.asarray(z_hi, float))
        if lo.shape != hi.shape or lo.shape[1] != self.n_in or not np.all(lo <= hi):
            raise ValueError(f"boxes need {self.n_in} columns and lo <= hi")
        for at in range(0, len(lo), chunk):
            rows = slice(at, at + chunk)
            yield rows, *self._local(lo[rows], hi[rows])

    def box_moments(self, z_lo, z_hi) -> tuple:
        """``(mean_lo, mean_hi, std_lo, std_hi)`` with :math:`\\mu(z)` in ``[mean_lo, mean_hi]``
        (k, m) and :math:`\\sigma(z)` in ``[std_lo, std_hi]`` (k,) for every z in a box (rows).

        Both are compared with their first-order values at the centre: with
        :math:`\\rho^2 = \\sum_i v_i^2` for the half widths :math:`v` in length scales, the kernel
        functions of z and of the centre differ from the first-order term by at most
        :math:`\\tfrac{\\sqrt 3}{2} s \\rho^2` in the norm of the kernel (``R-0120``, item 8;
        ``R-0133``, item 2). `patane2022adversarial` solves optimisation problems for the same
        ranges. When rounding hides the posterior variance (module docstring), the range of
        :math:`\\sigma` is ``[0, s]``."""
        k = len(np.atleast_2d(z_lo))
        lo, hi = np.empty((2, k, self.n_out))
        s_lo, s_hi = np.empty((2, k))
        # the norm of the mean itself: alpha' K alpha
        size = np.sqrt(np.maximum((self.alpha * (self.Y - self.noise**2 * self.alpha)).sum(0), 0))
        for rows, v, value, J in self._boxes(z_lo, z_hi):
            rest = 0.5 * np.sqrt(3) * self.signal * (v**2).sum(axis=1)
            w = (np.abs(value[:, 1:]) * v[..., None]).sum(axis=1) + rest[:, None] * size
            lo[rows], hi[rows] = value[:, 0] - w, value[:, 0] + w
            corners = self._corners(v)
            ones = np.ones((*corners.shape[:2], 1))
            top = self._size(J, np.concatenate([ones, corners], axis=2)).max(axis=1)
            slope = self._size(J[:, 1:, 1:], corners).max(axis=1)
            s_hi[rows] = np.minimum(top + rest, self.signal)
            s_lo[rows] = np.maximum(np.sqrt(np.maximum(J[:, 0, 0], 0.0)) - slope - rest, 0.0)
        if not self._resolved():
            s_lo[:], s_hi[:] = 0.0, self.signal
        return lo, hi, np.minimum(s_lo, s_hi), s_hi

    def sample_error(self, z_lo, z_hi, beta) -> np.ndarray:
        """A number e per box and output (k, m): if :math:`\\Psi` is drawn from this process and the
        data are its values plus independent Gaussian errors of standard deviation ``noise``, then,
        given the data, :math:`|\\Psi(z) - \\mu(z)| \\le e` holds *for all z in the box at once*
        with probability at least :math:`1 - \\beta`, for each output (``R-0133``, item 4).

        ``beta``: one number, or one per box. The first-order part of the error at the centre is a
        Gaussian vector and is bounded at the corners of the box; the terms of order n >= 2 are
        bounded by their distribution before any data, with a share :math:`\\beta 2^{-n}` each.
        `lederer2019uniform` bounds the same error with a finite cover and Lipschitz constants.
        The bound is infinite when rounding hides the posterior variance or could move the mean
        noticeably (module docstring)."""
        from scipy.special import chdtri, ndtri

        k, d = len(np.atleast_2d(z_lo)), self.n_in
        beta = np.broadcast_to(np.asarray(beta, float), (k,))
        if not np.all((beta > 0) & (beta < 1)):
            raise ValueError("beta must lie between 0 and 1")
        out = np.full(k, np.inf)
        if not self._resolved():
            return np.repeat(out[:, None], self.n_out, axis=1)
        for rows, v, _, J in self._boxes(z_lo, z_hi):
            b = beta[rows]
            corners = self._corners(v)
            w = np.concatenate([np.ones((*corners.shape[:2], 1)), corners], axis=2)
            first = -ndtri(b / 4 / 2**d) * self._size(J, w).max(axis=1)
            rho2 = (v**2).sum(axis=1)
            last = np.maximum(max(d, 6), np.ceil(8 * rho2))  # per box
            term, rest, n, count = 0.0, 0.0, 1, d
            wide = last > 1000  # hopelessly wide boxes: the bound would exceed 1e28 signals
            log_power = np.log(np.maximum(rho2, 1e-300)) / 2  # log of rho^n / sqrt(n!)
            step = log_power.copy()
            while n < last[~wide].max(initial=0):
                n += 1
                count = count * (n + d - 1) // n  # monomials of degree n
                log_power = log_power + step - 0.5 * np.log(n)
                if n <= 4:
                    radius = np.sqrt(chdtri(count, b * 0.5**n))
                else:  # Chernoff bound, R-0133, item 4
                    radius = np.sqrt(float(count)) + np.sqrt(-2 * (np.log(b) - n * np.log(2)))
                more = (n <= last) & ~wide
                term = np.where(more, radius * np.exp(np.where(more, log_power, 0.0)), term)
                rest = rest + np.where(more, term, 0.0)
            term = np.where(wide, np.inf, term)
            # from here on every term is at most half of the one before
            out[rows] = first + self.signal * (rest + term)
        return np.where(self._mean_resolved(), out[:, None], np.inf)
