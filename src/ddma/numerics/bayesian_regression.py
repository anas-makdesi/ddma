"""Bayesian linear regression for :math:`x^+ = \\theta^\\top f(x, u) + w`, with the set of
parameters that has a given posterior probability (`schoen2024bayesian`, Sec. III;
`bishop2006pattern`, Sec. 3.3).

The features :math:`f(x, u) \\in \\mathbb R^m` are known, the matrix
:math:`\\theta \\in \\mathbb R^{m \\times n}` is not, and the noise
:math:`w \\sim N(0, \\Sigma)` has a known covariance. With a Gaussian prior the
posterior after data is Gaussian too, with

.. math:: \\Sigma_N^{-1} = \\Sigma_0^{-1} + \\Sigma^{-1} \\otimes F^\\top F, \\qquad
          \\mu_N = \\Sigma_N\\bigl(\\Sigma_0^{-1} \\mu_0
          + \\operatorname{vec}(F^\\top Y \\Sigma^{-1})\\bigr),

where the rows of :math:`F` and :math:`Y` are the features and next states of the data and the
columns of :math:`\\theta` are stacked. Entries of :math:`\\theta` that are known are left out.

:class:`BayesianLinearModel` answers the one question an abstraction asks: how far can the next
state without noise, :math:`\\theta^\\top f`, be from that of the posterior mean, measured by
:math:`|\\Sigma^{-1/2}(\\theta - \\mu_N)^\\top f|`, for all parameters of the credible set.
The derivations are in ``R-0145``.
"""

from __future__ import annotations

import itertools

import numpy as np

__all__ = ["BayesianLinearModel"]

#: up to this many features that vary over a box, all its corners are tried
_CORNERS = 8
#: relative allowance for the rounding of the largest singular value
_SLACK = 1e-9
#: a posterior known less precisely than this (relative) is refused
_WORST = 1e-2


def _spread(a) -> np.ndarray:
    """The largest singular value of each (n, d) matrix of a stack."""
    return np.linalg.norm(a, 2, axis=(-2, -1)) if a.shape[-1] else np.zeros(a.shape[:-2])


class BayesianLinearModel:
    """The posterior of :math:`\\theta`, a Gaussian on its unknown entries.

    Parameters
    ----------
    mean : (m, n), the posterior mean, with the known entries at their values.
    covariance : (d, d), over the ``d`` unknown entries, ordered column by column: first the
        unknown entries of the first column of :math:`\\theta` (those that move the first state),
        and so on.
    noise_cov : (n, n), :math:`\\Sigma`, positive definite.
    unknown : (m, n) bool, which entries are unknown (default: all).

    :meth:`fit` computes them from data."""

    def __init__(self, mean, covariance, noise_cov, unknown=None, n_data: int = 0):
        covariance = np.atleast_2d(np.asarray(covariance, float))
        d = self._shape(mean, noise_cov, unknown)
        if covariance.shape != (d, d) or not np.isfinite(covariance).all():
            raise ValueError(f"covariance must be a finite ({d}, {d}) matrix")
        std = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        if d and not (std > 0).all():
            raise ValueError("the variances must be positive: mark a known entry in unknown")
        scaled = covariance / np.outer(std, std)
        if np.abs(scaled - scaled.T).max(initial=0) > 1e-9:
            raise ValueError("covariance must be symmetric")
        scaled = (scaled + scaled.T) / 2
        root = std[:, None] * self._cholesky(scaled, "covariance")
        self._finish(root, np.linalg.cond(scaled) if d else 1.0, n_data)

    def _shape(self, mean, noise_cov, unknown) -> int:
        self.mean = np.atleast_2d(np.asarray(mean, float)).copy()
        self.noise_cov = np.atleast_2d(np.asarray(noise_cov, float)).copy()
        m, n = self.mean.shape
        if not np.isfinite(self.mean).all():
            raise ValueError("the mean must be finite")
        if self.noise_cov.shape != (n, n) or not np.isfinite(self.noise_cov).all():
            raise ValueError(f"noise_cov must be a finite ({n}, {n}) matrix")
        std = np.sqrt(np.maximum(np.diag(self.noise_cov), 0.0))
        if not (std > 0).all():
            raise ValueError("noise_cov must be positive definite: every state needs noise")
        scaled = self.noise_cov / np.outer(std, std)
        if np.abs(scaled - scaled.T).max() > 1e-12:
            raise ValueError("noise_cov must be symmetric")
        root = std[:, None] * self._cholesky(scaled, "noise_cov")
        self._whiten = np.linalg.solve(root, np.eye(n))
        self.unknown = np.ones((m, n), bool) if unknown is None else np.array(unknown, bool)
        if self.unknown.shape != (m, n):
            raise ValueError(f"unknown must have the shape ({m}, {n}) of the mean")
        return int(self.unknown.sum())

    @staticmethod
    def _cholesky(a, name: str) -> np.ndarray:
        try:
            return np.linalg.cholesky(a)
        except np.linalg.LinAlgError:
            raise ValueError(f"{name} must be positive definite") from None

    def _finish(self, root, condition: float, n_data: int):
        """``root @ root.T`` is the covariance."""
        self._root, self.n_data = root, int(n_data)
        self._slack = 1.0 + _SLACK + 100 * max(self.d, 1) * np.finfo(float).eps * condition
        if not self._slack <= 1.0 + _WORST:  # also when it is not a number
            raise ValueError(
                "the posterior cannot be computed precisely enough: some features are almost "
                "combinations of others on these data, or the prior covariance is almost singular; "
                "drop a feature or use a smaller prior variance"
            )
        # entry (i, j, k): the move of whitened state j per unit of feature i along direction k
        self._moves = np.zeros((*self.mean.shape, self.d))
        column, row = np.nonzero(self.unknown.T)
        self._moves[row, column] = root
        self._per_state = self._moves
        self._moves = np.einsum("ij,mjk->mik", self._whiten, self._moves)

    @classmethod
    def fit(
        cls, features, next_states, noise_cov, *, prior_mean=0.0, prior_variance=None,
        prior_covariance=None, unknown=None,
    ) -> BayesianLinearModel:  # fmt: skip
        """The posterior after the rows of ``features`` (N, m) and ``next_states`` (N, n).

        - ``prior_mean``: a number or (m, n); known entries of :math:`\\theta` have their value
          here;
        - ``prior_variance``: a number or (m, n), for independent entries; or instead
          ``prior_covariance``: (d, d), over the unknown entries in the order of the class;
        - ``unknown``: (m, n) bool, default all.

        Column scales do not matter: the equations are solved after scaling each unknown to
        unit size."""
        F, Y = (np.atleast_2d(np.asarray(a, float)) for a in (features, next_states))
        if len(F) != len(Y):
            raise ValueError("features and next_states need one row per data point")
        if not (np.isfinite(F).all() and np.isfinite(Y).all()):
            raise ValueError("the data must be finite")
        shape = F.shape[1], Y.shape[1]
        self = cls.__new__(cls)
        prior = np.broadcast_to(np.asarray(prior_mean, float), shape)
        d = self._shape(prior, noise_cov, unknown)
        at = np.nonzero(self.unknown.T)
        if (prior_variance is None) == (prior_covariance is None):
            raise ValueError("give either prior_variance or prior_covariance")
        if prior_covariance is None:
            variance = np.broadcast_to(np.asarray(prior_variance, float), shape).T[at]
        else:
            prior_covariance = np.asarray(prior_covariance, float)
            if prior_covariance.shape != (d, d):
                raise ValueError(f"prior_covariance must have the shape ({d}, {d})")
            if not np.isfinite(prior_covariance).all():
                raise ValueError("prior_covariance must be finite")
            variance = np.diag(prior_covariance)
        if not (np.isfinite(variance).all() and (variance > 0).all()):
            raise ValueError("the prior variances must be positive and finite")
        std = np.sqrt(variance)
        if prior_covariance is None:
            before, condition = np.diag(1.0 / std**2), 1.0
        else:
            scaled = prior_covariance / np.outer(std, std)
            if np.abs(scaled - scaled.T).max(initial=0) > 1e-9:
                raise ValueError("prior_covariance must be symmetric")
            scaled = (scaled + scaled.T) / 2
            low = cls._cholesky(scaled, "prior_covariance")
            condition = np.linalg.cond(scaled) if d else 1.0
            inverse = np.linalg.solve(low, np.eye(d)) / std
            before = inverse.T @ inverse
        weight = self._whiten.T @ self._whiten  # the inverse of the noise covariance
        after = before + np.kron(weight, F.T @ F)[np.ix_(*(self.unknown.T.ravel(),) * 2)]
        size = 1.0 / np.sqrt(np.diag(after))
        scaled = after * np.outer(size, size)
        low = cls._cholesky(scaled, "the inverse of the posterior covariance")
        root = size[:, None] * np.linalg.solve(low, np.eye(d)).T
        move = np.zeros(d)
        for _ in range(2):  # the second round removes the rounding of the first
            theta = self.mean.copy()
            theta.T[at] += move
            pull = (F.T @ (Y - F @ theta) @ weight).T[at] - before @ move
            move = move + root @ (root.T @ pull)
        self.mean.T[at] += move
        self._finish(root, max(condition, np.linalg.cond(scaled)) if d else 1.0, len(F))
        return self

    @property
    def n_features(self) -> int:
        """:math:`m`."""
        return self.mean.shape[0]

    @property
    def n_x(self) -> int:
        """:math:`n`, the number of states."""
        return self.mean.shape[1]

    @property
    def d(self) -> int:
        """The number of unknown entries of :math:`\\theta`."""
        return int(self.unknown.sum())

    @property
    def covariance(self) -> np.ndarray:
        """(d, d), the posterior covariance of the unknown entries."""
        return self._root @ self._root.T

    def radius(self, alpha: float) -> float:
        """:math:`\\rho`, the square root of the :math:`1 - \\alpha` quantile of the chi-square law
        with :math:`d` degrees of freedom. The credible set

        .. math:: \\Theta = \\{\\theta : (\\theta - \\mu_N)^\\top \\Sigma_N^{-1}
                  (\\theta - \\mu_N) \\le \\rho^2\\}

        has posterior probability :math:`1 - \\alpha`: the left side is the squared length of a
        standard normal vector with one entry per *unknown entry* of :math:`\\theta`.
        `schoen2024bayesian`, eq. (7), prints :math:`n` times the quantile with :math:`n` degrees of
        freedom instead, which can be too small (``R-0145``, item 1)."""
        from scipy.stats import chi2

        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie between 0 and 1")
        return float(np.sqrt(chi2.isf(alpha, self.d))) if self.d else 0.0

    def contains(self, theta, alpha: float) -> bool:
        """Whether ``theta`` (m, n) lies in the credible set."""
        gap = np.asarray(theta, float) - self.mean
        if gap.shape != self.mean.shape:
            raise ValueError(f"theta must have the shape {self.mean.shape}")
        if np.any(gap[~self.unknown] != 0):
            return False
        z = np.linalg.solve(self._root, gap.T[np.nonzero(self.unknown.T)])
        return bool(np.linalg.norm(z) <= self.radius(alpha))

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` draws of :math:`\\theta` from the posterior, (n, m, n_x)."""
        return self.at(rng.standard_normal((int(n), self.d)))

    def at(self, z) -> np.ndarray:
        """:math:`\\theta = \\mu_N + R z` for rows ``z`` (k, d), with
        :math:`R R^\\top = \\Sigma_N`; the credible set is the image of the ball
        :math:`|z| \\le \\rho`."""
        return self.mean + np.einsum("mjk,zk->zmj", self._per_state, np.atleast_2d(z))

    # ------------------------------------------------------------------ the largest gap
    def gap(self, f, alpha: float) -> np.ndarray:
        """For each row of ``f`` (k, m), the exact maximum over the credible set of
        :math:`|\\Sigma^{-1/2}(\\theta - \\mu_N)^\\top f|`:

        .. math:: \\rho \\sqrt{\\lambda_{\\max}(B(f))}, \\qquad
                  B(f) = \\Sigma^{-1/2}\\, \\operatorname{Cov}\\bigl((\\theta - \\mu_N)^\\top
                  f\\bigr)\\, \\Sigma^{-1/2}

        (``R-0145``, item 2). `schoen2024bayesian`, eq. (22), has the larger value
        :math:`\\rho \\sqrt{\\|\\Sigma^{-1}\\| \\|\\Sigma_N\\|}\\, |f|`."""
        f = np.atleast_2d(np.asarray(f, float))
        return self.radius(alpha) * self._slack * _spread(np.einsum("ki,ijd->kjd", f, self._moves))

    def gap_range(self, f_lo, f_hi, alpha: float) -> np.ndarray:
        """An upper bound on :meth:`gap` over each box of features (k, m). The maximum is
        convex in :math:`f`, so it is attained at a corner; all corners are tried when at most 8
        features vary, otherwise the triangle inequality gives a larger number."""
        return self.radius(alpha) * self._slack * self._over(f_lo, f_hi, self._moves, _spread)

    def state_range(self, f_lo, f_hi, alpha: float) -> np.ndarray:
        """(k, n): bounds on :math:`|((\\theta - \\mu_N)^\\top f)_j|`, per state :math:`j`, over
        the credible set and each box of features."""
        columns = [
            self._over(f_lo, f_hi, self._per_state[:, [j]], _spread) for j in range(self.n_x)
        ]
        return self.radius(alpha) * self._slack * np.stack(columns, axis=1)

    def _over(self, f_lo, f_hi, moves, norm) -> np.ndarray:
        """The largest ``norm(sum_i f_i moves[i])`` over each box."""
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (f_lo, f_hi))
        if lo.shape != hi.shape or lo.shape[1] != self.n_features or not (lo <= hi).all():
            raise ValueError(f"boxes of features need {self.n_features} columns and lo <= hi")
        vary = np.flatnonzero((lo < hi).any(axis=0))
        if vary.size <= _CORNERS:
            best = np.zeros(len(lo))
            # f and -f have the same norm, but lo and hi are not mirrored: all corners
            for corner in itertools.product((False, True), repeat=vary.size):
                f = lo.copy()
                at = vary[np.array(corner, bool)]
                f[:, at] = hi[:, at]
                best = np.maximum(best, norm(np.einsum("ki,ijd->kjd", f, moves)))
            return best
        center = lo + 0.5 * (hi - lo)
        half = np.maximum(hi - center, center - lo)
        return norm(np.einsum("ki,ijd->kjd", center, moves)) + half @ norm(moves)

    def mean_range(self, f_lo, f_hi) -> tuple:
        """The box ``(lo, hi)``, (k, n) each, of :math:`\\mu_N^\\top f` over each box of
        features."""
        up, down = np.maximum(self.mean, 0.0), np.minimum(self.mean, 0.0)
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in (f_lo, f_hi))
        return lo @ up + hi @ down, hi @ up + lo @ down

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "bayesian_linear_model",
            "mean": self.mean.tolist(),
            "covariance": self.covariance.tolist(),
            "noise_cov": self.noise_cov.tolist(),
            "unknown": self.unknown.tolist(),
            "n_data": self.n_data,
        }
