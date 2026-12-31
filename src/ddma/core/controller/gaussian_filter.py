"""The Kalman filter as a system that the controller sees (core part 10, step 3; R-0235).

The system is linear with Gaussian noise and is read through a linear sensor with Gaussian noise:

.. math:: x_{k+1} = A x_k + B u_k + q + w_k, \\qquad y_{k+1} = C x_{k+1} + v_{k+1},

with :math:`w_k \\sim N(\\bar w, W)`, :math:`v_k \\sim N(\\bar v, V)` and
:math:`x_0 \\sim N(\\mu_0, \\Sigma_0)`, all independent. Given all inputs and readings up to step
:math:`k`, the state has the law :math:`N(\\mu_k, \\Sigma_k)`, whatever the controller did
(`badings2023correct`, Def. 7). Two facts make this useful for finite models:

- the covariances :math:`\\Sigma_k` do not depend on the readings, so they are known beforehand;
- the estimate :math:`\\mu_k` is itself a random linear system, and the controller knows its state:

  .. math:: \\mu_{k+1} = A \\mu_k + B u_k + q + \\bar w + \\delta_{k+1}, \\qquad
            \\delta_{k+1} \\sim N(0, D_{k+1}), \\quad D_{k+1} = K S K^\\top,

  with the gain :math:`K = P C^\\top S^{-1}`, :math:`P = A \\Sigma_k A^\\top + W` and
  :math:`S = C P C^\\top + V` (`badings2023correct`, Lemma 1).

A one-dimensional example: :math:`x^+ = x + u + w`, :math:`y = x + v`, all three variances
(:math:`\\Sigma_0`, :math:`W`, :math:`V`) equal to 1. Then :math:`P = 2`, :math:`S = 3`,
:math:`K = 2/3`, :math:`\\Sigma_1 = 2/3` and :math:`D_1 = 4/3`; the two add up to :math:`P`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..geometry.sets import Box
from ..system.noise import GaussianNoise, Normal1D
from ..system.statespace import LinearSystem
from ..system.stochastic import StochasticSystem
from .observation import Observation
from .sensors import NoisySensor

__all__ = ["FilterStep", "GaussianFilter", "LateSteps"]


@dataclass(frozen=True, eq=False)
class FilterStep:
    """What is known beforehand about step :math:`k` of a :class:`GaussianFilter`.

    - ``cov``: :math:`\\Sigma_k`, the covariance of the state given the readings;
    - ``gain``: :math:`K_k`, or None for :math:`k = 0`;
    - ``factor``: a matrix :math:`F` with one column per reading coordinate and
      :math:`F F^\\top = D_k`, so that the estimate jumps by :math:`F \\xi` with a standard normal
      :math:`\\xi`. With fewer reading coordinates than states the jump has no density, and the
      factor shows in which directions it goes; None for :math:`k = 0`."""

    cov: np.ndarray
    gain: np.ndarray | None = None
    factor: np.ndarray | None = None

    @property
    def spread(self) -> np.ndarray | None:
        """:math:`D_k`, the covariance of the jump of the estimate."""
        return None if self.factor is None else self.factor @ self.factor.T


@dataclass(frozen=True, eq=False)
class LateSteps:
    """One description of all late steps of a :class:`GaussianFilter` (R-0283, item 1).

    For every step :math:`k \\ge` ``first`` the error of the estimate, with the law
    :math:`N(0, \\Sigma_k)`, can be drawn together with one of the law :math:`N(0, \\text{cov})`
    such that coordinate :math:`i` of the two differs by at most ``near[i]``, except with a
    probability of at most ``miss``. The same holds for the jump into step :math:`k + 1`, the law of
    ``factor`` times a standard normal vector, ``jump_near`` and ``jump_miss``.

    ``cov`` is :math:`\\Sigma` at the step ``first``, ``factor`` belongs to the step after it. The
    laws of late steps come ever closer to each other but need not become equal; the other numbers
    are tiny and pay for the difference. The distances are 0 where a small probability pays alone,
    which is so whenever the matrix is invertible."""

    first: int
    cov: np.ndarray
    factor: np.ndarray
    near: np.ndarray
    miss: float
    jump_near: np.ndarray
    jump_miss: float


def _pay(cov, gap) -> tuple[np.ndarray, float]:
    """``(near, miss)`` of :class:`LateSteps` for the law :math:`N(0, \\text{cov})` and all
    covariances that differ from ``cov`` by at most ``gap`` (as matrices, on both sides)."""
    from scipy.linalg import eigh

    n = len(cov)
    size = np.sqrt(np.maximum(np.diag(cov), 0.0))
    unit = np.outer(size, size)
    if np.all(unit > 0) and np.linalg.eigvalsh(cov / unit)[0] > 1e-9:
        t = float(eigh(gap / unit, cov / unit, eigvals_only=True)[-1])
        if t < 0.1:
            # total variation distance (R-0283; `devroye2023total`, Sec. 2)
            return np.zeros(n), t * np.sqrt(n / (8.0 * (1.0 - t)))
    far, err = Normal1D(0.0, 1.0).mass(np.array(-np.inf), np.array(-8.0))
    return 16.0 * np.sqrt(np.maximum(np.diag(gap), 0.0)), float(4 * n * (far + err))


def _gaussian(law, what: str) -> GaussianNoise:
    if not isinstance(law, GaussianNoise) or law.cut_off is not None:
        raise TypeError(f"{what} must be GaussianNoise without a cut-off")
    return law


class GaussianFilter:
    """The Kalman filter of a linear system with Gaussian noise (module docstring).

    - ``system``: ``StochasticSystem.from_nominal(LinearSystem(...), GaussianNoise(...))``,
      perhaps with ``noise_matrix`` or a constant ``scale``;
    - ``seen``: a :class:`~ddma.core.NoisySensor` made by ``linear`` or of the whole state, with
      Gaussian noise, a constant scale and no offset (or an :class:`~ddma.core.Observation` with
      such a sensor, without losses and delay). The first reading comes after the first step;
    - ``start``: the law of :math:`x_0`, a :class:`~ddma.core.GaussianNoise`.

    The covariances are computed in double precision."""

    def __init__(self, system: StochasticSystem, seen, start: GaussianNoise):
        form = getattr(system, "noise_form", None)
        nominal = getattr(getattr(form, "nominal", None), "__self__", None)
        if not isinstance(system, StochasticSystem) or not isinstance(nominal, LinearSystem):
            raise TypeError(
                "needs a random linear system: "
                "StochasticSystem.from_nominal(LinearSystem(...), GaussianNoise(...))"
            )
        if callable(form.scale) or form.clip_to is not None:
            raise TypeError("the size of the noise must not depend on the state or be clipped")
        if nominal.n_w:
            raise TypeError("a worst-case disturbance beside the noise is not covered")
        if system.measurement_noise is not None:
            raise TypeError("give the sensor as `seen`, not as measurement noise of the system")
        seen = Observation.of(seen).without("losses", "delay", method="GaussianFilter")
        sensor, n = seen.sensor, nominal.A.shape[0]
        if not isinstance(sensor, NoisySensor) or (
            sensor.reading_map is not None and sensor.matrix is None
        ):
            raise TypeError("needs a linear NoisySensor (NoisySensor.linear)")
        if sensor.offset is not None or callable(sensor.scale) or sensor.uses_input:
            raise TypeError("the sensor must have a constant scale, no offset and no input")
        if sensor.n_x != n:
            raise ValueError(f"the state has {n} coordinates, the sensor reads {sensor.n_x}")
        w = _gaussian(system.law, "the noise of the system")
        if form.scale is not None:
            w = w.image(np.diag(np.broadcast_to(form.scale, (n,))))
        v = _gaussian(sensor.law, "the noise of the sensor")
        if sensor.scale is not None:
            v = v.image(np.diag(sensor.scale))
        if nominal.input_space is not system.input_space:
            nominal = replace(nominal, input_space=system.input_space)
        #: ``nominal``: the noise-free part, with the input set of ``system``
        self.system, self.seen, self.nominal = system, seen, nominal
        self.start = _gaussian(start, "the start")
        if self.start.dim != n:
            raise ValueError(f"the start has {self.start.dim} coordinates, the state {n}")
        self.C = np.eye(n) if sensor.matrix is None else sensor.matrix
        self._w, self._v = w, v
        #: the constant part of the prediction, :math:`q + \\bar w`
        self.drift = nominal.c + w.mean
        self._steps = [FilterStep(self.start.cov)]

    @property
    def n_x(self) -> int:
        """The dimension of the state."""
        return self.start.dim

    def step(self, k: int) -> FilterStep:
        """The :class:`FilterStep` of step ``k``, computed when first asked for."""
        if k != int(k) or k < 0:
            raise ValueError("k must be a whole number, 0 or more")
        while len(self._steps) <= k:
            self._steps.append(self._next(self._steps[-1].cov))
        return self._steps[k]

    def _next(self, cov) -> FilterStep:
        """The step after one with the covariance ``cov``."""
        A, C = self.nominal.A, self.C
        P = A @ cov @ A.T + self._w.cov
        S = C @ P @ C.T + self._v.cov
        S = 0.5 * (S + S.T)
        try:
            root = np.linalg.cholesky(S)
        except np.linalg.LinAlgError:
            raise ValueError(
                "a reading (or a combination of readings) without any randomness: leave it "
                "out or give the sensor a little noise"
            ) from None
        F = np.linalg.solve(root, C @ P).T
        K = np.linalg.solve(root.T, F.T).T
        # Joseph's form keeps the covariance symmetric and positive semidefinite
        left = np.eye(self.n_x) - K @ C
        cov = left @ P @ left.T + K @ self._v.cov @ K.T
        return FilterStep(0.5 * (cov + cov.T), K, F)

    def late_steps(self, tolerance: float = 1e-13, most: int = 5000) -> LateSteps:
        """One description of all steps from some step on (:class:`LateSteps`, R-0283, item 1).

        The covariances :math:`\\Sigma_k` come close to a limit but in general never reach it. ddma
        waits until one step changes them by less than ``tolerance`` (relative; a larger one gives
        an earlier ``first`` and larger distances) and then bounds all later ones. Raises ValueError
        if the covariances do not settle within ``most`` steps, for example because a state that
        grows is never read."""
        from scipy.linalg import solve_discrete_lyapunov

        k = 0
        while True:
            now, after = self.step(k).cov, self.step(k + 1)
            size = self._size(now, after)
            change = np.abs((after.cov - now) / np.outer(size, size)).max()
            if change <= tolerance:
                break
            k += 1
            if k > most or not size.max() < 1e50:
                raise ValueError(f"the covariances of the filter do not settle within {most} steps")
        n, A = self.n_x, self.nominal.A
        after = self.step(k + 1)
        loop = (np.eye(n) - after.gain @ self.C) @ A  # how an error of the estimate goes on
        if np.abs(np.linalg.eigvals(loop)).max() >= 1.0 - 1e-9:
            raise ValueError("the error of the estimate does not fade: the filter does not settle")
        # unit = loop unit loop' + diag(size)^2, in the units given by ``size``
        unit = solve_discrete_lyapunov(loop * size / size[:, None], np.eye(n))
        unit = unit * np.outer(size, size)
        width, held = 4 * n * max(change, 256 * n * np.finfo(float).eps), False
        for _ in range(12):
            low, high = now - width * unit, now + width * unit
            try:
                gaps = high - self._next(high).cov, self._next(low).cov - low
            except (ValueError, np.linalg.LinAlgError):
                break
            held = all(
                np.linalg.eigvalsh(g / np.outer(size, size))[0] >= 0.25 * width for g in gaps
            )
            if held:
                break
            width *= 4.0
        if not held:
            raise ValueError("no range found that holds all late covariances; lower the tolerance")
        gap = high - low
        jump_gap = A @ gap @ A.T + gap
        return LateSteps(
            k,
            now,
            after.factor,
            *_pay(now, gap),
            *_pay(after.spread, 0.5 * (jump_gap + jump_gap.T)),
        )

    def _size(self, cov, after: FilterStep) -> np.ndarray:
        """Per coordinate the standard deviation against which changes and rounding are measured: of
        the terms that make up the covariances, and a thousandth of the one at the start."""
        A, K = self.nominal.A, np.abs(after.gain)
        left = np.abs(np.eye(self.n_x) - after.gain @ self.C)
        ahead = np.abs(A) @ np.abs(cov) @ np.abs(A).T + np.abs(self._w.cov)
        terms = left @ ahead @ left.T + K @ np.abs(self._v.cov) @ K.T
        parts = [np.diag(terms), np.diag(ahead), 1e-6 * np.diag(self.start.cov)]
        size = np.sqrt(np.max(parts, axis=0))
        top = size.max()
        return np.maximum(size, 1e-8 * top) if top > 0 else np.ones(self.n_x)

    def predict(self, mean, u) -> np.ndarray:
        """:math:`A \\mu + B u + q + \\bar w` on rows."""
        return np.asarray(mean) @ self.nominal.A.T + np.asarray(u) @ self.nominal.B.T + self.drift

    def update(self, k: int, mean, u, y) -> np.ndarray:
        """The estimate at step ``k`` from the one at step ``k - 1``, the input used there and the
        reading ``y`` taken at step ``k`` (each a vector, or one per row)."""
        if k < 1:
            raise ValueError("the first reading comes at step 1")
        ahead = self.predict(mean, u)
        return ahead + (np.asarray(y) - ahead @ self.C.T - self._v.mean) @ self.step(k).gain.T

    def mean_system(self, k: int | LateSteps) -> StochasticSystem:
        """The system that the estimate follows from step ``k - 1`` to step ``k``: a random system
        whose state the controller knows, so every method of ddma for such systems applies to
        this step. For :class:`LateSteps`: one system for all late steps, up to the probability
        ``jump_miss`` per step; refused (ValueError) if ``jump_near`` is not 0."""
        late = isinstance(k, LateSteps)
        if not late and k < 1:
            raise ValueError("the first step of the estimate is k = 1")
        n = self.n_x
        everywhere = Box(np.full(n, -np.inf), np.full(n, np.inf))
        nominal = replace(
            self.nominal, c=self.drift, state_space=everywhere, output_space=None, initial=None
        )
        if late and np.any(k.jump_near > 0):
            raise ValueError(
                "the jump of the estimate does not move it in every direction: one system for all "
                "late steps is not available"
            )
        spread = k.factor @ k.factor.T if late else self.step(k).spread
        return StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, spread))

    def read(self, x, rng) -> np.ndarray:
        """One reading per row of ``x`` (for simulation)."""
        return self.seen.sensor.read(x, rng)

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form."""
        return {
            "type": "gaussian_filter",
            "A": self.nominal.A.tolist(),
            "B": self.nominal.B.tolist(),
            "C": self.C.tolist(),
            "drift": self.drift.tolist(),
            "process_cov": self._w.cov.tolist(),
            "sensor_cov": self._v.cov.tolist(),
            "start": self.start.to_dict(),
        }
