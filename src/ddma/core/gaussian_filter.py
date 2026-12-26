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

from .noise import GaussianNoise
from .observation import Observation
from .sensors import NoisySensor
from .sets import Box
from .statespace import LinearSystem
from .stochastic import StochasticSystem

__all__ = ["FilterStep", "GaussianFilter"]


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
        A, C = self.nominal.A, self.C
        while len(self._steps) <= k:
            P = A @ self._steps[-1].cov @ A.T + self._w.cov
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
            self._steps.append(FilterStep(0.5 * (cov + cov.T), K, F))
        return self._steps[k]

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

    def mean_system(self, k: int) -> StochasticSystem:
        """The system that the estimate follows from step ``k - 1`` to step ``k``: a random system
        whose state the controller knows, so every method of ddma for such systems applies to
        this step."""
        if k < 1:
            raise ValueError("the first step of the estimate is k = 1")
        n = self.n_x
        everywhere = Box(np.full(n, -np.inf), np.full(n, np.inf))
        nominal = replace(
            self.nominal, c=self.drift, state_space=everywhere, output_space=None, initial=None
        )
        return StochasticSystem.from_nominal(nominal, GaussianNoise(0.0, self.step(k).spread))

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
