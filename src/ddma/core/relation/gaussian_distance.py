"""The distance between two linear systems with Gaussian noise over a run (core part 15; new,
unpublished: ``R-0312``).

The real system and its model are

.. math::

   x^+ = A x + B u + E w + c + F \\xi,\\ y = C x, \\qquad
   \\hat x^+ = \\hat A \\hat x + \\hat B \\hat u + \\hat c + \\hat F \\hat\\xi,\\
   \\hat y = \\hat C \\hat x,

with standard Gaussian :math:`\\xi, \\hat\\xi`, and the controller answers the model's input by
:math:`u = R \\hat u + Q \\hat x + K (x - P \\hat x)` (`girard2009hierarchical`, Thm. 2). The two
noises are drawn together with a covariance :math:`S_t = \\mathbb E[\\xi_t \\hat\\xi_t^\\top]` that
is fixed in advance. What is computed (assumptions: :class:`GaussianPair`):

- ``"steps"``: a bound on the chance of a gap over the whole run, for any such pair. Good for
  small chances;
- ``"falling"``: a second bound, nearly exact, only for an output gap that is a one-dimensional
  process of its own;
- :func:`certificate_chance`: a bound from a quadratic certificate of the two systems *without*
  noise, proven by :func:`~ddma.core.check_certificate`. It needs only the covariance of the
  noise, not that it is Gaussian, and is much larger.

Linear systems are split into a noise-free and a noise part as in stochastic predictive control
(`hewing2018stochastic`, Sec. IV).

The best covariances :math:`S_t` for the sum of the squared gaps have a closed form. For systems
without inputs and disturbances whose outputs determine the noises (for example :math:`C F` and
:math:`\\hat C \\hat F` invertible) that number is the adapted Wasserstein distance of two Gaussian
processes (`gunasingam2025adapted`, Thm. 1.1, for one output and one noise;
`acciaio2025entropic`, Thm. 2.4, for vectors). Otherwise the past of the states tells more than the
past of the outputs, and the number can be larger. All numbers are computed in floating point; the
rounding is not bounded. Entries that cancel up to a share of ``1e-12`` count as 0, also when the
inputs of the model are unbounded.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np

from ..certificate.certificates import Certificate
from ..certificate.matrix_check import largest_on_ellipsoid, largest_quadratic_at
from ..geometry.sets import same_set
from ..guarantee.guarantees import Citation, Guarantee
from ..system.noise import GaussianNoise
from ..system.statespace import LinearSystem, _LinearOutput
from ..system.stochastic import StochasticSystem
from ..system.stochastic_ct import Quadratic
from ..system.systems import identity_output
from .relations import Distance
from .run_distance import (
    ComparedSystems,
    GapAbove,
    GapChances,
    LargestGap,
    RandomDistance,
    SumOfGaps,
    _check_horizon,
)

__all__ = ["CoupledRun", "GaussianPair", "certificate_chance"]

RESULT = "R-0312"
_SPLIT = Citation("hewing2018stochastic", "Sec. IV (nominal part and error part)")
_ADAPTED = Citation("acciaio2025entropic", "Thms. 2.4, 2.5 (the best way to draw the noises)")
_INTERFACE = Citation("girard2009hierarchical", "Thm. 2 (the interface)")
#: entries below this share of the terms they are summed from are rounding
_ROUND = 1e-12
_CELLS = 1000


@dataclass(frozen=True, eq=False)
class _Linear:
    """``x+ = A x + B u + E w + c + F xi``, ``y = C x`` with standard Gaussian ``xi``."""

    A: np.ndarray
    B: np.ndarray
    E: np.ndarray
    c: np.ndarray
    C: np.ndarray
    F: np.ndarray
    inputs: Any
    disturbance: Any


def _read(system, who: str) -> _Linear:
    """The matrices of a linear system with Gaussian noise, or without noise."""
    F = None
    if hasattr(system, "nominal") and hasattr(system, "noise_matrix"):  # LinearGaussianSystem
        s, F, shift = system.nominal, np.asarray(system.noise_matrix, float), 0.0
    elif isinstance(system, LinearSystem):
        s, F, shift = system, np.zeros((system.n_x, 0)), 0.0
    elif isinstance(system, StochasticSystem) and system.noise_form is not None:
        form = system.noise_form
        s = getattr(form.nominal, "__self__", None)
        law = system.law
        if not isinstance(s, LinearSystem) or getattr(form.nominal, "__func__", None) is not (
            LinearSystem.step
        ):
            raise TypeError(f"the {who} system must be linear apart from its noise")
        if not isinstance(law, GaussianNoise) or law.cut_off is not None:
            raise TypeError(f"the noise of the {who} system must be Gaussian without a cut-off")
        if form.clip_to is not None or callable(form.scale):
            raise TypeError(f"the {who} system must have constant noise and no clipping")
        scale = np.ones(s.n_x) if form.scale is None else np.broadcast_to(form.scale, (s.n_x,))
        F, shift = scale[:, None] * _root(law.cov), scale * law.mean
        # the record may have been changed after it was built from the linear system
        s = replace(s, input_space=system.input_space, disturbance=system.disturbance)
        if system.output_map is not s.output_map and not _same_output(system.output_map, s):
            raise TypeError(f"the {who} system has an output map of its own")
    else:
        raise TypeError(
            f"the {who} system must be a LinearSystem, a LinearGaussianSystem or a "
            "StochasticSystem built from a LinearSystem"
        )
    if not s.is_discrete_time:
        raise TypeError(f"the {who} system must move in steps")
    if np.any(s.D) or not (
        s.output_map is None
        or s.output_map is identity_output
        or isinstance(s.output_map, _LinearOutput)
    ):
        raise TypeError(f"the output of the {who} system must be C x")
    if getattr(system, "measurement_noise", None) is not None:
        raise ValueError(f"the controller sees exact states; the {who} system has reading errors")
    W = None if s.disturbance is None else getattr(s.disturbance, "support", s.disturbance)
    return _Linear(s.A, s.B, s.E, s.c + shift, s.C, F, s.input_space, W)


def _root(cov) -> np.ndarray:
    """``F`` with ``F F' = cov``: standard deviations times the symmetric root of the correlations.
    Directions without noise get exactly none: their rounding would look like noise that can be
    observed."""
    sd = np.sqrt(np.diag(cov))
    unit = np.where(sd > 0, sd, 1.0)
    w, V = np.linalg.eigh(cov / np.outer(unit, unit))
    w = np.where(w > 1e-13 * max(w.max(initial=0.0), 0.0), w, 0.0)
    return sd[:, None] * ((V * np.sqrt(w)) @ V.T)


def _observed(F) -> tuple:
    """``(F^+, N)``: the noise ``xi`` is ``F^+ (F xi)`` plus ``N`` times fresh standard noise. The
    rows of ``F`` are scaled first, so that the units of the states do not matter."""
    size = np.linalg.norm(F, axis=1)
    unit = np.where(size > 0, size, 1.0)
    U, s, Vt = np.linalg.svd(F / unit[:, None])
    k = int((s > 1e-12 * s.max(initial=0.0)).sum())
    return (Vt[:k].T / s[:k]) @ (U[:, :k].T / unit), Vt[k:].T


def _same_output(output_map, s) -> bool:
    if isinstance(output_map, _LinearOutput):
        return np.array_equal(output_map.C, s.C)
    return output_map in (None, identity_output) and s.output_map in (None, identity_output)


def _box(S, n: int, what: str) -> tuple:
    """Middle and half widths of the box around a set of inputs or disturbances."""
    if not n:
        return np.zeros(0), np.zeros(0)
    if S is None:
        raise ValueError(f"the set of the {what} is needed")
    S = S if hasattr(S, "lo") else S.box_hull()
    lo, hi = np.asarray(S.lo, float), np.asarray(S.hi, float)
    free = ~(np.isfinite(lo) & np.isfinite(hi))
    mid = np.where(free, 0.0, 0.5 * (np.where(free, 0, lo) + np.where(free, 0, hi)))
    return mid, np.where(free, np.inf, np.maximum(hi - mid, mid - lo))


def _spread(rows, half) -> np.ndarray:
    """``|rows| @ half`` with 0 * inf = 0."""
    a = np.abs(rows)
    with np.errstate(invalid="ignore"):
        return np.where(a == 0, 0.0, a * half).sum(axis=-1)


def _clean(total, *terms) -> np.ndarray:
    """``total`` with entries that are rounding of the summed ``terms`` set to 0."""
    size = sum(np.abs(t) for t in terms)
    return np.where(np.abs(total) <= _ROUND * size, 0.0, total)


def _tail(d, sd) -> np.ndarray:
    """P(y > d) for y ~ N(0, sd^2); for sd = 0 it is 1 where d < 0."""
    from scipy.special import ndtr

    d, sd = np.broadcast_arrays(np.asarray(d, float), np.asarray(sd, float))
    with np.errstate(invalid="ignore"):
        z = np.divide(d, sd, out=np.where(d < 0, -np.inf, np.inf), where=sd > 0)
    return np.where(np.isnan(z) | np.isnan(d), 1.0, ndtr(-z))  # what is unknown counts as above


def _over(d, sd) -> np.ndarray:
    """E max(y - d, 0) for y ~ N(0, sd^2)."""
    d, sd = np.broadcast_arrays(np.asarray(d, float), np.asarray(sd, float))
    with np.errstate(over="ignore", under="ignore"):
        z = np.divide(d, sd, out=np.zeros(d.shape), where=sd > 0)
        inner = sd * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) - d * _tail(d, sd)
    return np.where(sd > 0, np.maximum(inner, 0.0), np.maximum(-d, 0.0))


@dataclass(frozen=True, eq=False)
class GaussianPair:
    """Two linear systems with Gaussian noise that run together for ``horizon`` steps
    (module docstring; ``R-0312``).

    - ``concrete``, ``abstract``: a :class:`~ddma.core.StochasticSystem` built from a
      :class:`~ddma.core.LinearSystem` with constant Gaussian noise, a
      :class:`~ddma.methods.linear_gaussian_reduction.LinearGaussianSystem` (keeps the noise
      matrix :math:`F`), or a :class:`~ddma.core.LinearSystem` without noise. Only the concrete one
      may have a disturbance :math:`w`.
    - ``start``: the two first states :math:`(x_0, \\hat x_0)`; default both 0.
    - ``interface``: an object with the matrices ``R, Q, K, P``
      (:class:`~ddma.methods.hierarchical_control.LinearInterface`). Default for systems of the same
      size: the same input, :math:`P = I, R = I, Q = 0, K = 0`.
    - ``draws``: how the noises are drawn together. ``"best"``: the covariances :math:`S_t` with the
      smallest sum of squared gaps; ``"same"``: :math:`\\xi = \\hat\\xi`; ``"independent"``; or one
      matrix :math:`S` with largest singular value at most 1. For a ``StochasticSystem``, which
      keeps only the covariance of its noise, :math:`F` is here the standard deviations times the
      symmetric root of the correlations, whatever matrix it was built with.
    - ``norm``: ``"inf"`` or ``"2"``, how the gap of the outputs is measured.

    The equations are taken to hold at every state; the state sets of the records are not used. The
    inputs :math:`\\hat u` and the disturbance may depend on the past in any way. If the answer
    :math:`u` can leave the input set of the real system, every claim counts until that
    happens (``until``), and :attr:`input_exit` bounds its chance. Sets of inputs are used through
    the box around them; a side without a limit counts as no limit on both sides (still valid, but
    :attr:`input_exit` may then be 1)."""

    concrete: Any
    abstract: Any
    horizon: int
    start: Any = None
    interface: Any = None
    draws: Any = "best"
    norm: str = "inf"
    _c: _Linear = field(init=False, repr=False)
    _a: _Linear = field(init=False, repr=False)

    def __post_init__(self):
        c, a = _read(self.concrete, "concrete"), _read(self.abstract, "abstract")
        n, r, m, q = c.A.shape[0], a.A.shape[0], c.B.shape[1], a.B.shape[1]
        if a.E.shape[1]:
            raise ValueError("the abstract system must have no disturbance")
        if c.C.shape[0] != a.C.shape[0]:
            raise ValueError("the two systems have different numbers of outputs")
        periods = {getattr(getattr(s, "time", None), "period", None)
                   for s in (getattr(self.concrete, "nominal", self.concrete),
                             getattr(self.abstract, "nominal", self.abstract))}  # fmt: skip
        if len(periods - {None}) > 1:
            raise ValueError("the two systems take steps of different length")
        i = self.interface
        if i is None:
            if n != r or m != q:
                raise ValueError("systems of different sizes need an interface (R, Q, K, P)")
            maps = (np.eye(m), np.zeros((m, n)), np.zeros((m, n)), np.eye(n))
        else:
            maps = tuple(np.asarray(getattr(i, k), float) for k in "RQKP")
        for name, M, shape in zip("RQKP", maps, ((m, q), (m, r), (m, n), (n, r))):
            if M.shape != shape or not np.all(np.isfinite(M)):
                raise ValueError(f"{name} of the interface must be a finite matrix {shape}")
        if self.norm not in ("inf", "2"):
            raise ValueError("norm must be 'inf' or '2'")
        start = (np.zeros(n), np.zeros(r)) if self.start is None else self.start
        start = tuple(np.asarray(v, float).reshape(-1) for v in start)
        if start[0].shape != (n,) or start[1].shape != (r,):
            raise ValueError(f"start needs a state with {n} and one with {r} coordinates")
        if not all(np.all(np.isfinite(v)) for v in start):
            raise ValueError("the first states must be finite")
        for name, v in (("_c", c), ("_a", a), ("_maps", maps), ("start", start),
                        ("horizon", _check_horizon(self.horizon, none_ok=False))):  # fmt: skip
            object.__setattr__(self, name, v)
        _ = self._draws  # refuses wrong draws at once

    # ------------------------------------------------------------------ the pair as one system
    @cached_property
    def _joint(self) -> dict:
        """The system of ``s = (x - P xa, xa)`` with the noise in two parts."""
        c, a = self._c, self._a
        R, Q, K, P = self._maps
        n, r = P.shape
        rest = _clean(c.A @ P + c.B @ Q - P @ a.A, np.abs(c.A) @ np.abs(P),
                      np.abs(c.B) @ np.abs(Q), np.abs(P) @ np.abs(a.A))  # fmt: skip
        push = _clean(c.B @ R - P @ a.B, np.abs(c.B) @ np.abs(R), np.abs(P) @ np.abs(a.B))
        out = _clean(c.C @ P - a.C, np.abs(c.C) @ np.abs(P), a.C)
        u_mid, u_half = _box(a.inputs, a.B.shape[1], "abstract input")
        w_mid, w_half = _box(c.disturbance, c.E.shape[1], "disturbance")
        G = np.block([[push, c.E], [a.B, np.zeros((r, c.E.shape[1]))]])
        mid = np.concatenate([u_mid, w_mid])
        return {
            "A": np.block([[c.A + c.B @ K, rest], [np.zeros((r, n)), a.A]]),
            "G": G,
            "half": np.concatenate([u_half, w_half]),
            "shift": np.concatenate([c.c - P @ a.c, a.c]) + G @ mid,
            "Tc": np.vstack([c.F, np.zeros((r, c.F.shape[1]))]),
            "Ta": np.vstack([-P @ a.F, a.F]),
            "gap": np.hstack([c.C, out]),
            "input": np.hstack([K, Q]),
            "s0": np.concatenate([self.start[0] - P @ self.start[1], self.start[1]]),
            "u_mid": u_mid,
            "u_half": u_half,
        }

    @cached_property
    def _weights(self) -> list:
        """Per step ``t`` the matrix ``M`` for which noise ``z`` at step ``t`` adds ``z' M z`` to
        the sum of the squared gaps after it."""
        j, out = self._joint, []
        H = j["gap"].T @ j["gap"]
        M = np.zeros_like(H)
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self.horizon):
                M = H + j["A"].T @ M @ j["A"]
                out.append(M)
        if not np.all(np.isfinite(M)):
            raise ValueError("the gap grows beyond all numbers: take fewer steps or other draws")
        return out[::-1]

    @cached_property
    def _draws(self) -> list:
        """Per step ``(S, L)``: the noise of the model is ``S' xi + L eta`` with fresh standard
        noise ``eta``, so ``S`` is the covariance of the two and ``S' S + L L' = I``."""
        p, q = self._c.F.shape[1], self._a.F.shape[1]
        d = self.draws
        if isinstance(d, str):
            if d == "independent":
                return [(np.zeros((p, q)), np.eye(q))] * self.horizon
            if d == "same":
                if p != q:
                    raise ValueError("'same' needs noises with the same number of coordinates")
                return [(np.eye(p), np.zeros((p, 0)))] * self.horizon
            if d != "best":
                raise ValueError("draws must be 'best', 'same', 'independent' or a matrix")
            j, out = self._joint, []
            for M in self._weights:
                U, s, Vt = np.linalg.svd(j["Ta"].T @ M @ j["Tc"])
                k = int((s > _ROUND * max(s.max(initial=0.0), 1e-300)).sum())
                out.append((-(Vt[:k].T @ U[:, :k].T), U[:, k:]))
            return out
        S = np.asarray(d, float)
        if S.shape != (p, q) or not np.all(np.isfinite(S)):
            raise ValueError(f"the covariance of the draws must be a finite matrix {(p, q)}")
        U, s, Vt = np.linalg.svd(S)
        if s.max(initial=0.0) > 1 + 1e-12:
            raise ValueError("no two standard Gaussian noises have this covariance: its largest "
                             "singular value is above 1")  # fmt: skip
        s = np.where(s > 1 - 1e-14, 1.0, s)  # rounding of an orthogonal matrix
        k = len(s)
        rest = np.concatenate([np.sqrt(1 - s * s), np.ones(q - k)])
        return [((U[:, :k] * s) @ Vt[:k], Vt.T[:, rest > 0] * rest[rest > 0])] * self.horizon

    def noise_covariance(self, t: int = 0) -> np.ndarray:
        """The covariance of the noises :math:`(F \\xi, \\hat F \\hat\\xi)` of the two states at
        step ``t``, drawn together. With ``draws="best"`` it can change from step to step."""
        F, Fa, S = self._c.F, self._a.F, self._draws[t][0]
        X = F @ S @ Fa.T
        return np.block([[F @ F.T, X], [X.T, Fa @ Fa.T]])

    @cached_property
    def _step_noise(self) -> list:
        """The covariance of the noise of ``s`` per step, from its factor: where the noises of the
        two systems cancel, nothing is left."""
        j, out, last = self._joint, [], None
        for S, L in self._draws:
            if last is None or S is not last:
                common = _clean(j["Tc"] + j["Ta"] @ S.T, np.abs(j["Tc"]),
                                np.abs(j["Ta"]) @ np.abs(S.T))  # fmt: skip
                own = j["Ta"] @ L
                last, Z = S, common @ common.T + own @ own.T
            out.append(Z)
        return out

    @cached_property
    def _state_covariances(self) -> list:
        A, V = self._joint["A"], np.zeros_like(self._joint["A"])
        out = [V]
        with np.errstate(over="ignore", invalid="ignore"):  # see _deviations
            for Z in self._step_noise:
                V = A @ V @ A.T + Z
                out.append(0.5 * (V + V.T))
        return out

    def _ranges(self, rows) -> tuple:
        """``(middle, reach)``, each ``(N + 1, rows)``: the bounded part of ``rows @ s_k`` lies in
        ``middle +- reach`` and takes both ends."""
        j = self._joint
        mean, W, reach = j["s0"], np.asarray(rows, float), np.zeros(len(rows))
        mid, out = [W @ mean], [reach]
        with np.errstate(over="ignore", invalid="ignore"):
            for _ in range(self.horizon):
                reach = reach + _spread(W @ j["G"], j["half"])
                mean = j["A"] @ mean + j["shift"]
                W = W @ j["A"]
                mid.append(rows @ mean)
                out.append(reach)
        mid, out = np.array(mid), np.array(out)
        lost = ~(np.isfinite(mid) & np.isfinite(out))  # too large to compute: no limit
        return np.where(lost, 0.0, mid), np.where(lost, np.inf, out)

    def _deviations(self, rows) -> np.ndarray:
        """Standard deviation of ``rows @ s_k``, ``(N + 1, rows)``; infinite where the covariance
        has become too large to compute."""
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.array([np.einsum("ij,jk,ik->i", rows, V, rows) for V in self._state_covariances])
        return np.sqrt(np.where(np.isfinite(v), np.maximum(v, 0.0), np.inf))

    @cached_property
    def _gap(self) -> tuple:
        rows = self._joint["gap"]
        mid, reach = self._ranges(rows)
        return mid, reach, self._deviations(rows)

    # ------------------------------------------------------------------ the chance of a gap
    @cached_property
    def input_exit(self) -> float:
        """A bound on the chance that the answer :math:`u` leaves the input set of the real system,
        a box, at some step; 0 when it can't."""
        m, U = self._c.B.shape[1], self._c.inputs
        if not m or not self.horizon:
            return 0.0
        if not hasattr(U, "lo"):
            raise TypeError("the input set of the real system must be a box")
        j = self._joint
        rows, R = j["input"], self._maps[0]
        mid, reach = self._ranges(rows)
        sd = self._deviations(rows)[:-1]
        mid = mid[:-1] + R @ j["u_mid"]
        reach = reach[:-1] + _spread(R, j["u_half"])
        lo, hi = np.asarray(U.lo, float), np.asarray(U.hi, float)
        room = _ROUND * (1 + np.abs(mid) + np.where(np.isfinite(reach), reach, 0.0))
        with np.errstate(invalid="ignore"):
            up = np.where(np.isinf(hi), 0.0, _tail(hi + room - mid - reach, sd))
            down = np.where(np.isinf(lo), 0.0, _tail(mid - reach - lo + room, sd))
        return float(min(1.0, (up + down).sum()))

    @property
    def until(self) -> str:
        """When a run ends early: when the answer leaves the input set; empty if it can't."""
        return "the answer leaves the input set of the real system" if self.input_exit else ""

    def _by_steps(self, epsilon: float) -> float:
        mid, reach, sd = self._gap
        rows = _tail(epsilon - mid - reach, sd) + _tail(epsilon + mid - reach, sd)
        if self.norm == "inf" or mid.shape[1] == 1:
            return float(min(1.0, np.minimum(rows, 1.0).sum()))
        from scipy.special import gammaincc

        size, top, rank = self._ball
        far = np.maximum(epsilon - size, 0.0)
        z = np.divide(far, top, out=np.full(far.shape, np.inf), where=top > 0)
        chance = np.where(epsilon < size, 1.0, gammaincc(rank / 2, 0.5 * z * z))
        return float(min(1.0, chance.sum()))

    @cached_property
    def _ball(self) -> tuple:
        """For the 2-norm, per step: size of the bounded part, largest standard deviation in any
        direction, number of directions with noise."""
        mid, reach, _ = self._gap
        H = self._joint["gap"]
        with np.errstate(over="ignore", invalid="ignore"):
            shape = [H @ V @ H.T for V in self._state_covariances]
        size = np.linalg.norm(np.abs(mid) + reach, axis=1)
        lost = np.array([not np.all(np.isfinite(Y)) for Y in shape])
        size = np.where(lost, np.inf, size)  # too large to compute: no limit
        eig = [np.linalg.eigvalsh(np.zeros_like(Y) if bad else Y) for Y, bad in zip(shape, lost)]
        top = np.array([max(e[-1], 0.0) for e in eig])
        rank = [max(1, int((e > 1e-14 * max(e[-1], 0.0)).sum())) for e in eig]
        return size, np.sqrt(top), np.array(rank)

    @cached_property
    def _alone(self) -> list | None:
        """Per output the number ``a`` with ``gap+ = a gap + ...``; None if one output has none."""
        out = []
        for h in self._joint["gap"]:
            size = h @ h
            if not size:
                return None
            g = h @ self._joint["A"]
            a = float(g @ h / size)
            if np.any(np.abs(g - a * h) > _ROUND * (np.abs(h) @ np.abs(self._joint["A"]))):
                return None
            out.append(a)
        return out

    def _by_falling(self, epsilon: float, cells: int = _CELLS) -> float:
        """The bound ``"falling"`` (``R-0312``, item 3) with ``cells`` cells."""
        from scipy.special import ndtr

        j, total = self._joint, 0.0
        for i, a in enumerate(self._alone):
            h = j["gap"][i]
            first = abs(float(h @ j["s0"]))
            if first > epsilon:
                return 1.0
            if not epsilon:
                return self._by_steps(epsilon)
            push = abs(float(h @ j["shift"])) + float(_spread(h @ j["G"], j["half"]))
            edges = np.linspace(0.0, epsilon, cells + 1)
            sds = [np.sqrt(max(float(h @ Z @ h), 0.0)) for Z in self._step_noise]
            above, kernel, out, last = np.zeros(cells), None, None, None  # never too small
            for t in range(self.horizon - 1, -1, -1):
                at = edges[1:] if t else np.array([first])
                mean = abs(a) * at + push
                if not np.all(np.isfinite(mean)):
                    return 1.0
                if t == 0 or sds[t] != last:
                    if sds[t] > 0:
                        up = ndtr((edges[None] - mean[:, None]) / sds[t])
                        down = ndtr((-edges[None] - mean[:, None]) / sds[t])
                        kernel = np.maximum(np.diff(up - down, axis=1), 0.0)
                        out = ndtr((mean - epsilon) / sds[t]) + ndtr((-mean - epsilon) / sds[t])
                    else:
                        kernel = np.zeros((len(at), cells))
                        k = np.maximum(np.searchsorted(edges, mean, side="left") - 1, 0)
                        kernel[np.flatnonzero(k < cells), k[k < cells]] = 1.0
                        out = (k >= cells).astype(float)
                    last = sds[t]
                above = out + kernel @ above
            total += float(above[0]) if self.horizon else 0.0
        return float(min(total, 1.0))

    def chance(self, epsilon: float, bound: str = "best", cells: int = _CELLS) -> float:
        """A bound on the chance that the gap of the outputs is above ``epsilon`` at some step
        :math:`0, \\dots, N`. ``bound``: ``"steps"``, ``"falling"`` or the smaller one
        (``"best"``; ``"falling"`` only where it applies). ``cells``: pieces of the function for
        ``"falling"``; every number gives a valid bound, more give a smaller one."""
        epsilon = float(epsilon)
        if not 0 <= epsilon < np.inf:
            raise ValueError("epsilon must be a finite number >= 0")
        if bound not in ("best", "steps", "falling"):
            raise ValueError("bound must be 'best', 'steps' or 'falling'")
        fits = self._alone is not None and (self.norm == "inf" or len(self._alone) == 1)
        if bound == "falling" and not fits:
            raise ValueError("'falling' needs an output gap that is a process of its own")
        values = [self._by_steps(epsilon)] if bound != "falling" else []
        if fits and bound != "steps":
            values.append(self._by_falling(epsilon, int(cells)))
        return min(values)

    # ------------------------------------------------------------------ averages
    def _tail_average(self, e: float) -> float:
        """A bound on E max(G - e, 0), G the largest gap: the same added up over the steps."""
        mid, reach, sd = self._gap
        if self.norm == "inf" or mid.shape[1] == 1:
            far = np.where(np.isfinite(reach), reach, 0.0)
            if np.any(np.isinf(reach)):
                return np.inf
            return float((_over(e - mid - far, sd) + _over(e + mid - far, sd)).sum())
        from scipy.special import gammaincc, gammaln

        size, top, rank = self._ball
        if np.any(np.isinf(size)):
            return np.inf
        d = e - size
        z = np.divide(np.maximum(d, 0), top, out=np.zeros(d.shape), where=top > 0)
        mean = np.sqrt(2) * np.exp(gammaln((rank + 1) / 2) - gammaln(rank / 2))
        inner = mean * gammaincc((rank + 1) / 2, z * z / 2) - z * gammaincc(rank / 2, z * z / 2)
        return float((np.maximum(top * inner, 0.0) + np.maximum(-d, 0.0)).sum())

    def average_largest(self, points: int = 100) -> float:
        """A bound on the average of the largest gap of the run: calculated from
        :meth:`chance` at ``points`` sizes of the gap (``R-0312``; ``R-0243``, item 5)."""
        grid, chances = self._table(points)
        if grid is None:
            return np.inf
        return float(grid[0] + np.diff(grid) @ chances[:-1] + self._tail_average(grid[-1]))

    def _table(self, points: int) -> tuple:
        mid, reach, sd = self._gap
        if np.any(np.isinf(reach)) or np.any(np.isinf(sd)):
            return None, None
        if points < 2:
            raise ValueError("points must be at least 2")
        most = np.linalg.norm(np.abs(mid) + reach + 8 * sd, axis=1).max()
        grid = np.linspace(0.0, most, points)
        return grid, np.array([self.chance(e, cells=400) for e in grid])

    def average_sum(self) -> float:
        """A bound on the average of the gaps of all steps added up (exact for one output, no
        inputs and no disturbance)."""
        mid, reach, sd = self._gap
        if mid.shape[1] == 1:
            m, s = np.abs(mid[:, 0]), sd[:, 0]
            exact = _over(-m, s) + _over(m, s)  # E |m + y|
            free = reach[:, 0] == 0
            return float(np.where(free, exact, m + reach[:, 0] + s * np.sqrt(2 / np.pi)).sum())
        size = np.linalg.norm(np.abs(mid) + reach, axis=1)
        noise = np.sqrt((sd**2).sum(axis=1))
        still = ~np.any(reach > 0, axis=1)
        with np.errstate(invalid="ignore"):
            return float(np.where(still, np.hypot(size, noise), size + noise).sum())

    def average_squares(self) -> float:
        """The average of the squared 2-norms of the gaps of all steps added up; a bound when the
        model has inputs or the real system a disturbance. For ``draws="best"`` and without these
        two, no way of drawing the noises together gives less (``R-0312``, item 5)."""
        mid, reach, sd = self._gap
        size, noise = np.linalg.norm(np.abs(mid) + reach, axis=1), (sd**2).sum(axis=1)
        still = ~np.any(reach > 0, axis=1)
        return float(np.where(still, size**2 + noise, (size + np.sqrt(noise)) ** 2).sum())

    # ------------------------------------------------------------------ guarantees
    def _guarantee(self, claim, *sources) -> Guarantee:
        note = "for the given first states and this way of drawing the noises together"
        if self.until:
            note += (
                f"; the answer leaves the input set with probability at most {self.input_exit:g}"
            )
        sources = (_SPLIT, *sources, *((_INTERFACE,) if self.interface is not None else ()),
                   *((_ADAPTED,) if isinstance(self.draws, str) and self.draws == "best"
                     else ()))  # fmt: skip
        claim = replace(claim, between=self._between)
        return Guarantee(claim, sources=sources, results=(RESULT, "R-0242"), note=note)

    @property
    def _between(self) -> ComparedSystems:
        gap = Distance(self.norm).metric
        return ComparedSystems(self.concrete, self.abstract, self.start, gap)

    def distance(self, cost=None) -> Guarantee:
        """The distance for ``cost`` (:class:`~ddma.core.GapAbove` with a number,
        :class:`~ddma.core.LargestGap`, default, or :class:`~ddma.core.SumOfGaps`): a guarantee
        with the claim :class:`~ddma.core.RandomDistance`."""
        cost = LargestGap() if cost is None else cost
        if isinstance(cost, GapAbove):
            match = Distance(self.norm)
            if cost.match is not None and cost.match != match:
                raise ValueError(f"this pair measures the gap in the {self.norm}-norm")
            cost, value = GapAbove(cost.epsilon, match), self.chance(cost.epsilon)
            proof = "covariances and ranges per step"
        elif isinstance(cost, LargestGap):
            value, proof = self.average_largest(), "from the chances for many sizes of the gap"
        elif isinstance(cost, SumOfGaps):
            value, proof = self.average_sum(), "the average gap of every step"
        else:
            raise TypeError("the cost must be GapAbove, LargestGap or SumOfGaps")
        if not np.isfinite(value):
            raise ValueError("the gap has no bound: the inputs of the model need a bounded set")
        claim = RandomDistance(cost, self.horizon, value, proof=proof, until=self.until)
        return self._guarantee(claim)

    def chances(self, epsilons) -> Guarantee:
        """A table of chances that all hold for one way of drawing the noises together: a
        guarantee with the claim :class:`~ddma.core.GapChances`."""
        eps = np.unique(np.asarray(epsilons, float))
        values = tuple(self.chance(e) for e in eps)
        return self._guarantee(
            GapChances(tuple(eps), values, self.horizon, shared=True, until=self.until)
        )

    # ------------------------------------------------------------------ running it
    def controller(self, policy, rng) -> CoupledRun:
        """The controller of the real system that keeps the model's state in mind and plays
        ``policy(t, xa)``, a controller of the model."""
        return CoupledRun(self, policy, rng)


class CoupledRun:
    """The controller behind a :class:`GaussianPair` for one run of the real system. In each step
    call :meth:`input` with the state, apply the answer, then :meth:`observe` with the next state.

    :meth:`observe` computes the noise that acted on the real system and draws the noise of the
    model given it, so that both have the covariance of the pair (``R-0312``, item 6). With a
    disturbance it has to be told :math:`w` after the step. ``left_inputs`` becomes True
    once an answer was outside the input set of the real system: from then on no bound of the pair
    counts for this run."""

    def __init__(self, pair: GaussianPair, policy, rng):
        self.pair, self.policy, self.rng = pair, policy, rng
        self.t, self.model_state = 0, np.array(pair.start[1])
        self._x = self._u = self._ua = None
        self.left_inputs = False
        self._pinv, self._unseen = _observed(pair._c.F)

    def input(self, x) -> np.ndarray:
        """The input of the real system at the state ``x``."""
        if self._u is not None:
            raise RuntimeError("call observe with the next state first")
        if self.t >= self.pair.horizon:
            raise RuntimeError(f"the run has only {self.pair.horizon} steps")
        R, Q, K, P = self.pair._maps
        x, a = np.array(x, float).reshape(-1), self.model_state
        if x.shape != (P.shape[0],):
            raise ValueError(f"the state needs {P.shape[0]} coordinates")
        if not self.t and not np.allclose(x, self.pair.start[0], rtol=1e-9, atol=1e-9):
            raise ValueError("the run has to begin at the first state of the pair")
        ua = np.array(self.policy(self.t, a.copy()), float).reshape(R.shape[1])
        if not _inside(self.pair._a.inputs, ua):
            raise ValueError(f"the policy played {ua}, outside the input set of the model")
        u = R @ ua + Q @ a + K @ (x - P @ a)
        self.left_inputs |= not _inside(self.pair._c.inputs, u)
        self._x, self._u, self._ua = x, u, ua
        return u.copy()

    def observe(self, x_next, w=None) -> np.ndarray:
        """Take in the next state of the real system (and the disturbance that acted). Returns the
        next state of the model."""
        if self._u is None:
            raise RuntimeError("call input first")
        c, a = self.pair._c, self.pair._a
        if c.E.shape[1] and w is None:
            raise ValueError("the disturbance of this step is needed to find the noise")
        w = np.zeros(c.E.shape[1]) if w is None else np.asarray(w, float).reshape(-1)
        if not _inside(c.disturbance, w):
            raise ValueError(f"the disturbance {w} is outside its set")
        x_next = np.asarray(x_next, float).reshape(-1)
        if x_next.shape != self._x.shape:
            raise ValueError(f"the state needs {len(self._x)} coordinates")
        noise = x_next - (c.A @ self._x + c.B @ self._u + c.E @ w + c.c)
        S, L = self.pair._draws[self.t]
        xi = self._pinv @ noise + self._unseen @ self.rng.standard_normal(self._unseen.shape[1])
        xi_model = S.T @ xi + L @ self.rng.standard_normal(L.shape[1])
        self.model_state = a.A @ self.model_state + a.B @ self._ua + a.c + a.F @ xi_model
        self.t, self._u = self.t + 1, None
        return self.model_state.copy()


def _inside(S, v) -> bool:
    """Whether ``v`` lies in the box around ``S``, up to rounding."""
    if not v.size or S is None:
        return True
    S = S if hasattr(S, "lo") else S.box_hull()
    lo, hi = np.asarray(S.lo, float), np.asarray(S.hi, float)
    room = 1e-9 * (1 + np.abs(v))
    return bool(np.all((v >= lo - room) & (v <= hi + room)))


def certificate_chance(
    certificate: Certificate, noise, epsilon: float, horizon: int, start=None
) -> Guarantee:
    """The chance of a gap above ``epsilon`` (max-norm of the outputs) within ``horizon`` steps,
    from a certificate of the two systems without noise (``R-0312``, item 4).

    ``certificate``: from :func:`~ddma.core.check_certificate` for a
    :class:`~ddma.core.SystemPair` that answers the abstract inputs, with a
    :class:`~ddma.core.Quadratic` :math:`V = z^\\top M z`, :math:`M \\succeq 0`, of the pair of
    states and :math:`V^+ \\le \\kappa V + c` everywhere. The noise must have mean 0 and be
    independent of the past.

    - ``noise``: a :class:`GaussianPair`, whose covariances of all steps are used and whose
      matrices, input sets and disturbances must be those of the certified systems (a mean of its
      noise belongs in their offset ``c``). Or the covariance as a matrix, when it is the same in
      every step, or one matrix per step; then the noise need not be Gaussian, and that its mean
      is 0 is up to the caller.
    - ``start``: the two first states; for a pair by default its own.

    The number holds for the answers that the certificate was proven with."""
    p = certificate.problem
    if not p.is_pair or p.system.answers != "concrete":
        raise TypeError("the certificate must be one of two systems, the concrete one answering")
    if not isinstance(certificate.V, Quadratic) or not certificate.V.is_semidefinite:
        raise TypeError("V must be quadratic without negative values")
    if p.domain.n_rows or len(p.domain.H_eq):
        finite = np.isfinite(np.concatenate([p.domain.k, p.domain.k_eq]))
        if np.any(finite):
            raise ValueError(
                "noise can leave every bounded set: the certificate must hold at every state"
            )
    certificate._need_every_state("a chance for the whole run")
    d = p.numbers
    if d.form != "sum" or np.isfinite(d.level):
        raise ValueError("the inequality must have the form 'sum' and hold at every level")
    horizon, epsilon = _check_horizon(horizon, none_ok=False), float(epsilon)
    if not 0 < epsilon < np.inf:
        raise ValueError("epsilon must be a finite number > 0")
    for s in p.systems:
        if (
            not isinstance(s, LinearSystem)
            or np.any(s.D)
            or not (
                s.output_map in (None, identity_output) or isinstance(s.output_map, _LinearOutput)
            )
        ):
            raise TypeError("the outputs must be C x")
    if isinstance(noise, GaussianPair):
        for who, mine, s in zip(("concrete", "abstract"), (noise._c, noise._a), p.systems):
            for name in "ABEcC":
                x, y = getattr(mine, name), getattr(s, name)
                if x.shape != y.shape or not np.allclose(x, y, rtol=1e-12, atol=1e-12):
                    raise ValueError(
                        f"{name} of the {who} system differs between the pair and the certificate "
                        "(a mean of the noise belongs in the offset c of the certified system)"
                    )
            W = getattr(s.disturbance, "support", s.disturbance)
            for what, n, x, y in (
                ("input set", s.B.shape[1], mine.inputs, s.input_space),
                ("set of disturbances", s.E.shape[1], mine.disturbance, W),
            ):
                if n and not same_set(x, y):
                    raise ValueError(
                        f"the {what} of the {who} system differs between the pair and the "
                        "certificate, which is proven for its own sets only"
                    )
        if horizon > noise.horizon:
            raise ValueError(f"the pair runs for {noise.horizon} steps only")
        start = noise.start if start is None else start
        given = [noise.noise_covariance(t) for t in range(horizon)]
    else:
        given = np.asarray(noise, float)
        given = [given] * horizon if given.ndim < 3 else list(given)
        if len(given) != horizon:
            raise ValueError(f"one covariance or one for each of the {horizon} steps is needed")
    if start is None:
        raise ValueError("the two first states are needed (start)")
    push = 0.0
    for given_t in {id(S): S for S in given}.values():
        S = GaussianNoise(0.0, given_t).cov
        if S.shape != (p.n, p.n):
            raise ValueError(f"a covariance must be a matrix {(p.n, p.n)}")
        push = max(push, float(np.sum(certificate.V.M * S)))
    rows = np.hstack([p.systems[0].C, -p.systems[1].C])
    unit = float(np.max(largest_on_ellipsoid(certificate.V, 1.0, rows), initial=0.0))
    z0 = np.concatenate([np.asarray(v, float).reshape(-1) for v in start])
    if z0.shape != (p.n,) or not np.all(np.isfinite(z0)):
        raise ValueError(f"the first states need {p.n} finite coordinates together")
    v0 = max(largest_quadratic_at(certificate.V, z0), 0.0)
    noisy = replace(
        d,
        kappa=max(d.kappa, _ROUND),
        c=max(d.c, 0.0) + push,
        average=True,
    )
    if unit == 0:
        value = 0.0
    elif not np.isfinite(unit) or noisy.kappa > 1:
        value = 1.0
    else:
        value = float(noisy.chance(v0, (epsilon / unit) ** 2, horizon))
    between = None  # the noise laws of the two systems are not known from a covariance
    if isinstance(noise, GaussianPair):
        gap, first = Distance("inf").metric, tuple(np.split(z0, [p.systems[0].n_x]))
        between = ComparedSystems(noise.concrete, noise.abstract, first, gap)
    claim = RandomDistance(
        GapAbove(epsilon, Distance("inf")),
        horizon,
        value,
        proof="a quadratic certificate of the two systems without noise",
        between=between,
    )
    return Guarantee(
        claim,
        assumptions=certificate.evidence.assumptions + certificate._rounding(None),
        confidence=certificate.evidence.confidence,
        depends_on=certificate.evidence.depends_on,
        sources=(Citation("lavaei2019compositional", "Thm. 3.6"),),
        results=(RESULT, "R-0115", "R-0295"),
        note=f"certificate checked by the rule {certificate.rule!r}",
    )
