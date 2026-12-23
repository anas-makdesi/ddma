"""Finite models of switched linear diffusions that also count exits *between* the sampling
instants (Laurenti, Lahijanian, Abate, Cardelli and Kwiatkowska 2021, [laurenti2021formal]).

The controller picks a mode :math:`a \\in \\{0, \\dots, M - 1\\}` every :math:`\\Delta t`, and in
between the state follows

.. math:: dx = (F_a x + c_a)\\,dt + G_a\\,dw .

The question is the probability that :math:`x(t)` stays in a compact set :math:`X` at **all**
times :math:`t \\in [0, \\tau]`. A model of the sampled system alone answers it only at the
instants :math:`k \\Delta t`, and a random path can leave and come back in between.

- :class:`SampledSwitchedDiffusion`: the system seen at the sampling instants, with a flag that
  says whether :math:`X` has been left at any time;
- :func:`whitened_grids`: one grid per mode, in coordinates in which the noise of that mode over
  one period is independent and of size 1 (the source's Sec. IV-C);
- :func:`diffusion_abstraction`: the finite model (Secs. IV and V of the source). From the cell
  :math:`q` to the cell :math:`q'` the probability is
  *landing in* :math:`q'` times *not leaving* :math:`X` *on the way*, each bounded over all states
  of the two cells;
- :func:`all_time_safety`: bounds for all times in :math:`[0, \\tau]`, and the controller.

**Where ddma departs from the source** (theory page ``R-0143``, with proofs and examples):

1. *The bound for the way.* The source's lower bound (its Thm. 3 and Prop. 3) rests on a covering
   argument that fails for diffusions, and with the constant ``L = 0`` that it allows for diagonal
   systems it is above the true probability in simple examples. ddma compares each face of
   :math:`X` with a Brownian motion instead (Sudakov-Fernique) and uses the
   concentration of Gaussian maxima.
   This is sound, and on the source's examples also sharper.
2. *Times that are no multiple of* :math:`\\Delta t`. The source rounds the number of steps up for
   both bounds (its Thm. 4). For the upper bound it must be rounded down.
3. *Cells across the border of* :math:`X`. The source leaves the parts of :math:`X` that no cell
   covers out of the model, and says that its upper bound may then be too small. Here every state
   of :math:`X` has a cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.abstractions import Abstraction, Method
from ..core.guarantees import Citation, Guarantee, RelationHolds, ValueBounds
from ..core.multiresolution import AdaptiveBoxPartition
from ..core.noise import GaussianNoise, _upper_tail
from ..core.polytope import as_polytope
from ..core.products import ProductSet
from ..core.random_abstraction import (
    KIND,
    FiniteStochasticSystem,
    RefinedPolicy,
    probability_bounds,
)
from ..core.rectangular import RectangularPartition
from ..core.relations import Equal, InputPoints, Precision, Relation
from ..core.sets import FiniteSet, IndexSet
from ..core.stochastic import StochasticDynamics
from ..core.stochastic_ct import LinearJumpDiffusion
from ..core.systems import _SignatureMixin, with_output
from ..core.timedomain import DiscreteTime
from .target_point_abstraction import SharedRowTransitions

__all__ = [
    "AllTimeBounds",
    "DiffusionCells",
    "SampledSwitchedDiffusion",
    "all_time_safety",
    "diffusion_abstraction",
    "whitened_grids",
]

LAURENTI = "laurenti2021formal"
RESULT = "R-0143"
_EPS = np.finfo(float).eps
_REACH = 8.0  # landing further than this many standard deviations from the mean is lumped
_MAX_CONDITION = 1e6
_MAX_STEPS = 1_000_000
_TOO_FAST = "a mode grows too fast within one period: take a shorter period"


def _numbers_set(n: int) -> FiniteSet:
    return FiniteSet(np.arange(n, dtype=float)[:, None])


# ------------------------------------------------------------------ the system
@dataclass(frozen=True, eq=False)
class SampledSwitchedDiffusion(_SignatureMixin):
    """A switched linear diffusion at the instants :math:`k \\Delta t`, with the memory of an exit
    ([laurenti2021formal], eqs. (1), (7); the flag is ddma's way to write its eq. (8)).

    - ``modes``: one :class:`~ddma.core.LinearJumpDiffusion` per mode, with ``A`` (the source's
      :math:`F(a)`), ``G`` and possibly ``c``, and without inputs, disturbance, jumps and noise that
      depends on the state. A mode with an input held at several values is several modes. The noise
      must reach every direction within one period (the source's assumption);
    - ``safe_set``: the compact set :math:`X`, a :class:`~ddma.core.Box` or a bounded
      :class:`~ddma.core.Polytope` with interior;
    - ``period``: :math:`\\Delta t`.

    A state is the vector :math:`(z, x, s)`: the mode :math:`z` of the last period, :math:`x`, and
    :math:`s = 1` if :math:`X` has been left at some time so far, otherwise 0. The input is the
    mode :math:`a` for the next period, and then :math:`z^+ = a`. The guarantees speak about the
    exact law, in which :math:`s` sees every time. ``substeps`` is for simulation only:
    :meth:`sample_step` looks for exits at that many instants per period and so misses some."""

    modes: tuple = ()
    safe_set: Any = None
    period: float = 0.0
    substeps: int = 64
    state_space: Any = field(default=None)
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = None
    disturbance: Any = field(default=None, init=False)
    measurement_noise: Any = field(default=None, init=False)
    output_map: Any = None
    name: str = "sampled_switched_diffusion"

    def __post_init__(self):
        given = self.modes
        modes = (given,) if isinstance(given, LinearJumpDiffusion) else tuple(given)
        if not modes:
            raise ValueError("a switched diffusion needs at least one mode")
        for m in modes:
            if not isinstance(m, LinearJumpDiffusion):
                raise TypeError("every mode must be a LinearJumpDiffusion")
            if m.jumps or np.any(m.F) or m.n_u or m.n_w:
                raise TypeError(
                    "the modes must have Brownian noise that does not depend on the state, and no "
                    "jumps, inputs or disturbance (one mode per value of a held input)"
                )
            if m.measurement_noise is not None:
                raise TypeError("the controller needs the exact state: no measurement noise")
        if len({m.n_x for m in modes}) != 1:
            raise ValueError("all modes need the same number of states")
        if not (np.isfinite(self.period) and self.period > 0):
            raise ValueError("period must be positive")
        if int(self.substeps) != self.substeps or self.substeps < 1:
            raise ValueError("substeps must be a positive integer")
        n = modes[0].n_x
        X = as_polytope(self.safe_set, n)
        if X.H_eq.shape[0] or X.is_empty() or not X.is_bounded() or X.chebyshev_ball()[1] <= 0:
            raise ValueError("the safe set must be bounded and have an interior")
        object.__setattr__(self, "modes", modes)
        object.__setattr__(self, "period", float(self.period))
        if self.time is None:
            object.__setattr__(self, "time", DiscreteTime(self.period))
        if self.state_space is None:
            parts = (_numbers_set(len(modes)), modes[0].state_space, _numbers_set(2))
            object.__setattr__(self, "state_space", ProductSet(parts, ("mode", "x", "left")))
        if self.input_space is None:
            object.__setattr__(self, "input_space", _numbers_set(len(modes)))
        steps = [m.discretize(self.period / self.substeps) for m in modes]
        object.__setattr__(self, "_steps", steps)
        super().__post_init__()

    @property
    def n_modes(self) -> int:
        """:math:`M`."""
        return len(self.modes)

    @property
    def n_x(self) -> int:
        """The length of a state :math:`(z, x, s)`."""
        return self.modes[0].n_x + 2

    @property
    def n_u(self) -> int:
        """1: the mode."""
        return 1

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: random successors."""
        return (StochasticDynamics,)

    def _inside(self, x) -> bool:
        return bool(np.all(self.safe_set.contains(np.atleast_2d(x))))

    def state(self, x, mode: int = 0) -> np.ndarray:
        """The state :math:`(z, x, s)` at the start, with :math:`s = 0` when :math:`x \\in X`. The
        ``mode`` only says which grid describes :math:`x`; the future does not depend on it."""
        x = np.ravel(np.asarray(x, float))
        return np.concatenate([[float(mode)], x, [float(not self._inside(x))]])

    def sample_step(self, rng, x, u, w=None) -> np.ndarray:
        """A random next state. The part :math:`x` has its exact law; an exit is seen
        only at the ``substeps`` instants."""
        if w is not None:
            raise ValueError("a switched diffusion has no disturbance")
        x, a = np.ravel(np.asarray(x, float)), float(np.ravel(u)[0])
        if a != int(a) or not 0 <= a < self.n_modes:
            raise ValueError(f"{a} is not a mode number")
        y, left = x[1:-1], x[-1]
        for _ in range(int(self.substeps)):
            y = np.ravel(self._steps[int(a)].sample_step(rng, y, np.zeros(0)))
            left = max(left, float(not self._inside(y)))
        return np.concatenate([[a], y, [left]])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            **self._signature_dict(),
            "modes": [m.to_dict() for m in self.modes],
            "safe_set": self.safe_set.to_dict(),
            "period": self.period,
        }


# ------------------------------------------------------------------ one mode over one period
def _norm(a):
    return np.sqrt(np.sum(np.square(a), axis=-1))


def _flow(F, Q, c, t: float) -> tuple:
    """``(E, C, d)`` for the time ``t``: :math:`e^{Ft}`, the covariance
    :math:`\\int_0^t e^{Fs} Q e^{F^\\top s} ds` and the drift :math:`\\int_0^t e^{Fs} c\\, ds`.
    Power series for a short time ``s``, then doublings: :math:`E(2s) = E(s)^2`,
    :math:`C(2s) = C(s) + E(s) C(s) E(s)^\\top`, :math:`d(2s) = d(s) + E(s) d(s)`.

    Not ``scipy.linalg.expm``: SciPy 1.18.1 is wrong by up to 30 % for triangular matrices with two
    nearly equal diagonal entries (test ``test_the_matrix_exponential``)."""
    k = max(0, int(np.ceil(np.log2(max(4.0 * t * np.linalg.norm(F, 1), 1e-300)))))
    s = t / 2.0**k
    E, C, d = np.eye(len(F)), np.zeros_like(Q), np.zeros_like(c)
    P, L, v = np.eye(len(F)), s * Q, s * c
    for j in range(1, 25):
        C, d = C + L, d + v
        P = P @ F * (s / j)
        E = E + P
        L, v = (F @ L + L @ F.T) * (s / (j + 1)), F @ v * (s / (j + 1))
    for _ in range(k):
        C, d, E = C + E @ C @ E.T, d + E @ d, E @ E
    return E, 0.5 * (C + C.T), d


class _Period:
    """One mode over one period in the coordinates :math:`z = T x` with
    :math:`T = \\Lambda^{-1/2} V^\\top`, in which the covariance of :math:`z(\\Delta t)` is the
    identity, and the faces :math:`h z \\le l` of the safe set (rows of ``h``, ``|h_x| = 1`` in the
    coordinates :math:`x`). ``nodes`` + 1 equidistant times carry the bounds; what happens between
    two of them is covered by bounds on derivatives (``R-0143``, item 3)."""

    def __init__(self, mode: LinearJumpDiffusion, safe_set, period: float, nodes: int):
        n = mode.n_x
        self.tau, self.n, self.K = period, n, int(nodes)
        t = np.linspace(0.0, period, self.K + 1)
        with np.errstate(over="ignore", invalid="ignore"):
            flow = [_flow(mode.A, mode.G @ mode.G.T, mode.c, s) for s in t]
        E, cov, mean = (np.array(v) for v in zip(*flow))
        if not all(np.all(np.isfinite(v)) for v in (E, cov, mean)):
            raise ValueError(_TOO_FAST)
        lam, V = np.linalg.eigh(cov[-1])
        if not lam[0] * _MAX_CONDITION > lam[-1]:
            raise ValueError(
                "over one period the noise does not reach every direction, or reaches them very "
                f"unevenly (variances from {lam[0]:.3g} to {lam[-1]:.3g})"
            )
        # the sign of an eigenvector is free: fix it, so that the grids are reproducible
        V = V * np.where(V[np.abs(V).argmax(axis=0), np.arange(n)] < 0, -1.0, 1.0)
        self.root = np.sqrt(lam)
        self.T = V.T / self.root[:, None]
        back = V * self.root
        F = self.T @ mode.A @ back
        G = self.T @ mode.G
        Q = G @ G.T
        c = self.T @ mode.c
        X = as_polytope(safe_set, n)
        size = _norm(X.H)
        keep = size > 0
        self.h = X.H[keep] / size[keep, None] @ back
        self.l = X.k[keep] / size[keep]
        h = self.h

        self.E = np.array([self.T @ e @ back for e in E])
        self.C = np.einsum("ij,kjl,ml->kim", self.T, cov, self.T)
        self.d = mean @ self.T.T
        self.eps, self.cov, self.swing = self._rounding(mode)
        # row a[h, k] and r[h, k]: the mean of h z(t_k) given both ends is a z(0) + r z(tau) + b
        r = np.einsum("hi,kij,klj->hkl", h, self.C, np.array([self.E[self.K - k] for k in
                                                              range(self.K + 1)]))  # fmt: skip
        self.r = r
        self.a = np.einsum("hi,kij->hkj", h, self.E) - r @ self.E[-1]
        self.a_free = np.einsum("hi,kij->hkj", h, self.E)
        self.b_free = h @ self.d.T
        self.b = self.b_free - r @ self.d[-1]
        # ends: exact
        self.a[:, 0], self.r[:, 0], self.b[:, 0] = h, 0.0, 0.0
        self.a[:, -1], self.r[:, -1], self.b[:, -1] = 0.0, h, 0.0

        step = period / self.K
        self.curve = curve = step**2 / 8.0
        grow = np.exp(period * max(0.0, np.linalg.eigvalsh(0.5 * (F + F.T))[-1]))  # >= |e^{Ft}|
        if not grow < 1e50:
            raise ValueError(_TOO_FAST)
        hF, hQ = h @ F, h @ Q
        hFF, hFQ = hF @ F, hF @ Q
        # second derivative of the mean (item 3b)
        self.bend_start = curve * grow * _norm(hFF)
        self.bend_end = curve * grow * (_norm(hFF) + _norm(hFQ - hQ @ F.T))
        self.bend_drift = curve * grow * _norm(hF) * np.sqrt(c @ c)
        # E (z(t) - z(s))^2 <= rate |t - s| (item 2)
        spread = _norm(np.einsum("hi,kij,jl->hkl", h, self.E, G)).max(axis=1)
        spread = spread + 0.5 * step * grow * _norm(hF) * np.linalg.norm(G, 2)
        move = _norm(np.einsum("hi,kij->hkj", hF, self.E)).max(axis=1)
        move = move + 0.5 * step * grow * _norm(hFF)
        self.rate = (spread**2 + period * move**2) * (1 + 1e-12)
        # the numbers of equal parts of the period that are tried (item 1), and per number the bound
        # on the mean of the largest rise of the centred path within a part
        self.cuts = [self.K]
        while self.cuts[-1] % 2 == 0:
            self.cuts.append(self.cuts[-1] // 2)
        self.peak = [np.sqrt(2.0 * self.rate * period / (np.pi * L)) for L in self.cuts]
        # the variance of h z(t) given both ends (item 3c), and given the start only
        var_free = np.einsum("hi,kij,hj->hk", h, self.C, h)
        self.var_free = np.maximum(var_free, 0.0)
        self.var = np.maximum(var_free - np.sum(r**2, axis=2), 0.0)
        self.var[:, [0, -1]] = 0.0
        # the difference can cancel, for example when F is unstable: its rounding error
        self.off = (4 * self.eps + 8 * self.cov) * (
            np.sum(h**2, axis=1)[:, None] + np.sum(r**2, axis=2)
        )
        full = _norm(h)
        bend = 2 * _norm(hFF) * full + 2 * _norm(hF) ** 2 + 2 * np.abs(np.sum(hFQ * h, axis=1))
        self.tops_free = self._tops(self.var_free + self.off, curve * bend)
        bend = bend + 2 * grow**2 * (_norm(hF) + _norm(hQ)) ** 2
        bend = bend + 2 * grow**2 * full * (_norm(hFF) + _norm(hFQ - hQ @ F.T))
        self.tops = self._tops(self.var + self.off, curve * bend)

    def _rounding(self, mode) -> tuple:
        """``(eps, cov, swing)``: a margin for rounding, relative to the terms of a sum, one for the
        difference between the covariance of :math:`z(\\Delta t)` and the identity, and the size of
        the terms of the drift, which can cancel over a period (a rotation).

        An error made at the time ``s`` is carried to the end by ``T E(t - s)``. That is large when
        the noise is weak in a direction that the flow stretches; the computed covariance does not
        show it. An estimate with a wide margin, not a proof."""
        N = 32
        flow = [_flow(mode.A, mode.G @ mode.G.T, mode.c, self.tau * k / N) for k in range(N + 1)]
        E, cov = np.array([f[0] for f in flow]), np.array([f[1] for f in flow])
        size = np.linalg.norm(cov, 2, axis=(1, 2))
        half = np.arange(0, N + 1, 2)  # a doubling computes E C E^T with the terms of its middle
        size[half] = np.maximum(
            size[half], np.linalg.norm(E[half // 2], 2, axis=(1, 2)) ** 2 * size[half // 2]
        )
        carry = np.linalg.norm(self.T @ E, 2, axis=(1, 2)) ** 2
        # per time: what the errors made until then have grown to
        grown = np.array([(carry[: k + 1] * size[k::-1]).max() for k in range(N + 1)])
        fed = self.tau * np.linalg.norm(mode.G, 2) ** 2 * carry  # the rounding of G G^T
        grown = np.maximum.accumulate(np.maximum(grown, fed))
        eps = 256 * self.n * _EPS * (1.0 + self.tau * np.linalg.norm(mode.A, 1))
        wrong = np.linalg.norm(self.C[-1] - np.eye(self.n), 2)
        # the weight of the end holds the covariance of a time and the flow from then on
        stretch = np.linalg.norm(self.T @ E @ np.linalg.inv(self.T), 2, axis=(1, 2))
        weight = eps * (grown * stretch[::-1]).max() + wrong
        if not weight <= 1e-6:
            raise ValueError(
                "the noise is too weak in a direction that the dynamics stretch: rounding would "
                "decide the result; use a shorter period"
            )
        swing = self.tau * _norm(E @ mode.c @ self.T.T).max()
        return eps + weight, eps * (1.0 + grown[-1]) + wrong, swing

    # ------------------------------------------------------------- parts of the period
    @staticmethod
    def _merge(m):
        """The larger of each two neighbours along the first axis."""
        return np.maximum(m[0::2], m[1::2])

    def _tops(self, var, bend) -> list:
        """Per number of parts: a bound on the variance in each part, (parts, faces)."""
        top = np.maximum(var[:, :-1], var[:, 1:]).T + bend
        out = [np.maximum(top, np.finfo(float).tiny) * (1 + 1e-9)]
        for _ in self.cuts[1:]:
            out.append(self._merge(out[-1]))
        return out

    def _exits(self, face, high, more, size, tops) -> np.ndarray:
        """The bound of item 1 on the probability that ``face`` is crossed. ``high`` (nodes, boxes)
        bounds the mean of :math:`h z(t)` from above at the nodes, ``more`` what it can exceed
        them by in between."""
        top = np.maximum(high[:-1], high[1:]) + more
        best = np.ones(high.shape[1])
        for level, (peak, var) in enumerate(zip(self.peak, tops)):
            top = self._merge(top) if level else top
            gap = self.l[face] - top - peak[face] - self.eps * size
            with np.errstate(under="ignore", over="ignore"):
                p = np.exp(-np.square(np.maximum(gap, 0.0)) / (2.0 * var[:, face, None]))
            np.minimum(best, p.sum(axis=0) * (1 + 1e-9), out=best)
        return best

    # -------------------------------------------------------------- boxes in z
    @staticmethod
    def _range(row, lo, hi):
        """The smallest and largest ``row . z`` over boxes: (faces, nodes, boxes)."""
        P, M = np.maximum(row, 0.0), np.minimum(row, 0.0)
        return P @ lo.T + M @ hi.T, P @ hi.T + M @ lo.T

    def landing_shift(self, lo, hi) -> tuple:
        """A box that contains the mean of :math:`z(\\Delta t)` over the cells, widened by the
        rounding of the coordinates."""
        P, M = np.maximum(self.E[-1], 0.0), np.minimum(self.E[-1], 0.0)
        a, b = lo @ P.T + hi @ M.T + self.d[-1], hi @ P.T + lo @ M.T + self.d[-1]
        size = np.maximum(np.abs(lo), np.abs(hi)).max(initial=0.0) + np.abs(self.d[-1]).max()
        size = size * np.abs(self.E[-1]).sum(axis=1).max() + self.swing + 1.0
        slack = self.eps * size
        return a - slack, b + slack

    def _size(self, lo, hi):
        """The size of the terms that a bound for the cells is summed from."""
        big = np.maximum(np.abs(lo), np.abs(hi)).max(initial=0.0)
        end = np.abs(self.E[-1])  # the start enters twice, and the two parts can cancel
        rows = max(
            np.abs(m).sum(axis=2).max() for m in (np.abs(self.r) @ end, self.r, self.a, self.a_free)
        )
        drift = self.swing * _norm(self.h).max() * (1.0 + np.abs(self.r).sum(axis=2).max())
        return (
            rows * big
            + drift
            + np.abs(self.l).max()
            + np.abs(self.b).max()
            + np.abs(self.b_free).max()
        )

    def stay_whole(self, lo, hi) -> tuple:
        """``(least, most)`` per cell: bounds on the probability of staying in the safe set for the
        whole period."""
        low, high = self._range(self.a_free, lo, hi)
        size = self._size(lo, hi)
        reach = _norm(np.maximum(np.abs(lo), np.abs(hi)))
        out = np.zeros(lo.shape[0])
        for f in range(self.h.shape[0]):
            more = self.bend_start[f] * reach + self.bend_drift[f]
            out += self._exits(f, high[f] + self.b_free[f, :, None], more, size, self.tops_free)
        least = np.maximum(1.0 - out - 1e-14, 0.0)
        most = np.ones(lo.shape[0])
        for f in range(self.h.shape[0]):
            under = low[f, 1:] + self.b_free[f, 1:, None]
            p = self._below(f, under, self.var_free[f, 1:], self.off[f, 1:], size)
            np.minimum(most, p, out=most)
        return least, most

    def _below(self, face, under, var, off, size) -> np.ndarray:
        """At its largest, the probability that :math:`h z(t)` is below ``face`` at all of
        some times, bounded by the best single time. ``under`` (times, boxes) bounds the mean from
        below, ``var`` is the variance up to the error ``off``."""
        gap = self.l[face] - under + self.eps * size
        # the worst variance within the error; without a positive one the time says nothing
        var = np.where(gap >= 0, (var - off)[:, None], (var + off)[:, None])
        ok = (var > 0) & (var > off[:, None])
        z = np.where(ok, gap / np.sqrt(np.where(ok, var, 1.0)), np.inf).min(axis=0, initial=np.inf)
        return np.minimum(_upper_tail(-z) * (1 + 1e-9), 1.0)

    def stay_between(self, lo, hi, end_lo, end_hi, i, j) -> tuple:
        """``(least, most)`` for the pairs of the start cell ``i`` and the end cell ``j``: bounds
        on the probability of staying in the safe set during the period, given any two such ends."""
        low1, high1 = self._range(self.a, lo, hi)
        low2, high2 = self._range(self.r, end_lo, end_hi)
        size = max(self._size(lo, hi), self._size(end_lo, end_hi))
        low1, high1 = low1 + self.b[:, :, None], high1 + self.b[:, :, None]
        reach = _norm(np.maximum(np.abs(lo), np.abs(hi)))
        m_lo, m_hi = self.landing_shift(lo, hi)
        gap = _norm(np.maximum(np.abs(end_hi[j] - m_lo[i]), np.abs(end_lo[j] - m_hi[i])))
        out, most = np.zeros(i.size), np.ones(i.size)
        inner = np.arange(1, self.K)
        for f in range(self.h.shape[0]):
            more = self.bend_start[f] * reach[i] + self.bend_drift[f] + self.bend_end[f] * gap
            # most pairs are far from the face, which one bound with the largest means shows
            top = high1[f].max(axis=0)[i] + high2[f].max(axis=0)[j] + more
            room = self.l[f] - top - self.peak[-1][f] - self.eps * size
            far = np.exp(-np.square(np.maximum(room, 0.0)) / (2.0 * self.tops[0][:, f].max()))
            close = np.flatnonzero(far > 1e-15)
            out += np.where(far > 1e-15, 0.0, 2e-15 * self.cuts[-1])
            if not close.size:
                continue
            c, d = i[close], j[close]
            out[close] += self._exits(
                f, high1[f][:, c] + high2[f][:, d], more[close], size, self.tops
            )
            under = low1[f][inner][:, c] + low2[f][inner][:, d]
            p = self._below(f, under, self.var[f, inner], self.off[f, inner], size)
            most[close] = np.minimum(most[close], p)
        return np.maximum(1.0 - out - 1e-14, 0.0), most


# ------------------------------------------------------------------ grids
def _sides(period: _Period, lo, hi) -> tuple:
    """``(inside, meets)`` per box: whether it surely lies in the safe set; False only when it
    surely misses it."""
    P, M = np.maximum(period.h, 0.0), np.minimum(period.h, 0.0)
    low, high = lo @ P.T + hi @ M.T, hi @ P.T + lo @ M.T
    slack = 64 * period.n * _EPS * (np.abs(period.h).sum(axis=1) * max(
        np.abs(lo).max(), np.abs(hi).max()) + np.abs(period.l))  # fmt: skip
    return np.all(high <= period.l + slack, axis=1), np.all(low <= period.l + slack, axis=1)


def whitened_grids(
    system: SampledSwitchedDiffusion, width, *, min_width=None, max_cells: int = 200_000
) -> list:
    """One grid per mode for :func:`diffusion_abstraction`, in the coordinates :math:`z = T_a x`
    of the mode (:attr:`DiffusionCells.maps`), over the smallest box that contains :math:`T_a X`.

    ``width`` is the largest cell width (a number or one per coordinate), measured as a length in
    :math:`x` along the axes of the noise (:math:`V_a^\\top x`), the source's
    :math:`\\Delta x`. With ``min_width`` the cells across the border of :math:`X` are halved in
    every coordinate as long as they stay at least that wide (the source's adaptive grid,
    Sec. VII-C)."""
    out = []
    for mode in system.modes:
        p = _Period(mode, system.safe_set, system.period, 1)
        hull = as_polytope(system.safe_set, p.n).vertices() @ p.T.T
        lo, hi = hull.min(axis=0), hull.max(axis=0)
        w = np.broadcast_to(np.asarray(width, float), (p.n,)) / p.root
        if not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError("width must be positive")
        count = np.maximum(np.ceil((hi - lo) / w * (1 - 1e-9)), 1)
        if np.prod(count) > max_cells:
            raise ValueError(f"{np.prod(count):.3g} cells: raise width or max_cells")
        X = RectangularPartition.uniform(lo, hi, count.astype(int))
        if min_width is not None:
            least = np.broadcast_to(np.asarray(min_width, float), (p.n,)) / p.root
            if not np.all(least > 0):
                raise ValueError("min_width must be positive")
            X = AdaptiveBoxPartition(X)
            while True:
                a, b = X.cell_boxes(np.arange(X.n_cells))
                inside, meets = _sides(p, a, b)
                cut = np.flatnonzero(
                    meets & ~inside & np.all((b - a) / 2 >= least * (1 - 1e-6), axis=1)
                )
                if not cut.size:
                    break
                if X.n_cells + cut.size * (2**p.n - 1) > max_cells:
                    raise ValueError("too many cells: raise min_width or max_cells")
                X = X.split(cut)
        out.append(X)
    return out


@dataclass(frozen=True, eq=False)
class DiffusionCells:
    """The abstract state of :math:`(z, x, s)`: the cell of :math:`T_z x` in the grid of mode
    :math:`z`, numbered after the cells of the modes before it, or the last state ``unsafe`` when
    :math:`s = 1` or :math:`x \\notin X`."""

    grids: tuple
    maps: tuple
    safe_set: Any
    name: str = field(default="diffusion_cells", init=False)

    @property
    def offsets(self) -> np.ndarray:
        """The number of the first cell of each mode, and last that of ``unsafe``."""
        return np.concatenate([[0], np.cumsum([g.n_cells for g in self.grids])]).astype(np.intp)

    @property
    def unsafe(self) -> int:
        """The number of the state for runs that have left :math:`X`."""
        return int(self.offsets[-1])

    @property
    def n_states(self) -> int:
        """The number of abstract states."""
        return self.unsafe + 1

    def abstract_state(self, x_c):
        """The abstract state of each row :math:`(z, x, s)` (an int for one state)."""
        x = np.asarray(x_c, float)
        rows = np.atleast_2d(x)
        z = rows[:, 0].astype(np.intp)
        if np.any(z != rows[:, 0]) or np.any((z < 0) | (z >= len(self.grids))):
            raise ValueError("the first entry of a state must be a mode number")
        q = np.full(rows.shape[0], self.unsafe, np.intp)
        alive = (rows[:, -1] == 0) & np.ravel(self.safe_set.contains(rows[:, 1:-1]))
        for a, (grid, T) in enumerate(zip(self.grids, self.maps)):
            at = np.flatnonzero(alive & (z == a))
            if at.size:
                # the grid contains T X; rounding is not allowed to move a state off it
                y = np.clip(rows[at, 1:-1] @ T.T, grid.lo, grid.hi)
                q[at] = self.offsets[a] + np.asarray(grid.index_of(y)).reshape(-1)
        return int(q[0]) if x.ndim <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_a`` is the abstract state of ``x_c`` (of every row)."""
        return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form; the grids by their numbers of cells."""
        return {
            "type": "witness",
            "name": self.name,
            "shape": [g.n_cells for g in self.grids],
            "maps": [T.tolist() for T in self.maps],
        }


# ------------------------------------------------------------------ the model
def _checked_grids(system, grids, periods) -> tuple:
    if isinstance(grids, (RectangularPartition, AdaptiveBoxPartition)):
        grids = [grids]
    grids = tuple(grids)
    if len(grids) != system.n_modes:
        raise ValueError(f"needs {system.n_modes} grids, one per mode, got {len(grids)}")
    for a, (grid, p) in enumerate(zip(grids, periods)):
        if not isinstance(grid, (RectangularPartition, AdaptiveBoxPartition)) or grid.ndim != p.n:
            raise TypeError(f"the grid of mode {a} must be a grid of boxes in {p.n} coordinates")
        hull = as_polytope(system.safe_set, p.n).vertices() @ p.T.T
        slack = 256 * p.n * _EPS * (np.abs(hull).max() + 1.0)
        if np.any(hull < grid.lo - slack) or np.any(hull > grid.hi + slack):
            raise ValueError(
                f"the grid of mode {a} does not contain the safe set in the coordinates of the "
                "mode (see whitened_grids)"
            )
    return grids


def diffusion_abstraction(
    system: SampledSwitchedDiffusion, grids: Sequence, *, nodes: int = 16, chunk: int = 256
) -> Abstraction:
    """The finite model of a switched diffusion with the exits between the sampling instants
    ([laurenti2021formal], Secs. IV and V; ``R-0143``).

    - ``grids``: one grid per mode, in the coordinates :math:`z = T_a x` (:func:`whitened_grids`). A
      controller that picks :math:`a` leads to the grid of :math:`a`;
    - ``nodes``: the number of parts of a period at whose ends the bounds are computed. More nodes
      give sharper bounds at a higher cost; they are right for any number;
    - ``chunk``: start cells treated at once.

    States: the cells of all grids and ``unsafe``. Cells that only partly lie in :math:`X` stand
    for their part in :math:`X`. For the start cell :math:`q`, the mode :math:`a` and the end cell
    :math:`q'` the interval is

    .. math:: [\\underline t^d\\, \\underline t^c, \\ \\overline t^d\\, \\overline t^c]

    with bounds :math:`t^d` on landing in :math:`q'` and :math:`t^c` on staying in
    :math:`X` on the way, given both ends. Cells that can be reached only by a jump of more than 8
    standard deviations share one bound. The result works with :func:`all_time_safety`, and with
    :func:`ddma.core.probability_bounds` and the logic solvers when sets are given as masks."""
    if not isinstance(system, SampledSwitchedDiffusion):
        raise TypeError("needs a SampledSwitchedDiffusion")
    if int(nodes) != nodes or nodes < 1:
        raise ValueError("nodes must be a positive integer")
    periods = [_Period(m, system.safe_set, system.period, nodes) for m in system.modes]
    grids = _checked_grids(system, grids, periods)
    witness = DiffusionCells(grids, tuple(p.T for p in periods), system.safe_set)
    model = _rows(periods, grids, witness, int(chunk))
    labels = IndexSet(witness.n_states)
    interface = InputPoints(np.arange(system.n_modes, dtype=float)[:, None])
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, interface)
    guarantee = Guarantee(
        RelationHolds(relation),
        sources=(
            Citation(LAURENTI, "Secs. IV, V (the model; Thm. 3 and Prop. 3 replaced)"),
            Citation("biskup2020extrema", "Prop. 5.11, Lemma 6.4 (the bound for the way)"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096"),
        note="the lower bound on staying in the safe set between two instants is ddma's (R-0143, "
        "items 1 to 3), not the source's; the sums and exponentials carry a rounding margin, "
        "but those for the matrix exponentials and for the change to independent noise are "
        "estimates, not proven",
    )
    method = Method(
        "ddma.methods.switched_diffusion",
        parameters={
            "period": system.period,
            "nodes": int(nodes),
            "cells": [g.n_cells for g in grids],
        },
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        method,
    )


def _corners(grid) -> tuple:
    return grid.cell_boxes(np.arange(grid.n_cells))


def _rows(periods, grids, witness, chunk, stay=None) -> SharedRowTransitions:
    """One row per start cell and mode, the rows of a start cell in the order of the modes. ``stay``
    replaces the lower bounds on staying, for experiments with the source's formulas:
    ``stay(a, lo, hi, end_lo, end_hi, i, j) -> (least for the pairs, least for the cells)``."""
    M, n, off = len(periods), periods[0].n, witness.offsets
    unsafe = witness.unsafe
    noise = GaussianNoise(std=np.ones(n))
    ends = []
    for p, grid in zip(periods, grids):
        lo, hi = _corners(grid)
        inside, meets = _sides(p, lo, hi)
        ends.append((lo, hi, inside, np.flatnonzero(meets)))
    # mass beyond _REACH standard deviations in some coordinate
    far = 2 * n * float(_upper_tail(_REACH)) * (1 + 1e-9)
    parts = [[] for _ in range(M)]  # per mode: chunks (rows, idx, lower, upper, rest)
    for z, grid in enumerate(grids):
        lo_z, hi_z = _corners(grid)
        alive = ends[z][3]
        back = np.linalg.inv(periods[z].T)
        for at in range(0, alive.size, chunk):
            q = alive[at : at + chunk]
            for a, p in enumerate(periods):
                if a == z:
                    lo, hi = lo_z[q], hi_z[q]
                else:  # the smallest box around the cell in the coordinates of mode a
                    S = p.T @ back
                    P, N = np.maximum(S, 0.0), np.minimum(S, 0.0)
                    lo, hi = lo_z[q] @ P.T + hi_z[q] @ N.T, hi_z[q] @ P.T + lo_z[q] @ N.T
                    size = np.abs(S).sum(axis=1).max() * np.abs([lo_z[q], hi_z[q]]).max()
                    lo, hi = lo - 64 * n * _EPS * size, hi + 64 * n * _EPS * size
                    # only the states of X matter: cut the box to the grid of mode a. If nothing is
                    # left, the cell holds no state of X and any row will do
                    lo = np.clip(lo, grids[a].lo, grids[a].hi)
                    hi = np.maximum(np.clip(hi, grids[a].lo, grids[a].hi), lo)
                parts[a].append((off[z] + q, *_landing(p, ends[a], lo, hi, noise, far, a, stay)))
    first = M * np.arange(witness.n_states + 1, dtype=np.int64)
    row = np.zeros(first[-1], np.int64)  # row 0: absorbing unsafe, also for cells that miss X
    ptr, idx, low, up, rest = [np.array([0, 1])], [[unsafe]], [[1.0]], [[1.0]], [[0.0]]
    total, entries = 1, 1
    for a in range(M):
        for q, size, j, lower, upper, u_lo, u_hi, r in parts[a]:
            # each row ends with the entry of the state "unsafe"
            count = size + 1
            begin = np.concatenate([[0], np.cumsum(count)])
            k = np.zeros((3, begin[-1]))
            last = begin[1:] - 1
            body = np.ones(begin[-1], bool)
            body[last] = False
            k[0, body], k[1, body], k[2, body] = off[a] + j, lower, upper
            k[0, last], k[1, last], k[2, last] = unsafe, u_lo, u_hi
            ptr.append(entries + begin[1:])
            idx.append(k[0].astype(np.int64))
            low.append(k[1])
            up.append(k[2])
            rest.append(r)
            row[first[q] + a] = total + np.arange(q.size)
            total, entries = total + q.size, entries + begin[-1]
    cat = [np.concatenate(v) for v in (ptr, idx, low, up, rest)]
    return SharedRowTransitions(witness.n_states, *cat, first, row, joint=True)


def _landing(p, ends, lo, hi, noise, far, a, stay) -> tuple:
    """The entries of a chunk of start cells: ``(sizes, j, lower, upper, unsafe lower, unsafe
    upper, rest)``, row by row with increasing ``j``."""
    end_lo, end_hi, inside, meets = ends
    m_lo, m_hi = p.landing_shift(lo, hi)
    A, B = m_lo - _REACH, m_hi + _REACH
    near = meets[
        np.all((end_hi[meets] >= A.min(axis=0)) & (end_lo[meets] <= B.max(axis=0)), axis=1)
    ]
    hit = np.ones((lo.shape[0], near.size), bool)
    for c in range(p.n):
        hit &= (end_hi[near, c] >= A[:, c, None]) & (end_lo[near, c] <= B[:, c, None])
    i, k = np.nonzero(hit)
    j = near[k]
    if near.size:
        p_lo, p_hi = noise.box_range(end_lo[near], end_hi[near], m_lo, m_hi)
        # the noise has the covariance I up to p.cov: at most this in total variation
        wrong = 1.5 * p.n * p.cov
        p_lo, p_hi = np.maximum(p_lo[i, k] - wrong, 0.0), np.minimum(p_hi[i, k] + wrong, 1.0)
    else:
        p_lo = p_hi = np.zeros(0)
    p_lo = np.where(inside[j], p_lo, 0.0)
    least, most = p.stay_between(lo, hi, end_lo, end_hi, i, j)
    whole_least, whole_most = p.stay_whole(lo, hi)
    if stay is not None:
        least, whole_least = stay(a, lo, hi, end_lo, end_hi, i, j)
        least = np.minimum(least, most)
    sizes = np.bincount(i, minlength=lo.shape[0])
    rest = np.where(sizes < meets.size, far + 1.5 * p.n * p.cov, 0.0)
    return (
        sizes, j, p_lo * least * (1 - 4 * _EPS), np.minimum(p_hi * most * (1 + 4 * _EPS), 1.0),
        np.maximum(1.0 - whole_most - 1e-14, 0.0), np.minimum(1.0 - whole_least + 1e-14, 1.0), rest,
    )  # fmt: skip


# ------------------------------------------------------------------ all times
@dataclass(frozen=True, eq=False)
class AllTimeBounds:
    """What :func:`all_time_safety` returns.

    - ``lower``, ``upper``: per abstract state, bounds on the probability of staying in the safe
      set at all times in :math:`[0, \\tau]`;
    - ``controller``: a :class:`~ddma.core.RefinedPolicy` that reaches ``lower``. It picks a mode at
      every instant :math:`k \\Delta t < \\tau`;
    - ``guarantee``: the claim with its conditions; ``steps``: the numbers of whole periods behind
      the lower and the upper bound."""

    lower: np.ndarray
    upper: np.ndarray
    controller: RefinedPolicy
    guarantee: Guarantee
    duration: float
    steps: tuple

    def start(self, x) -> np.ndarray:
        """The state :math:`(z, x, 0)` for a run that starts in :math:`x`, with the :math:`z`
        whose cell has the best lower bound."""
        system, witness = self._parts()
        states = np.array([system.state(x, z) for z in range(system.n_modes)])
        return states[np.argmax(self.lower[witness.abstract_state(states)])]

    def at(self, x) -> tuple:
        """``(lower, upper)`` for a run that starts in :math:`x` (or in each row of ``x``): the best
        over the grids, which all describe the same :math:`x`."""
        system, witness = self._parts()
        rows = np.atleast_2d(np.asarray(x, float))
        left = ~np.ravel(system.safe_set.contains(rows))
        q = np.array([
            witness.abstract_state(np.column_stack([np.full(left.size, z), rows, left]))
            for z in range(system.n_modes)
        ])  # fmt: skip
        low, high = self.lower[q].max(axis=0), self.upper[q].min(axis=0)
        return (low[0], high[0]) if np.ndim(x) <= 1 else (low, high)

    def _parts(self) -> tuple:
        abstraction = self.controller.abstraction
        return abstraction.concrete, abstraction.relation.witness


def all_time_safety(abstraction: Abstraction, duration: float) -> AllTimeBounds:
    """Bounds on the probability that :math:`x(t) \\in X` for all :math:`t \\in [0, \\tau]`,
    ``duration`` :math:`= \\tau`, over controllers that pick a mode at the instants
    :math:`k \\Delta t`, and a controller that reaches the lower one ([laurenti2021formal], Thm. 4,
    corrected in ``R-0143``, item 5).

    When :math:`\\tau` is no multiple of :math:`\\Delta t`, the lower bound is the one for the next
    larger and the upper bound the one for the next smaller multiple."""
    witness = getattr(abstraction.relation, "witness", None)
    if not isinstance(witness, DiffusionCells):
        raise TypeError("needs the result of diffusion_abstraction")
    if not (np.isfinite(duration) and duration >= 0):
        raise ValueError("duration must be finite and >= 0")
    ratio = duration / abstraction.concrete.period
    if not ratio <= _MAX_STEPS:
        raise ValueError(f"{ratio:.3g} periods: at most {_MAX_STEPS} are supported")
    near = round(ratio)
    whole = duration == 0 or near > 0 and abs(ratio - near) <= 8 * _EPS * ratio
    steps = (near, near) if whole else (max(int(np.ceil(ratio)), 1), int(np.floor(ratio)))
    safe = np.ones(witness.n_states, bool)
    safe[witness.unsafe] = False
    title = "safety at all times"
    low = high = probability_bounds(abstraction, steps[0], safe=safe, specification=title)
    if not whole:
        high = probability_bounds(abstraction, steps[1], safe=safe, specification=title)
    guarantee = Guarantee(
        ValueBounds(
            f"x(t) in X for all t in [0, {duration:g}]",
            steps[0],
            "upper bound: for controllers that pick a mode at the sampling instants, with any "
            "knowledge of the past",
        ),
        sources=(Citation(LAURENTI, "Thm. 4 (upper bound for times between instants corrected)"),),
        depends_on=(low.guarantee,) + (() if whole else (high.guarantee,)),
        results=(RESULT,),
        note="the controller sees the exact state at the sampling instants",
    )
    return AllTimeBounds(low.lower, high.upper, low.controller, guarantee, float(duration), steps)
