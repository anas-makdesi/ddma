"""Predictive control that keeps a limit on the temperature of a rod with a reaction
(Dubljevic, El-Farra, Mhaskar and Christofides, ACC 2004), with a proven error.

.. math:: \\partial_t y = b\\, \\partial_{zz} y + \\alpha y + \\sum_i \\beta_i\\,
          \\delta(z - z_i)\\, u_i(t), \\qquad y(t, 0) = y(t, L) = 0 .

Both ends are held at 0, heaters or coolers act at the points :math:`z_i`, and the reaction
:math:`\\alpha y` can make the state grow by itself. The temperature must stay between two limits
at chosen points.

**Patterns.** A profile is a sum of patterns :math:`a_k \\varphi_k`, :math:`\\varphi_k(z) =
\\sqrt{2/L} \\sin(k \\pi z / L)`, and each size changes on its own:
:math:`\\dot a_k = \\lambda_k a_k + \\sum_i \\beta_i \\varphi_k(z_i) u_i` with :math:`\\lambda_k =
\\alpha - b (k \\pi / L)^2` (the source, Eqs. 13, 21, 38). In its example :math:`\\lambda_1 = 0.66`
grows, :math:`\\lambda_2 = -2.34, \\lambda_3 = -7.34, \\dots` shrink.

**What the source does.** It plans with the two slowest patterns. If the limit is also read from
these two only, the temperature breaks it (Eqs. 40-41). It does not if the fast patterns, of which
the source takes 48, enter the limit (Eqs. 42-43), or what is left of them without new inputs
(Eqs. 44-45). It gives no bound for what is ignored. The journal version (IJRNC 16, 2006, doi
10.1002/rnc.1097) announces sufficient conditions for the limits of the whole equation; only its
abstract could be read.

**What is added here** (R-0403, elementary). :class:`KeptPatterns` keeps :math:`n` patterns as
numbers and replaces *all* others by the last :math:`N` inputs, with a proven error, by the rule of
:class:`~ddma.core.SlowPatterns` (R-0263). That rule needs patterns that shrink. It is used only
for the patterns that are not kept, and every growing pattern must be kept. The limits are
narrowed by the error, and :func:`~ddma.core.check_plan` proves each plan (R-0346).

**Parts.** :class:`ReactionRod` (the equation), :func:`~ddma.core.small_system` with
:class:`KeptPatterns`, :func:`propose_inputs` (the plans of the source and ours),
:func:`settling_end` (a proven end of a plan), :class:`LimitPlanner` (for
:class:`~ddma.core.PlanningController`), and :meth:`ReactionRod.between`, bounds of a finished run
between the sampling instants.

**Limits.** The equation and its constants must be true, the profile is measured, there is no
disturbance, and rounding errors of the pattern sums are not bounded. The proof for ever speaks of
the sampling instants. Planning needs CVXPY (``pip install ddma[sdp]``). Python only.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core.bound.dynamics import PointDynamics
from ..core.certificate.certificates import AffineFeedback, Certificate, check_certificate
from ..core.certificate.decrease import barrier_decrease
from ..core.controller.plans import SetPlan
from ..core.geometry.polytope import Polytope
from ..core.geometry.sets import Box
from ..core.guarantee.guarantees import Assumption, Citation
from ..core.guarantee.small_systems import (
    SmallSystem,
    _errors,
    _responses,
    register_small_system_rule,
)
from ..core.system.heat import PatternExpansion
from ..core.system.statespace import LinearSystem, _SignatureMixin
from ..core.system.stochastic_ct import Quadratic
from ..core.system.timedomain import DiscreteTime

__all__ = [
    "KeptPatterns",
    "LimitPlanner",
    "ReactionRod",
    "ReactionState",
    "narrowed_limits",
    "propose_inputs",
    "settling_end",
]

SOURCES = (
    Citation("dubljevic2004predictive", "Eqs. 13, 20-21, 24-31 (slow and fast patterns, limits)"),
)
#: what a listed pattern may still contribute, relative to the first ones
REST = 1e-17
#: added to the error for rounding, relative to the size of what is summed
ROUNDING = 1e-13
#: most patterns that are listed
MAX_PATTERNS = 100_000


@dataclass(frozen=True, eq=False)
class ReactionState:
    """A profile, given by how it came about: the sizes ``start`` of its first patterns some
    periods ago, and the ``inputs`` of the periods since then, oldest first."""

    start: tuple
    inputs: tuple = ()

    def __post_init__(self):
        a = tuple(float(v) for v in np.ravel(self.start))
        if not a or not np.all(np.isfinite(a)):
            raise ValueError("start must be a list of finite sizes")
        object.__setattr__(self, "start", a)
        u = tuple(tuple(float(v) for v in np.ravel(row)) for row in self.inputs)
        object.__setattr__(self, "inputs", u)

    @property
    def steps(self) -> int:
        """The number of periods since ``start``."""
        return len(self.inputs)


@dataclass(frozen=True, eq=False)
class ReactionProfiles:
    """The profiles of a :class:`ReactionRod` ``rod``: any sizes of the first ``rod.start_patterns``
    patterns, and further ones that together are at most ``rod.start_error`` at any point, followed
    by allowed inputs. ``at_start``: only the profiles before any input."""

    rod: ReactionRod
    at_start: bool = False

    def contains(self, x) -> bool:
        """Whether ``x`` is such a state."""
        r = self.rod
        if not isinstance(x, ReactionState) or (self.at_start and x.steps):
            return False
        extra = np.sqrt(2 / r.length) * np.abs(x.start[r.start_patterns :]).sum()
        return bool(extra <= r.start_error) and all(r.input_space.contains(u) for u in x.inputs)

    def to_dict(self) -> dict:
        """Plain-data form."""
        r = self.rod
        return {
            "type": "reaction_profiles",
            "start_patterns": r.start_patterns,
            "start_error": r.start_error,
            "at_start": self.at_start,
            "inputs": r.input_space.to_dict(),
        }


@dataclass(frozen=True, eq=False)
class ReactionRod(_SignatureMixin):
    """The equation of the module docstring, with inputs that are held for a period.

    - ``diffusivity`` :math:`b`, ``reaction`` :math:`\\alpha`, ``length`` :math:`L`, ``period``;
    - ``actuators``: the points :math:`z_i`; ``strengths``: :math:`\\beta_i`;
    - ``points``: where the temperature matters;
    - ``input_space``: a bounded box;
    - ``start_patterns``: a start profile is known as the sizes of its first patterns, this many;
      ``start_error``: what its other patterns may add at any point (default nothing), as
      :math:`\\sqrt{2/L} \\sum_k |a_k|`.

    A system with point dynamics, without disturbance, whose state is a :class:`ReactionState`."""

    diffusivity: float
    reaction: float
    length: float
    period: float
    actuators: tuple
    strengths: tuple
    points: tuple
    input_space: Box
    start_patterns: int = 2
    start_error: float = 0.0
    name: str = "rod with a reaction"
    state_space: object = field(default=None, init=False)
    output_space: object = field(default=None, init=False)
    initial: object = field(default=None, init=False)
    time: object = field(default=None, init=False)
    disturbance: object = field(default=None, init=False)
    measurement_noise: object = field(default=None, init=False)

    derived_fields = ("state_space", "output_space", "initial", "time")

    def __post_init__(self):
        for key in ("diffusivity", "length", "period"):
            v = float(getattr(self, key))
            if not 0 < v < np.inf:
                raise ValueError(f"{key} must be positive and finite")
            object.__setattr__(self, key, v)
        if not np.isfinite(self.reaction):
            raise ValueError("reaction must be finite")
        if self.rates(1)[0] * self.period > 500:
            raise ValueError("a pattern grows by more than exp(500) in one period")
        for key in ("actuators", "strengths", "points"):
            object.__setattr__(self, key, tuple(float(v) for v in np.ravel(getattr(self, key))))
        for z in (*self.actuators, *self.points):
            if not 0 < z < self.length:
                raise ValueError("actuators and points must lie inside the rod")
        U, m = self.input_space, len(self.actuators)
        if len(self.strengths) != m or not isinstance(U, Box) or U.dim != m:
            raise ValueError("give one strength and one side of the input box per actuator")
        if not self.points or not np.all(np.isfinite(np.r_[U.lo, U.hi, self.strengths])):
            raise ValueError("points must not be empty, input box and strengths must be finite")
        p = int(self.start_patterns)
        if p != self.start_patterns or p < 1 or not 0 <= self.start_error < np.inf:
            raise ValueError("start_patterns must be at least 1 and start_error at least 0")
        if self.start_error and self.rates(p + 1)[-1] > 0:
            raise ValueError("a growing pattern of the start must be known: raise start_patterns")
        n = len(self.points)
        for key, value in (
            ("state_space", ReactionProfiles(self)),
            ("initial", ReactionProfiles(self, at_start=True)),
            ("output_space", Box(np.full(n, -np.inf), np.full(n, np.inf))),
            ("time", DiscreteTime(period=self.period)),
        ):
            object.__setattr__(self, key, value)

    # -- patterns -----------------------------------------------------------------------
    def rates(self, count: int) -> np.ndarray:
        """:math:`\\lambda_1, \\dots, \\lambda_{count}`."""
        k = np.arange(1, int(count) + 1)
        return self.reaction - self.diffusivity * (k * np.pi / self.length) ** 2

    def shapes(self, points, count: int) -> np.ndarray:
        """(points, count): :math:`\\varphi_k` at the ``points``."""
        k = np.arange(1, int(count) + 1)
        z = np.ravel(np.asarray(points, float))
        return np.sqrt(2 / self.length) * np.sin(np.outer(z, k) * np.pi / self.length)

    @property
    def growing(self) -> int:
        """How many patterns do not shrink by themselves."""
        return int(np.floor(np.sqrt(max(self.reaction, 0) / self.diffusivity)
                            * self.length / np.pi + 1e-12))  # fmt: skip

    def _push(self, count: int) -> np.ndarray:
        """(count, m): how fast an input held at 1 feeds each pattern."""
        return self.shapes(self.actuators, count).T * np.array(self.strengths)

    def _held(self, count: int, times) -> np.ndarray:
        """(count, times): :math:`(e^{\\lambda_k s} - 1) / \\lambda_k`, what a push of 1
        that is held for the time s has added; s itself where the rate is 0."""
        lam, s = self.rates(count)[:, None], np.ravel(np.asarray(times, float))
        still = lam == 0
        return np.where(still, s, np.expm1(lam * s) / np.where(still, 1.0, lam))

    def _steady(self, first: int, count: int) -> np.ndarray:
        """(count - first, m): the size at which an input held at 1 balances each pattern after
        the ``first`` ones. These must shrink."""
        lam = self.rates(count)[first:]
        if np.any(lam >= 0):
            raise ValueError("only a pattern that shrinks settles")
        return self._push(count)[first:] / -lam[:, None]

    def gain(self) -> np.ndarray:
        """(points, m): the sum :math:`\\sum_k \\varphi_k(z)\\, \\varphi_k(z_i) \\beta_i /
        (-\\lambda_k)` over all patterns: the solution of :math:`b y'' + \\alpha y + \\beta_i
        \\delta(z - z_i) = 0`, in closed form (Green's function [elementary])."""
        L, om = self.length, np.sqrt(abs(self.reaction) / self.diffusivity)
        out = np.zeros((len(self.points), len(self.actuators)))
        for i, z in enumerate(self.points):
            for j, (a, s) in enumerate(zip(self.actuators, self.strengths)):
                lo, hi = min(z, a), L - max(z, a)
                if om * L < 1e-8:  # no reaction: a relative difference below 1e-16
                    g = lo * hi / L
                elif self.reaction > 0:
                    g = np.sin(om * lo) * np.sin(om * hi) / (om * np.sin(om * L))
                else:  # sinh written with factors that cannot overflow
                    e = np.expm1
                    g = np.exp(om * (lo + hi - L)) * e(-2 * om * lo) * e(-2 * om * hi)
                    g = g / (-2 * om * e(-2 * om * L))
                out[i, j] = s * g / self.diffusivity
        return out

    def _gain_after(self, first: int) -> tuple:
        """``(G, cut)``: the sum :math:`G = \\sum_{k > first} \\varphi_k(z) g_k` over patterns that
        shrink, (points, m), and a bound of what is cut from it, for inputs in the box.

        :meth:`gain` minus the first patterns would lose all digits when one of these has a rate
        near 0. So for :math:`\\alpha > 0` with :math:`\\mu_k = b (k \\pi / L)^2` the sum of
        :math:`1 / (\\mu_k - \\alpha) = 1 / \\mu_k + \\alpha / (\\mu_k (\\mu_k - \\alpha))` is
        used: the first part without reaction in closed form, the second as a series."""
        n = int(first)
        if self.reaction <= 0:
            return self.gain() - self.shapes(self.points, n) @ self._steady(0, n), 0.0
        K = max(20_000, 4 * n)
        k = np.arange(1, K + 1)
        mu = self.diffusivity * (k * np.pi / self.length) ** 2
        z, a = np.array(self.points)[:, None], np.array(self.actuators)[None, :]
        still = np.minimum(z, a) * (self.length - np.maximum(z, a)) / self.length
        still = still * np.array(self.strengths) / self.diffusivity
        V, push = self.shapes(self.points, K), self._push(K)
        out = still - (V[:, :n] / mu[:n]) @ push[:n]
        out = out + (V[:, n:] * (self.reaction / mu[n:] / -self.rates(K)[n:])) @ push[n:]
        # mu_k - alpha >= (3/4) mu_k for k > K >= 4n when alpha < mu_{n+1}
        c = self.diffusivity * (np.pi / self.length) ** 2
        return out, self._reach() * self.reaction / (0.75 * c**2) / (3 * float(K) ** 3)

    def _count(self, time: float) -> int:
        """How many patterns matter after ``time``."""
        k = np.sqrt((max(self.reaction, 0) - np.log(REST) / time) / self.diffusivity)
        K = int(np.ceil(k * self.length / np.pi)) + 2
        if K > MAX_PATTERNS:
            raise ValueError(f"the time {time:g} is so short that {K} patterns matter")
        return K

    def _reach(self) -> float:
        """A bound of :math:`|\\varphi_k(z)| \\sum_i |\\beta_i \\varphi_k(z_i) u_i|` for every k."""
        U = self.input_space
        top = np.maximum(np.abs(U.lo), np.abs(U.hi))
        return float(2 / self.length * np.abs(self.strengths) @ top)

    def fast_patterns(self, kept: int) -> PatternExpansion:
        """All patterns except the first ``kept``, as a :class:`~ddma.core.PatternExpansion`; they
        must shrink. ``size`` is the largest size that the inputs alone can give a pattern."""
        n = int(kept)
        if n < self.growing:
            raise ValueError(f"{self.growing} patterns do not shrink: keep at least these")
        K = max(self._count(self.period), n + 2)
        lam, g, V = self.rates(K), self._steady(n, K), self.shapes(self.points, K)
        U = self.input_space
        size = np.abs(g) @ np.maximum(np.abs(U.lo), np.abs(U.hi)) * (1 + 1e-9)
        first = -self.rates(K + 1)[-1]
        # rates fall by at least this much from one pattern to the next
        fall = self.diffusivity * (np.pi / self.length) ** 2 * (2 * K + 3)

        def rest(j):
            if j:
                t = j * self.period
                return self._reach() / first * np.exp(-first * t) / -np.expm1(-fall * t)
            # sum of 1 / (b' k^2 - a) over k > K, with b' k^2 - a >= c k^2 for these k
            c = min(first / (K + 1) ** 2, self.diffusivity * (np.pi / self.length) ** 2)
            return self._reach() / c / K

        return PatternExpansion(
            decay=np.exp(lam[n:] * self.period),
            steady=g,
            values=V[:, n:],
            size=size,
            gain=self._gain_after(n)[0],
            rest=rest,
        )

    # -- the system ---------------------------------------------------------------------
    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics."""
        return (PointDynamics,)

    def step(self, x: ReactionState, u, w=None) -> ReactionState:
        """The profile one period later, exactly."""
        u = np.ravel(np.asarray(u, float))
        if (w is not None and np.size(w)) or not self.input_space.contains(u):
            raise ValueError("not an input of this rod, or a disturbance, which it does not have")
        return ReactionState(x.start, (*x.inputs, u))

    def pattern_sizes(self, x: ReactionState, count: int) -> np.ndarray:
        """The sizes of the first ``count`` patterns."""
        f, b = np.exp(self.rates(count) * self.period), self._period_push(count)
        a = np.zeros(int(count))
        a[: len(x.start)] = x.start[: int(count)]
        for u in x.inputs:
            a = f * a + b @ np.array(u)
        return a

    def _period_push(self, count: int) -> np.ndarray:
        """(count, m): what an input held at 1 for one period adds to each pattern."""
        return self._held(count, self.period) * self._push(count)

    def pattern_state(self, x: ReactionState, patterns: int, memory: int) -> np.ndarray:
        """What a small system knows: the measured sizes of the first ``patterns`` patterns and
        the last ``memory`` inputs, newest first (0 before the start). What a start has beyond
        ``start_patterns`` is counted as error, so it is not used."""
        if not self.state_space.contains(x):
            raise ValueError(
                "not a state of this rod: its start has more than the first "
                f"{self.start_patterns} patterns, or an input is not allowed"
            )
        known = ReactionState(x.start[: self.start_patterns], x.inputs)
        past = np.zeros((memory, len(self.actuators)))
        last = x.inputs[::-1][:memory]
        if last:
            past[: len(last)] = last
        return np.concatenate([self.pattern_sizes(known, patterns), past.ravel()])

    def output_map(self, x: ReactionState) -> np.ndarray:
        """The temperatures at :attr:`points`."""
        if not x.steps:
            return self.shapes(self.points, len(x.start)) @ np.array(x.start)
        return self.outputs(x, [1.0])[-1, 0]

    def outputs(self, x: ReactionState, parts) -> np.ndarray:
        """(steps, parts, points): the temperatures in each period of the run ``x``, at the
        fractions ``parts`` in (0, 1] of the period. All patterns of ``x`` are counted, up
        to rounding and a cut of the sums far below it; a ``start_error`` is not counted."""
        s = np.ravel(np.asarray(parts, float))
        if not np.all((s > 0) & (s <= 1)):
            raise ValueError("parts must lie in (0, 1]")
        self._has_run(x)
        r = self._run_parts(x, s * self.period)
        q, V, G, g, E = (r[key] for key in ("q", "V", "G", "g", "E"))
        out = []
        for a, u in zip(self._sizes(x, len(E)), np.array(x.inputs)):
            y = (V[:, :q] * a[:q]) @ E[:q] + (V[:, q:] * (a[q:] - g @ u)) @ E[q:]
            out.append(y + np.einsum("pis,i->ps", r["held"], u) + (G @ u)[:, None])
        return np.array(out).transpose(0, 2, 1)

    @staticmethod
    def _has_run(x: ReactionState) -> None:
        if not x.steps:
            raise ValueError("this state has no period behind it: apply an input first")

    def _sizes(self, x: ReactionState, K: int) -> list:
        """The sizes of the first ``K`` patterns when each period begins."""
        f, b = np.exp(self.rates(K) * self.period), self._period_push(K)
        a = np.zeros(K)
        a[: len(x.start)] = x.start
        out = [a]
        for u in x.inputs[:-1]:
            out.append(f * out[-1] + b @ np.array(u))
        return out

    def _run_parts(self, x: ReactionState, times: np.ndarray) -> dict:
        """What :meth:`outputs` and :meth:`between` share. The first ``q`` patterns, which grow or
        shrink slowly, are written with what a push has added; the others with their balance."""
        q = self.growing + 1
        K = max(self._count(times[times > 0].min()), len(x.start), q + 1)
        V, push = self.shapes(self.points, K), self._push(K)
        held, (G, cut) = self._held(q, times), self._gain_after(q)
        return {
            "q": q, "V": V, "push": push, "lam": self.rates(K), "g": self._steady(q, K),
            "E": np.exp(np.outer(self.rates(K), times)), "G": G, "cut": cut,
            "held": np.einsum("pk,ki,ks->pis", V[:, :q], push[:q], held),
        }  # fmt: skip

    def between(self, x: ReactionState, parts: int = 64) -> tuple:
        """``(lowest, highest)``, each (steps, points): bounds of the temperature at *every* time
        of each period of the run ``x``, not only at the sampling instants (R-0403, item 3).

        In a period with input :math:`u` after :math:`u'`, the temperature is what it would be with
        :math:`u'` held on, plus :math:`\\sum_i (u_i - u'_i) S_i(s)`. The step response
        :math:`S_i` is 0 at :math:`s = 0` and never falls, because heat at one point cools no other
        point. So on a piece of the period it lies between its two end values. The rest is a sum of
        :math:`e^{\\lambda s}`, each of which differs on a piece of length :math:`\\delta` from the
        straight line between its ends by at most :math:`(\\lambda \\delta)^2 / 8` times its largest
        value there. A period is cut into ``parts`` pieces.
        The whole start must be known: a ``start_error`` is not added. Rounding errors are not
        bounded."""
        P, h = int(parts), self.period
        if P < 1:
            raise ValueError("parts must be at least 1")
        self._has_run(x)
        if not all(self.input_space.contains(u) for u in x.inputs):
            raise ValueError("an input of this run is not allowed")
        r = self._run_parts(x, np.arange(P + 1) / P * h)
        q, V, G, g, E, lam = (r[key] for key in ("q", "V", "G", "g", "E", "lam"))
        # the largest second derivative on a piece, for a pattern whose slope at 0 is 1
        top = np.maximum(E[:, :-1], E[:, 1:])
        bend = top * np.abs(lam)[:, None] * (h / P) ** 2 / 8
        # exp(lam s) itself also stays between 0 and its largest value
        bend[q:] = np.minimum(bend[q:], top[q:] / np.abs(lam[q:, None]))
        # (points, inputs, P + 1): the step responses for a strength of either sign
        S = r["held"] + G[:, :, None] - np.einsum("pk,ki,ks->pis", V[:, q:], g, E[q:])
        S[:, :, 0] = 0.0
        before, low, high = np.zeros(len(self.actuators)), [], []
        for a, u in zip(self._sizes(x, len(lam)), np.array(x.inputs)):
            y = (V[:, :q] * a[:q]) @ E[:q] + (V[:, q:] * (a[q:] - g @ before)) @ E[q:]
            y = y + np.einsum("pis,i->ps", r["held"], before) + (G @ before)[:, None]
            gap = np.abs(V * (lam * a + r["push"] @ before)) @ bend
            jump = S * (u - before)[None, :, None]
            lo, hi = (pick(jump[..., :-1], jump[..., 1:]).sum(axis=1)
                      for pick in (np.minimum, np.maximum))  # fmt: skip
            low.append((np.minimum(y[:, :-1], y[:, 1:]) - gap + lo).min(axis=1))
            high.append((np.maximum(y[:, :-1], y[:, 1:]) + gap + hi).max(axis=1))
            before = u
        # G is used with u' and with u - u', at most three inputs of the box together
        return np.array(low) - 3 * r["cut"], np.array(high) + 3 * r["cut"]

    def to_dict(self) -> dict:
        """Plain-data form."""
        keys = ("diffusivity", "reaction", "length", "period", "start_patterns", "start_error")
        return {
            **self._signature_dict(),
            **{k: getattr(self, k) for k in keys},
            **{k: list(getattr(self, k)) for k in ("actuators", "strengths", "points")},
        }


@dataclass(frozen=True)
class KeptPatterns:
    """The rule of :func:`~ddma.core.small_system` for a :class:`ReactionRod` (R-0403): the first
    ``patterns`` patterns as numbers, all others through the last ``memory`` inputs.

    .. math:: y = \\sum_{k \\le n} \\varphi_k(z) a_k + \\sum_{j=1}^{N} h_j u_{-j} \\pm \\varepsilon,
              \\qquad \\varepsilon = \\varepsilon_0 + \\sum_{k > n} |\\varphi_k(z)|\\, s_k\\,
              e^{\\lambda_k N \\tau}

    with :math:`h_j` as in :class:`~ddma.core.SlowPatterns`, :math:`s_k` the largest size that the
    inputs can give pattern :math:`k`, and :math:`\\varepsilon_0` the ``start_error``.
    ``memory = 0`` forgets the other patterns, as the source does;
    the error then says what that costs."""

    patterns: int
    memory: int = 1
    name: str = "kept patterns and last inputs"

    def reduce(self, equation: ReactionRod) -> SmallSystem:
        """The small system of ``equation``."""
        n, N = int(self.patterns), int(self.memory)
        if n != self.patterns or N != self.memory or n < equation.start_patterns or N < 0:
            raise ValueError("keep at least the start_patterns; memory must be 0 or more")
        E = equation.fast_patterns(n)
        m, d = len(equation.actuators), n + N * len(equation.actuators)
        f = np.exp(equation.rates(n) * equation.period)
        A, B = np.zeros((d, d)), np.zeros((d, m))
        A[:n, :n] = np.diag(f)
        B[:n] = equation._period_push(n)
        if N:
            A[n + m :, n:-m] = np.eye((N - 1) * m)
            B[n : n + m] = np.eye(m)
        C = equation.shapes(equation.points, n)
        if N:
            C = np.hstack([C, *_responses(E, 0, N)])
        U, p, inf = equation.input_space, equation.start_patterns, np.full(n, np.inf)
        # before the start the inputs count as 0
        lo, hi = np.minimum(U.lo, 0), np.maximum(U.hi, 0)
        first = np.r_[np.full(p, np.inf), np.zeros(d - p)]
        system = LinearSystem(
            A, B,
            state_space=Box(np.r_[-inf, np.tile(lo, N)], np.r_[inf, np.tile(hi, N)]),
            input_space=U, C=C, output_space=equation.output_space, initial=Box(-first, first),
            time=equation.time, name=f"{equation.name}: {n} patterns, last {N} inputs",
        )  # fmt: skip
        error = _errors(E, 0, N) + equation.start_error
        if N:
            error = error + equation._gain_after(n)[1]
        # room for rounding, relative to the largest temperature that the inputs can cause
        error = error + ROUNDING * (np.abs(E.values) @ E.size + E.rest(0))
        assumptions = (
            Assumption("equation", "the equation, its constants and the period are exact, there is "
                       "no disturbance, and the start lies in the stated set"),
            Assumption("measured_profile", f"the first {p} patterns of the start are measured "
                       "exactly", parameters={"patterns": p}),
            Assumption("floating_point", "the factors and sums are computed in floating point; "
                       "rounding errors are not bounded", certified=False),
        )  # fmt: skip
        return SmallSystem(
            equation, system, n, N, error, self,
            assumptions=assumptions, sources=SOURCES, results=("R-0403", "R-0263"),
            note="the kept patterns are exact; of the others only what is left of inputs older "
            "than the memory differs (R-0403, elementary)",
        )  # fmt: skip


register_small_system_rule(ReactionRod, KeptPatterns)


def narrowed_limits(small: SmallSystem, lowest, highest) -> Polytope:
    """The states of the small system whose outputs keep the limits with room for its error: then
    the temperatures of the rod keep ``lowest`` and ``highest`` (one number, or one per point)."""
    C, e = small.system.C, np.asarray(small.errors, float)
    lo, hi = (np.broadcast_to(np.asarray(v, float), e.shape) for v in (lowest, highest))
    if np.any(lo + e >= hi - e):
        raise ValueError(
            f"the error {small.error:.3g} is larger than the room between the limits: keep more "
            "patterns or remember more inputs"
        )
    # one unit in the last place inwards, for the rounding of these two differences
    a, b = np.nextafter(hi - e, -np.inf), np.nextafter(-(lo + e), -np.inf)
    return Polytope(np.vstack([C, -C]), np.r_[a, b])


def propose_inputs(
    small: SmallSystem, x, steps: int, lowest, highest, *, state_weight: float = 8.79,
    input_weight: float = 0.01, slow: int = 2, limits: str = "all", end=None, room: float = 0.0,
):  # fmt: skip
    """Inputs (steps, m) that minimize the cost of the source, a multiple of :math:`\\sum_k q\\,
    |a_s(k)|^2 + r\\, |u_k|^2` over its ``slow`` patterns, or None when the solver finds none
    (CVXPY). Nothing is proven here.

    ``limits``: what the temperature in the limits consists of. ``"slow"``: the slow patterns only
    (Eqs. 40-41 of the source); ``"all"``: the whole output of the small system (Eqs. 42-43);
    ``"start"``: the slow patterns, and what is left of the present fast ones without new inputs
    (Eqs. 44-45). ``end``: ``"zero"``, the slow patterns end at 0 (the source), or a
    :class:`~ddma.core.Certificate` with a :class:`~ddma.core.Quadratic`: the plan ends in its
    level set. ``room``: distance to all limits."""
    import cvxpy as cp

    if not 1 <= slow <= small.patterns:
        raise ValueError("slow must lie between 1 and the number of kept patterns")
    s, N = small.system, int(steps)
    A, B, C, U = s.A, s.B, s.C, s.input_space
    x = np.asarray(x, float)
    X, u = cp.Variable((s.n_x, N + 1)), cp.Variable((s.n_u, N))
    rules = [X[:, 0] == x, X[:, 1:] == A @ X[:, :-1] + B @ u]
    rules += [u >= U.lo[:, None] + room, u <= U.hi[:, None] - room]
    if limits == "all":
        y = C @ X[:, 1:]
    elif limits in ("slow", "start"):
        y = C[:, :slow] @ X[:slow, 1:]
        if limits == "start":
            free, rows = x.copy(), []
            free[:slow] = 0
            for _ in range(N):
                free = A @ free
                rows.append(C @ free)
            y = y + np.array(rows).T
    else:
        raise ValueError("limits must be 'all', 'slow' or 'start'")
    p = C.shape[0]
    rules += [y >= np.broadcast_to(lowest, p)[:, None] + room,
              y <= np.broadcast_to(highest, p)[:, None] - room]  # fmt: skip
    if isinstance(end, Certificate):
        P, level = end.problem.V.M, end.problem.numbers.level
        root = np.linalg.cholesky(P).T
        rules.append(cp.norm(root @ X[:, N]) <= np.sqrt(level) * (1 - 1e-3))
    elif end == "zero":
        rules.append(X[:slow, N] == 0)
    elif end is not None:
        raise ValueError("end must be None, 'zero' or a Certificate with a quadratic function")
    cost = state_weight * cp.sum_squares(X[:slow, 1:]) + input_weight * cp.sum_squares(u)
    problem = cp.Problem(cp.Minimize(cost), rules)
    try:
        problem.solve(solver=cp.CLARABEL)
    except cp.error.SolverError:
        return None
    if problem.status not in ("optimal", "optimal_inaccurate") or u.value is None:
        return None
    return np.clip(u.value.T, U.lo, U.hi)


def _riccati(A, B, Q, R, most: int = 100_000):
    """The feedback u = Kx of the cost Q, R, by iteration."""
    S = Q
    for _ in range(most):
        K = -np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
        T = Q + A.T @ S @ (A + B @ K)
        T = (T + T.T) / 2
        if np.max(np.abs(T - S)) <= 1e-12 * np.max(np.abs(T)):
            return K
        S = T
    raise ValueError("no feedback found: the slow patterns may not be controllable")


def settling_end(
    small: SmallSystem, lowest, highest, *, feedback_patterns: int = 4, state_weight: float = 8.79,
    input_weight: float = 0.01, regular: float = 1e-6,
) -> Certificate:  # fmt: skip
    """A proven end of a plan: a set that the feedback :math:`u = K a` of the first
    ``feedback_patterns`` patterns never leaves, and in which the narrowed limits and the input
    limits hold (:func:`~ddma.core.check_certificate`, rule ``"matrix"``).

    The set is :math:`x^\\top P x \\le \\ell` with :math:`x^\\top P x = \\sum_{i \\ge 0} |y_i|^2 +
    x_i^\\top D x_i` along the run from ``x`` under the feedback (a Lyapunov equation [elementary]).
    It is never less than :math:`|y_0|^2`, and it can only fall. The limits must lie on both sides
    of 0."""
    s, n = small.system, int(feedback_patterns)
    if not 1 <= n <= small.patterns:
        raise ValueError("feedback_patterns must lie between 1 and the number of kept patterns")
    m, d = s.n_u, s.n_x
    K = np.zeros((m, d))
    K[:, :n] = _riccati(s.A[:n, :n], s.B[:n], state_weight * np.eye(n), input_weight * np.eye(m))
    F = s.A + s.B @ K
    safe, U, box = narrowed_limits(small, lowest, highest), s.input_space, s.state_space
    if np.any(safe.k <= 0) or np.any(U.lo >= 0) or np.any(U.hi <= 0):
        raise ValueError("0 must lie strictly inside the narrowed limits and the input limits")
    # remembered inputs: so much that the level set respects their limits by itself
    weight = np.full(d, regular)
    weight[small.patterns :] = np.min(safe.k) ** 2 / np.tile(
        np.minimum(-U.lo, U.hi) ** 2, small.memory
    )
    P, step = s.C.T @ s.C + np.diag(weight), F
    for _ in range(100):  # doubling: P becomes the sum of (F^i)' Q F^i
        more = step.T @ P @ step
        P, step = P + (more + more.T) / 2, step @ step
        if np.max(np.abs(more)) <= 1e-15 * np.max(np.abs(P)):
            break
    else:
        raise ValueError("the feedback does not settle: use more patterns")
    eye = np.eye(d)
    rows = np.vstack([safe.H, K, -K, eye, -eye])
    room = np.r_[safe.k, U.hi, -U.lo, box.hi, -box.lo]
    top = np.sqrt(np.einsum("ij,ji->i", rows, np.linalg.solve(P, rows.T)))
    level = float(np.min(room[top > 0] / top[top > 0])) ** 2 * (1 - 1e-6)
    return check_certificate(
        s, Quadratic(P), barrier_decrease(level), AffineFeedback(K, np.zeros(m)), rule="matrix"
    )


@dataclass(frozen=True, eq=False)
class LimitPlanner:
    """A planner for :class:`~ddma.core.PlanningController`: :func:`propose_inputs` with all
    patterns in the narrowed limits and a proven ``end``, as a :class:`~ddma.core.SetPlan` of small
    boxes around the planned states. ``options`` go to :func:`propose_inputs`."""

    small: SmallSystem
    lowest: object
    highest: object
    steps: int
    end: Certificate
    room: float = 1e-6
    options: dict = field(default_factory=dict)

    def __call__(self, x) -> SetPlan | None:
        e = self.small.errors
        u = propose_inputs(
            self.small, x, self.steps, self.lowest + e, self.highest - e, end=self.end,
            room=self.room, **self.options,
        )  # fmt: skip
        if u is None:
            return None
        s = self.small.system
        sets, r = [Box(x, x)], np.zeros(s.n_x)
        for v in u:
            # the old radius carried on, and twice the rounding that the rule "boxes" counts
            size = np.abs(s.A) @ np.abs(x) + np.abs(s.B) @ np.abs(v)
            r = np.abs(s.A) @ r * (1 + 1e-12) + 8e-15 * (s.n_x + s.n_u + 4) * size
            x = s.A @ x + s.B @ v
            sets.append(
                Box(np.maximum(x - r, s.state_space.lo), np.minimum(x + r, s.state_space.hi))
            )
        return SetPlan(sets, list(u))
