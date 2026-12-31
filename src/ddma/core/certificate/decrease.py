"""One inequality behind Lyapunov, barrier and simulation functions (theory register R-0295).

Let :math:`V` be a function of the state of one system, or of the states of two systems side by
side. All of ddma's functions of this kind satisfy an inequality on one step (or on the
derivative) of :math:`V`, and every conclusion is drawn from its numbers alone:

============================  =========================================================
steps, ``form="sum"``         :math:`V^+ \\le \\kappa V + c + g(\\nu)`
steps, ``form="max"``         :math:`V^+ \\le \\max\\{\\kappa V, c, g(\\nu)\\}`
continuous, ``form="sum"``    :math:`\\dot V \\le -\\kappa V + c + g(\\nu)`
continuous, ``form="max"``    :math:`\\dot V \\le -\\kappa V` where
                              :math:`V > \\max\\{c, g(\\nu)\\}`
============================  =========================================================

:math:`\\nu` bounds the size of a free input (for two systems: the input of the abstract one);
:math:`g` is the input gain. Note that :math:`\\kappa` is a *factor* for steps (1: no decrease)
and a *rate* in continuous time (0: no decrease), as in the sources. With ``average=True``
the left side is a mean over the noise (the generator in continuous time) and :math:`V \\ge 0`.

What differs between the three uses is what is asked of the numbers, not the inequality:

- a **barrier function** needs only that one level is never crossed, :meth:`Decrease.keeps`;
  :math:`V` may grow below it. :func:`barrier_decrease` is the weakest such inequality;
- a **Lyapunov function** needs a decrease, and then says where runs settle:
  :meth:`Decrease.limit`, :meth:`Decrease.settling_time`;
- a **simulation function** is a function of two states that is at least the gap between the
  outputs, so :meth:`Decrease.largest` bounds the gap. It also needs a rule that answers the input
  of one system by an input of the other; that rule is not part of the inequality
  (:mod:`ddma.core.certificate.certificates`).

Sources: a simulation function is non-increasing and "reminiscent of (robust) Lyapunov functions"
(`girard2007approximation`, Def. 7.1, Thm. 7.3); with an input gain `girard2009hierarchical`,
Def. 1, Thm. 1; the max form `swikir2019compositional`, Def. 1.3, (1.6); Lyapunov functions behind
approximate simulations `tabuada2009verification`, Ch. 10-11. The comparison itself is an induction
over the steps [elementary, R-0295]. For the mean: R-0107 and R-0115.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any

import numpy as np

from .supermartingale import exceedance_bound

__all__ = ["Decrease", "barrier_decrease", "run_bound"]


def run_bound(v0, level: float, kappa: float, c: float, steps: int | None = None):
    """A bound on :math:`\\Pr[\\max_{0 \\le t \\le T} V_t \\ge \\ell]` for a process
    :math:`V_t \\ge 0` with :math:`E[V_{t+1} \\mid \\text{past}] \\le \\kappa V_t + c`
    while :math:`V_t < \\ell` (R-0115, item 2;
    `lavaei2019compositional`, Lemma 3.5, after Kushner 1967):

    - :math:`1 - (1 - v_0 / \\ell)(1 - c / \\ell)^T` for :math:`\\ell (1 - \\kappa) \\ge c`;
    - :math:`\\bigl(\\kappa^T v_0 + c \\sum_{i < T} \\kappa^i\\bigr) / \\ell` otherwise.

    ``steps = None`` is all times: :math:`v_0 / \\ell` for :math:`c = 0`, else 1 (no information).
    At most 1. ``v0`` may be an array. The continuous-time counterpart is
    :func:`~ddma.core.exceedance_bound`.
    """
    v0 = np.asarray(v0, dtype=float)
    if not (np.all(v0 >= 0) and np.isfinite(level) and level > 0):
        raise ValueError("v0 must be >= 0 and the level positive and finite")
    if not (0 < kappa <= 1 and np.isfinite(c) and c >= 0):
        raise ValueError("kappa must lie in (0, 1] and c must be finite and >= 0")
    if steps is None:
        out = v0 / level if c == 0 else np.ones_like(v0)
    else:
        if steps != int(steps) or steps < 0:
            raise ValueError("steps must be a whole number >= 0")
        T = int(steps)
        if T == 0:
            out = v0 / level
        elif level * (1 - kappa) >= c:
            # 1 - (1 - v0 / level) (1 - c / level)^T, exact also for a very small c / level
            with np.errstate(divide="ignore"):
                start = np.log1p(-np.minimum(v0 / level, 1.0))
                out = -np.expm1(start + T * np.log1p(-c / level))
        else:
            total = T if kappa == 1 else -np.expm1(T * np.log(kappa)) / (1 - kappa)
            out = (kappa**T * v0 + c * total) / level
    out = np.where(v0 >= level, 1.0, np.minimum(out, 1.0))
    return out if np.ndim(out) else float(out)


def _times(a, b):
    """``a * b`` with inf * 0 = 0."""
    zero = (np.asarray(a) == 0) | (np.asarray(b) == 0)
    with np.errstate(over="ignore", invalid="ignore"):
        return np.where(zero, 0.0, np.multiply(a, b))


@dataclass(frozen=True)
class Decrease:
    """The numbers of the inequality in the module's table.

    ``kappa``, ``c``, ``form`` and ``time`` (``"steps"`` or ``"continuous"``) as there. ``gain``:
    :math:`g`, a number (:math:`g(\\nu) = ` ``gain`` :math:`\\cdot \\nu`) or a nondecreasing
    function of :math:`\\nu`. ``average``: the inequality is about a mean. ``level``: the
    inequality is only known where :math:`V \\le` ``level`` (default: everywhere). In continuous
    time the conclusions then need a level strictly below it.

    The record says nothing about whether a given :math:`V` and system satisfy it: that is the claim
    of whoever builds it, for example :func:`~ddma.core.check_certificate`.
    """

    kappa: float
    c: float = 0.0
    gain: float | Callable[[float], float] = 0.0
    form: str = "sum"
    time: str = "steps"
    average: bool = False
    level: float = math.inf

    def __post_init__(self):
        if self.form not in ("sum", "max"):
            raise ValueError("form must be 'sum' or 'max'")
        if self.time not in ("steps", "continuous"):
            raise ValueError("time must be 'steps' or 'continuous'")
        for k in ("kappa", "c"):
            v = float(getattr(self, k))
            if not math.isfinite(v):
                raise ValueError(f"{k} must be finite")
            object.__setattr__(self, k, v)
        if self.kappa < 0 and (self.steps or self.form == "max"):
            raise ValueError(
                "kappa must be >= 0: the bound on the next V must not fall when V grows"
            )
        if not callable(self.gain):
            g = float(self.gain)
            if not (math.isfinite(g) and g >= 0):
                raise ValueError("the gain must be finite and >= 0")
            object.__setattr__(self, "gain", g)
        if math.isnan(float(self.level)):
            raise ValueError("the level must be a number")
        object.__setattr__(self, "level", float(self.level))
        if self.average:
            if self.form != "sum":
                raise ValueError("an inequality about a mean has the form 'sum'")
            if self.c < 0 or self.kappa < 0:
                raise ValueError("an inequality about a mean needs kappa >= 0 and c >= 0")

    @property
    def steps(self) -> bool:
        """True for discrete time."""
        return self.time == "steps"

    @property
    def decreases(self) -> bool:
        """True when :math:`V` shrinks by a fixed factor or rate up to the offset, which a Lyapunov
        function needs and a barrier function does not."""
        return self.kappa < 1 if self.steps else self.kappa > 0

    def offset(self, nu: float = 0.0) -> float:
        """:math:`c + g(\\nu)`, or :math:`\\max\\{c, g(\\nu)\\}` in the max form."""
        nu = float(nu)
        if not nu >= 0:
            raise ValueError("nu must be >= 0")
        g = float(self.gain(nu)) if callable(self.gain) else (self.gain * nu if self.gain else 0.0)
        if not callable(self.gain) and self.gain == 0:
            return self.c
        return self.c + g if self.form == "sum" else max(self.c, g)

    def at_input(self, nu: float) -> Decrease:
        """The inequality for free inputs of size at most ``nu``, with no gain left."""
        return replace(self, c=self.offset(nu), gain=0.0)

    def next(self, v, nu: float = 0.0):
        """The bound on :math:`V^+` from :math:`V = v` (discrete time; nondecreasing in ``v``)."""
        if not self.steps:
            raise TypeError("a continuous-time inequality has no next step: use bound(v0, t)")
        m, v = self.offset(nu), np.asarray(v, dtype=float)
        out = (
            _times(self.kappa, v) + m
            if self.form == "sum"
            else np.maximum(_times(self.kappa, v), m)
        )
        return out if np.ndim(out) else float(out)

    def _known(self, level: float) -> bool:
        """Whether runs with V <= ``level`` meet the inequality until after they leave that set: in
        continuous time it must hold a little beyond the level."""
        if math.isinf(self.level):
            return True
        return level <= self.level if self.steps else level < self.level

    def keeps(self, level: float, nu: float = 0.0, tol: float = 0.0) -> bool:
        """Whether a run with :math:`V \\le` ``level`` never gets above it (R-0295, item 2). False
        for a mean, where only a probability is known (:meth:`chance`). ``tol``: an allowance for
        rounding, relative to the size of the level and the offset."""
        level, m = float(level), self.offset(nu)
        if self.average or not self._known(level):
            return False
        if self.steps:
            return self.next(level, nu) <= level + tol * (abs(level) + abs(m))
        if self.form == "sum":
            return m - self.kappa * level <= tol * (abs(level) + abs(m))
        return m <= level + tol * (abs(level) + abs(m)) and self.kappa * level >= 0

    def limit(self, nu: float = 0.0) -> float:
        """The number that :math:`V` (its mean, for ``average``) approaches from above, whatever the
        start: at most this value up to an error that vanishes. ``inf`` when there is none."""
        m = self.offset(nu)
        if not self.decreases:
            idle = self.kappa == 1 if self.steps else self.kappa == 0
            return -math.inf if idle and self.form == "sum" and m < 0 else math.inf
        if self.form == "max":
            return max(m, 0.0)
        return m / (1 - self.kappa) if self.steps else m / self.kappa

    def bound(self, v0, t, nu: float = 0.0):
        """The bound on :math:`V` at time ``t`` (a number of steps, or a time) from
        :math:`V_0 \\le` ``v0``; for ``average`` on its mean at that time. Arrays broadcast.

        For an inequality known only up to a level the bound counts while it stays below that
        level: ``inf`` from a start above it, or when the level may be passed."""
        v0, t = np.asarray(v0, dtype=float), np.asarray(t, dtype=float)
        if np.any(np.isnan(t)) or np.any(t < 0) or (self.steps and np.any(t != np.floor(t))):
            raise ValueError("t must be >= 0, and a whole number of steps in discrete time")
        if self.average and np.any(v0 < 0):
            raise ValueError("V >= 0 for an inequality about a mean")
        if self.average and math.isfinite(self.level):
            raise ValueError("a bound on the mean needs the inequality at every state")
        k, m = self.kappa, self.offset(nu)
        with np.errstate(over="ignore", invalid="ignore"):
            shrink = np.power(k, t) if self.steps else np.exp(-k * t)
            if self.form == "sum":
                if self.steps:
                    if 0.5 <= k < 1:  # keeps its digits for a factor near 1
                        total = -np.expm1(t * math.log1p(k - 1)) / (1 - k)
                    else:
                        total = t if k == 1 else (1 - shrink) / (1 - k)
                else:
                    total = t if k == 0 else -np.expm1(-k * t) / k
                if k > 1 or (k < 0 and not self.steps):
                    # growth away from a fixed point: only the first change matters, computed
                    # exactly and rounded upwards
                    out = v0 + _times(total, self._first_change(v0, m))
                else:
                    out = _times(shrink, v0) + _times(total, m)
            else:
                # the offset may itself grow in later steps: m < 0 towards 0, or k > 1
                later = _times(np.power(k, np.maximum(t - 1, 0)) if self.steps else shrink, m)
                out = np.where(t > 0, np.maximum(_times(shrink, v0), np.maximum(m, later)), v0)
        if math.isfinite(self.level):
            inside = np.vectorize(lambda v: math.isfinite(self.largest(v, nu)))(v0)
            out = np.where(inside, out, np.where(t == 0, v0, np.inf))
        return out if np.ndim(out) else float(out)

    def _first_change(self, v0, m):
        """An upper bound of (kappa - 1) V + m (steps) or -kappa V + m at V = ``v0``."""
        k = Fraction(self.kappa) - 1 if self.steps else -Fraction(self.kappa)

        def one(v):
            if not (math.isfinite(v) and math.isfinite(m)):
                return float(k) * v + m
            exact = k * Fraction(v) + Fraction(m)
            near = float(exact)
            return near if Fraction(near) >= exact else math.nextafter(near, math.inf)

        return np.vectorize(one, otypes=[float])(v0)

    def largest(self, v0: float, nu: float = 0.0) -> float:
        """The bound on :math:`V` over all times from :math:`V_0 \\le` ``v0``; ``inf`` when there is
        none. For ``average``: the largest *mean* at a single time, not the mean of the largest
        value (:meth:`chance` is about whole runs)."""
        v0, m = float(v0), self.offset(nu)
        if self.average and math.isfinite(self.level):
            raise ValueError("a bound on the mean needs the inequality at every state")
        if self.decreases and self.form == "sum":
            top = max(v0, self.limit(nu))
        elif self.decreases:
            top = max(v0, m) if v0 >= 0 else max(m, 0.0)
        elif self.form == "max":
            idle = self.kappa == 1 if self.steps else self.kappa == 0
            top = max(v0, m) if idle or max(v0, m) <= 0 else math.inf
        elif self.steps:
            top = v0 if self.kappa * v0 + m <= v0 else math.inf
        else:
            top = v0 if m - self.kappa * v0 <= 0 else math.inf
        return top if self._known(top) else math.inf

    def settling_time(self, v0: float, level: float, nu: float = 0.0) -> float:
        """The first time from which :math:`V \\le` ``level`` for ever, by the bound from
        :math:`V_0 \\le` ``v0``: a number of steps, or a time. ``inf`` when the bound never gets
        there; in the sum form it approaches :meth:`limit` without reaching it."""
        v0, level = float(v0), float(level)
        if self.average:
            raise TypeError("an inequality about a mean does not say where a run settles")
        if not math.isfinite(self.largest(v0, nu)):
            return math.inf
        if v0 <= level:
            if self.largest(v0, nu) <= level or self.keeps(level, nu):
                return 0 if self.steps else 0.0
            return math.inf
        m, k, limit = self.offset(nu), self.kappa, self.limit(nu)
        reached = level > limit or (
            level == limit and (level > 0 or k == 0 if self.form == "max" else k == 0)
        )
        if not self.keeps(level, nu) or (self.decreases and not reached):
            return math.inf

        if not self.decreases and self.form == "sum" and not self._first_change(v0, m) < 0:
            return math.inf

        def there(t):
            return self.bound(v0, t, nu) <= level

        hi = 1.0
        while not there(hi):
            hi *= 2
            if hi > 2.0**60:
                return math.inf
        if self.steps:
            lo, hi = int(hi) // 2, int(hi)
            while hi - lo > 1:
                mid = (lo + hi) // 2
                lo, hi = (lo, mid) if there(mid) else (mid, hi)
            return hi
        if self.form == "sum" and k < 0:
            change = self._first_change(v0, m)
            return math.log1p(-k * (level - v0) / change) / -k
        if self.form == "sum" and k:
            return math.log1p(k * (v0 - level) / (k * level - m)) / k
        return (v0 - level) / -m if self.form == "sum" else math.log(v0 / level) / k

    def chance(self, v0, level: float, horizon: float | None = None, nu: float = 0.0):
        """For ``average``: a bound on the probability that :math:`V` reaches ``level`` within
        ``horizon`` steps (time units; None: ever), from :math:`V_0 = ` ``v0``
        (:func:`run_bound`, :func:`~ddma.core.exceedance_bound`)."""
        if not self.average:
            raise TypeError("only an inequality about a mean gives a probability")
        if not level <= self.level:
            raise ValueError("the inequality is not known up to this level")
        m = self.offset(nu)
        if self.steps:
            return run_bound(v0, level, self.kappa, m, horizon)
        return exceedance_bound(v0, level, self.kappa, m, horizon)

    def to_dict(self) -> dict[str, Any]:
        """Plain-data form."""
        g = self.gain
        return {
            "type": "decrease",
            "kappa": self.kappa,
            "c": self.c,
            "gain": g if not callable(g) else getattr(g, "name", type(g).__name__),
            "form": self.form,
            "time": self.time,
            "average": self.average,
            "level": self.level,
        }


def barrier_decrease(level: float) -> Decrease:
    """The weakest inequality of a barrier function in discrete time: :math:`V^+ \\le \\ell`
    wherever :math:`V \\le \\ell` (``level`` :math:`= \\ell`). :math:`V` may grow inside the set."""
    level = float(level)
    if not math.isfinite(level):
        raise ValueError("the level must be finite")
    return Decrease(0.0, level, level=level)
