"""Learned simulation functions between two random systems (Nadali, Trivedi, Zamani 2025).

A source system :math:`\\hat x^+ = \\hat f(\\hat x, \\hat u, \\hat w)` has a controller; a target
:math:`x^+ = f(x, u, w)` should follow it. The source ([nadali2025stochastic]) trains two networks,
a function :math:`V(x, \\hat x) \\ge 0` that is large when the outputs are far apart and an
interface :math:`u = K(x, \\hat x, \\hat u)`, and claims that the outputs stay close for all times
with a probability (Thm. 10).

**The conditions of the source cannot be met** (R-0115, item 1): they ask that the average of
:math:`V` drops by a fixed amount at every point of a grid, also where :math:`V` is smallest.
:class:`PrintedConditions` evaluates them. ddma uses instead

.. math:: E[V(x^+, \\hat x^+)] \\le \\kappa V(x, \\hat x) + c,
    \\qquad 0 < \\kappa \\le 1, \\; c \\ge 0,

the condition of `lavaei2019compositional`, Def. 3.3, which gives a probability for a set number
of steps (:func:`run_bound`; their Thm. 3.6). What the check on a grid with sampled noise costs is
in :func:`grid_slack` and :func:`samples_needed` (R-0115, item 3).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

__all__ = ["PrintedConditions", "grid_slack", "run_bound", "samples_needed"]


def run_bound(v0, level: float, kappa: float, c: float, steps: int | None = None):
    """A bound on :math:`\\Pr[\\max_{0 \\le t \\le T} V_t \\ge \\ell]` for a process
    :math:`V_t \\ge 0` with :math:`E[V_{t+1} \\mid \\text{past}] \\le \\kappa V_t + c`
    while :math:`V_t < \\ell` (R-0115, item 2;
    `lavaei2019compositional`, Lemma 3.5, after Kushner 1967):

    - :math:`1 - (1 - v_0 / \\ell)(1 - c / \\ell)^T` for :math:`\\ell (1 - \\kappa) \\ge c`;
    - :math:`\\bigl(\\kappa^T v_0 + c \\sum_{i < T} \\kappa^i\\bigr) / \\ell` otherwise.

    ``steps = None`` is all times: :math:`v_0 / \\ell` for :math:`c = 0`, else 1 (no information).
    At most 1. ``v0`` may be an array.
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
        if level * (1 - kappa) >= c:
            out = 1 - (1 - v0 / level) * (1 - c / level) ** T
        else:
            total = T if kappa == 1 else (1 - kappa**T) / (1 - kappa)
            out = (kappa**T * v0 + c * total) / level
    out = np.where(v0 >= level, 1.0, np.minimum(out, 1.0))
    return out if np.ndim(out) else float(out)


def grid_slack(
    lipschitz_v: float,
    target: tuple,
    source: tuple,
    lipschitz_k: float,
    e: float,
    e_input: float,
    *,
    kappa: float = 1.0,
) -> float:
    """How much :math:`E[V^+] - \\kappa V` can grow between a grid point and any point of its cell
    (R-0115, item 3):
    :math:`L_V \\bigl(\\max\\{L_x \\tfrac e2 + L_u L_K \\max(\\tfrac e2, \\tfrac{\\hat e}2),\\;
    L_{\\hat x} \\tfrac e2 + L_{\\hat u} \\tfrac{\\hat e}2\\} + \\kappa \\tfrac e2\\bigr)`.

    ``target = (L_x, L_u)``, ``source`` likewise, in the infinity norm; ``e`` and ``e_input`` are
    the side lengths of the cells in the states and in the source input. The source's proof
    leaves out that :math:`K` also depends on the source input.
    """
    lx, lu = target
    sx, su = source
    h, k = 0.5 * e, 0.5 * e_input
    return lipschitz_v * (max(lx * h + lu * lipschitz_k * max(h, k), sx * h + su * k) + kappa * h)


def samples_needed(level: float, delta: float, beta: float, points: int) -> int:
    """Pairs of noise values so that, with confidence :math:`1 - \\beta`, the sample mean of
    :math:`\\min(V^+, \\ell)` is at most :math:`\\delta` below its expectation at all ``points``
    grid points together:
    :math:`N \\ge \\ell^2 \\ln(\\text{points} / \\beta) / (2 \\delta^2)` (Hoeffding's
    inequality and a union bound, R-0115, item 3).

    The same pairs may serve every point, but each pair must be used once: averaging over all
    combinations of :math:`N` target and :math:`\\hat N` source values, as the source does, does not
    give :math:`N \\hat N` independent samples.
    """
    if not (level > 0 and delta > 0 and 0 < beta < 1 and points >= 1):
        raise ValueError("level, delta > 0, beta in (0, 1) and points >= 1 are needed")
    return int(np.ceil(level**2 * np.log(points / beta) / (2 * delta**2)))


@dataclass(frozen=True)
class PrintedConditions:
    """The validity conditions (10)-(12) of [nadali2025stochastic] for given numbers, and the test
    that shows they cannot hold together with (7) (R-0115, item 1).

    ``target`` and ``source`` are the Lipschitz constants ``(state, input, output)`` of the two
    systems; ``lv``, ``lk`` those of the networks; ``variance`` is the source's :math:`M`.
    """

    eta: float
    delta: float
    e: float
    e_input: float
    lv: float
    lk: float
    target: tuple
    source: tuple
    samples: tuple
    variance: float
    beta: float
    alpha: Callable = np.log1p

    def slacks(self) -> dict:
        """Right minus left side of each condition, so it holds where the number is >= 0. ``"12"``
        is the condition as printed (with ``+ 1``), ``"12 (proof)"`` as the proof uses it (with
        :math:`+ e/2`). ``"grid minimum"`` is :math:`L_V e / 2 - \\eta - \\delta`: (7) at the grid
        point with the smallest :math:`V` needs it to be >= 0."""
        h, k = 0.5 * self.e, 0.5 * self.e_input
        move = max(
            (self.target[0] + self.target[1] * self.lk) * h,
            self.source[0] * h + self.source[1] * k,
        )
        n, m = self.samples
        return {
            "10": self.eta - self.lv * h - float(self.alpha((self.target[2] + self.source[2]) * h)),
            "11": n * m - self.variance / (self.delta**2 * self.beta),
            "12": self.eta - self.lv * (move + 1.0),
            "12 (proof)": self.eta - self.lv * (move + h),
            "grid minimum": self.lv * h - self.eta - self.delta,
        }

    def possible(self) -> bool:
        """Whether (7) and (12), as the proof uses it, can hold together: never if ``delta > 0``."""
        s = self.slacks()
        return s["12 (proof)"] >= 0 and s["grid minimum"] >= 0

    def best_probability(self, gap: float, level: float) -> float:
        """The largest probability Thm. 10 can give from starts whose outputs are ``gap`` apart:
        :math:`1 - \\alpha(\\text{gap}) / \\ell`, because of (2)."""
        return max(0.0, 1.0 - float(self.alpha(gap)) / level)
