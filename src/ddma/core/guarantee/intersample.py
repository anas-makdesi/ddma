"""Guarantees between sampling instants: the speed margin (R-0065).

A result about the time-:math:`\\tau` sampled system of a continuous-time system
:math:`\\dot x = f(x, u, w)` holds at the instants :math:`t = k\\tau` only (see
:class:`~ddma.core.TimeScope`). If every coordinate's speed is bounded,
:math:`|\\dot x_j| \\le v_j`, every time :math:`t` lies within :math:`\\tau/2` of a sampling
instant :math:`s`, and :math:`|x_j(t) - x_j(s)| \\le v_j\\tau/2 =: m_j`. A sampled path that
keeps a distance :math:`m` (per coordinate) from the unsafe sets is then safe at all times
(Liu 2021, FORMATS, Prop. 3, inter-sample correctness, with the bound :math:`M + \\delta`
in the infinity norm; ``liu2021closing``).

ddma's form is new (R-0065, new; own proof in ddma's private theory notes, after Liu's
statement and his estimate (19)):

- one margin per coordinate, :math:`m_j = v_j\\tau/2` (Liu's proof, his eq. (19), bounds
  the infinity norm of the same difference);
- the speed bound :math:`v` is taken on a box :math:`Y` that contains every trajectory over
  one period from the state set :math:`X` (a first-exit argument: :math:`Y \\supseteq X
  \\oplus \\rho` with :math:`\\rho_j > v_j\\tau`; Liu's transitions stay in :math:`X` by
  definition, the sampled systems of ddma do not);
- sets that only need to be visited (targets) are not shrunk: a sampled state in a target
  is the continuous-time state at that instant.

This module gives the speed bound (:func:`speed_bound`, an open registry by vector field:
:func:`register_speed_bound`; linear systems built in), the margin
(:func:`speed_margin`) and the set operations that strengthen a specification
(:func:`grow`, :func:`erode`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..geometry.sets import Box, EmptySet, UnionSet
from .guarantees import Citation

__all__ = [
    "SpeedMargin",
    "erode",
    "grow",
    "register_speed_bound",
    "speed_bound",
    "speed_bound_rules",
    "speed_margin",
]

#: where the speed margin is proven
SPEED_MARGIN_SOURCES = (
    Citation(
        "liu2021closing",
        "Prop. 3(1) (inter-sample correctness; the estimate is eq. (19) of App. F, in the "
        "proof of part (2))",
    ),
)
SPEED_MARGIN_RESULT = "R-0065"

_RULES: dict[Any, Callable] = {}


def register_speed_bound(vector_field: Callable, bound: Callable) -> Callable:
    """Register ``bound(system, region) -> v`` for systems whose vector field is
    ``vector_field``: ``v`` is a vector with :math:`|f_j(x, u, w)| \\le v_j` for every
    :math:`x` in the box ``region`` (a :class:`Box`, possibly unbounded), every input of the
    system's input set and every disturbance of its support (``inf`` where no finite bound
    is known). Returns ``bound``. The bound must be proven: it carries the guarantee."""
    if not callable(vector_field) or not callable(bound):
        raise TypeError("register_speed_bound needs two callables")
    _RULES[vector_field] = bound
    return bound


def speed_bound_rules() -> dict:
    """The registered speed bounds (vector field -> bound function), a copy."""
    return dict(_RULES)


def _support_box(system) -> Box | None:
    """The disturbance support of ``system`` as a box (``None`` when it has none)."""
    w = getattr(system, "disturbance", None)
    w = getattr(w, "support", w)
    if w is None:
        return None
    if isinstance(w, Box):
        return w
    hull = getattr(w, "box_hull", None)
    return None if hull is None else hull()


def _row_extreme(M, lo, hi, pick) -> np.ndarray:
    """Per row, the max (``pick=np.maximum``) or min (``np.minimum``) of :math:`M z` over
    the box ``[lo, hi]``; terms with a zero coefficient contribute 0, also on an unbounded
    side."""
    with np.errstate(invalid="ignore"):
        a = np.where(M != 0, M * lo, 0.0)
        b = np.where(M != 0, M * hi, 0.0)
    return pick(a, b).sum(axis=1)


def _linear_bound(system, region: Box) -> np.ndarray:
    """:math:`\\max |(A x + B u + E w + c)_j|` over the boxes, exact for each row
    ([elementary]: an affine function's extremes over a box are at its vertices, one
    coordinate at a time)."""
    A = np.atleast_2d(np.asarray(system.A, float))
    n = A.shape[0]
    blocks, boxes = [A], [region]
    if system.B is not None and np.size(system.B):
        U = getattr(system, "input_space", None)
        U = U if (U is None or isinstance(U, Box)) else U.box_hull()
        if U is None:
            return np.full(n, np.inf)
        blocks.append(np.atleast_2d(np.asarray(system.B, float)))
        boxes.append(U)
    if system.E is not None and np.size(system.E):
        W = _support_box(system)
        if W is None:
            return np.full(n, np.inf)
        blocks.append(np.atleast_2d(np.asarray(system.E, float)))
        boxes.append(W)
    M = np.hstack(blocks)
    lo = np.concatenate([b.lo for b in boxes])
    hi = np.concatenate([b.hi for b in boxes])
    c = np.zeros(n) if system.c is None else np.asarray(system.c, float).reshape(n)
    top = _row_extreme(M, lo, hi, np.maximum) + c
    bottom = _row_extreme(M, lo, hi, np.minimum) + c
    return np.maximum(np.abs(top), np.abs(bottom))


def speed_bound(system, region: Box) -> np.ndarray | None:
    """A vector :math:`v` with :math:`|\\dot x_j| \\le v_j` for every state in the box
    ``region``, every input of the system's input set and every disturbance of its
    support; ``None`` when ddma knows no bound for the system.

    Linear systems (:class:`~ddma.core.LinearSystem` in continuous time): exact, the
    maximum of :math:`|(Ax + Bu + Ew + c)_j|` over the boxes ([elementary]: an affine
    function's extremes over a box are at vertices). Other systems: the rule registered
    for their vector field (:func:`register_speed_bound`)."""
    from ..system.statespace import LinearSystem
    from ..system.timedomain import is_continuous_time

    if isinstance(system, LinearSystem):
        # a discrete-time system has steps, not speeds
        return _linear_bound(system, region) if is_continuous_time(system) else None
    f = getattr(system, "vector_field", None)
    rule = _RULES.get(f)
    if rule is None:
        return None
    v = np.asarray(rule(system, region), float).reshape(-1)
    if np.any(v < 0) or np.any(np.isnan(v)):
        raise ValueError("a speed bound must be non-negative")
    return v


@dataclass(frozen=True)
class SpeedMargin:
    """The margin between sampling instants of a sampled continuous-time system (R-0065).

    - ``margin``: :math:`m_j = v_j\\tau/2` per coordinate: every state between two
      instants lies within :math:`m` (per coordinate) of the state at the nearer instant;
    - ``speed``: the bound :math:`v` on :math:`|\\dot x_j|` over ``region``;
    - ``region``: the box :math:`Y \\supseteq X \\oplus \\rho`, :math:`\\rho_j > v_j\\tau`,
      that every trajectory over one period from the state set stays in;
    - ``period``: :math:`\\tau`.
    """

    margin: np.ndarray
    speed: np.ndarray
    region: Box
    period: float

    def describe(self) -> str:
        """A few words, e.g. ``"speed margin (0.19, 0.19, 0.234) from |dx/dt| <= (1.28,
        1.27, 1.56)"``."""

        def vec(a):
            return "(" + ", ".join(f"{float(x):.3g}" for x in a) + ")"

        return f"speed margin {vec(self.margin)} from |dx/dt| <= {vec(self.speed)}"

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "speed_margin",
            "margin": self.margin.tolist(),
            "speed": self.speed.tolist(),
            "region": self.region.to_dict(),
            "period": self.period,
        }


def _inflate(box: Box, rho) -> Box:
    return Box(box.lo - rho, box.hi + rho)


def speed_margin(system, X: Box, tau: float, *, max_rounds: int = 200):
    """The :class:`SpeedMargin` of the continuous-time ``system`` sampled with period
    ``tau`` from states in the box ``X``, or a string saying why there is none (no speed
    bound known, no finite bound, or the region did not settle).

    The region :math:`Y = X \\oplus \\rho` is found by fixed-point rounds
    :math:`\\rho \\leftarrow (1 + 10^{-3})\\, v(X \\oplus \\rho)\\,\\tau` until
    :math:`v(Y)\\tau < \\rho` in every coordinate that moves (R-0065, first exit: a
    trajectory leaving :math:`Y` would have moved more than :math:`\\rho_j` while its speed
    was at most :math:`v_j`). For a bound that does not depend on the state, one round."""
    tau = float(tau)
    if not tau > 0:
        raise ValueError("tau must be positive")
    if not isinstance(X, Box):
        hull = getattr(X, "box_hull", None)
        if hull is None:
            return "the state set has no box hull"
        X = hull()
    rho = np.zeros(X.dim)
    for _ in range(max_rounds):
        Y = _inflate(X, rho)
        v = speed_bound(system, Y)
        if v is None:
            return (
                "no speed bound is known for this system (register one with register_speed_bound)"
            )
        if not np.all(np.isfinite(v)):
            return (
                "no finite speed bound on the state set "
                "(X unbounded, or inputs or disturbances unbounded)"
            )
        need = v * tau
        if np.all(need < rho):
            return SpeedMargin(margin=v * tau / 2.0, speed=v, region=Y, period=tau)
        # strictly larger than the distance moved in one period (a small positive width
        # for coordinates that do not move)
        rho = np.where(need > 0, (1.0 + 1e-3) * need, 1e-12)
    return f"the region of the speed bound did not settle in {max_rounds} rounds"


def grow(S, m):
    """:math:`S \\oplus m`: the set ``S`` (a :class:`Box`, a :class:`UnionSet` of boxes or an
    :class:`EmptySet`) grown by :math:`m_j` on both sides in each coordinate (exact for
    boxes and unions of boxes). Raises ``TypeError`` for other sets."""
    m = np.asarray(m, float)
    if isinstance(S, EmptySet):
        return S
    if isinstance(S, Box):
        return Box(S.lo - m, S.hi + m)
    if isinstance(S, UnionSet):
        return UnionSet(grow(s, m) for s in S.members)
    raise TypeError(f"cannot grow a {type(S).__name__} (boxes and unions of boxes only)")


def erode(S, m):
    """A subset of :math:`S \\ominus m = \\{x : x \\oplus m \\subseteq S\\}`: exact for a
    box (an :class:`EmptySet` when nothing is left), the union of the eroded members for a
    union of boxes (a subset of the erosion of the union: sound for a set that must be
    kept). Raises ``TypeError`` for other sets."""
    m = np.asarray(m, float)
    if isinstance(S, EmptySet):
        return S
    if isinstance(S, Box):
        lo, hi = S.lo + m, S.hi - m
        return EmptySet(S.dim) if np.any(lo > hi) else Box(lo, hi)
    if isinstance(S, UnionSet):
        kept = [e for e in (erode(s, m) for s in S.members) if not isinstance(e, EmptySet)]
        return UnionSet(kept) if kept else EmptySet(S.dim)
    raise TypeError(f"cannot erode a {type(S).__name__} (boxes and unions of boxes only)")


def walls(stay_in: Box, X: Box, m) -> list[Box]:
    """The slabs of ``X`` closer than :math:`m_j` to a finite face of ``stay_in`` (a set the
    state must not leave at any time): a sampled state outside them keeps the
    continuous-time state in ``stay_in`` between the instants. Returns a list of boxes
    (possibly empty)."""
    m = np.asarray(m, float)
    out = []
    for j in range(X.dim):
        if m[j] <= 0:
            continue
        if np.isfinite(stay_in.lo[j]):
            hi = X.hi.copy()
            hi[j] = min(X.hi[j], stay_in.lo[j] + m[j])
            if hi[j] >= X.lo[j]:
                out.append(Box(X.lo.copy(), hi))
        if np.isfinite(stay_in.hi[j]):
            lo = X.lo.copy()
            lo[j] = max(X.lo[j], stay_in.hi[j] - m[j])
            if lo[j] <= X.hi[j]:
                out.append(Box(lo, X.hi.copy()))
    return out
