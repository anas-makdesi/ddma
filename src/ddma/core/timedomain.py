"""Time domains and uncertainty objects of the core (roadmap M1.1).

Design (new, from the core interface spec): the time domain is an object, not a string, so
that hybrid time or per-system sampling periods can be added later as new objects without a
new field on :class:`~ddma.core.System`. The predicates :func:`is_discrete_time`,
:func:`is_continuous_time` and :func:`is_static_map` accept both these objects and the
strings ``"discrete"``, ``"continuous"`` and ``"map"`` of the provisional benchmark records
(the former ``ddma.benchmarks.System.time``), so code written against them kept working when
the benchmarks switched to the core classes in roadmap M1.5.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = [
    "TimeDomain",
    "DiscreteTime",
    "ContinuousTime",
    "StaticMap",
    "Uncertainty",
    "as_time_domain",
    "is_discrete_time",
    "is_continuous_time",
    "is_static_map",
]


class TimeDomain:
    """Base class of time-domain objects.

    A new kind of time (hybrid time, a per-system sampling period, ...) subclasses it;
    :func:`as_time_domain` then accepts it, and the predicates :func:`is_discrete_time`,
    :func:`is_continuous_time` and :func:`is_static_map` answer ``False`` for it instead of
    raising (M1 review, D3). A subclass should give a ``to_dict`` (plain-data form, MATLAB
    parity) and compare by value (a frozen dataclass does both of the latter), because
    :func:`~ddma.core.compose` checks that both steps have equal time domains.
    """

    __slots__ = ()


@dataclass(frozen=True)
class DiscreteTime(TimeDomain):
    """Discrete time :math:`k = 0, 1, 2, \\dots`.

    ``period`` is the sampling period :math:`\\tau` when the system is the time-:math:`\\tau`
    sampled version of a continuous-time system (Pola and Tabuada 2009, Def. 3.2), else
    ``None``.
    """

    period: float | None = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "discrete_time", "period": self.period}


@dataclass(frozen=True)
class ContinuousTime(TimeDomain):
    """Continuous time :math:`t \\ge 0`."""

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "continuous_time"}


@dataclass(frozen=True)
class StaticMap(TimeDomain):
    """Not a time domain: marks a static set-valued map :math:`F : Z \\rightrightarrows
    \\mathbb{R}^{n_r}` (the targets of the model task), which has no time.

    It is the ``time`` of a :class:`~ddma.core.SetValuedMap` (roadmap M1.5): the core spec
    makes such a map a record of its own, not a system (review M11), and this marker lets
    :func:`is_static_map` recognise it, as it recognises the string ``"map"`` of the M0.3
    benchmark records.
    """

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "static_map"}


_STRINGS = {"discrete": DiscreteTime, "continuous": ContinuousTime, "map": StaticMap}


def as_time_domain(time: Any, period: float | None = None):
    """The time-domain object for ``time`` (an object, or ``"discrete"``, ``"continuous"``,
    ``"map"``). ``period`` is used for ``"discrete"`` only. Raises ``ValueError`` for an
    unknown string, so a typo is never silently treated as "not applicable". Any
    :class:`TimeDomain` instance is returned as it is."""
    if isinstance(time, str):
        if time not in _STRINGS:
            raise ValueError(f"unknown time domain {time!r}; expected one of {sorted(_STRINGS)}")
        return DiscreteTime(period) if time == "discrete" else _STRINGS[time]()
    if isinstance(time, TimeDomain):
        return time
    raise TypeError(f"not a time domain: {time!r}")


def _time_of(obj: Any):
    """Accepts a time domain, a string, a system (``.time``) or a benchmark (``.system``)."""
    if hasattr(obj, "system") and not isinstance(obj, str):
        obj = obj.system
    if hasattr(obj, "time") and not isinstance(obj, (str, TimeDomain)):
        obj = obj.time
    return as_time_domain(obj)


def is_discrete_time(obj: Any) -> bool:
    """True for a discrete-time domain (given directly, as a string, or as the ``time`` of a
    system or of a benchmark's system)."""
    return isinstance(_time_of(obj), DiscreteTime)


def is_continuous_time(obj: Any) -> bool:
    """True for a continuous-time domain (same inputs as :func:`is_discrete_time`)."""
    return isinstance(_time_of(obj), ContinuousTime)


def is_static_map(obj: Any) -> bool:
    """True for a static map with no time (same inputs as :func:`is_discrete_time`)."""
    return isinstance(_time_of(obj), StaticMap)


@dataclass(frozen=True, eq=False)
class Uncertainty:
    """What is known about a disturbance :math:`w` or a measurement noise :math:`v`.

    ``support`` is a set containing every value (worst case, e.g. ``Box(w_lo, w_hi)``);
    ``distribution`` is the law, any object with ``sample(rng, n)``. Either or both may be
    given, so bounded process noise and sub-Gaussian measurement noise are two
    ``Uncertainty`` objects on one system. Design new (core interface spec).
    """

    support: Any = None
    distribution: Any = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); a distribution is given by its class name."""
        s = self.support
        d = self.distribution
        return {
            "type": "uncertainty",
            "support": s.to_dict() if hasattr(s, "to_dict") else None,
            "distribution": None if d is None else type(d).__name__,
        }
