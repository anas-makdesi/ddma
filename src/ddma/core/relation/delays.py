r"""Distances that forgive small delays: outputs that carry the clock (core part 11b).

A model says that the gate of a level crossing is closed at 5.0 s, the real gate is closed at
5.1 s. At 5.05 s the two outputs differ as much as they can, although the real system does the
same thing, a little late. So the two systems are compared move by move instead, and the time of
each move is part of what is compared.

**The clock in the output.** :class:`Clocked` adds a clock to a system:

.. math:: (t, x) \xrightarrow{u} (t + d, x') \iff x \xrightarrow{u} x' \text{ and the move
   takes the time } d, \qquad H(t, x) = (t, H(x)),

with :math:`t = 0` at the start. Two states match (:class:`TimedOutputs`) when

.. math:: \rho(y_c, y_a) \le \varepsilon \quad\text{and}\quad -e \le t_c - t_a \le l,

where :math:`e` is the most the real system may be early and :math:`l` the most it may be late
(:class:`TimeTolerance`). Both limits are against the clock, not per move: ten moves of 1.0 s
answered by moves of 1.1 s end 1.0 s apart, so closeness of single moves is not enough. The
relation is then the ordinary (alternating) simulation relation (Tabuada 2009, Def. 9.2, 9.6) with
this output condition, which is not a distance when :math:`e \ne l`; controllers refine as for
every such relation (R-0236).

**The model need not store its clock.** When every move of the model takes the same time
:math:`P`, its clock after :math:`k` moves is :math:`kP`. Solve on the model without the clock
(:attr:`Clocked.base`) and count moves (:meth:`ddma.core.TimedFormula.in_moves`).

**Nearest published work.** Relations between timed systems that carry the lead or lag along
([henzinger2005quantifying]) and simulation with one tolerance for outputs and one for time
([quesel2011crossing], Def. 7 and 9, for runs of hybrid systems, without control). Separate limits
for early and late, for control, are put together here.

**Room left.** :class:`TimeTolerance` is one family of allowed time shifts. Families that depend
on the elapsed time or let events change their order are further classes with the same
``allows``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from ..geometry.products import product
from ..geometry.sets import IndexSet
from ..system.timedomain import DiscreteTime, EventTime
from .metrics import ErrorRange, _value, value_exact, value_to_dict

__all__ = ["Clocked", "TimeTolerance", "TimedError", "TimedOutputs", "with_clock"]


def _exact(t) -> Fraction:
    """The number as it is written: 0.1 is one tenth, not the binary number next to it."""
    return Fraction(repr(float(t)))


def _sum(*terms, toward: float | None = None) -> float:
    """The sum of the numbers as they are written, infinite if one of them is. A sum with more
    digits than a float holds is rounded to the nearest, or to the side of ``toward``."""
    if any(math.isinf(t) for t in terms):
        return math.fsum(terms)
    exact = sum(map(_exact, terms))
    out = float(exact)
    if toward is not None and (_exact(out) < exact if toward > 0 else _exact(out) > exact):
        out = math.nextafter(out, toward)
    return out


_UP, _DOWN = math.inf, -math.inf


@dataclass(frozen=True)
class TimeTolerance:
    """How far the clock of the real system may be from the clock of the model at the same move:
    at most ``early`` before it and at most ``late`` after it,
    :math:`-e \\le t_c - t_a \\le l`. A gate that is often late but never early has
    ``TimeTolerance(late=0.3)``."""

    early: float = 0.0
    late: float = 0.0

    def __post_init__(self):
        for name in ("early", "late"):
            v = float(getattr(self, name))
            if not 0 <= v < math.inf:
                raise ValueError(f"{name} must be a finite time, zero or more")
            object.__setattr__(self, name, v)

    @property
    def exact(self) -> bool:
        """True when both clocks must be equal."""
        return self.early == 0 and self.late == 0

    @property
    def width(self) -> float:
        """:math:`e + l`: the most by which the time between two moves can differ."""
        return _sum(self.early, self.late, toward=_UP)

    def allows(self, t_concrete, t_abstract) -> bool:
        """Whether the two clock readings are close enough (compared as decimal numbers, so
        5.3 is within 0.3 of 5.0)."""
        d = _exact(t_concrete) - _exact(t_abstract)
        return -_exact(self.early) <= d <= _exact(self.late)

    def then(self, other: TimeTolerance) -> TimeTolerance:
        """The tolerance of two steps in a chain: early adds to early, late to late."""
        return TimeTolerance(
            _sum(self.early, other.early, toward=_UP), _sum(self.late, other.late, toward=_UP)
        )

    def gap_before(self, other: TimeTolerance) -> float:
        """The gap a model needs between an event of a part with this tolerance and a later event
        of a part with its own clock and the tolerance ``other``, so that the real events keep
        their order: this part's ``late`` plus the other's ``early`` (R-0238, new). A car that
        may leave a crossing 0.2 s late and one that is never early need 0.2 s in the model. With
        exactly this gap both events can fall on the same instant; if that counts as a conflict,
        the gap has to be larger."""
        return _sum(self.late, other.early, toward=_UP)

    def describe(self) -> str:
        """In words."""
        return f"at most {self.early:.15g} early and {self.late:.15g} late"

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "time_tolerance", "early": self.early, "late": self.late}


@dataclass(frozen=True, eq=False)
class TimedError:
    """A precision with a part for the outputs (``value``: a number, a vector or an
    :class:`~ddma.core.ErrorRange`) and a part for the time (``time``: a
    :class:`TimeTolerance`). Goes with the output match :class:`TimedOutputs`."""

    value: Any = 0.0
    time: TimeTolerance = field(default_factory=TimeTolerance)

    def __post_init__(self):
        object.__setattr__(self, "value", _value(self.value))
        if not isinstance(self.time, TimeTolerance):
            raise TypeError("time must be a TimeTolerance")

    @property
    def exact(self) -> bool:
        """True when outputs and clocks must be equal."""
        return value_exact(self.value) and self.time.exact

    def __eq__(self, other) -> bool:
        if not isinstance(other, TimedError) or other.time != self.time:
            return False
        a, b = self.value, other.value
        if isinstance(a, ErrorRange) or isinstance(b, ErrorRange):
            return a == b if type(a) is type(b) else False
        return np.array_equal(a, b)

    def __hash__(self) -> int:
        return hash(("TimedError", self.time))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "timed_error", "value": value_to_dict(self.value),
                "time": self.time.to_dict()}  # fmt: skip


@dataclass(frozen=True)
class TimedOutputs:
    """Output match of two systems with a clock (:func:`with_clock`), whose outputs are pairs
    :math:`(t, y)`: ``inner`` (:class:`~ddma.core.Equal`, :class:`~ddma.core.Distance`,
    :class:`~ddma.core.Deviation`) matches :math:`y_c, y_a`, and the clocks are as close as the
    precision (a :class:`TimedError`) allows."""

    inner: Any
    name: str = field(default="timed_outputs", init=False)

    def __post_init__(self):
        if not callable(getattr(self.inner, "matches", None)):
            raise TypeError("inner must be an output match")
        if getattr(self.inner, "name", "") in ("timed_outputs", "at_step"):
            raise ValueError("one clock is enough, and it does not go with a step counter")

    def matches(self, y_concrete, y_abstract, precision=None) -> bool:
        """True when the clocks and the outputs are close enough."""
        eps = TimedError() if precision is None else precision.epsilon
        if not isinstance(eps, TimedError):
            raise ValueError("timed outputs need a TimedError precision")
        (tc, yc), (ta, ya) = y_concrete, y_abstract
        inner = type(precision)(eps.value) if precision is not None else None
        return eps.time.allows(tc, ta) and bool(self.inner.matches(yc, ya, inner))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "output_match", "name": self.name, "inner": self.inner.to_dict()}


@dataclass(frozen=True)
class _ClockTimes:
    """The readings of a clock, :math:`t \\ge 0`: single numbers, not vectors, so that a state
    ``(t, x)`` stays a pair in the product with any state set."""

    def contains(self, t):
        """Membership of a number (a boolean, or one per entry of an array)."""
        a = np.asarray(t)
        ok = (a >= 0) & np.isfinite(a) if a.dtype.kind in "fiu" else False
        return bool(ok) if np.ndim(ok) == 0 else ok

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "clock_times"}


_CLOCK = _ClockTimes()


@dataclass(frozen=True, eq=False)
class Clocked:
    """``base`` with a clock that starts at 0 (see the module docstring).

    ``duration``: how long a move takes, a positive number, or a function ``d(x, u, w)`` for
    moves of different length (a delay can be part of the disturbance ``w``). States and outputs
    are pairs ``(t, x)`` and ``(t, y)``; everything else is that of ``base``. The clock adds the
    durations as decimal numbers, so ten moves of 0.1 end at 1.0."""

    base: Any
    duration: Any
    state_space: Any = field(init=False)
    input_space: Any = field(init=False)
    output_space: Any = field(init=False)
    initial: Any = field(init=False)
    time: Any = field(init=False)
    disturbance: Any = field(init=False)
    measurement_noise: Any = field(init=False)
    noise: Any = field(init=False)
    name: str = field(init=False)

    def __post_init__(self):
        b, d = self.base, self.duration
        for a in ("state_space", "input_space", "time"):
            if not hasattr(b, a):
                raise TypeError(f"base must be a system record (it has no {a})")
        if not isinstance(b.time, DiscreteTime):
            raise ValueError("a clock counts the time of moves: base must be in discrete time")
        known = b.time.period
        if not callable(d):
            d = float(d)
            if not 0 < d < math.inf:
                raise ValueError("duration must be a positive finite time")
            if b.time.durations is not None or isinstance(b.time, EventTime):
                raise ValueError("base has moves of different length: give duration(x, u, w)")
        if known is not None and known != d:
            raise ValueError(f"base takes one move per period {known:g}, not another duration")
        put = object.__setattr__
        put(self, "duration", d)
        out = getattr(b, "output_space", None)
        init = getattr(b, "initial", None)
        put(self, "state_space", product(_CLOCK, b.state_space, names=("t", "x")))
        put(self, "input_space", b.input_space)
        put(self, "output_space",
            product(_CLOCK, b.state_space if out is None else out, names=("t", "y")))  # fmt: skip
        put(self, "initial",
            product(IndexSet(1), b.state_space if init is None else init,
                    names=("t", "x")))  # fmt: skip
        put(self, "time", b.time if callable(d) else DiscreteTime(d, b.time.sampled_from))
        for a in ("disturbance", "measurement_noise", "noise"):
            put(self, a, getattr(b, a, None))
        put(self, "name", f"{getattr(b, 'name', type(b).__name__)} with a clock")

    @property
    def period(self) -> float | None:
        """The length of every move, None when moves differ."""
        return None if callable(self.duration) else self.duration

    def output(self, z):
        """:math:`H(t, x) = (t, H(x))`."""
        t, x = z
        return float(t), self.base.output(x)

    def step(self, z, u, w=None):
        """:math:`(t, x) \\mapsto (t + d, F(x, u, w))`; needs a ``base`` with a point step."""
        t, x = z
        f = getattr(self.base, "step", None)
        if f is None:
            raise ValueError(f"{type(self.base).__name__} has no point step")
        d = float(self.duration(x, u, w)) if callable(self.duration) else self.duration
        if not 0 < d < math.inf:
            raise ValueError("a move must take a positive finite time")
        return _sum(t, d), np.asarray(f(x, u, w) if w is not None else f(x, u))

    def capabilities(self) -> tuple:
        """None declared: the point step is offered only through :meth:`step`."""
        return ()

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "system",
            "class": "Clocked",
            "name": self.name,
            "period": self.period,
            "base": self.base.to_dict() if hasattr(self.base, "to_dict") else None,
        }


def with_clock(system, duration: float | Callable | None = None) -> Clocked:
    """``system`` with a clock (:class:`Clocked`). ``duration``: the time of a move, or a
    function ``d(x, u, w)``; default the sampling period of the system."""
    if duration is None:
        duration = getattr(getattr(system, "time", None), "period", None)
        if duration is None:
            raise ValueError("the system has no known period: give the duration of a move")
    return Clocked(system, duration)
