"""Flow through a pipe, as a system whose state is a whole temperature profile.

**Example.** Water flows at 1 m/s through a pipe of 100 m. Every 25 s one of two temperatures is
chosen for the water that enters. With :math:`v` the speed, the temperature :math:`y(t, x)` obeys
the transport equation

.. math:: \\partial_t y + v\\, \\partial_x y = 0, \\qquad y(t, 0) = u_k \\ \\text{ for }
          k\\tau \\le t < (k + 1) \\tau .

Nothing mixes and nothing cools down, so what is at :math:`x` now entered :math:`x / v` ago:
:math:`y(t, x) = y(t - x / v, 0)`. This is the solution along the characteristics that every
textbook gives, and the best known link between such equations and delays
([karafyllis2014relation]). What leaves now entered 100 s ago, so it is the choice from four
periods ago. :func:`~ddma.core.small_system` returns the system of the last four choices, which has
:math:`2^4 = 16` states and the error 0.

**When the travel time is not a whole number of periods.** Let the way to :math:`x` take
:math:`x / v = (n + \\theta) \\tau` with a whole number :math:`n` and :math:`0 \\le \\theta < 1`.
During period :math:`k` the temperature at :math:`x` is

.. math:: u_{k-n-1} \\ \\text{ in the first } \\theta \\tau \\text{ of the period}, \\qquad
          u_{k-n} \\ \\text{ in the rest of it} .

At the sampling instant :math:`k \\tau` it is thus the choice from :math:`N` periods ago with
:math:`N = \\lceil x / (v \\tau) \\rceil` (:attr:`PipeFlow.delays`), always with error 0. A pipe of
110 m needs :math:`N = 5`: the instants show the choice from five periods ago, and 10 s later the
one from four periods ago arrives. Two consequences (R-0391, elementary):

- *One point:* once the pipe has run for :math:`N` periods, a point shows between two instants only
  values that it also has at one of these two instants. A limit that holds at every instant from
  then on holds at every time.
- *Several points together:* this is not true for a goal such as "never both hot", because the
  points change at different moments of the period. What the points show :math:`s` later in the
  period, the points :math:`x - v s` show at the instant. So add those points (:meth:`seen_at`). If
  one of them would lie at the inlet or before it, add the points :math:`x + v (\\tau - s)`
  instead, all of them: they show it at the next instant (describe a longer pipe if needed).

**Whole numbers.** Whether a travel time is a whole number of periods is decided with the numbers
as they are written: 0.3 m at 0.1 m/s are 3 s, although 0.3 / 0.1 is below 3 in floating point. A
number that was computed, such as 3 * 0.1 or 1/3, carries a rounding error, so a travel time within
a relative 1e-12 of a whole number of periods counts as that number. In the same way a point within
1e-12 of the length from the inlet counts as the inlet, which is refused, and the borders of the
pieces of a start profile are read. With whole numbers and :class:`~fractions.Fraction` for length,
points, speed and period nothing is rounded.

When the way takes exactly :math:`N` periods, the new temperature arrives exactly at the sampling
instant and counts as arrived; water that is only a little slower than stated would show the choice
before it.

The class design is new (no published source). Python only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from fractions import Fraction
from math import ceil

import numpy as np

from ..bound.dynamics import PointDynamics
from ..geometry.sets import Box, FiniteSet
from .heat import RodState
from .systems import _SignatureMixin
from .timedomain import DiscreteTime

__all__ = ["PipeFlow", "PipeProfiles"]


#: a travel time this close (relative) to a whole number of periods counts as whole
ROUNDING = Fraction(1, 10**12)


def _exact(v) -> Fraction:
    """The number as it is written: 0.1 is one tenth, not the binary number next to it."""
    return Fraction(v) if isinstance(v, (int, Fraction)) else Fraction(repr(float(v)))


def _room(*given) -> Fraction:
    """The relative rounding error allowed for a number made from ``given``: none without floats."""
    return Fraction(0) if all(isinstance(v, (int, Fraction)) for v in given) else ROUNDING


def _whole(q: Fraction, room: Fraction) -> Fraction:
    """``q``, or the whole number next to it when it is at most ``room`` away."""
    n = round(q)
    return Fraction(n) if n and abs(q - n) <= room else q


@dataclass(frozen=True, eq=False)
class PipeProfiles:
    """The profiles that can be in a pipe ``steps`` periods after a start with any finite
    temperatures, with inputs from ``inputs``; ``steps = 0``: all states."""

    inputs: object
    steps: int = 0

    def contains(self, x) -> bool:
        """Whether ``x`` is a :class:`~ddma.core.RodState` that is at least ``steps`` periods old
        and came about with allowed inputs only."""
        return (
            isinstance(x, RodState)
            and x.steps >= self.steps
            and not any(v for p in x.pushes for v in p)
            and all(bool(np.all(self.inputs.contains([u]))) for u in x.inputs)
        )

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, PipeProfiles)
            and other.steps == self.steps
            and other.inputs == self.inputs
        )

    def __hash__(self) -> int:
        return hash(("PipeProfiles", self.steps))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "pipe_profiles",
            "inputs": self.inputs.to_dict(),
            "steps": int(self.steps),
        }


@dataclass(frozen=True, eq=False)
class PipeFlow(_SignatureMixin):
    """A liquid that flows through a pipe at a constant speed, seen once per period (module
    docstring).

    - ``length`` :math:`L`, ``speed`` :math:`v` and ``period`` :math:`\\tau`, in units that fit
      together (for example m, m/s, s);
    - ``inputs``: the temperatures with which the liquid can enter, a list of values, or a
      :class:`~ddma.core.Box` for a whole interval;
    - ``points``: where the temperature matters, in :math:`(0, L]`; default the outlet.

    A system with point dynamics and no disturbance. A state is a :class:`~ddma.core.RodState`: a
    start profile on equal pieces, inlet first, and the inputs since then. Temperatures are plain
    values, not measured from a middle as for the rod. ``warm_up``: the number of periods that have
    passed at the first state (:func:`~ddma.core.small_system` sets it: its small system knows the
    last inputs, so they must exist)."""

    length: float
    speed: float
    period: float
    inputs: object
    points: tuple | None = None
    warm_up: int = 0
    name: str = "flow through a pipe"
    state_space: object = field(default=None, init=False)
    input_space: object = field(default=None, init=False)
    output_space: object = field(default=None, init=False)
    initial: object = field(default=None, init=False)
    time: object = field(default=None, init=False)
    disturbance: object = field(default=None, init=False)
    measurement_noise: object = field(default=None, init=False)

    #: made from the other fields (:func:`ddma.core.compose` compares those)
    derived_fields = ("state_space", "input_space", "output_space", "initial", "time")

    def __post_init__(self):
        for key in ("length", "speed", "period"):
            v = getattr(self, key)
            if not 0 < float(v) < np.inf:
                raise ValueError(f"{key} must be positive and finite")
            object.__setattr__(self, key, v if isinstance(v, (int, Fraction)) else float(v))
        U = self.inputs
        if not isinstance(U, (Box, FiniteSet)):
            U = FiniteSet(np.ravel(U))
        hull = U.box_hull()
        if hull.dim != 1:
            raise ValueError("the pipe has one input, the temperature of the liquid that enters")
        if not np.all(np.isfinite([hull.lo, hull.hi])):
            raise ValueError("the inputs must be finite")
        object.__setattr__(self, "inputs", U)
        pts = self.points
        pts = (self.length,) if pts is None else (pts,) if np.isscalar(pts) else tuple(pts)
        pts = tuple(x if isinstance(x, (int, Fraction)) else float(x) for x in pts)
        self._check_points(pts)
        object.__setattr__(self, "points", pts)
        if int(self.warm_up) != self.warm_up or self.warm_up < 0:
            raise ValueError("warm_up must be a number of periods")
        object.__setattr__(self, "warm_up", int(self.warm_up))
        n = len(pts)
        for key, value in (
            ("state_space", PipeProfiles(U)),
            ("input_space", U),
            ("output_space", Box(np.full(n, -np.inf), np.full(n, np.inf))),
            ("initial", PipeProfiles(U, self.warm_up)),
            ("time", DiscreteTime(period=float(self.period))),
        ):
            object.__setattr__(self, key, value)

    def _check_points(self, points):
        L = _exact(self.length)
        room = [L * _room(x, self.length) for x in points]
        if not points or not all(e < _exact(x) <= L + e for x, e in zip(points, room)):
            raise ValueError(
                "points must lie in (0, length]; at 0 the temperature is the input itself"
            )

    # -- travel times -------------------------------------------------------------------
    def travel_periods(self, point=None) -> Fraction:
        """The time from the inlet to ``point`` (default: the outlet) in periods,
        :math:`x / (v \\tau)`: 22/5 for 110 m at 1 m/s and 25 s, four periods and 0.4 of one. Exact,
        except that it is a whole number when only a rounding error is missing (module
        docstring)."""
        x = self.length if point is None else point
        self._check_points((x,))
        way = _exact(x) / (_exact(self.speed) * _exact(self.period))
        return _whole(way, way * _room(x, self.speed, self.period))

    @property
    def delays(self) -> tuple:
        """Per point the number :math:`N \\ge 1` of periods: at a sampling instant the point shows
        the input from :math:`N` periods ago, the travel time rounded up."""
        return tuple(ceil(self.travel_periods(x)) for x in self.points)

    # -- states -------------------------------------------------------------------------
    def profile(self, temperatures) -> RodState:
        """The state with these temperatures on equal pieces of the pipe, inlet first (one number:
        the same temperature everywhere)."""
        return RodState(temperatures)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics."""
        return (PointDynamics,)

    def step(self, x: RodState, u, w=None) -> RodState:
        """The profile one period later, when liquid of temperature ``u`` has entered."""
        if w is not None and np.size(w):
            raise ValueError("this pipe has no disturbance")
        u = np.ravel(np.asarray(u, float))
        if u.size != 1 or not np.all(self.input_space.contains(u)):
            raise ValueError(f"{u} is not an input of this pipe")
        return RodState(x.start, (*x.inputs, float(u[0])))

    def output_map(self, x: RodState) -> np.ndarray:
        """:math:`H(x)`: the temperatures at :attr:`points`."""
        return self.profile_at(x, self.points)

    def profile_at(self, x: RodState, points) -> np.ndarray:
        """The temperatures of the state at any ``points`` in :math:`(0, L]`: an input that has
        travelled there, or a piece of the start that has moved on."""
        points = (points,) if np.isscalar(points) else tuple(points)
        out = []
        for z in points:
            periods = self.travel_periods(z)
            if periods <= x.steps:
                out.append(x.inputs[-ceil(periods)])
                continue
            moved = x.steps * _exact(self.speed) * _exact(self.period)
            size = x.start.size / _exact(self.length)  # pieces per length
            room = _exact(z) * size * _room(z, self.length, self.speed, self.period)
            at = _whole((_exact(z) - moved) * size, room)
            out.append(x.start[min(ceil(at), x.start.size) - 1])
        return np.array(out, float)

    def seen_at(self, points) -> PipeFlow:
        """The same pipe with other ``points``."""
        return replace(self, points=points)

    def warmed_up(self, steps: int) -> PipeFlow:
        """The same pipe with ``steps`` periods before the first state."""
        return replace(self, warm_up=steps)

    def pattern_state(self, x: RodState, patterns: int, memory: int) -> np.ndarray:
        """What a small system knows of the state: the last ``memory`` inputs, newest first. A pipe
        has no slow patterns (``patterns`` must be 0)."""
        if patterns:
            raise ValueError("a pipe has no patterns: patterns must be 0")
        if x.steps < memory:
            raise ValueError(f"the state is {x.steps} periods old, the small system needs {memory}")
        return np.array(x.inputs[::-1][:memory], float)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            **self._signature_dict(),
            "length": float(self.length),
            "speed": float(self.speed),
            "period": float(self.period),
            "points": [float(x) for x in self.points],
            "warm_up": self.warm_up,
        }
