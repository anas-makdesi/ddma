"""Another system at each step: what is known about the steps to come (theory register R-0382).

A heater gets weaker, so the model for 10:40 differs from the one for 10:20. Another car announces
how it will drive in the next three steps, so its possible moves differ from step to step. A
:class:`SystemSchedule` holds one system per step, and one that holds from then on:

.. math:: x_{t+1} = f_t(x_t, u_t, w_t), \\quad w_t \\in W_t, \\qquad f_t = f_\\infty,\\
          W_t = W_\\infty \\ \\text{for } t \\ge T.

:math:`t` is the number of the step in the run, not in a plan. :func:`~ddma.core.check_plan` checks
step :math:`k` of a plan that starts at step :math:`t_0` with the system of step :math:`t_0 + k`.

What is proven with a schedule is true if the real system makes, at every step, only moves that the
system given *for this step* can make. A model for a period, from dated measurements
(:class:`~ddma.core.ChangeLimit`), says so for each date of its period; a promise of another player
says so as long as it is kept.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .timedomain import is_discrete_time, time_scope

__all__ = ["SystemSchedule"]


def _valid_dates(system):
    """The dates for which the model behind ``system`` holds, or None (no end)."""
    for owner in (system, getattr(system, "model", None)):
        g = getattr(owner, "guarantee", None)
        if hasattr(g, "valid_dates"):
            return g.valid_dates()
    return None


def _step_time(system) -> tuple:
    """How long a step takes."""
    s = time_scope(system)
    return s.kind, s.period, repr(s.durations), repr(s.duration_range)


@dataclass(frozen=True, eq=False)
class SystemSchedule:
    """One system per step (module docstring).

    ``steps``: the systems of the steps ``first``, ``first + 1``, ... (discrete time, the same
    states and the same number of inputs; the disturbance, the input set and the state set may
    differ). ``after``: the system of every later step, for ever; None: nothing is known about
    them, so nothing is proven about them. If a limit holds for ever, such as "the heater never
    gives less than 0.5", ``after`` is the system with this limit.

    ``dates``: ``(d, p)``: step :math:`t` starts at the date :math:`d + p\\,t`. It is compared with
    the period of each learned model (its ``valid_dates``): a model that is used outside of its
    period is refused. The dates must be in the unit of the measurements; whole numbers avoid
    rounding.

    >>> import numpy as np
    >>> from ddma.core import Box, LinearSystem
    >>> def room(gain):  # warmer by the heater, colder by 0 to 0.7 through the door
    ...     return LinearSystem([[1.0]], None, Box([-50], [50]), Box(np.zeros(0), np.zeros(0)),
    ...                         c=[gain], E=[[1.0]], disturbance=Box([-0.7], [0]))
    >>> s = SystemSchedule([room(0.9), room(0.89)], after=room(0.5))
    >>> [float(s.at(t).c[0]) for t in range(4)]
    [0.9, 0.89, 0.5, 0.5]
    """

    steps: Sequence = ()
    after: Any = None
    first: int = 0
    dates: tuple = (0.0, 1.0)

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        if int(self.first) != self.first:
            raise ValueError("first must be a whole number")
        object.__setattr__(self, "first", int(self.first))
        d, p = (float(a) for a in self.dates)
        if not (math.isfinite(d) and math.isfinite(p) and p > 0):
            raise ValueError("dates must be (date of step 0, time per step > 0)")
        object.__setattr__(self, "dates", (d, p))
        every = self.systems
        if not every:
            raise ValueError("a schedule needs at least one system")
        a = every[0]
        for s in every:
            if isinstance(s, SystemSchedule) or not is_discrete_time(s):
                raise TypeError("a schedule is made of systems in discrete time")
            if (s.state_space.dim, s.input_space.dim) != (a.state_space.dim, a.input_space.dim):
                raise ValueError("the systems must have the same numbers of states and of inputs")
            if _step_time(s) != _step_time(a):
                raise ValueError("the steps of the systems must take the same time")
        self._note_periods()
        for t in range(self.first, self.end + (self.after is not None)):
            self.at(t)  # raises when the model does not hold at this date

    def _note_periods(self) -> None:
        object.__setattr__(self, "_valid", {id(s): _valid_dates(s) for s in self.systems})

    def __setstate__(self, state) -> None:
        self.__dict__.update(state)
        self._note_periods()  # the systems of a copy have other ids

    @property
    def end(self) -> int:
        """The first step after the listed ones, from which :attr:`after` holds."""
        return self.first + len(self.steps)

    @property
    def systems(self) -> tuple:
        """The different systems, each once, in the order of their first use."""
        return self._from(self.first)

    def date(self, t: int) -> float:
        """The date at which step ``t`` starts."""
        return self.dates[0] + self.dates[1] * t

    def at(self, t: int):
        """The system of step ``t``. Raises ValueError when nothing is known about this step: it
        lies outside of the schedule, or outside of the period of its learned model."""
        if t < self.first:
            raise ValueError(f"the schedule starts at step {self.first}, not at {t}")
        if t < self.end:
            return self._dated(self.steps[t - self.first], t)
        if self.after is None:
            raise ValueError(
                f"nothing is known about step {t}: the schedule ends before step {self.end} and "
                "has no system for later (after=)"
            )
        return self._dated(self.after, t)

    def _dated(self, system, t: int):
        valid = self._valid[id(system)]
        if valid is not None and not valid.contains(self.date(t)):
            raise ValueError(
                f"the model of step {t} holds {valid.describe()}, but this step starts at "
                f"{self.date(t):.12g}"
            )
        return system

    def from_step(self, t: int) -> tuple:
        """The different systems of step ``t`` and all later ones, for ever, each once."""
        if self.after is None:
            self.at(max(t, self.end))  # raises: the later steps are not known
        self.at(t)
        return self._from(t)

    def _from(self, t: int) -> tuple:
        later = [*self.steps[max(t - self.first, 0) :]]
        if self.after is not None:
            later.append(self.after)
        return tuple({id(s): s for s in later}.values())

    @property
    def last_date(self) -> float:
        """The last date for which :attr:`after` holds: infinity, unless it is a learned model
        for a period."""
        if self.after is None:
            return self.date(self.end - 1)
        valid = self._valid[id(self.after)]
        return math.inf if valid is None else valid.last

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "system_schedule",
            "steps": [s.to_dict() for s in self.steps],
            "after": None if self.after is None else self.after.to_dict(),
            "first": self.first,
            "dates": list(self.dates),
        }
