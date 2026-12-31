"""Systems that change while they run: dated measurements and one limit on the change.

A measurement of a system that changes is true for the moment it was taken. It still says
something about another moment when we know how much the system can change between the two.
That limit is a :class:`ChangeLimit`, given by the user:

.. math:: |f_i(z, t) - f_i(z, s)| \\le \\rho_i(s, t) = |C_i(t) - C_i(s)|,

for every output :math:`i` and every argument :math:`z = (x, u)`, where :math:`C_i` never
decreases ("how much can have changed until now"). A constant speed :math:`r_i` gives
:math:`\\rho_i(s, t) = r_i |t - s|`; a jump at a known moment adds its size when the moment lies
between the two dates. With the limit 0 the system is a fixed one, and nothing in ddma changes.

Example: a heater warms a room by 1.0 degree per minute at 10:00 and changes by at most 0.01
per minute in every minute. After 30 minutes it still gives at least 1.0 - 30 * 0.01 = 0.7.

The **date** of a transition is the moment at which it starts, in any unit of time as long as all
dates and the limit use the same one. :math:`f(\\cdot, t)` is the map of the step that starts at
:math:`t`. When a jump falls inside a step of a sampled system, the map of that step is neither the
old nor the new one. List the jump at the start of that step and again at the start of the next,
and give each a size that also covers the difference to this mixed step, which can be larger than
the one between the old and the new map. Other steps that can contain the jump need the same.

A model for the period :math:`[t_0, t_1]` holds at every date of it, so it is an ordinary model
that never changes, and every method that takes a model can use it. What is proven with it holds
for steps that start in that period only: :class:`ValidDates`, kept on the guarantee
(:meth:`ddma.core.Guarantee.valid_dates`).

Source: a margin that grows with the age of the measurement, from a known limit on the change, is
published for linear systems with a changing offset (`bujarbaruah2019adaptive`, Assumption 1,
eq. (6) and the sets after it). For models with bounded derivatives: new (R-0248).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ChangeLimit", "ValidDates", "as_dates"]


def as_dates(times, n: int, name: str = "times") -> np.ndarray:
    """``times`` as ``n`` finite dates (one number is used for every row)."""
    t = np.asarray(times, dtype=float)
    t = np.full(n, float(t)) if t.ndim == 0 else t.reshape(-1)
    if t.shape != (n,):
        raise ValueError(f"{name} must have one date per transition ({n}), got {t.size}")
    if not np.all(np.isfinite(t)):
        raise ValueError(f"{name} must be finite")
    return t


def _size(v, name: str):
    """A limit as a read-only number per output (0-d: the same for every output)."""
    a = np.array(v, dtype=float)
    if a.ndim > 1 or not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{name} must be a finite number >= 0, or one per output")
    a.setflags(write=False)
    return a


@dataclass(frozen=True)
class ValidDates:
    """The dates for which a result holds: every step that starts at ``first``, at ``last`` or
    in between. Nothing is said about steps that start earlier or later. For "stay in the safe
    set" this includes the state reached by the last of these steps; a target counts as reached
    only if the run gets there with these steps."""

    first: float
    last: float

    def __post_init__(self):
        a, b = float(self.first), float(self.last)
        if np.isnan(a) or np.isnan(b):
            raise ValueError("dates must be numbers")
        object.__setattr__(self, "first", a)
        object.__setattr__(self, "last", b)

    @property
    def empty(self) -> bool:
        """True when no date is left (results for periods that do not overlap)."""
        return self.first > self.last

    def contains(self, times):
        """Whether each date lies in the period."""
        t = np.asarray(times, dtype=float)
        return (t >= self.first) & (t <= self.last)

    def intersect(self, other: "ValidDates") -> "ValidDates":
        """The dates for which both results hold (:attr:`empty` when there is none)."""
        return ValidDates(max(self.first, other.first), min(self.last, other.last))

    def describe(self) -> str:
        """A few words, e.g. ``"for steps that start from 0 until 30"``."""
        if self.empty:
            return "for no date (the periods of its parts do not overlap)"
        first, last = f"{self.first:.12g}", f"{self.last:.12g}"
        if float(first) < self.first:
            first = repr(self.first)
        if float(last) > self.last:  # never name a date that is not covered
            last = repr(self.last)
        return f"for steps that start from {first} until {last}"

    def steps(self, start=None, every: float = 1.0) -> float:
        """How many steps in a row are covered when the first one starts at ``start`` (default:
        :attr:`first`) and a new one starts ``every`` units of time later (``inf``: no end)."""
        start, every = float(self.first if start is None else start), float(every)
        if not every > 0:
            raise ValueError("every must be positive")
        if not self.contains(start):
            return 0
        if np.isinf(self.last):
            return np.inf
        k = int((self.last - start) // every)
        while start + (k + 1) * every <= self.last:
            k += 1
        while k > 0 and start + k * every > self.last:
            k -= 1
        return k + 1

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"first": self.first, "last": self.last}


class ChangeLimit:
    """How much the system can differ between two dates (module docstring).

    ``rate``: largest change per unit of time, a number or one per output. ``jumps``: pairs
    ``(moment, size)`` of sudden changes at **known** moments; the size is a number or one per
    output. From its moment on the system is the new one: a transition dated exactly at the moment
    belongs to the time after the jump. A sudden change that is not listed breaks the limit.

    The limit must hold for f at every state and input that was measured, and it bounds the map
    of one step, not the speed of a differential equation behind it. It is given, not learned:
    ddma can only find out that it is too small (:class:`ddma.AssumptionMonitor`).
    """

    __slots__ = ("rate", "jumps")

    def __init__(self, rate=0.0, jumps=()):
        rate = _size(rate, "rate")
        out = []
        for moment, size in jumps:
            moment = float(moment)
            if not np.isfinite(moment):
                raise ValueError("the moment of a jump must be finite")
            out.append((moment, _size(size, "the size of a jump")))
        out.sort(key=lambda j: j[0])
        object.__setattr__(self, "rate", rate)
        object.__setattr__(self, "jumps", tuple(out))
        sizes = {a.size for a in (rate, *(s for _, s in out)) if a.ndim}
        if len(sizes) > 1:
            raise ValueError("rate and jumps must have the same number of outputs")

    def __setattr__(self, name, value):
        raise AttributeError("ChangeLimit is immutable")

    def __reduce__(self):
        return ChangeLimit, (self.rate, self.jumps)

    def __eq__(self, other):
        if not isinstance(other, ChangeLimit):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash((self.rate.tobytes(), tuple((t, s.tobytes()) for t, s in self.jumps)))

    def __repr__(self) -> str:
        jumps = f", jumps={[(t, s.tolist()) for t, s in self.jumps]}" if self.jumps else ""
        return f"ChangeLimit({self.rate.tolist()}{jumps})"

    @classmethod
    def of(cls, limit) -> "ChangeLimit | None":
        """``limit`` as a :class:`ChangeLimit` (a number or array is a rate). None for None and
        for the limit 0: the system is then a fixed one."""
        if limit is None:
            return None
        if not isinstance(limit, cls):
            limit = cls(limit)
        return None if limit.is_zero else limit

    @property
    def is_zero(self) -> bool:
        """True when nothing may change."""
        return not np.any(self.rate) and not any(np.any(s) for _, s in self.jumps)

    def allows(self, other) -> bool:
        """Whether every change that ``other`` (a limit or a rate) allows is allowed here too, date
        by date: a rate at least as large, and at the moment of every jump jumps as large."""
        other = ChangeLimit.of(other)
        if other is None:
            return True

        shapes = [
            a.shape for a in (self.rate, other.rate, *(s for _, s in self.jumps + other.jumps))
        ]
        if len({shape for shape in shapes if shape}) > 1:
            raise ValueError("the two limits have different numbers of outputs")

        def total(limit, moment):
            return sum((s for t, s in limit.jumps if t == moment), np.zeros(()))

        return bool(
            np.all(self.rate >= other.rate)
            and all(np.all(total(self, t) >= total(other, t)) for t, _ in other.jumps)
        )

    def outputs(self, m: int) -> None:
        """Raise unless the limit fits ``m`` outputs."""
        for a in (self.rate, *(s for _, s in self.jumps)):
            if a.ndim and a.size != m:
                raise ValueError(f"the limit on the change has {a.size} outputs, expected {m}")

    def between(self, s, t, m: int) -> np.ndarray:
        """:math:`\\rho(s, t)`: the largest possible change between the dates ``s`` and ``t``
        (numbers or arrays (K,)), as an array (K, m)."""
        self.outputs(m)
        s, t = np.broadcast_arrays(np.atleast_1d(np.asarray(s, float)), np.asarray(t, float))
        a, b = np.minimum(s, t)[:, None], np.maximum(s, t)[:, None]
        out = (b - a) * np.broadcast_to(self.rate, (m,))
        for moment, size in self.jumps:
            out = out + ((a < moment) & (moment <= b)) * np.broadcast_to(size, (m,))
        return out

    def over(self, s, dates: ValidDates, m: int) -> np.ndarray:
        """The largest possible change between the date ``s`` of a measurement and *any* date
        of the period ``dates``, as an array (K, m). It is reached at an end of the period,
        because the change that is possible only grows with the distance in time."""
        return np.maximum(self.between(s, dates.first, m), self.between(s, dates.last, m))

    def last_date(self, since: float, room) -> float:
        """The last date at which every output can have changed by less than ``room`` (one
        number per output) since the date ``since``; ``inf`` when that never ends.

        Room 0.1 and at most 0.01 per unit of time: every date before ``since`` + 10. An output
        that cannot change needs no room, and without room the answer is ``since`` itself.

        The answer lies a little earlier than the exact end (by about 1e-12 of the time): a change
        that uses up the room exactly is never counted as smaller because of rounding. Without
        this, jumps of 0.7 and 0.1 would leave something of the room 0.8, because 0.7 + 0.1 < 0.8
        in floating point. Calculate later dates as start + k * step: a clock that adds up many
        small steps can lag by more than this."""
        room, since = np.atleast_1d(np.asarray(room, float)), float(since)
        if not np.isfinite(since):
            raise ValueError("since must be a finite date")
        if room.ndim != 1 or np.any(np.isnan(room)) or np.any(room < 0):
            raise ValueError("room must hold one number >= 0 per output")
        # more than the rounding below, which grows with the number of jumps added up
        room = room * (1 - 1e-12 - (len(self.jumps) + 8) * 2.0**-52)
        m = room.size
        self.outputs(m)
        rate = np.broadcast_to(self.rate, (m,))
        sizes = [(t, np.broadcast_to(s, (m,))) for t, s in self.jumps if t > since]
        end = np.inf  # first date at which some output may have used up its room
        for i in range(m):
            used = 0.0
            for moment, size in [*((t, s[i]) for t, s in sizes), (np.inf, 0.0)]:
                if rate[i] > 0:
                    empty = since + (room[i] - used) / rate[i]
                    if empty <= moment:
                        end = min(end, empty)
                        break
                used += size
                if size > 0 and used + rate[i] * (moment - since) >= room[i]:
                    end = min(end, moment)
                    break
        if end == np.inf:
            return end

        def fits(t):
            change = self.between(since, t, m)[0]
            dates = 2 * rate * np.spacing(max(abs(t), abs(since)))  # the dates are rounded too
            return bool(np.all((change + dates < room) | (change + dates == 0)))

        back = np.spacing(max(abs(end), abs(since)))
        # 3 * 0.3 < 0.9: a step counted from ``since`` must not land before a jump at 0.9
        t = max(end - 1e-12 * (end - since) - 4 * back, since)
        while t > since and not fits(t):  # rounding
            t, back = max(end - back, since), 2 * back
        return float(t)

    def clock(self, t, origin: float, m: int) -> np.ndarray:
        """:math:`C(t) - C(\\text{origin})` with its sign, as an array (K, m): two dates differ by
        at most the difference of their clocks. Counted from ``origin`` so that large dates (for
        example seconds since 1970) lose no digits."""
        t = np.atleast_1d(np.asarray(t, float))
        return np.where(t >= origin, 1.0, -1.0)[:, None] * self.between(origin, t, m)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "change_limit",
            "rate": self.rate.tolist(),
            "jumps": [[t, s.tolist()] for t, s in self.jumps],
        }

    def describe(self) -> str:
        """In words, e.g. ``"at most 0.01 per unit of time"``."""
        parts = [f"at most {self.rate.tolist()} per unit of time"] if np.any(self.rate) else []
        parts += [f"at most {s.tolist()} at {t:.12g}" for t, s in self.jumps if np.any(s)]
        return " and ".join(parts) if parts else "no change"
