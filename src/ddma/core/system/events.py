"""Steps whose length the system decides (core part 11a): a condition on the state ends a step.

**The system.** A continuous-time system :math:`\\dot x = f(x, u, w)`. The controller sees the
state only at instants :math:`t_0 < t_1 < \\dots` and holds its input :math:`u_k` in between.
The next instant is not on a clock: it comes when a condition :math:`C` on the current state
:math:`x(t)`, the state :math:`x(t_k)` seen last and the input holds,

.. math:: t_{k+1} = \\min \\{ t \\ge t_k + \\tau_{\\min} : C(x(t), x(t_k), u_k) \\}
          \\quad \\text{or } t_k + \\tau_{\\max} \\text{ when that comes first}

(event-triggered sampling: `tabuada2007event`; `sharifikolarijani2018formal`, (5), for a linear
loop with a given feedback; `ding2023synthesis`, (15), Def. 5, for a controller that is still to
be found). :class:`EventRule` holds the condition (a :class:`StepTrigger`), the shortest wait
:math:`\\tau_{\\min} > 0`, which keeps time running, and the longest one :math:`\\tau_{\\max}`.
With ``every`` the condition is looked at only at :math:`\\tau_{\\min} + j h`
(periodic checks, `gleizer2021computing`). :func:`event_system` is the resulting discrete-time
system; its time domain is an :class:`~ddma.core.EventTime`.

**Finite models.** For a cell :math:`X_q` and an input :math:`p` the length of the step is not one
number but an interval :math:`[\\underline\\tau(q, p), \\overline\\tau(q, p)]` (as in
`sharifikolarijani2018formal`, Sec. III-B, for the regions of a linear loop), and the successors
are the cells that meet the states reached at the possible instants. :func:`event_steps` computes
both from bounds on the flow. It cuts the time into pieces and asks of each piece whether the
condition *can* hold somewhere in it and whether it *must* hold everywhere in it (new, reviewed:
R-0275; the sources treat special cases and have no shortest and no longest wait).
:func:`ddma.methods.event_steps.build_event_abstraction` makes the grid abstraction.

**Bounds on the flow** come from any object with ``tube_between`` and ``assumptions``
(:class:`~ddma.core.RateFlow`, :class:`~ddma.core.OracleFlow` with ``between``), or from
:class:`OracleTubes`, which makes one out of any successor oracle of ddma and a bound on the
speed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from ..finite_model.hybrid_finite import _clip, _inside, _meets
from ..geometry.sets import Box, EmptySet, UnionSet, boxes_inside, unwiden, widen
from ..guarantee.guarantees import Assumption, Citation
from ..guarantee.intersample import speed_margin
from .timedomain import EventTime, SampledFrom

__all__ = [
    "AnyMoment",
    "ChangeTrigger",
    "EventRule",
    "EventSteps",
    "OracleTubes",
    "RelativeErrorTrigger",
    "SetTrigger",
    "StepTrigger",
    "StepView",
    "event_steps",
    "event_system",
]

#: theory-register ID of the finite model of steps that end at an event
EVENT_RESULT = "R-0275"
#: where steps that a condition on the state ends, and their intervals of durations, come from
EVENT_SOURCES = (
    Citation(
        "sharifikolarijani2018formal",
        "Sec. III-B, Thms. 1 and 2 (an interval of waiting times per region), Sec. III-C, (24) "
        "(successors from the states reached in it), for a linear loop with a given feedback",
    ),
    Citation(
        "ding2023synthesis",
        "Defs. 5 and 6, Thm. 1 (steps that end at an event, controller to be found, one model)",
    ),
)
#: rounding allowance of the tests below, relative to the numbers compared
_EPS = 8 * 2.0**-52


# -- conditions --------------------------------------------------------------------------
class StepView(NamedTuple):
    """What a trigger sees of a set of runs over a piece of time (arrays (k, n)).

    ``lo, hi``: boxes that hold the states in the piece; ``start_lo, start_hi``: the boxes the
    runs started in (the state seen last); ``moved_lo, moved_hi``: boxes that hold
    :math:`x(t) - x(t_k)`; ``u``: the input point. ``fresh``: True when the condition is known
    to have been false just before, so that at the event it has only just become true."""

    lo: np.ndarray
    hi: np.ndarray
    start_lo: np.ndarray
    start_hi: np.ndarray
    moved_lo: np.ndarray
    moved_hi: np.ndarray
    u: np.ndarray
    fresh: bool = False


@runtime_checkable
class StepTrigger(Protocol):
    """A condition on the state that ends a step. It must be closed: where it holds at times
    that converge, it holds at the limit (so that there is a first time).

    Optional method ``before(view) -> (lo, hi)``: smaller boxes that still hold every state of
    the view up to and including the moment at which the condition first holds, for runs in
    which that is not the view's first moment. Without it the whole view is used for ``avoid``
    and ``stay_in``, which is right but looser."""

    def holds(self, x, start, u) -> np.ndarray:
        """Per row: whether the condition holds at the states ``x`` (k, n) when the state seen
        last was ``start`` (k, n) and the input is ``u`` (k, m)."""
        ...

    def where(self, view: StepView) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(lo, hi, ok)``, shapes (M, k, n), (M, k, n) and (M, k): boxes that together hold
        every state of the view at which the condition can hold; ``ok`` False: no such state
        in this box."""
        ...

    def always(self, view: StepView) -> np.ndarray:
        """Per row: True only when the condition holds at every state of the view."""
        ...

    def describe(self) -> str:
        """The condition in words."""
        ...


def _down(a, *others):
    big = np.abs(a) + sum(np.abs(b) for b in others)
    return a - _EPS * np.where(np.isfinite(big), big, 0.0)


def _up(a, *others):
    return -_down(-np.asarray(a), *others)


def _same_set(S, T) -> bool:
    if S is T:
        return True
    if isinstance(S, UnionSet) and isinstance(T, UnionSet):
        return len(S.members) == len(T.members) and all(map(_same_set, S.members, T.members))
    if isinstance(S, Box) and isinstance(T, Box):
        return np.array_equal(S.lo, T.lo) and np.array_equal(S.hi, T.hi)
    return False


class SetTrigger:
    """The step ends when the state is in the closed set ``S`` (a :class:`~ddma.core.Box`,
    whose sides may be infinite, any set with ``contains`` and ``meets_boxes``, or a
    :class:`~ddma.core.UnionSet` of them). "The level reaches 6 or falls to 1" is a union of
    two boxes with infinite sides."""

    def __init__(self, S):
        if not callable(getattr(S, "contains", None)):
            raise TypeError("SetTrigger needs a set (with contains)")
        self.set = S
        self._members = tuple(S.members) if isinstance(S, UnionSet) else (S,)

    def __eq__(self, other):
        return type(other) is type(self) and _same_set(self.set, other.set)

    __hash__ = None

    def holds(self, x, start, u) -> np.ndarray:
        """See :meth:`StepTrigger.holds`."""
        return np.asarray(self.set.contains(np.atleast_2d(x)), bool).reshape(-1)

    def where(self, view: StepView):
        """The parts of the states in each member; for a fresh event and a box, the part on
        each of its finite faces (a state that has just entered a closed box is on one)."""
        shut = np.zeros(view.lo.shape, bool)
        out = []
        for S in self._members:
            ok = _meets(view.lo, view.hi, shut, S)
            lo, hi, _ = _clip(view.lo, view.hi, shut, S)
            if not (view.fresh and hasattr(S, "lo") and hasattr(S, "hi")):
                out.append((lo, hi, ok))
                continue
            for face in (np.asarray(S.lo, float), np.asarray(S.hi, float)):
                for j in np.flatnonzero(np.isfinite(face)):
                    a, b = lo.copy(), hi.copy()
                    on = ok & (view.lo[:, j] <= face[j]) & (face[j] <= view.hi[:, j])
                    a[:, j] = b[:, j] = face[j]
                    out.append((a, b, on))
        if not out:  # the whole space: never fresh, but the shapes must fit
            return view.lo[None], view.hi[None], np.zeros((1, len(view.lo)), bool)
        return tuple(np.stack(c) for c in zip(*out))

    def always(self, view: StepView) -> np.ndarray:
        """See :meth:`StepTrigger.always`."""
        return _inside(view.lo, view.hi, self.set)

    def before(self, view: StepView) -> tuple[np.ndarray, np.ndarray]:
        """The view without the inner part of the boxes of the set, where one side can be cut
        off: the view lies in the box in every other coordinate."""
        lo, hi = view.lo.copy(), view.hi.copy()
        for S in self._members:
            if not (hasattr(S, "lo") and hasattr(S, "hi")):
                continue
            for j in range(lo.shape[1]):
                fits = (lo >= S.lo) & (hi <= S.hi)
                fits[:, j] = True
                fits = fits.all(axis=1)
                top = fits & (hi[:, j] <= S.hi[j]) & (lo[:, j] <= S.lo[j])
                low = fits & (lo[:, j] >= S.lo[j]) & (hi[:, j] >= S.hi[j])
                hi[top, j] = np.minimum(hi[top, j], S.lo[j])
                lo[low & ~top, j] = np.maximum(lo[low & ~top, j], S.hi[j])
        return lo, hi

    def describe(self) -> str:
        """The condition in words."""
        return f"the state is in {self.set!r}"


class ChangeTrigger:
    """The step ends when some coordinate has changed by its threshold since it was seen last:
    :math:`|x_j(t) - x_j(t_k)| \\ge \\delta_j` for some :math:`j` ("send a reading when it has
    changed by 0.5"; `ding2023synthesis`, (15), for one coordinate).

    ``threshold``: one positive number per coordinate, ``inf`` for coordinates that do not
    count, or a function of the input point that returns them (a controller may then choose the
    threshold as part of its input, as in the source)."""

    def __init__(self, threshold):
        self.threshold = threshold
        if not callable(threshold):
            self._delta(None, None)

    def __eq__(self, other):
        if type(other) is not type(self):
            return False
        if callable(self.threshold) or callable(other.threshold):
            return self.threshold is other.threshold
        return np.array_equal(self._delta(None, None), other._delta(None, None))

    __hash__ = None

    def _delta(self, u, n):
        d = self.threshold(u) if callable(self.threshold) else self.threshold
        d = np.asarray(d, float).reshape(-1)
        if n is not None and d.size == 1:
            d = np.repeat(d, n)
        if n is not None and d.size != n:
            raise ValueError(f"{d.size} thresholds for {n} coordinates")
        if np.any(np.isnan(d)) or np.any(d <= 0):
            raise ValueError("thresholds must be positive")
        return d

    def holds(self, x, start, u) -> np.ndarray:
        """See :meth:`StepTrigger.holds`."""
        x, start = np.atleast_2d(x), np.atleast_2d(start)
        n = x.shape[1]
        if callable(self.threshold):
            d = np.stack([self._delta(row, n) for row in np.atleast_2d(u)])
        else:
            d = self._delta(None, n)[None]
        return np.any(np.abs(x - start) >= d, axis=1)

    def where(self, view: StepView):
        """One box per coordinate and direction. For a fresh event the coordinate has changed
        by exactly its threshold and no other one by more."""
        d = self._delta(view.u, view.lo.shape[1])
        lo, hi = self.before(view) if view.fresh else (view.lo, view.hi)
        out = []
        for j in np.flatnonzero(np.isfinite(d)):
            up_lo, up_hi = lo.copy(), hi.copy()
            up_lo[:, j] = np.maximum(
                lo[:, j], _down(view.start_lo[:, j] + d[j], view.start_lo[:, j], d[j])
            )
            out.append((up_lo, up_hi, view.moved_hi[:, j] >= d[j] * (1 - _EPS)))
            dn_lo, dn_hi = lo.copy(), hi.copy()
            dn_hi[:, j] = np.minimum(
                hi[:, j], _up(view.start_hi[:, j] - d[j], view.start_hi[:, j], d[j])
            )
            out.append((dn_lo, dn_hi, view.moved_lo[:, j] <= -d[j] * (1 - _EPS)))
        if not out:
            return view.lo[None], view.hi[None], np.zeros((1, len(view.lo)), bool)
        a, b, ok = (np.stack(c) for c in zip(*out))
        ok = ok & np.all(a <= b, axis=2)
        return a, np.maximum(a, b), ok

    def before(self, view: StepView) -> tuple[np.ndarray, np.ndarray]:
        """The part within one threshold of where the runs started."""
        d = self._delta(view.u, view.lo.shape[1])
        lo = np.maximum(view.lo, _down(view.start_lo - d, view.start_lo, d))
        hi = np.minimum(view.hi, _up(view.start_hi + d, view.start_hi, d))
        return np.minimum(lo, hi), np.maximum(lo, hi)

    def always(self, view: StepView) -> np.ndarray:
        """See :meth:`StepTrigger.always`."""
        d = self._delta(view.u, view.lo.shape[1]) * (1 + _EPS)
        return np.any((view.moved_lo >= d) | (view.moved_hi <= -d), axis=1)

    def describe(self) -> str:
        """The condition in words."""
        if callable(self.threshold):
            return "a coordinate has changed by its threshold, which depends on the input"
        d = ", ".join(repr(float(v)) for v in self._delta(None, None))
        return f"a coordinate has changed by its threshold ({d})"


class RelativeErrorTrigger:
    """The step ends when the state has moved far compared with its size:
    :math:`|x(t_k) - x(t)|^2 \\ge \\alpha |x(t)|^2` in the Euclidean norm
    (`tabuada2007event`; `sharifikolarijani2018formal`, (5)), :math:`\\alpha > 0`."""

    def __init__(self, alpha: float):
        self.alpha = float(alpha)
        if not 0 < self.alpha < np.inf:
            raise ValueError("alpha must be positive")

    def __eq__(self, other):
        return type(other) is type(self) and self.alpha == other.alpha

    def __hash__(self):
        return hash((type(self), self.alpha))

    def holds(self, x, start, u) -> np.ndarray:
        """See :meth:`StepTrigger.holds`."""
        x, start = np.atleast_2d(x), np.atleast_2d(start)
        return np.sum((start - x) ** 2, axis=1) >= self.alpha * np.sum(x**2, axis=1)

    @staticmethod
    def _squares(lo, hi):
        """Smallest and largest squared length over the boxes, rounded outward."""
        near = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
        far = np.maximum(np.abs(lo), np.abs(hi))
        slack = (lo.shape[1] + 4) * _EPS
        return np.sum(near**2, axis=1) * (1 - slack), np.sum(far**2, axis=1) * (1 + slack)

    def where(self, view: StepView):
        """The whole view where the condition can hold."""
        ok = self._squares(view.moved_lo, view.moved_hi)[1] >= (
            self.alpha * self._squares(view.lo, view.hi)[0]
        )
        return view.lo[None], view.hi[None], ok[None]

    def always(self, view: StepView) -> np.ndarray:
        """See :meth:`StepTrigger.always`."""
        moved = self._squares(view.moved_lo, view.moved_hi)[0]
        return moved >= self.alpha * self._squares(view.lo, view.hi)[1]

    def describe(self) -> str:
        """The condition in words."""
        return f"|x(t_k) - x|^2 >= {self.alpha!r} |x|^2"


class AnyMoment:
    """Nothing is known about when the step ends, only that it lasts between the shortest and
    the longest wait (a jittery clock, a condition nobody told us). A guarantee then holds
    whatever the reason is. Runs cannot be simulated: the condition is not given."""

    def __eq__(self, other):
        return type(other) is type(self)

    def __hash__(self):
        return hash(type(self))

    def holds(self, x, start, u) -> np.ndarray:
        """Raises ``TypeError``: the condition is not known."""
        raise TypeError("AnyMoment does not say when a step ends, so it cannot be simulated")

    def where(self, view: StepView):
        """The whole view."""
        return view.lo[None], view.hi[None], np.ones((1, len(view.lo)), bool)

    def always(self, view: StepView) -> np.ndarray:
        """Never known to hold."""
        return np.zeros(len(view.lo), bool)

    def describe(self) -> str:
        """The condition in words."""
        return "unknown: the step may end at any moment"


@dataclass(frozen=True)
class EventRule:
    """When a step ends (module docstring).

    - ``trigger``: the condition, a :class:`StepTrigger`;
    - ``shortest`` :math:`\\tau_{\\min} > 0`: the condition is first looked at then;
    - ``longest`` :math:`\\tau_{\\max}`: the step ends then at the latest;
    - ``every``: None (the condition is watched all the time) or the time between two checks;
      ``longest - shortest`` must then be a multiple of it.
    """

    trigger: Any
    shortest: float
    longest: float
    every: float | None = None

    def __post_init__(self):
        if not isinstance(self.trigger, StepTrigger):
            raise TypeError("trigger must be a StepTrigger (holds, where, always, describe)")
        t = self.time()  # checks the numbers
        for k in ("shortest", "longest", "every"):
            object.__setattr__(self, k, getattr(t, k))
        if self.every is not None:
            m = (self.longest - self.shortest) / self.every
            if abs(m - round(m)) > 1e-9 * max(m, 1.0):
                raise ValueError("longest - shortest must be a multiple of every")

    def time(self, sampled_from: SampledFrom | None = None) -> EventTime:
        """The :class:`~ddma.core.EventTime` of a system with this rule."""
        return EventTime(
            sampled_from=sampled_from,
            shortest=self.shortest,
            longest=self.longest,
            every=self.every,
            condition=self.trigger.describe(),
        )

    def checks(self) -> np.ndarray:
        """The times of the checks (periodic checks only)."""
        if self.every is None:
            raise ValueError("the condition is watched all the time")
        m = int(round((self.longest - self.shortest) / self.every))
        t = self.shortest + self.every * np.arange(m + 1)
        t[-1] = self.longest
        return t

    def describe(self) -> str:
        """One sentence."""
        look = "watched all the time" if self.every is None else f"checked every {self.every:g}"
        return (
            f"a step ends when {self.trigger.describe()} ({look}), after {self.shortest:g} at "
            f"the earliest and {self.longest:g} at the latest"
        )

    def assumption(self) -> Assumption:
        """That the real system ends its steps by this rule, without a delay."""
        return Assumption(
            "event_rule",
            self.describe() + "; the state is seen and the input changed at that moment",
            origin="given",
            parameters={k: v for k, v in self.time().to_dict().items() if k != "type"},
        )


# -- the concrete system -----------------------------------------------------------------
class _EventStep:
    """The step of :func:`event_system` (picklable when its parts are)."""

    def __init__(self, system, rule, flow, resolution):
        self.system, self.rule, self.flow = system, rule, flow
        self.resolution = int(resolution)

    def _move(self, x, u, w, dt):
        from .statespace import rk4_step

        if self.flow is not None:
            if np.ndim(dt) == 0:
                return np.asarray(self.flow(x, u, dt, w), float).reshape(x.shape)
            each = [self.flow(x[[k]], u[[k]], t, w[[k]]) for k, t in enumerate(dt)]
            return np.concatenate([np.asarray(y, float).reshape(1, -1) for y in each])
        f, h = self.system.vector_field, np.broadcast_to(dt, (len(x),))[:, None]
        # one unit of the time s = t / h, so that every row may have its own h
        return rk4_step(lambda a, b, c: h * np.asarray(f(a, b, c), float), x, u, w, 1.0, 2)

    def run(self, x, u, w=None):
        """``(x_next, duration)`` for rows of states, inputs and disturbances."""
        rule, res = self.rule, self.resolution
        start = np.atleast_2d(np.asarray(x, float))
        u = np.atleast_2d(np.asarray(u, float))
        w = np.zeros((len(start), self.system.n_w or 0)) if w is None else np.atleast_2d(w)
        if rule.every is None:
            times = np.linspace(rule.shortest, rule.longest, res + 1)
            times = times[: 1 if rule.longest == rule.shortest else None]
        else:
            times = rule.checks()
        fine = (rule.longest - rule.shortest) / res
        now, n0 = start.copy(), res
        if fine > 0:
            n0 = min(res, max(1, int(np.ceil(rule.shortest / fine))))
        for _ in range(n0):
            now = self._move(now, u, w, rule.shortest / n0)
        out, dur = now.copy(), np.full(len(start), rule.shortest)
        live = ~rule.trigger.holds(now, start, u)
        for a, b in zip(times[:-1], times[1:]):
            i = np.flatnonzero(live)
            if not i.size:
                break
            parts = 1
            if rule.every is not None and fine > 0:
                parts = max(1, int(np.ceil((b - a) / fine)))
            nxt = now[i]
            for _ in range(parts):
                nxt = self._move(nxt, u[i], w[i], (b - a) / parts)
            hit = rule.trigger.holds(nxt, start[i], u[i])
            end, t = nxt.copy(), np.full(i.size, b)
            if rule.every is None and hit.any():
                h = np.flatnonzero(hit)
                r = i[h]
                left, right = np.zeros(h.size), np.full(h.size, b - a)
                for _ in range(48):
                    mid = 0.5 * (left + right)
                    at = self._move(now[r], u[r], w[r], mid)
                    yes = rule.trigger.holds(at, start[r], u[r])
                    left, right = np.where(yes, left, mid), np.where(yes, mid, right)
                    end[h[yes]] = at[yes]
                t[h] = a + right
            now[i] = nxt
            out[i], dur[i] = end, t
            live[i[hit]] = False
        return out, dur

    def __call__(self, x, u, w):
        return self.run(x, u, w)[0]


def event_system(
    system,
    rule: EventRule,
    *,
    flow: Callable | None = None,
    resolution: int = 200,
    name: str | None = None,
):
    """The discrete-time system whose step is the solution of the continuous-time ``system``
    from one event to the next (module docstring), with the input and the disturbance held
    constant during the step.

    - ``system``: a continuous-time record (:class:`~ddma.core.ContinuousTimeSystem`, or a
      continuous-time :class:`~ddma.core.LinearSystem`);
    - ``flow(x, u, t, w)``: the exact solution at time ``t`` on rows, when known; otherwise the
      vector field is integrated numerically;
    - ``resolution``: into how many parts the time between the shortest and the longest wait
      is cut to look for the event (then found by halving). An event shorter than a part can be
      missed: the record is meant for simulation, the guarantees use :func:`event_steps`.

    ``result.dynamics.run(x, u, w)`` gives the next states and how long the steps lasted. The
    time domain is the rule's :class:`~ddma.core.EventTime`, so a guarantee about the result
    reads "at event instants" (:func:`~ddma.core.time_scope`)."""
    from .statespace import DiscreteTimeSystem
    from .timedomain import is_continuous_time

    if not is_continuous_time(system):
        raise ValueError("event_system needs a continuous-time system")
    if hasattr(system, "as_continuous_time_system"):
        system = system.as_continuous_time_system()
    if int(resolution) < 1:
        raise ValueError("resolution must be at least 1")
    has_w = not (system.disturbance is None and not system.n_w)
    link = SampledFrom(
        "numerical" if flow is None else "exact",
        ("classical Runge-Kutta" if flow is None else "flow given by the caller")
        + ", events found by halving the time",
        disturbance="constant" if has_w else "none",
    )
    out = DiscreteTimeSystem(
        _EventStep(system, rule, flow, resolution),
        system.state_space,
        system.input_space,
        disturbance=system.disturbance,
        n_w=system.n_w,
        output_space=system.output_space,
        initial=system.initial,
        time=rule.time(link),
        measurement_noise=system.measurement_noise,
        output_map=system.output_map,
        name=(system.name + "_events") if name is None else name,
        state_names=system.state_names,
        input_names=system.input_names,
        disturbance_names=system.disturbance_names,
    )
    if system.output_space is None:
        object.__setattr__(out, "output_space", None)
    return out


# -- bounds on the flow between the instants ---------------------------------------------
class OracleTubes:
    """Bounds on the flow at every time up to ``longest`` from successor oracles and a bound on
    the speed.

    ``make(t)`` gives the :class:`~ddma.core.bound.oracles.SuccessorOracle` of the time-``t``
    sampled system (as in :func:`ddma.methods.durations.build_duration_abstraction`); ``system`` is
    the continuous-time record, whose speed must have a known bound
    (:func:`~ddma.core.guarantee.intersample.speed_bound`). Between :math:`t_0` and :math:`t_1`
    every state lies within :math:`v (t_1 - t_0) / 2` of the state at the middle time, for which the
    oracle has a box. Here :math:`|\\dot x_j| \\le v_j` on a region that no run leaves within
    half the piece (:func:`~ddma.core.guarantee.intersample.speed_margin`, R-0065; the same argument
    runs backwards in time, where the speed is the same [elementary]). For long pieces there may be
    no such region; the error then says so, and more pieces help."""

    def __init__(self, make: Callable[[float], Any], system, longest: float):
        self.make, self.system, self.longest = make, system, float(longest)
        if not 0 < self.longest < np.inf:
            raise ValueError("longest must be a positive number")
        self._oracles: dict = {}
        self.sources = tuple(getattr(self._oracle(self.longest), "sources", ()) or ())

    def _oracle(self, t: float):
        t = float(t)
        if t not in self._oracles:
            self._oracles[t] = self.make(t)
        return self._oracles[t]

    @property
    def margin(self) -> float:
        """The relative margin by which every box is widened against rounding."""
        return float(getattr(self._oracle(self.longest), "margin", 0.0) or 0.0)

    def _input(self, u) -> np.ndarray:
        """The input point as a row; the bound on the speed covers the system's inputs only."""
        row = np.asarray(u, float).reshape(1, -1)
        U = self.system.input_space
        if U is not None and not np.all(U.contains(row)):
            raise ValueError(
                f"the input {row[0].tolist()} is not in the system's input set, for which the "
                "bound on the speed holds"
            )
        return row

    def _speed(self, lo, hi, t: float):
        """A bound on the speed for a time ``t`` around states in the boxes, or why not."""
        m = speed_margin(self.system, Box(lo.min(axis=0), hi.max(axis=0)), t)
        return m if isinstance(m, str) else m.speed

    def _at(self, t: float, lo, hi, U):
        """The states at time ``t``, without the margin of the oracle."""
        if t == 0:
            return lo, hi
        oracle = self._oracle(t)
        a, b = (np.asarray(y, float) for y in oracle.box_image(lo, hi, U))
        if a.ndim == 3:  # a union of boxes: its hull
            a, b = a.min(axis=0), b.max(axis=0)
        own = float(getattr(oracle, "margin", 0.0) or 0.0)
        return unwiden(a, b, own) if own else (a, b)

    def tube_between(self, lo, hi, u, t0, t1) -> tuple[np.ndarray, np.ndarray]:
        """Boxes that hold the states at all times from ``t0`` to ``t1`` (one per row), see
        :class:`~ddma.core.ModeFlowBounds`."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        times = [np.broadcast_to(np.asarray(t, float), (len(lo),)) for t in (t0, t1)]
        if np.any(times[1] > self.longest * (1 + 1e-12)):
            raise ValueError(f"the bounds hold up to time {self.longest:g} only")
        U = np.tile(self._input(u), (len(lo), 1))
        a, b = np.empty_like(lo), np.empty_like(hi)
        for s, t in np.unique(np.stack(times, axis=1), axis=0):
            r = np.flatnonzero((times[0] == s) & (times[1] == t))
            half = 0.5 * (t - s)
            a[r], b[r] = self._at(0.5 * (s + t), lo[r], hi[r], U[r])
            if half > 0:
                v = self._speed(a[r], b[r], half)
                if isinstance(v, str):
                    raise ValueError(
                        f"no bound on the speed from {s:g} to {t:g}: {v}; try more pieces"
                    )
                a[r], b[r] = _down(a[r] - v * half, v * half), _up(b[r] + v * half, v * half)
        return widen(a, b, self.margin) if self.margin else (a, b)

    def moved_between(self, lo, hi, u, t0, t1) -> tuple[np.ndarray, np.ndarray]:
        """Boxes that hold :math:`x(t) - x(0)` at all times from ``t0`` to ``t1``: at most the
        speed times the time, infinite when no region with a bound on the speed is found."""
        self._input(u)
        t = float(np.max(t1))
        v = self._speed(np.asarray(lo, float), np.asarray(hi, float), t) if t > 0 else 0.0
        d = np.full(np.shape(lo), np.inf if isinstance(v, str) else v * t)
        return _down(-d), _up(d)

    def assumptions(self) -> tuple:
        """The oracle's assumption, read for every time up to ``longest``, and the bound on
        the speed."""
        used = [o.assumption() for o in self._oracles.values()]
        base = self._oracle(self.longest).assumption()
        return (
            replace(
                base,
                statement=base.statement + f" (and likewise for every time up to {self.longest:g})",
                certified=all(a.certified for a in used),
            ),
            Assumption(
                "speed_bound",
                "|dx_j/dt| <= v_j on the regions around the states of each piece of time (proven "
                "bound of the system's vector field)",
                results=("R-0065",),
            ),
        )


# -- the steps from a cell ---------------------------------------------------------------
class EventSteps(NamedTuple):
    """What :func:`event_steps` returns for k cells: ``shortest``, ``longest`` (k,): bounds of
    the duration; ``lo, hi`` (M, k, n): boxes that together hold every state at the end of the
    step (rows with fewer boxes repeat one); ``inside`` (k,): whether all of them lie in
    ``within``; ``clear`` (k,): whether the state keeps out of ``avoid`` and in ``stay_in`` at
    all times of the step."""

    shortest: np.ndarray
    longest: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    inside: np.ndarray
    clear: np.ndarray


def _view(flow, lo, hi, u, t0, t1, fresh, margin=0.0):
    k = len(lo)
    a, b = flow.tube_between(lo, hi, u, np.full(k, t0), np.full(k, t1))
    if margin:
        a, b = unwiden(a, b, margin)
    m_lo, m_hi = _down(a - hi, a, hi), _up(b - lo, b, lo)
    if hasattr(flow, "moved_between"):
        c, d = flow.moved_between(lo, hi, u, np.full(k, t0), np.full(k, t1))
        m_lo, m_hi = np.maximum(m_lo, c), np.minimum(m_hi, d)
    return StepView(a, b, lo, hi, m_lo, m_hi, np.asarray(u, float), fresh)


def _compact(lo, hi, ok):
    """Boxes (M, k, n) with a mask, moved to the front; the rest repeat a kept one."""
    order = np.argsort(~ok, axis=0, kind="stable")
    count = ok.sum(axis=0)
    m = max(int(count.max(initial=1)), 1)
    pick = np.where(np.arange(m)[:, None] < count[None, :], order[:m], order[:1])
    rows = np.arange(ok.shape[1])[None, :]
    return lo[pick, rows], hi[pick, rows]


def _solid(S):
    """``S`` without empty members (None: nothing left), checked to be a set that boxes can be
    tested against."""
    if S is None or isinstance(S, EmptySet):
        return None
    if isinstance(S, UnionSet):
        kept = [M for M in map(_solid, S.members) if M is not None]
        return UnionSet(kept) if kept else None
    if not ((hasattr(S, "lo") and hasattr(S, "hi")) or hasattr(S, "meets_boxes")):
        raise TypeError(f"cannot check whether boxes meet a {type(S).__name__}: use a Box, a "
                        "Polytope or a UnionSet of them")  # fmt: skip
    return S


def event_steps(
    flow, rule: EventRule, lo, hi, u, *, pieces: int = 32, within=None, avoid=None, stay_in=None
) -> EventSteps:
    """How long the steps from the cells ``[lo, hi]`` (k, n) under the input point ``u`` can
    last, and where they can end (R-0275).

    The time from the shortest to the longest wait is cut into ``pieces`` equal parts (with
    periodic checks: the checks themselves). ``flow.tube_between`` gives the states in a piece
    for all runs from the cell. A piece in which the condition holds at all of them ends the
    search: every run has had its event by the start of the piece. A piece in which it can hold
    adds the states where it can. If no piece ends the search, runs may last the longest wait,
    and the states at that time are added. The answer is right for every number of pieces.
    Doubling it never makes the interval longer, as long as the bounds on the flow do not get
    worse (R-0275); other changes can move its ends a little either way.

    ``within``: a box the ends have to lie in. ``avoid`` (a box, a polytope or a union of them)
    and ``stay_in`` (the same): sets that the state keeps out of, or in, at *all* times of the
    step, checked on the same tubes (the idea of `li2015computing`, Def. 1: reachable sets over
    the whole transition). The time before the shortest wait and the time between two periodic
    checks are cut for this too, the more pieces the finer."""
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    if not callable(getattr(flow, "tube_between", None)):
        raise TypeError("the bounds on the flow need tube_between (RateFlow, OracleTubes, ...)")
    if int(pieces) < 1:
        raise ValueError("pieces must be at least 1")
    period = getattr(flow, "period", None)
    if period is not None and rule.longest > float(period) * (1 + 1e-12):
        raise ValueError(
            f"the bounds on the flow are about a time of {float(period):g}, but a step can last "
            f"{rule.longest:g}"
        )
    avoid = _solid(avoid)
    k, trig, margin = len(lo), rule.trigger, float(getattr(flow, "margin", 0.0) or 0.0)
    watch = avoid is not None or stay_in is not None
    shut = np.zeros(lo.shape, bool)
    clear = np.ones(k, bool)

    def so_far(view):  # the states of runs that have not had their event before
        cut = getattr(trig, "before", None) if view.fresh else None
        return (view.lo, view.hi) if cut is None else cut(view)

    def look(t0, t1, rows, fresh=False):  # the runs still going, at all times from t0 to t1
        if watch and rows.any():
            good = np.ones(k, bool)
            if avoid is not None:
                a, b = so_far(_view(flow, lo, hi, u, t0, t1, fresh))
                good &= ~_meets(a, b, shut, avoid)
            if stay_in is not None:  # without the margin against rounding, as for `within`
                a, b = so_far(_view(flow, lo, hi, u, t0, t1, fresh, margin))
                good &= _inside(a, b, stay_in)
            clear[rows] &= good[rows]

    if rule.every is None:
        cuts = np.linspace(rule.shortest, rule.longest, int(pieces) + 1)
        if rule.longest == rule.shortest:
            cuts = cuts[:1]
        spans = [(cuts[0], cuts[0])] + list(zip(cuts[:-1], cuts[1:]))
    else:
        cuts = rule.checks()
        spans = [(t, t) for t in cuts]
    width = max((cuts[-1] - cuts[0]) / max(len(cuts) - 1, 1), 1e-300)
    n_early = max(int(pieces), min(int(np.ceil(rule.shortest / width)), 64))
    early = np.linspace(0.0, rule.shortest, n_early + 1)
    everyone = np.ones(k, bool)
    for t0, t1 in zip(early[:-1], early[1:]):
        look(t0, t1, everyone)

    going = np.ones(k, bool)  # runs that may not have had their event yet
    first, last = np.full(k, np.inf), np.full(k, -np.inf)
    boxes, inside = [], np.ones(k, bool)

    def add(view_of, t0, t1, rows, clip):
        def find(view):
            if clip:
                return trig.where(view)
            a, b = so_far(view)
            return a[None], b[None], np.ones((1, k), bool)

        a, b, ok = find(view_of(0.0))
        ok = ok & rows
        hit = ok.any(axis=0)
        first[hit] = np.minimum(first[hit], t0)
        last[hit] = np.maximum(last[hit], t1)
        boxes.append((a, b, ok))
        if within is not None:  # without the margin against rounding
            a, b, ok2 = find(view_of(margin)) if margin else (a, b, ok)
            inside[:] &= np.all(boxes_inside(a, b, within.lo, within.hi) | ~(ok2 & rows), axis=0)

    for i, (t0, t1) in enumerate(spans):
        if not going.any():
            break
        if rule.every is not None and i:
            between = np.linspace(cuts[i - 1], t1, -(-int(pieces) // (len(cuts) - 1)) + 1)
            for a, b in zip(between[:-1], between[1:]):
                look(a, b, going)
        fresh = rule.every is None and i > 0

        def view_of(m, t0=t0, t1=t1, fresh=fresh):
            return _view(flow, lo, hi, u, t0, t1, fresh, m)

        sure = trig.always(view_of(0.0)) & going
        if t0 == t1:  # one instant: the event is here at the latest
            add(view_of, t0, t1, going, True)
            going = going & ~sure
        else:  # it was there at the start of the piece at the latest, so in an earlier one
            going = going & ~sure
            look(t0, t1, going, True)
            add(view_of, t0, t1, going, True)
    if going.any():
        # if the condition was watched and never held, neither does it now, or only just
        fresh = rule.every is None and rule.longest > rule.shortest
        add(
            lambda m: _view(flow, lo, hi, u, rule.longest, rule.longest, fresh, m),
            rule.longest, rule.longest, going, False,
        )  # fmt: skip
    a, b, ok = (np.concatenate(c) for c in zip(*boxes))
    if not np.all(ok.any(axis=0)):
        raise ValueError(
            "the trigger contradicts itself: always() is true where where() finds no state"
        )
    return EventSteps(first, last, *_compact(a, b, ok), inside, clear)
