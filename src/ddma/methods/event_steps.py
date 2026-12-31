"""Grid abstractions of systems that decide themselves how long a step lasts (core part 11a).

A controller reads the state, sets the input and waits. The next reading comes when a
condition on the state holds, for example when a temperature has changed by half a degree
(:mod:`ddma.core.system.events`). :func:`build_event_abstraction` gives the finite model on a grid:
for each cell :math:`q` and input :math:`p` the cells in which the step can end, and an
interval :math:`[\\underline\\tau(q, p), \\overline\\tau(q, p)]` for how long it can last.

- "x lies in the cell" is a feedback refinement relation from the system of
  :func:`ddma.core.event_system` to the result (R-0275), so :func:`ddma.safety`,
  :func:`ddma.reach_avoid` and the other solvers apply.
- Time to target: with the running cost :math:`\\overline\\tau(q, p)`
  (``ddma.cell_costs(abst, target, step=ddma.core.step_durations(abst)[1])``)
  :func:`ddma.optimal_control` gives a proven upper bound on the time, although no step has a
  known length (`reissig2019symbolic`, Thm. V.6: abstract costs that bound the concrete ones;
  R-0067).
- Between the readings: with ``avoid`` and ``stay_in`` a step is allowed only if the state keeps
  clear at all of its times. Results then hold at all times.

Interval of waiting times per region and successors from the states reached in it:
`sharifikolarijani2018formal`, Sec. III, for a loop with a given linear feedback; steps that end
at an event with inputs still to be chosen: `ding2023synthesis`, Defs. 5 and 6, for an epidemic
model. The general form, with any condition, bounds on the flow and cells, is ddma's own (new,
reviewed: R-0275)."""

from __future__ import annotations

import numpy as np

from ..core import Citation, Guarantee, SpecificationSatisfied
from ..core.geometry.sets import Box
from ..core.system.events import EVENT_RESULT, EVENT_SOURCES, EventRule, event_steps
from ..core.system.timedomain import EventTime, SampledFrom, TimeScope
from .symbolic import FRR_SOURCE, GridAbstraction, build_box_abstraction

__all__ = ["EventGridAbstraction", "build_event_abstraction"]

TUBE_SOURCE = Citation(
    "li2015computing", "Def. 1, Thm. 1 (reachable sets over the whole duration of a transition)"
)


class EventGridAbstraction(GridAbstraction):
    """A grid abstraction whose steps end at events (:func:`build_event_abstraction`).

    Besides the fields of :class:`~ddma.methods.symbolic.GridAbstraction`: ``rule`` (the
    :class:`ddma.core.EventRule`), ``shortest_steps`` and ``longest_steps`` ((|Q|, |P|): the
    bounds :math:`\\underline\\tau, \\overline\\tau` of the duration of each step;
    :func:`ddma.core.step_durations`) and ``between_samples`` (the guarantee that results hold
    between the events too; ``None`` without ``avoid`` and ``stay_in``)."""

    rule: EventRule = None
    shortest_steps: np.ndarray = None
    longest_steps: np.ndarray = None
    between_samples = None
    _all_assumptions: tuple = ()

    def method_parameters(self) -> dict:
        """Grid, inputs and the rule that ends a step, for :meth:`as_abstraction`."""
        out = super().method_parameters()
        out["rule"] = self.rule.describe()
        return out

    @property
    def guarantee(self) -> Guarantee:
        """Feedback refinement from the system whose steps end at events to the abstraction
        (R-0275), given the bounds on the flow and that the steps end by the rule."""
        g0 = super().guarantee
        link = getattr(getattr(self.concrete, "time", None), "sampled_from", None)
        at = isinstance(link, SampledFrom) and link.at_instants
        between = self.between_samples if at else None
        return Guarantee(
            g0.claim,
            self._all_assumptions,
            sources=g0.sources,
            note=g0.note,
            depends_on=() if between is None else (between,),
            results=(EVENT_RESULT,),
            time_scope=TimeScope(
                "event_instants" if at else "steps",
                None,
                link if isinstance(link, SampledFrom) else None,
                between_samples=between,
                duration_range=(self.rule.shortest, self.rule.longest),
            ),
        )


def build_event_abstraction(
    flow,
    X,
    inputs,
    cells,
    rule: EventRule,
    *,
    pieces: int = 32,
    avoid=None,
    stay_in=None,
    system=None,
    successor_sets: str = "union",
    method_name: str = "ddma.event_steps",
) -> EventGridAbstraction:
    """The grid abstraction of a continuous-time system whose steps end by ``rule``
    (module docstring; R-0275).

    - ``flow``: bounds on the flow with ``tube_between`` and ``assumptions``:
      :class:`ddma.core.RateFlow`, :class:`ddma.core.OracleFlow` with ``between``, or
      :class:`ddma.core.OracleTubes` (any successor oracle and a bound on the speed);
    - ``X``: the state box; ``inputs``: the input points (p, m); ``cells``: cells per axis, or a
      partition of ``X`` into boxes, as in
      :func:`ddma.methods.symbolic.build_box_abstraction`;
    - ``rule``: the :class:`ddma.core.EventRule`;
    - ``pieces``: into how many parts the time between the shortest and the longest wait is cut
      (:func:`ddma.core.event_steps`); more parts give tighter models and take longer;
    - ``avoid``, ``stay_in``: a set to keep out of, a set to keep in, at all times: steps that
      cannot be shown to do so are disabled;
    - ``system``: the concrete record, :func:`ddma.core.event_system` with the same rule; without
      it the guarantee speaks of steps only, not of the continuous-time system;
    - ``successor_sets``: ``"union"`` (default) or ``"hull"``, how synthesis reads the several
      boxes in which a step can end.

    A step is disabled when it may end outside ``X``. On the way it may leave ``X`` (use
    ``stay_in=X`` to forbid it), as with any sampled system."""
    if system is not None:
        t, own = getattr(system, "time", None), getattr(system.dynamics, "rule", None)
        if not isinstance(t, EventTime) or t != rule.time() or own != rule:
            raise ValueError(
                "the concrete record must be the system with this rule (ddma.core.event_system)"
            )
    from .. import ClippedGrid, FinitePointPartition, RectangularPartition
    from .symbolic import _given_partition, _is_free, grid_partition

    if _is_free(cells) or isinstance(cells, (RectangularPartition, ClippedGrid)):
        Xp = _given_partition(cells, np.asarray(X.lo, float), np.asarray(X.hi, float), False)
    else:
        Xp = grid_partition(X, cells)
    points = FinitePointPartition(np.asarray(inputs, float)).points
    if system is not None and system.input_space is not None:
        if not np.all(system.input_space.contains(points)):
            raise ValueError("an input point is not in the input set of the system")
    c_lo, c_hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    steps = [
        event_steps(
            flow, rule, c_lo, c_hi, u, pieces=pieces, within=X, avoid=avoid, stay_in=stay_in
        )
        for u in points
    ]
    m = max(s.lo.shape[0] for s in steps)

    def padded(a):  # every image needs the same number of boxes: repeat the first
        return np.concatenate([a, np.repeat(a[:1], m - len(a), axis=0)])

    todo = iter(steps)

    def box_image(lo, hi, u):
        s = next(todo)
        return padded(s.lo), padded(s.hi)

    flow_assumptions = tuple(flow.assumptions())
    base = build_box_abstraction(
        box_image,
        X,
        inputs,
        cells,
        assumption=flow_assumptions[0] if flow_assumptions else rule.assumption(),
        how=f"steps that end at an event: {rule.describe()}; {pieces} pieces of time"
        if rule.every is None
        else f"steps that end at an event: {rule.describe()}",
        sources=(*EVENT_SOURCES, *(getattr(flow, "sources", ()) or ()), FRR_SOURCE),
        method_name=method_name,
        successor_sets=successor_sets,
        margin=float(getattr(flow, "margin", 0.0) or 0.0),
    )
    out = EventGridAbstraction.__new__(EventGridAbstraction)
    out.__dict__.update(base.__dict__)
    keep = np.stack([s.inside & s.clear for s in steps], axis=1)
    keep_pairs(out, keep)
    out.rule = rule
    out.shortest_steps = np.stack([s.shortest for s in steps], axis=1)
    out.longest_steps = np.stack([s.longest for s in steps], axis=1)
    out._all_assumptions = flow_assumptions + (rule.assumption(),)
    out.concrete = system
    out.time = rule.time() if system is None else system.time
    if avoid is not None or stay_in is not None:
        out.between_samples = _between(avoid, stay_in, out._all_assumptions)
    return out


def keep_pairs(abst: EventGridAbstraction, keep: np.ndarray) -> None:
    """Disable, in place, the pairs :math:`(q, p)` with ``keep`` ((|Q|, |P|) bool) False."""
    abst.enabled = np.asarray(abst.enabled, bool) & np.asarray(keep, bool)
    if abst.succ_ptr is not None:  # stored rows: a disabled pair has none
        size = np.diff(abst.succ_ptr)
        on = np.repeat(abst.enabled.ravel(), size)
        abst.succ_idx = np.asarray(abst.succ_idx)[on]
        abst.succ_ptr = np.concatenate([[0], np.cumsum(np.where(abst.enabled.ravel(), size, 0))])


def _between(avoid, stay_in, assumptions) -> Guarantee:
    """The guarantee "every step keeps clear at all of its times" (R-0275, item 4)."""

    def name(S):
        if isinstance(S, Box):
            return f"[{S.lo.tolist()}, {S.hi.tolist()}]"
        return f"the given {type(S).__name__}"

    parts = [] if avoid is None else [f"out of {name(avoid)}"]
    parts += [] if stay_in is None else [f"in {name(stay_in)}"]
    return Guarantee(
        SpecificationSatisfied("avoid_between_instants"),
        tuple(assumptions),
        sources=(TUBE_SOURCE,),
        results=(EVENT_RESULT,),
        note="the state keeps " + " and ".join(parts) + " at all times of every allowed step",
    )
