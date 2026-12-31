"""Steps that end when the state has changed enough, in the comparison harness (core part 11a).

``ddma.event_steps.reach`` (model track, task ``reach_avoid``): the controller chooses an input
and a threshold, as in `ding2023synthesis`, Def. 4, and acts again when some coordinate has
changed by its threshold. The source uses one coordinate, an exact sensor without a clock and
an epidemic model; this entry uses every coordinate, any entry with a Lipschitz matrix, the
shared reach grid and a sensor that looks once per base period of the entry, which is how the
harness runs every method. So

- a step ends at the first base period :math:`j` with :math:`|x_i(jh) - x_i(0)| \\ge
  m\\,\\eta_i` for some coordinate :math:`i` (:math:`\\eta`: cell widths, :math:`m`: the chosen
  multiple), or after the longest wait;
- the states at a check lie in the growth-bound boxes of the cell for the time :math:`jh`
  (Reissig et al. 2017, Def. VIII.3, Thm. VIII.5); from them :func:`ddma.core.event_steps` finds
  when a step can end and where (R-0275);
- the least worst-case time to the target follows from the longest duration of each step
  (R-0275, item 3, with `reissig2019symbolic`, Algorithm 1).

The harness checks the closed loop at every base period. So a pair is kept only if the boxes at
every base period up to its longest duration lie in the grid's domain and miss the avoid
cells [elementary], as for ``ddma.durations.reach``.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import _avoid_boxes, _cells_inside, _cells_meeting, reach_grid
from ..comparison._core import register
from ..core import Citation, FiniteSet
from ..core.guarantee.builders import Scope
from ..core.relation.relations import RelationError
from ..core.system.events import ChangeTrigger, EventRule, event_system
from .durations_recipe import COST_SOURCE, _held, _needs_durations
from .grid_reach import FRR_SOURCE

EVENT_SOURCE = Citation("ding2023synthesis", "Defs. 4 to 6 (input and threshold, durations)")
#: thresholds in cell widths, and the longest wait in base periods
DEFAULT_THRESHOLDS = (1, 2, 4)
DEFAULT_LONGEST = 40


class WidthThreshold:
    """The threshold of an input point :math:`(u, m)`: ``m`` cell widths (picklable)."""

    def __init__(self, width):
        self.width = np.asarray(width, float)

    def __call__(self, u):
        return float(np.asarray(u, float).reshape(-1)[-1]) * self.width


class _FirstInputs:
    """A function of ``(x, u, w)`` that is given :math:`(u, m)` (picklable)."""

    def __init__(self, f):
        self.f = f

    def __call__(self, x, u, w=None):
        return self.f(x, np.atleast_2d(u)[:, :-1], w)


class _HeldFlow:
    """The entry's base step repeated, as a flow at multiples of the base period."""

    def __init__(self, step, h):
        self.step, self.h = step, float(h)

    def __call__(self, x, u, t, w=None):
        return _held(self.step, int(round(float(t) / self.h)))(x, np.atleast_2d(u)[:, :-1], w)


class GrowthBoxes:
    """Bounds on the flow at the base periods :math:`jh`: the box around the simulated centre
    with the growth bound as radius (:class:`~ddma.methods.symbolic.LipschitzGrowthBound`). It
    knows the states at the checks only, not between them, so it refuses pieces of time.
    ``period``: the longest time it may be asked for."""

    margin = 0.0

    def __init__(self, step, G, w_center, longest: int):
        self.step, self.G, self.w = step, G, np.asarray(w_center, float)
        self.h, self.period = float(G.tau), longest * float(G.tau)
        self._key, self._boxes, self._x = None, [], None

    def at(self, j: int, lo, hi, u):
        """``(lo, hi)`` of the states after ``j`` base periods from the cells ``[lo, hi]``
        under the input point :math:`(u, m)` (the multiple ``m`` plays no part)."""
        from .symbolic import LipschitzGrowthBound

        u = np.asarray(u, float).reshape(-1)[:-1]
        key = (u.tobytes(), lo.tobytes(), hi.tobytes())
        if key != self._key:
            self._key, self._boxes, self._x = key, [(lo, hi)], (lo + hi) / 2
            self._radii, self._row = np.unique((hi - lo) / 2, axis=0, return_inverse=True)
        k, G = len(lo), self.G
        while len(self._boxes) <= j:
            i = len(self._boxes)
            self._x = self.step(self._x, np.repeat(u[None], k, 0), np.repeat(self.w[None], k, 0))
            beta = LipschitzGrowthBound(G._L, i * self.h, G.w_bar, certified=G.certified)
            r = np.array([beta(ri, u) for ri in self._radii])[np.ravel(self._row)]
            self._boxes.append((self._x - r, self._x + r))
        return self._boxes[j]

    def tube_between(self, lo, hi, u, t0, t1):
        """The states at one check (``t0 == t1``, a multiple of the base period)."""
        t = float(np.ravel(t0)[0])
        j = int(round(t / self.h))
        if not np.all(np.ravel(t0) == np.ravel(t1)) or abs(t - j * self.h) > 1e-9 * max(t, 1.0):
            raise ValueError("these bounds are known at the base periods only")
        return self.at(j, lo, hi, u)

    def assumptions(self) -> tuple:
        """The growth bound's own assumption."""
        return (self.G.assumption(),)


class EventReachSet:
    """Winning set and controller of a time-optimal controller on an event abstraction, for the
    harness: a controller with memory (:class:`ddma.catalogue.MemoryController`). The memory
    is the last reading, the chosen pair and the base periods since. ``steps_bound``: the proven
    worst-case time to the target in base periods."""

    memory_controller = True

    def __init__(self, ctrl, base_tau: float):
        self.controller, self.abstraction = ctrl, ctrl.abstraction
        self.rule, self.base_tau = ctrl.abstraction.rule, float(base_tau)

    def _cells(self, x):
        return np.asarray(self.abstraction.cell_of(np.atleast_2d(x)), int).reshape(-1)

    def contains(self, x):
        """Whether each row of ``x`` lies in a cell with a finite value."""
        q = self._cells(np.asarray(x, float))
        out = q >= 0
        out[out] = self.controller.domain[q[out]]
        return out

    def start(self, x):
        """A first reading at ``x``: ``(x, p, 0)`` with the chosen input index ``p`` (None
        outside the set; ``p = -1`` where the controller stops)."""
        q = int(self._cells(np.asarray(x, float))[0])
        if q < 0 or not self.controller.domain[q]:
            return None
        p = -1 if self.controller.stop[q] else int(self.controller.policy[q])
        return np.asarray(x, float).reshape(-1).copy(), p, 0

    def choose(self, x, memory):
        """``(u, p)``: the input held since the last reading."""
        if memory is None or memory[1] < 0:
            return None, None
        return np.asarray(self.abstraction.U.points[memory[1]][:-1], float), memory[1]

    def update(self, memory, a, x, x_next):
        """After one more base period: a new reading if the state has changed by the
        threshold or the longest wait is over, else the same memory one period older."""
        x0, p, n = memory
        x_next, n = np.asarray(x_next, float).reshape(-1), n + 1
        u = self.abstraction.U.points[p][None]
        last = n * self.base_tau >= self.rule.longest * (1 - 1e-9)
        if not (last or self.rule.trigger.holds(x_next[None], x0[None], u)[0]):
            return x0, p, n
        new = self.start(x_next)
        if new is None:
            raise RelationError("the step ended in a cell that is no abstract successor")
        return new

    def steps_bound(self, x):
        """Proven worst-case number of base periods to the target (``inf`` outside)."""
        t = np.asarray(self.controller.cost_bound(np.atleast_2d(np.asarray(x, float))), float)
        out = np.full(t.shape, np.inf)
        ok = np.isfinite(t)
        out[ok] = np.ceil(t[ok] / self.base_tau - 1e-9)
        return out

    @property
    def guarantee(self):
        """The controller's guarantee (a worst-case time bound)."""
        return self.controller.guarantee


def _event_options(ctx) -> tuple:
    """``(thresholds, longest)`` from the budget options."""
    opts = ctx.budget.options
    ms = tuple(float(m) for m in opts.get("event_thresholds", DEFAULT_THRESHOLDS))
    if not ms or any(not m > 0 for m in ms) or len(set(ms)) != len(ms):
        raise ValueError(f"event_thresholds must be distinct positive numbers, got {ms}")
    longest = int(opts.get("event_longest", DEFAULT_LONGEST))
    if longest < 1:
        raise ValueError(f"event_longest must be at least 1, got {longest}")
    return tuple(sorted(ms)), longest


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P| |M| K) boxes and simulations of a base period (thresholds M, at most K "
            "checks per step)",
            None,
            "derived for ddma.methods.event_steps with periodic checks",
        ),
        ComplexityStep(
            "synthesis",
            "O(|T| log |Q|) for Algorithm 1 of Reissig and Rungger 2019",
            None,
            "derived for ddma.core.optimal_stopping",
        ),
    )
)


def _concrete(view, rule, points):
    """The entry's continuous-time system with inputs :math:`(u, m)` and steps that end by
    ``rule``, run with the entry's base step (None: not in the registry)."""
    from ..benchmarks import get
    from ..core import is_continuous_time
    from ..core.system.statespace import ContinuousTimeSystem
    from ..core.system.timedomain import SampledFrom

    try:
        ct = get(view.id).system
    except KeyError:
        return None
    if not is_continuous_time(ct) or not hasattr(ct, "vector_field"):
        return None
    wide = ContinuousTimeSystem(
        _FirstInputs(ct.vector_field),
        ct.state_space,
        FiniteSet(points),
        disturbance=view.system.disturbance,
        n_w=view.system.n_w,
        name=ct.name,
    )
    S = event_system(wide, rule, flow=_HeldFlow(view.system.step, rule.every), resolution=1)
    # a flow given by the caller is recorded as exact; here it is as good as the base step
    link = getattr(getattr(view.system, "time", None), "sampled_from", None)
    if link is None or link.scheme != "exact":
        how = "the entry's base step repeated, events at the base periods"
        new = SampledFrom(
            "numerical" if link is None else link.scheme,
            how,
            disturbance=S.time.sampled_from.disturbance,
        )
        S = dataclasses.replace(S, time=dataclasses.replace(S.time, sampled_from=new))
    return S


@register(
    "ddma.event_steps.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_durations,
    sources=[EVENT_SOURCE, FRR_SOURCE, COST_SOURCE],
    parameters={
        "cells": "the shared reach grid (as ddma.symbolic.flow_bound)",
        "inputs": "the shared input points (as ddma.symbolic.flow_bound)",
        "event_thresholds": "options['event_thresholds'], default (1, 2, 4): thresholds in "
        "cell widths, the same multiple for every coordinate",
        "event_longest": "options['event_longest'], default 40: longest wait in base periods",
    },
    description="steps that end when the state has changed enough (Ding, Hashimoto, Takai 2023; "
    "ddma.methods.event_steps): the controller chooses an input and a threshold and acts again "
    "when some coordinate has changed by it, checked once per base period; growth-bound boxes "
    "at every check, durations as intervals, least worst-case time to the target",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _event_steps_reach(view, ctx):
    import ddma

    from ..core import NoRecord, step_durations
    from .event_steps import build_event_abstraction, keep_pairs

    G = knowledge(view).growth_bound
    h = float(view.system.time.period)
    if not np.isclose(G.tau, h, rtol=1e-9):
        raise NotApplicable("the entry's growth bound is not for its base period")
    X = view.sets["X"]
    Xp, inputs, _ = reach_grid(view, ctx)
    ms, longest = _event_options(ctx)
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    if np.any(lo.min(axis=0) < X.lo) or np.any(hi.max(axis=0) > X.hi):
        raise NotApplicable("needs cells inside the state set (not grid='centred_unclipped')")
    if float(Xp.n_cells) * len(inputs) * len(ms) * longest > 5e7:
        raise NotApplicable("too many (cell, input, threshold, base period) combinations")
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_c = np.zeros(view.system.n_w or 0) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    points = np.array([[*u, m] for u in inputs for m in ms])
    trigger = ChangeTrigger(WidthThreshold((hi - lo).max(axis=0)))
    rule = EventRule(trigger, shortest=h, longest=longest * h, every=h)
    flow = GrowthBoxes(view.system.step, G, w_c, longest)
    concrete = _concrete(view, rule, points)
    abst = build_event_abstraction(
        flow, X, points, Xp, rule, system=concrete, method_name="ddma.event_steps.reach"
    )
    avoid_boxes = _avoid_boxes(view.spec.sets.get("avoid")) or []
    on = np.array(abst.enabled, bool)
    last = np.rint(step_durations(abst)[1] / h).astype(int)
    for p, point in enumerate(points):
        for j in range(1, longest + 1):
            going = on[:, p] & (last[:, p] >= j)
            if not going.any():
                break
            a, b = flow.at(j, lo, hi, point)
            good = np.all((a >= X.lo) & (b <= X.hi), axis=1)
            for B in avoid_boxes:
                good &= ~np.all((a <= B.hi) & (b >= B.lo), axis=1)
            on[:, p] &= good | ~going
    keep_pairs(abst, on)
    avoid = _cells_meeting(abst, avoid_boxes)
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    costs = ddma.cell_costs(abst, target, avoid, step=step_durations(abst)[1])
    ctrl = ddma.optimal_control(abst, costs, "minimum time")
    ctrl.time = view.time
    res = EventReachSet(ctrl, h)
    acts = ctrl.domain & ~ctrl.stop
    q = np.flatnonzero(acts)
    p = np.asarray(ctrl.policy[q], int)
    s, t = step_durations(abst)
    metrics = {
        "n_samples": int(abst.n_states * len(inputs) * longest),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    used = np.bincount(p % len(ms), minlength=len(ms))
    notes = [
        "thresholds (cell widths) "
        + ", ".join(f"{m:g}: chosen in {n} cells" for m, n in zip(ms, used))
    ]
    if len(q):
        notes.append(
            "a step of the controller is proven to last between "
            f"{np.median(s[q, p]) / h:g} and {np.median(t[q, p]) / h:g} base periods (medians "
            f"over the cells); base period {h:g}, longest wait {longest}"
        )
    record = (
        NoRecord("pending", "the entry's continuous-time system is not in the registry")
        if concrete is None
        else abst.as_abstraction
    )
    return Outcome(
        _summary(ctrl.guarantee), res, metrics, "winning cells", tuple(notes), record=record
    )
