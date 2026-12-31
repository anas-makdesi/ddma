"""Steps of different length chosen by the controller (Janssens, Banse, Calbert, Jungers 2025)
in the comparison harness.

``ddma.durations.reach`` (model track, task ``reach_avoid``): on the shared reach grid, one
growth-bound abstraction per duration :math:`k \\tau` (``k`` base periods of the entry, input
held; Reissig et al. 2017, Def. VIII.3, Thm. VIII.5 with the entry's Lipschitz matrix for the
time :math:`k \\tau`), joined into one abstraction with inputs :math:`(u, k\\tau)`
(`janssens2025agile`, Thm. 1; R-0073), then the least worst-case time to the target
(Reissig and Rungger 2019, Algorithm 1 with cost :math:`\\tau` per step, `janssens2025agile`,
Sec. IV-B; R-0067, R-0068). The result is a sample-and-hold controller: ``hold_input(x)``
gives the input and the number of base periods to hold it.

The harness checks the closed loop at every base period, while the abstraction speaks of the
chosen instants only. So a pair :math:`(q, (u, k\\tau))` is kept only if the growth-bound boxes
of the cell at the intermediate times :math:`j \\tau` (``0 < j < k``) also lie in the grid's
domain and miss the avoid cells (ddma's rule; the same boxes as Def. VIII.3 for the time
:math:`j\\tau`, so the specification then holds at every base period) [elementary].
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import (
    _avoid_boxes,
    _cells_inside,
    _cells_meeting,
    _needs_flow_and_boxes,
    is_clipped,
    reach_grid,
)
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .grid_reach import FRR_SOURCE

DURATION_SOURCE = Citation("janssens2025agile", "Thm. 1 (FRR with durations), Sec. IV-B")
COST_SOURCE = Citation("reissig2019symbolic", "Algorithm 1, Thm. VII.3")

#: base periods per duration when neither the options nor the entry name them
DEFAULT_STEPS = (1, 2, 4)


def duration_steps(view, ctx) -> tuple:
    """The durations of a run in base periods: ``options["duration_steps"]``, else the
    entry's ``setup["duration_steps"]`` (the source's durations), else ``DEFAULT_STEPS``;
    increasing, positive, without repeats."""
    from ..benchmarks import get

    try:
        entry = get(view.id).setup.get("duration_steps", DEFAULT_STEPS)
    except KeyError:  # an entry made outside the registry
        entry = DEFAULT_STEPS
    ks = ctx.budget.options.get("duration_steps", entry)
    ks = tuple(int(k) for k in ks)
    if not ks or any(k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError(f"duration_steps must be distinct positive integers, got {ks}")
    return tuple(sorted(ks))


def _held(step, k):
    """The step function of ``k`` base periods with the input (and disturbance) held."""

    def f(x, u, w):
        for _ in range(k):
            x = step(x, u, w)
        return x

    return f


class DurationReachSet:
    """Winning set of the time-optimal controller on a
    :class:`~ddma.methods.durations.DurationGridAbstraction`, for the harness: ``contains``,
    ``safe_input``, ``hold_input`` (input and number of base periods to hold it) and
    ``steps_bound`` (proven worst-case time to the target in base periods, counting the held
    ones: ``steps_bound_counts_held``)."""

    steps_bound_counts_held = True

    def __init__(self, ctrl, base_tau: float):
        self.controller = ctrl
        self.abstraction = ctrl.abstraction
        self.base_tau = float(base_tau)

    def _cells(self, x):
        x = np.atleast_2d(np.asarray(x, float))
        return np.asarray(self.abstraction.cell_of(x), int).reshape(-1)

    def contains(self, x):
        """Whether each row of ``x`` lies in a cell with a finite value."""
        q = self._cells(x)
        out = q >= 0
        out[out] = self.controller.domain[q[out]]
        return out

    def hold_input(self, x):
        """``(u, k)``: the input at ``x`` and the number of base periods to hold it
        (``(None, 0)`` outside the set or where the controller stops)."""
        q = int(self._cells(x)[0])
        if q < 0 or not self.controller.domain[q] or self.controller.stop[q]:
            return None, 0
        p = self.abstraction.U.points[self.controller.policy[q]]
        k = int(round(float(p[-1]) / self.base_tau))
        return np.asarray(p[:-1], float), k

    def safe_input(self, x):
        """The input at ``x`` (to be held for :meth:`hold_input`'s periods)."""
        return self.hold_input(x)[0]

    def steps_bound(self, x):
        """Proven worst-case number of base periods to the target from each row of ``x``:
        the controller's time bound (R-0067, R-0068) divided by the base period, rounded up
        (``inf`` outside the set)."""
        t = np.asarray(self.controller.cost_bound(np.atleast_2d(np.asarray(x, float))), float)
        out = np.full(t.shape, np.inf)
        ok = np.isfinite(t)
        out[ok] = np.ceil(t[ok] / self.base_tau - 1e-9)
        return out

    @property
    def guarantee(self):
        """The controller's guarantee (a worst-case time bound)."""
        return self.controller.guarantee


def _intermediate_keep(step, G, w_c, lo_dom, hi_dom, avoid_boxes):
    """``keep(part, tau)`` for :func:`build_duration_abstraction`: the pairs whose
    growth-bound boxes at the intermediate base periods ``j < k`` lie in the domain box and
    miss every avoid box."""
    from .symbolic import LipschitzGrowthBound

    def keep(part, tau):
        n_k = int(round(tau / G.tau))
        lo, hi = part.X.cell_boxes(np.arange(part.n_states))
        c0, r0 = (lo + hi) / 2, (hi - lo) / 2
        P = part.U.points
        ok = np.ones((part.n_states, len(P)), bool)
        if n_k <= 1:
            return ok
        for p, u in enumerate(P):
            x = c0.copy()
            U = np.repeat(u[None], len(x), axis=0)
            W = np.repeat(w_c[None], len(x), axis=0)
            for j in range(1, n_k):
                x = step(x, U, W)
                beta = LipschitzGrowthBound(G._L, j * G.tau, G.w_bar, certified=G.certified)
                r = np.array([beta(ri, u) for ri in r0])
                a, b = x - r, x + r
                good = np.all((a >= lo_dom) & (b <= hi_dom), axis=1)
                for B in avoid_boxes:
                    good &= ~np.all((a <= B.hi) & (b >= B.lo), axis=1)
                ok[:, p] &= good
        return ok

    return keep


def _needs_durations(view):
    why = _needs_flow_and_boxes(view)
    if why is not None:
        return why
    from .symbolic import LipschitzGrowthBound

    if not isinstance(knowledge(view).growth_bound, LipschitzGrowthBound):
        return "needs the Lipschitz matrix of the vector field (a growth bound of Thm. VIII.5)"
    if getattr(getattr(view.system, "time", None), "period", None) is None:
        return "needs a sampled continuous-time entry (a base period)"
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P| sum_k k) simulations of a base period (one part per duration, "
            "intermediate boxes checked)",
            None,
            "derived for ddma.methods.durations",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| |T| log |Q|) for Algorithm 1 of Reissig and Rungger 2019",
            None,
            "derived for ddma.core.optimal_stopping",
        ),
    )
)


@register(
    "ddma.durations.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_durations,
    sources=[FRR_SOURCE, DURATION_SOURCE, COST_SOURCE],
    parameters={
        "cells": "the shared reach grid (as ddma.symbolic.flow_bound)",
        "inputs": "the shared input points (as ddma.symbolic.flow_bound)",
        "duration_steps": "options['duration_steps'], else the entry's "
        "setup['duration_steps'], else (1, 2, 4): durations in base periods",
    },
    description="Janssens, Banse, Calbert, Jungers 2025 on the model track "
    "(ddma.methods.durations): one growth-bound abstraction per duration (k base periods, input "
    "held), joined with inputs (u, tau), least worst-case time to the target (Reissig-Rungger "
    "Algorithm 1), sample-and-hold controller; intermediate base periods checked",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _durations_reach(view, ctx):
    import ddma

    from ..core import input_durations
    from .durations import build_duration_abstraction
    from .symbolic import LipschitzGrowthBound, build_abstraction

    G = knowledge(view).growth_bound
    base = float(view.system.time.period)
    if not np.isclose(G.tau, base, rtol=1e-9):
        raise NotApplicable("the entry's growth bound is not for its base period")
    X = view.sets["X"]
    Xp, inputs, (cells, centred) = reach_grid(view, ctx)
    ks = duration_steps(view, ctx)
    if float(np.prod(np.asarray(cells, float))) * len(inputs) * sum(ks) > 5e7:
        raise NotApplicable("too many (cell, input, base period) triples")
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_c = np.zeros(view.system.n_w or 0) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    clip = is_clipped(Xp)
    assumption = G.assumption()

    def make(tau):
        k = int(round(tau / base))
        beta = LipschitzGrowthBound(G._L, k * base, G.w_bar, origin=G.origin, certified=G.certified)
        return build_abstraction(
            _held(view.system.step, k),
            X,
            inputs,
            cells,
            beta,
            w_center=w_c,
            centred=centred,
            clip=clip,
            assumption=assumption,
        )

    avoid_boxes = _avoid_boxes(view.spec.sets.get("avoid")) or []
    probe = make(ks[0] * base)
    dom = probe.domain if probe.domain is not None else X
    keep = _intermediate_keep(
        view.system.step,
        G,
        w_c,
        np.asarray(dom.lo, float),
        np.asarray(dom.hi, float),
        avoid_boxes,
    )
    taus = tuple(k * base for k in ks)
    abst = build_duration_abstraction(
        lambda t: probe if np.isclose(t, taus[0]) else make(t), taus, keep=keep
    )
    avoid = _cells_meeting(abst, avoid_boxes)
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    costs = ddma.cell_costs(abst, target, avoid, step=input_durations(abst))
    ctrl = ddma.optimal_control(abst, costs, "minimum time")
    ctrl.time = view.time
    res = DurationReachSet(ctrl, base)
    metrics = {
        "n_samples": int(abst.n_states * len(inputs) * sum(ks)),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    used = np.bincount(
        np.asarray(ctrl.policy[ctrl.domain & ~ctrl.stop], int) // len(inputs), minlength=len(ks)
    )
    notes = (
        "durations (base periods) "
        + ", ".join(f"{k}: chosen in {n} cells" for k, n in zip(ks, used))
        + f"; base period {base:g}",
    )
    return Outcome(
        _summary(ctrl.guarantee), res, metrics, "winning cells", notes,
        record=_record(abst, view, base),
    )  # fmt: skip


def _record(abst, view, base):
    """The record: the joined abstraction related to the entry's system with durations
    (:func:`ddma.core.with_durations` of the registry's continuous-time system, each step
    the entry's base step repeated with the input held), on the grid's enabling box."""

    def make():
        from ..benchmarks import get
        from ..core import Box, NoRecord, is_continuous_time, restrict, with_durations

        try:
            ct = get(view.id).system
        except KeyError:
            ct = None
        if ct is None or not is_continuous_time(ct):
            return NoRecord("pending", "the entry's continuous-time system is not in the registry")

        def flow(x, u, t, w=None):
            k = int(round(float(t) / base))
            return _held(view.system.step, k)(x, u, w)

        S = with_durations(ct, abst.durations, flow=flow)
        # with_durations records a caller's flow as exact; the steps are the entry's base
        # step repeated, so they are exactly as good as that step's own link
        link = getattr(getattr(view.system, "time", None), "sampled_from", None)
        if link is None or link.scheme != "exact":
            import dataclasses

            from ..core.system.timedomain import SampledFrom

            how = "the entry's base step repeated with the input held" + (
                f" ({link.method})" if link is not None and link.method else ""
            )
            scheme = "numerical" if link is None else link.scheme
            new_link = SampledFrom(scheme, how, disturbance=S.time.sampled_from.disturbance)
            S = dataclasses.replace(S, time=dataclasses.replace(S.time, sampled_from=new_link))
        box = abst.domain if abst.domain is not None else Box(abst.X.lo, abst.X.hi)
        try:
            S = restrict(S, Box(box.lo, box.hi))
        except ValueError:
            S = restrict(S, Box(box.lo, box.hi), allow_larger=True)
        return abst.as_abstraction(S)

    return make
