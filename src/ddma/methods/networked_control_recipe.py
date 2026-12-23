"""Control over a network (Zamani, Mazo, Khaled and Abate 2018) in the comparison harness.

``ddma.networked.reach`` (model track, task ``reach_avoid``): the grid abstraction of
``ddma.symbolic.flow_bound`` (Reissig et al. 2017, Defs. VIII.2-VIII.3, Thm. VIII.4), then the
reach-avoid game over a network with bounded delays (`zamani2018symbolic`, Sec. 6.2; R-0149).
The entry itself has no network. The harness runs the controller behind one whose packets all
take the largest delay, so the numbers show what the delays cost against
``ddma.symbolic.flow_bound`` on the same grid.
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
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.builders import Scope
from .grid_reach import FRR_SOURCE, build_flow_bound_abstraction

NETWORK_SOURCE = Citation("zamani2018symbolic", "(4.6), Sec. 5.1, Sec. 6.2")

#: largest number of pairs (state of the game, input)
MAX_PAIRS = 5e7


def _needs_no_disturbance(view):
    why = _needs_flow_and_boxes(view)
    if why is not None:
        return why
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    if W is not None and np.any(np.asarray(W.hi, float) > np.asarray(W.lo, float)):
        return (
            "needs a plant without disturbance: the present state is computed from an old "
            "packet (zamani2018symbolic, Remark 6.2)"
        )
    return None


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P| n_x^3 + |Q| |P| n_x) plus |Q| |P| simulations",
            None,
            "as ddma.symbolic.flow_bound",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P|^(d + 1) T) for T rounds of the fixed point and an input delay of d periods",
            None,
            "derived for ddma.methods.networked_control (one round of the plain game per word "
            "of d inputs)",
        ),
    )
)


@register(
    "ddma.networked.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_no_disturbance,
    sources=[FRR_SOURCE, NETWORK_SOURCE],
    parameters={
        "cells": "the shared reach grid (as ddma.symbolic.flow_bound)",
        "inputs": "the shared input points (as ddma.symbolic.flow_bound)",
        "network_delays": "options['network_delays'] = (sensor, actuator), the largest delays in "
        "sampling periods (default (1, 1))",
    },
    description="Zamani, Mazo, Khaled, Abate 2018 on the model track "
    "(ddma.methods.networked_control): the grid abstraction of ddma.symbolic.flow_bound "
    "controlled over a network with bounded delays; the held first input is the one nearest 0",
    access="model",
    complexity=COMPLEXITY,
    version="1",
)
def _networked_reach(view, ctx):
    from .networked_control import NetworkDelays, network_reach_avoid

    s_max, a_max = ctx.budget.options.get("network_delays", (1, 1))
    delays = NetworkDelays((min(1, s_max), s_max), (min(1, a_max), a_max))
    X = view.sets["X"]
    Xp, inputs, (cells, centred) = reach_grid(view, ctx)
    pairs = float(np.prod(np.asarray(cells, float))) * float(len(inputs)) ** (a_max + 1)
    if pairs > MAX_PAIRS:
        raise NotApplicable(
            f"{pairs:.2g} pairs (cell, {a_max} inputs on their way, input), "
            f"more than {MAX_PAIRS:.0g}"
        )
    k = knowledge(view)
    system = view.system
    W = system.disturbance.support if system.disturbance is not None else None
    w = np.zeros(system.n_w or 0) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    abst = build_flow_bound_abstraction(
        system.step, X, inputs, k.flow, cells, w, k.growth_bound, centred, clip=is_clipped(Xp)
    )

    def step(x, u):
        return np.asarray(system.step(x[None], np.asarray(u, float)[None], w[None]), float)[0]

    avoid = _cells_meeting(abst, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(abst, view.spec.sets["target"]) & ~avoid
    points = np.asarray(abst.U.points, float)
    held = int(np.argmin(np.linalg.norm(points, axis=1)))
    c = network_reach_avoid(abst, delays, target, avoid, step=step, initial_input=held)
    metrics = {
        "n_samples": abst.n_states * abst.n_inputs,
        "representation_size": int(c.controller.domain.sum()),
        "n_abstract_states": c.game.n_states,
        "n_abstract_inputs": c.game.n_inputs,
        "n_transitions": c.game.n_transitions(),
    }
    notes = (
        f"every packet takes {s_max} (state) and {a_max} (input) periods; the first "
        f"{s_max + a_max} periods hold u = {np.array2string(points[held], precision=3)}",
    )
    return Outcome(
        _summary(c.guarantee), c, metrics, "winning cells", notes, record=grid_record(abst, view)
    )
