"""A finished controller in the safety task (:mod:`ddma.methods.given_controller`): the yardstick of
the comparison. Where an ordinary linear feedback is already safe from as many starts as the
controllers that the other methods search for, the entry can't tell these methods apart.

``ddma.given_controller.safety``: the controller in ``options["finished_controller"]``, or without
one a linear feedback from the slopes in the middle of the safe set, cut off at the input limits
(:func:`ddma.methods.neural_certificates.best_feedback`, of four weights the one that keeps most
simulated runs inside). It is checked on the grid of the other grid methods; the best controller of
the grid is their business and is left out here.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Box, CertificateNotProven, DiscreteTimeSystem
from ..core.guarantee.builders import Scope
from .given_controller import SOURCES, FinishedController, check_controller
from .interval_reachability_recipe import _dt_applies


class CheckedController:
    """The proven starts and the command for the harness; ``check`` is the
    :class:`~ddma.methods.given_controller.ControllerCheck`."""

    def __init__(self, check):
        self.check = check

    def contains(self, x):
        """Whether the controller is proven safe from the state(s)."""
        return self.check.contains(x)

    def safe_input(self, x):
        """The command at a state from which the controller is proven safe, None elsewhere. Only
        for a controller without memory."""
        if not self.contains(x)[0]:
            return None
        loop = self.check.loop
        y = np.asarray(x, float).reshape(1, -1) @ loop.reading.T
        return loop.controller.answer(np.zeros((1, 0)), y)[0][0]

    @property
    def guarantee(self):
        """The guarantee of the check."""
        return self.check.guarantee


def _applies(view):
    why = _dt_applies(view)
    if why:
        return why
    if not hasattr(view.sets.get("U"), "lo") or not hasattr(view.spec.sets["safe"], "lo"):
        return "needs a box of inputs and a box safe set"
    return None


@register(
    "ddma.given_controller.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=list(SOURCES),
    parameters={
        "finished_controller": "options, a FinishedController without memory that reads the state; "
        "default: quadratic regulator of the slopes in the middle of the safe set, cut off at the "
        "input limits; of four weights the one that keeps most simulated runs inside",
        "cells": "budget cells per state axis, uniform grid on X",
    },
    description="yardstick: a given controller, by default an ordinary linear feedback with "
    "limits, checked on the grid of the other methods; nothing is synthesised",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| n_x) evaluations of the step, one input",
                None,
                "derived: two evaluations of the decomposition function per cell, n_x steps each",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| T) for T rounds of the fixed point",
                None,
                "derived for ddma.safety with one input",
            ),
        )
    ),
)
def _given_controller_safety(view, ctx):
    from .neural_certificates import best_feedback

    k, plant = knowledge(view), view.system
    n, n_w = view.n_x, int(getattr(view.system, "n_w", 0) or 0)
    safe, X, U = view.spec.sets["safe"], view.sets["X"], view.sets["U"]

    def step(x, u, w):  # the entry's step without disturbance, plus w in state units
        return np.asarray(plant.step(x, u, np.zeros((len(x), n_w))), float) + w

    pushes = Box(k.w_lo, k.w_hi)
    system = DiscreteTimeSystem(
        step, Box(safe.lo, safe.hi), U, disturbance=pushes, n_w=n, time=plant.time
    )
    controller = ctx.budget.options.get("finished_controller")
    if controller is None:
        try:
            u = best_feedback(system, ctx.rng("finished-controller"))
        except (CertificateNotProven, np.linalg.LinAlgError) as exc:
            raise NotApplicable(f"no linear feedback to check: {exc}") from exc
        controller = FinishedController(
            u.K, d=u.u0 - u.K @ u.x0, limits=U, name="linear feedback with limits"
        )
    elif controller.n_memory:
        raise NotApplicable("the task asks for a controller without memory")
    slopes = tuple(np.hstack([J, np.eye(n)]) for J in (k.J_lo, k.J_hi))
    cells = [int(ctx.budget.cells)] * n
    found = check_controller(system, controller, safe, cells, slopes=slopes, X=X, inputs=None)
    result = CheckedController(found)
    return Outcome(
        _summary(result.guarantee),
        result,
        {"representation_size": controller.D.size + n, "n_abstract_states": found.cells.n_cells},
        "numbers in the feedback",
        (f"u = K x + d, K = {controller.D.tolist()}, d = {controller.d.tolist()}",),
        record=lambda: found.game.abstraction.as_abstraction(),
    )
