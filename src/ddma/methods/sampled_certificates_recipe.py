"""One quadratic set with a linear feedback, proven from single steps and slope limits, in the
safety task (data track; :mod:`ddma.methods.sampled_certificates`).

``ddma.sampled_certificates.safety``: the entry's transitions, its bounds on the Jacobian of the map
and its noise box describe the unknown system. A linear fit proposes :math:`V = x^\\top P x` and
:math:`u = K x`, and the rule ``"samples"`` of :func:`ddma.core.check_certificate` proves the
largest level for every system that the bounds and the data allow. No grid.

Applies to entries in discrete time whose safe set and input set are boxes with 0 inside.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import (
    ANY_TRUE_TRANSITIONS,
    Box,
    CertificateNotProven,
    Citation,
    SystemFromSamples,
    TransitionData,
)
from ..core.guarantee.builders import Scope
from .polynomial_certificates_recipe import ROUNDING, _state_box

#: default number of transitions used (options["sc_data"])
SC_DATA = 1000
#: default largest number of boxes of one proof (options["sc_boxes"])
SC_BOXES = 50_000
#: most states: the number of boxes grows with a power of it
MOST_STATES = 4


def _applies(view):
    why = _needs("safety", "bounded")(view)
    if why:
        return why
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.J_lo is None:
        return "needs bounds on the Jacobian of the map"
    if k.w_lo is None:
        return "needs a box bound on the additive noise in state units"
    if view.n_x > MOST_STATES:
        return f"cuts the state set into boxes: at most {MOST_STATES} states"
    U = view.sets.get("U")
    if not hasattr(U, "lo") or not hasattr(view.spec.sets["safe"], "lo"):
        return "needs a box input set and a box safe set"
    for S in (_state_box(view), U):
        if (S.lo >= 0).any() or (S.hi <= 0).any():
            return "needs 0 inside the safe set and the input set"
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        return "needs CVXPY (pip install ddma[sdp])"
    return None


@register(
    "ddma.sampled_certificates.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[
        Citation("bobiti2016sampling", "Thm. III.4"),
        Citation("samari2026datadriven", "Thms. 2 and 7"),
    ],
    parameters={
        "data": f"options['sc_data'], default {SC_DATA}",
        "slopes": "the entry's bounds on the Jacobian of the map, as for the methods with "
        "bounded derivatives",
        "boxes": f"options['sc_boxes'], default {SC_BOXES}: most boxes of one proof",
        "noise": f"the entry's noise box, larger by {ROUNDING:g} for the rounding of the data",
        "P, K": "largest ellipsoid for a linear model fitted to the same data",
        "level": "halving, down to 2 % of the first level",
    },
    description="largest ellipsoid that is never left with u = K x, proven at every state from "
    "recorded steps and slope bounds; P and K from a linear fit (CVXPY)",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "search",
                "O(n_x^6) per step of the solver",
                None,
                "derived: one semidefinite program with O(n_x^2) unknowns for each of at most 5 "
                "sizes of the error box",
            ),
            ComplexityStep(
                "check",
                "O(B n_x (n_x + n_u) + B log T), B boxes, T transitions",
                None,
                "derived: 4 transitions per box, more where they fail; B grows like "
                "(slope / margin)^n_x",
            ),
        )
    ),
)
def _sampled_certificates_safety(view, ctx):
    from .polynomial_certificates_recipe import EllipsoidController
    from .sampled_certificates import find_controller

    k = knowledge(view)
    options = ctx.budget.options
    X, U, Y = ctx.data(min(int(options.get("sc_data", SC_DATA)), ctx.budget.n_data))
    W = Box(np.asarray(k.w_lo, float) - ROUNDING, np.asarray(k.w_hi, float) + ROUNDING)
    system = SystemFromSamples(
        _state_box(view), k.J_lo, k.J_hi, data=TransitionData(X, U, Y), input_space=view.sets["U"],
        disturbance=W,
    )  # fmt: skip
    try:
        found = find_controller(system, max_boxes=int(options.get("sc_boxes", SC_BOXES)))
    except CertificateNotProven as exc:
        why = f"no set was proven, which says nothing about the entry: {exc}"
        raise NotApplicable(why) from exc
    guarantee = found.safety(view.spec.sets["safe"])
    n = view.n_x
    return Outcome(
        _summary(guarantee),
        EllipsoidController(found, guarantee, found.problem.decrease.level),
        {"n_samples": len(X), "representation_size": n * (n + 1) // 2 + 1 + n * system.n_u},
        "numbers in P, the level and K",
        (f"{len(X)} transitions; {found.note}",),
        record=lambda: found.as_abstraction(),
    )
