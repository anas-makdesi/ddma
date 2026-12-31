"""The largest ellipsoid that is never left, with a linear feedback, in the safety task (model
track; :mod:`ddma.methods.invariant_ellipsoids`).

``ddma.invariant_ellipsoids.safety``: the entry's linear model and its disturbance set; one
semidefinite program per factor ``alpha`` proposes the ellipsoid and the gain, and the rule
``"matrix"`` of :func:`ddma.core.check_certificate` proves them in exact arithmetic. No grid, so the
number of states hardly matters; but one ellipsoid with one linear feedback is a small family, and
the set is smaller than what a grid can find in few dimensions.

Applies to linear entries in discrete time whose safe set and input set have 0 inside.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary
from ..comparison._core import register
from ..core import Box, Citation
from ..core.guarantee.builders import Scope
from ..core.system.statespace import LinearSystem


def _state_box(b) -> Box:
    S, X = b.spec.sets["safe"], b.sets.get("X")
    if X is None:
        return S
    return Box(np.maximum(S.lo, X.lo), np.minimum(S.hi, X.hi))


def _applies(b):
    s = b.system
    if not isinstance(s, LinearSystem):
        return "needs a linear system (A, B, E)"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    if np.any(s.c):
        return "needs a linear system without a constant"
    if s.n_w and (s.disturbance is None or s.disturbance.support is None):
        return "needs a bounded disturbance"
    box, U = _state_box(b), b.sets.get("U")
    if s.n_u and not hasattr(U, "lo"):
        return "needs a box input set"
    for S in (box, U) if s.n_u else (box,):
        if np.any(np.asarray(S.lo) >= 0) or np.any(np.asarray(S.hi) <= 0):
            return "needs 0 inside the safe set and the input set"
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        return "needs CVXPY (pip install ddma[sdp])"
    return None


@register(
    "ddma.invariant_ellipsoids.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("fochesato2025synthesis", "(8), Thm. 3.3"),
        Citation("dogadin2024optimal", "Thm. 1"),
    ],
    parameters={
        "alpha": "factor of V+ <= alpha V + 1 - alpha: 14 values on (0, 1), then a closer look",
        "objective": "largest volume of {x : x'Px <= 1}",
        "limits": "state box and u = Kx in the input box on the whole ellipsoid",
    },
    description="largest ellipsoid that is never left with one linear feedback (matrix "
    "inequalities, CVXPY), proven in exact arithmetic",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "search",
                "O(p^3) per step of the solver and per alpha, p = n (n + 1) / 2 + m n",
                None,
                "derived: one semidefinite program with the unknowns X = P^-1 and Y = K X, "
                "matrices with O(n + m) rows, dense linear algebra",
            ),
            ComplexityStep(
                "check",
                "O(n^3) operations on whole numbers",
                None,
                "derived: one factorisation of a matrix with 1 + n + n_w rows",
            ),
        )
    ),
)
def _invariant_ellipsoids_safety(view, ctx):
    from .invariant_ellipsoids import largest_ellipsoid

    system = replace(view.system, state_space=_state_box(view), input_space=view.sets.get("U"))
    alpha = ctx.budget.options.get("alpha")
    found = largest_ellipsoid(system, design=system.n_u > 0, alpha=alpha)
    guarantee = found.certificate.safety(view.spec.sets["safe"], level=found.level)
    n = system.n_x
    return Outcome(
        _summary(guarantee),
        replace(found, guarantee=guarantee),
        {"representation_size": n * (n + 1) // 2 + system.n_u * n, "alpha": found.alpha},
        "numbers in P and K",
        (f"V+ <= {found.alpha:.4g} V + {1 - found.alpha:.4g} at every state",),
        record=lambda: found.certificate.as_abstraction(found.level),
    )
