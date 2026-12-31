"""Predictive control with tubes in the safety task (:mod:`ddma.methods.tube_predictive`).

``ddma.tube_predictive.safety``: Farjadnia et al. 2024 with ddma's error set, on the entry's data
and noise bound. The certified set is the polytope of :meth:`TubeDesign.starts
<ddma.methods.tube_predictive.TubeDesign.starts>`, with an input for every state in it; no grid.
The cost of a plan and the settling play no part in this task.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, GuaranteeSummary, Outcome
from ..catalogue._helpers import _needs, _summary
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Box, Citation, NoRecord
from ..core.guarantee.builders import Scope
from .matrix_zonotope_reachability_recipe import (
    MZ_DATA_CONSTRAINED,
    _linear_with_noise_box,
    _models,
)
from .tube_predictive import SOURCES, TubeNotFound, design_tube

#: most states: the corners of the tubes and of the hull are listed one by one
MAX_STATES = 3
#: default weight of the input in the gain (options["tube_input_weight"])
INPUT_WEIGHT = 0.01


class SafePolytope:
    """The safe starts for the harness; empty (``starts`` is None) when no tube fits."""

    def __init__(self, starts):
        self.starts = starts

    def contains(self, x):
        """Whether each row of ``x`` is a proven start."""
        x = np.atleast_2d(np.asarray(x, float))
        return np.zeros(len(x), bool) if self.starts is None else self.starts.contains(x)

    def safe_input(self, x):
        """The input at one state, None outside the set."""
        u, has = self.safe_inputs(x)
        return u[0] if has[0] else None

    def safe_inputs(self, x):
        """``(u, has)`` for all rows of ``x``."""
        x = np.atleast_2d(np.asarray(x, float))
        has = self.contains(x)
        u = np.zeros((len(x), 1 if self.starts is None else self.starts.inputs.shape[1]))
        if has.any():
            u[has] = self.starts.answer(x[has])
        return u, has

    @property
    def guarantee(self):
        """The guarantee of the safe starts, None for the empty set."""
        return None if self.starts is None else self.starts.guarantee


def _applies(view):
    why = _needs("safety", "bounded")(view) or _linear_with_noise_box(view)
    if why:
        return why
    if not 2 <= view.n_x <= MAX_STATES:
        return f"for two to {MAX_STATES} states"
    if not hasattr(view.sets["U"], "lo"):
        return "needs a box of inputs"
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        return "needs CVXPY (pip install ddma[sdp])"
    return None


@register(
    "ddma.tube_predictive.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=list(SOURCES),
    parameters={
        "data": f"options['mz_data'], default {MZ_DATA_CONSTRAINED} transitions",
        "horizon": "options['tube_steps'], default 10 steps",
        "input weight": f"options['tube_input_weight'], default {INPUT_WEIGHT}, relative to the "
        "sizes of the limits, for the quadratic regulator that gives the gain",
        "noise": "Z_w = the entry's noise box in state units",
    },
    description="Farjadnia et al. 2024 with the error set of R-0397: one nominal model, a tube for "
    "everything else, plans of the nominal model proven by check_plan's rule; the hull of the "
    "farthest starts, no grid",
    complexity=Complexity(
        (
            ComplexityStep(
                "error set",
                "2 n_x (n_x + 2^(n_x + n_u)) linear programs with n_x (n_x + n_u) unknowns",
                None,
                "derived for ddma: the constrained set of models at the corners of X x U",
            ),
            ComplexityStep(
                "safe starts",
                "O(N (n_x + n_u)^3) per step of the solver and per direction",
                Citation("farjadnia2024robust", "problem (12)"),
                "derived for ddma: one convex program with N (n_x + n_u) unknowns per "
                "direction, solved step by step in time; 16 directions with two states",
            ),
        )
    ),
    version="1",
)
def _tube_safety(view, ctx):
    models, W, T = _models(view, ctx, constrained=True)
    safe, U = view.spec.sets["safe"], view.sets["U"]
    options = ctx.budget.options
    X, U = Box(safe.lo, safe.hi), Box(U.lo, U.hi)
    x_size, u_size = (X.hi - X.lo) / 2, (U.hi - U.lo) / 2
    weight = float(options.get("tube_input_weight", INPUT_WEIGHT))
    try:
        design = design_tube(
            None, W, X, U, models=models, steps=int(options.get("tube_steps", 10)),
            Q=np.diag(x_size**-2.0), R=np.diag(weight * u_size**-2.0),
        )  # fmt: skip
        result = SafePolytope(design.starts())
        note = f"half-widths of the tube {np.round(design.tube.radius(), 5).tolist()}"
    except TubeNotFound as exc:
        result, note = SafePolytope(None), f"no result: {exc}"
    g = result.guarantee
    return Outcome(
        GuaranteeSummary("none") if g is None else _summary(g),
        result,
        {"n_samples": T,
         "representation_size": 0 if g is None else len(result.starts.vertices)},
        "corners of the certified set",
        (note, f"{T} transitions, noise bound from the entry's knowledge, no Jacobian used"),
        record=NoRecord(
            "no_abstract_system",
            "a nominal linear model with an error set, used for plans, not a finite abstraction",
        ),
    )  # fmt: skip
