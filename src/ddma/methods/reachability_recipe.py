"""Catalogue recipe of the exact linear output range (:mod:`ddma.methods.reachability`),
the reference of the ``output_verification`` task."""

from __future__ import annotations

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import (
    register,
)
from ..comparison._verification import LGG, horizon_steps
from ..core import (
    Citation,
    Guarantee,
    NoRecord,
    ReachSetInclusion,
)
from ..core.guarantee.builders import Scope
from .reachability import OutputRange, linear_output_range

# ----------------------------------------------------------------------------- methods

_RANGE_STEP = ComplexityStep(
    "range",
    "O(N m n_x^2)",
    None,
    "derived: N products of the m x n_x matrix C A^t with A (N horizon steps, m outputs)",
)


@register(
    "ddma.reachability.exact_linear_range",
    scope=Scope(time=("discrete",), disturbance="none"),
    task="output_verification",
    sources=(Citation(LGG, "Props. 1-2 (form of eq. (9))"),),
    description="exact output range of the full-order linear system (support functions of "
    "the discrete-time reachable sets): the reference of the model-reduction track",
    access="model",
    complexity=Complexity((_RANGE_STEP,)),
)
def _exact(view, ctx):
    s = view.system
    N = horizon_steps(view)
    lo, hi = linear_output_range(s.A, s.B, s.C, view.sets["X0"], view.sets["U"], N, D=s.D)
    g = Guarantee(
        ReachSetInclusion(horizon=N),
        sources=(Citation(LGG, "Props. 1-2 (form of eq. (9))"),),
        note="exact output range: support function of the discrete-time reachable set in "
        "the direction of each output row (Le Guernic and Girard 2010, Props. 1-2; the sum "
        "has the form of their eq. (9)) [elementary step]; attained at every step and output",
    )
    res = OutputRange(lo, hi, lo, hi, guarantee=g)
    return Outcome(
        _summary(g),
        result=res,
        metrics={"representation_size": s.A.shape[0]},
        representation="states of the model the range is computed on",
        record=NoRecord(
            "no_abstract_system",
            "the exact output range of the full system itself: the reference of the track, "
            "with no second system",
        ),
    )
