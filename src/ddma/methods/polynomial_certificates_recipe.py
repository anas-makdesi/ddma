"""One ellipsoid with a polynomial feedback, found and proven from noisy data, in the safety task
(data track; :mod:`ddma.methods.polynomial_certificates`).

``ddma.polynomial_certificates.safety``: the entry's transitions, its noise bound and a bound on the
degree of the polynomial give one polynomial system with an error; matrix inequalities at a few
states propose the ellipsoid and the feedback, and the rule ``"sos"`` of
:func:`ddma.core.check_certificate` proves them for every state in exact arithmetic. No grid.

Applies to polynomial entries in discrete time whose safe set and input set have 0 inside.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Box, Citation
from ..core.guarantee.builders import Scope

#: default number of transitions used (options["pc_data"])
PC_DATA = 100
#: bound used for the rounding of data without noise
ROUNDING = 1e-9


@dataclass(frozen=True, eq=False)
class EllipsoidController:
    """The proven ``certificate`` with its set :math:`V \\le` ``level`` and its input for the
    harness."""

    certificate: Any
    guarantee: Any
    level: float = 1.0

    def contains(self, x):
        """Whether the state(s) are in the set that is never left."""
        return self.certificate.contains(x, self.level)

    def safe_input(self, x):
        """The input at a state of the set, None outside."""
        x = np.asarray(x, float).reshape(-1)
        if not self.contains(x):
            return None
        return self.certificate.problem.controller.answer(x)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "ellipsoid_controller",
            "certificate": self.certificate.to_dict(),
            "level": self.level,
            "guarantee": self.guarantee.to_dict(),
        }


def _state_box(b) -> Box:
    S, X = b.spec.sets["safe"], b.sets.get("X")
    if X is None:
        return S
    return Box(np.maximum(S.lo, X.lo), np.minimum(S.hi, X.hi))


def _applies(view):
    why = _needs("safety", "bounded")(view)
    if why:
        return why
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.polynomial_degree is None:
        return "needs a polynomial entry with a known bound on its degree"
    if k.w_lo is None:
        return "needs a box bound on the additive noise in state units"
    U = view.sets.get("U")
    if not hasattr(U, "lo") or not hasattr(view.spec.sets["safe"], "lo"):
        return "needs a box input set and a box safe set"
    for S in (_state_box(view), U):
        if np.any(np.asarray(S.lo) >= 0) or np.any(np.asarray(S.hi) <= 0):
            return "needs 0 inside the safe set and the input set"
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        return "needs CVXPY (pip install ddma[sdp])"
    return None


@register(
    "ddma.polynomial_certificates.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[
        Citation("samari2024trajectory", "Thm. 3.5"),
        Citation("oumer2025datadriven", "Lem. 1, Def. 4"),
    ],
    parameters={
        "data": f"options['pc_data'], default {PC_DATA} (at least twice the monomials)",
        "monomials": "all of total degree at most the entry's polynomial_degree",
        "degree": "options['pc_degree'], default 0: u = K x with a constant K",
        "objective": "largest volume of {x : x'Px <= 1}",
        "noise": f"the entry's noise box, made larger by {ROUNDING:g} for the rounding of the data",
    },
    description="largest ellipsoid that is never left with one polynomial feedback, from noisy "
    "data (matrix inequalities, CVXPY), proven by sums of squares in exact arithmetic",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "model",
                "2 n_x m_a linear programs with m_a unknowns and 2 T rows, T transitions and m_a "
                "monomials",
                None,
                "derived: one upper and one lower bound per state and direction",
            ),
            ComplexityStep(
                "search",
                "O(q^3) per step of the solver, q = the number of unknowns in P and K",
                None,
                "derived: matrix inequalities at a growing list of states, one semidefinite "
                "program per round and factor kappa",
            ),
            ComplexityStep(
                "check",
                "O(b^6) per step of the solver, b = the number of monomials in one square",
                None,
                "derived: one semidefinite program with O(b^2) unknowns; then exact arithmetic",
            ),
        )
    ),
)
def _polynomial_certificates_safety(view, ctx):
    from .matrix_zonotope_nonlinear import MonomialBasis
    from .polynomial_certificates import find_controller, model_from_data

    k = knowledge(view)
    U, X = view.sets["U"], _state_box(view)
    basis = MonomialBasis.up_to_degree(view.n_x, U.dim, k.polynomial_degree)
    T = max(int(ctx.budget.options.get("pc_data", PC_DATA)), 2 * len(basis))
    Xd, Ud, Xn = ctx.data(min(T, ctx.budget.n_data))
    W = Box(np.asarray(k.w_lo, float) - ROUNDING, np.asarray(k.w_hi, float) + ROUNDING)
    model = model_from_data(Xd, W, basis, X, U, inputs=Ud, successors=Xn)
    degree = int(ctx.budget.options.get("pc_degree", 0))
    found = find_controller(model, degree=degree)
    guarantee = found.safety(view.spec.sets["safe"])
    n = view.n_x
    return Outcome(
        _summary(guarantee),
        EllipsoidController(found, guarantee),
        {
            "n_samples": len(Xd),
            "representation_size": n * (n + 1) // 2
            + sum(len(q.terms) for q in found.problem.controller.maps),
        },
        "numbers in P and K",
        (f"{len(Xd)} transitions, {len(basis)} monomials of degree <= {k.polynomial_degree}",),
        record=lambda: found.as_abstraction(),
    )
