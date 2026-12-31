"""The largest box that is kept, cut into pieces with one input each, in the safety task (the system
is known; :mod:`ddma.methods.monotone_mpc`).

``ddma.monotone_mpc.kept_box``: the last box of a plan (Assumption 3 of [heinlein2025robust]),
searched for alone. A nonlinear program places the box, its cuts and its inputs; the mixed-monotone
model of :mod:`ddma.methods.interval_reachability` proves them. The number of pieces does not
depend on a grid, but one box is a small family of sets: where the input does not reach every state
at once (position and speed), no box can be kept.

Applies to entries in discrete time whose safe set and input set are boxes, with known bounds on the
slopes and with dynamics that run on CasADi symbols.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import (
    Box,
    BoxUnion,
    CertificateNotProven,
    Citation,
    DataDrivenSystem,
    LinearSystem,
    barrier_decrease,
    check_certificate,
)
from ..core.guarantee.builders import Scope
from .invariant_ellipsoids_recipe import _state_box

#: most pieces of the box (options["kept_pieces"])
PIECES = 64


class KeptBox:
    """The proven box and its input for the harness; ``certificate`` is the
    :class:`~ddma.core.Certificate` that proves it."""

    def __init__(self, certificate, guarantee):
        self.certificate, self.guarantee = certificate, guarantee

    def contains(self, x):
        """Whether the state(s) lie in the box."""
        return self.certificate.contains(x)

    def safe_input(self, x):
        """The input at a state of the box, None outside."""
        x = np.asarray(x, float).reshape(-1)
        return self.certificate.problem.controller.answer(x) if self.contains(x) else None

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "kept_box",
            "certificate": self.certificate.to_dict(),
            "guarantee": self.guarantee.to_dict(),
        }


def _step(system):
    """The entry's step without disturbance, plus ``w`` in state units, on numbers or symbols."""
    n_w = int(getattr(system, "n_w", 0) or 0)
    if isinstance(system, LinearSystem):
        return lambda x, u, w: x @ system.A.T + u @ system.B.T + system.c + w
    return lambda x, u, w: system.dynamics(x, u, np.zeros((len(x), n_w))) + w


def _applies(view):
    why = _needs("safety", "bounded")(view) or _needs("jacobian")(view)
    if why:
        return why
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.w_lo is None:
        return "needs additive disturbance bounds (in state units)"
    U = view.sets.get("U")
    if not hasattr(view.spec.sets["safe"], "lo") or not hasattr(U, "lo") or not view.n_u:
        return "needs a box safe set and a box input set"
    try:
        import casadi  # noqa: F401
    except ImportError:
        return "needs CasADi (pip install casadi)"
    if not isinstance(view.system, LinearSystem) and not callable(
        getattr(view.system, "dynamics", None)
    ):
        return "needs the equations of the entry"
    return None


@register(
    "ddma.monotone_mpc.kept_box",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("heinlein2025robust", "Assumption 3, eq. (7)"),
        Citation("meyer2019tira", "eqs. (5), (6), (8)"),
    ],
    parameters={
        "kept_pieces": f"options, most pieces, default {PIECES}: every axis is cut in the same "
        "number of parts, at places that the program chooses",
        "room": "1e-6 of the width of each range, kept from every limit",
    },
    description="Heinlein, Subramanian and Lucia: one box cut into pieces with one input each, all "
    "pieces lead back into it; found by IPOPT for the KNOWN system, proven without a grid",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "search",
                "one nonlinear program with O(|S| (n_x + n_u)) unknowns, |S| pieces, three starts",
                Citation("heinlein2025robust", "Sec. II-D"),
                "no bound on the iterations of IPOPT",
            ),
            ComplexityStep(
                "check",
                "O(|S| n_x) evaluations of the step",
                None,
                "derived: two evaluations of the decomposition function per piece, n_x steps each",
            ),
        )
    ),
)
def _kept_box(view, ctx):
    from .interval_reachability import JacobianBounds, MixedMonotoneReachability
    from .monotone_mpc import BoxPlanner, decomposition_from_slopes

    k, n = knowledge(view), view.n_x
    f, X, U = _step(view.system), _state_box(view), view.sets["U"]
    W = Box(k.w_lo, k.w_hi)
    low, high = (np.asarray(J, float)[:, :n] for J in (k.J_lo, k.J_hi))
    most = int(ctx.budget.options.get("kept_pieces", PIECES))
    parts = max(1, int(np.floor(most ** (1 / n) + 1e-9)))
    d = decomposition_from_slopes(
        f, np.hstack([low, np.eye(n)]), np.hstack([high, np.eye(n)]), n_w=n
    )
    try:
        planner = BoxPlanner(
            d, state_space=X, input_space=U, disturbance=W,
            cuts=[(i, parts) for i in range(n)] if parts > 1 else (),
        )  # fmt: skip
    except (TypeError, AttributeError, RuntimeError, NotImplementedError) as exc:
        raise NotApplicable(f"the dynamics do not run on CasADi symbols: {exc}") from exc
    plan = planner.kept_box()
    if plan is None:
        raise NotApplicable(
            f"no box was found that is kept ({planner.status}), which says nothing about the entry"
        )
    slopes = JacobianBounds(
        low, high, np.eye(n), np.eye(n),
        origin=f"the entry's Jacobian bounds ({k.origin}); disturbance additive in state units",
    )  # fmt: skip
    model = MixedMonotoneReachability(f, slopes, (W.lo, W.hi))
    box, rule = plan.sets[0], plan.rules[0]
    try:
        proven = check_certificate(
            DataDrivenSystem(X, U, model=model), BoxUnion(box.lo, box.hi), barrier_decrease(0.0),
            rule,
        )  # fmt: skip
    except CertificateNotProven as exc:
        raise NotApplicable(f"the box found by IPOPT was not proven: {exc}") from exc
    result = KeptBox(proven, proven.safety(view.spec.sets["safe"]))
    return Outcome(
        _summary(result.guarantee),
        result,
        {"representation_size": rule.lo.size + rule.hi.size + rule.u_lo.size},
        "numbers in the pieces and their inputs",
        (f"{len(rule.lo)} pieces, {parts} per axis",),
        record=lambda: proven.as_abstraction(),
    )
