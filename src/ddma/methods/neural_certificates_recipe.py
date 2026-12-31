"""A neural network as safety function with a linear feedback, in the safety task (the system is
known; :mod:`ddma.methods.neural_certificates`).

``ddma.neural_certificates.safety``: a linear feedback from the slopes in the middle of the safe
set, cut off at the input limits; a small network trained on simulated runs of this loop; the rule
``"expressions"`` of :func:`ddma.core.check_certificate` proves the largest level it can. No grid.

Applies to entries in discrete time whose safe set and input set are boxes, with at most three
states and with dynamics that run on Taylor models.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary
from ..comparison._core import register
from ..core import CertificateNotProven, Citation, LinearSystem
from ..core.builders import Scope
from .invariant_ellipsoids_recipe import _state_box

#: most states: the number of boxes of the proof grows with a power of it
MOST_STATES = 3
#: default widths of the hidden layers (options["nc_hidden"])
HIDDEN = (16,)


@dataclass(frozen=True, eq=False)
class NetworkController:
    """The proven ``certificate`` with its set and its input for the harness."""

    certificate: Any
    guarantee: Any

    def contains(self, x):
        """Whether the state(s) are in the set that is never left."""
        return self.certificate.contains(x)

    def safe_input(self, x):
        """The input at a state of the set, None outside."""
        x = np.asarray(x, float).reshape(-1)
        return self.certificate.problem.controller.answer(x) if self.contains(x) else None

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "network_controller",
            "certificate": self.certificate.to_dict(),
            "guarantee": self.guarantee.to_dict(),
        }


def _runs_on_models(s, X, U) -> bool:
    from ..core.expression_check import _step
    from ..numerics.taylor import EnclosureError, TaylorModel, taylor_variables

    if isinstance(s, LinearSystem):
        return True
    if not callable(getattr(s, "dynamics", None)):
        return False
    c, d = 0.5 * (X.lo + X.hi), 1e-3 * (X.hi - X.lo)
    n, m, k = X.dim, U.dim, int(s.n_w or 0)
    lo = np.concatenate([c - d, U.lo, np.zeros(k)])[None]
    hi = np.concatenate([c + d, U.lo, np.zeros(k)])[None]
    try:
        q = taylor_variables(lo, hi)
        y = _step(s, q[:, :n], q[:, n : n + m], q[:, n + m :])
        return isinstance(y, TaylorModel) and y.shape == (1, n)
    except EnclosureError:
        return True
    except (TypeError, ValueError, AttributeError, IndexError):
        return False


def _applies(view):
    why = _needs("safety", "bounded")(view)
    if why:
        return why
    s, U = view.system, view.sets.get("U")
    if s.n_x > MOST_STATES:
        return f"cuts the state set into boxes: at most {MOST_STATES} states"
    if not hasattr(view.spec.sets["safe"], "lo") or not s.n_u or not hasattr(U, "lo"):
        return "needs a box safe set and a box input set"
    if s.n_w and (s.disturbance is None or s.disturbance.support is None):
        return "needs a bounded disturbance"
    if not _runs_on_models(s, _state_box(view), U):
        return "needs dynamics written with NumPy operations that Taylor models know"
    return None


@register(
    "ddma.neural_certificates.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("edwards2024fossil", "Sec. 2.4"),
        Citation("so2024train", "Thm. 1"),
    ],
    parameters={
        "nc_hidden": f"options, widths of the hidden layers (tanh), default {HIDDEN}",
        "nc_iterations": "options, training iterations of 512 states, default 4000",
        "nc_boxes": "options, most boxes of one proof, default 20000",
        "controller": "quadratic regulator of the slopes in the middle of the safe set, cut off at "
        "the input limits; of four weights the one that keeps most simulated runs inside",
        "level": "of 60 the largest that is proven, 8 proofs at most for each of two networks",
    },
    description="one tanh network as safety function of a linear feedback for the KNOWN system, "
    "trained on simulated runs and proven at every state without a grid",
    access="model",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep(
                "training",
                "O(T B p): T iterations of B states, p numbers in the network",
                None,
                "derived: one forward and one backward pass per iteration",
            ),
            ComplexityStep(
                "check",
                "O(N p (n_x + n_w)^2) per level, N boxes",
                None,
                "derived: affine enclosures; N grows like (slope / margin)^(n_x + n_w)",
            ),
        )
    ),
)
def _neural_certificates_safety(view, ctx):
    from .neural_certificates import best_feedback, find_safe_set

    options = ctx.budget.options
    system = replace(view.system, state_space=_state_box(view), input_space=view.sets["U"])
    rng = ctx.rng("neural-certificates")
    try:
        controller = best_feedback(system, rng)
        found = find_safe_set(
            system,
            controller,
            rng=rng,
            hidden=tuple(options.get("nc_hidden", HIDDEN)),
            iterations=int(options.get("nc_iterations", 4000)),
            max_pieces=int(options.get("nc_boxes", 20_000)),
        )
    except CertificateNotProven as exc:
        why = f"no set was proven, which says nothing about the entry: {exc}"
        raise NotApplicable(why) from exc
    guarantee = found.safety(view.spec.sets["safe"])
    V = found.problem.V
    return Outcome(
        _summary(guarantee),
        NetworkController(found, guarantee),
        {"representation_size": V.n_parameters + 1 + controller.K.size + system.n_x + system.n_u},
        "numbers in the network, the level and the controller",
        (found.note,),
        record=lambda: found.as_abstraction(),
    )
