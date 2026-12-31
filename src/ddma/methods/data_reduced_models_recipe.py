"""Catalogue recipe of reduced models from data (Samari et al. 2025, 2026;
:mod:`ddma.methods.data_reduced_models`) on the ``output_safety_control`` task.

The method records its own trajectories through the entry's simulator, finds a steady operating
point with the output in the middle of the safe box, a reduced model with one state per output and
the interface, all from the data, and lets the reduced model run on its own
(:class:`~ddma.methods.data_reduced_models.FreeRunController`). It is on the model track because it
reads the output matrix and the disturbance's bound and direction; :math:`A`, :math:`B` and the
constant term are never read."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..comparison._reduced_control import TASK, exact_reading
from ..comparison._verification import horizon_steps
from ..core import Citation, Guarantee, NoRecord, SpecificationSatisfied
from ..core.guarantee.builders import Scope
from ..numerics.certificates import CertificateError, sdp_available
from .data_reduced_models import DISCRETE, FreeRunController, certified_reduced_model

#: transitions recorded (options["reduced_data"])
SAMPLES = 400
#: steps of one recorded trajectory
RUN_LENGTH = 10
#: reduced dynamics :math:`\\hat A = a I`: nearly constant, as in the source
A_HAT = 1.0 - 1e-6


def _transitions(ctx) -> int:
    """Transitions to record: options["reduced_data"]; under a sample limit at most the limit,
    in whole runs."""
    T = int(ctx.budget.options.get("reduced_data", SAMPLES))
    left = ctx.samples_left
    if left is None or -(-T // RUN_LENGTH) * RUN_LENGTH <= left:
        return T
    if left < RUN_LENGTH:
        raise NotApplicable(f"sample limit: one run of {RUN_LENGTH} steps takes more")
    return left // RUN_LENGTH * RUN_LENGTH


def _record_runs(view, ctx, T: int):
    """``T`` transitions in runs from uniform points of ``X0`` with inputs uniform in ``U``."""
    rng = ctx.rng("data-reduced-models")
    X0, U = view.sets["X0"], view.sets["U"]
    runs = -(-T // RUN_LENGTH)
    x = X0.sample(rng, runs)
    xs, us, xn = [], [], []
    for _ in range(RUN_LENGTH):
        u = U.sample(rng, runs)
        y = np.asarray(view.simulate(x, u), float)
        xs.append(x)
        us.append(u)
        xn.append(y)
        x = y
    return tuple(np.concatenate(a)[:T] for a in (xs, us, xn))


class _Nothing:
    """The result when no certificate was found: it certifies no state."""

    def __init__(self, guarantee):
        self.guarantee = guarantee

    def certified(self, x0):
        """False for every row."""
        return np.zeros(len(np.atleast_2d(x0)), bool)

    def controller_object(self):
        """No controller."""
        return None


def _applies(view):
    why = exact_reading(view)
    if why:
        return why
    if not sdp_available():
        return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
    if view.n_u < view.system.C.shape[0]:
        return "needs at least one input per output (each output gets its own reduced state)"
    return None


@register(
    "ddma.data_reduced_models.free_run",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=_applies,
    sources=(Citation(DISCRETE, "Thm. 2.4, Thm. 3.3"),),
    parameters={
        "order": "one state per output",
        "reduced dynamics": f"A_hat = {A_HAT} I",
        "data": f"options['reduced_data'] transitions (default {SAMPLES}), runs of {RUN_LENGTH} "
        "steps",
        "controller": "the reduced model runs without input, plant state measured at every step",
    },
    description="reduced model, interface and simulation function from recorded trajectories (no "
    "model identified), certified for every system consistent with the data; one state is "
    "certified by propagating the reduced model and the shrinking error radius",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "simulation function",
                "O(n_x^6.5) per rate tried",
                Citation(DISCRETE, "Section IV-B"),
                "the source's estimate for one semidefinite program of size 3 n_x + n_u",
            ),
            ComplexityStep("certify one state", "O(N p n_x)", None, "derived: N products"),
        )
    ),
)
def _free_run(view, ctx):
    s = view.system
    T = _transitions(ctx)
    X, U, Xn = _record_runs(view, ctx, T)
    W, safe, Ub = view.sets["W"], view.spec.sets["safe_output"], view.sets["U"]
    # w = E (centre + v), |v_i| <= h_i: E v v^T E^T <= n_w E diag(h^2) E^T (Cauchy-Schwarz);
    # E centre is part of the unknown constant term
    h = 0.5 * (W.hi - W.lo)
    D = len(h) * (s.E * h**2) @ s.E.T
    half = 0.5 * (safe.hi - safe.lo)
    p = len(half)
    N = horizon_steps(view)
    record = NoRecord(
        "no_abstract_system",
        "the controller follows single runs of the reduced model; the pair of systems itself is "
        "DataReducedModel.as_abstraction",
    )
    base = dict(sources=(Citation(DISCRETE, "Thm. 2.4, Thm. 3.3"),), results=("R-0155",))
    try:
        model = certified_reduced_model(
            X, U, Xn, A_HAT * np.eye(p), 1e-6 * np.eye(p),
            anchor=(s.C, np.eye(p)),
            x_hat_max=float(np.linalg.norm(half)),
            u_hat_max=1e-6,
            time="discrete",
            noise=D,
            operating_point=(s.C, 0.5 * (safe.lo + safe.hi)),
            feedback_max=0.25 * (Ub.hi - Ub.lo),
        )  # fmt: skip
    except CertificateError as exc:
        g = Guarantee(SpecificationSatisfied(TASK), note="empty: no state is certified", **base)
        return Outcome(
            _summary(g),
            result=_Nothing(g),
            metrics={"representation_size": p, "n_samples": T},
            representation="states of the reduced model",
            record=record,
            notes=(f"no certificate: {exc}. The data leave too many systems possible",),
        )
    g = Guarantee(
        SpecificationSatisfied(TASK),
        note="outputs and inputs of the runs from a certified state stay in their boxes for every "
        "system consistent with the data and every disturbance (R-0155, item 7: elementary)",
        **base,
    )
    err = model.coordinate_bounds(0.0, s.C)
    return Outcome(
        _summary(g),
        result=FreeRunController(model, s.C, safe, Ub, N, guarantee=g),
        metrics={
            "representation_size": p,
            "n_samples": T,
            "largest_error": float(err.max()),
        },
        representation="states of the reduced model",
        record=record,
        notes=(f"error of the outputs in the long run at most {err.max():.3g}",),
    )
