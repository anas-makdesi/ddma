"""Catalogue recipes of balanced truncation from data (Burohman et al. 2023;
:mod:`ddma.methods.data_balanced_truncation`) on the ``output_safety_control`` task.

The methods record the same trajectories as ``ddma.data_reduced_models.free_run``, find Gramians
that are valid for every system consistent with them, truncate, and plan the inputs on the reduced
model (:class:`~ddma.methods.data_balanced_truncation.ReducedPlanController`). They are on the
model track because they read the bound and the direction of the disturbance and the output of a
state; :math:`A`, :math:`B` and the constant term are never read."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..comparison._reduced_control import TASK, exact_reading
from ..comparison._verification import horizon_steps
from ..core import Box, Citation, Guarantee, NoRecord, SpecificationSatisfied
from ..core.builders import Scope
from ..numerics.certificates import CertificateError, sdp_available
from .data_balanced_truncation import (
    SOURCE,
    ReducedPlanController,
    consistent_linear_systems,
    data_balanced_truncation,
)
from .data_reduced_models_recipe import RUN_LENGTH, SAMPLES, _Nothing, _record_runs


def _applies(order: int):
    def applies(view):
        why = exact_reading(view)
        if why:
            return why
        if not sdp_available():
            return "needs CVXPY with an SDP solver (pip install ddma[sdp])"
        if order >= view.n_x:
            return f"order {order} does not reduce a plant with {view.n_x} states"
        return None

    return applies


def _register(order: int):
    @register(
        f"ddma.data_balanced_truncation.plan.k{order}",
        scope=Scope(time=("discrete",)),
        task=TASK,
        applies=_applies(order),
        sources=(Citation(SOURCE, "Theorems 1 and 2, Corollary 1"),),
        parameters={
            "order": order,
            "data": f"options['reduced_data'] transitions (default {SAMPLES}), runs of "
            f"{RUN_LENGTH} steps",
            "controller": "inputs planned on the reduced model by one linear program per initial "
            "state, plant read once",
        },
        description=f"balanced truncation to {order} states with Gramians that hold for every "
        "system consistent with recorded trajectories; specification shrunk by the bound of the "
        "output error at each step; input plan on the reduced model",
        access="model",
        complexity=Complexity(
            (
                ComplexityStep(
                    "Gramians",
                    "O(1) semidefinite programs: two, with n_x (n_x + 1) / 2 + 1 unknowns",
                    None,
                    "derived: matrix inequality of size 3 n_x + 2 n_u (or 3 n_x + 2 p)",
                ),
                ComplexityStep(
                    "certify one state",
                    "linear programs: one per initial state (N m variables, 2 N p constraints)",
                    None,
                    "derived: one linear program per initial state",
                ),
            )
        ),
    )
    def run(view, ctx):
        s = view.system
        T = int(ctx.budget.options.get("reduced_data", SAMPLES))
        X, U, Xn = _record_runs(view, ctx, T)
        W, safe, Ub = view.sets["W"], view.spec.sets["safe_output"], view.sets["U"]
        # w = E (centre + v), |v_i| <= h_i: E v v^T E^T <= n_w E diag(h^2) E^T (Cauchy-Schwarz);
        # the constant term, E centre included, is unknown: it is the matrix of one more input 1
        h = 0.5 * (W.hi - W.lo)
        D = len(h) * (s.E * h**2) @ s.E.T
        n, p = X.shape[1], s.C.shape[0]
        noise = np.zeros((n + p, n + p))
        noise[:n, :n] = T * D
        inputs = Box(np.append(Ub.lo, 1.0), np.append(Ub.hi, 1.0))
        record = NoRecord(
            "no_abstract_system",
            "the plan uses error bounds up to the horizon only; the pair of systems without a "
            "disturbance is DataBalancedTruncation.as_abstraction",
        )
        base = dict(
            sources=(Citation(SOURCE, "Theorems 1 and 2, Corollary 1"),), results=("R-0170",)
        )
        common = dict(representation="states of the reduced model", record=record)
        metrics = {"representation_size": order, "n_samples": T}
        try:
            data = consistent_linear_systems(
                X, np.column_stack([U, np.ones(T)]), Xn, X @ s.C.T, noise_energy=noise
            )
            model = data_balanced_truncation(data, order)
            x0 = view.sets["X0"]
            lo, hi = model.output_error_range(x0, inputs, horizon_steps(view), D)
        except CertificateError as exc:
            g = Guarantee(SpecificationSatisfied(TASK), note="empty: no state is certified", **base)
            note = f"no certificate: {exc}"
            return Outcome(
                _summary(g), result=_Nothing(g), metrics=metrics, notes=(note,), **common
            )
        g = Guarantee(
            SpecificationSatisfied(TASK),
            note="outputs of the runs from a certified state stay in the box for every system "
            "consistent with the data and every disturbance (R-0170, item 6: elementary)",
            **base,
        )
        err = float(np.max(np.maximum(-lo, hi)))
        return Outcome(
            _summary(g),
            result=ReducedPlanController(
                model, safe, inputs, horizon_steps(view), run_noise=D, constant=1, guarantee=g
            ),
            metrics={**metrics, "largest_error": err},
            notes=(f"error of the outputs at most {err:.3g} up to the horizon, from all of X0",),
            **common,
        )

    return run


for _r in (2, 3, 4):
    _register(_r)
