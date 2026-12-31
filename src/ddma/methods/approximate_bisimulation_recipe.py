"""Approximate bisimulation by projection (Girard and Pappas 2007) in the output
verification task (model-reduction track).

``ddma.approximate_bisimulation.k<r>`` (model track, r = 10, 20, 30, 40): project the
sampled entry on the invariant subspace of its ``r`` modes with the largest input-output
weight (:func:`ddma.methods.approximate_bisimulation.projection`, ``basis="modal"``), compute a
truncated quadratic bisimulation function with the same input and paired initial states
(:func:`ddma.methods.approximate_bisimulation.projection_bisimulation`, Lyapunov variant, the
discrete-time analogue of `girard2007constrained` Alg. 5.4 [elementary]) for each output
separately, and widen the exact output range of the projection by the precisions. With the
same input and paired initial states every output's bound holds along the same joint run,
so the per-output precisions hold together [elementary]. Attained values: the reduced
extremes moved inwards by the precision (the relation is two-sided: every run of the
projection is matched by a run of the entry with the same input).

The precision holds at every step (not only up to the horizon), like the peak bound of
``ddma.reduction.balanced_truncation.k<r>``; that is the like-for-like comparison.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..comparison._verification import horizon_steps
from ..core import Citation, Guarantee, ReachSetInclusion
from ..core.guarantee.builders import Scope
from .reachability import OutputRange, linear_output_range

GP07 = "girard2007constrained"


def _applies(order):
    def applies(view):
        try:
            import scipy  # noqa: F401
        except ImportError:
            return "needs SciPy"
        if order >= view.n_x:
            return f"order {order} is not below the state dimension {view.n_x}"
        return None

    return applies


def _register(order: int):
    @register(
        f"ddma.approximate_bisimulation.k{order}",
        scope=Scope(time=("discrete",), disturbance="none"),
        task="output_verification",
        applies=_applies(order),
        # 2: Lyapunov equations in a shared Schur basis (rounding-level changes, 2026-12-10)
        version="2",
        sources=(Citation(GP07, "Thm. 4.6, Thm. 5.3, Alg. 5.4"),),
        parameters={
            "order": order,
            "basis": "modal (largest input-output weight)",
            "certificate": "Lyapunov equation, 12 rates tried, smallest precision kept",
            "time": "discrete-time analogue [elementary]",
        },
        description=f"projection on {order} modes, truncated quadratic bisimulation function "
        "per output (Girard-Pappas 2007, discrete-time analogue), exact range of the "
        "projection widened by the precisions",
        access="model",
        complexity=Complexity(
            (
                ComplexityStep("projection", "O(n_x^3)", None, "derived: one eigendecomposition"),
                ComplexityStep(
                    "certificate",
                    "O(R p (n_x + r)^3)",
                    None,
                    "derived: one Lyapunov (Stein) equation of the joint system per rate "
                    "(R = 12) and output (p)",
                ),
                ComplexityStep(
                    "range", "O(N m r^2)", None, "derived: exact range of the projection"
                ),
            )
        ),
    )
    def run(view, ctx):
        from .approximate_bisimulation import projection, projection_bisimulation

        s = view.system
        X0, U = view.sets["X0"], view.sets["U"]
        N = horizon_steps(view)
        s = replace(s, initial=X0, input_space=U)
        proj = projection(s, order, basis="modal")
        r = proj.reduced
        rlo, rhi = linear_output_range(r.A, r.B, r.C, X0, U, N, T=proj.H)
        p = s.C.shape[0]
        eps, deps, family = np.zeros(p), [], []
        for i in range(p):
            si = replace(s, C=s.C[i : i + 1], D=s.D[i : i + 1], output_space=None)
            ri = replace(r, C=r.C[i : i + 1], D=r.D[i : i + 1], output_space=None)
            pi = replace(proj, system=si, reduced=ri)
            _, ab = projection_bisimulation(si, basis=pi, X0=X0, U=U, method="lyapunov")
            eps[i] = ab.delta
            rec = ab.as_abstraction()
            family.append(rec)
            deps.extend(rec.guarantees)
        g = Guarantee(
            ReachSetInclusion(horizon=N),
            depends_on=tuple(deps),
            note="exact range of the projection over H X0 and U, widened per output by the "
            "precision of a bisimulation function with the same input and paired initial "
            "states [elementary: the per-output bounds hold along one joint run]; attained "
            "values: the reduced extremes moved inwards by the precision",
        )
        res = OutputRange(
            rlo - eps, rhi + eps, rlo + eps, rhi - eps, guarantee=g,
            info={"epsilon": eps, "order": proj.order},
        )  # fmt: skip
        return Outcome(
            _summary(g),
            result=res,
            metrics={"representation_size": proj.order},
            representation="states of the projection",
            notes=("precision per output = " + ", ".join(f"{v:.3g}" for v in eps),),
            record=tuple(family),  # one approximate bisimulation per output
        )

    return run


for _k in (10, 20, 30, 40):
    _register(_k)
