"""Symbolic models of stable linear systems with control and disturbance labels (Pola and
Tabuada 2009, Def. 5.1, Thm. 5.2) in the safety task (model track).

``ddma.linear_symbolic.safety``: the entry's linear model (A, B, E and the disturbance
box), the infinity norm weighted by the Perron vector of |A| (so that the one-step
contraction factor is the spectral radius of |A|), a state lattice of about
(4 x budget cells)^n points, control and disturbance labels on lattices of half that
spacing, the smallest precision that (5.5) allows, and the maximal safety controller
refined through the relation. Discrete time and the weighted norm are ddma's [elementary]
steps (R-0043 page), so the guarantee is ``new_unproven``.

Applies only to linear entries (``LinearSystem`` in discrete time, safety, bounded X and
safe set, a disturbance box) whose |A| has spectral radius below 1, with at most 4 states.
"""

from __future__ import annotations

import numpy as np

from ..core import Box, Citation
from ..core.statespace import LinearSystem
from ._builtin import _needs, _summary
from ._core import Complexity, ComplexityStep, Outcome, register
from ._records import pending

MAX_N_X = 4
MAX_STATES = 200_000  # lattice points the run builds at most (the points per axis are capped)


def _support(sysm):
    dist = getattr(sysm, "disturbance", None)
    sup = getattr(dist, "support", dist)
    return sup if isinstance(sup, Box) else None


def _applies(b):
    sysm = b.system
    if not isinstance(sysm, LinearSystem):
        return "needs a linear system (A, B, E)"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    n = sysm.A.shape[0]
    if n > MAX_N_X:
        return f"lattice too large above {MAX_N_X} state dimensions"
    if sysm.E is not None and np.any(sysm.E) and _support(sysm) is None:
        return "needs the disturbance as a box"
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    from ..linear_symbolic import contraction_factor, perron_scale

    cf = contraction_factor(sysm.A, perron_scale(sysm.A))
    if cf >= 1:
        return f"|A| has spectral radius {cf:.3g} >= 1: no weighted infinity norm contracts"
    return None


@register(
    "ddma.linear_symbolic.safety",
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("pola2009symbolic", "Def. 5.1, Thm. 5.2"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "norm": "infinity norm weighted by the Perron vector s of |A| (contraction factor = "
        "spectral radius of |A|) [elementary]",
        "lattice": "state spacing eta_x with about (options['lattice_points'], default "
        "4 x budget cells, capped at 200000^(1/n))^n lattice points in X (z = x / s "
        "coordinates); control and disturbance label spacings eta_x / 2",
        "precision": "smallest eps with c eps + (eta_x + eta_u + eta_w) / 2 < eps ((5.5))",
        "labels": "control labels: lattice points within eta_u / 2 of B U (one LP each, "
        "with the input reaching the nearest point); disturbance labels: lattice points "
        "within eta_w / 2 of the box hull of E W",
        "time": "discrete-time analogue [elementary, R-0043]",
    },
    description="symbolic model of a stable linear system with control and disturbance "
    "labels (Pola-Tabuada 2009 Def. 5.1, Thm. 5.2; discrete-time analogue, weighted "
    "infinity norm), maximal safety controller refined through the relation",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "labels",
                "O(|A_lab|) LPs with 2 n_x rows and pieces m + 1 variables",
                None,
                "derived: one LP per candidate control label",
            ),
            ComplexityStep(
                "abstraction",
                "O(|L| |A_lab|): one successor box per lattice point and control label",
                None,
                "derived: the disturbance labels fold into one box (eta_w <= eta_x)",
            ),
            ComplexityStep(
                "synthesis",
                "O(|L| |A_lab| 2^n T)",
                None,
                "derived: greatest fixed point, box counts by prefix sums, T rounds",
            ),
        )
    ),
)
def _linear_symbolic_safety(view, ctx):
    from ..linear_symbolic import (
        build_linear_symbolic_model,
        linear_safety_controller,
        perron_scale,
    )

    sysm = view.system
    n = sysm.A.shape[0]
    X, U = view.sets["X"], view.sets["U"]
    S = view.spec.sets["safe"]
    E = sysm.E if sysm.E is not None else np.zeros((n, 1))
    W = _support(sysm) or Box(np.zeros(E.shape[1]), np.zeros(E.shape[1]))
    s = perron_scale(sysm.A)
    pts = float(ctx.budget.options.get("lattice_points", 4 * int(ctx.budget.cells)))
    pts = min(pts, MAX_STATES ** (1 / n))
    widths = (np.asarray(X.hi, float) - np.asarray(X.lo, float)) / s
    eta_x = float(np.prod(widths) ** (1 / n) / pts)
    model = build_linear_symbolic_model(
        sysm.A, sysm.B, E, U, W, X, eta_x=eta_x, eta_u=eta_x / 2, scale=s,
        c=getattr(sysm, "c", None),
    )  # fmt: skip
    ctrl = linear_safety_controller(model, S)
    metrics = {
        "n_samples": model.n_states * model.n_controls,
        "representation_size": ctrl.n_winning,
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_controls,
        # successor lattice points summed over the enabled (state, control label) pairs (an
        # upper bound when the disturbance labels keep separate boxes)
        "n_transitions": int(
            np.sum(np.prod(model.succ_hi - model.succ_lo + 1, axis=-1).sum(-1)[model.enabled])
        ),
        "precision_eps": model.eps,
        "contraction_factor": model.contraction,
    }
    notes = (
        f"contraction factor {model.contraction:.4g} in the weighted infinity norm (scale "
        f"{np.array2string(s, precision=3)}); eps = {model.eps:.4g}; {model.n_controls} "
        f"control and {model.n_disturbances} disturbance labels: the certified set is the "
        "union of the weighted infinity-norm balls of radius eps around winning lattice "
        "points",
    )
    rec = pending(
        "the Pola-Tabuada 2009 lattice model states its relation but has no system records yet"
    )
    return Outcome(
        _summary(ctrl.guarantee),
        ctrl,
        metrics,
        "winning lattice points",
        notes,
        record=rec,
    )
