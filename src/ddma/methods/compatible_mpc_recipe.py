"""Catalogue recipe of :mod:`ddma.methods.compatible_mpc` (Makdesi, Girard and Fribourg,
ADHS 2024, online learning for safe MPC with compatible models; batch H1 of the comparison
entries).

Two methods of the ``online_control`` task (:mod:`ddma.comparison._online`), sharing the
offline stage: from the shared data, the over-approximation (ADHS eqs. (7)-(8),
``BoundedDerivativeModel(method="growth", local="slab")``), the compatible estimate (Sec.
4.2) and the maximal safety controller of the finite-state model (eq. (11), Prop. 3).

- ``ddma.compatible_mpc``: the ADHS scheme; at each step the MPC of Thm. 1, then the
  windowed update of both models (eqs. (9)-(10), (15)-(16)) and the growth of the safety
  controller (Alg. 1).
- ``ddma.compatible_mpc.frozen``: the same MPC with both models and the controller frozen
  at the start data (the baseline agreed with the maintainer on 2026-12-18; it learns
  nothing during the run).

The entry must declare its prior knowledge (:class:`~ddma.catalogue.Knowledge`): bounds on
the partial derivatives of the step map in z = (x, u) and the disturbance box, as ADHS
Sec. 2 assumes. The methods learn the increment f = x+ - x (known part g(x, u) = x, as in
ADHS Sec. 5); the state axes no increment depends on are the safety controller's free axes,
and periodic axes are taken from the knowledge.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, GuaranteeSummary, Outcome
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Box, Citation, NoRecord
from ..core.guarantee.builders import Scope, no_record_kinds, register_no_record_kind

ADHS = "makdesi2024online"
EJC = "makdesi2023safe"

if "learning_controller" not in no_record_kinds():
    register_no_record_kind(
        "learning_controller",
        "the result is a controller that keeps learning while it runs: its abstraction "
        "changes at every step, so no single record describes it",
    )

#: The learning rule of the reproduction (paper erratum 21; maintainer's choice of
#: 2026-12-18): the rate schedule of the authors' 2023 MATLAB code, with step 0.121.
LEARNING_RULE = {"schedule": "1/sqrt(1+k)", "step": 0.121}


def increment_form(k, n_x: int):
    """``(A_lo, A_hi, B_lo, B_hi, features)`` of the increment f = x+ - x from the knowledge
    ``k`` of the step map (its derivative bounds minus the identity in x), or a string (why
    not). ``features`` per output are the coordinates of z where the increment's derivative
    is not exactly 0 (where it can depend), as ADHS Sec. 5 models each output on its own
    variables."""
    if k is None or k.J_lo is None or k.J_hi is None or k.w_lo is None or k.w_hi is None:
        return "needs derivative and disturbance bounds (prior knowledge)"
    J_lo, J_hi = np.asarray(k.J_lo, float), np.asarray(k.J_hi, float)
    if J_lo.shape[0] != n_x:
        return "needs bounds on the derivatives of the state map"
    eye = np.hstack([np.eye(n_x), np.zeros((n_x, J_lo.shape[1] - n_x))])
    inc_lo, inc_hi = J_lo - eye, J_hi - eye
    feats = [
        list(map(int, np.flatnonzero((inc_lo[i] != 0) | (inc_hi[i] != 0)))) for i in range(n_x)
    ]
    if any(not f for f in feats):
        return "every output needs an unknown increment (a derivative bound that is not 0)"
    return inc_lo[:, :n_x], inc_hi[:, :n_x], inc_lo[:, n_x:], inc_hi[:, n_x:], feats


def _boxes(S):
    """The members of a union of boxes (or a box) as a list of boxes; None otherwise."""
    if S is None:
        return []
    members = getattr(S, "members", (S,))
    return list(members) if all(isinstance(m, Box) for m in members) else None


def _applies(view):
    from ..catalogue._knowledge import knowledge

    if view.n_u == 0:
        return "needs a controlled system"
    k = knowledge(view)
    why = increment_form(k, view.n_x)
    if isinstance(why, str):
        return why
    X, U = view.sets.get("X"), view.sets.get("U")
    if not (isinstance(X, Box) and isinstance(U, Box)):
        return "needs box state and input sets"
    if not (np.all(np.isfinite(X.lo)) and np.all(np.isfinite(X.hi))):
        return "needs a bounded state set X (the grid)"
    if _boxes(view.spec.sets.get("avoid")) is None:
        return "needs an avoid set that is a box or a union of boxes"
    if any(not isinstance(S, Box) for k, S in view.spec.sets.items() if k != "avoid"):
        return "needs box goal sets (the cost of ADHS Sec. 5 aims at a goal's centre)"
    if float(U.lo[0]) < 0:
        return "the cost of ADHS Sec. 5 needs the first input (the speed) to be >= 0"
    return None


def _cells(view, ctx):
    opts = ctx.budget.options
    per_axis = opts.get("cells_per_axis") or [ctx.budget.cells] * view.n_x
    inputs = opts.get("input_cells", ctx.budget.cells)
    inputs = [inputs] * view.n_u if np.ndim(inputs) == 0 else list(inputs)
    return [int(c) for c in per_axis], [int(c) for c in inputs]


def _free(X, obstacles):
    """``free(P) -> bool`` per row: in X and in no obstacle's interior."""

    def free(P):
        P = np.atleast_2d(P)
        ok = np.all((P >= X.lo) & (P <= X.hi), axis=1)
        for B in obstacles:
            ok &= ~np.all((P > B.lo) & (P < B.hi), axis=1)
        return ok

    return free


def _cost_for(X, horizon):
    """The cost of ADHS Sec. 5: sum over the horizon of the distance to the centre of the
    goal (on the coordinates where the goal is narrower than X) plus 1 / u_1 (u_1 the
    speed); ddma's indices i = 1..N (method page, Known issues)."""

    def cost_for(goal):
        lo, hi = np.asarray(goal.lo, float), np.asarray(goal.hi, float)
        axes = np.flatnonzero((lo > X.lo) | (hi < X.hi))
        c = 0.5 * (lo[axes] + hi[axes])

        def cost(Xp, Us):
            d = np.linalg.norm(Xp[:, 1:, :][:, :, axes] - c, axis=2).sum(1)
            return d + (1.0 / np.maximum(Us[:, :, 0], 1e-3)).sum(1)

        return cost

    return cost_for


def _build(view, ctx, learning: bool):
    import time

    from ..catalogue._knowledge import knowledge
    from ..core.finite_model.rectangular import RectangularPartition
    from .bounded_derivatives import BoundedDerivativeModel
    from .compatible_mpc import CompatibleModel, CompatibleMPC, IncrementSafety, LearningMPC
    from .data_abstraction import affine_bounds

    k = knowledge(view)
    n, m = view.n_x, view.n_u
    A_lo, A_hi, B_lo, B_hi, feats = increment_form(k, n)
    X, U = view.sets["X"], view.sets["U"]
    opts = ctx.budget.options
    cx, cu = _cells(view, ctx)
    Px = RectangularPartition.uniform(X.lo, X.hi, cx)
    Pu = RectangularPartition.uniform(U.lo, U.hi, cu)
    Xd, Ud, Xn = ctx.data()
    times = {}
    t0 = time.perf_counter()
    model = BoundedDerivativeModel.from_data(
        Xd, Ud, Xn, RectangularPartition.product(Px, Pu), A_lo, A_hi, B_lo, B_hi,
        w_lo=np.asarray(k.w_lo, float), w_hi=np.asarray(k.w_hi, float),
        g=lambda X_, U_: X_, g_bounds=affine_bounds(np.eye(n), np.zeros((n, m))),
        features=feats, method="growth", local="slab",
    )  # fmt: skip
    times["time_overapproximation_s"] = time.perf_counter() - t0
    rule = dict(opts.get("learning_rule", LEARNING_RULE))
    window = opts.get("window", 5)
    t0 = time.perf_counter()
    cm = CompatibleModel(model, window=window, sigma=opts.get("sigma", 2.5), **rule)
    cm.fit(Xd, Ud, Xn)
    times["time_estimate_offline_s"] = time.perf_counter() - t0
    obstacles = _boxes(view.spec.sets.get("avoid"))
    lo, hi = Px.cell_bounds(Px.all_indices())
    safe = np.ones(Px.n_cells, bool)
    for B in obstacles:
        safe &= ~np.all((hi > B.lo) & (lo < B.hi), axis=1)
    periodic = sorted((k.periodic or {}).keys())
    t0 = time.perf_counter()
    ctrl = IncrementSafety.from_model(model, Px, Pu, safe.reshape(Px.shape), periodic=periodic)
    times["time_safety_s"] = time.perf_counter() - t0

    def normalize(P):
        P = np.array(P, float, copy=True)
        for j, p in (k.periodic or {}).items():
            P[..., j] = X.lo[j] + np.mod(P[..., j] - X.lo[j], p)
        return P

    def sample_inputs(rng, M, N):
        return U.lo + rng.random((M, N, m)) * (U.hi - U.lo)

    horizon = int(opts.get("horizon", 5))
    mpc = CompatibleMPC(
        cm, ctrl, in_safe=_free(X, obstacles), cost=None, sample_inputs=sample_inputs,
        horizon=horizon, n_samples=int(opts.get("n_samples", 256)), normalize=normalize,
    )  # fmt: skip
    U_data = view.sets.get("U_data")

    def count_outside(u):
        # the authors' code restarts the rate count for inputs outside the offline data
        if U_data is None:
            return None
        return None if bool(np.all(U_data.contains(u[None]))) else "outside_offline_data"

    ctl = LearningMPC(
        mpc,
        _cost_for(X, horizon),
        ctx.rng("compatible-mpc-solver"),
        learning=learning,
        count_outside=count_outside,
        input_floor=np.r_[1e-3, np.full(m - 1, -np.inf)],
    )
    metrics = {
        "n_samples": len(Xd),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": int(Px.n_cells),
        "n_abstract_inputs": int(Pu.n_cells),
        **times,
    }
    return ctl, metrics


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "update",
            "O((2w+1)^n) cells per output and data point",
            Citation(ADHS, "Sec. 3.1, eqs. (9)-(10)"),
            "w the window; the estimate's gradient step adds O((2w+2)^n 2^n) (ddma's count)",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| + rounds |Q| b) pair checks",
            None,
            "ddma's box-sum fixed point (IncrementSafety), b = 64 inputs per batch",
        ),
    )
)

_PARAMETERS = {
    "cells": "options['cells_per_axis'] (default: budget cells per state axis)",
    "inputs": "options['input_cells'] (default: budget cells per input axis)",
    "window": "options['window'] (default 5: an 11 x 11 window as in ADHS Sec. 5)",
    "learning_rule": "options['learning_rule'] (default: the authors' code, step 0.121)",
    "horizon": "options['horizon'] (default 5)",
    "n_samples": "options['n_samples'] (default 256 sampled input sequences per step)",
}

_SOURCES = [Citation(ADHS, "Sec. 3-5, Alg. 1, Thm. 1"), Citation(EJC, "Thm. 1")]
_NOTE = (
    "offline stage from the shared data; the MPC's prediction is the compatible estimate "
    "and its first input is certified by the safety controller (ADHS Thm. 1)"
)


def _outcome(view, ctx, learning: bool):
    ctl, metrics = _build(view, ctx, learning)
    what = "learns during the run" if learning else "frozen at the start data"
    return Outcome(
        GuaranteeSummary.from_guarantee(ctl.guarantee),
        ctl,
        metrics,
        "controller domain cells",
        (f"{_NOTE}; {what}",),
        record=NoRecord(
            "learning_controller",
            "the finite-state model and its safety controller grow at every step of the run"
            if learning
            else "the same MPC without learning; its finite-state model is not kept as a record",
        ),
    )


@register(
    "ddma.compatible_mpc",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY,
    task="online_control",
    applies=_applies,
    sources=_SOURCES,
    parameters=_PARAMETERS,
    description="Makdesi-Girard-Fribourg 2024: safe MPC with an over-approximation and a "
    "compatible estimate learnt online (windowed updates), safety controller grown by "
    "Alg. 1 (ddma.methods.compatible_mpc)",
    version="1",
)
def _compatible_mpc(view, ctx):
    return _outcome(view, ctx, learning=True)


@register(
    "ddma.compatible_mpc.frozen",
    scope=Scope(time=("discrete",)),
    data_needs=ANY_TRUE_TRANSITIONS,
    complexity=COMPLEXITY,
    task="online_control",
    applies=_applies,
    sources=[Citation(EJC, "Thm. 1"), Citation(ADHS, "Sec. 3-4, Thm. 1")],
    parameters=_PARAMETERS,
    description="baseline of the online comparison: the MPC of ddma.compatible_mpc with "
    "both models and the safety controller frozen at the start data (no learning)",
    version="1",
)
def _compatible_mpc_frozen(view, ctx):
    return _outcome(view, ctx, learning=False)
