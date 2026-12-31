"""Catalogue recipes of data-driven reachability with matrix zonotopes (Alanwar et al. 2023,
:mod:`ddma.methods.matrix_zonotope_reachability`).

- ``ddma.matrix_zonotope.lti`` (``output_verification``): Alg. 1 of the source on the
  entry's data, the reachable sets over the whole horizon from ``X0`` with inputs in ``U``,
  (order reduction only on request), and the output bounds of each set. On the
  linear ARCH entries the data are exact (no noise), so the set of models is a single matrix
  and the run measures the zonotope propagation against the exact
  range and against the reduced models of the model-reduction track.
- ``ddma.matrix_zonotope.lti.safety`` (``invariant_set``): the one-step map of Alg. 1 as a
  successor oracle (:class:`~ddma.methods.matrix_zonotope_reachability.MatrixZonotopeOracle`;
  Thm. 1 with N = 1 from each cell), the grid abstraction of
  :func:`ddma.core.bound.oracles.build_oracle_abstraction` and the maximal safety controller, on
  the grid and input points of the other box-image methods
  (``ddma.interval_reachability.dt_mixed_monotone``). It uses data and the noise bound only,
  where those methods use the entry's Jacobian.

- ``ddma.matrix_zonotope.lti.constrained.safety`` (``invariant_set``): the same with Alg. 2's
  constrained set of models
  (:class:`~ddma.methods.matrix_zonotope_reachability.ConstrainedMatrixZonotopeOracle`), on
  the same grid and input points, by default with more of the entry's data (its set of
  models shrinks with more data, Alg. 1's does not). There is no output-range entry for Alg. 2: the
  linear ARCH entries have no noise, so both algorithms have the same single model.

The output-range recipe is on the model track only because it reads the entry's output map
:math:`y = C x + D u` (the question asked is about outputs) and simulates its own
trajectories from ``X0`` (the ARCH entries draw no data); :math:`A` and :math:`B` are never
read: they come from the data. All need a linear entry (the method's assumption, eq. (22)),
which the harness reads from the entry's knowledge (Jacobian
bounds that coincide); the method itself never uses them.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..comparison._verification import horizon_steps
from ..core import ANY_TRUE_TRANSITIONS, Citation, NoRecord, Zonotope
from ..core.guarantee.builders import Scope
from .matrix_zonotope_reachability import SOURCE

#: default reduction order of the reachable sets on the output-verification task (None: no
#: reduction; with Girard reduction to orders 5-20 the wrapping effect over the 2,000 steps of
#: the ARCH building entry blows the bounds up by about 1e11, see the method page)
ORDER = None
#: default number of transitions used (options["mz_data"]); Alg. 1's set of models does
#: not shrink with more data (see the method page), and its size grows with them
MZ_DATA = 100
#: most states for the output-range recipe (no order reduction there, see the docstring)
MAX_STATES = 100


def _linear_with_noise_box(view):
    """None when the entry is linear with a box noise bound in state units, else why not."""
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.J_lo is None or k.J_hi is None or not np.array_equal(k.J_lo, k.J_hi):
        return "needs a linear entry (the method assumes x+ = A x + B u + w, eq. (22))"
    if k.offset is not None:
        return "needs x+ = A x + B u + w without a constant term (eq. (22))"
    if k.w_lo is None:
        return "needs a box bound on the additive noise in state units (Z_w)"
    return None


def _n_data(view, ctx, factor: int = 2, default: int = MZ_DATA) -> int:
    nz = view.n_x + int(view.sets["U"].dim if "U" in view.sets else 0)
    return max(int(ctx.budget.options.get("mz_data", default)), factor * nz)


#: length of the simulated trajectories of the output-range recipe (the source's Sec. VI-A
#: uses trajectories of length 10)
TRAJECTORY_LENGTH = 10


def _trajectories(view, ctx, T: int):
    """``T`` transitions from trajectories of length :data:`TRAJECTORY_LENGTH` that start at
    uniform points of ``X0`` with inputs uniform in ``U`` (the data of the source's
    Sec. VI-A, drawn by the method through the entry's simulator)."""
    rng = ctx.rng("matrix-zonotope-trajectories")
    X0, U = view.sets["X0"], view.sets["U"]
    xs, us, xn = [], [], []
    while len(xs) < T:
        x = X0.sample(rng, 1)
        for _ in range(min(TRAJECTORY_LENGTH, T - len(xs))):  # no sample beyond T
            u = U.sample(rng, 1)
            x1 = np.asarray(view.simulate(x, u), float).reshape(1, -1)
            xs.append(x[0])
            us.append(u[0])
            xn.append(x1[0])
            x = x1
    return np.array(xs), np.array(us), np.array(xn)


def _models(view, ctx, simulate: bool = False, constrained: bool = False):
    from .matrix_zonotope_reachability import (
        consistent_models,
        consistent_models_constrained,
        noise_zonotope,
    )

    k = knowledge(view)
    if simulate:
        T = _n_data(view, ctx, 8)
        T = T if ctx.samples_left is None else min(T, ctx.samples_left)
        X, U, Xn = _trajectories(view, ctx, T)
    else:
        T = _n_data(view, ctx, default=MZ_DATA_CONSTRAINED if constrained else MZ_DATA)
        X, U, Xn = ctx.data(min(T, ctx.budget.n_data))
    W = noise_zonotope((np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)))
    build = consistent_models_constrained if constrained else consistent_models
    return build(X, W, U, Xn), W, len(X)


# ----------------------------------------------------------------------------- output range

_STEP = ComplexityStep(
    "reach step",
    "O(n_x (n_x + n_u) q p) per step, p the generators after reduction (order x n_x), q "
    "the model generators",
    Citation(SOURCE, "Remark 5"),
    "the source's count for one step of Alg. 1; N steps over the horizon",
)


def _ov_applies(view):
    why = _linear_with_noise_box(view)
    if why:
        return why
    if view.n_x > MAX_STATES:
        return (
            f"more than {MAX_STATES} states: without order reduction the zonotopes keep "
            "n_x + N n_u generators (too slow over the horizon), and with Girard reduction the "
            "wrapping effect blows the bounds up (see the method page)"
        )
    return None


@register(
    "ddma.matrix_zonotope.lti",
    scope=Scope(time=("discrete",)),
    task="output_verification",
    applies=_ov_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=(Citation(SOURCE, "Lemma 1, Thm. 1, Alg. 1"),),
    parameters={
        "data": f"options['mz_data'], default {MZ_DATA} (at least 8 (n_x + n_u)) transitions "
        f"from simulated trajectories of length {TRAJECTORY_LENGTH} starting in X0, inputs "
        "uniform in U (as the source's Sec. VI-A)",
        "order": "options['mz_order'], default None (no reduction); a number: Girard "
        "reduction to that order after every step",
        "noise": "Z_w = the entry's noise box in state units (zero on the ARCH entries)",
    },
    description="Alanwar et al. 2023, Alg. 1: the matrix zonotope of models consistent with "
    "the data, reachable zonotopes over the horizon (no order reduction by default), "
    "output bounds from their support functions",
    access="model",
    complexity=Complexity((_STEP,)),
    version="1",
)
def _lti_range(view, ctx):
    from ..core import Box
    from .matrix_zonotope_reachability import reach_guarantee, reach_step
    from .reachability import OutputRange

    M, W, T = _models(view, ctx, simulate=True)
    order = ctx.budget.options.get("mz_order", ORDER)
    order = None if order is None else float(order)
    N = horizon_steps(view)
    X0, U = view.sets["X0"], view.sets["U"]
    s = view.system
    C = np.atleast_2d(np.asarray(s.C, float))
    D = getattr(s, "D", None)
    D = None if D is None else np.atleast_2d(np.asarray(D, float))
    Uz = Zonotope.from_box(Box(U.lo, U.hi))
    dirs = np.vstack([C, -C])
    p = C.shape[0]
    hu = Uz.support(np.vstack([D, -D])) if D is not None and np.any(D) else np.zeros(2 * p)
    lo, hi = np.empty((N + 1, p)), np.empty((N + 1, p))
    R = Zonotope.from_box(Box(X0.lo, X0.hi))
    for k in range(N + 1):
        if k:
            R = reach_step(M, R, Uz, W, order=order)
        h = R.support(dirs)
        hi[k], lo[k] = h[:p] + hu[:p], -h[p:] - hu[p:]
    g = reach_guarantee(M, N, W, "1")
    res = OutputRange(lo, hi, guarantee=g, info={"order": order, "data": T})
    return Outcome(
        _summary(g),
        result=res,
        metrics={"n_samples": T, "representation_size": int(R.n_generators)},
        representation="generators of the last reachable zonotope",
        notes=(
            f"{T} transitions; {M.n_generators} model generators; "
            + ("no order reduction" if order is None else f"Girard reduction to order {order:g}")
            + "; output bounds from the support functions",
        ),
        record=NoRecord(
            "no_abstract_system",
            "reachable sets of the unknown system, computed with every model consistent with "
            "the data (a reach-set enclosure, no second system)",
        ),
    )


# ----------------------------------------------------------------------------- safety


def _safety_applies(view):
    from ..catalogue._helpers import _needs

    why = _needs("safety", "bounded")(view) or _linear_with_noise_box(view)
    if why:
        return why
    if float(ctx_cells(view)) ** view.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


def ctx_cells(view):
    """Cells per axis of the shared grid (as the other box-image methods)."""
    from ..catalogue._helpers import ctx_cells as cells

    return cells(view)


@register(
    "ddma.matrix_zonotope.lti.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_safety_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[
        Citation(SOURCE, "Lemma 1, Thm. 1, Alg. 1"),
        Citation("meyer2021interval", "Sec. 10.1, eq. (10.2)"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "data": f"options['mz_data'], default {MZ_DATA} (at least 2 (n_x + n_u)) transitions",
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included (as ddma.interval_reachability.dt_mixed_monotone)",
        "noise": "Z_w = the entry's noise box in state units",
    },
    description="Alanwar et al. 2023, Alg. 1 with N = 1 as a successor oracle: interval hull "
    "of M_Sigma (cell x {u}) + Z_w per cell and input point, grid abstraction, maximal safety "
    "controller",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|Q| |P| q n_x (n_x + n_u)): the hull of one product per (cell, input point)",
                Citation(SOURCE, "Remark 5"),
                "closed-form interval hull of the product (ddma), q model generators",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T) for T rounds of the fixed point",
                None,
                "derived for ddma.safety; T is at most the number of cells",
            ),
        )
    ),
    version="2",
)
def _lti_safety(view, ctx):
    from .matrix_zonotope_reachability import MatrixZonotopeOracle

    M, W, T = _models(view, ctx)
    return _safety_outcome(
        view, ctx, MatrixZonotopeOracle(M, W), T, "ddma.matrix_zonotope.lti.safety"
    )


def _safety_outcome(view, ctx, oracle, T: int, method_name: str, note: str = ""):
    """The grid abstraction of ``oracle`` on the shared grid and input points and its maximal
    safety controller."""
    from ..core.bound.oracles import build_oracle_abstraction
    from .mixed_monotone import safety_controller

    X, U = view.sets["X"], view.sets["U"]
    cells = int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    inputs = input_points(U, k_u)
    abst = build_oracle_abstraction(oracle, X, inputs, [cells] * view.n_x, method_name=method_name)
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": T,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"{T} transitions, {oracle.models.n_generators} model generators{note}; "
        f"{abst.n_inputs} input points; "
        "noise bound Z_w from the entry's knowledge, no Jacobian used",
    )
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


#: default number of transitions of the constrained entry: Alg. 2's set of models shrinks with
#: more data (unlike Alg. 1's)
MZ_DATA_CONSTRAINED = 300
#: default nodes per axis of X x U where Alg. 2's linear programs are solved
MZ_NODES = 3


@register(
    "ddma.matrix_zonotope.lti.constrained.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_safety_applies,
    data_needs=ANY_TRUE_TRANSITIONS,
    sources=[
        Citation(SOURCE, "Alg. 2, Thm. 2, Prop. 2"),
        Citation("meyer2021interval", "Sec. 10.1, eq. (10.2)"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        "data": f"options['mz_data'], default {MZ_DATA_CONSTRAINED} (at least 2 (n_x + n_u)) "
        "transitions; more data give a smaller set of models",
        "nodes": f"options['mz_nodes'], default {MZ_NODES}: points per axis of X x U where the "
        "linear programs are solved, interpolated in between (an upper bound)",
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included (as ddma.interval_reachability.dt_mixed_monotone)",
        "noise": "Z_w = the entry's noise box in state units",
    },
    description="Alanwar et al. 2023, Alg. 2 with N = 1 as a successor oracle: box around "
    "N_Sigma (cell x {u}) + Z_w per cell and input point, with the "
    "constrained set of models; grid abstraction, maximal safety controller",
    complexity=Complexity(
        (
            ComplexityStep(
                "linear programs",
                "2 n_x (n_x + k^(n_x + n_u)) linear programs with n_x (n_x + n_u) unknowns and "
                "2 q constraints, k nodes per axis (box noise)",
                None,
                "derived for ddma: entry bounds and support values at the nodes, q model "
                "generators",
            ),
            ComplexityStep(
                "abstraction",
                "O(|Q| |P| n_x 2^(n_x + n_u)): one interpolation per (cell, input point)",
                None,
                "derived for ddma",
            ),
            ComplexityStep(
                "synthesis",
                "O(|Q| |P| T) for T rounds of the fixed point",
                None,
                "derived for ddma.safety; T is at most the number of cells",
            ),
        )
    ),
    version="2",
)
def _lti_constrained_safety(view, ctx):
    from .matrix_zonotope_reachability import ConstrainedMatrixZonotopeOracle

    N, W, T = _models(view, ctx, constrained=True)
    X = view.sets["X"]
    k_u = int(ctx.budget.options.get("input_cells", ctx.budget.cells))
    points = np.atleast_2d(input_points(view.sets["U"], k_u))  # also for a finite input set
    nodes = int(ctx.budget.options.get("mz_nodes", MZ_NODES))
    oracle = ConstrainedMatrixZonotopeOracle(
        N,
        W,
        np.concatenate([X.lo, points.min(axis=0)]),
        np.concatenate([X.hi, points.max(axis=0)]),
        nodes=nodes,
    )
    return _safety_outcome(
        view, ctx, oracle, T, "ddma.matrix_zonotope.lti.constrained.safety",
        f", {N.n_constraints} constraints, linear programs at {nodes} points per axis",
    )  # fmt: skip
