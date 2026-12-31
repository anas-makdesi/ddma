"""Catalogue recipes of the sampled alternating bisimulation functions of Lavaei and Frazzoli
2023 (:mod:`ddma.methods.sampled_bisimulation`), safety task.

- ``ddma.sampled_bisimulation.iid.safety``: i.i.d. uniform samples, confidence
  :math:`1 - \\beta` (the source's setting, with the ball probability of Lavaei 2023);
- ``ddma.sampled_bisimulation.grid.safety``: the same number of samples on a grid, no
  confidence needed (Samari et al. 2026, Thm. 2, second case).

Both take the Lipschitz constant of the step map from the entry's Jacobian bounds: the largest
spectral norm over the vertices of the interval matrix (the norm is convex).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _needs, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope

MAX_N_X = 3


def _applies(b):
    why = _needs("safety", "bounded", "jacobian")(b)
    if why:
        return why
    k = knowledge(b)
    if k.w_lo is None or np.any(np.asarray(k.w_lo) != 0) or np.any(np.asarray(k.w_hi) != 0):
        return "needs a system without disturbance"
    if k.J_lo.shape[0] > MAX_N_X:
        return f"too many samples above {MAX_N_X} state dimensions"
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return None


def _run(view, ctx, sampling):
    from ..catalogue._records import concrete_of
    from ..core import DiscreteTime, NoRecord
    from .incremental_stability import interval_vertices
    from .sampled_bisimulation import GAMMAS, P_MAX, build_sampled_model, safety_controller

    k = knowledge(view)
    n = view.n_x
    J = interval_vertices(k.J_lo[:, :n], k.J_hi[:, :n])
    L_f = float(max(np.linalg.norm(v, 2) for v in J))
    X, U = view.sets["X"], view.sets["U"]
    opts = ctx.budget.options
    cells = int(opts.get("bisimulation_cells", ctx.budget.cells))
    per_axis = int(opts.get("samples_per_axis", (4 if n < 3 else 2) * cells))
    inputs = input_points(U, int(opts.get("input_cells", 5)))

    def step(x, u):
        return view.simulate(x, np.tile(np.asarray(u, float), (len(x), 1)))

    iid = sampling == "iid"
    # under a sample limit: fewer samples, the same cells (their centres are run too)
    samples = wanted = per_axis**n if iid else per_axis
    if ctx.samples_left is not None and iid:
        most = max(ctx.samples_left // len(inputs) - cells**n, 1)
        samples = ctx.fit_design(lambda k: (k + cells**n) * len(inputs), (wanted, most))
    elif ctx.samples_left is not None:
        samples = ctx.fit_design(lambda k: (k**n + cells**n) * len(inputs), range(per_axis, 0, -1))
    try:
        model = build_sampled_model(
            step, X, inputs, cells, L_f, sampling=sampling, samples=samples,
            beta=float(opts.get("beta", 0.01)),
            gammas=opts.get("gammas", GAMMAS),
            p_max=opts.get("p_max", P_MAX),
            rng=ctx.rng("bisimulation-samples") if iid else None,
        )  # fmt: skip
    except ValueError as e:
        if samples == wanted:
            raise
        raise NotApplicable(f"sample limit: with {samples:,} samples: {e}") from None
    ctrl = safety_controller(model, view.spec.sets["safe"])
    diag = float(np.linalg.norm(np.asarray(X.hi, float) - np.asarray(X.lo, float)))
    notes = (
        f"precision {model.eps:.3g} (Euclidean) on a state set of diameter {diag:.3g}; gamma = "
        f"{model.gamma:g}, margin {model.margin:.3g} on {model.n_samples} samples per input, "
        f"Lipschitz constant of the step {L_f:.4g} from {k.origin}",
    )
    metrics = {
        "n_samples": model.n_simulations,
        "representation_size": ctrl.n_winning,
        "n_abstract_states": model.n_states,
        "n_abstract_inputs": model.n_inputs,
        "n_transitions": int(np.sum(model.successor >= 0)),
        "precision_eps": model.eps,
    }

    def rec():
        system = concrete_of(view)
        if system is None:
            from ..core.system.systems import UnknownSystem

            time = view.time if view.time is not None else DiscreteTime()
            try:
                system = UnknownSystem(X, U, time=time)
            except (TypeError, ValueError) as e:  # pragma: no cover - a set the record refuses
                return NoRecord(str(e))
        return model.as_abstraction(system)

    return Outcome(_summary(ctrl.guarantee), ctrl, metrics, "winning cells", notes, record=rec)


_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|P| (N + |Q|) c_f): each of N samples and each cell centre once per input",
            None,
            "derived; for a fixed precision N grows as eps^(-2 n_x) (margin proportional to "
            "eps^2, covering radius N^(-1/n_x))",
        ),
        ComplexityStep(
            "certificate",
            "O(R (N / 64) |Q| |P| n_x^2) + R small linear programs, for R rounds of cutting planes",
            None,
            "derived: per (gamma, p_max) one linear program with n_x (n_x + 1) / 2 + 1 unknowns "
            "and N |Q| |P| constraints; each round scans blocks of 64 samples against every cell",
        ),
        ComplexityStep(
            "synthesis", "O(|Q| |P| T)", None, "derived: greatest fixed point, T rounds"
        ),
    )
)

_PARAMETERS = {
    "cells": "options['bisimulation_cells'] (default: budget cells) per axis",
    "samples": "options['samples_per_axis'] (default 4 x cells, 2 x cells in three "
    "dimensions): that number per axis on a grid, or its n_x-th power drawn at random; each "
    "run once per input",
    "function": "V = d' P d, I <= P <= p_max I (diagonal dominance), no constant term",
    "gamma, p_max": "best of all pairs of options['gammas'] (default 10 values, 0.05 to "
    "0.99) and options['p_max'] (default 1, 2, 4)",
    "lipschitz": "largest spectral norm of the entry's state Jacobian bounds",
    "inputs": "options['input_cells'] (default 5) points per input axis, ends included",
}
_SOURCES = [
    Citation("lavaei2023datadriven", "Def. 3.1, Thm. 3.3, Sec. 4, Thm. 5.1"),
    Citation("samari2026datadriven", "Thm. 2"),
]


@register(
    "ddma.sampled_bisimulation.iid.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *_SOURCES,
        Citation("lavaei2023symbolic", "Lemma 5.2"),
        Citation("mohajerinesfahani2015performance", "Thm. 4.1, Prop. 3.8"),
    ],
    parameters={**_PARAMETERS, "beta": "options['beta'], default 0.01"},
    description="symbolic model with an alternating bisimulation function fitted on i.i.d. "
    "samples (Lavaei and Frazzoli 2023, ddma's quadratic form and checked margin), maximal "
    "safety controller refined through the relation",
    access="simulator",
    complexity=_COMPLEXITY,
)
def _iid_safety(view, ctx):
    return _run(view, ctx, "iid")


@register(
    "ddma.sampled_bisimulation.grid.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=_SOURCES,
    parameters=_PARAMETERS,
    description="as ddma.sampled_bisimulation.iid.safety with the samples on a grid: the "
    "margin is the Lipschitz constant times the covering radius, without a confidence",
    access="simulator",
    complexity=_COMPLEXITY,
)
def _grid_safety(view, ctx):
    return _run(view, ctx, "grid")
