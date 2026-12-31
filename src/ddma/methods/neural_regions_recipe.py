"""Networks as piecewise affine systems (Abate et al. 2022) in the comparison harness.

A small ReLU network is trained on the KNOWN map, split into its linear pieces, and the error
is proven per piece (Edwards et al. 2023, Sec. 3.3), where ``ddma.neural_abstraction`` proves one
error for the whole region.

- ``ddma.neural_regions.map`` (``model`` task, static maps): on every cell of the grid on Z the
  hull of the pieces that meet it, each with its error.
- ``ddma.neural_regions.safety`` (``invariant_set`` task): the grid abstraction of the piecewise
  affine system at the grid and input points of ``ddma.neural_abstraction.safety``.

- ``ddma.neural_constant.map``, ``ddma.neural_constant.safety``: the same with one layer of steps,
  so every piece is a constant with an error (the piecewise constant shape of Edwards et al.
  2023). Options ``constant_hidden`` (default (24,) for maps, (12,) for safety),
  ``swarm_iterations`` (default 1000) and the last four below.

The number of pieces grows fast with neurons and inputs, so the default networks are smaller than
that of ``ddma.neural_abstraction``. Options: ``regions_hidden`` (default (32,) for maps, (8,) for
safety), ``regions_slack`` (default 0.3), ``regions_max`` (default 3000 pieces, more is an error of
the run), ``neural_iterations`` and ``neural_max_boxes`` as in ``ddma.neural_abstraction``.
The source works in continuous time without inputs and checks safety over a time horizon with a
hybrid automaton; that check is :mod:`ddma.methods.inclusion_tube` and has no benchmark in the
harness.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _grid, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record, map_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .jacobian_image_recipe import _CellImage, _map_applies
from .neural_abstraction_recipe import _applies, _Boxes, _train

SOURCES = [
    Citation("abate2022neural", "Sec. 4.1, eqs. (7)-(12); Sec. 4.2; App. C"),
    Citation("edwards2023tradeoff", "Sec. 3.3, eq. (11)"),
]
PARAMETERS = {
    "regions_hidden": "options, hidden layers, default (32,) for maps and (8,) for safety",
    "regions_slack": "options, how far a proven error may exceed the largest one met, default 0.3",
    "regions_max": "options, largest number of pieces, default 3000",
    "neural_iterations": "options, training iterations of 1024 points, default 3000",
    "neural_max_boxes": "options, budget of the error proof, default 500000",
    "epsilon": "found by the proof, per piece and output: at most 1.3 times the largest error met",
}


CONSTANT = [
    Citation("edwards2023tradeoff", "Sec. 2.5, eq. (6); Sec. 3.1, eq. (9); Sec. 3.3, eq. (11)"),
    SOURCES[0],
]
CONSTANT_PARAMETERS = {
    "constant_hidden": "options, hidden layers, default (24,) for maps and (12,) for safety",
    "swarm_iterations": "options, rounds of the particle swarm, default 1000",
    **{k: v for k, v in PARAMETERS.items() if k not in ("regions_hidden", "neural_iterations")},
}


def _pieces(f, lo, hi, k, ctx, hidden, activation="relu"):
    """Train a network on ``f``, find its pieces and prove their errors."""
    from .neural_regions import PiecewiseAffineAbstraction, certify_region_errors, linear_regions

    opts = ctx.budget.options
    relu = activation == "relu"
    hidden = tuple(opts.get("regions_hidden" if relu else "constant_hidden", hidden))
    net, f, bounds, kind, evaluated = _train(f, lo, hi, k, ctx, hidden, activation)
    regions = linear_regions(net, lo, hi, max_regions=int(opts.get("regions_max", 3000)))
    errors = certify_region_errors(
        f, regions, bounds=bounds, slack=float(opts.get("regions_slack", 0.3)),
        max_boxes=int(opts.get("neural_max_boxes", 500_000)),
    )  # fmt: skip
    metrics = {
        "n_samples": evaluated(),
        "network_parameters": net.n_parameters,
        "n_regions": len(regions),
        "n_certified_boxes": errors.n_boxes,
        "largest_error_bound": float(errors.largest.max()),
    }
    notes = (
        f"network {'x'.join(map(str, net.hidden))}, {len(regions)} "
        f"{'' if relu else 'constant '}pieces, largest proven error per output "
        f"{np.array2string(errors.largest, precision=3)}, mean over the pieces "
        f"{np.array2string(errors.epsilon.mean(axis=0), precision=3)} (bounds of the map: {kind})",
        "n_samples counts the points at which the map was evaluated: training, and the search "
        "for points that refute the error",
    )
    # refused (an error of the run) when the budget did not suffice
    A = PiecewiseAffineAbstraction(
        regions,
        errors,
        lo,
        hi,
        continuous=False,
        w_lo=k.w_lo,
        w_hi=k.w_hi,
        check_cover=False,
    )
    return {"hidden": list(net.hidden)}, A, metrics, notes


TRAINING = ComplexityStep(
    "training",
    "O(T B p): T iterations of B points, p network parameters",
    None,
    "derived: one forward and one backward pass per iteration",
)
SWARM = ComplexityStep(
    "training",
    "O(T K B p): T rounds of K particles on B points, p network parameters; then one linear "
    "program per output",
    None,
    "derived: one forward pass per particle and round",
)


def _complexity(last, training=TRAINING):
    return Complexity(
        (
            training,
            ComplexityStep(
                "pieces",
                "O(R h) linear programs for R pieces and h neurons",
                None,
                "derived: each neuron is tried on each piece found so far; R grows like h^n for "
                "n inputs",
            ),
            ComplexityStep(
                "error proof",
                "O(N p) for N boxes, p faces per piece, and a linear program for a box that a "
                "piece cuts",
                None,
                "derived; N depends on the error and grows exponentially with the inputs",
            ),
            last,
        )
    )


@register(
    "ddma.neural_regions.map",
    scope=Scope(time=("static",)),
    task="model",
    applies=_map_applies,
    sources=SOURCES,
    parameters={**PARAMETERS, "cells": "budget cells per axis of Z"},
    description="linear pieces of a ReLU network trained on the KNOWN map, each with its own "
    "proven error (Abate et al. 2022, Edwards et al. 2023), and their hull on every cell",
    access="model",
    complexity=_complexity(
        ComplexityStep("query", "O(sum_j log K_j) per point", None, "derived: locate the cell")
    ),
    version="1",
)
def _regions_map(view, ctx, hidden=(32,), activation="relu", pieces=None):
    k = knowledge(view)
    n_out = k.J_lo.shape[0]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    D = view.sets["Z"]

    def f(z):
        return sysm.evaluate(z, np.zeros((1, n_w)))

    if pieces is None:
        made = _pieces(f, D.lo, D.hi, k, ctx, hidden, activation)
    else:
        made = pieces(f, D.lo, D.hi, k, ctx)
    parameters, A, metrics, notes = made
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    res = _CellImage(_Boxes(A), P, n_out)
    return Outcome(
        _summary(res.guarantee), res, {**metrics, "representation_size": P.n_cells}, "cells",
        notes,
        record=map_record(
            view, res, res.guarantee, name="ddma.PiecewiseAffineAbstraction", n_r=n_out,
            parameters={
                **parameters,
                "largest_epsilon": A.errors.largest.tolist(),
                "cells": list(map(int, P.shape)),
            },
        ),
    )  # fmt: skip


@register(
    "ddma.neural_regions.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *SOURCES,
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={**PARAMETERS, "cells, inputs": "those of ddma.jacobian_image.safety"},
    description="linear pieces of a ReLU network trained on the KNOWN map over X x U, each with "
    "its own proven error (Abate et al. 2022, Edwards et al. 2023); grid abstraction of the "
    "piecewise affine system, maximal safety controller",
    access="model",
    complexity=_complexity(
        ComplexityStep(
            "abstraction and synthesis",
            "O(|Q| |P| (R p + T)) for T rounds of the fixed point",
            None,
            "derived: every piece is tested on every cell and input point; ddma.safety",
        )
    ),
    version="2",
)
def _regions_safety(view, ctx, hidden=(8,), activation="relu", pieces=None):
    from ..core.bound.oracles import build_oracle_abstraction
    from .mixed_monotone import safety_controller

    k = knowledge(view)
    n = view.n_x
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    X, U = view.sets["X"], view.sets["U"]
    # the function itself where the record has one: `step` turns its arguments into arrays
    step = getattr(sysm, "dynamics", None) or sysm.step

    def f(z):  # the step without disturbance; [w_lo, w_hi] bounds its effect
        return step(z[:, :n], z[:, n:], np.zeros((len(z), n_w)))

    lo, hi = np.r_[X.lo, U.lo], np.r_[X.hi, U.hi]
    if pieces is None:
        made = _pieces(f, lo, hi, k, ctx, hidden, activation)
    else:
        made = pieces(f, lo, hi, k, ctx)
    _, A, metrics, notes = made
    cells = int(ctx.budget.cells)
    inputs = input_points(U, int(ctx.budget.options.get("input_cells", cells)))
    abst = build_oracle_abstraction(A, X, inputs, [cells] * n, method_name=A.name)
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        **metrics,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells",
        (*notes, f"{abst.n_inputs} input points"), record=grid_record(abst, view),
    )  # fmt: skip


@register(
    "ddma.neural_constant.map",
    scope=Scope(time=("static",)),
    task="model",
    applies=_map_applies,
    sources=CONSTANT,
    parameters={**CONSTANT_PARAMETERS, "cells": "budget cells per axis of Z"},
    description="constant pieces of a network with a layer of steps, trained on the KNOWN map by "
    "a particle swarm, each with its own proven error (Edwards et al. 2023), and their hull on "
    "every cell",
    access="model",
    complexity=_complexity(
        ComplexityStep("query", "O(sum_j log K_j) per point", None, "derived: locate the cell"),
        SWARM,
    ),
    version="1",
)
def _constant_map(view, ctx):
    return _regions_map(view, ctx, (24,), "step")


@register(
    "ddma.neural_constant.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *CONSTANT,
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={**CONSTANT_PARAMETERS, "cells, inputs": "those of ddma.jacobian_image.safety"},
    description="constant pieces of a network with a layer of steps, trained on the KNOWN map over "
    "X x U by a particle swarm, each with its own proven error (Edwards et al. 2023); grid "
    "abstraction of the piecewise constant system, maximal safety controller",
    access="model",
    complexity=_complexity(
        ComplexityStep(
            "abstraction and synthesis",
            "O(|Q| |P| (R p + T)) for T rounds of the fixed point",
            None,
            "derived: every piece is tested on every cell and input point; ddma.safety",
        ),
        SWARM,
    ),
    version="2",
)
def _constant_safety(view, ctx):
    return _regions_safety(view, ctx, (12,), "step")
