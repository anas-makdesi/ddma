"""Networks that store a grid abstraction (Majumdar et al. 2023) in the comparison harness.

The grid abstraction of ``ddma.jacobian_image`` (same grid, same input points, same boxes) is
replaced by a small network that is compared with it at every pair of cell and input
(:mod:`ddma.methods.network_compression`), and the controller is computed on the network's
transitions. What is lost against the parent is the price of the smaller memory.

- ``ddma.network_compression.safety`` (``invariant_set`` task): on
  ``ddma.jacobian_image.safety``;
- ``ddma.network_compression.reach`` (``reach_avoid`` task): on ``ddma.jacobian_image.reach``.

Budget options: ``compression`` ``"indices"`` (default; first and last cell, wrong pairs in a
table, Sec. 3.2, last layer set as in ``head="nearest"``) or ``"corners"`` (centre and radius
plus the largest error, Sec. 3.1); ``compression_hidden`` (default (32, 32)),
``compression_iterations`` (default 4000).
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .jacobian_image_recipe import _image, _reach_applies, _safety_applies

SOURCES = [
    Citation("majumdar2023neural", "Sec. 3.1, Alg. 1, Lemma 3.1; Sec. 3.2, Alg. 2"),
    Citation("makdesi2023thesis", "Sec. 3.1.2, Def. 8, Prop. 7, Prop. 10"),
    Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
]
PARAMETERS = {
    "compression": "options, 'indices' (default) or 'corners'",
    "compression_hidden": "options, hidden layers, default (32, 32)",
    "compression_iterations": "options, training iterations of 512 pairs, default 4000",
}
COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P| r^n_x n_x^2)",
            None,
            "derived: that of ddma.jacobian_image, whose boxes are the training data",
        ),
        ComplexityStep(
            "training",
            "O(T B p): T iterations of B pairs, p network parameters",
            None,
            "derived: one forward and one backward pass per iteration",
        ),
        ComplexityStep(
            "comparison with every pair, and synthesis",
            "O(|Q| |P| (p + R)) for R rounds of the fixed point",
            None,
            "derived: one network evaluation per pair (Algs. 1 and 2 of the source); the "
            "transitions are written out once for the fixed point",
        ),
    )
)


def _boxes_and_abstraction(view, ctx, X, inputs, cells, **kw):
    from .jacobian_image import build_jacobian_bound_abstraction

    k = knowledge(view)
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    image = _image(k, f, view.n_x, "vertices", f"the entry's knowledge ({k.origin})", ctx)
    n0 = image.n_evaluations
    abst = build_jacobian_bound_abstraction(image, X, inputs, cells, **kw)
    return abst, image.n_evaluations - n0


def _compress(abst, ctx):
    """The network of an abstraction, its numbers and a note."""
    from .network_compression import (
        AbstractionBoxes,
        CompressedAbstraction,
        compress_corners,
        compress_indices,
        mismatch_rate,
    )

    opts = ctx.budget.options
    data = AbstractionBoxes(abst)
    how = {
        "rng": ctx.rng("network-compression"),
        "hidden": tuple(opts.get("compression_hidden", (32, 32))),
        "iterations": int(opts.get("compression_iterations", 4000)),
        "batch": 512,
        "rate": 0.01,
    }
    kind = opts.get("compression", "indices")
    if kind not in ("indices", "corners"):
        raise ValueError("compression must be 'indices' or 'corners'")
    if kind == "corners":
        store = compress_corners(data, **how)
        what = f"largest error {store.error.max():.3g} added to the radius"
    else:
        store = compress_indices(data, head="nearest", **how)
        what = f"{100 * store.error_rate:.2g} % of the pairs in the table"
    metrics = {
        "network_parameters": store.network.n_parameters,
        "stored_bytes": int(store.n_bytes),
        "table_bytes": int(abst.enabled.sum()) * 2 * len(abst.X.shape) * 2,
        "mismatch_rate": mismatch_rate(data, store),
    }
    note = (
        f"network {'x'.join(map(str, store.network.hidden))} for the first and last successor "
        f"cells of {data.n_pairs} pairs, compared with all of them: {what}; table_bytes = "
        "the same cells as 2-byte numbers"
    )
    return CompressedAbstraction(store, abst), metrics, note


@register(
    "ddma.network_compression.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_safety_applies,
    sources=[*SOURCES, Citation("tabuada2009verification", "Thm. 6.6")],
    parameters={**PARAMETERS, "cells, inputs": "those of ddma.jacobian_image.safety"},
    description="network that stores a grid abstraction (Majumdar et al. 2023): the "
    "abstraction of ddma.jacobian_image.safety replaced by a small ReLU network compared with "
    "it at every pair; maximal safety controller on the network's transitions",
    access="model",
    complexity=COMPLEXITY,
    version="2",
)
def _compressed_safety(view, ctx):
    from .mixed_monotone import safety_controller

    cells = int(ctx.budget.cells)
    inputs = input_points(view.sets["U"], int(ctx.budget.options.get("input_cells", cells)))
    abst, n_ev = _boxes_and_abstraction(view, ctx, view.sets["X"], inputs, [cells] * view.n_x)
    small, metrics, note = _compress(abst, ctx)
    S = view.spec.sets["safe"]
    table = small.expand()
    ctrl = safety_controller(table, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": n_ev,
        **metrics,
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": small.n_states,
        "n_abstract_inputs": small.n_inputs,
        "n_transitions": table.n_transitions(),
    }
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells",
        (note, f"{small.n_inputs} input points"), record=grid_record(table, view),
    )  # fmt: skip


@register(
    "ddma.network_compression.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_reach_applies,
    sources=[*SOURCES, Citation("tabuada2009verification", "Thm. 6.10")],
    parameters={**PARAMETERS, "grid, inputs": "those of ddma.jacobian_image.reach"},
    description="network that stores a grid abstraction (Majumdar et al. 2023): the "
    "abstraction of ddma.jacobian_image.reach replaced by a small ReLU network compared with "
    "it at every pair; reach-avoid fixed point on the network's transitions",
    access="model",
    complexity=COMPLEXITY,
    version="2",
)
def _compressed_reach(view, ctx):
    from ..catalogue._reach import _metrics, _solve, is_clipped, reach_grid
    from .grid_reach import GridReachController

    Xp, inputs, _ = reach_grid(view, ctx)
    abst, n_ev = _boxes_and_abstraction(
        view, ctx, view.sets["X"], inputs, Xp, cells_may_leave_X=not is_clipped(Xp)
    )
    small, metrics, note = _compress(abst, ctx)
    table = small.expand()
    ctrl = GridReachController(_solve(view, table), table.guarantee, time=view.time)
    return Outcome(
        _summary(ctrl.guarantee), CellSet(ctrl), {**_metrics(table, ctrl, n_ev), **metrics},
        "winning cells", (note,), record=grid_record(table, view),
    )  # fmt: skip
