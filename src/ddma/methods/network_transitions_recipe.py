"""Transition systems of networks (Yang et al. 2024) in the comparison harness.

- ``ddma.network_transitions.safety`` (``invariant_set`` task): the network of
  ``ddma.neural_abstraction.safety`` with its proven error, cells that are small where sampled runs
  are dense (:func:`~ddma.methods.network_transitions.entropy_partition`), edges proven on
  sub-boxes (:func:`~ddma.methods.network_transitions.cell_transitions`), maximal safety controller.

The source has no controller; ddma takes the input points of the other grid methods as abstract
inputs. The runs start at random states of X and use random inputs. The entropy threshold is chosen
so that there are about as many cells as in the uniform grid, at most ``transition_cells`` (default
400). Options of the network: see :mod:`ddma.methods.neural_abstraction_recipe`.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import ComplexityStep, Outcome
from ..catalogue._helpers import _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Citation
from ..core.guarantee.builders import Scope
from .neural_abstraction_recipe import PARAMETERS, SOURCES, _applies, _approximate, _complexity

RUNS, STEPS = 1000, 20


def _cells(samples, X, target):
    """The entropy partition with the largest number of cells up to ``target``: bisection on the
    threshold."""
    from .network_transitions import entropy_partition

    side = float((1.0 / (4 * target ** (1 / len(X.lo)))))
    unit = X.hi - X.lo
    low, high, best = 1e-7, 1.0, None  # low: too many cells
    for _ in range(14):
        gain = float(np.sqrt(low * high))
        found = entropy_partition(samples, X.lo, X.hi, gain=gain, min_side=side, scale=unit)
        if found.partition.n_cells > target:
            low = gain
        else:
            high = gain
            if best is None or found.partition.n_cells > best[0].partition.n_cells:
                best = found, gain
    return best


@register(
    "ddma.network_transitions.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *SOURCES,
        Citation("yang2024transition", "Algs. 1, 2, Prop. 1"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        **PARAMETERS,
        "transition_cells": "options, largest number of cells, default 400",
        "transition_boxes": "options, budget of boxes for the edges, default 200000",
        "inputs": "those of ddma.jacobian_image.safety",
    },
    description="transition system of a network (Yang et al. 2024): the certified network of "
    "ddma.neural_abstraction.safety, cells by maximum entropy of sampled runs, edges proven on "
    "sub-boxes of the cells, maximal safety controller",
    access="model",
    complexity=_complexity(
        ComplexityStep(
            "abstraction and synthesis",
            "O(B (L^2 h^3 + |Q|) + |Q|^2 |P| T) for B boxes and T rounds of the fixed point",
            None,
            "derived: network bounds per box, compared with every cell; dense table of edges",
        )
    ),
    version="1",
)
def _transitions_safety(view, ctx):
    from .network_transitions import SafeCells, cell_transitions

    k = knowledge(view)
    n, opts = view.n_x, ctx.budget.options
    X, U = view.sets["X"], view.sets["U"]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    step = getattr(sysm, "dynamics", None) or sysm.step

    def f(z):  # the step without disturbance; [w_lo, w_hi] bounds its effect
        return step(z[:, :n], z[:, n:], np.zeros((len(z), n_w)))

    A, metrics, notes = _approximate(f, np.r_[X.lo, U.lo], np.r_[X.hi, U.hi], k, ctx)
    rng = ctx.rng("network-transitions")
    x = X.lo + (X.hi - X.lo) * rng.random((RUNS, n))
    seen = [x]
    for _ in range(STEPS):  # a run is followed as long as it stays in X
        x = x[np.all((x >= X.lo) & (x <= X.hi), axis=1)]
        u = U.lo + (U.hi - U.lo) * rng.random((len(x), len(U.lo)))
        x = np.asarray(f(np.hstack([x, u])), float)
        seen.append(x)
    samples = np.vstack(seen)
    target = min(int(ctx.budget.cells) ** n, int(opts.get("transition_cells", 400)))
    found, gain = _cells(samples, X, target)
    inputs = input_points(U, int(opts.get("input_cells", int(ctx.budget.cells))))
    T = cell_transitions(
        A, found.partition, inputs=(inputs, inputs), points=2, finest=2.0**-4,
        max_boxes=int(opts.get("transition_boxes", 200_000)),
    )  # fmt: skip
    S = view.spec.sets["safe"]
    lo, hi = found.partition.cell_boxes(np.arange(found.partition.n_cells))
    res = SafeCells(T, np.all((lo >= S.lo) & (hi <= S.hi), axis=1))
    metrics = {
        **metrics,
        "representation_size": int(res.winning.sum()),
        "n_abstract_states": T.outside,
        "n_abstract_inputs": len(inputs),
        "n_transitions": T.transitions.n_transitions(),
    }
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells",
        (
            *notes,
            f"{T.outside} cells from {len(samples)} states of runs (threshold {gain:.2g} bits), "
            f"{T.undecided} edges kept without a point that takes them, {len(inputs)} input points",
        ),
        record=lambda: T.as_abstraction(concrete_of(view, X)),
    )  # fmt: skip
