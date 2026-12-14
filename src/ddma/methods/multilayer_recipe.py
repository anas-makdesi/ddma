"""Multi-layered abstraction (Hsu, Majumdar, Mallik, Schmuck 2018) in the comparison harness.

``ddma.multilayer.lazy_reach`` (model track, task ``reach_avoid``): the layers of
[hsu2018lazy] (Sec. 2.3) on the shared reach grid (layer 0 = the grid of
``ddma.symbolic.flow_bound``; layer ``k`` has cells 2^k times wider and holds its input for
2^k sampling periods), each a growth-bound abstraction from the entry's known sampled system
(Reissig et al. 2017, Def. VIII.3, Thm. VIII.4; the same growth bound as
``ddma.symbolic.flow_bound``), then ``LazyReach_m`` (Alg. 2 with Algs. 3-4) and the
multi-layered sample-and-hold controller. Intermediate successor boxes must miss the avoid
cells, so the specification holds at every sampling instant of the entry.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._knowledge import knowledge
from ..catalogue._reach import (
    _avoid_boxes,
    _cells_inside,
    _cells_meeting,
    _needs_flow_and_boxes,
    reach_grid,
)
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Citation
from ..core.builders import Scope
from .grid_reach import FRR_SOURCE

ML_SOURCE = Citation("hsu2018lazy", "Sec. 2.3, Algs. 2-4, Thm. 4 (LazyReach_m)")
SOUND_SOURCE = Citation("hsu2018multilayered", "Cor. 1 (soundness of multi-layered ABCS)")


class MultiLayerSet:
    """Winning set of a :class:`ddma.methods.multilayer.MultiLayerController` with ``contains``,
    ``safe_input`` and ``hold_input`` (input and number of steps to hold it)."""

    def __init__(self, ctrl):
        self.controller = ctrl
        self.P = ctrl.abstraction.layers[0]

    def contains(self, x):
        """Whether each row of ``x`` lies in a winning layer-0 cell."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.asarray(self.P.contains(x), bool).copy()
        if out.any():
            q = np.ravel_multi_index(tuple(self.P.locate(x[out]).T), self.P.shape)
            out[out] = self.controller.domain[q]
        return out

    def safe_input(self, x):
        """The controller's input at ``x`` (hold it for :meth:`hold_input`'s steps)."""
        return self.controller(x)

    def hold_input(self, x):
        """``(u, n)``: the input at ``x`` and the number of sampling periods to hold it."""
        return self.controller.hold(x)

    @property
    def guarantee(self):
        """The controller's guarantee."""
        return self.controller.guarantee


def _layers(cells, n_layers):
    """Largest L <= n_layers with every cell count divisible by 2^(L-1)."""
    L = max(1, int(n_layers))
    while L > 1 and np.any(np.asarray(cells) % 2 ** (L - 1)):
        L -= 1
    return L


COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(sum_k |Q_k| |P| 2^k) simulations at most; lazily only the explored cells",
            None,
            "derived: layer k has |Q_0| / 2^(k n) cells and 2^k base steps per transition",
        ),
        ComplexityStep(
            "synthesis",
            "O(sum_k |Q_k| |P| T_k) box sums for T_k fixed-point rounds on layer k",
            None,
            "derived for ddma.methods.multilayer",
        ),
    )
)


@register(
    "ddma.multilayer.lazy_reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_needs_flow_and_boxes,
    sources=[FRR_SOURCE, ML_SOURCE, SOUND_SOURCE],
    parameters={
        "cells": "layer 0 (finest): the reach grid of ddma.symbolic.flow_bound",
        "n_layers": "options['n_layers'] (default 3), lowered until every cell count is "
        "divisible by 2^(L-1)",
        "m": "options['ml_m'] (default 2), the steps per visit of a finer layer",
    },
    description="Hsu, Majumdar, Mallik, Schmuck 2018 on the model track (ddma.methods.multilayer): "
    "dyadic layers of growth-bound abstractions with sampling times 2^k tau, built lazily, "
    "multi-layered reach-avoid synthesis (LazyReach_m), sample-and-hold controller",
    access="model",
    complexity=COMPLEXITY,
    version="2",  # 2: the guarantee names the uncertified matching assumption (FP-6)
)
def _ml_reach(view, ctx):
    from ..core import Assumption, Box
    from ..core.multiresolution import PartitionHierarchy
    from .multilayer import MultiLayerAbstraction, multilayer_reach_avoid
    from .symbolic import flow_bound_growth

    F = knowledge(view).flow
    X = view.sets["X"]
    grid, inputs, (cells, _) = reach_grid(view, ctx)
    opts = ctx.budget.options
    L = _layers(cells, opts.get("n_layers", 3))
    m = int(opts.get("ml_m", 2))
    # the layers are dyadic unions of the lattice cells: a centred grid's lattice is not
    # cut to X here (open after final pass FP-5; the enabling domain is still X)
    lat = getattr(grid, "lattice_edges", grid.edges)
    lat_lo, lat_hi = np.array([e[0] for e in lat]), np.array([e[-1] for e in lat])
    h = PartitionHierarchy.dyadic(lat_lo, lat_hi, (lat_hi - lat_lo) / cells, L)
    G = knowledge(view).growth_bound
    if G is None:
        beta = flow_bound_growth(F.L_x, F.L_w, F.w_bar)
        assumption = Assumption(
            name="flow_bounds",
            statement="|xi(x, u, w) - xi(x', u, w_c)|_inf <= L_x |x - x'|_inf + "
            "L_w |w_bar|_inf for the sampled flow xi and the centre w_c of W",
            parameters={"L_x": F.L_x, "L_w": F.L_w},
            certified=bool(F.certified),
        )
    else:  # as build_flow_bound_abstraction: estimated knowledge makes it conditional
        beta = G
        make = getattr(G, "assumption", None)
        assumption = (
            make()
            if callable(make)
            else Assumption(
                name="growth_bound",
                statement="the entry's componentwise growth bound beta(r, u) bounds "
                "|xi(x, u, w) - xi(c, u, w_c)| for |x - c| <= r and w in W (Def. VIII.2)",
                certified=bool(F.certified) if F is not None else False,
            )
        )
        if F is not None and not F.certified:
            assumption = dataclasses.replace(assumption, certified=False)
    W = view.system.disturbance.support if view.system.disturbance is not None else None
    w_c = np.zeros(view.system.n_w) if W is None else (np.asarray(W.lo) + np.asarray(W.hi)) / 2
    P0 = h.layers[0]
    probe = type("G", (), {"X": P0, "n_states": P0.n_cells})()
    avoid = _cells_meeting(probe, _avoid_boxes(view.spec.sets.get("avoid")))
    target = _cells_inside(probe, view.spec.sets["target"]) & ~avoid
    dom = Box(np.maximum(X.lo, lat_lo), np.minimum(X.hi, lat_hi))
    if float(P0.n_cells) * len(inputs) > 2e8:
        raise NotApplicable("too many (cell, input) pairs for the layer arrays")
    A = MultiLayerAbstraction(
        h,
        view.system.step,
        inputs,
        beta,
        w_center=w_c,
        domain=dom,
        avoid=avoid,
        assumption=assumption,
    )
    ctrl = multilayer_reach_avoid(A, target, ~avoid, m=m, lazy=True)
    ctrl.time = view.time
    res = MultiLayerSet(ctrl)
    metrics = {
        "n_samples": int(sum(A.pairs_computed)),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": int(sum(P.n_cells for P in h.layers)),
        "n_abstract_inputs": A.n_inputs,
    }
    shares = ", ".join(f"{100 * v:.1f} %" for v in ctrl.layer_shares())
    notes = (
        f"{L} layers (finest first); winning cells per layer {shares}; pairs computed "
        f"{A.pairs_computed} of {[P.n_cells * A.n_inputs for P in h.layers]}; verified on the "
        f"abstraction: {ctrl.verify()}",
    )

    def rec():  # one feedback refinement per layer (a family), built after the timing
        return A.as_abstraction(concrete_of(view, dom))

    return Outcome(_summary(ctrl.guarantee), res, metrics, "winning cells", notes, record=rec)
