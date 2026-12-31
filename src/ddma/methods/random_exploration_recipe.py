"""Catalogue recipe of the randomly explored abstraction of Coppola, Peruffo and Mazo 2026
(:mod:`ddma.methods.random_exploration`) for reach-avoid entries."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, NotApplicable, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._reach import _avoid_boxes, _needs_reach, reach_grid
from ..comparison._core import register
from ..core import Citation
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.builders import Scope
from .grid_reach import REACH_SOURCE
from .pac_abstraction_recipe import _no_disturbance
from .random_exploration import (
    EXPLORATION,
    ExplorationReachController,
    build_exploration_abstraction,
    explore_runs,
    minimum_unseen_run_bound,
)

_reach = _needs_reach()


def _applies(view):
    return _reach(view) or _no_disturbance(view)


def _output_grid(view, opts):
    """The cells that serve as outputs: ``exploration_edges`` (per axis), else
    ``exploration_cells`` equal parts per axis (default 3) cut again at the edges of the target
    and avoid boxes."""
    X, target = view.sets["X"], view.spec.sets["target"]
    if "exploration_edges" in opts:
        edges = [np.asarray(e, float) for e in opts["exploration_edges"]]
        if len(edges) != view.n_x:
            raise ValueError(f"exploration_edges needs {view.n_x} axes, got {len(edges)}")
        return RectangularPartition(edges)
    # cells are half-open: the upper face of an avoid box must lie in the box's own cell
    boxes = [(target.lo, target.hi)]
    boxes += [(B.lo, np.nextafter(B.hi, np.inf)) for B in _avoid_boxes(view.spec.sets.get("avoid"))]
    edges = []
    for j in range(view.n_x):
        e = np.linspace(X.lo[j], X.hi[j], int(opts.get("exploration_cells", 3)) + 1)
        cut = [float(v) for B in boxes for v in (B[0][j], B[1][j]) if X.lo[j] < v < X.hi[j]]
        edges.append(np.unique(np.concatenate([e, cut])))
    return RectangularPartition(edges)


@register(
    "ddma.random_exploration.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_applies,
    sources=[Citation(EXPLORATION, "Def. 14, Prop. 19, Cor. 21"), REACH_SOURCE],
    parameters={
        "runs, moves": "options exploration_runs, default 200,000; exploration_horizon, default "
        "5 (the source's mountain car)",
        "memory": "option exploration_memory, default 2 (the source's l)",
        "beta": "option beta, default 0.001 (failure probability over the runs)",
        "outputs": "options exploration_edges (per axis) or exploration_cells (default 3 per "
        "axis, cut at the edges of the target and avoid boxes)",
        "inputs": "those of ddma.symbolic.flow_bound",
    },
    description="abstraction with memory of past outputs and inputs from randomly explored runs "
    "(Coppola, Peruffo and Mazo 2026), right for most start states only; reach-avoid fixed "
    "point; no guarantee for one given start state",
    access="simulator",
    version="1",
    complexity=Complexity(
        (
            ComplexityStep("exploration", "O(N H) simulations", Citation(EXPLORATION, "Sec. 4.1")),
            ComplexityStep(
                "words", "O(N H l log(N H)), at most N (H + 1) words", None, "derived (sorting)"
            ),
            ComplexityStep(
                "synthesis", "O(|T| H) for |T| transitions", None, "derived for ddma.reach_avoid"
            ),
        )
    ),
)
def _exploration_reach(view, ctx):
    opts = ctx.budget.options
    _, inputs, _ = reach_grid(view, ctx)
    N, H = int(opts.get("exploration_runs", 200_000)), int(opts.get("exploration_horizon", 5))
    if ctx.samples_left is not None:  # one sample per move
        N = min(N, ctx.samples_left // H)
        if N < 1:
            raise NotApplicable(f"sample limit: one run of {H} moves takes more than the limit")
    mem, beta = int(opts.get("exploration_memory", 2)), float(opts.get("beta", 1e-3))
    least = minimum_unseen_run_bound(N, beta) * float(len(inputs)) ** H
    if least >= 1.0:
        raise NotApplicable(
            f"{N:,} runs prove nothing for {len(inputs)} inputs and {H} moves: the bound is "
            f"{least:.2g} or more whatever they show"
        )
    X = view.sets["X"]
    grid = _output_grid(view, opts)
    lo, hi = grid.cell_boxes(np.arange(grid.n_cells))
    target = np.flatnonzero(np.all((lo >= view.spec.sets["target"].lo)
                                   & (hi <= view.spec.sets["target"].hi), axis=1))  # fmt: skip
    avoid = np.zeros(grid.n_cells, bool)
    for B in _avoid_boxes(view.spec.sets.get("avoid")):
        avoid |= np.all((lo <= B.hi) & ((hi > B.lo) | (hi == X.hi) & (hi >= B.lo)), axis=1)
    shape = tuple(grid.shape)

    def output(x):
        x = np.atleast_2d(np.asarray(x, float))
        out = np.full(len(x), -1, np.int64)
        ok = np.asarray(X.contains(x), bool)
        if ok.any():
            out[ok] = np.ravel_multi_index(tuple(grid.locate(x[ok]).T), shape)
        return out

    ys, us = explore_runs(
        view.simulate, lambda rng, k: rng.uniform(X.lo, X.hi, (k, view.n_x)), output, inputs,
        N, H, ctx.rng("exploration"),
    )  # fmt: skip
    A = build_exploration_abstraction(
        ys, us, mem, beta, inputs, n_outputs=grid.n_cells,
        measure=np.prod((hi - lo) / (np.asarray(X.hi) - np.asarray(X.lo)), axis=1),
        law="uniform on X", time=view.time, state_space=X, output=output,
    )  # fmt: skip
    ctrl = ExplorationReachController(A, target, np.flatnonzero(avoid), output=output)
    metrics = {
        "n_samples": N * H,
        "representation_size": A.n_seen,
        "n_abstract_states": A.n_states,
        "n_abstract_inputs": A.n_inputs,
        "n_transitions": A.n_transitions,
    }
    if ctrl.steps == 0:
        raise NotApplicable(
            f"no start outside the target is won within the moves the {N:,} runs "
            f"can prove (complexity {A.complexity}, bound {A.failure_bound():.3g} for {H} moves)"
        )
    notes = (
        f"{N:,} runs of {H} moves show {A.n_seen} words; {A.complexity} runs show them all; a new "
        f"run shows an unseen word with probability at most {A.violation:.3g} (confidence "
        f"{1 - beta:.6g})",
        f"a start drawn uniformly among those won reaches the target within {ctrl.steps} move(s) "
        f"with probability at least {ctrl.success:.4g}; nothing holds for one given start",
    )
    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "seen words", notes,
        record=lambda: A.as_abstraction(steps=ctrl.steps),
    )  # fmt: skip
