"""Catalogue recipes of :mod:`ddma.methods.dc_gain_reduction`: control on the
``output_safety_control`` task through a model that keeps some of the states of the plant.

The synthesis is that of ``ddma.reduced_control.bt.k2`` and ``.k3`` (same grid, inputs and exact
error range, R-0036), so the methods differ only in how the small model is made. Working around a
reference point, as there, leaves the order between the outputs (Thm. 4.1 of the source) unused:
the disturbance and the initial states have both signs. The exact range of the error takes its
place."""

from __future__ import annotations

from itertools import combinations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..comparison._core import register
from ..comparison._reduced_control import N_INPUTS, TASK
from ..comparison._verification import horizon_steps
from ..core import Box, Citation, LinearSystem
from ..core.guarantee.builders import Scope
from .reduced_control_recipe import _inputs, _single_input_exact

SOURCE = "kawano2020datadriven"


def _positive_copy(plant) -> LinearSystem:
    """The plant without its disturbance, on nonnegative states (raises if it is not monotone)."""
    n, m = plant.B.shape
    orthant = [Box(np.zeros(k), np.full(k, np.inf)) for k in (n, m)]
    return LinearSystem(
        A=plant.A, B=plant.B, C=plant.C, state_space=orthant[0], input_space=orthant[1],
        time=plant.time,
    )  # fmt: skip


def _read_states(plant) -> np.ndarray:
    """The states in the output, which are always kept: eq. (28) of the source."""
    return np.flatnonzero(np.any(plant.C != 0, axis=0))


def _applies(view, order):
    reason = _single_input_exact(view)
    if reason:
        return reason
    s = view.system
    if order >= view.n_x:
        return f"order {order} does not reduce a plant with {view.n_x} states"
    if _read_states(s).size > order:
        return f"the output reads more than {order} states"
    if any(np.any(np.asarray(M) < 0) for M in (s.A, s.B, s.C)):
        return "the plant is not monotone in its coordinates (a negative entry in A, B or C)"
    if np.max(np.abs(np.linalg.eigvals(s.A))) >= 1:
        return "the plant is not stable, so it has no steady state for a constant input"
    return None


def _largest_gain(plant, order, always, error) -> np.ndarray:
    from .dc_gain_reduction import SteadyStates, select_states

    s = _positive_copy(plant)
    w = np.linalg.solve(np.eye(s.n_x) - s.A, s.B.sum(axis=1))
    return select_states(SteadyStates([1.0], w[None]).average, order, always=always)


def _least_error(plant, order, always, error) -> np.ndarray:
    rest = [i for i in range(plant.A.shape[0]) if i not in always]
    choices = [np.sort([*always, *c]) for c in combinations(rest, order - len(always))]
    return min(choices, key=error)


def _register(order: int, suffix: str, choose, words: str, citations, steps):
    @register(
        f"ddma.dc_gain_reduction.truncate.k{order}{suffix}",
        scope=Scope(time=("discrete",)),
        task=TASK,
        applies=lambda view: _applies(view, order),
        sources=(*citations, Citation("makdesi2023thesis", "Sec. 3.1.2")),
        parameters={
            "order": order,
            "states kept": words,
            "cells per axis": f"options['cells_k{order}']",
            "inputs": f"{N_INPUTS} evenly spaced points of U",
            "controller": "reduced model as memory, plant read once (R-0036)",
        },
        description=f"deletes all but {order} states of a monotone plant ({words}), then the "
        "same steps as ddma.reduced_control.bt: specification shrunk by the exact per-step error "
        "range, finite-horizon synthesis on a grid of the small model",
        access="model",
        complexity=Complexity(
            (
                steps,
                ComplexityStep("error range", "O(N p n_x^2)", None, "derived: N products with A"),
                ComplexityStep(
                    "synthesis",
                    "O(N K^r P 2^r)",
                    None,
                    "derived: K cells per axis, P input points, one summed-area query per pair",
                ),
            )
        ),
    )
    def run(view, ctx):
        from .reduced_control import control_through_reduction, error_range, projected_reduction

        s, N = view.system, horizon_steps(view)
        U, W, X0 = view.sets["U"], view.sets["W"], view.sets["X0"]
        u_ref, w_ref = 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi)
        eye = np.eye(s.A.shape[0])

        def reduce(keep):
            return projected_reduction(
                s, eye[keep], eye[:, keep], u_ref, w_ref, method="truncation of states"
            )

        def error(keep):
            lo, hi = error_range(reduce(keep), X0, U, W, steps=N)
            return float(np.max(np.maximum(-lo, hi)))

        keep = choose(s, order, _read_states(s), error)
        k = int(ctx.budget.options.get(f"cells_k{order}", 40 if order == 2 else 16))
        res = control_through_reduction(
            s, X0, U, W, view.spec.sets["safe_output"], N,
            cells=(k,) * order, inputs=_inputs(U), model=reduce(keep),
        )  # fmt: skip
        width = error(keep)
        names = s.state_names
        kept = ", ".join(names[i] if names else f"x{i + 1}" for i in keep)
        return Outcome(
            _summary(res.guarantee),
            result=res,
            metrics={
                "representation_size": res.abstraction.n_states,
                "largest_error": width,
                "winning_cells_step0": float(res.controller.controller.winning_fraction(0)),
            },
            representation="cells of the reduced model's grid",
            record=res.as_abstraction,
            notes=(f"keeps {kept}; largest per-step output error {width:.3g}",),
        )

    return run


for _r in (2, 3):
    _register(
        _r,
        "",
        _largest_gain,
        "the state of the output and those with the largest dc gain",
        (Citation(SOURCE, "Sec. IV-A, Sec. V"),),
        ComplexityStep("dc gains", "O(n_x^3)", None, "derived: one linear system"),
    )
    _register(
        _r,
        ".least_error",
        _least_error,
        "the state of the output and those with the smallest exact error, all choices tried",
        (Citation(SOURCE, "Sec. IV-A (the small model; the choice is ddma's)"),),
        ComplexityStep(
            "choice of the states",
            "O(binom(n_x, r) N p n_x^2)",
            None,
            "derived: one error range per choice",
        ),
    )
