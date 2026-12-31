"""Catalogue recipes of the model-reduction track, step 2 (control), on the
``output_safety_control`` task (:mod:`ddma.comparison._reduced_control` defines the task and
describes each method): the open-loop and measured-plan references, the reduced-model
controllers (:mod:`ddma.methods.reduced_control`), the hierarchical invariant-subspace
controllers (:mod:`ddma.methods.hierarchical_control`) and the full-state grid reference."""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary
from ..catalogue._records import grid_record
from ..comparison._core import (
    register,
)
from ..comparison._reduced_control import LGG, N_INPUTS, TASK, exact_reading
from ..comparison._verification import horizon_steps
from ..core import (
    Box,
    Citation,
    Guarantee,
    NoRecord,
    SpecificationSatisfied,
)
from ..core.guarantee.builders import Scope

# ----------------------------------------------------------------------------- methods


def _inputs(U: Box) -> np.ndarray:
    return np.linspace(U.lo[0], U.hi[0], N_INPUTS)[:, None]


def _single_input(view):
    return None if view.n_u == 1 else "the input grid of this registration is for one input"


def _single_input_exact(view):
    """One input, and the exact state read (no reading error on the entry)."""
    return _single_input(view) or exact_reading(view)


@register(
    "ddma.reduced_control.open_loop_exact",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=exact_reading,
    sources=(Citation(LGG, "Props. 1-2 (support functions: worst-case disturbance effect)"),),
    parameters={"inputs": "continuous values in U"},
    description="exact set of initial states certifiable by a controller without "
    "measurements (one LP per initial state, inputs continuous); the reference",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "certify one state",
                "linear programs: one per initial state (N m variables, 2 N p constraints)",
                None,
                "derived: one linear program per initial state",
            ),
        )
    ),
)
def _open_loop(view, ctx):
    s = view.system
    N = horizon_steps(view)
    g = Guarantee(
        SpecificationSatisfied(TASK),
        sources=(Citation(LGG, "Props. 1-2 (support functions: worst-case disturbance effect)"),),
        note="open-loop input plan from an LP whose output constraints are tightened by the "
        "exact worst-case disturbance effect (outputs affine in inputs and disturbances) "
        "[elementary]; without measurements every controller is such a plan",
    )
    from .reduced_control import MeasuredPlan

    K0 = np.zeros((s.B.shape[1], s.A.shape[0]))
    res = MeasuredPlan(s, view.sets["U"], view.sets["W"], view.spec.sets["safe_output"], N, K0, g)
    return Outcome(
        _summary(g),
        result=res,
        metrics={"representation_size": N * s.B.shape[1]},
        representation="input values per initial state",
        record=_PLAN_RECORD,
    )


def _register_reduced(order: int):
    @register(
        f"ddma.reduced_control.bt.k{order}",
        scope=Scope(time=("discrete",)),
        task=TASK,
        applies=_single_input_exact,
        sources=(
            Citation("tran2017order", "Sec. 3.1"),
            Citation("makdesi2023thesis", "Sec. 3.1.2"),
            Citation(
                "girard2009hierarchical",
                "Sec. 2 (related scheme; R-0036 is its no-measurement case)",
            ),
        ),
        parameters={
            "order": order,
            "cells per axis": f"options['cells_k{order}']",
            "inputs": f"{N_INPUTS} evenly spaced points of U",
            "controller": "reduced model as memory, plant read once (R-0036)",
        },
        description=f"balanced truncation to {order} states, specification shrunk by the exact "
        "per-step error range (disturbance included), finite-horizon synthesis on a grid of "
        "the reduced model (bounded-derivative box images), reduced model as controller memory",
        access="model",
        complexity=Complexity(
            (
                ComplexityStep("reduction", "O(n_x^3)", None, "derived: Lyapunov equations, SVD"),
                ComplexityStep("error range", "O(N p n_x^2)", None, "derived: N products with A"),
                ComplexityStep(
                    "synthesis",
                    "O(N K^r P 2^r)",
                    None,
                    "derived: K cells per axis, P input points, one summed-area query per pair",
                ),
            )
        ),
        version="2",
    )
    def run(view, ctx):
        from .reduced_control import control_through_reduction

        s = view.system
        N = horizon_steps(view)
        k = int(ctx.budget.options.get(f"cells_k{order}", 40 if order == 2 else 16))
        U = view.sets["U"]
        res = control_through_reduction(
            s,
            view.sets["X0"],
            U,
            view.sets["W"],
            view.spec.sets["safe_output"],
            N,
            order=order,
            cells=(k,) * order,
            inputs=_inputs(U),
        )
        elo, ehi = res.error
        width = float(np.max(np.maximum(-elo, ehi)))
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
            notes=(f"largest per-step output error {width:.3g} (disturbance included)",),
        )

    return run


for _r in (2, 3):
    _register_reduced(_r)


@register(
    "ddma.jacobian_image.full_state.horizon",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=_single_input_exact,
    sources=(
        Citation("makdesi2023thesis", "Sec. 3.1.2"),
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    ),
    parameters={
        "cells per axis": "options['cells_full']",
        "inputs": f"{N_INPUTS} evenly spaced points of U",
        "controller": "state measured at every step",
    },
    description="finite-horizon synthesis on a grid of the full plant (bounded-derivative box "
    "images with the exact Jacobian, disturbance box added), state feedback",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "synthesis",
                "O(N prod(K_i) P 2^n_x)",
                None,
                "derived: one summed-area query per cell-input pair and step",
            ),
        )
    ),
    version="2",
)
def _full_state(view, ctx):
    from .reduced_control import full_state_horizon

    s = view.system
    N = horizon_steps(view)
    cells = tuple(ctx.budget.options.get("cells_full", (3,) * view.n_x))
    U = view.sets["U"]
    res = full_state_horizon(
        s, view.sets["X0"], U, view.sets["W"], view.spec.sets["safe_output"], N,
        cells=cells, inputs=_inputs(U),
    )  # fmt: skip
    return Outcome(
        _summary(res.guarantee),
        result=res,
        metrics={"representation_size": res.abstraction.n_states},
        representation="cells of the full plant's grid",
        record=grid_record(res.abstraction, view),
    )


# ------------------------------------------------------------- measured methods (R-0038)

#: Records of the plans computed on the full system (no abstraction involved).
_PLAN_RECORD = NoRecord(
    "no_abstract_system",
    "an input plan computed on the full system by linear programs, with no second system",
)


GP09_ITF = Citation(
    "girard2009hierarchical", "Thm. 2 (interface; R-0038 is its discrete-time form)"
)


@register(
    "ddma.reduced_control.measured_plan",
    scope=Scope(time=("discrete",)),
    task=TASK,
    applies=exact_reading,
    sources=(GP09_ITF, Citation(LGG, "Props. 1-2 (support functions: worst-case effect)")),
    parameters={
        "inputs": "continuous values in U",
        "feedback": "discrete-time LQR gain, output weight options['lqr_weight']",
    },
    description="measured reference without reduction: input plan from one LP per initial "
    "state plus feedback on the measured deviation from the nominal run, constraints tightened "
    "by the exact ranges of the deviation (R-0038, Prop. 4 (b))",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "certify one state",
                "linear programs: one per initial state (N m variables, 2 N p constraints)",
                None,
                "derived: one linear program per initial state",
            ),
        )
    ),
)
def _measured_plan(view, ctx):
    from .reduced_control import MeasuredPlan, lqr_gain

    s = view.system
    N = horizon_steps(view)
    K = lqr_gain(s, float(ctx.budget.options.get("lqr_weight", 10.0)))
    g = Guarantee(
        SpecificationSatisfied(TASK),
        sources=(GP09_ITF,),
        results=("R-0038",),
        note="nominal input plan from an LP, feedback K (x - x_nominal) on the measured state; "
        "output and input constraints tightened by the exact ranges of C e and K e, "
        "e+ = (A + BK) e + E (w - w_centre) (R-0038, Proposition 4 (b))",
    )
    res = MeasuredPlan(s, view.sets["U"], view.sets["W"], view.spec.sets["safe_output"], N, K, g)
    return Outcome(
        _summary(g),
        result=res,
        metrics={
            "representation_size": N * s.B.shape[1],
            "largest_error": float(res.ry.max()),
            "input_margin": float(res.ru.max()),
        },
        representation="input values per initial state, plus a feedback gain",
        record=_PLAN_RECORD,
    )


def _order_below_state(order: int):
    def applies(view):
        if order >= view.n_x:
            return f"order {order} does not reduce a plant with {view.n_x} states"
        return None

    return applies


def _cells_default(order: int) -> int:
    return {1: 200, 2: 40}.get(order, 16)


def _register_measured(order: int):
    @register(
        f"ddma.reduced_control.bt.k{order}.measured",
        scope=Scope(time=("discrete",)),
        task=TASK,
        applies=_order_below_state(order),
        sources=(
            Citation("tran2017order", "Sec. 3.1"),
            Citation("makdesi2023thesis", "Sec. 3.1.2"),
            GP09_ITF,
        ),
        parameters={
            "order": order,
            "cells per axis": f"options['cells_k{order}']",
            "inputs": f"{N_INPUTS} evenly spaced abstract inputs in the part of U left after "
            "the feedback margin (several inputs: options['input_points'] per axis, default 5, "
            "product grid)",
            "controller": "reduced model as memory, plant state measured at every step "
            "through the interface (R-0038); on entries with a reading error sets['V'] the "
            "state is read with that error, also at the start (R-0083, new, reviewed)",
            "feedback": "discrete-time LQR gain, output weight options['lqr_weight']",
        },
        description=f"balanced truncation to {order} states; plant measured at every step "
        "through the interface u = u_hat + K (x - V x_hat - x_s); specification shrunk by the "
        "exact per-step error range, pairs restricted by the exact range of K e; "
        "finite-horizon synthesis on a grid of the reduced model (bounded-derivative box images)",
        access="model",
        complexity=Complexity(
            (
                ComplexityStep("reduction", "O(n_x^3)", None, "derived: Lyapunov equations, SVD"),
                ComplexityStep(
                    "ranges", "O(N (p + m + r) (n_x + r)^2)", None, "derived: N products"
                ),
                ComplexityStep(
                    "synthesis",
                    "O(N K^r P 2^r)",
                    None,
                    "derived: K cells per axis, P input points, one summed-area query per pair",
                ),
            )
        ),
        version="2",
    )
    def run(view, ctx):
        from .reduced_control import control_through_reduction_measured

        s = view.system
        N = horizon_steps(view)
        k = int(ctx.budget.options.get(f"cells_k{order}", _cells_default(order)))
        U = view.sets["U"]
        n_in = N_INPUTS if view.n_u == 1 else int(ctx.budget.options.get("input_points", 5))
        res = control_through_reduction_measured(
            s,
            view.sets["X0"],
            U,
            view.sets["W"],
            view.spec.sets["safe_output"],
            N,
            order=order,
            cells=(k,) * order,
            inputs=n_in,
            lqr_weight=float(ctx.budget.options.get("lqr_weight", 10.0)),
            reading_error=view.sets.get("V"),
        )
        elo, ehi = res.error
        glo, ghi = res.info["feedback_range"]
        width = float(np.max(np.maximum(-elo, ehi)))
        margin = float(np.max(np.maximum(-glo[:N], ghi[:N]))) if N else 0.0
        return Outcome(
            _summary(res.guarantee),
            result=res,
            metrics={
                "representation_size": res.abstraction.n_states,
                "largest_error": width,
                "input_margin": margin,
                "winning_cells_step0": float(res.controller.controller.winning_fraction(0)),
            },
            representation="cells of the reduced model's grid, plus a feedback gain",
            record=res.as_abstraction,
            notes=(
                f"largest per-step output error {width:.3g}, input margin for the feedback "
                f"{margin:.3g}",
            ),
        )

    return run


for _r in (1, 2, 3):
    _register_measured(_r)


def _register_invariant(order: int):
    @register(
        f"ddma.hierarchical_control.invariant.k{order}.measured",
        scope=Scope(time=("discrete",)),
        task=TASK,
        applies=_single_input,
        sources=(
            Citation("girard2009hierarchical", "Sec. 4.3, Thm. 4 (abstraction map), Thm. 2"),
            Citation("makdesi2023thesis", "Sec. 3.1.2"),
            GP09_ITF,
        ),
        parameters={
            "order": order,
            "abstraction map": "A-invariant subspace of the most dominant modes (Q = 0)",
            "cells per axis": f"options['cells_k{order}']",
            "inputs": f"{N_INPUTS} evenly spaced abstract inputs in the part of U left after "
            "the feedback margin",
            "controller": "abstract model as memory, plant state measured at every step "
            "through the interface (R-0038); on entries with a reading error sets['V'] the "
            "state is read with that error, also at the start (R-0083, new, reviewed)",
            "feedback": "discrete-time LQR gain, output weight options['lqr_weight']",
        },
        description=f"Girard-Pappas 2009 abstraction: an A-invariant subspace of dimension "
        f"{order} complementing ker C (the abstract model is the exact restriction of the "
        "plant to it); plant measured at every step through the interface; specification "
        "shrunk by the exact per-step error range (R-0038); finite-horizon synthesis on a grid "
        "of the abstract model (bounded-derivative box images)",
        access="model",
        complexity=Complexity(
            (
                ComplexityStep("abstraction map", "O(n_x^3)", None, "derived: eigendecomposition"),
                ComplexityStep(
                    "ranges", "O(N (p + m + r) (n_x + r)^2)", None, "derived: N products"
                ),
                ComplexityStep(
                    "synthesis",
                    "O(N K^r P 2^r)",
                    None,
                    "derived: K cells per axis, P input points, one summed-area query per pair",
                ),
            )
        ),
        version="2",
    )
    def run(view, ctx):
        from .hierarchical_control import invariant_reduction
        from .reduced_control import control_through_reduction_measured

        s = view.system
        N = horizon_steps(view)
        k = int(ctx.budget.options.get(f"cells_k{order}", 40 if order == 2 else 16))
        U = view.sets["U"]
        W = view.sets["W"]
        model = invariant_reduction(s, order, 0.5 * (U.lo + U.hi), 0.5 * (W.lo + W.hi))
        res = control_through_reduction_measured(
            s,
            view.sets["X0"],
            U,
            W,
            view.spec.sets["safe_output"],
            N,
            order=order,
            cells=(k,) * order,
            inputs=N_INPUTS,
            lqr_weight=float(ctx.budget.options.get("lqr_weight", 10.0)),
            model=model,
            reading_error=view.sets.get("V"),
        )
        elo, ehi = res.error
        glo, ghi = res.info["feedback_range"]
        width = float(np.max(np.maximum(-elo, ehi)))
        margin = float(np.max(np.maximum(-glo[:N], ghi[:N]))) if N else 0.0
        return Outcome(
            _summary(res.guarantee),
            result=res,
            metrics={
                "representation_size": res.abstraction.n_states,
                "largest_error": width,
                "input_margin": margin,
                "winning_cells_step0": float(res.controller.controller.winning_fraction(0)),
            },
            representation="cells of the abstract model's grid, plus a feedback gain",
            record=res.as_abstraction,
            notes=(
                f"largest per-step output error {width:.3g}, input margin for the feedback "
                f"{margin:.3g}",
            ),
        )

    return run


for _r in (2, 3):
    _register_invariant(_r)
