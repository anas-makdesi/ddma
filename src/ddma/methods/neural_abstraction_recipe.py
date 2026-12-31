"""Certified neural approximations (Mathiesen et al. 2025) in the comparison harness.

A ReLU network is trained on the KNOWN map, its largest error on the whole region is proven
(:func:`ddma.methods.neural_abstraction.certify_error`, with the smallest error bound the
search finds), and the network plus that error stands for the map.

- ``ddma.neural_abstraction.map`` (``model`` task, static maps): bounds of the network plus
  the error on every cell of the grid on Z, the cells of ``ddma.jacobian_image.points``.
- ``ddma.neural_abstraction.safety`` (``invariant_set`` task): the grid abstraction of the
  network system at the grid and input points of ``ddma.jacobian_image.safety``, and the
  maximal safety controller.

- ``ddma.neural_sigmoid.map``, ``ddma.neural_sigmoid.safety``: the same with one small sigmoid
  layer, the nonlinear shape of Edwards et al. 2023 (options ``sigmoid_hidden``, default (16,),
  ``neural_iterations``, ``neural_max_boxes``).

Bounds of the map for the proof: Taylor models when the entry's code runs on them, else the
entry's Jacobian bounds (the mean value form). Budget options: ``neural_hidden`` (default
(32, 32)), ``neural_iterations`` (default 3000), ``neural_max_boxes`` (default 500,000).
The source uses three layers of 64 neurons and 50,000 iterations for its larger networks.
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
from .jacobian_image_recipe import _CellImage, _map_applies, _safety_applies

SOURCES = [
    Citation("mathiesen2025certified", "Def. 1, Prop. 1, Thm. 1, Sec. 3.2, eq. (3)"),
    Citation("zhang2018crown", "Thm. 3.2, Cor. 3.3"),
]
PARAMETERS = {
    "neural_hidden": "options, hidden layers, default (32, 32)",
    "neural_iterations": "options, training iterations of 1024 points, default 3000",
    "neural_max_boxes": "options, budget of the error proof, default 500000",
    "epsilon": "found by the proof: at most 1.1 times the largest error met, per output",
}


SIGMOID = [Citation("edwards2023tradeoff", "Sec. 2.5, eq. (7); Sec. 3.2, eq. (10)"), *SOURCES]
SIGMOID_PARAMETERS = {
    "sigmoid_hidden": "options, hidden layers, default (16,)",
    **{k: v for k, v in PARAMETERS.items() if k != "neural_hidden"},
}


def known_bounds(f, lo, hi, n_out, k):
    """Affine bounds of the known map ``f`` on boxes and what they are: Taylor models where the
    entry's code runs on them, else its Jacobian bounds."""
    from ..numerics.taylor import EnclosureError, TaylorModel, taylor_variables
    from .neural_abstraction import JacobianMeanValueBounds, TaylorBounds

    try:
        m = f(taylor_variables(lo[None], hi[None]))
        taylor = isinstance(m, TaylorModel) and m.shape == (1, n_out)
    except EnclosureError:  # yes, on smaller boxes: the proof splits
        taylor = True
    except (TypeError, ValueError, AttributeError, IndexError):
        taylor = False
    if taylor:
        return TaylorBounds(f), "Taylor models"
    return JacobianMeanValueBounds(f, k.J_lo, k.J_hi), "Jacobian bounds"


def _train(f, lo, hi, k, ctx, hidden, activation="relu"):
    """Train a network on ``f`` (rows z to rows) on ``[lo, hi]``: ``(network, f, bounds of f, what
    they are, a function that tells how many points were evaluated)``."""
    from .neural_network import fit_network, fit_step_network

    opts = ctx.budget.options
    exact, n_ev = f, 0

    def f(z):  # counts the points at which the map is evaluated (Taylor models: no points)
        nonlocal n_ev
        if isinstance(z, np.ndarray):
            n_ev += len(z)
        return exact(z)

    rng = ctx.rng("neural-abstraction")
    if activation == "step":
        net = fit_step_network(
            f, lo, hi, hidden, rng=rng, iterations=int(opts.get("swarm_iterations", 1000))
        )
    else:  # a small sigmoid layer needs the larger step size
        net = fit_network(
            f, lo, hi, hidden, rng=rng, iterations=int(opts.get("neural_iterations", 3000)),
            activation=activation, rate=1e-3 if activation == "relu" else 1e-2,
        )  # fmt: skip
    bounds, kind = known_bounds(f, lo, hi, net.n_out, k)
    return net, f, bounds, kind, lambda: n_ev


def _approximate(f, lo, hi, k, ctx, activation="relu"):
    """Train a network on ``f`` and prove its error on ``[lo, hi]``."""
    from .neural_abstraction import NeuralAbstraction, certify_error

    opts = ctx.budget.options
    relu = activation == "relu"
    hidden = opts.get("neural_hidden", (32, 32)) if relu else opts.get("sigmoid_hidden", (16,))
    net, f, bounds, kind, evaluated = _train(f, lo, hi, k, ctx, tuple(hidden), activation)
    cert = certify_error(
        f, net, lo, hi, bounds=bounds,
        max_boxes=int(opts.get("neural_max_boxes", 500_000)),
    )  # fmt: skip
    metrics = {
        "n_samples": evaluated(),
        "network_parameters": net.n_parameters,
        "n_certified_boxes": cert.n_boxes,
        "largest_error_bound": float(cert.epsilon.max()),
    }
    notes = (
        f"{'' if relu else activation + ' '}network {'x'.join(map(str, net.hidden))}, "
        f"proven error per output {np.array2string(cert.epsilon, precision=3)} on the whole "
        f"region ({cert.n_boxes} boxes, bounds of the map: {kind})",
        "n_samples counts the points at which the map was evaluated: training, and the search "
        "for points that refute the error",
    )
    # refused (an error of the run) when the budget did not suffice
    return NeuralAbstraction(net, cert, w_lo=k.w_lo, w_hi=k.w_hi), metrics, notes


def _complexity(last):
    return Complexity(
        (
            ComplexityStep(
                "training",
                "O(T B p): T iterations of B points, p network parameters",
                None,
                "derived: one forward and one backward pass per iteration",
            ),
            ComplexityStep(
                "error proof",
                "O(N L^2 h^3): N boxes, L layers of h neurons (bounds of every layer "
                "propagated back to the input)",
                None,
                "derived; N depends on the error to prove and grows exponentially with the "
                "number of inputs in the worst case (the source reports no bound)",
            ),
            last,
        )
    )


@register(
    "ddma.neural_abstraction.map",
    scope=Scope(time=("static",)),
    task="model",
    applies=_map_applies,
    sources=SOURCES,
    parameters={**PARAMETERS, "cells": "budget cells per axis of Z"},
    description="certified neural approximation of the KNOWN map (Mathiesen et al. 2025): a "
    "ReLU network trained on the map, its error proven on all of Z, network bounds plus the "
    "error on every cell; the grid of ddma.jacobian_image.points",
    access="model",
    complexity=_complexity(
        ComplexityStep("query", "O(sum_j log K_j) per point", None, "derived: locate the cell")
    ),
    version="1",
)
def _neural_map(view, ctx, activation="relu"):
    k = knowledge(view)
    n_out = k.J_lo.shape[0]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)
    D = view.sets["Z"]

    def f(z):
        return sysm.evaluate(z, np.zeros((1, n_w)))

    A, metrics, notes = _approximate(f, D.lo, D.hi, k, ctx, activation)
    P = _grid(D.lo, D.hi, ctx.budget.cells, ctx)
    res = _CellImage(_Boxes(A), P, n_out)
    return Outcome(
        _summary(res.guarantee), res, {**metrics, "representation_size": P.n_cells}, "cells",
        notes,
        record=map_record(
            view, res, res.guarantee, name="ddma.NeuralAbstraction", n_r=n_out,
            parameters={
                "hidden": list(A.network.hidden),
                "epsilon": A.epsilon.tolist(),
                "cells": list(map(int, P.shape)),
            },
        ),
    )  # fmt: skip


@register(
    "ddma.neural_sigmoid.map",
    scope=Scope(time=("static",)),
    task="model",
    applies=_map_applies,
    sources=SIGMOID,
    parameters={**SIGMOID_PARAMETERS, "cells": "budget cells per axis of Z"},
    description="a small sigmoid network trained on the KNOWN map, its error proven on all of Z "
    "(the nonlinear shape of Edwards et al. 2023); network bounds plus the error on every cell",
    access="model",
    complexity=_complexity(
        ComplexityStep("query", "O(sum_j log K_j) per point", None, "derived: locate the cell")
    ),
    version="1",
)
def _sigmoid_map(view, ctx):
    return _neural_map(view, ctx, "sigmoid")


class _Boxes:
    """The images of (x, u) boxes in the form :class:`_CellImage` reads."""

    def __init__(self, A):
        self.A, self.guarantee = A, A.guarantee

    def box_image(self, lo, hi, u, u_hi):
        return self.A.box_bounds(np.hstack([lo, u]), np.hstack([hi, u_hi]))


def _applies(b):
    why = _safety_applies(b)
    if why is None and not hasattr(b.sets["U"], "lo"):
        return "needs an input box (one network over states and inputs)"
    return why


@register(
    "ddma.neural_abstraction.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *SOURCES,
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={
        **PARAMETERS,
        "cells, inputs": "those of ddma.jacobian_image.safety",
    },
    description="certified neural approximation of the KNOWN system (Mathiesen et al. 2025): a "
    "ReLU network trained on the map over X x U, its error proven there and added to the "
    "disturbance; grid abstraction of the network system, maximal safety controller",
    access="model",
    complexity=_complexity(
        ComplexityStep(
            "abstraction and synthesis",
            "O(|Q| |P| (L^2 h^3 + T)) for T rounds of the fixed point",
            None,
            "derived: network bounds per cell and input point; ddma.safety",
        )
    ),
    version="2",
)
def _neural_safety(view, ctx, activation="relu"):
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
    A, metrics, notes = _approximate(f, lo, hi, k, ctx, activation)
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
    "ddma.neural_sigmoid.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        *SIGMOID,
        Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
        Citation("tabuada2009verification", "Thm. 6.6"),
    ],
    parameters={**SIGMOID_PARAMETERS, "cells, inputs": "those of ddma.jacobian_image.safety"},
    description="a small sigmoid network trained on the KNOWN map over X x U, its error proven "
    "there and added to the disturbance (the nonlinear shape of Edwards et al. 2023); grid "
    "abstraction of the network system, maximal safety controller",
    access="model",
    complexity=_complexity(
        ComplexityStep(
            "abstraction and synthesis",
            "O(|Q| |P| (L^2 h^3 + T)) for T rounds of the fixed point",
            None,
            "derived: network bounds per cell and input point; ddma.safety",
        )
    ),
    version="2",
)
def _sigmoid_safety(view, ctx):
    return _neural_safety(view, ctx, "sigmoid")
