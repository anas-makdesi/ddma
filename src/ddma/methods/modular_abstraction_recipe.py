"""Grid abstractions built one state at a time (Kim, Arcak and Zamani 2018; Kim and Arcak 2018)
in the comparison harness (:mod:`ddma.methods.modular_abstraction`).

- ``ddma.modular_abstraction.safety`` (``invariant_set``) and
  ``ddma.modular_abstraction.reach`` (``reach_avoid``): the grid, the input points and the box
  images of ``ddma.jacobian_image.safety`` and ``.reach``, but one module per state coordinate,
  over the states and inputs on which that coordinate depends (the entries of the known
  Jacobian bounds that are not zero), stored as decision diagrams, and the predecessor taken
  through the modules one after the other. The winning cells are the same as those of
  ``ddma.jacobian_image`` up to images that end within rounding of a grid line; the difference
  is the work: each module is computed on its own small grid. An entry whose coordinates all
  depend on each other gains nothing.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _summary, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..comparison._store import Codec, register_codec
from ..core import Assumption, Citation
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.builders import Scope
from .jacobian_image_recipe import _reach_applies, _safety_applies

_KIM = Citation("kim2018abstractions", "Defs. 4 to 7, Algs. 1 and 2, Thms. 2 and 3")
_CAV = Citation("kim2019flexible", "Sec. 6")
_IMAGE = Citation("makdesi2023thesis", "Sec. 3.1.2, Def. 8, Prop. 7, eqs. (3.10)-(3.11)")
_PARAMETERS = {"points_per_axis": "option, default 3"}


def _complexity(source):
    return Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(sum_i |Q_i| |P_i| r^{d_i} n_x), Q_i and P_i the cells and input points of the "
                "d_i states and the inputs on which x_i+ depends",
                None,
                "derived: one table per state coordinate (Alg. 1 of the source)",
            ),
            ComplexityStep(
                "synthesis",
                "O(T n_x |Q|^2 |P| log(|Q| |P|)) at worst, T rounds of n_x operations on decision "
                "diagrams; far less when each state depends on few others",
                None,
                source,
            ),
            ComplexityStep(
                "query",
                "O(sum_j log K_j + sum_l m_l b) per state, m_l the points of input axis l, b "
                "the number of bits of the state and input indices",
                None,
                "derived: look up the cell, choose the inputs one after the other",
            ),
        )
    )


def _axes(inputs):
    """The points of each input axis if the rows ``inputs`` are their product, else None."""
    axes = [np.unique(inputs[:, j]) for j in range(inputs.shape[1])]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))
    same = grid.shape == inputs.shape and np.array_equal(grid, inputs[np.lexsort(inputs.T[::-1])])
    return axes if same else None


def _product_inputs(applies, inputs):
    def check(view):
        why = applies(view)
        if why is None and _axes(inputs(view)) is None:
            return "needs input points that are a product of points per input axis"
        return why

    return check


def _abstraction(view, ctx, edges, inputs):
    from .jacobian_image import JacobianBoundImage
    from .modular_abstraction import Module, Wire, modular_abstraction

    k, n, m = knowledge(view), view.n_x, inputs.shape[1]
    sysm = view.system
    n_w = int(getattr(sysm, "n_w", 0) or 0)

    def f(x, u):  # the step without disturbance; [w_lo, w_hi] bounds the difference
        return np.asarray(sysm.step(x, u, np.zeros((x.shape[0], n_w))), float)

    A = (k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:])
    image = JacobianBoundImage(
        f, *A, k.w_lo, k.w_hi, points_per_axis=int(ctx.budget.options.get("points_per_axis", 3))
    )
    depends = (k.J_lo != 0) | (k.J_hi != 0)
    if not isinstance(getattr(view.sets["U"], "lo", None), np.ndarray):
        depends[:, n:] = True  # a finite set of inputs: the input Jacobian need not be known
    middle = np.concatenate([[(e[0] + e[-1]) / 2 for e in edges], [a[0] for a in _axes(inputs)]])
    states, us = [f"x{j}" for j in range(n)], [f"u{j}" for j in range(m)]
    names = states + us
    text = Assumption(
        "jacobian_bounds",
        f"bounds on the derivatives of the known map on X times the inputs ({k.origin}); a "
        "coordinate with zero bounds has no influence",
        source=_IMAGE,
    )

    # a grid may stick out of X (budget option grid="centred_unclipped"), a step may not
    X, P_lo, P_hi = view.sets["X"], *(np.array([e[s] for e in edges]) for s in (0, -1))
    X_lo, X_hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    inside_lo = np.where(P_lo < X_lo - 1e-12 * (1 + np.abs(X_lo)), X_lo, P_lo)
    inside_hi = np.where(P_hi > X_hi + 1e-12 * (1 + np.abs(X_hi)), X_hi, P_hi)

    def module(i):
        use = np.flatnonzero(depends[i])

        def box_image(lo, hi):
            z_lo, z_hi = np.tile(middle, (2, len(lo), 1))
            z_lo[:, use], z_hi[:, use] = lo, hi
            # not widened: Wire.hit compares it with the grid and widens it for the cells
            y_lo, y_hi = image.computed_box(z_lo[:, :n], z_hi[:, :n], z_lo[:, n:])
            y_lo, y_hi = y_lo[:, [i]], y_hi[:, [i]]
            stays = (y_lo >= inside_lo[i]) & (y_hi <= inside_hi[i])
            return np.where(stays, y_lo, np.nan), y_hi  # NaN: refused

        return Module([names[j] for j in use], states[i] + "'", box_image, text)

    modules = [module(i) for i in range(n)]
    wires = {name: Wire(edges=e) for name, e in zip(states, edges)}
    wires |= {name: Wire(values=a) for name, a in zip(us, _axes(inputs))}
    # 1e-9: the tolerance of ddma.jacobian_image at the lines of the grid
    abst = modular_abstraction(modules, wires, states, us, rounding=1e-9, time=view.time)
    abst.n_evaluations = image.n_evaluations
    return abst


def _is_controller(result):
    from .modular_abstraction import ModularController

    return isinstance(result, ModularController)


def _encode(c, level):
    """The plain arrays of a controller; no transitions at any level."""
    A = c.abstraction
    domain = c.winning.to_table(A.states).ravel()
    policy = c.policy.to_table(A.states + A.inputs).reshape(domain.size, -1)
    arrays = {"domain": domain, "allowed_domain": policy[domain]}
    arrays |= {f"edges_{j}": np.asarray(A.wires[k].edges) for j, k in enumerate(A.states)}
    arrays |= {f"values_{j}": np.asarray(A.wires[k].values) for j, k in enumerate(A.inputs)}
    if c.layers is not None:
        value = np.full(domain.size, np.inf)
        for steps, layer in enumerate(c.layers):
            value[layer.to_table(A.states).ravel()] = steps
        arrays["value_domain"] = value[domain]
    return arrays, {"type": type(c).__name__}


def _decode(arrays, meta):
    """The controller without the modules (they are not stored), so its abstraction can only
    look up cells and it has no guarantee."""
    from ..numerics.decision_diagrams import DecisionDiagrams
    from .modular_abstraction import ModularAbstraction, ModularController, Wire

    n = sum(k.startswith("edges_") for k in arrays)
    m = sum(k.startswith("values_") for k in arrays)
    states, us = tuple(f"x{j}" for j in range(n)), tuple(f"u{j}" for j in range(m))
    wires = {k: Wire(edges=arrays[f"edges_{j}"]) for j, k in enumerate(states)}
    wires |= {k: Wire(values=arrays[f"values_{j}"]) for j, k in enumerate(us)}
    store = DecisionDiagrams({k: w.n for k, w in wires.items()})
    shape = [wires[k].n for k in states]
    domain = np.asarray(arrays["domain"], bool)
    allowed = np.zeros((domain.size, int(np.prod([wires[k].n for k in us]))), bool)
    allowed[domain] = arrays["allowed_domain"]
    layers = None
    if "value_domain" in arrays:
        value = np.full(domain.size, np.inf)
        value[domain] = arrays["value_domain"]
        top = int(value[domain].max()) if domain.any() else 0
        layers = tuple(store.table(states, (value == k).reshape(shape)) for k in range(top + 1))
    abst = ModularAbstraction(store, wires, states, us, tuple(f"{k}'" for k in states), ())
    return ModularController(
        abst,
        store.table(states, domain.reshape(shape)),
        store.table(states + us, allowed.reshape(shape + [wires[k].n for k in us])),
        layers,
    )


register_codec(
    Codec(
        "modular_controller",
        matches=_is_controller,
        encode=_encode,
        decode=_decode,
        description=(
            "winning cells of a controller computed through modules (R-0160): edges_i (cell "
            "edges per state axis), values_j (points per input axis), domain (winning cells, C "
            "order), allowed_domain (allowed inputs, C order over the input axes, rows of the "
            "winning cells in order), value_domain (proven steps to the target, reach-avoid "
            "only). No transitions are stored at any level."
        ),
    ),
    replace_existing=True,
)


def _outcome(view, abst, ctrl):
    from ..core import Box

    sizes = [len(m.inputs) for m in abst.modules]
    metrics = {
        "n_samples": abst.n_evaluations,
        "representation_size": int(ctrl.n_winning()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": int(abst.n_transitions()),
    }
    notes = (
        f"{len(sizes)} modules with {', '.join(map(str, sizes))} inputs instead of one with "
        f"{len(abst.states) + len(abst.inputs)}",
        f"{sum(m.relation.n_nodes for m in abst.modules)} decision nodes for the modules",
    )
    P = abst.partition
    return Outcome(
        _summary(ctrl.guarantee), ctrl, metrics, "winning cells", notes,
        record=lambda: abst.as_abstraction(concrete_of(view, Box(P.lo, P.hi))),
    )  # fmt: skip


@register(
    "ddma.modular_abstraction.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_product_inputs(_safety_applies, lambda view: input_points(view.sets["U"], 2)),
    sources=[_KIM, _CAV, _IMAGE, Citation("tabuada2009verification", "Thm. 6.6")],
    parameters={
        "cells": "budget cells per state axis, uniform grid on X",
        "inputs": "options['input_cells'] (default: budget cells) points per input axis, ends "
        "included (as ddma.jacobian_image.safety)",
        **_PARAMETERS,
    },
    description="one module per state coordinate on the grid and with the box images of "
    "ddma.jacobian_image.safety, decision diagrams, maximal safety controller",
    access="model",
    complexity=_complexity("derived for the safety fixed point"),
    version="1",
)
def _safety(view, ctx):
    X, cells = view.sets["X"], int(ctx.budget.cells)
    k_u = int(ctx.budget.options.get("input_cells", cells))
    P = RectangularPartition.uniform(X.lo, X.hi, [cells] * view.n_x)
    abst = _abstraction(view, ctx, P.edges, input_points(view.sets["U"], k_u))
    return _outcome(view, abst, abst.safety(view.spec.sets["safe"]))


@register(
    "ddma.modular_abstraction.reach",
    scope=Scope(time=("discrete",)),
    task="reach_avoid",
    applies=_reach_applies,
    sources=[_KIM, _CAV, _IMAGE, Citation("tabuada2009verification", "Thm. 6.10")],
    parameters={
        "grid, inputs": "those of ddma.jacobian_image.reach (budget options cells_per_axis, "
        "grid, input_axes)",
        **_PARAMETERS,
    },
    description="one module per state coordinate on the grid and with the box images of "
    "ddma.jacobian_image.reach, decision diagrams, reach-avoid fixed point",
    access="model",
    complexity=_complexity("derived for the reach-avoid fixed point"),
    version="1",
)
def _reach(view, ctx):
    from ..catalogue._reach import _avoid_boxes, reach_grid

    P, inputs, _ = reach_grid(view, ctx)
    abst = _abstraction(view, ctx, P.edges, inputs)
    avoid = _avoid_boxes(view.spec.sets.get("avoid"))
    return _outcome(view, abst, abst.reach_avoid(view.spec.sets["target"], avoid))
