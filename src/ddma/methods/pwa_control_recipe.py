"""Control abstraction of piecewise-affine systems (Yordanov et al. 2012, as in Belta et al.
2017, Ch. 9) in the harness.

``ddma.pwa_control.safety`` (model track, ``invariant_set`` task): on linear (affine)
discrete-time entries, the system is a PWA system with one mode on the regions of a uniform
grid of X (budget cells per axis, capped at ``MAX_CELLS``), the disturbance box enters
additively through E (ddma's extension, R-0048), the control abstraction is built with
robustness ``eps`` (option, default 1e-3 of the smallest input range) without stuttering
inputs (safety needs none), and the safety game keeps the regions inside the safe set.
The certified set is the union of the winning regions; the input at a state is the centre of
the strategy's input region of its region.
"""

# ruff: noqa: E741  (l is the region index, as in the source's notation)

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import _needs, _summary
from ..catalogue._records import concrete_of
from ..comparison._core import register
from ..core import Box, Citation
from ..core.guarantee.builders import Scope
from ..core.system.statespace import LinearSystem

MAX_CELLS = 6  # regions per axis (the input arrangement per region grows fast)
MAX_N_X = 2
MAX_N_U = 2


def _support(sysm):
    dist = getattr(sysm, "disturbance", None)
    sup = getattr(dist, "support", dist)
    return sup if isinstance(sup, Box) else None


def _applies(b):
    sysm = b.system
    if not isinstance(sysm, LinearSystem):
        return "needs a linear (affine) system"
    why = _needs("safety", "bounded")(b)
    if why:
        return why
    n, m = sysm.A.shape[0], sysm.B.shape[1]
    if n > MAX_N_X or m > MAX_N_U:
        return f"polygon clipping path only (at most {MAX_N_X} states and {MAX_N_U} inputs)"
    if sysm.E is not None and np.any(sysm.E) and _support(sysm) is None:
        return "needs the disturbance as a box"
    X = b.sets.get("X")
    if not isinstance(X, Box) or not np.all(np.isfinite(X.lo)) or not np.all(np.isfinite(X.hi)):
        return "needs a bounded state box X (the domain of the regions)"
    U = b.sets.get("U")
    if not isinstance(U, Box) or not np.all(np.isfinite(U.lo)) or not np.all(np.isfinite(U.hi)):
        return "needs a bounded input box U"
    try:
        import scipy  # noqa: F401
    except ImportError:
        return "needs SciPy (pip install ddma[lp])"
    return None


class PWASafety:
    """The certified set and inputs of the harness run (winning regions, positional
    strategy); ``guarantee`` is the controller's (Prop. 9.4, R-0048)."""

    def __init__(self, controller):
        self.controller = controller
        S = controller.abstraction.system
        self._system = S
        s0 = controller.start()[0]
        self._u = np.full((S.n_regions, S.n_u), np.nan)
        for l in np.flatnonzero(controller.winning):
            j = controller._choice.get((int(l), s0, -1))
            if j is not None:
                self._u[l] = controller.abstraction.inputs[j].center

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in a winning region."""
        l = self._system.region_of(x)
        ok = l >= 0
        out = np.zeros(l.shape, bool)
        out[ok] = self.controller.winning[l[ok]]
        return out

    def safe_inputs(self, x):
        """``(u, has)``: the input of the region of each row, and whether it has one."""
        l = self._system.region_of(x)
        has = self.contains(x)
        u = np.full((l.size, self._system.n_u), np.nan)
        u[has] = self._u[l[has]]
        return u, has & np.all(np.isfinite(u), axis=1)

    def safe_input(self, x) -> np.ndarray:
        """The input of the region of each row (NaN outside the winning regions)."""
        return self.safe_inputs(x)[0]

    @property
    def guarantee(self):
        """The controller's guarantee."""
        return self.controller.guarantee


@register(
    "ddma.pwa_control.safety",
    scope=Scope(time=("discrete",)),
    task="invariant_set",
    applies=_applies,
    sources=[
        Citation("belta2017formal", "Props. 9.1-9.4, Alg. 17, Def. 9.1"),
        Citation("yordanov2012temporal", "Secs. IV-V"),
    ],
    parameters={
        "cells": f"budget cells per state axis (at most {MAX_CELLS}), uniform grid of X; "
        "one region per cell, one mode (the entry's affine map)",
        "eps": "options['pwa_eps'] (default 1e-3 of the smallest input range): robustness "
        "radius of the input regions (Alg. 17 line 7)",
        "disturbance": "E W added to the region's image (Minkowski sum) [elementary, R-0048]",
    },
    description="Yordanov et al. 2012 control abstraction (Belta et al. 2017, Ch. 9) of the "
    "entry as a one-mode PWA system on grid regions; safety game on the regions",
    access="model",
    complexity=Complexity(
        (
            ComplexityStep(
                "abstraction",
                "O(|L|^2) polytope operations for the reachable regions, plus the input "
                "arrangement per region (up to O(2^|Post|) sets, polynomial in |Post| for "
                "1-2 inputs)",
                None,
                "belta2017formal Sec. 9.4: O(|L| 2^|L|) iterations of polyhedral operations "
                "in the worst case",
            ),
            ComplexityStep(
                "synthesis",
                "O(|L| |Sigma_c|) edges, Emerson-Lei game (safety: one Fin set)",
                None,
                "derived: product with the one-state automaton",
            ),
        )
    ),
    version="1",
)
def _pwa_safety(view, ctx):
    from ..core.geometry.polytope import Polytope
    from ..core.goal.automata import Acceptance, Automaton, Edge
    from ..core.goal.ltl import Formula
    from .pwa_control import PWASystem, control_abstraction, synthesize

    sysm = view.system
    n = sysm.A.shape[0]
    X, U = view.sets["X"], view.sets["U"]
    S = view.spec.sets["safe"]
    cells = min(int(ctx.budget.cells), MAX_CELLS)
    edges = [np.linspace(X.lo[i], X.hi[i], cells + 1) for i in range(n)]
    W = None
    E = sysm.E
    if E is not None and np.any(E):
        Wb = _support(sysm)
        W = Polytope.from_box(Wb).affine_image(np.asarray(E, float))
    c = getattr(sysm, "c", None)
    pwa = PWASystem.from_grid(edges, sysm.A, sysm.B, c, U, W)
    du = float(np.min(np.asarray(U.hi, float) - np.asarray(U.lo, float)))
    eps = float(ctx.budget.options.get("pwa_eps", 1e-3 * du))
    T = control_abstraction(pwa, eps, stuttering=False)
    safe_regions = [
        l for l in range(pwa.n_regions)
        if np.all(pwa.regions[l].box_hull().lo >= np.asarray(S.lo) - 1e-12)
        and np.all(pwa.regions[l].box_hull().hi <= np.asarray(S.hi) + 1e-12)
    ]  # fmt: skip
    aut = Automaton(
        n_states=1, initial=((0,),), aps=("safe",), n_sets=1,
        acceptance=Acceptance("Inf", set=0),
        edges=(Edge(0, Formula.ap("safe"), (0,), frozenset({0})),),
    )  # one state; no edge leaves the safe regions  # fmt: skip
    ctrl = synthesize(T, aut, {"safe": safe_regions}, stuttering=False)
    out = PWASafety(ctrl)
    metrics = {
        "n_samples": 0,
        "representation_size": int(ctrl.winning.sum()),
        "n_abstract_states": pwa.n_regions,
        "n_abstract_inputs": int(T.stats["kept"]),
        "n_transitions": int(sum(len(q.successors) for q in T.inputs)),
    }
    notes = (
        f"{cells}^{n} regions, eps = {eps:.3g}; input regions: {T.stats['nonempty']} "
        f"non-empty, {T.stats['large']} above eps, {T.stats['kept']} kept",
    )

    def rec():  # T_c alternatingly simulated by the entry's system (region outputs)
        return T.as_abstraction(concrete_of(view))

    return Outcome(_summary(out.guarantee), out, metrics, "winning regions", notes, record=rec)
