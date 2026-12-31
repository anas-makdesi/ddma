"""Finite-horizon output safety when the controller reads the state with an error: the two
grid controllers of the comparison's ``output_safety_control`` task on entries with a reading
error (batch H2, 2026-12-18).

- :func:`reading_cell_horizon`: no memory of past readings. The abstract state is the cell of
  the current reading (:func:`ddma.core.build_measured_abstraction`; [reissig2017feedback]
  Sec. VI-B, [liu2016finite] Def. 3.1 without delay; R-0075); the safe labels are robust (every
  state that may be read in the cell has its output in the safe box) and the finite-horizon
  safety game is solved by :func:`ddma.safety_horizon` (backward recursion with a step counter).
- :func:`knowledge_horizon`: memory of past readings as a knowledge box
  (:func:`ddma.core.build_knowledge_abstraction`; [majumdar2020abstraction] Alg. 1, Prop. 4.1,
  Cor. 3.4; R-0076), same labels and game on the knowledge boxes.

Both take a discrete-time :class:`ddma.core.LinearSystem` plant, a bounded box ``X`` of true
states (pairs whose successors may leave it are disabled), the box of reading errors ``V``
(every coordinate read) and the output's safe box. The successor oracle is the exact box image
of the linear map plus the disturbance box (:func:`ddma.methods.reduced_control._linear_image`).

The controllers have the methods the task's closed-loop check calls (``certified``, ``start``,
``choose``, ``update``; see :class:`ddma.methods.reduced_control.ReducedModelController`);
``start``, ``choose`` and ``update`` get readings, ``certified`` true initial states.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import numpy as np

from ..core import Box, Citation, Guarantee, SpecificationSatisfied

__all__ = [
    "ReadingCellHorizonController",
    "KnowledgeHorizonController",
    "MeasuredHorizonResult",
    "reading_cell_horizon",
    "knowledge_horizon",
    "plant_oracle",
    "output_safe_boxes",
]

SPEC = "output_safety_control"
LIU_OZAY = Citation("liu2016finite", "Def. 3.1, Thm. 4.2 (no delay)")
REISSIG_VI = Citation("reissig2017feedback", "Sec. VI-B, Thm. VI.4, Cor. VI.5")
MAJUMDAR = Citation("majumdar2020abstraction", "Alg. 1, Prop. 4.1, Cor. 3.4")
HORIZON_GAME = Citation(
    "reissig2017feedback", "Thm. VI.3 (step counter as controller state; backward recursion)"
)


def plant_oracle(plant, W):
    """Exact successor boxes of :math:`A x + B u + c + E w`, :math:`w \\in W` (the exact Jacobian
    of a linear map through the bounded-derivative cones, [makdesi2023thesis] Sec. 3.1.2,
    which are the exact box hulls; the disturbance as an additive box)."""
    from .reduced_control import _box, _linear_image

    n = plant.A.shape[0]
    E = plant.E
    if E.shape[1]:
        W = _box(W, E.shape[1], "W")
        wc, wr = 0.5 * (W.lo + W.hi), 0.5 * (W.hi - W.lo)
        c, wrad = plant.c + E @ wc, np.abs(E) @ wr
    else:
        c, wrad = plant.c, np.zeros(n)
    return _linear_image(plant.A, plant.B, c, -wrad, wrad, origin="exact Jacobian of the plant")


def output_safe_boxes(lo, hi, C, safe: Box) -> np.ndarray:
    """Mask over the boxes ``[lo, hi]`` (rows) of true states: the output interval
    :math:`C [lo, hi]` lies in the box ``safe`` [elementary: interval arithmetic]."""
    C = np.asarray(C, float)
    ctr, rad = 0.5 * (lo + hi), 0.5 * (hi - lo)
    oc, orad = ctr @ C.T, rad @ np.abs(C).T
    ok = np.all(oc - orad >= safe.lo, axis=1) & np.all(oc + orad <= safe.hi, axis=1)
    return ok & np.all(np.isfinite(lo) & np.isfinite(hi), axis=1)


def _pick(ps, pick, rng):
    if ps.size == 0:
        return None
    if pick == "random":
        rng = np.random.default_rng() if rng is None else rng
        return int(ps[rng.integers(ps.size)])
    if pick in ("center", "first"):
        return int(ps[0])
    raise ValueError("pick must be 'center', 'first' or 'random'")


@dataclass(eq=False)
class ReadingCellHorizonController:
    """The finite-horizon controller on reading cells: at step :math:`k` it applies an input
    allowed in the cell of the current reading (R-0075; [reissig2017feedback] Thm. VI.4 with
    the step counter as memory). Memory: the step :math:`k`."""

    controller: Any  # ddma.HorizonController on the measured abstraction
    inputs: np.ndarray
    guarantee: Guarantee
    measures_plant: bool = field(default=True, init=False)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def _cell(self, y):
        try:
            return self.controller.abstraction.relation.witness.reading_cell(y)
        except ValueError:
            return None

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0`` (true states): every reading cell the state may be
        read in is winning at step 0."""
        x0 = np.atleast_2d(np.asarray(x0, float))
        a = self.controller.abstraction
        wit = a.relation.witness
        X = a.state_box
        D = self.controller.domains[0]
        out = np.zeros(len(x0), bool)
        for t, x in enumerate(x0):
            if np.any(x < X.lo) or np.any(x > X.hi):
                continue
            cells = wit.abstract_states(x)
            out[t] = cells.size > 0 and bool(D[cells].all())
        return out

    def start(self, y0):
        """Memory 0 when the first reading's cell is winning at step 0, else None."""
        q = self._cell(y0)
        return 0 if q is not None and self.controller.domains[0][q] else None

    def choose(self, y, memory=None, pick: str = "center", rng=None):
        """``(u, p)`` for the reading ``y`` at step ``memory``; ``(None, None)`` outside."""
        if memory is None or memory > self.horizon:
            return None, None
        q = self._cell(y)
        if q is None:
            return None, None
        p = _pick(self.controller.allowed_inputs(q, memory), pick, rng)
        return (None, None) if p is None else (self.inputs[p].copy(), p)

    def update(self, memory, u=None, y_next=None):
        """Next step (the reading is used by the next :meth:`choose`)."""
        return memory + 1


@dataclass(eq=False)
class KnowledgeHorizonController:
    """The finite-horizon controller on knowledge boxes: memory ``(q, k)``, the knowledge box
    and the step; after each input it moves to the box that
    :meth:`ddma.core.KnowledgeAbstraction.update` gives for the next reading's cell (R-0076)."""

    controller: Any  # ddma.HorizonController on the knowledge abstraction
    inputs: np.ndarray
    guarantee: Guarantee
    measures_plant: bool = field(default=True, init=False)

    @property
    def horizon(self) -> int:
        """Horizon N in steps."""
        return self.controller.horizon

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0`` (true states): every reading cell the state may be
        read in has a start box winning at step 0
        (:meth:`ddma.core.KnowledgeController.guaranteed`)."""
        from ..core import KnowledgeController

        a = self.controller.abstraction
        shim = SimpleNamespace(abstraction=a, value=None, domain=self.controller.domains[0])
        return KnowledgeController(shim).guaranteed(np.atleast_2d(np.asarray(x0, float)))

    def start(self, y0):
        """``(q_0, 0)``: the start box of the first reading, or None when it is not winning."""
        a = self.controller.abstraction
        try:
            q = int(a.start[a.reading_cell(y0)])
        except ValueError:
            return None
        if q < 0 or not self.controller.domains[0][q]:
            return None
        return (q, 0)

    def choose(self, y=None, memory=None, pick: str = "center", rng=None):
        """``(u, p)`` in the knowledge box of ``memory``; the reading was already taken in by
        :meth:`start` / :meth:`update`."""
        if memory is None:
            return None, None
        q, k = memory
        if k > self.horizon:
            return None, None
        p = _pick(self.controller.allowed_inputs(q, k), pick, rng)
        return (None, None) if p is None else (self.inputs[p].copy(), p)

    def update(self, memory, u_a, y_next):
        """Next memory from the input index ``u_a`` and the next reading ``y_next``; None when
        that reading is impossible (it cannot be for a sound oracle and error box)."""
        q, k = memory
        a = self.controller.abstraction
        try:
            return (a.update(q, int(u_a), a.reading_cell(y_next)), k + 1)
        except ValueError:
            return None


@dataclass(eq=False)
class MeasuredHorizonResult:
    """What :func:`reading_cell_horizon` and :func:`knowledge_horizon` return: ``controller``,
    ``abstraction``, ``guarantee``, ``info``."""

    controller: Any
    abstraction: Any
    guarantee: Guarantee
    info: dict = field(default_factory=dict)

    def certified(self, x0) -> np.ndarray:
        """One boolean per row of ``x0`` (see the controller)."""
        return self.controller.certified(x0)

    def controller_object(self):
        """The controller (the harness's controller-provider capability)."""
        return self.controller


def _check(plant, X, V, inputs):
    from .reduced_control import _box, _check_plant

    _check_plant(plant)
    n, mu = plant.B.shape
    X = _box(X, n, "X")
    V = _box(V, n, "V")
    inputs = np.atleast_2d(np.asarray(inputs, float))
    if inputs.shape[1] != mu:
        raise ValueError(f"the input points must have {mu} columns")
    return X, V, inputs


def reading_cell_horizon(plant, X, V, W, safe_output: Box, steps: int, *, inputs, cells):
    """Finite-horizon output safety on reading cells (module docstring): grid of ``cells`` per
    axis on :math:`X + V`, robust safe labels, :func:`ddma.safety_horizon`."""
    from ..core import BoxMeasurement, build_measured_abstraction, restrict
    from ..core.controller.measurement import _cell_consistent
    from ..synthesis.controllers import safety_horizon

    X, V, inputs = _check(plant, X, V, inputs)
    n = plant.A.shape[0]
    meas = BoxMeasurement(n, V)
    abst = build_measured_abstraction(
        plant_oracle(plant, W),
        meas,
        X,
        inputs,
        tuple(int(c) for c in cells),
        system=restrict(plant, X, allow_larger=True),
        method_name="ddma.measured.reading_cells",
    )
    lo, hi, ok = _cell_consistent(abst)  # states that may be read in each cell
    safe = output_safe_boxes(lo, hi, plant.C, safe_output) & ok
    hc = safety_horizon(abst, np.tile(safe, (int(steps) + 1, 1)))
    g = Guarantee(
        SpecificationSatisfied(SPEC),
        sources=(REISSIG_VI, LIU_OZAY, HORIZON_GAME),
        results=("R-0075",),
        depends_on=(abst.guarantee,),
        note="the controller reads the state with an error in V and acts on the cell of its "
        "reading; 'x may be read in the cell' is a feedback refinement relation (R-0075); a "
        "cell is safe when every state that may be read there has its output in the safe box; "
        "finite-horizon safety by backward recursion with the step as memory [elementary]; "
        "holds from every true initial state all of whose reading cells are winning",
    )
    ctrl = ReadingCellHorizonController(hc, inputs, g)
    return MeasuredHorizonResult(ctrl, abst, g, info={"cells": tuple(cells), "X": X, "V": V})


def knowledge_horizon(
    plant,
    X,
    V,
    W,
    safe_output: Box,
    steps: int,
    *,
    inputs,
    reading_cells,
    knowledge_cells,
    max_states: int = 2_000_000,
):
    """Finite-horizon output safety on knowledge boxes (module docstring): reading grid of
    ``reading_cells`` per axis on :math:`X + V`, knowledge grid of ``knowledge_cells`` per
    axis on ``X`` (it should line up with the reading cells, see
    :func:`ddma.core.build_knowledge_abstraction`), robust safe labels
    (:meth:`ddma.core.KnowledgeAbstraction.boxes`), :func:`ddma.safety_horizon`."""
    from ..core import BoxMeasurement, build_knowledge_abstraction
    from ..synthesis.controllers import safety_horizon

    X, V, inputs = _check(plant, X, V, inputs)
    n = plant.A.shape[0]
    meas = BoxMeasurement(n, V)
    abst = build_knowledge_abstraction(
        plant_oracle(plant, W),
        meas,
        X,
        inputs,
        tuple(int(c) for c in reading_cells),
        tuple(int(c) for c in knowledge_cells),
        max_states=max_states,
        split=range(n),  # split along every axis, so past readings shrink the box
    )
    lo, hi = abst.boxes()
    safe = output_safe_boxes(lo, hi, plant.C, safe_output)
    hc = safety_horizon(abst, np.tile(safe, (int(steps) + 1, 1)))
    g = Guarantee(
        SpecificationSatisfied(SPEC),
        sources=(MAJUMDAR, REISSIG_VI, HORIZON_GAME),
        results=("R-0076",),
        depends_on=(abst.guarantee,),
        note="the controller reads the state with an error in V and keeps a knowledge box (a box "
        "of the knowledge grid holding every state consistent with its readings and inputs); "
        "the boxes form a run of the knowledge abstraction (R-0076); a box is safe when the "
        "output of each of its states is in the safe box; finite-horizon safety by backward "
        "recursion with the step as memory [elementary]",
    )
    ctrl = KnowledgeHorizonController(hc, inputs, g)
    return MeasuredHorizonResult(
        ctrl,
        abst,
        g,
        info={
            "reading_cells": tuple(reading_cells),
            "knowledge_cells": tuple(knowledge_cells),
            "X": X,
            "V": V,
        },
    )
