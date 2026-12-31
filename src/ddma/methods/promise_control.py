"""Controllers of single parts that keep promises with a time limit (core part 14b, R-0239).

A part :math:`x^+ = f(x, u, w)` of a network receives :math:`w` from its neighbours and from
outside. Its contract (:class:`~ddma.core.Contract`) assumes a promise about :math:`w` and
guarantees a promise about :math:`x`; both can be timetables, deadlines or "back within"
(:class:`~ddma.core.Promise`). :func:`control_part` looks for a controller of the part alone:

1. a grid on the states and a list of inputs give, for each set of received values that occurs in
   the assumption, a finite abstraction whose successor cells cover every step (Reissig, Weber and
   Rungger 2017, Thm. VIII.4, ``reissig2017feedback``);
2. a safety game on (cell, monitor state of the guarantee, state of the assumption) is solved: the
   controller loses only by breaking its promise while its neighbours keep theirs. This is the
   standard product of a finite system with a safety automaton (``baier2008principles``, Sec. 4.2)
   and the greatest fixed point of the controllable predecessor (``tabuada2009verification``,
   Sec. 6.2).

What the controller knows of its neighbours is chosen with ``knows``: ``"time"``, only the step
number (it is then ready for every state of its neighbours' promises that is possible at that
step), or ``"received"``, also every value :math:`w(k)` after the step in which it arrived.
With ``sees`` it also reads some coordinates of :math:`w(k)` **before** it chooses :math:`u(k)`, for
example the temperature of one neighbour now (the information structure of Saoud, Girard and
Fribourg 2021, Sec. II-B, ``saoud2021contract``, here without a model of how the neighbour moves).

:class:`ControlledPart` is the part with its controller inside. It is a component of
:func:`ddma.core.interconnect` whose memory (monitor states) is part of its state, and it brings
the proof of its contract with it, so :func:`ddma.core.check_contracts` can combine such parts.
"No controller found" proves nothing: the grid may be too coarse.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.finite_model.finite import as_finite
from ..core.geometry.sets import Box
from ..core.network.contracts import Contract, ContractCheck, _own_disturbances, _with_disturbance
from ..core.network.promises import Promise, Region, as_promise
from ..core.system.statespace import DiscreteTimeSystem
from .symbolic import build_box_abstraction

__all__ = ["ControlledPart", "PartController", "control_part"]

KNOWS = ("time", "received")


# ------------------------------------------------------------------------- cells and monitors


def cell_moves(P: Promise, state: int, lo, hi) -> tuple[list, np.ndarray]:
    """How the monitor of ``P`` can move from ``state`` when the value read lies somewhere in the
    closed cell :math:`[lo, hi]` (one row per cell): the pairs ``(cells that can take it, next
    state)``, and the cells that hold a value that breaks the promise."""
    out: dict = {}
    for R, t in P.regions(state):
        above = np.where(R.lo_open, hi > R.lo, hi >= R.lo)
        below = np.where(R.hi_open, lo < R.hi, lo <= R.hi)
        meets = np.all(above & below, axis=1)
        out[t] = out[t] | meets if t in out else meets
    whole = np.zeros(len(lo), bool)
    for R, _ in P.whole_guards(state):
        whole |= R.holds(lo) & R.holds(hi)
    bad = np.zeros(len(lo), bool)
    for q in np.flatnonzero(~whole):  # cells that no single guard holds
        where, kept = P.branches(state, Region.of(Box(lo[q], hi[q])))
        bad[q] = not kept
        for _, t in where:  # also the slivers of rounding
            out.setdefault(t, np.zeros(len(lo), bool))[q] = True
    return [(m, t) for t, m in out.items() if m.any()], bad


class PartAbstractions:
    """The finite abstractions of one part on one grid, one per box of received values."""

    def __init__(self, system, X: Box, cells, inputs):
        self.system, self.X = system, X
        self.cells = [int(cells)] * X.dim if np.ndim(cells) == 0 and np.isscalar(cells) else cells
        self.inputs = np.atleast_2d(np.asarray(inputs, dtype=float))
        if self.inputs.shape[1] != int(system.n_u):
            raise ValueError(f"an input point must have {int(system.n_u)} coordinate(s)")
        self._made: dict = {}
        self.grid = None

    def at(self, W: Box):
        """The abstraction for received values in ``W``."""
        key = (W.lo.tobytes(), W.hi.tobytes())
        if key not in self._made:
            part = _with_disturbance(self.system, W)
            self._made[key] = a = build_box_abstraction(
                lambda lo, hi, u: part.successor_box(lo, hi, u, u),
                self.X,
                self.inputs,
                self.cells,
                how="successor boxes of the part for one box of received values",
                method_name="ddma.promise_control",
            )
            self.grid = a.X
        return self._made[key]


# ------------------------------------------------------------------------------ the controller


@dataclass(eq=False)
class PartController:
    """The controller found by :func:`control_part`.

    ``winning``: the cells from which the contract can be kept from step 0 on. ``contract``,
    ``system``, ``knows`` as asked. A controller has a memory, the pair of the monitor state
    :math:`g` of its own promise and the state :math:`m` of what it knows about the others;
    :meth:`act` and :meth:`after` use and update it."""

    system: Any
    contract: Contract
    knows: str
    grid: Any
    inputs: np.ndarray
    winning: np.ndarray
    initial: tuple
    _win: dict = field(repr=False, default_factory=dict)
    _ahead: dict = field(repr=False, default_factory=dict)
    _assumed: Promise = field(repr=False, default=None)
    _allowed: dict = field(repr=False, default_factory=dict)
    sees: tuple = ()
    _views: dict = field(repr=False, default_factory=dict)
    _edges: tuple = field(repr=False, default=())

    @property
    def found(self) -> bool:
        """There is at least one winning cell."""
        return bool(self.winning.any())

    def winning_fraction(self) -> float:
        """The share of cells that are winning."""
        return float(self.winning.mean())

    def covers(self, S: Box) -> bool:
        """Every cell that meets the box ``S`` of start states is winning, and ``S`` lies in the
        grid."""
        lo, hi = self.grid.cell_boxes(np.arange(self.grid.n_cells))
        inside = np.all(S.lo >= lo.min(axis=0)) and np.all(S.hi <= hi.max(axis=0))
        meets = np.all((lo <= S.hi) & (hi >= S.lo), axis=1)
        return bool(inside and np.all(self.winning[meets]))

    def allowed(self, g: int, m: int, slab: int = 0) -> np.ndarray:
        """``[cell, input]``: the inputs allowed after the own state was read (``g`` is the monitor
        state after reading it). ``slab``: the number of the slab that holds the received values
        that the controller sees (always 0 without ``sees``)."""
        key = (g, m, slab)
        if key not in self._allowed:
            view = self._views[m][slab]
            self._allowed[key] = _good_inputs(self._win, g, view, self.grid, self.inputs)
        return self._allowed[key]

    def slab_of(self, w) -> int:
        """The number of the slab that holds the seen coordinates of ``w``."""
        if not self.sees:
            return 0
        if w is None:
            raise ValueError("this controller reads received values: give w")
        w = np.asarray(w, dtype=float).reshape(-1)
        at = [
            int(np.clip(np.searchsorted(e, w[j], "right") - 1, 0, len(e) - 2))
            for j, e in zip(self.sees, self._edges, strict=True)
        ]
        return int(np.ravel_multi_index(at, [len(e) - 1 for e in self._edges]))

    def act(self, memory, x, w=None) -> tuple[np.ndarray, tuple]:
        """The input for the state ``x`` (the allowed one with the smallest norm) and the memory
        after reading ``x``. ``w``: what is received in this step; only the coordinates ``sees`` are
        read. When the promises are already broken: the input with the smallest norm, and a memory
        with :math:`g = -1`."""
        g, m = memory
        x = np.asarray(x, dtype=float).reshape(-1)
        size = np.linalg.norm(self.inputs, axis=1)
        if g >= 0 and m >= 0 and bool(self.grid.contains(x[None])[0]):
            g2 = as_promise(self.contract.guarantee).step(g, x)
            if g2 is not None and all((g2, m2) in self._win for _, m2 in self._ahead[m]):
                q = int(self.grid.index_of(x[None])[0])
                row = self.allowed(g2, m, self.slab_of(w))[q]
                if row.any():
                    return self.inputs[int(np.argmin(np.where(row, size, np.inf)))], (g2, m)
        return self.inputs[int(np.argmin(size))], (-1, -1)

    def after(self, memory, w) -> tuple:
        """The memory after the step in which ``w`` was received."""
        g, m = memory
        if g < 0:
            return memory
        if self.knows == "time":
            return (g, self._ahead[m][0][1]) if self._ahead[m] else (-1, -1)
        t = self._assumed.step(m, w)
        return (-1, -1) if t is None else (g, t)

    def certificate(self, S: Box, name: str = "") -> ContractCheck:
        """Whether the contract is proven for every start state in ``S``."""
        how = f"safety game on {self.grid.n_cells} cells"
        if self.covers(S):
            return ContractCheck(name, "component", True, True, how)
        why = f"not decided: some start states lie in cells that are not winning ({how})"
        return ContractCheck(name, "component", True, False, why)

    def closed_loop(self, initial: Box | None = None) -> ControlledPart:
        """The part with this controller inside, started in the box ``initial`` (default: the
        initial set of the part)."""
        if initial is None:
            initial = self.system.initial
        if not isinstance(initial, Box):
            raise TypeError("give the box of start states (initial=)")
        return ControlledPart.make(self, initial)


@dataclass(frozen=True, kw_only=True)
class ControlledPart(DiscreteTimeSystem):
    """A part with its controller inside: state :math:`(x, g, m)` (the part's state and the
    controller's memory), output :math:`x`, received value :math:`w`, no input. Use it as a
    component of :func:`ddma.core.interconnect` with ``reads="output"`` and the contract it was
    made for; its proof goes with it (:meth:`certify_contract`)."""

    controller: Any = None
    start: Any = None

    @classmethod
    def make(cls, controller, start: Box) -> ControlledPart:
        """The closed loop of ``controller`` from the box ``start``."""
        s, n = controller.system, int(controller.system.n_x)
        g0, m0 = controller.initial

        def dynamics(X, U, W):
            out = np.empty_like(X)
            for r, row in enumerate(X):
                memory = tuple(int(v) for v in row[n:])
                seen = {"w": W[r]} if getattr(controller, "sees", ()) else {}
                u, memory = controller.act(memory, row[:n], **seen)
                out[r, :n] = np.asarray(s.step(row[:n], u, W[r])).reshape(-1)
                out[r, n:] = controller.after(memory, W[r])
            return out

        far = np.full(2, np.inf)
        return cls(
            dynamics=dynamics,
            state_space=Box(np.full(n + 2, -np.inf), np.r_[np.full(n, np.inf), far]),
            input_space=Box(np.zeros(0), np.zeros(0)),
            disturbance=s.disturbance,
            n_w=int(s.n_w),
            output_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
            output_map=lambda x: np.asarray(x)[..., :n],
            initial=Box(np.r_[start.lo, g0, m0], np.r_[start.hi, g0, m0]),
            time=s.time,
            name=getattr(s, "name", ""),
            controller=controller,
            start=start,
        )

    def certify_contract(self, contract, *, reads, initial=None, name="") -> ContractCheck | None:
        """The proof of ``contract`` for this closed loop, or None when it is not the contract the
        controller was made for (:func:`ddma.core.check_component` asks this first)."""
        c = self.controller
        if contract is not c.contract or reads != "output":
            return None
        S = self.initial if initial is None else initial
        n = int(c.system.n_x)
        if tuple(S.lo[n:]) != c.initial or tuple(S.hi[n:]) != c.initial:
            return None
        return c.certificate(Box(S.lo[:n], S.hi[:n]), name)


def _good_inputs(win, g: int, ahead, grid, inputs) -> np.ndarray:
    """``[cell, input]``: every successor cell, for every allowed received value, is winning (all
    inputs when no received value is allowed any more: then nothing is owed)."""
    good = np.ones((grid.n_cells, len(inputs)), bool)
    for abst, m in ahead:
        good &= as_finite(abst).all_in(win[g, m])
    return good


def _ahead(Aw: Promise, knows: str, abstractions: PartAbstractions) -> tuple[dict, dict, int]:
    """Per state of the controller's knowledge the pairs (abstraction for one box of received
    values, next state) and these boxes, and the initial state."""
    if knows == "received":
        boxes = {m: [R.box for R, _ in Aw.regions(m)] for m in Aw.reachable()}
        out = {
            m: [(abstractions.at(B), t) for B, (_, t) in zip(Bs, Aw.regions(m), strict=True)]
            for m, Bs in boxes.items()
        }
        return out, boxes, Aw.initial
    sets, back = Aw.states_by_step()
    out, kept = {}, {}
    for k, states in enumerate(sets):
        after = k + 1 if k + 1 < len(sets) else back
        boxes = [R.box for s in sorted(states) for R, _ in Aw.regions(s)]
        largest = [
            B
            for i, B in enumerate(boxes)
            if not any(
                np.all(B.lo >= C.lo) and np.all(B.hi <= C.hi) and (i > j or not _same(B, C))
                for j, C in enumerate(boxes)
                if j != i
            )
        ]
        out[k], kept[k] = [(abstractions.at(B), after) for B in largest], largest
    return out, kept, 0


def _slabs(ahead: dict, boxes: dict, sees: tuple, slices, abst: PartAbstractions):
    """Per state of the controller's knowledge, and per slab of the seen coordinates, the pairs
    (abstraction for the received values in the slab, next state); and the edges of the slabs."""
    if not sees:
        return {m: [pairs] for m, pairs in ahead.items()}, ()
    every = [B for Bs in boxes.values() for B in Bs]
    lo = np.min([B.lo for B in every], axis=0)[list(sees)]
    hi = np.max([B.hi for B in every], axis=0)[list(sees)]
    if not np.all(np.isfinite([lo, hi])):
        raise ValueError("the assumption must bound the received values that the controller sees")
    if np.ndim(slices) == 0:
        if int(slices) != slices or slices < 1:
            raise ValueError("slices must be a whole number >= 1")
        edges = tuple(np.linspace(a, b, int(slices) + 1) for a, b in zip(lo, hi))
    else:
        edges = tuple(np.asarray(e, dtype=float).reshape(-1) for e in slices)
        if len(edges) != len(sees) or any(e.size < 2 or np.any(np.diff(e) < 0) for e in edges):
            raise ValueError("give one growing list of edges per seen coordinate")
        if any(e[0] > a or e[-1] < b for e, a, b in zip(edges, lo, hi)):
            raise ValueError("the edges must cover all received values that the assumption allows")
    views: dict = {m: [] for m in ahead}
    for at in np.ndindex(*(e.size - 1 for e in edges)):
        for m, pairs in ahead.items():
            view = []
            for B, (_, t) in zip(boxes[m], pairs, strict=True):
                a, b = B.lo.copy(), B.hi.copy()
                for j, e, k in zip(sees, edges, at):
                    a[j], b[j] = max(a[j], e[k]), min(b[j], e[k + 1])
                if np.all(a <= b):
                    view.append((abst.at(Box(a, b)), t))
            views[m].append(view)
    return views, edges


def _same(B: Box, C: Box) -> bool:
    return bool(np.all(B.lo == C.lo) and np.all(B.hi == C.hi))


def control_part(
    system,
    contract: Contract,
    cells,
    inputs,
    *,
    knows: str = "time",
    X: Box | None = None,
    sees: Sequence[int] = (),
    slices: int | Sequence = 8,
) -> PartController:
    """A controller of one part that keeps ``contract`` (module docstring).

    ``system``: a discrete-time component with ``successor_box``
    (:class:`~ddma.core.LinearSystem`, a model with a growth bound, ...) whose whole state is read
    by the network and by its controller. ``contract.disturbances`` is the assumption on
    :math:`w`; ``contract.inputs`` must be None, because the controller chooses :math:`u` among the
    points ``inputs``. ``cells``: cells per axis on the box ``X`` (default: the state set).
    ``sees``: the coordinates of :math:`w(k)` that the controller reads before it chooses
    :math:`u(k)`; their range is cut into ``slices`` equal parts per coordinate (or at the
    given edges, one growing list per coordinate), and one input is chosen per part.

    Every part needs a promise that its neighbours can rely on at step 0 already: the monitor of
    the guarantee reads :math:`x(0)`. The result has ``found = False`` when no cell is winning,
    which does not prove that no controller exists."""
    if knows not in KNOWS:
        raise ValueError(f"knows must be one of {KNOWS}")
    if contract.inputs is not None:
        raise ValueError("the controller chooses the input: the contract cannot assume one")
    if not callable(getattr(system, "successor_box", None)):
        raise TypeError("control_part needs a part with successor_box")
    X = system.state_space if X is None else X
    if not isinstance(X, Box) or not np.all(np.isfinite([X.lo, X.hi])):
        raise ValueError("control_part needs a bounded box of states (X=)")
    G = as_promise(contract.guarantee)
    if G.dim != int(system.n_x):
        raise ValueError("the guarantee must be about the whole state of the part")
    W = contract.disturbances
    Aw = as_promise(_own_disturbances(system) if W is None else W)
    if Aw.dim != int(system.n_w):
        raise ValueError("the assumption has the wrong dimension")
    abst = PartAbstractions(system, X, cells, inputs)
    sees = tuple(int(j) for j in sees)
    if len(set(sees)) != len(sees) or any(not 0 <= j < Aw.dim for j in sees):
        raise ValueError("sees lists different coordinates of the received signal")
    ahead, boxes, m0 = _ahead(Aw, knows, abst)
    if abst.grid is None:
        raise ValueError("the assumption allows no received value")
    lo, hi = abst.grid.cell_boxes(np.arange(abst.grid.n_cells))
    moves = {g: cell_moves(G, g, lo, hi) for g in G.reachable()}

    views, edges = _slabs(ahead, boxes, sees, slices, abst)

    # nodes (g, m) before the state is read, in the order in which they are found
    nodes, needs = [(G.initial, m0)], {}
    known = {nodes[0]}
    for g, m in nodes:
        needs[g, m] = [(t, m2) for _, t in moves[g][0] for _, m2 in ahead[m]]
        for new in needs[g, m]:
            if new not in known:
                known.add(new)
                nodes.append(new)
    users: dict = {node: set() for node in nodes}
    for node, ns in needs.items():
        for nd in ns:
            users[nd].add(node)
    win = {(g, m): ~moves[g][1] for g, m in nodes}
    dirty = set(nodes)
    while dirty:  # greatest fixed point; the last nodes first, so that timetables need one pass
        for node in reversed(nodes):
            if node not in dirty:
                continue
            dirty.discard(node)
            g, m = node
            new = win[node].copy()
            for cells_, t in moves[g][0]:
                for view in views[m]:
                    good = _good_inputs(win, t, view, abst.grid, abst.inputs)
                    new &= ~cells_ | good.any(axis=1)
            if not np.array_equal(new, win[node]):
                win[node] = new
                dirty |= users[node]
    return PartController(
        system,
        contract,
        knows,
        abst.grid,
        abst.inputs,
        win[nodes[0]],
        nodes[0],
        win,
        ahead,
        Aw,
        sees=sees,
        _views=views,
        _edges=edges,
    )
