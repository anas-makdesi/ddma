"""Timetables found part by part: bring every part of a network into its target and keep it there
(Apaza-Perez and Girard 2021, IEEE CDC, ``apazaperez2021compositional``; R-0239, item 5).

Each part :math:`x_i^+ = f_i(x_i, u_i, w_i)` receives what its neighbours show, its goal is a box
:math:`X_i^*`, and its controller reads only its own state. The method (Algorithm 1 of the source)
works in rounds:

- **Round 0.** Every part assumes that its neighbours can be anywhere in their state sets. The
  smallest widened target :math:`\\{h_i \\le \\ell_i\\}` in which the part can stay under that
  assumption gives its attractor :math:`A_i^0`, and the states from which it can be reached give the
  basin :math:`B_i`. Here :math:`h_i` is the distance to :math:`X_i^*`.
- **Round** :math:`\\alpha + 1`. After some time all neighbours are in their attractors
  :math:`A^\\alpha`. With this smaller assumption, and only the inputs that the previous controller
  still allows, every part finds a smaller attractor :math:`A_i^{\\alpha+1} \\subseteq A_i^\\alpha`.

It stops when all attractors lie in the targets, or when nothing changes any more: then the targets
were not reached, which does not prove that they cannot be.

The rounds are a contract with a time limit: part :math:`i` promises the **timetable** "in
:math:`X_i` at first, in :math:`A_i^0` from step :math:`T^0` on, in :math:`A_i^1` from step
:math:`T^1` on, ...". ddma returns these promises (with the boxes around the attractors) and proves
them again with the final controllers (:func:`attractivity_contracts`), instead of trusting the
iteration. The source treats two parts and says that more work the same way; ddma takes any number
of parts wired by a :class:`~ddma.core.LinearCoupling`.

**Differences from the source.** Its models are finite; here a grid on each part over-approximates
the real part (as in its Sec. V), so the guarantee holds for the real network. The distance
:math:`h_i` of a cell is the smallest :math:`\\delta` such that the cell lies in the target widened
by :math:`\\delta` on all sides. The neighbours' attractors enter through the boxes around them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.finite_model.finite import IndexBoxTransitions, as_finite
from ..core.geometry.sets import Box
from ..core.network.contracts import Contract, ContractCheck, _affine_range
from ..core.network.interconnection import LinearCoupling
from ..core.network.promises import Promise, as_promise
from .promise_control import ControlledPart, PartAbstractions, cell_moves

__all__ = ["AttractivityResult", "CellController", "attractivity_contracts"]


@dataclass(eq=False)
class CellController:
    """A controller without memory for one part: ``allowed[cell, input]``. Among the allowed inputs
    :meth:`act` takes the one with the smallest norm."""

    system: Any
    contract: Contract
    abstractions: Any = field(repr=False)
    allowed: np.ndarray = field(repr=False)
    initial: tuple = (0, 0)

    @property
    def grid(self):
        """The cells."""
        return self.abstractions.grid

    def act(self, memory, x) -> tuple[np.ndarray, tuple]:
        """The input for the state ``x``; the memory is not used."""
        inputs = self.abstractions.inputs
        size = np.linalg.norm(inputs, axis=1)
        x = np.asarray(x, dtype=float).reshape(1, -1)
        if bool(self.grid.contains(x)[0]):
            row = self.allowed[int(self.grid.index_of(x)[0])]
            if row.any():
                size = np.where(row, size, np.inf)
        return inputs[int(np.argmin(size))], memory

    def after(self, memory, w) -> tuple:
        """The memory after a step: unchanged."""
        return memory

    def closed_loop(self, initial: Box) -> ControlledPart:
        """The part with this controller inside, started in the box ``initial``."""
        return ControlledPart.make(self, initial)

    def certificate(self, S: Box, name: str = "") -> ContractCheck:
        """Proof of the contract for every start state in ``S``: all cells that the closed loop can
        reach are followed, for each pair of monitor states of the guarantee and the assumption,
        whatever allowed input is taken."""
        lo, hi = self.grid.cell_boxes(np.arange(self.grid.n_cells))
        how = f"cells reached by the closed loop ({self.grid.n_cells} cells)"
        if np.any(S.lo < lo.min(axis=0)) or np.any(S.hi > hi.max(axis=0)):
            return _open(name, "some start states lie outside the grid", how)
        start = np.all((lo <= S.hi) & (hi >= S.lo), axis=1)
        return self.follow(start, name)

    def follow(self, start: np.ndarray, name: str = "") -> ContractCheck:
        """:meth:`certificate` for a set of start cells."""
        how = f"cells reached by the closed loop ({self.grid.n_cells} cells)"
        lo, hi = self.grid.cell_boxes(np.arange(self.grid.n_cells))
        G, A = as_promise(self.contract.guarantee), as_promise(self.contract.disturbances)
        moves = {}
        reached = {(G.initial, A.initial): np.zeros(len(lo), bool)}
        new = {(G.initial, A.initial): start.copy()}
        while new:
            (g, a), cells = new.popitem()
            cells = cells & ~reached[g, a]
            if not cells.any():
                continue
            reached[g, a] |= cells
            if g not in moves:
                moves[g] = cell_moves(G, g, lo, hi)
            where, bad = moves[g]
            if np.any(cells & bad):
                return _open(name, f"a reached cell breaks the guarantee ({G.text})", how)
            for R, a2 in A.regions(a):
                T = as_finite(self.abstractions.at(R.box), "hull")
                use = self.allowed & cells[:, None]
                if np.any(use & ~T.enabled_mask) or np.any(cells & ~self.allowed.any(axis=1)):
                    return _open(name, "a reached cell has no safe input", how)
                for mask, g2 in where:
                    after = _successors(T, use & mask[:, None])
                    node = (g2, a2)
                    reached.setdefault(node, np.zeros(len(lo), bool))
                    new[node] = new.get(node, np.zeros(len(lo), bool)) | after
        return ContractCheck(name, "component", True, True, how)


def _open(name, why, how) -> ContractCheck:
    return ContractCheck(name, "component", True, False, f"not decided: {why} ({how})")


def _successors(T: IndexBoxTransitions, use: np.ndarray) -> np.ndarray:
    """The cells that some pair in ``use`` can lead to (index boxes, by a difference array)."""
    q, p = np.nonzero(use)
    n = len(T.shape)
    count = np.zeros([s + 1 for s in T.shape], np.int64)
    first, last = T.first[q, p], T.last[q, p] + 1
    for corner in np.ndindex(*(2,) * n):
        at = tuple(np.where(corner[j], last[:, j], first[:, j]) for j in range(n))
        np.add.at(count, at, (-1) ** sum(corner))
    for j in range(n):
        count = np.cumsum(count, axis=j)
    return (count[tuple(slice(0, s) for s in T.shape)] > 0).ravel()


@dataclass(eq=False)
class AttractivityResult:
    """Result of :func:`attractivity_contracts`.

    ``found``: all final attractors lie in the targets and the timetables are proven.
    ``attractors``: per round, per part, the cells of :math:`A_i^\\alpha`; ``levels``: the
    :math:`\\ell_i^\\alpha`; ``basins``: per part the cells of :math:`B_i`; ``steps``: the
    :math:`T^\\alpha`, the step from which all parts are in the attractors of round :math:`\\alpha`.
    ``contracts``, ``controllers``: per part; ``checks``: the proof of each part from its whole
    basin. ``reason``: why it stopped."""

    found: bool
    attractors: list
    levels: list
    basins: list
    steps: list
    contracts: list
    controllers: list
    checks: list
    reason: str

    @property
    def rounds(self) -> int:
        """Number of rounds after round 0."""
        return len(self.attractors) - 1

    def attractor_box(self, i: int, round: int = -1) -> Box:
        """The box around the attractor of part ``i``."""
        return _hull(self.controllers[i].grid, self.attractors[round][i])

    def closed_loops(self, initial) -> list:
        """The parts with their controllers inside, started in the boxes ``initial``."""
        return [c.closed_loop(S) for c, S in zip(self.controllers, initial, strict=True)]


def _hull(grid, cells) -> Box:
    lo, hi = grid.cell_boxes(np.flatnonzero(cells))
    return Box(lo.min(axis=0), hi.max(axis=0))


def _distance(grid, target: Box) -> np.ndarray:
    lo, hi = grid.cell_boxes(np.arange(grid.n_cells))
    d = np.maximum(np.maximum(target.lo - lo, hi - target.hi).max(axis=1), 0.0)
    return np.round(d, 9)


class _Round:
    """The least-violating attractivity controller of one part (Sec. III of the source): the values
    :math:`W_S`, :math:`W_A` are handled level by level, because ``max`` and ``min`` only ever
    return values of :math:`h`: :math:`\\{W_S \\le \\delta\\}` is the largest set in
    :math:`\\{h \\le \\delta\\}` in which the part can stay, and
    :math:`\\{W_A \\le \\delta\\}` the set from which that set can be reached."""

    def __init__(self, T: IndexBoxTransitions, enabled: np.ndarray, h: np.ndarray):
        self.T = IndexBoxTransitions(T.shape, enabled, T.first, T.last)
        self.h, self.levels = h, np.unique(h)
        self._stay: dict = {}
        self._reach: dict = {}

    def stay(self, j: int):
        """The set :math:`\\{W_S \\le \\delta_j\\}` and its controller."""
        if j not in self._stay:
            self._stay[j] = self.T.safety(self.h <= self.levels[j])
        return self._stay[j]

    def reach(self, j: int):
        """The set :math:`\\{W_A \\le \\delta_j\\}`, the steps needed and its controller."""
        if j not in self._reach:
            goal = self.stay(j).winning
            self._reach[j] = self.T.reach_avoid(goal, np.zeros_like(goal))
        return self._reach[j]

    def smallest(self, good) -> int | None:
        """The first level ``j`` with ``good(j)`` (monotone in ``j``), None when there is none."""
        a, b = 0, len(self.levels)
        while a < b:
            mid = (a + b) // 2
            a, b = (a, mid) if good(mid) else (mid + 1, b)
        return a if a < len(self.levels) else None

    def controller(self, j: int, cells: np.ndarray) -> tuple[np.ndarray, int]:
        """The controller (5) of the source at level ``j``, and the largest number of steps from
        ``cells`` until the part is in :math:`\\{W_S \\le \\delta_j\\}`."""
        out = self.T.enabled_arr.copy()
        for k in range(j, -1, -1):  # each state aims at its own smallest level
            if k < j and not self.stay(k).winning.any():
                break
            r = self.reach(k)
            out[r.winning] = np.asarray(r.allowed)[r.winning]
        there = self.stay(j)
        out[there.winning] = np.asarray(there.allowed)[there.winning]
        # on the way a state may change to a smaller level, so follow all runs to the end; the
        # level never grows and the steps to it shrink: this ends
        steps, now = 0, cells & ~there.winning
        while now.any():
            now = _successors(self.T, out & now[:, None]) & ~there.winning
            steps += 1
        return out, steps


def attractivity_contracts(
    net, targets, cells, inputs, *, aims=None, max_rounds: int = 100, stop_in_target: bool = True
) -> AttractivityResult:
    """Controllers and timetables that bring every part of ``net`` into its target and keep it
    there (module docstring).

    ``net``: a discrete-time :class:`~ddma.core.Network` with ``reads="state"`` whose parts have
    ``successor_box`` and bounded state sets; the disturbance coupling is linear, the inputs are
    those of the parts (default input coupling). ``targets``: a box per part. ``cells``,
    ``inputs``: per part the cells per axis and the input points. ``aims``: a box per part inside
    its target, to which the distance :math:`h_i` is measured (default: the target; the middle of
    the target pulls the part further in). ``stop_in_target=False`` goes on until the attractors
    stop shrinking."""
    n = len(net.components)
    net.require_plain("the search for timetables")
    if net.reads != "state" or not isinstance(net.disturbance_coupling, LinearCoupling):
        raise ValueError('the parts must read states (reads="state") through a linear coupling')
    if not net.own_inputs:
        raise ValueError("every part must choose its own input (the default input coupling)")
    if len(targets) != n or len(cells) != n or len(inputs) != n:
        raise ValueError("give one target, one grid and one list of inputs per part")
    aims = targets if aims is None else aims
    if len(aims) != n or not all(
        np.all(a.lo >= t.lo) and np.all(a.hi <= t.hi) for a, t in zip(aims, targets)
    ):
        raise ValueError("give one aim per part, inside its target")
    Fy, Fv = np.asarray(net.disturbance_coupling.F_y), np.asarray(net.disturbance_coupling.F_v)
    outside = net.system.disturbance
    e = Box(np.zeros(0), np.zeros(0)) if outside is None else outside.support.box_hull()
    rows = np.cumsum([0, *net.sizes["n_w"]])
    X = [c.state_space for c in net.components]

    def received(boxes, i) -> Box:
        r = slice(rows[i], rows[i + 1])
        lo, hi = np.concatenate([b.lo for b in boxes]), np.concatenate([b.hi for b in boxes])
        return Box(*_affine_range(Fy[r], Fv[r], lo, hi, e.lo, e.hi))

    parts = [PartAbstractions(c, X[i], cells[i], inputs[i]) for i, c in enumerate(net.components)]
    models = [as_finite(parts[i].at(received(X, i)), "hull") for i in range(n)]
    grids = [p.grid for p in parts]
    h = [_distance(g, a) for g, a in zip(grids, aims)]
    away = [_distance(g, t) > 0 for g, t in zip(grids, targets)]

    allowed, now, level, basins, longest = [], [], [], [], 0
    for i in range(n):  # round 0
        R = _Round(models[i], models[i].enabled_mask, h[i])
        j = R.smallest(lambda k, R=R: R.stay(k).winning.any())
        if j is None:
            why = f"part {net.names[i]!r} cannot stay in its state set in round 0"
            return AttractivityResult(False, [], [], [], [], [], [], [], why)
        basins.append(np.asarray(R.reach(j).winning))
        C, steps = R.controller(j, basins[i])
        allowed.append(C)
        now.append(np.asarray(R.stay(j).winning))
        level.append(float(R.levels[j]))
        longest = max(longest, steps)
    attractors, levels, times = [now], [level], [longest]

    def reached():
        return not any(np.any(away[i][attractors[-1][i]]) for i in range(n))

    reason = "the attractors lie in the targets"
    while not (stop_in_target and reached()):
        if len(attractors) > max_rounds:
            reason = f"stopped after {max_rounds} rounds"
            break
        boxes = [_hull(grids[i], attractors[-1][i]) for i in range(n)]
        now, level, new_allowed, longest = [], [], [], 0
        for i in range(n):
            W = received(boxes, i)
            R = _Round(as_finite(parts[i].at(W), "hull"), allowed[i], h[i])
            before = attractors[-1][i]
            j = R.smallest(lambda k, R=R, b=before: np.all(R.reach(k).winning[b]))
            C, steps = R.controller(j, before)
            new_allowed.append(C)
            now.append(before & R.stay(j).winning)
            level.append(float(R.levels[j]))
            longest = max(longest, steps)
        if all(np.array_equal(a, b) for a, b in zip(now, attractors[-1])):
            if not reached():
                reason = "the attractors stopped shrinking before they reached the targets"
            break
        allowed = new_allowed
        attractors.append(now)
        levels.append(level)
        times.append(times[-1] + longest)

    contracts = _timetables(net, grids, X, attractors, times, received)
    controllers = [
        CellController(net.components[i], contracts[i], parts[i], allowed[i]) for i in range(n)
    ]
    checks = [c.follow(b, nm) for c, b, nm in zip(controllers, basins, net.names)]
    found = reached() and all(c.proven for c in checks)
    return AttractivityResult(
        found, attractors, levels, basins, times, contracts, controllers, checks, reason
    )


def _timetables(net, grids, X, attractors, times, received) -> list:
    """The promises "in the box around :math:`A_i^\\alpha` from step :math:`T^\\alpha` on"."""
    n = len(grids)
    rounds = [[_hull(grids[i], a[i]) for i in range(n)] for a in attractors]
    table, k = [], 0
    for step, boxes in zip(times, [X, *rounds[:-1]]):
        table += [boxes] * (step - k)
        k = step
    table.append(rounds[-1])
    return [
        Contract(
            Promise.timetable([boxes[i] for boxes in table]),
            disturbances=Promise.timetable([received(boxes, i) for boxes in table]),
            note="timetable of the attractors (Apaza-Perez and Girard 2021)",
        )
        for i in range(n)
    ]
