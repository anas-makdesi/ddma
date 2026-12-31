"""Promises that fit together, found by search (core part 14a, R-0240).

The user gives a goal for every part of a network, for example "room :math:`i` between 19 and 22
degrees". :func:`find_promises` returns a promise inside each goal, a controller for each part and
a proof that all promises hold in the network (:func:`ddma.core.check_contracts`).

**Sizes.** Every part has a list of promises, from small to large (:class:`PromiseFamily`; for a
box as goal: the goal shrunk around its centre). A choice of one size :math:`s_i` per part is
**valid** when every part :math:`i` has a controller that keeps its promise :math:`P_i(s_i)` as long
as the others keep theirs. A smaller promise helps the neighbours. For the part itself it can be
harder or easier to keep.

**Search.** Let :math:`m_i(s)` be the smallest size, not below a floor :math:`a_i`, that part
:math:`i` can keep when the others have the sizes :math:`s`. Larger neighbours never make
:math:`m_i` smaller. So the iteration

.. math::

    s^0 = a, \\qquad s_i^{k+1} = m_i(s^k)

only grows, and it ends in the smallest valid choice above the floor, or proves that the lists
contain none (R-0240, item 2). For the floor zero this is Algorithm 2 of Eqtami and Girard (2019,
``eqtami2019quantitative``).

**Equal shares.** Usually there is no largest valid choice: in the example of
:func:`find_promises`, (0.8, 0.8) and (1, 0.5) are both valid and neither can grow. ddma looks for
the largest share :math:`t` such that every part gets at least :math:`t` of its goal (times a weight
that the user can set). "There is a valid choice above the floor :math:`t`" is true up to some
:math:`t` and false after it, so :math:`t` is found by bisection (R-0240, item 3). Then single
promises grow as long as all stay valid. Each growth is checked again, because growing several
promises at the same time can break them.

**One pass.** :func:`one_pass` is the simpler method of Saoud, Girard and Fribourg (2021,
``saoud2021contract``): each part assumes that the others are anywhere in their goals. If this fails
it says nothing about smaller promises.

Not covered: negotiated promises that are no sizes (``majumdar2020assume``), continuous time, and
promises with a probability.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.geometry.sets import Box
from ..core.network.contracts import Contract, ContractReport, _affine_range, check_contracts
from ..core.network.interconnection import LinearCoupling, interconnect
from ..core.network.promises import Promise, as_promise
from .promise_control import PartController, control_part

__all__ = ["PromiseFamily", "PromiseSearch", "find_promises", "one_pass"]

_TOL = 1e-12


# ------------------------------------------------------------------------- lists of promises


@dataclass(frozen=True, eq=False)
class PromiseFamily:
    """The promises that one part may give, from small to large.

    ``promises``: boxes, or timetables (:meth:`ddma.core.Promise.timetable`). ``cells``: per promise
    the cells per axis of the grid on which its controller is searched; the grid covers the box
    around the promise. ``shares``: per promise its share of the goal, growing, in (0, 1]."""

    promises: tuple
    cells: tuple
    shares: tuple

    def __post_init__(self):
        n = len(self.promises)
        if n == 0 or len(self.cells) != n or len(self.shares) != n:
            raise ValueError("give one grid and one share per promise, and at least one promise")
        if np.any(np.diff(self.shares) <= 0) or not 0 < self.shares[0] <= self.shares[-1] <= 1:
            raise ValueError("the shares must grow from more than 0 to at most 1")
        tables = [_table(P) for P in self.promises]
        for small, large in zip(tables, tables[1:]):
            for k in range(max(len(small), len(large))):
                a, b = small[min(k, len(small) - 1)], large[min(k, len(large) - 1)]
                if np.any(a.lo < b.lo) or np.any(a.hi > b.hi):
                    raise ValueError("every promise must lie inside the next one")
        object.__setattr__(self, "_tables", tuple(tables))

    @classmethod
    def scaled(cls, goal: Box, cells, *, centre=None, sizes: int = 20) -> PromiseFamily:
        """The box ``goal`` shrunk around ``centre`` (default: its middle) to the shares
        :math:`1/n, 2/n, \\dots, 1` with :math:`n` = ``sizes``. Every promise gets a grid with
        ``cells`` cells per axis, so small promises get small cells."""
        c = (goal.lo + goal.hi) / 2 if centre is None else np.asarray(centre, dtype=float)
        if not np.all(np.isfinite([goal.lo, goal.hi])):
            raise ValueError("a goal must be a bounded box")
        if np.any(c < goal.lo) or np.any(c > goal.hi):
            raise ValueError("the centre must lie in the goal")
        t = [(k + 1) / sizes for k in range(sizes)]
        boxes = [Box(c - s * (c - goal.lo), c + s * (goal.hi - c)) for s in t[:-1]]
        return cls((*boxes, goal), (cells,) * sizes, tuple(t))

    @classmethod
    def layers(cls, goal: Box, cells) -> PromiseFamily:
        """The box ``goal`` cut into ``cells`` cells per axis, without its outer 0, 1, 2, ... layers
        of cells: all promises live on one grid. The share is that of the shortest axis (in
        cells)."""
        n = np.broadcast_to(np.asarray(cells, dtype=int), (goal.dim,))
        h = (goal.hi - goal.lo) / n
        out = []
        for k in range((int(n.min()) - 1) // 2, -1, -1):
            B = goal if k == 0 else Box(goal.lo + k * h, goal.lo + (n - k) * h)
            out.append((B, [int(v) for v in n - 2 * k], float(1 - 2 * k / n.min())))
        return cls(*(tuple(v) for v in zip(*out)))

    def grid_box(self, k: int) -> Box:
        """The box around promise ``k``."""
        T = self._tables[k]
        return Box(np.min([B.lo for B in T], axis=0), np.max([B.hi for B in T], axis=0))


def _table(P) -> list:
    """The boxes of a promise step by step, the last one for ever."""
    if isinstance(P, Box):
        return [P]
    if not isinstance(P, Promise):
        raise TypeError("a promise in a family is a box or a timetable")
    out, seen, s = [], set(), P.initial
    while s not in seen:
        seen.add(s)
        if len(P.guards_at(s)) != 1:
            raise ValueError("a family takes boxes and timetables, no other promises")
        ((B, after),) = P.guards_at(s)
        out.append(B)
        if after in seen and after != s:
            raise ValueError("a timetable must end in one box for ever")
        s = after
    return out


# ------------------------------------------------------------------------------------ result


@dataclass(eq=False)
class PromiseSearch:
    """Result of :func:`find_promises` and :func:`one_pass`.

    ``found``: every promise is kept by its controller and ``report`` proves the whole network.
    ``sizes``: per part the number of the promise in its family; ``shares``: its share of the goal.
    ``contracts``, ``controllers``: per part. ``smallest``: the sizes of the smallest valid choice
    (None when there is none, or when it was not computed). ``trail``: the sizes that the last
    iteration went through. ``checks``: how many controllers were computed. ``reason``: in words."""

    network: Any = field(repr=False)
    found: bool
    sizes: tuple | None
    shares: tuple | None
    contracts: list = field(repr=False)
    controllers: list = field(repr=False)
    starts: list = field(repr=False)
    report: ContractReport | None = field(repr=False)
    smallest: tuple | None
    trail: list = field(repr=False)
    checks: int
    reason: str

    @property
    def promises(self) -> list:
        """The promise of each part."""
        return [c.guarantee for c in self.contracts]

    def closed_network(self, starts=None):
        """The network of the parts with their controllers inside, started in the boxes ``starts``
        (default: those of the search)."""
        return _close(self.network, self.contracts, self.controllers, starts or self.starts)


def _close(net, contracts, controllers, starts):
    return interconnect(
        [c.closed_loop(S) for c, S in zip(controllers, starts, strict=True)],
        names=list(net.names),
        reads="output",
        disturbance_coupling=net.disturbance_coupling,
        disturbance=net.system.disturbance,
        contracts=contracts,
    )


# ------------------------------------------------------------------------------------ search


class _Parts:
    """The controllers of single parts for given sizes, each computed once."""

    def __init__(self, net, families, inputs, starts, sees, slices, knows):
        net.require_plain("the search for promises")
        if net.reads != "state" or not isinstance(net.disturbance_coupling, LinearCoupling):
            raise ValueError('the parts must read states (reads="state") through a linear coupling')
        own = net.input_coupling
        if not (
            isinstance(own, LinearCoupling)
            and not np.any(own.F_y)
            and np.array_equal(own.F_v, np.eye(sum(net.sizes["n_u"])))
        ):
            raise ValueError("every part must choose its own input (the default input coupling)")
        self.net, self.families, self.starts = net, families, starts
        self.inputs = [np.atleast_2d(np.asarray(u, dtype=float)) for u in inputs]
        for nm, part, U in zip(net.names, net.components, self.inputs):
            if U.shape[1] != int(part.n_u) or (
                part.input_space is not None and not np.all(part.input_space.contains(U))
            ):
                raise ValueError(f"some inputs of part {nm!r} are not in its input set")
        self.knows = knows
        if int(slices) != slices or slices < 1:
            raise ValueError("slices must be a whole number >= 1")
        slices = int(slices)
        c = net.disturbance_coupling
        self.Fy, self.Fv = np.asarray(c.F_y), np.asarray(c.F_v)
        w = net.system.disturbance
        self.outside = (
            Box(np.zeros(0), np.zeros(0)) if w is None else getattr(w, "support", w).box_hull()
        )
        self.rows = np.cumsum([0, *net.sizes["n_w"]])
        self.columns = np.cumsum([0, *(int(k.n_x) for k in net.components)])
        self.sees = [self._seen(i, s) for i, s in enumerate(sees)]
        self.made: dict = {}
        # the slices of what a controller sees are the same for all sizes: with slices that move,
        # a smaller promise of a neighbour could be harder to live with
        top = [len(F.shares) - 1 for F in families]
        self.slices = []
        for i, s in enumerate(self.sees):
            T = _table(self.received(i, top)) if s else []
            self.slices.append(
                [
                    np.linspace(min(B.lo[j] for B in T), max(B.hi[j] for B in T), slices + 1)
                    for j in s
                ]
            )

    @property
    def n(self) -> int:
        return len(self.net.components)

    def _row(self, i):
        return slice(self.rows[i], self.rows[i + 1])

    def hears(self, i: int, j: int) -> bool:
        """Part ``i`` receives something from part ``j``."""
        return bool(np.any(self.Fy[self._row(i), self.columns[j] : self.columns[j + 1]]))

    def _seen(self, i: int, names) -> tuple:
        """The coordinates of the received signal that depend on the parts ``names`` only."""
        names = [self.net.names.index(v) if isinstance(v, str) else int(v) for v in names]
        out = []
        for k, (y, v) in enumerate(zip(self.Fy[self._row(i)], self.Fv[self._row(i)])):
            heard = [j for j in range(self.n) if y[self.columns[j] : self.columns[j + 1]].any()]
            if heard and set(heard) <= set(names) and not v.any():
                out.append(k)
        lost = [
            j
            for j in names
            if not any(
                self.Fy[self.rows[i] + k, self.columns[j] : self.columns[j + 1]].any() for k in out
            )
        ]
        if lost:
            raise ValueError(
                f"part {self.net.names[i]!r} cannot read {[self.net.names[j] for j in lost]}: give "
                "what it reads a coordinate of its own in the coupling"
            )
        return tuple(out)

    def received(self, i: int, sizes):
        """What part ``i`` may assume: the box (or the timetable) of all values that the promises
        of the others and the outside can send."""
        tables = [F._tables[s] for F, s in zip(self.families, sizes)]
        out = []
        for k in range(max(len(t) for t in tables)):
            now = [t[min(k, len(t) - 1)] for t in tables]
            lo, hi = np.concatenate([b.lo for b in now]), np.concatenate([b.hi for b in now])
            r, e = self._row(i), self.outside
            out.append(Box(*_affine_range(self.Fy[r], self.Fv[r], lo, hi, e.lo, e.hi)))
        return out[0] if len(out) == 1 else Promise.timetable(out)

    def controller(self, i: int, sizes) -> PartController:
        """The controller of part ``i`` for these sizes. Equal parts share it."""
        W, F, k = self.received(i, sizes), self.families[i], sizes[i]
        w = b"".join(B.lo.tobytes() + B.hi.tobytes() for B in _table(W))
        same = (id(self.net.components[i]), id(F), self.inputs[i].tobytes(), self.sees[i])
        key = (*same, tuple(e.tobytes() for e in self.slices[i]), k, w)
        if key not in self.made:
            self.made[key] = control_part(
                self.net.components[i],
                Contract(F.promises[k], disturbances=W),
                F.cells[k],
                self.inputs[i],
                X=F.grid_box(k),
                sees=self.sees[i],
                slices=self.slices[i],
                knows=self.knows,
            )
        return self.made[key]

    def start(self, i: int, sizes) -> Box:
        """The start states that part ``i`` must cover."""
        return self.families[i]._tables[sizes[i]][0] if self.starts is None else self.starts[i]

    def keeps(self, i: int, sizes) -> bool:
        """Part ``i`` keeps its promise from all its start states."""
        S, X = self.start(i, sizes), self.families[i].grid_box(sizes[i])
        if np.any(S.lo < X.lo) or np.any(S.hi > X.hi):
            return False
        return self.controller(i, sizes).covers(S)

    def smallest(self, floor) -> tuple[tuple | None, list]:
        """The smallest valid sizes above ``floor`` (None: there are none), and the steps."""
        now, trail = tuple(floor), [tuple(floor)]
        while True:
            after = []
            for i in range(self.n):
                last = len(self.families[i].shares)
                for k in range(now[i], last):
                    if self.keeps(i, (*now[:i], k, *now[i + 1 :])):
                        after.append(k)
                        break
                else:
                    return None, trail
            if tuple(after) == now:
                return now, trail
            now = tuple(after)
            trail.append(now)

    def grow(self, sizes) -> tuple:
        """Larger sizes, one part at a time, until no single part can grow."""
        sizes, changed = tuple(sizes), True
        while changed:
            changed = False
            for i in range(self.n):
                near = [i, *(j for j in range(self.n) if j != i and self.hears(j, i))]
                for k in range(len(self.families[i].shares) - 1, sizes[i], -1):
                    new = (*sizes[:i], k, *sizes[i + 1 :])
                    if all(self.keeps(j, new) for j in near):
                        sizes, changed = new, True
                        break
        return sizes


def _finish(parts, sizes, contracts, controllers, starts, smallest, trail, reason):
    net = parts.net
    report = check_contracts(_close(net, contracts, controllers, starts))
    shares = tuple(F.shares[k] for F, k in zip(parts.families, sizes))
    if not report.proven:
        reason = "the check of the whole network did not prove the promises"
    return PromiseSearch(
        net,
        report.proven,
        sizes,
        shares,
        contracts,
        controllers,
        starts,
        report,
        smallest,
        trail,
        len(parts.made),
        reason,
    )


def _read(net, goals, cells, sizes, sees):
    n = len(net.components)
    if len(goals) != n:
        raise ValueError("give one goal per part")
    cells = [cells] * n if cells is None or np.isscalar(cells) else list(cells)
    if len(cells) != n:
        raise ValueError("give the cells of every part")
    known: dict = {}
    families = []
    for g, c in zip(goals, cells):
        if isinstance(g, PromiseFamily):
            families.append(g)
            continue
        if not isinstance(g, Box):
            raise TypeError("a goal is a box or a PromiseFamily")
        if c is None:
            raise ValueError("give the cells of every part whose goal is a box")
        key = (g.lo.tobytes(), g.hi.tobytes(), str(c))
        if key not in known:
            known[key] = PromiseFamily.scaled(g, c, sizes=sizes)
        families.append(known[key])
    if isinstance(sees, dict):
        wrong = [k for k in sees if k not in net.names]
        if wrong:
            raise ValueError(f"unknown parts {wrong}")
        sees = [sees.get(nm, ()) for nm in net.names]
    sees = [()] * n if sees is None else list(sees)
    if len(sees) != n:
        raise ValueError("say for every part whom it reads")
    return families, sees


def find_promises(
    net,
    goals: Sequence,
    inputs: Sequence,
    *,
    cells=None,
    sizes: int = 20,
    prefer: str = "large",
    weights: Sequence[float] | None = None,
    starts: Sequence[Box] | None = None,
    sees=None,
    slices: int = 8,
    knows: str = "time",
) -> PromiseSearch:
    """Promises inside ``goals`` that fit together, with a controller for every part (module
    docstring).

    - ``net``: a discrete-time :class:`~ddma.core.Network` with ``reads="state"`` whose parts have
      ``successor_box``; the disturbance coupling is linear, the inputs are those of the parts.
    - ``goals``: per part a box (its promise is this box shrunk around its middle, in ``sizes``
      sizes, on a grid with ``cells`` cells per axis; ``cells`` is a number or a list with one entry
      per part) or a :class:`PromiseFamily`.
    - ``inputs``: per part the input points its controller may use.
    - ``prefer``: ``"large"``, equal shares as large as possible, then larger single promises where
      nobody else has to give way; or ``"small"``, the smallest valid promises.
    - ``weights``: a part with weight 2 gets twice the share of a part with weight 1 (at most its
      whole goal). Default: all equal.
    - ``starts``: per part the box of states from which it starts. Default: every state of its
      promise (at step 0) is a start state.
    - ``sees``: per part the names (or numbers) of the parts whose present state its controller
      reads, as a list or a dict; the range of each coordinate that it reads is cut into ``slices``
      parts, the same for all sizes. ``knows``: see
      :func:`~ddma.methods.promise_control.control_part`.

    ``found = False`` means: no choice among the listed sizes is valid **on these grids, with these
    inputs**, or, if ``reason`` says so, that the final check of the whole network failed. It does
    not prove that there are no such promises. Start states count as covered when every cell that
    touches their box wins, so let given ``starts`` end inside a cell, not on its border.

    Example, two parts whose deviations grow by 20 % a step and that disturb each other::

        part = LinearSystem([[1.2]], [[1.0]], E=[[0.3]], state_space=Box([-1], [1]),
                            input_space=Box([-0.4], [0.4]), disturbance=Box([-1], [1]))
        net = interconnect([part, part], reads="state",
                           disturbance_coupling=LinearCoupling([[0, 1], [1, 0]]))
        push = np.linspace(-0.4, 0.4, 81)[:, None]
        r = find_promises(net, [Box([-1], [1])] * 2, [push] * 2, cells=200)
        r.shares  # (0.8, 0.8)
    """
    if prefer not in ("large", "small"):
        raise ValueError('prefer must be "large" or "small"')
    families, sees = _read(net, goals, cells, sizes, sees)
    n = len(families)
    if len(inputs) != n or (starts is not None and len(starts) != n):
        raise ValueError("give one list of inputs (and one start box) per part")
    v = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    if v.shape != (n,) or np.any(v <= 0) or not np.all(np.isfinite(v)):
        raise ValueError("give one positive weight per part")
    v = v / v.max()
    parts = _Parts(net, families, inputs, starts, sees, slices, knows)
    least, trail = parts.smallest((0,) * n)
    if least is None:
        reason = "no choice among these sizes is valid on these grids with these inputs"
        checks = len(parts.made)
        return PromiseSearch(net, False, None, None, [], [], [], None, None, trail, checks, reason)
    best, reason = least, "the smallest valid promises"
    if prefer == "large":
        # the shares at which some floor changes; the floor at t: size with share >= t * weight
        levels = sorted({s / w for F, w in zip(families, v) for s in F.shares if s <= w + _TOL})
        good, bad = -1, len(levels)
        while bad - good > 1:
            mid = (good + bad) // 2
            floor = _floor(families, v, levels[mid])
            found, steps = (None, trail) if floor is None else parts.smallest(floor)
            if found is None:
                bad = mid
            else:
                good, best, trail = mid, found, steps
        best = parts.grow(best)
        reason = "the largest equal shares, then larger single promises"
    controllers = [parts.controller(i, best) for i in range(n)]
    return _finish(
        parts,
        best,
        [c.contract for c in controllers],
        controllers,
        [parts.start(i, best) for i in range(n)],
        least,
        trail,
        reason,
    )


def _floor(families, weights, t: float) -> tuple | None:
    """Per part the smallest size whose share is at least ``t`` times its weight."""
    out = []
    for F, w in zip(families, weights):
        k = int(np.searchsorted(F.shares, t * w - _TOL))
        if k == len(F.shares):
            return None
        out.append(k)
    return tuple(out)


def one_pass(
    net,
    goals: Sequence[Box],
    inputs: Sequence,
    *,
    cells,
    starts: Sequence[Box] | None = None,
    sees=None,
    slices: int = 8,
) -> PromiseSearch:
    """Every part promises its whole goal and assumes that the others are anywhere in theirs
    (Saoud, Girard and Fribourg 2021, end of Sec. III, in discrete time).

    The part keeps this promise from the cells in ``controllers[i].winning``. ``starts``: the start
    boxes of the proof; default: per part one winning cell nearest to the middle of the goal.
    ``found = False`` with an empty ``winning`` says nothing about smaller promises."""
    families, sees = _read(net, goals, cells, 1, sees)
    n = len(families)
    if len(inputs) != n or (starts is not None and len(starts) != n):
        raise ValueError("give one list of inputs (and one start box) per part")
    top = tuple(len(F.shares) - 1 for F in families)
    parts = _Parts(net, families, inputs, starts, sees, slices, "time")
    controllers = [parts.controller(i, top) for i in range(n)]
    contracts = [c.contract for c in controllers]
    empty = [nm for nm, c in zip(net.names, controllers) if not c.found]
    if empty:
        reason = f"no start state is good for the parts {empty}; smaller promises may still work"
        return PromiseSearch(
            net, False, top, None, contracts, controllers, [], None, None, [], n, reason
        )
    if starts is None:
        starts = [_inner_box(c) for c in controllers]
    reason = "every part keeps its whole goal"
    return _finish(parts, top, contracts, controllers, list(starts), None, [top], reason)


def _inner_box(c: PartController) -> Box:
    """The middle point of the winning cell that is nearest to the middle of the grid."""
    lo, hi = c.grid.cell_boxes(np.flatnonzero(c.winning))
    mid = (lo + hi) / 2
    P = as_promise(c.contract.guarantee).guards_at(0)[0][0]
    x = mid[int(np.argmin(np.linalg.norm(mid - (P.lo + P.hi) / 2, axis=1)))]
    return Box(x, x)
