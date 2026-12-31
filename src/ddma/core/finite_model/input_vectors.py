"""Finite models of a random system that keep its input vectors (theory page ``R-0269``).

:func:`~ddma.core.interval_abstraction` replaces the inputs of a system by a finite list or by
cells of inputs. Here the input of the finite model *is* the input vector of the system, taken from
a box :math:`U`: only the states are put into cells (the controlled interval-valued Markov chain of
`dutreix2022abstraction`, Defs. 5, 6; the abstraction of `delimpaltadakis2023interval`, Sec. 5.1,
eqs. (7), (8)). So the controller may use every input of the box, and the upper bound covers every
controller of the system.

The probabilities as functions of the input have no convenient shape in general (for Gaussian noise
they are neither convex nor concave), so the best input is found by splitting the box of inputs. For
each piece one number bounds what any input in it can reach, and pieces that cannot hold a better
input than the best one found are dropped (branch and bound; discarding pieces of the input set by
an upper bound is in `dutreix2022abstraction`, Sec. 5.3). What is left open at the end is reported,
not hidden: ``limit`` of :class:`~ddma.core.BestInput`.

- :func:`vector_input_abstraction` builds the model and its relation to the system;
- :class:`VectorInputTransitions` is the model, a :class:`~ddma.core.StochasticModel`.

The number of pieces grows quickly with the dimension of the input: made for one or two inputs, and
three with a loose tolerance.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from ..capability import has
from ..geometry.sets import Box
from ..guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..relation.relations import Precision, SameInput
from ..system.noise import BoxProbability
from ..system.stochastic import LandingRanges, LandingRangesPerInput
from .finite_stochastic import BestInput, IntervalTransitions, StochasticModel
from .random_abstraction import KIND, _cell_targets, _grid, _record

__all__ = ["InputPieces", "VectorInputTransitions", "vector_input_abstraction"]

_RESULT = "R-0269"
#: parts per input coordinate at the start, by the number of coordinates (more of them: 2)
_PIECES = {1: 8, 2: 4}
#: pieces per state that are split in one round: those with the largest bound, and those with the
#: best input found so far. The second kind keeps the search going where the bounds say little, as
#: with a disturbance or when the extreme shift lies inside the cell
_WIDTH, _NEAR_BEST = 2, 2
#: about how many (piece, next state) entries are computed at once
_CHUNK = 1_000_000
#: how many probabilities a model remembers (8 bytes each)
_REMEMBERED = 25_000_000


def lowest_mean(V, lower, upper) -> np.ndarray:
    """:math:`\\max_j g_j` for each row of the bounds ``lower``, ``upper`` (k, |Q|), with the
    functions :math:`g_j` of ``R-0136``, item 2 (`delimpaltadakis2023interval`, Thm. 3.2). For
    bounds that leave a distribution it is the lowest mean of ``V``. It grows with ``lower`` and
    falls with ``upper``, for any two arrays."""
    order = np.argsort(-V, kind="stable")
    v, lo, hi = V[order], lower[:, order], upper[:, order]
    gap = v[:-1] - v[1:]
    g = np.tile(v, (len(lo), 1))
    # sum_{i<j} (v_i - v_j) lo_i = sum_{k<j} gap_k (lo_0 + ... + lo_k), and alike for hi
    g[:, 1:] += np.cumsum(gap * np.cumsum(lo[:, :-1], axis=1), axis=1)
    g[:, :-1] -= np.cumsum((gap * np.cumsum(hi[:, :0:-1], axis=1)[:, ::-1])[:, ::-1], axis=1)[
        :, ::-1
    ]
    return np.clip(g.max(axis=1), v[-1], v[0])


def numbered_intervals(n: int, states, inputs, rows) -> IntervalTransitions:
    """The interval model on ``n`` states that has only the given inputs, one per entry of
    ``states``, numbered per state in the order given (:meth:`~ddma.core.StochasticModel.numbered`).
    ``rows(states, inputs)`` returns the bounds as dense arrays (k, n)."""
    count, number = np.zeros(n, np.int64), np.zeros(states.size, np.int64)
    for i, q in enumerate(states):
        number[i], count[q] = count[q], count[q] + 1
    k = max(int(count.max()), 1)
    order = np.argsort(states * k + number)
    size, parts = np.zeros(n * k, np.int64), []
    inputs, step = np.asarray(inputs, float), max(1, 2**22 // n)
    for i in range(0, states.size, step):  # not all rows at once as a dense table
        at = order[i : i + step]
        lo, hi = rows(states[at], inputs[at])
        lo = np.clip(lo, 0.0, 1.0)
        hi = np.maximum(np.minimum(hi, 1.0), lo)
        row, idx = np.nonzero(hi > 0)
        size[states[at] * k + number[at]] = np.bincount(row, minlength=at.size)
        parts.append((idx, lo[row, idx], hi[row, idx]))
    idx, lo, hi = (
        (np.concatenate(c) for c in zip(*parts, strict=True)) if parts else np.zeros((3, 0))
    )
    ptr = np.concatenate([[0], np.cumsum(size)])
    return IntervalTransitions(k, ptr, idx.astype(np.int64), lo, hi)


def _rank(group, key) -> np.ndarray:
    """The place of each entry within its group, by increasing ``key``."""
    order = np.lexsort((key, group))
    start = np.flatnonzero(np.diff(group[order], prepend=-1))
    rank = np.empty(group.size, np.int64)
    rank[order] = np.arange(group.size) - np.repeat(start, np.diff(np.append(start, group.size)))
    return rank


class _Pieces:
    """The pieces of the box of inputs, each split in the middle of its longest side (measured in
    the width of the whole box) when that is asked for the first time."""

    def __init__(self, inputs: Box, grid):
        self.width = inputs.hi - inputs.lo
        self.set = inputs
        steps = [np.linspace(a, b, k + 1) for a, b, k in zip(inputs.lo, inputs.hi, grid)]
        ends = [np.column_stack([s[:-1], s[1:]]) for s in steps]
        at = np.array(list(np.ndindex(*[len(e) for e in ends])), int).reshape(-1, len(ends))
        self.lo = np.column_stack([e[at[:, i], 0] for i, e in enumerate(ends)])
        self.hi = np.column_stack([e[at[:, i], 1] for i, e in enumerate(ends)])
        self.roots = np.arange(len(at))
        self.child = np.full(len(at), -1, np.int64)

    def split(self, pieces) -> np.ndarray:
        """The two halves (k, 2) of each piece."""
        new = np.unique(pieces[self.child[pieces] < 0])
        if new.size:
            with np.errstate(divide="ignore", invalid="ignore"):
                size = np.where(self.width > 0, (self.hi[new] - self.lo[new]) / self.width, 0.0)
            axis, row = size.argmax(axis=1), np.arange(new.size)
            middle = 0.5 * (self.lo[new, axis] + self.hi[new, axis])
            left_hi, right_lo = self.hi[new].copy(), self.lo[new].copy()
            left_hi[row, axis], right_lo[row, axis] = middle, middle
            self.child[new] = len(self.lo) + 2 * row
            lo = np.stack([self.lo[new], right_lo], axis=1).reshape(-1, self.lo.shape[1])
            hi = np.stack([left_hi, self.hi[new]], axis=1).reshape(-1, self.lo.shape[1])
            self.lo, self.hi = np.vstack([self.lo, lo]), np.vstack([self.hi, hi])
            self.child = np.append(self.child, np.full(len(lo), -1))
        return self.child[pieces][:, None] + np.arange(2)

    def point(self, pieces) -> np.ndarray:
        """One input of each piece: its centre, moved to the side of the whole box that the piece
        touches, because the best input is often an extreme one."""
        lo, hi = self.lo[pieces], self.hi[pieces]
        a = np.where(hi == self.set.hi, hi, 0.5 * (lo + hi))
        return np.where(lo == self.set.lo, lo, a)


def search_pieces(pieces, inputs, best, bound, value, *, top, room, fixed, budget, chunk) -> tuple:
    """Branch and bound over ``pieces`` for several states at once (``R-0269``, item 2 (c)). Row
    ``i`` of the arrays belongs to the i-th state asked for.

    - ``inputs``, ``best``: an input per state and its value; both are improved in place;
    - ``bound(rows, pieces)``: numbers that the value of no input of the piece exceeds;
    - ``value(rows, pieces)``: the values at the inputs ``pieces.point``;
    - ``top``: a number that no value exceeds; ``room``: a state is done when no input can be better
      by more than this; ``fixed``: the states in which the input changes nothing; ``budget``: most
      pieces per state; ``chunk``: entries asked at once.

    Returns ``(limit, looked)``: a number per state that the value of no input exceeds, and how many
    pieces were looked at."""
    k, limit, looked = best.size, best.copy(), 0
    row = np.repeat(np.flatnonzero(~fixed), pieces.roots.size)
    piece = np.tile(pieces.roots, int((~fixed).sum()))
    top = top[row]
    own = np.full(row.size, -np.inf)  # the value at the input tried in the piece
    fresh, seen = np.ones(row.size, bool), np.zeros(k, np.int64)
    while row.size:
        new = np.flatnonzero(fresh)
        for at in np.split(new, range(chunk, new.size, chunk)):
            top[at] = np.minimum(top[at], bound(row[at], piece[at]))
            mean = own[at] = value(row[at], piece[at])
            order = at[np.argsort(-mean, kind="stable")]
            r, first = np.unique(row[order], return_index=True)
            first = order[first]
            better = own[first] > best[r]
            best[r[better]] = own[first[better]]
            inputs[r[better]] = pieces.point(piece[first[better]])
        looked += new.size
        seen += np.bincount(row[new], minlength=k)
        # pieces that are settled leave the list, their numbers stay in the limit
        tiny = np.all(pieces.hi[piece] - pieces.lo[piece] <= 1e-12 * pieces.width, axis=1)
        done = (top <= best[row] + room[row]) | tiny | (seen[row] >= budget[row])
        np.maximum.at(limit, row[done], top[done])
        row, piece, top, own = row[~done], piece[~done], top[~done], own[~done]
        cut = (_rank(row, -top) < _WIDTH) | (_rank(row, -own) < _NEAR_BEST)
        halves = pieces.split(piece[cut]).reshape(-1)
        fresh = np.append(np.zeros((~cut).sum(), bool), np.ones(halves.size, bool))
        row = np.append(row[~cut], np.repeat(row[cut], 2))
        piece = np.append(piece[~cut], halves)
        top = np.append(top[~cut], np.repeat(top[cut], 2))
        own = np.append(own[~cut], np.full(halves.size, -np.inf))
    return np.maximum(limit, best), looked


class InputPieces:
    """Pieces of the input box of a :class:`VectorInputTransitions`, known by number, and what the
    inputs of a piece have in common. Goals of temporal logic read a model through it
    (:mod:`ddma.synthesis.vector_inputs`, ``R-0288``): with one numbered input per piece, finitely
    many of them cover the whole box. ``tol`` and ``budget`` are those of the model."""

    def __init__(self, model: VectorInputTransitions):
        self._model, self._pieces = model, model._shared.pieces
        self.tol, self.budget = model.tol, model.budget

    def start(self) -> tuple:
        """``(states, pieces)``: pieces that cover the box, for every state. The state for the
        outside gets one piece only, because there every input allows the same."""
        n, roots = self._model.n_states - 1, self._pieces.roots
        states = np.append(np.repeat(np.arange(n), roots.size), n)
        return states, np.append(np.tile(roots, n), roots[0])

    def halves(self, pieces) -> np.ndarray:
        """The two halves of each piece, shape (k, 2)."""
        return self._pieces.split(np.asarray(pieces, np.int64))

    def size(self, pieces) -> np.ndarray:
        """The longest side of each piece, as a part of the width of the whole box."""
        p, width = self._pieces, self._pieces.width
        side = (p.hi[pieces] - p.lo[pieces]) / np.where(width > 0, width, 1.0)
        return side.max(axis=1, initial=0.0)

    def can_split(self, states, pieces) -> np.ndarray:
        """Whether halving the piece can change anything in this state."""
        return (np.asarray(states) < self._model.n_states - 1) & (self.size(pieces) > 1e-12)

    def point(self, pieces) -> np.ndarray:
        """One input of each piece."""
        return self._pieces.point(pieces)

    def hull(self, states, pieces) -> tuple:
        """Bounds ``(lo, hi)``, arrays (k, |Q|), that contain :math:`\\Gamma(q, a)` for every input
        :math:`a` of the piece."""
        return self._model.piece_bounds("range", np.asarray(states), np.asarray(pieces))

    def common(self, states, pieces) -> tuple:
        """Bounds ``(lo, hi)`` such that every distribution between them lies in
        :math:`\\Gamma(q, a)` for *every* input :math:`a` of the piece. There may be none, and
        ``lo > hi`` is possible."""
        return self._model.piece_bounds("per_input", np.asarray(states), np.asarray(pieces))


class _Memory:
    """Rows of bounds that were computed before, by the number of the state and of the piece."""

    def __init__(self, width: int):
        self.width, self.at, self.blocks, self.used = width, {}, [], 0

    def rows(self, keys, compute):
        """``(lo, hi)`` of the rows ``keys``; ``compute(which)`` gives those not known yet."""
        found = [self.at.get(k, -1) for k in keys.tolist()]
        found = np.array(found, np.int64).reshape(-1)
        out = np.empty((2, keys.size, self.width))
        new = np.flatnonzero(found < 0)
        if new.size:
            fresh = np.stack(compute(new))
            out[:, new] = fresh
            if self.used + fresh.size <= _REMEMBERED:
                self.used += fresh.size
                start = sum(b.shape[1] for b in self.blocks)
                self.at.update(zip(keys[new].tolist(), range(start, start + new.size)))
                self.blocks.append(fresh)
        old = np.flatnonzero(found >= 0)
        if old.size:
            ends = np.cumsum([b.shape[1] for b in self.blocks])
            block = np.searchsorted(ends, found[old], side="right")
            for i in np.unique(block):
                mine = block == i
                start = ends[i] - self.blocks[i].shape[1]
                out[:, old[mine]] = self.blocks[i][:, found[old[mine]] - start]
        return out[0], out[1]


@dataclass
class _Shared:
    """What copies of a model share."""

    pieces: _Pieces
    looked: int = 0
    memory: dict = field(default_factory=dict)


class VectorInputTransitions(StochasticModel):
    """The finite model of ``system`` on the cells of ``X`` and one state for the outside, whose
    input is a vector from the box ``inputs``. For each state :math:`q` and input :math:`a`,
    :math:`\\Gamma(q, a)` holds the distributions between the smallest and the largest
    probability, over the states of the cell and all disturbances, of landing in each cell. In the
    state for the outside every distribution is allowed.

    - ``pieces``: into how many equal parts each coordinate of the inputs is cut at the start (a
      number, or one per coordinate; default 8 for one input, 4 for two, 2 for more);
    - ``tol``: a state is done when no input can raise its mean by more than ``tol`` times the
      spread of the values;
    - ``budget``: after about this many pieces per state and step the search stops anyway. The
      answers stay valid, and ``limit`` then says how much is still open;
    - ``looked``: how many pieces were looked at so far.

    :func:`vector_input_abstraction` builds it together with its relation to the system."""

    def __init__(
        self, system, X, inputs: Box, *, pieces=None, tol: float = 1e-3, budget: int = 200
    ):
        if not isinstance(inputs, Box) or not (
            np.all(np.isfinite(inputs.lo)) and np.all(np.isfinite(inputs.hi))
        ):
            raise TypeError("the input vectors must come from a bounded Box")
        if not (has(system, LandingRanges) and has(system, LandingRangesPerInput)):
            raise TypeError(
                "the system must offer LandingRanges and LandingRangesPerInput: a known law of the "
                "noise and bounds of the noise-free successor (StochasticSystem.from_nominal)"
            )
        if pieces is None:
            pieces = _PIECES.get(inputs.dim, 2)
        grid = np.broadcast_to(np.asarray(pieces), (inputs.dim,))
        if not np.issubdtype(grid.dtype, np.integer) or np.any(grid < 1):
            raise ValueError("pieces must be a number of parts >= 1, or one per input coordinate")
        if not tol >= 0 or not budget >= 1:
            raise ValueError("tol must be >= 0 and budget >= 1")
        self.system, self.X, self.inputs = system, _grid(X), inputs
        self.tol, self.budget = float(tol), int(budget)
        # a coordinate with one value only is not cut
        self.grid = grid = np.where(inputs.hi > inputs.lo, grid, 1)
        self._targets = _cell_targets(self.X)
        self._shared = _Shared(_Pieces(inputs, grid))
        self._sharp = False

    @property
    def n_states(self) -> int:
        """:math:`|Q|`: the cells and the outside."""
        return self.X.n_cells + 1

    @property
    def input_set(self) -> Box:
        """The box of input vectors."""
        return self.inputs

    @property
    def looked(self) -> int:
        """How many pieces of the input box were looked at so far, over all states and steps."""
        return self._shared.looked

    # -------------------------------------------------------------- bounds on the probabilities
    def _bounds(self, states, u_lo, u_hi, per_input: bool = False):
        """Dense rows ``(lo, hi)``: the range of the probability of each next state over the cell
        and the box of inputs. ``per_input``: instead what the range of a single input of the box
        can be at most (``lo``) and at least (``hi``)."""
        n = self.n_states
        lo, hi = np.zeros((states.size, n)), np.ones((states.size, n))
        inside = np.flatnonzero(states < n - 1)
        t_lo, t_hi, t_inner = self._targets
        step = max(1, _CHUNK // n)
        ask = self.system.landing_range_per_input if per_input else self.system.landing_range
        for at in np.split(inside, range(step, inside.size, step)):
            if not at.size:
                continue
            boxes = (*self.X.cell_boxes(states[at]), u_lo[at], u_hi[at])
            a = np.array(ask(*boxes, (t_lo, t_inner)).lo)
            b = np.array(ask(*boxes, (t_lo, t_hi)).hi)
            # the grid is one box: leaving it is the complement of landing in it
            a[:, -1], b[:, -1] = 1.0 - b[:, -1], 1.0 - a[:, -1]
            a = np.clip(a, 0.0, 1.0)
            lo[at], hi[at] = a, np.clip(b if per_input else np.maximum(a, b), 0.0, 1.0)
        return lo, hi

    def bounds(self, states, inputs):
        """Lower and upper bounds of the probability of each next state, two arrays (k, |Q|), in the
        states ``states`` (k,) under the inputs ``inputs`` (k, m)."""
        states, inputs = self._asked(states), np.atleast_2d(np.asarray(inputs, float))
        return self._bounds(states, inputs, inputs)

    def piece_bounds(self, kind: str, states, pieces):
        """Rows ``(lo, hi)`` for the pieces with these numbers: ``"point"`` for the one input
        :meth:`InputPieces.point`, ``"range"`` as :meth:`InputPieces.hull`, ``"per_input"`` as
        :meth:`InputPieces.common`. They are remembered."""
        shared = self._shared
        memory = shared.memory.setdefault(kind, _Memory(self.n_states))

        def compute(at):
            p = pieces[at]
            if kind == "point":
                a = shared.pieces.point(p)
                return self._bounds(states[at], a, a)
            box = shared.pieces.lo[p], shared.pieces.hi[p]
            return self._bounds(states[at], *box, per_input=kind == "per_input")

        return memory.rows(pieces * self.n_states + states, compute)

    # -------------------------------------------------------------- the search
    def _search(self, V, states, near, highest: bool, price=None):
        """``(inputs, mean, limit)`` per state: an input with a large lowest (``highest``: highest)
        mean, that mean, and a number that no input exceeds. With a ``price`` of the inputs
        (:class:`~ddma.core.InputCosts`) "mean" is the mean minus the price of the input."""
        sign = -1.0 if highest else 1.0
        pieces, W = self._shared.pieces, sign * V
        spread = float(np.ptp(V))
        k = states.size
        inputs = self._start(near, k)
        best = self.input_mean(V, states, inputs, highest)
        if price is not None and k:
            best -= price.value(states, inputs)
            box = np.tile(self.inputs.lo, (k, 1)), np.tile(self.inputs.hi, (k, 1))
            cheap = None if price.cheapest is None else price.cheapest(states, *box)
            if cheap is not None:
                own = self.input_mean(V, states, cheap, highest) - price.value(states, cheap)
                better = own > best
                inputs[better], best[better] = cheap[better], own[better]
        elif spread == 0.0 or not k:
            return inputs, best, best.copy()
        room, budget = np.full(k, self.tol * spread), np.full(k, self.budget)
        if price is not None:  # relative to the cost of the state, which can be small beside V
            room = self.tol * np.clip(-best, 1e-3 * spread, spread) + 1e-12 * np.abs(best)
        # outside the grid an input changes nothing but the price
        fixed = (states == self.n_states - 1) & (price is None)

        def bound(row, piece):
            q, kind = states[row], "range" if highest else "per_input"
            out = sign * lowest_mean(W, *self.piece_bounds(kind, q, piece))
            if price is not None:  # the best mean and the smallest price over the piece
                out = out - price.lowest(q, pieces.lo[piece], pieces.hi[piece])
            return out

        def value(row, piece):
            q = states[row]
            out = sign * lowest_mean(W, *self.piece_bounds("point", q, piece))
            return out if price is None else out - price.value(q, pieces.point(piece))

        limit, looked = search_pieces(
            pieces, inputs, best, bound, value, top=np.full(k, float(V.max())), room=room,
            fixed=fixed, budget=budget, chunk=max(1, _CHUNK // self.n_states),
        )  # fmt: skip
        self._shared.looked += looked
        return inputs, best, limit

    def best_input(self, V, states, near=None, backend: str = "auto") -> BestInput:
        """The best input found, the mean that it guarantees, and a bound for all inputs of the box
        (``R-0269``, item 2)."""
        return BestInput(*self._search(self._values(V), self._asked(states), near, False))

    def highest_mean(self, V, states, near=None, backend: str = "auto") -> np.ndarray:
        """A bound for all inputs, from the ranges of the probabilities over pieces of the box."""
        return self._search(self._values(V), self._asked(states), near, True)[2]

    def priced_input(self, V, states, price, near=None, highest: bool = False) -> BestInput:
        """The best input found for the lowest (``highest``: the highest) mean minus the price of
        the input, and a bound for all inputs of the box: per piece the best mean minus the smallest
        price (``R-0289``, item 1)."""
        return BestInput(*self._search(self._values(V), self._asked(states), near, highest, price))

    def high_input(self, V, states) -> np.ndarray:
        """The best input found by the search of :meth:`highest_mean`."""
        return self._search(self._values(V), self._asked(states), None, True)[0]

    def input_mean(
        self, V, states, inputs, highest: bool = False, backend: str = "auto"
    ) -> np.ndarray:
        """The lowest (``highest``: the highest) mean under the given input vectors, one per entry
        of ``states``, shape (len(states), m)."""
        V, states, inputs = self._values(V), self._asked(states), np.asarray(inputs, float)
        if inputs.shape != (states.size, self.inputs.dim):
            raise ValueError(f"inputs must have the shape {(states.size, self.inputs.dim)}")
        if states.size and not np.all(self.inputs.contains(inputs)):
            raise ValueError("an input is not in the input set")
        sign, step = -1.0 if highest else 1.0, max(1, _CHUNK // self.n_states)
        out = np.empty(states.size)
        for i in range(0, states.size, step):
            at = slice(i, i + step)
            out[at] = sign * lowest_mean(sign * V, *self.bounds(states[at], inputs[at]))
        return out

    # -------------------------------------------------------------- goals without a time limit
    def numbered(self, states, inputs) -> IntervalTransitions:
        """The interval model with these inputs only, numbered per state in the order given."""
        return numbered_intervals(self.n_states, self._asked(states), inputs, self.bounds)

    def input_pieces(self) -> InputPieces:
        """The pieces of the box of inputs, for goals of temporal logic (``R-0288``)."""
        return InputPieces(self)

    def on_pieces(self, pieces) -> VectorInputTransitions:
        """The same model with other pieces of the same box: models that share their pieces can be
        searched together (:class:`~ddma.core.ModeVectorTransitions`)."""
        other = copy.copy(self)
        other._shared = _Shared(pieces)
        return other

    def sharper(self) -> VectorInputTransitions:
        """The same model with a thousand times smaller ``tol`` and four times the ``budget``."""
        if self._sharp:
            return self
        other = copy.copy(self)
        other.tol, other.budget, other._sharp = 1e-3 * self.tol, 4 * self.budget, True
        return other

    def tidy_inputs(self, inputs) -> np.ndarray:
        """Moves coordinates that are within 1e-9 of the width from a side of the box onto it."""
        lo, hi = self.inputs.lo, self.inputs.hi
        inputs, near = np.array(inputs, float), 1e-9 * (hi - lo)
        inputs = np.where(inputs - lo <= near, lo, inputs)
        return np.where(hi - inputs <= near, hi, inputs)

    def _start(self, near, size: int) -> np.ndarray:
        """``near``, or the centre of the box in place of a point that is not in it."""
        center = np.tile(0.5 * (self.inputs.lo + self.inputs.hi), (size, 1))
        if near is None or not size:
            return center
        near = np.array(near, float)
        if near.shape != center.shape:
            raise ValueError(f"near must have the shape {center.shape}, one input vector per state")
        inside = np.isfinite(near).all(axis=1)
        inside[inside] = np.reshape(self.inputs.contains(near[inside]), -1)
        return np.where(inside[:, None], near, center)

    def _asked(self, states) -> np.ndarray:
        """The numbers of the states asked for, checked."""
        out = np.asarray(states)
        if out.size == 0:
            return np.zeros(0, np.int64)
        if out.ndim != 1 or not np.issubdtype(out.dtype, np.integer):
            raise ValueError("states must be a list of state numbers")
        if out.min() < 0 or out.max() >= self.n_states:
            raise ValueError(f"a state number is not between 0 and {self.n_states - 1}")
        return out.astype(np.int64)


def vector_input_abstraction(
    system, X, inputs: Box | None = None, *, pieces=None, tol: float = 1e-3, budget: int = 200
):
    """A finite model of a random system that keeps the input vectors of the system, and the
    relation that carries its bounds over: an :class:`~ddma.core.Abstraction` for
    :func:`~ddma.core.probability_bounds`.

    - ``system``: a :class:`~ddma.core.StochasticSystem` with a known law of the noise and bounds of
      the noise-free successor over a cell (:meth:`~ddma.core.StochasticSystem.from_nominal`);
    - ``X``: the cells of the states, as in :func:`~ddma.core.interval_abstraction`;
    - ``inputs``: a box in the input set of the system (default: that set). The upper bound covers
      every controller when it is the whole set;
    - ``pieces``, ``tol``, ``budget``: accuracy and effort of the search for the best input
      (:class:`VectorInputTransitions`). They change how good the numbers are, not whether they
      hold.

    An abstract input is answered by the same vector (``R-0269``, item 1; the abstraction of
    `delimpaltadakis2023interval`, Sec. 5.1). Noise known only from samples is refused: the union
    bound of :func:`~ddma.core.interval_abstraction` needs finitely many inputs."""
    if not has(getattr(system, "law", None), BoxProbability):
        raise TypeError(
            "the law of the noise must be known: with samples each input would need its own share "
            "of the confidence, and there are infinitely many"
        )
    space = getattr(system, "input_space", None)
    if inputs is None:
        inputs = space
    if not isinstance(inputs, Box):
        raise TypeError("the input vectors must come from a Box: give inputs")
    if space is not None and not (
        np.all(space.contains(np.array([inputs.lo, inputs.hi])))
        and (isinstance(space, Box) or np.array_equal(inputs.lo, inputs.hi))
    ):
        raise ValueError("the box of inputs leaves the input set of the system")
    from ..guarantee.abstractions import Method

    model = VectorInputTransitions(system, X, inputs, pieces=pieces, tol=tol, budget=budget)

    def guarantee(relation):
        return Guarantee(
            RelationHolds(relation),
            sources=(Citation("delimpaltadakis2023interval", "Sec. 5.1, eqs. (7), (8)"),),
            results=(_RESULT, "R-0096", "R-0090"),
            note="noise independent over time; not rounded outward",
        )

    method = Method(
        "ddma.core.vector_input_abstraction",
        parameters={"pieces": pieces, "tol": tol, "budget": budget},
    )
    return _record(system, X, SameInput(), KIND, model, Precision(), guarantee, method)
