"""Finite random models that treat the coordinates of the next state one by one
(Mathiesen, Haesaert and Laurenti 2025, [mathiesen2025scalable]).

When the noise of a system has independent coordinates, the law of the next state is, for a known
state and input, a product of one law per coordinate. An interval model
(:func:`ddma.core.interval_abstraction`) forgets this: it keeps one interval for the probability of
each cell. The source keeps one interval per coordinate and per *slice* of the grid. That is less
to store (a sum of the numbers of slices instead of their product) and never less precise.

- :class:`MarginalRows`: interval distributions on the slices of one coordinate;
- :class:`ProductTransitions`: the finite model;
- :func:`product_abstraction`: the model of a system with independent noise coordinates;
- :class:`MixtureTransitions`, :class:`MixtureSystem`, :func:`mixture_abstraction`: noise that is a
  random mixture of such laws (Sec. 5.2 of the source).

**Which set of distributions** (theory page ``R-0144``). Let :math:`\\Gamma_i(q, p)` be the
interval set of coordinate :math:`i`. The source defines the model by the products
:math:`\\gamma_1 \\otimes \\dots \\otimes \\gamma_n`, but computes means by its eq. (15): the last
coordinate is optimised first, for each value of the others. The number this gives is the extreme
mean over the larger set

.. math:: \\Gamma(q, p) = \\{ \\gamma(t) = \\gamma_1(t_1) \\, \\gamma_2(t_2 \\mid t_1) \\cdots
          \\gamma_n(t_n \\mid t_1, \\dots, t_{n-1}) : \\text{every } \\gamma_i(\\cdot \\mid \\dots)
          \\in \\Gamma_i(q, p) \\},

which lies between the products and the intervals that one gets by multiplying the bounds. (In
imprecise probability it is known as the forward irrelevant product, `decooman2009forward`.) ddma
takes this set as the definition. Then the model fulfils the contract of
:class:`~ddma.core.StochasticTransitions` exactly, and every solver of ddma applies, with or
without a time limit. The set depends on the order of the coordinates (``order``); every order is
correct.

**How it is computed.** The recursion is that of the source. ddma first groups the pairs: many of
them have the same row for the last coordinates when these depend on few states and inputs, and
the inner minimum is then computed once for all of them (elimination of variables, as for factored
Markov decision processes, `boutilier2000stochastic`). The numbers are the same.

**Where ddma departs from the source.** For a noise size that varies over a cell, eqs. (8) and (9)
of the source try only the smallest and the largest size. The largest probability of a slice can
lie in between (``R-0144``, item 5). ddma uses :func:`ddma.core.system.noise.coordinate_range`,
which is exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import fsum
from typing import Any

import numpy as np

from ..core.capability import has
from ..core.finite_model.finite import ExplicitTransitions, _gather_csr, _use_cpp
from ..core.finite_model.finite_stochastic import (
    FREE_MASS_TOLERANCE,
    SUM_TOLERANCE,
    IntervalTransitions,
    StochasticTransitions,
    _highest_excess,
    _pointer,
    _rows_of,
    _sums,
    _two_sum,
)
from ..core.finite_model.random_abstraction import KIND, _check_inputs, _enabled, _record
from ..core.finite_model.random_modes import _weight_mean
from ..core.finite_model.rectangular import RectangularPartition
from ..core.goal.unlimited import product_above
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..core.relation.relations import Precision
from ..core.system.noise import _pairs, coordinate_range
from ..core.system.stochastic import LandingProbability, LandingRanges, StochasticDynamics
from ..core.system.systems import _SignatureMixin

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "MarginalRows",
    "MixtureSystem",
    "MixtureTransitions",
    "ProductTransitions",
    "mixture_abstraction",
    "product_abstraction",
]

SOURCE = "mathiesen2025scalable"
RESULT = "R-0144"
#: values kept at once for one coordinate; more pairs are treated in several parts
_NODES = 60_000_000
#: (row, slice) entries handled at once by the NumPy version
_CHUNK = 4_000_000


# ------------------------------------------------------------------ one coordinate
class MarginalRows:
    """Interval distributions on ``size`` slices of one coordinate, one per row.

    Row ``r`` holds the distributions :math:`\\gamma` on :math:`\\{0, \\dots, size - 1\\}` with
    ``lower[e] <= gamma(idx[e]) <= upper[e]`` for its entries ``e`` in ``ptr[r]:ptr[r + 1]``, and
    :math:`0 \\le \\gamma(t) \\le` ``rest[r]`` for every slice :math:`t` that is not listed
    (default 0). ``total[r]``, if given, also bounds the *sum* over the slices that are not listed.
    ``idx`` is increasing within a row."""

    def __init__(self, size: int, ptr, idx, lower, upper, rest=None, total=None):
        ptr, idx = _pointer(ptr, "ptr"), np.asarray(idx, np.int64)
        lower, upper = np.array(lower, float), np.array(upper, float)
        rest = np.zeros(ptr.size - 1) if rest is None else np.array(rest, float)
        if int(size) < 1 or not idx.shape == lower.shape == upper.shape == (ptr[-1],):
            raise ValueError("idx, lower and upper need one entry per listed slice")
        total = np.full(ptr.size - 1, np.inf) if total is None else np.array(total, float)
        if rest.shape != (ptr.size - 1,) or total.shape != rest.shape:
            raise ValueError("rest and total need one entry per row")
        key = _rows_of(ptr) * int(size) + idx
        if idx.size and (idx.min() < 0 or idx.max() >= size or np.any(np.diff(key) <= 0)):
            raise ValueError("idx must be increasing within a row and lie in 0..size-1")
        ordered = np.all((lower >= 0) & (lower <= upper) & (upper <= 1))
        if not (ordered and np.all(np.minimum(rest, total) >= 0)):
            raise ValueError("bounds must satisfy 0 <= lower <= upper <= 1, rest and total >= 0")
        rest = np.where(np.diff(ptr) == size, 0.0, np.minimum(np.minimum(rest, total), 1.0))
        others = np.minimum(rest * (size - np.diff(ptr)), total)
        low, high = _sums(ptr, lower), _sums(ptr, upper) + others
        bad = np.flatnonzero((low > 1 + SUM_TOLERANCE) | (high < 1 - SUM_TOLERANCE))
        if bad.size:
            raise ValueError(f"row {bad[0]} holds no distribution")
        self.size, self.ptr, self.idx = int(size), ptr, idx
        self.lower, self.upper, self.rest, self.total = lower, upper, rest, total
        self.free = 1.0 - low
        self._exact = None

    @classmethod
    def from_dense(cls, lower, upper) -> MarginalRows:
        """From two arrays (rows, slices)."""
        lower, upper = np.atleast_2d(np.asarray(lower, float)), np.atleast_2d(upper)
        row, idx = np.nonzero(upper)
        ptr = np.append(0, np.cumsum(np.bincount(row, minlength=upper.shape[0])))
        return cls(upper.shape[1], ptr, idx, lower[row, idx], upper[row, idx])

    @property
    def n_rows(self) -> int:
        """The number of rows."""
        return self.ptr.size - 1

    @property
    def exact_free(self) -> np.ndarray:
        """1 minus the sum of the lower bounds, rounded once, with rounding errors set to 0 (as
        :class:`~ddma.core.IntervalTransitions` reads it without a time limit)."""
        if self._exact is None:
            low, ptr = self.lower.tolist(), self.ptr.tolist()
            free = np.array([-fsum([-1.0, *low[a:b]]) for a, b in zip(ptr, ptr[1:], strict=False)])
            lost = np.array([
                -fsum([-1.0, *low[a:b], f])
                for f, a, b in zip(free.tolist(), ptr, ptr[1:], strict=False)
            ])  # fmt: skip
            free[np.abs(free) <= FREE_MASS_TOLERANCE] = 0.0
            self._exact, self._lost = free, np.where(free == 0, 0.0, lost)
        return self._exact

    @property
    def lost_free(self) -> np.ndarray:
        """What the rounding of :attr:`exact_free` lost."""
        return self._lost if self._exact is not None else (self.exact_free, self._lost)[1]

    def dense(self, rows) -> tuple:
        """``(lower, upper, others, total)`` of the chosen rows, shape (rows, size) and (rows,);
        ``others`` marks the slices that are not listed, which together get at most ``total``."""
        rows = np.asarray(rows)
        count = self.ptr[rows + 1] - self.ptr[rows]
        end = np.cumsum(count)
        r = np.repeat(np.arange(rows.size), count)
        e = np.arange(r.size) + (self.ptr[rows] - (end - count))[r]
        at = (r, self.idx[e])
        lower = np.zeros((rows.size, self.size))
        upper = np.repeat(self.rest[rows][:, None], self.size, axis=1)
        lower[at], upper[at] = self.lower[e], self.upper[e]
        others = np.ones(lower.shape, bool)
        others[at] = False
        return lower, upper, others, self.total[rows]

    def boxes(self) -> np.ndarray:
        """Per row the slices it can reach as ``(first, end, last)``: a range within
        :math:`0, \\dots, size - 2`, and whether slice :math:`size - 1` (in an abstraction the
        outside of the grid, which lies on both sides) is reached."""
        n, last = self.ptr.size - 1, self.size - 1
        out = np.zeros((n, 3), np.int64)
        out[:, 0] = last
        row = _rows_of(self.ptr)
        inner = self.idx < last
        np.minimum.at(out[:, 0], row[inner], self.idx[inner])
        np.maximum.at(out[:, 1], row[inner], self.idx[inner] + 1)
        out[row[~inner], 2] = 1
        out[self.rest > 0] = (0, last, 1)
        return out


# ------------------------------------------------------------------ the elimination plan
def _lengths(box) -> np.ndarray:
    return np.maximum(box[..., 1] - box[..., 0], 0) + box[..., 2]


@dataclass(frozen=True, eq=False)
class _Level:
    """One step of the elimination. Group ``g`` stands for all pairs with one row for this
    coordinate and equal rows for the later ones (the group ``parent[g]`` of the next step). It
    has one value per choice of slices of the earlier coordinates, for the slices in ``box[g]``
    (earlier coordinates, 3), see :meth:`MarginalRows.boxes`; they start at ``offset[g]``."""

    row: np.ndarray
    parent: np.ndarray
    box: np.ndarray
    offset: np.ndarray

    @classmethod
    def make(cls, row, parent, box) -> _Level:
        count = np.prod(_lengths(box), axis=1, dtype=np.int64)
        return cls(row, parent, np.ascontiguousarray(box), np.append(0, np.cumsum(count)))

    @property
    def n_nodes(self) -> int:
        return int(self.offset[-1])

    def slices(self, nodes) -> tuple:
        """``(group, slices)`` of node numbers: the slices of the earlier coordinates."""
        g = np.searchsorted(self.offset, nodes, side="right") - 1
        left, box = nodes - self.offset[g], self.box[g]
        length = _lengths(box)
        t = np.empty(box.shape[:2], np.int64)
        for j in range(box.shape[1] - 1, -1, -1):
            left, here = np.divmod(left, np.maximum(length[:, j], 1))
            inner = here < box[:, j, 1] - box[:, j, 0]
            t[:, j] = np.where(inner, box[:, j, 0] + here, -1)
        return g, t

    def node(self, g, t, sizes) -> np.ndarray:
        """The node of group ``g`` at the slices ``t`` (rows; -1: the last slice)."""
        box, at = self.box[g], np.zeros(len(g), np.int64)
        length = _lengths(box)
        for j in range(box.shape[1]):
            last = (t[:, j] < 0) | (t[:, j] == sizes[j] - 1)
            inner = np.maximum(box[:, j, 1] - box[:, j, 0], 0)
            at = at * length[:, j] + np.where(last, inner, t[:, j] - box[:, j, 0])
        return self.offset[g] + at


@dataclass(frozen=True, eq=False)
class _Plan:
    """The elimination for the pairs at the positions ``where`` of a request: ``levels[i]`` for
    coordinate :math:`i`, the group of each pair at the first one, and the state (and label) of
    each node of the last step."""

    where: np.ndarray
    group: np.ndarray
    levels: list
    state: np.ndarray
    label: np.ndarray | None


def _room(upper, others, total, where) -> np.ndarray:
    """The largest mass that each row can put on the slices marked in ``where``."""
    shared = np.minimum((upper * (where & others)).sum(axis=1), total)
    return (upper * (where & ~others)).sum(axis=1) + shared


def _greedy(value, lower, upper, others, total, free, highest: bool):
    """Row by row the distribution with the lowest (highest) mean of ``value``: the free mass goes
    to the best slices first, as far as their bounds and the common one of the ``others`` allow
    (:meth:`MarginalRows.dense`). Slices that are not supported come last. Mass missing or in
    excess by rounding is counted against the side asked for."""
    used = (upper > 0) | (lower > 0)
    key = np.where(used, -value if highest else value, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    gap = np.take_along_axis(np.where(used, upper - lower, 0.0), order, axis=1)
    if others is not None and np.isfinite(total).any():
        them = np.where(np.take_along_axis(others, order, axis=1), gap, 0.0)
        cut = np.clip(total[:, None] - (np.cumsum(them, axis=1) - them), 0.0, them)
        gap += cut - them
    before = np.cumsum(gap, axis=1) - gap
    given = np.clip(free[:, None] - before, 0.0, gap)
    rows = np.arange(len(value))
    given[:, 0] += np.maximum(free - gap.sum(axis=1), 0.0)
    given[rows, np.maximum(used.sum(axis=1) - 1, 0)] += np.minimum(free, 0.0)
    out = lower.copy()
    np.put_along_axis(out, order, np.take_along_axis(lower, order, axis=1) + given, axis=1)
    return out


def _greedy_exact(value, lower, upper, others, total, free, lost, highest: bool):
    """As :func:`_greedy`, but slice by slice, keeping what each subtraction loses, as
    :meth:`ddma.core.IntervalTransitions.extreme` does: no slice gets mass that only rounding
    created. ``free + lost`` is the free mass."""
    lower = lower / np.maximum(1.0 - np.minimum(free, 0.0), 1.0)[:, None]
    upper = np.maximum(upper, lower)
    key = np.where((upper > 0) | (lower > 0), -value if highest else value, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    low, up, them = (np.take_along_axis(a, order, axis=1) for a in (lower, upper, others))
    prob, left = low.copy(), np.maximum(free, 0.0)
    lost = np.where(free > 0, lost, 0.0)
    cap, cap_lost = total.copy(), np.zeros(total.size)
    for j in range(value.shape[1]):
        on = left > 0
        if not on.any():
            break
        gap, gap_lost = _two_sum(up[:, j], -low[:, j])
        most = up[:, j]
        capped = them[:, j] & (cap < gap)  # unlisted slices have the lower bound 0
        gap, gap_lost = np.where(capped, cap, gap), np.where(capped, cap_lost, gap_lost)
        most = np.where(capped, cap, most)
        after, rest = _two_sum(left, -gap)
        after, rest = _two_sum(after, rest + (lost - gap_lost))
        full = after >= 0
        prob[:, j] = np.where(on, np.where(full, most, low[:, j] + left), prob[:, j])
        spends = on & full & them[:, j] & np.isfinite(cap)
        new, new_lost = _two_sum(np.where(spends, cap, 0.0), np.where(spends, -gap, 0.0))
        new, new_lost = _two_sum(new, new_lost + np.where(spends, cap_lost - gap_lost, 0.0))
        cap = np.where(spends, np.maximum(new, 0.0), cap)
        cap_lost = np.where(spends, np.where(new > 0, new_lost, 0.0), cap_lost)
        left = np.where(on, np.where(full, after, 0.0), left)
        lost = np.where(on & full, rest, 0.0)
    prob[:, 0] += np.maximum(left, 0.0)  # upper bounds that miss 1 by rounding
    out = np.empty_like(prob)
    np.put_along_axis(out, order, prob, axis=1)
    return out


class ProductTransitions(StochasticTransitions):
    """A finite model with one interval distribution per coordinate of the next state
    ([mathiesen2025scalable], Def. 4.1; read as the nested set of the module docstring).

    - ``n_states``, ``n_inputs``: :math:`|Q|`, :math:`|P|`;
    - ``marginals``: one :class:`MarginalRows` per coordinate;
    - ``pairs`` (increasing) and ``rows`` (pairs, coordinates): the enabled pairs
      ``q * n_inputs + p``, and which row of each coordinate they have. Pairs may share rows;
    - ``state_of``: array with one axis per coordinate (their sizes): the state in which the next
      state lies when it falls in these slices. Several choices may give the same state, such as
      the one state for everything outside a grid. Default: the choices are the states, in C order;
    - ``order``: the coordinates from the outermost to the innermost (default: as given). The
      innermost one, the last, is optimised first."""

    def __init__(
        self, n_states: int, n_inputs: int, marginals: Sequence[MarginalRows], pairs, rows,
        state_of=None, order=None, *, _stride: int = 1, _shift=None,
    ):  # fmt: skip
        self._n, self._p, n = int(n_states), int(n_inputs), len(marginals)
        sizes = tuple(m.size for m in marginals)
        pairs = np.asarray(pairs, np.int64).ravel()
        rows = np.asarray(rows, np.int32).reshape(pairs.size, n)
        if state_of is None:
            state_of = np.arange(int(np.prod(sizes)))
        state_of = np.asarray(state_of, np.int64).reshape(sizes)
        if n < 1 or self._n < 1 or self._p < 1 or self._n % _stride:
            raise ValueError("needs states, inputs and at least one coordinate")
        if state_of.min() < 0 or state_of.max() >= self._n // _stride:
            raise ValueError(f"state_of must hold state numbers below {self._n}")
        if pairs.size and (
            np.any(np.diff(pairs) <= 0) or pairs[0] < 0 or pairs[-1] >= self._n * self._p
        ):
            raise ValueError("pairs must be increasing pair numbers")
        if any(r.size and (r.min() < 0 or r.max() >= m.n_rows) for r, m in zip(rows.T, marginals)):
            raise ValueError("rows must hold row numbers of the marginals")
        if order is not None:
            order = [int(i) for i in order]
            if sorted(order) != list(range(n)):
                raise ValueError(f"order must be a permutation of 0..{n - 1}")
            marginals = [marginals[i] for i in order]
            rows, state_of = rows[:, order], state_of.transpose(order)
        self.marginals, self.sizes = tuple(marginals), tuple(m.size for m in marginals)
        self._at, self._rows = pairs, rows
        self._state_of = np.ascontiguousarray(state_of).ravel()
        self._stride = int(_stride)
        self._shift = np.zeros(pairs.size, np.int64) if _shift is None else np.asarray(_shift)
        self._mask = np.zeros(self._n * self._p, bool)
        self._mask[pairs] = True
        self._mask = self._mask.reshape(self._n, self._p)
        self._boxes = [m.boxes() for m in self.marginals]
        self._cache: list = []

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._n

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self._p

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return self._mask

    @property
    def n_dims(self) -> int:
        """The number of coordinates."""
        return len(self.marginals)

    def n_numbers(self) -> int:
        """How many lower and upper bounds the model stores (shared rows once)."""
        return 2 * sum(m.idx.size for m in self.marginals)

    # -------------------------------------------------------------- grouping the pairs
    def _plans(self, pairs, label=None) -> list:
        """The plans for ``pairs``; ``label`` (one integer per pair) keeps pairs with
        different labels apart. The last ones are kept: a solver asks for the same pairs at every
        step."""
        for known, tag, plans in self._cache:
            same = tag is label or (
                tag is not None and label is not None and np.array_equal(tag, label)
            )
            if same and np.array_equal(known, pairs):
                return plans
        at = np.searchsorted(self._at, pairs)
        rows, shift = self._rows[at], self._shift[at]
        leaf, group = np.unique(
            shift[:, None] if label is None else np.column_stack([shift, label]),
            axis=0, return_inverse=True,
        )  # fmt: skip
        plans = self._split(np.arange(pairs.size), rows, group.reshape(-1), leaf)
        self._cache = [(pairs.copy(), None if label is None else label.copy(), plans)]
        return plans

    def _split(self, where, rows, group, leaf) -> list:
        """One plan, or several when it would hold too many values at once."""
        n, links, g = self.n_dims, [], group
        for i in range(n - 1, -1, -1):
            R = self.marginals[i].n_rows
            key, g = np.unique(g * R + rows[:, i], return_inverse=True)
            links.append((key % R, key // R))
            g = g.reshape(-1)
        links.reverse()
        box = np.zeros((links[0][0].size, 0, 3), np.int64)
        levels = []
        for i, (row, parent) in enumerate(links):
            levels.append(_Level.make(row, parent, box))
            reach = np.concatenate([box, self._boxes[i][row][:, None]], axis=1)
            count = int(leaf.shape[0]) if i == n - 1 else links[i + 1][0].size
            start = np.searchsorted(parent, np.arange(count))
            box = np.stack(
                [
                    np.minimum.reduceat(reach[..., 0], start, axis=0),
                    np.maximum.reduceat(reach[..., 1], start, axis=0),
                    np.maximum.reduceat(reach[..., 2], start, axis=0),
                ],
                axis=2,
            )
        last = _Level.make(np.arange(leaf.shape[0]), np.zeros(leaf.shape[0], np.int64), box)
        levels.append(last)
        if max(v.n_nodes for v in levels) > _NODES and links[0][0].size > 1:
            low = g < links[0][0].size // 2
            out = []
            for part in (low, ~low):
                used, of = np.unique(group[part], return_inverse=True)
                out += self._split(where[part], rows[part], of.reshape(-1), leaf[used])
            return out
        g_leaf, t = last.slices(np.arange(last.n_nodes))
        flat = np.zeros(last.n_nodes, np.int64)
        for j, size in enumerate(self.sizes):
            flat = flat * size + np.where(t[:, j] < 0, size - 1, t[:, j])
        state = self._state_of[flat] * self._stride + leaf[g_leaf, 0]
        label = leaf[g_leaf, 1] if leaf.shape[1] > 1 else None
        return [_Plan(where, g, levels, state, label)]

    def _fan(self, plan, i: int, nodes) -> tuple:
        """For nodes of step ``i``: ``(row, to)``, their row of coordinate ``i`` and, per slice,
        the node of the next step (-1 where the group never goes)."""
        level, after, size = plan.levels[i], plan.levels[i + 1], self.sizes[i]
        g, t = level.slices(nodes)
        parent, box = level.parent[g], after.box[level.parent[g], i]
        first = np.column_stack([t, np.where(box[:, 1] > box[:, 0], box[:, 0], -1)])
        start = after.node(parent, first, self.sizes)
        k = np.arange(size)[None]
        to = np.where((k >= box[:, :1]) & (k < box[:, 1:2]), start[:, None] + k - box[:, :1], -1)
        inner = np.maximum(box[:, 1] - box[:, 0], 0)
        to[:, -1] = np.where(box[:, 2] > 0, start + inner, -1)
        return level.row[g], to

    def _step(self, plan, i: int, W, highest: bool) -> np.ndarray:
        """The values of step ``i`` from those of the next one, with NumPy."""
        m, out = self.marginals[i], np.empty(plan.levels[i].n_nodes)
        step = max(1, _CHUNK // m.size)
        for a in range(0, out.size, step):
            nodes = np.arange(a, min(a + step, out.size))
            row, to = self._fan(plan, i, nodes)
            value = np.where(to >= 0, W[to], 0.0)
            prob = _greedy(value, *m.dense(row), m.free[row], highest)
            out[nodes] = (prob * value).sum(axis=1)
        return out

    def _values_of(self, plan, V, highest: bool, backend: str, keep: bool = False):
        """The values of every step (``keep``), or of the first one."""
        W, every = V[plan.state], []
        for i in range(self.n_dims - 1, -1, -1):
            if keep:
                every.append(W)
            if _use_cpp(backend):
                m, level, after = self.marginals[i], plan.levels[i], plan.levels[i + 1]
                W = _core.product_step(
                    W, after.offset, after.box, level.row, level.parent, level.offset, level.box,
                    m.ptr, m.idx, m.lower, m.upper, m.rest, m.free, m.total, m.size, highest,
                )  # fmt: skip
            else:
                W = self._step(plan, i, W, highest)
        return every[::-1] if keep else W

    # -------------------------------------------------------------- the solvers' questions
    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """As :meth:`ddma.core.StochasticTransitions.mean`, by eq. (15) of the source."""
        V, pairs = self._values(V), self._pairs(pairs)
        out = np.zeros(pairs.size)
        for plan in self._plans(pairs) if pairs.size else ():
            out[plan.where] = self._values_of(plan, V, highest, backend)[plan.group]
        return out

    def _walk(self, plan, choose, keep=None):
        """From the first coordinate to the last: ``choose(i, row, to)`` gives a weight per
        slice for the nodes, positive where the walk goes on. Returns ``(position, state,
        weight)`` of all ends, for the pairs in ``keep`` (a mask over ``plan.where``)."""
        at = np.arange(plan.where.size) if keep is None else np.flatnonzero(keep)
        node, weight = plan.group[at], np.ones(at.size)
        for i in range(self.n_dims):
            used, of = np.unique(node, return_inverse=True)
            row, to = self._fan(plan, i, used)
            share = choose(i, row, to)
            r, k = np.nonzero(share > 0)
            ptr = np.append(0, np.cumsum(np.bincount(r, minlength=used.size)))
            of = of.reshape(-1)
            e = _gather_csr(ptr, np.arange(r.size), of)
            source = np.repeat(np.arange(at.size), np.diff(ptr)[of])
            at, node = at[source], to[r, k][e]
            weight = weight[source] * share[r, k][e]
        return plan.where[at], plan.state[node], weight

    def _collect(self, n: int, ends) -> tuple:
        """``(ptr, idx, weight)`` per position from the ends of all plans, equal states joined."""
        if not ends:
            return np.zeros(n + 1, np.int64), np.zeros(0, np.int64), np.zeros(0)
        at, state, weight = (np.concatenate(v) for v in zip(*ends))
        key, of = np.unique(at * self._n + state, return_inverse=True)
        ptr = np.append(0, np.cumsum(np.bincount(key // self._n, minlength=n)))
        return ptr, key % self._n, np.bincount(of.reshape(-1), weight, minlength=key.size)

    def extreme(self, V, highest: bool = False, pairs=None):
        """As :meth:`ddma.core.StochasticTransitions.extreme`. The rows have an entry for each
        combination of slices with a positive probability, so ask for few pairs of a large
        model at once."""
        V, pairs, ends = self._values(V), self._pairs(pairs), []
        for plan in self._plans(pairs) if pairs.size else ():
            W = self._values_of(plan, V, highest, "auto", keep=True)

            def choose(i, row, to, W=W):
                return self._exact_step(i, row, to, W[i], highest)[0]

            ends.append(self._walk(plan, choose))
        return self._collect(pairs.size, ends)

    def _exact_step(self, i: int, row, to, W, highest: bool) -> tuple:
        """``(prob, value)`` per node and slice of step ``i``: the extreme distribution, with small
        probabilities kept, and the values ``W`` of the next step."""
        m = self.marginals[i]
        lower, upper, others, total = m.dense(row)
        value = np.where(to >= 0, W[to], 0.0)
        free, lost = m.exact_free[row], m.lost_free[row]
        return _greedy_exact(value, lower, upper, others, total, free, lost, highest), value

    def excess(self, V, centre, pairs) -> np.ndarray:
        """As :meth:`ddma.core.StochasticTransitions.excess`: the nested sums of the values minus
        the centre, each rounded upwards."""
        V, pairs = self._values(V), self._pairs(pairs)
        out, near = self._rough_excess(V, centre, pairs)
        for c in np.unique(centre[near]):
            at = near[centre[near] == c]
            for plan in self._plans(pairs[at]):
                W = (V - c)[plan.state]
                for i in range(self.n_dims - 1, -1, -1):
                    size, new = self.marginals[i].size, np.empty(plan.levels[i].n_nodes)
                    step = max(1, _CHUNK // size)
                    for a in range(0, new.size, step):
                        nodes = np.arange(a, min(a + step, new.size))
                        prob, value = self._exact_step(i, *self._fan(plan, i, nodes), W, True)
                        terms = product_above(prob, value)
                        error = (size + 5) * np.finfo(float).eps * np.abs(terms).sum(axis=1)
                        new[nodes] = terms.sum(axis=1) + error
                    W = new
                out[at[plan.where]] = W[plan.group]
        return out

    def confined(self, label, pairs=None):
        """As :meth:`ddma.core.StochasticTransitions.confined`: a choice of slices can when the
        whole mass of the next coordinate can go to slices that can, and so on to the last."""
        pairs, label = self._pairs(pairs), np.asarray(label)
        if label.shape != (self._n,):
            raise ValueError(f"label must have {self._n} entries")
        label = label.astype(np.int64)
        can, ends = np.zeros(pairs.size, bool), []
        for plan in self._plans(pairs, label[pairs // self._p]) if pairs.size else ():
            good = [label[plan.state] == plan.label]
            for i in range(self.n_dims - 1, -1, -1):
                m, out = self.marginals[i], np.empty(plan.levels[i].n_nodes, bool)
                step = max(1, _CHUNK // m.size)
                for a in range(0, out.size, step):
                    nodes = np.arange(a, min(a + step, out.size))
                    row, to = self._fan(plan, i, nodes)
                    lower, upper, others, total = m.dense(row)
                    stays = (to >= 0) & good[-1][to]
                    room = _room(upper, others, total, stays)
                    out[nodes] = ~((lower > 0) & ~stays).any(axis=1) & (room >= 1 - SUM_TOLERANCE)
                good.append(out)
            good.reverse()

            def choose(i, row, to, good=good):
                m = self.marginals[i]
                lower, upper = m.dense(row)[:2]
                stays = (to >= 0) & good[i + 1][to]
                return stays * (upper > 0) * ((lower > 0) | (m.exact_free[row] > 0)[:, None])

            here = good[0][plan.group]
            can[plan.where] = here
            ends.append(self._walk(plan, choose, here))
        ptr, idx, _ = self._collect(pairs.size, ends)
        return can, np.append(0, np.cumsum(np.diff(ptr)[can])), idx

    def support(self) -> ExplicitTransitions:
        """The possible next states, written out per pair."""
        _, ptr, idx = self.confined(np.zeros(self._n, np.int64))
        count = np.zeros(self._mask.size, np.int64)
        count[self._at] = np.diff(ptr)
        return ExplicitTransitions(self._mask, np.append(0, np.cumsum(count)), idx)

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> ProductTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`."""
        at, pairs = np.asarray(at, np.int64), self._pairs(pairs)
        if at.shape != pairs.shape:
            raise ValueError("at must have one entry per pair")
        e = np.searchsorted(self._at, pairs)
        shift = np.broadcast_to(np.asarray(shift, np.int64), pairs.shape)
        return ProductTransitions(
            self._n * int(stride), n_inputs, self.marginals, at, self._rows[e],
            self._state_of, _stride=self._stride * int(stride),
            _shift=self._shift[e] * int(stride) + shift,
        )  # fmt: skip

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """The smallest intervals per next state: the products of the bounds of the slices (after
        tightening each coordinate, as a distribution sums to 1), which is what an interval
        model of the same system holds. Written out per pair."""
        n, lo, up = self._at.size, None, None
        pos, flat = np.arange(n), np.zeros(n, np.int64)
        for m, row in zip(self.marginals, self._rows.T):
            lower, upper, others, total = m.dense(np.arange(m.n_rows))
            low, listed = lower.sum(axis=1, keepdims=True), (upper * ~others).sum(axis=1)[:, None]
            them = (upper * others).sum(axis=1, keepdims=True)
            tight_up = np.minimum(upper, lower + np.maximum(1.0 - low, 0.0))
            # what a slice must take because the others cannot; rounding is no mass
            high = np.where(others, listed, listed - upper)
            high += np.minimum(np.where(others, them - upper, them), total[:, None])
            must = 1.0 - high
            must[must <= FREE_MASS_TOLERANCE] = 0.0
            tight_lo = np.clip(must, lower, tight_up)
            r, k = np.nonzero(tight_up)
            ptr = np.append(0, np.cumsum(np.bincount(r, minlength=m.n_rows)))
            here = row[pos]
            e = _gather_csr(ptr, np.arange(r.size), here)
            source = np.repeat(np.arange(pos.size), np.diff(ptr)[here])
            pos, flat = pos[source], flat[source] * m.size + k[e]
            lo = tight_lo[r, k][e] * (1.0 if lo is None else lo[source])
            up = tight_up[r, k][e] * (1.0 if up is None else up[source])
        state = self._state_of[flat]
        key, first, of = np.unique(
            pos * (self._n // self._stride) + state, return_index=True, return_inverse=True
        )
        lo, up = lo[first], up[first]
        pos, state = pos[first], state[first]
        for q in np.unique(state[np.bincount(of.reshape(-1), minlength=key.size) > 1]):
            V = (np.arange(self._n) // self._stride == q).astype(float)
            here = np.flatnonzero(state == q)
            ask = self._at[pos[here]]
            lo[here], up[here] = self.mean(V, False, ask), self.mean(V, True, ask)
        count = np.zeros(self._mask.size, np.int64)
        count[self._at] = np.bincount(pos, minlength=n)
        idx = state * self._stride + self._shift[pos]
        lo, up = np.clip(lo, 0.0, 1.0), np.clip(np.maximum(lo, up), 0.0, 1.0)
        return IntervalTransitions(
            self._p, np.append(0, np.cumsum(count)), idx, lo, up
        ), self.n_dims > 1

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        return _in_mixture([self], [[1.0, 1.0]], pair, gamma, tol)

    def _tree(self, pair: int) -> tuple:
        """The set of this pair as linear constraints on the probabilities of its slices:
        ``(parent, lower, upper, state, total)`` per node of the tree of slices, the root first. The
        mass of a node lies between ``lower`` and ``upper`` times that of its parent, and equals
        the sum over its children; ``state`` is that of an end, -1 inside. A node below which only
        one state follows is an end. The siblings with a finite ``total`` have together at most that
        many times the mass of their parent."""
        e = int(np.searchsorted(self._at, pair))
        parent, lower, upper = [np.array([-1])], [np.ones(1)], [np.ones(1)]
        common = [np.full(1, np.inf)]
        state, flat, open_, count = [], np.zeros(1, np.int64), np.zeros(1, np.int64), 1
        ends = self._state_of
        for m, row in zip(self.marginals, self._rows[e]):
            shape = ends.reshape(int(np.prod(self.sizes[: len(state)], dtype=int)), -1)[flat]
            single = (shape == shape[:, :1]).all(axis=1)
            state.append(np.where(single, shape[:, 0], -1))
            open_, flat = open_[~single], flat[~single]
            lo, up, others, total = (v[0] for v in m.dense([row]))
            k = np.flatnonzero(up > 0)
            parent.append(np.repeat(open_, k.size))
            lower.append(np.tile(lo[k], open_.size))
            upper.append(np.tile(up[k], open_.size))
            common.append(np.tile(np.where(others, total, np.inf)[k], open_.size))
            flat = (flat[:, None] * m.size + k).ravel()
            open_ = count + np.arange(flat.size)
            count += flat.size
        state.append(ends[flat])
        state = np.concatenate(state)
        state = np.where(state >= 0, state * self._stride + self._shift[e], -1)
        parent, lower, upper, common = (np.concatenate(v) for v in (parent, lower, upper, common))
        return parent, lower, upper, state, common


def _in_mixture(parts, weights, pair: int, gamma, tol: float) -> bool:
    """Whether ``gamma`` is a mixture of distributions of the ``parts`` for ``pair`` with weights
    in the given intervals, up to ``tol`` per state: a linear program with SciPy."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    row, col, val, bound, n, ends = [], [], [], 0, 0, []
    eq_row, eq_col, eq_val, n_eq, box = [], [], [], 0, []
    for part, (w_lo, w_hi) in zip(parts, weights):
        parent, lower, upper, state, total = part._tree(pair)
        k = np.arange(1, parent.size)
        for sign, limit in ((1.0, upper), (-1.0, lower)):  # child <= upper * parent, >= lower * it
            r = bound + k - 1
            row += [r, r]
            col += [n + k, n + parent[1:]]
            val += [np.full(k.size, sign), -sign * limit[1:]]
            bound += k.size
        joint = np.isfinite(total)
        if joint.any():
            of, r = np.unique(parent[joint], return_inverse=True)
            limit = np.zeros(parent.size)
            limit[parent[joint]] = total[joint]
            row += [bound + r.reshape(-1), bound + np.arange(of.size)]
            col += [n + np.flatnonzero(joint), n + of]
            val += [np.ones(int(joint.sum())), -limit[of]]
            bound += of.size
        inner = np.flatnonzero(state < 0)
        number = np.full(parent.size, -1)
        number[inner] = n_eq + np.arange(inner.size)
        eq_row += [number[inner], number[parent[1:]]]
        eq_col += [n + inner, n + k]
        eq_val += [np.ones(inner.size), -np.ones(k.size)]
        n_eq += inner.size
        box += [(w_lo, w_hi)] + [(0, 1)] * k.size
        end = np.flatnonzero(state >= 0)
        ends.append((n + end, state[end]))
        n += parent.size
    var, state = (np.concatenate(v) for v in zip(*ends))
    here, of = np.unique(state, return_inverse=True)
    if gamma[np.setdiff1d(np.arange(gamma.size), here)].max(initial=0.0) > tol:
        return False
    limit = [np.zeros(bound)]
    for sign in (1.0, -1.0):  # |sum of the ends of a state - gamma| <= the last variable
        row += [bound + of.reshape(-1), bound + np.arange(here.size)]
        col += [var, np.full(here.size, n)]
        val += [np.full(var.size, sign), -np.ones(here.size)]
        limit.append(sign * gamma[here])
        bound += here.size
    cost = np.zeros(n + 1)
    cost[-1] = 1.0
    A = coo_matrix(tuple([np.concatenate(val), tuple(map(np.concatenate, (row, col)))]))
    E = coo_matrix(
        (np.concatenate(eq_val), tuple(map(np.concatenate, (eq_row, eq_col)))), (n_eq, n + 1)
    )
    problem = (cost, A.tocsr(), np.concatenate(limit), E.tocsr() if n_eq else None)
    rest = (np.zeros(n_eq) if n_eq else None, [*box, (0, None)])
    options = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    # the program has a solution unless the weights have none; the HiGHS of SciPy 1.15 sometimes
    # stops without one, because of its presolve
    for more in ({}, {"presolve": False}):
        r = linprog(*problem, *rest, method="highs", options={**options, **more})
        if r.status == 0:
            break
    return bool(r.status == 0 and r.fun <= tol + 1e-9)


# ------------------------------------------------------------------ mixtures
class MixtureTransitions(StochasticTransitions):
    """A finite model whose distributions are mixtures :math:`\\sum_k w_k \\gamma_k` with
    :math:`\\gamma_k` in the set of model ``k`` and weights :math:`w` in intervals
    ([mathiesen2025scalable], Sec. 5.2, eq. (16)).

    - ``parts``: models with the same states, inputs and enabled pairs;
    - ``lower``, ``upper``: bounds of the weights, one per part, or (enabled pairs, parts).

    The lowest mean is the lowest over the weights of the lowest means of the parts."""

    def __init__(self, parts: Sequence[StochasticTransitions], lower, upper):
        self.parts = tuple(parts)
        if not self.parts:
            raise ValueError("a mixture needs at least one part")
        first, K = self.parts[0], len(self.parts)
        for p in self.parts[1:]:
            if (p.n_states, p.n_inputs) != (first.n_states, first.n_inputs) or not np.array_equal(
                p.enabled_mask, first.enabled_mask
            ):
                raise ValueError("the parts need the same states, inputs and enabled pairs")
        self._at = np.flatnonzero(first.enabled_mask)
        shape = (self._at.size, K)
        self._lo, self._up = (np.broadcast_to(np.asarray(v, float), shape) for v in (lower, upper))
        if not np.all((self._lo >= 0) & (self._lo <= self._up) & (self._up <= 1)):
            raise ValueError("the weights must satisfy 0 <= lower <= upper <= 1")
        low, high = self._lo.sum(axis=1), self._up.sum(axis=1)
        if np.any((low > 1 + SUM_TOLERANCE) | (high < 1 - SUM_TOLERANCE)):
            raise ValueError("no weights within the bounds sum to 1")

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self.parts[0].n_states

    @property
    def n_inputs(self) -> int:
        """:math:`|P|`."""
        return self.parts[0].n_inputs

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return self.parts[0].enabled_mask

    def _weights(self, pairs) -> tuple:
        e = np.searchsorted(self._at, pairs)
        return self._lo[e], self._up[e]

    def _exact_weights(self, pairs) -> tuple:
        """``(lower, upper, free)`` with rounding errors of the free mass set to 0."""
        lower, upper = self._weights(pairs)
        free = 1.0 - lower.sum(axis=1)
        return lower, upper, np.where(np.abs(free) <= FREE_MASS_TOLERANCE, 0.0, free)

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """As :meth:`ddma.core.StochasticTransitions.mean`."""
        pairs = self._pairs(pairs)
        if not pairs.size:
            return np.zeros(0)
        inner = np.column_stack([p.mean(V, highest, pairs, backend) for p in self.parts])
        return _weight_mean(inner, *self._weights(pairs), highest)

    def _join(self, rows, share) -> tuple:
        """Rows ``(ptr, idx, prob)`` of the parts put together, each times its weight."""
        n = rows[0][0].size - 1
        at = np.concatenate([_rows_of(r[0]) for r in rows])
        idx = np.concatenate([r[1] for r in rows])
        prob = np.concatenate([r[2] * share[_rows_of(r[0]), k] for k, r in enumerate(rows)])
        by = np.argsort(at, kind="stable")
        return np.append(0, np.cumsum(np.bincount(at, minlength=n))), idx[by], prob[by]

    def extreme(self, V, highest: bool = False, pairs=None):
        """As :meth:`ddma.core.StochasticTransitions.extreme`."""
        return self._extreme_about(V, None, highest, pairs)

    def _extreme_about(self, V, centre, highest: bool, pairs):
        V, pairs = self._values(V), self._pairs(pairs)
        centre = V[pairs // self.n_inputs] if centre is None else centre
        rows = [p.extreme(V, highest, pairs) for p in self.parts]
        # relative to the centre: near 0.5 a sum would lose what a rare move adds (F-1080)
        inner = np.column_stack(
            [
                np.bincount(at, r[2] * (V[r[1]] - centre[at]), minlength=pairs.size)
                for r, at in ((r, _rows_of(r[0])) for r in rows)
            ]
        )
        lower, upper, free = self._exact_weights(pairs)
        lower = lower / np.maximum(1.0 - np.minimum(free, 0.0), 1.0)[:, None]
        upper, free = np.maximum(upper, lower), np.maximum(free, 0.0)
        share = _greedy(inner, lower, upper, None, None, free, highest)
        return self._join(rows, share)

    def excess(self, V, centre, pairs) -> np.ndarray:
        """As :meth:`ddma.core.StochasticTransitions.excess`, from the bounds of the parts."""
        pairs = self._pairs(pairs)
        inner = np.column_stack([p.excess(V, centre, pairs) for p in self.parts])
        return _highest_excess(inner, *self._weights(pairs))

    def confined(self, label, pairs=None):
        """As :meth:`ddma.core.StochasticTransitions.confined`: all mass must be able to go to
        parts that can."""
        pairs = self._pairs(pairs)
        lower, upper, free = self._exact_weights(pairs)
        found = [p.confined(label, pairs) for p in self.parts]
        stays = np.column_stack([f[0] for f in found])
        can = ~((lower > 0) & ~stays).any(axis=1) & (
            (upper * stays).sum(axis=1) >= 1 - SUM_TOLERANCE
        )
        used = stays & (upper > 0) & ((lower > 0) | (free > 0)[:, None])
        keys = []
        for k, (mask, ptr, idx) in enumerate(found):
            at = np.flatnonzero(mask)[_rows_of(ptr)]
            keep = (can & used[:, k])[at]
            keys.append(at[keep] * self.n_states + idx[keep])
        key = np.unique(np.concatenate(keys))
        count = np.bincount(key // self.n_states, minlength=pairs.size)[can]
        return can, np.append(0, np.cumsum(count)), key % self.n_states

    def support(self) -> ExplicitTransitions:
        """The possible next states, written out per pair."""
        _, ptr, idx = self.confined(np.zeros(self.n_states, np.int64))
        count = np.zeros(self.enabled_mask.size, np.int64)
        count[self._at] = np.diff(ptr)
        return ExplicitTransitions(self.enabled_mask, np.append(0, np.cumsum(count)), idx)

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> MixtureTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`."""
        pairs = self._pairs(pairs)
        parts = [p.embedded(n_inputs, at, pairs, stride, shift) for p in self.parts]
        return MixtureTransitions(parts, *self._weights(pairs))

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """The smallest intervals per next state: of each part, then over the weights."""
        n = self.n_states
        tables = [p.to_intervals()[0].table() for p in self.parts]
        keys = [_rows_of(t[0]) * n + t[1] for t in tables]
        key = np.unique(np.concatenate(keys))
        lower, upper = np.zeros((2, key.size, len(tables)))
        for k, (mine, t) in enumerate(zip(keys, tables)):
            at = np.searchsorted(key, mine)
            lower[at, k], upper[at, k] = t[2], t[3]
        w = self._weights(key // n)
        low = np.clip(_weight_mean(lower, *w, False), 0.0, 1.0)
        high = np.clip(np.maximum(_weight_mean(upper, *w, True), low), 0.0, 1.0)
        ptr = np.append(0, np.cumsum(np.bincount(key // n, minlength=self.enabled_mask.size)))
        return IntervalTransitions(self.n_inputs, ptr, key % n, low, high), True

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        if not all(isinstance(p, ProductTransitions) for p in self.parts):
            return super()._contains(pair, gamma, tol)
        lower, upper = self._weights(np.array([pair]))
        return _in_mixture(self.parts, np.column_stack([lower[0], upper[0]]), pair, gamma, tol)


@dataclass(frozen=True, eq=False)
class MixtureSystem(_SignatureMixin):
    """A random system that takes, at every step, one of several random systems by chance
    ([mathiesen2025scalable], Sec. 5.2): with probability :math:`w_k` the next state is that of
    ``systems[k]``. The choice is independent of everything else and is not seen by the
    controller (for a mode that is seen and remembered see
    :class:`~ddma.core.JumpSystem`).

    ``weights``: the probabilities :math:`w_k`, which are known. All ``systems`` are
    :class:`~ddma.core.StochasticSystem` records with the same state and input sets, without a
    worst-case disturbance."""

    systems: tuple = ()
    weights: Any = None
    state_space: Any = field(default=None)
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = None
    disturbance: Any = field(default=None, init=False)
    measurement_noise: Any = field(default=None, init=False)
    output_map: Any = None
    name: str = "mixture_system"

    def __post_init__(self):
        systems, w = tuple(self.systems), np.array(self.weights, float).ravel()
        if not systems or w.size != len(systems):
            raise ValueError("needs systems and one weight for each")
        if np.any(~(w >= 0)) or abs(w.sum() - 1) > SUM_TOLERANCE:
            raise ValueError("the weights must be probabilities that sum to 1")
        for s in systems:
            if getattr(s, "law", None) is None or getattr(s, "n_w", 0):
                raise TypeError("each system must be a StochasticSystem without a disturbance")
            if s.measurement_noise is not None:
                raise TypeError("the controller needs the exact state: no measurement noise")
        if len({(s.n_x, s.n_u, s.time.period) for s in systems}) != 1:
            raise ValueError("the systems need equal dimensions and sampling periods")
        for name, value in (("systems", systems), ("weights", w / w.sum())):
            object.__setattr__(self, name, value)
        for name in ("state_space", "input_space", "time"):
            if getattr(self, name) is None:
                object.__setattr__(self, name, getattr(systems[0], name))
        super().__post_init__()

    @property
    def n_x(self) -> int:
        """The number of states."""
        return self.systems[0].n_x

    @property
    def n_u(self) -> int:
        """The number of inputs."""
        return self.systems[0].n_u

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports."""
        known = all(has(s, LandingProbability) for s in self.systems)
        return (StochasticDynamics, LandingProbability) if known else (StochasticDynamics,)

    def sample_step(self, rng, x, u, w=None) -> np.ndarray:
        """A random next state from one state, or one per row."""
        if w is not None:
            raise ValueError("a mixture system has no disturbance")
        every = np.stack([np.asarray(s.sample_step(rng, x, u), float) for s in self.systems])
        if every.ndim == 2:
            return every[rng.choice(len(self.systems), p=self.weights)]
        k = rng.choice(len(self.systems), size=every.shape[1], p=self.weights)
        return every[k, np.arange(every.shape[1])]

    def landing_probability(self, x, u, targets, w=None) -> np.ndarray:
        """The probability of landing in each target box, the weighted mean over the systems."""
        if w is not None:
            raise ValueError("a mixture system has no disturbance")
        return sum(
            v * s.landing_probability(x, u, targets) for v, s in zip(self.weights, self.systems)
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            **self._signature_dict(),
            "systems": [s.to_dict() for s in self.systems],
            "weights": self.weights.tolist(),
        }


# ------------------------------------------------------------------ the abstraction
def _grid_states(shape) -> np.ndarray:
    """The state of every choice of slices of a grid, the last slice of each axis being the
    outside: the cell in C order, or one state for everything outside."""
    K = int(np.prod(shape))
    out = np.full([m + 1 for m in shape], K, np.int64)
    out[tuple(slice(m) for m in shape)] = np.arange(K).reshape(shape)
    return out


def _with_outside(size: int, count, idx, lower, upper, rest=None, total=None) -> MarginalRows:
    """Rows from their entries, with one more row in which everything is possible (for the state
    outside the grid)."""
    rest = np.zeros(len(count)) if rest is None else rest
    total = None if total is None else np.append(total, 1.0)
    ptr = np.append(0, np.cumsum(np.append(count, 0)))
    return MarginalRows(size, ptr, idx, lower, upper, np.append(rest, 1.0), total)


def _slice_rows(law, edges, m, s, clip) -> tuple:
    """Bounds of the probability of each slice and of the outside of one coordinate, per row of
    shift bounds ``m`` and scale bounds ``s`` (rows, 2)."""
    lo, hi = np.append(edges[:-1], edges[0]), np.append(edges[1:], edges[-1])
    inner = hi.copy()  # slices are half-open, except the last one
    inner[:-2] = np.maximum(np.nextafter(hi[:-2], -np.inf), lo[:-2])
    reach = holds = np.ones(lo.size, bool)
    ends = [lo, hi, inner]
    if clip is not None:  # a coordinate that would leave clip stays on its end
        a, b = clip
        reach = (lo <= b) & (hi >= a)
        holds = (lo <= b) & (inner >= a)  # a slice that ends at a does not contain it
        ends = [
            np.where(lo <= a, -np.inf, lo),
            np.where(hi >= b, np.inf, hi),
            np.where(inner >= b, np.inf, inner),
        ]
    box = (m[:, :1], m[:, 1:], s[:, :1], s[:, 1:])
    low = coordinate_range(law, ends[0], ends[2], *box)[0] * holds
    high = coordinate_range(law, ends[0], ends[1], *box)[1] * reach
    low[:, -1], high[:, -1] = 1.0 - high[:, -1], 1.0 - low[:, -1]  # leaving the grid
    return np.clip(low, 0.0, 1.0), np.clip(np.maximum(low, high), 0.0, 1.0)


def _product_model(system, X, U, enabled, order, chunk) -> ProductTransitions:
    form = system._form("product_abstraction")
    if not has(system, LandingRanges):
        raise TypeError("the system must offer LandingRanges (StochasticSystem.from_nominal)")
    laws = getattr(system.law, "components", None)
    if laws is None:
        raise TypeError(
            "the noise must have independent coordinates with known laws (IndependentNoise, or "
            "GaussianNoise with a diagonal covariance)"
        )
    K, P, n = X.n_cells, U.n_cells, X.ndim
    pairs, step = np.flatnonzero(enabled), max(1, int(chunk) // (4 * n))
    keys = [np.empty((pairs.size, 4)) for _ in range(n)]
    for a in range(0, pairs.size, step):
        k = pairs[a : a + step]
        cells = (*X.cell_boxes(k // P), *U.cell_boxes(k % P))
        m = _pairs(*form.nominal_box(*cells), n, "shift")
        s = _pairs(*form.scale_bounds(*cells), n, "noise scale", sign=True)
        for i in range(n):
            for j, v in enumerate((*m, *s)):  # one row of the shift may stand for all
                keys[i][a : a + step, j] = v[:, i]
    marginals, rows = [], np.empty((pairs.size + 1, n), np.int32)
    for i, law in enumerate(laws):
        used, of = np.unique(keys[i], axis=0, return_inverse=True)
        keys[i] = None
        clip = None if form.clip_to is None else (form.clip_to.lo[i], form.clip_to.hi[i])
        size, parts = X.shape[i] + 1, []
        step = max(1, int(chunk) // size)
        for a in range(0, len(used), step):
            block = used[a : a + step]
            low, high = _slice_rows(law, X.edges[i], block[:, :2], block[:, 2:], clip)
            r, k = np.nonzero(high)
            parts.append((np.bincount(r, minlength=len(block)), k, low[r, k], high[r, k]))
        columns = [np.concatenate(v) for v in zip(*parts)] if parts else [np.zeros(0, int)] * 4
        marginals.append(_with_outside(size, *columns))
        rows[:-1, i], rows[-1, i] = of.reshape(-1), len(used)
    return ProductTransitions(
        K + 1, P, marginals, np.append(pairs, K * P), rows, _grid_states(X.shape), order
    )


def _product_guarantee(note: str):
    def guarantee(relation):
        return Guarantee(
            RelationHolds(relation),
            sources=(Citation(SOURCE, "Def. 4.1, eq. (15)"),
                     Citation("badings2025probabilistic", "Def. 7 (the relation)")),
            results=(RESULT, "R-0096", "R-0090"),
            note=note + "noise independent over time and between coordinates; not rounded outward",
        )  # fmt: skip

    return guarantee


def _checked(system, X, U, enabled) -> np.ndarray:
    if not isinstance(X, RectangularPartition):
        raise TypeError("X must be a RectangularPartition (a full grid)")
    if X.ndim != system.n_x:
        raise ValueError(f"the grid has {X.ndim} axes, the system {system.n_x} states")
    _check_inputs(U, system.input_space)
    return _enabled(enabled, X, U)


def product_abstraction(
    system, X: RectangularPartition, U, *, enabled=None, order=None, chunk: int = 4_000_000
) -> Abstraction:
    """The finite model of a random system with independent noise coordinates, with one interval
    per slice of each coordinate ([mathiesen2025scalable], Sec. 5.1; ``R-0144``).

    The arguments are those of :func:`ddma.core.interval_abstraction`, for a full grid ``X`` and a
    system whose noise law is known and has independent coordinates given the state and the input
    (:class:`~ddma.core.StochasticSystem` with :class:`~ddma.core.IndependentNoise`, or
    :class:`~ddma.core.GaussianNoise` with a diagonal covariance). ``order``: see
    :class:`ProductTransitions`. The result is used in the same way, with
    :func:`ddma.core.probability_bounds` or the solvers for formulas and automata.

    The model holds the same information as the interval model of the same grid and more: every
    distribution it allows is allowed there too. So its bounds are never worse. It is
    also smaller, and rows that several cells share are stored once: with next coordinate
    :math:`i` depending on few states, their number is small (the graph of dependencies of
    `soudjani2017dynamic`)."""
    enabled = _checked(system, X, U, enabled)
    model = _product_model(system, X, U, enabled, order, chunk)
    method = Method("ddma.methods.product_abstraction", parameters={"order": order})
    return _record(system, X, U, KIND, model, Precision(), _product_guarantee(""), method)


def mixture_abstraction(
    system: MixtureSystem, X: RectangularPartition, U, *, weights=None, enabled=None, order=None,
    chunk: int = 4_000_000,
) -> Abstraction:  # fmt: skip
    """The finite model of a :class:`MixtureSystem`: one :class:`ProductTransitions` per system
    and the weights ([mathiesen2025scalable], Sec. 5.2 and Thm. 6.3).

    ``weights``: bounds ``(lower, upper)`` when the weights are known only up to intervals, which
    must contain those of ``system``; they may then change from step to step."""
    if not isinstance(system, MixtureSystem):
        raise TypeError("needs a MixtureSystem")
    enabled = _checked(system, X, U, enabled)
    lower, upper = (system.weights, system.weights) if weights is None else weights
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    w = system.weights  # stored with the sum 1, so they can differ from those given by rounding
    if np.any(lower > w + SUM_TOLERANCE) or np.any(upper < w - SUM_TOLERANCE):
        raise ValueError("the bounds must contain the weights of the system")
    if np.any(lower < -SUM_TOLERANCE) or np.any(upper > 1 + SUM_TOLERANCE):
        raise ValueError("the bounds of the weights must lie in [0, 1]")
    lower, upper = np.clip(np.minimum(lower, w), 0, 1), np.clip(np.maximum(upper, w), 0, 1)
    parts = [_product_model(s, X, U, enabled, order, chunk) for s in system.systems]
    model = MixtureTransitions(parts, lower, upper)
    method = Method("ddma.methods.mixture_abstraction", parameters={"order": order})
    note = "the choice of the system is independent of the state and the noise; "
    return _record(system, X, U, KIND, model, Precision(), _product_guarantee(note), method)
