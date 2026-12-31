"""Finite models of a linear system whose random noise is known only from samples (Badings,
Romao, Abate, Parker, Poonawala, Stoelinga and Jansen 2023, [badings2023robust]).

The system is :math:`x^+ = A x + B u + q + \\varsigma` with an unknown noise law. The idea of
the source: choose a finite set of *target points* :math:`d_a`, and let the abstract input
:math:`a` mean "steer the noise-free successor exactly to :math:`d_a`". The controller then
applies

.. math:: u = B^+ (d_a - q - A x), \\qquad\\text{so that}\\qquad x^+ = d_a + \\varsigma

(eq. (8)), and the law of the next state depends on the input only, not on the state. One row of
probabilities per target point is enough for all cells, and each noise sample :math:`\\varsigma_j`
gives one observed landing :math:`d_a + \\varsigma_j` for every target point at once. The input is
enabled in a cell when :math:`u \\in U` for every state of the cell (Sec. 3.1).

- :func:`group_steps`: several steps as one, for systems with fewer inputs than states (eq. (7));
- :func:`target_point_abstraction`: the finite model, with the relation that carries its bounds
  over to the system; use it with :func:`ddma.core.probability_bounds`;
- :class:`SharedRowTransitions`: the form of the model, one row per target point;
- :func:`landing_interval`: the interval of the source (Thm. 1), or that of Clopper and Pearson.

**Where ddma departs from the source** (theory page ``R-0101``, with proofs and examples):

1. *Cells without samples.* The source gives a cell that no sample reached the probability 0
   (before Thm. 2), and its code does the same. Nothing in Thm. 1 allows it: the cell keeps the
   upper bound for zero landings, for example 0.19 for 25 samples at :math:`\\beta = 0.01`. With 0
   instead, the probability that some interval is wrong is not bounded by the stated
   :math:`\\alpha`, and the lower number can exceed the true probability of the controller
   found. Here the bound is kept (``unseen="bounded"``). ``unseen="zero"`` rebuilds the source's
   model for comparison; its relation has confidence 0. On large grids the kept bounds add up;
   ``pilot`` wins this back with a rule from a later paper of the same group.
2. *Interval.* The interval of Thm. 1 is that of Clopper and Pearson at :math:`\\beta / N`
   in place of :math:`\\beta`. Clopper and Pearson's holds at :math:`\\beta` already, since a cell
   is fixed before the samples are drawn; it is the default.
3. *Confidence.* The confidence is reported for the whole model: :math:`1 - \\beta M` for
   :math:`M` different intervals (Thm. 2, Cor. 3), and 0 when that is negative, as it is in most
   experiments of the source.

The source's Algorithm 1 draws more samples until a threshold is met. Each round is a new model,
so its failure probabilities add up over the rounds (``R-0101``, item 6): give round :math:`i` its
own share of ``alpha``. Its Sec. 5.3 (states merged by value) is not implemented.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import fsum

import numpy as np

from ..core.capability import has
from ..core.finite_model.finite import ExplicitTransitions
from ..core.finite_model.finite_stochastic import (
    FREE_MASS_TOLERANCE,
    SUM_TOLERANCE,
    IntervalTransitions,
    StochasticTransitions,
)
from ..core.finite_model.random_abstraction import KIND, CellOrOutside, FiniteStochasticSystem
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box, FiniteSet, IndexSet
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..core.relation.relations import Equal, Precision, Relation
from ..core.system.noise import (
    BoxProbability,
    BoxProbabilityRange,
    GaussianNoise,
    SampledNoise,
    clopper_pearson,
)
from ..core.system.statespace import LinearSystem
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import identity_output, with_output

__all__ = [
    "SharedRowTransitions",
    "TargetPointInputs",
    "group_steps",
    "landing_interval",
    "target_point_abstraction",
]

BADINGS = "badings2023robust"
RESULT = "R-0101"

#: a probability of a known law below this goes to the common bound of a row
_SMALL = 1e-12
#: width of the band around a cell boundary, in cell widths, that counts for both sides
_BAND = 1e-9


# ------------------------------------------------------------------ the form of the model
class SharedRowTransitions(StochasticTransitions):
    """Lower and upper bounds on the probability of each next state, where many pairs share a
    row and most next states of a row have the same bounds.

    - Row ``r`` gives state ``idx[e]`` the bounds ``lower[e]``, ``upper[e]`` for
      ``e = ptr[r], ..., ptr[r + 1] - 1`` (states increasing).
    - The other states have the lower bound 0. With ``joint=False`` *each* of them has the
      probability at most ``rest[r]``; with ``joint=True`` *all of them together* have.
    - Input ``p`` of state ``q`` uses the row ``row[first[q] + p]``, for
      ``p < first[q + 1] - first[q]``; larger ``p`` are disabled.

    With ``joint=False`` it is the interval model of :class:`~ddma.core.IntervalTransitions`
    (:meth:`to_intervals`), with ``joint=True`` an interval model with one block of states that
    has a bound of its own (a "two-layer" interval model in Badings et al. 2026,
    arXiv 2611.25654, Sec. 3.1). It is stored once per row: 380 target points instead of 1511
    pairs in the smallest example of [badings2023robust], 25,515 instead of 1.2 million in its
    drone example."""

    def __init__(self, n_states: int, ptr, idx, lower, upper, rest, first, row, joint=False):
        self._n, self.joint = int(n_states), bool(joint)
        self._ptr, self._idx = np.asarray(ptr, np.int64), np.asarray(idx, np.int64)
        self._lower, self._upper = np.asarray(lower, float), np.asarray(upper, float)
        self._rest = np.asarray(rest, float)
        self._first, self._row = np.asarray(first, np.int64), np.asarray(row, np.int64)
        rows = self._rest.size
        for name, p, size, end in (
            ("ptr", self._ptr, rows + 1, self._idx.size),
            ("first", self._first, self._n + 1, self._row.size),
        ):
            if p.shape != (size,) or p[0] != 0 or p[-1] != end or np.any(np.diff(p) < 0):
                raise ValueError(f"{name} must rise from 0 to {end} in {size} entries")
        if self._lower.shape != self._idx.shape or self._upper.shape != self._idx.shape:
            raise ValueError("idx, lower and upper must have the same length")
        of = np.repeat(np.arange(rows), np.diff(self._ptr))
        if self._idx.size and (
            self._idx.min() < 0
            or self._idx.max() >= self._n
            or np.any(np.diff(of * self._n + self._idx) <= 0)
        ):
            raise ValueError("idx must hold state numbers, increasing within a row")
        if self._row.size and (self._row.min() < 0 or self._row.max() >= rows):
            raise ValueError("row holds a number that is not a row")
        if not (
            np.all((self._lower >= 0) & (self._lower <= self._upper) & (self._upper <= 1))
            and np.all((self._rest >= 0) & (self._rest <= 1))
        ):
            raise ValueError("bounds must satisfy 0 <= lower <= upper <= 1 and 0 <= rest <= 1")
        others = self._n - np.diff(self._ptr)
        low = np.bincount(of, self._lower, rows)
        if self.joint:
            others = np.minimum(others, 1)  # one bound for all of them
        high = np.bincount(of, self._upper, rows) + others * self._rest
        bad = (low > 1 + SUM_TOLERANCE) | (high < 1 - SUM_TOLERANCE)
        if bad.any():
            r = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"row {r} admits no distribution: the lower bounds sum to {low[r]:.12g}, the "
                f"upper bounds to {high[r]:.12g}"
            )
        self._spare = 1.0 - low  # the mass the adversary distributes
        self._free = None

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._n

    @property
    def n_inputs(self) -> int:
        """The largest number of enabled inputs of a state."""
        return max(int(np.diff(self._first).max(initial=0)), 1)

    @property
    def n_rows(self) -> int:
        """The number of stored rows."""
        return self._rest.size

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, |P|) bool."""
        return np.arange(self.n_inputs) < np.diff(self._first)[:, None]

    @property
    def input_rows(self) -> np.ndarray:
        """The row of every enabled pair, state by state."""
        return self._row

    def table(self) -> tuple:
        """``(ptr, idx, lower, upper, rest)`` of the rows."""
        return self._ptr, self._idx, self._lower, self._upper, self._rest

    def rows_of(self, pairs) -> np.ndarray:
        """The row of each pair number ``q * n_inputs + p`` (which must be enabled)."""
        q, p = np.divmod(np.asarray(pairs, np.int64), self.n_inputs)
        return self._row[self._first[q] + p]

    def row_bounds(self, r: int) -> tuple:
        """``(lower, upper)`` (|Q|,) of row ``r``, state by state."""
        at = slice(self._ptr[r], self._ptr[r + 1])
        lower, upper = np.zeros(self._n), np.full(self._n, self._rest[r])
        lower[self._idx[at]], upper[self._idx[at]] = self._lower[at], self._upper[at]
        return lower, upper

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """As :meth:`ddma.core.IntervalTransitions.mean`, once per row. In the order of ``V`` the
        states without an entry form runs between the entries of the row, each state taking up to
        ``rest``; their sums come from one running sum of the sorted ``V``. With ``joint=True``
        the mass of the other states all goes to the best of them. ``backend`` has no effect:
        there is only a NumPy version."""
        V, rows = self._values(V), self.rows_of(self._pairs(pairs))
        if not rows.size:
            return np.zeros(0)
        used, back = np.unique(rows, return_inverse=True)
        return self._row_means(V, highest, used)[back]

    def _row_means(self, V, highest: bool, rows) -> np.ndarray:
        n = self._n
        order = np.argsort(-V if highest else V, kind="stable")
        rank = np.empty(n, np.int64)
        rank[order] = np.arange(n)
        v = V[order]
        before = np.concatenate([[0.0], np.cumsum(v)])  # before[k]: sum of the k best values
        rest, spare = self._rest[rows], self._spare[rows]
        size = np.diff(self._ptr)[rows]
        extra = 1 + self.joint
        # the entries of each row, best first, and one more that stands for the end of the list:
        # mass that finds no room by rounding is counted against the side asked for
        ptr = np.concatenate([[0], np.cumsum(size + extra)])
        of = np.repeat(np.arange(rows.size), size + extra)
        place = np.arange(of.size) - ptr[of]
        real = place < size[of]
        e = (place + self._ptr[rows][of])[real]
        k = np.full(of.size, n, np.int64)
        gap, value, low = np.full(of.size, np.inf), np.full(of.size, v[0]), np.zeros(of.size)
        k[real] = rank[self._idx[e]]
        gap[real] = self._upper[e] - self._lower[e]
        value[real] = V[self._idx[e]]
        low[real] = self._lower[e]
        if self.joint:
            # the other states act as one entry at the best of them: the first rank that no
            # entry has
            ranks = np.sort(of * (n + 1) + k) - of * (n + 1)
            free = np.where(ranks > place, place, n)
            best = np.minimum.reduceat(free, ptr[:-1])
            at = ptr[1:] - 2
            k[at], value[at] = best, v[np.minimum(best, n - 1)]
            gap[at] = np.where(best < n, rest, 0.0)
            rest = np.zeros(rows.size)
        out = np.bincount(of, low * value, rows.size)
        # (row, rank) packed in one number sorts faster than two keys
        by = np.argsort(of * (n + 1) + k, kind="stable")
        k, gap, value = k[by], gap[by], value[by]
        over = spare < 0  # by rounding: taken back from the best values
        out[over] += spare[over] * v[-1]
        spare = np.maximum(spare, 0.0)

        def running(a):
            """Sum over the earlier entries of the same row."""
            s = np.concatenate([[0.0], np.cumsum(a)])[:-1]
            return s - s[ptr[:-1]][of]

        finite = np.where(np.isinf(gap), 0.0, gap)
        # room and value of everything better than entry j
        room = running(finite) + rest[of] * (k - place)
        worth = running(finite * value) + rest[of] * (before[k] - running(value))
        full = room + gap >= spare[of]
        j = np.minimum.reduceat(np.where(full, np.arange(of.size), of.size), ptr[:-1])
        left = spare - room[j]
        # the last mass lands on entry j itself ...
        on_entry = worth[j] + left * value[j]
        # ... or already in the run of states before it: -left is the room not needed there
        many = np.divide(-left, rest, out=np.zeros(rows.size), where=(left < 0) & (rest > 0))
        whole = np.minimum(np.floor(many).astype(np.int64), k[j])
        part = many - whole
        kj = k[j]
        last = v[np.maximum(kj - whole - 1, 0)]
        in_run = worth[j] - rest * (before[kj] - before[kj - whole]) - rest * part * last
        return out + np.where(left >= 0, on_entry, in_run)

    def _block_rows(self, pairs, V=None, highest: bool = False) -> tuple:
        """``(ptr, state, lower, upper)`` per pair: the entries of its row and one more for the
        block of the other states, at the best of them for ``V`` (state -1 when there is none)."""
        rest = self._rest[self.rows_of(pairs)]
        if not self.joint and np.any((rest > 0) & (rest < 1)):  # 1 each is 1 for all of them
            raise NotImplementedError(
                "without a time limit, a bound for each state without an entry is not supported: "
                "use pilot samples (one bound for all of them), or to_intervals() for small models"
            )
        used, back = np.unique(self.rows_of(pairs), return_inverse=True)
        size = np.diff(self._ptr)[used]
        ptr = np.append(0, np.cumsum(size + 1))
        of = np.repeat(np.arange(used.size), size)
        at = np.arange(of.size) + of  # one free place after each row
        e = np.arange(of.size) - (ptr[:-1] - np.arange(used.size))[of] + self._ptr[used][of]
        state, lower, upper = np.full(ptr[-1], -1, np.int64), *np.zeros((2, ptr[-1]))
        state[at], lower[at], upper[at] = self._idx[e], self._lower[e], self._upper[e]
        last, any_left = ptr[1:] - 1, size < self._n
        if V is not None:  # the first rank that no entry has
            order = np.argsort(-V if highest else V, kind="stable")
            rank = np.empty(self._n, np.int64)
            rank[order] = np.arange(self._n)
            ranks = np.sort(of * self._n + rank[self._idx[e]]) - of * self._n
            place = np.arange(of.size) - (ptr[:-1] - np.arange(used.size))[of]
            best = size.copy()
            gap = np.flatnonzero(ranks > place)
            np.minimum.at(best, of[gap], place[gap])
            state[last[any_left]] = order[best[any_left]]
        upper[last] = np.where(any_left, self._rest[used], 0.0)
        # one copy per pair
        n = np.diff(ptr)[back]
        out = np.append(0, np.cumsum(n))
        e = np.arange(out[-1]) - np.repeat(out[:-1] - ptr[:-1][back], n)
        return out, state[e], lower[e], upper[e]

    def _free_mass(self, rows) -> np.ndarray:
        """As in :class:`~ddma.core.IntervalTransitions`: 1 minus the sum of the lower bounds of
        each row, where up to 2e-15 counts as 0."""
        out = np.array([-fsum([-1.0, *self._lower[self._ptr[r] : self._ptr[r + 1]]]) for r in rows])
        out[np.abs(out) <= FREE_MASS_TOLERANCE] = 0.0
        return out

    def _left(self, pairs) -> np.ndarray:
        if self._free is None:
            self._free = self._free_mass(range(self.n_rows))
        return self._free[self.rows_of(pairs)]

    def extreme(self, V, highest: bool = False, pairs=None):
        """See :meth:`ddma.core.StochasticTransitions.extreme`: as for
        :class:`~ddma.core.IntervalTransitions`, where the block of the states without an entry
        gives its mass to the best of them. For ``joint=True``, or where ``rest`` is 0."""
        V, pairs = self._values(V), self._pairs(pairs)
        ptr, state, lower, upper = self._block_rows(pairs, V, highest)
        if not pairs.size:
            return ptr, state, lower
        row = np.repeat(np.arange(pairs.size), np.diff(ptr))
        state = np.where(state < 0, state[ptr[:-1]][row], state)  # an empty block has the bound 0
        value = -V[state] if highest else V[state]
        by = np.lexsort((state, value, row))  # rows best first
        state, prob, gap = state[by], lower[by], (upper - lower)[by]
        left, size = self._left(pairs).copy(), np.diff(ptr)
        prob = prob / np.maximum(1.0 - np.minimum(left, 0), 1.0)[row]
        # as in IntervalTransitions: the j-th best entry of every row, so that the rounding
        # error depends on the length of a row only, not on the size of the model
        r = np.flatnonzero(left > 0)
        for j in range(int(size.max())):
            r = r[(size[r] > j) & (left[r] > 0)]
            if not r.size:
                break
            take = np.minimum(gap[ptr[r] + j], left[r])
            prob[ptr[r] + j] += take
            left[r] -= take
        # upper bounds that miss 1 by rounding: against the side asked for
        prob[ptr[:-1]] += np.maximum(left, 0)
        return ptr, state, prob

    def confined(self, label, pairs=None):
        """See :meth:`ddma.core.StochasticTransitions.confined`. The states without an entry are
        listed one by one where they can be reached, so the list can have as many entries as the
        written-out model (refused above ``2e8``). For ``joint=True``, or where ``rest`` is 0."""
        pairs, label = self._pairs(pairs), np.asarray(label)
        if label.shape != (self._n,):
            raise ValueError(f"label must have {self._n} entries")
        return self._confined_to(label, label[pairs // self.n_inputs], pairs)

    def _confined_to(self, label, want, pairs):
        ptr, state, lower, upper = self._block_rows(pairs)
        n = self._n
        row = np.repeat(np.arange(pairs.size), np.diff(ptr))
        entry = state >= 0
        r, s, lo, up = row[entry], state[entry], lower[entry], upper[entry]
        own = want
        stays = label[s] == own[r]
        names, code = np.unique(label, return_inverse=True)
        at = np.minimum(np.searchsorted(names, own), names.size - 1)
        total = np.where(names[at] == own, np.bincount(code)[at], 0)  # states with the label
        others = total - np.bincount(r[stays], minlength=pairs.size)
        rest = np.where(others > 0, upper[ptr[1:] - 1], 0.0)
        must_leave = np.bincount(r[~stays & (lo > 0)], minlength=pairs.size)
        room = np.bincount(r, up * stays, pairs.size) + rest
        can = (must_leave == 0) & (room >= 1 - SUM_TOLERANCE)
        some = self._left(pairs) > 0
        on = stays & (up > 0) & ((lo > 0) | some[r]) & can[r]
        block = np.flatnonzero(can & some & (rest > 0))
        if not block.size:
            key = r[on] * n + s[on]
        else:  # all states of the label except the entries, plus the entries that are reached
            if total[block].sum() > _MOST_LISTED:
                raise ValueError(
                    f"without a time limit this model needs a list of {total[block].sum():.3g} "
                    "moves, because any state may be reached: use a coarser grid or a time limit"
                )
            is_block = np.zeros(pairs.size, bool)
            is_block[block] = True
            at = is_block[r]
            keys = [r[on & ~at] * n + s[on & ~at]]
            r, s, on = r[at], s[at], on[at]  # sorted by r
            parts = min(block.size, block.size * n // _AT_ONCE + 1)
            for some in np.array_split(block, parts):
                hit = label[None] == own[some, None]
                part = slice(*np.searchsorted(r, [some[0], some[-1] + 1]))
                hit[np.searchsorted(some, r[part]), s[part]] = on[part]
                i, t = np.nonzero(hit)
                keys.append(some[i] * n + t)
            key = np.sort(np.concatenate(keys))
        count = np.bincount(key // n, minlength=pairs.size)[can]
        return can, np.append(0, np.cumsum(count)), key % n

    def support(self) -> ExplicitTransitions:
        """Every state with a positive upper bound that the other lower bounds leave room for.
        Written out per pair: for small models only."""
        model = self.to_intervals()[0]
        return model.support()

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """One row per pair; looser with ``joint=True``, whose bound on the sum is lost. For small
        models only: with a positive ``rest`` every pair lists every state. Goals without a time
        limit (``horizon=None``) need this form when each state without an entry has a bound of
        its own."""
        P, enabled = self.n_inputs, self.enabled_mask
        lower, upper = np.zeros((2, self._n * P, self._n))
        for pair in np.flatnonzero(enabled):
            lower[pair], upper[pair] = self.row_bounds(self.rows_of(pair))
        shape = (self._n, P, self._n)
        model = IntervalTransitions.from_dense(lower.reshape(shape), upper.reshape(shape))
        return model, self.joint

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        r = int(self.rows_of(pair))
        lower, upper = self.row_bounds(r)
        others = np.delete(gamma, self._idx[self._ptr[r] : self._ptr[r + 1]])
        if self.joint and others.sum() > self._rest[r] + tol:
            return False
        return bool(np.all((gamma >= lower - tol) & (gamma <= upper + tol)))

    def n_transitions(self) -> int:
        """The entries counted once per pair: the number of transitions the source reports, when
        ``rest`` is 0. The all-distributions row of the outside state has no entries."""
        return int(np.diff(self._ptr)[self._row].sum())


# ------------------------------------------------------------------ the interface
#: longest list of single moves that :meth:`SharedRowTransitions.confined` makes
_MOST_LISTED = 200_000_000
#: how many pairs of a move and a state it looks at together
_AT_ONCE = 50_000_000


@dataclass(frozen=True, eq=False)
class TargetPointInputs:
    """The input that answers the ``p``-th enabled target point :math:`d` of cell ``q`` at the
    state :math:`x`: :math:`u = B^+ (d - q_0 - A x)` ([badings2023robust], eq. (8)). In the
    outside state of :class:`~ddma.core.CellOrOutside` every input answers."""

    A: np.ndarray
    B_inverse: np.ndarray
    c: np.ndarray
    targets: np.ndarray
    first: np.ndarray
    row: np.ndarray
    input_set: Box
    name: str = field(default="target_point_inputs", init=False)

    def target(self, q: int, p: int) -> np.ndarray:
        """The target point of input ``p`` in cell ``q``."""
        if not 0 <= p < self.first[q + 1] - self.first[q]:
            raise ValueError(f"input {p} is not enabled in cell {q}")
        return self.targets[self.row[self.first[q] + p]]

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one input as a :class:`~ddma.core.FiniteSet` (outside the grid: all inputs)."""
        q = int(x_a)
        if q == self.first.size - 2:
            return self.input_set
        d = self.target(q, int(u_a))
        return FiniteSet((self.B_inverse @ (d - self.c - self.A @ np.ravel(x_c)))[None])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_targets": int(len(self.targets))}


# ------------------------------------------------------------------ intervals
def landing_interval(k, n: int, beta: float, method: str = "clopper_pearson") -> tuple:
    """Interval for the probability of landing in a fixed cell, from ``k`` of ``n`` samples that
    landed there; it contains the probability with confidence at least :math:`1 - \\beta`.

    ``method="scenario"`` is Thm. 1 of [badings2023robust]: the lower bound solves
    :math:`\\beta / (2 n) = \\sum_{i=0}^{n-k} \\binom{n}{i} (1 - p)^i p^{n-i}` (0 for
    :math:`k = 0`) and the upper bound :math:`\\beta / (2 n) = 1 - \\sum_{i=0}^{n-k-1} \\binom ni
    (1 - p)^i p^{n-i}` (1 for :math:`k = n`), eqs. (19) and (20). These are the equations of
    :func:`~ddma.core.clopper_pearson` with :math:`\\beta / n` in place of :math:`\\beta`
    [elementary; ``R-0101``, item 2], so the default, ``method="clopper_pearson"``, is never
    wider."""
    if method not in ("clopper_pearson", "scenario"):
        raise ValueError("method must be 'clopper_pearson' or 'scenario'")
    if not 0 < beta < 1:
        raise ValueError("beta must lie strictly between 0 and 1")
    return clopper_pearson(k, n, beta / n if method == "scenario" else beta)


# ------------------------------------------------------------------ several steps as one
def _linear(system) -> LinearSystem:
    """The noise-free part, or an error that says what is not supported."""
    form = getattr(system, "noise_form", None)
    nominal = getattr(getattr(form, "nominal", None), "__self__", None)
    if not isinstance(system, StochasticSystem) or not isinstance(nominal, LinearSystem):
        raise TypeError(
            "needs a random linear system: StochasticSystem.from_nominal(LinearSystem(...), noise)"
        )
    if form.scale is not None or form.clip_to is not None:
        raise TypeError("needs noise that is added to the state as it is (no scale, no clip_to)")
    if nominal.n_w:
        raise TypeError("a worst-case disturbance beside the noise is not covered by the source")
    if not isinstance(system.input_space, Box):
        raise TypeError("the input set must be a Box")
    if system.measurement_noise is not None:
        raise TypeError("the controller needs the exact state: measurement noise is not covered")
    return nominal


def group_steps(system: StochasticSystem, steps: int) -> StochasticSystem:
    """``steps`` steps of :math:`x^+ = A x + B u + q + \\varsigma` as one
    ([badings2023robust], eq. (7)), so that a system with fewer inputs than states can be steered
    to any point:

    .. math:: x_{t + g} = A^g x_t + [A^{g-1} B, \\dots, B] (u_t, \\dots, u_{t+g-1})
              + \\sum_i A^{g-1-i} (q + \\varsigma_{t+i}).

    Gaussian noise without a cut-off gives Gaussian noise with the summed covariance. Noise known
    from samples is grouped in disjoint blocks of ``steps`` samples (:math:`N` samples give
    :math:`\\lfloor N / g \\rfloor`), so the grouped samples are independent.

    The states in between are not part of the grouped system: goals and sets to avoid are
    checked only at every ``steps``-th step, and bounds for the grouped system say nothing about
    the steps between."""
    nominal, g = _linear(system), int(steps)
    if g != steps or g < 1:
        raise ValueError("steps must be a positive integer")
    A, B, U = nominal.A, nominal.B, system.input_space
    period = system.time.period
    if system.output_map is not identity_output:
        raise TypeError("a system with an output map cannot be grouped")
    powers = [np.linalg.matrix_power(A, g - 1 - i) for i in range(g)]
    law = system.law
    if isinstance(law, SampledNoise):
        s = law.samples
        blocks = s[: len(s) // g * g].reshape(-1, g, s.shape[1])
        if not len(blocks):
            raise ValueError("fewer samples than steps")
        noise = SampledNoise(sum(blocks[:, i] @ P.T for i, P in enumerate(powers)))
    elif isinstance(law, GaussianNoise) and law.cut_off is None:
        noise = GaussianNoise(
            sum(P @ law.mean for P in powers), sum(P @ law.cov @ P.T for P in powers)
        )
    else:
        raise TypeError("needs noise samples, or Gaussian noise without a cut-off")
    grouped = LinearSystem(
        np.linalg.matrix_power(A, g),
        np.hstack([P @ B for P in powers]),
        system.state_space,
        Box(np.tile(U.lo, g), np.tile(U.hi, g)),
        c=sum(P @ nominal.c for P in powers),
        initial=system.initial,
        time=system.time if period is None else replace(system.time, period=g * period),
        name=f"{system.name or 'linear'}, {g} steps",
        state_names=system.state_names,
    )
    return StochasticSystem.from_nominal(grouped, noise)


# ------------------------------------------------------------------ the abstraction
def _enabled_targets(X, targets, A, F, c, B_inv, U, chunk: int):
    """``(first, row)``: the target points that can be hit from every state of each cell."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    middle, half = (0.5 * (lo + hi)) @ F.T, (0.5 * (hi - lo)) @ np.abs(F).T
    # u = B^+ (d - c) - F x is affine in x: its range over a box is exact per coordinate
    goal = (targets - c) @ B_inv.T
    low, high = U.lo + middle + half, U.hi + middle - half
    # per cell, list only the targets that pass the most selective coordinate
    order = np.argsort(goal, axis=0, kind="stable")
    ranked = np.take_along_axis(goal, order, axis=0)
    axes = range(goal.shape[1])
    first = np.stack([np.searchsorted(ranked[:, i], low[:, i], "left") for i in axes], 1)
    size = np.stack([np.searchsorted(ranked[:, i], high[:, i], "right") for i in axes], 1) - first
    size = np.maximum(size, 0)
    best = size.argmin(axis=1)
    cells = np.arange(X.n_cells)
    first, size = first[cells, best], size[cells, best]
    count, row = np.zeros(X.n_cells, np.int64), []
    parts = np.searchsorted(np.cumsum(size), np.arange(chunk, size.sum() + chunk, chunk)) + 1
    for part in np.split(cells, np.unique(parts[parts < X.n_cells])):
        q = np.repeat(part, size[part])
        place = np.arange(q.size) - np.repeat(np.cumsum(size[part]) - size[part], size[part])
        a = order[first[q] + place, best[q]]
        for i in axes:
            ok = (goal[a, i] >= low[q, i]) & (goal[a, i] <= high[q, i])
            q, a = q[ok], a[ok]
        by = np.argsort(q * len(targets) + a)
        count[part] = np.bincount(q - part[0], minlength=part.size) if part.size else 0
        row.append(a[by])
    return np.concatenate([[0], np.cumsum(count)]), np.concatenate(row)


def _rounding(X, targets, A, B, B_inv, c, samples) -> np.ndarray:
    """A bound per coordinate on how far the computed successor is from target plus noise."""
    x = np.maximum(np.abs(X.lo), np.abs(X.hi))
    d = np.abs(targets).max(axis=0) + np.abs(c) + np.abs(A) @ x
    size = np.abs(B) @ _input_terms(X, targets, A, B_inv, c) + d
    size += 0.0 if samples is None else np.abs(samples).max(axis=0)
    # the computed inverse is off by more when the columns of B have very different sizes
    inverse = 2 * np.abs(B @ B_inv - np.eye(len(B))) @ d
    # inputs below the smallest normal number lose digits
    smallest = np.nextafter(0.0, 1.0) * (len(B) + 1) * np.abs(B).sum(axis=1)
    return 8 * (sum(B.shape) + 3) * np.finfo(float).eps * size + inverse + smallest


def _input_terms(X, targets, A, B_inv, c) -> np.ndarray:
    """A bound per input on the sizes of the numbers added up in ``B_inv @ (d - c - A x)``."""
    x = np.maximum(np.abs(X.lo), np.abs(X.hi))
    return np.abs(B_inv) @ (np.abs(targets).max(axis=0) + np.abs(c) + np.abs(A) @ x)


def _between(first, last) -> np.ndarray:
    """All index vectors from ``first`` to ``last``, both included."""
    grid = np.meshgrid(*map(np.arange, first, last + 1), indexing="ij")
    return np.stack([m.ravel() for m in grid], axis=1)


def _uniform_offsets(X, targets, samples, band):
    """When every target point is the centre of a cell and all cells have the same size, the
    samples only matter through how many cells they move a point: ``(subscripts of the targets,
    offsets, sure counts, possible counts, unclear)``. ``unclear`` lists the samples that lie on a
    boundary up to ``band``, as ``(first offset, last offset, count)``. None when it is
    otherwise."""
    width = np.array([(e[-1] - e[0]) / (e.size - 1) for e in X.edges])
    # Small differences of the widths could add up over many cells, so the edges are checked too;
    # the widths show edges that are rounded too coarsely for the size of the cells
    even = all(
        np.allclose(np.diff(e), w, rtol=1e-10, atol=0)
        and np.allclose(e, e[0] + w * np.arange(e.size), rtol=0, atol=1e-10 * w)
        for e, w in zip(X.edges, width)
    )
    if not even or not np.all(X.contains(targets)):
        return None
    at = X.locate(targets)
    if not np.allclose(X.cell_centers(at), targets, rtol=0, atol=1e-10 * width.min()):
        return None
    # an offset beyond the grid in one coordinate leaves it from every cell
    limit = np.asarray(X.shape)
    first = np.clip(np.floor((samples - band) / width + 0.5), -limit, limit).astype(np.int64)
    last = np.clip(np.floor((samples + band) / width + 0.5), -limit, limit).astype(np.int64)
    one = np.all(first == last, axis=1)
    offsets, sure = np.unique(first[one], axis=0, return_counts=True)
    found = {tuple(o): [n, n] for o, n in zip(offsets.tolist(), sure.tolist())}
    boxes, times = np.unique(np.hstack([first, last])[~one], axis=0, return_counts=True)
    unclear = [(b[: X.ndim], b[X.ndim :], int(m)) for b, m in zip(boxes, times)]
    for a, b, m in unclear:
        for o in _between(a, b).tolist():
            found.setdefault(tuple(o), [0, 0])[1] += m
    offsets = np.array(sorted(found), np.int64).reshape(-1, X.ndim)
    counts = np.array([found[tuple(o)] for o in offsets.tolist()], np.int64)
    return at, offsets, counts[:, 0], counts[:, 1], unclear


def _reached(X, x, band):
    """For points ``x`` (one per sample): the counts per cell and, last, outside, ``(sure,
    possible)``, when each point may be off by ``band``."""
    K, lo, hi = X.n_cells, x - band, x + band
    in_sure = np.all((lo >= X.lo) & (hi <= X.hi), axis=1)
    in_may = np.all((hi >= X.lo) & (lo <= X.hi), axis=1)
    first, last = X.box_to_cells(np.clip(lo, X.lo, X.hi), np.clip(hi, X.lo, X.hi))
    one = in_sure & np.all(first == last, axis=1)
    sure = np.bincount(np.ravel_multi_index(tuple(first[one].T), X.shape), minlength=K + 1)
    possible = sure.copy()
    for j in np.flatnonzero(in_may & ~one):
        possible[np.ravel_multi_index(tuple(_between(first[j], last[j]).T), X.shape)] += 1
    sure[K], possible[K] = np.sum(~in_may), np.sum(~in_sure)
    return sure, possible


@dataclass
class _Counts:
    """Landings of the samples: ``target``, ``state``, ``sure``, ``possible`` per entry (the
    outside state always has one); ``other`` per target: how many samples may have landed in
    a cell without an entry; ``intervals``: how many different intervals these counts need."""

    target: np.ndarray
    state: np.ndarray
    sure: np.ndarray
    possible: np.ndarray
    other: np.ndarray
    intervals: int


def _count_landings(X, targets, samples, band, chunk: int, pilot=None) -> _Counts:
    """``sure`` counts the samples that land in a state wherever the computed point is moved
    within ``band``, ``possible`` those that may. The entries are the cells that some sample
    possibly reached or, given ``pilot``, those that some pilot sample possibly reached."""
    K, k, n = X.n_cells, len(targets), len(samples)
    lattice = _uniform_offsets(X, targets, samples, band)
    blocks = []
    if lattice is None:
        other = np.zeros(k, np.int64)
        for a, d in enumerate(targets):
            sure, possible = _reached(X, d + samples, band)
            state = possible if pilot is None else _reached(X, d + pilot, band)[1]
            state = np.append(np.flatnonzero(state[:K]), K)
            other[a] = n - sure[state].sum()
            blocks.append((np.full(state.size, a), state, sure[state], possible[state]))
        merged = [np.concatenate([b[i] for b in blocks]) for i in range(4)]
        intervals = k * (K + 1) if pilot is None else merged[0].size + k
        return _Counts(*merged, other, intervals)
    at, offsets, sure, possible, unclear = lattice
    shape = np.asarray(X.shape)
    if pilot is None:
        chosen, c_sure, c_possible = offsets, sure, possible
        intervals = min(int(np.prod(2 * shape - 1)) + k, k * (K + 1))
    else:
        chosen = _uniform_offsets(X, targets, pilot, band)[1]
        known = {tuple(o): i for i, o in enumerate(offsets.tolist())}
        where = np.array([known.get(tuple(o), -1) for o in chosen.tolist()])
        c_sure = np.where(where >= 0, sure[where], 0)
        c_possible = np.where(where >= 0, possible[where], 0)
        intervals = len(chosen) + 1 + k
    entries = {tuple(o) for o in chosen.tolist()}
    missed = n - int(c_sure.sum())
    for a, b, m in unclear:  # surely in the chosen offsets, though not in which one
        missed -= m * all(tuple(o) in entries for o in _between(a, b).tolist())
    other = np.full(k, missed)
    step = max(1, int(chunk) // max(len(offsets), len(chosen)))
    for a in range(0, k, step):
        here = at[a : a + step, None, :]
        to = here + chosen
        t, o = np.nonzero(np.all((to >= 0) & (to < shape), axis=2))
        state = np.ravel_multi_index(tuple(to[t, o].T), X.shape)
        blocks.append((a + t, state, c_sure[o], c_possible[o]))
        to = here + offsets
        leaves = np.any((to < 0) | (to >= shape), axis=2) @ sure
        may_leave = leaves.copy()
        for f, g, m in unclear:
            low, high = here[:, 0] + f, here[:, 0] + g
            leaves += m * np.any((high < 0) | (low >= shape), axis=1)
            may_leave += m * np.any((low < 0) | (high >= shape), axis=1)
        t = np.arange(len(to))
        blocks.append((a + t, np.full(t.size, K), leaves, may_leave))
    return _Counts(*(np.concatenate([b[i] for b in blocks]) for i in range(4)), other, intervals)


def _known_rows(X, targets, law, band, chunk: int):
    """Blocks ``(target, state, lower, upper)`` and the largest probability left out per
    target, for a law with computed box probabilities."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    lo, hi = np.vstack([lo, X.lo]), np.vstack([hi, X.hi])
    one = np.ones((1, X.ndim))
    step = max(1, int(chunk) // len(lo))
    for a in range(0, len(targets), step):
        d = targets[a : a + step]
        low, high = law.box_range(lo, hi, d - band, d + band, one, one)
        low, high = np.array(low), np.array(high)
        low[:, -1], high[:, -1] = 1 - high[:, -1], 1 - low[:, -1]
        low, high = np.clip(low, 0, 1), np.clip(np.maximum(low, high), 0, 1)
        keep = high > _SMALL
        t, state = np.nonzero(keep)
        yield a + t, state, low[t, state], high[t, state], np.where(keep, 0.0, high).max(axis=1)


def _confidence(alpha, beta, intervals: int) -> tuple:
    """``(beta, confidence)`` from exactly one of the two."""
    if (alpha is None) == (beta is None):
        raise ValueError("noise known from samples needs exactly one of alpha and beta")
    given = alpha if beta is None else beta
    if not 0 < given < 1:
        raise ValueError("alpha and beta must lie strictly between 0 and 1")
    if beta is None:
        return alpha / intervals, 1.0 - alpha
    return beta, max(0.0, 1.0 - beta * intervals)


@dataclass
class _Rows:
    """One row of bounds per target point and a last one that allows every distribution, in the
    arrays of :class:`SharedRowTransitions`; ``confidence``, ``note`` and ``parameters`` are for
    the guarantee and the method record."""

    ptr: np.ndarray
    state: np.ndarray
    low: np.ndarray
    high: np.ndarray
    rest: np.ndarray
    joint: bool
    confidence: float
    note: str
    parameters: dict


def _target_points(X, targets) -> np.ndarray:
    """``targets`` as a (k, n) array, by default the centres of the cells."""
    if targets is None:
        return X.cell_centers(X.all_indices())
    targets = np.array(targets, float)
    shape_ok = targets.ndim == 2 and targets.shape[1] == X.ndim and len(targets)
    if not shape_ok or not np.all(np.isfinite(targets)):
        raise ValueError("targets must be a non-empty finite (k, n) array")
    return targets


def _check_options(pilot, interval: str, unseen: str) -> None:
    if unseen not in ("bounded", "zero"):
        raise ValueError("unseen must be 'bounded' or 'zero'")
    if pilot and unseen == "zero":
        raise ValueError("pilot is for unseen='bounded'")
    if interval not in ("clopper_pearson", "scenario"):
        raise ValueError("interval must be 'clopper_pearson' or 'scenario'")


def _steered(system, X) -> tuple:
    """``(A, B, B^+, c)`` of a system whose noise-free successor can be steered to any point."""
    nominal = _linear(system)
    A, B = nominal.A, nominal.B
    if X.ndim != A.shape[0]:
        raise ValueError(f"the grid has {X.ndim} coordinates, the system {A.shape[0]}")
    if np.linalg.matrix_rank(B) < A.shape[0]:
        raise ValueError(
            "the input cannot move the state in every direction (B lacks full row rank): "
            "group several steps with group_steps first"
        )
    return A, B, np.linalg.pinv(B), nominal.c


def _target_rows(
    X, targets, law, linear, alpha, beta, pilot, interval, unseen, chunk: int, slack=0.0
) -> _Rows:
    """The bounds on the law of ``target + noise`` for every target point (R-0101, items 2 to 5).
    ``linear`` is the result of :func:`_steered`; ``slack`` (per coordinate) is how far the
    noise-free successor may miss the target point beside rounding errors."""
    A, B, B_inv, c = linear
    K, k = X.n_cells, len(targets)
    known = has(law, BoxProbability) and has(law, BoxProbabilityRange)
    samples = None if known else getattr(law, "samples", None)
    if not known and samples is None:
        raise TypeError(
            "the noise must be SampledNoise or have known box probabilities (box_probability "
            "and box_range)"
        )
    width = np.array([np.diff(e).min() for e in X.edges])
    band = np.maximum(_BAND * width, _rounding(X, targets, A, B, B_inv, c, samples)) + slack
    if not np.all(np.isfinite(band)):
        raise ValueError("the numbers of the system are too large: its rounding errors overflow")
    if known:
        if alpha is not None or beta is not None or pilot or unseen != "bounded":
            raise ValueError("alpha, beta, pilot and unseen are for noise known from samples")
        blocks = list(_known_rows(X, targets, law, band, chunk))
        rest = np.concatenate([b[4] for b in blocks])
        t, state, low, high = (np.concatenate([b[i] for b in blocks]) for i in range(4))
        confidence, note = 1.0, "known noise law; "
        parameters = {}
    else:
        if pilot != int(pilot) or not 0 <= pilot < len(samples):
            raise ValueError("pilot must leave at least one sample for counting")
        first_batch, samples = samples[: int(pilot)], samples[int(pilot) :]
        n = len(samples)
        counts = _count_landings(X, targets, samples, band, chunk, first_batch if pilot else None)
        intervals = counts.intervals
        beta, confidence = _confidence(alpha, beta, intervals)
        # one table for all entries
        table = landing_interval(np.arange(n + 1), n, beta, interval)
        t, state = counts.target, counts.state
        low, high = table[0][counts.sure], table[1][counts.possible]
        rest = table[1][counts.other] if pilot else np.full(k, table[1][0])
        note = f"{n} noise samples, {intervals} intervals at the level {1 - beta:.10g} each; "
        if pilot:
            note += f"cells chosen by {int(pilot)} other samples; "
        if unseen == "zero":
            rest[:], confidence = 0.0, 0.0
            note += (
                "cells without samples were given the probability 0, which the samples do not "
                "justify (R-0101, item 3): no confidence; "
            )
        parameters = {
            "beta": beta, "intervals": intervals, "samples": n, "pilot": int(pilot),
            "interval": interval, "unseen": unseen,
        }  # fmt: skip
    order = np.argsort(t * (K + 1) + state)
    t, state, low, high = t[order], state[order], low[order], high[order]
    ptr = np.concatenate([[0], np.cumsum(np.bincount(t, minlength=k + 1))])
    rest = np.append(rest, 1.0)
    return _Rows(ptr, state, low, high, rest, bool(pilot), confidence, note, parameters)


def target_point_abstraction(
    system: StochasticSystem, X: RectangularPartition, *, targets=None,
    alpha: float | None = None, beta: float | None = None,
    pilot: int = 0, interval: str = "clopper_pearson", unseen: str = "bounded",
    chunk: int = 20_000_000,
) -> Abstraction:  # fmt: skip
    """The finite model of [badings2023robust] and the relation that carries its bounds over.

    - ``system``: :math:`x^+ = A x + B u + q + \\varsigma`, with
      :class:`~ddma.core.SampledNoise`, or a law whose box probabilities are known (then the
      model is the source's Def. 5, with bounds that differ only by rounding). ``B`` needs full
      row rank; use :func:`group_steps` when there are fewer inputs than states;
    - ``X``: the grid of the states; ``targets`` (k, n): the target points, by default the
      centres of the cells. Both must be chosen without looking at the samples;
    - exactly one of ``alpha`` and ``beta`` for samples. ``alpha``: the probability over the
      samples that some interval of the model is wrong; it is split evenly over the
      :math:`M` different intervals. ``beta``: the same per interval, as in the source; the
      confidence of the relation is then :math:`\\max(0, 1 - \\beta M)`. When all cells have the
      same size and the targets are their centres, :math:`M = \\prod_i (2 r_i - 1) + k` for
      :math:`r_i` cells per axis (Cor. 3), otherwise :math:`M = k (K + 1)`;
    - ``pilot``: how many of the samples, taken from the front, only choose cells. The cells they
      reach get an interval each, from the remaining samples, and *all other cells together*
      get one upper bound. Without them every cell that no sample reached keeps a bound of its
      own, and on a grid with many cells these add up. The idea is the two-phase sampling of
      Badings et al. 2026 (arXiv 2611.25654, Remark 3), who send the mass of the other cells to
      the outside state; one bound for the block keeps the relation, so the upper bounds stay
      valid too (``R-0101``, item 5). :math:`M` is then the number of cells the pilot samples
      reach, added up over the targets, plus :math:`2 k`; in the case of Cor. 3 the number of
      cell offsets they show, plus :math:`k + 1`;
    - ``interval``: see :func:`landing_interval`;
    - ``unseen``: ``"bounded"`` keeps the upper bound of a cell without samples; ``"zero"`` is
      the source's rule, which is not justified by the samples: the relation then has the
      confidence 0 and a note. For comparison only.

    An input is enabled in a cell when :math:`B^+ (d - q - A x) \\in U` for every :math:`x` in
    it. For square ``B`` this is the source's condition; for wide ``B`` it asks for more, since
    the source also allows other inputs with the same successor.

    The model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for
    everything outside the grid, from which any distribution is allowed (the source makes it
    absorbing; for goals that forbid leaving the grid the values agree). The upper bound of
    :func:`~ddma.core.probability_bounds` is about the controllers that steer to a target point at
    every step, not about all controllers."""
    if not isinstance(X, RectangularPartition):
        raise TypeError("the state partition must be a RectangularPartition")
    _check_options(pilot, interval, unseen)
    linear = A, B, B_inv, c = _steered(system, X)
    U, targets = system.input_space, _target_points(X, targets)
    first, row = _enabled_targets(X, targets, A, B_inv @ A, c, B_inv, U, chunk)
    rows = _target_rows(X, targets, system.law, linear, alpha, beta, pilot, interval, unseen, chunk)
    K, k = X.n_cells, len(targets)
    # the outside state has one input, whose row (the last) allows every distribution
    first, row = np.append(first, first[-1] + 1), np.append(row, k)
    model = SharedRowTransitions(K + 1, rows.ptr, rows.state, rows.low, rows.high, rows.rest,
                                 first, row, joint=rows.joint)  # fmt: skip
    witness, labels = CellOrOutside(X), IndexSet(K + 1)
    interface = TargetPointInputs(A, B_inv, c, targets, first, row, U)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, interface)
    guarantee = Guarantee(
        RelationHolds(relation),
        confidence=rows.confidence,
        sources=(
            Citation(BADINGS, "Defs. 5, 6, Thm. 2"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096"),
        note=rows.note + "noise independent over time with one law; the confidence is about the "
        "samples and is not multiplied with any probability; not rounded outward",
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        Method("ddma.methods.target_point_abstraction", parameters=rows.parameters),
    )
