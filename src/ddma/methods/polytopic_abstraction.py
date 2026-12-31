"""Finite models of nonlinear random systems whose noise is cut into pieces: clusters of next
states with probability bounds of their own (Gracia, Laurenti, Mazo, Abate and Lahijanian 2025,
[gracia2025temporal]), and pieces that keep their probability (Gracia and Lahijanian 2025,
[gracia2025beyond]).

The system is :math:`x^+ = f(x, u, w, \\varsigma)`; the noise :math:`\\varsigma` may enter in any
way. Its law is known, or only :math:`N` measured values of it are. Cut the noise values into
boxes :math:`C_1, C_2, \\dots`, the *pieces*. From a cell, a piece can only land in the cells that
the box :math:`f(X_q, u, W, C_i)` meets. Three models read this:

- **Intervals.** The probability of a cell is at least that of the pieces that surely land in it,
  and at most that of the pieces that may. When the image of a piece is wider than a cell, no piece
  lands anywhere surely, all lower bounds are 0, and finer cells do not help
  ([gracia2026optimality], Thm. 4).
- **Clusters** (:func:`polytopic_abstraction`): the same two bounds also for blocks of
  neighbouring cells ([gracia2025temporal], Def. 4.5; the "2I-MDP" of [gracia2025beyond]). With
  measured noise, one more mass :math:`\\varepsilon_c` may land anywhere at all, because no sample
  excludes a rare large value.
- **Set-valued** (:func:`set_valued_abstraction`): every piece keeps its probability, and only the
  cell it lands in is open ([gracia2025beyond], Def. 6). Never looser than the other two for the
  same pieces (Thm. 2 there). For goals with a time limit and smooth systems its bounds converge
  to the optimal probability with finer cells and pieces ([gracia2026optimality], Thms. 1, 2). It
  needs a known law.

:class:`NoisePieces` makes the pieces. The results go to :func:`ddma.core.probability_bounds`.

**What ddma changes** (theory page ``R-0138``, with proofs and examples):

1. *Confidence.* The source counts only the bounds of cells that the measured noise can reach. That
   set depends on the samples, and a union bound over it is not covered by its proof. Here all
   bounds that any samples could ask for are counted; the bounds hardly grow.
2. *Sharper bounds from samples.* ``bounds="clopper-pearson"`` (default) instead of the
   Hoeffding bounds of the source, which stay available. For cells that are rarely hit the gain
   is large.
3. *Upper bounds.* The source sends the mass :math:`\\varepsilon_c` to the unsafe state (its
   Lemma 5.6). That is right for lower bounds only; here it goes to the best state for upper
   bounds.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from ..core.finite_model.finite import _use_cpp
from ..core.finite_model.finite_stochastic import (
    FREE_MASS_TOLERANCE,
    SUM_TOLERANCE,
    IntervalTransitions,
    ProbabilityResult,
    SetValuedTransitions,
    _numbers,
    _pair_pointer,
    _pointer,
    _rows_of,
    _successors,
    _sums,
    _TableTransitions,
    _take,
)
from ..core.finite_model.random_abstraction import KIND, _check_inputs, _enabled, _record
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..core.relation.relations import Precision
from ..core.system.noise import beta_quantile_below
from ..core.system.stochastic import StochasticSystem

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "ClusteredTransitions",
    "NoisePieces",
    "polytopic_abstraction",
    "set_valued_abstraction",
]

SOURCE = "gracia2025temporal"
PIECES = "gracia2025beyond"
RESULT = "R-0138"
#: probability outside the pieces that is taken for the rounding error of their sum
REST_TOLERANCE = 1e-12
#: how many periods an image may lie away from the grid: farther out, rounding hides the position
MAX_TURNS = 2**20
BOUNDS = ("clopper-pearson", "hoeffding")
#: largest number of entries that a model may get by writing out where escaping mass can land
MAX_ENTRIES = 200_000_000


# ------------------------------------------------------------------ the form of the model
class ClusteredTransitions(_TableTransitions):
    """Bounds on the probability of each next state and of each cluster of next states
    ([gracia2025temporal], Def. 4.5).

    The pair ``k = q * n_inputs + p`` has the next states ``idx[ptr[k]:ptr[k + 1]]`` (increasing)
    with the bounds ``lower``, ``upper``, and the clusters ``cptr[k], ..., cptr[k + 1] - 1`` with
    the bounds ``c_lower``, ``c_upper``. ``cluster`` gives the cluster of every entry, so clusters
    do not overlap. :math:`\\Gamma(q, p)` holds the distributions that respect all these bounds and
    give the states outside the row together at most the mass ``escape``. An empty row is a
    disabled pair.

    **Lowest mean** ([gracia2025temporal], Alg. 1 and Thm. 5.7): every state gets its lower bound;
    then every cluster is filled up to its lower bound, best states first; then the mass that is
    left goes to the best states, as far as the state and its cluster have room. The escaping mass
    is one more target, the best state outside the row (``R-0138``, item 2)."""

    def __init__(self, n_inputs: int, ptr, idx, lower, upper, cptr, cluster, c_lower, c_upper,
                 escape: float = 0.0):  # fmt: skip
        self._ptr, self._n_inputs, self._n_states = _pair_pointer(ptr, n_inputs)
        self._idx = _successors(idx, self._ptr, self._n_states, "idx")
        size = self._idx.size
        self._lower, self._upper = _numbers(lower, size, "lower"), _numbers(upper, size, "upper")
        self._cptr = _pointer(cptr, "cptr")
        self._cluster = np.asarray(cluster, np.int64)
        n_clusters = int(self._cptr[-1])
        c_lower = _numbers(c_lower, n_clusters, "c_lower")
        c_upper = _numbers(c_upper, n_clusters, "c_upper")
        self.escape = float(escape)
        if not 0 <= self.escape <= 1:
            raise ValueError("escape must lie between 0 and 1")
        if self._cptr.size != self._ptr.size or self._cluster.shape != (size,):
            raise ValueError("cptr needs one entry more than there are pairs, cluster one per idx")
        row = _rows_of(self._ptr)
        if np.any((self._cluster < self._cptr[row]) | (self._cluster >= self._cptr[row + 1])):
            raise ValueError("cluster holds a cluster of another pair")
        if np.any(self._lower > self._upper) or np.any(c_lower > c_upper):
            raise ValueError("a lower bound exceeds its upper bound")
        # what the states say about their cluster holds as well
        inner, outer = (
            np.bincount(self._cluster, w, n_clusters) for w in (self._lower, self._upper)
        )
        self._inner = inner
        low, up = np.maximum(c_lower, inner), np.minimum(c_upper, outer)
        total_low, total_up = _sums(self._cptr, low), _sums(self._cptr, up)
        total_up += self.escape * (np.diff(self._ptr) < self._n_states)  # somewhere to escape to
        bad = (np.diff(self._ptr) > 0) & (
            (total_low > 1 + SUM_TOLERANCE) | (total_up < 1 - SUM_TOLERANCE)
        )
        bad[_rows_of(self._cptr)[low > up + SUM_TOLERANCE]] = True
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"state {k // self._n_inputs}, input {k % self._n_inputs} admits no distribution"
            )
        self._c_lower, self._c_upper = low, np.maximum(low, up)
        left = 1.0 - total_low
        self._left = np.where(np.abs(left) <= FREE_MASS_TOLERANCE, 0.0, left)

    def table(self):
        """``(ptr, idx, lower, upper, cptr, cluster, c_lower, c_upper)`` as in the constructor,
        with the cluster bounds tightened by those of their states."""
        return (self._ptr, self._idx, self._lower, self._upper, self._cptr, self._cluster,
                self._c_lower, self._c_upper)  # fmt: skip

    # ------------------------------------------------------------------ lowest mean
    def _worst(self, V, pairs, backend, plans: bool):
        """``(mean, start, prob, state)`` for the lowest mean; the last two only with ``plans``."""
        order = np.argsort(V, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(order.size)
        start = np.append(0, np.cumsum(self._ptr[pairs + 1] - self._ptr[pairs] + 1))
        need, room = self._c_lower - self._inner, self._c_upper - self._c_lower
        if _use_cpp(backend):
            mean, prob, state = _core.mean_clustered(
                self._ptr, self._idx, self._lower, self._upper, self._cptr, self._cluster,
                need, room, self._left, self.escape, V, order, rank, pairs, start, plans,
            )  # fmt: skip
            return mean, start, prob, state
        mean, prob, state = np.zeros(pairs.size), np.zeros(start[-1]), np.zeros(start[-1], np.int64)
        for i, k in enumerate(pairs):
            at = slice(self._ptr[k], self._ptr[k + 1])
            own = slice(self._cptr[k], self._cptr[k + 1])
            to = self._idx[at]
            mass, lost, where = self._fill(
                rank[to], self._lower[at].copy(), self._upper[at], self._cluster[at] - own.start,
                need[own].copy(), room[own].copy(), self._left[k],
            )  # fmt: skip
            target = order[where] if where >= 0 else to[0]
            total = 0.0
            for m, v in zip(mass, V[to]):
                total += m * v
            mean[i] = total + lost * V[target]
            prob[start[i] : start[i + 1]] = np.append(mass, lost)
            state[start[i] : start[i + 1]] = np.append(to, target)
        return mean, start, prob, state

    def _fill(self, rank, mass, upper, cluster, need, room, left):
        """The algorithm of ``cpp/ddma_clusters.hpp`` for one pair, in the same order."""
        best, size = np.argsort(rank), rank.size
        for j in best:
            take = min(need[cluster[j]], upper[j] - mass[j])
            if take > 0:
                mass[j] += take
                need[cluster[j]] -= take
        where, lost = -1, 0.0
        if self.escape > 0 and size < self._n_states:
            where = int(np.argmin(np.append(rank[best] == np.arange(size), False)))
        waiting = where >= 0
        for j in best:
            if left <= 0:
                break
            if waiting and where < rank[j]:
                lost, waiting = min(self.escape, left), False
                left -= lost
                if left <= 0:
                    break
            take = min(left, room[cluster[j]], upper[j] - mass[j])
            if take > 0:
                mass[j] += take
                room[cluster[j]] -= take
                left -= take
        if waiting and left > 0:
            lost = min(self.escape, left)
            left -= lost
        if left > 0:  # rounding, against the caller
            mass[best[0]] += left
        for j in best[::-1]:
            if left >= 0:
                break
            take = min(-left, mass[j])
            mass[j] -= take
            left += take
        return mass, lost, where

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """See the class; the highest mean of ``V`` is minus the lowest one of ``-V``."""
        V, pairs = self._values(V), self._pairs(pairs)
        if highest:
            return -self._worst(-V, pairs, backend, False)[0]
        return self._worst(V, pairs, backend, False)[0]

    def extreme(self, V, highest: bool = False, pairs=None, backend: str = "auto"):
        """The distributions that :meth:`mean` finds."""
        V, pairs = self._values(V), self._pairs(pairs)
        _, start, prob, state = self._worst(-V if highest else V, pairs, backend, True)
        return start, state, prob

    # ------------------------------------------------------------------ what is possible
    def _contains(self, pair: int, gamma, tol: float) -> bool:
        at = slice(self._ptr[pair], self._ptr[pair + 1])
        own = slice(self._cptr[pair], self._cptr[pair + 1])
        g = gamma[self._idx[at]]
        c = np.bincount(self._cluster[at] - own.start, g, own.stop - own.start)
        return bool(
            np.all((g >= self._lower[at] - tol) & (g <= self._upper[at] + tol))
            and np.all((c >= self._c_lower[own] - tol) & (c <= self._c_upper[own] + tol))
            and gamma.sum() - g.sum() <= self.escape + tol
        )

    def _possible(self) -> np.ndarray:
        """Per entry, whether some distribution gives it mass (in doubt yes)."""
        spare = (self._left[_rows_of(self._ptr)] > 0) | (
            self._c_lower[self._cluster] > self._inner[self._cluster]
        )
        return (self._upper > 0) & ((self._lower > 0) | spare)

    def support(self):
        """The states that some allowed distribution gives a positive probability (in doubt
        included)."""
        if self.escape > 0:
            return self.listed().support()
        keep = self._possible()
        return self._support(_rows_of(self._ptr)[keep], self._idx[keep])

    def confined(self, label, pairs=None):
        """A pair can when no state that changes the label has a positive lower bound, the others
        can fill every cluster up to its lower bound, and together they can take all mass."""
        if self.escape > 0:
            return self.listed().confined(label, pairs)
        return self._confined_to(*self._own_label(label, pairs))

    def _confined_to(self, label, want, pairs):
        if self.escape > 0:
            return self.listed()._confined_to(label, want, pairs)
        ptr, e = _take(self._ptr, pairs)
        row, state = _rows_of(ptr), self._idx[e]
        stays = label[state] == want[row]
        cptr, c = _take(self._cptr, pairs)
        number = self._cluster[e] - self._cptr[pairs][row] + cptr[row]
        most = np.bincount(number, self._upper[e] * stays, c.size)
        most = np.minimum(most, self._c_upper[c])
        short = most < self._c_lower[c] - SUM_TOLERANCE
        must_leave = np.bincount(row[~stays & (self._lower[e] > 0)], minlength=pairs.size)
        must_leave += np.bincount(_rows_of(cptr)[short], minlength=pairs.size)
        can = (must_leave == 0) & (_sums(cptr, most) >= 1 - SUM_TOLERANCE)
        on = stays & self._possible()[e]
        return self._confined(can, row[on], state[on])

    # ------------------------------------------------------------------ other models
    def _with_entries(self, n_inputs, ptr, idx, row, state, cluster_size):
        """This model on other states, plus the entries ``(row, state)``, which form one more
        cluster of each enabled pair that may take the mass ``escape``."""
        old = _rows_of(ptr)
        new_c = self._cptr + np.append(0, np.cumsum(cluster_size))
        shift = new_c[:-1] - self._cptr[:-1]
        key = np.concatenate([old, row]) * (ptr.size // n_inputs + 1) + np.concatenate([idx, state])
        at = np.argsort(key, kind="stable")

        def join(a, b):
            return np.concatenate([a, np.broadcast_to(b, row.size)])[at]

        c_low, c_up = np.zeros((2, new_c[-1]))
        own = np.arange(self._cptr[-1]) + shift[_rows_of(self._cptr)]
        c_low[own], c_up[own] = (np.minimum(v, 1.0) for v in (self._c_lower, self._c_upper))
        c_up[new_c[1:][cluster_size > 0] - 1] = self.escape
        count = np.bincount(np.concatenate([old, row]), minlength=ptr.size - 1)
        return ClusteredTransitions(
            n_inputs, np.append(0, np.cumsum(count)), join(idx, state), join(self._lower, 0.0),
            join(self._upper, 1.0), new_c, join(self._cluster + shift[old], new_c[row + 1] - 1),
            c_low, c_up,
        )  # fmt: skip

    def listed(self) -> ClusteredTransitions:
        """The same model with ``escape = 0``: all states outside a row are written down as one more
        cluster. That is one entry per pair and state, so only for small models."""
        if self.escape == 0:
            return self
        if getattr(self, "_listed", None) is None:
            n, enabled = self._n_states, np.flatnonzero(np.diff(self._ptr) > 0)
            if enabled.size * n > MAX_ENTRIES:
                raise ValueError(
                    "the mass that may land anywhere gives too many transitions for this question; "
                    "use a time limit, a known support of the noise, or fewer cells"
                )
            free = np.ones((enabled.size, n), bool)
            number = np.full(self._ptr.size - 1, -1)
            number[enabled] = np.arange(enabled.size)
            free[number[_rows_of(self._ptr)], self._idx] = False
            row, state = np.nonzero(free)
            size = np.zeros(self._ptr.size - 1, np.int64)
            size[enabled] = free.any(axis=1)
            self._listed = self._with_entries(
                self._n_inputs, self._ptr, self._idx, enabled[row], state, size
            )
        return self._listed

    def _decided(self) -> ClusteredTransitions:
        """The model with two more states, one lost and one won for ever, in which the escaping
        mass lands in one of these two (``R-0138``, item 3)."""
        n, m = self._n_states, self._n_inputs
        enabled = np.diff(self._ptr) > 0
        leaks = enabled & (np.diff(self._ptr) < n)  # rows with some state to escape to
        # the two new states stay where they are, under their first input
        ptr = np.append(self._ptr, self._ptr[-1] + np.repeat([1, 2], m))
        base = ClusteredTransitions.__new__(ClusteredTransitions)
        cptr = np.append(self._cptr, self._cptr[-1] + np.repeat([1, 2], m))
        one, last = np.ones(2), self._cptr[-1]
        for name, value in dict(
            _cptr=cptr, _cluster=np.append(self._cluster, [last, last + 1]), escape=self.escape,
            _lower=np.append(self._lower, one), _upper=np.append(self._upper, one),
            _c_lower=np.append(self._c_lower, one), _c_upper=np.append(self._c_upper, one),
        ).items():  # fmt: skip
            setattr(base, name, value)
        row = np.repeat(np.flatnonzero(leaks), 2)
        size = np.append(leaks, np.zeros(2 * m, bool)).astype(np.int64)
        idx = np.append(self._idx, [n, n + 1])
        return base._with_entries(m, ptr, idx, row, np.tile([n, n + 1], row.size // 2), size)

    def _without_limit(self, solve, policy) -> ProbabilityResult:
        if policy is not None:
            policy = np.asarray(policy)
            if policy.shape == (self._n_states,):
                policy = np.append(policy, np.zeros(2, policy.dtype))
        r = solve(self._decided(), policy)
        n = self._n_states
        # r.limit takes escaping mass as lost, but in the model proper it can still succeed
        return ProbabilityResult(r.lower[:n], r.upper[:n], r.policy[:n], None, r.upper[:n].copy())

    def safety_probability(self, safe, horizon, policy=None, backend: str = "auto", *,
                           upper: bool = True):  # fmt: skip
        """As :meth:`ddma.core.StochasticTransitions.safety_probability`. Without a time limit the
        upper bound counts escaping mass as safe for ever; ``limit`` is then this bound, and it is
        always computed."""
        if horizon is not None or self.escape == 0:
            return super().safety_probability(safe, horizon, policy, backend, upper=upper)
        safe = np.append(np.asarray(safe, bool), [False, True])
        return self._without_limit(lambda m, p: m.safety_probability(safe, None, p), policy)

    def reach_avoid_probability(self, target, avoid=None, horizon=1, policy=None,
                                backend: str = "auto", *, upper: bool = True):  # fmt: skip
        """As :meth:`ddma.core.StochasticTransitions.reach_avoid_probability`; ``upper`` is always
        computed without a time limit."""
        if horizon is not None or self.escape == 0:
            return super().reach_avoid_probability(
                target, avoid, horizon, policy, backend, upper=upper
            )
        target = np.asarray(target, bool)
        avoid = np.zeros_like(target) if avoid is None else np.asarray(avoid, bool)
        target, avoid = np.append(target, [False, True]), np.append(avoid, [True, False])
        return self._without_limit(
            lambda m, p: m.reach_avoid_probability(target, avoid, None, p), policy
        )

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> ClusteredTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`."""
        if self.escape > 0:
            return self.listed().embedded(n_inputs, at, pairs, stride, shift)
        ptr, e, row = self._embed(n_inputs, at, pairs, stride)
        pairs = np.asarray(pairs, np.int64)
        idx = self._idx[e] * stride + np.asarray(shift)[row]
        cptr, c = _take(self._cptr, pairs)
        count = np.zeros(ptr.size - 1, np.int64)
        count[np.asarray(at, np.int64)] = np.diff(cptr)
        cluster = self._cluster[e] - self._cptr[pairs][row] + cptr[row]
        return ClusteredTransitions(
            n_inputs, ptr, idx, self._lower[e], self._upper[e], np.append(0, np.cumsum(count)),
            cluster, self._c_lower[c], self._c_upper[c],
        )  # fmt: skip

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """The lowest and highest probability of each next state. Looser when some cluster bound
        says more than the states in it."""
        if self.escape > 0:
            return self.listed().to_intervals()
        row, c = _rows_of(self._ptr), self._cluster
        outer = np.bincount(c, self._upper, self._cptr[-1])
        low, up = _sums(self._cptr, self._c_lower), _sums(self._cptr, self._c_upper)
        # the other states of the cluster, and the other clusters, as low or as high as they go
        rest_low, rest_up = self._inner[c] - self._lower, outer[c] - self._upper
        others_low, others_up = low[row] - self._c_lower[c], up[row] - self._c_upper[c]
        upper = np.minimum(self._upper, self._c_upper[c] - rest_low)
        upper = np.minimum(upper, 1.0 - others_low - rest_low)
        lower = np.maximum(self._lower, self._c_lower[c] - rest_up)
        lower = np.maximum(lower, 1.0 - others_up - rest_up)
        lower = np.clip(lower, 0.0, 1.0)
        upper = np.clip(np.maximum(upper, lower), 0.0, 1.0)
        looser = bool(
            np.any(self._c_lower > self._inner + FREE_MASS_TOLERANCE)
            or np.any(self._c_upper < outer - FREE_MASS_TOLERANCE)
        )
        return IntervalTransitions(self._n_inputs, self._ptr, self._idx, lower, upper), looser


# ------------------------------------------------------------------ pieces of the noise
@dataclass(frozen=True, eq=False)
class NoisePieces:
    """The noise values cut into boxes. Make one with :meth:`from_law` or :meth:`from_samples`.

    - ``lo``, ``hi`` (C, d): the boxes;
    - ``weight`` (C,): the probability of each box, or how many samples it holds;
    - ``region``: a box that holds the noise: surely, or as far as the samples tell (``learned``);
    - ``n_samples``: :math:`N`, or None when the weights are probabilities;
    - ``rest``: the probability outside all boxes (known laws);
    - ``law``: the known law; it has to be that of the system."""

    lo: np.ndarray
    hi: np.ndarray
    weight: np.ndarray
    region: Box
    n_samples: int | None = None
    learned: bool = False
    rest: float = 0.0
    law: object = None

    @classmethod
    def from_law(cls, law, region: Box, cells) -> NoisePieces:
        """``region`` cut into ``cells`` equal boxes per coordinate, with their probabilities under
        the known ``law``, which may give no box a probability at a shared side. What the law
        gives to the outside of ``region`` becomes ``rest``: it can land anywhere, so for a law
        without bounds take the region large, or cut the law off, in the system as well. A rest
        below 1e-12 is taken for rounding."""
        grid = _pieces_grid(region, cells, law.dim)
        lo, hi = grid.cell_boxes(np.arange(grid.n_cells))
        weight = np.asarray(law.box_probability(lo, hi, np.zeros((1, law.dim)), None), float)
        weight = np.clip(weight.reshape(-1), 0.0, 1.0)
        total = weight.sum()
        if total > 1 + SUM_TOLERANCE:
            raise ValueError("the pieces share probability: the law has mass at their sides")
        support = getattr(law, "support", None)
        inside = isinstance(support, Box) and bool(
            np.all((support.lo >= region.lo) & (support.hi <= region.hi))
        )
        if abs(total - 1) <= (SUM_TOLERANCE if inside else REST_TOLERANCE):
            weight, rest = _exact(weight / total, 1.0), 0.0
        else:
            weight = _exact(weight, None)
            rest = max(1.0 - weight.sum(), 0.0)
        keep = weight > 0
        if not keep.any():
            raise ValueError("the law gives the region no probability")
        return cls(lo[keep], hi[keep], weight[keep], region, rest=rest, law=law)

    @classmethod
    def from_samples(cls, samples, cells, *, support: Box | None = None, centre=0.0,
                     scale=1.0) -> NoisePieces:  # fmt: skip
        """The rows of ``samples``, independent draws of the noise, grouped by a grid with
        ``cells`` boxes per coordinate ([gracia2025temporal], Rem. 4.3). Grouping only saves time;
        many small boxes lose little.

        ``support``: a box that surely contains the noise. Without it the smallest box with the
        given ``centre`` and side lengths proportional to ``scale`` that holds all samples is
        used, and a small mass may land anywhere (Prop. 4.4 there, for balls). ``centre`` and
        ``scale`` must be chosen without looking at the samples."""
        w = np.asarray(samples, float)
        w = w[:, None] if w.ndim == 1 else w
        if w.ndim != 2 or not w.size or not np.all(np.isfinite(w)):
            raise ValueError("samples must be a non-empty table of finite numbers")
        d = w.shape[1]
        if support is None:
            centre, scale = (np.broadcast_to(np.asarray(v, float), (d,)) for v in (centre, scale))
            if not np.all(scale > 0):
                raise ValueError("scale must be positive")
            r = np.max(np.abs(w - centre) / scale)
            region = Box(np.minimum(centre - r * scale, w.min(axis=0)),
                         np.maximum(centre + r * scale, w.max(axis=0)))  # fmt: skip
        elif not np.all((w >= support.lo) & (w <= support.hi)):
            raise ValueError("a sample lies outside the support")
        else:
            region = support
        shape = np.broadcast_to(np.asarray(cells, int), (d,))
        if np.any(shape < 1):
            raise ValueError("cells must be positive")
        start, stop = (
            np.where(np.isfinite(side), side, end)  # a support without an end: up to the samples
            for side, end in ((region.lo, w.min(axis=0)), (region.hi, w.max(axis=0)))
        )
        side = np.where(stop > start, stop - start, 1.0)
        at = np.clip(((w - start) / side * shape).astype(int), 0, shape - 1)
        _, group, count = np.unique(
            np.ravel_multi_index(tuple(at.T), shape), return_inverse=True, return_counts=True
        )
        lo, hi = np.full((count.size, d), np.inf), np.full((count.size, d), -np.inf)
        np.minimum.at(lo, group.ravel(), w)
        np.maximum.at(hi, group.ravel(), w)
        return cls(lo, hi, count.astype(float), region, len(w), support is None)


def _exact(weight, total):
    """``weight`` rounded to multiples of :math:`2^{-50}`, so that sums of them have no rounding
    error; the largest one is changed to give the ``total``, if any."""
    weight = np.round(weight * 2.0**50) / 2.0**50
    if total is not None:
        weight[np.argmax(weight)] += total - weight.sum()
    return weight


def _pieces_grid(region, cells, d):
    if not isinstance(region, Box) or region.dim != d:
        raise ValueError(f"region must be a Box of dimension {d}")
    if not np.all(np.isfinite(region.lo) & np.isfinite(region.hi)):
        raise ValueError("region must be bounded")
    return RectangularPartition.uniform(region.lo, region.hi, np.broadcast_to(cells, (d,)))


# ------------------------------------------------------------------ where the pieces land
class _Landing:
    """Where the pieces of the noise can land from the cells ``X`` under the inputs ``U``."""

    def __init__(self, system, X, U, pieces, image, enabled, periodic, chunk):
        if not isinstance(system, StochasticSystem):
            raise TypeError("system must be a StochasticSystem")
        if not isinstance(X, RectangularPartition):
            raise TypeError("the cells of the states must be a RectangularPartition")
        if not isinstance(pieces, NoisePieces) or pieces.lo.shape[1] != system.n_noise:
            raise ValueError(f"pieces must be NoisePieces with {system.n_noise} coordinates")
        if X.ndim != system.n_x:
            raise ValueError(f"the grid needs {system.n_x} coordinates")
        _check_inputs(U, system.input_space)
        if pieces.law is not None and not _same_law(pieces.law, system.law):
            raise ValueError(
                "the pieces come from another law than the noise of the system; make them with "
                "NoisePieces.from_law(system.law, ...)"
            )
        self.image = _affine_image(system) if image is None else image
        self.X, self.U, self.pieces = X, U, pieces
        self.shape = np.array(X.shape, np.int64)
        self.periodic = tuple(sorted(int(j) for j in periodic))
        if self.periodic and not (0 <= self.periodic[0] and self.periodic[-1] < X.ndim):
            raise ValueError("periodic must hold coordinates of the state")
        self.pairs = np.flatnonzero(_enabled(enabled, X, U))
        self.step = max(1, int(chunk) // (max(len(pieces.lo), 1) * X.ndim))

    def _range(self, k, lo, hi):
        """``(first, last, flag)`` for the pairs ``k`` and every noise box ``lo[c]..hi[c]``; shapes
        (pairs, boxes, n) and (pairs, boxes). Along a periodic axis the numbers run on."""
        X, m, c = self.X, len(k), len(lo)
        cells = [np.repeat(v, c, axis=0) for v in X.cell_boxes(k // self.U.n_cells)]
        inputs = [np.repeat(np.atleast_2d(v), c, axis=0)
                  for v in self.U.cell_boxes(k % self.U.n_cells)]  # fmt: skip
        noise = [np.tile(v, (m, 1)) for v in (lo, hi)]
        a, b = (np.asarray(v, float) for v in self.image(*cells, *inputs, *noise))
        if a.shape != (m * c, X.ndim) or b.shape != a.shape:
            raise ValueError(f"image must return two arrays with {X.ndim} columns")
        if not np.all(a <= b):  # written so that a NaN fails
            raise ValueError("image must return boxes with lo <= hi")
        first, last = np.empty(a.shape, np.int64), np.empty(a.shape, np.int64)
        may, must = np.zeros((2, m * c), bool)
        for i, size in enumerate(self.shape):
            low, high = X.lo[i], X.hi[i]
            if i in self.periodic and not np.all(np.isfinite(a[:, i]) & np.isfinite(b[:, i])):
                raise ValueError(f"image must be bounded along the periodic coordinate {i}")
            if i in self.periodic and np.any(b[:, i] - a[:, i] >= high - low):
                raise ValueError(f"an image is longer than the period of coordinate {i}")
            if i in self.periodic and np.any(
                np.abs(np.append(a[:, i], b[:, i]) - low) > MAX_TURNS * (high - low)
            ):
                raise ValueError(
                    f"image is too far from the grid along the periodic coordinate {i}"
                )
            for v, to in ((a[:, i], first), (b[:, i], last)):
                turn = 0
                if i in self.periodic:
                    turn = np.floor((v - low) / (high - low))
                    v = np.clip(v - turn * (high - low), low, high)
                to[:, i] = np.clip(X.search(i, v, "right") - 1, 0, size - 1) + turn * size
            if i not in self.periodic:
                may |= (a[:, i] < low) | (b[:, i] > high)
                must |= (b[:, i] < low) | (a[:, i] > high)
            elif np.any(last[:, i] - first[:, i] >= size):
                raise ValueError(f"an image is longer than the period of coordinate {i}")
        flag = (may | must).astype(np.uint8) + 2 * must.astype(np.uint8)
        return first.reshape(m, c, -1), last.reshape(m, c, -1), flag.reshape(m, c)

    def blocks(self):
        """Per block of pairs ``(pairs, (first, last, flag) of the pieces, (first, last, flag) of
        everything the region reaches)``."""
        p = self.pieces
        for at in range(0, self.pairs.size, self.step):
            k = self.pairs[at : at + self.step]
            first, last, flag = self._range(k, p.lo, p.hi)
            f, g, h = (v[:, 0] for v in self._range(k, p.region.lo[None], p.region.hi[None]))
            hit = (flag & 2) == 0  # the whole must hold its parts, also when image() is not sharp
            big = np.iinfo(np.int64).max
            only = (h & 2) == 2
            f, g = np.where(only[:, None], big, f), np.where(only[:, None], -big, g)
            f = np.minimum(f, np.where(hit[..., None], first, big).min(axis=1, initial=big))
            g = np.maximum(g, np.where(hit[..., None], last, -big).max(axis=1, initial=-big))
            none = g[:, 0] < f[:, 0]
            f[none], g[none] = 0, 0
            for i in self.periodic:
                if np.any(g[:, i] - f[:, i] >= self.shape[i]):
                    raise ValueError(f"the noise reaches around the period of coordinate {i}")
                turn = f[:, i] // self.shape[i] * self.shape[i]  # start in the first period
                f[:, i], g[:, i] = f[:, i] - turn, g[:, i] - turn
                first[..., i] -= turn[:, None]
                last[..., i] -= turn[:, None]
            out = ((h & 1) | (flag & 1).max(axis=1, initial=0)).astype(np.uint8)
            yield k, (first, last, flag), (f, g, out + 2 * none.astype(np.uint8))

    def weights(self, parts, whole, label, backend):
        """``(ptr, idx, surely, possibly, cptr, cluster, c_surely, c_possibly)`` for one block of
        pairs: the weight of the pieces that surely, and possibly, land in each cell that the noise
        reaches and in each cluster. ``label``: the cluster of each cell and of the outside."""
        (first, last, flag), (f, g, out) = parts, whole
        size = np.where((out & 2) == 0, np.prod(g - f + 1, axis=1), 0) + (out & 1)
        ptr = np.append(0, np.cumsum(size.astype(np.int64)))
        of = _core.landing_weights if _use_cpp(backend) else _landing_weights
        idx, sure, maybe, cptr, cluster, c_sure, c_maybe = of(
            first, last, flag, self.pieces.weight, f, g, out, self.shape, label, ptr
        )
        if self.periodic:
            at = np.lexsort((idx, _rows_of(ptr)))
            idx, sure, maybe, cluster = idx[at], sure[at], maybe[at], cluster[at]
        return ptr, idx, sure, maybe, cptr, cluster, c_sure, c_maybe


def _same_law(a, b):
    """False when the plain-data forms of two laws differ; laws without one count as the same."""
    if a is b or not (hasattr(a, "to_dict") and hasattr(b, "to_dict")):
        return True

    def plain(w):
        return w.tolist() if isinstance(w, (np.ndarray, np.generic)) else repr(w)

    x, y = (json.loads(json.dumps(v.to_dict(), default=plain)) for v in (a, b))
    # a law of measured values has them in ``samples``; its plain-data form only counts them
    return x == y and np.array_equal(getattr(a, "samples", 0), getattr(b, "samples", 0))


def _box_entries(first, last):
    """Every point of the integer boxes ``first[r]..last[r]``, box after box in row-major order:
    ``(box, coordinates)``. A box with ``last < first`` somewhere has none."""
    size = np.maximum(last - first + 1, 0)
    count = np.prod(size, axis=1)
    row = np.repeat(np.arange(len(first)), count)
    rest = np.arange(row.size) - np.repeat(np.cumsum(count) - count, count)
    x = np.empty((row.size, first.shape[1]), np.int64)
    for i in range(first.shape[1] - 1, -1, -1):
        rest, step = np.divmod(rest, size[row, i])
        x[:, i] = first[row, i] + step
    return row, x


def _number(x, shape):
    """Row-major number of the points ``x`` (k, n); ``shape`` (n,) or (k, n)."""
    out = np.zeros(len(x), np.int64)
    for i in range(x.shape[1]):
        out = out * shape[..., i] + x[:, i]
    return out


def _landing_weights(first, last, flag, weight, f, g, out, shape, label, ptr):
    """The kernel ``landing_weights`` of ``cpp/ddma_clusters.hpp`` in NumPy."""
    m, c, n = first.shape
    idx = np.zeros(ptr[-1], np.int64)
    pairs = np.flatnonzero((out & 2) == 0)
    row, x = _box_entries(f[pairs], g[pairs])
    row = pairs[row]
    idx[ptr[row] + _number(x - f[row], (g - f + 1)[row])] = _number(x % shape, shape)
    idx[ptr[np.flatnonzero(out & 1) + 1] - 1] = np.prod(shape)
    n_labels = int(label.max()) + 1
    own, cluster = np.unique(_rows_of(ptr) * n_labels + label[idx], return_inverse=True)
    cptr = np.append(0, np.cumsum(np.bincount(own // n_labels, minlength=m)))
    cluster = cluster.reshape(-1)

    # one line per piece and state that it may land in
    pair, piece = (v.ravel() for v in np.indices((m, c)))
    first, last, flag = first.reshape(-1, n), last.reshape(-1, n), flag.ravel()
    k, gone = np.flatnonzero((flag & 2) == 0), np.flatnonzero(flag & 1)
    row, x = _box_entries(first[k], last[k])
    row = k[row]
    q = pair[row]
    entry = np.append(ptr[q] + _number(x - f[q], (g - f + 1)[q]), ptr[pair[gone] + 1] - 1)
    row = np.append(row, gone)
    pieces_clusters = np.unique(row * max(cptr[-1], 1) + cluster[entry])
    c_row, c_entry = np.divmod(pieces_clusters, max(cptr[-1], 1))
    totals = []
    for r, e, size in ((row, entry, idx.size), (c_row, c_entry, own.size)):
        w = weight[piece[r]]
        only = np.bincount(r, minlength=m * c)[r] == 1
        # bincount without entries returns integers
        totals.append(np.bincount(e, w * only, size).astype(float))
        totals.append(np.bincount(e, w, size).astype(float))
    return idx, *totals[:2], cptr, cluster, *totals[2:]


def _affine_image(system):
    """The box around ``f`` for boxes of states, inputs and noise, for noise that is added."""
    form = system.noise_form
    if form is None or not form.has_range:
        raise TypeError(
            "give image=: a box around the next states for boxes of states, inputs and noise. "
            "Only systems from StochasticSystem.from_nominal with a nominal_box have a default"
        )

    def image(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi):
        a, b = form.nominal_box(x_lo, x_hi, u_lo, u_hi)
        s, t = form.scale_bounds(x_lo, x_hi, u_lo, u_hi)
        with np.errstate(invalid="ignore"):  # 0 times an infinite noise value is 0 here
            low, high = ([np.where(k == 0, 0.0, k * w) for k in (s, t)] for w in (w_lo, w_hi))
        a, b = a + np.minimum(*low), b + np.maximum(*high)
        D = form.clip_to
        return (a, b) if D is None else (np.clip(a, D.lo, D.hi), np.clip(b, D.lo, D.hi))

    return image


# ------------------------------------------------------------------ probabilities from counts
def _fractions(count, n: int, beta: float, bounds: str):
    """Bounds of a probability from ``count`` hits in ``n`` draws, both true with probability at
    least ``1 - beta``. Counts are whole numbers with many repeats."""
    if bounds == "hoeffding":
        eps = np.sqrt(np.log(2 / beta) / (2 * n))
        return np.clip(count / n - eps, 0, 1), np.clip(count / n + eps, 0, 1)
    k, at = np.unique(count, return_inverse=True)
    # the upper one from the misses: 1 - beta / 2 would be rounded to 1 for a small beta
    low, high = (
        np.where(j > 0, beta_quantile_below(np.maximum(j, 1), n - j + 1, beta / 2), 0.0)
        for j in (k, n - k)
    )
    return low[at], 1.0 - high[at]


# ------------------------------------------------------------------ the two abstractions
def _labels(X, block, apart):
    """``(block, label)``: cells per block and coordinate, and the cluster of every cell and of the
    outside, numbered without gaps."""
    block = np.broadcast_to(np.asarray(block, np.int64), (X.ndim,)).copy()
    if np.any(block < 1):
        raise ValueError("block must be positive")
    blocks = -(-np.array(X.shape, np.int64) // block)
    label = np.append(_number(X.all_indices() // block, blocks), np.prod(blocks))
    taken = np.zeros(label.size, bool)
    for i, cells in enumerate(apart):
        cells = np.asarray(cells)
        if cells.dtype != bool or cells.shape not in ((X.n_cells,), (X.n_cells + 1,)):
            raise ValueError("apart must hold masks with one entry per cell (and the outside)")
        cells = np.append(cells, False)[: X.n_cells + 1]
        if np.any(cells & taken):
            raise ValueError("the sets in apart overlap")
        taken |= cells
        label[cells] = np.prod(blocks) + 1 + i
    return block, np.unique(label, return_inverse=True)[1].reshape(-1).astype(np.int64)


def polytopic_abstraction(
    system, X, U, pieces: NoisePieces, *, block=2, apart=(), alpha: float | None = None,
    escape: float | None = None, bounds: str = "clopper-pearson", image=None, periodic=(),
    enabled=None, chunk: int = 4_000_000, backend: str = "auto",
) -> Abstraction:  # fmt: skip
    """The model with bounds per cell and per block of cells ([gracia2025temporal], Def. 4.5), and
    the relation that carries its bounds over to the system.

    - ``system``: a :class:`~ddma.core.StochasticSystem`;
    - ``X``: a grid of cells; ``U``: the partition of the inputs; ``enabled`` (cells, inputs):
      which inputs may be used (default: all);
    - ``pieces``: the noise, from a known law or from samples. The guarantee holds for the law that
      the samples come from;
    - ``block``: how many neighbouring cells per coordinate form a cluster (one number or one per
      coordinate); 1 gives an interval model;
    - ``apart``: sets of cells that form one cluster each instead of being cut into blocks, such as
      the target and the obstacles: masks with one entry per cell, or one more for the outside.
      They sharpen the bounds a lot, because noise that lands somewhere in such a set is counted;
    - ``alpha``, only for samples: the probability over the samples that the model is wrong. Half
      of it goes to the reach of the noise when that is measured, the rest evenly to all bounds.
      ``X``, ``U``, ``block``, ``apart`` and ``enabled`` must be chosen without looking at the
      samples;
    - ``escape``: the mass that may land anywhere when the reach of the noise is measured. Default:
      the smallest one that ``alpha`` allows, :math:`1 - (\\alpha / 2)^{1/N}`; more may be given;
    - ``bounds``: ``"clopper-pearson"`` or ``"hoeffding"`` ([gracia2025temporal], Prop. 4.2);
    - ``image``: ``(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi) -> (lo, hi)`` on rows, a box that contains
      the next state for all states, inputs and noise values of the boxes and every disturbance.
      Default for systems from :meth:`~ddma.core.StochasticSystem.from_nominal`;
    - ``periodic``: coordinates that wrap around, such as an angle. ``system`` must return them
      inside the grid, and ``image`` without wrapping (from 6.2 to 6.4, not from 6.2 to 0.1);
    - ``chunk``: how many numbers are computed at once.

    The model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for
    everything outside the grid, from which any distribution is allowed. Not rounded outward."""
    if bounds not in BOUNDS:
        raise ValueError(f"bounds must be one of {BOUNDS}")
    land = _Landing(system, X, U, pieces, image, enabled, periodic, chunk)
    block, label = _labels(X, block, apart)
    N, sampled = pieces.n_samples, pieces.n_samples is not None
    if sampled and (alpha is None or not 0 < alpha < 1):
        raise ValueError("noise known from samples needs alpha between 0 and 1")
    if not sampled and (alpha is not None or escape is not None):
        raise ValueError("alpha and escape are for noise known from samples")
    share = alpha
    if not sampled:
        escape = pieces.rest
    elif pieces.learned:
        share = alpha / 2
        least = -np.expm1(np.log(share) / N)
        escape = least if escape is None else float(escape)
        if not least <= escape <= 1:
            raise ValueError(f"with {N} samples and this alpha, escape is at least {least:.3g}")
    elif escape is not None:
        raise ValueError("escape is for a reach of the noise that is measured; support is known")
    else:
        escape = 0.0
    K, P = X.n_cells, U.n_cells
    rows = [(k, *land.weights(parts, whole, label, backend)) for k, parts, whole in land.blocks()]
    count, c_count = np.zeros((2, (K + 1) * P), np.int64)
    for k, ptr, *_, cptr, _, _, _ in rows:
        count[k], c_count[k] = np.diff(ptr), np.diff(cptr)
    if sampled:
        n_bounds = int(count.sum() + c_count.sum())
        if pieces.learned:  # what is reached depends on the samples: count all that could be
            n_bounds = 2 * land.pairs.size * (K + 1)  # R-0138, item 1
        beta = share / max(n_bounds, 1)
    count[K * P], c_count[K * P] = K + 1, 1
    ptr, cptr = np.append(0, np.cumsum(count)), np.append(0, np.cumsum(c_count))
    idx, sure, maybe, cluster, c_sure, c_maybe = (
        np.concatenate([r[j] for r in rows]) if rows else np.zeros(0) for j in (2, 3, 4, 6, 7, 8)
    )
    if rows:
        cluster += np.repeat(cptr[:-1], count)[: cluster.size] - np.concatenate(
            [np.repeat(r[5][:-1], np.diff(r[1])) for r in rows]
        )
    del rows
    if sampled:
        sure, c_sure = (_fractions(v, N, beta, bounds)[0] for v in (sure, c_sure))
        maybe, c_maybe = (_fractions(v, N, beta, bounds)[1] for v in (maybe, c_maybe))
    model = ClusteredTransitions(
        P, ptr, np.append(idx, np.arange(K + 1)).astype(np.int64), np.append(sure, np.zeros(K + 1)),
        np.append(np.minimum(maybe + (0 if sampled else escape), 1), np.ones(K + 1)), cptr,
        np.append(cluster, np.full(K + 1, cptr[K * P])).astype(np.int64), np.append(c_sure, 0.0),
        np.append(np.minimum(c_maybe + (0 if sampled else escape), 1), 1.0), escape,
    )  # fmt: skip
    confidence = 1.0 - alpha if sampled else 1.0
    parameters = {
        "alpha": alpha,
        "block": block.tolist(),
        "apart": len(apart),
        "bounds": bounds,
        "escape": escape,
    }
    return _finish(system, X, U, model, confidence, SOURCE, "Def. 4.5, Thm. 4.6",
                   "polytopic_abstraction", parameters)  # fmt: skip


def _finish(system, X, U, model, confidence, source, where, name, parameters):
    def guarantee(relation):
        return Guarantee(
            RelationHolds(relation),
            confidence=confidence,
            sources=(Citation(source, where), Citation("badings2025probabilistic", "Def. 7")),
            results=(RESULT, "R-0096"),
            note="noise independent over time, with one law; the confidence is about the samples "
            "and is not multiplied with any probability; not rounded outward",
        )

    method = Method(f"ddma.methods.polytopic_abstraction.{name}", parameters=parameters)
    return _record(system, X, U, KIND, model, Precision(), guarantee, method)


def set_valued_abstraction(
    system, X, U, pieces: NoisePieces, *, image=None, periodic=(), enabled=None,
    chunk: int = 4_000_000,
) -> Abstraction:  # fmt: skip
    """The model in which every piece of the noise keeps its probability and may land in any cell
    that its image meets ([gracia2025beyond], Def. 6 and Thm. 1), with the relation that carries
    its bounds over to the system. The parameters are those of :func:`polytopic_abstraction`;
    ``pieces`` come from :meth:`NoisePieces.from_law`.

    Finer pieces and finer cells both sharpen the bounds; a piece whose image is much smaller than
    a cell gains nothing any more. Probability outside all pieces may land anywhere, which takes
    one entry per pair and state: cut the law off instead when the grid is large."""
    if isinstance(pieces, NoisePieces) and pieces.n_samples is not None:
        raise ValueError(
            "set-valued models need the probabilities of the pieces, not samples: use "
            "polytopic_abstraction"
        )
    land = _Landing(system, X, U, pieces, image, enabled, periodic, chunk)
    K, P, C = X.n_cells, U.n_cells, len(pieces.weight)
    anywhere = pieces.rest > 0
    if anywhere and land.pairs.size * (K + 1) > MAX_ENTRIES:
        raise ValueError(
            "the law has mass outside the pieces: use a larger region, fewer cells, or a "
            "system whose law is cut off"
        )
    sizes, members = [], []
    for _, (first, last, flag), _ in land.blocks():
        gone = (flag & 2).ravel() > 0
        a, b = first.reshape(-1, X.ndim), last.reshape(-1, X.ndim).copy()
        b[gone] = a[gone] - 1
        row, x = _box_entries(a, b)
        leaves = np.flatnonzero(flag.ravel() & 1)
        row = np.concatenate([row, leaves])
        state = np.append(_number(x % land.shape, land.shape), np.full(leaves.size, K))
        if anywhere:  # one more cluster after those of the pair
            m = len(flag)
            row = np.append(row + row // C, np.repeat(np.arange(1, m + 1) * (C + 1) - 1, K + 1))
            state = np.append(state, np.tile(np.arange(K + 1), m))
        order = np.lexsort((state, row))
        sizes.append(np.bincount(row, minlength=len(flag) * (C + anywhere)))
        members.append(state[order])
    count = np.zeros((K + 1) * P, np.int64)
    count[land.pairs], count[K * P] = C + anywhere, 1
    weight = np.append(pieces.weight, pieces.rest) if anywhere else pieces.weight
    model = SetValuedTransitions(
        P,
        np.append(0, np.cumsum(count)),
        np.append(np.tile(weight, land.pairs.size), 1.0),
        np.append(0, np.cumsum(np.concatenate([*sizes, [K + 1]]))),
        np.concatenate([*members, np.arange(K + 1)]),
    )
    return _finish(system, X, U, model, 1.0, PIECES, "Def. 6, Thm. 1", "set_valued_abstraction",
                   {"pieces": C, "rest": pieces.rest})  # fmt: skip
