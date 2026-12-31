"""Interval models per coordinate from recorded transitions (Nazeri, Mathiesen, Soudjani and
Abate 2026, [nazeri2026factored]).

The system :math:`x_i^+ = f_i(x, u, \\varsigma)` is unknown. Given are transitions
:math:`(x, u, x^+)`, bounds on how fast :math:`f` changes with the state and the input, and that
the noise acts independently on the coordinates (Assumption 1 of the source). For each cell
:math:`q` and input :math:`p`:

1. a transition from the cell under an input near :math:`u_p` is widened to an interval per
   coordinate that contains the successors, with the same noise, of all states of the cell under
   :math:`u_p` (Lemma 5.3);
2. the intervals inside a slice and those that meet it are counted (Lemma 5.4);
3. the counts give a lower and an upper bound of the probability of the slice (Clopper-Pearson,
   Thm. 5.5), with the total risk split evenly over all bounds of the model.

The result is a :class:`~ddma.methods.product_form.ProductTransitions`. One slice is easier to hit
than one cell, so where the next state lands inside the grid is known much better than with the
interval model that counts whole cells (``product="intervals"``, the comparison in the source).
It is not better for every goal: the risk of leaving the grid is added up over the coordinates,
and a model per cell has one bound for it. When only staying in the grid counts, that one is
better, by up to a factor of the number of coordinates in the risk.

**Slices that no transition meets.** By eq. (22b) of the source each of them may still have a
probability of up to :math:`1 - \\beta^{1/N}` (0.019 in its smallest example). There are
many such slices, and together they can take almost all the mass: then nothing is guaranteed.
With the probability 0 for these slices the guarantee is about 1, but the data give no confidence
for that. Neither gives the numbers printed in the source (``R-0144``, item 7). ddma also bounds
their *sum*
(``unseen="joint"``): all intervals seen from a pair span a range, and the next one leaves it
with probability at most :math:`2 (1 - (\\beta / 2)^{1/N})` (0.04 in the example), by the one-sided
tolerance limits of `wilks1941determination`.

:class:`TransitionCounts` takes the transitions in blocks, so they need not fit into memory.
The statement of the source is about one event over the data, and its failure probability is not
multiplied with the number of steps, as it should be (theory page ``R-0144``, item 7).
"""

from __future__ import annotations

import numpy as np

from ..core.capability import has
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.random_abstraction import KIND, _check_inputs, _record
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..core.relation.relations import Precision
from ..core.system.noise import beta_quantile_above, beta_quantile_below
from ..core.system.stochastic import StochasticDynamics
from .product_form import ProductTransitions, _grid_states, _with_outside
from .target_point_abstraction import SharedRowTransitions

__all__ = ["TransitionCounts"]

SOURCE = "nazeri2026factored"
RESULT = "R-0144"
PRODUCTS = ("factored", "intervals")
UNSEEN = ("joint", "each", "zero")


def _slope(a, n: int, m: int, name: str) -> np.ndarray:
    a = np.asarray(a, float)
    if a.shape not in ((n,), (n, m)) or not np.all((a >= 0) & np.isfinite(a)):
        raise ValueError(f"{name} must hold numbers >= 0, shape ({n},) or ({n}, {m})")
    return a


def _spread(slope, d) -> np.ndarray:
    """How far each coordinate of the successor can move for the distances ``d`` (rows)."""
    if slope.ndim == 1:
        return np.linalg.norm(d, axis=1)[:, None] * slope
    return d @ slope.T


def _bounds(low, high, n, beta: float) -> tuple:
    """One-sided Clopper-Pearson bounds, each wrong with probability at most ``beta``: lower from
    ``low`` of ``n`` hits, upper from ``high`` of ``n``."""
    lower = np.where(low > 0, beta_quantile_below(np.maximum(low, 1), n - low + 1, beta), 0.0)
    upper = np.where(high < n, beta_quantile_above(high + 1, np.maximum(n - high, 1), beta), 1.0)
    return lower, np.maximum(lower, upper)


def _joined(blocks) -> tuple:
    """``(keys, counts)`` of all blocks, with the counts of equal keys added up."""
    keys, of = np.unique(np.concatenate([b[0] for b in blocks]), return_inverse=True)
    hits = np.concatenate([b[1] for b in blocks])
    total = [np.bincount(of.reshape(-1), h, minlength=keys.size) for h in hits.T]
    return keys, np.column_stack(total).astype(np.int64)


class TransitionCounts:
    """Counts of recorded transitions, and the finite model they give.

    - ``X``: the grid of cells of the states;
    - ``U``: a :class:`~ddma.core.FinitePointPartition` of the inputs that the controller will
      use. A transition under another input is counted for the nearest one;
    - ``state_slope``: :math:`L` with :math:`|f_i(x, u, \\varsigma) - f_i(x', u, \\varsigma)| \\le
      L_i \\lVert x - x' \\rVert_2` (shape (n,), eq. (5) of the source), or
      :math:`\\le \\sum_j L_{ij} |x_j - x'_j|` (shape (n, n)), which is often sharper;
    - ``input_slope``: the same for the input; needed only when transitions have inputs that are
      not in ``U``;
    - ``product``: ``"factored"`` counts per slice, ``"intervals"`` per cell.

    ``X``, ``U``, the slopes and the number of transitions must be chosen without looking at the
    successors. The noise values must be independent of each other and of *all* states and inputs
    together. So choose the states and inputs before the transitions are recorded, for example at
    random. A state that depends on earlier successors breaks the confidence, and so does a single
    long run."""

    def __init__(
        self, X: RectangularPartition, U: FinitePointPartition, state_slope, input_slope=None,
        product: str = "factored",
    ):  # fmt: skip
        if not isinstance(X, RectangularPartition) or not isinstance(U, FinitePointPartition):
            raise TypeError("needs a RectangularPartition and a FinitePointPartition")
        if product not in PRODUCTS:
            raise ValueError(f"product must be one of {PRODUCTS}")
        self.X, self.U, self.product = X, U, product
        self.state_slope = _slope(state_slope, X.ndim, X.ndim, "state_slope")
        self.input_slope = (
            None if input_slope is None else _slope(input_slope, X.ndim, U.ndim, "input_slope")
        )
        pairs = X.n_cells * U.n_cells
        #: the number of transitions per cell and input
        self.total = np.zeros(pairs, np.int64)
        if product == "factored":
            # hits: slices that hold a whole interval; starts and ends: the slices it meets
            self._inside = [np.zeros((pairs, m + 1), np.int32) for m in X.shape]
            self._change = [np.zeros((pairs, m + 1), np.int32) for m in X.shape]
            self._leaves = [np.zeros(pairs, np.int32) for _ in X.shape]
            self._low = [np.full(pairs, m, np.int64) for m in X.shape]  # the range of all
            self._high = [np.full(pairs, -1, np.int64) for _ in X.shape]
        else:
            # one block per call: pair * (cells + 1) + cell, and its two counts
            self._blocks = [(np.zeros(0, np.int64), np.zeros((0, 2), np.int64))]

    def add(self, x, u, x_next) -> TransitionCounts:
        """Count transitions, one per row; those that start outside the grid are left out."""
        x, u, y = (np.atleast_2d(np.asarray(v, float)) for v in (x, u, x_next))
        n = self.X.ndim
        if x.shape[1] != n or y.shape != x.shape or u.shape != (len(x), self.U.ndim):
            raise ValueError(f"needs rows (x, u, x_next) of lengths {n}, {self.U.ndim}, {n}")
        if not all(np.all(np.isfinite(v)) for v in (x, u, y)):
            raise ValueError("a transition holds a number that is not finite")
        keep = self.X.contains(x)
        x, u, y = x[keep], u[keep], y[keep]
        cell = self.X.index_of(x)
        a, off = self._input(u)
        lo, hi = self.X.cell_boxes(cell)
        radius = _spread(self.state_slope, np.maximum(x - lo, hi - x))
        if off.any():
            if self.input_slope is None:
                raise ValueError("a transition has an input that is not in U: give input_slope")
            radius = radius + _spread(self.input_slope, np.abs(u - self.U.points[a]))
        radius = radius + 1e-14 * (np.abs(y) + radius)  # rounding
        pair = cell * self.U.n_cells + a
        self.total += np.bincount(pair, minlength=self.total.size)
        first, last, out = [], [], []
        for i in range(n):
            low, high = y[:, i] - radius[:, i], y[:, i] + radius[:, i]
            at = [np.searchsorted(self.X.edges[i], v, side="right") - 1 for v in (low, high)]
            m = self.X.shape[i]
            at[1] = np.where(high == self.X.hi[i], m - 1, at[1])
            at[0] = np.where(low == self.X.hi[i], m - 1, at[0])
            first.append(at[0])  # -1: below the grid, m: above it
            last.append(at[1])
            out.append((at[0] < 0) | (at[1] >= m))
        if self.product == "factored":
            self._add_slices(pair, first, last, out)
        else:
            self._add_cells(pair, first, last, out)
        return self

    def _input(self, u) -> tuple:
        """The nearest input of ``U`` per row, and whether the row differs from it."""
        used, of = np.unique(u, axis=0, return_inverse=True)
        a = np.array([((self.U.points - v) ** 2).sum(axis=1).argmin() for v in used], np.int64)
        off = np.any(used != self.U.points[a], axis=1) if len(used) else np.zeros(0, bool)
        of = of.reshape(-1)
        return a[of], off[of]

    def _add_slices(self, pair, first, last, out) -> None:
        here = np.flatnonzero(np.bincount(pair, minlength=self.total.size))
        row = np.searchsorted(here, pair)
        for i, m in enumerate(self.X.shape):

            def count(which, slot, m=m):
                size = here.size * (m + 1)
                hits = np.bincount(row[which] * (m + 1) + slot[which], minlength=size)
                return hits.reshape(here.size, m + 1).astype(np.int32)

            a, b = np.maximum(first[i], 0), np.minimum(last[i], m - 1)
            meets = a <= b
            self._change[i][here] += count(meets, a) - count(meets, b + 1)
            self._leaves[i][here] += np.bincount(row[out[i]], minlength=here.size).astype(np.int32)
            # an interval wholly on one side of the grid lies inside the outside
            self._inside[i][here] += count(~meets | ((a == b) & ~out[i]), np.where(meets, a, m))
            np.minimum.at(self._low[i], pair, first[i])
            np.maximum.at(self._high[i], pair, last[i])

    def _add_cells(self, pair, first, last, out) -> None:
        shape, K = np.array(self.X.shape), self.X.n_cells
        a = np.maximum(np.column_stack(first), 0)
        b = np.minimum(np.column_stack(last), shape - 1)
        count = np.prod(np.maximum(b - a + 1, 0), axis=1)
        leaves = np.any(np.column_stack(out), axis=1)
        row = np.repeat(np.arange(pair.size), count)
        left = np.arange(row.size) - np.repeat(np.cumsum(count) - count, count)
        cell, step = np.zeros(row.size, np.int64), 1
        for j in range(len(shape) - 1, -1, -1):
            left, here = np.divmod(left, (b - a + 1)[row, j])
            cell += (a[row, j] + here) * step
            step *= int(shape[j])
        inside = (count == 1) & ~leaves
        key = np.concatenate([pair[row] * (K + 1) + cell, pair[leaves] * (K + 1) + K])
        hits = np.concatenate(
            [
                np.column_stack([inside[row], np.ones(row.size)]).astype(np.int64),
                np.column_stack([count[leaves] == 0, np.ones(leaves.sum())]).astype(np.int64),
            ]
        )
        self._blocks.append(_joined([(key, hits)]))

    # ------------------------------------------------------------------ the model
    def n_bounds(self, unseen: str = "joint") -> int:
        """How many bounds the risk is split over."""
        K, extra = self.X.n_cells, int(unseen == "joint")
        if self.product == "intervals":
            return 2 * self.total.size * (K + 1)
        return self.total.size * sum(2 * (m + 1) + extra for m in self.X.shape)

    def model(self, alpha: float, order=None, unseen: str | None = None):
        """The finite model; with probability at least :math:`1 - \\alpha` over the transitions all
        its bounds hold. ``unseen``, for the slices that no interval of the pair meets:

        - ``"each"``: eq. (22b) of the source for each of them (default for ``"intervals"``);
        - ``"joint"``: the same, and one bound for all slices outside the range of what was seen
          together (default for ``product="factored"``);
        - ``"zero"``: probability 0. **No confidence**; for comparison with the source only."""
        flat = self.product == "intervals"
        unseen = ("each" if flat else "joint") if unseen is None else unseen
        if unseen not in UNSEEN or (flat and unseen == "joint"):
            raise ValueError(f"unseen must be one of {UNSEEN}; 'joint' needs product='factored'")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        beta, N = alpha / self.n_bounds(unseen), self.total

        def missed(b):  # nothing seen in N transitions
            return np.where(N > 0, -np.expm1(np.log(b) / np.maximum(N, 1)), 1.0)

        rest = 1.0 * (N == 0) if unseen == "zero" else missed(beta)
        total = np.minimum(2 * missed(beta / 2), 1.0) if unseen == "joint" else None
        K, P = self.X.n_cells, self.U.n_cells
        if self.product == "intervals":
            key, hits = _joined(self._blocks)
            self._blocks = [(key, hits)]
            pair, cell = np.divmod(key, K + 1)
            low, high = _bounds(*hits.T, N[pair], beta)
            ptr = np.append(0, np.cumsum(np.append(np.bincount(pair, minlength=N.size), 0)))
            first = np.append(np.arange(K + 1) * P, K * P + 1)
            return SharedRowTransitions(
                K + 1, ptr, cell, low, high, np.append(rest, 1.0), first, np.arange(K * P + 1)
            )
        marginals = []
        for i, m in enumerate(self.X.shape):
            inside, meets = self._inside[i], np.cumsum(self._change[i], axis=1)
            meets[:, -1] = self._leaves[i]
            listed = meets > 0
            if unseen == "joint":  # gaps in the range are not outside of it
                t = np.arange(m + 1)
                listed |= (t >= self._low[i][:, None]) & (t <= self._high[i][:, None]) & (t < m)
            pair, k = np.nonzero(listed)
            low, high = _bounds(inside[pair, k], meets[pair, k], N[pair], beta)
            count = np.bincount(pair, minlength=N.size)
            marginals.append(_with_outside(meets.shape[1], count, k, low, high, rest, total))
        pairs = np.arange(K * P + 1)
        rows = np.repeat(pairs[:, None], self.X.ndim, axis=1)
        return ProductTransitions(
            K + 1, P, marginals, pairs, rows, _grid_states(self.X.shape), order
        )

    def abstraction(
        self, system, alpha: float, order=None, unseen: str | None = None
    ) -> Abstraction:
        """The model with its relation to ``system``, the record of the system that the
        transitions come from (its dynamics are not read; they serve simulations and
        :func:`ddma.core.check_relation`): an :class:`~ddma.core.Abstraction`. ``unseen`` as in
        :meth:`model`; ``"zero"`` is refused, as it proves nothing."""
        if unseen == "zero":
            raise ValueError("unseen='zero' has no confidence: use model() to compare")
        if not has(system, StochasticDynamics) or getattr(system, "n_w", 0):
            raise TypeError("needs a random system without a worst-case disturbance")
        if system.n_x != self.X.ndim:
            raise ValueError(f"the grid has {self.X.ndim} axes, the system {system.n_x} states")
        _check_inputs(self.U, system.input_space)
        model = self.model(alpha, order, unseen)

        def guarantee(relation):
            return Guarantee(
                RelationHolds(relation),
                confidence=1.0 - alpha,
                sources=(
                    Citation(SOURCE, "Thm. 5.5, Cor. 5.6"),
                    Citation("badings2025probabilistic", "Def. 7 (the relation)"),
                ),
                results=(RESULT, "R-0096"),
                note="needs the given slopes, noise independent between coordinates and "
                "transitions, and states and inputs chosen before the transitions were recorded; "
                "the confidence is about the transitions and is not multiplied with any "
                "probability",
            )

        method = Method(
            "ddma.methods.sampled_product",
            parameters={
                "alpha": alpha,
                "product": self.product,
                "transitions": int(self.total.sum()),
            },
        )
        return _record(system, self.X, self.U, KIND, model, Precision(), guarantee, method)
