"""Verification of an unknown system from noisy data with Gaussian processes
(Skovbekk, Laurenti, Frew and Lahijanian 2025).

[skovbekk2025formal] studies a deterministic system with finitely many actions and noisy
measurements,

.. math::

    x_{t+1} = f(x_t, a_t), \\qquad y_t = x_t + v_t,

where :math:`f` is unknown and actions are chosen from the measurements in an unknown way. From
data :math:`(x, a, f(x, a) + v)` it learns every coordinate of :math:`f(\\cdot, a)` with a Gaussian
process, builds a finite model on a grid, and sorts the cells for a formula of probabilistic
computation tree logic (PCTL) into yes, no and undecided.

**What ddma changes, and why** (R-0124). The paper reads the probability that the learning error is
small as the probability of a transition and multiplies it over the steps of a run. But :math:`f` is
fixed: if the error is large at one step, it is just as large when the run comes back. The product
is then no lower bound (a cell can be given 0.96 although the answer is wrong for 20 % of the data
sets). Here one event of probability :math:`1 - \\delta` bounds all errors at all points
(:mod:`ddma.numerics.gp_confidence`). On that event the cells that a cell can reach are known for
certain, and every answer holds for sure. :math:`1 - \\delta` is the confidence of the guarantee,
not a probability inside the model.

- :class:`LearnedMap`: the processes of all coordinates and actions, as a successor oracle;
- :func:`learned_transitions`: the finite model, a :class:`LearnedTransitions` with
  :meth:`~LearnedTransitions.check`;
- :func:`confidence_levels`: the same for several :math:`\\delta`, and per cell the smallest one
  that gives an answer;
- :func:`printed_model`: the interval model as printed in the paper (Thm. 1, Prop. 4), for
  comparison only. It has no guarantee.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..core import Assumption, Citation, Guarantee
from ..core.finite import ExplicitTransitions
from ..core.finite_stochastic import IntervalTransitions
from ..core.guarantees import SpecificationSatisfied
from ..core.random_abstraction import _grid
from ..synthesis.pctl import FormulaCheck, check_formula

__all__ = [
    "LearnedMap",
    "LearnedTransitions",
    "confidence_levels",
    "learned_transitions",
    "printed_model",
]

RESULT = "R-0124"
SOURCE = Citation("skovbekk2025formal", "Secs. IV, V (Algs. 1 to 3)")
INSIDE = "inside"  # the proposition "in the box of the grid"


class LearnedMap:
    """The map :math:`x^+ = f(x, a)` with every coordinate learned by a process, as a successor
    oracle (:func:`ddma.core.oracles.build_oracle_abstraction`).

    ``processes``: one list per action with one process per coordinate
    (:class:`~ddma.numerics.gp_confidence.ConfidentGaussianProcess`, or
    :class:`~ddma.numerics.rkhs_regression.NoisyGaussianProcess` for errors with a sure bound).
    With ``joint=True`` there is one list only, and the processes are functions of (x, u) for
    inputs u of a continuous input set. ``parts``: parts per axis and cell for the ranges.
    ``offset``: known constants, one per coordinate, that were subtracted from the values before
    learning (the processes have mean 0 where there are no data)."""

    name = "Gaussian processes of the whole map"

    def __init__(self, processes, *, joint: bool = False, parts: int = 1, offset=None):
        self.processes = tuple(tuple(p) for p in ([processes] if joint else processes))
        self.joint, self.parts = bool(joint), int(parts)
        if not self.processes or len({len(p) for p in self.processes}) != 1:
            raise ValueError("every action needs one process per coordinate")
        n, dims = len(self.processes[0]), {g.dim for p in self.processes for g in p}
        if len(dims) != 1 or (dims != {n} if not joint else min(dims) < n):
            raise ValueError("each process must be a function of the state (joint: and the input)")

        self.offset = np.zeros(n) if offset is None else np.asarray(offset, float).ravel()
        if self.offset.shape != (n,) or not np.all(np.isfinite(self.offset)):
            raise ValueError("offset must hold one finite number per coordinate")

    @property
    def n_actions(self) -> int:
        """Number of actions (1 with ``joint``: the input is an argument)."""
        return len(self.processes)

    def box_image(self, lo, hi, u):
        """Boxes that contain :math:`f(x, a)` for all x of the boxes ``[lo, hi]`` (k, n). ``u``: the
        number of the action or, with ``joint``, the input point; one for all boxes or one row per
        box (k, m)."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        u = np.atleast_1d(np.asarray(u, float))
        u = np.broadcast_to(u, (len(lo), u.shape[-1]))
        if self.joint:
            tasks = [(0, slice(None), np.hstack([lo, u]), np.hstack([hi, u]))]
        else:
            if u.shape[1] != 1 or not np.all(np.isin(u, np.arange(self.n_actions))):
                raise ValueError(f"the action must be a number in 0..{self.n_actions - 1}")
            rows = [(int(a), np.flatnonzero(u[:, 0] == a)) for a in np.unique(u)]
            tasks = [(a, r, lo[r], hi[r]) for a, r in rows]
        ylo, yhi = np.empty(lo.shape), np.empty(lo.shape)
        for a, r, zlo, zhi in tasks:
            for i, g in enumerate(self.processes[a]):
                ylo[r, i], yhi[r, i] = g.box_range(zlo, zhi, self.parts)
        slack = 1e-12 * (1 + np.maximum(np.abs(ylo), np.abs(yhi)) + np.abs(self.offset))  # rounding
        return ylo + self.offset - slack, yhi + self.offset + slack

    def assumption(self) -> Assumption:
        """The assumptions of all processes as one. Its confidence is 1 minus the sum of their
        :math:`\\delta` (union bound), so the errors of different coordinates may depend on each
        other; the paper needs them independent."""
        each = [(a, i, g.assumption()) for a, p in enumerate(self.processes)
                for i, g in enumerate(p)]  # fmt: skip
        return Assumption(
            name="rkhs_norm_and_noise",
            statement="; ".join(f"f_{i}(., {a}): {s.statement}" for a, i, s in each)
            + (f"; after subtracting {self.offset.tolist()}" if self.offset.any() else ""),
            parameters={f"f_{i}_action_{a}": dict(s.parameters) for a, i, s in each},
            confidence=max(0.0, 1.0 - sum(1.0 - s.confidence for *_, s in each)),
            source=Citation("skovbekk2025formal", "Assumption 1, Prop. 1"),
            results=(RESULT,),
        )

    @property
    def sources(self) -> tuple:
        """Citations of the error bounds and of the method."""
        out = [SOURCE]
        for g in (g for p in self.processes for g in p):
            out += [c for c in g.sources if c not in out]
        return tuple(out)


def _successors(partition, ylo, yhi):
    """``(ptr, idx, leaves)``: the cells that meet each box, and which boxes reach outside the grid.
    A box that lies outside altogether meets no cell."""
    leaves = np.any((ylo < partition.lo) | (yhi > partition.hi), axis=1)
    a, b = np.maximum(ylo, partition.lo), np.minimum(yhi, partition.hi)
    meets = np.all(a <= b, axis=1)
    first, last = partition.box_to_cells(np.where(meets[:, None], a, partition.lo),
                                         np.where(meets[:, None], b, partition.lo))  # fmt: skip
    size = last - first + 1
    count = np.where(meets, np.prod(size, axis=1), 0)
    ptr = np.concatenate([[0], np.cumsum(count)])
    row = np.repeat(np.arange(len(count)), count)
    rest, idx, scale = np.arange(ptr[-1]) - ptr[row], np.zeros(ptr[-1], np.int64), 1
    for j in reversed(range(partition.ndim)):
        rest, digit = np.divmod(rest, size[row, j])
        idx += scale * (first[row, j] + digit)
        scale *= partition.shape[j]
    return ptr, idx, leaves


@dataclass(eq=False)
class LearnedTransitions:
    """The finite model of :func:`learned_transitions`.

    - ``partition``: the cells, states 0..K-1; state K is everything outside the box;
    - ``image_lo``, ``image_hi`` (K, actions, n): boxes that contain :math:`f(x, a)` for x in the
      cell;
    - ``transitions``: the successors of every (state, action). From outside a run may go anywhere;
    - ``assumptions``: what the boxes rest on."""

    partition: object
    image_lo: np.ndarray
    image_hi: np.ndarray
    transitions: ExplicitTransitions
    assumptions: tuple = ()
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def outside(self) -> int:
        """The number of the state for everything outside the box."""
        return self.partition.n_cells

    @property
    def model(self) -> IntervalTransitions:
        """The same as an interval model: probability in [0, 1] for every possible successor, 1 for
        a single one (the form in which the paper states its abstraction)."""
        if "model" not in self._cache:
            ptr, idx = self.transitions.rows()
            single = np.repeat(np.diff(ptr) == 1, np.diff(ptr))
            self._cache["model"] = IntervalTransitions(
                self.transitions.n_inputs, ptr, idx, single.astype(float), np.ones(len(idx))
            )
        return self._cache["model"]

    def mask(self, sets) -> np.ndarray:
        """The mask over all states of a union of boxes (a set with ``lo`` and ``hi``, or a list of
        them) that is made of whole cells, or of a mask over the cells. False outside, also for a
        box that reaches out of the grid (:meth:`check` takes such a box as possible there)."""
        return _mask(self.partition, sets)

    def _label(self, sets):
        """``(surely, possibly)`` over all states. They differ outside, if a box reaches out."""
        surely = self.mask(sets)
        if isinstance(sets, np.ndarray):
            return surely, surely
        boxes = sets if isinstance(sets, (list, tuple)) else [sets]
        possibly = surely.copy()
        possibly[-1] = any(
            np.any(np.asarray(S.lo, float) < self.partition.lo)
            or np.any(np.asarray(S.hi, float) > self.partition.hi)
            for S in boxes
        )
        return surely, possibly

    def check(self, formula, propositions: Mapping) -> FormulaCheck:
        """Which cells satisfy a PCTL formula (:mod:`ddma.synthesis.pctl`) for **every** way of
        choosing actions: in ``yes`` every state of the cell does, in ``no`` none does.

        ``propositions``: per name a set as in :meth:`mask`. Each state of the grid's box belongs
        to one cell (``partition.index_of``: a common face to the upper one), and a proposition
        holds at a state if its cell is in the set. A box may reach out of the grid; a mask over
        the cells stands for a set without states outside. The name ``inside`` is the box of the
        grid. The paper asks for runs that stay in it; write this into the formula, as in
        ``P>=0.95 [ (!O & inside) U D ]``, since a run that has left may come back."""
        labels = {name: self._label(s) for name, s in dict(propositions).items()}
        labels.setdefault(INSIDE, np.arange(self.outside + 1) < self.outside)
        found = check_formula(self.model, formula, labels)
        g = Guarantee(
            SpecificationSatisfied(str(found.formula)),
            assumptions=self.assumptions,
            sources=(SOURCE, Citation("lahijanian2015formal", "Def. 7, Sec. V")),
            results=(RESULT,),
            note="for every state of a cell in yes and for no state of a cell in no, whatever "
            "chooses the actions; double precision, not rounded outward",
        )
        return FormulaCheck(found.formula, found.yes, found.no, found.lower, found.upper, g)


def _mask(partition, sets) -> np.ndarray:
    K = partition.n_cells
    out = np.zeros(K + 1, bool)
    if isinstance(sets, np.ndarray):
        if sets.dtype != bool or sets.shape != (K,):
            raise ValueError(f"a mask holds one boolean per cell ({K})")
        out[:K] = sets
        return out
    lo, hi = partition.cell_boxes(np.arange(K))
    # rounded edges count as equal, measured by the smallest cell: outer cells can be huge
    tol = np.maximum(1e-9 * np.min(hi - lo, axis=0), 4 * np.spacing(np.maximum(abs(lo), abs(hi))))
    for S in sets if isinstance(sets, (list, tuple)) else [sets]:
        a, b = np.asarray(S.lo, float), np.asarray(S.hi, float)
        inside = np.all((lo >= a - tol) & (hi <= b + tol), axis=1)
        meets = np.all((lo < b - tol) & (hi > a + tol), axis=1)
        if np.any(meets & ~inside):
            raise ValueError(
                "a set cuts through cells: choose a grid whose edges contain its faces"
            )
        edge = tol.min(axis=0)
        reaches = np.all((partition.lo + edge < b) & (partition.hi - edge > a))
        if reaches and not np.any(inside):
            raise ValueError("a set inside the grid is thinner than a cell and holds none")
        out[:K] |= inside
    return out


def learned_transitions(learned, partition) -> LearnedTransitions:
    """The finite model of ``learned`` (a :class:`LearnedMap` with numbered actions, or any oracle
    with ``n_actions``, ``box_image`` and ``assumption``) on the cells of ``partition`` (a
    :class:`~ddma.RectangularPartition`).

    With the confidence of the assumption, every step :math:`x \\to f(x, a)` from a state of the box
    is a transition of the model between the cells (R-0124, item 4)."""
    X = _grid(partition)
    if getattr(learned, "joint", False):
        raise ValueError(
            "a map of (x, u) has no numbered actions; use "
            "ddma.core.oracles.build_oracle_abstraction"
        )
    K, m = X.n_cells, int(learned.n_actions)
    lo, hi = X.cell_boxes(np.arange(K))
    ylo, yhi = np.empty((K, m, X.ndim)), np.empty((K, m, X.ndim))
    for a in range(m):
        ylo[:, a], yhi[:, a] = learned.box_image(lo, hi, [a])
    ptr, idx, leaves = _successors(X, ylo.reshape(K * m, -1), yhi.reshape(K * m, -1))
    # add the outside as last successor where a box reaches it, and its own rows (anywhere)
    count = np.diff(ptr) + leaves
    full = np.concatenate([[0], np.cumsum(np.concatenate([count, np.full(m, K + 1)]))])
    out = np.empty(full[-1], np.int64)
    out[np.arange(len(idx)) + np.repeat(full[: K * m] - ptr[:-1], np.diff(ptr))] = idx
    out[full[1 : K * m + 1][leaves] - 1] = K
    out[full[K * m] :] = np.tile(np.arange(K + 1), m)
    transitions = ExplicitTransitions(np.ones((K + 1, m), bool), full, out)
    return LearnedTransitions(X, ylo, yhi, transitions, (learned.assumption(),))


def confidence_levels(make, partition, formula, propositions, deltas) -> tuple:
    """How sure each answer can be: the check of ``formula`` for several values of :math:`\\delta`.

    ``make(delta)`` returns the :class:`LearnedMap` from the *same* data with total failure
    probability ``delta``: all levels share kernel, regulariser, B, R and misfit, and a larger
    ``delta`` must not give any process a smaller one. Returns ``(yes, no)``, per
    state the smallest ``delta`` of ``deltas`` with this answer (1 where there is none).

    For one ``delta`` fixed before the data are seen, all its answers hold together with probability
    :math:`1 - \\delta`. The probability that some wrong answer gets a number at most
    :math:`\\delta` is at most :math:`\\delta`, for each value in ``deltas`` (R-0124, item 6)."""
    K = _grid(partition).n_cells
    yes, no = np.ones(K + 1), np.ones(K + 1)
    for d in sorted(deltas, reverse=True):
        found = learned_transitions(make(d), partition).check(formula, propositions)
        yes[found.yes], no[found.no] = d, d
    return yes, no


# ------------------------------------------------------------------ the model as printed
def printed_model(image_lo, image_hi, failure, partition) -> IntervalTransitions:
    """The interval model of [skovbekk2025formal], Thm. 1 with the margins of Prop. 4, **for
    comparison only: its probabilities do not bound those of the system** (R-0124, item 5).

    - ``image_lo``, ``image_hi`` (K, actions, n): boxes that contain the posterior mean on the cell;
    - ``failure(i, a, eps)`` -> (K, ...): for errors ``eps`` (K, ...) the bound on the probability
      that the error of coordinate i under action a exceeds ``eps`` somewhere in the cell;
    - ``partition``: a grid with K cells.

    Upper bound for a target cell apart from the image: the failure probability at the gap of the
    best coordinate. Lower bound for a target that contains the image: the product over the
    coordinates of 1 minus the failure probability at the margin. Else 0 and 1. (Prop. 4 prints the
    infimum over the two boundaries of the distance in coordinate i, which is 0 as soon as the
    projections overlap; this is the reading that its proof describes.) The state outside is
    absorbing."""
    X = _grid(partition)
    K, m, n = np.shape(image_lo)
    if K != X.n_cells:
        raise ValueError("one image per cell of the partition expected")
    lo, hi = X.cell_boxes(np.arange(K))
    lower, upper = np.zeros((K + 1, m, K + 1)), np.zeros((K + 1, m, K + 1))
    lower[K, :, K] = upper[K, :, K] = 1.0
    for a in range(m):
        # targets: the cells and, last, the whole box
        tlo, thi = np.vstack([lo, X.lo]), np.vstack([hi, X.hi])
        up, low = np.ones((K, K + 1)), np.ones((K, K + 1))
        for i in range(n):
            ylo, yhi = image_lo[:, a, i, None], image_hi[:, a, i, None]
            gap = np.maximum(tlo[None, :, i] - yhi, ylo - thi[None, :, i])
            up = np.minimum(up, np.where(gap > 0, failure(i, a, np.maximum(gap, 0.0)), 1.0))
            margin = np.minimum(ylo - tlo[None, :, i], thi[None, :, i] - yhi)
            low *= np.where(margin > 0, 1 - failure(i, a, np.maximum(margin, 0.0)), 0.0)
        lower[:K, a, :K], upper[:K, a, :K] = low[:, :K], up[:, :K]
        lower[:K, a, K], upper[:K, a, K] = 1 - up[:, K], 1 - low[:, K]
    return IntervalTransitions.from_dense(np.minimum(lower, upper), upper)
