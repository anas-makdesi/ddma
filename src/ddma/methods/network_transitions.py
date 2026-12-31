"""Finite transition systems from network models (Yang, Mo, Tran and Xiang 2024).

[yang2024transition] turns a trained network :math:`x^+ = N(x, u)` into a finite transition system
in two steps:

1. **Cells where the data are** (:func:`entropy_partition`): halve the box of states again and
   again, along its longest side, as long as this raises the Shannon entropy of the share of
   samples per cell by at least a threshold (their eqs. (2)-(4), (9)-(11), Algorithm 1).
2. **Transitions by reachable sets** (:func:`cell_transitions`): an edge from cell :math:`i` to cell
   :math:`j` when the image of cell :math:`i` meets cell :math:`j` (Algorithm 2, eq. (12)).

The source then deletes loops :math:`i \\to i` by counting samples (Def. 6, Assumption 2) and checks
formulas of computation tree logic (CTL) on the graph.

What ddma does differently, so that an answer about the graph is one about the model (R-0118):

- **The cells cover the box** and one more state stands for everything outside. The authors' code
  deletes halves without samples, and runs that enter the deleted part are missed.
- **An edge is left out only if it is proven impossible**, with affine bounds of the network on
  sub-boxes of the cell. An edge is confirmed when a point of cell :math:`i` is known that the
  model, with its error, can send to cell :math:`j`; an edge that is neither is kept, and counted
  in :attr:`CellTransitions.undecided`.
- **A model error is added to the images.** With a
  :class:`~ddma.methods.neural_abstraction.NeuralAbstraction` the graph holds for the system the
  network was trained on, not only for the network. Proposition 1 of the source gives this only
  for a cell whose whole image lies inside one cell.
- **A loop is not deleted.** :func:`leaving_proof` proves that no run stays in a set of cells for
  ever, from a direction in which every step moves by at least :math:`\\eta > 0`, and gives the
  largest number of steps in it; :func:`leaving_sets` finds large sets with such a proof. The CTL
  check (:mod:`ddma.synthesis.ctl`) uses the proofs.

Inputs :math:`u` of the network are values in a box that nobody chooses (the source's external
input), one box per abstract input; a controller chooses among several abstract inputs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..core.finite_model.finite import ExplicitTransitions
from ..core.finite_model.multiresolution import AdaptiveBoxPartition
from ..core.finite_model.random_abstraction import CellOrOutside
from ..core.geometry.sets import IndexSet
from ..core.goal.progress import ProgressFact
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    RelationHolds,
    SpecificationSatisfied,
)
from ..core.relation.relations import Equal, InputPoints, Relation
from ..core.system.systems import FiniteTransitionSystem, with_output
from .neural_network import NeuralNetwork, _open_ends

__all__ = [
    "CellTransitions",
    "EntropyPartition",
    "LeavingProof",
    "SafeCells",
    "cell_transitions",
    "entropy_partition",
    "leaving_proof",
    "leaving_sets",
]

RESULT = "R-0118"
SOURCE = Citation("yang2024transition", "Defs. 1, 6, Algs. 1, 2, Prop. 1")
REFINEMENT = Citation("reissig2017feedback", "Def. V.2, Thm. VI.3")
_SAME = Assumption(
    "same_system",
    "every step of the concrete system from a state of the box, under an input of the input set, "
    "lies in the bounds of the model, and every state, also outside the box, has a next state",
)
_MARGIN = 1e-12  # added to every image, relative to its size


# ------------------------------------------------------------------------------ cells
@dataclass(frozen=True, eq=False)
class EntropyPartition:
    """What :func:`entropy_partition` finds: the ``partition`` and the number of samples in each
    cell (``counts``)."""

    partition: AdaptiveBoxPartition
    counts: np.ndarray

    @property
    def entropy(self) -> float:
        """The Shannon entropy (base 2) of the share of samples per cell."""
        p = self.counts[self.counts > 0] / self.counts.sum()
        return float(-(p * np.log2(p)).sum())

    @property
    def occupied(self) -> np.ndarray:
        """The cells with at least one sample (the only ones the authors' code keeps)."""
        return self.counts > 0

    @property
    def occupied_volume(self) -> float:
        """The share of the box that the occupied cells cover."""
        lo, hi = self.partition.cell_boxes(np.arange(self.partition.n_cells))
        v = np.prod(hi - lo, axis=1)
        return float(v[self.occupied].sum() / v.sum())


def entropy_partition(
    samples, lo, hi, *, gain: float, min_side: float, cut_empty: bool = True, scale=None
) -> EntropyPartition:
    """Cells that are small where the samples are dense ([yang2024transition], Algorithm 1).

    Start from the box ``[lo, hi]`` and halve a cell at the middle of its longest side when this
    raises the entropy of the shares of samples per cell by at least ``gain`` and the side is longer
    than ``min_side``. With :math:`n_1, n_2` samples in the halves and :math:`n` samples in all, the
    rise is :math:`(n_1 \\log_2 (1 + n_2 / n_1) + n_2 \\log_2 (1 + n_1 / n_2)) / n`, the change of
    eq. (3) [elementary]. (Eq. (11) as printed divides by the samples of the cell; the authors' code
    compares the change of eq. (3).) It depends on the cell alone, so the order does not matter.

    - ``samples``: states (k, n); those outside the box are not used;
    - ``cut_empty``: when one half has no sample the rise is 0. True: cut all the same and go on
      with the other half, as the authors' code does; False: stop, as Algorithm 1 says;
    - ``scale``: units per axis, by which sides are divided before they are compared (default 1).

    The cells are half-open, so each sample is counted once."""
    X = np.atleast_2d(np.asarray(samples, float))
    part = AdaptiveBoxPartition.from_box(lo, hi)
    if X.shape[1] != part.ndim:
        raise ValueError(f"samples must be rows of {part.ndim} coordinates")
    if not gain > 0:
        raise ValueError("gain must be positive")
    if cut_empty and not min_side > 0:
        raise ValueError("cut_empty needs min_side > 0, or a cell with one sample is cut for ever")
    unit = np.ones(part.ndim) if scale is None else np.asarray(scale, float).reshape(part.ndim)
    X = X[part.covers(X)]
    total = len(X)
    if not total:
        raise ValueError("no sample lies in the box")
    live = np.zeros(1, dtype=np.intp)  # cells that may still be cut
    while live.size:
        where = part.index_of(X)
        a, b = part.cell_boxes(live)
        side = (b - a) / unit
        axis = side.argmax(axis=1)
        long = np.take_along_axis(side, axis[:, None], 1)[:, 0] > min_side
        mid = np.take_along_axis(0.5 * (a + b), axis[:, None], 1)[:, 0]
        slot = np.full(part.n_cells, -1)
        slot[live] = np.arange(live.size)
        at = slot[where]
        x, at = X[at >= 0], at[at >= 0]
        upper = x[np.arange(len(x)), axis[at]] >= mid[at]
        n2 = np.bincount(at[upper], minlength=live.size)
        n1 = np.bincount(at[~upper], minlength=live.size)
        both = (n1 > 0) & (n2 > 0)
        u, v = np.maximum(n1, 1), np.maximum(n2, 1)
        rise = np.where(both, n1 * np.log2(1 + v / u) + n2 * np.log2(1 + u / v), 0.0) / total
        cut = long & (n1 + n2 > 0) & (np.where(both, rise >= gain, cut_empty))
        fresh = np.zeros(0, dtype=np.intp)
        for i in range(part.ndim):  # all cuts along one axis at once; cell q becomes q, q + 1
            q = live[cut & (axis == i)]
            if q.size:
                part = part.split(q, axes=[i])
                fresh, live = (r + np.searchsorted(q, r) for r in (fresh, live))
                q = q + np.arange(q.size)
                fresh = np.sort(np.concatenate([fresh, q, q + 1]))
        live = fresh
    counts = np.bincount(part.index_of(X), minlength=part.n_cells)
    return EntropyPartition(part, counts)


# ------------------------------------------------------------------------ transitions
def _inputs(model, n, inputs):
    """The input boxes ``(lo, hi)`` (|P|, n_u); without inputs one box with no axis."""
    m = _n_in(model) - n
    if inputs is None:
        if m:
            raise ValueError(f"the model has {m} inputs: give the input boxes")
        return np.zeros((1, 0)), np.zeros((1, 0))
    lo, hi = inputs
    lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
    if lo.shape != hi.shape or lo.shape[1] != m or np.any(lo > hi):
        raise ValueError(f"the input boxes must be rows of {m} coordinates with lo <= hi")
    return lo, hi


def _n_in(model) -> int:
    net = getattr(model, "network", model)
    return int(net.n_in)


def _images(model, lo, hi):
    """Boxes that contain the images, with a margin for rounding; an end that is not a number is
    infinite."""
    a, b = _open_ends(*model.box_bounds(lo, hi))
    return a - _MARGIN * (1 + np.abs(a)), b + _MARGIN * (1 + np.abs(b))


def _widest(model, lo, hi, weight):
    """Per box the axis along which halving helps most: where the affine bounds of the outputs
    vary most (relative to ``weight``, a length per output), else the longest side."""
    if hasattr(model, "linear_bounds"):
        B = model.linear_bounds(lo, hi)
        s = (np.abs(B.A_lo) + np.abs(B.A_hi) + np.abs(B.A_hi - B.A_lo)) / weight[:, None]
        s = np.where(np.isfinite(s), s, 0.0).sum(axis=1)  # outputs without bounds: any axis
        longest = (hi - lo) / (hi - lo).max(axis=1, keepdims=True)
        s = s + (1e-9 * s.max(axis=1, keepdims=True) + 1e-300) * longest
        return np.where(hi > lo, s, -1.0).argmax(axis=1)
    return (hi - lo).argmax(axis=1)


def _idle(model, lo, hi, y_lo, y_hi, weight, wide):
    """Per box whether halving the axes in ``wide`` gains nothing: with these axes shrunk to their
    midpoint every end of the image ``[y_lo, y_hi]`` stays the same up to 1e-6 of ``weight`` or is
    infinite even then. One of the pieces contains the midpoint, so it would keep the same edges
    (more of them might be confirmed, if the network jumps there)."""
    mid = 0.5 * (lo + hi)
    a, b = _images(model, np.where(wide, mid, lo), np.where(wide, mid, hi))
    with np.errstate(invalid="ignore"):  # inf - inf
        low = (a - y_lo <= 1e-6 * weight) | np.isinf(a)
        high = (y_hi - b <= 1e-6 * weight) | np.isinf(b)
    return (low & high).all(axis=1)


def _point_width(model):
    """Per output how wide the set of next values at one point is: 0 for a network, the width of
    the disturbance for a model that has one, else inf (the box of the point is the set)."""
    if isinstance(model, NeuralNetwork):
        return 0.0
    D = getattr(model, "disturbance", None)
    return np.inf if D is None else np.asarray(D.hi, float) - np.asarray(D.lo, float)


def _halve(lo, hi, axis):
    r = np.arange(len(lo))
    mid = 0.5 * (lo[r, axis] + hi[r, axis])
    left_hi, right_lo = hi.copy(), lo.copy()
    left_hi[r, axis], right_lo[r, axis] = mid, mid
    return np.vstack([lo, right_lo]), np.vstack([left_hi, hi])


@dataclass(frozen=True, eq=False)
class LeavingProof:
    """A proof that no run stays in a set of cells for ever (:func:`leaving_proof`).

    In every step from a state of the set, under every input of the abstract inputs ``inputs`` and
    every model error, :math:`c^\\top x` (``direction``) falls by at least ``step``
    (:math:`\\eta > 0`), and it varies by at most ``width`` over the set. So at most ``visit``
    :math:`= \\lfloor` width / step :math:`\\rfloor + 1` states in a row lie in the set
    (R-0118, item 4)."""

    states: np.ndarray
    inputs: np.ndarray
    direction: np.ndarray
    step: float
    width: float

    @property
    def visit(self) -> int:
        """The largest number of consecutive states of a run in the set."""
        return int(np.floor(self.width / self.step * (1 + 1e-9))) + 1

    @property
    def fact(self) -> ProgressFact:
        """The proof as a progress fact for the solvers (R-0061)."""
        return ProgressFact(
            self.states,
            self.inputs,
            "computed",
            True,
            statement=(
                f"c x falls by at least {self.step:.3g} in every step from the cells and varies "
                f"by at most {self.width:.3g} over them, so at most {self.visit} states in a row "
                "lie in them"
            ),
            parameters={
                "direction": self.direction.tolist(),
                "decrease": self.step,
                "steps": self.visit,
            },
            source="ddma.methods.network_transitions.leaving_proof",
        )


@dataclass(frozen=True, eq=False)
class CellTransitions:
    """The finite transition system of a network model on a partition (:func:`cell_transitions`).

    States :math:`0, \\dots, K - 1` are the cells of ``partition`` and :math:`K` is everything
    outside its box. ``possible`` (K + 1, |P|, K + 1): the edges, all that could not be ruled out.
    ``confirmed``: the edges for which a point of the cell is known that the model with its error
    and disturbance sends there: no finer computation removes them. (Up to rounding: where an image
    only touches a cell, an edge may be marked although the point just misses it.) From
    the state outside every edge is possible, as nothing is known there. ``n_boxes`` counts the
    boxes on which the model was bounded."""

    model: object
    partition: object
    input_lo: np.ndarray
    input_hi: np.ndarray
    possible: np.ndarray
    confirmed: np.ndarray
    n_boxes: int
    _cache: dict = field(default_factory=dict, init=False, repr=False)

    @property
    def outside(self) -> int:
        """The state that stands for everything outside the box."""
        return int(self.partition.n_cells)

    @property
    def undecided(self) -> int:
        """Edges from cells that are neither ruled out nor confirmed: they are kept."""
        return int((self.possible & ~self.confirmed)[: self.outside].sum())

    @property
    def transitions(self) -> ExplicitTransitions:
        """The edges in the finite contract of ddma, on which every solver runs."""
        if "ft" not in self._cache:
            n, p, _ = self.possible.shape
            rows = self.possible.reshape(n * p, n)
            ptr = np.concatenate([[0], np.cumsum(rows.sum(axis=1))])
            enabled = np.ones((n, p), bool)
            self._cache["ft"] = ExplicitTransitions(enabled, ptr, np.nonzero(rows)[1])
        return self._cache["ft"]

    @property
    def assumptions(self) -> tuple:
        """What the edges rest on: the proven error of the model, if it stands for another
        system."""
        make = getattr(self.model, "assumption", None)
        return () if make is None else (make(),)

    def mask(self, cells) -> np.ndarray:
        """The mask over all states (the outside too) of a list of cells or of a mask over the
        cells."""
        cells = np.asarray(cells)
        out = np.zeros(self.outside + 1, bool)
        if cells.dtype == bool:
            if cells.shape != (self.outside,):
                raise ValueError(f"a mask over the cells has {self.outside} entries")
            out[: self.outside] = cells
        else:
            cells = np.atleast_1d(cells).astype(int)
            if cells.size and (cells.min() < 0 or cells.max() >= self.outside):
                raise ValueError(f"cell numbers lie in 0..{self.outside - 1}")
            out[cells] = True
        return out

    def leaving_proofs(self, cells=None, **options) -> list:
        """:func:`leaving_proof` for every single cell that has an edge to itself (or for the
        given cells), without those for which none is found."""
        if cells is None:
            loop = np.einsum("ipi->ip", self.possible)[: self.outside].any(axis=1)
            cells = np.flatnonzero(loop)
        found = (leaving_proof(self, self.mask([int(q)]), **options) for q in cells)
        return [p for p in found if p is not None]

    def check(self, formula, propositions, *, progress: Sequence = ()):
        """Which cells satisfy a formula of computation tree logic: a
        :class:`~ddma.synthesis.ctl.CTLCheck` with a guarantee. In ``yes`` every state of the cell
        satisfies it, in ``no`` none does (R-0118, item 3).

        ``propositions``: per name the cells (numbers, or a mask) where it holds; it is false
        outside the box. ``progress``: proofs of :meth:`leaving_proofs` and
        :func:`leaving_sets`. All inputs are branches
        of the tree: "for all runs" means for all inputs. "For some run" is proven only where "for
        all runs" is, also where one of several inputs would do."""
        from ..synthesis.ctl import check_ctl

        progress = tuple(progress)
        labels = {name: self.mask(c) for name, c in dict(propositions).items()}
        facts = tuple(getattr(f, "fact", f) for f in progress)
        out = check_ctl(self.transitions, formula, labels, progress=facts)
        guarantee = Guarantee(
            SpecificationSatisfied(str(out.formula)),
            assumptions=(*self.assumptions, _SAME, *(f.assumption() for f in facts)),
            sources=(SOURCE, Citation("baier2008principles", "Thm. 7.76")),
            results=(RESULT,),
            note="for every state of a cell in yes, and for no state of a cell in no; double "
            "precision, not rounded outward",
        )
        return out.with_guarantee(guarantee)

    def as_abstraction(self, concrete) -> Abstraction:
        """The record between ``concrete``, a discrete-time system whose step the model encloses,
        and the finite system (R-0118, item 1).

        One abstract input: a simulation with the concrete system on the left and the cell of a
        state as its output; the inputs of the box are nobody's choice. Several input points: a
        feedback refinement, so that a controller of the finite system can be used on ``concrete``.
        That ``concrete`` is the system the model encloses is recorded as an assumption, not
        checked."""
        witness = CellOrOutside(self.partition)
        points = np.array_equal(self.input_lo, self.input_hi) and self.input_lo.shape[1] > 0
        if points:
            relation = Relation(
                "feedback_refinement", "concrete", None, witness=witness,
                interface=InputPoints(self.input_lo),
            )  # fmt: skip
            abstract = FiniteTransitionSystem(model=self.transitions)
        elif len(self.input_lo) == 1:
            labels = IndexSet(self.outside + 1)
            relation = Relation("simulation", "concrete", Equal(), witness=witness)
            concrete = with_output(concrete, labels, witness.abstract_state)
            abstract = FiniteTransitionSystem(model=self.transitions, output_space=labels)
        else:
            raise ValueError("several input boxes: no record for them, give input points")
        g = Guarantee(
            RelationHolds(relation),
            assumptions=(*self.assumptions, _SAME),
            sources=(SOURCE, REFINEMENT) if points else (SOURCE,),
            results=(RESULT,),
            note="double precision, not rounded outward",
        )
        return Abstraction(
            concrete, abstract, relation, (g,),
            Method(
                "ddma.network_transitions",
                sources=(SOURCE,),
                parameters={"n_cells": self.outside, "undecided": self.undecided},
            ),
        )  # fmt: skip


class SafeCells:
    """The largest set of cells in which a controller can keep the run for ever, inside the cells
    ``safe`` (a boolean mask over the cells), for abstract inputs that are points: the
    fixed point of the safety operator on :attr:`CellTransitions.transitions`
    ([tabuada2009verification], Thm. 6.6).

    ``winning`` (K,) and ``allowed`` (K, |P|): the cells and their inputs."""

    def __init__(self, abstraction: CellTransitions, safe):
        A = abstraction
        if not np.array_equal(A.input_lo, A.input_hi):
            raise ValueError("a controller needs input points, not input boxes")
        safe = np.asarray(safe)
        if safe.dtype != bool:
            raise TypeError("safe is a boolean mask over the cells, not cell numbers")
        r = A.transitions.safety(A.mask(safe))
        self.abstraction = A
        self.winning, self.allowed = r.winning[:-1], r.allowed[:-1]
        self.guarantee = Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=(*A.assumptions, _SAME),
            sources=(SOURCE, REFINEMENT, Citation("tabuada2009verification", "Thm. 6.6")),
            results=(RESULT,),
            note="from every state of a winning cell; double precision, not rounded outward",
        )

    def _cell(self, x):
        q = np.asarray(CellOrOutside(self.abstraction.partition).abstract_state(np.atleast_2d(x)))
        return q, np.append(self.winning, False)[q]

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in a winning cell."""
        return self._cell(x)[1]

    def safe_inputs(self, x) -> tuple:
        """``(u, has)``: per row of ``x`` the first allowed input of its cell (NaN: none)."""
        q, has = self._cell(x)
        u = np.full((len(q), self.abstraction.input_lo.shape[1]), np.nan)
        u[has] = self.abstraction.input_lo[self.allowed[q[has]].argmax(axis=1)]
        return u, has

    def safe_input(self, x):
        """The input at one state, or None outside the winning cells."""
        u, has = self.safe_inputs(x)
        return u[0] if has[0] else None


def cell_transitions(
    model, partition, *, inputs=None, max_boxes: int = 1_000_000, finest: float = 2.0**-10,
    points: int = 5, chunk: int = 4096,
) -> CellTransitions:  # fmt: skip
    """The edges between the cells of ``partition`` under ``model`` ([yang2024transition],
    Algorithm 2), with proofs in both directions.

    - ``model``: a :class:`~ddma.methods.neural_network.NeuralNetwork` (the network is the system),
      a :class:`~ddma.methods.neural_abstraction.NeuralAbstraction` in discrete time (a system
      within a proven error of the network), or anything with
      ``box_bounds`` on boxes of :math:`(x, u)` and ``n_in``, one output per state. Its box at a
      point is taken for the set of next values there, unless it has a ``disturbance`` (a
      :class:`~ddma.core.Box`) that says how wide this set is;
    - ``partition``: cells that are exactly boxes;
    - ``inputs``: ``(lo, hi)`` (|P|, n_u), a box of inputs per abstract input; an edge is possible
      when some input of the box may lead there. Equal rows are input points;
    - ``max_boxes``: budget (the boxes already waiting are still bounded). Then, and where every
      side that matters for the image is at most ``finest`` times that of the cell, edges stay
      undecided and are kept;
    - ``points``: points per axis tried first in each cell to confirm edges.

    Each cell (times its input box) is bounded on boxes that are halved as long as their image meets
    a cell that no point is known to reach."""
    if not getattr(partition, "cells_are_boxes", False):
        raise TypeError("the cells must be exactly boxes (cells_are_boxes)")
    if getattr(model, "continuous", False):
        raise ValueError("the network is a vector field: edges are steps in discrete time")
    if not 0 < finest < 1 or points < 1:
        raise ValueError("finest must lie between 0 and 1, and points be at least 1")
    K, n = partition.n_cells, partition.ndim
    u_lo, u_hi = _inputs(model, n, inputs)
    P = len(u_lo)
    c_lo, c_hi = partition.cell_boxes(np.arange(K))
    if not (np.all(np.isfinite(c_lo)) and np.all(np.isfinite(c_hi))):
        raise ValueError("the cells must be bounded")
    top, bottom = np.asarray(partition.hi, float), np.asarray(partition.lo, float)
    # a cell is half-open, [a, b), and closed at the upper end of the partitioned box
    c_end = np.where(c_hi >= top, np.nextafter(c_hi, np.inf), c_hi)
    weight = np.maximum((c_hi - c_lo).min(axis=0), 1e-300)
    point_width = _point_width(model)
    confirmed = np.zeros((K, P, K + 1), bool)
    kept = np.zeros((K, P, K + 1), bool)

    def reached(y_lo, y_hi):  # which cells (last: the outside) the boxes meet
        meets = np.ones((len(y_lo), K + 1), bool)
        for i in range(n):
            meets[:, :K] &= c_lo[:, i] <= y_hi[:, i, None]
            meets[:, :K] &= y_lo[:, i, None] < c_end[:, i]
        meets[:, K] = np.any((y_lo < bottom) | (y_hi > top), axis=1)
        meets[np.isnan(y_lo).any(axis=1) | np.isnan(y_hi).any(axis=1)] = True  # nothing is known
        return meets

    def confirm(z, pair):
        for s in range(0, len(z), chunk):
            q, p = np.divmod(pair[s : s + chunk], P)
            y_lo, y_hi = model.box_bounds(z[s : s + chunk], z[s : s + chunk])
            known = np.isfinite(y_lo).all(axis=1) & np.isfinite(y_hi).all(axis=1)
            # on a jump of the network the bounds span values that it does not take
            rounding = 4 * _MARGIN * (1 + np.maximum(np.abs(y_lo), np.abs(y_hi)))
            slack = 1e-6 * weight + np.minimum(rounding, 0.25 * weight)
            known &= (y_hi - y_lo <= point_width + slack).all(axis=1)
            hit = reached(y_lo, y_hi) & known[:, None]
            np.logical_or.at(confirmed, (q, p), hit)

    # one box per (cell, input), and a first set of points inside it
    Q, R = np.divmod(np.arange(K * P), P)
    lo, hi = np.hstack([c_lo[Q], u_lo[R]]), np.hstack([c_hi[Q], u_hi[R]])
    size = np.where(hi > lo, hi - lo, 1.0)
    pair = np.arange(K * P)
    moving = np.any(hi > lo, axis=0)
    shape = [points if m else 1 for m in moving]
    total = math.prod(shape)
    if total <= 1000:
        grid = (np.stack(np.unravel_index(np.arange(total), shape), axis=-1) + 0.5) / shape
    else:  # many dimensions: some of the points
        at = np.random.default_rng(0).integers(0, shape, (1000, len(shape)))
        grid = (at + 0.5) / shape
    for t in grid:
        confirm(lo + t * (hi - lo), pair)

    n_boxes = 0
    while pair.size:
        next_lo, next_hi, next_pair = [], [], []
        for s in range(0, pair.size, chunk):
            a, b, k = lo[s : s + chunk], hi[s : s + chunk], pair[s : s + chunk]
            y_lo, y_hi = _images(model, a, b)
            n_boxes += len(a)
            meets = reached(y_lo, y_hi)
            confirm(0.5 * (a + b), k)
            q, p = np.divmod(k, P)
            open_ = meets & ~confirmed[q, p]
            busy = open_.any(axis=1)
            wide = (b - a) > finest * size[k]
            small = ~wide.any(axis=1)
            small |= n_boxes + sum(map(len, next_pair)) >= max_boxes
            ask = np.flatnonzero(busy & ~small)
            if ask.size:
                same = (model, a[ask], b[ask], y_lo[ask], y_hi[ask], weight, wide[ask])
                small[ask] = _idle(*same)
            stop = busy & small
            np.logical_or.at(kept, (q[stop], p[stop]), open_[stop])
            go = busy & ~small
            if go.any():
                x, y = _halve(a[go], b[go], _widest(model, a[go], b[go], weight))
                next_lo.append(x)
                next_hi.append(y)
                next_pair.append(np.concatenate([k[go], k[go]]))
        if not next_pair:
            break
        lo, hi, pair = np.vstack(next_lo), np.vstack(next_hi), np.concatenate(next_pair)
    possible = np.ones((K + 1, P, K + 1), bool)
    possible[:K] = confirmed | kept
    sure = np.zeros_like(possible)
    sure[:K] = confirmed
    return CellTransitions(model, partition, u_lo, u_hi, possible, sure, n_boxes)


# ---------------------------------------------------------------------- leaving a cell
def _nearest_to_zero(D, rounds=200):
    """The point of the convex hull of the rows of ``D`` nearest to 0 (Gilbert's algorithm): a
    direction in which all rows point, if there is one."""
    x = D.mean(axis=0)
    for _ in range(rounds):
        v = D[np.argmin(D @ x)]
        d = x - v
        gap = float(x @ d)
        if gap <= 1e-9 * float(x @ x) or not d @ d > 0:
            break
        x = x - min(1.0, gap / float(d @ d)) * d
    return x


def _roots(A, cells, ups):
    """The boxes (cell times input box) of all pairs, cell by cell."""
    c_lo, c_hi = A.partition.cell_boxes(cells)
    i, j = np.divmod(np.arange(cells.size * ups.size), ups.size)
    return np.hstack([c_lo[i], A.input_lo[ups][j]]), np.hstack([c_hi[i], A.input_hi[ups][j]])


def _sampled_motion(A, lo, hi, k):
    """``k`` points in each box and the smallest and largest one-step motion of the state there
    (boxes, k, n)."""
    n = A.partition.ndim
    rng = np.random.default_rng(0)
    z = lo[:, None] + rng.random((len(lo), k, lo.shape[1])) * (hi - lo)[:, None]
    a, b = _images(A.model, z.reshape(-1, lo.shape[1]), z.reshape(-1, lo.shape[1]))
    x = z[..., :n]
    return a.reshape(x.shape) - x, b.reshape(x.shape) - x


def _falls(A, lo, hi, c, eta, max_boxes):
    """Per box ``[lo, hi]`` of (x, u): whether :math:`c^\\top (x^+ - x) \\le -\\eta` is proven on it
    (``eta``: one number per box), with at most ``max_boxes`` boxes for each."""
    model, n = A.model, A.partition.ndim
    pos, neg = np.maximum(c, 0.0), np.minimum(c, 0.0)
    ok = np.ones(len(lo), bool)
    used = np.zeros(len(lo), np.int64)
    root = np.arange(len(lo))
    while len(lo):
        if hasattr(model, "linear_bounds"):
            B, r = model.linear_bounds(lo, hi), 0.5 * (hi - lo)
            slope = np.einsum("j,kjd->kd", pos, B.A_hi) + np.einsum("j,kjd->kd", neg, B.A_lo)
            slope[:, :n] -= c * r[:, :n]
            m = 0.5 * (lo + hi)[:, :n]
            rise = B.b_hi @ pos + B.b_lo @ neg - m @ c + np.abs(slope).sum(axis=1)
            rise += _MARGIN * (1 + np.abs(B.b_hi) + np.abs(B.b_lo)).sum(axis=1)
            gap = np.einsum("j,kjd->kd", np.abs(c), np.abs(B.A_hi - B.A_lo))
            axis = np.where(hi > lo, np.abs(slope) + gap + 1e-12 * r, -1.0).argmax(axis=1)
        else:
            a, b = _images(model, lo, hi)
            rise = b @ pos + a @ neg - (lo[:, :n] @ pos + hi[:, :n] @ neg)
            axis = (hi - lo).argmax(axis=1)
        used += np.bincount(root, minlength=len(ok))
        open_ = ~(rise <= -eta[root])
        ok[root[open_ & (used[root] > max_boxes)]] = False
        open_ &= ok[root]
        root = np.concatenate([root[open_], root[open_]])
        lo, hi = _halve(lo[open_], hi[open_], axis[open_])
    return ok


def _unit(c, n):
    c = np.asarray(c, float).reshape(n)
    norm = float(np.linalg.norm(c))
    if not (np.isfinite(norm) and norm > 0):
        raise ValueError("a direction is a finite vector other than 0")
    return c / norm


def _slowest(low, high, c):
    """The smallest sampled decrease of :math:`c^\\top x` per box."""
    return -(high @ np.maximum(c, 0.0) + low @ np.minimum(c, 0.0)).max(axis=1)


def _width(A, cells, c):
    a, b = A.partition.cell_boxes(cells)
    pos, neg = np.maximum(c, 0.0), np.minimum(c, 0.0)
    return float((b @ pos + a @ neg).max() - (a @ pos + b @ neg).min())


def leaving_proof(
    abstraction: CellTransitions, states, *, inputs=None, direction=None, max_boxes: int = 5_000,
    points: int = 49,
) -> LeavingProof | None:  # fmt: skip
    """Prove that no run stays in the cells ``states`` (a mask) for ever while its inputs lie in the
    boxes ``inputs`` (a mask, default all): a :class:`LeavingProof`, or None when none is found.

    The proof is a direction :math:`c` with :math:`c^\\top (x^+ - x) \\le -\\eta < 0` for every
    state of the cells, every input and every model error, checked with bounds on boxes that are
    halved as long as needed (``max_boxes`` per cell and input). For differential equations and a
    union of boxes this is the condition of [batt2007model], Prop. 3. ``direction``: :math:`c`
    (default: the direction in which the slowest of ``points`` sampled states per cell moves
    fastest).
    :math:`\\eta` is 0.95 or else half of the slowest sampled motion. None says nothing
    about the runs: they may leave for another reason.

    This replaces the source's rule (Assumption 2: delete the loop of a cell in which no sampled
    run has more than a set number of states), which proves nothing about other runs."""
    A = abstraction
    K, n = A.outside, A.partition.ndim
    G = np.asarray(states, bool).ravel()
    if G.shape != (K + 1,) or not G.any() or G[K]:
        raise ValueError("states: a mask over all states, with some cell and not the outside")
    V = np.ones(len(A.input_lo), bool) if inputs is None else np.asarray(inputs, bool).ravel()
    if V.shape != (len(A.input_lo),) or not V.any():
        raise ValueError("inputs: a mask over the abstract inputs, not empty")
    cells, ups = np.flatnonzero(G), np.flatnonzero(V)
    lo, hi = _roots(A, cells, ups)
    low, high = _sampled_motion(A, lo, hi, points)
    if direction is None:
        c = -_nearest_to_zero(0.5 * (low + high).reshape(-1, n))
        norm = np.linalg.norm(c)
        if not (np.isfinite(norm) and norm > 0):  # no motion, or bounds that overflow
            return None
        c = _unit(c, n)
    else:
        c = _unit(direction, n)
    slowest = float(_slowest(low, high, c).min())
    for share in (0.95, 0.5):
        eta = share * slowest
        if eta > 0 and _falls(A, lo, hi, c, np.full(len(lo), eta), max_boxes).all():
            return LeavingProof(G, V, c, eta, _width(A, cells, c))
    return None


def leaving_sets(
    abstraction: CellTransitions, directions, *, max_boxes: int = 500, points: int = 25
) -> list:
    """For each direction :math:`c` the cells in which every step lowers :math:`c^\\top x`, under
    all inputs, as one :class:`LeavingProof` (directions without such a cell are left out).

    Proofs for single cells do not exclude a run that goes back and forth between two of them for
    ever; a proof for a set of cells does. ``directions``: rows, or a number of directions spread
    evenly (plane) or drawn at random (other dimensions)."""
    A = abstraction
    K, n = A.outside, A.partition.ndim
    if np.ndim(directions) == 0:
        k = int(directions)
        if n == 2:
            t = 2 * np.pi * np.arange(k) / k
            directions = np.stack([np.cos(t), np.sin(t)], axis=1)
        else:
            directions = np.random.default_rng(0).standard_normal((k, n))
    ups = np.arange(len(A.input_lo))
    lo, hi = _roots(A, np.arange(K), ups)
    low, high = _sampled_motion(A, lo, hi, points)
    out = []
    for c in np.atleast_2d(np.asarray(directions, float)):
        c = _unit(c, n)
        slow = _slowest(low, high, c).reshape(K, -1).min(axis=1)
        cells = np.flatnonzero(slow > 1e-9)
        if not cells.size:
            continue
        rows = (cells[:, None] * ups.size + ups).ravel()
        eta = np.repeat(0.5 * slow[cells], ups.size)
        ok = _falls(A, lo[rows], hi[rows], c, eta, max_boxes).reshape(cells.size, -1).all(axis=1)
        if ok.any():
            cells = cells[ok]
            step = 0.5 * float(slow[cells].min())
            G = A.mask(cells)
            out.append(LeavingProof(G, np.ones(ups.size, bool), c, step, _width(A, cells, c)))
    return out
