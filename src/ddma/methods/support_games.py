"""Controllers that meet a temporal goal with probability 1, from the support of the noise alone
(Majumdar, Mallik, Schmuck and Soudjani 2024, #125, M4.18).

The method of `majumdar2024symbolic` for a random system :math:`x^+ = f(x, u, \\varsigma)` and an
:math:`\\omega`-regular goal:

1. **Abstraction** (Sec. 4.2). For each cell :math:`q` and input :math:`p`, the cells that *may* be
   next, and those that *must* be possible: every state of :math:`q` reaches them with a probability
   of at least some :math:`\\epsilon > 0`. Only the set of values the noise can take is used, never
   its probabilities (:func:`support_boxes`).
2. **Game** (Sec. 4.4). The opponent picks the state inside the cell, chance picks the noise
   (:func:`ddma.synthesis.almost_sure.almost_sure`). The cells won in this game form the inner set
   ``sure``: there the controller meets the goal with probability 1 (Thm. 4.7; ``R-0130``).
3. **Outer set** (Remark 3). With a helpful opponent the game gives ``possible``: from every other
   cell each controller fails with a positive probability, where leaving the grid counts as
   failure. The volume between the two sets is the *approximation error* of the source.

The source goes on with a second step for the states outside ``sure``: maximise the probability of
reaching ``sure``, with any method for that problem (Thm. 3.2). In ddma
:func:`ddma.synthesis.random_goals.automaton_bounds` does both steps at once on an interval model;
it needs the probabilities, and numbers cannot tell probability 1 from slightly less.

**Where ddma departs from the source.** For noise that is added to the state, the source takes as
*must* cells those that overlap :math:`D \\ominus (-R)`, the points that every state of the cell can
reach (:math:`R` a box around the successors without noise, :math:`D` the values of the noise). This
set is empty as soon as :math:`R` is wider than :math:`D`, also when a large cell is reached from
everywhere. ddma keeps every cell :math:`q'` that some noise value reaches from each :math:`r \\in
R`, with the value depending on :math:`r`; the source allows this in its condition for general
systems (Sec. 4.2). Its printed results come out in this way, and not with the formula
(:doc:`/methods/majumdar2024symbolic`)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.controller.refinement import _pick_point
from ..core.finite_model.random_abstraction import CellOrOutside, _check_inputs, _enabled
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box
from ..core.goal.labels import CellLabels, label_cells
from ..core.guarantee.builders import Scope
from ..core.guarantee.guarantees import Citation, Guarantee, SatisfiedWithProbability
from ..core.system.noise import GaussianNoise, IndependentNoise
from ..core.system.stochastic import StochasticSystem
from ..synthesis.almost_sure import AlmostSure, BoxSupport, almost_sure

__all__ = ["AlmostSureControl", "almost_sure_control", "support_boxes"]

SOURCE = "majumdar2024symbolic"
SCOPE = Scope(disturbance="bounded", random_noise="any")
#: relative margin for rounding: *may* sets grow by it, *must* sets shrink
MARGIN = 1e-12


def _noise_box(law) -> tuple:
    """``(lo, hi)`` of the closed box that is the support of the noise: every open box that meets
    it has a positive probability."""
    if isinstance(law, (IndependentNoise, GaussianNoise)) and law.components is not None:
        parts = [
            (c.mean, c.mean) if getattr(c, "std", 1.0) == 0 else (c.lower, c.upper)
            for c in law.components
        ]
        return tuple(np.array(parts, float).T)
    if isinstance(law, GaussianNoise) and isinstance(law.support, Box):
        if np.linalg.eigvalsh(law.cov).min() > 1e-12 * np.max(np.diag(law.cov)):
            return law.support.lo, law.support.hi
    raise TypeError(
        "the noise must be known and able to take every value of a box: independent coordinates, "
        "or a Gaussian with a covariance matrix of full rank, cut off to a box or not at all"
    )


def _times(s, v):
    """``s * v`` with ``0 * inf = 0``."""
    with np.errstate(invalid="ignore"):
        return np.where(s == 0, 0.0, s * v)


def _cell_range(edges, lo, hi, cut_lo: bool, cut_hi: bool) -> tuple:
    """``(first, last)``: the half-open cells between ``edges`` with an upper end above ``lo`` and
    a lower end below ``hi``, as indices that may lie outside the grid. ``cut_lo``, ``cut_hi``: the
    state stays on this end of the grid, so the outermost cell has no end there."""
    n = edges.size - 1
    first = np.searchsorted(edges, lo, "right") - 1
    last = np.searchsorted(edges, hi, "left") - 1
    if cut_hi:
        first = np.minimum(first, n - 1)
        last = np.minimum(last, n - 1)
    if cut_lo:
        first = np.maximum(first, 0)
        last = np.maximum(last, 0)
    return first, last


def support_boxes(system, X, U, *, enabled=None) -> BoxSupport:
    """The *may* and the *must* cells of every cell and input (`majumdar2024symbolic`, eq. (8)).

    - ``system``: a :class:`~ddma.core.StochasticSystem` made with
      :meth:`~ddma.core.StochasticSystem.from_nominal`,
      :math:`x^+ = f_0(x, u, w) + s(x, u, w) \\odot \\varsigma`, with a box around :math:`f_0`
      over a cell. The noise must be able to take every value of a box: independent coordinates,
      or a Gaussian of full rank, both also without a cut-off;
    - ``X``: a :class:`~ddma.core.RectangularPartition`; ``U``: the partition of the inputs. The
      sets hold for all inputs of an input cell and for every disturbance;
    - ``enabled`` (cells, inputs): which inputs may be used in which cell (default: all).

    Let :math:`f_0` range over :math:`[m_1, m_2]` and :math:`s` over :math:`[s_1, s_2]`, and let the
    noise take the values :math:`[a, b]`, per coordinate. A cell :math:`[l, h)` is in the *must* set
    when, in every coordinate, :math:`l < m_1 + \\min(s_1 b, s_2 b)` and
    :math:`h > m_2 + \\max(s_1 a, s_2 a)`: whatever the state, the input and the disturbance, some
    noise value leads into the cell (``R-0130``, item 1). A pair that may leave the grid is
    closed to the controller. If the system stays on the boundary of its domain (``clip_to``) and
    the grid ends there, it never leaves on this side. Ranges are widened by 1e-12
    for rounding, except at the outer edges of the grid, where a range may end exactly: that the
    grid is not left holds up to rounding of the computed range. The bounds of all pairs must be
    finite, also of those switched off."""
    if not isinstance(system, StochasticSystem):
        raise TypeError("system must be a StochasticSystem")
    if not isinstance(X, RectangularPartition):
        raise TypeError("X must be a RectangularPartition (use ListedSupport for other cells)")
    SCOPE.require(system)
    form = system._form("support_boxes")
    if not form.has_range:
        raise TypeError("the system must bound its noise-free successor over a cell (nominal_box)")
    enabled = _enabled(enabled, X, U)
    _check_inputs(U, system.input_space)
    a, b = _noise_box(system.law)
    n_q, n_p, n = X.n_cells, U.n_cells, X.ndim
    q, p = np.divmod(np.arange(n_q * n_p), n_p)
    cell = (*X.cell_boxes(q), *U.cell_boxes(p))
    m1, m2 = (np.asarray(v, float) for v in form.nominal_box(*cell))
    s1, s2 = form.scale_bounds(*cell)
    if not all(np.all(np.isfinite(v)) for v in (m1, m2, s1, s2)):
        raise ValueError("the bounds on the noise-free successor and on the scale must be finite")
    if not np.all(m1 <= m2) or not np.all(s1 <= s2) or np.any(s1 < 0):
        raise ValueError("the bounds over a cell must satisfy lo <= hi, and 0 <= lo for the scale")
    widest = (m1 + np.minimum(_times(s1, a), _times(s2, a)),
              m2 + np.maximum(_times(s1, b), _times(s2, b)))  # fmt: skip
    common = (m2 + np.maximum(_times(s1, a), _times(s2, a)),
              m1 + np.minimum(_times(s1, b), _times(s2, b)))  # fmt: skip
    ends = np.abs(np.stack([m1, m2, *widest, *common]))
    margin = MARGIN * (1 + np.where(np.isfinite(ends), ends, 0.0).max(axis=0))
    may, must = np.empty((2, n_q * n_p, n), np.int64), np.empty((2, n_q * n_p, n), np.int64)
    leaves, left = np.zeros((2, n_q * n_p), bool)
    D = form.clip_to
    for i, edges in enumerate(X.edges):
        cut = (False, False)
        if D is not None:
            if D.lo[i] > edges[0] or D.hi[i] < edges[-1]:
                raise ValueError("the grid must lie in the box on whose boundary the state stays")
            cut = (D.lo[i] == edges[0], D.hi[i] == edges[-1])
        t = margin[:, i]
        may[0, :, i], may[1, :, i] = _cell_range(
            edges, widest[0][:, i] - t, np.nextafter(widest[1][:, i] + t, np.inf), *cut
        )
        must[0, :, i], must[1, :, i] = _cell_range(
            edges, common[0][:, i] + t, common[1][:, i] - t, *cut
        )
        # leaves: some state can be thrown beyond this end of the grid; left: every state can. No
        # margin in the first: a range that ends exactly on the outer edge does not leave
        if not cut[0]:
            leaves |= widest[0][:, i] < edges[0]
            left |= common[0][:, i] + t < edges[0]
        if not cut[1]:
            leaves |= widest[1][:, i] > edges[-1]
            left |= common[1][:, i] - t > edges[-1]
    top = np.array(X.shape) - 1
    boxes = [
        (np.maximum(first, 0).reshape(n_q, n_p, n), np.minimum(last, top).reshape(n_q, n_p, n))
        for first, last in (may, must)
    ]
    nothing = np.any(boxes[0][1] < boxes[0][0], axis=-1)
    off = ~enabled | nothing
    return BoxSupport(
        X.shape,
        *boxes,
        closed=off | leaves.reshape(n_q, n_p),
        lost=off | left.reshape(n_q, n_p),
    )


@dataclass(frozen=True, eq=False)
class AlmostSureControl:
    """What :func:`almost_sure_control` returns, per cell of ``partition``.

    - ``sure`` (mask): from every state of the cell the controller meets the goal with probability
      1, whatever the disturbance does;
    - ``possible`` (mask): from every state of the other cells, every controller with these inputs
      fails with a positive probability, also with a memory of its own. A run that leaves the grid
      counts as failed;
    - ``game``, ``helped``: the two results behind them (:class:`~ddma.synthesis.AlmostSure`);
    - ``sets``: the sets behind the propositions; ``guarantee``: the claim about ``sure``.

    The controller remembers a state of the automaton ``game.automaton``, which is passed in and
    out; it starts in 0."""

    system: StochasticSystem
    partition: RectangularPartition
    inputs: object
    sets: dict
    sure: np.ndarray
    possible: np.ndarray
    game: AlmostSure
    helped: AlmostSure
    guarantee: Guarantee

    def _volume(self, mask) -> float:
        lo, hi = self.partition.cell_boxes(np.flatnonzero(mask))
        return float(np.prod(hi - lo, axis=1).sum())

    @property
    def error(self) -> float:
        """The volume of the cells that are possible but not sure."""
        return self._volume(self.possible & ~self.sure)

    def volumes(self) -> tuple:
        """The volumes of ``sure`` and ``possible``."""
        return self._volume(self.sure), self._volume(self.possible)

    def _cell(self, x) -> int:
        q = CellOrOutside(self.partition).abstract_state(np.ravel(x))
        return -1 if q == self.partition.n_cells else int(q)

    def propositions(self, x) -> set:
        """The propositions that are true at the state ``x``."""
        q = self._cell(x)
        return {
            a
            for a, A in self.sets.items()
            if (q >= 0 and A[q] if isinstance(A, np.ndarray) else np.all(A.contains(np.ravel(x))))
        }

    def choose(self, x, memory: int = 0, pick: str = "center", rng=None) -> tuple:
        """``(u, next memory)`` at the state ``x``; ``(None, memory)`` where nothing is won."""
        q = self._cell(x)
        p = -1 if q < 0 or memory < 0 else int(self.game.policy[q, memory])
        if p < 0:
            return None, memory
        after = self.game.next_memory(memory, self.propositions(x))
        return np.atleast_1d(_pick_point(self.inputs.cell(p), pick, rng)), after

    def closed_loop(self, x0, rng, steps: int, disturbance=None, pick: str = "center") -> tuple:
        """One simulated run ``(states, memories, inputs)`` of at most ``steps`` steps."""
        xs, memory, us = [np.asarray(x0, float).ravel()], [0], []
        for t in range(steps):
            u, s = self.choose(xs[-1], memory[-1], pick, rng)
            if u is None:
                break
            w = None if disturbance is None else disturbance(t, xs[-1], u)
            xs.append(np.ravel(self.system.sample_step(rng, xs[-1], u, w)))
            memory.append(s)
            us.append(u)
        return np.array(xs), np.array(memory), np.array(us)


def _labels(X, sets: Mapping) -> CellLabels:
    """The propositions per cell; open where a cell lies only partly in a set."""
    inside = np.zeros((X.n_cells, len(sets)), bool)
    outside = inside.copy()
    for i, (name, A) in enumerate(sets.items()):
        if isinstance(A, np.ndarray):
            if A.dtype != bool or A.shape != (X.n_cells,):
                raise ValueError(f"the mask {name!r} must hold one boolean per cell")
            inside[:, i], outside[:, i] = A, ~A
        else:
            one = label_cells(X, {name: A})
            inside[:, i], outside[:, i] = one.inside[:, 0], one.outside[:, 0]
    return CellLabels(tuple(sets), inside, outside)


def almost_sure_control(
    system, X, U, automaton, sets: Mapping, *, enabled=None, specification: str = ""
) -> AlmostSureControl:
    """Meet a temporal goal with probability 1 (module docstring).

    ``system``, ``X``, ``U`` and ``enabled`` as in :func:`support_boxes`; ``automaton``: a
    deterministic automaton of the goal (any acceptance condition); ``sets``: name of a proposition
    to a set of states, or to a mask over the cells that says exactly which ones belong to it. The
    word of a run starts with the label of its first state. The source asks for cells that lie
    inside or outside each set; here a cell may also be cut by one, and the opponent then picks the
    value.

    The guarantee needs noise that is independent with the same law at every step and a controller
    that sees the exact state. It does not depend on the probabilities of the noise: it
    holds for every law with the same support."""
    support = support_boxes(system, X, U, enabled=enabled)
    labels = _labels(X, sets)
    game = almost_sure(support, automaton, labels)
    helped = almost_sure(support, automaton, labels, helped=True)
    guarantee = Guarantee(
        SatisfiedWithProbability(specification or "automaton goal", 1.0, None),
        sources=(Citation(SOURCE, "Thm. 4.7"),),
        results=("R-0130",),
        note="from the cells marked sure; the noise is independent with the same law at every step "
        "and can take every value of its box; the controller sees the exact state; sets rounded "
        "outward by 1e-12 except at the edges of the grid, the box around the noise-free successor "
        "as the system gives it",
    )
    return AlmostSureControl(
        system, X, U, dict(sets), game.states, helped.states, game, helped, guarantee
    )
