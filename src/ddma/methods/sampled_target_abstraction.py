"""Finite models of a nonlinear system with additive noise from samples of the dynamics and of the
noise (Nazeri, Badings, Soudjani and Abate 2025, [nazeri2025formal]).

The system is :math:`x^+ = f(x, u) + \\varsigma`. No formula is needed for :math:`f` or for the law
of the noise, only

- noise-free samples :math:`(x_l, u_l, f(x_l, u_l))`, from a simulator or as recorded data;
- a matrix :math:`J_q \\ge 0` per cell that bounds how fast :math:`f` changes with the state:
  :math:`|f(x, u) - f(y, u)| \\le J_q |x - y|` for :math:`x, y` in the cell (Thm. 5: the largest
  absolute values of the partial derivatives);
- independent samples of the noise.

The idea: as in :mod:`ddma.methods.target_set_abstraction` the abstract input :math:`j` means "bring
the noise-free successor into a box around the cell :math:`j`", here the cell scaled about its
centre :math:`d_j` by a factor :math:`\\lambda_{qj}`. Whether that is possible from *every* state
of the cell :math:`q`, and with which factor, is read off the samples: the cell is cut into small
pieces (the source calls them voxels); for each piece one sample is chosen whose input, applied
anywhere in the piece, reaches the scaled cell; :math:`\\lambda_{qj}` is the largest factor over
the pieces. The noise samples then give intervals of probabilities for the box.

- :func:`reachable_targets`: the factors and the inputs (Algorithm 1 of the source);
- :func:`sampled_target_abstraction`: the finite model, with the relation that carries its bounds
  over to the system; use it with :func:`ddma.core.probability_bounds`.

**Where ddma departs from the source** (theory page ``R-0132``, with proofs and examples):

1. *The scaling factor.* Eq. (10) draws a line through the radii at the factors 1 and 2 and claims
   an upper bound of the factor needed. That holds for results between 1 and 2 only. Below 1 (and
   above 2) the result can be too small when the cells are not cubes: the successor then misses the
   scaled cell, and the guarantee is lost. ddma computes the smallest factor exactly, coordinate by
   coordinate (``scale="coordinates"``); it is never larger than what the source's
   condition allows (``scale="ball"``). ``scale="secant"`` rebuilds eq. (10) for comparison.
2. *Cells without samples.* By eq. (16) a cell that no noise sample reached has a positive upper
   bound. The source's models list only the transitions seen in the samples, and its confidence
   counts only these. As in ``R-0101``, item 3, the samples do not justify it. Here ``pilot``
   samples choose the cells that get an interval each, and all others share one bound.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import product

import numpy as np

from ..core.bound.data import TransitionData
from ..core.capability import has
from ..core.finite_model.finite import _use_cpp
from ..core.finite_model.finite_stochastic import IntervalTransitions
from ..core.finite_model.random_abstraction import KIND, CellOrOutside, FiniteStochasticSystem
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box, FiniteSet, IndexSet
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.relation.relations import Equal, Precision, Relation
from ..core.system.noise import BoxProbability, BoxProbabilityRange
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import with_output
from .target_point_abstraction import SharedRowTransitions, landing_interval
from .target_set_abstraction import _known_rows, _sampled_rows

try:  # optional compiled kernel
    from .. import _core
except ImportError:  # pragma: no cover
    _core = None

__all__ = [
    "ReachableTargets",
    "SampledTargetInputs",
    "reachable_targets",
    "sampled_target_abstraction",
    "smallest_scales",
]

SOURCE = "nazeri2025formal"
RESULT = "R-0132"

#: width of the band around a box that covers rounding, in cell widths
_BAND = 1e-8


# ------------------------------------------------------------------ the scaling factors
def smallest_scales(x, target, gain, dist, need, n_targets: int, backend: str = "auto") -> tuple:
    """``(best, arg)`` of shape (``n_targets``, V): over the samples ``s`` with the target set
    ``target[s]``, the smallest

    .. math:: \\max_p\\ (\\mathit{gain}_{s p}\\, \\mathit{need}_{x_s v p} + \\mathit{dist}_{s p})

    for each piece ``v`` of the cell, and the first sample that attains it (infinity and -1
    without samples). ``need`` (A, V, n) belongs to the A different states, ``x`` (S,) says which
    state a sample was taken at, ``gain`` and ``dist`` are (S, n)."""
    x, target = np.asarray(x, np.int64), np.asarray(target, np.int64)
    gain, dist, need = (np.asarray(a, float) for a in (gain, dist, need))
    if _use_cpp(backend):
        return _core.smallest_scales(x, target, gain, dist, need, int(n_targets))
    V = need.shape[1]
    best, arg = np.full((n_targets, V), np.inf), np.full((n_targets, V), -1, np.int64)
    order = np.argsort(target, kind="stable")
    ends = np.append(0, np.cumsum(np.bincount(target, minlength=n_targets)))
    step = max(1, 4_000_000 // max(need[0].size, 1)) if need.size else 1
    for j in np.unique(target):
        mine = order[ends[j] : ends[j + 1]]
        for at in range(0, mine.size, step):
            s = mine[at : at + step]
            value = (gain[s, None] * need[x[s]] + dist[s, None]).max(axis=2)
            k = value.argmin(axis=0)
            low = value[k, np.arange(V)]
            better = low < best[j]
            best[j, better], arg[j, better] = low[better], s[k[better]]
    return best, arg


@dataclass(frozen=True, eq=False)
class ReachableTargets:
    """Which scaled target cells every state of a cell can reach, and how (Algorithm 1 of
    [nazeri2025formal]). Input ``p`` of cell ``q`` has the number ``first[q] + p``.

    ``target_of`` and ``scale`` hold the target cell :math:`j` and the factor
    :math:`\\lambda_{qj}` per number, ``chosen`` (numbers, pieces) the row of ``inputs`` for each
    piece of the cell. ``X``: the grid, ``targets``: the grid of the target cells, ``pieces``: how
    many pieces per axis, ``rule``: how the factors were computed, ``from_data``: whether the
    samples were recorded data."""

    X: RectangularPartition
    targets: RectangularPartition
    pieces: tuple
    first: np.ndarray
    target_of: np.ndarray
    scale: np.ndarray
    chosen: np.ndarray
    inputs: np.ndarray
    rule: str
    from_data: bool = False

    @property
    def cell_of(self) -> np.ndarray:
        """The cell of each number."""
        return np.repeat(np.arange(self.X.n_cells), np.diff(self.first))

    def boxes(self) -> tuple:
        """``(lo, hi)``: the scaled target cell per number."""
        lo, hi = self.targets.cell_boxes(self.target_of)
        middle, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * self.scale[:, None]
        return middle - half, middle + half

    def piece_of(self, x, q: int) -> int:
        """The piece of cell ``q`` that holds ``x``."""
        lo, hi = (b[0] for b in self.X.cell_boxes(np.array([q])))
        at = np.floor((np.ravel(x) - lo) / (hi - lo) * self.pieces).astype(int)
        return int(np.ravel_multi_index(tuple(np.clip(at, 0, np.subtract(self.pieces, 1))),
                                        self.pieces))  # fmt: skip


def _per_axis(value, n: int, name: str) -> tuple:
    v = np.broadcast_to(np.asarray(value), (n,))
    if np.any(v != np.floor(v)) or np.any(v < 1):
        raise ValueError(f"{name} must be whole numbers >= 1")
    return tuple(int(k) for k in v)


def _middles(shape) -> np.ndarray:
    """The centres of a uniform cut of the unit box."""
    return np.array(list(product(*[(np.arange(k) + 0.5) / k for k in shape]))).reshape(
        -1, len(shape)
    )


def _slopes(slopes, X: RectangularPartition) -> np.ndarray:
    """(K, n, n) from a matrix, one per cell, or a function of the corners of the cells."""
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    J = np.asarray(slopes(lo, hi) if callable(slopes) else slopes, float)
    n = X.ndim
    if J.shape not in ((n, n), (X.n_cells, n, n)):
        raise ValueError(f"slopes must have the shape ({n}, {n}) or (cells, {n}, {n})")
    if not np.all(np.isfinite(J)) or np.any(J < 0):
        raise ValueError("slopes must be finite bounds >= 0 on absolute values")
    return np.broadcast_to(J, (X.n_cells, n, n))


def _nominal_step(system) -> Callable:
    """:math:`f` on rows, without noise."""
    form = getattr(system, "noise_form", None)
    if not isinstance(system, StochasticSystem) or form is None:
        raise TypeError("needs a StochasticSystem of the form f(x, u) + noise (from_nominal)")
    if form.scale is not None or form.clip_to is not None:
        raise TypeError("needs noise that is added to the state as it is (no scale, no clip_to)")
    if system.n_w:
        raise TypeError("a worst-case disturbance is not covered")
    if system.measurement_noise is not None:
        raise TypeError("the controller needs the exact state: measurement noise is not covered")
    return lambda x, u: np.asarray(form.nominal(x, u, np.zeros((len(x), 0))), float)


def _input_rows(inputs, n_u: int) -> np.ndarray:
    u = np.asarray(getattr(inputs, "points", inputs), float)
    u = u.reshape(-1, 1) if u.ndim == 1 and n_u == 1 else u
    if u.ndim != 2 or u.shape[1] != n_u or not len(u) or not np.all(np.isfinite(u)):
        raise ValueError(f"inputs must be a non-empty finite (k, {n_u}) array")
    return u


def _check_inputs(system, U: np.ndarray) -> None:
    if not len(U):
        return
    U = np.unique(U, axis=0)
    U = np.vstack([U, U[:1]]) if len(U) == U.shape[1] else U  # rows and columns differ in number
    ok = np.asarray(system.input_space.contains(U))
    if ok.shape != (len(U),):  # a set that answers for one point at a time
        ok = [bool(np.all(system.input_space.contains(u))) for u in U]
    if not np.all(ok):
        raise ValueError("an input lies outside the input set")


def _check_reach(step: Callable, system, reach: ReachableTargets, band) -> None:
    """One state per number (the centre of a piece): the system must bring it into the scaled
    target cell. Finds slopes or a ``reach`` that belong to another system. Not for recorded data,
    where the system need not be able to compute :math:`f`."""
    if not reach.scale.size:
        return
    _check_inputs(system, reach.inputs[np.unique(reach.chosen)])
    if reach.from_data:
        return
    e = np.arange(reach.scale.size)
    middle = _middles(reach.pieces)
    v = e % len(middle)
    c_lo, c_hi = reach.X.cell_boxes(reach.cell_of)
    x = c_lo + middle[v] * (c_hi - c_lo)
    y = step(x, reach.inputs[reach.chosen[e, v]])
    lo, hi = reach.boxes()
    if not np.all((y >= lo - band) & (y <= hi + band)):
        raise ValueError(
            "the system does not bring a cell into its scaled target cell: the slopes or reach "
            "do not belong to this system"
        )


def reachable_targets(
    system: StochasticSystem, X: RectangularPartition, slopes, *, inputs=None, states=None,
    data: TransitionData | None = None, pieces=None, max_scale: float = 1.5,
    targets: RectangularPartition | None = None, scale: str = "coordinates", backend: str = "auto",
) -> ReachableTargets:  # fmt: skip
    """The factors :math:`\\lambda_{qj}` and the inputs that go with them (Algorithm 1 of
    [nazeri2025formal]; ``R-0132``, items 1 and 2).

    - ``system``: a :class:`~ddma.core.StochasticSystem` made by ``from_nominal``; only noise-free
      successors at the samples are used;
    - ``slopes``: the bounds :math:`J_q`, an (n, n) matrix, one matrix per cell, or a function
      ``(x_lo, x_hi) -> (cells, n, n)``. They must hold for every input of the samples. From a
      Lipschitz constant :math:`L` in the largest norm, take the matrix with :math:`L` everywhere
      (``R-0132``, item 1);
    - the samples: either ``inputs`` (k, n_u) and ``states``, the number of states per axis of each
      cell (at the centres of a uniform cut), all combined; or ``data``, a
      :class:`~ddma.core.TransitionData` with *noise-free* successors;
    - ``pieces``: the number of pieces per axis of a cell (default: ``states``);
    - ``max_scale``: :math:`\\Lambda`; a target cell that needs a larger factor is no input;
    - ``targets``: the grid whose cells are the target cells (default ``X``);
    - ``scale``: ``"coordinates"``, the smallest factor that Thm. 5 allows; ``"ball"``, the smallest
      one for the set :math:`A_j(x)` of Thm. 7, which uses the largest coordinate only;
      ``"secant"``, eq. (10) of the source, *not safe* for cells that are not cubes."""
    if scale not in ("coordinates", "ball", "secant"):
        raise ValueError("scale must be 'coordinates', 'ball' or 'secant'")
    if not isinstance(X, RectangularPartition):
        raise TypeError("the state partition must be a RectangularPartition")
    n, K = X.ndim, X.n_cells
    step = _nominal_step(system)
    if system.n_x != n:
        raise ValueError(f"the grid has {n} coordinates, the system {system.n_x}")
    T = X if targets is None else targets
    if not isinstance(T, RectangularPartition) or T.ndim != n:
        raise TypeError(f"targets must be a RectangularPartition with {n} coordinates")
    if not 0 < max_scale < np.inf:
        raise ValueError("max_scale must be positive and finite")
    J = _slopes(slopes, X)
    lo, hi = X.cell_boxes(np.arange(K))
    if (data is None) == (inputs is None):
        raise ValueError("give either inputs and states, or data")
    if data is None:
        U = _input_rows(inputs, system.n_u)
        grid = _middles(_per_axis(1 if states is None else states, n, "states"))
        pieces = (1 if states is None else states) if pieces is None else pieces
        x_index = np.repeat(np.arange(len(grid)), len(U))
        row = np.tile(np.arange(len(U)), len(grid))
    else:
        if states is not None:
            raise ValueError("states goes with inputs, not with data")
        if data.states is None:
            raise ValueError("the data must hold the states and their noise-free successors")
        if not data.sampling.exact_states:
            raise ValueError("the method needs exact states, but these were read with an error")
        U = np.asarray(data.inputs, float)
        inside = np.flatnonzero(X.contains(data.states))
        home = X.index_of(data.states[inside])
        inside = inside[np.argsort(home, kind="stable")]
        at = np.append(0, np.cumsum(np.bincount(home, minlength=K)))
        pieces = 1 if pieces is None else pieces
    _check_inputs(system, U if data is None else U[inside])
    pieces = _per_axis(pieces, n, "pieces")
    middle = _middles(pieces)
    t_lo, t_hi = T.cell_boxes(np.arange(T.n_cells))
    centre, half = 0.5 * (t_lo + t_hi), 0.5 * (t_hi - t_lo)

    # Far from 0 the corners of a cell are rounded coarsely. This matters if it is not small against
    # a piece: the successor may have a coordinate of much smaller numbers.
    coarse = 8 * np.finfo(float).eps * np.maximum(np.abs(lo), np.abs(hi))
    coarse = np.where(coarse > 1e-10 * (hi - lo) / pieces, coarse, 0.0)
    count, found = np.zeros(K, np.int64), []
    for q in range(K):
        width = hi[q] - lo[q]
        if data is None:
            x = lo[q] + grid * width
            y = step(x[x_index], U[row])
            at_state, used = x_index, row
        else:
            used = inside[at[q] : at[q + 1]]
            if not used.size:
                continue
            x, y, at_state = data.states[used], data.successors[used], np.arange(used.size)
        lands = np.flatnonzero(T.contains(y))
        if not lands.size:
            continue
        j = T.index_of(y[lands])
        # how far the successor can move while the state goes from the sample to the piece
        piece = lo[q] + middle * width
        need = np.abs(x[:, None] - piece[None]) + 0.5 * width / pieces + coarse[q]
        need = need @ J[q].T
        off = np.abs(y[lands] - centre[j])
        if scale != "coordinates":
            need = np.broadcast_to(need.max(axis=2, keepdims=True), need.shape)
        if scale == "secant":
            need = need[:, :, :1]
            r1, r2 = (np.min(k * half[j] - off, axis=1) for k in (1, 2))
            gain = 1 / (r2 - r1)
            gain, off = gain[:, None], (1 - r1 * gain)[:, None]
        else:
            gain, off = 1 / half[j], off / half[j]
        names, local = np.unique(j, return_inverse=True)
        best, arg = smallest_scales(
            at_state[lands], local.ravel(), gain, off, need, len(names), backend
        )
        factor = best.max(axis=1)
        ok = np.flatnonzero(factor <= max_scale)
        count[q] = ok.size
        found.append((names[ok], factor[ok], used[lands[arg[ok]]]))
    V = len(middle)
    if found:
        target_of, factor, chosen = (np.concatenate([f[i] for f in found]) for i in range(3))
    else:
        target_of, factor, chosen = np.zeros(0, int), np.zeros(0), np.zeros((0, V), int)
    first = np.append(0, np.cumsum(count))
    return ReachableTargets(
        X, T, pieces, first, target_of, factor, chosen, U, scale, data is not None
    )


# ------------------------------------------------------------------ the interface
@dataclass(frozen=True, eq=False)
class SampledTargetInputs:
    """The input that answers the ``p``-th target cell of cell ``q`` at the state :math:`x`: the
    input of the sample chosen for the piece of the cell that holds :math:`x` ("policy refinement"
    in Sec. 4 of [nazeri2025formal]). It is constant on each piece. In the outside state of
    :class:`~ddma.core.CellOrOutside` every input answers."""

    reach: ReachableTargets
    input_set: object
    name: str = field(default="sampled_target_inputs", init=False)

    def number(self, q: int, p: int) -> int:
        """The number of input ``p`` of cell ``q`` in ``reach``."""
        first = self.reach.first
        if not 0 <= p < first[q + 1] - first[q]:
            raise ValueError(f"input {p} is not enabled in cell {q}")
        return int(first[q] + p)

    def target(self, q: int, p: int) -> Box:
        """The box that the noise-free successor reaches (up to rounding)."""
        lo, hi = self.reach.boxes()
        e = self.number(q, p)
        return Box(lo[e], hi[e])

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one input as a :class:`~ddma.core.FiniteSet` (outside the grid: all inputs)."""
        q = int(x_a)
        if q == self.reach.X.n_cells:
            return self.input_set
        e = self.number(q, int(u_a))
        return FiniteSet(self.reach.inputs[self.reach.chosen[e, self.reach.piece_of(x_c, q)]][None])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "pieces": list(self.reach.pieces)}


# ------------------------------------------------------------------ the abstraction
def sampled_target_abstraction(
    system: StochasticSystem, X: RectangularPartition, slopes=None, *,
    reach: ReachableTargets | None = None, alpha: float | None = None, pilot: int | None = None,
    interval: str = "clopper_pearson", unseen: str = "bounded", merge: float = 0.0,
    chunk: int = 20_000_000, **sampling,
) -> Abstraction:  # fmt: skip
    """The finite model of [nazeri2025formal] and the relation that carries its bounds over.

    - ``system``: :math:`x^+ = f(x, u) + \\varsigma` with :class:`~ddma.core.SampledNoise`, or with
      a law whose box probabilities are known (then no confidence is involved);
    - ``X``, ``slopes`` and ``sampling`` (``inputs``, ``states``, ``data``, ``pieces``,
      ``max_scale``, ``targets``, ``scale``): see :func:`reachable_targets`. A result of that
      function can be given as ``reach`` instead, for several models of the same system (checked
      at one state per input, unless it comes from ``data``);
    - ``alpha``: the probability over the noise samples that some bound of the model is wrong. It is
      split evenly over the :math:`M` intervals of the model;
    - ``pilot``: how many of the samples, taken from the front, only choose cells (default: a
      quarter, or 0 with ``unseen="zero"``). The cells that the moved box meets for some of them get
      an interval each, from the other samples, and *all other cells together* one upper bound;
    - ``interval``: ``"clopper_pearson"`` (Thm. 9) or ``"scenario"``, that of
      [badings2023robust], with which the source compares
      (:func:`~ddma.methods.target_point_abstraction.landing_interval`);
    - ``unseen``: ``"zero"`` is the source's rule: a cell that no sample reached gets the
      probability 0 (the outside keeps its upper bound), and ``alpha`` is split over the
      transitions left. The samples do not justify it: the relation then has the confidence 0 and
      a note. For comparison only;
    - ``merge``: see :func:`~ddma.methods.target_set_abstraction.merge_samples`.

    The grid and the samples of :math:`f` must be chosen without looking at the noise samples. The
    model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for everything
    outside the grid, from which any distribution is allowed. The upper bound of
    :func:`~ddma.core.probability_bounds` is about the controllers that use
    :class:`SampledTargetInputs` at every step, not about all controllers."""
    if interval not in ("clopper_pearson", "scenario"):
        raise ValueError("interval must be 'clopper_pearson' or 'scenario'")
    if unseen not in ("bounded", "zero"):
        raise ValueError("unseen must be 'bounded' or 'zero'")
    step = _nominal_step(system)
    if reach is None:
        if slopes is None:
            raise ValueError("give slopes, or reach")
        reach = reachable_targets(system, X, slopes, **sampling)
    elif sampling or slopes is not None:
        raise ValueError("slopes and the options of the samples go into reachable_targets")
    elif not (reach.X is X or (reach.X.shape == X.shape and reach.X.same_as(X))):
        raise ValueError("reach was computed for another grid")
    law, K, R = system.law, X.n_cells, reach.scale.size
    known = has(law, BoxProbability) and has(law, BoxProbabilityRange)
    samples = None if known else getattr(law, "samples", None)
    if not known and samples is None:
        raise TypeError(
            "the noise must be SampledNoise or have known box probabilities (box_probability "
            "and box_range)"
        )
    lo, hi = reach.boxes()
    size = np.maximum(np.abs(np.vstack([lo, hi, X.lo, X.hi])).max(axis=0), 0)
    if known:
        if alpha is not None or pilot or unseen != "bounded" or merge:
            raise ValueError("alpha, pilot, unseen and merge are for noise known from samples")
    else:
        if alpha is None or not 0 < alpha < 1:
            raise ValueError("noise known from samples needs alpha strictly between 0 and 1")
        if pilot is None:
            pilot = len(samples) // 4 if unseen == "bounded" else 0
        if pilot != int(pilot) or not 0 <= pilot < len(samples):
            raise ValueError("pilot must leave at least one sample for counting")
        if pilot and unseen == "zero":
            raise ValueError("pilot is for unseen='bounded'")
    # The boxes grow by a small part of a cell, more than the rounding errors. The band must not
    # depend on the samples, since it takes part in the choice of the cells. It covers the sums with
    # them: a sample larger than twice ``size`` moves every box far outside the grid.
    band = np.maximum(_BAND * np.array([np.diff(e).min() for e in X.edges]), 1e-9 * size)
    if reach.rule != "secant":
        _check_reach(step, system, reach, band)
    lo, hi = lo - band, hi + band

    parameters = {"scale": reach.rule, "pieces": reach.pieces}
    confidence = 1.0
    if not R:
        r, state, low, high, rest = (np.zeros(0, t) for t in (int, int, float, float, float))
        note = "no target cell can be reached from any cell; "
    elif known:
        r, state, low, high, rest = _known_rows(X, lo, hi, law, chunk)
        rest = np.minimum(rest * (K + 1), 1.0)  # all of them together
        note = "known noise law; "
    else:
        pilot = int(pilot)
        first_batch, samples = samples[:pilot], samples[pilot:]
        N = len(samples)
        r, state, sure, possible, other = _sampled_rows(
            X, lo, hi, samples, first_batch if pilot else None, merge, chunk
        )
        if unseen == "zero":
            keep = (possible > 0) | (state == K)  # the outside state keeps its bound
            r, state, sure, possible = r[keep], state[keep], sure[keep], possible[keep]
            intervals, confidence = r.size, 0.0
        else:
            intervals, confidence = r.size + R if pilot else R * (K + 1), 1.0 - alpha
        beta = alpha / intervals
        table = landing_interval(np.arange(N + 1), N, beta, interval)
        low, high = table[0][sure], table[1][possible]
        rest = table[1][other] if pilot else np.full(R, table[1][0])
        note = f"{N} noise samples, {intervals} intervals at the level {1 - beta:.10g} each; "
        if pilot:
            note += f"cells chosen by {pilot} other samples; "
        if unseen == "zero":
            rest[:] = 0.0
            note += (
                "cells without samples were given the probability 0, which the samples do not "
                "justify (R-0132, item 4): no confidence; "
            )
        parameters |= {
            "beta": beta, "intervals": intervals, "samples": N, "pilot": pilot,
            "interval": interval, "unseen": unseen, "merge": merge,
        }  # fmt: skip
    assumptions = (
        Assumption(
            "jacobian_bounds",
            "|f(x, u) - f(y, u)| <= J_q |x - y| for x, y in cell q, all sampled u",
        ),
        Assumption(
            "noise_free_samples",
            "the samples used for the inputs are exact values f(x, u) of this system",
        ),
    )
    if reach.rule == "secant":
        confidence = 0.0
        note += "factors from eq. (10) of the source, which can be too small (R-0132, item 2); "

    # the outside state has one input, whose row (the last) allows every distribution
    first = np.append(reach.first, reach.first[-1] + 1)
    joint = known or bool(pilot) or unseen == "zero"
    if joint and not rest.any():
        P = int(np.diff(first).max())
        number = np.append(np.arange(R) - np.repeat(reach.first[:-1], np.diff(reach.first)), 0)
        pair = np.append(reach.cell_of, K) * P + number
        r, state = np.append(r, np.full(K + 1, R)), np.append(state, np.arange(K + 1))
        size = np.bincount(pair[r], minlength=(K + 1) * P)
        model = IntervalTransitions(
            P, np.append(0, np.cumsum(size)), state,
            np.append(low, np.zeros(K + 1)), np.append(high, np.ones(K + 1)),
        )  # fmt: skip
    else:
        ptr = np.append(0, np.cumsum(np.bincount(r, minlength=R + 1)))
        model = SharedRowTransitions(K + 1, ptr, state, low, high, np.append(rest, 1.0), first,
                                     np.arange(R + 1), joint=joint)  # fmt: skip
    witness, labels = CellOrOutside(X), IndexSet(K + 1)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness,
                        SampledTargetInputs(reach, system.input_space))  # fmt: skip
    guarantee = Guarantee(
        RelationHolds(relation),
        assumptions=assumptions,
        confidence=confidence,
        sources=(
            Citation(SOURCE, "Def. 11, Lemma 13, Thms. 5, 7, 9"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096"),
        note=note + "noise independent over time with one law; the confidence is about the "
        "samples and is not multiplied with any probability; not rounded outward",
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        Method("ddma.methods.sampled_target_abstraction", parameters=parameters),
    )
