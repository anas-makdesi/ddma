"""Finite abstraction from sampled successors, right for most states of every cell
(Devonport, Saoud and Arcak 2021, CDC, "Symbolic abstractions from data: a PAC learning
approach", [devonport2021symbolic]).

For every state cell :math:`q` and input point :math:`u_p`, draw :math:`M` states uniformly
from the cell, simulate one step from each, and let the successors of :math:`(q, p)` be the
cells that were hit (Algorithm 1 of the source). No model, Lipschitz constant or growth bound
is used. The price is what the result means: with confidence :math:`1 - \\beta` over all the
samples, for every pair the successor of a state drawn uniformly from the cell lies in one of
the recorded cells with probability at least :math:`1 - \\zeta`. The relation is the
``pac_alternating_simulation`` of ddma (Def. 4 of the source), with a
:class:`ddma.core.MostStates` coverage; :mod:`ddma.core.relation.coverage` says what a controller
found on it is worth.

Sample sizes (:func:`pac_sample_size`), :math:`n_x` cells, :math:`n_u` inputs,
:math:`\\beta' = \\beta / n_p` for :math:`n_p` sampled pairs (:math:`n_x n_u` unless cells are
sampled once and shifted):

- ``bound="paper"``: :math:`M \\ge \\frac{1}{\\zeta}(n_x \\ln 2 + \\ln \\frac{n_x n_u}{\\beta})`
  (Theorem 2 of the source: a union bound over all :math:`2^{n_x}` sets of cells). It grows
  with the number of cells of the whole grid.
- ``bound="visited"``: the smallest :math:`M` with :math:`\\sum_{d=1}^{D} \\binom{M}{d}
  (1 - \\zeta)^{M-d} \\le \\beta'`, where pairs that hit more than :math:`D` cells are
  disabled. It does not depend on the number of cells except through :math:`\\beta'`.

*Why the second holds*. For one pair it is a special case of Theorem 1 of Campi, Garatti and
Ramponi 2018 (R-0097), with a union bound over the pairs; Coppola, Peruffo and Mazo 2026, Prop.
18, use a bound of the same family for a whole abstraction, after the samples are drawn. The
argument in this case: suppose the samples of a pair hit exactly :math:`d` cells and the pair
is bad: a new state misses these cells with probability more than :math:`\\zeta`. Choose one
sample in each of the :math:`d` cells. They determine the cells, and the other :math:`M - d`
samples, which are independent of them, all fell in these cells. For a fixed choice of
:math:`d` sample numbers this has probability at most :math:`(1 - \\zeta)^{M-d}`, and there are
:math:`\\binom{M}{d}` choices. The union bound over the pairs does not need the samples of
different pairs to be independent, so samples may be reused between pairs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable

import numpy as np

from .. import FinitePointPartition, RectangularPartition
from ..core import (
    Assumption,
    Box,
    Citation,
    DiscreteTime,
    Distance,
    Guarantee,
    MostStates,
    PerCellLaw,
    Precision,
    RelationHolds,
    Sampling,
    most_states_guarantee,
)
from .grid_reach import GridReachController, sampled_scope
from .symbolic import GridAbstraction

__all__ = [
    "PAC",
    "BOUNDS",
    "PacAbstraction",
    "PacReachController",
    "build_pac_abstraction",
    "pac_sample_size",
    "pac_violation_level",
    "visited_failure_bound",
]

PAC = "devonport2021symbolic"
PAC_SOURCE = Citation(PAC, "Alg. 1, Thm. 2 (sample size), Def. 4 (relation)")
VISITED_SOURCES = (
    Citation(PAC, "Alg. 1, Def. 4 (relation)"),
    Citation("campi2018general", "Thm. 1 (sample size)"),
)
#: sample-size rules of :func:`pac_sample_size`
BOUNDS = ("paper", "visited")


def _level(name, v):
    v = float(v)
    if not 0.0 < v < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1")
    return v


def visited_failure_bound(n_samples: int, violation: float, max_visited: int) -> float:
    """:math:`\\min(1, \\sum_{d=1}^{D} \\binom{M}{d} (1 - \\zeta)^{M-d})`: bound on the
    probability that the :math:`M` samples of one pair hit at most :math:`D` =
    ``max_visited`` cells and the successor of a new state misses these cells with probability
    more than :math:`\\zeta` = ``violation`` (module docstring, R-0097)."""
    M, D = int(n_samples), int(max_visited)
    z = _level("violation", violation)
    if M < 1 or D < 1:
        raise ValueError("n_samples and max_visited must be at least 1")
    if D >= M:
        return 1.0
    log_q = math.log1p(-z)
    logs = [
        math.lgamma(M + 1) - math.lgamma(d + 1) - math.lgamma(M - d + 1) + (M - d) * log_q
        for d in range(1, D + 1)
    ]
    top = max(logs)
    if top >= 0.0:
        return 1.0
    return min(1.0, math.exp(top) * math.fsum(math.exp(v - top) for v in logs))


def pac_sample_size(
    n_cells: int,
    n_pairs: int,
    violation: float,
    beta: float,
    *,
    bound: str = "paper",
    max_visited: int | None = None,
) -> int:
    """Samples per pair so that, with confidence ``1 - beta``, all ``n_pairs`` pairs of an
    abstraction with ``n_cells`` cells have violation at most ``violation``.

    ``bound="paper"``: Theorem 2 of [devonport2021symbolic] (15 x 15 x 15 cells, 64 inputs,
    :math:`\\zeta = 0.1`, :math:`\\beta = 10^{-6}` give the source's 23,655).
    ``bound="visited"``: valid for pairs that hit at most ``max_visited`` cells (module
    docstring, R-0097); the same example with ``max_visited=27`` needs 1,541.
    """
    n_x, k = int(n_cells), int(n_pairs)
    z, b = _level("violation", violation), _level("beta", beta)
    if n_x < 1 or k < 1:
        raise ValueError("n_cells and n_pairs must be at least 1")
    if bound == "paper":
        return math.ceil((n_x * math.log(2.0) + math.log(k / b)) / z)
    if bound != "visited":
        raise ValueError(f"bound must be one of {BOUNDS}")
    if max_visited is None or int(max_visited) < 1:
        raise ValueError("bound='visited' needs max_visited, at least 1")
    D = int(max_visited)
    # each term falls with M once M + 1 >= d / zeta; the term d = D is at least 1 before that
    lo = max(D, math.ceil(D / z) - 1)
    hi = 2 * lo + 1
    while visited_failure_bound(hi, z, D) > b / k:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if visited_failure_bound(mid, z, D) > b / k:
            lo = mid
        else:
            hi = mid
    return hi


def pac_violation_level(
    n_cells: int,
    n_pairs: int,
    n_samples: int,
    beta: float,
    *,
    bound: str = "paper",
    max_visited: int | None = None,
) -> float:
    """The smallest violation level (up to 1e-12 relative, from above) that ``n_samples``
    samples per pair support: :func:`pac_sample_size` of it is at most ``n_samples``. The level
    depends on the number of samples only, not on the draws, so the confidence statement is
    the same. ``ValueError`` when no level below 1 is supported."""
    M, k, b = int(n_samples), int(n_pairs), _level("beta", beta)

    def enough(z):
        if bound == "paper":
            return pac_sample_size(n_cells, k, z, b) <= M
        if bound != "visited":
            raise ValueError(f"bound must be one of {BOUNDS}")
        if max_visited is None or int(max_visited) < 1:
            raise ValueError("bound='visited' needs max_visited, at least 1")
        return visited_failure_bound(M, z, max_visited) <= b / k

    lo, hi = 0.0, 1.0 - 1e-12
    if M < 1 or not enough(hi):
        raise ValueError(f"{M} samples per pair support no violation level below 1")
    while hi - lo > 1e-12 * hi:
        mid = (lo + hi) / 2
        if enough(mid):
            hi = mid
        else:
            lo = mid
    return hi


@dataclass(eq=False)
class PacAbstraction(GridAbstraction):
    """A grid abstraction whose successors are the cells hit by samples
    (:func:`build_pac_abstraction`): a :class:`ddma.methods.symbolic.GridAbstraction` with
    exact successor rows and its own relation and guarantee, which hold for **most states of a
    cell** only. :func:`ddma.core.refine` refuses it; use :class:`PacReachController` or
    :func:`ddma.core.most_states_guarantee`.

    ``violation`` :math:`\\zeta`, ``beta`` (failure probability over the samples, all pairs
    together), ``n_samples`` per pair, ``bound`` and ``max_visited`` (the sample-size rule),
    ``n_drawn_pairs`` (pairs that were really sampled; fewer than all pairs when
    ``translation`` axes were used), ``n_visited`` (cells, inputs): distinct cells hit, 0 when
    a sample left the grid.
    """

    X: RectangularPartition
    U: FinitePointPartition
    violation: float
    beta: float
    n_samples: int
    bound: str
    max_visited: int | None
    translation: tuple
    n_drawn_pairs: int
    enabled: np.ndarray
    first: np.ndarray
    last: np.ndarray
    n_visited: np.ndarray
    time: Any = None
    lazy: bool = False

    method_name = "ddma.pac_abstraction"

    def method_parameters(self) -> dict:
        """Plain parameters of the method for :meth:`as_abstraction`."""
        return {
            "cells": [int(k) for k in self.X.shape],
            "n_inputs": int(self.n_inputs),
            "violation": float(self.violation),
            "beta": float(self.beta),
            "n_samples": int(self.n_samples),
            "bound": self.bound,
            "max_visited": self.max_visited,
            "translation": [int(j) for j in self.translation],
            "periodic": [int(j) for j in self.periodic],
        }

    @property
    def precision(self) -> float:
        """:math:`\\varepsilon`: half the diagonal of the largest cell (Euclidean distance
        from a state to the centre of its cell)."""
        return 0.5 * math.sqrt(sum(float(np.max(np.diff(e))) ** 2 for e in self.X.edges))

    @cached_property
    def coverage(self) -> MostStates:
        """The share of a cell on which a move may be missed, for the uniform law on it."""
        return MostStates(self.violation, PerCellLaw(self.X, "uniform", self.n_samples))

    @cached_property
    def relation(self):
        """The relation of Def. 4 of [devonport2021symbolic] from the abstraction to the
        system: a state is related to its cell, outputs are the state and the cell centre
        (Euclidean distance at most :attr:`precision`), and the abstract input ``p`` is the
        input point :math:`u_p`. On ``periodic`` axes a state is first reduced into the grid's
        box. One object per abstraction."""
        from ..core.relation.relations import CellInputs, Relation
        from .symbolic import _cell_witness, _periodic_axes

        return Relation(
            "pac_alternating_simulation",
            "abstract",
            Distance("2"),
            Precision(self.precision),
            witness=_cell_witness(self.X, _periodic_axes(self.periodic, self.X.ndim)),
            interface=CellInputs(self.U),
            coverage=self.coverage,
        )

    @property
    def guarantee(self) -> Guarantee:
        """:attr:`relation` holds with confidence ``1 - beta`` over the samples."""
        sampling = Assumption(
            "uniform_iid_samples",
            "for each pair the N sampled states are i.i.d. uniform on the cell, and their "
            "successors are observed exactly; f(., u) is deterministic and measurable",
            parameters={"N": int(self.n_samples), "zeta": float(self.violation)},
            source=Citation(PAC, "Alg. 1"),
        )
        assumptions = [sampling]
        if self.translation:
            assumptions.append(
                Assumption(
                    "translation_invariance",
                    "f(x + c e_j, u) = f(x, u) + c e_j along the axes listed: samples of one "
                    "cell are moved to the others",
                    parameters={"axes": [int(j) for j in self.translation]},
                    certified=False,
                    results=("R-0097",),
                )
            )
        if self.periodic:
            assumptions.append(
                Assumption(
                    "periodicity",
                    "the dynamics repeat along the axes listed with the grid's extent as period: "
                    "the system is the one whose state is reduced into the grid's box",
                    parameters={"axes": [int(j) for j in self.periodic]},
                    certified=False,
                )
            )
        note = (
            "Pairs with a sample that left the grid are disabled (the source assumes "
            "successors in X); disabling pairs keeps the relation [elementary]."
        )
        own = bool(self.translation)  # shifting a sampled cell is ddma's own step
        sources = (PAC_SOURCE,) if self.bound == "paper" else VISITED_SOURCES
        if self.bound == "visited":
            note += (
                " Sample size from the number of cells a pair hits, not Thm. 2 of the source "
                "[Campi, Garatti and Ramponi 2018, Thm. 1; R-0097]."
            )
        return Guarantee(
            RelationHolds(self.relation),
            tuple(assumptions),
            confidence=max(0.0, 1.0 - self.beta),
            sources=sources,
            status="new_unproven" if own else None,
            results=("R-0097",) if own or self.bound == "visited" else (),
            note=note,
        )

    def finite_system(self):
        """The abstraction as a :class:`ddma.core.FiniteTransitionSystem` whose outputs are
        the cell centres, points of the system's output set (the source's :math:`H_2`)."""
        from ..core.system.systems import FiniteTransitionSystem, PointOutput

        lo, hi = self.X.cell_boxes(np.arange(self.n_states))
        return FiniteTransitionSystem(
            self,
            output_space=Box(self.X.lo, self.X.hi),
            output_map=PointOutput((lo + hi) / 2.0),
            time=DiscreteTime() if self.time is None else self.time,
        )

    def as_abstraction(self, system=None):
        """The record view: an :class:`ddma.core.Abstraction` with the partial relation
        :attr:`relation` and :attr:`guarantee`. The concrete system is the discrete-time one on
        the box of the grid (on ``periodic`` axes with the state reduced into the box), given
        here, to the builder, or an :class:`ddma.core.UnknownSystem` as in
        :meth:`ddma.methods.symbolic.GridAbstraction.as_abstraction`."""
        return super().as_abstraction(system)


def _axes(name, axes, n):
    out = tuple(sorted({int(j) for j in axes}))
    if any(not 0 <= j < n for j in out):
        raise ValueError(f"{name} axes must lie in 0..{n - 1}")
    return out


def build_pac_abstraction(
    simulate: Callable[[np.ndarray, np.ndarray], np.ndarray],
    X: RectangularPartition,
    inputs,
    violation: float,
    beta: float,
    *,
    bound: str = "paper",
    max_visited: int | None = None,
    rng: np.random.Generator | None = None,
    n_samples: int | None = None,
    periodic=(),
    translation=(),
    time=None,
    system=None,
    batch: int = 2_000_000,
) -> PacAbstraction:
    """Algorithm 1 of [devonport2021symbolic] on the cells of ``X``.

    ``simulate(x, u)``: successors (m, n) of the states ``x`` (m, n) under one input ``u``;
    the system must be deterministic. ``inputs``: the abstract inputs (p, m).
    ``violation`` :math:`\\zeta` and ``beta``: with confidence ``1 - beta``, all pairs miss at
    most the share :math:`\\zeta` of their cell.

    ``bound``: ``"paper"`` or ``"visited"`` (:func:`pac_sample_size`); ``max_visited`` is for
    ``"visited"`` (default :math:`3^n`): pairs that hit more cells are disabled.
    ``n_samples`` fixes the sample size instead, and ``beta`` is then recomputed from it.

    ``periodic``: axes on which the state is reduced into the box of the grid (an angle).
    ``translation``: axes along which the dynamics commute with shifts,
    :math:`f(x + c e_j, u) = f(x, u) + c e_j` (position of a vehicle). Only the first cell
    along these axes is sampled and its successors are moved; the grid must be uniform there.
    Hit cells are counted on the grid continued along these axes, and a shifted pair is enabled
    when all its cells lie in the grid; it is bad exactly when the sampled one is. So with
    ``bound="visited"`` the union bound runs over the sampled pairs; with ``"paper"`` it keeps
    all pairs, because the sets of cells it counts differ from position to position.

    A pair with a sample that leaves the grid is disabled. ``batch``: most states simulated in
    one call (memory only).
    """
    from .symbolic import _check_system, _with_record

    _check_system(system)
    if bound not in BOUNDS:
        raise ValueError(f"bound must be one of {BOUNDS}")
    z, b = _level("violation", violation), _level("beta", beta)
    rng = np.random.default_rng() if rng is None else rng
    U = inputs if isinstance(inputs, FinitePointPartition) else FinitePointPartition(inputs)
    n, n_p, shape = X.ndim, U.n_cells, np.asarray(X.shape, np.int64)
    periodic, shift = _axes("periodic", periodic, n), _axes("translation", translation, n)
    if set(periodic) & set(shift):
        raise ValueError("an axis is periodic or a translation axis, not both")
    if any(not X._uniform[j] for j in shift):
        raise ValueError("translation axes need a uniform grid")
    n_q = X.n_cells
    base_shape = shape.copy()
    base_shape[list(shift)] = 1
    n_base = int(np.prod(base_shape))
    pairs = n_base * n_p
    if bound == "visited":
        max_visited = min(n_q, 3**n if max_visited is None else int(max_visited))
        if max_visited < 1:
            raise ValueError("max_visited must be at least 1")
    elif max_visited is not None:
        raise ValueError("max_visited is for bound='visited'")
    if n_samples is None:
        # the source counts all n_x n_u pairs; the count of ddma's rule is the sampled ones
        k = n_q * n_p if bound == "paper" else pairs
        M = pac_sample_size(n_q, k, z, b, bound=bound, max_visited=max_visited)
    else:
        M = int(n_samples)
        if M < 1:
            raise ValueError("n_samples must be at least 1")
        if bound == "visited":
            b = min(1.0, pairs * visited_failure_bound(M, z, max_visited))
        else:
            b = math.exp(min(0.0, math.log(n_q * n_p) + n_q * math.log(2.0) - z * M))

    lo_x, hi_x = np.asarray(X.lo, float), np.asarray(X.hi, float)
    base = np.stack(np.unravel_index(np.arange(n_base), tuple(base_shape)), axis=1)
    lo_c, hi_c = X.cell_boxes(np.ravel_multi_index(tuple(base.T), tuple(shape)))
    # integer offsets of the translated cells, and where they sit in the flat numbering
    ranges = [np.arange(shape[j]) if j in shift else np.zeros(1, np.int64) for j in range(n)]
    offs = np.stack(np.meshgrid(*ranges, indexing="ij"), -1).reshape(-1, n)
    strides = np.array([int(np.prod(shape[j + 1 :])) for j in range(n)], np.int64)
    width = np.array([float(np.diff(e)[0]) for e in X.edges])

    enabled = np.zeros((n_q, n_p), bool)
    first = np.zeros((n_q, n_p, n), np.intp)
    last = np.zeros((n_q, n_p, n), np.intp)
    visited = np.zeros((n_q, n_p), np.int64)
    rows: list = [None] * (n_q * n_p)
    step = max(1, int(batch) // M)
    for p in range(n_p):
        for s in range(0, n_base, step):
            c = np.arange(s, min(s + step, n_base))
            x = lo_c[c, None] + rng.random((c.size, M, n)) * (hi_c - lo_c)[c, None]
            y = np.array(simulate(x.reshape(-1, n), U.points[p]), float).reshape(-1, n)
            if y.shape[0] != c.size * M:
                raise ValueError("simulate must return one successor per state")
            for j in periodic:
                y[:, j] = lo_x[j] + np.mod(y[:, j] - lo_x[j], hi_x[j] - lo_x[j])
            fixed = [j for j in range(n) if j not in shift]
            ok = np.isfinite(y).all(axis=1)
            ok &= np.all((y[:, fixed] >= lo_x[fixed]) & (y[:, fixed] <= hi_x[fixed]), axis=1)
            good = ok.reshape(c.size, M).all(axis=1)
            idx = np.zeros((c.size, M, n), np.int64)
            y = y.reshape(c.size, M, n)
            if good.any():
                z_in = np.clip(y[good].reshape(-1, n), lo_x, hi_x)
                idx[good] = X.locate(z_in).reshape(-1, M, n)
                for j in shift:  # cells counted from the first one, may leave the grid
                    idx[good, :, j] = np.floor((y[good, :, j] - lo_x[j]) / width[j])
            for i in np.flatnonzero(good):
                cells = np.unique(idx[i], axis=0)
                if bound == "visited" and len(cells) > max_visited:
                    visited[np.dot(base[c[i]] + offs, strides), p] = len(cells)
                    continue
                a, e = cells.min(axis=0), cells.max(axis=0)
                fits = np.all((a + offs >= 0) & (e + offs < shape), axis=1)
                o = offs[fits]
                q = np.dot(base[c[i]] + o, strides)
                enabled[q, p] = True
                first[q, p], last[q, p] = a + o, e + o
                visited[q, p] = len(cells)
                flat = np.sort(np.dot(cells, strides))
                for qq, sh in zip(q, np.dot(o, strides)):
                    rows[qq * n_p + p] = flat + sh
    lens = np.array([0 if r is None else r.size for r in rows], np.int64)
    out = PacAbstraction(
        X=X, U=U, violation=z, beta=float(b), n_samples=M, bound=bound,
        max_visited=max_visited, translation=shift, n_drawn_pairs=pairs, enabled=enabled,
        first=first, last=last, n_visited=visited,
        time=time,
    )  # fmt: skip
    out.succ_ptr = np.concatenate([[0], np.cumsum(lens)])
    kept = [r for r in rows if r is not None]
    out.succ_idx = np.concatenate(kept) if kept else np.zeros(0, np.int64)
    out.periodic = periodic
    out.domain = Box(lo_x, hi_x)
    note = "one successor per point"
    if shift:
        note += f"; drawn for the first cell along the axes {list(shift)} and moved to the others"
    out.sampling = Sampling(
        "per_cell",
        laws={"x_per_cell": out.coverage.law},
        period=getattr(time, "period", None),
        source="ddma.methods.pac_abstraction.build_pac_abstraction",
        note=note,
    )
    return _with_record(out, system, None)


class PacReachController(GridReachController):
    """Reach-avoid controller found on a :class:`PacAbstraction` (wraps a
    :class:`ddma.Controller`).

    Its guarantee is the one of :func:`ddma.core.most_states_guarantee` for ``steps`` moves,
    the largest number of moves the controller needs on the abstraction. For more than one move
    it is either the source's Theorem 1, which supposes the state is drawn again in its cell
    before every move (``density_ratio=None``), or ddma's bound under an assumed density
    ratio. Neither is a promise about one real run from one state, so :attr:`proves_steps` is
    False and :meth:`steps_bound` proves nothing."""

    #: no given state is certified, so a comparison must not count the domain as proven
    certifies_points = False

    def __init__(self, ctrl, abstraction: PacAbstraction, time=None, density_ratio=None):
        if ctrl.value is None or getattr(ctrl, "progress", ()):
            raise ValueError(
                "needs a reach-avoid controller without progress facts: with them the value is "
                "a rank and not a number of moves, so no horizon is known"
            )
        super().__init__(ctrl, abstraction.guarantee, time=time)
        self.pac = abstraction
        self.density_ratio = density_ratio
        v = np.asarray(ctrl.value, float)[np.asarray(ctrl.domain, bool)]
        v = v[np.isfinite(v)]
        #: moves after which every winning cell has reached the target on the abstraction
        self.steps = max(1, int(v.max())) if v.size else 1

    @property
    def proves_steps(self) -> bool:
        """False: the step counts hold on the abstraction, not for every real run."""
        return False

    def steps_bound(self, x):
        """``inf`` for every state: nothing is proved about a given state."""
        return np.full(len(np.atleast_2d(np.asarray(x, float))), np.inf)

    @property
    def guarantee(self) -> Guarantee:
        """Reach-avoid within :attr:`steps` moves for most first states of a cell, with the
        reading named in the claim (class docstring). Target cells lie inside the target and
        avoid cells contain every cell that meets the avoid set, so a matched run satisfies the
        specification itself, not only up to the precision [elementary]."""
        import dataclasses

        ratio = self.density_ratio
        g = most_states_guarantee(
            self.pac.as_abstraction(), "reach_avoid", self.steps,
            redrawn=ratio is None, density_ratio=ratio,
        )  # fmt: skip
        return dataclasses.replace(g, time_scope=sampled_scope(self.time, self.abstraction))
