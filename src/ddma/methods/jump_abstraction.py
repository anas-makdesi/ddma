"""Finite models of systems with random jumps between modes (Rickard, Badings, Romao and Abate
2023, [rickard2023formal]).

The state is :math:`(z, x)` with a mode :math:`z \\in \\{0, \\dots, M - 1\\}` and a continuous part
:math:`x`. The controller sees both and picks an input :math:`u` and a *switching action*
:math:`b`. Then

.. math:: x^+ = A_z x + B_z u + q_z + \\varsigma_z, \\qquad z^+ \\sim t, \\quad
          t \\in \\mathcal T(z, b)

(eq. (1) of the source, a Markov jump linear system), where :math:`x^+` and :math:`z^+` are drawn
independently, the noise law of each mode is known from samples only, and the jump probabilities
are known up to a set (its Assumption A) or not at all (its Assumption B).

- :class:`JumpSystem`: the system record, for modes of any kind, not only linear ones;
- :func:`jump_abstraction`: puts finite models of the single modes together. Any abstraction with
  the relation of :mod:`ddma.core.random_abstraction` can be used for a mode;
- :func:`jump_target_abstraction`: the source's method, with the target points of
  :mod:`ddma.methods.target_point_abstraction` in every mode;
- :func:`mode_blind_abstraction`: the source's model for unknown jumps, which does not record the
  mode;
- :class:`JumpTransitions`: the form of the combined model.

**Where ddma departs from the source** (theory page ``R-0135``, with proofs and examples):

1. *Product.* The source multiplies intervals: the next pair :math:`(z', s')` gets
   :math:`[\\underline t\\,\\underline p, \\overline t\\,\\overline p]` (its Def. 4). This forgets
   that the jump and the landing are independent. ``product="factored"`` (default) keeps
   the two apart. Its set of distributions lies inside the source's, so its bounds are never
   worse, and one row of the single modes serves all switching actions. Such products are
   published for the coordinates of a state ([mathiesen2025scalable], Thm. 4.3, eq. (15)).
2. *Unknown jumps.* The source drops the mode from the finite model, lets the controller ignore
   it and joins the intervals of all modes. The factored model with *every* jump
   probability allowed never has a lower guarantee, and the controller may use the mode, which
   it measures anyway.
3. *Samples.* Everything said in :mod:`~ddma.methods.target_point_abstraction` about cells without
   samples and about the confidence holds for every mode.
4. *Several formulas at once.* The source finds one controller per part of a conjunction and picks
   one of them at run time. This does not satisfy the conjunction (``R-0135``, item 5).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.abstractions import Abstraction, Method
from ..core.capability import has
from ..core.constrained_zonotope import ConstrainedZonotope
from ..core.finite import ExplicitTransitions
from ..core.finite_stochastic import IntervalTransitions, MarkovTransitions, StochasticTransitions
from ..core.guarantees import Citation, Guarantee, RelationHolds
from ..core.labels import box_tests
from ..core.modes import Modes
from ..core.noise import BoxProbability, BoxProbabilityRange
from ..core.polytope import Polytope
from ..core.products import ProductSet
from ..core.random_abstraction import KIND, CellOrOutside, FiniteStochasticSystem, _is_model_of
from ..core.rectangular import RectangularPartition
from ..core.relations import Equal, Precision, Relation
from ..core.sets import Box, FiniteSet, IndexSet, UnionSet
from ..core.stochastic import StochasticDynamics
from ..core.systems import _SignatureMixin, with_output
from ..core.zonotope import Zonotope
from .target_point_abstraction import SharedRowTransitions, target_point_abstraction

__all__ = [
    "JumpInputs",
    "JumpSystem",
    "JumpTransitions",
    "ModeAndCell",
    "jump_abstraction",
    "jump_target_abstraction",
    "mode_blind_abstraction",
]

RICKARD = "rickard2023formal"
RESULT = "R-0135"
PRODUCTS = ("factored", "intervals")


# ------------------------------------------------------------------ the system
def _numbers_set(n: int) -> FiniteSet:
    return FiniteSet(np.arange(n, dtype=float)[:, None])


def _equal_sets(a, b) -> bool:
    """True only when the sets are known to be equal: the same object, or the same data for the
    kinds of sets whose plain form holds everything that decides membership."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) in (ProductSet, UnionSet):
        a, b = (s.factors if type(s) is ProductSet else s.members for s in (a, b))
        return len(a) == len(b) and all(map(_equal_sets, a, b))
    if type(a) in (Box, FiniteSet, Polytope, Zonotope, ConstrainedZonotope):
        return bool(a.to_dict() == b.to_dict())
    return False


def _boxes_inside(S, lo, hi) -> np.ndarray:
    """Per box: True only when ``S`` is known to hold it. As :func:`ddma.core.box_tests`, also for
    products."""
    if type(S) is ProductSet and S.flat:
        if S.dim != lo.shape[1]:
            raise ValueError("the set has another dimension")
        parts = zip(S.factors, S.slices)
        return np.all([_boxes_inside(f, lo[:, at], hi[:, at]) for f, at in parts], axis=0)
    if type(S) is UnionSet:
        return np.any([_boxes_inside(m, lo, hi) for m in S.members], axis=0)
    if type(S) not in (Box, FiniteSet, Polytope, Zonotope, ConstrainedZonotope):
        raise TypeError("not known for this kind of set")
    return box_tests(S, lo, hi)[0]


def _sure_hull(U) -> tuple[np.ndarray, np.ndarray]:
    """Corners of a box that surely contains ``U``. A polytope is refused: its hull comes from
    linear programs, which can take very small coefficients for zero."""
    if type(U) is ProductSet and U.flat:
        parts = [_sure_hull(f) for f in U.factors]
        return tuple(np.concatenate(side) for side in zip(*parts))
    if type(U) is UnionSet:
        lo, hi = zip(*(_sure_hull(m) for m in U.members))
        return np.min(lo, axis=0), np.max(hi, axis=0)
    if type(U) not in (Box, FiniteSet, Zonotope, ConstrainedZonotope):
        raise TypeError("not known for this kind of set")
    box = U.box_hull()
    return box.lo, box.hi


def _surely_holds(S, b: int, U) -> bool:
    """True only when the set ``S`` is known to hold :math:`(b, u)` for every :math:`u` in ``U``."""
    front = np.array([[float(b)]])
    try:
        if type(S) is ProductSet and len(S.factors) == 2 and _equal_sets(S.factors[1], U):
            return bool(_boxes_inside(S.factors[0], front, front)[0])
        if type(U) is FiniteSet:
            lo = hi = U.points
        else:
            lo, hi = (side[None] for side in _sure_hull(U))
        front = np.repeat(front, len(lo), axis=0)
        return bool(np.all(_boxes_inside(S, np.hstack([front, lo]), np.hstack([front, hi]))))
    except (AttributeError, NotImplementedError, RuntimeError, TypeError, ValueError):
        return False


def _any_jump(n: int) -> IntervalTransitions:
    """One switching action per mode, after which every mode may follow."""
    return IntervalTransitions.from_dense(np.zeros((n, 1, n)), np.ones((n, 1, n)))


@dataclass(frozen=True, eq=False)
class JumpSystem(_SignatureMixin):
    """A random system whose mode jumps at random at every step ([rickard2023formal], eq. (1)).

    - ``systems``: one :class:`~ddma.core.StochasticSystem` per mode, with the same numbers of
      states and inputs, and no worst-case disturbance;
    - ``switching``: the jump probabilities, a finite model with the modes as states and the
      switching actions as inputs: :class:`~ddma.core.MarkovTransitions` when they are known,
      :class:`~ddma.core.IntervalTransitions` when they are known up to intervals (the source's
      Assumption A), ``None`` when nothing is known (Assumption B: one action, every
      jump possible at every step);
    - ``law``: the true jump probabilities, for simulation only (default: ``switching`` when it is
      a :class:`~ddma.core.MarkovTransitions`). It must have the enabled actions of ``switching``.
      No guarantee reads it;
    - ``modes``: a :class:`~ddma.core.Modes` set or names (default: numbers);
    - ``input_space``: only needed when the modes have different input sets. It must hold
      :math:`(b, u)` for every switching action :math:`b` of a mode and every input :math:`u` of
      that mode, because the abstractions use all of them. This is checked when an abstraction is
      built, which is refused when it is not known to be true. It is known for the default.
      Otherwise the box around a mode's inputs (or every point, for a ``FiniteSet``) must lie
      in the set, or in one member of a union; inputs in a polytope are known only when the set
      is a product with that same polytope. After ``dataclasses.replace`` with other modes, give
      ``input_space=None`` to get the default again.

    A state is the vector :math:`(z, x)` and an input the vector :math:`(b, u)`, mode and action
    as numbers. The step uses the dynamics and the noise of the *current* mode; :math:`x^+` and
    :math:`z^+` are independent given :math:`(z, x, b, u)`. The probabilities may change over time
    and depend on the current state within the given set."""

    systems: tuple = ()
    switching: StochasticTransitions | None = None
    law: MarkovTransitions | None = None
    modes: Any = None
    state_space: Any = field(default=None)
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = None
    disturbance: Any = field(default=None, init=False)
    measurement_noise: Any = field(default=None, init=False)
    output_map: Any = None
    name: str = "jump_system"

    def __post_init__(self):
        systems = tuple(self.systems)
        if not systems:
            raise ValueError("a jump system needs at least one mode")
        M = len(systems)
        for s in systems:
            if getattr(s, "law", None) is None or not callable(getattr(s, "sample_step", None)):
                raise TypeError("every mode must be a StochasticSystem")
            if getattr(s, "n_w", 0):
                raise TypeError("a worst-case disturbance beside the noise is not covered")
            if s.measurement_noise is not None:
                raise TypeError("the controller needs the exact state: no measurement noise")
        if len({(s.n_x, s.n_u) for s in systems}) != 1:
            raise ValueError("all modes need the same numbers of states and inputs")
        for name in ("state_space", "input_space"):
            if getattr(self, name) is None and not all(
                _equal_sets(getattr(systems[0], name), getattr(s, name)) for s in systems
            ):
                raise ValueError(
                    f"the modes have different sets {name}: give {name}, a set of vectors that "
                    "holds those of all modes, with the mode or action in front"
                )
        if len({s.time.period for s in systems}) != 1:
            raise ValueError("all modes need the same sampling period")
        modes = Modes(M) if self.modes is None else self.modes
        modes = modes if isinstance(modes, Modes) else Modes(modes)
        if modes.n != M:
            raise ValueError(f"{modes.n} mode names for {M} modes")
        switching = _any_jump(M) if self.switching is None else self.switching
        if not isinstance(switching, (MarkovTransitions, IntervalTransitions)):
            raise TypeError("switching must be MarkovTransitions, IntervalTransitions or None")
        if switching.n_states != M or not switching.enabled_mask.any(axis=1).all():
            raise ValueError(f"switching must have {M} states, each with an enabled action")
        law = self.law
        if law is None and isinstance(switching, MarkovTransitions):
            law = switching
        if law is not None:
            if not isinstance(law, MarkovTransitions) or not np.array_equal(
                law.enabled_mask, switching.enabled_mask
            ):
                raise ValueError("law must be MarkovTransitions with the actions of switching")
            for pair in np.flatnonzero(law.enabled_mask):
                if not switching.contains(int(pair), law.row(int(pair))):
                    raise ValueError("law is not one of the jump probabilities of switching")
        first = systems[0]
        for name, value in (
            ("systems", systems),
            ("modes", modes),
            ("switching", switching),
            ("law", law),
            ("time", self.time or first.time),
        ):
            object.__setattr__(self, name, value)
        if self.state_space is None:
            space = ProductSet((_numbers_set(M), first.state_space), ("mode", "x"))
            object.__setattr__(self, "state_space", space)
        if self.input_space is None:
            space = ProductSet((_numbers_set(switching.n_inputs), first.input_space), ("b", "u"))
            object.__setattr__(self, "input_space", space)
        super().__post_init__()

    @property
    def n_modes(self) -> int:
        """:math:`M`."""
        return len(self.systems)

    @property
    def n_x(self) -> int:
        """The length of a state :math:`(z, x)`."""
        return 1 + self.systems[0].n_x

    @property
    def n_u(self) -> int:
        """The length of an input :math:`(b, u)`."""
        return 1 + self.systems[0].n_u

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: random successors."""
        return (StochasticDynamics,)

    def state(self, mode, x) -> np.ndarray:
        """The state :math:`(z, x)` of a mode (number or name) and a continuous part."""
        return np.concatenate([[float(self.modes.index(mode))], np.ravel(x)])

    def sample_step(self, rng, x, u, w=None) -> np.ndarray:
        """A random next state :math:`(z^+, x^+)`. Needs ``law``."""
        if w is not None:
            raise ValueError("a jump system has no disturbance")
        if self.law is None:
            raise TypeError("the jump probabilities are not known: give law to simulate")
        x, u = np.ravel(np.asarray(x, float)), np.ravel(np.asarray(u, float))
        z, b = int(x[0]), int(u[0])
        if z != x[0] or not 0 <= z < self.n_modes:
            raise ValueError(f"{x[0]} is not a mode number")
        if b != u[0] or not 0 <= b < self.law.n_inputs or not self.law.enabled_mask[z, b]:
            raise ValueError(f"switching action {u[0]} is not enabled in mode {z}")
        x_next = np.ravel(self.systems[z].sample_step(rng, x[1:], u[1:]))
        row = self.law.row(z * self.law.n_inputs + b)
        return np.concatenate([[float(rng.choice(row.size, p=row / row.sum()))], x_next])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            **self._signature_dict(),
            "modes": self.modes.to_dict(),
            "systems": [s.to_dict() for s in self.systems],
            "switching": type(self.switching).__name__,
        }


# ------------------------------------------------------------------ the form of the model
def _rows(model) -> tuple:
    """``(ptr, idx, lower, upper, rest, joint, rows_of)`` of a model with bounds per next state."""
    if isinstance(model, SharedRowTransitions):
        return (*model.table(), model.joint, model.rows_of)
    model = model.to_intervals()[0]
    ptr, idx, lower, upper = model.table()
    return ptr, idx, lower, upper, np.zeros(ptr.size - 1), False, lambda pairs: pairs


class JumpTransitions(StochasticTransitions):
    """The combined model of a mode chain and one finite model per mode.

    The state :math:`(z, s)` has the number ``z * S + s`` for the :math:`S` states of the single
    models, and the input :math:`(b, p)` the number ``b * P + p``, where ``P`` is the largest number
    of inputs of a single model. It is enabled when :math:`b` is enabled in :math:`z` and :math:`p`
    in the model of mode :math:`z` at :math:`s` ([rickard2023formal], Def. 4). With the sets
    :math:`\\mathcal T(z, b)` of jump probabilities and :math:`\\Gamma_z(s, p)` of landing
    probabilities:

    - ``product="factored"``: all distributions
      :math:`\\gamma(z', s') = t(z') \\, \\gamma_{z'}(s')` with :math:`t \\in \\mathcal T(z, b)` and
      :math:`\\gamma_{z'} \\in \\Gamma_z(s, p)` for each :math:`z'`. The true law has the same
      :math:`\\gamma_{z'}` for all :math:`z'`. The lowest mean of :math:`V` is the lowest mean over
      :math:`\\mathcal T(z, b)` of the lowest means of :math:`V(z', \\cdot)` over
      :math:`\\Gamma_z(s, p)` (``R-0135``, item 2);
    - ``product="intervals"``: the source's intervals
      :math:`[\\underline t(z') \\underline p(s'), \\overline t(z') \\overline p(s')]`. If the
      single models have one bound for all states that are not listed (``rest``), the largest over
      :math:`z'` is used for them. That can be looser than the source, never sharper. If the
      bound is one for their sum in every mode (``pilot``), it is kept as one for the sum over
      all modes, which is sharper than an interval for each state. Otherwise it is used for each
      state.

    Goals without a time limit need :meth:`to_intervals` first (they stop with
    ``NotImplementedError`` otherwise)."""

    def __init__(self, switching, parts: Sequence, product: str = "factored"):
        if product not in PRODUCTS:
            raise ValueError(f"product must be one of {PRODUCTS}")
        self.switching, self.parts, self.product = switching, tuple(parts), product
        self.M, self.S = len(self.parts), self.parts[0].n_states
        if switching.n_states != self.M or any(p.n_states != self.S for p in self.parts):
            raise ValueError("needs one model per mode, all with the same states")
        self.P = max(p.n_inputs for p in self.parts)
        self.B = switching.n_inputs
        ptr, idx, lower, upper = switching.to_intervals()[0].table()
        self._t_lo, self._t_hi = np.zeros((2, self.M * self.B, self.M))
        at = np.repeat(np.arange(self.M * self.B), np.diff(ptr))
        self._t_lo[at, idx], self._t_hi[at, idx] = lower, upper
        mask = np.zeros((self.M, self.S, self.B, self.P), bool)
        for z, part in enumerate(self.parts):
            on = np.zeros((self.S, self.P), bool)
            on[:, : part.n_inputs] = part.enabled_mask
            mask[z] = on[:, None, :] & switching.enabled_mask[z][None, :, None]
        self._mask = mask.reshape(self.n_states, self.n_inputs)
        self._table = self._interval_rows() if product == "intervals" else None

    @property
    def n_states(self) -> int:
        """:math:`M S`."""
        return self.M * self.S

    @property
    def n_inputs(self) -> int:
        """The number of switching actions times that of the inputs of a mode."""
        return self.B * self.P

    @property
    def enabled_mask(self) -> np.ndarray:
        """(M S, B P) bool."""
        return self._mask

    def split(self, pairs) -> tuple:
        """``(z, b, k)`` of pair numbers: mode, switching action, and the pair number in the model
        of the mode."""
        q, a = np.divmod(np.asarray(pairs, np.int64), self.n_inputs)
        z, s = np.divmod(q, self.S)
        b, p = np.divmod(a, self.P)
        sizes = np.array([m.n_inputs for m in self.parts])
        return z, b, s * sizes[z] + p

    # -------------------------------------------------------------- the source's intervals
    def _interval_rows(self) -> tuple:
        """One row per mode, switching action and row of the mode's model, as the inputs of one
        state of a :class:`SharedRowTransitions`, with the number of the first row per mode."""
        out, start, count = [], [0], 0
        tables = [_rows(p) for p in self.parts]
        # a bound on the sum of the unlisted states also bounds each of them
        joint = all(t[5] for t in tables)
        for z, (ptr, idx, lower, upper, rest, _, _) in enumerate(tables):
            size, R = np.diff(ptr), ptr.size - 1
            for b in range(self.B):
                t_lo, t_hi = self._t_lo[z * self.B + b], self._t_hi[z * self.B + b]
                on = self.switching.enabled_mask[z, b]
                row = np.repeat(np.arange(R), size)
                to = np.arange(self.M)[:, None]
                r, i = (np.broadcast_to(v, (self.M, idx.size)).ravel() for v in (row, idx))
                state = (to * self.S + idx).ravel()
                lo, hi = (t_lo[:, None] * lower).ravel(), (t_hi[:, None] * upper).ravel()
                # with joint bounds the mass of the unlisted states is that of one mode's row
                more = rest if joint else rest * t_hi.max()
                # rows that are never asked for: the action or the input is disabled
                more = np.ones(R) if not on else np.where((size == 0) & (more == 0), 1.0, more)
                if not on:
                    lo, hi = lo * 0, hi * 0 + 1
                keep = (hi > 0) | (more[r] > 0)
                by = np.argsort(r[keep] * self.n_states + state[keep], kind="stable")
                r, state, lo, hi = (v[keep][by] for v in (r, state, lo, hi))
                out.append((np.bincount(r, minlength=R), state, lo, hi, more))
                count += R
            start.append(count)
        size, state, lo, hi, more = (np.concatenate([o[i] for o in out]) for i in range(5))
        first = np.concatenate([[0], np.full(self.n_states, count)])
        model = SharedRowTransitions(
            self.n_states, np.concatenate([[0], np.cumsum(size)]), state, lo, hi, more, first,
            np.arange(count), joint=joint,
        )  # fmt: skip
        return model, np.array(start[:-1]), [(t[0].size - 1, t[6]) for t in tables]

    def _interval_row(self, z, b, k) -> np.ndarray:
        _, start, parts = self._table
        row = np.zeros(z.size, np.int64)
        for m, (R, rows_of) in enumerate(parts):
            at = z == m
            row[at] = start[m] + b[at] * R + rows_of(k[at])
        return row

    def n_transitions(self) -> int:
        """Next states with a positive upper bound, added up over all enabled pairs, for
        ``product="intervals"`` and models without a bound for unlisted states: the number of
        transitions the source reports. A row without entries (from the outside) counts 0."""
        if self._table is None:
            raise TypeError("only for product='intervals'")
        size = np.diff(self._table[0].table()[0])
        return int(size[self._interval_row(*self.split(np.flatnonzero(self._mask)))].sum())

    # -------------------------------------------------------------- the solver's question
    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """As :meth:`ddma.core.StochasticTransitions.mean`."""
        V, (z, b, k) = self._values(V), self.split(self._pairs(pairs))
        if self._table is not None:
            # by row, because the pairs of this table would need a mask of all states and rows
            used, back = np.unique(self._interval_row(z, b, k), return_inverse=True)
            return self._table[0]._row_means(V, highest, used)[back] if used.size else np.zeros(0)
        inner = np.zeros((z.size, self.M))
        for m, part in enumerate(self.parts):
            at = np.flatnonzero(z == m)
            if not at.size:
                continue
            used, back = np.unique(k[at], return_inverse=True)
            for to in range(self.M):
                values = V[to * self.S : (to + 1) * self.S]
                inner[at, to] = part.mean(values, highest, used, backend)[back]
        return self._mode_mean(inner, z * self.B + b, highest)

    def _mode_mean(self, inner, rows, highest: bool) -> np.ndarray:
        """The extreme mean of each row of ``inner`` over the jump probabilities ``rows``."""
        order = np.argsort(-inner if highest else inner, axis=1, kind="stable")
        value = np.take_along_axis(inner, order, axis=1)
        lo = np.take_along_axis(self._t_lo[rows], order, axis=1)
        gap = np.take_along_axis(self._t_hi[rows], order, axis=1) - lo
        spare = 1.0 - lo.sum(axis=1)
        before = np.cumsum(gap, axis=1) - gap
        given = np.clip(spare[:, None] - before, 0.0, gap)
        # mass that is missing or in excess by rounding is counted against the side asked for
        given[:, 0] += np.maximum(spare - given.sum(axis=1), 0.0)
        given[:, -1] += np.minimum(spare, 0.0)
        return ((lo + given) * value).sum(axis=1)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        z, b, k = (int(v[0]) for v in self.split([pair]))
        if self._table is not None:
            row = self._interval_row(*(np.array([v]) for v in (z, b, k)))
            return self._table[0]._contains(int(row[0]), gamma, tol)
        gamma = gamma.reshape(self.M, self.S)
        t = gamma.sum(axis=1)
        if not self.switching.contains(z * self.B + b, t, self.S * tol):
            return False
        return all(
            self.parts[z].contains(k, g / m, max(tol, tol * self.S / m))
            for g, m in zip(gamma, t)
            if m > self.S * tol
        )

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """The source's intervals written out per pair, looser than the factored form. For small
        models only; goals without a time limit need this form."""
        n, A = self.n_states, self.n_inputs
        tables = [p.to_intervals()[0].table() for p in self.parts]
        count, out = np.zeros(n * A, np.int64), []
        for pair in np.flatnonzero(self._mask):
            z, b, k = (int(v[0]) for v in self.split([pair]))
            ptr, idx, lower, upper = tables[z]
            at = slice(ptr[k], ptr[k + 1])
            t_lo, t_hi = self._t_lo[z * self.B + b], self._t_hi[z * self.B + b]
            to = np.flatnonzero(t_hi > 0)
            out.append(
                [
                    (to[:, None] * self.S + idx[at]).ravel(),
                    np.outer(t_lo[to], lower[at]).ravel(),
                    np.outer(t_hi[to], upper[at]).ravel(),
                ]
            )
            count[pair] = out[-1][0].size
        columns = (np.concatenate([o[i] for o in out]) for i in range(3))
        return IntervalTransitions(A, np.append(0, np.cumsum(count)), *columns), True

    def support(self) -> ExplicitTransitions:
        """The possible next states. Written out per pair: for small models only."""
        return self.to_intervals()[0].support()


# ------------------------------------------------------------------ witness and interface
@dataclass(frozen=True, eq=False)
class ModeAndCell:
    """The abstract state of :math:`(z, x)`: ``z * (K + 1) + q`` for the cell :math:`q` of
    :math:`x` (:math:`q = K` outside the grid), or only :math:`q` when ``see_mode`` is False."""

    partition: Any
    n_modes: int
    see_mode: bool = True
    name: str = field(default="mode_and_cell", init=False)

    @property
    def n_states(self) -> int:
        """The number of abstract states."""
        return (self.partition.n_cells + 1) * (self.n_modes if self.see_mode else 1)

    def abstract_state(self, x_c):
        """The abstract state of each row :math:`(z, x)` of ``x_c`` (an int for one state)."""
        x = np.asarray(x_c, float)
        rows = np.atleast_2d(x)
        z = rows[:, 0].astype(np.intp)
        if np.any(z != rows[:, 0]) or np.any((z < 0) | (z >= self.n_modes)):
            raise ValueError("the first entry of a state must be a mode number")
        q = np.asarray(CellOrOutside(self.partition).abstract_state(rows[:, 1:]))
        q = q + z * (self.partition.n_cells + 1) * self.see_mode
        return int(q[0]) if x.ndim <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_a`` is the abstract state of ``x_c`` (of every row)."""
        return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))

    def lift(self, cells, modes=None) -> np.ndarray:
        """A mask over the abstract states from a mask over the cells: ``cells`` has one entry per
        cell and may have one more for the outside (default: False). ``modes`` lists the
        mode numbers in which it holds (default: all). This is how sets are given to
        :func:`ddma.core.probability_bounds` and :func:`ddma.synthesis.pctl.synthesize_formula`."""
        cells = np.asarray(cells)
        K = self.partition.n_cells
        if cells.dtype != bool or cells.shape not in ((K,), (K + 1,)):
            raise ValueError(f"cells must hold {K} or {K + 1} booleans")
        cells = np.append(cells, False) if cells.size == K else cells.copy()
        if not self.see_mode:
            if modes is not None:
                raise ValueError("this model does not record the mode")
            return cells
        on = np.ones(self.n_modes, bool) if modes is None else np.zeros(self.n_modes, bool)
        if modes is not None:
            modes = np.asarray(modes)
            if modes.size and (
                modes.dtype.kind not in "iu" or not 0 <= modes.min() <= modes.max() < on.size
            ):
                raise ValueError(f"modes must list mode numbers from 0 to {on.size - 1}")
            on[modes.astype(int)] = True
        return (on[:, None] & cells).ravel()

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": self.n_states}


def _with_action(b: int, answer):
    """The inputs :math:`(b, u)` with :math:`u` in the set ``answer``."""
    if isinstance(answer, FiniteSet):
        points = answer.points
        return FiniteSet(np.hstack([np.full((len(points), 1), float(b)), points]))
    if isinstance(answer, Box):
        return Box(np.append(float(b), answer.lo), np.append(float(b), answer.hi))
    return ProductSet((FiniteSet([[float(b)]]), answer), ("b", "u"))


@dataclass(frozen=True, eq=False)
class JumpInputs:
    """The inputs :math:`(b, u)` that answer an abstract input: the switching action, and the answer
    of the interface of the current mode ([rickard2023formal], Sec. 5.2)."""

    interfaces: tuple
    n_cells: int
    n_inputs: int
    see_mode: bool = True
    name: str = field(default="jump_inputs", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The set of inputs, or None when the mode's interface has no answer."""
        x = np.ravel(np.asarray(x_c, float))
        b, p = divmod(int(u_a), self.n_inputs)
        q = int(x_a) % (self.n_cells + 1)
        answer = self.interfaces[int(x[0])].concrete_inputs(x[1:], q, p)
        return None if answer is None else _with_action(b, answer)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface",
            "name": self.name,
            "interfaces": [i.to_dict() for i in self.interfaces],
        }


# ------------------------------------------------------------------ the abstractions
def _checked_parts(system, parts) -> tuple:
    parts = tuple(parts)
    if not isinstance(system, JumpSystem):
        raise TypeError("needs a JumpSystem")
    if len(parts) != system.n_modes:
        raise ValueError(f"needs one abstraction for each of the {system.n_modes} modes")
    grid = getattr(getattr(parts[0].relation, "witness", None), "partition", None)
    for part, mode in zip(parts, system.systems):
        r = part.relation
        if r is None or r.kind != KIND or not isinstance(r.witness, CellOrOutside):
            raise ValueError(f"each mode needs a {KIND} on cells (CellOrOutside)")
        X = r.witness.partition
        if X is not grid and not (type(X) is type(grid) and X.same_as(grid)):
            raise ValueError("the abstractions of the modes must have the same cells")
        if not _is_model_of(part, mode):
            raise ValueError("an abstraction belongs to another system than its mode")
        if not _equal_sets(part.concrete.input_space, mode.input_space):
            raise ValueError("an abstraction was built for another input set than its mode has")
    for mode, enabled in zip(system.systems, system.switching.enabled_mask):
        for b in np.flatnonzero(enabled):
            if not _surely_holds(system.input_space, b, mode.input_space):
                raise ValueError(
                    "input_space of the jump system is not known to hold (b, u) for all actions b "
                    "and inputs u of every mode; input_space=None gives a set that does"
                )
    return parts, grid


def _record(system, X, model, interface, see_mode, parts, note, method) -> Abstraction:
    witness = ModeAndCell(X, system.n_modes, see_mode)
    labels = IndexSet(model.n_states)
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, interface)
    held = [g for p in parts for g in p.guarantees if isinstance(g.claim, RelationHolds)]
    guarantee = Guarantee(
        RelationHolds(relation),
        sources=(
            Citation(RICKARD, "Thm. 2" if see_mode else "Thm. 3"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096"),
        depends_on=tuple(held),
        note=note + "the failure probabilities of the modes are added up; jump and landing are "
        "independent given the current state and input; the confidence is about the samples and "
        "is not multiplied with any probability; not rounded outward",
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        method,
    )


def jump_abstraction(
    system: JumpSystem, parts: Sequence[Abstraction], *, product: str = "factored"
) -> Abstraction:
    """One finite model of a jump system from finite models of its modes ([rickard2023formal],
    Def. 4, Thm. 2; in this generality ``R-0135``, items 1 and 2).

    - ``parts``: per mode an abstraction of ``system.systems[z]`` with the relation of
      :func:`ddma.core.interval_abstraction`, all on the same cells. How it was made does not
      matter, and the inputs may differ between modes;
    - ``product``: ``"factored"`` or the source's ``"intervals"``, see :class:`JumpTransitions`.

    Use the result with :func:`ddma.core.probability_bounds` or :mod:`ddma.synthesis.pctl`; sets
    are given as masks, which :meth:`ModeAndCell.lift` makes. The confidence
    (:meth:`ddma.core.Guarantee.overall_confidence`) is 1 minus the sum of the failure probabilities
    of the parts; this holds also when modes share samples."""
    parts, X = _checked_parts(system, parts)
    models = [p.abstract.stochastic_transitions() for p in parts]
    model = JumpTransitions(system.switching, models, product)
    interface = JumpInputs(tuple(p.relation.interface for p in parts), X.n_cells, model.P)
    method = Method(
        "ddma.methods.jump_abstraction",
        parameters={"product": product, "modes": [p.method.to_dict() for p in parts]},
    )
    return _record(system, X, model, interface, True, parts, f"{product} product; ", method)


def _mode_models(system, X, alpha, options) -> list:
    if not isinstance(system, JumpSystem):
        raise TypeError("needs a JumpSystem")
    if alpha is not None:
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between 0 and 1")
        options = {**options, "alpha": alpha}
    known = [has(s.law, BoxProbability) and has(s.law, BoxProbabilityRange) for s in system.systems]
    if all(known):  # the arguments for samples are then refused
        return [target_point_abstraction(s, X, **options) for s in system.systems]
    if alpha is not None:
        options["alpha"] = alpha / known.count(False)
    exact = {name: v for name, v in options.items() if name in ("targets", "chunk")}
    return [
        target_point_abstraction(s, X, **(exact if k else options))
        for s, k in zip(system.systems, known)
    ]


def jump_target_abstraction(
    system: JumpSystem, X: RectangularPartition, *, alpha: float | None = None,
    product: str = "factored", **options,
) -> Abstraction:  # fmt: skip
    """The method of [rickard2023formal] for a jump system with linear modes: the abstraction of
    :func:`~ddma.methods.target_point_abstraction.target_point_abstraction` for every mode, put
    together by :func:`jump_abstraction`.

    ``alpha`` is the probability over the samples that some interval of the whole model is wrong;
    each mode with samples gets an equal share. ``options`` (``targets``, ``beta``, ``pilot``,
    ``interval``, ``unseen``) go to every mode, those about samples only to modes whose noise law is
    not known. The source's own model is ``product="intervals"``, ``interval="scenario"`` with a
    ``beta``. What it does with cells without samples is not stated; ``unseen="zero"`` is the rule
    of [badings2023robust], on which it builds, and has no confidence.

    When nothing is known about the jumps (``switching=None``), the guarantee of the factored
    model is never lower than that of :func:`mode_blind_abstraction` for the same samples and
    options. With ``product="intervals"`` it can be much lower."""
    return jump_abstraction(system, _mode_models(system, X, alpha, options), product=product)


def _joined_rows(models, k: int) -> tuple:
    """The smallest intervals that contain those of all modes, for the first ``k`` rows
    ([rickard2023formal], eq. (15)): ``(ptr, idx, lower, upper, rest, joint)``."""
    n = models[0].n_states
    tables = [m.table() for m in models]
    keys = [np.repeat(np.arange(k + 1), np.diff(t[0])) * n + t[1] for t in tables]
    every = np.unique(np.concatenate(keys))
    lower, upper = np.ones(every.size), np.zeros(every.size)
    for key, (_, _, lo, hi, rest) in zip(keys, tables):
        l_here, u_here = np.zeros(every.size), rest[every // n].copy()
        at = np.searchsorted(every, key)
        l_here[at], u_here[at] = lo, hi
        lower, upper = np.minimum(lower, l_here), np.maximum(upper, u_here)
    ptr = np.append(0, np.cumsum(np.bincount(every // n, minlength=k + 1)))
    rest = np.max([t[4] for t in tables], axis=0)
    return ptr, every % n, lower, upper, rest, all(m.joint for m in models)


def mode_blind_abstraction(
    system: JumpSystem, X: RectangularPartition, *, alpha: float | None = None, **options
) -> Abstraction:
    """The model of [rickard2023formal], Sec. 4.3, for jumps about which nothing is known: the
    abstract state is the cell alone, a target point is enabled when *every* mode can steer to it
    from the whole cell (eq. (14)), and each interval is the smallest that contains those of all
    modes (eq. (15)). Thm. 3 of the source: the bounds hold for every sequence of modes.

    The controller applies the input of the current mode for a target point that was chosen
    without looking at the mode. The guarantee of :func:`jump_target_abstraction` (factored) is
    never lower on a system with ``switching=None``, at :math:`M` times as many states. What this
    model has in addition: its bounds also hold when the next mode depends on where :math:`x^+`
    lands. Arguments as in :func:`jump_target_abstraction`; sets must not depend on the mode."""
    parts, X = _checked_parts(system, _mode_models(system, X, alpha, options))
    n, inputs = X.n_cells + 1, [p.relation.interface for p in parts]
    if system.switching.n_inputs > 1:
        raise ValueError("the switching actions have no meaning when the jumps are unknown")
    k = len(inputs[0].targets)
    enabled = None
    for i in inputs:  # (cell, target) as one number; the outside state has the target k
        here = np.repeat(np.arange(n), np.diff(i.first)) * (k + 1) + i.row
        enabled = here if enabled is None else np.intersect1d(enabled, here, assume_unique=True)
    first = np.append(0, np.cumsum(np.bincount(enabled // (k + 1), minlength=n)))
    row = enabled % (k + 1)
    ptr, idx, lower, upper, rest, joint = _joined_rows([p.abstract.model for p in parts], k)
    model = SharedRowTransitions(n, ptr, idx, lower, upper, rest, first, row, joint=joint)
    interface = JumpInputs(
        tuple(replace(i, first=first, row=row) for i in inputs), X.n_cells, model.n_inputs, False
    )
    method = Method(
        "ddma.methods.jump_abstraction",
        parameters={"product": "mode_blind", "modes": [p.method.to_dict() for p in parts]},
    )
    note = "holds for every sequence of modes; "
    return _record(system, X, model, interface, False, parts, note, method)
