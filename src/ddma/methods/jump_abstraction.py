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

- :func:`jump_abstraction`: puts finite models of the single modes together;
- :func:`jump_target_abstraction`: the source's method, with the target points of
  :mod:`ddma.methods.target_point_abstraction` in every mode;
- :func:`mode_blind_abstraction`: the source's model for unknown jumps, which does not record the
  mode;
- :class:`JumpTransitions`: the form of the combined model.

The general part lives in :mod:`ddma.core.finite_model.random_modes`: the system record
:class:`~ddma.core.JumpSystem`, chances that depend on the state, resets, and
:func:`~ddma.core.random_mode_abstraction` for every other method.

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
from dataclasses import replace

import numpy as np

from ..core.capability import has
from ..core.finite_model.random_abstraction import KIND
from ..core.finite_model.random_modes import (
    JumpInputs,
    JumpSystem,
    ModeAndCell,
    ModeTransitions,
    _checked_parts,
)
from ..core.finite_model.random_modes import _record as _core_record
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation
from ..core.system.noise import BoxProbability, BoxProbabilityRange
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
PRODUCTS = ("factored", "shared", "intervals")


def _rows(model) -> tuple:
    """``(ptr, idx, lower, upper, rest, joint, rows_of)`` of a model with bounds per next state."""
    if isinstance(model, SharedRowTransitions):
        return (*model.table(), model.joint, model.rows_of)
    model = model.to_intervals()[0]
    ptr, idx, lower, upper = model.table()
    return ptr, idx, lower, upper, np.zeros(ptr.size - 1), False, lambda pairs: pairs


class JumpTransitions(ModeTransitions):
    """The combined model of a mode chain and one finite model per mode ([rickard2023formal], Def.
    4): :class:`~ddma.core.ModeTransitions` with its products ``"factored"`` (default) and
    ``"shared"``, and in addition the source's own product:

    - ``product="intervals"``: the source's intervals
      :math:`[\\underline t(z') \\underline p(s'), \\overline t(z') \\overline p(s')]`. If the
      single models have one bound for all states that are not listed (``rest``), the largest over
      :math:`z'` is used for them. That can be looser than the source, never sharper. If the
      bound is one for their sum in every mode (``pilot``), it is kept as one for the sum over
      all modes, which is sharper than an interval for each state. Otherwise it is used for each
      state.

    Goals without a time limit work with the first two; ``"intervals"`` needs :meth:`to_intervals`
    first (it stops with ``NotImplementedError`` otherwise)."""

    def __init__(self, switching, parts: Sequence, product: str = "factored"):
        if product not in PRODUCTS:
            raise ValueError(f"product must be one of {PRODUCTS}")
        multiplied = product == "intervals"
        super().__init__(switching, parts, "factored" if multiplied else product)
        self.product, self._table = product, None
        if multiplied:
            self.one_law = False
            self._table = self._interval_rows()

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
                t_lo, t_hi = self._lo[z, b, 0, 0], self._hi[z, b, 0, 0]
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
        if self._table is None:
            return super().mean(V, highest, pairs, backend)
        V, (z, b, k) = self._values(V), self.split(self._pairs(pairs))
        # by row, because the pairs of this table would need a mask of all states and rows
        used, back = np.unique(self._interval_row(z, b, k), return_inverse=True)
        return self._table[0]._row_means(V, highest, used)[back] if used.size else np.zeros(0)

    def _check_listed(self, lo, hi) -> None:
        if self._table is not None:
            raise NotImplementedError(
                "goals without a time limit need to_intervals() for product='intervals'"
            )
        super()._check_listed(lo, hi)

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        if self._table is None:
            return super()._contains(pair, gamma, tol)
        z, b, k = (int(v[0]) for v in self.split([pair]))
        row = self._interval_row(*(np.array([v]) for v in (z, b, k)))
        return self._table[0]._contains(int(row[0]), gamma, tol)


# ------------------------------------------------------------------ the abstractions
def _numbered_parts(system, parts) -> tuple:
    """The parts and their cells, for a system within reach of the source's method."""
    parts, _, X = _checked_parts(system, parts)
    if system.resets or not hasattr(system.switching, "to_intervals"):
        raise ValueError(
            "resets and chances that depend on the state are done by "
            "ddma.core.random_mode_abstraction"
        )
    if parts[0].relation.kind != KIND:
        raise ValueError(f"each mode needs a {KIND} on cells (CellOrOutside)")
    return parts, X


def _record(system, X, model, interface, see_mode, parts, note, method) -> Abstraction:
    sources = (
        Citation(RICKARD, "Thm. 2" if see_mode else "Thm. 3"),
        Citation("badings2025probabilistic", "Def. 7 (the relation)"),
    )
    return _core_record(
        system, X, model, interface, see_mode, parts, note, method,
        sources=sources, results=(RESULT, "R-0096"),
    )  # fmt: skip


def jump_abstraction(
    system: JumpSystem, parts: Sequence[Abstraction], *, product: str = "factored"
) -> Abstraction:
    """One finite model of a jump system from finite models of its modes ([rickard2023formal],
    Def. 4, Thm. 2; in this generality ``R-0135``, items 1 and 2).

    - ``parts``: per mode an abstraction of ``system.systems[z]`` with the relation of
      :func:`ddma.core.interval_abstraction`, all on the same cells. How it was made does not
      matter, and the inputs may differ between modes;
    - ``product``: ``"factored"``, ``"shared"`` or the source's ``"intervals"``, see
      :class:`JumpTransitions`.

    Use the result with :func:`ddma.core.probability_bounds` or :mod:`ddma.synthesis.pctl`; sets
    are given as masks, which :meth:`ModeAndCell.lift` makes. The confidence
    (:meth:`ddma.core.Guarantee.overall_confidence`) is 1 minus the sum of the failure probabilities
    of the parts; this holds also when modes share samples."""
    parts, X = _numbered_parts(system, parts)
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
    parts, X = _numbered_parts(system, _mode_models(system, X, alpha, options))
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
