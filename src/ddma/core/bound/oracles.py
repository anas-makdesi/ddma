"""Successor oracles: anything that bounds the one-step reachable set of a box of states.

A *successor oracle* answers one question: given a box of states :math:`[\\underline x,
\\overline x]` and an input point :math:`u` (held over one step, or over one sampling period
:math:`\\tau` in continuous time), return a box that contains every successor of every state
of the box under :math:`u` and every disturbance. Reachability tools are oracles of this
kind: interval methods (TIRA, :mod:`ddma.methods.interval_reachability`; immrax embeddings,
:mod:`ddma.methods.embedding`), mixed-monotone decompositions (:mod:`ddma.methods.mixed_monotone`),
growth bounds (:mod:`ddma.methods.symbolic`), and set-based tools such as CORA or JuliaReach
(zonotopes, Taylor models; their box hull is an oracle answer).

Any oracle gives a finite abstraction on a grid: a transition from cell :math:`q` under
:math:`u` to every closed cell that meets the oracle's box, a pair disabled when the box
leaves :math:`X`; "x lies in the cell" is then a feedback refinement relation from the
concrete system to the abstraction ([reissig2017feedback], Def. V.2 and Thm. VIII.4 for
growth bounds; for any box over-approximation the same argument holds [elementary]; also
[meyer2021interval], Sec. 10.1, eq. (10.2), where it is called an alternating simulation).
:func:`build_oracle_abstraction` is that construction; it is
:func:`ddma.methods.symbolic.build_box_abstraction` with the oracle's assumption and sources.

The protocol (:class:`SuccessorOracle`) is deliberately small so that outside tools fit:

- ``box_image(lo, hi, u) -> (ylo, yhi)``: rows of boxes (k, n) and input points (k, m), to
  rows of boxes (k, n) (or (L, k, n) for a union of L boxes);
- ``assumption() -> Assumption``: what the boxes rest on (one
  :class:`ddma.core.Assumption`, uncertified when an ingredient is assumed but not known to
  hold, for example a numerical integration whose error is neglected);
- ``sources``: citations of the method;
- ``name``: a short name for notes;
- ``margin`` (optional, default 0): the relative margin against rounding by which every box
  was widened with :func:`ddma.core.geometry.sets.widen`. The grid builders take it off again when
  they check that a step stays in :math:`X` (:func:`ddma.core.geometry.sets.boxes_inside`); without
  it a box that passes :math:`X` only by its margin is refused.

An oracle may also offer ``set_image(lo, hi, u) -> (ylo, yhi, sets)`` (:class:`SetOracle`):
the same boxes plus, per row, a list of sets (each with the capability
:class:`ddma.core.MeetsBoxes`, e.g. the zonotopes a tool computed) such that every successor
lies in the box and in one of the listed sets. ``build_oracle_abstraction(...,
use_sets=True)`` then keeps a successor cell only if it meets the box and one of the sets
(both contain every successor, so their intersection does [elementary]), and stores the
exact successor rows in the grid abstraction, which :func:`ddma.safety` and
:func:`ddma.reach_avoid` use.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from .. import Assumption, Citation, Guarantee, ModelContainment

__all__ = [
    "SetOracle",
    "SuccessorOracle",
    "build_oracle_abstraction",
    "oracle_guarantee",
    "refine_with_sets",
]

FRR_DEF = Citation("reissig2017feedback", "Def. V.2 (feedback refinement relation)")
ABSTRACTION_SOURCE = Citation("meyer2021interval", "Sec. 10.1, eq. (10.2)")


@runtime_checkable
class SuccessorOracle(Protocol):
    """A box over-approximation of the one-step (one-period) reachable set of a box."""

    name: str
    sources: tuple

    def box_image(self, lo, hi, u):
        """``(ylo, yhi)`` containing every successor of the cells ``[lo, hi]`` (k, n) under
        the input points ``u`` (k, m) and every disturbance."""
        ...

    def assumption(self) -> Assumption:
        """What the boxes rest on."""
        ...


@runtime_checkable
class SetOracle(Protocol):
    """A successor oracle that also returns the sets behind its boxes."""

    def set_image(self, lo, hi, u):
        """``(ylo, yhi, sets)``: the boxes of :meth:`SuccessorOracle.box_image` and, per row,
        a list of sets (capability :class:`ddma.core.MeetsBoxes`) such that every successor
        lies in the box and in one of the sets; an empty list adds nothing to the box."""
        ...


def oracle_guarantee(oracle) -> Guarantee:
    """What one answer of ``oracle`` is worth: :class:`ddma.core.ModelContainment` (every
    successor lies in the returned box) under ``oracle.assumption()``."""
    return Guarantee(
        ModelContainment(),
        assumptions=(oracle.assumption(),),
        sources=tuple(oracle.sources),
        note=f"successor oracle {oracle.name}; floating point, not outward-rounded",
    )


def build_oracle_abstraction(
    oracle,
    X,
    inputs,
    cells,
    *,
    assume_invariant: bool = False,
    cells_may_leave_X: bool = False,
    system=None,
    method_name: str | None = None,
    use_sets: bool = False,
    successor_sets: str = "union",
):
    """Grid abstraction from a successor oracle: for each cell of a uniform grid of
    ``cells`` per axis of the box ``X`` (or a :class:`ddma.RectangularPartition`, or cells of
    any size and place: :class:`ddma.AdaptiveBoxPartition`, :class:`ddma.BoxPartition`) and each
    input point of ``inputs`` (p, m), the successors are the closed cells that meet
    ``oracle.box_image(cell, u)``; a pair whose box leaves ``X`` is disabled (the "Out"
    state of [meyer2021interval], Sec. 10.1, from which nothing continues). "x lies in the
    cell" is a feedback refinement relation from the concrete system to the result
    ([reissig2017feedback], Def. V.2, Prop. VII.1 for disabled pairs [elementary]).
    Returns a :class:`ddma.methods.symbolic.GridAbstraction` that :func:`ddma.safety` and
    :func:`ddma.reach_avoid` accept. ``assume_invariant``, ``cells_may_leave_X``,
    ``system`` (the discrete-time core system record, for ``as_abstraction()``) and
    ``method_name`` (default ``"ddma.oracles"``) and ``successor_sets`` (how a union of
    boxes from the oracle is read: ``"union"``, default, or ``"hull"``): as in
    :func:`ddma.methods.symbolic.build_box_abstraction`.

    ``use_sets``: the oracle is a :class:`SetOracle`; each pair keeps only the cells of its
    index box that meet one of the returned sets (:func:`refine_with_sets`), and the
    abstraction stores these exact successor rows. Same relation: every successor still
    lies in a kept cell [elementary]."""
    from ...methods.symbolic import build_box_abstraction

    if use_sets and successor_sets == "hull":
        raise ValueError(
            "use_sets=True stores exact successor rows, which synthesis always reads; "
            "successor_sets='hull' would be ignored"
        )
    if not use_sets:
        box_image = oracle.box_image
        store = None
    else:
        if not callable(getattr(oracle, "set_image", None)):
            raise TypeError("use_sets=True needs an oracle with set_image (a SetOracle)")
        store = []

        def box_image(lo, hi, u):
            ylo, yhi, sets = oracle.set_image(lo, hi, u)
            store.append(sets)
            return ylo, yhi

    abst = build_box_abstraction(
        box_image,
        X,
        inputs,
        cells,
        assume_invariant=assume_invariant,
        cells_may_leave_X=cells_may_leave_X,
        assumption=oracle.assumption(),
        how=f"box images from the successor oracle {oracle.name}",
        sources=tuple(oracle.sources) + (ABSTRACTION_SOURCE, FRR_DEF),
        system=system,
        method_name=method_name or "ddma.oracles",
        successor_sets=successor_sets,
        margin=getattr(oracle, "margin", 0.0),
    )
    abst.rests_on = tuple(getattr(oracle, "rests_on", ()))
    if store is not None:
        refine_with_sets(abst, store)
        abst.how += "; successor cells: those that also meet the oracle's sets"
    return abst


def refine_with_sets(abst, sets_per_input) -> None:
    """Store exact successor rows in the grid abstraction ``abst``: for the enabled pair
    ``(q, p)``, the cells of its index box (``first``/``last``) that meet one of the sets
    ``sets_per_input[p][q]`` (:meth:`ddma.core.MeetsBoxes.meets_boxes`; an empty list keeps
    the whole index box). Every successor lies in the box and in one of the sets, so it
    lies in a kept cell, and the relation of ``abst`` stays a feedback refinement
    [elementary]. Sets ``succ_ptr``/``succ_idx``, ``box_transitions`` (the count before
    refinement) and ``set_fallbacks`` (pairs whose sets met no cell of the box: the box is
    kept; nonzero only for inconsistent sets)."""
    Xp = abst.X
    n_q, n_p = abst.enabled.shape
    if len(sets_per_input) != n_p or any(s is not None and len(s) != n_q for s in sets_per_input):
        raise ValueError(f"need one list of sets per input ({n_p}) and per cell ({n_q})")
    box_count = abst.n_transitions()
    fallbacks = 0
    ptr = np.zeros(n_q * n_p + 1, np.int64)
    rows = []
    for q in range(n_q):
        for p in range(n_p):
            if not abst.enabled[q, p]:
                rows.append(np.zeros(0, np.intp))
                continue
            cells = abst.successor_cells(q, p)
            sets = sets_per_input[p][q] if sets_per_input[p] is not None else ()
            if sets and cells.size:
                lo, hi = Xp.cell_boxes(cells)
                keep = np.zeros(cells.size, bool)
                for S in sets:
                    keep |= np.asarray(S.meets_boxes(lo, hi), bool)
                if keep.any():
                    cells = cells[keep]
                else:  # cannot happen for sound sets inside X: keep the box, count it
                    fallbacks += 1
            rows.append(cells)
    for i, r in enumerate(rows):
        ptr[i + 1] = ptr[i] + r.size
    idx = np.concatenate(rows) if rows else np.zeros(0, np.intp)
    abst.succ_idx = idx.astype(np.int32 if Xp.n_cells < 2**31 else np.int64)
    abst.succ_ptr = ptr
    abst.box_transitions = box_count
    abst.set_fallbacks = fallbacks
