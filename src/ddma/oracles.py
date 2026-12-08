"""Successor oracles: anything that bounds the one-step reachable set of a box of states.

A *successor oracle* answers one question: given a box of states :math:`[\\underline x,
\\overline x]` and an input point :math:`u` (held over one step, or over one sampling period
:math:`\\tau` in continuous time), return a box that contains every successor of every state
of the box under :math:`u` and every disturbance. Reachability tools are oracles of this
kind: interval methods (TIRA, :mod:`ddma.interval_reachability`; immrax embeddings,
:mod:`ddma.embedding`), mixed-monotone decompositions (:mod:`ddma.mixed_monotone`), growth
bounds (:mod:`ddma.symbolic`), and set-based tools such as CORA or JuliaReach (zonotopes,
Taylor models; their box hull is an oracle answer).

Any oracle gives a finite abstraction on a grid: a transition from cell :math:`q` under
:math:`u` to every closed cell that meets the oracle's box, a pair disabled when the box
leaves :math:`X`; "x lies in the cell" is then a feedback refinement relation from the
concrete system to the abstraction ([reissig2017feedback], Def. V.2 and Thm. VIII.4 for
growth bounds; for any box over-approximation the same argument holds [elementary]; also
[meyer2021interval], Sec. 10.1, eq. (10.2), where it is called an alternating simulation).
:func:`build_oracle_abstraction` is that construction; it is
:func:`ddma.symbolic.build_box_abstraction` with the oracle's assumption and sources.

The protocol (:class:`SuccessorOracle`) is deliberately small so that outside tools fit:

- ``box_image(lo, hi, u) -> (ylo, yhi)``: rows of boxes (k, n) and input points (k, m), to
  rows of boxes (k, n) (or (L, k, n) for a union of L boxes);
- ``assumption() -> Assumption``: what the boxes rest on (one
  :class:`ddma.core.Assumption`, uncertified when an ingredient is assumed but not known to
  hold, for example a numerical integration whose error is neglected);
- ``sources``: citations of the method;
- ``name``: a short name for notes.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .core import Assumption, Citation, Guarantee, ModelContainment

__all__ = ["SuccessorOracle", "build_oracle_abstraction", "oracle_guarantee"]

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
):
    """Grid abstraction from a successor oracle: for each cell of a uniform grid of
    ``cells`` per axis of the box ``X`` (or a :class:`ddma.RectangularPartition`) and each
    input point of ``inputs`` (p, m), the successors are the closed cells that meet
    ``oracle.box_image(cell, u)``; a pair whose box leaves ``X`` is disabled (the "Out"
    state of [meyer2021interval], Sec. 10.1, from which nothing continues). "x lies in the
    cell" is a feedback refinement relation from the concrete system to the result
    ([reissig2017feedback], Def. V.2, Prop. VII.1 for disabled pairs [elementary]).
    Returns a :class:`ddma.symbolic.GridAbstraction` that :func:`ddma.safety` and
    :func:`ddma.reach_avoid` accept. ``assume_invariant``, ``cells_may_leave_X``,
    ``system`` (the discrete-time core system record, for ``as_abstraction()``) and
    ``method_name`` (default ``"ddma.oracles"``): as in
    :func:`ddma.symbolic.build_box_abstraction`."""
    from .symbolic import build_box_abstraction

    return build_box_abstraction(
        oracle.box_image,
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
    )
