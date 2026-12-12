"""Records of the registered methods (core change 2): helpers the run functions use to give
their :class:`ddma.core.Abstraction` record, or a :class:`ddma.core.NoRecord` reason, in
:attr:`ddma.comparison.Outcome.record`."""

from __future__ import annotations

import numpy as np

from ..core import Box, NoRecord, restrict

__all__ = ["grid_record", "map_record", "pending"]


def concrete_of(view, box=None):
    """The concrete system of a run's record: the entry's (sampled) system on the model
    track, on the state set ``box`` when given; ``None`` on the data and simulator tracks
    (the builder's default, an unknown system on its own sets, is then the concrete
    side: those methods do not see the system).

    ``box`` may reach past the entry's state set (the forward-complete model on a centred
    grid enables pairs on the union of its cells). The record's concrete side is then the
    entry's dynamics extended to that box (:func:`ddma.core.restrict` with
    ``allow_larger=True``): that is the system the method's relation is about, and it
    holds only if the method's bounds (flow, growth or Jacobian bounds, stated on the
    entry's sets) also hold on the larger box; the record does not check this."""
    if getattr(view, "access", "data") != "model":
        return None
    system = view.system
    if box is not None:
        try:
            system = restrict(system, Box(box.lo, box.hi))
        except ValueError:
            system = restrict(system, Box(box.lo, box.hi), allow_larger=True)
    return system


def grid_record(abst, view):
    """A zero-argument callable giving ``abst.as_abstraction(system)`` with
    :func:`concrete_of` (the grid's enabling box as state set): built by the harness after
    the run time is measured.

    On the data and simulator tracks the concrete side is an
    :class:`ddma.core.UnknownSystem` on the grid's enabling box whose input set is the
    entry's input set ``U`` for every form of :class:`ddma.methods.symbolic.GridAbstraction`
    built without a system (when the entry has ``U``), so that every grid record of the
    harness states the true input set, with the abstract inputs a subset of it
    (:math:`U_a \\subseteq U_c`, Reissig et al. 2017, Def. V.2), as the model track does;
    without ``U`` the builder's own default (its ``input_set``, else its input points)
    stays. This is the one input-set rule of the grid records (final
    pass FP-4); every grid recipe gives its record through this function."""

    def make():
        box = getattr(abst, "domain", None)
        if box is None:
            box = getattr(abst, "state_set", None)
        system = concrete_of(view, box)
        U = getattr(view, "sets", {}).get("U")
        if system is None and U is not None and _default_is_input_points(abst):
            system = _unknown_on(abst, box, U)
        return abst.as_abstraction(system)

    return make


def _default_is_input_points(abst) -> bool:
    """True for a grid abstraction built without a system whose record would otherwise take
    a default input set (:class:`ddma.methods.symbolic.GridAbstraction` and its forms; not
    :class:`ddma.SymbolicAbstraction`, whose chain record takes its input set from its input
    partition, thesis Thm. 3)."""
    from ..methods.data_abstraction import SymbolicAbstraction
    from ..methods.symbolic import GridAbstraction

    return (
        isinstance(abst, GridAbstraction)
        and not isinstance(abst, SymbolicAbstraction)
        and getattr(abst, "concrete", None) is None
    )


def _unknown_on(abst, box, U):
    """:class:`ddma.core.UnknownSystem` ``T_sys`` on the grid's enabling box (its state
    partition's box when it has none) with input set ``U`` and the grid's time domain."""
    from ..core import DiscreteTime, UnknownSystem

    if box is None:
        box = Box(abst.X.lo, abst.X.hi)
    t = getattr(abst, "time", None)
    return UnknownSystem(
        Box(box.lo, box.hi), U, time=DiscreteTime() if t is None else t, name="T_sys"
    )


def pending(reason: str) -> NoRecord:
    """A :class:`ddma.core.NoRecord` of kind ``"pending"``: the method is not yet on the
    record contract (the registry test lists these, and the list may only shrink)."""
    return NoRecord("pending", reason)


def map_record(
    view, model, guarantee, *, name: str, n_r: int, parameters=None, w_lo=None, w_hi=None
):
    """A zero-argument callable giving the record of a set-valued model of a static map
    (model task): an :class:`ddma.core.Abstraction` from the map to
    :class:`ddma.core.ModelMap` ``(Z, model)`` with no relation and the model's
    containment ``guarantee`` (claim :class:`ddma.core.ModelContainment`; TAC 2024,
    Def. 3, 4; thesis Sec. 3.1).

    The concrete side is the entry's map on the model track, else an
    :class:`ddma.core.UnknownMap` on the domain ``view.sets["Z"]`` with the disturbance box
    ``[w_lo, w_hi]`` the model assumes. ``model`` gives ``bounds(z)``; ``name`` and
    ``parameters`` go into the record's :class:`ddma.core.Method` (sources: the
    guarantee's); ``n_r``: the number of values of the map."""
    from ..core import Abstraction, Method, ModelMap, UnknownMap

    def make():
        Z = view.sets["Z"]
        concrete = concrete_of(view)
        if concrete is None:
            W = None if w_lo is None else Box(np.ravel(w_lo), np.ravel(w_hi))
            concrete = UnknownMap(Z, n_r, W, name="F")
        abstract = ModelMap(Z, model, int(n_r), name="S")
        method = Method(name, tuple(guarantee.sources), dict(parameters or {}))
        return Abstraction(concrete, abstract, None, (guarantee,), method)

    return make
