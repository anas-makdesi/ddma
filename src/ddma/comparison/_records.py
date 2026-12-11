"""Records of the registered methods (core change 2): helpers the run functions use to give
their :class:`ddma.core.Abstraction` record, or a :class:`ddma.core.NoRecord` reason, in
:attr:`ddma.comparison.Outcome.record`."""

from __future__ import annotations

from ..core import Box, NoRecord, restrict

__all__ = ["grid_record", "pending"]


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
    the run time is measured."""

    def make():
        box = getattr(abst, "domain", None)
        if box is None:
            box = getattr(abst, "state_set", None)
        return abst.as_abstraction(concrete_of(view, box))

    return make


def pending(reason: str) -> NoRecord:
    """A :class:`ddma.core.NoRecord` of kind ``"pending"``: the method is not yet on the
    record contract (the registry test lists these, and the list may only shrink)."""
    return NoRecord("pending", reason)
