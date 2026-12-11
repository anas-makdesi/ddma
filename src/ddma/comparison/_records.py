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

    ``box`` may reach past the entry's state set: grids with cells centred on the ends of
    each axis (``grid="centred"``, as Reissig et al. 2017, Sec. IX-A) enable pairs on the
    union of their cells. The record's concrete side is then the entry's dynamics on that
    larger box (:func:`ddma.core.restrict` with ``allow_larger=True``), which is what the
    method's relation is about; the entries' sampled dynamics are defined there."""
    if getattr(view, "access", "data") != "model":
        return None
    system = view.system
    if box is not None:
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
