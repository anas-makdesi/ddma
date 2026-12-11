"""Adapters for outside abstraction toolboxes (roadmap MS, "abstraction import" shape).

An abstraction toolbox computes a finite abstraction (and often a controller) in its own
program; ddma exchanges files with it, never links it. Each adapter reads the tool's files
into ddma's records (a :class:`ddma.methods.symbolic.GridAbstraction`, a winning set and its allowed
inputs) and writes ddma's abstractions in the tool's format, so the tool can also serve as
an outside game solver for any ddma abstraction.

- :mod:`ddma.tools.abstraction.scots`: SCOTS v0.2 (Rungger and Zamani 2016), sparse
  transition functions and static controllers in its ``.scs`` text format.
"""

from . import scots

__all__ = ["scots"]
