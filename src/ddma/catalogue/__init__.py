"""The method catalogue: every method ddma knows, described once (core change 7).

An entry (:class:`MethodEntry`) holds a method's name, what it computes (``task``), where it
is published (``sources``), what it may see (``access``: data, simulator or model), its
complexity, what it needs of the data, its version, and its *recipe*: ``run(view, ctx)``,
the standard way to apply the method to a problem, returning an :class:`Outcome` (the
result, a summary of its guarantee, the method's own metrics and its full record).

The comparison harness (:mod:`ddma.comparison`) reads the catalogue; it does not own it::

    from ddma import catalogue

    for entry in catalogue.methods("invariant_set"):
        print(entry.name, entry.access, [c.key for c in entry.sources])

Adding a method is one :func:`register` call next to the method's code. The design is
ddma's own (no published source).
"""

from ._entry import (
    ACCESS,
    COMPLEXITY_SYMBOLS,
    BatchController,
    BoxBounds,
    Citation,
    Complexity,
    ComplexityStep,
    ControllerProvider,
    GuaranteeSummary,
    Membership,
    MethodEntry,
    Outcome,
    StaticController,
    ValueSet,
)
from ._registry import BUILTIN_RECIPES, get_method, methods, register, unregister

__all__ = [
    "ACCESS",
    "BUILTIN_RECIPES",
    "COMPLEXITY_SYMBOLS",
    "BatchController",
    "BoxBounds",
    "Citation",
    "Complexity",
    "ComplexityStep",
    "ControllerProvider",
    "GuaranteeSummary",
    "Membership",
    "MethodEntry",
    "Outcome",
    "StaticController",
    "ValueSet",
    "get_method",
    "methods",
    "register",
    "unregister",
]
