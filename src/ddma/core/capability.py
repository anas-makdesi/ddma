"""Asking an object for a capability (M1 review, finding D2).

The core interface spec makes dynamics and set operations *capabilities*: small protocols
(:class:`~ddma.core.PointDynamics`, :class:`~ddma.core.BoxDynamics`,
:class:`~ddma.core.Sampleable`, ...) that an object offers or not. A structural
``isinstance`` check looks only for the method names, so it gives wrong answers for a
record whose methods exist but raise: a continuous-time :class:`~ddma.core.LinearSystem`
has ``step`` and ``successor_box`` (both raise), and a
:class:`~ddma.core.DataDrivenSystem` with no model has ``successor_box`` (it raises).

:func:`has` is the one question kernels, the falsifier, the refinement and the comparison
harness ask. An object may declare what it offers with a method ``capabilities()``
returning protocol classes; for a registered capability the declaration is then the
answer, and ``isinstance`` is the fallback for objects that declare nothing (so every
existing model keeps working). The capability list is open: :func:`register_capability`
adds a protocol a method module defines. The mechanism is new (no published source; a
software design choice).
"""

from __future__ import annotations

from typing import Any

__all__ = ["capabilities", "has", "register_capability", "registered_capabilities"]

_CAPABILITIES: list[type] = []


def register_capability(protocol: type) -> type:
    """Add ``protocol`` to the capabilities that :func:`has` answers from an object's
    declaration (open registry; usable as a class decorator). Returns ``protocol``."""
    if not isinstance(protocol, type):
        raise TypeError("a capability is a (runtime-checkable) protocol class")
    if protocol not in _CAPABILITIES:
        _CAPABILITIES.append(protocol)
    return protocol


def registered_capabilities() -> tuple[type, ...]:
    """The registered capability protocols, in registration order."""
    return tuple(_CAPABILITIES)


def _declared(obj) -> frozenset | None:
    f = getattr(type(obj), "capabilities", None)
    if f is None or not callable(f):
        return None
    return frozenset(obj.capabilities())


def _members(cap: type) -> list[str]:
    """The public members a capability protocol asks for."""
    return [n for n in vars(cap) if not n.startswith("_")]


def _added_below_declaration(obj, cap: type) -> bool:
    """True when every member of ``cap`` is defined by a subclass below the class whose
    ``capabilities()`` the object inherits: a subclass that adds a capability without
    overriding the declaration still reports it."""
    mro = type(obj).__mro__
    decl = next(i for i, k in enumerate(mro) if "capabilities" in vars(k))
    below = mro[:decl]
    members = _members(cap)
    return bool(members) and all(any(n in vars(k) for k in below) for n in members)


def _offers(declared, cap: type) -> bool:
    # a declared class offers ``cap`` when cap is the class or one of its bases
    return any(cap is c or cap in getattr(c, "__mro__", ()) for c in declared)


def has(obj: Any, cap: type) -> bool:
    """Whether ``obj`` offers the capability ``cap`` (a protocol class).

    When ``obj`` declares ``capabilities()`` and ``cap`` is registered, the declaration is
    the answer (a declared subprotocol counts), except that a subclass which defines the
    capability's methods itself, below the class that declares, also offers it. Otherwise
    the answer is ``isinstance(obj, cap)``. Kernels should ask this, never a bare ``isinstance``.
    """
    declared = _declared(obj)
    if declared is not None and cap in _CAPABILITIES:
        if _offers(declared, cap):
            return True
        return _added_below_declaration(obj, cap) and isinstance(obj, cap)
    return isinstance(obj, cap)


def capabilities(obj: Any) -> tuple[type, ...]:
    """The registered capabilities ``obj`` offers, as :func:`has` answers them."""
    return tuple(c for c in _CAPABILITIES if has(obj, c))
