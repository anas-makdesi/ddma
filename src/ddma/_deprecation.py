"""Deprecated names kept as aliases (roadmap M1.6).

The keywords and attributes of the disturbance (``w_lo``, ``w_hi``), the Jacobian bounds
(``J_lo``, ``J_hi``; ``A_lo``, ``B_lo``, ...) and the data target (``R``, ``r``) follow the
notation table of the Concepts page. The names used before (``d_lo``, ``g_lo``, ``jx_lo``,
``Y``, ...) still work for at least one minor release and emit a ``DeprecationWarning``.
A keyword whose meaning changed is refused instead (:func:`removed_keywords`, for example
``n_w_pairs`` of :func:`ddma.scenario_confidence`), because an alias would give a wrong
result without an error.
"""

from __future__ import annotations

import functools
import warnings

__all__ = ["renamed_keywords", "removed_keywords", "deprecated_attribute"]

#: why ``n_w_pairs`` is not an alias of ``n_scenarios`` (its meaning changed in PR 34)
N_W_PAIRS_REMOVED = (
    "it was the number of pairs drawn, but the confidence of TAC 2024, Prop. 9 needs N, the "
    "number of independent pairs; pass n_scenarios=info['n_scenarios'] from "
    "estimate_derivative_bounds(..., full_output=True)"
)

#: shown in every warning, so users find the table
_SEE = "see the notation table of the Concepts page (roadmap M1.6)"


def renamed_keywords(**renames: str):
    """Decorator: accept the old keyword names in ``renames`` (old -> new) with a warning.

    Positional calls are unaffected. Passing both the old and the new name raises
    ``TypeError``, as passing one keyword twice would.
    """

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, new in renames.items():
                if old in kwargs:
                    if new in kwargs:
                        raise TypeError(
                            f"{func.__qualname__}() got both '{old}' (deprecated) and '{new}'"
                        )
                    warnings.warn(
                        f"{func.__qualname__}(): keyword '{old}' is deprecated, use '{new}'; "
                        + _SEE,
                        DeprecationWarning,
                        stacklevel=2,
                    )
                    kwargs[new] = kwargs.pop(old)
            return func(*args, **kwargs)

        wrapper.__deprecated_keywords__ = dict(renames)
        return wrapper

    return decorate


def _setstate_renamed(self, state):
    """``__setstate__`` installed on classes with renamed attributes: an object pickled
    before the rename stores the old keys, which the class-level property would hide; move
    them to the new names (with a warning) so that old pickles keep working (M1 review C13)."""
    slots = None
    if isinstance(state, tuple) and len(state) == 2:
        state, slots = state
    state = dict(state or {})
    renames = {}
    for klass in reversed(type(self).__mro__):
        renames.update(klass.__dict__.get("_ddma_renamed_attributes", {}))
    moved = [old for old in renames if old in state]
    for old in moved:
        value = state.pop(old)
        state.setdefault(renames[old], value)
    if moved:
        warnings.warn(
            f"an object of {type(self).__name__} pickled with the old attribute names "
            f"{sorted(moved)} was loaded under the new names; " + _SEE,
            DeprecationWarning,
            stacklevel=2,
        )
    self.__dict__.update(state)
    for k, v in (slots or {}).items():
        object.__setattr__(self, k, v)


class _RenamedAttribute(property):
    # A property for a renamed attribute; on its class it also installs a ``__setstate__``
    # that reads pickles with the old name (unless the class defines its own). No class
    # docstring: before Python 3.12 it would hide each property's own ``__doc__``.

    def __set_name__(self, owner, name):
        table = owner.__dict__.get("_ddma_renamed_attributes")
        if table is None:
            table = {}
            owner._ddma_renamed_attributes = table
        table[name] = self._ddma_new
        if "__setstate__" not in owner.__dict__ and not any(
            "__setstate__" in k.__dict__ and k.__dict__["__setstate__"] is not _setstate_renamed
            for k in owner.__mro__[1:]
            if k is not object
        ):
            owner.__setstate__ = _setstate_renamed


def removed_keywords(**reasons: str):
    """Decorator: refuse the keywords in ``reasons`` (keyword -> explanation) with a
    ``TypeError`` that gives the explanation.

    For a keyword whose meaning changed, so that mapping it to the new name would silently
    give a wrong result (M1 review, finding C2: ``n_w_pairs`` of
    :func:`ddma.scenario_confidence` counted the pairs drawn, the new ``n_scenarios`` counts
    the independent pairs).
    """

    def decorate(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            for old, why in reasons.items():
                if old in kwargs:
                    raise TypeError(f"{func.__qualname__}(): keyword '{old}' was removed: {why}")
            return func(*args, **kwargs)

        wrapper.__removed_keywords__ = dict(reasons)
        return wrapper

    return decorate


def deprecated_attribute(old: str, new: str) -> property:
    """A property ``old`` that reads and writes the attribute ``new``, with a warning.

    Objects pickled while the attribute was still called ``old`` load with it under ``new``
    (a ``__setstate__`` is added to the class unless it defines its own)."""

    def _warn():
        warnings.warn(
            f"attribute '{old}' is deprecated, use '{new}'; " + _SEE,
            DeprecationWarning,
            stacklevel=3,
        )

    def fget(self):
        _warn()
        return getattr(self, new)

    def fset(self, value):
        _warn()
        setattr(self, new, value)

    fget.__doc__ = f"Deprecated alias of ``{new}`` (roadmap M1.6)."
    p = _RenamedAttribute(fget, fset, doc=fget.__doc__)
    p.__doc__ = fget.__doc__  # a property subclass drops ``doc`` before Python 3.12
    p._ddma_new = new
    return p
