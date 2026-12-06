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
    """A property ``old`` that reads and writes the attribute ``new``, with a warning."""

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
    return property(fget, fset, doc=fget.__doc__)
