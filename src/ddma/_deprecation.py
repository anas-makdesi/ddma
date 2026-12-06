"""Deprecated names kept as aliases (roadmap M1.6).

The keywords and attributes of the disturbance (``w_lo``, ``w_hi``), the Jacobian bounds
(``J_lo``, ``J_hi``; ``A_lo``, ``B_lo``, ...) and the data target (``R``, ``r``) follow the
notation table of the Concepts page. The names used before (``d_lo``, ``g_lo``, ``jx_lo``,
``Y``, ...) still work for at least one minor release and emit a ``DeprecationWarning``.
"""

from __future__ import annotations

import functools
import warnings

__all__ = ["renamed_keywords", "deprecated_attribute"]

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
