"""Data points read with an error, turned into exact points for one-sided bounds (R-0206).

A sensor shows :math:`\\hat z = z + v` with :math:`v \\in [\\underline v, \\overline v]`, so the
true point lies in the box :math:`\\hat z - \\overline v \\le z \\le \\hat z - \\underline v` with
centre :math:`c` and half-widths :math:`h`. Let :math:`f` have slopes in :math:`[-a_j, b_j]`,
:math:`a_j, b_j \\ge 0`, and let :math:`\\bar r` bound its value at the true point from above.
Whatever the true point is,

.. math:: f(z') \\le \\bar r + \\sum_j \\max(b_j (t_j + h_j),\\; -a_j (t_j - h_j)),
          \\qquad t = z' - c,

and the right-hand side is the growth cone of one *exact* data point: its place is
:math:`c_j + s_j`, its value :math:`\\bar r + \\sum_j \\delta_j`, with

.. math:: s_j = h_j \\frac{a_j - b_j}{a_j + b_j}, \\qquad
          \\delta_j = \\frac{2 h_j a_j b_j}{a_j + b_j}.

Lower bounds use the mirrored point :math:`c - s`, with value :math:`\\underline r -
\\sum_j \\delta_j`. The bound is that of Jin, Khajenejad and Yong 2022 (Thm. 1 with
eq. (3)); writing it as one shifted point is [elementary]. A monotone :math:`f`
(:math:`a_j = 0`, no upper limit on the slope) gives :math:`s_j = -h_j` and
:math:`\\delta_j = 0`: the upper bound is used from the lowest true point down, the lower
bound from the highest one up [elementary].
"""

from __future__ import annotations

import numpy as np

__all__ = ["error_bounds", "slope_shift", "sign_shift", "shifted_points"]


def error_bounds(error, d: int, name: str = "error"):
    """``(lo, hi)`` arrays (d,) of an error box, or None when the error is zero.

    ``error``: None (exact), a number or an array ``e`` (the box :math:`[-e, e]`), a pair
    ``(lo, hi)`` given as a **tuple**, or a box with ``lo`` and ``hi``. A tuple of two
    numbers >= 0 for two coordinates is refused: it could also mean one radius per coordinate.
    """
    if error is None:
        return None
    if hasattr(error, "lo") and hasattr(error, "hi"):
        lo, hi = error.lo, error.hi
    elif isinstance(error, tuple):
        if len(error) != 2:
            raise ValueError(f"{name}: a tuple must be the pair (lo, hi)")
        lo, hi = error
        if d == 2 and np.ndim(lo) == 0 and np.ndim(hi) == 0 and lo >= 0 and hi > 0:
            raise ValueError(
                f"{name}: {error} could be the pair (lo, hi) or one radius per coordinate; give "
                "a Box, or an array of the two radii"
            )
    else:
        r = np.asarray(error, float)
        if np.any(r < 0):
            raise ValueError(f"{name}: an error radius must be >= 0")
        lo, hi = -r, r
    try:
        lo = np.broadcast_to(np.asarray(lo, float), (d,)).copy()
        hi = np.broadcast_to(np.asarray(hi, float), (d,)).copy()
    except ValueError:
        raise ValueError(f"{name} must have one entry per coordinate ({d})") from None
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(lo > hi):
        raise ValueError(f"{name}: the error box must be finite with lo <= hi")
    if not (lo.any() or hi.any()):
        return None
    return lo, hi


def slope_shift(J_lo, J_hi, h):
    """``(s, delta)`` of the module docstring for slopes in ``[J_lo, J_hi]`` (widened to
    contain 0, which changes nothing: see R-0206) and half-widths ``h``, arrays (n,)."""
    a = np.maximum(-np.asarray(J_lo, float), 0.0)
    b = np.maximum(np.asarray(J_hi, float), 0.0)
    h = np.asarray(h, float)
    total = a + b
    safe = np.where(total > 0, total, 1.0)
    s = np.where(a == 0, -h, np.where(b == 0, h, h * (a - b) / safe))  # one-sided: exact
    return np.where(total > 0, s, 0.0), 2.0 * h * (a / safe) * b


def sign_shift(signs, h):
    """``(s, delta)`` for a monotone function: non-decreasing (+1), non-increasing (-1) or
    constant (0) in each coordinate, with no limit on its slope."""
    s = -np.sign(np.asarray(signs, float)) * np.asarray(h, float)
    return s, np.zeros_like(s)


def shifted_points(Z, z_error, shift):
    """``(Z_up, Z_lo)``: where the readings ``Z`` (K, n) count for upper and lower bounds."""
    lo, hi = z_error
    # c + s and c - s, formed as Z minus one number so that one-sided shifts stay exact
    half = 0.5 * (hi - lo)
    mid = 0.5 * (hi + lo)
    up = np.where(shift == -half, hi, np.where(shift == half, lo, mid - shift))
    dn = np.where(shift == -half, lo, np.where(shift == half, hi, mid + shift))
    return Z - up, Z - dn
