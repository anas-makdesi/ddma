"""Output ranges of discrete-time linear systems over a finite horizon.

:func:`linear_output_range` computes, for :math:`x_{t+1} = A x_t + B u_t`,
:math:`y_t = C x_t + D u_t`, the exact interval of each output at each step over every
initial state in a box (or a linear image of a box) and every input sequence with values in
a box. By superposition,

.. math::

    y_t = C A^t x_0 + \\sum_{s < t} C A^{t-1-s} B u_s + D u_t,

and each term ranges over a box independently of the others, so the largest value of
:math:`y_{t,i}` is the sum of the support functions of the boxes in the directions of the
rows: with centres :math:`c_x, c_u` and radii :math:`r_x, r_u`,

.. math::

    \\max y_{t,i} = (C A^t c_x)_i + |C A^t|_i r_x + \\sum_{s < t} \\big( (C A^s B c_u)_i
    + |C A^s B|_i r_u \\big) + (D c_u)_i + |D|_i r_u ,

attained by the corner :math:`x_0 = c_x + \\operatorname{sign}((C A^t T)_i) r_x` (:math:`T = I`
without an image) and the input corners chosen the same way per step. This is the support
function of the discrete-time reachable set
:math:`\\Omega_t = A^t X_0 \\oplus \\bigoplus_{s<t} A^s B U` in the direction of the output row,
by the linear-image and Minkowski-sum rules of [leguernic2010reachability], Prop. 2, and the
support function of a box of Prop. 1 (there for a box centred at 0; a centre adds a linear
term); the sum has the form of their eq. (9), which they state for a time-discretised
continuous system [elementary step on the cited rules]. So the range is exact (attained) at
every step and output, separately.

:class:`OutputRange` holds such a range together with values known to be attained, the two
capabilities the ``output_verification`` task of :mod:`ddma.comparison` reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = ["OutputRange", "linear_output_range"]


def _centre_radius(S, n: int, name: str):
    lo, hi = np.asarray(S.lo, float), np.asarray(S.hi, float)
    if lo.shape != (n,) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError(f"{name} must be a bounded box of dimension {n}")
    return (lo + hi) / 2, (hi - lo) / 2


def linear_output_range(A, B, C, X0, U, steps: int, *, D=None, T=None):
    """Exact output interval of a discrete-time linear system at steps ``0..steps``.

    ``X0`` and ``U`` are bounded boxes (``lo``, ``hi``). With ``T`` given, the initial set is
    the linear image :math:`T X_0` (for example the initial set :math:`W^\\top X_0` of a
    reduced model), else :math:`X_0` itself. Returns ``(lo, hi)``, each of shape
    ``(steps + 1, p)``: for each step and output, the smallest and largest value over every
    initial state and every input sequence; both are attained (see the module).
    Cost: ``steps`` products of a ``p x n`` matrix with ``A``.
    """
    A = np.asarray(A, float)
    B = np.asarray(B, float)
    C = np.atleast_2d(np.asarray(C, float))
    n, m = B.shape
    p = C.shape[0]
    D = np.zeros((p, m)) if D is None else np.atleast_2d(np.asarray(D, float))
    T = np.eye(n) if T is None else np.atleast_2d(np.asarray(T, float))
    cx, rx = _centre_radius(X0, T.shape[1], "X0")
    cu, ru = _centre_radius(U, m, "U")
    steps = int(steps)
    if steps < 0:
        raise ValueError("steps must be non-negative")
    lo = np.empty((steps + 1, p))
    hi = np.empty((steps + 1, p))
    direct_c, direct_r = D @ cu, np.abs(D) @ ru
    past_c, past_r = np.zeros(p), np.zeros(p)
    M = C.copy()  # C A^t
    for t in range(steps + 1):
        MT = M @ T
        c = MT @ cx + past_c + direct_c
        r = np.abs(MT) @ rx + past_r + direct_r
        lo[t], hi[t] = c - r, c + r
        MB = M @ B
        past_c += MB @ cu
        past_r += np.abs(MB) @ ru
        M = M @ A
    return lo, hi


@dataclass(frozen=True)
class OutputRange:
    """Output bounds over a horizon, the result form of the ``output_verification`` task.

    - ``lo``, ``hi`` (``(steps + 1, p)``): every output of the system at step ``t`` lies in
      ``[lo[t], hi[t]]`` (outer bounds).
    - ``attained_lo``, ``attained_hi``: for each step and output, some admissible run takes a
      value at most ``attained_lo[t, i]`` and some (maybe other) run a value at least
      ``attained_hi[t, i]`` (inner values; ``None`` if the method gives none). They prove a
      violation when they leave the safe set.
    - ``guarantee``: the core :class:`ddma.core.Guarantee` of the outer bounds.
    """

    lo: np.ndarray
    hi: np.ndarray
    attained_lo: np.ndarray | None = None
    attained_hi: np.ndarray | None = None
    guarantee: Any = None
    info: dict = field(default_factory=dict)

    @property
    def steps(self) -> int:
        """The horizon (last step)."""
        return self.lo.shape[0] - 1

    def output_bounds(self):
        """Outer bounds ``(lo, hi)``."""
        return self.lo, self.hi

    def attained_bounds(self):
        """Inner values ``(attained_lo, attained_hi)`` (``None`` when not given)."""
        if self.attained_lo is None or self.attained_hi is None:
            return None
        return self.attained_lo, self.attained_hi
