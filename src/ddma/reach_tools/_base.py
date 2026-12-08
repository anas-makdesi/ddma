"""Shared part of the oracles that call an outside reachability tool."""

from __future__ import annotations

import numpy as np

from ..core import Assumption


def _box(B, k, what):
    """``(lo, hi)`` arrays of size ``k`` from a Box-like object, a pair, or None (zeros)."""
    if B is None:
        return np.zeros(k), np.zeros(k)
    lo, hi = (B.lo, B.hi) if hasattr(B, "lo") else B
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    if lo.size != k or hi.size != k:
        raise ValueError(f"{what} needs {k} bounds, got {lo.size} and {hi.size}")
    if np.any(lo > hi) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError(f"{what} must be a bounded nonempty box")
    return lo, hi


class ToolOracle:
    """A :class:`ddma.oracles.SuccessorOracle` backed by an outside tool.

    Subclasses set ``name``, ``tool``, ``sources``, the statement of what the tool computes
    (``_method_statement``) and ``_compute(lo, hi, uw_lo, uw_hi) -> (ylo, yhi, ok)`` on
    augmented rows (input and disturbance stacked). A row the tool could not finish
    (``ok`` False) gets the box of all of R^n, so the pair is disabled in a grid abstraction
    (sound: nothing is claimed for it); ``failures`` counts such rows.
    """

    name = "tool"
    tool = "tool"
    sources: tuple = ()
    _method_statement = ""
    _disturbance_statement = "every measurable disturbance signal with values in W"

    def __init__(self, field, tau, W=None):
        self.field = field
        self.tau = float(tau)
        if not self.tau > 0:
            raise ValueError("the period tau must be positive")
        self.w_lo, self.w_hi = _box(W, field.n_w, "W")
        self.failures = 0
        self.calls = 0

    # --- protocol --------------------------------------------------------------------
    def box_image(self, lo, hi, u):
        """``(ylo, yhi)``: a box containing :math:`x(\\tau)` for every :math:`x(0)` in the
        rows ``[lo, hi]`` (k, n), the inputs ``u`` (k, m) held over ``[0, tau]``, and the
        disturbances of :attr:`assumption`, as computed by the tool."""
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        k, n = lo.shape
        if n != self.field.n_x or hi.shape != lo.shape:
            raise ValueError(f"cells must be rows of {self.field.n_x} bounds")
        m = self.field.n_u
        u = np.asarray(u, float).reshape(k, m) if m else np.zeros((k, 0))
        uw_lo = np.hstack([u, np.broadcast_to(self.w_lo, (k, self.field.n_w))])
        uw_hi = np.hstack([u, np.broadcast_to(self.w_hi, (k, self.field.n_w))])
        ylo, yhi, ok = self._compute(lo, hi, uw_lo, uw_hi)
        ylo, yhi, ok = np.array(ylo, float), np.array(yhi, float), np.asarray(ok, bool)
        ylo[~ok], yhi[~ok] = -np.inf, np.inf
        self.calls += k
        self.failures += int((~ok).sum())
        return ylo, yhi

    def assumption(self) -> Assumption:
        """What the boxes rest on: the tool's over-approximation for the disturbances it
        covers. Always uncertified (ddma does not check the tool's sets), so guarantees built
        on the oracle are conditional on the tool."""
        return Assumption(
            "outside_tool_reachability",
            statement=(
                f"{self.tool}: {self._method_statement}; the returned box contains x(tau) of "
                f"x' = f(x, u, w) for every x(0) in the cell, u held constant and "
                f"{self._disturbance_statement} (result of the tool, trusted: ddma does not "
                "check it; floating point as the tool rounds it)"
            ),
            parameters={"tool": self.tool, "tau": self.tau, **self.parameters()},
            # the tool's result is not checked by ddma, so the assumption is never
            # certified: a guarantee from an outside tool is conditional on the tool
            certified=False,
            source=self.sources[0] if self.sources else None,
        )

    def parameters(self) -> dict:
        """The tool settings recorded in the assumption."""
        return {}

    def _compute(self, lo, hi, uw_lo, uw_hi):  # pragma: no cover - abstract
        raise NotImplementedError
