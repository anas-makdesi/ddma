"""Shared part of the oracles that call an outside reachability tool."""

from __future__ import annotations

import numpy as np

from ...core import Assumption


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
    """A :class:`ddma.core.bound.oracles.SuccessorOracle` backed by an outside tool.

    Subclasses set ``name``, ``tool``, ``sources``, the statement of what the tool computes
    (``_method_statement``) and ``_compute(lo, hi, uw_lo, uw_hi) -> (ylo, yhi, ok)`` on
    augmented rows (input and disturbance stacked). A row the tool could not finish
    (``ok`` False) gets the box of all of R^n, so the pair is disabled in a grid abstraction
    (sound: nothing is claimed for it); ``failures`` counts such rows.

    :meth:`set_image` (the :class:`ddma.core.bound.oracles.SetOracle` protocol) also returns the
    tool's own sets: while it runs, ``_want_sets`` is True and ``_compute`` returns a fourth
    item, per row a list of :class:`ddma.core.Zonotope` (the tool's set at tau, order-reduced
    by the tool to at most ``set_order`` generators per dimension; one per branch when the
    tool splits the set). The box stays the tool's box of its unreduced set.
    """

    #: generators per state dimension the tool keeps in a returned zonotope (its own order
    #: reduction, an over-approximation)
    set_order = 10
    _want_sets = False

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
        return self._image(lo, hi, u, False)[:2]

    def set_image(self, lo, hi, u):
        """``(ylo, yhi, sets)``: the boxes of :meth:`box_image` and, per row, the tool's
        zonotopes at tau (a list of :class:`ddma.core.Zonotope`; empty for a row the tool
        could not finish). Every successor lies in the box and in one of the zonotopes, as
        computed by the tool (the same result as the box)."""
        return self._image(lo, hi, u, True)

    def _image(self, lo, hi, u, want_sets):
        lo = np.atleast_2d(np.asarray(lo, float))
        hi = np.atleast_2d(np.asarray(hi, float))
        k, n = lo.shape
        if n != self.field.n_x or hi.shape != lo.shape:
            raise ValueError(f"cells must be rows of {self.field.n_x} bounds")
        m = self.field.n_u
        u = np.asarray(u, float).reshape(k, m) if m else np.zeros((k, 0))
        uw_lo = np.hstack([u, np.broadcast_to(self.w_lo, (k, self.field.n_w))])
        uw_hi = np.hstack([u, np.broadcast_to(self.w_hi, (k, self.field.n_w))])
        self._want_sets = bool(want_sets)
        try:
            out = self._compute(lo, hi, uw_lo, uw_hi)
        finally:
            self._want_sets = False
        ylo, yhi, ok = out[:3]
        ylo, yhi, ok = np.array(ylo, float), np.array(yhi, float), np.asarray(ok, bool)
        ylo[~ok], yhi[~ok] = -np.inf, np.inf
        self.calls += k
        self.failures += int((~ok).sum())
        if not want_sets:
            return ylo, yhi, None
        if len(out) < 4 or out[3] is None:
            raise RuntimeError(f"{self.tool} returned no sets")
        sets = [list(z) if good else [] for z, good in zip(out[3], ok)]
        if len(sets) != k:
            raise RuntimeError(f"{self.tool} returned sets for {len(sets)} of {k} rows")
        return ylo, yhi, sets

    #: the published soundness result of the method the tool runs, as a sentence with its
    #: citation keys (set by each tool)
    _soundness_statement = ""
    #: soundness steps for which ddma found no published statement (named, not hidden)
    _unsourced = ()

    def _covers_model(self) -> bool:
        """True when the disturbances the tool covers include those of the concrete model
        (subclasses narrow this, e.g. JuliaReach covers only constant disturbances)."""
        return True

    def assumption(self) -> Assumption:
        """What the boxes rest on: the tool's sound over-approximation (the published
        soundness result of its method, :attr:`_soundness_statement`) for the disturbances it
        covers, with the trust that remains stated: the vector field given to the tool is the
        model (ddma checks the expression against the Python vector field), the tool's own
        floating-point handling, and the tool's output, which ddma uses as returned without
        recomputing it. Certified (a sound method, as ddma's own model-based methods) when the
        covered disturbances include the model's (:meth:`_covers_model`)."""
        unsourced = (
            "; no published soundness statement found by ddma for: " + "; ".join(self._unsourced)
            if self._unsourced
            else ""
        )
        return Assumption(
            "outside_tool_reachability",
            statement=(
                f"{self.tool}: {self._method_statement}; the returned box (and, when asked "
                "for, the returned zonotopes: one of them) contains x(tau) of "
                f"x' = f(x, u, w) for every x(0) in the cell, u held constant and "
                f"{self._disturbance_statement}. Sound by the method's published result: "
                f"{self._soundness_statement}{unsourced}. Trusted: the expression given to the "
                "tool is the model's vector field (checked by ddma at random points), the "
                "tool's implementation and its floating-point rounding, and its output, which "
                "ddma uses as returned (no recomputation)"
            ),
            parameters={
                "tool": self.tool,
                "tau": self.tau,
                "set_order": int(self.set_order),
                **self.parameters(),
            },
            certified=self._covers_model(),
            source=self.sources[0] if self.sources else None,
        )

    def parameters(self) -> dict:
        """The tool settings recorded in the assumption."""
        return {}

    @staticmethod
    def _zonotopes(rows, n):
        """Per row, the list of :class:`ddma.core.Zonotope` from the bridges' plain form
        (a list of ``{"c": [...], "G": [...]}``; ``G`` as n rows, or flat column-major)."""
        from ...core import Zonotope

        out = []
        for row in rows:
            zs = []
            for d in row or ():
                c = np.asarray(d["c"], float).reshape(-1)[:n]
                G = np.asarray(d.get("G", []), float)
                if G.size == 0:
                    G = np.zeros((n, 0))
                elif G.ndim == 1:
                    G = G.reshape(-1, n).T  # flat, column-major (generator after generator)
                zs.append(Zonotope(c, G[:n]))
            out.append(zs)
        return out

    def _compute(self, lo, hi, uw_lo, uw_hi):  # pragma: no cover - abstract
        raise NotImplementedError
