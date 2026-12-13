"""Optimized cell shapes for grid abstractions (Weber, Rungger, Reissig 2017).

For a growth-bound grid abstraction ([reissig2017feedback], Def. VIII.3; ddma.methods.symbolic) on
a uniform grid with cell widths :math:`\\eta = (\\eta_1, \\dots, \\eta_n)`, the source
[weber2017optimized] predicts the number of successor cells of one (cell, input) pair by

.. math:: E(\\eta) = \\prod_{i=1}^n \\frac{1}{\\eta_i}\\Big(p_i + \\sum_{j=1}^n A_{ij}\\eta_j\\Big)
   \\qquad \\text{(eq. (2))},

with :math:`A = I + e^{L(u)\\tau}` and :math:`p = 2(Az + v(u))` for a growth bound
:math:`\\beta(r, u) = e^{L(u)\\tau} r + v(u)` and measurement errors :math:`[-z, z]`
(Thm. IV.1, eq. (10)). It is the exact expected count when the successor centre is uniformly
distributed over a cell (Thm. IV.1 and Lemma IV.2). Among grids with a fixed cell volume
:math:`e^\\gamma`, the source picks the widths that minimise the sum of :math:`E` over all
growth bounds (eqs. (23)-(24)); in the variables :math:`x = \\log\\eta` the problem is
convex on the plane :math:`\\sum_i x_i = \\gamma` (Thm. V.1), and it has a unique solution
when some :math:`L^{(i)}` or the bordered matrix of eq. (25) is irreducible (Thm. V.4;
for a single :math:`E`, the irreducibility condition of Thm. V.2 is necessary and
sufficient).

This module computes the coefficients, the prediction, the irreducibility conditions and the
optimal widths, and turns widths into whole cell counts on a state box. The choice of the
grid does not touch soundness: every grid gives a feedback refinement relation
([reissig2017feedback], Thm. VIII.4), so the abstraction built on the chosen grid keeps the
guarantee of :func:`ddma.methods.symbolic.build_abstraction`. The prediction is a heuristic for
cost, not a guarantee.

ddma's own additions (new, not in the source; flagged on the methods page): the rounding of
the optimal widths to whole cell counts on a box (:func:`cells_for_widths`), the solver
(projected gradient on :math:`\\log \\widetilde E`, which is convex since every :math:`E`
is log-convex in :math:`x`), and :func:`unclipped_successor_counts` (the source's count with
the overflow cells ignored, for checking the prediction).
"""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np

from ..core import Citation

__all__ = [
    "CellShape",
    "bordered_matrix",
    "cells_for_widths",
    "growth_bound_coefficients",
    "has_unique_optimum",
    "is_irreducible",
    "optimal_cell_widths",
    "predicted_successors",
    "predicted_transitions",
    "size_coefficients",
    "unclipped_successor_counts",
    "unique_optimum_from_growth",
]

WEBER = "weber2017optimized"
PREDICTION_SOURCE = Citation(WEBER, "eq. (2), Thm. IV.1 and Lemma IV.2 (arXiv:1711.01637)")
CONVEX_SOURCE = Citation(WEBER, "Thm. V.1 (convexity of g(x) = E(exp x) on the volume plane)")
UNIQUE_SOURCE = Citation(
    WEBER, "Thm. V.2 (unique minimiser of (12) iff A or (A p; 1 1) irreducible)"
)
HEURISTIC_SOURCE = Citation(WEBER, "eqs. (23)-(24), Thm. V.4 (sum over growth bounds)")


def size_coefficients(Phi, v, z=None) -> tuple[np.ndarray, np.ndarray]:
    """``(A, p)`` of [weber2017optimized], Thm. IV.1, eq. (10): :math:`A = I + \\Phi` and
    :math:`p = 2(Az + v)` for a growth bound :math:`\\beta(r) = \\Phi r + v` with
    :math:`\\Phi = e^{L\\tau}` (n, n), :math:`v \\ge 0` (n,), and measurement errors
    :math:`[-z, z]` (default 0; ddma's grid abstractions model none)."""
    Phi = np.asarray(Phi, float)
    n = Phi.shape[0]
    if Phi.shape != (n, n):
        raise ValueError(f"Phi must be square, got shape {Phi.shape}")
    v = np.asarray(v, float).ravel()
    z = np.zeros(n) if z is None else np.asarray(z, float).ravel()
    if v.size != n or z.size != n:
        raise ValueError(f"v and z need {n} entries")
    if np.any(Phi < 0) or np.any(v < 0) or np.any(z < 0):
        raise ValueError("Phi, v and z must be nonnegative")
    A = np.eye(n) + Phi
    return A, 2.0 * (A @ z + v)


def growth_bound_coefficients(growth_bound, inputs, z=None) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(A, p)`` (:func:`size_coefficients`) for every input point of ``inputs`` (k, m),
    from a growth bound with a ``matrices(u) -> (Phi, v)`` method, such as
    :class:`ddma.methods.symbolic.LipschitzGrowthBound` (Thm. VIII.5 of [reissig2017feedback]:
    :math:`\\Phi = e^{L(u)\\tau}`, :math:`v = \\int_0^\\tau e^{L(u)s}\\bar w\\,ds`)."""
    make = getattr(growth_bound, "matrices", None)
    if not callable(make):
        raise TypeError(
            "the growth bound must be affine in r with a matrices(u) -> (Phi, v) method "
            "(e.g. ddma.methods.symbolic.LipschitzGrowthBound); E(eta) of eq. (2) needs that form"
        )
    out = []
    for u in np.atleast_2d(np.asarray(inputs, float)):
        Phi, v = make(u)
        out.append(size_coefficients(Phi, v, z))
    return out


def predicted_successors(eta, A, p) -> np.ndarray:
    """:math:`E(\\eta)` of [weber2017optimized], eq. (2): the expected number of successor
    cells of one pair on the grid with widths ``eta`` ((n,) or (k, n); positive) when the
    successor centre is uniform over a cell (Thm. IV.1)."""
    eta = np.asarray(eta, float)
    if np.any(eta <= 0):
        raise ValueError("cell widths must be positive")
    A, p = np.asarray(A, float), np.asarray(p, float)
    return np.prod((p + eta @ A.T) / eta, axis=-1)


def predicted_transitions(eta, coefficients, n_cells=1.0, weights=None) -> np.ndarray:
    """:math:`n_{cells}\\,\\widetilde E(\\eta)`, with :math:`\\widetilde E = \\sum_i w_i
    E_{A^{(i)}, p^{(i)}}` ([weber2017optimized], eq. (24)): the predicted number of
    transitions when every cell shares the growth bounds of ``coefficients`` (one ``(A, p)``
    per input point, as in :func:`ddma.methods.symbolic.build_abstraction`). ``weights``: how many
    (cell, input) pairs each growth bound stands for per cell (default 1 each)."""
    w = np.ones(len(coefficients)) if weights is None else np.asarray(weights, float).ravel()
    if w.size != len(coefficients):
        raise ValueError("weights need one entry per (A, p)")
    total = sum(wi * predicted_successors(eta, A, p) for wi, (A, p) in zip(w, coefficients))
    return n_cells * total


def is_irreducible(M) -> bool:
    """Irreducibility in the sense of [weber2017optimized], Sec. II: for any ``r != s`` there
    is a path of distinct indices from ``r`` to ``s`` along positive off-diagonal entries
    (the diagonal and negative entries play no part; a 1 x 1 matrix is irreducible). Checked
    as strong connectivity of the graph ``i -> j`` iff ``M[i, j] > 0``, ``i != j``."""
    M = np.asarray(M, float)
    n = M.shape[0]
    if M.shape != (n, n):
        raise ValueError(f"M must be square, got shape {M.shape}")
    G = (M > 0) & ~np.eye(n, dtype=bool)

    def reach(adj):
        seen = np.zeros(n, bool)
        seen[0] = True
        stack = [0]
        while stack:
            i = stack.pop()
            for j in np.nonzero(adj[i] & ~seen)[0]:
                seen[j] = True
                stack.append(int(j))
        return seen.all()

    return bool(reach(G) and reach(G.T))


def bordered_matrix(A, p) -> np.ndarray:
    """:math:`\\begin{pmatrix} A & p \\\\ \\mathbf 1^\\top & 1 \\end{pmatrix}`
    ([weber2017optimized], Thms. V.1-V.2)."""
    A, p = np.asarray(A, float), np.asarray(p, float).ravel()
    n = A.shape[0]
    return np.block([[A, p[:, None]], [np.ones((1, n)), np.ones((1, 1))]])


def has_unique_optimum(A, p) -> bool:
    """Whether minimising :math:`E_{A,p}` at fixed cell volume has exactly one minimiser
    ([weber2017optimized], Thm. V.2: iff ``A`` or :func:`bordered_matrix` is irreducible;
    needs a positive diagonal of ``A``, which holds for :math:`A = I + e^{L\\tau}`)."""
    A = np.asarray(A, float)
    if np.any(np.diag(A) <= 0):
        raise ValueError("Thm. V.2 needs a positive diagonal of A")
    return is_irreducible(A) or is_irreducible(bordered_matrix(A, p))


def unique_optimum_from_growth(L, v, z=None) -> bool:
    """The sufficient condition of [weber2017optimized], Thm. V.4, for one growth bound:
    ``L`` (essentially nonnegative) or
    :math:`\\begin{pmatrix} L & z + Lz + v \\\\ \\mathbf 1^\\top & 1 \\end{pmatrix}` (eq. (25))
    is irreducible. When it holds for one input point, the sum :math:`\\widetilde E` over all
    of them has a unique minimiser at every cell volume (Thm. V.4)."""
    L = np.asarray(L, float)
    n = L.shape[0]
    off = L[~np.eye(n, dtype=bool)]
    if np.any(off < 0):
        raise ValueError("L must be essentially nonnegative (off-diagonal entries >= 0)")
    v = np.asarray(v, float).ravel()
    z = np.zeros(n) if z is None else np.asarray(z, float).ravel()
    return is_irreducible(L) or is_irreducible(bordered_matrix(L, z + L @ z + v))


@dataclasses.dataclass
class CellShape:
    """Result of :func:`optimal_cell_widths`.

    - ``widths``: the optimal cell widths :math:`\\eta` (n,), product = ``volume``.
    - ``predicted``: :math:`\\widetilde E(\\eta)` (predicted successors per cell, summed
      over the growth bounds).
    - ``unique``: whether some summand meets the hypothesis of Thm. V.1 (``A`` or the
      bordered matrix irreducible), so that the objective is strictly convex on the volume
      plane and coercive there (as in the proof of Thm. V.4): then the minimiser is unique,
      with or without width bounds (a strictly convex function has at most one minimiser
      on a convex set [elementary]). For one bound this is Thm. V.2's iff; ``False`` means
      the theorems do not decide it (for several bounds) or there is none (for one).
    - ``converged``, ``iterations``: solver status.
    - ``active``: per axis, -1 / +1 where a lower / upper width bound is active, else 0.
    """

    widths: np.ndarray
    predicted: float
    unique: bool
    converged: bool
    iterations: int
    active: np.ndarray

    @property
    def sources(self):
        """Citations of the prediction and the optimisation problem."""
        return (PREDICTION_SOURCE, CONVEX_SOURCE, UNIQUE_SOURCE, HEURISTIC_SOURCE)


def _log_objective(x, coefs, w):
    """log sum_k w_k E_k(exp x) and its gradient (x on the volume plane)."""
    ex = np.exp(x)
    logs, grads = [], []
    for (A, p), wk in zip(coefs, w):
        R = p + A @ ex  # R_i(x) of the proof of Thm. V.1
        if np.any(R <= 0):
            return np.inf, None
        logs.append(np.log(wk) + np.sum(np.log(R)) - np.sum(x))
        grads.append((A / R[:, None]).sum(axis=0) * ex - 1.0)
    logs = np.array(logs)
    m = logs.max()
    s = np.exp(logs - m)
    val = m + np.log(s.sum())
    g = (s[:, None] * np.array(grads)).sum(axis=0) / s.sum()
    return val, g


def _project(y, total, lo, hi):
    """Euclidean projection of ``y`` onto {sum x = total, lo <= x <= hi} (bisection on the
    shift)."""
    a = np.min(y - hi) - 1.0
    b = np.max(y - lo) + 1.0
    for _ in range(200):
        lam = (a + b) / 2
        s = np.clip(y - lam, lo, hi).sum()
        if s > total:
            a = lam
        else:
            b = lam
    return np.clip(y - (a + b) / 2, lo, hi)


def optimal_cell_widths(
    coefficients,
    volume: float,
    *,
    lower=None,
    upper=None,
    weights=None,
    growth_matrices=None,
    tol: float = 1e-10,
    max_iter: int = 20000,
) -> CellShape:
    """Cell widths minimising the predicted transitions at a fixed cell volume
    ([weber2017optimized], eq. (23)):
    :math:`\\min_\\eta \\widetilde E(\\eta)` subject to :math:`\\prod_i \\eta_i = ` ``volume``
    and ``lower <= eta <= upper`` (optional; the source's example bounds every width by 0.17).

    - ``coefficients``: one ``(A, p)`` per growth bound (:func:`growth_bound_coefficients`).
    - ``weights``: pairs per cell each growth bound stands for (default 1).
    - ``growth_matrices``: optional list of ``(L, v, z)``; Thm. V.4's condition
      (:func:`unique_optimum_from_growth`) is then checked too (``unique`` of the result).

    Solved in :math:`x = \\log\\eta` on the plane :math:`\\sum x_i = \\log(\\text{volume})`
    by projected gradient with Armijo backtracking on :math:`\\log\\widetilde E` (convex:
    every :math:`E(e^x)` is a product of sums of exponentials, so log-convex, and a sum of
    log-convex functions is log-convex [elementary]; the solver is ddma's, the source only
    says standard methods converge globally). Bounds must leave a feasible volume.
    """
    if not len(coefficients):
        raise ValueError("need at least one (A, p)")
    coefs = [(np.asarray(A, float), np.asarray(p, float).ravel()) for A, p in coefficients]
    n = coefs[0][0].shape[0]
    for A, p in coefs:
        if A.shape != (n, n) or p.size != n or np.any(A < 0) or np.any(p < 0):
            raise ValueError("every A must be (n, n), every p (n,), both nonnegative")
        if np.any(np.diag(A) <= 0):
            raise ValueError("every A needs a positive diagonal (A = I + exp(L tau) has one)")
    w = np.ones(len(coefs)) if weights is None else np.asarray(weights, float).ravel()
    if w.size != len(coefs) or np.any(w <= 0):
        raise ValueError("weights must be positive, one per (A, p)")
    if not volume > 0:
        raise ValueError("volume must be positive")
    gamma = float(np.log(volume))
    lo = (
        np.full(n, -np.inf) if lower is None else np.log(np.broadcast_to(lower, (n,)).astype(float))
    )
    hi = np.full(n, np.inf) if upper is None else np.log(np.broadcast_to(upper, (n,)).astype(float))
    if np.any(lo > hi) or lo.sum() > gamma + 1e-12 or hi.sum() < gamma - 1e-12:
        raise ValueError("the width bounds leave no grid with this cell volume")
    lo_f = np.where(np.isfinite(lo), lo, gamma - 1e3)
    hi_f = np.where(np.isfinite(hi), hi, gamma + 1e3)
    x = _project(np.full(n, gamma / n), gamma, lo_f, hi_f)
    f, g = _log_objective(x, coefs, w)
    step = 1.0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):  # noqa: B007 (it is reported)
        stuck = False
        while True:
            xn = _project(x - step * g, gamma, lo_f, hi_f)
            fn, gn = _log_objective(xn, coefs, w)
            d = xn - x
            if fn <= f + 1e-4 * g @ d:
                break
            if step < 1e-14:  # no sufficient decrease: keep x, report no convergence
                stuck = True
                break
            step /= 2
        if stuck:
            break
        moved = float(np.max(np.abs(d)))
        x, f, g_old, g = xn, fn, g, gn
        if moved < tol:
            converged = True
            break
        # Barzilai-Borwein step for the next round
        s, yv = d, g - g_old
        sy = float(s @ yv)
        step = float(s @ s) / sy if sy > 1e-300 else min(1.0, step * 2)
        step = min(max(step, 1e-10), 1e6)
    # Thm. V.4's proof applies Thm. V.1 to one summand (A^(i), p^(i)); checking Thm. V.1's
    # hypothesis on each (A, p) directly is at least as general [elementary], and the L-form
    # condition (25) of Thm. V.4 is checked when the growth matrices are given
    unique = any(has_unique_optimum(A, p) for A, p in coefs)
    if growth_matrices is not None:
        unique = unique or any(unique_optimum_from_growth(L, v, z) for L, v, z in growth_matrices)
    active = np.where(x <= lo_f + 1e-9, -1, np.where(x >= hi_f - 1e-9, 1, 0))
    eta = np.exp(x)
    return CellShape(
        widths=eta,
        predicted=float(predicted_transitions(eta, coefs, 1.0, w)),
        unique=unique,
        converged=converged,
        iterations=it,
        active=active,
    )


def cells_for_widths(X_lo, X_hi, widths, coefficients=None, weights=None) -> np.ndarray:
    """Whole cell counts per axis for target widths on the box ``[X_lo, X_hi]`` (new, ddma's
    rule; the source picks whole counts without saying how): try every floor/ceil choice of
    ``(X_hi - X_lo) / widths`` (2^n choices, each count at least 1) and keep the one whose
    number of cells is nearest to the target number ``prod((X_hi - X_lo) / widths)`` in log
    scale; ties (equal counts) go to the fewest predicted transitions
    (:func:`predicted_transitions` with ``coefficients``). The cell count is not traded
    for predicted transitions: fewer cells always predict fewer transitions."""
    lo, hi = np.asarray(X_lo, float), np.asarray(X_hi, float)
    eta = np.asarray(widths, float)
    span = hi - lo
    if np.any(span <= 0) or np.any(eta <= 0) or eta.shape != span.shape:
        raise ValueError("need a box with positive sides and positive widths per axis")
    k = span / eta
    target = float(np.sum(np.log(k)))
    opts = [sorted({max(1, int(np.floor(ki))), max(1, int(np.ceil(ki)))}) for ki in k]
    cands = np.array(list(itertools.product(*opts)), int)
    dev = np.abs(np.log(cands.astype(float)).sum(axis=1) - target)
    keep = dev <= dev.min() + 1e-12
    cands, dev = cands[keep], dev[keep]
    if coefficients is None:
        return cands[int(np.argmin(dev))]
    cost = [
        float(predicted_transitions(span / c, coefficients, np.prod(c.astype(float)), weights))
        for c in cands
    ]
    return cands[int(np.argmin(cost))]


def unclipped_successor_counts(abstraction) -> np.ndarray:
    """Successor cells of every (cell, input) pair of a
    :class:`ddma.methods.symbolic.GridAbstraction` from
    :func:`ddma.methods.symbolic.build_abstraction`,
    counted on the infinite grid (the source's count with the overflow cells ignored,
    :math:`\\bar X_2 = X_2` in Thm. IV.1): closed cells meeting the successor box
    :math:`\\varphi(\\tau, c, u) + [-r', r']`. Shape (n_q, p)."""
    if abstraction.radius is None or abstraction.centre_successors is None:
        raise ValueError("needs radius and centre_successors (build_abstraction)")
    P = abstraction.X
    lo_g, width = P.lattice()
    c = abstraction.centre_successors
    if getattr(abstraction, "radius_patterns", None) is not None:  # clipped grid (FP-5)
        r = abstraction.radius_patterns[abstraction.radius_pattern]
    else:
        r = abstraction.radius[None, :, :]
    tol = 1e-9 * width
    first = np.ceil((c - r - lo_g - tol) / width - 1)
    last = np.floor((c + r - lo_g + tol) / width)
    return np.prod(last - first + 1, axis=-1).astype(np.int64)
