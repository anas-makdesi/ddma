"""A simplex method for small covering linear programs (few variables, many constraints).

Solves, for one matrix ``A`` (P, n) with non-negative entries and each right-hand side
column ``b`` of ``B`` (P, R),

    minimise 1 . theta   subject to   A theta >= b,   0 <= theta <= theta_max,

the row programs of the scenario fit of Ajeleye, Lavaei and Zamani 2023 (program (13),
split by rows in :func:`ddma.methods.growth_bound.fit_growth_matrix`). ``n`` is the state
dimension (2 to 4 on the benchmarks) and ``P`` the number of data pairs (45 to a few
thousand), so a general solver spends most of its time starting up. Here the primal
simplex method runs on the dual program (derived by the rules of
[bertsimas1997introduction] Sec. 4.2)

    maximise b . y - theta_max 1 . z   subject to   A^T y - z + s = 1,   y, z, s >= 0,

whose basis is only n x n. The start basis (the slacks s) is feasible, and the prices
pi = c_B B^-1 of each basis are the current theta, so every step brings in a violated
constraint or bound of the primal program (by default the constraint with the largest
violation per unit of its coefficient sum, the bounds by their plain violation) until none
is violated (the simplex method: ibid. Secs. 3.2-3.3). Then pi is primal feasible up to
the relative tolerance ``1e-12``, and it is optimal when the final basis is still dual
feasible, x = B^-1 1 >= 0 (equal objectives, ibid. Sec. 4.3). This is checked at the end:
status :data:`OPTIMAL`, else :data:`FEASIBLE` (a feasible point whose optimality rounding
has spoiled). If the ratio test finds no leaving row, the dual is unbounded (ibid. Sec.
3.2) and the primal infeasible (weak duality, ibid. Sec. 4.3); as the ratio test ignores
pivots below a relative ``1e-11``, callers should confirm infeasibility (for this
program it is exact: theta_max * sum_k A_jk < b_j for some j). After more than
``2 n + 10`` steps in a row without progress (step length below a relative ``1e-11``)
the method switches to Bland's smallest-index rule, which cannot cycle in exact
arithmetic (stated in ibid. Sec. 3.4); in floating point the step limit
``100 (n + 1)^2 + 1000`` ends any remaining stall (status :data:`ITERATION_LIMIT`).

The point need not meet the constraints exactly; it is the caller's job to make them hold
(:func:`ddma.methods.growth_bound.fit_growth_matrix` repairs every row, as it did for HiGHS).

Two implementations give bit-identical results: the compiled kernel
``ddma._core.small_lp_rows`` (C++, ``cpp/ddma_small_lp.hpp``) and :func:`solve_rows_numpy`
below. Both do the same IEEE operations in the same order (sums over the n variables
left to right, no fused multiply-add), and break ties the same way.
"""

from __future__ import annotations

import numpy as np

try:  # the compiled kernel is optional
    from .. import _core
except ImportError:  # pragma: no cover - depends on the build
    _core = None

__all__ = [
    "solve_rows",
    "solve_rows_numpy",
    "OPTIMAL",
    "ITERATION_LIMIT",
    "INFEASIBLE",
    "FEASIBLE",
]

OPTIMAL, ITERATION_LIMIT, INFEASIBLE, FEASIBLE = 0, 1, 2, 3

#: relative tolerance of the optimality test
TOL = 1e-12
#: relative size below which a pivot is not used (and a step counts as no progress)
PIVOT_TOL = 1e-11


def solve_rows(A, B, theta_max: float = 1e6, backend: str = "auto", *, bland: bool = False):
    """Solve the covering programs of all columns of ``B`` (see the module docstring).

    ``A`` (P, n) with entries >= 0, ``B`` (P, R). Returns ``(theta, status)``: ``theta``
    (R, n) the points (row r for column r of ``B``) and ``status`` (R,) int:
    :data:`OPTIMAL` (0), :data:`ITERATION_LIMIT` (1), :data:`INFEASIBLE` (2) or
    :data:`FEASIBLE` (3: primal feasible up to the tolerance, optimality not confirmed);
    theta is zero for statuses 1 and 2. ``theta_max`` may be ``inf``. ``backend``: "auto"
    (compiled kernel if built, else NumPy), "cpp" or "numpy"; both give identical results.
    ``bland``: use Bland's rule from the start (for tests).
    """
    A = np.ascontiguousarray(A, dtype=float)
    B = np.ascontiguousarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[0] != B.shape[0] or A.shape[1] < 1:
        raise ValueError("A must be (P, n) with n >= 1 and B (P, R)")
    if np.any(A < 0) or not np.all(np.isfinite(A)) or not np.all(np.isfinite(B)):
        raise ValueError("A must be finite and non-negative, B finite")
    if not theta_max > 0:
        raise ValueError("theta_max must be positive")
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
    has_core = _core is not None and hasattr(_core, "small_lp_rows")
    if backend == "cpp" and not has_core:
        raise RuntimeError("compiled kernel ddma._core (with small_lp_rows) is not installed")
    if backend != "numpy" and has_core:
        theta, status = _core.small_lp_rows(A, B, float(theta_max), bool(bland))
        return np.asarray(theta), np.asarray(status, dtype=np.int64)
    return solve_rows_numpy(A, B, theta_max, bland=bland)


def solve_rows_numpy(A, B, theta_max: float = 1e6, *, bland: bool = False):
    """NumPy reference of :func:`solve_rows` (same arithmetic as the compiled kernel)."""
    A = np.ascontiguousarray(A, dtype=float)
    B = np.ascontiguousarray(B, dtype=float)
    P, n = A.shape
    R = B.shape[1]
    cols = [np.ascontiguousarray(A[:, k]) for k in range(n)]
    a_sum = cols[0].copy()
    for k in range(1, n):
        a_sum = a_sum + cols[k]
    theta = np.zeros((R, n))
    status = np.zeros(R, np.int64)
    for r in range(R):
        theta[r], status[r] = _solve_one(
            cols, a_sum, np.ascontiguousarray(B[:, r]), P, n, float(theta_max), bool(bland)
        )
    return theta, status


def _solve_one(cols, a_sum, b, P, n, T, bland):
    """One program; returns (theta (n,), status). Column j < P is a_j (cost b_j), P + i is
    z_i = -e_i (cost -T), P + n + i is s_i = e_i (cost 0)."""
    # a constraint without coefficients and b_j > 0 can never hold
    if np.any((a_sum == 0.0) & (b > 0.0)):
        return np.zeros(n), INFEASIBLE
    Binv = [[1.0 if i == k else 0.0 for k in range(n)] for i in range(n)]
    x = [1.0] * n
    basis = [P + n + i for i in range(n)]
    cB = [0.0] * n
    stalled = 0
    max_iter = 100 * (n + 1) * (n + 1) + 1000
    for _ in range(max_iter):
        pi = [0.0] * n
        for k in range(n):
            acc = 0.0
            for i in range(n):
                acc = acc + cB[i] * Binv[i][k]
            pi[k] = acc
        pmax = 0.0
        for k in range(n):
            pmax = max(pmax, abs(pi[k]))
        # reduced costs of the constraint columns: b_j - a_j . pi
        s = cols[0] * pi[0]
        for k in range(1, n):
            s = s + cols[k] * pi[k]
        rc = b - s
        cand = rc > TOL * (np.abs(b) + np.abs(s))
        enter = -1
        best = -np.inf
        if bland:
            hit = np.flatnonzero(cand)
            if hit.size:
                enter = int(hit[0])
        elif cand.any():
            score = np.where(cand, rc / np.where(cand, a_sum, 1.0), -np.inf)
            j = int(np.argmax(score))  # first maximum
            enter, best = j, float(score[j])
        if enter < 0 or not bland:
            for i in range(n):  # z_i: pi_i - T > 0
                rz = pi[i] - T
                if rz > TOL * T and ((not bland and rz > best) or (bland and enter < 0)):
                    enter, best = P + i, rz
            for i in range(n):  # s_i: -pi_i > 0
                rs = -pi[i]
                if rs > TOL * pmax and ((not bland and rs > best) or (bland and enter < 0)):
                    enter, best = P + n + i, rs
        if enter < 0:  # primal feasible; optimal if the basis is still dual feasible
            xmax = 0.0
            for i in range(n):
                xmax = max(xmax, abs(x[i]))
            ok = True
            for i in range(n):
                if not x[i] >= -PIVOT_TOL * xmax:
                    ok = False
            return np.array(pi), (OPTIMAL if ok else FEASIBLE)
        # direction d = B^-1 column, its cost
        if enter < P:
            col = [float(c[enter]) for c in cols]
            d = [0.0] * n
            for i in range(n):
                acc = 0.0
                for k in range(n):
                    acc = acc + Binv[i][k] * col[k]
                d[i] = acc
            c_enter = float(b[enter])
        elif enter < P + n:
            m = enter - P
            d = [-Binv[i][m] for i in range(n)]
            c_enter = -T
        else:
            m = enter - P - n
            d = [Binv[i][m] for i in range(n)]
            c_enter = 0.0
        dmax = 0.0
        for i in range(n):
            dmax = max(dmax, abs(d[i]))
        leave, ratio = -1, np.inf
        for i in range(n):
            if d[i] > PIVOT_TOL * dmax:
                t = max(x[i], 0.0) / d[i]
                if leave < 0 or t < ratio:
                    better = True
                elif t == ratio:
                    if bland:
                        better = basis[i] < basis[leave]
                    else:
                        better = d[i] > d[leave] or (d[i] == d[leave] and basis[i] < basis[leave])
                else:
                    better = False
                if better:
                    leave, ratio = i, t
        if leave < 0:
            return np.zeros(n), INFEASIBLE
        xmax = 0.0
        for i in range(n):
            xmax = max(xmax, abs(x[i]))
        stalled = stalled + 1 if ratio <= PIVOT_TOL * xmax else 0
        if stalled > 2 * n + 10:
            bland = True
        # pivot on (leave, enter)
        piv = d[leave]
        xl = max(x[leave], 0.0) / piv
        row = [Binv[leave][k] / piv for k in range(n)]
        for i in range(n):
            if i == leave:
                continue
            di = d[i]
            x[i] = x[i] - di * xl
            for k in range(n):
                Binv[i][k] = Binv[i][k] - di * row[k]
        x[leave] = xl
        Binv[leave] = row
        basis[leave] = enter
        cB[leave] = c_enter
    return np.zeros(n), ITERATION_LIMIT
