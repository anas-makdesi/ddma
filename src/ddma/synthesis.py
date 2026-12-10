"""Controller synthesis on symbolic abstractions (safety and reach-avoid).

Successor sets are boxes of cells, so "all successors lie in W" is checked in O(2^n)
per transition with an n-dimensional summed-area table of the complement of W.

The fixed points run in the compiled kernel (cpp/ddma_synthesis.hpp) when it is installed
and in NumPy otherwise; both give the same sets as the textbook iterations.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .abstraction import SymbolicAbstraction
from .partitioned import _core

__all__ = [
    "Controller",
    "GeneralizedBuchiController",
    "HorizonController",
    "generalized_buchi",
    "reach_avoid",
    "safety",
    "safety_horizon",
    "simulate",
]


def _summed_area(abs_: SymbolicAbstraction, W: np.ndarray) -> np.ndarray:
    """n-D summed-area table of the complement of W (cells outside W count 1)."""
    shape = abs_.X.shape
    sat = np.zeros(tuple(s + 1 for s in shape), dtype=np.int64)
    sat[tuple(slice(1, None) for _ in shape)] = ~W.reshape(shape)
    for ax in range(len(shape)):
        np.cumsum(sat, axis=ax, out=sat)
    return sat


def _bad_in_boxes(sat, first, last) -> np.ndarray:
    """Number of cells outside W in each box [first, last] (arrays (..., n))."""
    n = first.shape[-1]
    first = first.astype(np.intp)
    last = last.astype(np.intp) + 1
    count = np.zeros(first.shape[:-1], dtype=np.int64)
    for corner in itertools.product((0, 1), repeat=n):
        idx = tuple(np.where(c, last[..., j], first[..., j]) for j, c in enumerate(corner))
        sign = -1 if (n - sum(corner)) % 2 else 1
        count += sign * sat[idx]
    return count


def _exact(abs_) -> bool:
    """True when the abstraction stores exact successor rows (``succ_ptr``/``succ_idx``,
    e.g. cells met by a tool's zonotope), which are used instead of the index boxes."""
    return getattr(abs_, "succ_ptr", None) is not None


def _exact_all_in(abs_, W: np.ndarray) -> np.ndarray:
    """good[q, p]: p enabled at q and every stored successor cell lies in W."""
    out = np.concatenate([[0], np.cumsum(~W[abs_.succ_idx], dtype=np.int64)])
    ptr = np.asarray(abs_.succ_ptr, np.int64)
    n_bad = (out[ptr[1:]] - out[ptr[:-1]]).reshape(abs_.enabled.shape)
    return abs_.enabled & (n_bad == 0)


def _exact_row_all_in(abs_, q: int, W: np.ndarray) -> np.ndarray:
    """Row ``q`` of :func:`_exact_all_in`."""
    npi = abs_.n_inputs
    ptr = abs_.succ_ptr[q * npi : (q + 1) * npi + 1]
    bad = ~W[abs_.succ_idx[ptr[0] : ptr[-1]]]
    out = np.concatenate([[0], np.cumsum(bad, dtype=np.int64)])
    rel = np.asarray(ptr, np.int64) - int(ptr[0])
    return np.asarray(abs_.enabled[q], bool) & ((out[rel[1:]] - out[rel[:-1]]) == 0)


_CHUNK = 2_000_000  # state-input pairs per vectorized block (bounds temporary memory)


def _use_cpp(backend: str) -> bool:
    if backend not in ("auto", "cpp", "numpy"):
        raise ValueError("backend must be 'auto', 'cpp' or 'numpy'")
    if backend == "cpp" and _core is None:
        raise RuntimeError("compiled kernel ddma._core is not installed")
    return backend != "numpy" and _core is not None


def _core_args(abs_: SymbolicAbstraction):
    return (abs_.first, abs_.last, abs_.enabled.view(np.uint8), list(abs_.X.shape))


def _box_all_in(abs_: SymbolicAbstraction, W: np.ndarray, backend: str = "auto") -> np.ndarray:
    """good[q, p]: p enabled at q and every successor cell lies in W (row-chunked; the
    exact successor rows when the abstraction stores them)."""
    if _exact(abs_):
        return _exact_all_in(abs_, np.asarray(W, bool).ravel())
    if _use_cpp(backend):
        W8 = np.ascontiguousarray(W, dtype=bool).view(np.uint8)
        return _core.box_all_in(*_core_args(abs_), W8).view(bool)
    sat = _summed_area(abs_, W)
    good = np.zeros(abs_.enabled.shape, dtype=bool)
    step = max(1, _CHUNK // max(1, abs_.n_inputs))
    for s in range(0, abs_.n_states, step):
        r = slice(s, s + step)
        good[r] = abs_.enabled[r] & (_bad_in_boxes(sat, abs_.first[r], abs_.last[r]) == 0)
    return good


def _cells_of(abs_, x) -> np.ndarray:
    """Flat cell index of each row of ``x`` (-1 outside the grid), with periodic
    coordinates reduced modulo their period when the abstraction has periodic axes."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if getattr(abs_, "periodic", ()) and hasattr(abs_, "cell_of"):
        return np.asarray(abs_.cell_of(x), np.int64)
    X = abs_.X
    q = np.full(len(x), -1, np.int64)
    inside = np.flatnonzero(np.asarray(X.contains(x), bool))
    if inside.size:
        q[inside] = np.ravel_multi_index(tuple(X.locate(x[inside]).T), X.shape)
    return q


def _first_true(row) -> int:
    """Index of the first True of a boolean row, -1 if none."""
    nz = np.flatnonzero(row)
    return int(nz[0]) if nz.size else -1


@dataclass
class Controller:
    """Symbolic controller: allowed[q, p] says input cell p may be used in state cell q.

    ``domain`` is the set of state cells where the controller is defined (the winning
    set); ``value`` is the number of steps to the target for reach-avoid controllers.
    """

    abstraction: SymbolicAbstraction
    allowed: Optional[np.ndarray]
    domain: np.ndarray
    value: Optional[np.ndarray] = None

    def allowed_row(self, q: int) -> np.ndarray:
        """allowed[q, :]. For a lazy abstraction (allowed is None) it is computed on
        demand from the transitions of q and the domain."""
        if self.allowed is not None:
            return self.allowed[q]
        if not self.domain[q]:
            return np.zeros(self.abstraction.n_inputs, dtype=bool)
        if getattr(self, "_sat", None) is None:
            self._sat = _summed_area(self.abstraction, self.domain)
        P = np.arange(self.abstraction.n_inputs)
        ok, first, last = self.abstraction.pair_boxes(np.full(P.size, q), P)
        return ok & (_bad_in_boxes(self._sat, first, last) == 0)

    def allowed_inputs(self, q: int) -> np.ndarray:
        """Flat indices of the allowed input cells at state cell ``q`` (empty outside the
        domain): the abstract-controller protocol of :func:`ddma.core.refine`."""
        return np.flatnonzero(self.allowed_row(int(q)))

    @property
    def guarantee(self):
        """What the controller is worth (roadmap M1.1): a :class:`ddma.core.Guarantee` with
        claim ``SpecificationSatisfied`` ("safety" for :func:`safety`, "reach_avoid" for
        :func:`reach_avoid`), depending on the guarantee of the abstraction's relation."""
        from .core._views import controller_guarantee

        return controller_guarantee(self)

    def winning_fraction(self) -> float:
        """Fraction of the state cells in the domain (winning set)."""
        return float(np.mean(self.domain))

    def domain_grid(self) -> np.ndarray:
        """Domain as a boolean array over the state grid shape."""
        return self.domain.reshape(self.abstraction.X.shape)

    def input_cells(self, x) -> np.ndarray:
        """Allowed input-cell indices at the concrete state x (empty outside the domain).
        Periodic coordinates (:attr:`ddma.symbolic.GridAbstraction.periodic`) are reduced
        modulo their period first."""
        q = int(_cells_of(self.abstraction, x)[0])
        if q < 0:
            return np.array([], dtype=np.intp)
        return np.flatnonzero(self.allowed_row(q))

    def __call__(self, x, pick: str = "center", rng: Optional[np.random.Generator] = None):
        """A concrete input for state x: a point of an allowed input cell.

        ``pick`` = "center" (centre of the first allowed cell), "random" (uniform in a
        random allowed cell), or "min_norm" (the allowed cell centre with smallest norm).
        Any point of an allowed cell is admissible. Returns None outside the domain.
        With a finite input set (:class:`ddma.FinitePointPartition`) the cells are points,
        so every pick returns one of the allowed points.
        """
        ps = self.input_cells(x)
        if ps.size == 0:
            return None
        lo, hi = self.abstraction.U.cell_boxes(ps)
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            k = rng.integers(ps.size)
            return rng.uniform(lo[k], hi[k])
        centers = 0.5 * (lo + hi)
        if pick == "min_norm":
            return centers[np.argmin(np.linalg.norm(centers, axis=1))]
        return centers[0]

    def inputs_at(self, x) -> tuple[np.ndarray, np.ndarray]:
        """The inputs of :meth:`__call__` (``pick="center"``) at all rows of ``x`` at once:
        ``(u, has)``, ``u`` (len(x), m) the centre of the first allowed input cell and
        ``has`` whether the row lies in the domain with an allowed cell (``u`` is NaN
        where not). Row ``i`` equals ``self(x[i])`` where ``has[i]``."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        p = np.full(len(x), -1, np.intp)
        q_all = _cells_of(self.abstraction, x)
        inside = np.flatnonzero(q_all >= 0)
        if inside.size:
            q = q_all[inside]
            if self.allowed is not None:
                rows = self.allowed[q]
                p[inside] = np.where(rows.any(axis=1), rows.argmax(axis=1), -1)
            else:  # lazy: one allowed_row per distinct cell
                cells, back = np.unique(q, return_inverse=True)
                first = np.array([_first_true(self.allowed_row(int(c))) for c in cells])
                p[inside] = first[back.reshape(-1)]
        has = p >= 0
        lo, hi = self.abstraction.U.cell_boxes(np.maximum(p, 0))
        u = 0.5 * (lo + hi)
        u[~has] = np.nan
        return u, has

    def filter(self, x, u_desired):
        """Safety filter: the admissible input closest to ``u_desired`` (Euclidean).

        Returns ``u_desired`` unchanged when it lies in an allowed input cell, the
        nearest point of the allowed cells otherwise, and None outside the domain. With a
        finite input set the answer is the nearest allowed point.
        """
        ps = self.input_cells(x)
        if ps.size == 0:
            return None
        u = np.asarray(u_desired, dtype=float).ravel()
        lo, hi = self.abstraction.U.cell_boxes(ps)
        # keep a margin inside each cell so the returned point is not on a boundary
        # that belongs to a neighbouring (possibly forbidden) half-open cell
        eps = 1e-9 * (hi - lo)
        cand = np.clip(u, lo, hi - eps)
        return cand[np.argmin(np.linalg.norm(cand - u, axis=1))]


def safety(
    abs_: SymbolicAbstraction,
    safe: np.ndarray,
    max_iter: int = 100_000,
    backend: str = "auto",
    known_winning: Optional[np.ndarray] = None,
    check: bool = True,
) -> Controller:
    """Maximal controlled invariant subset of ``safe`` (flat boolean mask over state cells).

    Greatest fixed point: remove cells with no input whose successors all stay in the
    current set, until nothing changes. Each state keeps a pointer to its first input not
    yet ruled out; the set only shrinks, so an input that fails once fails for ever and the
    pointer only moves forward. Over the whole fixed point every (state, input) pair is
    examined at most once, plus one check of the current pointer per state and round.

    ``backend``: "auto" (compiled kernel if installed, else NumPy), "cpp" or "numpy".
    Both give the same result as the textbook iteration.

    With a lazy abstraction (``SymbolicAbstraction(..., lazy=True)``) the same scan runs
    in NumPy and evaluates a transition only when the scan reaches it: states outside
    ``safe`` are never expanded and each state stops at its first good input. Memory is
    O(|Q|) instead of O(|Q| |P|); the controller computes its allowed inputs on demand.
    Same result.

    ``known_winning``: incremental update. A set of cells known to be controlled
    invariant inside ``safe``, typically the previous winning set after the model was
    refined (refined successor boxes can only shrink, so the old winning set stays
    controlled invariant and the new maximal set contains it). Every round of the
    fixed point contains the maximal set, so these cells are never removed: they are
    kept and not tested, and only the other cells are examined. The result is the
    same maximal set. With ``check=True`` (default) the assumption is verified first,
    in one cheap round, and a ValueError is raised if it does not hold. The saving is
    modest with the pointer scan (known cells cost one check per round anyway; most of
    the work is removing losing cells), about 10 % on the pendulum example; the main
    use is the guarantee that the winning set only grows during online refinement.
    """
    safe = np.asarray(safe, dtype=bool).ravel()
    if safe.size != abs_.n_states:
        raise ValueError("safe must have one entry per state cell")
    fixed = None
    if known_winning is not None:
        fixed = np.asarray(known_winning, dtype=bool).ravel()
        if fixed.size != abs_.n_states:
            raise ValueError("known_winning must have one entry per state cell")
        if np.any(fixed & ~safe):
            raise ValueError("known_winning must be a subset of safe")
        if check and fixed.any():
            inner = safety(abs_, fixed, max_iter=max_iter, backend=backend)
            if not np.array_equal(inner.domain, fixed):
                raise ValueError("known_winning is not controlled invariant for this abstraction")
        if not fixed.any():
            fixed = None
    if getattr(abs_, "lazy", False):
        return _safety_lazy(abs_, safe, max_iter, fixed)
    if _exact(abs_):
        return _safety_exact(abs_, safe, max_iter, fixed)
    if _use_cpp(backend):
        f8 = None if fixed is None else np.ascontiguousarray(fixed).view(np.uint8)
        W, allowed, _ = _core.safety(*_core_args(abs_), safe.view(np.uint8), f8)
        return Controller(abs_, allowed.view(bool), W.view(bool))
    W = safe.copy()
    active = W if fixed is None else None
    nq, npi = abs_.enabled.shape
    ptr = np.zeros(nq, dtype=np.int64)  # first input of each state not yet ruled out
    block = 16  # inputs scanned per state in one vectorized step
    for _ in range(max_iter):
        sat = _summed_area(abs_, W)
        rows = np.flatnonzero(W if active is not None else (W & ~fixed))
        # 1. check the current pointers
        r = rows[ptr[rows] < npi]
        ok = np.zeros(r.size, dtype=bool)
        for s in range(0, r.size, _CHUNK):
            rr = r[s : s + _CHUNK]
            pp = ptr[rr]
            ok[s : s + _CHUNK] = abs_.enabled[rr, pp] & (
                _bad_in_boxes(sat, abs_.first[rr, pp], abs_.last[rr, pp]) == 0
            )
        todo = r[~ok]
        ptr[todo] += 1
        # 2. move the failed pointers forward, `block` inputs at a time
        while todo.size:
            nxt = []
            for s in range(0, todo.size, max(1, _CHUNK // block)):
                t = todo[s : s + max(1, _CHUNK // block)]
                P = ptr[t][:, None] + np.arange(block)
                valid = P < npi
                Pc = np.minimum(P, npi - 1)
                R = np.broadcast_to(t[:, None], P.shape)
                good = valid & abs_.enabled[R, Pc]
                good &= _bad_in_boxes(sat, abs_.first[R, Pc], abs_.last[R, Pc]) == 0
                found = good.any(axis=1)
                ptr[t[found]] = P[found, good[found].argmax(axis=1)]
                lost = t[~found]
                ptr[lost] = np.minimum(ptr[lost] + block, npi)
                nxt.append(lost[ptr[lost] < npi])
            todo = np.concatenate(nxt)
        dead = rows[ptr[rows] >= npi]
        if dead.size == 0:
            break
        W[dead] = False
    else:
        raise RuntimeError("safety fixed point did not converge")
    allowed = _box_all_in(abs_, W, "numpy") & W[:, None]
    return Controller(abs_, allowed, W)


def _safety_exact(abs_, safe, max_iter, fixed=None):
    """Greatest fixed point on stored successor rows (textbook iteration; NumPy)."""
    W = safe.copy()
    for _ in range(max_iter):
        keep = _exact_all_in(abs_, W).any(axis=1)
        if fixed is not None:
            keep |= fixed
        new = W & keep
        if np.array_equal(new, W):
            break
        W = new
    else:
        raise RuntimeError("safety fixed point did not converge")
    allowed = _exact_all_in(abs_, W) & W[:, None]
    return Controller(abs_, allowed, W)


def _safety_lazy(abs_, safe, max_iter, fixed=None):
    """Pointer scan on a lazy abstraction: transitions evaluated on demand."""
    nq, npi, n = abs_.n_states, abs_.n_inputs, abs_.X.ndim
    W = safe.copy()
    test = np.ones(nq, bool) if fixed is None else ~fixed  # cells that are examined
    ptr = np.zeros(nq, dtype=np.int64)  # current candidate input of each state
    wf = np.zeros((nq, n), dtype=np.intp)  # its successor box, when known
    wl = np.zeros((nq, n), dtype=np.intp)
    known = np.zeros(nq, dtype=bool)
    for _ in range(max_iter):
        sat = _summed_area(abs_, W)
        rows = np.flatnonzero(W & known & test)
        bad = _bad_in_boxes(sat, wf[rows], wl[rows]) != 0
        failed = rows[bad]
        ptr[failed] += 1
        known[failed] = False
        todo = np.flatnonzero(W & ~known & test & (ptr < npi))
        block = 1
        while todo.size:  # scan forward, evaluating 1, 2, 4, ... transitions per state
            P = ptr[todo][:, None] + np.arange(block)
            valid = P < npi
            ok, f, la = abs_.pair_boxes(np.broadcast_to(todo[:, None], P.shape)[valid], P[valid])
            f, la = f.astype(np.intp), la.astype(np.intp)
            gv = ok.copy()
            gv[ok] = _bad_in_boxes(sat, f[ok], la[ok]) == 0
            g = np.zeros(P.shape, dtype=bool)
            g[valid] = gv
            found = g.any(axis=1)
            j = g[found].argmax(axis=1)
            hit = todo[found]
            ptr[hit] += j
            where = np.full(P.size, -1)  # (row, column) of P -> index in the evaluated pairs
            where[np.flatnonzero(valid.ravel())] = np.arange(gv.size)
            sel = where[np.flatnonzero(found) * block + j]
            wf[hit], wl[hit] = f[sel], la[sel]
            known[hit] = True
            miss = todo[~found]
            ptr[miss] = np.minimum(ptr[miss] + block, npi)
            todo = miss[ptr[miss] < npi]
            block = min(2 * block, 64)
        dead = np.flatnonzero(W & test & (ptr >= npi))
        if dead.size == 0:
            break
        W[dead] = False
    else:
        raise RuntimeError("safety fixed point did not converge")
    return Controller(abs_, None, W)


@dataclass
class HorizonController:
    """Finite-horizon safety controller made by :func:`safety_horizon`: at step ``k`` the
    input points allowed in state cell ``q`` are those enabled at ``q`` whose successor cells
    all lie in ``domains[k + 1]``.

    ``domains`` (N + 1, n_q): the cells from which the step-indexed safe sets can be kept
    from step ``k`` to the horizon ``N``. At ``k = N`` nothing remains to be enforced, so
    every enabled input is allowed. The allowed inputs are computed on demand (one summed-area
    table per step), so memory is O(N |Q|).
    """

    abstraction: SymbolicAbstraction
    domains: np.ndarray

    @property
    def horizon(self) -> int:
        """The horizon N in steps."""
        return self.domains.shape[0] - 1

    def allowed_row(self, q: int, k: int) -> np.ndarray:
        """Boolean row over the input points allowed in cell ``q`` at step ``k`` (all False
        outside ``domains[k]``)."""
        a = self.abstraction
        q, k = int(q), int(k)
        if not 0 <= k <= self.horizon or not self.domains[k, q]:
            return np.zeros(a.n_inputs, dtype=bool)
        if k == self.horizon:
            return np.asarray(a.enabled[q], dtype=bool).copy()
        if _exact(a):
            return _exact_row_all_in(a, q, self.domains[k + 1])
        cache = self.__dict__.setdefault("_sat", {})
        if k not in cache:
            cache[k] = _summed_area(a, self.domains[k + 1])
        return a.enabled[q] & (_bad_in_boxes(cache[k], a.first[q], a.last[q]) == 0)

    def allowed_inputs(self, q: int, k: int) -> np.ndarray:
        """Flat indices of the input points allowed in cell ``q`` at step ``k``."""
        return np.flatnonzero(self.allowed_row(q, k))

    def winning_fraction(self, k: int = 0) -> float:
        """Fraction of the state cells in ``domains[k]``."""
        return float(np.mean(self.domains[k]))


def safety_horizon(
    abs_: SymbolicAbstraction, safe: np.ndarray, backend: str = "auto"
) -> HorizonController:
    """Finite-horizon safety with step-indexed safe sets: ``safe`` (N + 1, n_q) boolean,
    row ``k`` the cells allowed at step ``k``. Backward recursion
    :math:`\\mathcal W_N = S_N`, :math:`\\mathcal W_k = S_k \\cap \\{q : \\exists p` enabled with
    every successor cell in :math:`\\mathcal W_{k+1}\\}`; from a cell of
    :math:`\\mathcal W_0` the controller keeps every run of the abstraction in
    :math:`S_k` at each step :math:`k \\le N`, and so every run of a system related by a
    feedback refinement relation (the standard backward recursion for a bounded-horizon
    safety game; instance of [reissig2017feedback] Thm. VI.3 with the step counter as
    controller state; direct induction in R-0036, Theorem 2 [elementary]).
    """
    safe = np.asarray(safe, dtype=bool)
    if safe.ndim != 2 or safe.shape[1] != abs_.n_states:
        raise ValueError(f"safe must have shape (N + 1, {abs_.n_states}), got {safe.shape}")
    D = np.zeros_like(safe)
    N = safe.shape[0] - 1
    D[N] = safe[N]
    for k in range(N - 1, -1, -1):
        if not D[k + 1].any():
            break
        good = _box_all_in(abs_, D[k + 1], backend)
        D[k] = safe[k] & good.any(axis=1)
    return HorizonController(abs_, D)


def reach_avoid(
    abs_: SymbolicAbstraction,
    target: np.ndarray,
    avoid: Optional[np.ndarray] = None,
    max_iter: int = 100_000,
    backend: str = "auto",
) -> Controller:
    """States that can be driven to ``target`` while avoiding ``avoid`` (least fixed point).

    ``value[q]`` is the number of steps needed (inf if unreachable). At a state with
    value k > 0 the allowed inputs are those whose successors all have value < k.
    Only undecided states are examined in each round; the compiled kernel also skips a
    state when no cell that entered the reach set in the last round lies in the hull of
    its successor boxes. ``backend`` as in :func:`safety`.
    """
    if getattr(abs_, "lazy", False):
        raise ValueError("reach_avoid needs an eager abstraction (lazy=False)")
    target = np.asarray(target, dtype=bool).ravel()
    avoid = np.zeros_like(target) if avoid is None else np.asarray(avoid, dtype=bool).ravel()
    if target.size != abs_.n_states or avoid.size != abs_.n_states:
        raise ValueError("target and avoid must have one entry per state cell")
    if _exact(abs_):
        return _reach_avoid_exact(abs_, target, avoid, max_iter)
    if _use_cpp(backend):
        R, value, allowed, _ = _core.reach_avoid(
            *_core_args(abs_), target.view(np.uint8), avoid.view(np.uint8)
        )
        return Controller(abs_, allowed.view(bool), R.view(bool), value)
    R = target & ~avoid
    value = np.where(R, 0.0, np.inf)
    allowed = np.zeros(abs_.enabled.shape, dtype=bool)
    undecided = np.flatnonzero(~R & ~avoid & abs_.enabled.any(axis=1))
    step = max(1, _CHUNK // max(1, abs_.n_inputs))
    for k in range(1, max_iter + 1):
        sat = _summed_area(abs_, R)
        new = []
        for s in range(0, undecided.size, step):
            r = undecided[s : s + step]
            good = abs_.enabled[r] & (_bad_in_boxes(sat, abs_.first[r], abs_.last[r]) == 0)
            won = good.any(axis=1)
            allowed[r[won]] = good[won]
            new.append(r[won])
        new = np.concatenate(new) if new else np.zeros(0, dtype=np.intp)
        if new.size == 0:
            break
        value[new] = k
        R[new] = True
        undecided = undecided[~R[undecided]]
    else:
        raise RuntimeError("reach-avoid fixed point did not converge")
    return Controller(abs_, allowed, R, value)


def _reach_avoid_exact(abs_, target, avoid, max_iter, rev=None):
    """Least fixed point of :func:`reach_avoid` on stored successor rows (NumPy).

    Linear-time worklist form (`gradel2002automata`, Ch. 2, attractor with counters): every
    enabled pair keeps the number of its stored successors outside the reach set; when cells
    enter the set in round k, only the pairs listing them are updated, and a pair whose
    count drops to zero wins its cell in round k + 1. The rounds, values and allowed inputs
    are those of the round-by-round iteration (a pair is good in round k + 1 iff all its
    successors are in the set after round k); the cost is one pass over the transitions
    instead of one pass per round."""
    R = target & ~avoid
    value = np.where(R, 0.0, np.inf)
    allowed = np.zeros(abs_.enabled.shape, dtype=bool)
    undecided = ~R & ~avoid & abs_.enabled.any(axis=1)
    n_p = abs_.n_inputs
    en = np.asarray(abs_.enabled, bool).ravel()
    ptr = np.asarray(abs_.succ_ptr, np.int64)
    succ = np.asarray(abs_.succ_idx, np.int64)
    cptr, pair_of = _reverse_rows(abs_) if rev is None else rev
    # successors outside R per pair (with multiplicity), -1 for disabled pairs
    count = np.bincount(
        np.repeat(np.arange(en.size), np.diff(ptr)), weights=~R[succ], minlength=en.size
    ).astype(np.int64)
    count[~en] = -1
    owner = np.arange(en.size) // n_p
    cand = np.flatnonzero(count == 0)  # pairs good in round 1
    for k in range(1, max_iter + 1):
        cand = cand[undecided[owner[cand]]]
        if cand.size == 0:
            break
        won = np.zeros(abs_.n_states, bool)
        won[owner[cand]] = True
        allowed.reshape(-1)[cand] = True
        new = np.flatnonzero(won)
        value[new] = k
        R[new] = True
        undecided[new] = False
        # pairs that list a newly won cell lose one outside successor per listing
        hit = _gather_csr(cptr, pair_of, new)
        if hit.size == 0:
            cand = hit
            continue
        np.subtract.at(count, hit, 1)
        cand = np.unique(hit[count[hit] == 0])
    else:
        raise RuntimeError("reach-avoid fixed point did not converge")
    return Controller(abs_, allowed, R, value)


def _reverse_rows(abs_):
    """``(cptr, pair_of)``: the enabled pairs listing each cell (CSR over cells) of an
    abstraction with stored successor rows."""
    en = np.asarray(abs_.enabled, bool).ravel()
    ptr = np.asarray(abs_.succ_ptr, np.int64)
    succ = np.asarray(abs_.succ_idx, np.int64)
    rows = np.repeat(np.arange(en.size), np.diff(ptr))  # pair id of every stored successor
    keep = en[rows]
    by_cell = np.argsort(succ[keep], kind="stable")
    pair_of = rows[keep][by_cell]
    cptr = np.zeros(abs_.n_states + 1, np.int64)
    np.add.at(cptr, succ[keep] + 1, 1)
    return np.cumsum(cptr), pair_of


@dataclass
class GeneralizedBuchiController:
    """Controller made by :func:`generalized_buchi`, with one memory value: the index ``i``
    of the target set it is driving to.

    ``domain``: the winning cells (the same for every memory value). ``reach[i]``: the
    reach controller towards ``goal[i]`` (``goal[i]``: cells of ``targets[i]`` with an
    input whose successors all stay in ``domain``). ``stay`` (n_q, p): the inputs whose
    successors all lie in ``domain``. Use :meth:`step`: in mode ``i`` at a cell of
    ``goal[i]`` it allows the ``stay`` inputs and moves to mode ``i + 1`` (mod k); elsewhere
    it allows ``reach[i]``'s inputs (successors closer to ``goal[i]``) and keeps the mode.
    """

    abstraction: SymbolicAbstraction
    domain: np.ndarray
    goal: np.ndarray
    reach: list
    stay: np.ndarray
    iterations: int = 0

    @property
    def n_goals(self) -> int:
        """Number of target sets k."""
        return len(self.reach)

    def step(self, q: int, mode: int):
        """``(inputs, next_mode)``: the allowed input indices at cell ``q`` in ``mode``
        (empty outside the domain, and for ``q < 0``, a state outside the grid as
        :meth:`ddma.symbolic.GridAbstraction.cell_of` reports it) and the memory value for
        the next step."""
        q, mode = int(q), int(mode)
        if q < 0 or not self.domain[q]:
            return np.zeros(0, np.intp), mode
        if self.goal[mode, q]:
            return np.flatnonzero(self.stay[q]), (mode + 1) % self.n_goals
        return np.flatnonzero(self.reach[mode].allowed[q]), mode

    def winning_fraction(self) -> float:
        """Fraction of the state cells in the domain."""
        return float(np.mean(self.domain))


def generalized_buchi(
    abs_: SymbolicAbstraction,
    targets,
    safe: Optional[np.ndarray] = None,
    max_iter: int = 100_000,
    backend: str = "auto",
) -> GeneralizedBuchiController:
    """Cells from which the controller can stay in ``safe`` for ever and visit every set
    of ``targets`` (k flat boolean masks over the cells) infinitely often: the game
    "G safe and GF target_1 and ... and GF target_k" on the abstraction.

    Nested fixed point :math:`\\nu Z.\\, \\bigcap_i \\mu Y.\\, S \\cap
    (\\mathrm{pre}(Y) \\cup (A_i \\cap \\mathrm{pre}(Z)))`, with
    :math:`\\mathrm{pre}(Y)` the cells with an enabled input whose successors all lie in
    :math:`Y` (enabled pairs have successors). This is the formula of
    [reissig2017feedback], Sec. IX-A, which the source obtains from the GR(1) fixed point
    of `bloem2012synthesis`, Sec. 3.2, Eq. (3) (there in vector form, with Bloem's
    predecessor operator). Here each inner least fixed point is
    :func:`reach_avoid` with target :math:`S \\cap A_i \\cap Z \\cap \\mathrm{pre}(Z)`
    and avoid set :math:`\\neg Z` (inner sets kept inside the current :math:`Z`, which
    gives the same greatest fixed point [elementary; argument on the reissig2017 method
    page]); the outer iteration starts from :math:`Z = S` and stops when :math:`Z` no
    longer shrinks. The controller has one memory value, which target is next
    (`bloem2012synthesis`, Sec. 4.1), :class:`GeneralizedBuchiController`. With a feedback
    refinement relation from the
    concrete system, the controller applied to the cell of the concrete state (a
    quantizer) solves the concrete problem from every state whose cells are winning, by
    [reissig2017feedback] Thm. VI.3 when ``targets`` and ``safe`` are the cells inside the
    target sets and the cells inside the safe set.
    """
    targets = np.asarray(targets, bool)
    if targets.ndim == 1:
        targets = targets[None]
    if targets.ndim != 2 or targets.shape[1] != abs_.n_states or targets.shape[0] == 0:
        raise ValueError("targets must be k >= 1 flat masks with one entry per state cell")
    safe = np.ones(abs_.n_states, bool) if safe is None else np.asarray(safe, dtype=bool).ravel()
    if safe.size != abs_.n_states:
        raise ValueError("safe must have one entry per state cell")
    rev = _reverse_rows(abs_) if _exact(abs_) else None

    def reach(t, avoid):
        if rev is not None:
            return _reach_avoid_exact(abs_, t, avoid, max_iter, rev)
        return reach_avoid(abs_, t, avoid, max_iter, backend)

    Z = safe.copy()
    rounds = 0
    while rounds < max_iter:
        rounds += 1
        stay = _box_all_in(abs_, Z, backend).any(axis=1) & Z
        goal = targets & stay[None]
        ctrls = [reach(goal[i], ~Z) for i in range(len(targets))]
        new = Z.copy()
        for c in ctrls:
            new &= c.domain
        if np.array_equal(new, Z):
            break
        Z = new
    else:
        raise RuntimeError("generalized Büchi fixed point did not converge")
    stay_in = _box_all_in(abs_, Z, backend) & Z[:, None]
    return GeneralizedBuchiController(abs_, Z, goal, ctrls, stay_in, rounds)


def _gather_csr(ptr, ids, rows):
    """Concatenated entries ``ids[ptr[r]:ptr[r+1]]`` of the given rows."""
    starts, ends = ptr[rows], ptr[rows + 1]
    lens = ends - starts
    total = int(lens.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    offs = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
    return ids[np.arange(total) + offs]


def simulate(
    step: Callable[[np.ndarray, np.ndarray, np.random.Generator], np.ndarray],
    controller: Controller,
    x0,
    n_steps: int,
    rng: Optional[np.random.Generator] = None,
    pick: str = "center",
    stop_in: Optional[np.ndarray] = None,
    nominal: Optional[Callable[[np.ndarray], np.ndarray]] = None,
):
    """Closed-loop simulation of the concrete system ``step(x, u, rng) -> x+``.

    With ``nominal`` (a function x -> desired input) the controller acts as a safety
    filter around it (:meth:`Controller.filter`); otherwise inputs are chosen by ``pick``.
    Stops early if the state leaves the controller domain (returns what was simulated)
    or, when ``stop_in`` (a state-cell mask) is given, once the state enters it.
    Returns (states (T+1, n), inputs (T, nu)).
    """
    rng = np.random.default_rng() if rng is None else rng
    xs, us = [np.asarray(x0, dtype=float)], []
    for _ in range(n_steps):
        x = xs[-1]
        if stop_in is not None:
            q = int(_cells_of(controller.abstraction, x)[0])
            if q >= 0 and stop_in[q]:
                break
        if nominal is not None:
            u = controller.filter(x, nominal(x))
        else:
            u = controller(x, pick=pick, rng=rng)
        if u is None:
            break
        us.append(np.asarray(u, dtype=float))
        xs.append(np.asarray(step(x, u, rng), dtype=float))
    nu = controller.abstraction.U.ndim
    return np.array(xs), (np.array(us) if us else np.zeros((0, nu)))
