"""Robust predictive control with boxes for monotone and mixed-monotone systems, without a grid.

Source: Heinlein, Subramanian and Lucia, *Robust Model Predictive Control Exploiting Monotonicity
Properties*, IEEE TAC 70(9), 2025 (``heinlein2025robust``, read as arXiv 2408.17348v3).

The state is only known to lie in a box once a disturbance has acted. For a system with a
decomposition function :math:`d` two evaluations of :math:`d` give a box around all next states
(Prop. 2 of the source; a monotone system has :math:`d(x, w, \\hat x, \\hat w, u) = f(x, u, w)`).
So a plan is a chain of boxes, and its size grows with the number of states and steps, not with a
grid and not with the number of disturbances. Two ideas make it work:

- **Cuts** (:class:`BoxCuts`). One input for a whole box cannot react to what is measured later. So
  each box is cut into a few pieces and each piece has its own input. *Where* it is cut is
  chosen by the optimization. All pieces lead into one common next box, so the number of pieces does
  not grow from step to step.
- **A last box that is kept** (Assumption 3 of the source). It is found together with the plan: its
  own pieces and inputs lead back into it.

Example: :math:`x^+ = 2x + u + w`, :math:`|w| \\le 0.9`, :math:`|u| \\le 5`. With one input a box
of width :math:`\\delta` becomes one of width :math:`2\\delta + 1.8`, so no box can be kept. Two
halves give :math:`\\delta + 1.8`, still too much. But with four pieces the box :math:`[-1.8, 1.8]`
is kept: a piece has the width 0.9, and :math:`2 \\cdot 0.9 + 1.8 = 3.6`, the width of the box.

:class:`BoxPlanner` writes this as a nonlinear program (problem (8) of the source) and gives it to
IPOPT through CasADi (``pip install casadi``). :meth:`BoxPlanner.kept_box` looks for the largest box
that is kept, without a state to start from. Both only *propose*: a plan is a
:class:`~ddma.core.SetPlan` with ``loop``, and :func:`~ddma.core.check_plan` proves it with a model
of the system that shares nothing with the program, for example an
:class:`~ddma.methods.embedding.EmbeddingSystem`. Used in a
:class:`~ddma.core.PlanningController`, a failed or wrong answer of the solver does no harm.

In continuous time (``tau`` given) :math:`d` is a decomposition function of the vector field, and
the box is moved by collocation. That is a numerical solution; ``room`` is the distance that the
program keeps from every limit so that the independent check succeeds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..core.certificate.box_union import PieceInputs
from ..core.controller.plans import SetPlan
from ..core.geometry.polytope import as_polytope
from ..core.geometry.sets import Box
from .interval_reachability import decomposition_points

__all__ = ["BoxCuts", "BoxPlanner", "decomposition_from_slopes"]


def decomposition_from_slopes(f: Callable, J_lo, J_hi, n_w: int = 0) -> Callable:
    """A decomposition function ``d(x, w, xh, wh, u)`` of ``f(x, u, w)`` (rows to rows, NumPy
    operations) from bounds on its partial derivatives in ``(x, w)``, an ``(n, n + n_w)`` box
    [meyer2019tira], eqs. (5), (6), (8); see
    :func:`~ddma.methods.interval_reachability.decomposition_points`. Discrete time."""
    shift, hat = decomposition_points(J_lo, J_hi)
    n = shift.shape[0]
    if shift.shape != (n, n + n_w):
        raise ValueError(f"the slopes must be an (n, n + {n_w}) box, got {shift.shape}")

    def d(x, w, xh, wh, u):
        z, zh = np.hstack([x, w]), np.hstack([xh, wh])
        if z.dtype == object:  # numbers next to symbols: np.sin needs symbols everywhere
            z, zh = _all_symbols(z), _all_symbols(zh)
        out = []
        for i in range(n):
            at = np.where(hat[i], zh, z)
            e = np.asarray(f(at[:, :n], u, at[:, n:]))[:, i]
            for j in np.flatnonzero(shift[i]):
                e = e + shift[i, j] * (z[:, j] - zh[:, j])
            out.append(e)
        return out

    return d


class BoxCuts:
    """How a box is cut: ``(axis, parts)`` one after the other, as a search tree (Fig. 2b of the
    source). Later cuts are made in each part separately, at a place of their own.

    A cut box is described by the numbers ``z = (lo, hi, c)``: its two corners and the ``n_cuts``
    places of the cuts. ``lower[s]`` and ``upper[s]`` say which of these numbers are the corners of
    piece ``s``; ``order`` lists pairs ``(i, j)`` with ``z[i] <= z[j]``."""

    def __init__(self, n: int, cuts: Sequence[tuple[int, int]] = ()):
        self.n, self.cuts = int(n), tuple((int(a), int(p)) for a, p in cuts)
        if any(not 0 <= a < n or p < 1 for a, p in self.cuts):
            raise ValueError("a cut is (axis, parts) with 0 <= axis < n and parts >= 1")
        pieces = [(list(range(n)), list(range(n, 2 * n)))]
        self.order = [(i, n + i) for i in range(n)]
        at = 2 * n
        for axis, parts in self.cuts:
            out = []
            for lo, hi in pieces:
                edges = [lo[axis], *range(at, at + parts - 1), hi[axis]]
                at += parts - 1
                self.order += list(zip(edges[:-1], edges[1:])) if parts > 1 else []
                for a, b in zip(edges[:-1], edges[1:]):
                    out.append(([*lo], [*hi]))
                    out[-1][0][axis], out[-1][1][axis] = a, b
            pieces = out
        self.n_cuts = at - 2 * n
        self.lower = np.array([p[0] for p in pieces])
        self.upper = np.array([p[1] for p in pieces])

    @property
    def pieces(self) -> int:
        """The number of pieces."""
        return len(self.lower)

    @property
    def size(self) -> int:
        """The number of numbers that describe a cut box."""
        return 2 * self.n + self.n_cuts

    def axes(self) -> np.ndarray:
        """The coordinate to which each number of ``z`` belongs."""
        out = np.r_[np.arange(self.n), np.arange(self.n), np.zeros(self.n_cuts, int)]
        for corner in (self.lower, self.upper):
            for i in range(self.n):
                out[corner[:, i]] = i
        return out

    def even(self, lo, hi) -> np.ndarray:
        """``z`` of the box with every cut in equal parts."""
        z = np.r_[np.asarray(lo, float), np.asarray(hi, float), np.zeros(self.n_cuts)]
        at, spans = 2 * self.n, [(z[: self.n].copy(), z[self.n : 2 * self.n].copy())]
        for axis, parts in self.cuts:
            out = []
            for a, b in spans:
                edges = np.linspace(a[axis], b[axis], parts + 1)
                z[at : at + parts - 1] = edges[1:-1]
                at += parts - 1
                for p, q in zip(edges[:-1], edges[1:]):
                    out.append((a.copy(), b.copy()))
                    out[-1][0][axis], out[-1][1][axis] = p, q
            spans = out
        return z


class BoxPlanner:
    """Proposes plans for a :class:`~ddma.core.PlanningController` (problem (8) of the source).

    ``d(x, w, xh, wh, u)``: the decomposition function, increasing in ``x``, ``w`` and decreasing in
    ``xh``, ``wh`` (Def. 2 of the source). It is called on rows, ``x[:, i]``, and returns rows or
    the list of its coordinates. The rows are NumPy arrays whose entries can be CasADi symbols:
    ``np.exp`` and the like work, comparisons (``np.clip``, ``np.maximum``) do not.
    With ``tau`` (continuous time) it belongs to the vector field, and coordinate ``i`` must use
    ``x[:, i]``, never ``xh[:, i]``, for its own state.

    ``state_space``: the box of safe states; ``input_space``: a box or a polytope;
    ``disturbance``: a box or None. ``horizon``: the number of steps before the box that is kept.
    ``stage(x, u, u_before)`` and ``final(x)``: the cost, summed over both corners of all pieces;
    called on rows too (default 0: any plan will do). ``cuts``: see :class:`BoxCuts`.

    ``exact``: every box is the one that :math:`d` gives, not a larger one. Default: yes without
    cuts (as in the authors' script). With cuts it is impossible, because one box must hold what all
    pieces lead to. It matters for the cost: a larger box has another upper corner, and if the cost
    likes large values, the plan looks better than it is.

    ``room``: a distance kept from every limit and every next box, in units of the width of the
    state space (and of the input space); it must cover the tolerance of the solver and, in
    continuous time, the error of the collocation (``degree`` points in each of ``elements`` parts
    of a period). ``options``: for IPOPT, without the prefix.

    A planner remembers its last solution, as a start for the next one. The last input, for the
    cost, it must be told (:meth:`applied`); before a new run call :meth:`reset`. A
    :class:`~ddma.core.PlanningController` does both. ``status`` is the last answer of the
    solver, ``value`` its cost."""

    def __init__(
        self,
        d: Callable,
        *,
        state_space: Box,
        input_space,
        disturbance: Box | None = None,
        horizon: int = 1,
        stage: Callable | None = None,
        final: Callable | None = None,
        cuts: Sequence[tuple[int, int]] = (),
        exact: bool | None = None,
        tau: float | None = None,
        degree: int = 3,
        elements: int = 1,
        room: float = 1e-6,
        first_input=None,
        options: dict | None = None,
    ):
        try:
            import casadi
        except ImportError as e:  # pragma: no cover - depends on the installation
            raise ImportError("BoxPlanner needs CasADi: pip install casadi") from e
        if horizon < 1:
            raise ValueError("horizon must be at least 1")
        if not room >= 0:
            raise ValueError("room must be >= 0")
        self._ca, self.d, self.tau = casadi, d, tau
        self.X, self.W = state_space, disturbance
        self.lo, self.hi = np.asarray(state_space.lo, float), np.asarray(state_space.hi, float)
        if not np.all(np.isfinite(np.r_[self.lo, self.hi])) or np.any(self.lo >= self.hi):
            raise ValueError("the state space must be a bounded box with an interior")
        self.n, self.m, self.horizon = len(self.lo), input_space.dim, int(horizon)
        U = as_polytope(input_space)
        single = np.count_nonzero(U.H, axis=1) == 1
        self.u_lo, self.u_hi = np.full(self.m, -np.inf), np.full(self.m, np.inf)
        for h, k in zip(U.H[single], U.k[single]):
            j = int(np.flatnonzero(h)[0])
            if h[j] > 0:
                self.u_hi[j] = min(self.u_hi[j], k / h[j])
            else:
                self.u_lo[j] = max(self.u_lo[j], k / h[j])
        if not np.all(np.isfinite(np.r_[self.u_lo, self.u_hi])):
            raise ValueError("every input needs a lower and an upper limit")
        if len(U.k_eq) or np.any(self.u_lo >= self.u_hi):
            raise ValueError("the input space must have an interior")
        self.H_u, self.k_u = U.H[~single], U.k[~single]
        self.cuts = BoxCuts(self.n, cuts)
        self.exact = self.cuts.pieces == 1 if exact is None else bool(exact)
        if self.exact and self.cuts.pieces > 1:
            raise ValueError("exact boxes need a plan without cuts")
        self.stage, self.final = stage, final
        self.degree, self.elements, self.room = int(degree), int(elements), float(room)
        self.first_input = None if first_input is None else np.asarray(first_input, float)
        self.options = {
            # "acceptable" answers may violate a condition by 0.01 by default
            "constr_viol_tol": 1e-8,
            "acceptable_constr_viol_tol": 1e-8,
            "max_iter": 3000, "print_level": 0, "sb": "yes", "honor_original_bounds": "yes",
            **(options or {}),
        }  # fmt: skip
        self._build()
        self.reset()

    # ------------------------------------------------------------------------------ the program

    def bounds(self, lo, hi, u) -> tuple:
        """``(lower, upper)``: the two evaluations of ``d`` for the boxes ``[lo, hi]``, rows
        (Prop. 2)."""
        w_lo, w_hi = (np.broadcast_to(w, (len(lo), w.shape[1])) for w in self._w)
        if np.asarray(lo).dtype == object:
            both = _all_symbols(np.hstack([lo, w_lo, w_hi]))
            w_lo, w_hi = np.hsplit(both[:, lo.shape[1] :], 2)
        return self.d(lo, w_lo, hi, w_hi, u), self.d(hi, w_hi, lo, w_lo, u)

    def _step(self):
        """A function ``(lo, hi, u, inner) -> (next lo, next hi, defects)`` for one box, all as
        rows in units of the state space. ``inner``: the collocation states."""
        ca, n = self._ca, self.n
        wide, base = self.hi - self.lo, self.lo
        lo, hi, u = ca.SX.sym("lo", 1, n), ca.SX.sym("hi", 1, n), ca.SX.sym("u", 1, self.m)

        def real(z):
            return z * ca.DM(wide).T + ca.DM(base).T

        def both(a, b):
            out = self.bounds(_symbols(real(a)), _symbols(real(b)), _symbols(u))
            return [ca.horzcat(*[_entry(e, i) for i in range(n)]) for e in out]

        if self.tau is None:
            inner = ca.SX(1, 0)
            nxt = [(e - ca.DM(base).T) / ca.DM(wide).T for e in both(lo, hi)]
            defects = ca.SX(1, 0)
        else:
            K, E, h = self.degree, self.elements, self.tau / self.elements
            B = _derivative_weights(np.r_[0.0, ca.collocation_points(K, "radau")])
            inner = ca.SX.sym("inner", 1, 2 * n * K * E)
            now, defects = [lo, hi], []
            for e in range(E):
                part = inner[2 * n * K * e : 2 * n * K * (e + 1)]
                at = [
                    [part[2 * n * j : 2 * n * j + n], part[2 * n * j + n : 2 * n * (j + 1)]]
                    for j in range(K)
                ]
                for j in range(K):
                    rate = both(*at[j])
                    for side in (0, 1):
                        slope = B[0, j + 1] * now[side]
                        for i in range(K):
                            slope += B[i + 1, j + 1] * at[i][side]
                        defects.append(slope - h * rate[side] / ca.DM(wide).T)
                now = at[-1]  # the last point of a Radau scheme is the end of the element
            nxt, defects = now, ca.horzcat(*defects)
        return ca.Function("step", [lo, hi, u, inner], [nxt[0], nxt[1], defects])

    def _build(self) -> None:
        """Set up the program once; the state and the last input are parameters."""
        ca, n, m, N, C = self._ca, self.n, self.m, self.horizon, self.cuts
        S, W = C.pieces, self.W
        self._w = (
            (np.zeros((1, 0)),) * 2
            if W is None
            else tuple(np.asarray(e, float).reshape(1, -1) for e in (W.lo, W.hi))
        )
        self._one_step = self._step()
        # boxes 1..N, then the box that is kept (N + 1); inputs per piece; collocation states
        jobs = 1 + N * S  # the state itself, the pieces of boxes 1..N-1, those of the kept box
        x, before = ca.MX.sym("x", n), ca.MX.sym("before", m)
        Z, V, I = self._unknowns(N + 1, jobs)  # noqa: E741
        U = self._inputs(V)
        cut = [self._pieces(Z[:, k]) for k in range(N + 1)]
        starts = [ca.horzcat(x, *[cut[k][side] for k in (*range(N - 1), N)]) for side in (0, 1)]
        # where each job leads: the state into box 1, box k into box k + 1, the kept one into itself
        target = np.r_[0, np.repeat(np.arange(1, N), S), np.full(S, N)]
        limits = self._chain(starts, U, I, Z, target, N if self.exact else 0)
        limits.append((Z[:n, N - 1] - Z[:n, N], 0.0, np.inf))  # box N lies in the kept box
        limits.append((Z[n : 2 * n, N] - Z[n : 2 * n, N - 1], 0.0, np.inf))
        self._size = (C.size * (N + 1), m * jobs, I.shape[0] * jobs)
        cost = self._objective(x, before, cut, U, S)
        self._solver, self._limits = self._program((Z, V, I), cost, limits, ca.vertcat(x, before))
        self.variables, self.constraints = sum(self._size), len(self._limits["lbg"])

    def _unknowns(self, boxes: int, jobs: int) -> tuple:
        ca, inner = self._ca, self._one_step.size2_in(3)
        return (
            ca.MX.sym("Z", self.cuts.size, boxes),  # in units of the state space
            ca.MX.sym("V", self.m, jobs),  # in units of the input space
            ca.MX.sym("I", inner, jobs),
        )

    def _inputs(self, V):
        ca, jobs = self._ca, V.shape[1]
        wide, base = ca.DM(self.u_hi - self.u_lo), ca.DM(self.u_lo)
        return V * ca.repmat(wide, 1, jobs) + ca.repmat(base, 1, jobs)

    def _pieces(self, z) -> list:
        C = self.cuts
        return [
            self._ca.reshape(z[e.ravel().tolist()], self.n, C.pieces) for e in (C.lower, C.upper)
        ]

    def _chain(self, starts, U, I, Z, target, exact: int = 0) -> list:  # noqa: E741
        """The conditions ``(expression, low, high)``: every start box goes into its target box
        (the first ``exact`` of them fill it up to ``room``), the cuts are in order, the inputs are
        allowed."""
        ca, n, jobs = self._ca, self.n, U.shape[1]
        a, b, defects = self._mapped(self._one_step, jobs)(*starts, U, I)
        out = [(defects, 0.0, 0.0)] if I.shape[0] else []
        most = np.full((jobs, n), np.inf)
        most[:exact] = self.room
        out.append((a - Z[:n, target.tolist()], self.room, most.ravel()))
        out.append((Z[n : 2 * n, target.tolist()] - b, self.room, most.ravel()))
        i, j = np.array(self.cuts.order).T
        out.append((Z[j.tolist(), :] - Z[i.tolist(), :], 0.0, np.inf))
        if len(self.k_u):
            size = np.abs(self.H_u) @ (self.u_hi - self.u_lo)
            most = np.tile(self.k_u - self.room * size, jobs)
            out.append((ca.DM(self.H_u) @ U, -np.inf, most))
        return out

    def _program(self, unknowns, cost, limits, parameters) -> tuple:
        ca = self._ca
        g = [ca.vec(e) for e, _, _ in limits]
        low, high = (
            np.concatenate(
                [np.broadcast_to(c[k], e.numel()).astype(float) for e, c in zip(g, limits)]
            )
            for k in (1, 2)
        )
        program = {
            "x": ca.vertcat(*[ca.vec(e) for e in unknowns]),
            "p": parameters,
            "f": cost,
            "g": ca.vertcat(*g),
        }
        options = {f"ipopt.{k}": v for k, v in self.options.items()}
        solver = ca.nlpsol("plan", "ipopt", program, {"print_time": False, **options})
        # 0 to 1: everything stays in the state space, also during a period
        return solver, {"lbx": 0.0, "ubx": 1.0, "lbg": low, "ubg": high}

    def _mapped(self, step, jobs: int):
        """``step`` on columns, once per job."""
        ca = self._ca
        args = [ca.SX.sym(f"a{i}", step.size2_in(i)) for i in range(4)]
        out = step(*[a.T for a in args])
        f = ca.Function("column", args, [e.T for e in out])
        return f.map(jobs)

    def _objective(self, x, before, cut, U, S: int):
        """The cost, summed over both corners of all pieces (Sec. V of the source)."""
        ca, n, m, N = self._ca, self.n, self.m, self.horizon
        xs, u, v = ca.SX.sym("x", n), ca.SX.sym("u", m), ca.SX.sym("v", m)
        real = xs * ca.DM(self.hi - self.lo) + ca.DM(self.lo)
        if self.stage is None and self.final is None:
            return ca.MX(0)
        rate = 0.0 if self.stage is None else self.stage(*map(_symbols, (real.T, u.T, v.T)))
        stage = ca.Function("stage", [xs, u, v], [_entry([rate], 0)])
        cost = 2 * S * stage(x, U[:, 0], before)  # all pieces of a single state are the same
        first = ca.repmat(U[:, 0], 1, S)
        for k in range(1, N):
            now = U[:, 1 + (k - 1) * S : 1 + k * S]
            old = first if k == 1 else U[:, 1 + (k - 2) * S : 1 + (k - 1) * S]
            for side in (0, 1):
                cost += ca.sum2(stage.map(S)(cut[k - 1][side], now, old))
        if self.final is not None:
            final = ca.Function("final", [xs], [_entry([self.final(_symbols(real.T))], 0)])
            for side in (0, 1):
                cost += ca.sum2(final.map(S)(cut[N - 1][side]))
        return cost

    # ------------------------------------------------------------------------------- one plan

    def reset(self) -> None:
        """Forget the last solution and the last input."""
        self._last = None
        self.last_input = self.first_input
        self.status, self.value, self.iterations = "", np.nan, 0

    def _guess(self, x, before) -> np.ndarray:
        """A start for the solver: every box is the state itself."""
        z = np.tile(np.r_[x, x, x[self.cuts.axes()[2 * self.n :]]], self.horizon + 1)
        v = np.clip((before - self.u_lo) / (self.u_hi - self.u_lo), 0, 1)
        jobs = self._size[1] // self.m
        each = self._size[2] // jobs // self.n if self._size[2] else 0
        return np.r_[z, np.tile(v, jobs), np.tile(x, jobs * each)]

    def __call__(self, x) -> SetPlan | None:
        """A plan from the state ``x``, or None when the solver finds none."""
        x = np.asarray(x, float).reshape(-1)
        if x.shape != (self.n,) or np.any(x < self.lo) or np.any(x > self.hi):
            self.status = "the state is not in the state space"
            return None
        middle = 0.5 * (self.u_lo + self.u_hi)
        before = middle if self.last_input is None else np.asarray(self.last_input, float)
        s = (x - self.lo) / (self.hi - self.lo)
        for guess in (self._last, self._guess(s, before)):  # the last solution is a good start
            if guess is None:
                continue
            found = self._solver(x0=guess, p=np.r_[s, before], **self._limits)
            stats = self._solver.stats()
            self.status, self.value = stats["return_status"], float(found["f"])
            self.iterations = stats["iter_count"]
            if stats["success"]:
                break
        else:
            self._last = None
            return None
        v = np.asarray(found["x"]).ravel()
        self._last = v
        return self._plan(x, v)

    def applied(self, u) -> None:
        """The input that was really used, for the cost of the next one. A
        :class:`~ddma.core.PlanningController` calls this."""
        self.last_input = np.array(u, float).reshape(-1)

    def _plan(self, x, v) -> SetPlan:
        """The numbers of the solver as a plan: boxes with an input for each piece."""
        N, S = self.horizon, self.cuts.pieces
        a, b, _ = np.cumsum(self._size)
        Z, U = self._boxes(v[:a]), self._allowed(v[a:b])
        sets, rules = [Box(x, x)], [U[0]]
        for t, k in enumerate((*range(N - 1), N)):  # box N lies in the kept one, which replaces it
            sets.append(self._box(Z[k]))
            rules.append(self._rule(Z[k], U[1 + t * S : 1 + (t + 1) * S]))
        return SetPlan([*sets, sets[-1]], rules, loop=N)

    def _boxes(self, v) -> np.ndarray:
        """The cut boxes in the units of the state, one row each. A rounding error of the solver
        must not turn a box or a piece around."""
        C, n = self.cuts, self.n
        Z = np.clip(np.reshape(v, (-1, C.size)), 0.0, 1.0)
        Z[:, n : 2 * n] = np.maximum(Z[:, :n], Z[:, n : 2 * n])
        for i, j in C.order:
            if j >= 2 * n:
                Z[:, j] = np.maximum(Z[:, i], Z[:, j])
        for i, j in reversed(C.order):
            if i >= 2 * n:
                Z[:, i] = np.minimum(Z[:, i], Z[:, j])
        on = C.axes()
        return np.clip(self.lo[on] + Z * (self.hi - self.lo)[on], self.lo[on], self.hi[on])

    def _allowed(self, v) -> np.ndarray:
        u = self.u_lo + np.reshape(v, (-1, self.m)) * (self.u_hi - self.u_lo)
        return np.clip(u, self.u_lo, self.u_hi)

    def _box(self, z) -> Box:
        return Box(z[: self.n], z[self.n : 2 * self.n])

    def _rule(self, z, u) -> PieceInputs:
        return PieceInputs(z[self.cuts.lower], z[self.cuts.upper], u, u)

    # ------------------------------------------------------------------- the box that is kept

    def kept_box(self, starts: Sequence[float] = (0.9, 0.4, 0.1)) -> SetPlan | None:
        """The largest box found that is kept with one input per piece (Assumption 3 of the source),
        as a plan of one step that returns to its start, or None. The product of the widths is
        maximised. The search is local: it begins once with each share of the state space in
        ``starts``, and the best answer counts."""
        ca, n, C = self._ca, self.n, self.cuts
        S = C.pieces
        Z, V, I = self._unknowns(1, S)  # noqa: E741
        limits = self._chain(self._pieces(Z), self._inputs(V), I, Z, np.zeros(S, int))
        cost = -ca.sum1(ca.log(Z[n : 2 * n] - Z[:n] + 1e-3))
        solver, bounds = self._program((Z, V, I), cost, limits, ca.MX(0, 1))
        best, value = None, np.inf
        for share in starts:
            z = C.even(np.full(n, 0.5 - share / 2), np.full(n, 0.5 + share / 2))
            each = np.hstack([z[C.lower], z[C.upper]])  # the corners do not move
            inner = np.tile(each, (1, I.shape[0] // (2 * n)))
            found = solver(x0=np.r_[z, np.full(self.m * S, 0.5), inner.ravel()], **bounds)
            stats = solver.stats()
            self.status = stats["return_status"]
            if stats["success"] and float(found["f"]) < value:
                best, value = np.asarray(found["x"]).ravel(), float(found["f"])
        if best is None:
            return None
        z, u = self._boxes(best[: C.size])[0], self._allowed(best[C.size : C.size + self.m * S])
        return SetPlan([self._box(z)] * 2, [self._rule(z, u)], loop=0)


def _symbols(row) -> np.ndarray:
    """A row of CasADi symbols as a NumPy row, so that functions written with NumPy take it."""
    out = np.empty((1, row.shape[1]), object)
    for i in range(row.shape[1]):
        out[0, i] = row[0, i]
    return out


def _all_symbols(a) -> np.ndarray:
    """The array with its plain numbers as constants of the type of its symbols."""
    kinds = [type(e) for e in a.flat if not isinstance(e, (int, float, np.number))]
    if not kinds:
        return a.astype(float)
    out = np.empty(a.shape, object)
    for k, e in np.ndenumerate(a):
        out[k] = kinds[0](float(e)) if isinstance(e, (int, float, np.number)) else e
    return out


def _entry(e, i: int):
    """Coordinate ``i`` of one row, given as an array of rows or as a list of coordinates."""
    e = e[:, i] if isinstance(e, np.ndarray) and e.ndim == 2 else e[i]
    return np.asarray(e, object).reshape(-1)[0]


def _derivative_weights(points) -> np.ndarray:
    """``B[i, j]``: the derivative at ``points[j]`` of the polynomial that is 1 at ``points[i]`` and
    0 at the others."""
    k = len(points)
    B = np.zeros((k, k))
    for i in range(k):
        p = np.poly1d([1.0])
        for j in range(k):
            if j != i:
                p *= np.poly1d([1.0, -points[j]]) / (points[i] - points[j])
        B[i] = np.polyval(np.polyder(p), points)
    return B
