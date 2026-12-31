"""Predictive control of a linear system with an unknown push that changes slowly
([bujarbaruah2019adaptive]; R-0406).

.. math:: x_{t+1} = A x_t + B u_t + c + E \\theta_t + w_t, \\qquad w_t \\in W, \\quad
          \\theta_t \\in \\Omega, \\quad \\theta_{t+1} - \\theta_t \\in P.

:math:`A, B, E` are known. The *offset* :math:`\\theta` (a slope of the road, a heater that gets
weaker) is not; only its limits :math:`\\Omega` and the limits :math:`P` of its change per step are.

1. **What the measurements say** (:class:`OffsetKnowledge`). A step gives :math:`E \\theta_t` up to
   the noise. Limits from an old step still count, but they get wider by the largest change at every
   step since. The same rule says what will be known about later steps.
2. **The plan** (:class:`OffsetPlanner`). The inputs answer to the disturbances
   :math:`d_t = E \\theta_t + w_t` that were measured on the way:
   :math:`u_k = v_k + \\sum_{i < k} M_{k,i} d_i`. A quadratic program (solved by CVXPY) finds
   :math:`v` and :math:`M`; step :math:`k` is planned with what is known about the offset at that
   step. The plan ends in a set that is kept for every offset in :math:`\\Omega`. ddma checks each
   plan again before it is used.
3. **An old plan stays a plan** (:class:`OffsetController`). Limits that were true stay true. If the
   solver fails, the rest of the old plan is used, then the rule of the end set.

With ``risk`` the limits of the state may be broken with at most this probability at each step
(Sec. 5 of the source); the inputs keep their limits always.

The difference from the source: every plan is checked, a plan is not needed at every step, the noise
and the offset need not be centred at 0, and the plan may aim at a point other than 0. The source
also claims that the closed loop is input-to-state stable (Thm. 2); ddma does not claim this.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np

from ..core import (
    AffineFeedback,
    Assumption,
    Box,
    Certificate,
    CertificateNotProven,
    Citation,
    Guarantee,
    LinearSystem,
    MaxAffine,
    NoSafePlan,
    Polytope,
    SafeEnd,
    SystemSchedule,
    UniformNoise,
    barrier_decrease,
    check_certificate,
)
from ..core.geometry._lp_bounds import proven_empty, upper_bounds
from ..core.geometry.polytope import as_polytope
from ..core.guarantee.guarantees import SatisfiedWithProbability, SpecificationSatisfied
from ..core.system.timedomain import is_discrete_time, time_scope

__all__ = [
    "HistoryPlan",
    "OffsetAlarm",
    "OffsetController",
    "OffsetKnowledge",
    "OffsetModel",
    "OffsetPlanner",
    "OffsetStep",
]

SOURCE = "bujarbaruah2019adaptive"
RESULT = "R-0406"
#: room left in every condition of a plan, relative to the size of its numbers: more than the
#: solver's error
ROOM = 1e-6
#: a checked condition must have at least this much room, relative to the size of its numbers: far
#: more than the rounding of the check and of the measured disturbances
CHECKED = 1e-12


class OffsetAlarm(RuntimeError):
    """A measured step that no allowed offset and noise explain: a limit (of the offset, of its
    change or of the noise) or the model is wrong."""


def _rows(S, n: int) -> tuple:
    """The finite rows ``(H, k)`` of a box or polytope (none for None); equations count twice."""
    if S is None:
        return np.zeros((0, n)), np.zeros(0)
    P = as_polytope(S)
    if P.dim != n:
        raise ValueError(f"a set has {P.dim} coordinates, not {n}")
    H, k = np.vstack([P.H, P.H_eq, -P.H_eq]), np.concatenate([P.k, P.k_eq, -P.k_eq])
    return H[np.isfinite(k)], k[np.isfinite(k)]


def _largest(D, S) -> np.ndarray:
    """A proven upper bound per row of ``D`` over the bounded set ``S``."""
    P = as_polytope(S)
    top = upper_bounds(D, P.H, P.k, P.H_eq, P.k_eq) if len(D) else np.zeros(0)
    if not np.all(np.isfinite(top)):
        raise ValueError("the offsets and their changes need finite limits")
    return top


# ------------------------------------------------------------------------------ the model


@dataclass(frozen=True, eq=False)
class OffsetModel:
    """The system with its slowly changing offset (module docstring).

    ``system``: a :class:`~ddma.core.LinearSystem` in discrete time with the noise :math:`w` as its
    disturbance (a box, a law with a bounded support such as :class:`~ddma.core.UniformNoise`, or
    none). ``offsets``: the set :math:`\\Omega`, a bounded box or polytope. ``change``: the set
    :math:`P` of changes per step, with 0 in it; ``Box([-0.1], [0])`` is an offset that can only
    fall.
    ``E``: how the offset enters (default the identity)."""

    system: LinearSystem
    offsets: Any
    change: Any
    E: Any = None

    def __post_init__(self):
        s = self.system
        if not isinstance(s, LinearSystem) or not is_discrete_time(s):
            raise TypeError("the method needs a LinearSystem in discrete time")
        E = np.eye(s.n_x) if self.E is None else np.array(np.atleast_2d(self.E), float)
        p = self.offsets.dim
        if E.shape != (s.n_x, p) or self.change.dim != p:
            raise ValueError("E, offsets and change do not fit together")
        for S, name in ((self.offsets, "offsets"), (self.change, "change")):
            P = as_polytope(S)
            if P.is_empty() or not P.is_bounded():
                raise ValueError(f"the set of {name} must be bounded and not empty")
        H, k = _rows(self.change, p)
        far = np.abs(_largest(np.vstack([np.eye(p), -np.eye(p)]), self.change))
        if np.any(k < -1e-12 * np.abs(H) @ np.maximum(*np.split(far, 2))):  # up to rounding
            # else some direction grows in every step, and no offset stays in a bounded set
            raise ValueError("the offset must be allowed to stay as it is: put 0 into change")
        E.setflags(write=False)
        object.__setattr__(self, "E", E)
        lo, hi = self.noise.lo, self.noise.hi
        if not np.all(np.isfinite(np.r_[lo, hi])):
            raise ValueError("the noise needs finite limits")

    @cached_property
    def noise(self) -> Box:
        """The box :math:`W` of the noise."""
        s = self.system
        if not s.n_w:
            return Box(np.zeros(0), np.zeros(0))
        W = getattr(s.disturbance, "support", s.disturbance)
        W = W if isinstance(W, Box) else getattr(W, "support", None)
        if not isinstance(W, Box):
            raise TypeError("the noise must lie in a box")
        return W

    def noise_push(self, D) -> np.ndarray:
        """The largest effect :math:`\\max_w D (E_w w)` of the noise, per row."""
        G, lo, hi = D @ self.system.E, self.noise.lo, self.noise.hi
        return np.maximum(G, 0) @ hi + np.minimum(G, 0) @ lo

    @cached_property
    def _known(self) -> tuple:
        """``(H, k, grow, data)``: rows of the offset set; ``data`` marks those that measurements
        sharpen, and ``grow`` is how much wider they get per step. Their number never grows."""
        H, k = _rows(self.offsets, self.offsets.dim)
        used = np.flatnonzero(np.any(self.E != 0, axis=1))
        D = np.vstack([self.E[used], -self.E[used]])
        sides, grow = _largest(D, self.offsets), np.maximum(_largest(D, self.change), 0)
        data = np.r_[np.zeros(len(k), bool), np.ones(len(D), bool)]
        return np.vstack([H, D]), np.r_[k, sides], np.r_[0 * k, grow], data, used

    def start(self) -> OffsetKnowledge:
        """What is known before the first measurement: :math:`\\theta \\in \\Omega`."""
        return OffsetKnowledge(self, self._known[1])

    def with_offsets(self, offsets, state_space=None) -> LinearSystem:
        """The system whose disturbance is noise and offset together, :math:`(w, \\theta) \\in W
        \\times` ``offsets``, for the rest of ddma (certificates, plans of
        :func:`~ddma.core.check_plan`)."""
        s, W = self.system, self.noise
        if isinstance(offsets, Box):
            both = Box(np.r_[W.lo, offsets.lo], np.r_[W.hi, offsets.hi])
        else:
            H, k = _rows(offsets, self.offsets.dim)
            one = np.eye(W.dim)
            up = np.vstack([one, -one])
            both = Polytope(
                np.block([[up, np.zeros((len(up), H.shape[1]))],
                          [np.zeros((len(H), W.dim)), H]]),
                np.r_[W.hi, -W.lo, k],
            )  # fmt: skip
        return LinearSystem(
            s.A, s.B, s.state_space if state_space is None else state_space, s.input_space,
            E=np.hstack([s.E, self.E]), c=s.c, disturbance=both, time=s.time,
        )  # fmt: skip


@dataclass(frozen=True, eq=False)
class OffsetKnowledge:
    """All offsets that the measurements so far allow, now and at later steps (eqs. (6) to (8) and
    (12) of the source). :meth:`after` takes a measured step and returns the new knowledge.

    The source adds rows at every step. Rows with the same normal move together, so only the
    tightest one is kept here; the set is the same."""

    model: OffsetModel
    sides: np.ndarray
    steps: int = 0

    def ahead(self, j: int) -> np.ndarray:
        """The right sides of the rows for the offset ``j`` steps from now."""
        _, _, grow, data, _ = self.model._known
        k = self.sides + j * grow
        return np.where(data, k + 4e-16 * (np.abs(self.sides) + np.abs(j * grow)), k)

    def offsets(self, j: int = 0) -> Polytope:
        """The set of offsets that are possible ``j`` steps from now."""
        return Polytope(self.model._known[0], self.ahead(j))

    def after(self, x, u, x_next) -> OffsetKnowledge:
        """The knowledge after the step from ``x`` with the input ``u`` to ``x_next``. Raises
        :class:`OffsetAlarm` when nothing explains the step."""
        s, m = self.model.system, self.model
        H, _, _, data, used = m._known
        x, u, x_next = (np.asarray(a, float).reshape(-1) for a in (x, u, x_next))
        d = x_next - (s.A @ x + s.B @ u + s.c)
        size = np.abs(x_next) + np.abs(s.A) @ np.abs(x) + np.abs(s.B) @ np.abs(u) + np.abs(s.c)
        more = 1e-14 * (size + np.abs(s.E) @ np.abs(m.noise.hi - m.noise.lo))
        one = np.eye(s.n_x)
        high, low = d + m.noise_push(-one) + more, -d + m.noise_push(one) + more
        rest = np.setdiff1d(np.arange(s.n_x), used)
        now = self.sides.copy()
        now[data] = np.minimum(now[data], np.r_[high[used], low[used]])
        none = np.zeros((0, H.shape[1]))
        if (
            not np.all(np.isfinite(d))
            or np.any(high[rest] < 0)
            or np.any(low[rest] < 0)
            or proven_empty(H, now, none, np.zeros(0))
        ):
            raise OffsetAlarm("no allowed offset and noise explain the measured step")
        ready = OffsetKnowledge(m, now)
        return OffsetKnowledge(m, np.where(data, ready.ahead(1), now), self.steps + 1)

    def schedule(self, steps: int) -> SystemSchedule:
        """The same knowledge for :func:`~ddma.core.check_plan` and any other planner: one system
        per step, with noise and offset as its disturbance, and :math:`\\Omega` after ``steps``
        steps."""
        m = self.model
        return SystemSchedule(
            [m.with_offsets(self.offsets(j)) for j in range(steps)],
            after=m.with_offsets(m.offsets), first=self.steps,
        )  # fmt: skip


# -------------------------------------------------------------------------------- the plan


@dataclass(frozen=True, eq=False)
class HistoryPlan:
    """Inputs that answer to the measured disturbances: :math:`u_k = v_k + \\sum_{i<k} M_{k,i} d_i`
    (eq. (14) of the source). ``v``: shape (N, n_u); ``M``: shape (N, N, n_u, n_x), zero for
    :math:`i \\ge k`; ``cost``: of the run without disturbance, when the plan was
    made; ``slack``: the smallest room that the check found in any condition, relative to the size
    of its numbers."""

    v: np.ndarray
    M: np.ndarray
    cost: float = 0.0
    slack: float = 0.0

    @property
    def steps(self) -> int:
        """The number of steps before the end set."""
        return len(self.v)

    def rest(self, d) -> HistoryPlan:
        """The plan after its first step, in which the disturbance ``d`` was measured."""
        return replace(self, v=self.v[1:] + self.M[1:, 0] @ np.asarray(d, float), M=self.M[1:, 1:])


def _disturbance_maps(A, B, M, one, N: int) -> list:
    """``D[k][i]``: how :math:`x_k` depends on :math:`d_i`; numbers or CVXPY expressions."""
    D = [[]]
    for k in range(N):
        D.append([A @ D[k][i] + B @ M[k][i] for i in range(k)] + [one])
    return D


@dataclass(frozen=True, eq=False)
class _Limit:
    """``C z <= k`` for ``z`` the state after ``at`` steps or the input of step ``at``; ``last``:
    what the noise of the last step takes, when it may break the limit with some probability."""

    what: str
    at: int
    C: np.ndarray
    k: np.ndarray
    last: np.ndarray | None = None


def _share_risk(H, k, push, risk: float) -> np.ndarray:
    """The allowed probability per row, so that all rows together break with at most ``risk``.

    Two opposite rows, further apart than the noise can jump, can't both be in reach of one step.
    So such a pair counts once, as in the source's example [elementary]."""
    left, groups = list(range(len(k))), 0
    size = np.linalg.norm(H, axis=1)
    U, h = H / size[:, None], k / size
    wide = (push(U) + push(-U)) * (1 + 1e-12)
    while left:
        i = left.pop(0)
        twin = next(
            (j for j in left if np.array_equal(U[j], -U[i]) and h[i] + h[j] >= wide[i]), None
        )
        if twin is not None:
            left.remove(twin)
        groups += 1
    return np.full(len(k), risk / max(groups, 1))


class OffsetPlanner:
    """Finds and checks plans for an :class:`OffsetModel`.

    ``safe``: where the state must stay, a box or a polytope (default: the state set of the system).
    ``steps``: length :math:`N` of a plan. ``Q``, ``R``: weights of the cost
    :math:`\\sum \\|\\bar x_k - x_s\\|_Q^2 + \\|v_k - u_s\\|_R^2` of the run without disturbance,
    which only says which of the safe plans is taken. ``x_s``, ``u_s``: where it aims, a point at
    which the system without disturbance rests (default 0). ``K``: gain of the rule
    :math:`u_s + K (x - x_s)` in the end set (default: the quadratic regulator of ``Q``, ``R``).

    ``risk``: None, or the probability with which the state may leave ``safe`` or the state set of
    the system at each step, given everything before. This needs the law of the noise: a
    :class:`~ddma.core.UniformNoise` when every limit is about one noise coordinate, else
    ``quantile(a, p)``, the smallest :math:`q` with :math:`\\Pr(a^\\top w \\le q) \\ge p`. The
    noise must be independent from step to step and of the offset.

    Raises :class:`~ddma.core.CertificateNotProven` when no end set is found."""

    def __init__(
        self, model: OffsetModel, safe=None, *, steps: int = 6, Q=None, R=None, K=None, x_s=None,
        u_s=None, risk: float | None = None, quantile: Callable | None = None,
    ):  # fmt: skip
        if steps < 1:
            raise ValueError("a plan needs at least one step")
        if risk is not None and not 0 < risk < 1:
            raise ValueError("risk must lie between 0 and 1")
        s = model.system
        n, m = s.n_x, s.n_u
        self.model, self.steps, self.risk = model, int(steps), risk
        H, k = _rows(s.state_space, n)
        H2, k2 = _rows(safe, n)
        self._x_rows = _useful(np.vstack([H, H2]), np.r_[k, k2])
        self._u_rows = _useful(*_rows(s.input_space, m))
        self.safe = Polytope(*self._x_rows)
        self.Q, self.R = (np.eye(d) if M is None else np.array(np.atleast_2d(M), float)
                          for M, d in ((Q, n), (R, m)))  # fmt: skip
        self.x_s, self.u_s = (np.zeros(d) if a is None else np.array(a, float).reshape(d)
                              for a, d in ((x_s, n), (u_s, m)))  # fmt: skip
        off = s.A @ self.x_s + s.B @ self.u_s + s.c - self.x_s
        if np.max(np.abs(off)) > 1e-9 * (1 + np.max(np.abs(np.r_[self.x_s, self.u_s, s.c]))):
            raise ValueError("the system without disturbance does not rest at (x_s, u_s)")
        for W, name, d in ((self.Q, "Q", n), (self.R, "R", m)):
            if W.shape != (d, d) or not np.allclose(W, W.T, rtol=1e-12, atol=0):
                raise ValueError(f"{name} must be a symmetric {d} x {d} matrix")
            if np.linalg.eigvalsh(W)[0] < -1e-12 * np.max(np.abs(W)):
                raise ValueError(f"{name} must not have negative eigenvalues")
        self.K, self.P = _regulator(s.A, s.B, self.Q, self.R, K)
        self._last = None
        if risk is not None:
            self._last = self._quantiles(quantile)
        self.end: Certificate = self._end_set()

    # -- limits

    def _quantiles(self, quantile) -> np.ndarray:
        """Per limit of the state, what the noise of one step takes with the allowed risk."""
        H, k = self._x_rows
        share, s = _share_risk(H, k, self.model.noise_push, self.risk), self.model.system
        self.risks = share
        if quantile is not None:
            return np.array([float(quantile(h @ s.E, 1 - a)) for h, a in zip(H, share)])
        law = getattr(s.disturbance, "distribution", None)
        if law is None:
            law = getattr(s.disturbance, "support", None)
        W, G = self.model.noise, H @ s.E
        known = isinstance(law, UniformNoise) and (
            np.array_equal(law.support.lo, W.lo) and np.array_equal(law.support.hi, W.hi)
        )
        if not known or np.any(np.count_nonzero(G, axis=1) > 1):
            raise TypeError(
                "a risk needs the law of the noise: UniformNoise with limits that each see one "
                "noise coordinate, or quantile="
            )
        # uniform between -push(-h) and push(h)
        low, high = -self.model.noise_push(-H), self.model.noise_push(H)
        return high - share * (high - low)

    def _end_set(self) -> Certificate:
        """The largest set in the limits that :math:`u_s + K (x - x_s)` never leaves, whatever the
        offset in :math:`\\Omega` does (eqs. (16) and (24)), as a proven certificate."""
        s, m = self.model.system, self.model
        A_K, k0 = s.A + s.B @ self.K, self.u_s - self.K @ self.x_s
        drift = s.B @ k0 + s.c
        (Hx, kx), (Hu, ku) = self._x_rows, self._u_rows
        wide = m.with_offsets(m.offsets)

        def push(D):
            return m.noise_push(D) + _largest(D @ m.E, m.offsets)

        if self.risk is None:
            rows, sides = Hx, kx
        else:
            rows = Hx @ A_K
            sides = kx - Hx @ drift - _largest(Hx @ m.E, m.offsets) - self._last
            wide = m.with_offsets(m.offsets, Box(np.full(s.n_x, -np.inf), np.full(s.n_x, np.inf)))
        try:
            H, k = _useful(np.vstack([rows, Hu @ self.K]), np.r_[sides, ku - Hu @ k0])
        except ValueError as exc:
            raise CertificateNotProven("the limits leave no room for an end set") from exc
        if not len(k):
            raise CertificateNotProven("there are no limits, so there is nothing to keep")
        E = _kept_set(A_K, drift, H, k - 1e-9 * np.abs(k), push)
        centre, room = _deepest(E)
        V = MaxAffine(E.H / room[:, None], -(E.H @ centre) / room)
        found = check_certificate(wide, V, barrier_decrease(1.0), AffineFeedback(self.K, k0))
        S = V.sublevel(1.0)
        top = upper_bounds(H, S.H, S.k, S.H_eq, S.k_eq)
        if not np.all(top <= k):
            raise CertificateNotProven("the end set does not keep the limits")
        self._end_rows = S.H, S.k
        return found

    @cached_property
    def _limits(self) -> list:
        """All conditions of a plan of full length."""
        (Hx, kx), (Hu, ku), N = self._x_rows, self._u_rows, self.steps
        out = [_Limit("u", k, Hu, ku) for k in range(N) if len(ku)]
        last = N if self.risk is None else N + 1  # the end set lies in the limits
        out += [_Limit("x", k, Hx, kx, self._last) for k in range(1, last) if len(kx)]
        return [*out, _Limit("x", N, *self._end_rows)]

    # -- the program

    @cached_property
    def _problem(self) -> dict:
        try:
            import cvxpy as cp
        except ImportError as exc:  # pragma: no cover
            raise ImportError("planning needs CVXPY: pip install 'ddma[sdp]'") from exc
        s, m, N = self.model.system, self.model, self.steps
        n, n_u = s.n_x, s.n_u
        # everything in parts of the limits, so that the units don't matter
        sx, su = _sizes(*self._x_rows, n), _sizes(*self._u_rows, n_u)
        H, k_all, *_ = m._known
        st = _sizes(H, k_all, H.shape[1])
        A, B = s.A * sx / sx[:, None], s.B * su / sx[:, None]
        E, G = m.E * st / sx[:, None], s.E / sx[:, None]
        H = H * st
        norm = np.linalg.norm(H, axis=1)
        H = H / norm[:, None]
        mid, half = (m.noise.lo + m.noise.hi) / 2, (m.noise.hi - m.noise.lo) / 2
        x0, sides = cp.Parameter(n), cp.Parameter((N, len(norm)))
        v = cp.Variable((N, n_u))
        M = [[cp.Variable((n_u, n)) for _ in range(k)] for k in range(N)]
        D = _disturbance_maps(A, B, M, np.eye(n), N)
        x = [x0]
        for k in range(N):
            x.append(A @ x[k] + B @ v[k] + s.c / sx)
        rules, weights = [], []
        for L in self._limits:
            C = L.C * (sx if L.what == "x" else su)
            row = np.linalg.norm(C, axis=1)
            C, k = C / row[:, None], L.k / row
            z = x[L.at] if L.what == "x" else v[L.at]
            maps = D[L.at] if L.what == "x" else M[L.at]
            total, Y = C @ z, []
            for i, Di in enumerate(maps):
                a = C @ Di
                y = cp.Variable((len(k), len(norm)), nonneg=True)
                rules.append(a @ E == y @ H)
                total = total + y @ sides[i]
                if L.last is not None and i == len(maps) - 1:
                    total = total + L.last / row
                elif len(half):
                    total = total + a @ (G @ mid) + cp.abs(a @ G) @ half
                Y.append(y)
            rules.append(total <= k - ROOM * np.maximum(1.0, np.abs(k)))
            weights.append((Y, row))
        parts = [_root(W) * d for W, d in
                 ((self.Q, sx), (self.R, su), (self.P, sx))]  # fmt: skip
        big = max(np.linalg.norm(p) for p in parts) or 1.0
        xs, us = self.x_s / sx, self.u_s / su
        cost = cp.sum_squares(parts[2] / big @ (x[N] - xs))
        for k in range(N):
            cost += cp.sum_squares(parts[0] / big @ (x[k] - xs))
            cost += cp.sum_squares(parts[1] / big @ (v[k] - us))
        return {
            "problem": cp.Problem(cp.Minimize(cost), rules), "x0": x0, "sides": sides, "v": v,
            "M": M, "weights": weights, "sizes": (sx, su), "norm": norm,
        }  # fmt: skip

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_problem"}  # not the solver

    def plan(self, x, known: OffsetKnowledge | None = None) -> HistoryPlan | None:
        """The cheapest plan from ``x`` with what is known about the offset, checked; None when the
        solver finds none or the check refuses it. ``known``: default nothing but the limits."""
        import cvxpy as cp

        known = self.model.start() if known is None else known
        x = np.asarray(x, float).reshape(self.model.system.n_x)
        if self.risk is None and not np.all(self._x_rows[0] @ x <= self._x_rows[1]):
            return None
        p, N = self._problem, self.steps
        sx, su = p["sizes"]
        sides = np.array([known.ahead(j) for j in range(N)])
        p["x0"].value, p["sides"].value = x / sx, sides / p["norm"]
        try:
            p["problem"].solve(solver="CLARABEL")
        except cp.error.SolverError:
            return None
        if p["problem"].status not in ("optimal", "optimal_inaccurate"):
            return None
        v = p["v"].value * su
        M = np.zeros((N, N, len(su), len(sx)))
        for k in range(N):
            for i in range(k):
                M[k, i] = su[:, None] * p["M"][k][i].value / sx
        Y = [[np.maximum(y.value, 0) * row[:, None] / p["norm"] for y in ys]
             for ys, row in p["weights"]]  # fmt: skip
        slack = self._check(x, v, M, Y, sides)
        return HistoryPlan(v, M, self.cost(x, v), slack) if slack >= CHECKED else None

    def cost(self, x, v) -> float:
        """The cost of the run without disturbance from ``x`` with the inputs ``v``."""
        s, x, total = self.model.system, np.asarray(x, float), 0.0
        for u in v:
            a, b = x - self.x_s, u - self.u_s
            total += a @ self.Q @ a + b @ self.R @ b
            x = s.A @ x + s.B @ u + s.c
        return float(total + (x - self.x_s) @ self.P @ (x - self.x_s))

    def _check(self, x, v, M, Y, sides) -> float:
        """The smallest room of a plan in any condition, relative to the size of its numbers.

        The largest effect of the offset, :math:`\\max a^\\top \\theta` over
        :math:`H \\theta \\le k`, is at most
        :math:`y^\\top k + |a - H^\\top y|^\\top \\bar\\theta` for every :math:`y \\ge 0`, where
        :math:`|\\theta| \\le \\bar\\theta` on :math:`\\Omega`. The solver proposes :math:`y`, and a
        bad one can only make the bound larger."""
        if not all(np.all(np.isfinite(a)) for a in (v, M, *(y for ys in Y for y in ys))):
            return -np.inf
        s, m, H = self.model.system, self.model, self.model._known[0]
        far = self._far
        lo, hi = m.noise.lo, m.noise.hi
        worst = np.inf

        def run(A, B, c, x, v, M):
            out = [x]
            for u in v:
                out.append(A @ out[-1] + B @ u + c)
            return out, _disturbance_maps(A, B, M, np.eye(len(x)), len(v))

        xs, D = run(s.A, s.B, s.c, x, v, M)
        plus = [np.abs(a) for a in (s.A, s.B, s.c, x, v, M)]
        xs_size, D_size = run(*plus)
        w_size = np.maximum(np.abs(lo), np.abs(hi))
        for L, ys in zip(self._limits, Y):
            state, C = L.what == "x", np.abs(L.C)
            total = L.C @ (xs if state else v)[L.at]
            size = np.abs(L.k) + C @ (xs_size if state else np.abs(v))[L.at]
            for i, y in enumerate(ys):
                a = L.C @ (D if state else M)[L.at][i]
                a_size = C @ (D_size if state else plus[5])[L.at][i]
                total = total + y @ sides[i] + np.abs(a @ m.E - y @ H) @ far
                size = size + y @ np.abs(sides[i]) + (a_size @ np.abs(m.E) + y @ np.abs(H)) @ far
                if L.last is not None and i == len(ys) - 1:
                    total, size = total + L.last, size + np.abs(L.last)
                else:
                    total = total + m.noise_push(a)
                    size = size + a_size @ np.abs(s.E) @ w_size
            worst = min(worst, float(np.min((L.k - total) / np.maximum(size, 1e-300))))
        return worst

    @cached_property
    def _far(self) -> np.ndarray:
        """The largest :math:`|\\theta_j|` on :math:`\\Omega`."""
        one = np.eye(self.model.offsets.dim)
        top = _largest(np.vstack([one, -one]), self.model.offsets)
        return np.maximum(*np.split(top, 2)).clip(0)

    @cached_property
    def guarantee(self) -> Guarantee:
        """What holds from every state from which a plan was found."""
        m = self.model
        assumptions = [
            Assumption("offset", "the offset stays in its set, and it changes by at most the given "
                       "limits from one step to the next"),
            Assumption("noise", "the noise stays in its box; the system without noise and offset "
                       "is known; the state is measured exactly"),
        ]  # fmt: skip
        if self.risk is None:
            claim, note = SpecificationSatisfied("safety"), "for ever, after a first plan was found"
        else:
            claim = SatisfiedWithProbability("safety", 1 - self.risk, 1)
            note = ("after a first plan was found, for ever: at every step, given everything that "
                    "happened before, the next state is in the limits with this probability; the "
                    "inputs keep their limits always")  # fmt: skip
            assumptions.append(
                Assumption("noise law", "the noise has the given law, and is independent from step "
                           "to step and of the offset")
            )  # fmt: skip
        keeps = self.end.safety(self.safe if self.risk is None else None)
        return Guarantee(
            claim, assumptions=tuple(assumptions),
            sources=(Citation(SOURCE, "eqs. (6)-(8), (12)-(16), (21)-(24), Props. 1, 3, Thm. 1, "
                              "Remark 3"),),
            results=(RESULT,), depends_on=(keeps,), time_scope=time_scope(m.system), note=note,
        )  # fmt: skip


def _useful(H, k) -> tuple:
    """The rows without empty ones and without repeats (of equal rows the tightest is kept)."""
    keep = np.any(H != 0, axis=1)
    if np.any(k[~keep] < 0):
        raise ValueError("a set of limits is empty")
    H, k = H[keep] + 0.0, k[keep]
    if not len(k):
        return H, k
    rows, which = np.unique(H, axis=0, return_inverse=True)
    sides = np.full(len(rows), np.inf)
    np.minimum.at(sides, which.reshape(-1), k)
    return rows, sides


def _sizes(H, k, n: int) -> np.ndarray:
    """The largest size of each coordinate in ``H z <= k``; 1 where there is no limit."""
    if not len(k):
        return np.ones(n)
    one = np.eye(n)
    top = np.abs(upper_bounds(np.vstack([one, -one]), H, k, np.zeros((0, n)), np.zeros(0)))
    top = np.max(np.where(np.isfinite(top), top, 0.0).reshape(2, n), axis=0)
    return np.where(top > 0, top, 1.0)


def _root(W) -> np.ndarray:
    """``L`` with ``L.T @ L = W``, also for a singular ``W``."""
    size, V = np.linalg.eigh((W + W.T) / 2)
    return np.sqrt(np.maximum(size, 0))[:, None] * V.T


def _regulator(A, B, Q, R, K) -> tuple:
    """``(K, P)``: the gain and the cost-to-go of the last state."""
    from scipy.linalg import solve_discrete_are, solve_discrete_lyapunov

    if K is None:
        try:
            P = solve_discrete_are(A, B, Q, R)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise CertificateNotProven(f"no regulator for the system: {exc}") from exc
        K = -np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    K = np.array(np.atleast_2d(K), float)
    if K.shape != B.T.shape:
        raise ValueError(f"K must have shape {B.T.shape}")
    A_K = A + B @ K
    if not np.max(np.abs(np.linalg.eigvals(A_K))) < 1:
        raise CertificateNotProven("the gain K does not stabilise the system")
    P = solve_discrete_lyapunov(A_K.T, Q + K.T @ R @ K)
    return K, (P + P.T) / 2


def _kept_set(A_K, drift, H, k, push, max_rounds: int = 200) -> Polytope:
    """The largest set in :math:`\\{H x \\le k\\}` that :math:`x^+ = A_K x + drift + d` never
    leaves, less a little room per step (the recursion of Kolmanovsky and Gilbert, to which the
    source refers). Only a proposal: the certificate proves it."""
    from scipy.optimize import linprog

    size = np.linalg.norm(H, axis=1)
    H, k = H / size[:, None], k / size
    rows, sides = [H], [k]
    for _ in range(max_rounds):
        D = rows[-1] @ A_K
        room = 1e-7 * np.maximum(np.abs(k), 1e-300)
        s = sides[-1] - rows[-1] @ drift - push(rows[-1]) - room
        everything = np.vstack(rows), np.concatenate(sides)
        follows = []
        for d, b, r in zip(D, s, room):
            top = linprog(-d, *everything, bounds=(None, None), method="highs")
            if top.status == 2:
                raise CertificateNotProven("no set within the limits is kept for all offsets")
            follows.append(top.status == 0 and -top.fun <= b + r / 2)
        if all(follows):
            return Polytope(*everything).minimal()
        rows.append(D)
        sides.append(s)
    raise CertificateNotProven(f"the end set was not found in {max_rounds} rounds")


def _deepest(S: Polytope) -> tuple:
    """A point well inside ``S`` and its room per row."""
    from scipy.optimize import linprog

    size = np.linalg.norm(S.H, axis=1)
    n = S.dim
    most = 1 + float(np.max(np.abs(S.k) / size))  # a set without end has balls of any size
    limits = [(None, None)] * n + [(None, most)]
    found = linprog(np.r_[np.zeros(n), -1.0], np.c_[S.H, size], S.k, bounds=limits)
    if found.status != 0 or found.x[-1] <= 0:
        raise CertificateNotProven("the end set has no interior")
    return found.x[:n], S.k - S.H @ found.x[:n]


# --------------------------------------------------------------------------------- the run


@dataclass(frozen=True, eq=False)
class OffsetStep:
    """One step of an :class:`OffsetController`. ``input``: what to apply; ``source``: ``"new"``
    (first input of a new plan), ``"old"`` (the rest of the last one) or ``"end"`` (the rule of the
    end set); ``known``: what the measurements say about the offset now; ``plan``: the plan in use;
    ``why``: why there is no new plan; ``unexpected``: the last step had no explanation, so a limit
    or the model is wrong. The controller then starts again with :math:`\\Omega`, and what was
    proven no longer counts."""

    input: np.ndarray
    source: str
    known: OffsetKnowledge
    plan: HistoryPlan | None = field(default=None, repr=False)
    why: str = ""
    unexpected: bool = False


class OffsetController:
    """Measure, sharpen the knowledge, plan again (Algs. 1 and 2 of the source), with the rest of
    the old plan when there is no new one.

    Call :meth:`step` or :meth:`act` once per step of the system and apply the input;
    :meth:`reset` starts a new run. ``adapt=False`` ignores the measurements and plans for every
    offset in :math:`\\Omega`: the ordinary robust controller, for comparison."""

    def __init__(self, planner: OffsetPlanner, adapt: bool = True):
        self.planner, self.adapt = planner, bool(adapt)
        self._end = SafeEnd(planner.end)
        self.reset()

    def reset(self) -> None:
        """Start a new run."""
        self.known = self.planner.model.start()
        self._before = self._plan = None

    def step(self, x) -> OffsetStep:
        """The input for the measured state ``x``. Raises :class:`~ddma.core.NoSafePlan` when there
        is no plan at the first step, or after a step that nothing explains. After any
        error a new run starts, with nothing known but the limits."""
        s = self.planner.model.system
        known, before, last = self.known, self._before, self._plan
        # If this call ends without an input, whatever the reason, the next state is not one step
        # after the last one. So everything is forgotten first, and kept again at the end.
        self.reset()
        x = np.array(x, float).reshape(-1)
        if x.shape != (s.n_x,) or not np.all(np.isfinite(x)):
            raise ValueError(f"the state must be {s.n_x} finite numbers")
        unexpected, old = False, None
        if before is not None:
            x0, u0 = before
            try:
                known = known.after(x0, u0, x)
                old = last
                if old is not None and old.steps:
                    old = old.rest(x - (s.A @ x0 + s.B @ u0 + s.c))
            except OffsetAlarm:
                unexpected, known = True, self.planner.model.start()
        if not self.adapt:
            known = self.planner.model.start()
        why = ""
        try:
            new = self.planner.plan(x, known)
        except Exception as e:  # noqa: BLE001 - the old plan is still right
            new, why = None, f"the solver failed: {type(e).__name__}: {e}"
        if new is not None:
            plan, source = new, "new"
        else:
            why = why or "no plan was found"
            plan, source = old, "old"
            if old is None or not old.steps:
                source = "end"
                H, k = self.planner._end_rows  # without the allowance of SafeEnd.contains
                if old is None and not np.all(H @ x <= k):
                    raise NoSafePlan(f"{why}, and there is no old one")
        u = plan.v[0] if source != "end" else self._end.answer(x)
        if isinstance(s.input_space, Box):  # by less than a rounding error
            u = np.clip(u, s.input_space.lo, s.input_space.hi)
        if source == "end":
            plan = HistoryPlan(np.zeros((0, s.n_u)), np.zeros((0, 0, s.n_u, s.n_x)))
        self.known, self._plan, self._before = known, plan, (x, np.array(u, float))
        return OffsetStep(np.array(u, float), source, known, plan, why, unexpected)

    def act(self, x) -> np.ndarray:
        """The input for the state ``x`` (:meth:`step`)."""
        return self.step(x).input

    @property
    def guarantee(self) -> Guarantee:
        """What holds once a first plan was found (:attr:`OffsetPlanner.guarantee`)."""
        return self.planner.guarantee
