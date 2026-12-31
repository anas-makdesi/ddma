"""Predictive control with tubes for a linear system known only from measurements
([farjadnia2024robust]; R-0397, R-0398).

The system is :math:`x^+ = A x + B u + w`, :math:`w \\in \\mathcal{Z}_w`, with unknown :math:`A, B`.
All :math:`[A\\ B]` that explain the measurements form a set :math:`\\mathcal{M}_D`
(:func:`~ddma.methods.matrix_zonotope_reachability.consistent_models`, or the smaller
:func:`~ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`). The method plans
with one *nominal* model :math:`[\\bar A\\ \\bar B]` and puts everything else into an error:

.. math:: x^+ = \\bar A x + \\bar B u + \\varphi, \\qquad
          \\varphi = ([A\\ B] - [\\bar A\\ \\bar B]) (x, u) + w \\in \\mathcal{Z}_\\varphi.

1. **The error set** :math:`\\mathcal{Z}_\\varphi` (:func:`model_error`). ddma bounds the error for
   every model in the set and all allowed :math:`(x, u)`. The paper's Lemma 2 uses the residuals of
   the data and the distance to the nearest data point instead; its bound can be too small
   (R-0397), so ddma does not use it.
2. **The tube** :math:`\\mathcal{S}`: with :math:`u = \\bar u + K (x - \\bar x)` the state stays in
   :math:`\\bar x + \\mathcal{S}`, where :math:`\\bar x` follows the nominal model
   (:func:`error_tube`, Prop. 1 there).
3. **The plan**: a quadratic program (solved by CVXPY) for :math:`\\bar x, \\bar u` with limits that
   leave room for the tube, eq. (12) there. Each plan is a chain of sets
   :math:`\\bar x_k + \\mathcal{S}`, proven by :func:`~ddma.core.check_plan` before it is used.
4. **Settling.** A new plan is taken only if it costs no more than the rest of the old one. So the
   cost falls at every step by at least a fixed amount until :math:`\\bar x` is near the
   set-point, and then :math:`u = u_s + K (x - x_s)` takes over. This gives a number of steps after
   which the state is near :math:`x_s + \\mathcal{S}` for ever (R-0398), whatever the solver does.

:func:`design_tube` does the work before the run, :class:`TubeController` runs, and
:meth:`TubeDesign.starts` gives a polytope of safe starts.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from typing import Any

import numpy as np

from ..core import (
    AffineFeedback,
    Box,
    Certificate,
    CertificateNotProven,
    Citation,
    ConstrainedMatrixZonotope,
    Guarantee,
    LinearSystem,
    MatrixZonotope,
    MaxAffine,
    PlanningController,
    Polytope,
    SetPlan,
    Zonotope,
    barrier_decrease,
    check_certificate,
)
from ..core.geometry._exact_matrices import Dyadic, combine, is_definite, is_psd
from ..core.guarantee.guarantees import ModelContainment, SettlesIn, SpecificationSatisfied
from ..core.system.timedomain import time_scope
from .matrix_zonotope_reachability import (
    ConstrainedMatrixZonotopeOracle,
    MatrixZonotopeOracle,
    consistent_models_constrained,
    noise_zonotope,
)

__all__ = [
    "ErrorModel",
    "SafeStarts",
    "TubeController",
    "TubeDesign",
    "TubeNotFound",
    "TubeStep",
    "design_tube",
    "error_tube",
    "model_error",
]

SOURCE = "farjadnia2024robust"
SOURCES = (
    Citation(SOURCE, "eqs. (6)-(12), Prop. 1, Alg. 1, Thm. 1; Lemma 2 replaced, see R-0397"),
    Citation("alanwar2023datadriven", "Lemma 1, Alg. 2"),
)
#: room left in every condition of a plan, relative to the size of the limits: more than the
#: solver's error, so that the proof needs no allowance for rounding
ROOM = 1e-6


class TubeNotFound(CertificateNotProven):
    """No tube fits: the message says which step failed. A better excited or longer experiment, a
    smaller set of states and inputs, or another gain can help."""


# ------------------------------------------------------------------------------- the error set


@dataclass(frozen=True, eq=False)
class ErrorModel(LinearSystem):
    """The nominal model with the error :math:`\\varphi` as its disturbance. For every state in
    ``state_space`` and input in ``input_space`` the next state of the real system is one of its
    next states; ``guarantee`` says on what this rests."""

    guarantee: Any = None

    @property
    def errors(self) -> Box:
        """The box of errors :math:`\\mathcal{Z}_\\varphi`."""
        return self.disturbance.support


def _vertices(box: Box) -> np.ndarray:
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    if not np.all(np.isfinite(np.r_[lo, hi])):
        raise ValueError("the states and inputs need finite limits: the error grows with them")
    return np.array(list(itertools.product(*({a, b} for a, b in zip(lo, hi)))), float)


def model_error(models, W, X: Box, U: Box, nominal=None) -> ErrorModel:
    """The nominal model with a box around all errors :math:`(M - \\bar M) z + w`, for :math:`M` in
    ``models``, :math:`z = (x, u) \\in X \\times U` and :math:`w \\in W` (R-0397).

    For a fixed direction the largest error over the models and :math:`w` is a convex function of
    :math:`z`, so it is largest at a corner of :math:`X \\times U`; there the bounds of
    ``alanwar2023datadriven`` are used. ``nominal``: a matrix :math:`[\\bar A\\ \\bar B]`, default
    the centre of ``models``. Any matrix is allowed; the error set pays for a bad one."""
    if not isinstance(models, MatrixZonotope | ConstrainedMatrixZonotope):
        raise TypeError("models must be a (constrained) matrix zonotope")
    n, nz = models.shape
    if X.dim != n or X.dim + U.dim != nz:
        raise ValueError(f"the models take {nz} states and inputs and give {n} states")
    M = np.array(models.center if nominal is None else nominal, float)
    if M.shape != (n, nz):
        raise ValueError(f"nominal must have shape {(n, nz)}")
    W = noise_zonotope(W, n)
    Z = np.array([np.r_[x, u] for x in _vertices(X) for u in _vertices(U)])
    if isinstance(models, MatrixZonotope):
        oracle = MatrixZonotopeOracle(models, W)
    else:
        oracle = ConstrainedMatrixZonotopeOracle(
            models, W, np.r_[X.lo, U.lo], np.r_[X.hi, U.hi], nodes=2
        )
    lo, hi = oracle.box_image(Z[:, :n], Z[:, :n], Z[:, n:])
    at = Z @ M.T
    size = np.abs(Z) @ np.maximum(np.abs(M), np.abs(models.center)).T
    more = 1e-13 * (nz + 4) * np.max(size, axis=0)
    guarantee = Guarantee(
        ModelContainment(),
        assumptions=(oracle.assumption(),),
        sources=SOURCES,
        results=("R-0397",),
        note="one nominal linear model with a box of errors, for the states and inputs within "
        "the given limits",
    )
    return ErrorModel(
        M[:, :n], M[:, n:], X, U, E=np.eye(n),
        disturbance=Box(np.min(lo - at, axis=0) - more, np.max(hi - at, axis=0) + more),
        name="nominal model with an error", guarantee=guarantee,
    )  # fmt: skip


# ------------------------------------------------------------------------------------ the tube


def error_tube(A_K, errors: Box, share: float = 0.1, max_terms: int = 200) -> Zonotope:
    """A set :math:`\\mathcal{S}` with :math:`A_K \\mathcal{S} + \\mathcal{Z}_\\varphi \\subseteq
    \\mathcal{S}` for the box ``errors``.

    With :math:`c` and :math:`Z_0` the centre and the centred box, the set is
    :math:`(I - A_K)^{-1} c + (1 - \\theta)^{-1} \\sum_{i < \\kappa} A_K^i Z_0`, where
    :math:`A_K^\\kappa Z_0 \\subseteq \\theta Z_0` (`farjadnia2024robust`, Prop. 1, after Raković;
    the centre is moved so that the box need not contain 0 [elementary]). :math:`\\kappa` is the
    first number with :math:`\\theta \\le` ``share``: a smaller one gives a tighter tube with more
    generators. The set is enlarged by a millionth, so that the inclusion holds with room."""
    A = np.atleast_2d(np.asarray(A_K, float))
    n = len(A)
    if not np.max(np.abs(np.linalg.eigvals(A))) < 1:
        raise TubeNotFound("the gain does not stabilise the nominal model")
    c, r = (errors.lo + errors.hi) / 2, (errors.hi - errors.lo) / 2
    r = np.maximum(r, 1e-9 * max(1e-9, float(np.max(np.abs(np.r_[c, r])))))
    power, terms = np.eye(n), []
    for _ in range(max_terms):
        terms.append(power * r)
        power = power @ A
        theta = float(np.max(np.abs(power) @ r / r))
        if theta <= share:
            G = np.hstack(terms) * (1 + 1e-6) / (1 - theta)
            if n == 1:
                G = np.abs(G).sum(keepdims=True)
            return Zonotope(np.linalg.solve(np.eye(n) - A, c), G)
    raise TubeNotFound(f"the error dies out too slowly: {max_terms} steps leave {theta:.3g} of it")


def _tube_rows(A_K, errors: Box, tube: Zonotope, P, max_rounds: int = 1000) -> tuple:
    """``(polytope, corners)``: the tube with rows. For one and two states it is the zonotope.

    For more states the zonotope has too many faces. Then it is the smallest polytope with the
    :math:`3^n - 1` normals :math:`L v`, :math:`v \\in \\{-1, 0, 1\\}^n`, :math:`P = L L^\\top`,
    that the error can't leave, found by growing the sides until the set takes its own errors
    [elementary]."""
    from scipy.spatial import HalfspaceIntersection, QhullError

    n, c = len(A_K), tube.center
    G = tube.generators
    if n == 1:
        r = np.abs(G).sum()
        return Polytope([[1.0], [-1.0]], [c[0] + r, r - c[0]]), np.array([c - r, c + r])
    if n == 2:  # the generators, sorted by angle, are the edges of one half
        G = G[:, np.max(np.abs(G), axis=0) > 0]
        G = G * np.where((G[1] < 0) | ((G[1] == 0) & (G[0] < 0)), -1.0, 1.0)
        G = G[:, np.argsort(np.arctan2(G[1], G[0]))]
        half = 2 * np.cumsum(G, axis=1).T - G.sum(axis=1)
        H = np.c_[G[1], -G[0]] / np.linalg.norm(G, axis=0)[:, None]
        H = np.vstack([H, -H])
        return Polytope(H, np.abs(H @ G).sum(axis=1) + H @ c), np.vstack([half, -half]) + c
    V = np.array([v for v in itertools.product((-1.0, 0.0, 1.0), repeat=n) if any(v)])
    H = V @ np.linalg.cholesky(P).T
    H /= np.linalg.norm(H, axis=1)[:, None]
    push = np.abs(H) @ ((errors.hi - errors.lo) / 2)
    k = push
    for _ in range(max_rounds):
        try:
            corners = HalfspaceIntersection(np.c_[H, -k], np.zeros(n)).intersections
        except QhullError as exc:  # pragma: no cover - 0 is inside
            raise TubeNotFound(f"the corners of the tube were not found: {exc}") from exc
        new = np.max(corners @ (H @ A_K).T, axis=0) + push
        if np.all(new <= k * (1 + 1e-9)):
            k, corners = k * (1 + 1e-5), corners * (1 + 1e-5)
            return Polytope(H, k + H @ c), corners + c
        k = np.maximum(k, new)
        if not np.max(k / push) < 1e6:
            break
    raise TubeNotFound(f"no tube with {len(H)} faces was found; another gain or P can help")


def _spread(corners, D) -> np.ndarray:
    """The largest value over the ``corners``, per row of ``D``."""
    return np.max(corners @ np.atleast_2d(D).T, axis=0)


def _box_rows(S: Box) -> tuple:
    one = np.eye(S.dim)
    return np.vstack([one, -one]), np.r_[S.hi, -np.asarray(S.lo, float)]


def _largest_end(A_K, drift, errors: Box, H, k, room, max_rounds: int = 200) -> Polytope:
    """The largest set in :math:`\\{H x \\le k\\}` that :math:`x^+ = A_K x + d + \\varphi` never
    leaves, less a little room per step (Kolmanovsky and Gilbert's recursion: the rows
    :math:`H A_K^i`, until the next ones follow from those there are)."""
    from scipy.optimize import linprog

    c, r = (errors.lo + errors.hi) / 2 + drift, (errors.hi - errors.lo) / 2
    rows, sides = [H], [np.array(k, float)]
    for _ in range(max_rounds):
        D = rows[-1] @ A_K
        s = sides[-1] - rows[-1] @ c - np.abs(rows[-1]) @ r - room
        allH, allk = np.vstack(rows), np.concatenate(sides)
        follows = []
        for d, b in zip(D, s):
            top = linprog(-d, allH, allk, bounds=(None, None), method="highs")
            if top.status == 2:
                raise TubeNotFound("no set around the set-point is kept within the limits")
            follows.append(top.status == 0 and -top.fun <= b + 0.5 * np.min(room))
        if all(follows):
            return Polytope(allH, allk).minimal()
        rows.append(D)
        sides.append(s)
    raise TubeNotFound(f"the end set was not found in {max_rounds} rounds")


# ---------------------------------------------------------------------------------- the design


def _exact_decrease(A, B, K, P, Q, R) -> Fraction:
    """The largest ``q`` of a short list with :math:`Q \\succeq q P`, after a proof in whole numbers
    that :math:`P \\succ 0` and :math:`A_K^\\top P A_K - P + Q + K^\\top R K \\preceq 0`."""
    A, B, K, P, Q, R = (Dyadic.of(M) for M in (A, B, K, P, Q, R))
    F = A + B @ K
    less = combine([(1, P), (-1, F.T @ P @ F), (-1, Q), (-1, K.T @ R @ K)])[0]
    if not (is_definite(P.ints) and is_psd(less)):
        raise TubeNotFound("P does not prove that the nominal model settles with the gain K")
    guess = float(np.min(np.linalg.eigvals(np.linalg.solve(P.floats(), Q.floats())).real))
    for part in (1 - 1e-9, 0.999, 0.9, 0.5):
        q = Fraction(guess * part)
        if q > 0 and is_psd(combine([(1, Q), (-q, P)])[0]):
            return q
    raise TubeNotFound("Q must be positive definite")


@dataclass(frozen=True, eq=False)
class TubeDesign:
    """What :func:`design_tube` computes before the run.

    ``system``: the :class:`ErrorModel`; ``K``, ``P``: gain and weight of the last state; ``Q``,
    ``R``: weights of the cost; ``x_s``, ``u_s``: the set-point, at rest under the nominal model;
    ``tube``: :math:`\\mathcal{S}`, a zonotope; ``tube_rows``, ``corners``: the polytope that is
    used, the same set for one and two states and a little larger for more; ``alpha``: a plan ends
    where :math:`\\|\\bar x - x_s\\|_P^2 \\le \\alpha`; ``q``: :math:`Q \\succeq q P`, so near the
    set-point the squared distance falls by the factor :math:`1 - q` in every step; ``end``: the
    certificate of the set where :math:`u = u_s + K (x - x_s)` is safe for ever."""

    system: ErrorModel
    K: np.ndarray
    P: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    x_s: np.ndarray
    u_s: np.ndarray
    tube: Zonotope
    tube_rows: Polytope
    corners: np.ndarray
    alpha: float
    q: float
    end: Certificate
    steps: int

    @property
    def safe(self) -> Box:
        """The limits of the state."""
        return self.system.state_space

    @cached_property
    def nominal_limits(self) -> tuple:
        """``(X, U)`` for the nominal state and input: the limits without the tube, with a little
        room (eqs. (12c), (12d))."""
        out = []
        for S, L in ((self.safe, np.eye(len(self.K.T))), (self.system.input_space, self.K)):
            room = ROOM * np.maximum(1.0, np.maximum(np.abs(S.lo), np.abs(S.hi)))
            low, high = -_spread(self.corners, -L), _spread(self.corners, L)
            out.append((S.lo - low + room, S.hi - high - room))
        return tuple(out)

    def set_at(self, x) -> Polytope:
        """The tube around the nominal state ``x``."""
        H, k = self.tube_rows.H, self.tube_rows.k
        return Polytope(H, k + H @ x)

    def rule(self, x, u) -> AffineFeedback:
        """:math:`u + K (\\cdot - x)`."""
        return AffineFeedback(self.K, u - self.K @ x)

    def stage_cost(self, x, u) -> float:
        """:math:`\\|x - x_s\\|_Q^2 + \\|u - u_s\\|_R^2`."""
        a, b = x - self.x_s, u - self.u_s
        return float(a @ self.Q @ a + b @ self.R @ b)

    def distance(self, x) -> float:
        """:math:`\\|x - x_s\\|_P^2`."""
        a = x - self.x_s
        return float(a @ self.P @ a)

    def follow(self, x, inputs) -> np.ndarray:
        """The nominal states from ``x``."""
        out = [np.asarray(x, float)]
        for u in inputs:
            out.append(self.system.A @ out[-1] + self.system.B @ u)
        return np.array(out)

    def set_plan(self, states, inputs) -> SetPlan:
        """The nominal plan as a chain of sets with input rules, for
        :func:`~ddma.core.check_plan`. The first set is cut to the limits of the state, so a run
        may start on a limit; the tube around the first nominal state may stick out."""
        sets = [self.set_at(x) for x in states]
        sets[0] = sets[0].intersection(Polytope.from_box(self.safe))
        return SetPlan(sets, [self.rule(x, u) for x, u in zip(states, inputs)])

    @cached_property
    def _problem(self) -> dict:
        try:
            import cvxpy as cp
        except ImportError as exc:  # pragma: no cover
            raise ImportError("planning needs CVXPY: pip install 'ddma[sdp]'") from exc
        n, m, N = self.system.n_x, self.system.n_u, self.steps
        x, u, first = cp.Variable((N + 1, n)), cp.Variable((N, m)), cp.Parameter(n)
        (x_lo, x_hi), (u_lo, u_hi) = self.nominal_limits
        half = [np.linalg.cholesky(M).T for M in (self.Q, self.R, self.P)]
        dx, du = x - self.x_s[None], u - self.u_s[None]
        last = cp.sum_squares(half[2] @ dx[N])
        H, k = self.tube_rows.H, self.tube_rows.k
        room = ROOM * np.maximum(1.0, np.abs(k) + np.abs(H) @ np.max(np.abs([x_lo, x_hi]), axis=0))
        # for N = 1 the lists x[1:N] are empty
        limits = [x[1:] == x[:-1] @ self.system.A.T + u @ self.system.B.T, x[1:N] >= x_lo[None],
                  x[1:N] <= x_hi[None], u >= u_lo[None], u <= u_hi[None],
                  last <= self.alpha * (1 - 1e-6)]  # fmt: skip
        near = [H @ (first - x[0]) <= k - np.minimum(room, 0.5 * np.abs(k))]
        cost = cp.sum_squares(dx[:N] @ half[0].T) + cp.sum_squares(du @ half[1].T) + last
        way, inside = cp.Parameter(n), [x[0] >= x_lo, x[0] <= x_hi]
        return {
            "x": x, "u": u, "first": first, "way": way,
            "plan": cp.Problem(cp.Minimize(cost), limits + near),
            "far": cp.Problem(cp.Maximize(way @ x[0]), limits + inside),
        }  # fmt: skip

    def _solve(self, name: str) -> tuple | None:
        p = self._problem
        p[name].solve(solver="CLARABEL")
        if p[name].status not in ("optimal", "optimal_inaccurate"):
            return None
        inputs = np.array(p["u"].value, float)
        return self.follow(p["x"].value[0], inputs), inputs

    def plan(self, x) -> tuple | None:
        """``(states, inputs)`` of the cheapest nominal plan from the measured state ``x`` (problem
        (12) of the paper with a quadratic cost), or None. The proposal of a solver, not yet
        proven."""
        self._problem["first"].value = np.asarray(x, float).reshape(self.system.n_x)
        return self._solve("plan")

    def cost(self, states, inputs) -> float:
        """The cost of a nominal plan."""
        return math.fsum(self.stage_cost(x, u) for x, u in zip(states, inputs)) + self.distance(
            states[-1]
        )

    def starts(self, directions: int = 16) -> SafeStarts:
        """A polytope of states that can be kept in the limits for ever; see :class:`SafeStarts`."""
        return SafeStarts.of(self, directions)


def design_tube(
    data, W, X: Box, U: Box, *, Q=None, R=None, K=None, P=None, u_s=None, x_s=None, steps: int = 10,
    nominal=None, models=None, share: float = 0.1, inputs=None, successors=None,
) -> TubeDesign:  # fmt: skip
    """Compute the tube, the gain and the end set from measurements.

    ``data``, ``W``: as in
    :func:`~ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`; or give
    ``models`` directly (then ``data`` may be None). ``X``, ``U``: boxes in which the state and the
    input must stay. ``Q``, ``R``: weights of the cost (default identities). ``K``: default the
    linear quadratic regulator of the nominal model. ``P``: default from the Lyapunov equation of
    :math:`A_K`; a given one must meet Assumption 5(iii) of the paper, which is checked. ``x_s``,
    ``u_s``: the wanted set-point and its input (default: the rest point with the most room). The
    unknown system need not rest there exactly, but the nominal model must: the pair is moved to
    the nearest rest point. ``steps``: length of a plan. ``share``: see :func:`error_tube`.

    Raises :class:`TubeNotFound` when the tube does not fit."""
    if models is None:
        models = consistent_models_constrained(data, W, inputs, successors)
    system = model_error(models, W, X, U, nominal)
    n, m = system.n_x, system.n_u
    if steps < 1:
        raise ValueError("a plan needs at least one step")
    Q, R = (np.eye(d) if M is None else np.array(np.atleast_2d(M), float)
            for M, d in ((Q, n), (R, m)))  # fmt: skip
    if not (np.array_equal(Q, Q.T) and np.array_equal(R, R.T)):
        raise ValueError("Q and R must be symmetric")
    A, B = system.A, system.B
    if K is None:
        from scipy.linalg import solve_discrete_are

        try:
            S = solve_discrete_are(A, B, Q, R)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise TubeNotFound(f"no regulator for the nominal model: {exc}") from exc
        K = -np.linalg.solve(R + B.T @ S @ B, B.T @ S @ A)
    K = np.array(np.atleast_2d(K), float)
    if K.shape != (m, n):
        raise ValueError(f"K must have shape {(m, n)}")
    A_K = A + B @ K
    tube = error_tube(A_K, system.errors, share)
    if P is None:
        from scipy.linalg import solve_discrete_lyapunov

        P = solve_discrete_lyapunov(A_K.T, (Q + K.T @ R @ K) * (1 + 1e-6))
        P = (P + P.T) / 2
    P = np.array(np.atleast_2d(P), float)
    if P.shape != (n, n) or not np.array_equal(P, P.T):
        raise ValueError(f"P must be symmetric of shape {(n, n)}")
    q = _exact_decrease(A, B, K, P, Q, R)

    shape, corners = _tube_rows(A_K, system.errors, tube, P)
    design = TubeDesign(
        system,
        K,
        P,
        Q,
        R,
        x_s,
        u_s,
        tube,
        shape,
        corners,
        0.0,
        float(q) * (1 - 1e-12),
        None,
        int(steps),
    )
    (x_lo, x_hi), (u_lo, u_hi) = design.nominal_limits
    x_s, u_s = _rest_point(A, B, np.r_[x_lo, u_lo], np.r_[x_hi, u_hi], x_s, u_s)
    inv = np.linalg.inv(P)
    room = np.r_[x_hi - x_s, x_s - x_lo, u_hi - u_s, u_s - u_lo]
    if np.min(np.r_[x_hi - x_lo, u_hi - u_lo]) <= 0 or np.min(room) <= 0:
        r, r_u = (np.round((_spread(corners, L) + _spread(corners, -L)) / 2, 4).tolist()
                  for L in (np.eye(n), K))  # fmt: skip
        raise TubeNotFound(
            f"the tube has the half-widths {r} in the state and {r_u} in the input; the limits "
            "leave no room for it around the set-point"
        )
    of_x, of_u = np.diag(inv), np.diag(K @ inv @ K.T)
    reach = np.r_[of_x, of_x, of_u, of_u]
    alpha = 0.99 * float(np.min(room**2 / np.maximum(reach, 1e-300)))
    end = _safe_end(system, K, x_s, u_s, tube)
    _end_covers(end, P, alpha, x_s, corners)
    return TubeDesign(
        system, K, P, Q, R, x_s, u_s, tube, shape, corners, alpha, design.q, end, int(steps)
    )  # fmt: skip


def _rest_point(A, B, lo, hi, x_s, u_s) -> tuple:
    """The rest point of the nominal model nearest to the wanted one; without a wish the one with
    the most room to the limits ``lo``, ``hi`` of state and input, relative to their sizes."""
    from scipy.optimize import linprog

    n, m = B.shape
    L = np.hstack([A - np.eye(n), B])
    middle = (lo + hi) / 2
    if x_s is None and u_s is None:
        size = np.maximum(hi - lo, 1e-300)  # the caller refuses an empty box
        one = np.eye(n + m)
        rows = np.vstack([np.c_[one, size], np.c_[-one, size]])
        found = linprog(
            np.r_[np.zeros(n + m), -1.0], rows, np.r_[hi, -lo], np.c_[L, np.zeros(n)], np.zeros(n),
            bounds=[(None, None)] * (n + m) + [(None, 1.0)], method="highs",
        )  # fmt: skip
        want = found.x[:-1] if found.status == 0 else middle
    else:
        want = np.r_[
            middle[:n] if x_s is None else np.asarray(x_s, float).reshape(n),
            middle[n:] if u_s is None else np.asarray(u_s, float).reshape(m),
        ]
        if u_s is None:  # the state counts, the input follows
            want[n:] = np.linalg.lstsq(B, -(A - np.eye(n)) @ want[:n], rcond=None)[0]
    z = want - np.linalg.pinv(L) @ (L @ want)
    return z[:n], z[n:]


def _safe_end(system: ErrorModel, K, x_s, u_s, tube: Zonotope) -> Certificate:
    """The certificate of the largest set in which :math:`u_s + K (x - x_s)` is safe for ever."""
    X, U = system.state_space, system.input_space
    k0 = u_s - K @ x_s
    (Hx, kx), (Hu, ku) = _box_rows(X), _box_rows(U)
    H, k = np.vstack([Hx, Hu @ K]), np.r_[kx, ku - Hu @ k0]
    size = np.linalg.norm(H, axis=1)
    H, k = H[size > 0] / size[size > 0, None], k[size > 0] / size[size > 0]
    k = k - 1e-9 * np.maximum(1.0, np.abs(k))
    errors = system.errors
    room = 1e-7 * np.abs(H) @ ((errors.hi - errors.lo) / 2)
    E = _largest_end(system.A + system.B @ K, system.B @ k0, errors, H, k, room)
    middle = x_s + tube.center
    sides = E.k - E.H @ middle
    if np.min(sides) <= 0:
        raise TubeNotFound("the set-point is not inside the end set")
    V = MaxAffine(E.H / sides[:, None], -(E.H @ middle) / sides)
    try:
        return check_certificate(system, V, barrier_decrease(1.0), AffineFeedback(K, k0))
    except CertificateNotProven as exc:
        raise TubeNotFound(f"the end set was not proven: {exc}") from exc


def _end_covers(end: Certificate, P, alpha: float, x_s, corners) -> None:
    """Every state near a nominal state with :math:`\\|\\bar x - x_s\\|_P^2 \\le \\alpha` lies in
    the end set, with room for rounding."""
    V = end.problem.V
    reach = np.sqrt(alpha * np.einsum("ij,ji->i", V.A, np.linalg.solve(P, V.A.T)))
    top = V.A @ x_s + V.b + reach + _spread(corners, V.A)
    if not np.max(top) <= 1 - 1e-9:
        raise TubeNotFound("the end of a plan does not fit into the end set")


# -------------------------------------------------------------------------------------- the run


@dataclass(frozen=True, eq=False)
class TubeStep:
    """One step of a :class:`TubeController`. ``input``: what to apply; ``source``: ``"new"``,
    ``"old"`` or ``"end"`` as in :class:`~ddma.core.PlanningStep`; ``nominal``: the nominal state,
    the state lies in the tube around it; ``cost``: what the nominal plan still costs (None at
    the end); ``why``: why there is no new plan."""

    input: np.ndarray
    source: str
    nominal: np.ndarray
    cost: float | None
    why: str = ""


class TubeController:
    """Plan again at every step inside the tube (Alg. 1 of the paper), with a proof for every plan.

    A new plan is used only if :func:`~ddma.core.check_plan` proves it and it costs no more than the
    rest of the old one. Without one the old plan goes on. When the nominal state is near the
    set-point, :math:`u = u_s + K (x - x_s)` takes over for good. Call :meth:`step` or :meth:`act`
    once per step of the system, and :meth:`reset` before a new run."""

    def __init__(self, design: TubeDesign):
        self.design = design
        self._inner = PlanningController(design.system, self._propose, design.end)
        self.reset()

    def reset(self) -> None:
        """Start a new run."""
        self._inner.reset()
        self._states = self._inputs = self._new = None
        self._k, self._at_end, self._time, self._delayed = 0, False, 0, False

    def _rest(self) -> tuple | None:
        """The rest of the plan in use."""
        if self._states is None:
            return None
        return self._states[self._k :], self._inputs[self._k :]

    def _propose(self, x):
        d, rest = self.design, self._rest()
        self._new = None
        if self._at_end:
            raise ValueError("near the set-point there is nothing left to plan")
        if rest is not None and d.distance(rest[0][0]) <= d.alpha:
            new = rest[0][:1], rest[1][:0]  # no more planning: the end rule from here on
        else:
            new = d.plan(x)
            if new is None:
                return None
            if d.distance(new[0][0]) <= d.alpha:
                new = new[0][:1], new[1][:0]
            elif d.distance(new[0][-1]) > d.alpha:
                raise ValueError("the plan ends too far from the set-point")
            if rest is not None and d.cost(*new) > d.cost(*rest):
                raise ValueError("the new plan costs more than the rest of the old one")
        self._new = new
        return d.set_plan(*new)

    def step(self, x) -> TubeStep:
        """The input for the measured state ``x``. Raises :class:`~ddma.core.NoSafePlan` when no
        plan is found at the first step, or the state left the tube, which correct assumptions
        exclude."""
        d = self.design
        out = self._inner.step(x)
        if out.source == "new":
            self._states, self._inputs, self._k = *self._new, 0
            self._at_end = len(self._inputs) == 0
        elif self._new is not None and len(self._new[1]) == 0 and self._k > 0:
            # the end rule was due; design_tube leaves room so that it is taken
            self._delayed = True
        nominal = self._states[self._k]
        cost = None if self._at_end else d.cost(*self._rest())
        if self._at_end:
            u = d.u_s + d.K @ (nominal - d.x_s)
            self._states = np.array([d.system.A @ nominal + d.system.B @ u])
        else:
            self._k += 1
        self._time += 1
        source = "end" if self._at_end else out.source
        return TubeStep(out.input, source, nominal, cost, "" if self._at_end else out.why)

    def act(self, x) -> np.ndarray:
        """The input for the state ``x`` (:meth:`step`)."""
        return self.step(x).input

    @property
    def guarantee(self) -> Guarantee:
        """Safe for ever from every state for which the first plan is found."""
        return self._inner.guarantee

    def settles(self, radius: float) -> Guarantee:
        """When the present run is near the set-point for good (R-0398): from the returned number of
        steps on, counted from the first step of the run,
        :math:`x \\in x_s + \\mathcal{S} + \\{d : \\|d\\|_P \\le` ``radius`` :math:`\\}`.

        With the cost :math:`J` that the plan in use still has: as long as
        :math:`\\|\\bar x - x_s\\|_P^2 > \\alpha`, a step costs more than :math:`q \\alpha`, and all
        coming steps together at most :math:`J`. After that the squared distance falls by the factor
        :math:`1 - q` per step. The number is a rough bound at first and gets better as the run goes
        on, because it uses what has happened so far."""
        if self._states is None:
            raise ValueError("take the first step of the run before")
        if self._delayed:
            raise CertificateNotProven("the end rule was not taken when it was due")
        if not radius > 0:
            raise ValueError("radius must be positive")
        d = self.design
        level = float(radius) ** 2
        if self._at_end:
            away, start = 0, d.distance(self._states[0])
        else:
            away, start = math.floor(d.cost(*self._rest()) * (1 + 1e-9) / (d.q * d.alpha)), d.alpha
        near = 0
        if start > level:  # q <= 1, and 1 only if one step is enough
            near = math.ceil(math.log(level / start) / math.log1p(-d.q)) if d.q < 1 else 1
        return Guarantee(
            SettlesIn(self._time + away + near, level),
            sources=(Citation(SOURCE, "Thm. 1(iii), for its quadratic cost"),),
            results=("R-0398",),
            depends_on=(self.guarantee,),
            note="the distance of the state to the tube around the set-point, in the norm of P; "
            "rounding in the cost is not counted",
        )


# ------------------------------------------------------------------------------- safe starts


@dataclass(frozen=True, eq=False)
class SafeStarts:
    """A polytope of states that can be kept in the limits for ever (R-0398, item 4).

    It is the convex hull of the end set and of the tubes around the states of some nominal plans.
    For a mixture of such states the same mixture of their inputs works, because the system is
    linear (vertex control). This is checked at every corner: with its input, every next state lies
    in the hull.
    ``vertices`` and ``inputs``: the corners and an input for each; ``hull``: the rows."""

    design: TubeDesign
    vertices: np.ndarray
    inputs: np.ndarray
    hull: Polytope
    guarantee: Guarantee

    @classmethod
    def of(cls, design: TubeDesign, directions: int = 16) -> SafeStarts:
        """From the plans that start farthest in some ``directions``. Needs at least two states."""
        from scipy.spatial import ConvexHull

        d, n = design, design.system.n_x
        if n < 2:
            raise ValueError("a hull needs at least two states")
        if n == 2:
            t = 2 * np.pi * np.arange(directions) / directions
            ways = np.c_[np.cos(t), np.sin(t)]
        else:
            ways = np.random.default_rng(0).normal(size=(directions, n))
            ways = np.vstack([np.eye(n), -np.eye(n), ways])
        X, U = d.safe, d.system.input_space
        size = (X.hi - X.lo) / 2
        end = np.asarray(d.end.problem.V.sublevel(1.0).vertices(), float)
        points, inputs = [end], [np.asarray(d.end.problem.controller.answer(end), float)]
        for way in ways:
            d._problem["way"].value = way / size
            found = d._solve("far")
            if found is None or d.distance(found[0][-1]) > d.alpha:
                continue
            states, u = found
            u = np.vstack([u, d.u_s + d.K @ (states[-1] - d.x_s)])
            points += [x + d.corners for x in states]
            inputs += [v + d.corners @ d.K.T for v in u]
        points, inputs = np.vstack(points), np.vstack(inputs)
        found = ConvexHull(points / size)
        points, inputs = points[found.vertices], inputs[found.vertices]
        H, k = found.equations[:, :-1] / size, -found.equations[:, -1]
        # the corner condition, with room for the rounding of all numbers in it
        errors, A, B = d.system.errors, d.system.A, d.system.B
        push = np.maximum(H * errors.lo, H * errors.hi).sum(axis=1)
        top = (points @ A.T + inputs @ B.T) @ H.T + push
        numbers = np.abs(points) @ np.abs(A).T + np.abs(inputs) @ np.abs(B).T
        room = 1e-13 * (n + B.shape[1] + 4) * (1 + np.max(numbers @ np.abs(H).T))
        kept = np.all(top <= k - 2 * room)  # the set {H x <= k - room} is kept, with room for top
        kept &= np.all((points >= X.lo) & (points <= X.hi))
        if not (kept and np.all((inputs >= U.lo) & (inputs <= U.hi))):
            raise TubeNotFound("the hull of the plans was not proven to be kept")
        guarantee = Guarantee(
            SpecificationSatisfied("safety"),
            sources=SOURCES,
            results=("R-0398",),
            depends_on=(d.system.guarantee,),
            time_scope=time_scope(d.system),
            note="from every state of the hull, checked at its corners in floating-point numbers "
            "with room for rounding",
        )
        return cls(d, points, inputs, Polytope(H, k - room), guarantee)

    def contains(self, x):
        """Whether the state is in the hull (one state, or a boolean per row)."""
        x = np.asarray(x, float)
        inside = np.all(np.atleast_2d(x) @ self.hull.H.T <= self.hull.k, axis=1)
        return bool(inside[0]) if x.ndim == 1 else inside

    @cached_property
    def _parts(self) -> tuple:
        """A point in the middle, its input, and the simplices between it and the faces."""
        from scipy.spatial import ConvexHull

        size = (self.design.safe.hi - self.design.safe.lo) / 2
        faces = ConvexHull(self.vertices / size).simplices
        x0, u0 = self.vertices.mean(axis=0), self.inputs.mean(axis=0)
        edges = np.swapaxes(self.vertices[faces] - x0, 1, 2)
        solid = np.linalg.cond(edges / size[:, None]) < 1e10
        gains = np.swapaxes(self.inputs[faces] - u0, 1, 2)
        return x0, u0, np.linalg.inv(edges[solid]), gains[solid]

    def answer(self, x) -> np.ndarray:
        """An input at ``x`` (or one per row) that keeps the state in the hull: ``x`` is a mixture
        of the middle and the corners of one face, and the input is the same mixture of their
        inputs (Gutman and Cwikel's vertex control)."""
        x = np.asarray(x, float)
        rows = np.atleast_2d(x)
        if not np.all(self.contains(rows)):
            raise ValueError("the state is not in the set")
        x0, u0, inverse, gains = self._parts
        weights = np.einsum("fij,rj->rfi", inverse, rows - x0)
        face = np.argmax(np.min(weights, axis=2), axis=1)
        weights = weights[np.arange(len(rows)), face]
        if np.min(weights, initial=0.0) < -1e-9:  # pragma: no cover - the faces cover the hull
            raise ValueError("no face of the hull was found for the state")
        U = self.design.system.input_space
        u = np.clip(u0 + np.einsum("rij,rj->ri", gains[face], weights), U.lo, U.hi)
        return u[0] if x.ndim == 1 else u
