"""Control of a linear system with Gaussian noise through a smaller random model (Haesaert,
Soudjani and Abate 2017, roadmap M4.5; theory page ``R-0100``).

A concrete system and a smaller one, driven by the same noise :math:`w \\sim N(0, I)`,

.. math::

   x^+ = A x + B u + G w,\\ y = C x, \\qquad
   x_a^+ = A_a x_a + B_a u_a + G_a w,\\ y_a = C_a x_a,

(source notation: :math:`B_w, x_s, u_s, B_{wi}` for :math:`G, x_a, u_a, G_a`), are related by

.. math::

   R = \\{(x_a, x) : (x - P x_a)^\\top M (x - P x_a) \\le \\varepsilon^2\\}, \\qquad
   u = R_u u_a + Q x_a + K (x - P x_a)

(`haesaert2017verification`, Sec. 5.3), with :math:`P A_a = A P + B Q`, :math:`C_a = C P` and
:math:`M \\succeq C^\\top C`. The error :math:`e = x - P x_a` then obeys

.. math:: e^+ = (A + B K) e + (G - P G_a) w + (B R_u - P B_a) u_a \\qquad (5)

and the two stay related for one more step whenever :math:`w^\\top w \\le c_w`. That has the
probability :math:`1 - \\delta` for :math:`c_w` the quantile of a chi-square law. This is the
relation kind ``"stochastic_simulation"`` with precision :math:`(\\varepsilon, \\delta)`.

- :class:`LinearGaussianSystem`: a linear system with its noise matrix;
- :func:`matching_maps`: :math:`P` and :math:`Q`;
- :func:`reduced_relation`: :math:`\\varepsilon` for a given :math:`\\delta` or the other way
  round; finds :math:`M`, :math:`K` and :math:`R_u` when they are not given (needs CVXPY);
- :func:`decoupled`: the smaller model in coordinates in which its noise is independent and its
  output is one coordinate, so that a grid model of it can be built.

With ``design.as_abstraction()`` and a grid model of the smaller system,
:func:`ddma.core.probability_bounds` gives bounds for the concrete system and a controller that
remembers :math:`x_a` (:class:`ddma.core.RememberingPolicy`).

**Finding M, K and R_u.** The source alternates between the gains and :math:`M`. ddma solves for
them together: for a fixed multiplier :math:`\\lambda` the conditions are linear in
:math:`M^{-1}, K M^{-1}, R_u` and the other multipliers (``R-0100``, item 4), and a line search over
:math:`\\lambda` remains. Whatever produced the matrices, :math:`\\varepsilon` is computed again
from them by eigenvalues. Rounding is not certified.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import LinearSystem
from ..core.system.stochastic import StochasticSystem
from .hierarchical_control import LinearInterface, matching_residuals

__all__ = [
    "LinearGaussianSystem",
    "ReducedRelation",
    "SharedNoiseWitness",
    "decoupled",
    "gaussian_norm_tail",
    "matching_maps",
    "reduced_relation",
]

SOURCE = "haesaert2017verification"
_RESULT = "R-0100"
#: relative tolerance of the matching equations
MATCH_TOL = 1e-9
#: relative tolerance of membership in the relation
MEMBER_TOL = 1e-9
#: rounding allowed in the distance, relative to the terms that it is the difference of; it
#: decides alone when epsilon is 0
ROUND_TOL = 1e-12
#: singular values below this share of the largest one count as zero
RANK_TOL = 1e-12


def _all_of(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


@dataclass(frozen=True, eq=False)
class LinearGaussianSystem:
    """:math:`x^+ = A x + B u + G w`, :math:`y = C x` with independent :math:`w \\sim N(0, I)`.

    - ``nominal``: the system without noise, a discrete-time :class:`~ddma.core.LinearSystem`
      without disturbance, constant term or feedthrough;
    - ``noise_matrix``: :math:`G` (n_x, n_w); it is kept, as two systems that share :math:`w` can
      only be compared through it. Zero for a model without noise;
    - ``system``: the system record: a :class:`~ddma.core.StochasticSystem`, or ``nominal`` itself
      when :math:`G = 0`."""

    nominal: LinearSystem
    noise_matrix: np.ndarray
    system: Any = field(init=False)

    def __post_init__(self):
        s = self.nominal
        if not isinstance(s, LinearSystem) or not s.is_discrete_time:
            raise TypeError("nominal must be a discrete-time ddma.core.LinearSystem")
        if np.any(s.D) or np.any(s.c) or s.E.shape[1] or s.measurement_noise is not None:
            raise ValueError("nominal: no feedthrough, constant term, disturbance or reading error")
        G = np.array(self.noise_matrix, float)
        if G.ndim != 2 or G.shape[0] != s.n_x or not np.all(np.isfinite(G)):
            raise ValueError(f"noise_matrix must be a finite matrix with {s.n_x} rows")
        if s.output_space is None:
            s = replace(s, output_space=_all_of(s.C.shape[0]))
            object.__setattr__(self, "nominal", s)
        G.setflags(write=False)
        object.__setattr__(self, "noise_matrix", G)
        system = s
        if np.any(G):
            noise = GaussianNoise(std=np.ones(G.shape[1]))
            system = StochasticSystem.from_nominal(s, noise, noise_matrix=G)
        object.__setattr__(self, "system", system)

    @property
    def matrices(self) -> tuple:
        """``(A, B, C, G)``."""
        s = self.nominal
        return s.A, s.B, s.C, self.noise_matrix


def _pair(concrete, abstract) -> None:
    for s in (concrete, abstract):
        if not isinstance(s, LinearGaussianSystem):
            raise TypeError("give two LinearGaussianSystem records")
    if concrete.noise_matrix.shape[1] != abstract.noise_matrix.shape[1]:
        raise ValueError("the two systems must share the noise w: equal numbers of columns of G")
    if concrete.nominal.C.shape[0] != abstract.nominal.C.shape[0]:
        raise ValueError("the two systems must have the same number of outputs")


def _solves(concrete, abstract, P, Q) -> bool:
    A, B, C, _ = concrete.matrices
    F, H, Ca, _ = abstract.matrices
    return max(matching_residuals(A, B, C, F, H, Ca, P, Q).values()) <= MATCH_TOL


def matching_maps(concrete, abstract) -> tuple:
    """``(P, Q)`` with :math:`P A_a = A P + B Q` and :math:`C_a = C P`. When there are several,
    the one with the smallest :math:`\\|G - P G_a\\|_F` (up to a small weight on
    :math:`P, Q`), as in the source, which uses the freedom to reduce the influence of the noise.
    ValueError when there is none: the smaller model then cannot be used with this interface."""
    _pair(concrete, abstract)
    A, B, C, G = concrete.matrices
    F, _, Ca, Ga = abstract.matrices
    n, r, m = A.shape[0], F.shape[0], B.shape[1]
    # unknowns: P and Q row by row
    eq = np.vstack(
        [
            np.hstack([np.kron(np.eye(n), F.T) - np.kron(A, np.eye(r)), -np.kron(B, np.eye(r))]),
            np.hstack([np.kron(C, np.eye(r)), np.zeros((C.shape[0] * r, m * r))]),
        ]
    )
    rhs = np.concatenate([np.zeros(n * r), Ca.ravel()])
    z, _, _, _ = np.linalg.lstsq(eq, rhs, rcond=None)
    _, s, Vt = np.linalg.svd(eq)
    null = Vt[int(np.sum(s > RANK_TOL * s[0])) :].T
    if null.shape[1]:
        cost = np.hstack([np.kron(np.eye(n), Ga.T), np.zeros((G.size, m * r))])
        cost = np.vstack([cost, 1e-6 * np.eye(z.size)])
        goal = np.concatenate([G.ravel(), np.zeros(z.size)])
        z = z + null @ np.linalg.lstsq(cost @ null, goal - cost @ z, rcond=None)[0]
    P, Q = z[: n * r].reshape(n, r), z[n * r :].reshape(m, r)
    if not _solves(concrete, abstract, P, Q):
        raise ValueError("no P, Q with P A_a = A P + B Q and C_a = C P for this smaller model")
    return P, Q


def decoupled(model: LinearGaussianSystem) -> tuple:
    """``(model, T)``: the same system in the coordinates :math:`z = T x_a`, in which the noise
    coordinates are independent and the first coordinates are the outputs. A box of outputs is
    then a box of states, and landing probabilities have a closed form ("a simple state
    transform", `haesaert2017verification`, Sec. 5.3). [elementary: the outputs are kept, their
    regression is subtracted from the other coordinates, and those are rotated.]

    ValueError when the outputs are linearly dependent or their noise is correlated."""
    A, B, C, G = model.matrices
    n, p = A.shape[0], C.shape[0]
    if np.linalg.matrix_rank(C) < p:
        raise ValueError("the outputs are linearly dependent")
    rest = np.linalg.svd(C)[2][p:]
    out, other = C @ G, rest @ G
    cov = out @ out.T
    var = np.diag(cov)
    size = np.sqrt(np.outer(var, var))
    if np.any(np.abs(cov - np.diag(var)) > 1e-12 * size):
        raise ValueError("the noise of the outputs is correlated: no box of outputs is a box of z")
    gain = (other @ out.T) * np.divide(1.0, var, out=np.zeros(p), where=var > 0)
    rest, other = rest - gain @ C, other - gain @ out
    if n > p:
        V = np.linalg.svd(other)[0]
        rest = V.T @ rest
    T = np.vstack([C, rest])
    Ti = np.linalg.inv(T)
    s = model.nominal
    nominal = LinearSystem(
        T @ A @ Ti,
        T @ B,
        _all_of(n),
        s.input_space,
        C=np.eye(p, n),
        output_space=s.output_space,
        time=s.time,
        name=s.name,
        input_names=s.input_names,
    )
    G_z = np.vstack([out, V.T @ other if n > p else other])
    for _ in range(2):  # orthogonal rows up to the last digits: rounding would hide it
        for i in range(1, n):
            for k in range(i):
                if (d := G_z[k] @ G_z[k]) > 0:
                    G_z[i] -= (G_z[i] @ G_z[k] / d) * G_z[k]
    return LinearGaussianSystem(nominal, G_z), T


# ------------------------------------------------------------------ the relation


@dataclass(frozen=True, eq=False)
class SharedNoiseWitness:
    """:math:`R = \\{(x_a, x) : \\|L (x - P x_a)\\| \\le \\varepsilon\\}`, :math:`M = L^\\top L`,
    with the joint law of the two next states that uses one draw of :math:`w` for both
    (a :class:`~ddma.core.CoupledWitness`).

    A controller sees :math:`x^+`, not :math:`w`. Given :math:`G w = r := x^+ - A x - B u` the
    noise is :math:`w = G^+ r + (I - G^+ G) z` with :math:`z \\sim N(0, I)`, so the witness draws
    :math:`z` and computes :math:`x_a^+` (``R-0100``, item 3)."""

    concrete: LinearGaussianSystem
    abstract: LinearGaussianSystem
    P: np.ndarray
    L: np.ndarray
    epsilon: float
    name: str = field(default="shared_noise", init=False)

    def __post_init__(self):
        G = self.concrete.noise_matrix
        U, s, Vt = np.linalg.svd(G, full_matrices=False)
        k = int(np.sum(s > RANK_TOL * max(s.max(initial=0.0), 1e-300)))
        object.__setattr__(self, "_pinv", (Vt[:k].T / s[:k]) @ U[:, :k].T)
        object.__setattr__(self, "_free", np.eye(G.shape[1]) - Vt[:k].T @ Vt[:k])
        object.__setattr__(self, "_first", np.linalg.pinv(self.L @ self.P) @ self.L)

    def distance(self, x_c, x_a):
        """:math:`\\|L (x - P x_a)\\|` (per row)."""
        e = np.asarray(x_c, float) - np.asarray(x_a, float) @ self.P.T
        return np.linalg.norm(e @ self.L.T, axis=-1)

    def contains(self, x_c, x_a) -> bool:
        """True when the two states (every pair of rows) are related."""
        size = np.abs(np.asarray(x_c, float)) @ np.abs(self.L).T
        size = size + np.abs(np.asarray(x_a, float)) @ np.abs(self.L @ self.P).T
        rounding = ROUND_TOL * np.linalg.norm(size, axis=-1)
        return bool(np.all(self.distance(x_c, x_a) <= self.epsilon * (1 + MEMBER_TOL) + rounding))

    def first_abstract_state(self, x_c):
        """The abstract state closest to ``x_c`` in the distance of the relation, or None when
        even that one is not related to it."""
        x_a = np.asarray(x_c, float) @ self._first.T
        return x_a if self.contains(x_c, x_a) else None

    def next_abstract_state(self, rng, x_next, x_c, x_a, u_a, u_c):
        """:math:`A_a x_a + B_a u_a + G_a w` with the noise :math:`w` drawn given the concrete
        step (one point, or rows)."""
        A, B, _, _ = self.concrete.matrices
        F, H, _, Ga = self.abstract.matrices
        x_next, x_c, x_a, u_a, u_c = (np.asarray(v, float) for v in (x_next, x_c, x_a, u_a, u_c))
        r = x_next - x_c @ A.T - u_c @ B.T
        z = rng.standard_normal(r.shape[:-1] + (Ga.shape[1],))
        return x_a @ F.T + u_a @ H.T + (r @ self._pinv.T + z @ self._free.T) @ Ga.T

    def sample_related(self, rng, x_c):
        """A random abstract state related to ``x_c``, half of the time at the edge of the
        relation; None when there is none."""
        x_a = self.first_abstract_state(x_c)
        if x_a is None:
            return None
        e = self.L @ (np.asarray(x_c, float) - self.P @ x_a)
        d = self.L @ self.P @ rng.standard_normal(x_a.size)
        # largest t with |e - t d| <= epsilon; d = L P v
        v = np.linalg.pinv(self.L @ self.P) @ d
        a, b, c = d @ d, e @ d, e @ e - (self.epsilon * (1 - 1e-9)) ** 2
        if a <= 0:
            return x_a
        t = (b + np.sqrt(max(b * b - a * min(c, 0.0), 0.0))) / a
        return x_a + v * t * (1.0 if rng.random() < 0.5 else rng.random())

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness",
            "name": self.name,
            "P": self.P.tolist(),
            "M": (self.L.T @ self.L).tolist(),
            "epsilon": float(self.epsilon),
        }


@dataclass(frozen=True, eq=False)
class ReducedRelation:
    """The relation between ``abstract`` and ``concrete``, checked: from every related pair, for
    every abstract input of the input set of ``abstract``, the next pair is related with
    probability at least :math:`1 - \\delta`.

    ``multipliers``: ``(lambda, a, b)`` of the matrix inequality (``R-0100``, item 4), or None when
    ``delta`` is the exact probability (item 5). ``tail``: ``"ball"`` or ``"exact"``."""

    concrete: LinearGaussianSystem
    abstract: LinearGaussianSystem
    P: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    K: np.ndarray
    M: np.ndarray
    epsilon: float
    delta: float
    multipliers: tuple | None
    tail: str = "ball"

    def as_abstraction(self) -> Abstraction:
        """The :class:`~ddma.core.Abstraction` with relation kind ``"stochastic_simulation"``,
        Euclidean output distance, precision :math:`(\\varepsilon, \\delta)`, and
        :class:`SharedNoiseWitness`."""
        witness = SharedNoiseWitness(
            self.concrete, self.abstract, self.P, _factor(self.M), self.epsilon
        )
        relation = Relation(
            "stochastic_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.epsilon, self.delta),
            witness=witness,
            interface=LinearInterface(self.R, self.Q, self.K, self.P),
        )
        guarantee = Guarantee(
            RelationHolds(relation),
            assumptions=(
                Assumption(
                    "gaussian_noise",
                    "w is N(0, I), independent over time, and enters both models through the "
                    "given matrices",
                ),
                Assumption(
                    "rounding",
                    "the matching equations and the eigenvalues behind epsilon and delta are "
                    "computed in double precision",
                    certified=False,
                ),
            ),
            sources=(Citation(SOURCE, "Def. 9, Sec. 5.3, eq. (5)"),),
            results=(_RESULT,),
            note="the abstract inputs stay in the input set of the abstract system; the inputs "
            "of the concrete system are not limited",
        )
        parameters = {"tail": self.tail, "input_radius": _radius(self.abstract)}
        method = Method(
            "ddma.linear_gaussian_reduction",
            sources=(Citation(SOURCE, "Sec. 5.3"),),
            parameters=parameters,
        )
        return Abstraction(
            self.concrete.system, self.abstract.system, relation, (guarantee,), method
        )


def _radius(abstract) -> float:
    """The largest Euclidean norm of an abstract input."""
    U = abstract.nominal.input_space
    if not isinstance(U, Box):
        raise TypeError("the input set of the smaller model must be a Box")
    return float(np.linalg.norm(np.maximum(np.abs(U.lo), np.abs(U.hi))))


def _factor(M) -> np.ndarray:
    """``L`` with full row rank and :math:`L^\\top L = M`."""
    w, V = np.linalg.eigh(0.5 * (M + M.T))
    keep = w > 1e-14 * w[-1]
    return np.sqrt(w[keep])[:, None] * V[:, keep].T


def _error_terms(concrete, abstract, P, R, K, M) -> tuple:
    """Eq. (5) in the coordinates :math:`L e`: ``(S, D, U)`` with
    :math:`L e^+ = S (L e) + D w + U u_a`. ValueError when the part of :math:`e` that
    :math:`M` does not see feeds the part it sees."""
    A, B, _, G = concrete.matrices
    _, H, _, Ga = abstract.matrices
    L = _factor(M)
    Li = np.linalg.pinv(L)
    LA = L @ (A + B @ K)
    S = LA @ Li
    if np.linalg.norm(LA - S @ L) > MATCH_TOL * max(np.linalg.norm(LA), np.linalg.norm(L)):
        raise ValueError("M is singular, and A + B K moves its kernel out of itself")
    D, U = L @ (G - P @ Ga), L @ (B @ R - P @ H)
    # differences that are rounding of their terms
    for X, terms in ((D, (L @ G, L @ P @ Ga)), (U, (L @ B @ R, L @ P @ H))):
        X[np.abs(X) <= 1e-13 * max(np.abs(t).max(initial=0.0) for t in terms)] = 0.0
    if np.linalg.norm(S) <= 1e-13 * np.linalg.norm(L) * np.linalg.norm(Li):
        S = np.zeros_like(S)
    return S, D, U


def _rank(D) -> int:
    s = np.linalg.svd(D, compute_uv=False)
    return int(np.sum(s > RANK_TOL * s.max(initial=0.0))) if s.size and s.max() > 0 else 0


def _minimise(f, lo: float, hi: float, n: int = 40, rounds: int = 3) -> tuple:
    """``(value, argument)`` of the smallest value found on refined grids in (lo, hi)."""
    best = (np.inf, None)
    for _ in range(rounds):
        grid = np.linspace(lo, hi, n + 2)[1:-1]
        values = [f(v) for v in grid]
        i = int(np.argmin(values))
        if values[i] < best[0]:
            best = (float(values[i]), float(grid[i]))
        step = grid[1] - grid[0]
        lo, hi = max(lo, grid[i] - step), min(hi, grid[i] + step)
    return best


def _best_multipliers(S, D, U, c_w: float, c_u: float, at: float | None = None) -> tuple:
    """``(epsilon**2, (lambda, a, b))``: the smallest :math:`(a c_w + b c_u) / (1 - \\lambda)` with
    :math:`S S^\\top / \\lambda + D D^\\top / a + U U^\\top / b \\preceq I` (``R-0100``, item 4),
    for the best :math:`\\lambda` or for :math:`\\lambda` = ``at``.

    The constraint is convex in :math:`(\\lambda, a, b)` and the cost a ratio of linear functions,
    so there are no other local minima, and a grid that zooms in finds it. A pair
    :math:`(\\lambda, s)` gives :math:`a : b = s / c_w : (1 - s) / c_u`, scaled to touch the
    constraint; every point of the grid is valid, whether or not it is the best."""
    rho2 = float(np.linalg.eigvalsh(S @ S.T)[-1])
    if rho2 >= 1.0:
        raise ValueError("the error does not contract in the norm of M: is A + B K stable?")
    DD, UU = D @ D.T, U @ U.T
    has_w, has_u = bool(np.any(DD)) and c_w > 0, bool(np.any(UU)) and c_u > 0
    if not has_u:
        c_u = 0.0
    elif not np.isfinite(c_u):
        raise ValueError("the input of the smaller model matters, so its input set must be bounded")
    if not (has_w or has_u):
        return 0.0, (rho2, 0.0, 0.0)
    fixed = 0.0 if rho2 == 0.0 else at
    if fixed is not None and rho2 > 0 and fixed <= rho2:
        return np.inf, (fixed, 0.0, 0.0)

    def ratios(share):
        return (share / c_w if has_w else 0.0 * share), (
            (1 - share) / c_u if has_u else 0.0 * share
        )

    def cost(lam, share):
        """The cost on the grid ``lam`` x ``share``, and the scale of ``ratios``."""
        SS = S @ S.T / np.where(lam > 0, lam, 1.0)[:, None, None]
        w, V = np.linalg.eigh(np.eye(len(S)) - SS)
        Z = V / np.sqrt(np.maximum(w, 1e-300))[:, None, :]
        a, b = ratios(share)
        X = (DD / a[:, None, None] if has_w else 0.0) + (UU / b[:, None, None] if has_u else 0.0)
        Zt = np.swapaxes(Z, 1, 2)
        scale = np.linalg.eigvalsh(Zt[:, None] @ X[None] @ Z[:, None])[..., -1]
        scale = np.where((w[:, 0] > 0)[:, None], scale, np.inf)
        return scale * (a * c_w * has_w + b * c_u * has_u) / (1 - lam)[:, None], scale

    lam_range = (rho2, 1.0) if fixed is None else (fixed, fixed)
    share_range = (0.0, 1.0) if has_w and has_u else (float(has_w),) * 2
    best = (np.inf, (np.nan,) * 3)
    for _ in range(6):
        lam, share = (
            np.linspace(lo, hi, n + 2)[1:-1] if hi > lo else np.array([lo])
            for (lo, hi), n in ((lam_range, 15), (share_range, 9))
        )
        value, scale = cost(lam, share)
        k, m = np.unravel_index(np.argmin(value), value.shape)
        if value[k, m] < best[0]:
            a, b = (float(v[m] * scale[k, m]) for v in ratios(share))
            best = float(value[k, m]), (float(lam[k]), a, b)
        lam_range, share_range = (
            (max(lo, x[i] - 2 * h), min(hi, x[i] + 2 * h)) if (h := (hi - lo) / (len(x) + 1)) else r
            for r, x, i in ((lam_range, lam, k), (share_range, share, m))
            for lo, hi in (r,)
        )
    return best


def _quantile(delta: float, dof: int) -> float:
    """:math:`c_w`: the :math:`1 - \\delta` quantile of the chi-square law."""
    from scipy.stats import chi2

    return float(chi2.isf(delta, dof)) if dof else 0.0


def gaussian_norm_tail(D, epsilon: float) -> float:
    """:math:`\\Pr(\\|D w\\| > \\varepsilon)` for :math:`w \\sim N(0, I)`.

    :math:`\\|D w\\|^2` is a weighted sum of chi-square variables, which is a mixture of chi-square
    laws with one common scale (`ruben1962probability`; ``R-0100``, item 5). The series is cut
    off with the rest counted as a failure, and weights below 1/1000 of the largest are rounded up
    to that, so up to rounding in double precision the result is never too small."""
    from scipy.signal import fftconvolve
    from scipy.stats import chi2

    weights = np.linalg.svd(np.atleast_2d(np.asarray(D, float)), compute_uv=False) ** 2
    weights = weights[weights > RANK_TOL**2 * weights.max(initial=0.0)]
    if weights.size == 0:
        return 0.0
    if epsilon <= 0:
        return 1.0
    weights = np.maximum(weights, 1e-3 * weights[0])
    share = np.minimum(weights.min() / weights, 1.0)  # p in (0, 1]
    terms = 1
    if share.min() < 1:
        terms += int(np.ceil(np.log(1e-15) / np.log1p(-share.min())))
    m = np.arange(1, terms)
    mix = np.ones(1)
    for p in share[share < 1]:  # number of extra pairs of degrees of freedom: negative binomial
        one = np.sqrt(p) * np.cumprod(np.append(1.0, (1 - p) * (m - 0.5) / m))
        mix = np.maximum(fftconvolve(mix, one)[:terms], 0.0)
    tails = chi2.sf(epsilon**2 / weights.min(), weights.size + 2 * np.arange(mix.size))
    rest = max(1.0 - float(mix.sum()), 0.0)
    return float(min(mix @ tails + rest, 1.0))


def _optimise(concrete, abstract, P, c_w, c_u, K, R) -> tuple:
    """``(M, K, R)`` that minimise :math:`\\varepsilon` (``R-0100``, item 4), by one semidefinite
    program per value of :math:`\\lambda`."""
    try:
        import cvxpy as cp
    except ImportError as err:
        raise ImportError(
            "finding M needs CVXPY (pip install 'ddma[sdp]'); or give K, R and M"
        ) from err
    A, B, C, G = concrete.matrices
    _, H, _, Ga = abstract.matrices
    if not np.isfinite(c_u):
        raise ValueError("finding M needs a bounded input set of the smaller model")
    n, m, p = A.shape[0], B.shape[1], C.shape[0]
    D = G - P @ Ga
    q, d = H.shape[1], D.shape[1]
    lam = cp.Parameter(nonneg=True)
    Mi = cp.Variable((n, n), symmetric=True)
    KM = cp.Variable((m, n)) if K is None else K @ Mi
    Rv = cp.Variable((m, q)) if R is None else R
    a, b = cp.Variable(nonneg=True), cp.Variable(nonneg=True)
    step, U = A @ Mi + B @ KM, B @ Rv - P @ H
    big = cp.bmat(
        [
            [Mi, step, D, U],
            [step.T, lam * Mi, np.zeros((n, d)), np.zeros((n, q))],
            [D.T, np.zeros((d, n)), a * np.eye(d), np.zeros((d, q))],
            [U.T, np.zeros((q, n)), np.zeros((q, d)), b * np.eye(q)],
        ]
    )
    above = cp.bmat([[np.eye(p), C @ Mi], [(C @ Mi).T, Mi]])
    problem = cp.Problem(
        cp.Minimize(a * max(c_w, 1e-9) + b * max(c_u, 1e-9)),
        [0.5 * (big + big.T) >> 0, 0.5 * (above + above.T) >> 0],
    )
    found = {}

    def cost(v):
        lam.value = v
        try:
            with warnings.catch_warnings():  # an inaccurate solution is checked below
                warnings.simplefilter("ignore")
                problem.solve(solver="CLARABEL")
        except cp.SolverError:
            return np.inf
        if problem.status not in ("optimal", "optimal_inaccurate"):
            return np.inf
        X = 0.5 * (Mi.value + Mi.value.T)
        w = np.linalg.eigvalsh(X)
        if w[0] <= 1e-13 * w[-1]:
            return np.inf
        M = M_ = np.linalg.inv(X)
        # the solver meets M >= C'C up to its tolerance: scale it so that it holds
        M = M * max(1.0, float(np.linalg.eigvalsh(C @ X @ C.T)[-1]))
        gains = KM.value @ M_ if K is None else K, Rv.value if R is None else R
        try:  # what the matrices give, not what the solver says
            terms = _error_terms(concrete, abstract, P, gains[1], gains[0], M)
            value = _best_multipliers(*terms, c_w, c_u, at=v)[0]
        except ValueError:
            return np.inf
        found[v] = (M, *gains)
        return value

    start = 0.0 if K is None else float(np.abs(np.linalg.eigvals(A + B @ K)).max()) ** 2
    if start >= 1.0:
        raise ValueError("A + B K must be stable")
    _, best = _minimise(cost, start, 1.0, 20, rounds=3)
    if best is None:
        raise ValueError("no M found: is (A, B) stabilisable, or A + B K stable?")
    return found[best]


def _given(X, shape, name):
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape != shape or not np.all(np.isfinite(X)):
        raise ValueError(f"{name} must be a finite matrix of shape {shape}")
    return X


def reduced_relation(
    concrete: LinearGaussianSystem, abstract: LinearGaussianSystem, *, delta: float | None = None,
    epsilon: float | None = None, P=None, Q=None, K=None, R=None, M=None, tail: str = "ball",
) -> ReducedRelation:  # fmt: skip
    """The relation of the module docstring between ``abstract`` (the smaller model) and
    ``concrete``.

    - ``delta``: the failure probability per step; the smallest :math:`\\varepsilon` the matrix
      inequality gives is computed. Or ``epsilon`` (needs ``K``, ``R`` and ``M``): the smallest
      :math:`\\delta` it gives;
    - ``P``, ``Q``: default :func:`matching_maps`; given ones must solve the equations to 1e-9
      (matrices rounded for print do not);
    - ``M`` (with ``K`` and ``R``): used as given. Without it ``M``, and ``K`` and ``R`` unless
      given, are optimised (CVXPY);
    - ``tail="exact"``, with ``epsilon``: when :math:`e^+` depends on the noise alone, as in the
      source's first case study, :math:`\\delta = \\Pr(\\|L (G - P G_a) w\\| > \\varepsilon)`
      exactly (``R-0100``, item 5) instead of the probability of a ball of :math:`w`.

    The number of degrees of freedom of the chi-square law is the rank of
    :math:`L (G - P G_a)`: only that many directions of the noise matter. The input set of
    ``abstract`` is a box; the relation holds for its inputs only. The concrete system must have
    unlimited inputs, as in the source: nothing here keeps :math:`u` in a set."""
    _pair(concrete, abstract)
    if (delta is None) == (epsilon is None):
        raise ValueError("give either delta or epsilon")
    U = concrete.nominal.input_space
    if not isinstance(U, Box) or np.any(np.isfinite(U.lo)) or np.any(np.isfinite(U.hi)):
        raise ValueError("the concrete system must have unlimited inputs (a Box from -inf to inf)")
    if tail not in ("ball", "exact") or (tail == "exact" and epsilon is None):
        raise ValueError("tail is 'ball', or 'exact' together with epsilon")
    A, B, C, G = concrete.matrices
    n, m = B.shape
    r, q = abstract.nominal.B.shape
    if (P is None) != (Q is None):
        raise ValueError("give both P and Q, or neither")
    if P is None:
        P, Q = matching_maps(concrete, abstract)
    P, Q = _given(P, (n, r), "P"), _given(Q, (m, r), "Q")
    if not _solves(concrete, abstract, P, Q):
        raise ValueError("P A_a = A P + B Q and C_a = C P do not hold (relative tolerance 1e-9)")
    K = None if K is None else _given(K, (m, n), "K")
    R = None if R is None else _given(R, (m, q), "R")
    c_u = _radius(abstract) ** 2
    if M is None:
        if delta is None:
            raise ValueError("epsilon needs K, R and M")
        if not 0.0 < delta < 1.0:
            raise ValueError("delta must lie strictly between 0 and 1")
        dof = _rank(G - P @ abstract.noise_matrix)
        M, K, R = _optimise(concrete, abstract, P, _quantile(delta, dof), c_u, K, R)
    elif K is None or R is None:
        raise ValueError("a given M needs K and R")
    M = _given(M, (n, n), "M")
    M = 0.5 * (M + M.T)
    if np.linalg.eigvalsh(M)[0] < -1e-12 * np.linalg.norm(M):
        raise ValueError("M must be positive semidefinite")
    L = _factor(M)
    Li = np.linalg.pinv(L)
    size = np.linalg.norm(C @ Li, 2)  # |C e| <= size |L e| when C vanishes on the kernel of M
    if size > 1 + 1e-9 or np.linalg.norm(C - C @ Li @ L) > 1e-12 * np.linalg.norm(C):
        raise ValueError("M - C'C must be positive semidefinite")
    M = M * max(1.0, size) ** 2
    S, D, V = _error_terms(concrete, abstract, P, R, K, M)
    dof = _rank(D)
    record = (concrete, abstract, P, Q, R, K, M)
    if delta is not None:
        if not 0.0 < delta <= 1.0:
            raise ValueError("delta must lie in (0, 1]")
        value, multipliers = _best_multipliers(S, D, V, _quantile(delta, dof), c_u)
        return ReducedRelation(*record, float(np.sqrt(value)), float(delta), multipliers)
    epsilon = float(epsilon)
    if not epsilon > 0:
        raise ValueError("epsilon must be positive")
    if tail == "exact":
        if np.any(S) or np.any(V):
            raise ValueError("the exact tail needs an error that depends on the noise alone")
        return ReducedRelation(*record, epsilon, gaussian_norm_tail(D, epsilon), None, "exact")
    from scipy.stats import chi2

    if _best_multipliers(S, D, V, 0.0, c_u)[0] > epsilon**2:
        return ReducedRelation(*record, epsilon, 1.0, None)
    lo, hi = 0.0, 1.0
    while _best_multipliers(S, D, V, hi, c_u)[0] <= epsilon**2:
        lo, hi = hi, 2 * hi
        if hi > 1e6:
            break
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if _best_multipliers(S, D, V, mid, c_u)[0] <= epsilon**2 else (lo, mid)
    multipliers = _best_multipliers(S, D, V, lo, c_u)[1]
    return ReducedRelation(*record, epsilon, float(chi2.sf(lo, dof)) if dof else 0.0, multipliers)
