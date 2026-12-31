"""Networks of random systems and of smaller or finite models of their parts, compared part by part
(Lavaei, Soudjani and Zamani 2021, `lavaei2021compositional`; theory page R-0162).

Each part of the network is a system

.. math:: x_i^+ = A x_i + E \\varphi(F x_i) + D w_i + B u_i + G \\varsigma_i, \\qquad y_i = C x_i,
          \\qquad w_i = \\sum_{j \\ne i} H_{ij} x_j,

with independent Gaussian noise and functions :math:`\\varphi` whose slope is known to lie between
two numbers. :math:`w_i` is what the part gets from the others. Each part has a smaller model

.. math:: \\hat x_i^+ = \\hat A \\hat x_i + \\hat E \\varphi(F P \\hat x_i) + \\hat D \\hat w_i +
          \\hat B \\hat u_i + \\hat G \\varsigma_i,

driven by the *same* noise, possibly moved to the centres of a grid. The two are related when
:math:`\\|L (x_i - P \\hat x_i)\\| \\le r_i`. The method finds radii :math:`r_i` such that every
part stays related for one more step with probability at least :math:`1 - \\delta_i`, *provided the
parts it listens to are related* (Def. 3.2, Thm. 5.5 of the source). Then the whole networks are
related with :math:`\\delta = 1 - \\prod_i (1 - \\delta_i)` (Thm. 4.3), and probabilities
computed on the network of small models carry over.

1. :func:`reduce_part` builds the small model of one part and the interface that answers its inputs;
2. :func:`relate_network` finds or checks the radii, and returns a :class:`NetworkRelation`;
3. :meth:`NetworkRelation.as_abstraction` gives the core record. With a grid for every part,
   :func:`ddma.methods.coupling_compensator.robust_bounds` finds a controller and bounds its
   probability of success. :func:`ddma.core.probability_bounds` refuses goals given as sets for
   these models; with goals given as masks its bounds hold but are looser.

What ddma does differently is listed on the method page. The inputs of the concrete parts must be
unlimited, as in the source.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import prod
from typing import Any

import numpy as np
from scipy.linalg import block_diag

from ..core.finite_model.factored import FactoredTransitions
from ..core.finite_model.finite_stochastic import MarkovTransitions
from ..core.finite_model.random_abstraction import CellOrOutside, FiniteStochasticSystem
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..core.network.interconnection import LinearCoupling, Network, interconnect
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.noise import GaussianNoise
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem

__all__ = [
    "NetworkInterface",
    "NetworkRelation",
    "NetworkWitness",
    "PartReduction",
    "SlopeSystem",
    "failure_probability",
    "network_system",
    "reduce_part",
    "relate_network",
]

SOURCE = "lavaei2021compositional"
_RESULT = "R-0162"
#: relative tolerance of membership in the relation, and of the check of given radii
MEMBER_TOL = 1e-9
#: entries of a difference below this share of their own terms count as rounding
SAME_TOL = 1e-13
#: with a factor from least squares, also those below this share of the norms of row and column
FLOOR_TOL = 64 * np.finfo(float).eps
#: rounding allowed in a distance, relative to the size of its terms
ROUND_TOL = 1e-12
#: singular values below this share of the largest one count as zero
RANK_TOL = 1e-12


def failure_probability(delta: float, horizon: int, first_pair_random: bool = False) -> float:
    """:math:`\\gamma = 1 - (1 - \\delta)^N`: how likely two related networks separate within
    ``horizon`` steps. ``first_pair_random``: the first pair is also only related with probability
    :math:`1 - \\delta`, which makes the exponent :math:`N + 1` (Thm. 3.5 of the source)."""
    if not 0.0 <= delta <= 1.0 or horizon != int(horizon) or horizon < 0:
        raise ValueError("delta must lie in [0, 1] and horizon be an integer >= 0")
    if delta == 1.0:
        return float(horizon + first_pair_random > 0)
    return 0.0 + float(-np.expm1((int(horizon) + bool(first_pair_random)) * np.log1p(-delta)))


def _matrix(X, rows: int, cols: int | None, name: str) -> np.ndarray:
    """``X`` as a finite read-only matrix; None is a matrix without columns."""
    X = np.zeros((rows, cols or 0)) if X is None else np.array(X, float)
    if X.ndim == 1:  # a column, or a row when only that fits
        X = X[:, None] if X.size == rows and cols in (None, 1) else X[None]
    if X.ndim != 2 or X.shape[0] != rows or (cols is not None and X.shape[1] != cols):
        raise ValueError(f"{name} must be a matrix of shape ({rows}, {cols or 'any'})")
    if not np.all(np.isfinite(X)):
        raise ValueError(f"{name} must be finite")
    X.setflags(write=False)
    return X


# ------------------------------------------------------------------ one part


@dataclass(frozen=True, eq=False)
class SlopeSystem:
    """:math:`x^+ = A x + E \\varphi(F x) + D w + B u + G \\varsigma`, :math:`y = C x`, with
    independent :math:`\\varsigma \\sim N(0, I)` (eq. (5.1) of the source).

    - ``A`` (n, n), ``B`` (n, m), ``G`` (n, any), ``C`` (any, n; default the identity);
    - ``D`` (n, q): how the signal :math:`w` from other parts enters (default: it does not);
    - ``E`` (n, k), ``F`` (k, n), ``phi``: the nonlinear terms. ``phi`` maps an array (..., k) to
      one of the same shape, coordinate by coordinate;
    - ``slope``: ``(low, high)``, numbers or one per coordinate, with
      :math:`low \\le (\\varphi(c) - \\varphi(d)) / (c - d) \\le high` for all
      :math:`c \\ne d`. For the sine this is (-1, 1). ddma tries some pairs of points and refuses
      a slope they contradict; it does not prove it."""

    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    C: np.ndarray = None
    D: np.ndarray = None
    E: np.ndarray = None
    F: np.ndarray = None
    phi: Callable | None = None
    slope: Any = None

    def __post_init__(self):
        A = np.atleast_2d(np.asarray(self.A, float))
        n = A.shape[0]
        C = np.eye(n) if self.C is None else np.atleast_2d(np.asarray(self.C, float))
        E = _matrix(self.E, n, None, "E")
        k = E.shape[1]
        F = np.zeros((0, n)) if self.F is None else np.atleast_2d(np.asarray(self.F, float))
        for name, X in (
            ("A", _matrix(A, n, n, "A")),
            ("B", _matrix(self.B, n, None, "B")),
            ("G", _matrix(self.G, n, None, "G")),
            ("C", _matrix(C, C.shape[0], n, "C")),
            ("D", _matrix(self.D, n, None, "D")),
            ("E", E),
            ("F", _matrix(F, k, n, "F")),
        ):
            object.__setattr__(self, name, X)
        if k == 0:
            if self.phi is not None or self.slope is not None:
                raise ValueError("phi and slope go with E and F")
            slope = np.zeros((2, 0))
        else:
            if not callable(self.phi) or self.slope is None:
                raise ValueError("the nonlinear terms need phi and slope")
            low, high = self.slope
            slope = np.array([np.broadcast_to(np.asarray(v, float), (k,)) for v in (low, high)])
            if not np.all(np.isfinite(slope)) or np.any(slope[0] > slope[1]):
                raise ValueError("slope must be finite (low, high) with low <= high")
            self._try_slope(slope, k)
        slope.setflags(write=False)
        object.__setattr__(self, "slope", slope)

    def _try_slope(self, slope, k: int) -> None:
        rng = np.random.default_rng(0)
        c = rng.standard_normal((400, k)) * np.repeat([0.1, 1.0, 10.0, 100.0], 100)[:, None]
        d = c + rng.standard_normal((400, k)) * np.tile([0.01, 0.1, 1.0, 10.0], 100)[:, None]
        a, b = (np.asarray(self.phi(v), float) for v in (c, d))
        if a.shape != c.shape:
            raise ValueError("phi must return one value per coordinate")
        step, change = c - d, a - b
        slack = 1e-9 * (np.abs(a) + np.abs(b) + np.abs(step))
        inside = np.sort([slope[0] * step, slope[1] * step], axis=0)
        if np.any(change < inside[0] - slack) or np.any(change > inside[1] + slack):
            raise ValueError("phi has a slope outside the given bounds")

    @property
    def n_x(self) -> int:
        """The number of states."""
        return self.A.shape[0]

    @property
    def n_u(self) -> int:
        """The number of inputs."""
        return self.B.shape[1]

    @property
    def n_w(self) -> int:
        """The number of signals from other parts."""
        return self.D.shape[1]

    def mean(self, x, w, u) -> np.ndarray:
        """The next state without noise (one point, or rows)."""
        x, w, u = (np.asarray(v, float) for v in (x, w, u))
        out = x @ self.A.T + w @ self.D.T + u @ self.B.T
        return out + self.bend(x) @ self.E.T if self.E.shape[1] else out

    def bend(self, x) -> np.ndarray:
        """:math:`\\varphi(F x)` (one point, or rows)."""
        z = np.asarray(x, float) @ self.F.T
        return np.asarray(self.phi(z), float) if self.phi is not None else z

    def _step(self, x, u, w) -> np.ndarray:
        return self.mean(x, w, u)


def _whole(n: int) -> Box:
    return Box(np.full(n, -np.inf), np.full(n, np.inf))


def _coupling(parts: Sequence[SlopeSystem], wiring) -> list:
    """``wiring`` as full lists ``[i][j]`` of matrices (n_w of i, n_x of j) or None."""
    N, out = len(parts), []
    entries = dict(wiring)
    for i, j in entries:
        if not (0 <= i < N and 0 <= j < N) or i == j:
            raise ValueError(f"wiring has the key {(i, j)}: give (part, other part)")
    for i, s in enumerate(parts):
        row = []
        for j, t in enumerate(parts):
            H = entries.get((i, j))
            H = None if H is None else _matrix(np.atleast_2d(H), s.n_w, t.n_x, f"wiring[{i}, {j}]")
            row.append(H if H is not None and np.any(H) else None)
        out.append(row)
    return out


def _stack(parts, H) -> np.ndarray:
    """The wiring as one matrix from all states to all signals."""
    return np.block(
        [
            [np.zeros((s.n_w, t.n_x)) if h is None else h for t, h in zip(parts, row)]
            for s, row in zip(parts, H)
        ]
    )


def network_system(parts: Sequence[SlopeSystem], wiring, *, inputs=None, name: str = ""):
    """``(system, network)``: the network of ``parts`` as one random system, and its noise-free
    :class:`~ddma.core.Network`.

    ``wiring``: a dict ``{(i, j): H}``: part ``i`` gets :math:`w_i = \\sum_j H_{ij} x_j`.
    ``inputs``: one input :class:`~ddma.core.Box` per part (default: unlimited). The noises of
    different parts are independent (Def. 4.1 of the source). ``system`` is the noise-free one when
    no part has noise."""
    parts = tuple(parts)
    H = _coupling(parts, wiring)
    inputs = [_whole(s.n_u) for s in parts] if inputs is None else list(inputs)
    records = [
        DiscreteTimeSystem(s._step, _whole(s.n_x), U, disturbance=_whole(s.n_w) if s.n_w else None,
                           n_w=s.n_w)
        for s, U in zip(parts, inputs, strict=True)
    ]  # fmt: skip
    C = block_diag(*(s.C for s in parts))
    coupling = LinearCoupling(F_y=_stack(parts, H)) if any(s.n_w for s in parts) else None
    net: Network = interconnect(
        records,
        disturbance_coupling=coupling,
        reads="state",
        output_space=_whole(C.shape[0]),
        output_map=_LinearOutput(C),
        name=name,
    )
    G = block_diag(*(s.G for s in parts))
    if not np.any(G):
        return net.system, net
    noise = GaussianNoise(std=np.ones(G.shape[1]))
    return StochasticSystem.from_nominal(net.system, noise, noise_matrix=G), net


class _LinearOutput:
    """:math:`y = C x` on points or rows."""

    __name__ = "linear_output"

    def __init__(self, C):
        self.C = C

    def __call__(self, x):
        return np.asarray(x, float) @ self.C.T


# ------------------------------------------------------------------ the smaller model of a part


def _difference(*products, fitted=None) -> np.ndarray:
    """The sum of the matrix products ``(sign, X, Y)``, with entries that are rounding set to zero:
    below ``SAME_TOL`` of their own terms. ``fitted``: the number of a product with a factor found
    by least squares. Its error does not follow the size of the entries, so entries below
    ``FLOOR_TOL`` of the norms of the rows of that ``X`` and the columns of that ``Y`` are zero
    too."""
    out = sum(s * (X @ Y) for s, X, Y in products)
    limit = SAME_TOL * sum(np.abs(X) @ np.abs(Y) for _, X, Y in products)
    if fitted is not None:
        _, X, Y = products[fitted]
        norms = np.outer(np.linalg.norm(X, axis=1), np.linalg.norm(Y, axis=0))
        limit = limit + FLOOR_TOL * norms
    return np.where(np.abs(out) <= limit, 0.0, out)


def _fit(left, right) -> np.ndarray:
    """``Z`` with ``left @ Z`` closest to ``right``, with a second step against rounding."""
    if left.shape[1] == 0:
        return np.zeros((0, right.shape[1]))
    Z = np.linalg.lstsq(left, right, rcond=None)[0]
    return Z + np.linalg.lstsq(left, right - left @ Z, rcond=None)[0]


def _solve(left, what: str, *products) -> np.ndarray:
    """``Z`` with ``left @ Z`` equal to the sum of the ``products`` (see :func:`_difference`) up to
    rounding in every entry, or ValueError."""
    Z = _fit(left, sum(s * (X @ Y) for s, X, Y in products))
    if np.any(_difference((-1, left, Z), *products, fitted=0)):
        raise ValueError(f"no solution of {what} for this smaller model")
    return Z


@dataclass(frozen=True, eq=False)
class PartReduction:
    """A part, its smaller model and the interface

    .. math:: u = K (x - P \\hat x) + Q \\hat x + R \\hat u + S \\hat w + L_1 \\varphi(F x)
              - L_2 \\varphi(F P \\hat x)

    (eq. (9.3) of the source). Built by :func:`reduce_part`, which checks the matching equations.

    ``M`` measures the distance of the two states, ``P_w`` that of the two signals from the other
    parts. ``cells``: the grid on whose centres the smaller model lives, or None. ``input_bound``:
    the largest :math:`\\|\\hat u\\|`."""

    concrete: SlopeSystem
    abstract: SlopeSystem
    P: np.ndarray
    P_w: np.ndarray
    K: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    S: np.ndarray
    L1: np.ndarray
    L2: np.ndarray
    M: np.ndarray
    cells: RectangularPartition | None
    input_bound: float

    def __post_init__(self):
        w, V = np.linalg.eigh(self.M)
        if w[0] <= 1e-14 * max(w[-1], 1e-300):
            raise ValueError("M must be positive definite")
        L = np.sqrt(w)[:, None] * V.T
        object.__setattr__(self, "_L", L)
        object.__setattr__(self, "_Li", V / np.sqrt(w))
        object.__setattr__(self, "_first", np.linalg.pinv(L @ self.P) @ L)

    def answer(self, x, x_a, w_a, u_a) -> np.ndarray:
        """The concrete input that answers ``u_a`` (one point)."""
        x, x_a, w_a, u_a = (np.ravel(np.asarray(v, float)) for v in (x, x_a, w_a, u_a))
        u = self.K @ (x - self.P @ x_a) + self.Q @ x_a + self.R @ u_a + self.S @ w_a
        if self.L1.shape[1]:
            u = u + self.L1 @ self.concrete.bend(x) - self.L2 @ self.concrete.bend(self.P @ x_a)
        return u

    def distance(self, x, x_a):
        """:math:`\\|L (x - P \\hat x)\\|` (per row)."""
        e = np.asarray(x, float) - np.asarray(x_a, float) @ self.P.T
        return np.linalg.norm(e @ self._L.T, axis=-1)

    def _rounding(self, x, x_a) -> float:
        size = np.abs(self._L) @ (np.abs(x) + np.abs(self.P) @ np.abs(x_a))
        return ROUND_TOL * float(np.linalg.norm(size))

    # the pieces of L e+ = S(d) L e + L D (w - P_w w_a) + U u_a + N noise + b
    def _contractions(self) -> list:
        """:math:`L (A + B K + (B L_1 + E) \\operatorname{diag}(d) F) L^{-1}` at every corner
        :math:`d` of the slopes."""
        s = self.concrete
        base = _difference((1, s.A, np.eye(s.n_x)), (1, s.B, self.K))
        bend = _difference((1, s.B, self.L1), (1, s.E, np.eye(s.E.shape[1])))
        used = np.flatnonzero(np.any(bend, axis=0) & np.any(s.F, axis=1))
        if used.size > 10:
            raise ValueError("more than 10 nonlinear terms that the input does not cancel")
        out = []
        for corner in itertools.product(*s.slope[:, used].T):
            X = base + (bend[:, used] * np.array(corner).reshape(-1)) @ s.F[used]
            out.append(self._L @ X @ self._Li)
        return out

    def _input_term(self) -> np.ndarray:
        return self._L @ _difference(
            (1, self.concrete.B, self.R), (-1, self.P, self.abstract.B), fitted=0
        )

    def _noise_term(self) -> np.ndarray:
        G = self.concrete.G
        return self._L @ _difference(
            (1, G, np.eye(G.shape[1])), (-1, self.P, self.abstract.G), fitted=1
        )

    def _grid_terms(self) -> list:
        """:math:`L P b` at the corners :math:`b` of half a cell, one of each pair b, -b."""
        if self.cells is None:
            return [None]
        half = np.array([0.5 * np.max(np.diff(e)) for e in self.cells.edges])
        signs = itertools.product(*([(1.0,)] + [(1.0, -1.0)] * (half.size - 1)))
        return [self._L @ self.P @ (half * np.array(s))[:, None] for s in signs]


def reduce_part(
    concrete: SlopeSystem, P, *, A=None, B=None, D=None, E=None, G=None, K=None, L1=None, M=None,
    P_w=None, cells: RectangularPartition | None = None, input_bound: float | None = None,
) -> PartReduction:  # fmt: skip
    """The smaller model of one part for the map ``P`` (n, r), with states :math:`\\hat x`
    compared through :math:`x - P \\hat x`. ``P`` the identity and ``cells`` give a plain grid.

    ``A``, ``B``, ``D``, ``E``, ``G`` are the matrices of the smaller model. Those not given are
    chosen: ``G`` such that the shared noise cancels as far as possible, ``B`` the identity on the
    small states (no inputs if the part has none), the others with the smallest matrices that solve
    the matching equations of the source (Thm. 5.5),

    .. math:: A P = P \\hat A - B Q, \\quad D P_w = P \\hat D - B S, \\quad
              E = P \\hat E - B (L_1 - L_2),

    with :math:`\\hat C = C P`, :math:`\\hat F = F P`. ValueError when they have no solution (to a
    relative 1e-13 per entry; matrices rounded for print do not solve them, so give the small
    model and let ddma compute :math:`Q, S, L_2`).

    - ``M``: positive definite, default the identity. Only its shape matters: a multiple of it gives
      the same output errors;
    - ``K``, ``L1``: default: cancel :math:`A` and :math:`E` as far as :math:`B` can, in the norm
      of ``M``;
    - ``P_w``: relates the signals from other parts through :math:`w - P_w \\hat w` (default: the
      identity);
    - ``input_bound``: the largest :math:`\\|\\hat u\\|`; needed only when
      :math:`B R = P \\hat B` has no solution :math:`R`."""
    s = concrete
    n = s.n_x
    P = _matrix(np.asarray(P, float).reshape(n, -1), n, None, "P")
    r = P.shape[1]
    if np.linalg.matrix_rank(P) < r:
        raise ValueError("the columns of P must be linearly independent")
    M = np.eye(n) if M is None else np.array(_matrix(M, n, n, "M"))
    if np.linalg.norm(M - M.T) > 1e-12 * np.linalg.norm(M):
        raise ValueError("M must be symmetric")
    M = 0.5 * (M + M.T)
    L = np.linalg.cholesky(M).T
    P_w = np.eye(s.n_w) if P_w is None else _matrix(P_w, s.n_w, None, "P_w")

    def pair(left, right, given, cols, name):
        """``(X, Y)`` with ``left @ right = P X - B Y``; X given or chosen."""
        if given is None:
            Z = _solve(np.hstack([P, -s.B]), name, (1, left, right))
            return Z[:r], Z[r:]
        X = _matrix(np.asarray(given, float).reshape(r, -1), r, cols, name)
        return X, _solve(s.B, name, (1, P, X), (-1, left, right))

    k = s.E.shape[1]
    A_a, Q = pair(s.A, P, A, r, "A P = P A_a - B Q")
    D_a, S = pair(s.D, P_w, D, P_w.shape[1], "D P_w = P D_a - B S")
    if E is None and k:  # what the input cannot cancel goes to the smaller model
        E = _fit(L @ P, L @ s.E)
        if np.any(_difference((1, P, E), (-1, s.E, np.eye(k)), fitted=0)):
            E = None
    E_a, gap = pair(s.E, np.eye(k), E, k, "E = P E_a - B (L1 - L2)")
    if L1 is None:
        L1 = -_fit(L @ s.B, L @ s.E)
    L1 = np.asarray(L1, float)
    L1 = _matrix(L1 if L1.ndim == 2 else L1.reshape(s.n_u, k), s.n_u, k, "L1")
    if K is None:
        K = -_fit(L @ s.B, L @ s.A)
    K = _matrix(K, s.n_u, n, "K")
    B_a = np.eye(r)[:, : r * (s.n_u > 0)] if B is None else np.asarray(B, float).reshape(r, -1)
    G_a = _fit(L @ P, L @ s.G) if G is None else np.asarray(G, float)
    G_a = _matrix(G_a.reshape(r, -1), r, s.G.shape[1], "G")
    abstract = SlopeSystem(
        A_a, B_a, G_a, C=s.C @ P, D=D_a, E=E_a if k else None, F=s.F @ P if k else None,
        phi=s.phi, slope=s.slope if k else None,
    )  # fmt: skip
    R = _fit(L @ s.B, L @ P @ B_a)
    if cells is not None:
        if not isinstance(cells, RectangularPartition) or cells.ndim != r:
            raise ValueError(f"cells must be a RectangularPartition with {r} axes")
        cov = G_a @ G_a.T
        size = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
        if np.any(np.diag(cov) <= 0) or np.any(np.abs(cov - np.diag(np.diag(cov))) > 1e-12 * size):
            raise ValueError(
                "a grid needs noise in every coordinate of the smaller model, independent between "
                "them: change the coordinates (P)"
            )
    bound = np.inf if input_bound is None else float(input_bound)
    if not bound >= 0:
        raise ValueError("input_bound must be >= 0")
    return PartReduction(
        s, abstract, P, P_w, K, Q, R, S, L1, L1 - gap, M, cells, bound
    )  # fmt: skip


# ------------------------------------------------------------------ the radii


def _norm_bound(terms) -> tuple:
    """``(value, weights)`` with :math:`\\|\\sum_j T_j z_j\\| \\le value` for all
    :math:`\\|z_j\\| \\le 1`: for weights :math:`\\theta_j > 0` with sum 1 the number
    :math:`\\lambda_{\\max}(\\sum_j T_j T_j^\\top / \\theta_j)^{1/2}` is such a bound
    (``R-0162``, item 4). The start :math:`\\theta_j \\sim \\|T_j\\|` is never worse than the sum of
    the norms; a search then improves it."""
    from scipy.optimize import minimize

    size = np.array([np.linalg.norm(T, 2) if T.size else 0.0 for T in terms])
    used = np.flatnonzero(size > 0)
    weights = np.zeros(len(terms))
    if used.size == 0:
        return 0.0, weights
    squares = np.array([terms[j] @ terms[j].T for j in used])

    def value(theta):
        return float(np.sqrt(np.linalg.eigvalsh(np.tensordot(1.0 / theta, squares, 1))[-1]))

    def shares(v):
        z = np.append(v, 0.0)
        z = np.exp(z - z.max())
        return z / z.sum()

    theta = size[used] / size[used].sum()
    best = value(theta)
    if used.size > 1 and terms[used[0]].shape[0] > 1:
        start = np.log(theta[:-1] / theta[-1])
        found = minimize(
            lambda v: value(np.maximum(shares(v), 1e-12)), start, method="Nelder-Mead",
            options={"xatol": 1e-6, "fatol": 1e-10 * best, "maxiter": 400},
        )  # fmt: skip
        other = np.maximum(shares(found.x), 1e-12)
        other /= other.sum()
        if value(other) < best:
            theta, best = other, value(other)
    weights[used] = theta
    return best, weights


def _quantile(delta: float, dof: int) -> float:
    from scipy.stats import chi2

    return float(chi2.isf(delta, dof)) if dof else 0.0


class _Part:
    """The terms of one part's error after a step, for all radii."""

    def __init__(self, i: int, pairs, H, delta: float):
        p = pairs[i]
        noise, control = p._noise_term(), p._input_term()
        s = np.linalg.svd(noise, compute_uv=False) if noise.size else np.zeros(0)
        dof = int(np.sum(s > RANK_TOL * s.max())) if s.size and s.max() > 0 else 0
        if np.any(control) and not np.isfinite(p.input_bound):
            raise ValueError(f"part {i}: B R = P B_a has no solution, so give input_bound")
        if dof and delta == 0.0:
            raise ValueError(f"part {i}: the shared noise does not cancel, so delta must be > 0")
        self.own = p._contractions()
        self.others = [
            (j, p._L @ p.concrete.D @ h @ pairs[j]._Li) for j, h in enumerate(H[i]) if h is not None
        ]
        fixed = [noise * np.sqrt(_quantile(delta, dof))] if dof else []
        fixed += [control * p.input_bound] if np.any(control) else []
        self.grid = [fixed + ([] if b is None else [b]) for b in p._grid_terms()]
        self.index = i

    def row(self, N: int) -> tuple:
        """The bound by the sum of the norms: ``(row, constant)`` of a linear inequality."""
        row = np.zeros(N)
        row[self.index] = max(np.linalg.norm(S, 2) for S in self.own)
        for j, T in self.others:
            row[j] += np.linalg.norm(T, 2)
        return row, max(sum(np.linalg.norm(T, 2) for T in ts) for ts in self.grid)

    def after(self, radii) -> tuple:
        """``(bound, weights)`` of the distance after one step, over all corners."""
        others = [T * radii[j] for j, T in self.others]
        out = [
            _norm_bound([S * radii[self.index], *others, *fixed])
            for S in self.own
            for fixed in self.grid
        ]
        return max(v for v, _ in out), [w for _, w in out]


def relate_network(
    pairs: Sequence[PartReduction], wiring, *, delta=1e-3, radii=None, rounds: int = 20
) -> NetworkRelation:
    """The relation between the network of the smaller models and the network of ``pairs``.

    - ``wiring``: ``{(i, j): H}`` with :math:`w_i = \\sum_j H_{ij} x_j`. The smaller models are
      wired by :math:`\\hat H_{ij}` with :math:`P_{w,i} \\hat H_{ij} = H_{ij} P_j`;
    - ``delta``: :math:`\\delta_i`, one number or one per part: the probability per step with which
      the noise of the part may leave the ball it is bounded by. It may be 0 where the shared noise
      cancels;
    - ``radii``: :math:`r_i` to be checked (ValueError when they do not hold). Default: found.

    The radii have to fit together, as the error of a part feeds the others. With the sum of the
    norms as a bound this is a linear system, solvable when the matrix of the gains has a spectral
    radius below 1; that solution is then made smaller by at most ``rounds`` steps with the sharper
    bound (``R-0162``, item 5). ValueError when the spectral radius is 1 or more; radii may exist
    even then, and ``radii`` checks them."""
    pairs = tuple(pairs)
    N = len(pairs)
    if not N or not all(isinstance(p, PartReduction) for p in pairs):
        raise TypeError("give one PartReduction per part")
    if len({p.cells is None for p in pairs}) > 1:
        raise ValueError("give a grid for every part or for none")
    H = _coupling([p.concrete for p in pairs], wiring)
    small = {}
    for i, j in itertools.product(range(N), repeat=2):
        if H[i][j] is not None:
            what = f"P_w H_a = H P between parts {i} and {j}"
            small[i, j] = _solve(pairs[i].P_w, what, (1, H[i][j], pairs[j].P))
    deltas = np.broadcast_to(np.asarray(delta, float), (N,)).copy()
    if not np.all((deltas >= 0) & (deltas < 1)):
        raise ValueError("delta must lie in [0, 1)")
    parts = [_Part(i, pairs, H, deltas[i]) for i in range(N)]
    if radii is None:
        rows, fixed = zip(*(p.row(N) for p in parts))
        gains = np.array(rows)
        rho = float(np.max(np.abs(np.linalg.eigvals(gains))))
        if rho >= 1.0 - 1e-9:
            raise ValueError(
                f"no radii found: the matrix of the gains has the spectral radius {rho:.3g}, not "
                "below 1 (choose other K, M or P; radii= checks given radii with a sharper bound)"
            )
        r = np.maximum(np.linalg.solve(np.eye(N) - gains, np.array(fixed)), 0.0)
        r = r * (1.0 + MEMBER_TOL)
        for _ in range(int(rounds)):
            new = np.minimum([p.after(r)[0] * (1.0 + MEMBER_TOL) for p in parts], r)
            # smaller radii count only when they are shown to hold as well
            if not all(p.after(new)[0] <= v for p, v in zip(parts, new)):
                break
            done = np.all(new >= r * (1.0 - 1e-6))
            r = new
            if done:
                break
    else:
        r = np.broadcast_to(np.asarray(radii, float), (N,)).copy()
        if not np.all(np.isfinite(r)) or np.any(r < 0):
            raise ValueError("radii must be numbers >= 0")
    after, weights = zip(*(p.after(r) for p in parts))
    for i, v in enumerate(after):
        # the found radii have a margin of MEMBER_TOL; the search for the weights may use it up
        if v > r[i] * (1.0 + (2 * MEMBER_TOL if radii is None else 1e-12)):
            raise ValueError(f"part {i}: from radius {r[i]:.6g} the error can grow to {v:.6g}")
    r.setflags(write=False)
    deltas.setflags(write=False)
    size = np.array([np.linalg.norm(p.concrete.C @ p._Li, 2) for p in pairs])
    full = {(i, j): h for i, row in enumerate(H) for j, h in enumerate(row) if h is not None}
    return NetworkRelation(pairs, full, small, r, deltas, r * size, np.array(after), tuple(weights))


# ------------------------------------------------------------------ the network


def _offsets(sizes) -> list:
    ends = np.cumsum([0, *sizes])
    return [slice(int(a), int(b)) for a, b in zip(ends[:-1], ends[1:])]


@dataclass(frozen=True, eq=False)
class NetworkRelation:
    """What :func:`relate_network` returns: part ``i`` stays within ``radii[i]`` of its smaller
    model for one more step with probability at least ``1 - deltas[i]`` while all parts are.

    - ``wiring``, ``abstract_wiring``: the matrices between the parts of each network;
    - ``errors``: the largest :math:`\\|C_i x_i - \\hat C_i \\hat x_i\\|` of related states;
    - ``after``: the bound of each distance after a step (at most ``radii``), and ``weights`` the
      multipliers that prove it."""

    pairs: tuple
    wiring: dict
    abstract_wiring: dict
    radii: np.ndarray
    deltas: np.ndarray
    errors: np.ndarray
    after: np.ndarray
    weights: tuple

    @property
    def delta(self) -> float:
        """:math:`\\delta = 1 - \\prod_i (1 - \\delta_i)` (Thm. 4.3)."""
        return 0.0 + float(-np.expm1(np.sum(np.log1p(-self.deltas))))

    @property
    def epsilon(self) -> float:
        """The error of the stacked outputs in the Euclidean norm,
        :math:`(\\sum_i \\varepsilon_i^2)^{1/2}` (the source takes :math:`\\sum_i
        \\varepsilon_i`)."""
        return float(np.linalg.norm(self.errors))

    def as_abstraction(
        self, inputs=None, *, drop: float = 0.0, max_entries: int = 50_000_000, form: str = "auto"
    ) -> Abstraction:
        """The :class:`~ddma.core.Abstraction` with relation kind ``"stochastic_simulation"``, the
        Euclidean distance of the stacked outputs, and :class:`NetworkWitness`.

        - ``inputs``: the abstract inputs of each part. With grids: rows of points, or a list of
          numbers for one input. Without: a :class:`~ddma.core.Box` per part (default: unlimited).
          They must respect ``input_bound``. Probabilities need grids;
        - ``drop``: with grids, landing probabilities below this are moved to the state for the
          outside (lower bounds stay valid). In the form ``"product"`` this is done for each part,
          so it moves less;
        - ``form``: how the finite network is kept. ``"full"``: a table with one row per state and
          joint input. ``"product"``: one small table per part
          (:mod:`ddma.core.finite_model.factored`, ``R-0227``), the same probabilities, for networks
          of about four or five parts; goals need a time limit. ``"auto"``: the full table if it
          respects ``max_entries``;
        - ``max_entries``: ValueError when the form would need more numbers. Both have the
          product of the numbers of cells as states, and a goal needs one number per state."""
        if form not in ("auto", "full", "product"):
            raise ValueError("form must be 'auto', 'full' or 'product'")
        grid = self.pairs[0].cells is not None
        small = [p.abstract for p in self.pairs]
        if grid:
            points = _input_points(inputs, self.pairs)
            model, centers = self._model(points, float(drop), int(max_entries), form)
            C = block_diag(*(s.C for s in small))
            abstract = FiniteStochasticSystem(
                model, output_space=_whole(C.shape[0]), output_map=_CenterOutput(C, centers)
            )
        else:
            points, model, boxes = None, None, None
            if inputs is not None:
                boxes = list(inputs)
                if len(boxes) != len(small) or not all(isinstance(U, Box) for U in boxes):
                    raise ValueError("without a grid, inputs is one Box per part")
                corners = [np.maximum(np.abs(U.lo), np.abs(U.hi)) for U in boxes]
                _check_bound([np.linalg.norm(c) for c in corners], self.pairs)
            else:
                _check_bound([np.inf] * len(small), self.pairs)
            abstract, _ = network_system(small, self.abstract_wiring, inputs=boxes)
        concrete, _ = network_system([p.concrete for p in self.pairs], self.wiring)
        witness = NetworkWitness(self, points, model)
        relation = Relation(
            "stochastic_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.epsilon, self.delta),
            witness=witness,
            interface=NetworkInterface(witness),
        )
        guarantee = Guarantee(
            RelationHolds(relation),
            assumptions=(
                Assumption(
                    "gaussian_noise",
                    "the noise of every part is N(0, I), independent over time and between parts, "
                    "and enters through the given matrices",
                ),
                Assumption("slope", "the slopes of the nonlinear terms lie in the given bounds"),
                Assumption(
                    "rounding",
                    "the matching equations, the radii and the landing probabilities are computed "
                    "in double precision",
                    certified=False,
                ),
            ),
            sources=(Citation(SOURCE, "Def. 3.2, Thms. 4.3, 5.5"),),
            results=(_RESULT,),
            note="the inputs of the concrete system are not limited"
            + ("; the outside of the grids is related to every state" if grid else ""),
        )
        method = Method(
            "ddma.lifted_network",
            sources=(Citation(SOURCE, "Sec. 5"),),
            parameters={"parts": len(self.pairs), "radii": self.radii.tolist(), "drop": drop},
        )
        return Abstraction(concrete, abstract, relation, (guarantee,), method)

    def _signals(self, wiring, states) -> list:
        """:math:`w_i = \\sum_j H_{ij} x_j` from the list of the parts' states."""
        out = []
        for i, p in enumerate(self.pairs):
            q = p.concrete.n_w if wiring is self.wiring else p.abstract.n_w
            w = np.zeros(np.shape(states[i])[:-1] + (q,))
            for j, x in enumerate(states):
                if (i, j) in wiring:
                    w = w + np.asarray(x, float) @ wiring[i, j].T
            out.append(w)
        return out

    def _model(self, points, drop: float, max_entries: int, form: str) -> tuple:
        """The finite network, and the centres of its states."""
        if not 0.0 <= drop < 1.0:
            raise ValueError("drop must lie in [0, 1)")
        shape = [p.cells.n_cells for p in self.pairs]
        n = prod(shape)
        full = n * n * prod(len(u) for u in points)
        parents = [
            [j for j in range(len(shape)) if j == i or (i, j) in self.abstract_wiring]
            for i in range(len(shape))
        ]
        small = sum(
            len(u) * k * prod(shape[j] for j in D) for u, k, D in zip(points, shape, parents)
        )
        if form == "auto":
            form = "full" if full <= max_entries else "product"
        needed = full if form == "full" else max(n, small)
        if needed > max_entries:
            raise ValueError(
                f"the finite network has {n} states and {full // n**2} inputs. In the form "
                f"{form!r} it needs {needed:.3g} numbers, more than max_entries: use coarser "
                "grids, or the relation without a finite network"
            )
        centers = []
        for p in self.pairs:
            lo, hi = p.cells.cell_boxes(np.arange(p.cells.n_cells))
            centers.append(0.5 * (lo + hi))
        tables = []
        for i, (p, D, U) in enumerate(zip(self.pairs, parents, points)):
            # the cells of the part and of those it listens to; the others do not matter
            size = [shape[j] for j in D]
            cells = dict(zip(D, np.unravel_index(np.arange(prod(size)), size)))
            states = [c[cells.get(j, np.zeros(prod(size), int))] for j, c in enumerate(centers)]
            w = self._signals(self.abstract_wiring, states)[i]
            T = np.stack([_landing(p, states[i], w, u) for u in U], axis=1)
            if form == "product":
                T = np.where(T <= drop, 0.0, T)
            tables.append(T.reshape(*size, len(U), -1))
        model = FactoredTransitions(
            tables, parents, rounding=False
        )  # Gaussian noise can always leave
        if form == "full":
            model = model.to_markov(drop, max_entries)
        cells = np.unravel_index(np.arange(n), shape)
        return model, np.hstack([c[q] for c, q in zip(centers, cells)])


def _landing(p: PartReduction, x, w, u) -> np.ndarray:
    """The probability of every cell of the part's grid, from the rows ``x``, ``w`` under ``u``."""
    s = p.abstract
    m = s.mean(x, w, np.broadcast_to(u, (len(x), s.n_u)))
    std = np.linalg.norm(s.G, axis=1)
    out = np.ones((len(x), 1))
    for i, edges in enumerate(p.cells.edges):
        law = GaussianNoise(std=std[i : i + 1])
        cell = law.box_probability(edges[:-1, None], edges[1:, None], m[:, i : i + 1])
        out = (out[:, :, None] * cell[:, None, :]).reshape(len(x), -1)
    return out


def _check_bound(sizes, pairs) -> None:
    for i, (size, p) in enumerate(zip(sizes, pairs, strict=True)):
        if np.any(p._input_term()) and size > p.input_bound * (1 + 1e-12):
            raise ValueError(f"part {i}: an abstract input is larger than input_bound")


def _input_points(inputs, pairs) -> list:
    if inputs is None or len(inputs) != len(pairs):
        raise ValueError("with grids, inputs is a list with the input points of every part")
    out = []
    for p, u in zip(pairs, inputs):
        u = np.asarray(u, float)
        u = u[:, None] if u.ndim == 1 and p.abstract.n_u == 1 else u
        if u.ndim != 2 or u.shape[1] != p.abstract.n_u or not len(u) or not np.isfinite(u).all():
            raise ValueError(f"the input points of a part are rows of {p.abstract.n_u} numbers")
        out.append(u)
    _check_bound([np.linalg.norm(u, axis=1).max() for u in out], pairs)
    return out


class _CenterOutput:
    """The output of the finite network: that of the centres of the cells."""

    __name__ = "center_output"

    def __init__(self, C, centers):
        self.C, self.centers = C, centers

    def __call__(self, q):
        q = np.asarray(q, np.int64)
        if np.any(q < 0) or np.any(q >= len(self.centers)):
            raise ValueError(
                "the outside of the grids has no output; for probabilities use "
                "coupling_compensator.robust_bounds"
            )
        q = q.reshape(q.shape[:-1]) if q.ndim and q.shape[-1] == 1 else q
        return self.centers[q] @ self.C.T

    def rows(self, q) -> np.ndarray:
        """The outputs of many states, one per row."""
        return self.centers[q] @ self.C.T


@dataclass(frozen=True, eq=False)
class NetworkWitness:
    """The relation :math:`\\|L_i (x_i - P_i \\hat x_i)\\| \\le r_i` for every part, with the joint
    law in which each part and its smaller model use the same noise (a
    :class:`~ddma.core.CoupledWitness`).

    Given a concrete step, the noise of each part is recovered from it (``R-0100``, item 3). With
    grids an abstract state is a number, with one more for the outside, which is related to every
    state. ``inputs``: the input points of every part, ``model``: the finite network (both None
    without grids)."""

    network: NetworkRelation
    inputs: list | None = None
    model: MarkovTransitions | FactoredTransitions | None = None
    name: str = field(default="network_shared_noise", init=False)

    def __post_init__(self):
        pairs = self.network.pairs
        inverse = []
        for p in pairs:
            G = p.concrete.G
            Gi = np.linalg.pinv(G, rcond=RANK_TOL)
            inverse.append((Gi, np.eye(G.shape[1]) - Gi @ G))
        object.__setattr__(self, "_inverse", inverse)
        object.__setattr__(self, "_x", _offsets([p.concrete.n_x for p in pairs]))
        object.__setattr__(self, "_u", _offsets([p.concrete.n_u for p in pairs]))
        if self.model is None:
            object.__setattr__(self, "_x_a", _offsets([p.abstract.n_x for p in pairs]))
            object.__setattr__(self, "_u_a", _offsets([p.abstract.n_u for p in pairs]))
        else:
            object.__setattr__(self, "_shape", tuple(p.cells.n_cells for p in pairs))
            object.__setattr__(self, "_cell", [CellOrOutside(p.cells) for p in pairs])

    @property
    def outside(self) -> int | None:
        """The abstract state for everything outside the grids; None without grids."""
        return None if self.model is None else int(np.prod(self._shape))

    def split(self, x_c) -> list:
        """The states of the parts of the concrete network (one point)."""
        x = np.ravel(np.asarray(x_c, float))
        return [x[s] for s in self._x]

    def points(self, x_a) -> list:
        """The states of the smaller models as vectors: the centres of their cells, or their
        parts of ``x_a`` itself."""
        if self.model is None:
            x = np.ravel(np.asarray(x_a, float))
            return [x[s] for s in self._x_a]
        return [
            self._center(p, q)
            for p, q in zip(
                self.network.pairs, np.unravel_index(int(np.ravel(x_a)[0]), self._shape)
            )
        ]

    def input_points(self, u_a) -> list:
        """The inputs of the smaller models as vectors."""
        if self.model is None:
            u = np.ravel(np.asarray(u_a, float))
            return [u[s] for s in self._u_a]
        at = np.unravel_index(int(np.ravel(u_a)[0]), [len(u) for u in self.inputs])
        return [u[k] for u, k in zip(self.inputs, at)]

    @staticmethod
    def _center(p, q) -> np.ndarray:
        lo, hi = p.cells.cell_boxes(np.array([q]))
        return 0.5 * (lo[0] + hi[0])

    def _near(self, i: int, x, z) -> bool:
        p, r = self.network.pairs[i], self.network.radii[i]
        return bool(p.distance(x, z) <= r * (1 + MEMBER_TOL) + p._rounding(x, z))

    def _join(self, cells) -> int:
        if any(q == n for q, n in zip(cells, self._shape)):
            return self.outside
        return int(np.ravel_multi_index(cells, self._shape))

    def contains(self, x_c, x_a) -> bool:
        """True when the two states are related."""
        if self.model is not None and int(np.ravel(x_a)[0]) == self.outside:
            return True
        return all(self._near(i, *v) for i, v in enumerate(zip(self.split(x_c), self.points(x_a))))

    def first_abstract_state(self, x_c):
        """The closest state of every smaller model, on a grid the cell of that point (moved into
        the grid); None when they are not related to ``x_c``. On a grid another cell may still be
        related."""
        out = []
        for i, (p, x) in enumerate(zip(self.network.pairs, self.split(x_c))):
            z = p._first @ x
            if self.model is not None:
                q = int(self._cell[i].abstract_state(np.clip(z, p.cells.lo, p.cells.hi)))
                z = self._center(p, q)
                out.append(q)
            else:
                out.append(z)
            if not self._near(i, x, z):
                return None
        return np.concatenate(out) if self.model is None else self._join(out)

    def next_abstract_state(self, rng, x_next, x_c, x_a, u_a, u_c):
        """A draw of the next abstract state given the concrete step (one point)."""
        if self.model is not None and int(np.ravel(x_a)[0]) == self.outside:
            return self.outside
        net = self.network
        x, z, u_a_i = self.split(x_c), self.points(x_a), self.input_points(u_a)
        w, w_a = net._signals(net.wiring, x), net._signals(net.abstract_wiring, z)
        u_c = np.ravel(np.asarray(u_c, float))
        out = []
        for i, p in enumerate(net.pairs):
            inverse, free = self._inverse[i]
            rest = self.split(x_next)[i] - p.concrete.mean(x[i], w[i], u_c[self._u[i]])
            noise = inverse @ rest + free @ rng.standard_normal(len(free))
            new = p.abstract.mean(z[i], w_a[i], u_a_i[i]) + p.abstract.G @ noise
            out.append(new if self.model is None else int(self._cell[i].abstract_state(new)))
        if self.model is None:
            return np.concatenate(out)
        q = self._join(out)
        # a cell whose probability was dropped, or is 0 in double precision, counts as outside
        k = int(np.ravel(x_a)[0]) * self.model.n_inputs + int(np.ravel(u_a)[0])
        return q if self.model.probability(k, q) > 0 else self.outside

    def sample_related(self, rng, x_c):
        """A random abstract state related to ``x_c``, often near the edge of the relation; None
        when none is found."""
        out = []
        for i, (p, x) in enumerate(zip(self.network.pairs, self.split(x_c))):
            z = p._first @ x
            left = (self.network.radii[i] * (1 - 1e-9)) ** 2 - float(p.distance(x, z)) ** 2
            found = None
            for _ in range(20 if left > 0 else 0):
                v = rng.standard_normal(z.size)
                size = np.linalg.norm(p._L @ (p.P @ v))  # orthogonal to the rest of the error
                far = 1.0 if rng.random() < 0.5 else rng.random()
                new = z + v * (np.sqrt(left) / size * far)
                if self.model is not None:
                    new = int(self._cell[i].abstract_state(new))
                    if new == self._shape[i] or not self._near(i, x, self._center(p, new)):
                        continue
                found = new
                break
            if found is None:
                return self.first_abstract_state(x_c)
            out.append(found)
        return np.concatenate(out) if self.model is None else self._join(out)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness",
            "name": self.name,
            "P": [p.P.tolist() for p in self.network.pairs],
            "M": [p.M.tolist() for p in self.network.pairs],
            "radii": self.network.radii.tolist(),
            "shape": None if self.model is None else list(self._shape),
        }


@dataclass(frozen=True, eq=False)
class NetworkInterface:
    """The interfaces of the parts side by side (:meth:`PartReduction.answer`). Part ``i`` needs its
    own two states and the signal :math:`\\hat w_i` of the network of smaller models."""

    witness: NetworkWitness
    name: str = field(default="network_interface", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The concrete input that answers ``u_a``; None in the state for the outside."""
        w = self.witness
        if w.model is not None and int(np.ravel(x_a)[0]) == w.outside:
            return None
        net, z = w.network, w.points(x_a)
        signals = net._signals(net.abstract_wiring, z)
        return np.concatenate(
            [
                p.answer(*v)
                for p, *v in zip(net.pairs, w.split(x_c), z, signals, w.input_points(u_a))
            ]
        )

    def to_dict(self) -> dict:
        """Plain-data form."""
        names = ("K", "Q", "R", "S", "L1", "L2")
        return {
            "type": "interface",
            "name": self.name,
            "parts": [
                {k: getattr(p, k).tolist() for k in names} for p in self.witness.network.pairs
            ],
        }
