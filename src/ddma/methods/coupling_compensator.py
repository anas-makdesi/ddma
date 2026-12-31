"""Finite and smaller models of a linear system with Gaussian noise, with a chosen trade between
the error of the output and the error of the probability (van Huijgevoort and Haesaert 2022,
roadmap M4.15; theory page ``R-0127``).

The concrete system and the model it is compared with,

.. math::

   x^+ = A x + B u + G w,\\ y = C x, \\qquad
   x_a^+ = A_a x_a + B_a u_a + G_a w_a + \\beta,\\ y_a = C_a x_a,

each have standard Gaussian noise. The model may be the system itself on a grid, where
:math:`\\beta` moves the next state to the centre of its cell, a system with fewer states, or both
at once. For the error :math:`e = x - P x_a` and the interface
:math:`u = R u_a + Q x_a + K e`,

.. math::

   e^+ = (A + B K) e + G (w - w_a) + (G - P G_a) w_a + (B R - P B_a) u_a - P \\beta .

Sharing one noise, :math:`w_a = w`, leaves the first term empty. The *coupling compensator* asks
instead for :math:`w - w_a = \\gamma` with :math:`\\gamma = F e`, which works like a second input
that pulls the two systems together. The best joint law of the two noises does this with
probability :math:`2 \\Phi(-\\|\\gamma\\| / 2)` (`vanhuijgevoort2020similarity`, Lemma 6), so a
strong pull costs probability and a weak one leaves a large error. With
:math:`e^\\top M e \\le \\varepsilon^2` kept invariant, this gives the relation
``"stochastic_simulation"`` with precision :math:`(\\varepsilon, \\delta)`.

- :func:`compensated_relation`: the smallest :math:`\\varepsilon` found for a given
  :math:`\\delta`, by semidefinite programs (Alg. 1), or the numbers for given matrices;
- :meth:`CompensatedRelation.as_abstraction`: the finite model, or the smaller system, with the
  relation and the joint law that a controller needs;
- :func:`robust_bounds`: bounds on the probability of a goal that pay :math:`\\delta` only until
  the goal is decided (`haesaert2018robust`, Thm. 4, and an upper bound). Without a grid, use
  :func:`ddma.core.probability_bounds` with a finite model of the smaller system. With a grid that
  function does not apply: it counts leaving the grid as a certain failure (sets are refused,
  masks are not).

Whatever produced the matrices, :math:`\\varepsilon` and :math:`\\delta` are computed again from
them. Rounding is not certified.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.capability import has
from ..core.finite_model.finite_stochastic import MarkovTransitions
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.random_abstraction import (
    CellOrOutside,
    CoupledWitness,
    FiniteStochasticDynamics,
    FiniteStochasticSystem,
    ProbabilityBounds,
    RememberingPolicy,
    _ask_probability,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import Box, FiniteSet
from ..core.goal.labels import box_tests
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds, ValueBounds
from ..core.relation.goals import Goal
from ..core.relation.relations import Distance, Precision, Relation
from ..core.system.stochastic import StochasticSystem
from .hierarchical_control import LinearInterface
from .linear_gaussian_reduction import (
    MEMBER_TOL,
    RANK_TOL,
    ROUND_TOL,
    LinearGaussianSystem,
    _factor,
    _given,
    _minimise,
    _pair,
    _quantile,
    _radius,
    _rank,
    _solves,
    matching_maps,
)

__all__ = [
    "CompensatedRelation",
    "CompensatedWitness",
    "GridInterface",
    "RobustBounds",
    "compensated_relation",
    "compensator_delta",
    "compensator_radius",
    "robust_bounds",
]

SOURCE = "vanhuijgevoort2020similarity"
_ROBUST = "haesaert2018robust"
_RESULT = "R-0127"
#: two terms of the error equation that agree up to this are taken as equal (a rounding error of
#: a matrix product is about 1e-15 of its terms)
SAME_TOL = 1e-13
#: relative tolerance of the radius when a ball is compared with a set
TIE_TOL = 1e-9


def compensator_delta(radius) -> float:
    """:math:`2 \\Phi(r / 2) - 1`: the probability that the best joint law of :math:`w` and
    :math:`w_a`, both :math:`N(0, I)`, misses :math:`w - w_a = \\gamma` when
    :math:`\\|\\gamma\\| = r` (`vanhuijgevoort2020similarity`, Lemma 6)."""
    from scipy.special import erf

    return float(erf(float(radius) / np.sqrt(8.0)))


def compensator_radius(delta) -> float:
    """The :math:`r` with ``compensator_delta(r) = delta`` (the source's eq. (19))."""
    from scipy.special import erfinv

    if not 0.0 <= delta < 1.0:
        raise ValueError("delta must lie in [0, 1)")
    return float(np.sqrt(8.0) * erfinv(float(delta)))


# ------------------------------------------------------------------ witness and interface


@dataclass(frozen=True, eq=False)
class CompensatedWitness:
    """:math:`R = \\{(x_a, x) : \\|L (x - P x_a)\\| \\le \\varepsilon\\}`, :math:`M = L^\\top L`,
    with the joint law of the next states that aims at :math:`w - w_a = F (x - P x_a)` (a
    :class:`~ddma.core.CoupledWitness`).

    Given the concrete noise :math:`w` and :math:`\\gamma`, the draw is :math:`w_a = w - \\gamma`
    with probability :math:`\\min(1, \\rho(w - \\gamma) / \\rho(w))`, :math:`\\rho` the density of
    :math:`N(0, I)`, and otherwise :math:`w` mirrored at the plane through 0 orthogonal to
    :math:`\\gamma` (``R-0127``, item 1). On a grid the abstract states are the numbers of the
    cells, each standing for its centre, and the last number is everything outside; that one is
    related to every state, as nothing is claimed about it.

    ``cells``: the grid, or None when the abstract system is continuous. ``inputs``: the input
    points behind the numbers of the abstract inputs (with ``cells``). ``model``: the finite
    model; a next cell to which it gives no probability counts as outside."""

    concrete: LinearGaussianSystem
    abstract: LinearGaussianSystem
    P: np.ndarray
    L: np.ndarray
    F: np.ndarray
    epsilon: float
    cells: Any = None
    inputs: Any = None
    model: Any = None
    name: str = field(default="compensated_noise", init=False)

    def __post_init__(self):
        G = self.concrete.noise_matrix
        U, s, Vt = np.linalg.svd(G, full_matrices=False)
        k = int(np.sum(s > RANK_TOL * max(s.max(initial=0.0), 1e-300)))
        object.__setattr__(self, "_pinv", (Vt[:k].T / s[:k]) @ U[:, :k].T)
        object.__setattr__(self, "_free", np.eye(G.shape[1]) - Vt[:k].T @ Vt[:k])
        object.__setattr__(self, "_first", np.linalg.pinv(self.L @ self.P) @ self.L)
        if self.cells is not None:
            lo, hi = self.cells.cell_boxes(np.arange(self.cells.n_cells))
            object.__setattr__(self, "_centers", 0.5 * (lo + hi))
            object.__setattr__(self, "_cell", CellOrOutside(self.cells))

    @property
    def outside(self) -> int | None:
        """The abstract state for everything outside the grid; None without a grid."""
        return None if self.cells is None else int(self.cells.n_cells)

    def point(self, x_a) -> np.ndarray:
        """The abstract state as a vector: the centre of a cell, or ``x_a`` itself."""
        if self.cells is None:
            return np.asarray(x_a, float)
        return self._centers[int(np.ravel(x_a)[0])]

    def distance(self, x_c, x_a):
        """:math:`\\|L (x - P x_a)\\|` for vectors ``x_a`` (per row)."""
        e = np.asarray(x_c, float) - np.asarray(x_a, float) @ self.P.T
        return np.linalg.norm(e @ self.L.T, axis=-1)

    def _near(self, x_c, z) -> bool:
        size = np.abs(np.asarray(x_c, float)) @ np.abs(self.L).T
        size = size + np.abs(np.asarray(z, float)) @ np.abs(self.L @ self.P).T
        rounding = ROUND_TOL * np.linalg.norm(size, axis=-1)
        return bool(np.all(self.distance(x_c, z) <= self.epsilon * (1 + MEMBER_TOL) + rounding))

    def contains(self, x_c, x_a) -> bool:
        """True when the two states are related."""
        if self.cells is not None and int(np.ravel(x_a)[0]) == self.outside:
            return True
        return self._near(x_c, self.point(x_a))

    def first_abstract_state(self, x_c):
        """The abstract state closest to ``x_c`` in the distance of the relation, on a grid the
        cell of that point (moved into the grid); None when it is not related to ``x_c``. On a
        grid another cell may still be related."""
        z = self._first @ np.asarray(x_c, float)
        if self.cells is None:
            return z if self._near(x_c, z) else None
        q = self._cell.abstract_state(np.clip(z, self.cells.lo, self.cells.hi))
        return q if self._near(x_c, self._centers[q]) else None

    def abstract_noise(self, rng, w, gamma):
        """A draw of :math:`w_a` given ``w``, for the wanted difference ``gamma``."""
        size2 = float(gamma @ gamma)
        if size2 == 0.0:
            return w
        along = float(gamma @ w)
        if np.log(1.0 - rng.random()) <= along - 0.5 * size2:
            return w - gamma
        return w - (2.0 * along / size2) * gamma

    def next_abstract_state(self, rng, x_next, x_c, x_a, u_a, u_c):
        """A draw of the next abstract state given the concrete step (one point): the concrete
        noise is recovered from it (``R-0100``, item 3), then :meth:`abstract_noise`."""
        if self.cells is not None and int(np.ravel(x_a)[0]) == self.outside:
            return self.outside
        A, B, _, _ = self.concrete.matrices
        F, H, _, Ga = self.abstract.matrices
        x_next, x_c, u_c = (np.ravel(np.asarray(v, float)) for v in (x_next, x_c, u_c))
        z = np.ravel(self.point(x_a))
        w = self._pinv @ (x_next - A @ x_c - B @ u_c) + self._free @ rng.standard_normal(
            Ga.shape[1]
        )
        w_a = self.abstract_noise(rng, w, self.F @ (x_c - self.P @ z))
        if self.cells is None:
            return F @ z + H @ np.ravel(np.asarray(u_a, float)) + Ga @ w_a
        p = int(np.ravel(u_a)[0])
        q = int(self._cell.abstract_state(F @ z + H @ self.inputs[p] + Ga @ w_a))
        if self.model is not None:
            ptr, idx, _ = self.model.table()
            k = int(np.ravel(x_a)[0]) * self.model.n_inputs + p
            row = idx[ptr[k] : ptr[k + 1]]
            at = int(np.searchsorted(row, q))
            if at == row.size or row[at] != q:
                return self.outside
        return q

    def sample_related(self, rng, x_c):
        """A random abstract state related to ``x_c``, often near the edge of the relation; None
        when none is found."""
        first = self.first_abstract_state(x_c)
        z = self._first @ np.asarray(x_c, float)
        e = self.L @ (np.asarray(x_c, float) - self.P @ z)
        left = (self.epsilon * (1 - 1e-9)) ** 2 - e @ e
        for _ in range(20):
            if left <= 0:
                break
            # L P v is orthogonal to e, as z is the closest point
            v = rng.standard_normal(z.size)
            d = np.linalg.norm(self.L @ (self.P @ v))
            if d == 0:
                break
            new = z + v * (np.sqrt(left) / d) * (1.0 if rng.random() < 0.5 else rng.random())
            if self.cells is None:
                return new
            q = self._cell.abstract_state(new)
            if q != self.outside and self._near(x_c, self._centers[q]):
                return q
        return first

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness",
            "name": self.name,
            "P": self.P.tolist(),
            "M": (self.L.T @ self.L).tolist(),
            "F": self.F.tolist(),
            "epsilon": float(self.epsilon),
            "shape": None if self.cells is None else [int(n) for n in self.cells.shape],
        }


@dataclass(frozen=True, eq=False)
class GridInterface:
    """:math:`u = R u_p + Q \\hat x_q + K (x - P \\hat x_q)` for the number ``q`` of a cell with
    centre :math:`\\hat x_q` and the number ``p`` of an input point; ``linear`` is the
    :class:`~ddma.methods.hierarchical_control.LinearInterface` behind it."""

    linear: LinearInterface
    centers: np.ndarray
    inputs: np.ndarray
    name: str = field(default="grid_interface", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The concrete input answering input number ``u_a`` in cell number ``x_a``; None in the
        state for the outside."""
        q = int(np.ravel(x_a)[0])
        if q >= len(self.centers):
            return None
        return self.linear.concrete_inputs(x_c, self.centers[q], self.inputs[int(np.ravel(u_a)[0])])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**self.linear.to_dict(), "name": self.name, "inputs": self.inputs.tolist()}


@dataclass(frozen=True, eq=False)
class _CenterOutput:
    """:math:`C_a \\hat x_q`; the outside has none."""

    C: np.ndarray
    centers: np.ndarray

    def __call__(self, q):
        q = int(np.ravel(q)[0])
        if q >= len(self.centers):
            raise ValueError(
                "the state for the outside of the grid is related to every state and has no "
                "output: use ddma.methods.coupling_compensator.robust_bounds"
            )
        return self.C @ self.centers[q]


# ------------------------------------------------------------------ the relation


@dataclass(frozen=True, eq=False)
class CompensatedRelation:
    """The relation between ``abstract`` (on the grid ``cells``, if given) and ``concrete``,
    computed from the matrices: from every related pair the next pair is related with
    probability at least :math:`1 - \\delta`.

    - ``delta_coupling``: probability that the two noises do not differ by :math:`F e`;
      ``delta_noise``: probability that the noise that enters the error leaves the ball it is
      bounded by; :attr:`delta` is their sum;
    - ``multipliers``: ``(lambda, a, b)`` that prove :math:`\\varepsilon` (``R-0127``, item 3);
    - ``feedback``: the largest :math:`|K_i e|` per input over the relation."""

    concrete: LinearGaussianSystem
    abstract: LinearGaussianSystem
    cells: Any
    P: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    K: np.ndarray
    F: np.ndarray
    M: np.ndarray
    epsilon: float
    delta_coupling: float
    delta_noise: float
    multipliers: tuple
    feedback: np.ndarray

    @property
    def delta(self) -> float:
        """:math:`\\delta`, the failure probability per step."""
        return min(self.delta_coupling + self.delta_noise, 1.0)

    def as_abstraction(
        self, inputs=None, *, drop: float = 0.0, chunk: int = 4_000_000
    ) -> Abstraction:
        """The :class:`~ddma.core.Abstraction` with relation kind ``"stochastic_simulation"`` and
        Euclidean output distance.

        With a grid the abstract system is a finite model with one distribution per cell and
        input, that of the abstract system started at the centre of the cell:

        - ``inputs``: the abstract inputs, a :class:`~ddma.core.FinitePointPartition` or rows
          of points. An input is enabled in a cell when the concrete input stays in its set for
          every related state. The input set of ``abstract`` must contain them;
        - ``drop``: landing probabilities below this are moved to the state for the outside,
          which saves memory. Lower bounds stay valid (``R-0127``, item 5);
        - ``chunk``: how many (pair, cell) entries are computed at once.

        Without a grid the abstract system is ``abstract`` itself and ``inputs`` is not used:
        build a grid model of it and give it to :func:`ddma.core.probability_bounds` as
        ``model``."""
        linear = LinearInterface(self.R, self.Q, self.K, self.P)
        L = _factor(self.M)
        parts = (self.concrete, self.abstract, self.P, L, self.F, self.epsilon)
        if self.cells is None:
            if inputs is not None:
                raise ValueError("inputs are for a relation with a grid (cells)")
            witness, interface = CompensatedWitness(*parts), linear
            abstract = self.abstract.system
        else:
            points = _input_points(inputs, self.abstract.nominal.input_space)
            model = self._model(points, float(drop), int(chunk))
            witness = CompensatedWitness(*parts, self.cells, points, model)
            interface = GridInterface(linear, witness._centers, points)
            abstract = FiniteStochasticSystem(
                model,
                output_space=self.concrete.system.output_space,
                output_map=_CenterOutput(self.abstract.nominal.C, witness._centers),
            )
        relation = Relation(
            "stochastic_simulation",
            left="abstract",
            output_match=Distance(norm="2"),
            precision=Precision(self.epsilon, self.delta),
            witness=witness,
            interface=interface,
        )
        guarantee = Guarantee(
            RelationHolds(relation),
            assumptions=(
                Assumption(
                    "gaussian_noise",
                    "the noise of the concrete system is N(0, I), independent over time, and "
                    "enters through the given matrix",
                ),
                Assumption(
                    "rounding",
                    "epsilon, delta and the landing probabilities are computed in double precision",
                    certified=False,
                ),
            ),
            sources=(Citation(SOURCE, "Lemma 6, Thms. 8, 9, Sec. 5"),),
            results=(_RESULT,),
            note="the outside of the grid is related to every state and has no output",
        )
        method = Method(
            "ddma.coupling_compensator",
            sources=(Citation(SOURCE, "Alg. 1"),),
            parameters={
                "delta_coupling": self.delta_coupling,
                "delta_noise": self.delta_noise,
                "drop": float(drop),
            },
        )
        return Abstraction(self.concrete.system, abstract, relation, (guarantee,), method)

    def _model(self, points, drop: float, chunk: int) -> MarkovTransitions:
        """The law of the next cell from the centre of every cell under every enabled input."""
        if not isinstance(self.abstract.system, StochasticSystem):
            raise ValueError("the abstract system has no noise: use a method for such systems")
        if not 0.0 <= drop < 1.0:
            raise ValueError("drop must lie in [0, 1)")
        X = self.cells
        lo, hi = X.cell_boxes(np.arange(X.n_cells))
        centers = 0.5 * (lo + hi)
        # the noise of the coordinates is independent (landing_probability refuses other laws), so
        # the probability of a cell is the product over the axes
        slabs = []
        for i, e in enumerate(X.edges):
            a = np.full((e.size - 1, X.ndim), -np.inf)
            b = -a
            a[:, i], b[:, i] = e[:-1], np.append(np.nextafter(e[1:-1], -np.inf), e[-1])
            slabs.append((a, np.maximum(a, b)))
        n_p = len(points)
        pairs = np.flatnonzero(self._enabled(centers, points))
        count = np.zeros((X.n_cells + 1) * n_p, np.int64)
        idx, prob = [], []
        for part in np.array_split(pairs, max(1, int(np.ceil(pairs.size * len(lo) / chunk)))):
            if not part.size:
                continue
            x, u = centers[part // n_p], points[part % n_p]
            row = np.ones((part.size, 1))
            for slab in slabs:
                p = np.asarray(self.abstract.system.landing_probability(x, u, slab), float)
                row = (row[:, :, None] * p[:, None, :]).reshape(part.size, -1)
            row[row <= drop] = 0.0
            row = np.column_stack([row, np.maximum(1.0 - row.sum(axis=1), 0.0)])
            k, col = np.nonzero(row)
            count[part] = np.bincount(k, minlength=part.size)
            idx.append(col)
            prob.append(row[k, col])
        return MarkovTransitions(
            n_p,
            np.append(0, np.cumsum(count)),
            np.concatenate(idx) if idx else np.zeros(0, np.int64),
            np.concatenate(prob) if prob else np.zeros(0),
        )

    def _enabled(self, centers, points) -> np.ndarray:
        """``(cells, inputs)``: whether :math:`R u_p + Q \\hat x_q + K e` stays in the concrete
        input set for every error :math:`e` of the relation."""
        U = self.concrete.nominal.input_space
        u = (centers @ self.Q.T)[:, None] + (points @ self.R.T)[None]
        if isinstance(U, Box):
            slack = 1e-9 * (1.0 + np.abs(u))
            return np.all(
                (u - self.feedback >= U.lo - slack) & (u + self.feedback <= U.hi + slack), axis=2
            )
        if isinstance(U, FiniteSet) and not np.any(self.feedback):
            gap = np.abs(u[:, :, None] - U.points)
            return np.any(np.all(gap <= 1e-9 * (1.0 + np.abs(U.points)), axis=3), axis=2)
        raise TypeError("the concrete input set must be a Box, or a finite set when K = 0")


def _input_points(inputs, space) -> np.ndarray:
    if inputs is None:
        raise ValueError("give inputs: the points of the abstract input set to use")
    if isinstance(inputs, FinitePointPartition):
        inputs = inputs.set.points
    points = np.asarray(inputs, float)
    points = points[:, None] if points.ndim == 1 else points
    if points.ndim != 2 or not len(points) or not np.all(np.isfinite(points)):
        raise ValueError("inputs must be rows of finite points")
    if not isinstance(space, (Box, FiniteSet)):
        raise TypeError("the input set of the abstract system must be a Box or a FiniteSet")
    if points.shape[1] != space.dim:
        raise ValueError(f"the inputs must have dimension {space.dim}")
    if isinstance(space, Box):
        slack = 1e-9 * (1.0 + np.abs(points))
        ok = np.all((points >= space.lo - slack) & (points <= space.hi + slack))
    else:
        gap = np.abs(points[:, None] - space.points) <= 1e-9 * (1.0 + np.abs(space.points))
        ok = np.all(np.any(np.all(gap, axis=2), axis=1))
    if not ok:
        raise ValueError("an input lies outside the input set of the abstract system")
    return points


def _corners(cells) -> np.ndarray:
    """Half of the corners of the box of all :math:`\\beta` (the others are their negatives, which
    give the same condition). Without a grid: no rows."""
    if cells is None:
        return np.zeros((0, 0))
    lo, hi = cells.cell_boxes(np.arange(cells.n_cells))
    half = 0.5 * (hi - lo).max(axis=0)
    signs = np.stack(np.meshgrid(*[[1.0, -1.0]] * half.size, indexing="ij"), -1)
    return (signs.reshape(-1, half.size) * half)[: 2 ** (half.size - 1)]


def _difference(X1, Y1, X2, Y2) -> np.ndarray:
    """:math:`X_1 Y_1 - X_2 Y_2`, with entries that are rounding of their own terms set to
    zero."""
    out = X1 @ Y1 - X2 @ Y2
    size = np.abs(X1) @ np.abs(Y1) + np.abs(X2) @ np.abs(Y2)
    return np.where(np.abs(out) <= SAME_TOL * size, 0.0, out)


def _smallest_epsilon(S, D, U, corners, c_w: float, c_u: float) -> tuple:
    """``(epsilon, (lambda, a, b))``: the smallest

    .. math:: \\varepsilon^2 = \\frac{a c_w + b c_u + \\max_l b_l^\\top (I - S S^\\top / \\lambda -
       D D^\\top / a - U U^\\top / b)^{-1} b_l}{1 - \\lambda}

    found (``R-0127``, item 3), with :math:`b_l` the rows of ``corners``. The cost is
    quasiconvex in the multipliers, and any multipliers with a positive definite matrix are
    valid, whether or not they are the best."""
    from scipy.optimize import minimize

    rho2 = float(np.linalg.eigvalsh(S @ S.T)[-1])
    if rho2 >= 1.0:
        raise ValueError("the error does not contract in the norm of M")
    if np.any(D) and not np.isfinite(c_w):
        raise ValueError(
            "the noise of the two systems enters the error with different matrices: give "
            "delta_noise > 0, the probability with which it may leave a ball"
        )
    if np.any(U) and not np.isfinite(c_u):
        raise ValueError("the input of the abstract system matters, so its set must be bounded")
    use = [bool(np.any(D)) and c_w > 0, bool(np.any(U)) and c_u > 0]
    corners = corners if np.any(corners) else np.zeros((0, len(S)))
    if not (any(use) or len(corners)):
        return 0.0, (rho2, 0.0, 0.0)
    n = len(S)
    parts = [(D @ D.T, c_w), (U @ U.T, c_u)]
    if rho2 <= 1e-26:  # the error is forgotten in one step: lambda = 0
        S, rho2 = np.zeros_like(S), 0.0
    free = rho2 > 0

    def split(v):
        """Multipliers from numbers without limits: lambda in (rho2, 1), a and b positive."""
        lam = rho2 + (1.0 - rho2) / (1.0 + np.exp(-v[0])) if free else 0.0
        rest, out = list(v[int(free) :]), []
        for on in use:
            out.append(float(np.exp(rest.pop(0))) if on else 0.0)
        return lam, out[0], out[1]

    def cost(v):
        with np.errstate(over="ignore"):
            lam, a, b = split(v)
        if not (lam < 1.0 and np.isfinite(a) and np.isfinite(b)):
            return np.inf
        W = np.eye(n) - (S @ S.T / lam if free else 0.0)
        value = 0.0
        for on, m, (X, c) in zip(use, (a, b), parts):
            if on:
                if m <= 0:
                    return np.inf
                W = W - X / m
                value += m * c
        w, V = np.linalg.eigh(W)
        if w[0] <= 1e-13:
            return np.inf
        if len(corners):
            value += float(np.max(np.sum((corners @ V) ** 2 / w, axis=1)))
        return value / (1.0 - lam)

    k = int(free) + sum(use)
    if k == 0:
        return float(np.sqrt(cost(np.zeros(0)))), (0.0, 0.0, 0.0)
    best = None
    size = [float(np.log(np.linalg.eigvalsh(X)[-1])) for on, (X, _) in zip(use, parts) if on]
    # starts with lambda in different places and a, b large enough for a valid point
    for s in (-3.0, 0.0, 3.0) if free else (0.0,):
        lam = rho2 + (1.0 - rho2) / (1.0 + np.exp(-s)) if free else 0.0
        room = np.log(3.0 / (1.0 - rho2 / lam)) if free else np.log(3.0)
        v = np.array([s] * int(free) + [z + room for z in size])
        for _ in range(3):  # restarts, as the simplex can shrink too early
            out = minimize(
                cost,
                v,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-15, "maxiter": 2000},
            )
            v = out.x
        if best is None or out.fun < best.fun:
            best = out
    if not np.isfinite(best.fun):
        raise ValueError("no multipliers found for these matrices")
    return float(np.sqrt(best.fun)), tuple(map(float, split(best.x)))


def _optimise(concrete, abstract, corners, P, K, R, F, r, c_w, c_u, limit) -> tuple:
    """``(M, K, R, F)`` with a small :math:`\\varepsilon`, by one semidefinite program per value of
    :math:`\\lambda` (the source's (20) and (29), scaled so that the variable is
    :math:`X = \\varepsilon^2 M^{-1}`; ``R-0127``, item 4)."""
    try:
        import cvxpy as cp
    except ImportError as err:
        raise ImportError(
            "finding M needs CVXPY (pip install 'ddma[sdp]'); or give F, K, R and M"
        ) from err
    A, B, C, G = concrete.matrices
    _, H, _, Ga = abstract.matrices
    n, m, d, p, q = A.shape[0], B.shape[1], G.shape[1], C.shape[0], H.shape[1]
    D = _difference(G, np.eye(d), P, Ga)
    X = cp.Variable((n, n), symmetric=True)
    rules = []
    if F is not None:
        Y = F @ X
    elif r > 0:
        Y = cp.Variable((d, n))
        big = cp.bmat([[r**2 * X, Y.T], [Y, np.eye(d)]])
        rules.append(0.5 * (big + big.T) >> 0)
    else:
        Y = np.zeros((d, n))
    KX = cp.Variable((m, n)) if K is None else K @ X
    if limit is not None and K is None:
        for i in range(m):
            row = KX[i : i + 1, :]
            big = cp.bmat([[X, row.T], [row, np.array([[(limit[i] * (1 - 1e-5)) ** 2]])]])
            rules.append(0.5 * (big + big.T) >> 0)
    Rv = cp.Variable((m, q)) if R is None else R
    a, b, c, s = (cp.Variable(nonneg=True) for _ in range(4))
    lam = cp.Parameter(nonneg=True)
    U = B @ Rv - P @ H
    step = A @ X + B @ KX + G @ Y
    columns = [(step, lam * X)]
    use_w = bool(np.any(D)) and c_w > 0
    use_u = R is None or np.any(_difference(B, R, P, H))
    if use_w:
        columns.append((D, a * np.eye(d)))
    if use_u:
        columns.append((U, b * np.eye(q)))
    for corner in corners @ P.T if len(corners) else [None]:
        cols = columns + ([] if corner is None else [(corner[:, None], cp.reshape(c, (1, 1), "C"))])
        sizes = [v[1].shape[0] for v in cols]
        rows = [[X] + [v[0] for v in cols]]
        for i, (left, block) in enumerate(cols):
            rows.append(
                [left.T]
                + [block if i == j else np.zeros((sizes[i], sizes[j])) for j in range(len(cols))]
            )
        big = cp.bmat(rows)
        rules.append(0.5 * (big + big.T) >> 0)
    budget = c if len(corners) else 0.0
    budget = budget + (a * c_w if use_w else 0.0) + (b * c_u if use_u else 0.0)
    rules.append(budget <= 1 - lam)
    above = cp.bmat([[s * np.eye(p), C @ X], [(C @ X).T, X]])
    rules.append(0.5 * (above + above.T) >> 0)
    problem = cp.Problem(cp.Minimize(s), rules)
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
        Xv = 0.5 * (X.value + X.value.T)
        w = np.linalg.eigvalsh(Xv)
        if w[0] <= 1e-12 * w[-1]:
            return np.inf
        Mi = np.linalg.inv(Xv)
        gains = (
            KX.value @ Mi if K is None else K,
            Rv.value if R is None else R,
            F if F is not None else (Y.value @ Mi if r > 0 else Y),
        )
        found[v] = (0.5 * (Mi + Mi.T), *gains)
        return float(s.value)

    # lambda = 1 - 10^(-t), as an error that shrinks slowly needs lambda close to 1
    _, best = _minimise(lambda t: cost(1.0 - 10.0**-t), 0.0, 6.0, 15, rounds=4)
    if best is None:
        raise ValueError(
            "no invariant ellipsoid found: allow a larger delta, or K when the error can only be "
            "corrected through the input (or the error shrinks too slowly for the solver)"
        )
    return found[1.0 - 10.0**-best]


def compensated_relation(
    concrete: LinearGaussianSystem, abstract: LinearGaussianSystem | None = None, *, cells=None,
    delta: float | None = None, delta_noise: float = 0.0, P=None, Q=None, R=None, K=None, F=None,
    M=None, feedback_limit=None,
) -> CompensatedRelation:  # fmt: skip
    """The relation of the module docstring between ``abstract``, on the grid ``cells`` if one is
    given, and ``concrete``.

    - ``abstract``: the smaller system; None for the concrete system itself (then
      :math:`P = R = I`, :math:`Q = K = 0` unless given, as in Sec. 4 of the source);
    - ``cells``: a :class:`~ddma.core.RectangularPartition` of states of the abstract system;
      None compares with the continuous abstract system (Sec. 5);
    - ``delta``: the failure probability per step that the coupling of the noises may use; the
      smallest :math:`\\varepsilon` found for it is returned. 0 shares one noise. The result
      states the :math:`\\delta` its matrices need, up to the accuracy of the solver the given
      one or less;
    - ``delta_noise``: the probability per step with which the noise may leave the ball for which
      :math:`\\varepsilon` holds; needed only when :math:`G \\ne P G_a`. It is added to
      ``delta``;
    - ``P``, ``Q``: default :func:`~ddma.methods.linear_gaussian_reduction.matching_maps`;
    - ``F``: the compensator, instead of ``delta``; ``K``, ``R``: gains of the interface. What is
      not given is optimised together with ``M`` (needs CVXPY);
      When :math:`B R = P B_a` has a solution (up to rounding), the smallest one is taken as
      ``R``, which is best for :math:`\\varepsilon`. It can leave less room in a bounded concrete
      input set than another ``R``;
    - ``M`` (with ``F``, ``K`` and ``R``): the shape of the relation, positive definite. It is
      scaled to the smallest multiple with :math:`M \\succeq C^\\top C`;
    - ``feedback_limit``: a bound per input on :math:`|K_i e|` for the search of ``K``, to leave
      room in a bounded concrete input set.

    A bounded concrete input set needs ``cells``: the finite model then leaves out inputs that
    could leave it. Without a grid the concrete system must have unlimited inputs."""
    same = abstract is None
    abstract = concrete if same else abstract
    _pair(concrete, abstract)
    A, B, C, G = concrete.matrices
    n, m = B.shape
    r, q = abstract.nominal.B.shape
    d = G.shape[1]
    if same:
        P, Q = (np.eye(n) if P is None else P), (np.zeros((m, n)) if Q is None else Q)
        R, K = (np.eye(m) if R is None else R), (np.zeros((m, n)) if K is None else K)
    if (P is None) != (Q is None):
        raise ValueError("give both P and Q, or neither")
    if P is None:
        P, Q = matching_maps(concrete, abstract)
    P, Q = _given(P, (n, r), "P"), _given(Q, (m, r), "Q")
    if not _solves(concrete, abstract, P, Q):
        raise ValueError("P A_a = A P + B Q and C_a = C P do not hold (relative tolerance 1e-9)")
    if cells is None:
        space = concrete.nominal.input_space
        if not isinstance(space, Box) or np.any(np.isfinite([space.lo, space.hi])):
            raise ValueError("without cells the concrete system must have unlimited inputs")
    elif not isinstance(cells, RectangularPartition) or cells.lo.size != r:
        raise TypeError(f"cells must be a RectangularPartition of dimension {r}")
    if (delta is None) == (F is None):
        raise ValueError("give either delta or the compensator F")
    if not 0.0 <= delta_noise < 1.0:
        raise ValueError("delta_noise must lie in [0, 1)")
    radius = None if delta is None else compensator_radius(delta)
    F = None if F is None else _given(F, (d, n), "F")
    K = None if K is None else _given(K, (m, n), "K")
    R = None if R is None else _given(R, (m, q), "R")
    if R is None:  # R enters through B R - P B_a alone, so an R that makes it zero is best
        PB = P @ abstract.nominal.B
        terms = np.abs(P) @ np.abs(abstract.nominal.B)
        size = np.maximum(np.abs(B).max(axis=1), terms.max(axis=1))[:, None]
        size[size == 0] = 1.0  # rows in one scale: the states may have very different units
        exact = np.linalg.lstsq(B / size, PB / size)[0]
        if not np.any(_difference(B, exact, P, abstract.nominal.B)):
            R = exact
    if feedback_limit is not None:
        feedback_limit = np.broadcast_to(np.asarray(feedback_limit, float), (m,))
        if not (np.all(feedback_limit > 0) and np.all(np.isfinite(feedback_limit))):
            raise ValueError("feedback_limit must be positive")
        if K is not None:
            raise ValueError("feedback_limit is for the search of K")
    corners = _corners(cells)
    space = abstract.nominal.input_space
    if isinstance(space, FiniteSet):
        c_u = float(np.max(np.sum(space.points**2, axis=1)))
    else:
        c_u = _radius(abstract) ** 2
    if M is None:
        dof = _rank(_difference(G, np.eye(d), P, abstract.noise_matrix))
        c_w = _quantile(delta_noise, dof) if dof else 0.0
        if not np.isfinite(c_w):
            raise ValueError(
                "the noise matrices differ (G and P G_a): give delta_noise > 0, or a more exact P "
                "and Q if they should be equal"
            )
        if not np.isfinite(c_u) and (R is None or np.any(_difference(B, R, P, abstract.nominal.B))):
            raise ValueError("the input set of the abstract system must be bounded")
        c_bound = c_u if np.isfinite(c_u) else 0.0
        args = (corners, P, K, R, F, radius, c_w, c_bound, feedback_limit)
        M, K, R, F = _optimise(concrete, abstract, *args)
    elif F is None or K is None or R is None:
        raise ValueError("a given M needs F, K and R")
    M = _given(M, (n, n), "M")
    M = 0.5 * (M + M.T)
    w = np.linalg.eigvalsh(M)
    if w[0] <= 1e-13 * w[-1]:
        raise ValueError("M must be positive definite")
    size = np.linalg.norm(C @ np.linalg.inv(_factor(M)), 2)
    if size == 0:
        raise ValueError("the output matrix C is zero")
    M = M * size**2  # the least multiple with M >= C'C; the set of related pairs is the same
    L = _factor(M)
    Li = np.linalg.inv(L)
    S = L @ (A + B @ K + G @ F) @ Li
    D = L @ _difference(G, np.eye(d), P, abstract.noise_matrix)
    V = L @ _difference(B, R, P, abstract.nominal.B)
    if np.linalg.norm(S) <= 1e-13 * np.linalg.norm(L @ A) * np.linalg.norm(Li):
        S = np.zeros_like(S)
    dof = _rank(D)
    c_w = _quantile(delta_noise, dof) if dof else 0.0
    b = corners @ (L @ P).T if len(corners) else np.zeros((0, n))
    epsilon, multipliers = _smallest_epsilon(S, D, V, b, c_w, c_u)
    epsilon *= 1.0 + 1e-12  # the last digits of the search
    return CompensatedRelation(
        concrete, abstract, cells, P, Q, R, K, F, M, epsilon,
        compensator_delta(epsilon * np.linalg.norm(F @ Li, 2)),
        float(delta_noise) if dof else 0.0, multipliers,
        epsilon * np.linalg.norm(K @ Li, axis=1),
    )  # fmt: skip


# ------------------------------------------------------------------ bounds


@dataclass(frozen=True, eq=False)
class RobustBounds(ProbabilityBounds):
    """What :func:`robust_bounds` returns. ``lower`` and ``upper`` are per abstract state, for the
    worst related first state (for ``lower``, one whose output is not on the boundary of
    ``avoid``). :meth:`at` is sharper and has no such exception: it reads the known first state
    itself, so it is 1 in the target and 0 where the goal is lost.

    ``open_lower`` and ``open_upper``: the bounds per abstract state for a first state at which
    the goal is still open; ``sets``: ``(safe, target, avoid)`` as given."""

    open_lower: np.ndarray = None
    open_upper: np.ndarray = None
    sets: tuple = (None, None, None)

    def at(self, x) -> tuple:
        """``(lower, upper)`` at the state ``x`` (or at each row of ``x``); (0, 1) when the goal
        is open and the witness's ``first_abstract_state`` finds no related abstract state."""
        x = np.asarray(x, float)
        if x.ndim > 1:
            pairs = np.array([self.at(row) for row in x], float).reshape(-1, 2)
            return pairs[:, 0], pairs[:, 1]
        y = np.ravel(self.controller.abstraction.concrete.output(x))[None]
        safe, target, avoid = (
            None if A is None else bool(box_tests(A, y, y)[0][0]) for A in self.sets
        )
        if avoid or safe is False:
            return 0.0, 0.0
        if target or (target is None and self.horizon == 0):
            return 1.0, 1.0
        q = int(self.controller.model_state(x))
        return (0.0, 1.0) if q < 0 else (float(self.open_lower[q]), float(self.open_upper[q]))


def _output_has_density(witness, eps) -> bool:
    """Whether the noise reaches every direction of the concrete output, with a spread that is
    large beside the tolerance ``TIE_TOL * eps``. The output is then on (or that close to) the
    boundary of a box or a union of boxes with probability 0 (below 1e-6 per face)."""
    system = getattr(witness, "concrete", None)
    if not isinstance(system, LinearGaussianSystem):
        return False
    CG = system.nominal.C @ system.noise_matrix
    if _rank(CG) < CG.shape[0]:
        return False
    spread = np.linalg.svd(CG, compute_uv=False)[-1]
    return spread >= 1e6 * TIE_TOL * np.max(eps)


def robust_bounds(
    abstraction: Abstraction, horizon: int, *, safe=None, target=None, avoid=None, recovery=None,
    specification: str = "",
) -> RobustBounds:  # fmt: skip
    """Bounds on the probability of a goal within ``horizon`` steps, and the controller of the
    lower one, for a finite model in the relation ``"stochastic_simulation"``.

    The goals are those of :func:`ddma.core.probability_bounds`; sets are sets of concrete
    outputs. That function subtracts :math:`1 - (1 - \\delta)^N`. This one takes
    :math:`\\delta` inside the recursion (`haesaert2018robust`, (29)),

    .. math:: W_k(q) = \\max_p \\max\\Bigl(0, \\sum_{q'} \\kappa(q' \\mid q, p) V_{k-1}(q') -
       \\delta\\Bigr),

    where :math:`V_k` is 1 where the ball of radius :math:`\\varepsilon` around the output is in the
    target, 0 where it meets the forbidden set, and :math:`W_k` elsewhere. A run whose goal is
    decided pays nothing more, so for goals that are reached early the number is much larger. The
    upper bound adds :math:`\\delta` and reads the sets the other way round (``R-0127``, item 6;
    not Thm. 5 of the source, which is about all controllers and needs the relation in the other
    direction). It holds for
    every controller that answers enabled abstract inputs through the interface while the two are
    related, with any continuation after that, and gives 1 outside the grid and where no input is
    enabled.

    For staying in ``safe`` the lower bound is about :math:`1 - N \\delta` at most, slightly less
    than :math:`(1 - \\delta)^N`.

    A ball that only touches ``avoid``, up to :math:`10^{-9} \\varepsilon`, does not count as
    meeting it when the noise spreads the output by at least :math:`10^{-3} \\varepsilon` in every
    direction: the output then hits the boundary of ``avoid`` with probability 0. Otherwise it
    counts.

    For ``target`` the lower bound also holds without a time limit."""
    r = abstraction.relation
    if r is None or r.kind != "stochastic_simulation":
        raise ValueError("robust_bounds needs a stochastic_simulation relation")
    if not has(r.witness, CoupledWitness) or not has(
        abstraction.abstract, FiniteStochasticDynamics
    ):
        raise TypeError("robust_bounds needs a finite model and a witness with a joint law")
    if (
        not isinstance(r.output_match, Distance)
        or getattr(r.output_match.metric, "name", "") != "norm"
    ):
        raise TypeError("robust_bounds needs outputs compared in a norm")
    if target is None and (safe is None or avoid is not None):
        raise ValueError("give safe, or target with or without avoid and safe")
    if horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    N, delta = int(horizon), float(r.precision.delta)
    _ask_probability(Goal("safety" if target is None else "reach_avoid", horizon=N), abstraction)
    model = abstraction.abstract.stochastic_transitions()
    n, acts = model.n_states, np.asarray(model.can_act, bool)
    known = np.arange(n) != getattr(r.witness, "outside", None)  # the outside has no output
    rows = getattr(abstraction.abstract.output_map, "rows", None)  # many states at once
    y = np.flatnonzero(known)
    y = (
        np.array([np.ravel(abstraction.abstract.output(q)) for q in y], float)
        if rows is None
        else rows(y)
    )
    eps = np.asarray(r.precision.epsilon, float)

    def tests(A, default, radius):
        if A is None:
            return np.full(n, default), np.full(n, default)
        inside, meeting = np.zeros(n, bool), np.ones(n, bool)
        inside[known], meeting[known] = box_tests(A, y - radius, y + radius)
        return inside, meeting

    large = eps * (1 + TIE_TOL)
    ties = eps * (1 - TIE_TOL) if _output_has_density(r.witness, eps) else large
    (S_in, _), (_, S_out) = tests(safe, True, ties), tests(safe, True, large)
    (T_in, _), (_, T_out) = tests(target, False, ties), tests(target, False, large)
    (_, A_out), (A_in, _) = tests(avoid, False, ties), tests(avoid, False, large)
    lost, surely_lost = A_out | ~S_in | ~known, A_in | ~S_out
    asked = np.flatnonzero(acts)
    last = float(target is None)  # staying safe is done after the last step
    policy = np.full((N, n), -1, np.int32)
    low, high = np.full(n, last), np.full(n, last)
    for k in range(N):
        V = np.where(lost, 0.0, np.where(T_in, 1.0, low))
        best, value = model.best_input(V, asked), np.full(n, -np.inf)
        policy[N - 1 - k, asked], value[asked] = best.inputs, best.mean
        low = np.clip(value - delta, 0.0, 1.0)
        V = np.where(surely_lost, 0.0, np.where(T_out | ~known, 1.0, high))
        value = np.ones(n)
        value[asked] = model.highest_mean(V, asked)
        high = np.clip(value + delta, 0.0, 1.0)
    low, high = np.where(known, low, 0.0), np.where(known, high, 1.0)
    lower = np.where(lost, 0.0, np.where(T_in, 1.0, low))
    upper = np.where(surely_lost, 0.0, np.where(T_out, 1.0, high))
    guarantee = Guarantee(
        ValueBounds(
            specification or ("safety" if target is None else "reach-avoid"),
            N,
            "for runs that start in a pair of related states; upper bound: for controllers that "
            "remember the abstract state and, while the two are related and an abstract input is "
            "enabled, answer one through the interface",
        ),
        sources=(Citation(_ROBUST, "eq. (29), Thm. 4 (lower bound)"),),
        depends_on=abstraction.guarantees,
        results=(_RESULT, "R-0100"),
        note="the controller sees the exact state; noise independent over time; not rounded "
        "outward",
    )
    controller = RememberingPolicy(abstraction, guarantee, policy, recovery=recovery)
    return RobustBounds(lower, upper, controller, guarantee, N, low, high, (safe, target, avoid))
