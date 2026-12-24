"""Finite random models whose input is a vector from a continuous set (Delimpaltadakis,
Lahijanian, Mazo and Laurenti 2023, wave 9 #176, M4.23).

In a *continuous-action interval Markov decision process* (`delimpaltadakis2023interval`,
Def. 2.1) the input :math:`a` ranges over a compact convex set :math:`\\mathcal A \\subset
\\mathbb R^m` and the bounds on the probability of each next state are functions of it:

.. math:: \\Gamma(q, a) = \\{\\gamma : \\check P(q, a, q') \\le \\gamma(q') \\le
          \\hat P(q, a, q'), \\ \\textstyle\\sum_{q'} \\gamma(q') = 1\\}.

One step of value iteration needs :math:`\\max_{a \\in \\mathcal A} \\underline m(a)` with the
lowest mean :math:`\\underline m(a) = \\min_{\\gamma \\in \\Gamma(q, a)} \\sum_{q'} \\gamma(q')
V(q')`. With the states sorted so that :math:`V(q_1) \\ge V(q_2) \\ge \\dots`,

.. math:: \\underline m(a) = \\max_j g_j(a), \\qquad g_j(a) = V(q_j)
          + \\sum_{i < j} (V(q_i) - V(q_j)) \\check P(q, a, q_i)
          + \\sum_{i > j} (V(q_i) - V(q_j)) \\hat P(q, a, q_i)

(Thm. 3.2 of the source), so the max-min problem is one maximisation per state :math:`q_j`.
How hard these are depends on the ``shape`` of the bounds:

``"linear"``
    both bounds affine in :math:`a`. On a polytope some vertex is optimal (Cor. 3.4);
``"convex_concave"``
    lower bounds convex, upper bounds concave. On a polytope some vertex is optimal (Cor. 3.6);
``"concave_convex"``
    lower bounds concave, upper bounds convex: one concave maximisation per :math:`j` (Cor. 3.5).
    :math:`\\underline m` itself is *not* concave, so a single one is not enough (R-0136, item 3).

**What ddma adds** (R-0136). The source trusts its numerical optimiser. Here ``lower`` is computed
again for the inputs that were found, on an ordinary interval model, so it holds however good the
optimiser is, and ``limit`` proves from tangent planes how much the optimiser can have missed.
The same planes show that most of the maximisations need not be solved. ``upper`` bounds what any
input from the whole of :math:`\\mathcal A` can reach when the distributions are picked in its
favour; the vertices are not enough for that, not even for affine bounds (item 4).

- :class:`QuadraticBounds`: bounds that are affine or quadratic in :math:`a`; any other object with
  the members of :class:`InputBounds` works too;
- :func:`expected_reward` (the goal of the source, eq. (1)), :func:`safety_probability` and
  :func:`reach_avoid_probability` (its Remark 2);
- :class:`ContinuousInputTransitions`: such a model for the solvers of the core, which the
  three functions run, also without a time limit (R-0142);
- :func:`vertex_model` and :func:`frozen_model`: ordinary finite models for every solver of
  :mod:`ddma.core`;
- :class:`MixedInputs`: inputs that are drawn at random with weights from a polytope, the example
  of Sec. 5.1 of the source. Its sets of distributions are smaller than those of the averaged
  bounds of the modes (:func:`mixture_bounds`), and it is an ordinary finite model.

The numbers are about the finite model. Relations to a real system need numbered inputs so far, so
no :class:`~ddma.core.Abstraction` record with a continuous input set is built. Computed in double
precision without outward rounding.
"""

from __future__ import annotations

import copy
import itertools
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from ..core import (
    BestInput,
    Box,
    IntervalTransitions,
    Polytope,
    ProductSet,
    StochasticModel,
    StochasticTransitions,
)
from ..core.finite import ExplicitTransitions
from ..core.sets import fixed_coordinates
from .pwa_control import EuclideanBall

__all__ = [
    "ContinuousInputResult",
    "ContinuousInputTransitions",
    "InputBounds",
    "MixedInputs",
    "QuadraticBounds",
    "expected_reward",
    "frozen_model",
    "mixture_bounds",
    "reach_avoid_probability",
    "safety_probability",
    "vertex_model",
]

SHAPES = ("linear", "concave_convex", "convex_concave")
#: how far bounds may miss an inequality and still count as rounding
_ROUNDING = 1e-9
#: about how many numbers one bound of a finite model holds when many means are asked at once
#: (at least |Q|^2)
_MODEL_ENTRIES = 1_000_000


# ------------------------------------------------------------------ the input set
class _Inputs:
    """What the solvers need from the set :math:`\\mathcal A`: a box, a bounded polytope, a
    Euclidean ball, or a product of these."""

    def __init__(self, A):
        self.set, self.dim = A, int(A.dim)
        self.vertices = _vertices(A)
        hull = A.box_hull()
        if not (np.all(np.isfinite(hull.lo)) and np.all(np.isfinite(hull.hi))):
            raise ValueError("the input set must be bounded")
        self.hull = hull
        # the mean of the vertices can round off a coordinate that is fixed
        self.center = np.clip(_center(A), hull.lo, hull.hi)
        self.corners = _vertices(hull) if self.vertices is None else self.vertices
        self.fixed = fixed_coordinates(A, hull)  # coordinates that cannot be chosen

    def rise(self, D, a) -> np.ndarray:
        """:math:`\\max_{b \\in \\mathcal A} d^\\top (b - a)` for each row ``d``: the
        support function, without the rounding of large coordinates."""
        return _rise(self.set, np.atleast_2d(D), a)

    def inside(self, a) -> np.ndarray:
        """``a``, moved towards the centre if the optimiser left the set by rounding."""
        if not np.all(np.isfinite(a)):
            return self.center
        rows = [c["fun"] for c in self.constraints() if c["type"] == "ineq"]
        # first without any tolerance: steep bounds turn a tiny overshoot into a large one. A set
        # without interior may need the tolerance of its own test
        for exact in (True, False):
            for shrink in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
                b = self.center + (1.0 - shrink) * (a - self.center)
                b = np.clip(b, self.hull.lo, self.hull.hi)
                if np.all(self.set.contains(b[None])):
                    if not exact or all(np.all(f(b) >= 0) for f in rows):
                        return b
        return self.center

    def constraints(self) -> list:
        """The set as inequalities ``fun >= 0`` for SciPy (without the bounds of the hull)."""
        return _constraints(self.set, slice(0, self.dim), self.dim)


def _vertices(A):
    """The vertices (rows) of a polytope, None for a set that is none."""
    if isinstance(A, Box):
        ends = [np.unique([lo, hi]) for lo, hi in zip(A.lo, A.hi, strict=True)]
        return np.array(list(itertools.product(*ends)))
    if isinstance(A, Polytope):
        V = A.vertices()
        if not len(V):
            raise ValueError("the input set is empty")
        rank = np.linalg.matrix_rank(V - V[0], tol=1e-10 * max(np.ptp(V, axis=0).max(), 1e-300))
        rows = 0 if A.H_eq is None or not len(A.H_eq) else np.linalg.matrix_rank(A.H_eq)
        if rank < A.dim - rows:
            # vertices closer than the tolerance of Polytope are merged, which would lose inputs
            raise ValueError(
                "the input polytope is too thin for its coordinates: scale and shift the inputs, "
                "or give a flat set with equality rows"
            )
        return V
    if isinstance(A, ProductSet):
        parts = [_vertices(f) for f in A.factors]
        if any(p is None for p in parts):
            return None
        return np.array([np.concatenate(c) for c in itertools.product(*parts)])
    if isinstance(A, EuclideanBall):
        return None
    raise TypeError("the input set must be a Box, Polytope, EuclideanBall or a ProductSet of these")


def _rise(A, D, a) -> np.ndarray:
    if isinstance(A, ProductSet):
        parts = zip(A.factors, A.slices, strict=True)
        return np.sum([_rise(f, D[:, i], a[i]) for f, i in parts], axis=0)
    if isinstance(A, EuclideanBall):
        return D @ (np.asarray(A.center, float) - a) + A.radius * np.linalg.norm(D, axis=1)
    if isinstance(A, Box):
        return np.maximum(D * (A.lo - a), D * (A.hi - a)).sum(axis=1)
    return (D @ (A.vertices() - a).T).max(axis=1)


def _center(A) -> np.ndarray:
    if isinstance(A, ProductSet):
        return np.concatenate([_center(f) for f in A.factors])
    if isinstance(A, EuclideanBall):
        return np.array(A.center, float).reshape(-1)
    return _vertices(A).mean(axis=0)


def _constraints(A, at: slice, m: int) -> list:
    if isinstance(A, ProductSet):
        return [
            c
            for f, s in zip(A.factors, A.slices, strict=True)
            for c in _constraints(f, slice(at.start + s.start, at.start + s.stop), m)
        ]
    if isinstance(A, Box):
        return []
    if isinstance(A, Polytope):
        H = np.zeros((A.H.shape[0], m))
        H[:, at] = A.H
        out = [{"type": "ineq", "fun": lambda a: A.k - H @ a, "jac": lambda a: -H}]
        if A.H_eq is not None and len(A.H_eq):
            E = np.zeros((A.H_eq.shape[0], m))
            E[:, at] = A.H_eq
            out.append({"type": "eq", "fun": lambda a: E @ a - A.k_eq, "jac": lambda a: E})
        return out
    c, r = np.asarray(A.center, float), float(A.radius)

    def slope(a):
        d = np.zeros(m)
        d[at] = -2.0 * (a[at] - c)
        return d

    return [{"type": "ineq", "fun": lambda a: r**2 - np.sum((a[at] - c) ** 2), "jac": slope}]


# ------------------------------------------------------------------ the bounds
@runtime_checkable
class InputBounds(Protocol):
    """Bounds on the transition probabilities as functions of the input: ``inputs`` (the set
    :math:`\\mathcal A`), ``n_states``, ``shape`` (module docstring), and the two methods.

    For every input of :math:`\\mathcal A` the lower bounds must be at least 0 and at most the
    upper bounds, and leave room for a distribution (lower bounds sum to at most 1, upper bounds
    to at least 1). For ``upper`` with a ball in the input set, the formulas must also be
    defined, and keep their shape, on the box ``inputs.box_hull()`` around it. ddma trusts a
    user's own object here: the shape is never checked, the inequalities only at the vertices, at
    the inputs of the policy and where the guaranteed value is computed; states whose value is
    already decided need no valid bounds."""

    inputs: object
    n_states: int
    shape: str

    def bounds(self, q, a):
        """Lower and upper bounds, two arrays (k, |Q|), for the states ``q`` (k,) and the inputs
        ``a`` (k, m)."""
        ...

    def slopes(self, q: int, a):
        """Gradients of the bounds of state ``q`` at the input ``a`` (m,): two arrays (|Q|, m)."""
        ...


class QuadraticBounds:
    """Bounds :math:`c_0 + c_1^\\top a + \\tfrac12 \\sum_i c_{2,i} a_i^2` for every pair
    :math:`(q, q')`.

    ``lower`` and ``upper`` are tuples ``(c0, c1)`` or ``(c0, c1, c2)`` with the shapes
    (|Q|, |Q|), (|Q|, |Q|, m), (|Q|, |Q|, m). The shape follows from the signs of ``c2``. The
    constructor checks for every input of :math:`\\mathcal A` that the bounds are ordered, not
    negative, and leave room for a distribution (lower bounds sum to at most 1, upper bounds to at
    least 1). It may refuse bounds that are correct: where the vertices do not decide it,
    the smallest box around :math:`\\mathcal A` has to satisfy the inequality."""

    #: mask of states without bounds (:func:`mixture_bounds`), None if there are none
    _missing = None

    def __init__(self, inputs, lower, upper):
        self.inputs, self._A = inputs, _Inputs(inputs)
        self._lower, self._upper = (self._coefficients(c) for c in (lower, upper))
        l2, u2 = self._lower[2], self._upper[2]
        if not l2.any() and not u2.any():
            self.shape = "linear"
        elif np.all(l2 <= 0) and np.all(u2 >= 0):
            self.shape = "concave_convex"
        elif np.all(l2 >= 0) and np.all(u2 <= 0):
            self.shape = "convex_concave"
        else:
            raise ValueError(
                "the bounds have none of the three shapes: c2 of the lower bounds must be <= 0 and "
                "of the upper bounds >= 0, or the other way round"
            )
        self._check()

    def _coefficients(self, c):
        if len(c) not in (2, 3):
            raise ValueError("give (c0, c1) or (c0, c1, c2)")
        c0 = np.array(c[0], float)
        n, m = c0.shape[0], self._A.dim
        c1 = np.array(c[1], float)
        c2 = np.array(c[2], float) if len(c) == 3 else np.zeros((n, n, m))
        if c0.shape != (n, n) or c1.shape != (n, n, m) or c2.shape != (n, n, m):
            raise ValueError("c0 must have the shape (|Q|, |Q|), c1 and c2 (|Q|, |Q|, m)")
        if not all(np.all(np.isfinite(v)) for v in (c0, c1, c2)):
            raise ValueError("the coefficients must be finite")
        return c0, c1, c2

    def _check(self):
        L, U = self._lower, self._upper
        if L[0].shape != U[0].shape:
            raise ValueError("lower and upper must have the same number of states")
        conditions = (
            ("a lower bound is negative", [-v for v in L]),
            ("a lower bound exceeds its upper bound", [a - b for a, b in zip(L, U, strict=True)]),
            ("lower bounds sum to more than 1", _shifted([v.sum(axis=1) for v in L], -1.0)),
            ("upper bounds sum to less than 1", _shifted([-v.sum(axis=1) for v in U], 1.0)),
        )
        for text, (c0, c1, c2) in conditions:
            if self._largest(c0, c1, c2).max() > _ROUNDING:
                raise ValueError(f"{text} for some input (or ddma cannot rule it out)")

    def _largest(self, c0, c1, c2) -> np.ndarray:
        """An upper bound on ``c0 + c1 a + c2 a^2 / 2`` over the input set: exact at the vertices
        where the function is convex, else over the box around the set, coordinate by coordinate."""
        lo, hi = self._A.hull.lo, self._A.hull.hi

        def f(a):
            return c1 * a + 0.5 * c2 * a**2

        with np.errstate(divide="ignore", invalid="ignore"):
            top = np.where(c2 < 0, np.clip(-c1 / c2, lo, hi), lo)
        box = c0 + np.maximum(np.maximum(f(lo), f(hi)), f(top)).sum(axis=-1)
        if self._A.vertices is None:
            return box
        at = np.max([c0 + f(v).sum(axis=-1) for v in self._A.vertices], axis=0)
        return np.where(np.all(c2 >= 0, axis=-1), at, box)

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self._lower[0].shape[0]

    def bounds(self, q, a):
        """See :meth:`InputBounds.bounds`. An upper bound may exceed 1; it then says nothing."""
        q, a = np.atleast_1d(q), np.atleast_2d(np.asarray(a, float))[:, None, :]
        return tuple(
            c0[q] + np.sum((c1[q] + 0.5 * c2[q] * a) * a, axis=2)
            for c0, c1, c2 in (self._lower, self._upper)
        )

    def slopes(self, q: int, a):
        """See :meth:`InputBounds.slopes`."""
        return tuple(c1[q] + c2[q] * a for _, c1, c2 in (self._lower, self._upper))

    def weighted(self, q: int, w_lower, w_upper):
        """The function :math:`a \\mapsto \\sum_{q'} w_l \\check P + w_u \\hat P` of state ``q``, as
        a callable that returns its value and gradient."""
        c0, c1, c2 = (
            np.tensordot(w_lower, lo[q], 1) + np.tensordot(w_upper, hi[q], 1)
            for lo, hi in zip(self._lower, self._upper, strict=True)
        )
        return lambda a: (c0 + (c1 + 0.5 * c2 * a) @ a, c1 + c2 * a)


def _shifted(c, by: float) -> list:
    return [c[0] + by, *c[1:]]


def _checked(model, q, a):
    """``model.bounds(q, a)``, refused where they are no bounds on a distribution."""
    lo, hi = model.bounds(q, a)
    if not np.shape(lo) == np.shape(hi) == (len(q), model.n_states):
        raise ValueError("bounds must return two arrays with one row per state asked")
    if type(model) is QuadraticBounds:
        return lo, hi  # checked by the constructor for every input, up to rounding
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError("the bounds are not finite for some input")
    if np.any(lo < -_ROUNDING) or np.any(lo > hi + _ROUNDING):
        raise ValueError("a lower bound is negative or exceeds its upper bound for some input")
    if np.any(lo.sum(axis=1) > 1 + _ROUNDING) or np.any(hi.sum(axis=1) < 1 - _ROUNDING):
        raise ValueError("the bounds leave no distribution for some input")
    return lo, hi


def _weighted(model, q: int, w_lower, w_upper):
    if hasattr(model, "weighted"):
        return model.weighted(q, w_lower, w_upper)

    def f(a):
        lo, hi = model.bounds([q], a[None])
        d_lo, d_hi = model.slopes(q, a)
        return float(w_lower @ lo[0] + w_upper @ hi[0]), w_lower @ d_lo + w_upper @ d_hi

    return f


# ------------------------------------------------------------------ one maximisation
def _pieces(model, q: int, a, V, order, bounds=_checked):
    """Values and gradients at ``a`` of all functions :math:`g_j` (module docstring) for the
    states in ``order`` (decreasing ``V``)."""
    lo, hi = (b[0][order] for b in bounds(model, [q], a[None]))
    d_lo, d_hi = (d[order] for d in model.slopes(q, a))
    v = V[order]

    gaps = v[:-1] - v[1:]  # >= 0

    def parts(x, y):
        """sum_{i<j} (v_i - v_j) x_i + sum_{i>j} (v_i - v_j) y_i for every j, as
        sum_{k<j} gaps_k (x_0 + ... + x_k) - sum_{k>=j} gaps_k (y_{k+1} + ... + y_n). No term is
        added and taken away again: a nearly infinite slope of one state would spoil the others."""
        w = gaps.reshape(-1, *[1] * (x.ndim - 1))
        out = np.zeros(x.shape)
        # a gap of 0 counts as 0 also where the slope is infinite
        before = np.where(w > 0, w * np.cumsum(x[:-1], axis=0), 0.0)
        after = np.where(w > 0, w * np.cumsum(y[:0:-1], axis=0)[::-1], 0.0)
        out[1:] = np.cumsum(before, axis=0)
        out[:-1] -= np.cumsum(after[::-1], axis=0)[::-1]
        return out

    with np.errstate(invalid="ignore"):  # infinite gradients, see _planes
        return v + parts(lo, hi), parts(d_lo, d_hi)


def _planes(A: _Inputs, value, slope):
    """The tangent planes that exist: a gradient may be infinite at the edge of the input set, as
    for a square root. Where it is, the plane says nothing (value infinity, slope 0)."""
    slope = np.where(A.fixed, 0.0, slope)
    ok = np.all(np.isfinite(slope), axis=1)
    return ok, np.where(ok[:, None], slope, 0.0), np.where(ok, value, np.inf)


def _maximise(f, A: _Inputs, start, sharp: bool = False):
    """A point of the input set where the concave function ``f`` is (nearly) largest. ``sharp``:
    also when ``f`` changes so little over the set that the optimiser would stop at once."""
    from scipy.optimize import minimize

    # in coordinates that run from 0 to 1, so that the units of the inputs do not matter
    lo, width = A.hull.lo, np.where(A.fixed, 1.0, A.hull.hi - A.hull.lo)

    if sharp:
        with np.errstate(invalid="ignore"):
            f0, d0 = f(start)
        change = float(np.abs(np.where(A.fixed, 0.0, d0 * width)).max())
        if np.isfinite(change) and change > 0:
            plain = f

            def f(a):
                value, slope = plain(a)
                return (value - f0) / change, slope / change

    def scaled(c):
        size = float(np.max(np.abs(c["jac"](A.hull.hi) * width))) or 1.0
        return {
            "type": c["type"],
            "fun": lambda z: c["fun"](lo + width * z) / size,
            "jac": lambda z: c["jac"](lo + width * z) * width / size,
        }

    def negative(z):
        with np.errstate(invalid="ignore"):
            value, slope = f(lo + width * z)
        slope = np.where(A.fixed, 0.0, np.nan_to_num(slope, nan=0.0, posinf=1e6, neginf=-1e6))
        return -value, -slope * width

    r = minimize(
        negative, (start - lo) / width, jac=True, method="SLSQP",
        bounds=list(zip(np.zeros(A.dim), (A.hull.hi - lo) / width, strict=True)),
        constraints=[scaled(c) for c in A.constraints()],
        options={"ftol": 1e-13, "maxiter": 200},
    )  # fmt: skip
    return A.inside(lo + width * np.asarray(r.x, float))


def _best_concave(model, A: _Inputs, q: int, V, start, tol: float, sharp: bool = False):
    """``(input, value, limit, solved)``: an input with a large lowest mean of ``V``, that mean,
    a proven upper bound on the largest one, and the number of maximisations that were needed.
    ``tol`` is a share of the spread of ``V``.

    At any point :math:`a_0`, :math:`g_j(a) \\le g_j(a_0) + \\nabla g_j(a_0)^\\top (a - a_0)`, and
    the largest value of the right-hand side is given by the support function of the input set.
    A :math:`j` whose bound does not exceed the best value found needs no maximisation."""
    base, spread = float(V.min()), float(np.ptp(V))
    if spread == 0:
        return start, base, base, 0
    V = (V - base) / spread  # so that the units of the values do not matter for the optimiser
    order = np.argsort(-V, kind="stable")
    v, n = V[order], V.size
    cap = np.ones(n)  # no mean is larger
    best, best_a, closed, solved = -np.inf, start, np.zeros(n, bool), 0

    def look(a):
        nonlocal best, best_a, cap
        g, d = _pieces(model, q, a, V, order)
        _, slope, height = _planes(A, g, d)
        cap = np.minimum(cap, height + A.rise(slope, a))
        if g.max() > best:
            best, best_a = float(g.max()), a

    look(start)
    if sharp and A.vertices is not None:
        for a in A.vertices:
            look(a)
    while True:
        j = int(np.argmax(np.where(closed, -np.inf, cap)))
        if closed[j] or cap[j] <= best + tol:
            limit = max(best, float(cap.max()))
            return best_a, base + spread * best, base + spread * limit, solved
        w = v - v[j]
        w_lower, w_upper = np.zeros(n), np.zeros(n)
        w_lower[order[:j]], w_upper[order[j + 1 :]] = w[:j], w[j + 1 :]
        look(_maximise(_weighted(model, q, w_lower, w_upper), A, best_a, sharp))
        closed[j], solved = True, solved + 1


def _favourable(model, A: _Inputs, q: int, W, start, tol: float, rounds: int = 50):
    """An upper bound on :math:`\\max_{a} \\max_{\\gamma \\in \\Gamma(q, a)} \\sum \\gamma W`,
    and an input that comes near it (without a guarantee).

    The inner maximum is :math:`\\min_j h_j(a)` with :math:`h_j` the functions :math:`g_j` for
    :math:`-W`, negated. If they are concave (affine included), tangent planes bound the maximum
    from above by a linear program, whose multipliers give the bound that is returned. For a ball
    the program uses the box around it, so the number holds but can be loose. If the :math:`h_j`
    are convex, :math:`\\max_a \\min_j h_j \\le \\min_j \\max_a h_j`, attained at vertices."""
    from scipy.optimize import linprog

    base, spread = float(W.min()), float(np.ptp(W))
    if spread == 0:
        return base, start
    W = (W - base) / spread  # so that the units of the values do not matter
    order = np.argsort(W, kind="stable")

    def formulas(model, q, a):
        lo, hi = model.bounds(q, a)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError(
                "upper needs bounds that are defined on the box around the input set; "
                "use upper=False"
            )
        return lo, hi  # outside the input set they need not be bounds on a distribution

    def h(a):
        g, d = _pieces(model, q, a, -W, order, formulas)
        return -g, -d

    if model.shape == "concave_convex":
        at = np.array([h(a)[0] for a in A.corners])
        near = A.inside(A.corners[at.min(axis=1).argmax()])
        return base + spread * float(at.max(axis=0).min()), near
    exact = A.vertices is not None
    if not exact and model.shape != "linear":
        raise ValueError("convex_concave bounds need a polytope as input set")
    points = A.corners - A.center  # planes and points relative to the centre of the set
    top, a, offsets, planes = 1.0, start, [], []
    pull = 1.0

    def add(a):
        nonlocal top
        ok, slope, value = _planes(A, *h(a))
        if ok.any():
            top = min(top, float((value + A.rise(slope, a))[ok].min()))
            # the program cannot work with nearly infinite slopes (the values lie in [0, 1])
            ok &= np.abs(slope @ points.T).max(axis=1) <= 1e9
            offsets.append((value + slope @ (A.center - a))[ok])
            planes.append(slope[ok])
        return ok.all()

    add(A.center)  # at the edge of the set slopes may be infinite or nearly so
    for _ in range(rounds):
        if not add(a):
            # an infinite slope gives the program no plane, and it could return the same point again
            # and again: also take a point next to it, closer each time this happens
            pull /= 4.0
            add(a + pull * (A.center - a))
        if not sum(map(len, planes)):
            break
        c, D = np.concatenate(offsets), np.concatenate(planes)
        # largest t with t <= c + D a, for a = a mixture of the vertices (weights mu)
        k = len(points)
        r = linprog(
            np.r_[np.zeros(k), -1.0], A_ub=np.c_[-D @ points.T, np.ones(len(c))], b_ub=c,
            A_eq=[np.r_[np.ones(k), 0.0]], b_eq=[1.0], bounds=[(0, None)] * k + [(None, None)],
        )  # fmt: skip
        if r.status != 0:
            break
        # any weights prove a bound, so nothing depends on the solver being right
        weight = np.maximum(-r.ineqlin.marginals, 0.0)
        if weight.sum() > 0:
            weight /= weight.sum()
            top = min(top, float(weight @ c + A.rise(weight @ D, A.center)[0]))
        a = A.center + np.maximum(r.x[:k], 0.0) @ points / np.maximum(r.x[:k], 0.0).sum()
        if model.shape == "linear" or top <= h(a)[0].min() + tol:
            break
    return base + spread * top, A.inside(a)


# ------------------------------------------------------------------ value iteration
@dataclass(frozen=True)
class ContinuousInputResult:
    """Value of a goal per initial state, and the controller found.

    - ``lower`` (|Q|,): what ``policy`` guarantees, whatever distributions the adversary picks;
    - ``limit`` (|Q|,): no controller guarantees more than this. ``limit - lower`` is what the
      numerical optimiser may have missed;
    - ``upper`` (|Q|,): no controller gets more than this, even if the distributions are picked in
      its favour; None if it was not asked for;
    - ``policy`` (N, |Q|, m): the input at step ``t`` in state ``q``; NaN where none is needed.
      Without a time limit (|Q|, m), the same at every step;
    - ``horizon``: the number of steps :math:`N`, None without a time limit;
    - ``solved``: how many maximisations were run (0 when the vertices are enough).
    """

    lower: np.ndarray
    limit: np.ndarray
    upper: np.ndarray | None
    policy: np.ndarray
    horizon: int | None
    solved: int = 0


def _rows(lower, upper) -> IntervalTransitions:
    """An interval model from bounds (|Q|, inputs, |Q|), cut off at 0 (rounding) and at 1: a larger
    upper bound allows the same distributions."""
    lower = np.clip(lower, 0.0, 1.0)
    return IntervalTransitions.from_dense(lower, np.maximum(np.minimum(upper, 1.0), lower))


def vertex_model(model) -> tuple[IntervalTransitions, np.ndarray]:
    """``(finite, points)``: the interval model whose input ``p`` is the vertex ``points[p]`` of the
    input set (`delimpaltadakis2023interval`, Remark 4).

    For bounds of shape ``"linear"`` or ``"convex_concave"`` its *lower* values are those of the
    whole input set (Cors. 3.4, 3.6). Its upper values are only about controllers that use
    vertices: an input in between can have a larger one (R-0136, item 4)."""
    A = _Inputs(model.inputs)
    if A.vertices is None:
        raise ValueError("the input set is not a polytope")
    if model.shape == "concave_convex":
        raise ValueError("with concave_convex bounds the best input need not be a vertex")
    return _vertex_model(model, A, np.arange(model.n_states)), A.vertices


def _vertex_model(model, A: _Inputs, states) -> IntervalTransitions:
    """The model of :func:`vertex_model`; in the states that are not named no input is enabled."""
    n, k = model.n_states, len(A.vertices)
    if getattr(model, "_missing", None) is not None:
        states = states[~model._missing[states]]
    q = np.repeat(states, k)
    lower, upper = np.zeros((2, n, k, n))
    if q.size:
        lo, hi = _checked(model, q, np.tile(A.vertices, (states.size, 1)))
        lower[states], upper[states] = lo.reshape(-1, k, n), hi.reshape(-1, k, n)
    return _rows(lower, upper)


def _refuse_missing(model, states):
    missing = getattr(model, "_missing", None)
    if missing is not None and np.any(missing[states]):
        raise ValueError("an input is chosen in a state without bounds (ignore in mixture_bounds)")


def frozen_model(model, policy) -> tuple[IntervalTransitions, np.ndarray]:
    """``(finite, choice)``: the interval model that has only the inputs of ``policy``
    (N, |Q|, m), with input number ``t`` for step ``t``, and the policy in these numbers
    (N, |Q|), -1 where none is needed. Every solver of :mod:`ddma.core` can check a result with it,
    for example ``finite.safety_probability(safe, N, policy=choice)``. A policy (|Q|, m) that uses
    the same inputs at every step gives the numbers (|Q|,)."""
    policy = np.asarray(policy, float)
    if policy.ndim == 2:
        finite, choice = frozen_model(model, policy[None])
        return finite, choice[0]
    if policy.ndim != 3 or policy.shape[1] != model.n_states:
        raise ValueError("policy must have the shape (N, |Q|, m)")
    N, n, m = policy.shape
    t, q = np.nonzero(~np.isnan(policy).any(axis=2))
    used = policy[t, q]
    _refuse_missing(model, q)
    if used.size and not np.all(model.inputs.contains(used)):
        raise ValueError("the policy uses an input outside the input set")
    lower, upper = np.zeros((2, n, max(N, 1), n))
    if t.size:
        lower[q, t], upper[q, t] = _checked(model, q, used)
    choice = np.full((N, n), -1, np.int64)
    choice[t, q] = t
    return _rows(lower, upper), choice


class ContinuousInputTransitions(StochasticModel):
    """The finite random model whose input is a vector from the set ``bounds.inputs``, as the core
    asks it (:class:`~ddma.core.StochasticModel`). The solvers of the core work on it, with a time
    limit and without one:
    :meth:`~ddma.core.StochasticModel.safety_probability` and
    :meth:`~ddma.core.StochasticModel.reach_avoid_probability`, also for a given controller of
    input vectors.

    - ``bounds``: an object with the members of :class:`InputBounds`;
    - ``tol``: accuracy of each maximisation, as a share of the spread of the values;
    - ``solved``: how many maximisations were run so far (0 when the vertices are enough)."""

    def __init__(self, bounds, tol: float = 1e-7):
        if bounds.shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}")
        self.model, self.tol = bounds, tol
        self._solved, self._sharp = [0], False  # the count is shared with sharper()
        self._A = _Inputs(bounds.inputs)
        self._corners = self._A.vertices is not None and bounds.shape != "concave_convex"
        if bounds.shape == "convex_concave" and not self._corners:
            raise ValueError("convex_concave bounds need a polytope as input set")
        self._seen = np.zeros(bounds.n_states, bool)  # states whose vertices were looked at
        self._finite = None

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self.model.n_states

    @property
    def solved(self) -> int:
        """How many maximisations were run so far."""
        return self._solved[0]

    @property
    def input_set(self):
        """The set :math:`\\mathcal A` of input vectors."""
        return self.model.inputs

    def _look(self, states):
        """Checks the bounds at the vertices of the input set in new states, once. States that
        nobody asks about need no valid bounds."""
        _refuse_missing(self.model, states)
        A, new = self._A, states[~self._seen[states]]
        if A.vertices is None or not new.size:
            return
        if self._corners:
            seen = np.union1d(np.flatnonzero(self._seen), new)
            self._finite = _vertex_model(self.model, A, seen)
        else:
            for q in new:
                _checked(self.model, np.full(len(A.vertices), q), A.vertices)
        self._seen[new] = True  # only now: bounds that were refused are looked at again

    def best_input(self, V, states, near=None, backend: str = "auto") -> BestInput:
        """The best vertex where the vertices are enough (Cors. 3.4, 3.6 of
        `delimpaltadakis2023interval`), else the best point found by one maximisation per next
        state that can matter. ``mean`` is computed again on an ordinary interval model, and
        ``limit`` comes from tangent planes (R-0136, item 2), not from the optimiser."""
        V, states, A = self._values(V), self._asked(states), self._A
        self._look(states)
        if not states.size:
            return BestInput(np.zeros((0, A.dim)), np.zeros(0), np.zeros(0))
        if self._corners:
            k = len(A.vertices)
            pairs = (states[:, None] * k + np.arange(k)).ravel()
            table = self._finite.mean(V, pairs=pairs, backend=backend).reshape(-1, k)
            best = table.max(axis=1)
            return BestInput(A.vertices[table.argmax(axis=1)], best, best)
        near = self._start(near, states.size)
        inputs, limit = np.zeros((states.size, A.dim)), np.zeros(states.size)
        for i, q in enumerate(states):
            inputs[i], _, limit[i], solved = _best_concave(
                self.model, A, int(q), V, near[i], self.tol, self._sharp
            )
            self._solved[0] += solved
        mean = self._means(V, states, inputs, False, backend)
        return BestInput(inputs, mean, np.maximum(limit, mean))

    def highest_mean(self, V, states, near=None, backend: str = "auto") -> np.ndarray:
        """Bounds from linear programs over tangent planes, or from the vertices (R-0136,
        item 4)."""
        V, states = self._values(V), self._asked(states)
        self._look(states)
        near = self._start(near, states.size)
        return np.array(
            [
                _favourable(self.model, self._A, int(q), V, a, self.tol)[0]
                for q, a in zip(states, near, strict=True)
            ]
        )

    def input_mean(
        self, V, states, inputs, highest: bool = False, backend: str = "auto"
    ) -> np.ndarray:
        """The mean on the ordinary interval model that has the given inputs only. ``inputs``: one
        input vector of the input set per entry of ``states``, shape (len(states), m)."""
        V, states, inputs = self._values(V), self._asked(states), np.asarray(inputs, float)
        if not states.size and not inputs.size:
            return np.zeros(0)
        if inputs.shape != (states.size, self._A.dim):
            raise ValueError(
                f"inputs must have the shape {(states.size, self._A.dim)}, one input vector per "
                "state asked"
            )
        if states.size and not (
            np.all(np.isfinite(inputs)) and np.all(self.input_set.contains(inputs))
        ):
            raise ValueError("an input is not in the input set")
        return self._means(V, states, inputs, highest, backend)

    def _asked(self, states) -> np.ndarray:
        """The numbers of the states asked for, checked."""
        out = np.asarray(states)
        if out.size == 0:
            return np.zeros(0, np.int64)
        if out.ndim != 1 or not np.issubdtype(out.dtype, np.integer):
            raise ValueError("states must be a list of state numbers")
        if out.min() < 0 or out.max() >= self.n_states:
            raise ValueError(f"a state number is not between 0 and {self.n_states - 1}")
        return out.astype(np.int64)

    def _means(self, V, states, inputs, highest: bool, backend: str) -> np.ndarray:
        """:meth:`input_mean` without the checks of its arguments."""
        _refuse_missing(self.model, states)
        if not states.size:
            return np.zeros(0)
        lo, hi = _checked(self.model, states, inputs)
        # the mean of a row does not depend on its state, so question i takes row i of a finite
        # model; many questions are split over several models of limited size
        n, out = self.n_states, np.empty(states.size)
        size = n * max(1, _MODEL_ENTRIES // n**2)
        for start in range(0, states.size, size):
            part = slice(start, start + size)
            m = states[part].size
            k = -(-m // n)
            lower, upper = np.zeros((2, n * k, n))
            lower[:m], upper[:m] = lo[part], hi[part]
            finite = _rows(lower.reshape(n, k, n), upper.reshape(n, k, n))
            out[part] = finite.mean(V, highest, np.arange(m), backend)
        return out

    def numbered(self, states, inputs) -> IntervalTransitions:
        """The interval model with these inputs only, numbered per state in the order given."""
        states, n = self._asked(states), self.n_states
        _refuse_missing(self.model, states)
        count, number = np.zeros(n, np.int64), np.zeros(states.size, np.int64)
        for i, q in enumerate(states):
            number[i], count[q] = count[q], count[q] + 1
        k = max(int(count.max()), 1)
        order = np.argsort(states * k + number)
        size, rows = np.zeros(n * k, np.int64), []
        inputs, step = np.asarray(inputs, float), max(1, 2**22 // n)
        for i in range(0, states.size, step):  # not all rows at once as a dense table
            at = order[i : i + step]
            lo, hi = _checked(self.model, states[at], inputs[at])
            lo = np.clip(lo, 0.0, 1.0)  # as in _rows
            hi = np.maximum(np.minimum(hi, 1.0), lo)
            row, idx = np.nonzero(hi > 0)
            size[states[at] * k + number[at]] = np.bincount(row, minlength=at.size)
            rows.append((idx, lo[row, idx], hi[row, idx]))
        idx, lo, hi = (
            (np.concatenate(c) for c in zip(*rows, strict=True)) if rows else np.zeros((3, 0))
        )
        ptr = np.concatenate([[0], np.cumsum(size)])
        return IntervalTransitions(k, ptr, idx.astype(np.int64), lo, hi)

    def sharper(self) -> ContinuousInputTransitions:
        """The same model with ``tol = 0``: every maximisation that can matter is run, also of
        functions that hardly change over the input set."""
        if self._sharp:
            return self
        other = copy.copy(self)
        other.tol, other._sharp, other._seen = 0.0, True, self._seen.copy()
        return other

    def tidy_inputs(self, inputs) -> np.ndarray:
        """Moves coordinates onto the box around the input set, and points onto a vertex, when
        they are within 1e-9 of its width."""
        A = self._A
        inputs, near = np.array(inputs, float), 1e-9 * (A.hull.hi - A.hull.lo)
        moved = np.where(inputs - A.hull.lo <= near, A.hull.lo, inputs)
        moved = np.where(A.hull.hi - moved <= near, A.hull.hi, moved)
        rows = A.constraints()

        def fits(a, old):
            """In the set without the tolerance of its own test; not further from its plane."""
            return bool(A.set.contains(a[None])[0]) and all(
                np.all(c["fun"](a) >= 0)
                if c["type"] == "ineq"
                else np.all(np.abs(c["fun"](a)) <= np.abs(c["fun"](old)))
                for c in rows
            )

        for i, old in enumerate(inputs):
            if np.any(moved[i] != old) and not fits(moved[i], old):
                moved[i] = old
            for v in A.vertices if A.vertices is not None else ():
                # a computed vertex can itself be off by rounding
                if np.all(np.abs(old - v) <= near) and (fits(v, old) or not fits(moved[i], old)):
                    moved[i] = v
        return moved

    def high_input(self, V, states) -> np.ndarray:
        """The point at which the search of :meth:`highest_mean` ended."""
        V, states, A = self._values(V), self._asked(states), self._A
        self._look(states)
        near = [_favourable(self.model, A, int(q), V, A.center, self.tol)[1] for q in states]
        return np.array(near).reshape(-1, A.dim)

    def enough_inputs(self, states):
        """The vertices, where they are enough (Cors. 3.4, 3.6 of
        `delimpaltadakis2023interval`)."""
        if not self._corners:
            return None
        states = self._asked(states)
        self._look(states)
        k = len(self._A.vertices)
        return np.repeat(states, k), np.tile(self._A.vertices, (len(states), 1))

    def _start(self, near, size: int) -> np.ndarray:
        """Where the searches start: ``near``, or the centre of the input set in place of a point
        that is not in it."""
        center = np.tile(self._A.center, (size, 1))
        if near is None or not size:
            return center
        near = np.asarray(near, float)
        if near.shape != center.shape:
            raise ValueError(f"near must have the shape {center.shape}, one input vector per state")
        near = np.where(np.isfinite(near).all(axis=1, keepdims=True), near, center)
        inside = np.reshape(self.input_set.contains(near), (size, 1))
        return np.where(inside, near, center)


def expected_reward(
    model, reward, horizon: int, discount: float = 1.0, *, tol: float = 1e-7, upper: bool = True
) -> ContinuousInputResult:
    """The largest guaranteed expected reward :math:`\\sum_{k=0}^{N} \\lambda^k R(q_k)` over
    ``horizon`` :math:`= N` steps, for ``reward`` :math:`R \\ge 0` (|Q|,) and ``discount``
    :math:`\\lambda \\ge 0` (`delimpaltadakis2023interval`, eq. (1), Prop. 2.4, Algorithm 1):

    .. math:: V_N = R, \\qquad V_{k-1}(q) = R(q) + \\lambda \\max_{a \\in \\mathcal A}
       \\min_{\\gamma \\in \\Gamma(q, a)} \\sum_{q'} \\gamma(q') V_k(q').

    The input at step :math:`i` is the maximiser for :math:`V_{i+1}` (Cor. 2.5 of the source prints
    the index :math:`N - k - 1` where :math:`k - 1` is meant; R-0136, item 1).

    ``tol``: accuracy of each maximisation, as a share of the spread of the values. ``upper``: also
    compute the value for distributions picked in favour of the controller (Sec. 5.2)."""
    R = np.asarray(reward, float)
    if R.shape != (model.n_states,) or not np.all(np.isfinite(R)) or np.any(R < 0):
        raise ValueError(f"reward must hold {model.n_states} finite numbers >= 0")
    if not (np.isfinite(discount) and discount >= 0):
        raise ValueError("discount must be a finite number >= 0")
    finite, free = ContinuousInputTransitions(model, tol), np.ones(R.size, bool)
    lower, limit, high, policy = finite._recursion(
        R, R, free, horizon, upper=upper, gain=float(discount), reward=R, probability=False
    )
    return ContinuousInputResult(lower, limit, high, policy, int(horizon), finite.solved)


def _states(A, n: int, name: str) -> np.ndarray:
    A = np.asarray(A)
    if A.shape != (n,) or A.dtype != bool:
        raise ValueError(f"{name} must be a mask of {n} booleans")
    return A


def safety_probability(
    model, safe, horizon: int | None, *, tol: float = 1e-7, upper: bool = True
) -> ContinuousInputResult:
    """The probability that :math:`q_0, \\dots, q_N` all lie in ``safe`` (a mask), as
    :meth:`ddma.core.StochasticTransitions.safety_probability` but with inputs from the whole set
    :math:`\\mathcal A` (Remark 2 of `delimpaltadakis2023interval`; R-0136, item 1).
    ``horizon=None``: safe for ever (R-0142)."""
    safe, finite = _states(safe, model.n_states, "safe"), ContinuousInputTransitions(model, tol)
    r = finite.safety_probability(safe, horizon, upper=upper)
    return ContinuousInputResult(r.lower, r.limit, r.upper, r.policy, r.horizon, finite.solved)


def reach_avoid_probability(
    model, target, avoid=None, horizon: int | None = 1, *, tol: float = 1e-7, upper: bool = True
) -> ContinuousInputResult:
    """The probability that ``target`` is reached within ``horizon`` steps and ``avoid`` is not
    entered before, as :meth:`ddma.core.StochasticTransitions.reach_avoid_probability` but with
    inputs from the whole set :math:`\\mathcal A` (Remark 2 of `delimpaltadakis2023interval`;
    R-0136, item 1). ``horizon=None``: reached at any time (R-0142)."""
    target = _states(target, model.n_states, "target")
    avoid = None if avoid is None else _states(avoid, model.n_states, "avoid")
    finite = ContinuousInputTransitions(model, tol)
    r = finite.reach_avoid_probability(target, avoid, horizon, upper=upper)
    return ContinuousInputResult(r.lower, r.limit, r.upper, r.policy, r.horizon, finite.solved)


# ------------------------------------------------------------------ inputs drawn at random
def _weights(weights, n_inputs: int) -> np.ndarray:
    W = np.atleast_2d(np.asarray(weights, float))
    if W.shape[1] != n_inputs:
        raise ValueError(f"every row of weights needs {n_inputs} entries, one per input")
    if not np.all(W >= -_ROUNDING) or np.any(np.abs(W.sum(axis=1) - 1) > _ROUNDING):
        raise ValueError("every row of weights must be a distribution over the inputs")
    W = np.where(W < 1e-12, 0.0, W)
    return W / W.sum(axis=1, keepdims=True)


class MixedInputs(StochasticTransitions):
    """The controller does not pick an input of ``model`` but the probabilities :math:`a` with
    which one is drawn, and only the rows of ``weights`` (k, |P|) are allowed: for example a switch
    that works only with probability 0.9, or modes of which each keeps at least probability 0.1.

    The input number ``i`` allows the distributions :math:`\\sum_p a_p \\gamma_p` with
    :math:`\\gamma_p \\in \\Gamma(q, p)` and :math:`a` = ``weights[i]``. The lowest and highest
    means are affine in :math:`a`, so the vertices of a polytope of weights give *both* values of
    the whole polytope (R-0136, item 5): :meth:`from_polytope`. In a state where an input ``p`` is
    not enabled, only weights with :math:`a_p = 0` are, so a state without them counts as failed,
    as everywhere in :mod:`ddma.core`.

    This is an ordinary finite model: every goal of :class:`~ddma.core.StochasticTransitions`
    without automata works on it, also without a time limit."""

    def __init__(self, model: StochasticTransitions, weights):
        self.model, self.weights = model, _weights(weights, model.n_inputs)
        blocked = ~np.asarray(model.enabled_mask, bool)
        self._enabled = ~((blocked[:, None] & (self.weights > 0)).any(axis=2))

    @classmethod
    def from_polytope(cls, model: StochasticTransitions, weights) -> MixedInputs:
        """With the vertices of the set ``weights`` (a :class:`~ddma.core.Polytope` in the
        probability simplex)."""
        V = _vertices(weights)
        if V is None:
            raise ValueError("the set of weights must be a polytope")
        return cls(model, V)

    @property
    def n_states(self) -> int:
        """:math:`|Q|`."""
        return self.model.n_states

    @property
    def n_inputs(self) -> int:
        """The number of allowed weight vectors."""
        return len(self.weights)

    @property
    def enabled_mask(self) -> np.ndarray:
        """(|Q|, k) bool: the weight vectors that draw only enabled inputs."""
        return self._enabled

    def _parts(self, pairs):
        """``(row, weight, pair of model)`` of the inputs that can be drawn."""
        q, i = np.divmod(pairs, self.n_inputs)
        row, p = np.nonzero(self.weights[i])
        return row, self.weights[i[row], p], q[row] * self.weights.shape[1] + p

    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """:math:`\\sum_p a_p` times the lowest (highest) mean over :math:`\\Gamma(q, p)`."""
        V, pairs = self._values(V), self._pairs(pairs)
        row, weight, k = self._parts(pairs)
        if not pairs.size:
            return np.zeros(0)
        return np.bincount(row, weight * self.model.mean(V, highest, k, backend), pairs.size)

    def support(self) -> ExplicitTransitions:
        """The states that some input which can be drawn may lead to."""
        ptr, idx = self.model.support()._cached_rows()
        row, _, k = self._parts(self._pairs(None))
        rows = [[] for _ in range(self._enabled.sum())]
        for r, part in zip(row, k, strict=True):
            rows[r].append(idx[ptr[part] : ptr[part + 1]])
        rows = [np.unique(np.concatenate(r)) for r in rows]
        size = np.zeros(self._enabled.size, np.int64)
        size[self._enabled.ravel()] = [r.size for r in rows]
        states = np.concatenate(rows) if rows else np.zeros(0, np.int64)
        return ExplicitTransitions(self._enabled, np.concatenate([[0], np.cumsum(size)]), states)

    def extreme(self, V, highest: bool = False, pairs=None):
        """The mixture of the extreme distributions of the inputs that can be drawn."""
        V, pairs = self._values(V), self._pairs(pairs)
        row, weight, k = self._parts(pairs)
        ptr, idx, prob = self.model.extreme(V, highest, k)
        size = np.diff(ptr)
        count = np.bincount(row, size, pairs.size).astype(np.int64)
        return np.concatenate([[0], np.cumsum(count)]), idx, prob * np.repeat(weight, size)

    def confined(self, label, pairs=None):
        """A pair can when every input that can be drawn can."""
        pairs = self._pairs(pairs)
        row, _, k = self._parts(pairs)
        part_can, ptr, idx = self.model.confined(np.asarray(label), k)
        can = np.bincount(row[~part_can], minlength=pairs.size) == 0
        rows = [[] for _ in pairs]
        for i, r in enumerate(row[part_can]):
            rows[r].append(idx[ptr[i] : ptr[i + 1]])
        rows = [np.unique(np.concatenate(r)) for r, good in zip(rows, can, strict=True) if good]
        ends = np.concatenate([[0], np.cumsum([r.size for r in rows], dtype=np.int64)])
        return can, ends, np.concatenate(rows) if rows else np.zeros(0, np.int64)


def mixture_bounds(model: IntervalTransitions, weights, ignore=None) -> QuadraticBounds:
    """The averaged bounds :math:`\\sum_p a_p \\check P(q, p, q') \\le \\gamma(q') \\le \\sum_p a_p
    \\hat P(q, p, q')` for inputs drawn with the probabilities :math:`a` from the polytope
    ``weights``. They are one way to get linear bounds for systems that switch at random, the
    example of Sec. 5.1 of `delimpaltadakis2023interval`.

    They allow more distributions than :class:`MixedInputs`, so the guarantee is never larger and
    can be smaller (R-0136, item 5). For comparison.

    Bounds cannot say that a run fails, so a state in which an input that can be drawn is not
    enabled is refused. ``ignore`` (a mask) names states where this does not matter because no
    input is chosen there, such as unsafe states or the outside of a grid. A goal that chooses an
    input there is refused (:func:`expected_reward` does in every state). The returned object
    remembers these states; its ``bounds`` there are 0 and 1 and say nothing."""
    vertices = _vertices(weights)
    if vertices is None:
        raise ValueError("the set of weights must be a polytope")
    n, k = model.n_states, model.n_inputs
    drawn = (_weights(vertices, k) > 0).any(axis=0)
    skip = np.zeros(n, bool) if ignore is None else _states(ignore, n, "ignore")
    blocked = ~np.asarray(model.enabled_mask, bool)
    if np.any(blocked[~skip][:, drawn]):
        raise ValueError("an input that can be drawn is not enabled in some state; see ignore")
    ptr, idx, lo, hi = model.table()
    pair = np.repeat(np.arange(n * k), np.diff(ptr))
    lower, upper = np.zeros((2, n * k, n))
    lower[pair, idx], upper[pair, idx] = lo, hi
    lower, upper = lower.reshape(n, k, n), upper.reshape(n, k, n)
    lower[skip], upper[skip] = 0.0, 1.0
    zero = np.zeros((n, n))
    c = [b.transpose(0, 2, 1) for b in (lower, upper)]
    out = QuadraticBounds(weights, (zero, c[0]), (zero, c[1]))
    if skip.any():
        out._missing = skip
    return out
