"""Finite models of a linear system with random noise *and* uncertain matrices (Badings, Romao,
Abate and Jansen 2023, [badings2023probabilities]).

The system is

.. math:: x^+ = A(\\lambda) x + B(\\lambda) u + c + w + \\varsigma,\\qquad
          A(\\lambda) = \\sum_i \\lambda_i A_i,\\quad B(\\lambda) = \\sum_i \\lambda_i B_i,

with :math:`\\lambda` in the unit simplex (unknown), :math:`w` in a box (worst case) and noise
:math:`\\varsigma` whose law is known only from samples (eqs. (1), (2) and Sec. 5 of the source,
which writes :math:`\\alpha` for :math:`\\lambda`, :math:`q_k` for :math:`w` and :math:`\\eta_k` for
:math:`\\varsigma`). The idea: plan with one *nominal* pair :math:`(\\hat A, \\hat B)`. The abstract
input :math:`a` means "bring the nominal successor :math:`\\hat A x + \\hat B u + c` into the box
:math:`T_a`". The real successor differs from the nominal one by the effect of the unknown matrices,
which is enclosed in a box, and by the noise. Every noise sample then gives a *box* that contains
the next state; the samples whose box lies in a cell bound the probability of the cell from below,
those whose box meets it from above.

- :func:`uncertain_linear_system`: the system;
- :func:`target_set_abstraction`: the finite model, with the relation that carries its bounds
  over to the system for every :math:`\\lambda`; use it with :func:`ddma.core.probability_bounds`;
- :func:`merge_samples`: near samples as one box (App. B of the source), which saves time;
- :func:`transition_interval`: the interval of the source (Lemmas 1, 2), or that of Clopper and
  Pearson.

The noise-free counterpart with target points and known matrices is
:mod:`ddma.methods.target_point_abstraction`.

**Where ddma departs from the source** (theory page ``R-0126``, with proofs and examples):

1. *Cells without samples.* Lemma 2 gives such a cell the upper bound
   :math:`\\sqrt{\\log(1/\\beta) / (2N)}`. The authors' code gives it the probability 0, which no
   sample justifies, and the reported model sizes and results are those of the code. With the bound
   of Lemma 2 kept for every cell, the guarantees of the source's own drone example drop to 0. Here
   ``pilot`` samples choose the cells that get an interval each, and all others share one bound.
2. *Number of intervals.* Thm. 2 counts one interval per target set and next cell. In the text the
   box depends on the cell the state is in, too, so there are more. The confidence here counts
   all of them (``rows="pair"``), or uses one box per target set (``rows="target"``, as the
   authors' code does).
3. *Interval.* Clopper and Pearson's in place of Lemmas 1 and 2 (never wider).
4. *Size of the boxes.* The source lets the input take any value of :math:`U` when it bounds the
   effect of the unknown matrices. ``error="answering"`` uses that the input is the one that
   steers the nominal successor into :math:`T_a`; the boxes are never larger.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from ..core.capability import has
from ..core.finite_model.random_abstraction import KIND, CellOrOutside, FiniteStochasticSystem
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.polytope import Polytope, as_polytope
from ..core.geometry.products import product
from ..core.geometry.sets import Box, FiniteSet, IndexSet
from ..core.guarantee.abstractions import Abstraction, Method
from ..core.guarantee.guarantees import Citation, Guarantee, RelationHolds
from ..core.relation.relations import Equal, Precision, Relation
from ..core.system.noise import BoxProbability, BoxProbabilityRange, clopper_pearson
from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.stochastic import StochasticSystem
from ..core.system.systems import with_output
from ..core.system.timedomain import Uncertainty
from .target_point_abstraction import SharedRowTransitions

__all__ = [
    "TargetSetInputs",
    "UncertainLinearDynamics",
    "merge_samples",
    "target_set_abstraction",
    "transition_interval",
    "uncertain_linear_system",
]

SOURCE = "badings2023probabilities"
RESULT = "R-0126"

#: a probability of a known law below this goes to the common bound of a row
_SMALL = 1e-12
#: width of the band around a cell boundary, in cell widths, that counts for both sides
_BAND = 1e-8


# ------------------------------------------------------------------ the system
@dataclass(frozen=True, eq=False)
class UncertainLinearDynamics:
    """:math:`A(\\lambda) x + B(\\lambda) u + c + w` on rows; the disturbance of a row is
    :math:`(w, \\lambda)`, or :math:`\\lambda` alone when ``w_box`` is None. ``A`` (r, n, n) and
    ``B`` (r, n, m) hold the vertices."""

    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    input_vertices: np.ndarray
    w_box: Box | None = None

    def __call__(self, x, u, w) -> np.ndarray:
        lam = w[:, w.shape[1] - len(self.A) :]
        if not np.allclose(lam.sum(axis=1), 1.0):  # an omitted disturbance arrives as zeros
            raise ValueError("give a disturbance (w, lambda) with weights lambda that sum to 1")
        out = np.einsum("ki,iab,kb->ka", lam, self.A, x) + self.c
        out += np.einsum("ki,iab,kb->ka", lam, self.B, u)
        return out if self.w_box is None else out + w[:, : self.c.size]

    @property
    def w_range(self) -> tuple:
        """``(lo, hi)`` of the additive disturbance."""
        if self.w_box is None:
            return np.zeros(self.c.size), np.zeros(self.c.size)
        return self.w_box.lo, self.w_box.hi

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """The smallest box around the noise-free successors of each row of cells, for every
        :math:`\\lambda` and :math:`w` (for fixed :math:`x, u` the successor is affine in
        :math:`\\lambda`, so its extreme values lie at the vertices)."""
        ends = [
            np.add(_range(A, x_lo, x_hi), _range(B, u_lo, u_hi)) for A, B in zip(self.A, self.B)
        ]
        w = self.w_range
        lo = np.min([e[0] for e in ends], axis=0) + self.c + w[0]
        return lo, np.max([e[1] for e in ends], axis=0) + self.c + w[1]


def _range(M, lo, hi) -> tuple:
    """``(lo, hi)`` of ``M z`` over the boxes ``[lo, hi]`` (one per row)."""
    middle, half = 0.5 * (np.asarray(lo) + hi) @ M.T, 0.5 * (np.asarray(hi) - lo) @ np.abs(M).T
    return middle - half, middle + half


def _input_vertices(U) -> np.ndarray:
    """The vertices of the input set. The corners of a box are listed directly and a polytope is
    computed in units of its width per input: the tolerances of the core are absolute, so inputs in
    very different or very small units would otherwise lose vertices. For a polytope that works for
    widths that differ by a factor up to about 1e8 and are not below about 1e-8."""
    if isinstance(U, Box):
        if not (np.all(np.isfinite(U.lo)) and np.all(np.isfinite(U.hi))):
            raise ValueError("the input set must be bounded")
        return np.unique(np.array(list(itertools.product(*zip(U.lo, U.hi)))), axis=0)
    U = as_polytope(U)
    rough = U.vertices()
    if not len(rough):
        raise ValueError("the input set is empty")
    lo, hi = rough.min(axis=0), rough.max(axis=0)
    width = np.where(hi > lo, hi - lo, 1.0)
    H, H_eq = U.H * width, U.H_eq * width
    norm, norm_eq = (np.maximum(np.abs(M).sum(axis=1), np.finfo(float).tiny) for M in (H, H_eq))
    scaled = Polytope(
        H / norm[:, None], (U.k - U.H @ lo) / norm,
        H_eq / norm_eq[:, None], (U.k_eq - U.H_eq @ lo) / norm_eq,
    )  # fmt: skip
    return scaled.vertices() * width + lo


def uncertain_linear_system(
    A, B, state_space, input_space, noise, *, c=None, disturbance: Box | None = None,
    initial=None, name: str = "", state_names=(), input_names=(),
) -> StochasticSystem:  # fmt: skip
    """The system of the module: ``A`` (r, n, n) and ``B`` (r, n, m) are the vertices
    :math:`A_i, B_i`; ``disturbance`` is the box of :math:`w` (dimension n), ``input_space`` a
    :class:`~ddma.core.Box` or a :class:`~ddma.core.Polytope` (in units that give the inputs widths
    of similar size, at most a factor 1e8 apart), ``noise`` a law such as
    :class:`~ddma.core.SampledNoise`.

    The disturbance of the result is :math:`(w, \\lambda)`. Results for it hold for every constant
    :math:`\\lambda` and also when :math:`\\lambda` changes at every step (as in
    :meth:`ddma.core.ParametricSystem.as_disturbance`).

    The guarantee covers the matrices in the convex hull of the vertices. If the matrices depend on
    physical parameters, the hull of their values at the corners of the parameter box contains all
    others only for special dependence, such as affine. It fails in general for the matrices of a
    sampled continuous-time system (``R-0126``, item 6)."""
    A, B = np.array(A, float), np.array(B, float)
    n = int(state_space.dim)
    if A.ndim != 3 or B.ndim != 3 or len(A) != len(B) or not len(A):
        raise ValueError("A and B must have the shapes (r, n, n) and (r, n, m)")
    if A.shape[1:] != (n, n) or B.shape[1:] != (n, int(input_space.dim)):
        raise ValueError(f"the matrices do not fit {n} states and {input_space.dim} inputs")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("the matrices must be finite")
    c = np.zeros(n) if c is None else np.array(c, float).reshape(-1)
    if c.size != n:
        raise ValueError(f"c must have {n} entries")
    if disturbance is not None and not (isinstance(disturbance, Box) and disturbance.dim == n):
        raise TypeError(f"the disturbance must be a Box of dimension {n}")
    corners = _input_vertices(input_space)
    dynamics = UncertainLinearDynamics(A, B, c, corners, disturbance)
    r = len(A)
    simplex = Polytope(-np.eye(r), np.zeros(r), np.ones((1, r)), np.ones(1))
    names = tuple(f"lambda_{i + 1}" for i in range(r))
    if disturbance is not None:
        names = tuple(f"w_{i + 1}" for i in range(n)) + names
    nominal = DiscreteTimeSystem(
        dynamics, state_space, input_space,
        disturbance=Uncertainty(
            support=simplex if disturbance is None else product(disturbance, simplex)
        ),
        initial=initial, name=name or "uncertain linear system", state_names=tuple(state_names),
        input_names=tuple(input_names), disturbance_names=names,
    )  # fmt: skip
    return StochasticSystem.from_nominal(nominal, noise, nominal_box=dynamics.successor_box)


def _dynamics(system) -> UncertainLinearDynamics:
    form = getattr(system, "noise_form", None)
    nominal = getattr(getattr(form, "nominal", None), "__self__", None)
    dynamics = getattr(nominal, "dynamics", None)
    if not isinstance(system, StochasticSystem) or not isinstance(
        dynamics, UncertainLinearDynamics
    ):
        raise TypeError("needs a system built by uncertain_linear_system")
    if form.scale is not None or form.clip_to is not None:
        raise TypeError("needs noise that is added to the state as it is (no scale, no clip_to)")
    if system.measurement_noise is not None:
        raise TypeError("the controller needs the exact state: measurement noise is not covered")
    return dynamics


# ------------------------------------------------------------------ the interface
@dataclass(frozen=True, eq=False)
class TargetSetInputs:
    """The input that answers the ``p``-th enabled target set :math:`T = d + [-h, h]` of cell
    ``q`` at the state :math:`x`: it brings :math:`\\hat A x + \\hat B u + c` into :math:`T`, as
    near to the centre :math:`d` as possible ([badings2023probabilities], eq. (22)).

    "Near" is the Euclidean distance, as in the source, for one input and whenever the best input
    without constraints is allowed. Otherwise it is the largest distance over the coordinates,
    divided by :math:`h` (a linear program); the guarantee holds for every input that reaches
    :math:`T`. ``slack`` (n,) is the tolerance for rounding errors, covered by the bounds of the
    model. In the outside state of :class:`~ddma.core.CellOrOutside` every input answers."""

    A: np.ndarray
    B: np.ndarray
    c: np.ndarray
    targets: np.ndarray
    half: np.ndarray
    first: np.ndarray
    target_of: np.ndarray
    input_set: object
    slack: np.ndarray
    name: str = field(default="target_set_inputs", init=False)

    def target(self, q: int, p: int) -> Box:
        """The target set of input ``p`` in cell ``q``."""
        if not 0 <= p < self.first[q + 1] - self.first[q]:
            raise ValueError(f"input {p} is not enabled in cell {q}")
        a = self.target_of[self.first[q] + p]
        return Box(self.targets[a] - self.half[a], self.targets[a] + self.half[a])

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one input as a :class:`~ddma.core.FiniteSet` (outside the grid: all inputs)."""
        q = int(x_a)
        if q == self.first.size - 2:
            return self.input_set
        T = self.target(q, int(u_a))
        return FiniteSet(self.steer(np.ravel(x_c), T)[None])

    def steer(self, x, T: Box) -> np.ndarray:
        """The input for the state ``x`` and the target set ``T``; it reaches ``T`` up to
        ``slack``. ``ValueError`` if no allowed input does; for an enabled set of size 0 in some
        coordinate this can happen when it lies beyond the reach by about 1e-8 (rounding)."""
        h, m = 0.5 * (T.hi - T.lo), self.B.shape[1]
        gap = 0.5 * (T.lo + T.hi) - self.c - self.A @ x  # wanted value of B u
        V = self._vertices
        u = np.linalg.pinv(self.B) @ gap
        if m == 1:
            b, moves = self.B[:, 0], self.B[:, 0] != 0
            for wide in (h, h + self.slack):
                ends = np.sort([(gap - wide)[moves] / b[moves], (gap + wide)[moves] / b[moves]], 0)
                lo = np.max(ends[0], initial=V.min())
                hi = np.min(ends[1], initial=V.max())
                if lo <= hi:
                    u = np.clip(u, lo, hi)
                    break
        found = self._checked(u, gap, h)
        if found is None and m > 1:
            # Nearest to the centre in units of the target set. With a target set that is thin in
            # some coordinate this trades a small miss there for a shorter distance elsewhere; then
            # any input that reaches the set, in units of the largest numbers
            size = 2e9 * self.slack
            for free, unit in ((0 * h, np.maximum(h, 1e-6 * size)), (h, size)):
                found = self._checked(self._program(gap, free, unit), gap, h)
                if found is not None:
                    break
        if found is None:
            raise ValueError("no input steers this state into the target set")
        return found

    def _program(self, gap, free, unit):
        """The input that minimises the largest ``(|B u - gap| - free) / unit`` over the input set
        (a linear program in weights of its vertices), or None if the solver fails."""
        from scipy.optimize import linprog

        V = self._vertices
        rows, one = self.B @ V.T / unit[:, None], np.ones((len(gap), 1))
        found = linprog(
            np.append(np.zeros(len(V)), 1.0), np.block([[rows, -one], [-rows, -one]]),
            np.concatenate([(free + gap) / unit, (free - gap) / unit]),
            np.append(np.ones(len(V)), 0.0)[None], [1.0], bounds=(0, None),
            options={"primal_feasibility_tolerance": 1e-10},
        )  # fmt: skip
        if found.status != 0:
            return None
        weights = np.maximum(found.x[:-1], 0.0)
        return weights @ V / weights.sum()

    @cached_property
    def _vertices(self) -> np.ndarray:
        return _input_vertices(self.input_set)

    def _checked(self, u, gap, h):
        """``u`` if it lies in the input set up to rounding and brings the nominal successor into
        the target set up to ``slack``, else None. For a box ``u`` is moved into it, if that
        changes the successor by no more than ``slack``."""
        if u is None:
            return None
        if isinstance(self.input_set, Box):
            u, wanted = np.clip(u, self.input_set.lo, self.input_set.hi), u
            if np.any(np.abs(self.B) @ np.abs(u - wanted) > self.slack):
                return None
        else:
            U, V = as_polytope(self.input_set), self._vertices
            size = 1e-10 * np.abs(V).max(axis=0)
            if np.any(u < V.min(axis=0) - size) or np.any(u > V.max(axis=0) + size):
                return None  # the model is built from the vertices
            if np.any(U.H @ u > U.k + np.abs(U.H) @ size):
                return None
            if np.any(np.abs(U.H_eq @ u - U.k_eq) > np.abs(U.H_eq) @ size):
                return None
        return u if np.all(np.abs(self.B @ u - gap) <= h + self.slack) else None

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_targets": int(len(self.targets))}


# ------------------------------------------------------------------ intervals
def transition_interval(sure, possible, n: int, beta: float, method="clopper_pearson") -> tuple:
    """``(lower, upper)`` for the probability of a transition: ``sure`` of ``n`` samples give a box
    inside the cell, ``possible`` a box that meets it. Each of the two bounds fails with
    probability at most ``beta``.

    ``method="source"``: Lemma 1 of [badings2023probabilities], where :math:`\\underline p` solves
    :math:`\\beta / n = \\sum_{i=0}^{n - k} \\binom ni (1 - p)^i p^{n - i}` (0 for :math:`k = 0`),
    and Lemma 2 (Hoeffding), :math:`\\bar p = \\min(1, k / n + \\sqrt{\\log(1/\\beta) / (2n)})`.
    ``method="clopper_pearson"``: the exact binomial bounds at the level :math:`\\beta`, never wider
    (``R-0126``, item 3)."""
    if method not in ("clopper_pearson", "source"):
        raise ValueError("method must be 'clopper_pearson' or 'source'")
    if not 0 < beta < 0.5:
        raise ValueError("beta must lie strictly between 0 and 0.5")
    if method == "clopper_pearson":
        return clopper_pearson(sure, n, 2 * beta)[0], clopper_pearson(possible, n, 2 * beta)[1]
    low = clopper_pearson(sure, n, 2 * beta / n)[0]
    return low, np.minimum(1.0, np.asarray(possible) / n + np.sqrt(np.log(1 / beta) / (2 * n)))


def merge_samples(samples, radius: float) -> tuple:
    """``(lo, hi, count)``: boxes that each hold ``count`` of the samples, no longer than
    ``radius`` along any axis (App. B of [badings2023probabilities], there with a random choice of
    groups and the Euclidean distance; here the samples that share a cell of a grid of that size).
    Counting a box for all its samples gives fewer sure and more possible landings, so the bounds
    stay valid, however the groups are chosen (``R-0126``, item 5). ``radius=0`` merges equal
    samples only."""
    s = np.atleast_2d(np.asarray(samples, float))
    if not radius >= 0:
        raise ValueError("radius must be non-negative")
    key = np.floor(s / radius) if radius > 0 else s
    _, of, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    of = of.ravel()
    lo, hi = np.full((count.size, s.shape[1]), np.inf), np.full((count.size, s.shape[1]), -np.inf)
    np.minimum.at(lo, of, s)
    np.maximum.at(hi, of, s)
    return lo, hi, count


# ------------------------------------------------------------------ the abstraction
def _enabled(X, targets, half, A, B, c, U_corners, size, chunk: int):
    """``(first, target_of)``: the target sets that the nominal system can reach from every state
    of each cell. These are the sets with :math:`\\hat A x + c \\in T_a \\oplus (-\\hat B U)` on the
    cell; the right side is a fixed polytope moved to :math:`d_a`. All in units of ``size``, the
    largest values per coordinate, and with a slack of 1e-10 of these."""
    from scipy.spatial import QhullError

    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    ok = np.zeros((X.n_cells, len(targets)), bool)
    A, B, c = A / size[:, None], B / size[:, None], c / size
    targets, half = targets / size, half / size
    shapes, of = np.unique(half, axis=0, return_inverse=True)
    of = of.ravel()
    n = X.ndim
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
    for s, h in enumerate(shapes):
        points = (signs * h)[:, None] - (U_corners @ B.T)[None]
        try:
            Z = Polytope.from_vertices(points.reshape(-1, n))
        except QhullError:
            Z = None
        if Z is None or len(Z.H_eq):
            raise ValueError(
                "the target sets are too thin: with this input matrix they need a positive size "
                "in every direction that the input does not move"
            )
        H, k = Z.H, Z.k + 1e-10 * np.abs(Z.H).sum(axis=1)
        worst = _range(H @ A, lo, hi)[1] + H @ c  # (cells, rows)
        mine = np.flatnonzero(of == s)
        room = k + targets[mine] @ H.T  # (targets, rows)
        step = max(1, int(chunk) // max(room.size, 1))
        for at in range(0, X.n_cells, step):
            part = worst[at : at + step, None] <= room[None]
            ok[at : at + step, mine] = part.all(axis=2)
    count = ok.sum(axis=1)
    return np.append(0, np.cumsum(count)), np.nonzero(ok)[1]


def _successor_boxes(X, D, nominal, targets, half, q, a, error: str, slack=0.0) -> tuple:
    """``(lo, hi)`` per pair (cell ``q``, target ``a``): a box around the noise-free successors. The
    nominal successor may miss the target set by ``slack``; the bound through the inverse of
    :math:`\\hat B` contains the effect of that, for the others the caller adds ``slack``."""
    A, B = nominal
    x_lo, x_hi = X.cell_boxes(q)
    y_lo, y_hi = targets[a] - half[a], targets[a] + half[a]
    w = D.w_range
    lo, hi = np.full((2, q.size, X.ndim), np.inf)
    hi = -hi
    for Ai, Bi in zip(D.A, D.B):  # T_a plus the hull of Lemma 4, coordinate by coordinate
        e = _range(Ai - A, x_lo, x_hi)
        v = D.input_vertices @ (Bi - B).T
        lo, hi = np.minimum(lo, e[0] + v.min(axis=0)), np.maximum(hi, e[1] + v.max(axis=0))
    lo, hi = y_lo + lo, y_hi + hi
    if error == "answering":
        # every successor of the cell, target set or not
        ends = []
        for Ai, Bi in zip(D.A, D.B):
            v = D.input_vertices @ Bi.T
            ends.append(np.add(_range(Ai, x_lo, x_hi), [[v.min(axis=0)], [v.max(axis=0)]]))
        lo = np.maximum(lo, np.min([e[0] for e in ends], axis=0) + D.c)
        hi = np.minimum(hi, np.max([e[1] for e in ends], axis=0) + D.c)
        if np.linalg.matrix_rank(B) == B.shape[1]:
            # u = B^+ (y - A x - c) for the nominal successor y in T_a
            v = D.input_vertices @ B.T
            n_lo, n_hi = _range(A, x_lo, x_hi)
            y_lo = np.maximum(y_lo - slack, n_lo + v.min(axis=0) + D.c)
            y_hi = np.maximum(np.minimum(y_hi + slack, n_hi + v.max(axis=0) + D.c), y_lo)
            P, ends = np.linalg.pinv(B), []
            # How far the computed inverse may miss u. In a coordinate of much smaller numbers than
            # the others this can be more than the rounding errors that the caller covers.
            x_abs = np.maximum(np.abs(x_lo), np.abs(x_hi)).max(axis=0, initial=0.0)
            y_abs = np.maximum(np.abs(y_lo), np.abs(y_hi)).max(axis=0, initial=0.0)
            miss = 2 * np.abs(P @ B - np.eye(B.shape[1])) @ np.abs(D.input_vertices).max(axis=0)
            terms = np.abs(P) @ (y_abs + np.abs(A) @ x_abs + np.abs(D.c))
            miss += 8 * (sum(B.shape) + 3) * np.finfo(float).eps * terms
            for Ai, Bi in zip(D.A, D.B):
                G = (Bi - B) @ P
                extra = np.abs(Bi - B) @ miss
                extra = np.where(extra > 0.1 * slack, extra, 0.0)
                y = _range(np.eye(X.ndim) + G, y_lo, y_hi)
                x = _range(Ai - A - G @ A, x_lo, x_hi)
                ends.append(np.add(y, x) - G @ D.c + np.array([-extra, extra])[:, None])
            lo = np.maximum(lo, np.min([e[0] for e in ends], axis=0))
            hi = np.minimum(hi, np.max([e[1] for e in ends], axis=0))
        hi = np.maximum(lo, hi)  # equal up to rounding
    return lo + w[0], hi + w[1]


def _size_of(X, D, nominal, targets, half) -> np.ndarray:
    """A bound on the numbers that are added up in a coordinate of the next state. The noise samples
    are left out: the boxes must not depend on them (``R-0126``, item 3), and a sample larger than
    four times this bound takes every box out of the grid anyway."""
    x = np.maximum(np.abs(X.lo), np.abs(X.hi))
    u = np.abs(D.input_vertices).max(axis=0)
    size = np.abs(targets).max(axis=0) + half.max(axis=0) + x + np.abs(D.c)
    for A, B in (*zip(D.A, D.B), nominal):
        size = np.maximum(size, np.abs(A) @ x + np.abs(B) @ u)
    return size + np.abs(D.w_range).max(axis=0)


class _Landings:
    """Where the boxes ``[lo + s_lo, hi + s_hi]`` lie, for rows of boxes and merged samples ``s``:
    ``first`` and ``last`` cell along every axis, ``inside`` the grid, and ``meets`` it."""

    def __init__(self, X, lo, hi, merged):
        s_lo, s_hi, self.count = merged
        self.X, self.R, J = X, len(lo), len(s_lo)
        a = (lo[:, None] + s_lo[None]).reshape(-1, X.ndim)
        b = (hi[:, None] + s_hi[None]).reshape(-1, X.ndim)
        self.inside = np.all((a >= X.lo) & (b <= X.hi), axis=1)
        self.meets = np.all((b >= X.lo) & (a <= X.hi), axis=1)
        self.first, self.last = X.box_to_cells(np.clip(a, X.lo, X.hi), np.clip(b, X.lo, X.hi))
        self.row = np.repeat(np.arange(self.R), J)
        self.weight = np.tile(self.count, self.R)
        self.padded = tuple(r + 1 for r in X.shape)

    def _corners(self, keep):
        """The corners of the index boxes in arrays with one more entry per axis, with signs."""
        for bits in itertools.product((0, 1), repeat=self.X.ndim):
            at = [
                (self.last[keep, i] + 1) if b else self.first[keep, i] for i, b in enumerate(bits)
            ]
            at = np.ravel_multi_index((self.row[keep], *at), (self.R, *self.padded))
            yield at, 1 - 2 * (sum(bits) % 2)

    def sure(self) -> np.ndarray:
        """(rows, cells + 1): the samples whose box lies in the cell, and outside the grid."""
        K = self.X.n_cells
        one = self.inside & np.all(self.first == self.last, axis=1)
        cell = np.ravel_multi_index(tuple(self.first.T), self.X.shape)
        out = np.bincount(
            self.row[one] * (K + 1) + cell[one], self.weight[one], self.R * (K + 1)
        ).reshape(self.R, K + 1)
        out[:, K] = np.bincount(self.row[~self.meets], self.weight[~self.meets], self.R)
        return out

    def possible(self) -> np.ndarray:
        """(rows, cells + 1): the samples whose box meets the cell, and leaves the grid."""
        K, n = self.X.n_cells, self.X.ndim
        total = np.zeros(self.R * int(np.prod(self.padded)))
        for at, sign in self._corners(self.meets):
            total += sign * np.bincount(at, self.weight[self.meets], total.size)
        total = total.reshape(self.R, *self.padded)
        for axis in range(1, n + 1):
            total = np.cumsum(total, axis=axis)
        out = np.empty((self.R, K + 1))
        out[:, :K] = total[(slice(None), *[slice(0, r) for r in self.X.shape])].reshape(self.R, K)
        out[:, K] = np.bincount(self.row[~self.inside], self.weight[~self.inside], self.R)
        return out

    def meeting_other(self, listed) -> np.ndarray:
        """(rows,): the samples whose box meets some cell not in ``listed`` (rows, cells)."""
        table = np.zeros((self.R, *self.padded), np.int64)
        table[(slice(None), *[slice(1, None)] * self.X.ndim)] = ~listed.reshape(
            self.R, *self.X.shape
        )
        for axis in range(1, self.X.ndim + 1):
            table = np.cumsum(table, axis=axis)
        table = table.ravel()
        found = np.zeros(self.row.size, np.int64)
        for at, sign in self._corners(np.arange(self.row.size)):
            found += sign * (-1) ** self.X.ndim * table[at]
        hit = self.meets & (found > 0)
        return np.bincount(self.row[hit], self.weight[hit], self.R)


def _sampled_rows(X, lo, hi, samples, first_batch, radius, chunk: int):
    """Entries ``(row, state, sure, possible)`` and ``other`` per row. The entries of a row are the
    cells that some box of the samples (or of ``first_batch``, if given) meets, and the outside."""
    merged = merge_samples(samples, radius)
    pilot = None if first_batch is None else merge_samples(first_batch, radius)
    per_row = max(2**X.ndim * len(merged[0]), 4 * int(np.prod(np.add(X.shape, 1))))
    step = max(1, int(chunk) // per_row)
    blocks, others = [], []
    for at in range(0, len(lo), step):
        part = slice(at, at + step)
        found = _Landings(X, lo[part], hi[part], merged)
        possible = found.possible()
        if pilot is None:
            listed = possible > 0.5
        else:
            listed = _Landings(X, lo[part], hi[part], pilot).possible() > 0.5
        listed[:, -1] = True
        others.append(found.meeting_other(listed[:, :-1]))
        row, state = np.nonzero(listed)
        blocks.append((at + row, state, found.sure()[row, state], possible[row, state]))
    row, state, sure, possible = (np.concatenate([b[i] for b in blocks]) for i in range(4))
    counts = [np.rint(v).astype(np.int64) for v in (sure, possible, np.concatenate(others))]
    return row, state, *counts


def _known_rows(X, lo, hi, law, chunk: int):
    """``(row, state, lower, upper, rest)`` for a law with computed box probabilities."""
    t_lo, t_hi = X.cell_boxes(np.arange(X.n_cells))
    t_lo, t_hi = np.vstack([t_lo, X.lo]), np.vstack([t_hi, X.hi])
    one = np.ones((1, X.ndim))
    step = max(1, int(chunk) // (20 * len(t_lo)))
    blocks = []
    for at in range(0, len(lo), step):
        low, high = law.box_range(t_lo, t_hi, lo[at : at + step], hi[at : at + step], one, one)
        low, high = np.array(low), np.array(high)
        low[:, -1], high[:, -1] = 1 - high[:, -1], 1 - low[:, -1]
        low, high = np.clip(low, 0, 1), np.clip(np.maximum(low, high), 0, 1)
        keep = high > _SMALL
        keep[:, -1] = True
        row, state = np.nonzero(keep)
        rest = np.where(keep, 0.0, high).max(axis=1)
        blocks.append((at + row, state, low[row, state], high[row, state], rest))
    return tuple(np.concatenate([b[i] for b in blocks]) for i in range(5))


def _nominal(D: UncertainLinearDynamics, nominal) -> tuple:
    """``(A, B)`` from weights of the vertices, a pair of matrices, or None (equal weights)."""
    r = len(D.A)
    if nominal is None:
        nominal = np.full(r, 1.0 / r)
    if isinstance(nominal, tuple):
        if len(nominal) != 2:
            raise ValueError("nominal must be weights or a pair (A, B)")
        A, B = (np.array(M, float) for M in nominal)
        if A.shape != D.A.shape[1:] or B.shape != D.B.shape[1:]:
            raise ValueError("the nominal matrices have the wrong shape")
        return A, B
    v = np.asarray(nominal, float)
    if v.shape != (r,) or np.any(v < 0) or not np.isclose(v.sum(), 1.0):
        raise ValueError(f"nominal must hold {r} weights that are >= 0 and sum to 1")
    return np.tensordot(v, D.A, 1), np.tensordot(v, D.B, 1)


def target_set_abstraction(
    system: StochasticSystem, X: RectangularPartition, *, targets=None, size=None, nominal=None,
    alpha: float | None = None, beta: float | None = None, pilot: int | None = None,
    rows: str = "pair", error: str = "answering", interval: str = "clopper_pearson",
    unseen: str = "bounded", merge: float = 0.0, chunk: int = 20_000_000,
) -> Abstraction:  # fmt: skip
    """The finite model of [badings2023probabilities] and the relation that carries its bounds over
    to the system for every :math:`\\lambda`.

    - ``system``: from :func:`uncertain_linear_system`, with :class:`~ddma.core.SampledNoise`, or
      with a law whose box probabilities are known (then no confidence is involved);
    - ``X``: the grid of the states;
    - ``targets`` (k, n) and ``size`` ((n,) or (k, n)): the target sets are the boxes
      ``targets +- size``; by default the cells. A set that the nominal system can reach from every
      state of a cell is an input there;
    - ``nominal``: weights of the vertices (default: equal), or a pair :math:`(\\hat A, \\hat B)`.
      Any pair is allowed; :math:`\\hat A` may be singular (the source excludes this);
    - exactly one of ``alpha`` and ``beta`` for samples. ``alpha``: the probability over the samples
      that some bound of the model is wrong, split evenly over the bounds of the :math:`M`
      intervals. ``beta``: the same per bound, as in the source; the confidence of the relation is
      then :math:`\\max(0, 1 - 2 \\beta M)`;
    - ``pilot``: how many of the samples, taken from the front, only choose cells (default: a
      quarter, or 0 with ``unseen="zero"``). The cells that their boxes meet get an interval
      each, from the other samples; *all other cells together* get one upper bound. With
      ``pilot=0`` every cell has its own bound, also a cell that no sample reached, and these add
      up;
    - ``rows``: ``"pair"``: one box, and one row of intervals, per cell and target set (the text of
      the source); ``"target"``: one per target set, for all cells where it is an input (the
      authors' code): a smaller model with fewer intervals and larger boxes;
    - ``error``: ``"answering"``, or ``"input_set"`` for the box of the source, in which
      the input may take any value of :math:`U` (``R-0126``, item 4);
    - ``interval``: see :func:`transition_interval`. With ``"source"`` the upper bound for leaving
      the grid comes from Lemma 1 for staying in it, as in the authors' code;
    - ``unseen``: ``"zero"`` gives cells that no sample reached the probability 0, as the authors'
      code does. The samples do not justify it: the relation then has the confidence 0 and a
      note. For comparison only;
    - ``merge``: see :func:`merge_samples`.

    The grid, the target sets and the nominal matrices must be chosen without looking at the
    samples. The model has the cells as states :math:`0, \\dots, K - 1` and one state :math:`K` for
    everything outside the grid, from which any distribution is allowed. The upper bound of
    :func:`~ddma.core.probability_bounds` is about the controllers that use
    :class:`TargetSetInputs` at every step, not about all controllers."""
    if not isinstance(X, RectangularPartition):
        raise TypeError("the state partition must be a RectangularPartition")
    for name, value, allowed in (
        ("rows", rows, ("pair", "target")),
        ("error", error, ("answering", "input_set")),
        ("interval", interval, ("clopper_pearson", "source")),
        ("unseen", unseen, ("bounded", "zero")),
    ):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}")
    D, law = _dynamics(system), system.law
    n = D.c.size
    if X.ndim != n:
        raise ValueError(f"the grid has {X.ndim} coordinates, the system {n}")
    A, B = _nominal(D, nominal)
    if targets is None:
        targets = X.cell_centers(X.all_indices())
    targets = np.array(targets, float)
    if targets.ndim != 2 or targets.shape[1] != n or not len(targets):
        raise ValueError("targets must be a non-empty (k, n) array")
    if size is None:
        size = 0.5 * np.array([np.diff(e).max() for e in X.edges])
    half = np.array(np.broadcast_to(np.asarray(size, float), targets.shape))
    if not (np.all(np.isfinite(targets)) and np.all(np.isfinite(half)) and np.all(half >= 0)):
        raise ValueError("targets and size must be finite, and size >= 0")
    K = X.n_cells

    known = has(law, BoxProbability) and has(law, BoxProbabilityRange)
    samples = None if known else getattr(law, "samples", None)
    if not known and samples is None:
        raise TypeError(
            "the noise must be SampledNoise or have known box probabilities (box_probability "
            "and box_range)"
        )
    if known:
        if alpha is not None or beta is not None or pilot or unseen != "bounded" or merge:
            raise ValueError("alpha, beta, pilot, unseen and merge are for noise from samples")
    else:
        if (alpha is None) == (beta is None):
            raise ValueError("noise known from samples needs exactly one of alpha and beta")
        if pilot is None:
            pilot = len(samples) // 4 if unseen == "bounded" else 0
        if pilot != int(pilot) or not 0 <= pilot < len(samples):
            raise ValueError("pilot must leave at least one sample for counting")
        if pilot and unseen == "zero":
            raise ValueError("pilot is for unseen='bounded'")

    size = _size_of(X, D, (A, B), targets, half)
    first, target_of = _enabled(X, targets, half, A, B, D.c, D.input_vertices, size, chunk)
    q = np.repeat(np.arange(K), np.diff(first))
    # the boxes grow by a small part of a cell, and by more than the tolerances for rounding: 1e-10
    # of ``size`` in _enabled and half of this band in the interface
    band = np.maximum(_BAND * np.array([np.diff(e).min() for e in X.edges]), 1e-9 * size)
    slack = 0.5 * band
    lo, hi = _successor_boxes(X, D, (A, B), targets, half, q, target_of, error, slack)
    if rows == "target":
        used, row = np.unique(target_of, return_inverse=True)
        row = row.ravel()
        joined = np.full((2, used.size, n), np.inf)
        np.minimum.at(joined[0], row, lo)
        np.minimum.at(joined[1], row, -hi)
        lo, hi = joined[0], -joined[1]
    else:
        row = np.arange(q.size)
    lo, hi, R = lo - band, hi + band, len(lo)

    if not R:
        r, state, low, high, rest = (np.zeros(0, t) for t in (int, int, float, float, float))
        confidence, note, parameters = 1.0, "no target set can be reached from any cell; ", {}
    elif known:
        r, state, low, high, rest = _known_rows(X, lo, hi, law, chunk)
        confidence, note, parameters = 1.0, "known noise law; ", {}
    else:
        pilot = int(pilot)
        first_batch, samples = samples[:pilot], samples[pilot:]
        N = len(samples)
        r, state, sure, possible, other = _sampled_rows(
            X, lo, hi, samples, first_batch if pilot else None, merge, chunk
        )
        intervals = r.size + R if pilot else R * (K + 1)
        given = alpha if beta is None else beta
        if not 0 < given < 1:
            raise ValueError("alpha and beta must lie strictly between 0 and 1")
        if beta is None:
            beta, confidence = alpha / (2 * intervals), 1.0 - alpha
        else:
            confidence = max(0.0, 1.0 - 2 * beta * intervals)
        table = transition_interval(np.arange(N + 1), np.arange(N + 1), N, beta, interval)
        low, high = table[0][sure], table[1][possible]
        if interval == "source":
            # leaving the grid is the complement of staying in it, a box: Lemma 1 bounds that
            out = state == K
            high[out] = 1.0 - table[0][N - possible[out]]
        rest = table[1][other] if pilot else np.full(R, table[1][0])
        note = f"{N} noise samples, {intervals} intervals, each bound at the level {beta:.4g}; "
        if pilot:
            note += f"cells chosen by {pilot} other samples; "
        if unseen == "zero":
            rest[:], confidence = 0.0, 0.0
            note += (
                "cells without samples were given the probability 0, which the samples do not "
                "justify (R-0126, item 2): no confidence; "
            )
        parameters = {
            "beta": beta, "intervals": intervals, "samples": N, "pilot": pilot,
            "interval": interval, "unseen": unseen, "merge": merge,
        }  # fmt: skip

    # the outside state has one input, whose row (the last) allows every distribution
    ptr = np.append(0, np.cumsum(np.bincount(r, minlength=R + 1)))
    first, row = np.append(first, first[-1] + 1), np.append(row, R)
    model = SharedRowTransitions(K + 1, ptr, state, low, high, np.append(rest, 1.0), first, row,
                                 joint=bool(pilot))  # fmt: skip
    witness, labels = CellOrOutside(X), IndexSet(K + 1)
    interface = TargetSetInputs(
        A, B, D.c, targets, half, first, target_of, system.input_space, slack
    )
    relation = Relation(KIND, "abstract", Equal(), Precision(), witness, interface)
    guarantee = Guarantee(
        RelationHolds(relation),
        confidence=confidence,
        sources=(
            Citation(SOURCE, "Defs. 5, 6, Thms. 1, 2"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)"),
        ),
        results=(RESULT, "R-0096"),
        note=note + "for all matrices in the hull of the vertices, also when they change at every "
        "step; noise independent over time with one law; the confidence is about the samples "
        "and is not multiplied with any probability; not rounded outward",
    )
    parameters |= {"rows": rows, "error": error}
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        Method("ddma.methods.target_set_abstraction", parameters=parameters),
    )
