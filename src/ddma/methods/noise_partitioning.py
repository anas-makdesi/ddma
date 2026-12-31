"""Interval Markov chains by cutting the noise into pieces, and larger targets for better bounds.

Skovbekk, Laurenti, Frew and Lahijanian 2023 (`skovbekk2023formal`): a random system
:math:`x^+ = f(x, \\varsigma)` whose noise need not be added, need not have one peak and need not be
symmetric is turned into an interval model on the cells of a grid.

1. **Bounds from pieces of the noise** (Thm. 1; :func:`piecewise_landing_range`). Cut the noise
   space into finitely many pieces :math:`c`. From a cell :math:`q`, the pieces that send *all* of
   :math:`q` into a target :math:`A` surely count, those that send *some* state of :math:`q` there
   possibly do:

   .. math:: \\sum_{c :\\, f(q, c) \\subseteq A} \\Pr(c) \\;\\le\\; \\Pr[f(x, \\varsigma) \\in A]
      \\;\\le\\; \\sum_{c :\\, f(q, c) \\cap A \\ne \\emptyset} \\Pr(c), \\qquad x \\in q.

2. **The best pieces** (Thm. 2, Cors. 2 and 3; :func:`sure_noise`, :func:`possible_noise`). When
   the noise is added to, or multiplies, each coordinate of a noise-free successor that lies in a
   box, the noise values that surely (possibly) lead into a box are intervals per coordinate, at
   most two of them. :class:`ComponentNoiseSystem` uses them; it needs nothing but the
   distribution function of each noise coordinate, so mixtures are allowed (:class:`Mixture1D`).
3. **Several cells as one target** (Alg. 1; :func:`cluster_bounds`). After the verification, some
   cells next to each other are read as one successor. The bounds on the probability of landing in
   the larger box are better, so the verified probabilities can improve without a finer grid.

What ddma adds or does differently (statements and proofs: ``R-0125``):

- products with any sign, not only with positive numbers;
- ``rule="shift"``: for a law made of parts with log-concave densities, the smallest and largest
  probability over the box of noise-free successors (``R-0090``), never worse than the best pieces.
  Use it when the law allows it: with ``"pieces"`` a finer grid does not close the gap. If images
  are half as wide as cells in two dimensions, the pieces leave 75 % of the probability of every
  step open on every fine grid; with ``"shift"`` that share goes to 0 with the size of the cells;
- coordinates of the noise must be independent. The source asks for uncorrelated ones, which is
  not enough for its product of probabilities;
- with a time limit, Alg. 1 has to count steps: the improved numbers of one step are built from
  those of the step before. Applied to the numbers of the last step, as printed, it can return a
  "lower bound" that is too large.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core.bound.dynamics import BoxDynamics, PointDynamics
from ..core.capability import has
from ..core.finite_model.random_abstraction import (
    CellOrOutside,
    ProbabilityBounds,
    _is_model_of,
    _masks,
    probability_bounds,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.guarantee.abstractions import Abstraction
from ..core.guarantee.guarantees import Citation, Guarantee
from ..core.system.noise import BoxProbability, coordinate_range
from ..core.system.stochastic import (
    LandingProbability,
    LandingRange,
    LandingRanges,
    StochasticSystem,
)
from ..core.system.stochastic import _boxes as _target_boxes
from ..core.system.timedomain import DiscreteTime

__all__ = [
    "ClusterBounds",
    "ComponentNoiseSystem",
    "Mixture1D",
    "cluster_bounds",
    "component_noise_system",
    "piecewise_landing_range",
    "possible_noise",
    "sure_noise",
]

SOURCE = "skovbekk2023formal"
RESULT = "R-0125"
ENTERS = ("add", "multiply")
RULES = ("pieces", "shift")
_EPS = np.finfo(float).eps
_TINY = np.finfo(float).tiny


# ------------------------------------------------------------------ laws
class Mixture1D:
    """A one-dimensional law that draws from ``components[k]`` with probability ``weights[k]``.

    The density may have several peaks, so :class:`~ddma.core.IndependentNoise` can hold it as a
    coordinate and gives landing probabilities, but refuses the exact range over a cell
    (``box_range`` rests on one peak). :class:`ComponentNoiseSystem` gives that range."""

    def __init__(self, weights, components):
        w = np.array(weights, dtype=float)
        self.components = tuple(components)
        if w.ndim != 1 or w.size != len(self.components) or not w.size:
            raise ValueError("a mixture needs one weight per component")
        if not (np.all(np.isfinite(w)) and np.all(w > 0) and abs(w.sum() - 1.0) <= 1e-12):
            raise ValueError("the weights must be positive and sum to 1")
        w = w / w.sum()
        w.setflags(write=False)
        self.weights = w
        self.lower = float(min(c.lower for c in self.components))
        self.upper = float(max(c.upper for c in self.components))

    def mass(self, a, b):
        """``(p, err)``: the probability of ``[a, b]`` and a bound on its rounding error (zero
        where the probability is exactly 0 or 1)."""
        parts = [c.mass(a, b) for c in self.components]
        p = sum(w * q for w, (q, _) in zip(self.weights, parts))
        sure = np.all([(q == 1.0) & (e == 0.0) for q, e in parts], axis=0)
        never = np.all([(q == 0.0) & (e == 0.0) for q, e in parts], axis=0)
        err = sum(w * e for w, (_, e) in zip(self.weights, parts)) + 4 * len(parts) * _EPS
        exact = sure | never
        return np.where(exact, sure, np.clip(p, 0.0, 1.0)), np.where(exact, 0.0, err)

    def best_start(self, length):
        """Not known for a law with several peaks: TypeError."""
        raise TypeError(
            "the range of a landing probability over a cell needs a density with one peak "
            "(log-concave); for a mixture use ddma.methods.noise_partitioning"
        )

    best_rate = best_start

    def reflected(self) -> Mixture1D:
        """The law of :math:`-\\varsigma`."""
        return Mixture1D(self.weights, [c.reflected() for c in self.components])

    def sample(self, rng, n: int):
        """``n`` independent draws."""
        which = rng.choice(self.weights.size, size=int(n), p=self.weights)
        out = np.empty(int(n))
        for k, c in enumerate(self.components):
            at = np.flatnonzero(which == k)
            out[at] = c.sample(rng, at.size)
        return out

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "mixture_1d",
            "weights": self.weights.tolist(),
            "components": [c.to_dict() for c in self.components],
        }


# ------------------------------------------------------------------ the pieces of the noise
def _divide(a, z):
    """``a / z`` with infinite ``a`` allowed and ``z != 0``."""
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        return a / z


def _solve(a, b, z, enters: str):
    """The interval of noise values that send the one noise-free successor ``z`` into ``[a, b]``;
    ``lo > hi`` when there is none."""
    if enters == "add":
        return a - z, b - z
    zero = z == 0
    d = np.where(zero, 1.0, z)
    lo, hi = _divide(np.where(z > 0, a, b), d), _divide(np.where(z > 0, b, a), d)
    hit = (a <= 0) & (b >= 0)
    lo = np.where(zero, np.where(hit, -np.inf, np.inf), lo)
    return lo, np.where(zero, np.where(hit, np.inf, -np.inf), hi)


def sure_noise(a, b, z_lo, z_hi, enters: str = "add") -> tuple:
    """``(lo, hi)``: the noise values :math:`v` with :math:`z + v \\in [a, b]` (``"add"``) or
    :math:`z v \\in [a, b]` (``"multiply"``) for **every** :math:`z \\in [z_{lo}, z_{hi}]`; an
    interval, empty when ``lo > hi``. Arrays are matched entry by entry.

    These are :math:`(\\epsilon_3, \\epsilon_4)` of `skovbekk2023formal`, Cor. 2 (which prints
    0, 0 where the interval here is empty) and, for positive numbers, Cor. 3; any sign:
    ``R-0125``, item 2."""
    a, b, z_lo, z_hi = _numbers(a, b, z_lo, z_hi, enters)
    l1, h1 = _solve(a, b, z_lo, enters)
    l2, h2 = _solve(a, b, z_hi, enters)
    return np.maximum(l1, l2), np.minimum(h1, h2)


def possible_noise(a, b, z_lo, z_hi, enters: str = "add") -> tuple:
    """``((lo, hi), (lo, hi))``: two disjoint intervals, either may be empty (``lo > hi``), that
    hold the noise values with :math:`z + v \\in [a, b]` or :math:`z v \\in [a, b]` for **some**
    :math:`z \\in [z_{lo}, z_{hi}]`.

    The first is :math:`(\\epsilon_1, \\epsilon_2)` of `skovbekk2023formal`, Cor. 2 and, for
    positive numbers, Cor. 3. The second is only needed for a product when :math:`z` can have both
    signs (``R-0125``, item 2)."""
    a, b, z_lo, z_hi = _numbers(a, b, z_lo, z_hi, enters)
    none = np.full(a.shape, np.inf), np.full(a.shape, -np.inf)
    if enters == "add":
        return (a - z_hi, b - z_lo), none
    # one sign: mirror z <= 0 to z >= 0
    flip = z_hi <= 0
    A, B = np.where(flip, -b, a), np.where(flip, -a, b)
    C, D = np.where(flip, -z_hi, z_lo), np.where(flip, -z_lo, z_hi)
    c, d = np.where(C > 0, C, 1.0), np.where(D > 0, D, 1.0)
    # least v: A / D for A > 0, A / C otherwise; largest v: B / C for B >= 0, B / D otherwise
    lo = np.where(A > 0, np.where(D > 0, _divide(A, d), np.inf),
                  np.where(C > 0, _divide(A, c), -np.inf))  # fmt: skip
    hi = np.where(B >= 0, np.where(C > 0, _divide(B, c), np.inf),
                  np.where(D > 0, _divide(B, d), -np.inf))  # fmt: skip
    missed = (D == 0) & ((A > 0) | (B < 0))  # z = 0 only, and the target does not hold 0
    lo, hi = np.where(missed, np.inf, lo), np.where(missed, -np.inf, hi)
    both = (z_lo < 0) & (z_hi > 0)
    n, p = np.where(both, z_lo, -1.0), np.where(both, z_hi, 1.0)
    # a target that holds 0 is reached with z = 0, whatever the noise is
    with_zero = both & (a <= 0) & (b >= 0)
    above, below = both & (a > 0), both & (b < 0)
    lo = np.where(with_zero, -np.inf, np.where(above, _divide(a, p), lo))
    hi = np.where(with_zero, np.inf, np.where(above, np.inf, hi))
    lo, hi = np.where(below, _divide(b, n), lo), np.where(below, np.inf, hi)
    low2 = np.where(above | below, -np.inf, np.inf)
    high2 = np.where(above, _divide(a, n), np.where(below, _divide(b, p), -np.inf))
    return (lo, hi), (low2, high2)


def _numbers(a, b, z_lo, z_hi, enters):
    if enters not in ENTERS:
        raise ValueError(f"enters must be one of {ENTERS}")
    out = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (a, b, z_lo, z_hi)))
    if np.any(np.isnan(out)) or np.any(out[0] > out[1]) or np.any(out[2] > out[3]):
        raise ValueError("the ends of the intervals must satisfy lo <= hi")
    if not (np.all(np.isfinite(out[2])) and np.all(np.isfinite(out[3]))):
        raise ValueError("the noise-free successors must be bounded")
    return out


def _mass(law, lo, hi):
    """The probability of a possibly empty interval, with its error bound."""
    empty = ~(lo <= hi)
    p, err = law.mass(np.where(empty, 0.0, lo), np.where(empty, 0.0, hi))
    return np.where(empty, 0.0, p), np.where(empty, 0.0, err)


def _range_by_pieces(law, a, b, z_lo, z_hi, enters):
    """Cors. 2 and 3 for one coordinate, both ends moved outwards by the rounding error."""
    p, err = _mass(law, *sure_noise(a, b, z_lo, z_hi, enters))
    one, two = possible_noise(a, b, z_lo, z_hi, enters)
    q1, e1 = _mass(law, *one)
    q2, e2 = _mass(law, *two)
    return np.clip(p - err, 0.0, 1.0), np.clip(q1 + q2 + e1 + e2, 0.0, 1.0)


def _range_by_shift(law, a, b, z_lo, z_hi, enters):
    """The smallest and largest probability over ``[z_lo, z_hi]``, part by part of a mixture."""
    if isinstance(law, Mixture1D):
        parts = [_range_by_shift(c, a, b, z_lo, z_hi, enters) for c in law.components]
        lo = sum(w * p for w, (p, _) in zip(law.weights, parts))
        hi = sum(w * p for w, (_, p) in zip(law.weights, parts))
        slack = 4 * len(parts) * _EPS
        sure = np.all([p == 1.0 for p, _ in parts], axis=0)
        never = np.all([p == 0.0 for _, p in parts], axis=0)
        lo = np.where(sure, 1.0, np.maximum(lo - slack, 0.0))
        return lo, np.where(never, 0.0, np.minimum(hi + slack, 1.0))
    if enters == "add":
        return coordinate_range(law, a, b, z_lo, z_hi, 1.0, 1.0)
    # a product with z >= 0 is a noise size; for z <= 0 mirror the law
    lo, hi = np.ones(np.broadcast(a, z_lo).shape), np.zeros(np.broadcast(a, z_lo).shape)
    mirrored = law.reflected()
    for one, s_lo, s_hi, there in (
        (law, np.maximum(z_lo, 0.0), np.maximum(z_hi, 0.0), z_hi >= 0),
        (mirrored, np.maximum(-z_hi, 0.0), np.maximum(-z_lo, 0.0), z_lo < 0),
    ):
        with np.errstate(over="ignore"):  # a target edge at 0: best scale 1 / tiny
            p, q = coordinate_range(one, a, b, 0.0, 0.0, s_lo, s_hi)
        lo, hi = np.where(there, np.minimum(lo, p), lo), np.where(there, np.maximum(hi, q), hi)
    return lo, hi


# ------------------------------------------------------------------ any partition of the noise
def piecewise_landing_range(
    post_lo, post_hi, prob, targets, *, inner=None, complete=False
) -> tuple:
    """``(lo, hi)``, arrays (K, J): bounds on the probability of landing in J targets from K cells
    for **any** finite cover of the noise by pieces (`skovbekk2023formal`, Thm. 1).

    - ``post_lo``, ``post_hi`` (K, M, n): a box that contains :math:`\\{f(x, v) : x \\in q,
      v \\in c\\}` for each cell and each of the M pieces;
    - ``prob`` (M,): the probabilities of the pieces. They must overlap only in sets of
      probability 0. A sum below 1 is allowed: the missing mass may land anywhere, so it is added
      to the upper bounds;
    - ``complete``: the pieces hold every noise value, up to probability 0. Only then can an
      upper bound be exactly 0 and a lower bound exactly 1. For Gaussian noise give the tails as
      pieces of their own: the pieces on ``[-9, 9]`` alone have a sum that rounds to 1, although
      something is missing;
    - ``targets``: a list of boxes or a pair of corner arrays (J, n);
    - ``inner``: upper corners of closed boxes inside the targets, for targets that do not contain
      their upper sides (default: the targets are closed).

    The best pieces for each pair of cell and target are known when the noise acts on each
    coordinate by a sum or a product (:class:`ComponentNoiseSystem`); this function is for all
    other dynamics, with the pieces chosen by the caller."""
    post_lo, post_hi = np.asarray(post_lo, float), np.asarray(post_hi, float)
    prob = np.asarray(prob, float)
    if post_lo.ndim != 3 or post_lo.shape != post_hi.shape or prob.shape != post_lo.shape[1:2]:
        raise ValueError("post_lo and post_hi need the shape (K, M, n) and prob the shape (M,)")
    if not np.all(post_lo <= post_hi):  # also refuses NaN
        raise ValueError("the boxes of the successors must satisfy lo <= hi")
    if not np.all(prob >= 0) or prob.sum() > 1 + 1e-12:
        raise ValueError("prob must be nonnegative and sum to at most 1")
    if complete and prob.sum() < 1 - 1e-12:
        raise ValueError("complete=True, but the probabilities do not sum to 1")
    t_lo, t_hi, _ = _target_boxes(targets, post_lo.shape[2])
    if not np.all(t_lo <= t_hi):
        raise ValueError("the target boxes must satisfy lo <= hi")
    t_in = t_hi if inner is None else np.atleast_2d(np.asarray(inner, float))
    if t_in.shape != t_hi.shape or not np.all(t_in <= t_hi):
        raise ValueError("inner must hold one corner per target, not above its upper corner")
    lo, hi = np.empty((2, post_lo.shape[0], t_lo.shape[0]))
    slack = 4 * prob.size * _EPS
    rest, excess = max(1.0 - prob.sum(), 0.0) + slack, max(prob.sum() - 1.0, 0.0) + slack
    for j in range(t_lo.shape[0]):
        inside = np.all((post_lo >= t_lo[j]) & (post_hi <= t_in[j]), axis=2)
        meets = np.all((post_lo <= t_hi[j]) & (post_hi >= t_lo[j]), axis=2)
        lo[:, j] = np.maximum(inside @ prob - excess, 0.0)
        hi[:, j] = np.minimum(meets @ prob + rest, 1.0)
        if complete:
            lo[inside.all(axis=1), j] = 1.0
            hi[~meets.any(axis=1), j] = 0.0
    return lo, hi


# ------------------------------------------------------------------ the system
class _ComponentDynamics:
    """Coordinate by coordinate a sum or a product of the noise-free successor and the noise."""

    def __init__(self, nominal: Callable, times):
        self.nominal, self.times = nominal, times

    def __call__(self, X, U, W, S):
        z = np.asarray(self.nominal(X, U, W), float)
        return np.where(self.times, z * S, z + S)


@dataclass(frozen=True, eq=False)
class ComponentNoiseSystem(StochasticSystem):
    """:math:`x_i^+ = z_i + \\varsigma_i` or :math:`x_i^+ = z_i \\varsigma_i` with the noise-free
    successor :math:`z = f_0(x, u, w)` and independent noise coordinates
    (`skovbekk2023formal`, Def. 4, Example 1). Make one with :func:`component_noise_system`.

    ``enters``: ``"add"`` or ``"multiply"`` per coordinate. ``nominal_box``: a box that contains
    :math:`f_0` over boxes of states and inputs and every disturbance. ``rule``: ``"pieces"``: the
    best pieces of the noise (Cors. 2, 3), for every law with a distribution function;
    ``"shift"`` is the smallest and largest probability over the box of :math:`z`, for
    log-concave densities and mixtures of them, never worse and at most a few times slower.

    It offers :class:`~ddma.core.LandingRanges`, so :func:`ddma.core.interval_abstraction` turns it
    into an interval model."""

    enters: tuple = ()
    nominal_box: Callable = None
    rule: str = "pieces"

    def __post_init__(self):
        super().__post_init__()
        if len(self.enters) != self.n_x or any(e not in ENTERS for e in self.enters):
            raise ValueError(f"enters needs one of {ENTERS} per state")
        if self.rule not in RULES:
            raise ValueError(f"rule must be one of {RULES}")
        if not callable(self.nominal_box):
            raise TypeError("nominal_box must be a function of boxes of states and inputs")
        if not isinstance(self.dynamics, _ComponentDynamics):
            raise TypeError("make this system with component_noise_system")
        parts = getattr(self.law, "components", None)
        if not has(self.law, BoxProbability) or parts is None or len(parts) != self.n_x:
            raise TypeError(
                f"the noise needs {self.n_x} independent coordinates with known laws "
                "(IndependentNoise, UniformNoise, GaussianNoise with a diagonal covariance)"
            )
        if self.rule == "shift":
            for law in parts:
                for one in law.components if isinstance(law, Mixture1D) else (law,):
                    if isinstance(one, Mixture1D) or not hasattr(one, "best_rate"):
                        raise TypeError('rule="shift" needs log-concave laws or mixtures of them')

    def capabilities(self) -> tuple:
        """Random successors, landing probabilities and their ranges over cells."""
        return (*super().capabilities(), LandingProbability, LandingRanges)

    def landing_probability(self, x, u, targets, w=None) -> np.ndarray:
        """As :meth:`ddma.core.StochasticSystem.landing_probability`."""
        if self.n_w and w is None:
            raise TypeError("the landing probability depends on the disturbance: give w")
        X, U, W, one_x = self._point_rows(x, u, w)
        lo, hi, one_a = _target_boxes(targets, self.n_x)
        if not np.all(lo <= hi):
            raise ValueError("the target boxes must satisfy lo <= hi")
        z = np.asarray(self.dynamics.nominal(X, U, W), float)
        if z.shape != X.shape or not np.all(np.isfinite(z)):
            raise ValueError(f"the noise-free successors must be finite, with shape {X.shape}")
        p = 1.0
        for i, law in enumerate(self.law.components):
            v = _solve(lo[None, :, i], hi[None, :, i], z[:, None, i], self.enters[i])
            p = p * _mass(law, *v)[0]
        p = p[0] if one_x else p
        return p[..., 0] if one_a else p

    def landing_range(self, x_lo, x_hi, u_lo, u_hi, targets, beta=None) -> LandingRange:
        """As :meth:`ddma.core.StochasticSystem.landing_range`, by the chosen ``rule``. The
        coordinates are independent, so the ranges multiply. ``beta`` is not used: the law is
        known."""
        x_lo, x_hi = (np.atleast_2d(np.asarray(v, float)) for v in (x_lo, x_hi))
        k, n = x_lo.shape
        if x_hi.shape != x_lo.shape or n != self.n_x or not np.all(x_lo <= x_hi):
            raise ValueError(f"the state cells need {self.n_x} columns and lo <= hi")
        u_lo, u_hi = (np.asarray(v, float).reshape(-1, self.n_u) for v in (u_lo, u_hi))
        u_lo, u_hi = (np.broadcast_to(v, (k, self.n_u)) for v in (u_lo, u_hi))
        lo, hi, _ = _target_boxes(targets, n)
        if not np.all(lo <= hi):
            raise ValueError("the target boxes must satisfy lo <= hi")
        z_lo, z_hi = (np.asarray(v, float) for v in self.nominal_box(x_lo, x_hi, u_lo, u_hi))
        if z_lo.shape != (k, n) or z_hi.shape != (k, n):
            raise ValueError(f"nominal_box must return two arrays of shape ({k}, {n})")
        if not np.all(np.isfinite(z_lo) & np.isfinite(z_hi) & (z_lo <= z_hi)):
            raise ValueError("the boxes of nominal_box must be bounded and satisfy lo <= hi")
        of = _range_by_pieces if self.rule == "pieces" else _range_by_shift
        p_lo, p_hi = np.ones((2, k, lo.shape[0]))
        possible = np.ones(p_hi.shape, bool)
        for i, law in enumerate(self.law.components):
            # the cells of a partition share their sides: compute each side once
            side, at = np.unique(np.stack([lo[:, i], hi[:, i]]), axis=1, return_inverse=True)
            a, b = of(law, side[None, 0], side[None, 1], z_lo[:, None, i], z_hi[:, None, i],
                      self.enters[i])  # fmt: skip
            a, b = a[:, at.reshape(-1)], b[:, at.reshape(-1)]
            p_lo, p_hi, possible = p_lo * a, p_hi * b, possible & (b > 0)
        eps = n * _EPS  # the products are rounded; 0 and 1 stay exact
        p_lo = np.where(p_lo == 1.0, 1.0, p_lo * (1 - eps))
        p_hi = np.where(possible, np.clip(p_hi * (1 + eps), _TINY, 1.0), 0.0)
        return LandingRange(p_lo, p_hi)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**super().to_dict(), "enters": list(self.enters), "rule": self.rule}


def component_noise_system(
    nominal, noise, *, enters="add", nominal_box=None, rule: str = "pieces", name=None
) -> ComponentNoiseSystem:
    """A :class:`ComponentNoiseSystem` from a system without noise.

    - ``nominal``: a discrete-time system with :class:`~ddma.core.PointDynamics`; its spaces,
      disturbance, outputs and labels are kept;
    - ``noise``: independent coordinates with known laws, one per state, for example
      ``IndependentNoise([Mixture1D([0.5, 0.5], [Uniform1D(-2, -1), Uniform1D(1, 2)]), ...])``. For
      :math:`B \\varsigma` with a matrix the sums :math:`b_i^\\top \\varsigma` are in general
      dependent: not covered;
    - ``enters``: ``"add"`` or ``"multiply"``, one for all coordinates or one each;
    - ``nominal_box``: a :class:`~ddma.core.BoxDynamics` or a function with the signature of its
      ``successor_box``; default: that of ``nominal``."""
    if getattr(nominal, "noise", None) is not None:
        raise TypeError("the nominal system already has random noise")
    if not has(nominal, PointDynamics) or not isinstance(nominal.time, DiscreteTime):
        raise TypeError("the nominal system must be a discrete-time system with step")
    if nominal_box is None and has(nominal, BoxDynamics):
        nominal_box = nominal
    if nominal_box is not None and has(nominal_box, BoxDynamics):
        nominal_box = nominal_box.successor_box
    enters = (enters,) * nominal.n_x if isinstance(enters, str) else tuple(enters)
    return ComponentNoiseSystem(
        _ComponentDynamics(nominal.step, np.array([e == "multiply" for e in enters])),
        nominal.state_space,
        nominal.input_space,
        noise=noise,
        disturbance=nominal.disturbance,
        n_w=nominal.n_w,
        output_space=nominal.output_space,
        initial=nominal.initial,
        time=nominal.time,
        measurement_noise=nominal.measurement_noise,
        output_map=nominal.output_map,
        name=nominal.name if name is None else name,
        state_names=getattr(nominal, "state_names", ()),
        input_names=getattr(nominal, "input_names", ()),
        disturbance_names=getattr(nominal, "disturbance_names", ()),
        enters=enters,
        nominal_box=nominal_box,
        rule=rule,
    )


# ------------------------------------------------------------------ several cells as one target
@dataclass(frozen=True, eq=False)
class ClusterBounds:
    """What :func:`cluster_bounds` returns, per cell and, last, for the outside of the grid.

    - ``lower``, ``upper``: bounds on the probability of the goal from every state of the cell;
    - ``start``: the :class:`~ddma.core.ProbabilityBounds` of the interval model alone;
    - ``sweeps``: how often all cells were visited;
    - ``guarantee``: what the two numbers claim, built on that of ``start``."""

    lower: np.ndarray
    upper: np.ndarray
    start: ProbabilityBounds
    sweeps: int
    guarantee: Guarantee

    @property
    def improved(self) -> np.ndarray:
        """The cells with a better lower or upper bound than ``start`` (by more than 1e-9)."""
        better = np.maximum(self.lower - self.start.lower, self.start.upper - self.upper)
        return better > 1e-9


def _least_mean(lower, upper, v):
    """Per row the smallest mean of ``v`` over the distributions with ``lower <= p <= upper``
    (`givan2000bounded`). Mass missing or in excess by rounding counts against the bound."""
    order = np.argsort(v, axis=1, kind="stable")
    low, up, v = (np.take_along_axis(a, order, axis=1) for a in (lower, upper, v))
    left = 1.0 - low.sum(axis=1)
    before = np.cumsum(up - low, axis=1) - (up - low)
    take = np.clip(left[:, None] - before, 0.0, up - low)
    short = np.maximum(left - take.sum(axis=1), 0.0)
    return ((low + take) * v).sum(axis=1) + short * v[:, 0] + np.minimum(left, 0.0) * v[:, -1]


def _growing_boxes(value, start):
    """Nested boxes of a small array, from the entry ``start`` to the whole array: each step adds
    the layer whose smallest entry is largest. Returns corners ``(first, last)``, inclusive, and
    the smallest entry of each box."""
    first, last = np.array(start), np.array(start)
    least = value[tuple(start)]
    boxes = [(first.copy(), last.copy(), least)]
    while True:
        best = None
        for i in range(value.ndim):
            for side in (0, 1):
                at = first[i] - 1 if side == 0 else last[i] + 1
                if not 0 <= at < value.shape[i]:
                    continue
                layer = [slice(a, b + 1) for a, b in zip(first, last)]
                layer[i] = at
                worst = value[tuple(layer)].min()
                if best is None or worst > best[0]:
                    best = (worst, i, side)
        if best is None:
            break
        worst, i, side = best
        if side == 0:
            first[i] -= 1
        else:
            last[i] += 1
        least = min(least, worst)
        boxes.append((first.copy(), last.copy(), least))
    f, g, v = zip(*boxes)
    return np.array(f), np.array(g), np.array(v)


class _Clusters:
    """The better one-step bounds of an interval model with one input."""

    def __init__(self, system, model, X, U):
        self.system, self.X, self.K = system, X, X.n_cells
        self.model = model
        self.ptr, self.idx, self.low, self.up = model.table()
        self.u = U.cell_boxes(np.zeros(1, int))
        # the closed box of a cell contains it; the box up to `inner` lies in it
        self.edges = X.edges

    def _targets(self, first, last):
        lo = np.stack([e[first[:, i]] for i, e in enumerate(self.edges)], axis=1)
        hi = np.stack([e[last[:, i] + 1] for i, e in enumerate(self.edges)], axis=1)
        return lo, hi, np.where(hi < self.X.hi, np.nextafter(hi, -np.inf), hi)

    def best(self, q: int, V) -> float:
        """The largest of the smallest means of ``V`` from cell ``q``, over the clusters tried."""
        at = slice(self.ptr[q], self.ptr[q + 1])
        to, low, up = self.idx[at], self.low[at], self.up[at]
        cell = to < self.K
        if cell.sum() < 2:
            return -np.inf
        where = np.stack(np.unravel_index(to[cell], self.X.shape), axis=1)
        corner = where.min(axis=0)
        value = np.full(where.max(axis=0) - corner + 1, np.inf)  # inf: never reached from q
        value[tuple((where - corner).T)] = V[to[cell]]
        start = np.lexsort((up[cell], V[to[cell]]))[-1]
        first, last, least = _growing_boxes(value, where[start] - corner)
        first, last, least = first[1:] + corner, last[1:] + corner, least[1:]
        t_lo, t_hi, t_in = self._targets(first, last)
        box = (*self.X.cell_boxes(np.array([q])), *self.u)
        c_low = self.system.landing_range(*box, (t_lo, t_in)).lo[0]
        c_up = self.system.landing_range(*box, (t_lo, t_hi)).hi[0]
        member = np.zeros((least.size, to.size), bool)
        member[:, cell] = np.all((where >= first[:, None]) & (where <= last[:, None]), axis=2)
        # what the single cells say about the cluster holds as well
        slack = to.size * _EPS
        c_low = np.maximum(c_low, (member * low).sum(axis=1) - slack)
        c_up = np.maximum(np.minimum(c_up, (member * up).sum(axis=1) + slack), c_low)
        rows = [
            np.column_stack([np.where(member, 0.0, one), of_cluster])
            for one, of_cluster in ((low, c_low), (up, c_up))
        ]
        v = np.column_stack([np.broadcast_to(V[to], member.shape), least])
        return float(_least_mean(*rows, v).max())

    def step(self, V, free, chosen, highest: bool) -> np.ndarray:
        """One step back from the values ``V``: at the ``free`` states the bound of the interval
        model, and at the ``chosen`` ones the better of it and those of the clusters."""
        new, rows = V.copy(), np.flatnonzero(free)
        new[rows] = self.model.mean(V, highest, rows)
        sign = -1.0 if highest else 1.0
        for q in np.flatnonzero(chosen & free):
            new[q] = sign * max(sign * new[q], self.best(q, sign * V))
        return np.clip(new, 0.0, 1.0)


def cluster_bounds(
    system, abstraction: Abstraction, horizon: int | None, *, safe=None, target=None, avoid=None,
    sweeps: int = 20, tol: float = 1e-6,
) -> ClusterBounds:  # fmt: skip
    """Better bounds on the probability of a goal without a finer grid: for each cell, some
    neighbouring successors are read as one larger target (`skovbekk2023formal`, Alg. 1).

    - ``system``: the random system that ``abstraction`` was built from by
      :func:`ddma.core.interval_abstraction`, on a full grid and with one input cell (the source
      verifies systems without a choice of input);
    - ``horizon``, ``safe``, ``target``, ``avoid``: the goal, as in
      :func:`ddma.core.probability_bounds`;
    - ``sweeps``, ``tol``: without a time limit all undecided cells are visited again until no
      number changes by more than ``tol``, at most ``sweeps`` times. Every sweep ends with valid
      bounds. With a time limit there is one sweep per step, and these two are not used.

    **Which cells to join** is left open by the source. For the lower bound ddma starts from the
    successor with the largest value and adds, one layer at a time, the neighbouring row of cells
    whose smallest value is largest, up to all successors; it keeps the box with the best result.
    For the upper bound the same with small values. The single cells are kept when they are better.

    **Order.** The source updates the numbers in place, cell after cell; here a sweep uses the
    numbers of the sweep before. With a time limit this is not a matter of taste (module
    docstring; ``R-0125``, item 5)."""
    X = getattr(abstraction.relation.witness, "partition", None)
    if not isinstance(abstraction.relation.witness, CellOrOutside) or not isinstance(
        X, RectangularPartition
    ):
        raise TypeError("clusters need an interval model on a full grid (interval_abstraction)")
    if abstraction.method is None or abstraction.method.name != "ddma.core.interval_abstraction":
        raise TypeError("clusters need a result of interval_abstraction")
    if (
        not _is_model_of(abstraction, system)
        or abstraction.concrete.disturbance is not system.disturbance
        or not has(system, LandingRanges)
    ):
        raise ValueError("abstraction is not a model of this system")
    if not has(system.law, BoxProbability):
        raise ValueError(
            "clusters depend on the bounds, and so would the confidence of noise known from samples"
        )
    model = abstraction.abstract.stochastic_transitions()
    if model.n_inputs != 1 or not model.enabled_mask.all():
        raise NotImplementedError("clusters are for a system without a choice of input")
    if sweeps < 0 or not tol >= 0:
        raise ValueError("sweeps and tol must be >= 0")
    start = probability_bounds(abstraction, horizon, safe=safe, target=target, avoid=avoid)
    n = model.n_states
    none = np.zeros(n, bool)
    S_in, S_out = (~none, ~none) if safe is None else _masks(abstraction, safe)
    A_in, A_out = (none, none) if avoid is None else _masks(abstraction, avoid)
    T_in, T_out = (none, none) if target is None else _masks(abstraction, target)
    ways = _Clusters(system, model, X, abstraction.relation.interface.partition)
    cells = np.arange(n) < X.n_cells
    values, used = [], 0
    for highest, S, A, T, from_ in (
        (False, S_in, A_out, T_in, start.lower),
        (True, S_out, A_in, T_out, start.upper),
    ):
        fails = A | ~S
        free = ~fails & ~T
        if horizon is not None:
            V = (~fails if target is None else T & ~fails).astype(float)
            for _ in range(int(horizon)):
                V = ways.step(V, free, cells, highest)
            used = int(horizon)
        else:
            V = np.array(from_)
            for k in range(sweeps):
                new = ways.step(V, free, cells & (start.upper - start.lower > tol), highest)
                new = np.minimum(new, V) if highest else np.maximum(new, V)
                change, V, used = np.abs(new - V).max(), new, max(used, k + 1)
                if change <= tol:
                    break
        values.append(V)
    lower = np.maximum(values[0], start.lower)
    upper = np.maximum(np.minimum(values[1], start.upper), lower)
    guarantee = Guarantee(
        start.guarantee.claim,
        sources=(Citation(SOURCE, "Alg. 1; why it is sound: R-0125, item 5"),),
        depends_on=(start.guarantee,),
        results=(RESULT,),
        note="the lower and upper numbers of cluster_bounds in place of those of the model alone",
    )
    return ClusterBounds(lower, upper, start, used, guarantee)
