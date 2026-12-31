"""Certificate functions of one system or of two: one record, one shared check (R-0295).

A *certificate* is a function :math:`V` whose behaviour over one step proves something about every
run. Its argument is the state :math:`x` of one system, or the pair :math:`(x, \\hat x)` of a
concrete and an abstract state (:class:`SystemPair`). In both cases what is checked is the
inequality of :class:`~ddma.core.Decrease`, for example :math:`V^+ \\le \\kappa V + c + g(\\nu)`:

- on **one system** it gives a safe set :math:`\\{V \\le \\ell\\}` (a barrier function,
  :meth:`Certificate.safety`) and a set where runs settle (a Lyapunov function,
  :meth:`Certificate.settles`);
- on **two systems**, with :math:`V` at least the gap between the outputs, it gives an approximate
  simulation relation (a simulation function, :meth:`Certificate.as_abstraction`).

**The order of the choices** is part of the claim. For every state (or pair) and every *free* input
there is an *answer*, for every disturbance. The answer is given by a controller that sees the
state and the free input and never the disturbance. One system with a controller has no free
input; without one the inequality holds for every input. For two systems,
``answers="concrete"`` lets the abstract input be free and answers it by a concrete one (a
controller of the abstraction can be used), and ``answers="abstract"`` lets the concrete input be
free (what holds for all runs of the abstraction holds for the concrete system). The abstract
disturbance counts as "for every", which is more than the definitions ask.

**Search and check are separate.** However :math:`V` was found, :func:`check_certificate` proves
the inequality by a rule from an open list (:func:`register_certificate_rule`) and returns the
smallest *slack* of each condition. Built in, for discrete time:

- ``"linear"``: :math:`V` a largest of affine functions (:class:`MaxAffine`), linear systems, an
  affine controller: one linear program per condition, each with a proven bound;
- ``"matrix"``: a quadratic :math:`V` (:class:`~ddma.core.Quadratic`), linear systems, an affine
  controller: one matrix inequality in exact arithmetic, in any dimension
  (:mod:`ddma.core.certificate.matrix_check`, R-0307);
- ``"pieces"``: :math:`V` a :class:`~ddma.core.BoxUnion`, one box of successors per box of the
  set; for a monotone system one step from each corner (:mod:`ddma.core.certificate.box_union`,
  R-0309);
- ``"sos"``: a polynomial :math:`V` (:class:`~ddma.core.PolynomialFunction`), polynomial systems and
  controllers: sums of squares, proven in exact arithmetic
  (:mod:`ddma.core.certificate.polynomial_check`, R-0314; needs CVXPY);
- ``"samples"``: a polynomial :math:`V` or a :class:`MaxAffine`, a system known only from single
  steps and slope limits (:class:`~ddma.core.SystemFromSamples`,
  :mod:`ddma.core.certificate.sample_check`, R-0319);
- ``"slopes"``: a quadratic :math:`V` and a nonlinear system that rests at 0, for
  :math:`V^+ \\le \\kappa V` with nothing added, also at 0 itself
  (:mod:`ddma.core.certificate.slope_check`, R-0328);
- ``"boxes"``: any :math:`V` with bounds on boxes and any system with ``successor_box``, so also
  the models ddma learns from data: the region is cut into boxes until each one is proven.

What a check covers is kept in its :class:`Evidence`. A certificate checked at random samples may
hold only at most states, or only for a new run: then the conclusions about every run are refused.

Sources: `girard2007approximation`, Def. 7.1, Thm. 7.3 (two systems, level sets are approximate
simulation relations); `tabuada2009verification`, Def. 9.2, 9.6 (order of the choices), Ch. 10
(Lyapunov functions); the induction over the steps is [elementary, R-0295].
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cached_property
from typing import Any, NamedTuple

import numpy as np

from ...numerics.polynomials import polynomial_range
from ..bound.dynamics import BoxDynamics, PointDynamics
from ..capability import has
from ..finite_model.finite import ExplicitTransitions
from ..geometry._exact_matrices import Dyadic, is_definite
from ..geometry._lp_bounds import _up, proven_empty, upper_bounds
from ..geometry._outward import has_rows, outward
from ..geometry.ellipsoid import Ellipsoid
from ..geometry.polytope import Polytope, as_polytope
from ..geometry.sets import Box, FiniteSet, IndexSet, UnionSet, same_set
from ..guarantee.abstractions import Abstraction, Method
from ..guarantee.guarantees import (
    Assumption,
    Citation,
    ErrorBound,
    Guarantee,
    RelationHolds,
    SatisfiedForMostStates,
    SettlesAt,
    SettlesIn,
    SpecificationSatisfied,
    _plain,
)
from ..relation.relations import Distance, Equal, Precision, Relation
from ..system.polynomial_system import PolynomialFunction
from ..system.statespace import LinearSystem, _LinearOutput
from ..system.stochastic_ct import Quadratic
from ..system.systems import FiniteTransitionSystem, identity_output, with_output
from ..system.timedomain import is_discrete_time, time_scope
from .decrease import Decrease
from .matrix_check import (
    _matrix_applies,
    _matrix_rule,
    largest_on_ellipsoid,
    largest_quadratic,
    largest_quadratic_at,
)
from .polynomial_check import _applies as _sos_applies
from .polynomial_check import _sos_rule, as_polynomial_function, bounds_on_set, largest_on_level

__all__ = [
    "AffineFeedback",
    "Certificate",
    "CertificateNotProven",
    "CertificateProblem",
    "Evidence",
    "MaxAffine",
    "RuleResult",
    "SomeInput",
    "SublevelCells",
    "SublevelWitness",
    "SystemPair",
    "certificate_rules",
    "check_certificate",
    "register_certificate_rule",
]

#: allowance for rounding of every comparison, relative to 1 + the size of the bound
TOL = 1e-9
RESULT = "R-0295"
GP07 = "girard2007approximation"
TAB = "tabuada2009verification"


class CertificateNotProven(RuntimeError):
    """A condition of a certificate was not proven. ``slacks``: what was found per condition;
    ``counterexample``: a state (and free input, disturbance) where it fails, or None: then
    the check only did not succeed, and :math:`V` may still be a certificate."""

    def __init__(self, message: str, slacks: Mapping | None = None, counterexample=None):
        super().__init__(message)
        self.slacks = dict(slacks or {})
        self.counterexample = counterexample


# --------------------------------------------------------------------- functions and controllers


@dataclass(frozen=True, eq=False)
class MaxAffine:
    """:math:`V(z) = \\max_i (a_i^\\top z + b_i)`, rows :math:`a_i` of ``A`` (m, n) and ``b`` (m,)
    (default 0): distances in the 1- and max-norm, the size of a gap, any function whose level
    sets are polytopes. Any object with ``V(z)`` on rows and ``bounds(lo, hi)`` can stand in its
    place in :func:`check_certificate`."""

    A: Any
    b: Any = None

    def __post_init__(self):
        A = np.array(np.atleast_2d(np.asarray(self.A, float)))
        b = np.zeros(A.shape[0]) if self.b is None else np.array(self.b, float).reshape(-1)
        if b.shape != (A.shape[0],) or not A.shape[0]:
            raise ValueError("A needs at least one row, and b one entry per row")
        if not (np.all(np.isfinite(A)) and np.all(np.isfinite(b))):
            raise ValueError("A and b must be finite")
        A.setflags(write=False)
        b.setflags(write=False)
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "b", b)

    @classmethod
    def distance(cls, center, scale=1.0) -> MaxAffine:
        """:math:`\\max_i |x_i - c_i| / s_i`, the scaled max-norm distance to ``center``."""
        c = np.asarray(center, float).reshape(-1)
        s = np.broadcast_to(np.asarray(scale, float), c.shape)
        if not np.all(s > 0):
            raise ValueError("scale must be positive")
        D = np.diag(1.0 / s)
        return cls(np.vstack([D, -D]), np.concatenate([-c / s, c / s]))

    @classmethod
    def gap(cls, C, C_abstract) -> MaxAffine:
        """:math:`\\|C x - \\hat C \\hat x\\|_\\infty` as a function of the pair
        :math:`(x, \\hat x)`."""
        D = np.hstack([np.atleast_2d(np.asarray(C, float)),
                       -np.atleast_2d(np.asarray(C_abstract, float))])  # fmt: skip
        return cls(np.vstack([D, -D]))

    @property
    def dim(self) -> int:
        """Number of coordinates of :math:`z`."""
        return self.A.shape[1]

    def __call__(self, z) -> np.ndarray:
        """:math:`V` on rows (a number for one point)."""
        out = np.max(np.asarray(z, float) @ self.A.T + self.b, axis=-1)
        return out if np.ndim(out) else float(out)

    def bounds(self, lo, hi) -> tuple:
        """Per row ``(low, high)`` with ``low`` :math:`\\le V \\le` ``high`` on the finite box
        :math:`[lo, hi]`; ``high`` is the largest value, ``low`` can be too small [elementary]."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        mid = 0.5 * (lo + hi) @ self.A.T + self.b
        rad = 0.5 * (hi - lo) @ np.abs(self.A).T
        return np.max(mid - rad, axis=1), np.max(mid + rad, axis=1)

    def sublevel(self, level: float) -> Polytope:
        """:math:`\\{z : V(z) \\le` ``level`` :math:`\\}` (right sides rounded upwards)."""
        return Polytope(self.A, self._sides(level))

    def _sides(self, level: float) -> np.ndarray:
        """``level - b``, rounded upwards."""
        level = float(level)
        if not math.isfinite(level):
            return level - self.b
        return np.array([_up(Fraction(level) - Fraction(float(v))) for v in self.b])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "max_affine", "A": self.A.tolist(), "b": self.b.tolist()}


@dataclass(frozen=True, eq=False)
class AffineFeedback:
    """The answer :math:`u = K z + L v + k_0` to the state (or pair) :math:`z` and the free input
    :math:`v`. ``L`` (default none) is for two systems only. Any object with ``answer(z, v)`` on
    rows and ``bounds(z_lo, z_hi, v_lo, v_hi)`` can stand in its place."""

    K: Any
    k0: Any = None
    L: Any = None

    def __post_init__(self):
        K = np.array(np.atleast_2d(np.asarray(self.K, float)))
        k0 = np.zeros(K.shape[0]) if self.k0 is None else np.array(self.k0, float).reshape(-1)
        L = np.zeros((K.shape[0], 0)) if self.L is None else np.array(np.atleast_2d(self.L), float)
        if k0.shape != (K.shape[0],) or L.shape[0] != K.shape[0]:
            raise ValueError("K, k0 and L need one row per input")
        for name, a in (("K", K), ("k0", k0), ("L", L)):
            if not np.all(np.isfinite(a)):
                raise ValueError(f"{name} must be finite")
            a.setflags(write=False)
            object.__setattr__(self, name, a)

    def answer(self, z, v=None) -> np.ndarray:
        """The input for rows (or one point) ``z`` and ``v``."""
        out = np.asarray(z, float) @ self.K.T + self.k0
        return out + np.asarray(v, float) @ self.L.T if self.L.shape[1] else out

    def bounds(self, z_lo, z_hi, v_lo, v_hi) -> tuple:
        """Per row the smallest box around the answers on a pair of finite boxes [elementary]."""
        mid = 0.5 * (z_lo + z_hi) @ self.K.T + self.k0
        rad = 0.5 * (z_hi - z_lo) @ np.abs(self.K).T
        if self.L.shape[1]:
            mid = mid + 0.5 * (v_lo + v_hi) @ self.L.T
            rad = rad + 0.5 * (v_hi - v_lo) @ np.abs(self.L).T
        return mid - rad, mid + rad

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "affine_feedback",
            "K": self.K.tolist(),
            "k0": self.k0.tolist(),
            "L": self.L.tolist(),
        }


def _step_rows(s, V: MaxAffine, level: float, x) -> tuple:
    """Rows ``(G, h)``: ``G u <= h`` says that for every disturbance the successor of ``x`` has
    V <= ``level`` (one row per row of ``V``) and lies in the state set (the further rows)."""
    H, k = _rows_of(as_polytope(s.state_space))
    A, b = np.vstack([V.A, H]), np.r_[level - V.b, k]
    W = _w_rows(s)
    push = 0.0 if W is None else upper_bounds(A @ s.E, W.H, W.k, W.H_eq, W.k_eq)
    return A @ s.B, b - push - A @ (s.A @ np.asarray(x, float) + s.c)


@dataclass(frozen=True, eq=False)
class SomeInput:
    """ "There is an input that works", which may depend on the state: the condition of a control
    barrier function. Give ``SomeInput()`` as the controller of :func:`check_certificate`, for one
    linear system, a :class:`MaxAffine` :math:`V` and :func:`~ddma.core.barrier_decrease`. The
    certificate then holds a controller that takes the input with the largest slack at the state
    where it is (one linear program per step)."""

    system: Any = None
    V: Any = None
    level: float = math.nan

    def answer(self, z, v=None) -> np.ndarray:
        """The input with the largest slack, for one state or rows."""
        from scipy.optimize import linprog

        if self.system is None:
            raise TypeError("SomeInput gives inputs only as part of a certificate")
        Z = np.atleast_2d(np.asarray(z, float))
        G_u, h_u = _rows_of(as_polytope(self.system.input_space))
        out = []
        for x in Z:
            G, h = _step_rows(self.system, self.V, self.level, x)
            size = 1 + float(np.max(np.abs(h), initial=0.0))
            rows = np.vstack([np.c_[G, np.full(len(G), size)], np.c_[G_u, np.zeros(len(G_u))]])
            cost = np.zeros(rows.shape[1])
            cost[-1] = -1.0
            limits = [(None, None)] * G.shape[1] + [(None, 1.0)]
            r = linprog(cost, A_ub=rows, b_ub=np.r_[h, h_u], bounds=limits, method="highs")
            if r.status != 0:
                raise RuntimeError(f"linear program failed: {r.message}")
            out.append(r.x[:-1])
        return np.array(out) if np.ndim(z) > 1 else out[0]

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "some_input", "level": float(self.level)}


@dataclass(frozen=True, eq=False)
class SystemPair:
    """A concrete and an abstract system side by side, with state :math:`z = (x, \\hat x)`.

    ``answers``: which system chooses its input last. ``"concrete"``: for every abstract input
    there is a concrete one (an alternating simulation with the abstraction on the left).
    ``"abstract"``: for every concrete input there is an abstract one (a simulation with the
    concrete system on the left)."""

    concrete: Any
    abstract: Any
    answers: str = "concrete"

    def __post_init__(self):
        if self.answers not in ("concrete", "abstract"):
            raise ValueError("answers must be 'concrete' or 'abstract'")

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "system_pair",
            "concrete": self.concrete.to_dict(),
            "abstract": self.abstract.to_dict(),
            "answers": self.answers,
        }


# ------------------------------------------------------------------------------------- evidence


@dataclass(frozen=True, eq=False)
class Evidence:
    """What was shown about the inequality, with five things kept apart.

    1. ``coverage``: ``"every_state"`` of the region; ``"most_states"``: all but a share ``share``
       of it, measured by the law ``law``; ``"new_run"``: a run whose start is drawn from ``law``
       keeps to the claim for ``steps`` steps, except with probability ``share``.
    2. ``confidence``: the probability :math:`1 - \\beta` that the drawn data did not mislead (1:
       nothing was drawn). It is neither ``share`` nor the probability of a random system.
    3. ``steps``: how long the claim lasts; None is for ever.
    4. ``assumptions``: records :class:`~ddma.core.Assumption`, each given, or estimated from data
       with its own confidence (``certified=False`` when it has none). The assumption about a
       slope names its norm and region in ``parameters``. ``depends_on``: guarantees of the models
       used. Confidences are added up by the union bound.
    5. ``fixed_first``: whether :math:`V` was fixed before the data that check it were drawn; if
       not, ``correction`` says how that was paid for (for example the number of coefficients, or
       the size of a compression set). ``sources``: where the claim made from the samples is
       proven.

    "Most states" says nothing about a second step: the first step can lead into the share that was
    left out. So only ``"every_state"`` gives safety, settling or a relation, and ``"new_run"``
    gives its own statement (:meth:`Certificate.new_run`) and nothing else."""

    coverage: str = "every_state"
    share: float = 0.0
    law: str = ""
    confidence: float = 1.0
    steps: int | None = None
    assumptions: tuple = ()
    depends_on: tuple = ()
    fixed_first: bool = True
    correction: str = ""
    sources: tuple = ()

    def __post_init__(self):
        if self.coverage not in ("every_state", "most_states", "new_run"):
            raise ValueError("coverage must be 'every_state', 'most_states' or 'new_run'")
        if not 0 <= self.share <= 1 or not 0 <= self.confidence <= 1:
            raise ValueError("share and confidence must lie in [0, 1]")
        if self.coverage == "every_state" and (self.share or self.law):
            raise ValueError("a claim about every state has no share and no law")
        if self.coverage != "every_state" and not self.law:
            raise ValueError("name the law that the share is measured by")
        if self.coverage == "new_run" and self.steps is None:
            raise ValueError("a claim about a new run needs its number of steps")
        if self.steps is not None and (self.steps != int(self.steps) or self.steps < 1):
            raise ValueError("steps must be a whole number >= 1, or None")
        if not self.fixed_first and not self.correction:
            raise ValueError("V was chosen with the checking data: name the correction used")
        object.__setattr__(self, "assumptions", tuple(self.assumptions))
        object.__setattr__(self, "depends_on", tuple(self.depends_on))
        object.__setattr__(self, "sources", tuple(self.sources))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "evidence",
            "coverage": self.coverage,
            "share": float(self.share),
            "law": self.law,
            "confidence": float(self.confidence),
            "steps": self.steps,
            "assumptions": [a.to_dict() for a in self.assumptions],
            "depends_on": [g.to_dict() for g in self.depends_on],
            "fixed_first": bool(self.fixed_first),
            "correction": self.correction,
            "sources": [c.to_dict() for c in self.sources],
        }


# -------------------------------------------------------------------------------------- problem


def _hull(S) -> Box:
    return S if isinstance(S, Box) else S.box_hull()


def _by_rows(S) -> Polytope:
    """``S`` as the polytope that its stored rows describe. A polytope made from its corners also
    knows these, and its hull is then the box around them, which the rows can pass by rounding."""
    P = as_polytope(S)
    return P if P._points is None else Polytope(P.H, P.k, P.H_eq, P.k_eq)


def _hrep(S) -> Polytope:
    """A polytope that contains ``S``: ``S`` itself where that is exact, else its box."""
    S = outward(S)
    try:
        return as_polytope(S)
    except TypeError:
        return Polytope.from_box(_hull(S))


def _rows_of(P: Polytope) -> tuple:
    """All rows ``(H, k)`` of a polytope, equations as two rows, without rows that say nothing."""
    H, k = np.vstack([P.H, P.H_eq, -P.H_eq]), np.concatenate([P.k, P.k_eq, -P.k_eq])
    keep = np.isfinite(k)
    return H[keep], k[keep]


@dataclass(frozen=True, eq=False)
class CertificateProblem:
    """What a rule has to prove, for :math:`z` in ``domain`` with :math:`V(z) \\le`
    ``decrease.level``, every free input and every disturbance:

    - ``"decrease"``: the inequality;
    - ``"stays"``: the successor lies in ``domain`` (the state sets), where the models are valid;
    - ``"input"``: the answer lies in the input set of the system that answers.

    A set in which something must stay (state set, input set, safe set, target) is read by its
    rows, as :meth:`~ddma.core.Polytope.contains` does, also when it was made from its corners.

    ``system``: a system record or a :class:`SystemPair`. ``controller``: gives the answer (for one
    system None: the input is free; for a pair None: both systems take the same input)."""

    system: Any
    V: Any
    decrease: Decrease
    controller: Any = None
    tol: float = TOL

    def __post_init__(self):
        for s in self.systems:
            if not is_discrete_time(s):
                raise TypeError("the shared check is for discrete time so far")
        if not self.decrease.steps:
            raise ValueError("the systems move in steps: give a Decrease with time='steps'")
        if self.decrease.average:
            raise ValueError("this check is about every disturbance, not about a mean")
        if not self.tol >= 0:
            raise ValueError("tol must be >= 0")
        for s in self.systems:
            try:
                as_polytope(s.state_space)
            except TypeError:
                raise TypeError(
                    "the state set must be a polytope or a box: whether runs stay in a set of "
                    f"another kind ({type(s.state_space).__name__}) is not checked"
                ) from None
        if len({getattr(s.time, "period", None) for s in self.systems} - {None}) > 1:
            raise ValueError("the two systems take steps of different length")
        sees = self.controller is not None and any(
            getattr(s, "measurement_noise", None) is not None for s in self.systems
        )
        if sees:
            raise ValueError(
                "the controller is checked with the exact state, but the system has "
                "measurement_noise"
            )
        n = getattr(self.V, "dim", self.n)
        if n != self.n:
            raise ValueError(f"V takes {n} coordinates, the state has {self.n}")
        if self.controller is None and self.is_pair:
            m = self.free_set.dim
            if self.answer_set.dim != m:
                raise ValueError("the two systems have different inputs: give a controller")
            same = AffineFeedback(np.zeros((m, self.n)), L=np.eye(m))
            object.__setattr__(self, "controller", same)
        if isinstance(self.controller, SomeInput):
            if self.is_pair:
                raise TypeError("SomeInput is for one system so far")
            if not self.system.input_space.dim:
                raise TypeError("SomeInput needs a system with an input: leave the controller out")
            object.__setattr__(self, "controller", SomeInput(self.system, self.V, self.decrease.c))
        c = self.controller
        if isinstance(c, AffineFeedback):
            if c.K.shape != (self.answer_set.dim, self.n):
                raise ValueError(f"K must have shape {(self.answer_set.dim, self.n)}")
            if c.L.shape[1] not in (0, self.n_free):
                raise ValueError("L needs one column per free input")

    @property
    def is_pair(self) -> bool:
        """True for a function of two states."""
        return isinstance(self.system, SystemPair)

    @property
    def systems(self) -> tuple:
        """The systems whose states make up :math:`z`."""
        s = self.system
        return (s.concrete, s.abstract) if self.is_pair else (s,)

    @cached_property
    def n(self) -> int:
        """Number of coordinates of :math:`z`."""
        return sum(s.state_space.dim for s in self.systems)

    def _answering(self) -> int | None:
        """Which of :attr:`systems` answers; None when none does."""
        if self.is_pair:
            return 0 if self.system.answers == "concrete" else 1
        return None if self.controller is None else 0

    @property
    def free_set(self):
        """The input set of the system whose input is free; None when there is no free input."""
        if self.is_pair:
            return self.systems[1 - self._answering()].input_space
        return self.system.input_space if self.controller is None else None

    @cached_property
    def _free_hull(self) -> Box:
        """A box around the free inputs."""
        return _hull(outward(self.free_set))

    @cached_property
    def _outer_systems(self) -> tuple:
        """:attr:`systems` for successor boxes: a linear system takes the box around its set of
        disturbances, and this box must contain the set as its rows describe it."""
        out = []
        for s in self.systems:
            W = getattr(s.disturbance, "support", None) if isinstance(s, LinearSystem) else None
            if W is not None and s.n_w and not isinstance(W, Box):
                s = replace(s, disturbance=_hull(outward(W)))
            out.append(s)
        return tuple(out)

    def _rounded_sets(self) -> bool:
        """Whether a set in which something must stay was turned into a polytope with rounding."""
        sets = [s.state_space for s in self.systems] + [self.answer_set]
        return not all(S is None or has_rows(S) for S in sets)

    @property
    def answer_set(self):
        """The input set of the system that answers; None when none does."""
        i = self._answering()
        return None if i is None else self.systems[i].input_space

    @property
    def n_free(self) -> int:
        """Number of free inputs."""
        return 0 if self.free_set is None else self.free_set.dim

    @cached_property
    def domain(self) -> Polytope:
        """The state set, for a pair the product of both."""
        parts = [_by_rows(s.state_space) for s in self.systems]
        if len(parts) == 1:
            return parts[0]
        (P, Q) = parts
        a, b = P.dim, Q.dim

        def both(M, N):
            return np.block([[M, np.zeros((len(M), b))], [np.zeros((len(N), a)), N]])

        return Polytope(
            both(P.H, Q.H), np.r_[P.k, Q.k], both(P.H_eq, Q.H_eq), np.r_[P.k_eq, Q.k_eq]
        )

    @cached_property
    def domain_box(self) -> Box:
        """The box around the state set."""
        sets = [s.state_space for s in self.systems]
        hulls = [S if isinstance(S, Box) else _by_rows(S).box_hull() for S in sets]
        return Box(np.concatenate([h.lo for h in hulls]), np.concatenate([h.hi for h in hulls]))

    @cached_property
    def nu(self) -> float:
        """The largest max-norm of a free input."""
        if not self.n_free:
            return 0.0
        h = self._free_hull
        return float(np.max(np.abs(np.r_[h.lo, h.hi]), initial=0.0))

    @cached_property
    def numbers(self) -> Decrease:
        """The inequality for the largest free input (:meth:`~ddma.core.Decrease.at_input`)."""
        if not callable(self.decrease.gain) and self.decrease.gain == 0:
            return self.decrease
        if not math.isfinite(self.nu):
            raise ValueError("an input gain needs a bounded set of free inputs")
        d = self.decrease.at_input(self.nu)
        if not callable(self.decrease.gain):  # rounded upwards
            c, g = Fraction(self.decrease.c), Fraction(self.decrease.gain) * Fraction(self.nu)
            d = replace(d, c=_up(c + g if d.form == "sum" else max(c, g)))
        return d

    def _split(self, z) -> list:
        """The coordinates of each system."""
        out, at = [], 0
        for s in self.systems:
            out.append(z[..., at : at + s.state_space.dim])
            at += s.state_space.dim
        return out

    def successor(self, z, v, w) -> np.ndarray:
        """Rows :math:`z^+` for rows of states, free inputs and disturbances (point dynamics)."""
        i = self._answering()
        u = None if i is None else self.controller.answer(z, v)
        out, at = [], 0
        for j, (s, x) in enumerate(zip(self.systems, self._split(z))):
            k = int(getattr(s, "n_w", 0) or 0)
            out.append(s.step(x, u if j == i else v, w[:, at : at + k]))
            at += k
        return np.hstack(out)


class RuleResult(NamedTuple):
    """What a rule returns: a proven lower bound of the slack per condition (``-inf``: no bound),
    whether each of them is exact, a sentence for the guarantee, and the names of the conditions
    that are not proven (None: those with a negative slack). A rule leaves a condition with a
    negative slack out of ``failed`` only if the miss is within the allowance for rounding of that
    very row (:func:`check_certificate`, ``tol``). ``controller``: the answer that the rule found
    for :class:`SomeInput` and proved; the certificate then holds it (None: keep the given one)."""

    slacks: dict
    exact: bool
    note: str = ""
    failed: tuple | None = None
    controller: Any = None


def _row_sizes(H, k, box: Box) -> np.ndarray:
    """Per row ``h z <= k`` the size of its own numbers, by which its rounding is measured: the
    largest sum of the ``|h_i z_i|`` where the row is reached, ``h z = k``, in the box. For one side
    of a box that is ``|k|``. Numbers farther away count up to 1000 times this size, and beyond it
    only with the last digits of a float (1e-4 of them, so 1e-13 with the usual tolerance: more than
    the rules take off for the rounding of a sum). A side at -1e9 would otherwise hide a miss of 1
    at the side 1. A side at 0 has no size of its own and is measured by the far one: on
    [0, 1] by 1.

    [elementary] With the positive terms adding up to P and the negative ones to -N,
    P - N = k and P + N = abs(k) + 2 min(P, N)."""
    lo, hi = (np.where(np.isfinite(e), e, 0.0) for e in (box.lo, box.hi))
    a, b = np.abs(H) * np.where(H > 0, lo, -hi), np.abs(H) * np.where(H > 0, hi, -lo)
    up, down = np.maximum(b, 0.0).sum(axis=1), np.maximum(-a, 0.0).sum(axis=1)
    both = np.minimum(up - np.maximum(k, 0.0), down - np.maximum(-k, 0.0))
    far = np.maximum(np.abs(k), np.abs(H) @ np.maximum(np.abs(lo), np.abs(hi)))
    near = np.abs(k) + 2 * np.maximum(both, 0.0)
    return np.where(near > 0, np.minimum(np.maximum(1e3 * near, 1e-4 * far), far), far)


def _decrease_size(p: CertificateProblem, offsets=0.0) -> np.ndarray:
    """The size of the numbers in the inequality, per row of :math:`V` (its constant is in
    ``offsets``). Without a level the values of V far out count only with the last digits of a
    float: a miss there would otherwise hide a wrong ``c``."""
    d = p.decrease
    if math.isfinite(d.level):
        v = abs(d.level)
    else:
        b, v = p.domain_box, 0.0
        if np.all(np.isfinite(b.lo)) and np.all(np.isfinite(b.hi)):
            v = float(np.max(np.abs(np.r_[p.V.bounds(b.lo[None], b.hi[None])])))
            v = 1e-5 * v if math.isfinite(v) else 0.0
    return np.atleast_1d(abs(p.numbers.c) + d.kappa * v + np.abs(offsets))


def _by_condition(names, slacks, sizes, tol: float) -> tuple:
    """The smallest slack per condition, and the conditions with a row that misses by more than
    its own allowance."""
    least: dict = {}
    failed = []
    for name, s, size in zip(names, slacks, sizes):
        least[name] = min(least.get(name, math.inf), float(s))
        within = s >= 0 or (math.isfinite(s) and math.isfinite(size) and s >= -tol * size)
        if not within and name not in failed:
            failed.append(name)
    return least, tuple(failed)


# ----------------------------------------------------------------- the numbers of the inequality


def _next_exact(d: Decrease, level: float, spare: Fraction) -> Fraction:
    """The bound on the next :math:`V` from ``level`` without rounding; ``spare``: a slack that was
    proven for the inequality."""
    a, c = Fraction(d.kappa) * Fraction(level), Fraction(d.c)
    return (a + c if d.form == "sum" else max(a, c)) - spare


def _power(k: Fraction, n: int, up: bool) -> Fraction:
    """:math:`k^n` rounded to 200 binary digits in every product, to one side (:math:`k \\ge 0`)."""

    def cut(q):
        if q == 0:
            return q
        e = 200 - q.numerator.bit_length() + q.denominator.bit_length()
        scaled = q * (Fraction(2) ** e)
        whole = math.ceil(scaled) if up else math.floor(scaled)
        return whole / (Fraction(2) ** e)

    out, base = Fraction(1), k
    while n:
        if n & 1:
            out = cut(out * base)
        n >>= 1
        if n:
            base = cut(base * base)
    return out


def _after(d: Decrease, v0: float, n: int) -> Fraction:
    """An upper bound of :math:`V` after ``n`` steps from ``v0``, without rounding to a float."""
    k, c, v = Fraction(d.kappa), Fraction(d.c), Fraction(v0)
    if n == 0:
        return v
    if d.form == "max":
        return max(_power(k, n, v >= 0) * v, c, _power(k, n - 1, c >= 0) * c)
    if k == 1:
        return v + n * c
    rest = c / (1 - k)  # the point that the bound does not move
    return rest + _power(k, n, v >= rest) * (v - rest)


# ---------------------------------------------------------------------------------- linear rule


def _w_rows(s) -> Polytope | None:
    if not s.n_w:
        return None
    support = None if s.disturbance is None else s.disturbance.support
    if support is None:
        raise TypeError("the disturbance needs a set that contains it")
    return _hrep(support)


def _linear_applies(p: CertificateProblem) -> bool:
    return (
        isinstance(p.V, MaxAffine)
        and all(isinstance(s, LinearSystem) for s in p.systems)
        and (p.controller is None or isinstance(p.controller, AffineFeedback))
        and not callable(p.decrease.gain)
    )


def _place(M, at: int, n: int) -> np.ndarray:
    """The columns of ``M`` put at position ``at`` of ``n``."""
    out = np.zeros((M.shape[0], n))
    out[:, at : at + M.shape[1]] = M
    return out


def _linear_rule(p: CertificateProblem) -> RuleResult:
    """All conditions as linear programs over (z, v, w, u, z+, t, s): t >= V(z), s >= the bound."""
    d, V, n = p.decrease, p.V, p.n
    q, i = p.n_free, p._answering()
    m = 0 if i is None else p.answer_set.dim
    W = [_w_rows(s) for s in p.systems]
    n_w = sum(s.n_w for s in p.systems)
    at = np.cumsum([0, n, q, n_w, m, n, 1, 1])  # z v w u z+ t s, and nu = |v| at the end
    z, v, w, u, nxt, t, bound = at[:7]
    with_gain = q > 0 and d.gain > 0
    N = int(at[7]) + with_gain
    H, k, H_eq, k_eq = [], [], [], []

    def rows(P, start):
        H.append(_place(P.H, start, N))
        k.append(P.k)
        H_eq.append(_place(P.H_eq, start, N))
        k_eq.append(P.k_eq)

    rows(p.domain, z)
    if q:
        rows(_hrep(p.free_set), v)
    at_w = w
    for P in W:
        if P is not None:
            rows(P, at_w)
            at_w += P.dim
    one = np.eye(N)
    # t >= V(z), and V(z) <= level
    H.append(_place(V.A, z, N) - one[[t] * len(V.b)])
    k.append(-V.b)
    if math.isfinite(d.level):
        H.append(_place(V.A, z, N))
        k.append(V._sides(d.level))
    # s >= the bound of the inequality
    extra = one[N - 1] if with_gain else np.zeros(N)
    if with_gain:
        for sign in (1.0, -1.0):
            H.append(sign * one[v : v + q] - extra)
            k.append(np.zeros(q))
    lines = (
        [(d.kappa * one[t] + d.gain * extra, d.c)]
        if d.form == "sum"
        else [(d.kappa * one[t], 0.0), (0 * one[t], d.c)]
        + ([(d.gain * extra, 0.0)] if d.gain else [])
    )
    for a, c in lines:
        H.append((a - one[bound])[None])
        k.append(np.array([-c]))
    # the answer and the successor
    if m:
        F = p.controller
        E = _place(F.K, z, N) - one[u : u + m]
        if F.L.shape[1]:
            E = E + _place(F.L, v, N)
        H_eq.append(E)
        k_eq.append(-F.k0)
    at_x, at_w = 0, w
    for j, s in enumerate(p.systems):
        k_x = s.n_x
        E = _place(s.A, z + at_x, N) + _place(s.E, at_w, N) - one[nxt + at_x : nxt + at_x + k_x]
        H_eq.append(E + _place(s.B, u if j == i else v, N))
        k_eq.append(-s.c)
        at_x += k_x
        at_w += s.n_w
    H, k = np.vstack(H), np.concatenate(k)
    H, k = H[np.isfinite(k)], k[np.isfinite(k)]
    H_eq, k_eq = np.vstack(H_eq), np.concatenate(k_eq)
    if proven_empty(H, k, H_eq, k_eq):
        raise CertificateNotProven("no state of the domain has V below the level")

    D = [_place(V.A, nxt, N) - one[[bound] * len(V.b)]]
    side = [-V.b]
    sizes = [_decrease_size(p, V.b)]
    names = ["decrease"] * len(V.b)
    H_x, k_x = _rows_of(p.domain)
    D.append(_place(H_x, nxt, N))
    side.append(k_x)
    sizes.append(_row_sizes(H_x, k_x, p.domain_box))
    names += ["stays"] * len(k_x)
    if m:
        H_u, k_u = _rows_of(as_polytope(p.answer_set))
        D.append(_place(H_u, u, N))
        side.append(k_u)
        sizes.append(_row_sizes(H_u, k_u, _hull(p.answer_set)))
        names += ["input"] * len(k_u)
    side = np.concatenate(side)
    top = upper_bounds(np.vstack(D), H, k, H_eq, k_eq)
    slacks, failed = _by_condition(names, side - top, np.concatenate(sizes), p.tol)
    note = "linear programs whose bounds are evaluated in exact arithmetic"
    return RuleResult(slacks, True, note, failed)


# ------------------------------------------------------------------------------------- box rule


def _boxes_apply(p: CertificateProblem) -> bool:
    if p.controller is not None and not hasattr(p.controller, "bounds"):
        return False
    return hasattr(p.V, "bounds") and all(has(s, BoxDynamics) for s in p.systems)


def _finite_box(box: Box, what: str) -> tuple:
    if not (np.all(np.isfinite(box.lo)) and np.all(np.isfinite(box.hi))):
        raise ValueError(f"cutting into boxes needs a bounded {what}")
    return np.asarray(box.lo, float), np.asarray(box.hi, float)


def _outside(H, k, lo, hi) -> np.ndarray:
    """Per row whether the box has no point with ``H x <= k``, by single rows. Rounding is counted
    by the terms of a row, which can cancel."""
    if not len(k):
        return np.zeros(len(lo), bool)
    least = 0.5 * (lo + hi) @ H.T - 0.5 * (hi - lo) @ np.abs(H).T
    size = _abs_max(lo, hi) @ np.abs(H).T + np.abs(k)
    room = 4e-15 * (H.shape[1] + 4) * size + 1e-12 * (1 + np.abs(k))
    return np.any(np.isfinite(least) & (least - room > k), axis=1)


def _abs_max(lo, hi) -> np.ndarray:
    return np.maximum(np.abs(lo), np.abs(hi))


#: Sizes of stored numbers for which no product of the box rule leaves the range of normal floats by
#: more than :data:`_UNDERFLOW`.
_USUAL = (1e-60, 1e60)
_UNDERFLOW = 1e-100


def _in_range(parts) -> bool:
    size = np.concatenate([np.abs(np.asarray(a, float)).ravel() for a in parts])
    size = size[np.isfinite(size) & (size > 0)]
    return bool(np.all((size >= _USUAL[0]) & (size <= _USUAL[1])))


def _usual_numbers(p: CertificateProblem, *more) -> bool:
    """Whether all stored numbers that are finite and not 0 have a size in :data:`_USUAL`. Then an
    underflow in :math:`V(A x + B u + E w + c)` changes the value by less than :data:`_UNDERFLOW`:
    one product loses at most :math:`2^{-1074}`, and is then multiplied by at most three numbers up
    to 1e60 and by the state."""
    d, F = p.decrease, p.controller
    V = [p.V.M] if isinstance(p.V, Quadratic) else [p.V.A, p.V.b]
    parts = [*V, [d.kappa, d.c, d.level, p.numbers.c], *_rows_of(p.domain), *more]
    parts += [p.domain_box.lo, p.domain_box.hi]
    if not callable(d.gain):
        parts.append([d.gain])
    if isinstance(F, AffineFeedback):
        parts += [F.K, F.L, F.k0]
    if p.n_free:
        parts += [p._free_hull.lo, p._free_hull.hi]
    if p._answering() is not None and p.answer_set.dim:
        parts += _rows_of(as_polytope(p.answer_set))
    for s in p._outer_systems:
        if isinstance(s, LinearSystem):
            parts += [s.A, s.B, s.c, s.E]
            if s.n_w:
                parts += s._w_box()
    return _in_range(parts)


def _value_room(V, size, terms: int) -> np.ndarray:
    """Per row a bound on the rounding of ``V.bounds`` for a :class:`Quadratic` or a
    :class:`MaxAffine`, whose large terms can cancel. ``size``: absolute values of the coordinates
    (of the terms they are sums of); ``terms``: the number of these terms. 0 for other functions,
    which have no such bound here."""
    if isinstance(V, MaxAffine):
        return 4e-15 * (V.dim + terms + 4) * np.max(size @ np.abs(V.A).T + np.abs(V.b), axis=1)
    if not isinstance(V, Quadratic):
        return np.zeros(len(size))
    room = 4e-15 * (V.dim + terms + 4) * np.sum((size @ np.abs(V.M)) * size, axis=1)
    return room + _UNDERFLOW * np.any(size > 0, axis=1)


def _rows_hold(H, k, X) -> np.ndarray:
    """Whether every row ``h x <= k`` holds, for each point; near equality in exact arithmetic."""
    X = np.atleast_2d(np.asarray(X, float))
    if not len(k):
        return np.ones(len(X), bool)
    with np.errstate(over="ignore", invalid="ignore"):
        miss = X @ H.T - k
        room = 1e-15 * (H.shape[1] + 4) * (np.abs(X) @ np.abs(H).T + np.abs(k))
        ok, clear = miss <= 0, np.abs(miss) > room
    if not _in_range([H, k, X]):
        clear[:] = False
    for i, j in zip(*np.nonzero(~clear)):
        if not np.all(np.isfinite(X[i])):
            ok[i, j] = False
            continue
        top = sum(
            (Fraction(float(a)) * Fraction(float(b)) for a, b in zip(H[j], X[i])), Fraction(0)
        )
        ok[i, j] = top <= Fraction(float(k[j]))
    return np.all(ok, axis=1)


def _below(V, X, level: float) -> np.ndarray:
    """Whether :math:`V(x) \\le` ``level`` per row; near the level the exact value decides for a
    :class:`Quadratic` and a :class:`MaxAffine`."""
    X = np.atleast_2d(np.asarray(X, float))
    if isinstance(V, PolynomialFunction):
        return V.at_most(X, level)
    with np.errstate(over="ignore", invalid="ignore"):
        v = np.asarray(V(X), float).reshape(-1)
        below = v <= level
        room = _value_room(V, np.abs(X), 0) + 1e-15 * abs(level)
    if not math.isfinite(level) or not isinstance(V, (Quadratic, MaxAffine)):
        return below
    numbers = [V.M] if isinstance(V, Quadratic) else [V.A, V.b]
    near = ~(np.abs(v - level) > room) | (not _in_range([X, *numbers]))
    for i in np.flatnonzero(near & np.all(np.isfinite(X), axis=1)):
        if isinstance(V, Quadratic):
            below[i] = largest_quadratic_at(V, X[i]) <= level
        else:  # V <= level is asked per row, with the offset as one more coordinate
            H = np.hstack([V.A, V.b[:, None]])
            below[i] = _rows_hold(H, np.full(len(H), level), np.r_[X[i], 1.0])[0]
    return below


def _successor_size(p: CertificateProblem, lo, hi, n_lo, n_hi, u) -> tuple:
    """Per box the sizes of the terms that are added up to the successor and to the answer, and
    their number: the rounding of a sum is measured by its terms, not by its value."""
    n, i = p.n, p._answering()
    z, v = _abs_max(lo, hi)[:, :n], _abs_max(lo, hi)[:, n:]
    answer = None
    if i is not None:
        answer = _abs_max(*u)
        F = p.controller
        if isinstance(F, AffineFeedback):
            answer = np.maximum(answer, z @ np.abs(F.K).T + np.abs(F.k0))
            if F.L.shape[1]:
                answer = answer + v @ np.abs(F.L).T
    parts, terms = [], n + v.shape[1]
    for j, (s, x) in enumerate(zip(p._outer_systems, p._split(z))):
        if not isinstance(s, LinearSystem):
            continue
        q = x @ np.abs(s.A).T + np.abs(s.c)
        if s.n_u:
            q = q + (answer if j == i else v) @ np.abs(s.B).T
        if s.n_w:
            q = q + _abs_max(*s._w_box()) @ np.abs(s.E).T
        parts.append(q)
        terms += s.n_u + s.n_w
    size = _abs_max(n_lo, n_hi)
    if len(parts) == len(p.systems):
        size = np.maximum(size, np.hstack(parts))
    return size, answer, terms


def _halve(lo, hi, width) -> tuple:
    """Each box cut in two across the side that is longest relative to ``width``."""
    j = np.argmax((hi - lo) / np.where(width > 0, width, np.inf), axis=1)
    r = np.arange(len(lo))
    mid = 0.5 * (lo[r, j] + hi[r, j])
    hi_1, lo_2 = hi.copy(), lo.copy()
    hi_1[r, j] = lo_2[r, j] = mid
    return np.vstack([lo, lo_2]), np.vstack([hi_1, hi])


def _box_margins(p: CertificateProblem, lo, hi) -> tuple:
    """Per box of (z, v) and per row a lower bound of the slack (``inf`` where the box has no
    state of the region), with the condition and the size of each row."""
    n, d = p.n, p.decrease
    z_lo, z_hi, v_lo, v_hi = lo[:, :n], hi[:, :n], lo[:, n:], hi[:, n:]
    low, _ = p.V.bounds(z_lo, z_hi)
    low = low - _value_room(p.V, _abs_max(z_lo, z_hi), 0)
    skip = (low > d.level) | _outside(*_rows_of(p.domain), z_lo, z_hi)
    i = p._answering()
    u = None if i is None else p.controller.bounds(z_lo, z_hi, v_lo, v_hi)
    parts = []
    for j, (s, a, b) in enumerate(zip(p._outer_systems, p._split(z_lo), p._split(z_hi))):
        u_lo, u_hi = u if j == i else (v_lo, v_hi)
        parts.append(s.successor_box(a, b, u_lo, u_hi))
    n_lo, n_hi = (np.hstack([np.asarray(q[e], float) for q in parts]) for e in (0, 1))
    bad = ~np.all(np.isfinite(n_lo) & np.isfinite(n_hi) & (n_lo <= n_hi), axis=1)
    n_lo, n_hi = (np.where(bad[:, None], 0.0, a) for a in (n_lo, n_hi))

    if v_lo.shape[1]:
        nu = np.max(np.maximum(np.maximum(v_lo, -v_hi), 0.0), axis=1)
    else:
        nu = np.zeros(len(lo))
    if callable(d.gain):
        g = np.array([float(d.gain(float(a))) for a in nu])
    else:
        g = d.gain * nu
    known = np.isfinite(low) | (d.kappa == 0)
    first = d.kappa * np.where(np.isfinite(low), low, 0.0)
    if d.form == "sum":
        bound = first + d.c + g
    else:
        bound = np.maximum(first, d.c)
        if callable(d.gain) or d.gain:
            bound = np.maximum(bound, g)
    _, high = p.V.bounds(n_lo, n_hi)
    exact = isinstance(p.V, (Quadratic, MaxAffine))  # then the rounding is counted
    size_n, size_u, terms = _successor_size(p, lo, hi, n_lo, n_hi, u)
    high = high + _value_room(p.V, size_n, terms)
    if exact:
        bound = bound - 1e-15 * (np.abs(first) + abs(d.c) + np.abs(g))
    sides = [np.where(known, bound - high, -np.inf)[:, None]]
    names, sizes = ["decrease"], [_decrease_size(p)]

    def inside(name, S, box, a, b, size):
        H, k = _rows_of(S)
        most = 0.5 * (a + b) @ H.T + 0.5 * (b - a) @ np.abs(H).T
        if exact:
            most = most + 1e-15 * (len(size[0]) + terms + 4) * (size @ np.abs(H).T + np.abs(k))
        sides.append(k - most)
        sizes.append(_row_sizes(H, k, box))
        names.extend([name] * len(k))

    inside("stays", p.domain, p.domain_box, n_lo, n_hi, size_n)
    M = np.where(bad[:, None], -np.inf, np.hstack(sides))
    if i is not None and p.answer_set.dim:
        sides = []
        inside("input", as_polytope(p.answer_set), _hull(p.answer_set), *u, size_u)
        M = np.hstack([M, *sides])
    M = np.where(np.isnan(M), -np.inf, M)
    M[skip] = np.inf
    return names, M, np.concatenate(sizes)


def _box_rule(p: CertificateProblem, max_boxes: int = 200_000) -> RuleResult:
    """Cuts the region until every box is proven, or ``max_boxes`` boxes were looked at."""
    if isinstance(p.V, (Quadratic, MaxAffine)) and not _usual_numbers(p):
        raise ValueError(
            f"the rule 'boxes' needs numbers of a size between {_USUAL[0]:g} and {_USUAL[1]:g}: "
            "choose other units"
        )
    lo, hi = _finite_box(p.domain_box, "state set")
    if p.n_free:
        v_lo, v_hi = _finite_box(p._free_hull, "set of free inputs")
        lo, hi = np.r_[lo, v_lo], np.r_[hi, v_hi]
    width = hi - lo
    lo, hi = lo[None], hi[None]
    best, names, seen = None, [], 0
    while len(lo):
        seen += len(lo)
        names, M, size = _box_margins(p, lo, hi)
        done = np.all(M >= -p.tol * size, axis=1)
        if seen >= max_boxes or np.all(hi - lo <= 1e-9 * width):
            done[:] = True  # out of budget: what is left counts as it stands
        if done.any():
            least = M[done].min(axis=0)
            best = least if best is None else np.minimum(best, least)
        lo, hi = lo[~done], hi[~done]
        if len(lo):
            lo, hi = _halve(lo, hi, width)
    if np.all(np.isinf(best) & (best > 0)):
        raise CertificateNotProven("no state of the domain has V below the level")
    slacks, failed = _by_condition(names, best, size, p.tol)
    note = f"{seen} boxes, with the successor boxes of the model; "
    linear = all(isinstance(s, LinearSystem) for s in p.systems)
    affine = p.controller is None or isinstance(p.controller, AffineFeedback)
    counted = isinstance(p.V, (Quadratic, MaxAffine)) and linear and affine
    note += "rounding is counted" if counted else "rounding is not directed"
    return RuleResult(slacks, False, note, failed)


# --------------------------------------------------------------- rule for "some input exists"


def _vertices_apply(p: CertificateProblem) -> bool:
    d = p.decrease
    return (
        isinstance(p.controller, SomeInput)
        and isinstance(p.V, MaxAffine)
        and isinstance(p.system, LinearSystem)
        and d.kappa == 0
        and math.isfinite(d.level)
    )


def _vertex_rule(p: CertificateProblem) -> RuleResult:
    """kappa = 0: the right side of the inequality is one number, so the states for which some input
    works form a convex set. It contains the polytope {V <= level} if it contains its vertices."""
    region = Polytope(
        np.vstack([p.domain.H, p.V.A]), np.r_[p.domain.k, p.V._sides(p.decrease.level)],
        p.domain.H_eq, p.domain.k_eq,
    )  # fmt: skip
    if region.is_empty():
        raise CertificateNotProven("no state of the domain has V below the level")
    if not region.is_bounded():
        raise ValueError("the rule 'vertices' needs a bounded set {V <= level}")
    X = np.atleast_2d(region.vertices())
    H, k = _rows_of(p.domain)
    G_u, h_u = _rows_of(as_polytope(p.answer_set))
    names = ["decrease"] * len(p.V.b) + ["stays"] * len(k) + ["input"] * len(h_u)
    sizes = np.r_[_decrease_size(p, p.V.b), _row_sizes(H, k, p.domain_box),
                  _row_sizes(G_u, h_u, _hull(p.answer_set))]  # fmt: skip
    best = np.full(len(names), np.inf)
    for x in X:
        u = p.controller.answer(x)
        G, h = _step_rows(p.system, p.V, p.decrease.c, x)
        slack = np.r_[h - G @ u, h_u - G_u @ u]
        if np.any(slack[: len(h)] < -1e-7 * (1 + sizes[: len(h)])):
            worst = _by_condition(names, slack, sizes, p.tol)[0]
            raise CertificateNotProven(
                f"at the state {np.array2string(x, precision=6)} no input keeps the level "
                f"{p.decrease.c:g} for every disturbance", worst,
                {"condition": "decrease", "state": x, "input": u},
            )  # fmt: skip
        best = np.minimum(best, slack)
    slacks, failed = _by_condition(names, best, sizes, p.tol)
    note = f"an input for each of the {len(X)} corners of the set; rounding is not directed"
    return RuleResult(slacks, True, note, failed)


# -------------------------------------------------------------------------------- list of rules


_RULES: dict[str, tuple] = {}


def register_certificate_rule(
    name: str, applies: Callable, prove: Callable, before: str | None = None
) -> str:
    """Add a rule to :func:`check_certificate` (open list, tried in order of registration; with
    ``before`` the new rule is tried before the one of that name).
    ``applies(problem)`` says whether the rule can take a :class:`CertificateProblem`;
    ``prove(problem, **options)`` returns a :class:`RuleResult`. A slack it returns must be a
    proven lower bound. Returns ``name``."""
    if not name or name in _RULES:
        raise ValueError(f"a rule needs a new name, not {name!r}")
    if before is not None and before not in _RULES:
        raise ValueError(f"no rule {before!r} to come before")
    later = {} if before is None else {k: _RULES[k] for k in list(_RULES)[_place_of(before) :]}
    for k in later:
        del _RULES[k]
    _RULES[name] = (applies, prove)
    _RULES.update(later)
    return name


def _place_of(name: str) -> int:
    return list(_RULES).index(name)


def certificate_rules() -> tuple:
    """The names of the registered rules, in the order they are tried."""
    return tuple(_RULES)


register_certificate_rule("linear", _linear_applies, _linear_rule)
register_certificate_rule("vertices", _vertices_apply, _vertex_rule)
register_certificate_rule("matrix", _matrix_applies, _matrix_rule)
register_certificate_rule("sos", _sos_applies, _sos_rule)
register_certificate_rule("boxes", _boxes_apply, _box_rule)


def _allowed(p: CertificateProblem, z, v, w) -> np.ndarray:
    """Per row whether the disturbance keeps the limits of the systems that have some. Where 0 is
    possible the drawn disturbances are first made smaller at random: large ones are rarely
    allowed."""
    smaller = np.random.default_rng(1).random((len(w), 1)) ** 3
    ok, at, i = np.ones(len(z), bool), 0, p._answering()
    u = None if i is None else p.controller.answer(z, v)
    for j, (s, x) in enumerate(zip(p.systems, p._split(z))):
        if getattr(s, "limits", ()):
            mine = slice(at, at + s.n_w)
            S = s.disturbance.support if s.n_w else None
            if S is not None and bool(np.all(S.contains(np.zeros((1, s.n_w))))):
                w[:, mine] *= smaller
                ok &= np.asarray(S.contains(w[:, mine]), bool).reshape(-1)
            ok &= s.possible(x, u if j == i else v, w[:, mine])
        at += int(getattr(s, "n_w", 0) or 0)
    return ok


def _counterexample(p: CertificateProblem, n: int = 4000, seed: int = 0):
    """A sampled point that breaks a condition by more than the allowance, or None."""
    if not all(has(s, PointDynamics) for s in p.systems):
        return None
    if isinstance(p.controller, SomeInput) and not isinstance(p.V, MaxAffine):
        return None  # its answer is a linear program of a MaxAffine V
    rng = np.random.default_rng(seed)

    def draw(box):
        lo = np.where(np.isfinite(box.lo), box.lo, np.minimum(box.hi, 0.0) - 1e3)
        hi = np.where(np.isfinite(box.hi), box.hi, np.maximum(box.lo, 0.0) + 1e3)
        X = rng.uniform(lo, hi, (n, len(lo)))
        ends = rng.random(X.shape)  # some coordinates at the ends, where linear maps are worst
        return np.where(ends < 0.2, lo, np.where(ends > 0.8, hi, X))

    z = draw(p.domain_box)
    if isinstance(p.V, Quadratic) and 0 < p.decrease.level < math.inf:
        # most points of a large box lie above the level: move half of them onto its border
        size = p.V(z)
        above = (size > p.decrease.level) & (np.arange(n) % 2 == 0)
        z[above] *= np.sqrt(p.decrease.level / size[above])[:, None] * (1 - 1e-12)
    v = draw(_hull(p.free_set)) if p.n_free else np.zeros((n, 0))
    w = [np.zeros((n, 0))]
    for s in p.systems:
        if getattr(s, "n_w", 0):
            support = None if s.disturbance is None else s.disturbance.support
            if support is None:
                return None
            hull = _hull(support)
            part = draw(hull)
            if not isinstance(support, Box):
                part = part[np.asarray(support.contains(part), bool).reshape(-1)]
                part = np.resize(part, (n, hull.dim)) if len(part) else np.zeros((n, hull.dim))
                if not np.all(support.contains(part)):
                    return None
            w.append(part)
    w = np.hstack(w)
    keep = np.asarray(p.domain.contains(z), bool).reshape(-1) & (p.V(z) <= p.decrease.level)
    if p.n_free:
        keep &= np.asarray(p.free_set.contains(v), bool).reshape(-1)
    if any(getattr(s, "limits", ()) for s in p.systems):
        keep &= _allowed(p, z, v, w)
    z, v, w = z[keep], v[keep], w[keep]
    if not len(z):
        return None
    nxt = p.successor(z, v, w)
    nu = np.max(np.abs(v), axis=1, initial=0.0)
    bound = np.array([p.decrease.next(a, b) for a, b in zip(p.V(z), nu)])
    room = 1e-7 * (abs(p.decrease.c) + np.abs(bound))
    with np.errstate(invalid="ignore"):
        higher = p.V(nxt) > bound + room
    fails = {"decrease": higher,
             "stays": ~np.asarray(p.domain.contains(nxt, tol=1e-7), bool)}  # fmt: skip
    if p.answer_set is not None and p.answer_set.dim:
        u = p.controller.answer(z, v)
        if isinstance(p.answer_set, FiniteSet):
            fails["input"] = ~np.asarray(p.answer_set.contains(u), bool)
        else:
            fails["input"] = ~np.asarray(as_polytope(p.answer_set).contains(u, tol=1e-7), bool)
    for name, f in fails.items():
        f = np.asarray(f).reshape(-1)
        if f.any():
            r = int(np.argmax(f))
            return {
                "condition": name,
                "state": z[r],
                "free_input": v[r],
                "disturbance": w[r],
                "successor": nxt[r],
            }
    return None


def check_certificate(
    system, V, decrease: Decrease, controller=None, *, rule: str | None = None,
    tol: float = TOL, evidence: Evidence | None = None, **options,
) -> Certificate:  # fmt: skip
    """Prove that ``V`` satisfies the inequality ``decrease`` along every step of ``system`` and
    return the :class:`Certificate`; raise :class:`CertificateNotProven` otherwise (with a state
    where it fails, when one was found). A failure without such a state does not say that the
    system is unsafe, or that ``V`` is no certificate.

    ``system``: a discrete-time system record, or a :class:`SystemPair`. The inequality is asked
    at the states of its state set with :math:`V \\le` ``decrease.level``, for every disturbance;
    the conditions are listed at :class:`CertificateProblem`. ``controller``: gives the answer, for
    example an :class:`AffineFeedback`. ``rule``: a name of :func:`certificate_rules`; default the
    first that applies and knows the ``options`` (in at most 6 dimensions ``"slopes"`` and
    ``"boxes"`` are also tried when ``"matrix"``, ``"sos"`` or ``"slopes"`` does not succeed).
    ``tol``: a condition may miss by ``tol`` times the size of its own numbers, because one that
    holds with equality cannot be decided in rounded numbers (0: none). Where one does miss, however
    little, every guarantee says so as an assumption that is not certified, because small misses can
    add up over many steps.
    ``evidence``: assumptions, guarantees of models and the history of ``V`` to be kept with the
    result. ``options`` go to the rule (``max_boxes`` for ``"boxes"``)."""
    p = CertificateProblem(system, V, decrease, controller, tol)
    p.numbers  # noqa: B018 - refuses a gain with unbounded inputs before the work starts
    chosen = rule is None  # by the library
    if chosen:
        able = [r for r, (applies, _) in _RULES.items() if applies(p)]
        rule = next((r for r in able if _takes(r, options)), able[0] if able else None)
        if rule is None:
            raise TypeError(
                "no rule takes this problem: 'linear' needs a MaxAffine V, linear systems and an "
                "affine controller, 'matrix' the same with a Quadratic V, 'sos' a polynomial V and "
                "polynomial systems (and CVXPY), 'vertices' a MaxAffine V "
                "with SomeInput() and kappa = 0, 'pieces' a BoxUnion V, kappa = 0 and one system "
                "with successor_box, 'samples' one SystemFromSamples and a polynomial or MaxAffine "
                "V, 'slopes' a Quadratic V with c = 0 and one nonlinear system that rests at 0, "
                "'expressions' an ExpressionFunction and systems written in NumPy, "
                "'boxes' needs V.bounds and systems with successor_box"
            )
    elif rule not in _RULES:
        raise KeyError(f"unknown rule {rule!r}; known: {certificate_rules()}")
    elif not _RULES[rule][0](p):
        raise TypeError(f"the rule {rule!r} does not take this problem")
    if evidence is None:
        evidence = Evidence()
    if evidence.coverage != "every_state":
        raise ValueError("this check proves the inequality at every state")
    models = _model_guarantees(p)
    if models:
        evidence = replace(evidence, depends_on=evidence.depends_on + models)
    refused = None
    try:
        result, failed = _prove_by(rule, p, options)
    except CertificateNotProven as e:
        if rule != "slopes" or not chosen:
            raise
        refused, failed = e, ["decrease"]
    if failed:
        ce = _counterexample(p)
        few = p.n + p.n_free <= 6
        others = {"matrix": ("slopes", "boxes"), "sos": ("slopes", "boxes"), "slopes": ("boxes",)}
        if chosen and ce is None and rule in others and few and _boxes_apply(p):
            # these rules give a sufficient condition; in few dimensions boxes may do more
            for other in others[rule]:
                if not _RULES[other][0](p):
                    continue
                try:
                    second, missing = _prove_by(other, p, options)
                except (CertificateNotProven, TypeError, ValueError):
                    continue
                if not missing:
                    return Certificate(p, evidence, second.slacks, other, second.note)
        if refused is not None:
            raise CertificateNotProven(str(refused), refused.slacks, ce) from refused
        what = ", ".join(f"{k} (slack {result.slacks[k]:.3g})" for k in failed)
        found = "it fails at a state that was found" if ce else "no state where it fails was found"
        raise CertificateNotProven(f"not proven: {what}; {found}", result.slacks, ce)
    if result.controller is not None:
        p = replace(p, controller=result.controller)
    return Certificate(p, evidence, result.slacks, rule, result.note)


def _takes(rule: str, options: dict) -> bool:
    """Whether the rule knows all the options."""
    known = inspect.signature(_RULES[rule][1]).parameters
    return all(k in known or any(v.kind is v.VAR_KEYWORD for v in known.values()) for k in options)


def _same_controller(a, b) -> bool:
    """Whether two controllers are known to give the same inputs."""
    if a is b:
        return True
    both = isinstance(a, AffineFeedback) and isinstance(b, AffineFeedback)
    return both and np.array_equal(a.K, b.K) and np.array_equal(a.k0, b.k0)


def _prove_by(rule: str, p: CertificateProblem, options: dict) -> tuple:
    """The result of a rule and the names of the conditions that are not proven."""
    try:
        result = _RULES[rule][1](p, **options)
    except RuntimeError as e:  # the solver of the linear programs gave up
        if isinstance(e, CertificateNotProven | NotImplementedError | RecursionError):
            raise
        raise CertificateNotProven(f"not proven: {e}") from e
    failed = result.failed
    if failed is None:
        failed = [k for k, slack in result.slacks.items() if not slack >= 0]
    return result, failed


def _model_guarantees(p: CertificateProblem) -> tuple:
    """The guarantees of learned models among the systems."""
    out = []
    for s in p.systems:
        for owner in (s, getattr(s, "model", None)):
            g = getattr(owner, "guarantee", None)
            if isinstance(g, Guarantee):
                out.append(g)
                break
    return tuple(out)


# ---------------------------------------------------------------------------------- certificate


def _nearest(G, h, u):
    """The point of :math:`\\{y : G y \\le h\\}` nearest to ``u`` in the Euclidean norm, or None.
    The least-distance program is solved as non-negative least squares; the caller checks the
    point it gets."""
    from scipy.optimize import nnls

    size = np.linalg.norm(G, axis=1)
    G, h = G[size > 0], h[size > 0]
    G, r = G / size[size > 0, None], (G @ u - h) / size[size > 0]  # d = y - u: -G d >= r
    unit = max(float(np.max(r)), 1e-300)
    E = np.vstack([-G.T, r / unit])
    f = np.zeros(len(E))
    f[-1] = 1.0
    left = E @ nnls(E, f)[0] - f
    if not -left[-1] > 1e-12:
        return None
    return u - unit * left[:-1] / left[-1]


def _in_level_set(w, X) -> np.ndarray:
    """Whether rows lie in the level set and in the state set of a witness."""
    X = np.atleast_2d(np.asarray(X, float))
    inside = _below(w.V, X, w.level + w.tol * abs(w.level))
    if w.domain is None:
        return inside
    if w.tol == 0 and isinstance(w.domain, Polytope):
        return inside & _rows_hold(*_rows_of(w.domain), X)
    return inside & np.asarray(w.domain.contains(X), bool).reshape(-1)


@dataclass(frozen=True, eq=False)
class SublevelWitness:
    """The relation :math:`\\{(x, \\hat x) : V(x, \\hat x) \\le \\ell\\}` between two systems,
    inside their state sets. A certificate gives it with ``tol=0``: what was proven is about these
    pairs only, so near the border exact arithmetic decides."""

    V: Any
    level: float
    domain: Any = None
    tol: float = TOL
    name: str = field(default="sublevel", init=False)

    def contains(self, x_c, x_a) -> bool:
        """True when the pair lies in the level set."""
        z = np.concatenate([np.ravel(x_c), np.ravel(x_a)]).astype(float)
        return bool(_in_level_set(self, z)[0])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "level": float(self.level),
                "V": _plain(self.V)}  # fmt: skip


@dataclass(frozen=True, eq=False)
class SublevelCells:
    """The partition of the states of one system into :math:`\\{V \\le \\ell\\}` (cell 0) and the
    rest (cell 1). ``tol`` as in :class:`SublevelWitness`."""

    V: Any
    level: float
    domain: Any = None
    tol: float = TOL
    name: str = field(default="sublevel_cells", init=False)

    def abstract_state(self, x_c):
        """The cell of one state, or of each row."""
        x = np.asarray(x_c, float)
        q = np.where(_in_level_set(self, np.atleast_2d(x)), 0, 1)
        return int(q[0]) if x.ndim == 1 else q

    __call__ = abstract_state

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in cell ``x_a``."""
        return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "level": float(self.level),
                "V": _plain(self.V)}  # fmt: skip


@dataclass(frozen=True, eq=False)
class _AnswerInterface:
    """The controller of a certificate as an interface: one input per state and abstract input."""

    controller: Any
    pair: bool
    name: str = field(default="certificate_controller", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The one-point set with the answer."""
        z = np.ravel(np.asarray(x_c, float))
        if not self.pair:
            return FiniteSet(np.atleast_2d(self.controller.answer(z[None])))
        z = np.concatenate([z, np.ravel(np.asarray(x_a, float))])
        v = np.ravel(np.asarray(u_a, float))
        return FiniteSet(np.atleast_2d(self.controller.answer(z[None], v[None])))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "controller": _plain(self.controller)}


@dataclass(frozen=True, eq=False)
class Certificate:
    """A function :math:`V` with what was shown about it (:func:`check_certificate`), and what
    follows for the runs (R-0295).

    ``problem``: the system, :math:`V`, the inequality and the controller; ``evidence``: what the
    check covers; ``slacks``: per condition the smallest slack that was proven; ``rule`` and
    ``note``: how."""

    problem: CertificateProblem
    evidence: Evidence
    slacks: Mapping
    rule: str = ""
    note: str = ""

    @property
    def V(self):
        """The function."""
        return self.problem.V

    @property
    def decrease(self) -> Decrease:
        """The inequality as it was checked, with its input gain."""
        return self.problem.decrease

    def value(self, x, x_abstract=None):
        """:math:`V` at a state, or at a pair of states (one point or rows)."""
        z = np.asarray(x, float)
        if x_abstract is not None:
            z = np.concatenate([z, np.asarray(x_abstract, float)], axis=-1)
        out = np.asarray(self.V(np.atleast_2d(z)), float).reshape(-1)
        return float(out[0]) if z.ndim == 1 else out

    # -- what is asked first

    def _need_every_state(self, what: str) -> None:
        c = self.evidence.coverage
        if c == "most_states":
            raise ValueError(
                f"{what} needs the inequality at every state. This one may fail on a share "
                f"{self.evidence.share:g} of the states, and a run can step into that share"
            )
        if c == "new_run":
            raise ValueError(
                f"{what} is about every run. This check is about one new run drawn from "
                f"{self.evidence.law}: use new_run()"
            )
        if self.evidence.steps is not None:
            raise ValueError(f"{what} is about all times; this check covers {self.evidence.steps} "
                             "steps")  # fmt: skip

    def _level(self, level) -> float:
        """A level that no run crosses."""
        d = self.problem.numbers
        level = float(d.level if level is None else level)
        if not math.isfinite(level):
            raise ValueError("give a level: the inequality holds at every level")
        if not d.keeps(level, tol=self.problem.tol):
            why = (
                "the inequality is not known there" if level > d.level
                else f"from V = {level:g} the next V can be {d.next(level):g}"
            )  # fmt: skip
            raise CertificateNotProven(f"runs may cross the level {level:g}: {why}")
        return level

    def _one_system(self, what: str) -> None:
        if self.problem.is_pair:
            raise TypeError(f"{what} is for a certificate of one system")

    def _over_level(self, level: float) -> float:
        """By how much one step can pass ``level``, rounded upwards; 0 when it cannot. The slack
        that was proven for the inequality is used."""
        spare = float(self.slacks.get("decrease", 0.0))
        spare = Fraction(math.nextafter(spare, 0.0)) if 0 < spare < math.inf else Fraction(0)
        over = _next_exact(self.problem.numbers, level, spare) - Fraction(level)
        return max(_up(over), 0.0)

    def _rounding(self, level, over: Mapping | None = None) -> tuple:
        """The assumption that no miss within the allowance matters; none when nothing misses.
        ``over``: misses of the sets of a conclusion."""
        miss = {k: -float(v) for k, v in self.slacks.items() if v < 0}
        if level is not None:  # above its own level the inequality says nothing
            level = min(level, self.problem.numbers.level)
            if self._over_level(level) > 0:
                miss["level"] = self._over_level(level)
        miss.update({k: float(v) for k, v in (over or {}).items() if not v <= 0})
        if not miss:
            return ()
        what = ", ".join(f"{k} by {v:.1e}" for k, v in miss.items())
        return (
            Assumption(
                "rounding",
                f"conditions miss by a rounding error in one step ({what}); it is not proven that "
                "this does not add up over many steps",
                parameters=miss,
                certified=False,
            ),
        )

    def _guarantee(self, claim, note: str, sources, level=None, over=None, sets=()) -> Guarantee:
        e = self.evidence
        rounded = ()
        if self.problem._rounded_sets() or not all(has_rows(S) for S in sets):
            rounded = (
                Assumption(
                    "rounded_set",
                    "a zonotope in which the runs must stay was turned into a polytope with "
                    "rounded rows; the statement is about this polytope",
                    certified=False,
                ),
            )
        concrete = self.problem.systems[0]
        return Guarantee(
            claim,
            assumptions=e.assumptions + self._rounding(level, over) + rounded,
            confidence=e.confidence,
            sources=sources,
            results=(RESULT,),
            depends_on=e.depends_on,
            time_scope=time_scope(concrete),
            note="; ".join(
                s for s in (
                    note,
                    f"checked by the rule {self.rule!r}: {self.note}" if self.rule else "",
                    f"allowance for rounding {self.problem.tol:g}" if self.problem.tol else "",
                    "" if e.fixed_first else f"V chosen with the checking data: {e.correction}",
                ) if s
            ),
        )  # fmt: skip

    def _not_empty(self, level: float) -> None:
        p = self.problem
        one = np.eye(p.n)[:1]
        box = p.domain_box
        poly = None if isinstance(self.V, Quadratic) else as_polynomial_function(self.V)
        if poly is not None:
            x = np.clip(np.zeros(p.n), box.lo, box.hi)
            if p.domain.contains(x, tol=0) and poly.exact(x) <= Fraction(level):
                return
            if not np.all(np.isfinite(np.r_[box.lo, box.hi])):
                raise CertificateNotProven(
                    f"no state with V <= {level:g} was found (the state set is not bounded)"
                )
        if isinstance(self.V, Quadratic) and not np.all(np.isfinite(np.r_[box.lo, box.hi])):
            # no boxes to search: the state of the domain box nearest to 0 is tried
            x = np.clip(np.zeros(p.n), box.lo, box.hi)
            if not p.domain.contains(x, tol=0) or not largest_quadratic_at(self.V, x) <= level:
                raise CertificateNotProven(
                    f"no state with V <= {level:g} was found (the state set is not bounded)"
                )
            return
        if self._largest_on(one, level)[0] == -np.inf:
            raise CertificateNotProven(f"no state has V <= {level:g}")

    # -- sets

    def contains(self, x, level: float | None = None):
        """Whether :math:`V(x) \\le` ``level`` (default the level of the inequality) for a state of
        the state set (one point or rows; for two systems the pairs stacked)."""
        level = self.problem.numbers.level if level is None else float(level)
        X = np.atleast_2d(np.asarray(x, float))
        below = _below(self.V, X, level)
        out = np.asarray(self.problem.domain.contains(X), bool).reshape(-1) & below
        return bool(out[0]) if np.ndim(x) == 1 else out

    def _compared(self, S, level: float, above: bool) -> bool:
        """Whether :math:`V` is proven to be above (or at most) ``level`` on the box around ``S``,
        for functions that can decide this better than by a bound of their values."""
        if not hasattr(self.V, "compared"):
            return False
        return self.V.compared(Box(*_finite_box(_hull(outward(S)), "set")), level, above)

    def largest_value(self, S) -> float:
        """A bound on :math:`V` over the set ``S`` (exact for :class:`MaxAffine` up to rounding)."""
        S = outward(S)
        if isinstance(self.V, MaxAffine):
            P = _hrep(S)
            top = upper_bounds(self.V.A, P.H, P.k, P.H_eq, P.k_eq)
            if not np.all(np.isfinite(top)):
                return float(np.max(top + self.V.b))
            return max(_up(Fraction(float(t)) + Fraction(float(b))) for t, b in zip(top, self.V.b))
        if isinstance(self.V, Quadratic):
            top = largest_quadratic(self.V, S if isinstance(S, Ellipsoid) else _hull(S))
            if top is None and isinstance(S, Ellipsoid):
                top = largest_quadratic(self.V, S.box_hull())
            if top is not None:
                return math.inf if math.isnan(top) else top
        if isinstance(self.V, PolynomialFunction):
            return self._value_range(S)[1]
        if hasattr(self.V, "largest_in"):
            return self.V.largest_in(Box(*_finite_box(_hull(S), "set")))
        lo, hi = _hull(S).lo, _hull(S).hi
        if not getattr(self.V, "unbounded_boxes", False):
            lo, hi = _finite_box(_hull(S), "set")
        top = float(self.V.bounds(lo[None], hi[None])[1][0])
        return math.inf if math.isnan(top) else top

    def smallest_value(self, S, max_boxes: int = 50_000) -> float:
        """A proven number that :math:`V` is not below on the set ``S`` (cut to the state set's
        box); ``inf`` when nothing is left. For most :math:`V` the box around ``S`` is used, for
        polynomials the set itself."""
        if S.dim != self.problem.n:
            raise ValueError(f"the set has {S.dim} coordinates, the states {self.problem.n}")
        if isinstance(S, UnionSet):
            return min(self.smallest_value(m, max_boxes) for m in S.members)
        if isinstance(S, Polytope) and proven_empty(S.H, S.k, S.H_eq, S.k_eq):
            return math.inf
        a, b = _hull(outward(S)), self.problem.domain_box
        lo = np.maximum(a.lo, b.lo - 1e-12 * (1 + np.abs(b.lo)))  # b itself may be rounded
        hi = np.minimum(a.hi, b.hi + 1e-12 * (1 + np.abs(b.hi)))
        if np.any(lo > hi):
            return math.inf
        whole, S = S, Box(lo, hi)
        if as_polynomial_function(self.V) is not None:
            low = self._value_range(S)[0]
            return low if isinstance(whole, Box) else max(low, bounds_on_set(self.V, whole)[0])
        lo, hi = (x[None] for x in _finite_box(S, "set"))
        width, seen, done = (hi - lo)[0], 0, math.inf
        while True:
            seen += len(lo)
            low = self.V.bounds(lo, hi)[0] - _value_room(self.V, _abs_max(lo, hi), 0)
            low = low - 1e-14 * np.max(np.abs(self.V.bounds(lo, hi)))
            least = float(np.min(self.V(0.5 * (lo + hi))))
            close = low >= least - 1e-6 * (1 + abs(least))
            done = min(done, float(np.min(low[close], initial=math.inf)))
            if np.all(close) or seen > max_boxes:
                return min(done, float(np.min(low)))
            lo, hi = _halve(lo[~close], hi[~close], width)

    def _value_range(self, S) -> tuple:
        """Proven bounds of a polynomial :math:`V` on ``S``: nearly exact on the box around it, by
        cutting, if that is bounded and :math:`V` has few terms; by sums of squares for other sets
        and in higher dimensions."""
        box, poly = _hull(S), as_polynomial_function(self.V)
        low, high = (float(e[0]) for e in self.V.bounds(box.lo[None], box.hi[None]))
        size = max(abs(low), abs(high))
        if math.isnan(size):
            low, high, size = -math.inf, math.inf, math.inf
        most = math.prod(max((e[i] for e in poly.terms), default=0) + 1 for i in range(poly.n))
        cut = math.isfinite(size) and most <= 3000  # numbers in the table of the cutting
        if cut:
            tol = 1e-9 * size + 1e-300
            a, b = polynomial_range(poly, box.lo, box.hi, tol=tol, max_boxes=3000)
            low, high = max(low, a), min(high, b)
        if not cut or not isinstance(S, Box):
            a, b = bounds_on_set(self.V, S)
            low, high = max(low, a), min(high, b)
        return low, high

    def _largest_on(self, rows, level: float, max_boxes: int = 100_000) -> np.ndarray:
        """Per row ``h`` a proven bound of ``h z`` over the states with V <= ``level``."""
        p, rows = self.problem, np.atleast_2d(np.asarray(rows, float))
        if isinstance(self.V, MaxAffine):
            P = p.domain
            H, k = np.vstack([P.H, self.V.A]), np.r_[P.k, self.V._sides(level)]
            H, k = H[np.isfinite(k)], k[np.isfinite(k)]
            if proven_empty(H, k, P.H_eq, P.k_eq):
                return np.full(len(rows), -np.inf)
            return upper_bounds(rows, H, k, P.H_eq, P.k_eq)
        if hasattr(self.V, "largest_on"):
            return self.V.largest_on(rows, level, p.domain_box)
        if isinstance(self.V, Quadratic):
            box = p.domain_box
            zero_in = level >= 0 and bool(p.domain.contains(np.zeros(p.n), tol=0))
            bounded = np.all(np.isfinite(np.r_[box.lo, box.hi]))
            if zero_in or not bounded or self.V.is_semidefinite and level < 0:
                top = largest_on_ellipsoid(self.V, level, rows, p.domain)
                if not bounded or level < 0 or p.n > 6 or self._whole_level_set(level):
                    return top
                # the set is cut off by the state set: boxes can be sharper than either bound
                return np.minimum(top, self._largest_by_boxes(rows, level, max_boxes))
        bounded = np.all(np.isfinite(np.r_[p.domain_box.lo, p.domain_box.hi]))
        if isinstance(self.V, PolynomialFunction) and not (bounded and p.n <= 3):
            top = largest_on_level(self.V, level, rows, p.domain, p.domain_box)
            if not bounded:
                return top
            return np.minimum(top, self._largest_by_boxes(rows, level, max_boxes // 5))
        return self._largest_by_boxes(rows, level, max_boxes)

    def _whole_level_set(self, level: float) -> bool:
        """Whether the state set contains all points with :math:`V \\le` ``level``."""
        H, k = _rows_of(self.problem.domain)
        return bool(np.all(largest_on_ellipsoid(self.V, level, H) <= k)) if len(k) else True

    def _largest_by_boxes(self, rows, level: float, max_boxes: int) -> np.ndarray:
        """:meth:`_largest_on` by cutting the state set into boxes."""
        p = self.problem
        a, b = _finite_box(p.domain_box, "state set")
        if isinstance(self.V, Quadratic) and not _usual_numbers(p, rows, [level]):
            return np.full(len(rows), np.inf)
        H, k = _rows_of(p.domain)
        out = []
        reach = _abs_max(a, b)
        for h in rows:
            lo, hi, seen = a[None], b[None], 0
            floor = -np.inf
            while True:
                seen += len(lo)
                low, _ = self.V.bounds(lo, hi)
                low = low - _value_room(self.V, _abs_max(lo, hi), 0)
                keep = ~((low > level) | _outside(H, k, lo, hi))
                lo, hi = lo[keep], hi[keep]
                if not len(lo):
                    out.append(floor)
                    break
                top = 0.5 * (lo + hi) @ h + 0.5 * (hi - lo) @ np.abs(h)
                mid = 0.5 * (lo + hi)
                real = np.asarray(self.V(mid) <= level) & np.asarray(p.domain.contains(mid), bool)
                floor = max(floor, float(np.max((mid @ h)[real], initial=-np.inf)))
                size = float(np.abs(h) @ (b - a))
                if seen > max_boxes or np.max(top) - floor <= 1e-3 * size:
                    out.append(max(floor, float(np.max(top))))
                    break
                # a box that cannot beat the best point by more than the accuracy is settled
                live = top > floor
                lo, hi = _halve(lo[live], hi[live], b - a)
        return np.array(out) + 1e-15 * (p.n + 4) * (np.abs(rows) @ reach)

    def inside(self, S, level: float | None = None) -> bool:
        """Whether every state with :math:`V \\le` ``level`` is proven to lie in ``S`` (a set that
        is a polytope exactly)."""
        level = self.problem.numbers.level if level is None else float(level)
        return self._outside_by(S, level) < math.inf

    def _outside_by(self, S, level: float) -> float:
        """By how much a state with :math:`V \\le` ``level`` may miss a row of ``S`` (0: it lies
        inside); infinite when that is more than the allowance for rounding."""
        H, k = _rows_of(as_polytope(S, self.problem.n))
        if not len(k):
            return 0.0
        return self._miss(self._largest_on(H, level), k, _row_sizes(H, k, _hull(S)))

    def _miss(self, top, k, size) -> float:
        allowed = self.problem.tol * np.where(np.isfinite(size), size, 0.0)
        if not np.all(top <= k + allowed):
            return math.inf
        return float(np.max(top - k, initial=0.0))

    # -- conclusions

    def safety(self, safe=None, level: float | None = None, start=None, avoid=()) -> Guarantee:
        """Every run that starts with :math:`V \\le \\ell` (``level``, default that of the
        inequality) keeps :math:`V \\le \\ell` for ever, and so stays in ``safe`` (a polytope or a
        box; None: only the level set itself). ``start``: a set of first states that must lie in the
        level set. ``avoid``: a set, or a list of sets, that no run enters: :math:`V > \\ell` on the
        box around each of them, inside the state set. R-0295, item 2."""
        self._one_system("safety")
        self._need_every_state("safety")
        level = self._level(level)
        self._not_empty(level)
        over = {}
        if start is not None:
            over["start"] = self.largest_value(start) - level
            if over["start"] > 0 and self._compared(start, level, above=False):
                over["start"] = 0.0
            over["first states"] = self._start_outside_by(start)
            if over["first states"] == math.inf or not (
                over["start"] <= self.problem.tol * abs(level)
            ):
                raise CertificateNotProven(f"some first states may have V > {level:g}")
        if safe is not None:
            over["safe set"] = self._outside_by(safe, level)
            if over["safe set"] == math.inf:
                raise CertificateNotProven(
                    f"the states with V <= {level:g} are not proven to be safe: some may lie "
                    "outside"
                )
        avoid = [avoid] if hasattr(avoid, "contains") else list(avoid)
        for S in avoid:
            if not (self.smallest_value(S) > level or self._compared(S, level, above=True)):
                raise CertificateNotProven(f"a set to avoid may have states with V <= {level:g}")
        return self._guarantee(
            SpecificationSatisfied("safety"),
            f"from every state with V <= {level:g}; barrier function"
            + (f"; never enters the {len(avoid)} given set(s) to avoid" if avoid else ""),
            (Citation(TAB, "Sec. 6.2, fixed points of the safety game; induction over the steps"),),
            level,
            over,
            () if safe is None else (safe,),
        )

    def settles(self, target, start=None, level: float | None = None) -> Guarantee:
        """Every run that starts in ``start`` (a set, or a number :math:`v_0` for :math:`V \\le
        v_0`; default the level of the inequality, or all states) is in ``target`` from some
        step on, for ever: "eventually always". The claim :class:`~ddma.core.SettlesIn` holds
        the number of steps.
        ``level``: a level :math:`s` with :math:`\\{V \\le s\\}` inside ``target``; default the
        largest one found. R-0295, item 3."""
        self._one_system("settling")
        self._need_every_state("settling")
        d, over = self.problem.numbers, {}
        if start is None:
            finite = math.isfinite(d.level)
            v0 = self._level(None) if finite else self.largest_value(self.problem.domain)
        else:
            v0 = float(start) if np.ndim(start) == 0 and not hasattr(start, "contains") else None
            if v0 is None:
                over["first states"] = self._start_outside_by(start)
                if over["first states"] == math.inf:
                    raise CertificateNotProven("the start set is not inside the state set")
                v0 = self.largest_value(start)
        if not math.isfinite(d.largest(v0)):
            raise CertificateNotProven(f"nothing is known about runs from V = {v0:g}")
        if level is None:
            level = self._target_level(target, v0)
        over["target"] = self._outside_by(target, level)
        if over["target"] == math.inf:
            raise CertificateNotProven(f"the states with V <= {level:g} may lie outside the target")
        steps = d.settling_time(v0, level)
        if not math.isfinite(steps):
            raise CertificateNotProven(
                f"V is not proven to come below {level:g} for ever: its limit is {d.limit():g}"
            )
        if math.isfinite(d.level):
            # some level from v0 on that no run passes keeps the runs where the inequality is known
            kept = [a for a in (v0, d.level, float(level)) if v0 <= a <= d.level]
            over["known region"] = min(self._over_level(a) for a in kept)
        # the number of steps was computed in rounded numbers
        first = int(steps)
        for more in (0, 1, 2, 4, 8, 16, 32, 64):
            steps = first + more
            late = _after(d, v0, steps) - Fraction(level)
            if late <= 0:
                break
        else:
            steps, over["settling"] = first, _up(_after(d, v0, first) - Fraction(level))
        return self._guarantee(
            SettlesIn(int(steps), float(level)),
            f"from every state with V <= {v0:g}; Lyapunov function, V <= {level:g} after "
            f"{int(steps)} steps",
            (Citation(TAB, "Def. 11.2, (11.4), here in steps; induction over the steps"),),
            float(level),
            over,
            (target,),
        )

    def settles_at(self, start=None, after: Certificate | None = None, through=None) -> Guarantee:
        """Every run that starts in ``start`` (a set, or a number :math:`v_0` for :math:`V \\le
        v_0`; default the level of the inequality, or all states) comes closer and closer to the
        point 0, and runs that start near it stay near it: the claim
        :class:`~ddma.core.SettlesAt`. Needs :math:`V^+ \\le \\kappa V` with
        :math:`\\kappa < 1`, nothing added and no allowance for rounding, and a
        :class:`Quadratic` that is positive except at 0. R-0328, item 2.

        ``after``: a second certificate of the same system, on a larger region. It brings runs
        from ``start`` (then read by *its* function) into the set ``through``, and this one takes
        over there. ``through``: a box or polytope inside this certificate's level set; default a
        box. If the two have different controllers, the run changes to this one's at the step
        that the claim names, and a run that starts near 0 may first be moved away from it
        (``stable`` is False in the claim). R-0328, item 3."""
        self._one_system("settling")
        self._need_every_state("settling")
        d, V = self.problem.numbers, self.V
        if d.c != 0 or not d.kappa < 1:
            raise CertificateNotProven(
                "settling at a point needs V+ <= kappa V with kappa < 1 and nothing added; this "
                "inequality shows at most that runs settle in a set: use settles()"
            )
        if not self.slacks["decrease"] >= 0:
            # a miss as small as a rounding error decides where runs end
            raise CertificateNotProven(
                "V+ <= kappa V was proven only up to a rounding error, which says nothing near 0: "
                "use rule='matrix' for a linear and rule='slopes' for a nonlinear system, or a "
                "larger kappa if you do"
            )
        if not d.level > 0:
            raise CertificateNotProven("the level 0 says nothing about runs that start near 0")
        if not isinstance(V, Quadratic):
            raise TypeError("settling at a point is for a quadratic function so far")
        if not is_definite(Dyadic.of(V.M).ints):
            raise CertificateNotProven("V is 0 not only at the point 0")
        if not self.problem.domain.contains(np.zeros(self.problem.n), tol=0):
            raise CertificateNotProven("the point 0 is not in the state set")
        over, steps, sets, first, more, stable = {}, 0, (), None, (), True
        if after is None:
            if start is None:
                v0 = d.level if math.isfinite(d.level) else self.largest_value(self.problem.domain)
            elif np.ndim(start) == 0 and not hasattr(start, "contains"):
                v0 = float(start)
            else:
                over["first states"] = self._start_outside_by(start)
                if over["first states"] == math.inf:
                    raise CertificateNotProven("the start set is not inside the state set")
                v0 = self.largest_value(start)
            note = f"from every state with V <= {v0:g}"
        else:
            if after.problem.system is not self.problem.system:
                raise ValueError("the two certificates are about different systems")
            if through is None:
                through = self._box_in_level_set()
            sets = (through,)
            over["through"] = self._start_outside_by(through)
            if over["through"] == math.inf:
                raise CertificateNotProven("the set 'through' is not inside the state set")
            v0 = self.largest_value(through)
            first = after.settles(through, start)
            steps, more = first.claim.steps, (first,)
            stable = _same_controller(self.problem.controller, after.problem.controller)
            note = f"{first.note}; then a second function takes over, V <= {v0:g}"
        if not math.isfinite(v0) or v0 < 0:
            raise CertificateNotProven(f"nothing is known about runs from V = {v0:g}")
        if v0 > d.level:
            raise CertificateNotProven(
                f"V may be {v0:g} there, and the inequality is only known up to {d.level:g}"
            )
        g = self._guarantee(
            SettlesAt((0.0,) * self.problem.n, d.kappa, v0, steps, stable),
            f"{note}; Lyapunov function, V+ <= {d.kappa:g} V",
            (
                Citation(TAB, "Def. 11.2, (11.4), here in steps; induction over the steps"),
                Citation("serry2025safe", "Props. 12 and 14"),
            ),
            v0,
            over,
            sets,
        )
        return replace(g, depends_on=g.depends_on + more, results=(*g.results, "R-0328"))

    def _box_in_level_set(self) -> Box:
        """A box around 0 inside the level set and the state set, in the proportions of the
        ellipsoid."""
        level = self.problem.numbers.level
        hull = self.problem.domain_box
        if math.isfinite(level):
            r = np.sqrt(np.maximum(np.diag(np.linalg.inv(self.V.M)), 0.0))
            top = self.largest_value(Box(-r, r))
            r = r * math.sqrt(level / top) * (1 - 1e-9)
        else:
            r = np.minimum(-np.asarray(hull.lo, float), np.asarray(hull.hi, float))
        lo, hi = np.maximum(-r, hull.lo), np.minimum(r, hull.hi)
        if not np.all(np.isfinite([lo, hi])):
            raise CertificateNotProven("the level set may be unbounded: give the set 'through'")
        S = _hrep(self.problem.domain)
        if S is not None and np.all(S.k >= 0):  # sides that are not those of a box
            most = np.maximum(S.H * lo, S.H * hi).sum(axis=1)
            keep = most > S.k
            share = np.min(S.k[keep] / most[keep], initial=1.0)
            if share < 1:
                lo, hi = (share * (1 - 1e-9) * e for e in (lo, hi))
        return Box(lo, hi)

    def _start_outside_by(self, S) -> float:
        """:meth:`_outside_by` for first states ``S`` and the state set."""
        P = _hrep(S)
        H, k = _rows_of(self.problem.domain)
        if not len(k):
            return 0.0
        top = upper_bounds(H, P.H, P.k, P.H_eq, P.k_eq)
        return self._miss(top, k, _row_sizes(H, k, self.problem.domain_box))

    def _target_level(self, target, v0: float) -> float:
        """The largest level (by bisection) whose states lie in ``target``."""
        lo = self.problem.numbers.limit()
        hi = max(v0, lo)
        if math.isfinite(hi) and self.inside(target, hi):
            return hi
        if not (math.isfinite(lo) and lo <= hi and self.inside(target, lo)):
            raise CertificateNotProven(
                f"the states with V <= {lo:g}, where V settles, are not all in the target"
            )
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if self.inside(target, mid) else (lo, mid)
            if hi - lo <= 1e-6 * (1 + abs(lo)):
                break
        return lo

    def new_run(self, specification: str = "safety") -> Guarantee:
        """The one statement of a check about a new run: a run whose start is drawn from the law of
        the evidence satisfies ``specification`` for its number of steps, except with probability
        ``share``, with the confidence of the evidence."""
        e = self.evidence
        if e.coverage != "new_run":
            raise ValueError("the evidence is not about a new run")
        return self._guarantee(
            SatisfiedForMostStates(specification, 1.0 - e.share, int(e.steps), law=e.law),
            "for one new run, not for every start",
            e.sources,
        )

    # -- inputs

    def _input_rows(self, x, level: float) -> tuple:
        """Rows ``(G, h)``: the inputs with ``G u <= h`` keep V <= ``level`` from ``x``."""
        p = self.problem
        s = p.system
        if not isinstance(p.V, MaxAffine) or not isinstance(s, LinearSystem):
            raise TypeError("safe inputs are computed for a MaxAffine V and a linear system")
        if not s.n_u:
            raise TypeError("the system has no input")
        x = np.asarray(x, float).reshape(s.n_x)
        if not self.contains(x, level + p.tol * abs(level)):
            raise ValueError(f"the state is not in the set V <= {level:g}")
        G, h = _step_rows(s, p.V, level, x)
        G_u, h_u = _rows_of(as_polytope(s.input_space))
        H, k = _rows_of(p.domain)
        size = np.r_[np.full(len(p.V.b), abs(level) + np.max(np.abs(p.V.b))),
                     _row_sizes(H, k, p.domain_box),
                     _row_sizes(G_u, h_u, _hull(s.input_space))]  # fmt: skip
        G, h = np.vstack([G, G_u]), np.r_[h, h_u]
        if p.controller is not None:
            # the certified answer stays allowed where it misses a row by the rounding allowance
            at = G @ p.controller.answer(x)
            near = at <= h + 4 * p.tol * size
            h = np.where(near, np.maximum(h, at), h)
        return G, h

    def safe_inputs(self, x, level: float | None = None) -> Polytope:
        """All inputs :math:`u` that keep :math:`V(x^+) \\le \\ell` and :math:`x^+` in the state set
        for every disturbance, from a state with :math:`V(x) \\le \\ell`. Any choice among them,
        step after step, keeps the level for ever, and there is always one: the answer of the
        certified controller (R-0295, item 9). For linear systems and :class:`MaxAffine`
        functions."""
        self._one_system("a set of safe inputs")
        self._need_every_state("a set of safe inputs")
        return Polytope(*self._input_rows(x, self._level(level)))

    def correct(self, x, u, level: float | None = None) -> np.ndarray:
        """The input of :meth:`safe_inputs` nearest to the request ``u`` in the Euclidean norm;
        ``u`` itself when it is safe. With a controller given box by box
        (:class:`~ddma.core.PieceInputs`): the nearest among the inputs that were checked."""
        self._one_system("a corrected input")
        self._need_every_state("a corrected input")
        nearest = getattr(self.problem.controller, "nearest", None)
        if nearest is not None:
            if level is not None and level != self.decrease.c:
                raise ValueError(f"the inputs were checked for the level {self.decrease.c:g} only")
            y = nearest(x, u) if self.contains(x) else None
            if y is None:
                raise ValueError(f"the state is not in the set V <= {self.decrease.level:g}")
            return y
        G, h = self._input_rows(x, self._level(level))
        u = np.asarray(u, float).reshape(G.shape[1])
        if np.all(G @ u <= h):
            return u.copy()
        y = _nearest(G, h, u)
        c = self.problem.controller
        if c is not None:
            # move towards the certified answer by what rounding left over
            safe = np.asarray(c.answer(np.asarray(x, float).reshape(-1)), float)
            y = safe if y is None else y
            over, room = G @ y - h, h - G @ safe
            if np.any(over > 0):
                part = np.max(over[over > 0] / np.maximum((over + room)[over > 0], 1e-300))
                y = y + min(1.0, float(part)) * (safe - y)
        if y is None or np.any(G @ y > h + 1e-9 * (1 + np.abs(h))):
            raise CertificateNotProven("no safe input was found near the request")
        return y

    # -- relations

    def precision(self, level: float | None = None) -> float:
        """For two systems with linear outputs: a bound on :math:`\\|y - \\hat y\\|_\\infty` over
        the pairs with :math:`V \\le` ``level``."""
        c, a = self.problem.systems
        if not (isinstance(c, LinearSystem) and isinstance(a, LinearSystem)):
            raise TypeError("the gap is computed for linear outputs only")
        if any(
            s.output_map is not None
            and s.output_map is not identity_output
            and not isinstance(s.output_map, _LinearOutput)
            for s in (c, a)
        ):
            raise TypeError("a system has an output map of its own, so its output is not C x")
        if np.any(c.D) or np.any(a.D):
            raise TypeError("the outputs depend on the input (D != 0)")
        level = self._level(level)
        rows = np.hstack([c.C, -a.C])
        return float(np.max(self._largest_on(np.vstack([rows, -rows]), level), initial=0.0))

    def as_abstraction(self, level: float | None = None) -> Abstraction:
        """The certificate as an :class:`~ddma.core.Abstraction`, so that what ddma does with
        abstractions applies (chains, refinement, goals).

        One system: the finite model with two cells, inside (0) and outside (1) of
        :math:`\\{V \\le \\ell\\}`. Cell 0 stays in cell 0. With a controller cell 1 has no input
        and the relation is an alternating simulation with the abstraction on the left; without
        one, cell 1 can go anywhere and it is a simulation with the concrete system on the left.
        Outputs are the cells. Two systems: the level set as an approximate (alternating)
        simulation relation, with the precision of :meth:`precision` in the max-norm."""
        self._need_every_state("a relation between systems")
        level = self._level(level)
        self._not_empty(level)
        p = self.problem
        control = self._controls()
        kind, left = ("alternating_simulation", "abstract") if control else ("simulation",
                                                                            "concrete")  # fmt: skip
        inputs = _AnswerInterface(p.controller, p.is_pair) if control else None
        method = Method(
            "ddma.certificate", sources=(Citation(GP07, "Def. 7.1, Thm. 7.3"),),
            parameters={"rule": self.rule, "decrease": p.decrease.to_dict(), "level": level},
        )  # fmt: skip
        if p.is_pair:
            eps = self.precision(level)
            relation = Relation(
                kind, left=left, output_match=Distance("inf"), precision=Precision(eps),
                witness=SublevelWitness(p.V, level, p.domain, 0.0), interface=inputs,
            )  # fmt: skip
            start = Assumption(
                "first_states",
                f"the first states are a pair with V <= {level:g}",
                parameters={"level": level},
                certified=False,
            )
            g = self._guarantee(
                RelationHolds(relation),
                f"pairs with V <= {level:g}; simulation function",
                (
                    Citation(TAB, "Def. 9.2, 9.6"),
                    Citation(GP07, "Def. 7.1, Thm. 7.3 (same labels)"),
                ),
                level,
            )
            g = replace(g, assumptions=g.assumptions + (start,))
            gap = Guarantee(
                ErrorBound("||y(k) - y_hat(k)||_inf at every step", eps),
                sources=(Citation(TAB, "Def. 9.2, 9.6, condition 2"),),
                results=(RESULT,),
                depends_on=(g,),
            )
            concrete, abstract = p.systems
            n_y = concrete.C.shape[0]
            if not same_set(concrete.output_space, abstract.output_space) or (
                concrete.output_space is None
            ):
                whole = Box(np.full(n_y, -np.inf), np.full(n_y, np.inf))
                concrete, abstract = (
                    with_output(s, whole, s.output_map) for s in (concrete, abstract)
                )
            return Abstraction(concrete, abstract, relation, (g, gap), method)
        cells = SublevelCells(p.V, level, p.domain, 0.0)
        rows = ([[True], [False]], [0, 1, 1], [0]) if control else ([[True], [True]], [0, 1, 3],
                                                                    [0, 0, 1])  # fmt: skip
        two = IndexSet(2)
        abstract = FiniteTransitionSystem(
            ExplicitTransitions(*rows),
            output_space=two,
            time=p.system.time,
            name="two_cells",
            initial=IndexSet(1) if control else None,
        )
        relation = Relation(
            kind, left=left, output_match=Equal(), witness=cells, interface=inputs
        )  # fmt: skip
        first = self._meets_first_states(level) if control else ()
        g = self._guarantee(
            RelationHolds(relation),
            f"two cells, V <= {level:g} and the rest",
            (Citation(TAB, "Def. 4.7, 4.19"),),
            level,
        )
        g = replace(g, assumptions=g.assumptions + first)
        return Abstraction(with_output(p.system, two, cells), abstract, relation, (g,), method)

    def _meets_first_states(self, level: float) -> tuple:
        """Nothing when some first state of the system has V <= ``level``; an assumption when this
        cannot be decided."""
        initial, V = getattr(self.problem.system, "initial", None), self.V
        if initial is None:
            return ()
        try:
            P, D = _by_rows(initial), self.problem.domain
        except TypeError:
            P = None
        if P is not None and isinstance(V, MaxAffine):
            H, k = np.vstack([P.H, D.H, V.A]), np.r_[P.k, D.k, V._sides(level)]
            H_eq, k_eq = np.vstack([P.H_eq, D.H_eq]), np.r_[P.k_eq, D.k_eq]
            both = Polytope(H, k, H_eq, k_eq)
            if both.is_empty():
                raise CertificateNotProven(f"no first state of the system has V <= {level:g}")
            if has_rows(initial):  # a point that lies in all three sets, checked exactly
                X = self._some_points(P, both)
                inside = _below(V, X, level) & _rows_hold(*_rows_of(P), X)
                if np.any(inside & _rows_hold(*_rows_of(D), X)):
                    return ()
        return (
            Assumption(
                "first_states",
                f"some first state of the system has V <= {level:g}",
                parameters={"level": level},
                certified=False,
            ),
        )

    @staticmethod
    def _some_points(P: Polytope, both: Polytope) -> np.ndarray:
        """Candidates for a point of ``both``, a part of ``P``, on the sides of ``P`` where they are
        near."""
        hull, box = _hull(P), _hull(both)
        X = [np.clip(np.zeros(P.dim), box.lo, box.hi)]
        if np.all(np.isfinite(np.r_[box.lo, box.hi])):
            X += [0.5 * (box.lo + box.hi), box.lo, box.hi]
        try:
            X.append(both.chebyshev_ball()[0])
        except (ValueError, RuntimeError):
            pass  # no largest ball, or the solver gave up
        X = np.array([x for x in X if np.all(np.isfinite(x))])
        return np.vstack([X, np.clip(X, hull.lo, hull.hi)])

    def _controls(self) -> bool:
        p = self.problem
        return p.system.answers == "concrete" if p.is_pair else p.controller is not None

    def to_dict(self) -> dict:
        """Plain-data form."""
        p = self.problem
        return {
            "type": "certificate",
            "system": p.system.to_dict(),
            "V": _plain(p.V),
            "decrease": p.decrease.to_dict(),
            "controller": _plain(p.controller),
            "evidence": self.evidence.to_dict(),
            "slacks": {k: float(v) for k, v in self.slacks.items()},
            "rule": self.rule,
            "note": self.note,
        }

    def __repr__(self) -> str:
        d = self.decrease
        s = ", ".join(f"{k} {v:.3g}" for k, v in self.slacks.items())
        two = "two systems" if self.problem.is_pair else "one system"
        return (f"Certificate({type(self.V).__name__} on {two}, kappa={d.kappa:g}, c={d.c:g}, "
                f"level={d.level:g}; slack: {s})")  # fmt: skip
