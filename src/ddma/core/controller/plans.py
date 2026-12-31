"""Plans with a proof, and a controller that plans again at every step (R-0346).

Predictive control plans the next :math:`N` steps, uses the first input and plans again. The plan
comes from an optimization library, which can stop early, return a rounded answer, or fail. So the
library only *proposes*, and ddma *checks*:

1. **A plan is a chain of sets** (:class:`SetPlan`) :math:`X_0, X_1, \\dots, X_N` with one
   input rule per step. :func:`check_plan` proves that every next state from :math:`X_k` lies in
   :math:`X_{k+1}`, for every disturbance, and that every set is safe.
2. **A safe end** (:class:`SafeEnd`): :math:`X_N` lies in a set that is never left, proven by a
   :class:`~ddma.core.Certificate`. Then the runs are safe for ever, not only for :math:`N` steps.
   A plan can also carry its own end (R-0394): with ``loop`` :math:`= j` the last set lies in
   :math:`X_j`, and the rules :math:`j, \\dots, N - 1` are repeated for ever.
3. **Safe starts given by "a plan exists"** (:class:`PlanExists`): a state is a safe start if a
   plan from it is found and proven. No grid and no formula for the set is needed.
4. **One rule against failure** (:class:`PlanningController`): if no new plan is proven, the rest
   of the old one is used, and after its last step the controller of the safe end. The rest of a
   proven plan is a proven plan, so nothing has to be computed for it.

Example: :math:`x^+ = 0.8 x + u + w`, :math:`|w| \\le 0.5`, safe for :math:`x \\ge 10`, now
:math:`x = 12`. With :math:`u = 0.9` the next state is in :math:`[10, 11]`, then with
:math:`u = 2.5` in :math:`[10, 11.8]`. This lies in :math:`[10, 12]`, which the rule
:math:`u = 11 - 0.8 x` never leaves.

**Another system at each step** (R-0382): in place of one system, :func:`check_plan` and
:class:`PlanningController` accept a :class:`~ddma.core.SystemSchedule`, with a model or a
disturbance set per step. Step :math:`k` of a plan that starts at step :math:`t_0` is checked with
the system of step :math:`t_0 + k`, and the safe end with the system of *every* later step.

A step is proven by a rule from an open list (:func:`register_plan_rule`). Built in:

- ``"linear"``: linear system, affine input rule, polytopes: linear programs, each with a proven
  bound; exact up to rounding when the disturbance set is a polytope;
- ``"boxes"``: any system with ``successor_box``, also a model learned from data. The set is cut
  into boxes until each one is proven.

Sources: `wabersich2021predictive`, Sec. 4.1 and Alg. 1 (the rest of the last plan is still a plan;
then the controller of the safe end); `heinlein2025robust`, Thm. 2 (chains of boxes with a final
box that can be kept); the induction over the steps is [elementary, R-0346]. Another system per
step: `bujarbaruah2019adaptive`, Thm. 1, for linear systems with a changing offset.
"""

from __future__ import annotations

import contextlib
import copy
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any, NamedTuple, Protocol, runtime_checkable

import numpy as np

from ..bound.change import ValidDates
from ..bound.dynamics import BoxDynamics
from ..capability import has
from ..certificate.box_union import PieceInputs, _covered
from ..certificate.certificates import (
    TOL,
    AffineFeedback,
    Certificate,
    CertificateNotProven,
    SomeInput,
    _by_rows,
    _halve,
    _hrep,
    _hull,
    _outside,
    _place,
    _rows_hold,
    _rows_of,
    _w_rows,
    check_certificate,
)
from ..geometry._lp_bounds import proven_empty, upper_bounds
from ..geometry._outward import has_rows, outward
from ..geometry.polytope import Polytope, as_polytope
from ..geometry.sets import Box, FiniteSet, UnionSet
from ..guarantee.guarantees import (
    Assumption,
    Citation,
    Guarantee,
    SatisfiedForSteps,
    SpecificationSatisfied,
)
from ..system.schedule import SystemSchedule
from ..system.statespace import LinearSystem
from ..system.timedomain import is_discrete_time, time_scope

__all__ = [
    "NoSafePlan",
    "SetPlan",
    "PlanEnd",
    "PlanExists",
    "PlanNotProven",
    "PlanStep",
    "PlanningController",
    "PlanningStep",
    "ProvenPlan",
    "SafeEnd",
    "check_plan",
    "plan_rules",
    "register_plan_rule",
]

RESULT = "R-0346"
LOOP = "R-0394"
_SOURCES = (
    Citation("wabersich2021predictive", "Sec. 4.1, Alg. 1"),
    Citation("heinlein2025robust", "Thm. 2"),
)
CHANGING = "R-0382"
_CHANGING_SOURCES = (Citation("bujarbaruah2019adaptive", "Thm. 1"),)


class PlanNotProven(CertificateNotProven):
    """A plan was not proven. ``step``: the number of the step or set where it stopped (None: the
    safe end); ``slacks``: what was found there. The plan may still be good: the check only did not
    succeed."""

    def __init__(self, message: str, step: int | None = None, slacks=None):
        super().__init__(message, slacks)
        self.step = step


class NoSafePlan(RuntimeError):
    """There is no proven plan to follow: none was found at the first step, or the state left the
    sets of the old plan, which a correct model excludes."""


def _members(S) -> tuple:
    """The convex parts of a set."""
    return tuple(S.members) if isinstance(S, UnionSet) else (S,)


def _holds(S, x) -> bool:
    """Whether ``x`` lies in ``S`` as the proof reads it: by its rows, in exact arithmetic. (The
    ``contains`` of a polytope or a zonotope errs towards True.)"""
    return any(bool(_rows_hold(*_rows_of(_hrep(M)), x)[0]) for M in _members(S))


def _near(S, x, tol: float, size: float) -> bool:
    """Whether ``x`` lies in ``S`` up to ``tol`` times the size of the numbers in each row;
    ``size``: of the numbers from which ``x`` was computed."""
    for M in _members(S):
        H, k = _rows_of(_by_rows(M))
        room = tol * (np.abs(k) + np.abs(H) @ (np.abs(x) + size))
        if np.all(H @ x <= k + room):
            return True
    return False


# ----------------------------------------------------------------------------------------- plans


@dataclass(frozen=True, eq=False)
class SetPlan:
    """A chain of sets :math:`X_0, \\dots, X_N` with one input rule per step.

    ``sets``: :math:`N + 1` boxes, polytopes or zonotopes, or a :class:`~ddma.core.UnionSet` of
    them. ``rules``: :math:`N` rules; rule :math:`k` gives the input at a state of :math:`X_k`. A
    vector stands for a fixed input; otherwise an :class:`~ddma.core.AffineFeedback`, a
    :class:`~ddma.core.PieceInputs` (another input in each box), or any object with ``answer(x)``
    and ``bounds(x_lo, x_hi, v_lo, v_hi)``, of which the plan keeps a copy. ``loop``: a number
    :math:`j < N` when the plan returns: :math:`X_N` lies in :math:`X_j`, and after the last step
    rule :math:`j` is used again, then :math:`j + 1`, and so on (R-0394). A plan is only a proposal:
    :func:`check_plan` proves it."""

    sets: Sequence
    rules: Sequence = ()
    loop: int | None = None

    def __post_init__(self):
        sets, rules = tuple(self.sets), []
        if len(sets) != len(self.rules) + 1:
            raise ValueError("a plan has one set more than it has rules")
        n = sets[0].dim
        if any(S.dim != n for S in sets):
            raise ValueError("the sets of a plan must have the same number of coordinates")
        for r in self.rules:
            if not hasattr(r, "answer"):
                u = np.asarray(r, float).reshape(-1)
                r = AffineFeedback(np.zeros((len(u), n)), u) if len(u) else _NoInput()
            elif not isinstance(r, (AffineFeedback, PieceInputs, _NoInput)):
                r = copy.deepcopy(r)  # a later change must not reach a plan that was proven
            rules.append(r)
        if self.loop is not None:
            if self.loop != int(self.loop) or not 0 <= self.loop < len(rules):
                raise ValueError("loop must be the number of a step of the plan")
            object.__setattr__(self, "loop", int(self.loop))
        object.__setattr__(self, "sets", sets)
        object.__setattr__(self, "rules", tuple(rules))

    @classmethod
    def forward(cls, system, start, rules, first_step: int = 0) -> SetPlan:
        """The plan whose sets are boxes computed from the rules: :math:`X_0` = ``start`` and
        :math:`X_{k+1}` a box around all next states from :math:`X_k`. For a library that proposes
        only inputs. Each box is rounded outwards, and :func:`check_plan` checks it again.
        ``first_step``: for a :class:`~ddma.core.SystemSchedule`, the step at which the plan
        starts. For a plan that returns, make the sets a little larger: its steps need room."""
        sets = [start]
        for k, r in enumerate(cls([start] * (len(rules) + 1), rules).rules):
            sets.append(_next_box(PlanStep(_at(system, first_step + k), sets[-1], None, r), k))
        return cls(sets, rules)

    @property
    def steps(self) -> int:
        """The number of steps :math:`N`."""
        return len(self.rules)

    def rest(self, k: int) -> SetPlan:
        """The plan without its first ``k`` steps. When the ``loop`` has begun, the rest is
        one whole round, from where it stands."""
        if not 0 <= k <= self.steps:
            raise ValueError(f"k must lie between 0 and {self.steps}")
        j = self.loop
        if j is None or k <= j:
            return SetPlan(self.sets[k:], self.rules[k:], None if j is None else j - k)
        k = self.place(k)
        sets = (*self.sets[k:-1], *self.sets[j : k + 1])
        return SetPlan(sets, (*self.rules[k:], *self.rules[j:k]), 0)

    def place(self, k: int) -> int:
        """The number of the set in which the state is after ``k`` steps: ``k`` itself, unless the
        plan has a ``loop`` and is over."""
        if k < 0:
            raise ValueError("the number of steps must be >= 0")
        if self.loop is None or k < self.steps:
            return k
        return self.loop + (k - self.loop) % (self.steps - self.loop)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "set_plan",
            "sets": [S.to_dict() for S in self.sets],
            "rules": [r.to_dict() for r in self.rules],
            **({} if self.loop is None else {"loop": self.loop}),
        }


def _at(system, t: int):
    """The system of step ``t``: the same one at every step, unless it is a schedule."""
    return system.at(t) if isinstance(system, SystemSchedule) else system


def _changes(system) -> bool:
    return isinstance(system, SystemSchedule)


class _NoInput:
    """The rule of a system without inputs."""

    def answer(self, z, v=None) -> np.ndarray:
        return np.zeros((*np.shape(z)[:-1], 0))

    def bounds(self, z_lo, z_hi, v_lo, v_hi) -> tuple:
        return np.zeros((len(z_lo), 0)), np.zeros((len(z_lo), 0))

    def to_dict(self) -> dict:
        return {"type": "no_input"}


@dataclass(frozen=True, eq=False)
class PlanStep:
    """What a rule of :func:`register_plan_rule` has to prove: for every state in ``before`` and
    every disturbance, the input of ``rule`` is one that ``system`` has (condition ``"input"``),
    and the next state lies in ``after`` (condition ``"next"``). ``before`` lies in the state set;
    that is checked separately. ``tol``: allowance for rounding, relative to the right side of
    each row. ``repeated``: the step belongs to a plan that returns, so its rounding errors could
    grow in every round; a rule must then count its own rounding and use no allowance."""

    system: Any
    before: Any
    after: Any
    rule: Any
    tol: float = TOL
    repeated: bool = False


class StepResult(NamedTuple):
    """What a rule returns: a proven lower bound of the slack per condition, whether each condition
    holds up to the allowance for rounding, a sentence for the guarantee, and whether the rule is
    exact: then its "no" is final, and no other rule is tried."""

    slacks: dict
    proven: bool
    note: str = ""
    exact: bool = False


_RULES: dict[str, tuple] = {}


def register_plan_rule(name: str, applies: Callable, prove: Callable) -> str:
    """Add a rule to :func:`check_plan` (open list, tried in order of registration).
    ``applies(step)`` says whether it takes a :class:`PlanStep`; ``prove(step, **options)`` returns
    ``(slacks, proven, note, exact)`` (:class:`StepResult`), where a slack must be a proven
    lower bound. Returns ``name``."""
    if not name or name in _RULES:
        raise ValueError(f"a rule needs a new name, not {name!r}")
    _RULES[name] = (applies, prove)
    return name


def plan_rules() -> tuple:
    """The names of the registered rules, in the order they are tried."""
    return tuple(_RULES)


# ----------------------------------------------------------------------------- inclusion of sets


def _best_member(slack, size, T, tol: float) -> tuple:
    """``slack`` and ``size`` per row of all members of ``T`` together: ``(slack, holds)`` in the
    member that fits best (one member must contain the whole)."""
    best, at = (-math.inf, False), 0
    for M in _members(T):
        m = len(_rows_of(_by_rows(M))[1])
        s, z = slack[..., at : at + m], size[at : at + m]
        ok = bool(np.all(s >= -tol * np.where(np.isfinite(z), z, 0.0)))
        best = max(best, (float(np.min(s, initial=math.inf)), ok), key=lambda b: (b[1], b[0]))
        at += m
    return best


def _target_rows(T) -> tuple:
    """The rows of all members of ``T``, and the size of their numbers."""
    H, k, size = [], [], []
    for M in _members(T):
        a, b = _rows_of(_by_rows(M))
        H.append(a)
        k.append(b)
        # its own right side only: a far limit on the other side must not widen this one
        size.append(np.abs(b))
    return np.vstack(H), np.concatenate(k), np.concatenate(size)


def _tops(H, lo, hi) -> np.ndarray:
    """Per box (row of ``lo``, ``hi``) and row of ``H`` a bound of :math:`h^\\top z`: exact for the
    sides of a box, else with the rounding of the sum added."""
    top = hi @ np.maximum(H, 0).T + lo @ np.minimum(H, 0).T
    plain = (np.count_nonzero(H, axis=1) == 1) & np.all((H == 0) | (np.abs(H) == 1), axis=1)
    size = np.maximum(np.abs(lo), np.abs(hi)) @ np.abs(H).T
    return top + np.where(plain, 0.0, 4e-15 * (H.shape[1] + 4) * size)


def _inside(S, T, tol: float) -> tuple:
    """``(slack, holds)``: whether each member of ``S`` lies in one member of ``T``."""
    H, k, size = _target_rows(T)
    slack, holds = math.inf, True
    for M in _members(S):
        if any(M is N for N in _members(T)):  # its rows may be rounded, but it is the same set
            slack = min(slack, 0.0)
            continue
        P = _hrep(M)
        top = upper_bounds(H, P.H, P.k, P.H_eq, P.k_eq) if len(k) else np.zeros(0)
        s, ok = _best_member(k - top, size, T, tol)
        slack, holds = min(slack, s), holds and ok
    return slack, holds


def _is_empty(S) -> bool:
    P = _hrep(S)
    return proven_empty(P.H, P.k, P.H_eq, P.k_eq)


# --------------------------------------------------------------------------------- linear systems


def _linear_applies(step: PlanStep) -> bool:
    s = step.system
    return (
        isinstance(s, LinearSystem)
        and isinstance(step.rule, (AffineFeedback, _NoInput))
        and not isinstance(s.input_space, FiniteSet)
    )


def _linear_tops(step: PlanStep, S, D_next, D_input) -> tuple:
    """Proven bounds of rows of the next state and of the input over a convex set ``S``. The
    variables are (x, w, u, x+), so no product of matrices is rounded."""
    s, F = step.system, step.rule
    n, q, m = s.n_x, s.n_w, s.n_u
    x, w, u, nxt, N = np.cumsum([0, n, q, m, n])
    H, k, H_eq, k_eq = [], [], [], []
    for P, at in ((_hrep(S), x), (_w_rows(s), w)):
        if P is not None:
            H.append(_place(P.H, at, N))
            k.append(P.k)
            H_eq.append(_place(P.H_eq, at, N))
            k_eq.append(P.k_eq)
    one = np.eye(N)
    if m:
        H_eq.append(_place(F.K, x, N) - one[u : u + m])
        k_eq.append(-F.k0)
    H_eq.append(_place(s.A, x, N) + _place(s.E, w, N) + _place(s.B, u, N) - one[nxt : nxt + n])
    k_eq.append(-s.c)
    H, k = np.vstack(H), np.concatenate(k)
    H, k = H[np.isfinite(k)], k[np.isfinite(k)]
    D = np.vstack([_place(D_next, nxt, N), _place(D_input, u, N)])
    top = upper_bounds(D, H, k, np.vstack(H_eq), np.concatenate(k_eq))
    return top[: len(D_next)], top[len(D_next) :]


def _linear_rule(step: PlanStep) -> StepResult:
    H, k, size = _target_rows(step.after)
    m = step.system.n_u
    H_u, k_u = _rows_of(as_polytope(step.system.input_space)) if m else (np.zeros((0, 0)), k[:0])
    slacks, proven = {"next": math.inf, "input": math.inf}, True
    for S in _members(step.before):
        top, top_u = _linear_tops(step, S, H, H_u)
        nxt, ok = _best_member(k - top, size, step.after, step.tol)
        room = k_u - top_u
        slacks["next"] = min(slacks["next"], nxt)
        slacks["input"] = min(slacks["input"], float(np.min(room, initial=math.inf)))
        proven = proven and ok and bool(np.all(room >= -step.tol * np.abs(k_u)))
    # a union may be reached part by part after cutting, and other disturbance sets were enlarged
    W = getattr(step.system.disturbance, "support", None) if step.system.n_w else None
    exact = len(_members(step.after)) == 1 and isinstance(W, (type(None), Box, Polytope))
    note = "linear programs whose bounds are evaluated exactly"
    return StepResult(slacks, proven, note, exact)


# ------------------------------------------------------------------------------------------ boxes


def _boxes_apply(step: PlanStep) -> bool:
    return has(step.system, BoxDynamics) and (
        isinstance(step.rule, PieceInputs) or hasattr(step.rule, "bounds")
    )


def _outer_system(s):
    """``s`` with a box around its disturbances for certain (see ``CertificateProblem``)."""
    W = getattr(s.disturbance, "support", None) if isinstance(s, LinearSystem) else None
    if W is not None and s.n_w and not isinstance(W, Box):
        s = replace(s, disturbance=_hull(outward(W)))
    return s


def _pieces(step: PlanStep) -> tuple:
    """Rows ``(set number, lo, hi, u_lo, u_hi)`` that cover ``before``; the inputs are None when
    they follow from the box."""
    c, rows = step.rule, []
    hulls = [_hull(outward(S)) for S in _members(step.before)]
    if any(not np.all(np.isfinite(np.r_[h.lo, h.hi])) for h in hulls):
        raise ValueError("cutting into boxes needs bounded sets")
    if not isinstance(c, PieceInputs):
        return [(i, h.lo, h.hi) for i, h in enumerate(hulls)], None
    inputs = []
    for i, h in enumerate(hulls):
        if not _covered(h.lo, h.hi, c.lo, c.hi):
            raise PlanNotProven("the state boxes of the rule do not cover the set")
        lo, hi = np.maximum(c.lo, h.lo), np.minimum(c.hi, h.hi)
        for j in np.flatnonzero(np.all(lo <= hi, axis=1)):  # any of these may give the input
            rows.append((i, lo[j], hi[j]))
            inputs.append((c.u_lo[j], c.u_hi[j]))
    return rows, tuple(np.array(a) for a in zip(*inputs))


def _input_slack(U, u_lo, u_hi, tol: float) -> tuple:
    """Per row the slack of the input condition and whether it holds."""
    if isinstance(U, FiniteSet):
        ok = np.all(u_lo == u_hi, axis=1) & np.asarray(U.contains(u_lo), bool).reshape(-1)
        return np.where(ok, 0.0, -np.inf), ok
    if not u_lo.shape[1]:
        return np.full(len(u_lo), np.inf), np.ones(len(u_lo), bool)
    H, k = _rows_of(as_polytope(U))
    s = k - _tops(H, u_lo, u_hi)
    return np.min(s, axis=1, initial=np.inf), np.all(s >= -tol * np.abs(k), axis=1)


#: relative margin around computed successor boxes in plans that return
MARGIN = 1e-9


def _step_boxes(step: PlanStep, system, lo, hi, inputs) -> tuple:
    """``(n_lo, n_hi, u_lo, u_hi)``: boxes of successors and inputs of the state boxes. The rounding
    of a linear system and of an affine rule is added; that of other models is not known here, so
    their boxes get a margin of ``MARGIN`` of their size if the step is repeated for ever."""
    none, F = np.zeros((1, 0)), step.rule
    x = np.maximum(np.abs(lo), np.abs(hi))
    u_lo, u_hi = F.bounds(lo, hi, none, none) if inputs is None else inputs
    u_lo, u_hi = np.asarray(u_lo, float), np.asarray(u_hi, float)
    m = step.system.input_space.dim
    if u_lo.shape != (len(lo), m) or u_hi.shape != (len(lo), m):
        raise ValueError(f"the bounds of an input rule must have {m} columns")
    u = np.maximum(np.abs(u_lo), np.abs(u_hi))
    if isinstance(F, AffineFeedback) and np.any(F.K):
        u = np.maximum(u, x @ np.abs(F.K).T + np.abs(F.k0))
        more = 4e-15 * (x.shape[1] + 4) * u
        u_lo, u_hi = u_lo - more, u_hi + more
    n_lo, n_hi = (np.asarray(a, float) for a in system.successor_box(lo, hi, u_lo, u_hi))
    if isinstance(system, LinearSystem):
        size = x @ np.abs(system.A).T + u @ np.abs(system.B).T + np.abs(system.c)
        if system.n_w:
            size = size + np.maximum(*map(np.abs, system._w_box())) @ np.abs(system.E).T
        more = 4e-15 * (system.n_x + system.n_u + system.n_w + 4) * size
        n_lo, n_hi = n_lo - more, n_hi + more
    elif step.repeated:
        more = MARGIN * np.maximum(np.abs(n_lo), np.abs(n_hi))
        n_lo, n_hi = n_lo - more, n_hi + more
    return n_lo, n_hi, u_lo, u_hi


def _box_rule(step: PlanStep, max_boxes: int = 20_000) -> StepResult:
    """Cuts ``before`` until every box is proven, or ``max_boxes`` boxes were looked at."""
    system = _outer_system(step.system)
    rows, inputs = _pieces(step)
    which = np.array([r[0] for r in rows])
    lo, hi = (np.array([r[j] for r in rows], float) for j in (1, 2))
    parts = [_rows_of(_hrep(S)) for S in _members(step.before)]
    H, k, size = _target_rows(step.after)
    width, seen = np.max(hi - lo, axis=0), 0
    least = {"next": math.inf, "input": math.inf}
    proven = True

    def holds(lo, hi, inputs):
        """Per box the slacks of both conditions, and whether both hold."""
        n_lo, n_hi, u_lo, u_hi = _step_boxes(step, system, lo, hi, inputs)
        good = np.all(np.isfinite(n_lo) & np.isfinite(n_hi) & (n_lo <= n_hi), axis=1)
        a, b = (np.where(good[:, None], e, 0.0) for e in (n_lo, n_hi))
        room = k - _tops(H, a, b)
        fits = [_best_member(r, size, step.after, step.tol) for r in room]
        nxt = np.where(good, [f[0] for f in fits], -np.inf)
        s_u, ok_u = _input_slack(step.system.input_space, u_lo, u_hi, step.tol)
        return nxt, s_u, good & np.array([f[1] for f in fits]) & ok_u

    while len(lo):
        skip = np.zeros(len(lo), bool)
        for i, (a, b) in enumerate(parts):
            mine = which == i
            skip[mine] = _outside(a, b, lo[mine], hi[mine])
        lo, hi, which = lo[~skip], hi[~skip], which[~skip]
        if inputs is not None:
            inputs = tuple(u[~skip] for u in inputs)
        if not len(lo):
            break
        seen += len(lo)
        nxt, s_u, done = holds(lo, hi, inputs)
        stop = seen >= max_boxes or np.all(hi - lo <= 1e-9 * width)
        if not stop and not done.all():
            # a single state of the set that fails will fail in every smaller box around it
            mid = 0.5 * (lo + hi)
            real = np.zeros(len(mid), bool)
            for i, S in enumerate(_members(step.before)):
                real[which == i] = np.asarray(S.contains(mid[which == i])).reshape(-1)
            real &= ~done
            if real.any():
                own = None if inputs is None else tuple(u[real] for u in inputs)
                stop = not holds(mid[real], mid[real], own)[2].all()
        if stop:
            proven = proven and bool(np.all(done))
            done[:] = True  # out of budget: what is left counts as it stands
        if done.any():
            least["next"] = min(least["next"], float(np.min(nxt[done])))
            least["input"] = min(least["input"], float(np.min(s_u[done])))
        lo, hi, which = lo[~done], hi[~done], which[~done]
        if inputs is not None:
            inputs = tuple(np.vstack([u[~done]] * 2) for u in inputs)
        if len(lo):
            lo, hi = _halve(lo, hi, width)
            which = np.concatenate([which, which])
    counted = "counted" if isinstance(system, LinearSystem) else "not directed"
    if step.repeated and counted == "not directed":
        counted += f", but these boxes were made larger by {MARGIN:g} of their size"
    note = f"{seen} boxes, with the successor boxes of the model; rounding is {counted}"
    return StepResult(least, proven, note)


register_plan_rule("linear", _linear_applies, _linear_rule)
register_plan_rule("boxes", _boxes_apply, _box_rule)


def _next_box(step: PlanStep, k: int) -> Box:
    """A box around all next states, rounded outwards."""
    n = step.system.state_space.dim
    if _linear_applies(step):
        D = np.vstack([np.eye(n), -np.eye(n)])
        tops = [
            _linear_tops(step, S, D, np.zeros((0, step.system.n_u)))[0]
            for S in _members(step.before)
        ]
        top = np.max(tops, axis=0)
        lo, hi = -top[n:], top[:n]
    elif _boxes_apply(step):
        rows, inputs = _pieces(step)
        a, b = (np.array([r[j] for r in rows], float) for j in (1, 2))
        a, b = _step_boxes(step, _outer_system(step.system), a, b, inputs)[:2]
        lo, hi = np.min(a, axis=0), np.max(b, axis=0)
        more = 1e-14 * (1 + np.maximum(np.abs(lo), np.abs(hi)))
        lo, hi = lo - more, hi + more
    else:
        raise TypeError("computing the sets needs a system with successor_box")
    if not np.all(np.isfinite(np.r_[lo, hi])):
        raise PlanNotProven(f"the next states of step {k} are not bounded", k)
    return Box(lo, hi)


# --------------------------------------------------------------------------------- the safe end


@runtime_checkable
class PlanEnd(Protocol):
    """What can end a plan: a set with a controller that never leaves it."""

    def enter(self, S, system, safe=None) -> Guarantee:
        """The proof that every run of ``system`` from ``S`` is safe for ever; raises
        :class:`~ddma.core.CertificateNotProven` when there is none. ``S=None``: from every state
        of the set itself."""
        ...

    def contains(self, x) -> bool:
        """Whether the state ``x`` is in the set."""
        ...

    def answer(self, x) -> np.ndarray:
        """The input at ``x``."""
        ...

    # Optional, for a SystemSchedule: ``on(system)`` gives the end for the system of another step,
    # with the same set and perhaps another controller. Without it, ``enter`` is asked for every
    # system of the schedule, and the controller must be the same.


@dataclass(frozen=True, eq=False)
class SafeEnd:
    """The set :math:`\\{V \\le \\ell\\}` of a :class:`~ddma.core.Certificate` of one system, with
    the controller of the certificate, as the end of a plan (:class:`PlanEnd`). ``level``: default
    the level of the certificate. ``options``: for :func:`~ddma.core.check_certificate` when
    the inequality is proven again for another system (:meth:`on`), such as ``rule`` or
    ``max_boxes``."""

    certificate: Certificate
    level: float | None = None
    options: Mapping = field(default_factory=dict)

    @cached_property
    def _others(self) -> dict:
        return {}

    def on(self, system) -> SafeEnd:
        """The same set as the end for another system: the inequality of the certificate is proven
        again for ``system``, with the same controller. Assumptions and history of the function are
        kept. Raises
        :class:`~ddma.core.CertificateNotProven` when that fails. (``SomeInput`` looks for an input
        that fits the other system.) A proof is kept, a failure is not. The guarantee of a learned
        model is exchanged for the one of the other model; anything else that the certificate was
        given to rest on stays, also what it says about dates and confidence."""
        p = self.certificate.problem
        if p.system is system:
            return self
        kept = self._others.get(id(system))
        if kept is None or kept[0] is not system:  # a copy of this record brings ids of others
            c = SomeInput() if isinstance(p.controller, SomeInput) else p.controller
            known = self.certificate.evidence
            # the learned model of the old system says nothing about this one
            old = [g.to_dict() for g in _models(p.system)]
            rest = tuple(g for g in known.depends_on if g.to_dict() not in old)
            given = {"tol": p.tol, "evidence": replace(known, depends_on=rest), **self.options}
            try:
                found = check_certificate(system, p.V, p.decrease, c, **given)
            except (CertificateNotProven, TypeError, ValueError) as e:
                raise CertificateNotProven(f"the end is not proven for another step: {e}") from e
            # the system is kept too, so that its id stays its own
            self._others[id(system)] = (system, replace(self, certificate=found))
        return self._others[id(system)][1]

    def enter(self, S, system, safe=None) -> Guarantee:
        """The safety guarantee of the certificate for the first states ``S`` (None: all states of
        the set; :meth:`~ddma.core.Certificate.safety`)."""
        if self.certificate.problem.system is not system:
            raise ValueError("the certificate of the end is about another system record")
        if self.certificate.problem.controller is None:
            self._any_input()  # raises now rather than at the end of the plan
        proofs = []
        for M in _members(S):
            refused = None
            for T in (None,) if safe is None else _members(safe):
                try:
                    proofs.append(
                        self._only_rounding(self.certificate.safety(T, self.level, start=M))
                    )
                    break
                except CertificateNotProven as e:
                    refused = e
            else:
                raise refused
        if len(proofs) == 1:
            return proofs[0]
        return Guarantee(
            SpecificationSatisfied("safety"), sources=proofs[0].sources, results=(RESULT,),
            depends_on=tuple(proofs), time_scope=time_scope(system),
            note="one proof for each part of the set",
        )  # fmt: skip

    @cached_property
    def _size(self) -> float:
        """The largest finite coordinate or input in the set."""
        c, one = self.certificate, np.eye(self.certificate.problem.n)
        level = c.problem.numbers.level if self.level is None else float(self.level)
        top = c._largest_on(np.vstack([one, -one]), level)
        ends = [top]
        if np.all(np.isfinite(top)) and hasattr(c.problem.controller, "bounds"):
            none = np.zeros((1, 0))
            lo, hi = -top[None, len(one) :], top[None, : len(one)]
            ends += [np.ravel(u) for u in c.problem.controller.bounds(lo, hi, none, none)]
        ends = np.abs(np.concatenate(ends))
        return float(np.max(ends[np.isfinite(ends)], initial=0.0))

    def _only_rounding(self, g: Guarantee) -> Guarantee:
        """The allowance of a certificate grows with far limits, such as -1e9, and with the values
        of V. Here a miss must be small against the states and inputs of the set itself."""
        allowed = max(TOL, self.certificate.problem.tol) * self._size
        for a in g.assumptions:
            for name, miss in a.parameters.items() if a.name == "rounding" else ():
                if miss > allowed:
                    raise CertificateNotProven(
                        f"the end misses a condition ({name}) by {miss:.2g}, which is more than a "
                        "rounding error"
                    )
        return g

    def contains(self, x) -> bool:
        """Whether :math:`V(x) \\le \\ell`, up to a rounding error."""
        c, x = self.certificate, np.asarray(x, float).reshape(-1)
        level = c.problem.numbers.level if self.level is None else float(self.level)
        room = max(TOL, c.problem.tol) * (1 + abs(level) + float(np.max(np.abs(x), initial=0.0)))
        return bool(c.contains(x, level + room))

    def answer(self, x) -> np.ndarray:
        """The input of the certificate's controller; the middle of the input box when every input
        keeps the set."""
        p = self.certificate.problem
        if p.controller is not None:
            return np.asarray(p.controller.answer(np.asarray(x, float).reshape(-1)), float)
        return self._any_input()

    def _any_input(self) -> np.ndarray:
        U = self.certificate.problem.system.input_space
        if isinstance(U, FiniteSet):
            return np.array(U.points[0], float)
        if not U.dim:
            return np.zeros(0)
        u = 0.5 * (_hull(U).lo + _hull(U).hi)
        if not np.all(np.isfinite(u)) or not U.contains(u):
            raise TypeError("the certificate has no controller: give one that picks an input")
        return u

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "safe_end",
            "certificate": self.certificate.to_dict(),
            "level": self.level,
            **({"options": {k: repr(v) for k, v in self.options.items()}} if self.options else {}),
        }


def _as_end(end) -> PlanEnd | None:
    if isinstance(end, Certificate):
        return SafeEnd(end)
    if end is not None and not isinstance(end, PlanEnd):
        raise TypeError("end must be a Certificate, a SafeEnd or an object like it (PlanEnd)")
    return end


def _end_on(end: PlanEnd, system) -> PlanEnd:
    return end.on(system) if hasattr(end, "on") else end


def _enter(end: PlanEnd, S, system, safe, t: int | None) -> tuple:
    """The proofs that a run in ``S`` at step ``t`` is safe for ever with ``end``: the first one
    for ``S``. With a schedule, the set is kept by the system of every step from ``t`` on
    (``t=None``: only by the one that holds for ever). Returns ``(proofs, last)``, ``last``: the
    last date for which they hold (None without a schedule)."""
    if not _changes(system):
        return (end.enter(S, system, safe),), None
    t = system.end if t is None else t
    later = system.from_step(t)
    # a certificate is about {V <= level} inside the state set of its system, so one set is kept by
    # all these systems only if they have the same state set
    if any(not _same_set(s.state_space, later[0].state_space) for s in later):
        raise CertificateNotProven("the systems of the steps in the safe end have different states")
    proofs, last = [], system.last_date
    for s in reversed(later):
        g = _end_on(end, s).enter(None if proofs else S, s, safe)
        valid = g.valid_dates()
        for k in range(t, max(t, system.end) + 1) if valid is not None else ():
            if system.at(k) is s and not valid.contains(system.date(k)):
                raise CertificateNotProven(
                    f"the end holds {valid.describe()}, but step {k} starts at "
                    f"{system.date(k):.12g}"
                )
        if s is system.after and valid is not None:
            last = min(last, valid.last)
        proofs.append(g)
    return tuple(proofs), last


def _enter_or_return(end: PlanEnd | None, system, safe) -> tuple:
    """:func:`_enter` for a controller. Without an end its plans must return, and then the system
    must stay the same."""
    if end is not None:
        return _enter(end, None, system, safe, None)
    if _changes(system):
        raise ValueError(
            "a controller for a SystemSchedule needs a safe end: a plan that returns is proven "
            "only for a system that stays the same"
        )
    return (), None


def _same_set(S, T) -> bool:
    return S is T or (type(S) is type(T) and S.to_dict() == T.to_dict())


# --------------------------------------------------------------------------------- proven plans


@dataclass(frozen=True, eq=False)
class ProvenPlan:
    """A plan that :func:`check_plan` proved. ``slacks``: per step and per set the smallest slack
    of each condition; ``used``: the rule that proved each step; ``guarantee``: safe for ever when
    the plan has a safe end or a ``loop``, else for its :math:`N` steps, from every state of the
    first set. ``first_step``: with a :class:`~ddma.core.SystemSchedule`, the step at which the
    plan starts; the proof is about this start only."""

    plan: SetPlan
    system: Any
    safe: Any
    end: PlanEnd | None
    slacks: tuple
    used: tuple
    guarantee: Guarantee
    tol: float = TOL
    first_step: int = 0

    @property
    def steps(self) -> int:
        """The number of steps :math:`N` before the end."""
        return self.plan.steps

    def contains(self, x, k: int = 0, size: float = 0.0) -> bool:
        """Whether ``x`` is where the proof expects the state after ``k`` steps: in :math:`X_0`
        exactly, in :math:`X_k` or later in the set of the safe end up to a rounding error, or up
        to the ``tol`` of the check. ``size``: the largest number from which ``x`` was computed, by
        which a rounding error is measured."""
        x, place = np.asarray(x, float).reshape(-1), self.plan.place(k)
        if k == 0:
            return _holds(self.plan.sets[0], x)
        if k <= self.steps or self.plan.loop is not None:
            return _near(self.plan.sets[place], x, max(TOL, self.tol), float(size))
        return self.end is not None and bool(self._end_at(k).contains(x))

    def _end_at(self, k: int) -> PlanEnd:
        """The end for the system of the step after ``k`` steps of the plan."""
        s = self.system
        return _end_on(self.end, s.at(self.first_step + k)) if _changes(s) else self.end

    def answer(self, x, k: int = 0) -> np.ndarray:
        """The input at the state ``x`` after ``k`` steps."""
        x, k = np.asarray(x, float).reshape(-1), self.plan.place(k)
        if k < self.steps:
            return np.asarray(self.plan.rules[k].answer(x), float).reshape(-1)
        if self.end is None:
            raise NoSafePlan("the plan is over and has no safe end")
        return np.asarray(self._end_at(k).answer(x), float).reshape(-1)

    def to_dict(self) -> dict:
        """Plain-data form."""
        end = self.end
        return {
            "type": "proven_plan",
            "plan": self.plan.to_dict(),
            "end": end.to_dict() if hasattr(end, "to_dict") else None,
            "slacks": [dict(s) for s in self.slacks],
            "used": list(self.used),
            "guarantee": self.guarantee.to_dict(),
            **({"first_step": self.first_step} if _changes(self.system) else {}),
        }


def _models(system) -> tuple:
    """The guarantee of a learned model, or those of all models of a schedule."""
    if _changes(system):
        return _several_models(system.systems)
    for owner in (system, getattr(system, "model", None)):
        g = getattr(owner, "guarantee", None)
        if isinstance(g, Guarantee):
            return (g,)
    return ()


def _several_models(systems) -> tuple:
    return tuple({id(g): g for s in systems for g in _models(s)}.values())


def _check_system(system) -> None:
    if _changes(system):
        for s in system.systems:
            _check_system(s)
        return
    if not is_discrete_time(system):
        raise TypeError("a plan is about a system in discrete time")
    if getattr(system, "measurement_noise", None) is not None:
        raise ValueError("a plan is checked with the exact state, but the system has "
                         "measurement_noise")  # fmt: skip


def _rounding(miss: dict) -> tuple:
    if not miss:
        return ()
    what = ", ".join(f"{k} by {v:.1e}" for k, v in miss.items())
    return (
        Assumption(
            "rounding",
            f"conditions miss by a rounding error ({what}); it is not proven that this does no "
            "harm",
            parameters=miss,
            certified=False,
        ),
    )


def _model_rounding(system) -> tuple:
    """What a plan that returns asks of a model with successor boxes of its own."""
    if isinstance(system, LinearSystem):
        return ()
    return (
        Assumption(
            "model_rounding",
            f"the successor boxes of the model are wrong by less than {MARGIN:g} of their size; "
            "large numbers that cancel inside the model can break this",
            certified=False,
        ),
    )


def _rounded_sets(sets) -> tuple:
    if all(has_rows(M) for S in sets if S is not None for M in _members(S)):
        return ()
    return (
        Assumption(
            "rounded_set",
            "a zonotope in which the runs must stay was turned into a polytope with rounded rows; "
            "the statement is about this polytope",
            certified=False,
        ),
    )


def check_plan(
    system, plan: SetPlan, safe=None, end=None, *, rule: str | None = None, tol: float = TOL,
    first_step: int = 0, **options,
) -> ProvenPlan:  # fmt: skip
    """Prove a :class:`SetPlan` and return the :class:`ProvenPlan`; raise :class:`PlanNotProven`
    otherwise.

    For every :math:`k`: :math:`X_k` lies in the state set of ``system`` and in ``safe`` (a box, a
    polytope, or a union of them; None: only the state set); from every state of :math:`X_k`, for
    every disturbance, the rule gives an input that the system has and the next state lies in
    :math:`X_{k+1}`. ``end``: a :class:`~ddma.core.Certificate` of the same system, or a
    :class:`PlanEnd`: :math:`X_N` lies in its set. With an end the plan is safe for ever, without
    one for :math:`N` steps. A plan with a ``loop`` brings its own end, and ``end``
    is not used: :math:`X_N` lies in the set to which the plan returns, so it is safe for ever
    (R-0394). Its steps get no allowance for rounding, which every round could make larger: leave
    some room. In a union, each part must go into *one* part of the next union.

    ``rule``: a name of :func:`plan_rules`; default every rule that applies, until one succeeds or
    an exact one refuses. ``tol``: a condition may miss by ``tol`` times its right side (a limit at
    0 has no allowance), and the guarantee then says so with an assumption that is not certified. A
    library that leaves a little room, say 1e-6, avoids this. ``options`` go to the
    rule (``max_boxes`` for ``"boxes"``).

    ``system`` can be a :class:`~ddma.core.SystemSchedule`, and the plan then starts at its step
    ``first_step``: step :math:`k` is checked with the system of step ``first_step`` :math:`+ k`.
    The set of the ``end`` must be kept by the system of every step from :math:`X_N` on, so the
    schedule must say what holds for ever (``after``). The guarantee names the dates of the steps
    for which it holds (R-0382)."""
    _check_system(system)
    if rule is not None and rule not in _RULES:
        raise KeyError(f"unknown rule {rule!r}; known: {plan_rules()}")
    if not tol >= 0:
        raise ValueError("tol must be >= 0")
    end = _as_end(end) if plan.loop is None else None
    changing, N = _changes(system), plan.steps
    if changing and plan.loop is not None:
        raise ValueError(
            "a plan that returns repeats its rules for ever, which is proven only for a system "
            "that stays the same: with a SystemSchedule give a safe end in place of the loop"
        )
    if changing:
        if int(first_step) != first_step:
            raise ValueError("first_step must be a whole number")
        first_step = int(first_step)
        systems = [system.at(first_step + k) for k in range(N)]
        try:
            systems.append(system.at(first_step + N))
        except ValueError:  # without an end, the last set may lie after everything that is known
            if end is not None or not N:
                raise
            systems.append(systems[-1])
    else:
        systems = [system] * (N + 1)
    n = systems[0].state_space.dim
    if plan.sets[0].dim != n:
        raise ValueError(f"the plan has {plan.sets[0].dim} coordinates, the state {n}")
    slacks, miss = [], {}

    def note_miss(k, found):
        for name, v in found.items():
            if v < 0:
                miss[f"{name} {k}"] = -v

    for k, S in enumerate(plan.sets):
        if any(_is_empty(M) for M in _members(S)):
            raise PlanNotProven(f"the set {k} of the plan has an empty part", k)
        found = {}
        for name, T in (("states", systems[k].state_space), ("safe", safe)):
            if T is None:
                continue
            found[name], ok = _inside(S, T, tol)
            if not ok:
                what = "the state set" if name == "states" else "the safe set"
                raise PlanNotProven(
                    f"the set {k} of the plan is not proven to lie in {what} "
                    f"(slack {found[name]:.3g})", k, found,
                )  # fmt: skip
        slacks.append(found)
        note_miss(k, found)
    for k, r in enumerate(plan.rules):
        _check_rule(systems[k], plan.sets[k], r, k)
    used, notes = [], []
    for k, r in enumerate(plan.rules):
        # what is repeated for ever may miss nothing: each round could make the miss larger
        back = plan.loop is not None
        step = PlanStep(systems[k], plan.sets[k], plan.sets[k + 1], r, 0.0 if back else tol, back)
        name, result = _prove_step(step, k, rule, options)
        slacks[k].update(result.slacks)
        note_miss(k, result.slacks)
        used.append(name)
        notes.append(result.note)
    used_systems = tuple({id(s): s for s in systems[: max(N, 1)]}.values())
    depends = _several_models(used_systems)
    until = None
    if plan.loop is not None:
        slack, ok = _inside(plan.sets[-1], plan.sets[plan.loop], 0.0)
        if not ok:
            raise PlanNotProven(
                f"the last set is not proven to lie in the set {plan.loop}, to which the plan "
                f"returns (slack {slack:.3g})", plan.steps, {"loop": slack},
            )  # fmt: skip
        slacks[-1]["loop"] = slack
        claim = SpecificationSatisfied("safety")
    elif end is None:
        if changing:
            until = system.date(first_step + max(N, 1) - 1)
        claim = SatisfiedForSteps("safety", plan.steps)
    else:
        try:
            last, until = _enter(end, plan.sets[-1], system, safe, first_step + N)
        except CertificateNotProven as e:
            raise PlanNotProven(f"the last set is not proven to be a safe end: {e}") from e
        claim, depends = SpecificationSatisfied("safety"), (*depends, *last)
    known = dict.fromkeys(f"rule {a!r}: {b}" for a, b in zip(used, notes))
    if plan.loop is not None:
        known[f"after the last step the rules {plan.loop} to {plan.steps - 1} are repeated"] = None
    guarantee = Guarantee(
        claim,
        assumptions=_schedule_assumption(system) + _rounding(miss)
        + (_model_rounding(system) if plan.loop is not None else ())
        + _rounded_sets([
            *plan.sets[plan.loop != 0 :], safe,
            *(S for s in systems for S in (s.state_space, s.input_space)),
        ]),
        depends_on=depends,
        time_scope=time_scope(systems[0]),
        note="; ".join([
            f"from every state of the first set of a plan of {plan.steps} steps, "
            "with the state measured exactly", *known,
        ]),
        **_basis(system, first_step, until, plan.loop is not None),
    )  # fmt: skip
    return ProvenPlan(
        plan, system, safe, end, tuple(slacks), tuple(used), guarantee, tol,
        first_step if changing else 0,
    )  # fmt: skip


def _basis(system, t: int, until: float | None, loop: bool = False) -> dict:
    """Sources and results of a guarantee, and with a schedule its dates: from step ``t`` until the
    date ``until``. ``loop``: plans that return are used."""
    if not _changes(system):
        return {"sources": _SOURCES, "results": (RESULT, LOOP) if loop else (RESULT,)}
    return {
        "sources": _SOURCES + _CHANGING_SOURCES,
        "results": (RESULT, CHANGING),
        "dates": ValidDates(system.date(t), until),
        "own_dates": True,
    }


def _schedule_assumption(system) -> tuple:
    """What a schedule asks of the real system."""
    if not _changes(system):
        return ()
    return (
        Assumption(
            "schedule",
            "at every step the real system makes only moves that the system given for this step "
            "can make (announced disturbances are kept, limits on the change hold)",
        ),
    )


def _check_rule(system, S, r, k: int) -> None:
    """The input rule fits the system and gives an input."""
    n, m = system.state_space.dim, system.input_space.dim
    fits = True
    if isinstance(r, AffineFeedback):
        fits = r.K.shape == (m, n) and not r.L.shape[1]
    elif isinstance(r, PieceInputs):
        fits = r.lo.shape[1] == n and r.u_lo.shape[1] == m
    if fits:
        hull = _hull(_members(S)[0])
        x = np.clip(np.zeros(n), hull.lo, hull.hi)
        u = np.asarray(r.answer(x), float)
        fits = u.shape == (m,) and bool(np.all(np.isfinite(u)))
    if not fits:
        raise ValueError(f"rule {k} of the plan must give {m} inputs from {n} states")


def _prove_step(step: PlanStep, k: int, rule: str | None, options: dict) -> tuple:
    able = [n for n in _RULES if rule in (None, n) and _RULES[n][0](step)]
    if not able:
        raise TypeError(
            f"no rule takes step {k}: 'linear' needs a linear system and an affine input rule, "
            "'boxes' a system with successor_box and an input rule with bounds"
        )
    worst = None
    for name in able:
        given = options if name == "boxes" or rule is not None else {}
        try:
            result = StepResult(*_RULES[name][1](step, **given))
        except PlanNotProven as e:
            worst = worst or PlanNotProven(f"step {k}: {e}", k)
            continue
        except (ValueError, RuntimeError) as e:  # the rule cannot do it, or its solver gave up
            worst = worst or PlanNotProven(f"step {k}: the rule {name!r} stopped: {e}", k)
            continue
        if result.proven:
            return name, result
        what = ", ".join(f"{c} (slack {v:.3g})" for c, v in result.slacks.items() if v < 0)
        worst = worst or PlanNotProven(f"step {k} is not proven: {what}", k, result.slacks)
        if result.exact:
            break
    raise worst


# ------------------------------------------------------------------------------ planning again


@dataclass(frozen=True, eq=False)
class PlanningStep:
    """One step of a :class:`PlanningController`. ``input``: what to apply. ``source``: ``"new"``
    (first input of a new plan), ``"old"`` (the rest of the last proven plan) or ``"end"`` (the
    controller of the safe end). ``k``: how many steps ago the plan that is followed was made.
    ``why``: why there is no new plan (empty for a new one). ``unexpected``: the state lies outside
    the set where the last plan expected it. A correct model excludes this, so the model or the
    limit of the disturbance is wrong; the guarantees of all plans rest on them."""

    input: np.ndarray
    source: str
    k: int
    plan: ProvenPlan
    why: str = ""
    unexpected: bool = False


class PlanningController:
    """Plan again at every step, and never act without a proof.

    ``planner``: a function that takes the state and returns a :class:`SetPlan` whose first set
    contains it, or None. It may use any library. An exception it raises counts as "no plan". Every
    plan is checked (:func:`check_plan`) before it is used. If there is no new proven plan, the
    controller follows the rest of the old one, then the safe ``end``. So if a proven plan exists at
    the first step, every run is safe for ever, whatever the planner does later (R-0346, item 4).
    ``end=None``: the planner must return plans with a ``loop``, which bring their own end; this
    needs a system that stays the same.
    When its guarantee has a last date (models that hold for a period), it is safe until then.

    The state must be measured exactly. The planner must return in time: give the library a time
    limit. If it has a method ``applied(u)``, it is told each input that is really used, and
    ``reset()`` is passed on to it. Call :meth:`act` (or :meth:`step`) once per step of the
    system and apply its input; :meth:`reset` starts a new run. ``options`` go to
    :func:`check_plan`.

    ``system`` can be a :class:`~ddma.core.SystemSchedule`. The controller then counts the steps of
    the run from ``first_step`` on, and the planner is called with the state and the number of the
    step: ``planner(x, t)``. Every call of :meth:`step` counts as one step of the system, also one
    that raises :class:`NoSafePlan`; ``step_number`` can be set when calls were left out. The end
    must be safe with the system that holds for ever. When new
    measurements give a sharper schedule, :meth:`update` takes it, also in the middle of a run."""

    def __init__(
        self, system, planner: Callable, end=None, safe=None, *, tol: float = TOL,
        first_step: int = 0, **options,
    ):  # fmt: skip
        _check_system(system)
        self.system, self.planner, self.safe, self.tol = system, planner, safe, tol
        self.end = _as_end(end)
        self._end_proof, self._until = _enter_or_return(self.end, system, safe)
        self.options = options
        self.first_step = first_step
        self.reset()

    def reset(self, first_step: int | None = None) -> None:
        """Start a new run: forget the old plan and go back to the first step (``first_step``, by
        default the last one given). After :meth:`update` the schedule may start later;
        then give a step that it knows."""
        t = self.first_step if first_step is None else first_step
        if int(t) != t:
            raise ValueError("first_step must be a whole number")
        if _changes(self.system):
            self.system.at(int(t))
        self.step_number = self.first_step = int(t)
        self._plan: ProvenPlan | None = None
        self._k = 0
        self._size = 0.0
        self._tell("reset")

    def _tell(self, name: str, *args) -> None:
        """Call this method of the planner if it has one. Its errors do no harm."""
        try:
            tell = getattr(self.planner, name, None)
            if callable(tell):
                tell(*args)
        except Exception as e:  # noqa: BLE001
            # where warnings count as errors: the input of this step must still come out
            with contextlib.suppress(Warning):
                warnings.warn(f"{name}() of the planner failed: {e}", stacklevel=3)

    def update(self, system, end=None, *, keep_plan: bool = True) -> None:
        """Use another description of the same real system from now on, for example a schedule
        with models from newer measurements. The steps keep their numbers. ``end``: a new safe end
        (None: the present one, proven again for ``system``).

        The old plan stays in use until there is a new one. That is right when the old description
        is still true and the new one only says more: the old plan is still proven, from the old
        description. If the old one turned out to be **wrong** (the online check raised an alarm),
        its plans have lost their proof: give ``keep_plan=False``. The next step then needs a new
        plan. When the end is not proven for ``system``, this raises
        :class:`~ddma.core.CertificateNotProven` and nothing changes."""
        _check_system(system)
        end = self.end if end is None else _as_end(end)
        if isinstance(end, SafeEnd) and not _changes(system):
            end = end.on(system)
        proof, until = _enter_or_return(end, system, self.safe)
        if _changes(system):
            system.at(self.step_number)
        self.system, self.end = system, end
        self._end_proof, self._until = proof, until
        if not keep_plan:
            self._plan, self._k, self._size = None, 0, 0.0

    def propose(self, x, step: int | None = None) -> tuple:
        """``(plan, why)``: a new proven plan from ``x``, or None and the reason. Does not change
        the controller. ``step``: the number of the step (default: the present one), which matters
        only with a schedule."""
        t = self.step_number if step is None else int(step)
        x = np.array(x, float).reshape(-1)
        if not np.all(np.isfinite(x)):
            return None, "the state is not a finite vector"
        # Whatever goes wrong with a proposal, the old plan is still proven: so it is no error here,
        # and the reason is kept.
        try:
            changing = _changes(self.system)
            plan = self.planner(x.copy(), t) if changing else self.planner(x.copy())
        except Exception as e:  # noqa: BLE001
            return None, f"the planner failed: {type(e).__name__}: {e}"
        if plan is None:
            return None, "the planner found no plan"
        if not isinstance(plan, SetPlan):
            return None, f"the planner returned a {type(plan).__name__}, not a SetPlan"
        if self.end is None and plan.loop is None:
            return None, "the plan has no safe end: it needs a loop, or the controller an end"
        try:
            if plan.sets[0].dim != x.size or not _holds(plan.sets[0], x):
                return None, "the first set of the plan does not contain the state"
            proven = check_plan(
                self.system, plan, self.safe, self.end, tol=self.tol, first_step=t, **self.options
            )
            proven.answer(x)
            if proven.guarantee.conditional() and not self.guarantee.conditional():
                return None, "the plan rests on an assumption about rounding, and tol is 0"
        except PlanNotProven as e:
            return None, f"the plan was not proven: {e}"
        except Exception as e:  # noqa: BLE001
            return None, f"the plan could not be checked: {type(e).__name__}: {e}"
        return proven, ""

    def step(self, x) -> PlanningStep:
        """The input for the state ``x``, with where it comes from. Raises :class:`NoSafePlan` when
        there is neither a new proven plan nor an old one that covers ``x`` and still holds at the
        date of this step."""
        x = np.array(x, float).reshape(-1)
        finite = bool(np.all(np.isfinite(x)))
        if self._plan is not None and self._place() < 0:  # step_number was set back
            self._plan = None
        k = 0 if self._plan is None else self._place()
        over = self._plan is not None and self._over()
        inside = self._plan is not None and not over and finite
        covered = inside and self._plan.contains(x, k, self._size)
        unexpected = self._plan is not None and not over and not covered
        new, why = self.propose(x)
        if new is not None:
            self._plan, k = new, 0
        elif not covered:
            first = "there is no old plan" if self._plan is None else (
                f"the old plan is proven {self._plan.guarantee.valid_dates().describe()} only"
            ) if over else (
                "the state is outside the set where the old plan expected it, so the model or the "
                "limit of the disturbance is wrong, or an input of the plan was not used"
            )  # fmt: skip
            self.step_number += 1
            if over:
                self._plan = None  # its proof has ended, whatever the clock says later
            raise NoSafePlan(f"{why}; {first}")
        plan = self._plan
        old = k < plan.steps or plan.plan.loop is not None
        source = "new" if new is not None else "old" if old else "end"
        out = PlanningStep(plan.answer(x, k), source, k, plan, why, unexpected)
        self._k = k + 1
        self.step_number += 1
        self._size = float(np.max(np.abs(np.r_[x, out.input])))
        self._tell("applied", out.input.copy())
        return out

    def _place(self) -> int:
        """The step of the old plan that is due now. The sets of a plan for one fixed system hold
        at any time, so there only the steps that were made count."""
        p = self._plan
        return self.step_number - p.first_step if _changes(p.system) else self._k

    def _over(self) -> bool:
        """Whether the dates for which the old plan is proven have passed (without a schedule there
        is no clock)."""
        s = self._plan.system if _changes(self._plan.system) else self.system
        if not _changes(s):
            return False
        valid = self._plan.guarantee.valid_dates()
        return valid is not None and not valid.contains(s.date(self.step_number))

    def act(self, x) -> np.ndarray:
        """The input for the state ``x`` (:meth:`step`)."""
        return self.step(x).input

    @property
    def starts(self) -> PlanExists:
        """The states from which a proven plan is found; with a schedule, from the present step
        on."""
        return PlanExists(self, self.step_number)

    @property
    def guarantee(self) -> Guarantee:
        """Safe for ever from every state of :attr:`starts`. A plan that was found has its own
        guarantee, which says whether rounding was needed. With a schedule: from the present step
        on, for the dates it names."""
        return self._guarantee_from(self.step_number)

    def _guarantee_from(self, t: int) -> Guarantee:
        s = self.system
        systems = s.systems if _changes(s) else (s,)
        allowed = _rounding({"any condition of a plan": self.tol}) if self.tol else ()
        if self.end is None:
            allowed += _model_rounding(s)
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=_schedule_assumption(s)
            + allowed
            + _rounded_sets([
                *(S for a in systems for S in (a.state_space, a.input_space)), self.safe,
            ]),
            depends_on=(*_models(s), *self._end_proof),
            time_scope=time_scope(systems[0]),
            note="from every state for which a plan is found and proven; the state is measured "
            "exactly; if planning fails later, the rest of the old plan is used, and then the "
            "safe end or the part of the plan that returns",
            **_basis(s, t, self._until, loop=not _changes(s)),
        )  # fmt: skip


@dataclass(frozen=True, eq=False)
class PlanExists:
    """The set of states from which a :class:`PlanningController` finds a plan and proves it. It is
    known only by asking: each question runs the planner once. "Yes" is a proof
    (:meth:`plan_from`). "No" only says that no plan was found: the state may still be safe.
    ``step``: the step at which the runs start; with a :class:`~ddma.core.SystemSchedule` the set
    is another one at each step (R-0382)."""

    controller: PlanningController
    step: int = 0

    @property
    def dim(self) -> int:
        """Number of coordinates."""
        s = self.controller.system
        return (s.systems[0] if _changes(s) else s).state_space.dim

    def plan_from(self, x) -> ProvenPlan | None:
        """The proven plan from ``x``, or None."""
        return self.controller.propose(x, self.step)[0]

    def contains(self, x):
        """Whether a plan from ``x`` is found and proven (one point, or a boolean per row)."""
        a = np.asarray(x, float)
        if self.dim == 1 and a.ndim == 1 and a.size != 1:
            a = a.reshape(-1, 1)
        rows = np.atleast_2d(a)
        if rows.ndim != 2 or rows.shape[1] != self.dim:
            raise ValueError(f"points must have {self.dim} coordinates, got shape {np.shape(x)}")
        out = np.array([self.plan_from(r) is not None for r in rows], bool)
        return bool(out[0]) if a.ndim <= 1 else out

    @property
    def guarantee(self) -> Guarantee:
        """The guarantee of the controller, which is about these states."""
        return self.controller._guarantee_from(self.step)

    def to_dict(self) -> dict:
        """Plain-data form. The set has no list of states."""
        return {"type": "plan_exists", "dim": self.dim, "guarantee": self.guarantee.to_dict()}
