"""Random modes for every method that makes a finite model of a random system (theory pages
``R-0284``, ``R-0285``).

The state is :math:`(z, x)` with a mode :math:`z \\in \\{0, \\dots, M - 1\\}` and a continuous part
:math:`x`. The controller sees both and picks a switching action :math:`b` and an input :math:`u`.
Then the next mode is drawn, and the next continuous part from a law that may depend on it:

.. math:: z^+ \\sim t(\\cdot \\mid z, x, b, u), \\qquad
          x^+ \\sim \\kappa_z(\\cdot \\mid x, u, w) \\ \\text{ or, with a reset, } \\
          \\kappa_{z z^+}(\\cdot \\mid x, u, w).

This is the discrete-time stochastic hybrid system of `abate2008probabilistic`, Def. 1 (chances,
flow and reset), with one dimension for all modes, and with a worst-case disturbance :math:`w`
beside the noise. A motor that fails, a fan that fails more often when it is hot, a tank that is
refilled at a random time are examples.

**One recipe for all methods.** A method abstracts each mode as a system of its own, and
:func:`random_mode_abstraction` puts the results together::

    model = random_mode_abstraction(system, lambda mode: interval_abstraction(mode, X, U))

- :class:`JumpSystem` is the system record, :class:`ModeChances` the chances of the next mode when
  they depend on :math:`x` or :math:`u`;
- :class:`ModeTransitions` is the combined finite model for numbered inputs,
  :class:`ModeVectorTransitions` the one for input vectors;
- :class:`ModeAndCell` relates :math:`(z, x)` to the pair of the mode and the cell.

The chances are bounded over each cell, as the intervals of `dinnocenzo2008approximate` are, but
they are not multiplied with the landing probabilities.

**Limits.** The model has :math:`M` times as many states as that of one mode. All modes have the
same dimension and the same cells, and with input vectors the same box of inputs."""

from __future__ import annotations

import copy
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any

import numpy as np

from ..geometry.constrained_zonotope import ConstrainedZonotope
from ..geometry.polytope import Polytope
from ..geometry.products import ProductSet
from ..geometry.sets import Box, FiniteSet, IndexSet, UnionSet
from ..geometry.zonotope import Zonotope
from ..goal.labels import box_tests
from ..goal.unlimited import product_above
from ..guarantee.abstractions import Abstraction, Method
from ..guarantee.guarantees import Assumption, Citation, Guarantee, RelationHolds
from ..relation.probability_errors import total_variation_bound
from ..relation.relations import CellInputs, Equal, Precision, Relation, SameInput
from ..system.modes import Modes
from ..system.stochastic import StochasticDynamics
from ..system.systems import _SignatureMixin, with_output
from .finite import ExplicitTransitions
from .finite_stochastic import (
    SUM_TOLERANCE,
    BestInput,
    IntervalTransitions,
    MarkovTransitions,
    ShiftedTransitions,
    StochasticModel,
    StochasticTransitions,
    _extreme_weights,
    _highest_excess,
    _rows_of,
    _weight_table,
)
from .input_vectors import _CHUNK, _Pieces, lowest_mean, search_pieces
from .random_abstraction import (
    APPROXIMATE,
    KIND,
    CellOrOutside,
    FiniteStochasticSystem,
    _inside_box,
    _is_model_of,
    next_state_law,
)

__all__ = [
    "JumpInputs",
    "JumpSystem",
    "ModeAndCell",
    "ModeChances",
    "ModeTransitions",
    "ModeVectorTransitions",
    "random_mode_abstraction",
]

_DTSHS = "abate2008probabilistic"
_RESULT = "R-0284"
_CHAIN = "R-0285"
#: most modes for which the corners of an uncertain set of chances are listed
_MAX_LISTED = 6
_ROUNDING = 1e-12
#: relative error of the entries of :func:`_exact_corners`
_CORNER_ERROR = 2.0**-44


# ------------------------------------------------------------------ what is known about sets
def _numbers_set(n: int) -> FiniteSet:
    return FiniteSet(np.arange(n, dtype=float)[:, None])


def _equal_sets(a, b) -> bool:
    """True only when the sets are known to be equal: the same object, or the same data for the
    kinds of sets whose plain form holds everything that decides membership."""
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if type(a) in (ProductSet, UnionSet):
        a, b = (s.factors if type(s) is ProductSet else s.members for s in (a, b))
        return len(a) == len(b) and all(map(_equal_sets, a, b))
    if type(a) in (Box, FiniteSet, Polytope, Zonotope, ConstrainedZonotope):
        return bool(a.to_dict() == b.to_dict())
    return False


def _boxes_inside(S, lo, hi) -> np.ndarray:
    """Per box: True only when ``S`` is known to hold it. As :func:`ddma.core.box_tests`, also for
    products."""
    if type(S) is ProductSet and S.flat:
        if S.dim != lo.shape[1]:
            raise ValueError("the set has another dimension")
        parts = zip(S.factors, S.slices)
        return np.all([_boxes_inside(f, lo[:, at], hi[:, at]) for f, at in parts], axis=0)
    if type(S) is UnionSet:
        return np.any([_boxes_inside(m, lo, hi) for m in S.members], axis=0)
    if type(S) not in (Box, FiniteSet, Polytope, Zonotope, ConstrainedZonotope):
        raise TypeError("not known for this kind of set")
    return box_tests(S, lo, hi)[0]


def _sure_hull(U) -> tuple[np.ndarray, np.ndarray]:
    """Corners of a box that surely contains ``U``. Not offered for a polytope."""
    if type(U) is ProductSet and U.flat:
        parts = [_sure_hull(f) for f in U.factors]
        return tuple(np.concatenate(side) for side in zip(*parts))
    if type(U) is UnionSet:
        lo, hi = zip(*(_sure_hull(m) for m in U.members))
        return np.min(lo, axis=0), np.max(hi, axis=0)
    if type(U) not in (Box, FiniteSet, Zonotope, ConstrainedZonotope):
        raise TypeError("not known for this kind of set")
    box = U.box_hull()
    return box.lo, box.hi


def _surely_holds(S, b: int, U) -> bool:
    """True only when the set ``S`` is known to hold :math:`(b, u)` for every :math:`u` in ``U``."""
    front = np.array([[float(b)]])
    try:
        if type(S) is ProductSet and len(S.factors) == 2 and _equal_sets(S.factors[1], U):
            return bool(_boxes_inside(S.factors[0], front, front)[0])
        if type(U) is FiniteSet:
            lo = hi = U.points
        else:
            lo, hi = (side[None] for side in _sure_hull(U))
        front = np.repeat(front, len(lo), axis=0)
        return bool(np.all(_boxes_inside(S, np.hstack([front, lo]), np.hstack([front, hi]))))
    except (AttributeError, ImportError, RuntimeError, TypeError, ValueError):
        return False


def _any_jump(n: int) -> IntervalTransitions:
    """One switching action per mode, after which every mode may follow."""
    return IntervalTransitions.from_dense(np.zeros((n, 1, n)), np.ones((n, 1, n)))


@dataclass(frozen=True, eq=False)
class ModeChances:
    """Chances of the next mode that depend on the continuous state, and on the input if wanted:
    the discrete transition kernel :math:`t(z' \\mid z, x, b, u)` of `abate2008probabilistic`,
    Def. 1.

    - ``n_modes``: :math:`M`;
    - ``probability``: ``(z, b, x, u) -> (k, M)``, the chances on ``k`` rows of states and inputs,
      for a mode number :math:`z` and an action number :math:`b`. None when only bounds are known;
      the system can then not be simulated;
    - ``bounds``: ``(z, b, x_lo, x_hi, u_lo, u_hi) -> (lo, hi)``, two arrays (k, M) that hold for
      all states and inputs of ``k`` boxes;
    - ``monotone``: instead of ``bounds``: the chance of each next mode is monotone in every
      coordinate of :math:`x` (and of :math:`u`), rising or falling. Its extremes over a box then
      lie at corners. The caller promises this, ddma does not check it;
    - ``uses_input``: whether the chances depend on :math:`u`;
    - ``n_inputs``: the number of switching actions; ``enabled`` (M, n_inputs): which of them each
      mode has (default: all).

    A fan whose chance of failing rises with the temperature, from 1 % at 20 to 6 % at 30 degrees,
    and which is repaired with chance 0.3::

        def chances(z, b, x, u):
            fails = np.clip(0.01 + 0.005 * (x[:, 0] - 20), 0, 1)
            p = fails if z == 0 else np.full(len(x), 0.7)
            return np.column_stack([1 - p, p])

        ModeChances(2, chances, monotone=True)
    """

    n_modes: int
    probability: Callable | None = None
    bounds: Callable | None = None
    monotone: bool = False
    uses_input: bool = False
    n_inputs: int = 1
    enabled: Any = None

    def __post_init__(self):
        M, B = int(self.n_modes), int(self.n_inputs)
        if M < 1 or B < 1:
            raise ValueError("n_modes and n_inputs must be at least 1")
        if self.probability is None and self.bounds is None:
            raise ValueError("give probability, bounds, or both")
        if self.monotone and self.bounds is not None:
            raise ValueError("give bounds or monotone=True, not both")
        on = np.ones((M, B), bool) if self.enabled is None else np.array(self.enabled)
        if on.shape != (M, B) or on.dtype != bool or not on.any(axis=1).all():
            raise ValueError(f"enabled must hold ({M}, {B}) booleans, one True in every row")
        on.setflags(write=False)
        for name, value in (("n_modes", M), ("n_inputs", B), ("enabled", on)):
            object.__setattr__(self, name, value)

    @property
    def n_states(self) -> int:
        """:math:`M`, as for a finite model of the modes."""
        return self.n_modes

    @property
    def enabled_mask(self) -> np.ndarray:
        """(M, n_inputs) bool."""
        return self.enabled

    @property
    def has_bounds(self) -> bool:
        """Whether the chances are bounded over a cell."""
        return self.monotone or self.bounds is not None

    def at(self, z: int, b: int, x, u) -> np.ndarray:
        """The chances (k, M) at the rows of ``x`` and ``u``."""
        if self.probability is None:
            raise TypeError("only bounds of the chances are known: give probability")
        x, u = np.atleast_2d(np.asarray(x, float)), np.atleast_2d(np.asarray(u, float))
        p = np.asarray(self.probability(int(z), int(b), x, u), float)
        if p.shape != (len(x), self.n_modes):
            raise ValueError(f"probability must return the shape ({len(x)}, {self.n_modes})")
        s = p.sum(axis=1, keepdims=True)
        if not (np.all(p >= 0) and np.all(np.abs(s - 1) <= 1e-9)):  # a NaN fails
            raise ValueError("the chances of the next mode must be >= 0 and sum to 1")
        return p / s

    def over(self, z: int, b: int, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Bounds ``(lo, hi)`` (k, M) of the chances over rows of boxes."""
        boxes = [np.atleast_2d(np.asarray(v, float)) for v in (x_lo, x_hi, u_lo, u_hi)]
        k = len(boxes[0])
        if self.bounds is not None:
            lo, hi = (np.asarray(v, float) for v in self.bounds(int(z), int(b), *boxes))
            if lo.shape != (k, self.n_modes) or hi.shape != lo.shape:
                raise ValueError(f"bounds must return two arrays of shape ({k}, {self.n_modes})")
        elif self.monotone:
            n, m = boxes[0].shape[1], boxes[2].shape[1] if self.uses_input else 0
            if n + m > 12:
                raise ValueError("too many coordinates to look at all corners: give bounds")
            lo, hi = np.full((k, self.n_modes), np.inf), np.full((k, self.n_modes), -np.inf)
            for c in itertools.product((False, True), repeat=n + m):
                x = np.where(c[:n], boxes[1], boxes[0])
                u = np.where(c[n:], boxes[3], boxes[2]) if m else boxes[2]
                p = self.at(z, b, x, u)
                lo, hi = np.minimum(lo, p), np.maximum(hi, p)
        else:
            raise TypeError(
                "the chances depend on the state, but nothing bounds them over a cell: give "
                "bounds, or monotone=True when every chance is monotone in every coordinate"
            )
        lo, hi = np.clip(lo, 0.0, 1.0), np.clip(hi, 0.0, 1.0)
        fits = (lo <= hi).all(axis=1) & (lo.sum(axis=1) <= 1 + 1e-9) & (hi.sum(axis=1) >= 1 - 1e-9)
        if not fits.all():  # a NaN fails
            raise ValueError("the bounds of the chances leave no distribution in some cell")
        return lo, hi


@dataclass(frozen=True, eq=False)
class JumpSystem(_SignatureMixin):
    """A random system whose mode is drawn at random at every step: `abate2008probabilistic`,
    Def. 1, with one dimension for all modes; for linear modes and chances that do not depend on the
    state `rickard2023formal`, eq. (1).

    - ``systems``: one :class:`~ddma.core.StochasticSystem` per mode, with the same numbers of
      states and inputs and the same worst-case disturbance (or none);
    - ``switching``: the chances of the next mode. A finite model with the modes as states and the
      switching actions as inputs: :class:`~ddma.core.MarkovTransitions` when they are known,
      :class:`~ddma.core.IntervalTransitions` when they are known up to intervals; a
      :class:`ModeChances` when they depend on the state or the input; ``None`` when nothing is
      known (one action, every next mode possible at every step);
    - ``resets``: ``{(z, z'): system}``, the dynamics of a step in which the mode changes from
      :math:`z` to :math:`z'`, where they differ from those of mode :math:`z`. Modes are given by
      number or name, and the inputs must be those of mode :math:`z`;
    - ``law``: the true chances, for simulation only (default: ``switching`` when it is
      a :class:`~ddma.core.MarkovTransitions` or a :class:`ModeChances` with a probability). It must
      have the enabled actions of ``switching``. No guarantee reads it;
    - ``modes``: a :class:`~ddma.core.Modes` set or names (default: numbers);
    - ``input_space``: only needed when the modes have different input sets. It must hold
      :math:`(b, u)` for every switching action :math:`b` of a mode and every input :math:`u` of
      that mode, because the abstractions use all of them. This is checked when an abstraction is
      built, which is refused when it is not known to be true. It is known for the default,
      for a product of numbers with the mode's own input set, and when a box, a finite set, a
      product of these or one member of a union of these holds the box around the mode's
      inputs (or every point, for a ``FiniteSet``). Inputs in a polytope are known only in the
      first two cases.

    A state is the vector :math:`(z, x)` and an input the vector :math:`(b, u)`, mode and action
    as numbers. The step uses the dynamics and the noise of the *current* mode (or of the reset);
    without resets :math:`x^+` and :math:`z^+` are independent given :math:`(z, x, b, u, w)`. The
    chances do not depend on :math:`w`. They may change over time within the given set."""

    systems: tuple = ()
    switching: Any = None
    law: Any = None
    modes: Any = None
    state_space: Any = field(default=None)
    input_space: Any = None
    output_space: Any = None
    initial: Any = None
    time: Any = None
    disturbance: Any = field(default=None, init=False)
    measurement_noise: Any = field(default=None, init=False)
    output_map: Any = None
    name: str = "jump_system"
    resets: Mapping = field(default_factory=dict)

    def __post_init__(self):
        systems = tuple(self.systems)
        if not systems:
            raise ValueError("a jump system needs at least one mode")
        M = len(systems)
        modes = Modes(M) if self.modes is None else self.modes
        modes = modes if isinstance(modes, Modes) else Modes(modes)
        resets = {}
        for pair, s in dict(self.resets).items():
            z, to = (modes.index(m) for m in pair)
            if z == to or (z, to) in resets:
                raise ValueError("resets are given once per pair of two different modes")
            resets[z, to] = s
        every = systems + tuple(resets.values())
        for s in every:
            if getattr(s, "law", None) is None or not callable(getattr(s, "sample_step", None)):
                raise TypeError("every mode must be a StochasticSystem")
            if s.measurement_noise is not None:
                raise TypeError("the controller needs the exact state: no measurement noise")
        if len({(s.n_x, s.n_u) for s in every}) != 1:
            raise ValueError("all modes need the same numbers of states and inputs")
        first = systems[0]
        supports = [getattr(s.disturbance, "support", None) for s in every]
        if len({s.n_w for s in every}) != 1 or not all(
            _equal_sets(supports[0], w) for w in supports
        ):
            raise ValueError("all modes need the same disturbance set")
        for name in ("state_space", "input_space"):
            if getattr(self, name) is None and not all(
                _equal_sets(getattr(first, name), getattr(s, name)) for s in systems
            ):
                raise ValueError(
                    f"the modes have different sets {name}: give {name}, a set of vectors that "
                    "holds those of all modes, with the mode or action in front"
                )
        for (z, _), s in resets.items():
            if not _equal_sets(systems[z].input_space, s.input_space):
                raise ValueError("a reset needs the input set of the mode it leaves")
        if len({s.time.period for s in every}) != 1:
            raise ValueError("all modes need the same sampling period")
        if modes.n != M:
            raise ValueError(f"{modes.n} mode names for {M} modes")
        switching = _any_jump(M) if self.switching is None else self.switching
        if not isinstance(switching, (MarkovTransitions, IntervalTransitions, ModeChances)):
            raise TypeError(
                "switching must be MarkovTransitions, IntervalTransitions, ModeChances or None"
            )
        if switching.n_states != M or not switching.enabled_mask.any(axis=1).all():
            raise ValueError(f"switching must have {M} states, each with an enabled action")
        law = self.law
        if law is None and (
            isinstance(switching, MarkovTransitions)
            or (isinstance(switching, ModeChances) and switching.probability is not None)
        ):
            law = switching
        if law is not None:
            if (
                not isinstance(law, (MarkovTransitions, ModeChances))
                or (isinstance(law, ModeChances) and law.probability is None)
                or not np.array_equal(law.enabled_mask, switching.enabled_mask)
            ):
                raise ValueError(
                    "law must be MarkovTransitions, or ModeChances with a probability, with the "
                    "actions of switching"
                )
            if isinstance(law, MarkovTransitions) and not isinstance(switching, ModeChances):
                for pair in np.flatnonzero(law.enabled_mask):
                    if not switching.contains(int(pair), law.row(int(pair))):
                        raise ValueError("law is not one of the jump probabilities of switching")
        for name, value in (
            ("systems", systems),
            ("modes", modes),
            ("switching", switching),
            ("resets", resets),
            ("law", law),
            ("time", self.time or first.time),
            ("disturbance", first.disturbance if first.n_w else None),
        ):
            object.__setattr__(self, name, value)
        if self.state_space is None:
            space = ProductSet((_numbers_set(M), first.state_space), ("mode", "x"))
            object.__setattr__(self, "state_space", space)
        if self.input_space is None:
            space = ProductSet((_numbers_set(switching.n_inputs), first.input_space), ("b", "u"))
            object.__setattr__(self, "input_space", space)
        super().__post_init__()

    @property
    def n_modes(self) -> int:
        """:math:`M`."""
        return len(self.systems)

    @property
    def n_x(self) -> int:
        """The length of a state :math:`(z, x)`."""
        return 1 + self.systems[0].n_x

    @property
    def n_u(self) -> int:
        """The length of an input :math:`(b, u)`."""
        return 1 + self.systems[0].n_u

    @property
    def n_w(self) -> int:
        """The length of a disturbance."""
        return self.systems[0].n_w

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: random successors."""
        return (StochasticDynamics,)

    def state(self, mode, x) -> np.ndarray:
        """The state :math:`(z, x)` of a mode (number or name) and a continuous part."""
        return np.concatenate([[float(self.modes.index(mode))], np.ravel(x)])

    def landing_system(self, z: int, to: int):
        """The system that gives :math:`x^+` in a step from mode :math:`z` to mode ``to``."""
        return self.resets.get((z, to), self.systems[z])

    def _parts_of(self, x, u) -> tuple:
        """``(z, x, b, u)`` of a state and an input vector, checked."""
        x, u = np.ravel(np.asarray(x, float)), np.ravel(np.asarray(u, float))
        z, b = int(x[0]), int(u[0])
        if z != x[0] or not 0 <= z < self.n_modes:
            raise ValueError(f"{x[0]} is not a mode number")
        on = self.switching.enabled_mask
        if b != u[0] or not 0 <= b < on.shape[1] or not on[z, b]:
            raise ValueError(f"switching action {u[0]} is not enabled in mode {z}")
        return z, x[1:], b, u[1:]

    def chances(self, x, u) -> np.ndarray:
        """The true chances (M,) of the next mode in the state :math:`(z, x)` under
        :math:`(b, u)`. Needs ``law``."""
        if self.law is None:
            raise TypeError("the jump probabilities are not known: give law to simulate")
        z, x, b, u = self._parts_of(x, u)
        if isinstance(self.law, ModeChances):
            return self.law.at(z, b, x, u)[0]
        row = self.law.row(z * self.law.n_inputs + b)
        return row / row.sum()

    def sample_step(self, rng, x, u, w=None) -> np.ndarray:
        """A random next state :math:`(z^+, x^+)`. Needs ``law``."""
        if w is not None and not self.n_w:
            raise ValueError("this jump system has no disturbance")
        p = self.chances(x, u)
        z, x, _, u = self._parts_of(x, u)
        if self.resets:
            to = int(rng.choice(p.size, p=p))
            x_next = np.ravel(self.landing_system(z, to).sample_step(rng, x, u, w))
        else:
            x_next = np.ravel(self.systems[z].sample_step(rng, x, u, w))
            to = int(rng.choice(p.size, p=p))
        return np.concatenate([[float(to)], x_next])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            **self._signature_dict(),
            "modes": self.modes.to_dict(),
            "systems": [s.to_dict() for s in self.systems],
            "switching": type(self.switching).__name__,
            "resets": [[z, to, s.to_dict()] for (z, to), s in self.resets.items()],
        }


# ------------------------------------------------------------------ the form of the model
def _table_chances(switching) -> tuple:
    """``(lo, hi)`` of shape (M, B, 1, 1, M) for chances that do not depend on the state."""
    M, B = switching.n_states, switching.n_inputs
    ptr, idx, lower, upper = switching.to_intervals()[0].table()
    out = np.zeros((2, M * B, M))
    at = np.repeat(np.arange(M * B), np.diff(ptr))
    out[0, at, idx], out[1, at, idx] = lower, upper
    return tuple(out.reshape(2, M, B, 1, 1, M))


def _weight_mean(inner, lower, upper, highest: bool) -> np.ndarray:
    """The extreme mean of each row of ``inner`` over the weights between ``lower`` and ``upper``
    (arrays of the same shape) that sum to 1."""
    order = np.argsort(-inner if highest else inner, axis=1, kind="stable")
    value = np.take_along_axis(inner, order, axis=1)
    lo = np.take_along_axis(lower, order, axis=1)
    gap = np.take_along_axis(upper, order, axis=1) - lo
    spare = 1.0 - lo.sum(axis=1)
    before = np.cumsum(gap, axis=1) - gap
    given = np.clip(spare[:, None] - before, 0.0, gap)
    # mass that is missing or in excess by rounding is counted against the side asked for
    given[:, 0] += np.maximum(spare - given.sum(axis=1), 0.0)
    given[:, -1] += np.minimum(spare, 0.0)
    return ((lo + given) * value).sum(axis=1)


def _corners(lo, hi) -> list:
    """The corners of the set of distributions between ``lo`` and ``hi`` (M,): all entries but one
    lie at a bound. None when rounding leaves no distribution."""
    M = lo.size
    if np.all(hi - lo <= _ROUNDING):
        return [lo / lo.sum()]
    out = []
    for j in range(M):
        others = np.delete(np.arange(M), j)
        for ends in itertools.product((False, True), repeat=M - 1):
            t = np.empty(M)
            t[others] = np.where(ends, hi[others], lo[others])
            t[j] = 1.0 - t[others].sum()
            if lo[j] - _ROUNDING <= t[j] <= hi[j] + _ROUNDING:
                out.append(np.maximum(t, 0.0))
    return list(np.unique(np.round(out, 15), axis=0)) if out else []


@lru_cache(maxsize=4096)
def _exact_corners_of(lo: bytes, hi: bytes) -> np.ndarray:
    lo, hi = np.frombuffer(lo), np.frombuffer(hi)
    if np.array_equal(lo, hi):
        return lo[None] / lo.sum()
    # every corner is the greedy answer to some order of the entries
    order = np.array(list(itertools.permutations(range(lo.size))), float)
    n = len(order)
    out = _extreme_weights(order, np.tile(lo, (n, 1)), np.tile(hi, (n, 1)), True)
    digits, power = np.frexp(out)  # equal up to rounding, relative to each entry
    key = np.hstack([np.round(digits * 2.0**46), power])
    return out[np.unique(key, axis=0, return_index=True)[1]]


def _exact_corners(lo, hi) -> np.ndarray:
    """:func:`_corners` as rows, where each entry keeps a relative error of a few units of rounding
    however small it is, up to :data:`_CORNER_ERROR`. For at most ``_MAX_LISTED`` entries unless
    ``lo`` equals ``hi``."""
    return _exact_corners_of(np.ascontiguousarray(lo).tobytes(), np.ascontiguousarray(hi).tobytes())


def _groups(z, lo, hi):
    """The entries that have the same mode and the same bounds: ``(entries, first entry)`` each."""
    key = np.column_stack([z, lo, hi])
    _, first, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(group.ravel(), kind="stable")
    ends = np.cumsum(np.bincount(group.ravel()))
    return zip(np.split(order, ends[:-1]), first)


class ModeTransitions(StochasticTransitions):
    """The finite model of a system with random modes, from one finite model per mode.

    The state :math:`(z, s)` has the number ``z * S + s`` for the :math:`S` states of the single
    models, and the input :math:`(b, p)` the number ``b * P + p``, where ``P`` is the largest number
    of inputs of a single model. It is enabled when :math:`b` is enabled in :math:`z` and :math:`p`
    in the model of mode :math:`z` at :math:`s`. With the sets :math:`\\mathcal T` of chances of the
    next mode and :math:`\\Gamma_z(s, p)` of landing probabilities (``R-0284``, item 2):

    - ``product="factored"``: all distributions
      :math:`\\gamma(z', s') = t(z') \\, \\gamma_{z'}(s')` with :math:`t \\in \\mathcal T` and
      a :math:`\\gamma_{z'}` of its own for each :math:`z'`. Right with and without resets;
    - ``product="shared"``: all :math:`t(z') \\, \\gamma(s')` with *one* :math:`\\gamma`. This is
      what a system without resets does, so its bounds are never worse. The lowest mean of
      :math:`V` is found at a corner of :math:`\\mathcal T`, as the lowest mean of
      :math:`\\sum_{z'} t(z') V(z', \\cdot)` in the model of one mode. Cheap when the chances are
      the same in all cells; otherwise every cell asks on its own.

    Arguments: ``switching``, the chances as a finite model or None; ``parts``, the models of the
    modes; ``chances``: instead of ``switching`` a pair of arrays ``(lo, hi)`` that broadcast to
    (M, actions, S, P, M), and ``actions`` (M, actions), the enabled ones; ``resets``: the models
    of the steps ``(z, z')`` with a reset, with the inputs of ``parts[z]``.

    Goals without a time limit need parts that answer them (``R-0300``)."""

    PRODUCTS = ("factored", "shared")

    def __init__(
        self, switching, parts: Sequence, product: str = "factored", *, chances=None,
        actions=None, resets: Mapping | None = None,
    ):  # fmt: skip
        if product not in self.PRODUCTS:
            raise ValueError(f"product must be one of {self.PRODUCTS}")
        self.switching, self.parts, self.product = switching, tuple(parts), product
        self.resets = dict(resets or {})
        self.M, self.S = len(self.parts), self.parts[0].n_states
        if (switching is None) == (chances is None):
            raise ValueError("give switching, or chances with actions")
        if switching is not None:
            if switching.n_states != self.M:
                raise ValueError("needs one model per mode, all with the same states")
            chances, actions = _table_chances(switching), switching.enabled_mask
        if any(p.n_states != self.S for p in self.parts):
            raise ValueError("needs one model per mode, all with the same states")
        self.actions = np.asarray(actions, bool)
        self.B, self.P = self.actions.shape[1], max(p.n_inputs for p in self.parts)
        self._lo, self._hi = (np.asarray(c, float) for c in chances)
        whole = (self.M, self.B, self.S, self.P, self.M)
        if self._lo.shape != self._hi.shape or any(
            n not in ((1, full) if i in (2, 3) else (full,))
            for i, (n, full) in enumerate(zip(self._lo.shape, whole))
        ):
            raise ValueError("chances must have the shape (M, actions, S or 1, P or 1, M)")
        if self.resets and product == "shared":
            raise ValueError("with resets the landing depends on the next mode: use 'factored'")
        for (z, _), part in self.resets.items():
            mine = self.parts[z]
            if part.n_states != self.S or part.n_inputs != mine.n_inputs or np.any(
                mine.enabled_mask & ~part.enabled_mask
            ):  # fmt: skip
                raise ValueError("a reset needs the states and the inputs of the mode it leaves")
        on = np.broadcast_to(self.actions[:, :, None], (self.M, self.B, self.M))
        self._known = bool(np.all((self._hi - self._lo)[on.nonzero()[:2]] <= _ROUNDING))
        if product == "shared" and not self._known and self.M > _MAX_LISTED:
            raise ValueError(
                f"'shared' lists the corners of the chances, for at most {_MAX_LISTED} modes when "
                "these are uncertain: use 'factored'"
            )
        #: whether every pair has one distribution, given by :meth:`row`
        self.one_law = self._known and all(
            getattr(p, "one_law", False) for p in (*self.parts, *self.resets.values())
        )
        mask = np.zeros((self.M, self.S, self.B, self.P), bool)
        for z, part in enumerate(self.parts):
            can = np.zeros((self.S, self.P), bool)
            can[:, : part.n_inputs] = part.enabled_mask
            mask[z] = can[:, None, :] & self.actions[z][None, :, None]
        self._mask = mask.reshape(self.n_states, self.n_inputs)

    @property
    def n_states(self) -> int:
        """:math:`M S`."""
        return self.M * self.S

    @property
    def n_inputs(self) -> int:
        """The number of switching actions times that of the inputs of a mode."""
        return self.B * self.P

    @property
    def enabled_mask(self) -> np.ndarray:
        """(M S, B P) bool."""
        return self._mask

    def landing(self, z: int, to: int) -> StochasticTransitions:
        """The model that gives the next cell in a step from mode ``z`` to mode ``to``."""
        return self.resets.get((z, to), self.parts[z])

    def split(self, pairs) -> tuple:
        """``(z, b, k)`` of pair numbers: mode, switching action, and the pair number in the model
        of the mode."""
        q, a = np.divmod(np.asarray(pairs, np.int64), self.n_inputs)
        z, s = np.divmod(q, self.S)
        b, p = np.divmod(a, self.P)
        sizes = np.array([m.n_inputs for m in self.parts])
        return z, b, s * sizes[z] + p

    def chances(self, pairs) -> tuple:
        """Bounds ``(lo, hi)`` (k, M) of the chances of the next mode for pair numbers."""
        q, a = np.divmod(np.asarray(pairs, np.int64), self.n_inputs)
        z, s = np.divmod(q, self.S)
        b, p = np.divmod(a, self.P)
        at = z, b, s * (self._lo.shape[2] > 1), p * (self._lo.shape[3] > 1)
        return self._lo[at], self._hi[at]

    # -------------------------------------------------------------- the solver's question
    def mean(self, V, highest: bool = False, pairs=None, backend: str = "auto") -> np.ndarray:
        """As :meth:`ddma.core.StochasticTransitions.mean`."""
        V, pairs = self._values(V), self._pairs(pairs)
        z, _, k = self.split(pairs)
        lo, hi = self.chances(pairs)
        if self.product == "shared":
            return self._shared_mean(V, highest, z, k, lo, hi, backend)
        return self._factored_mean(V, highest, z, k, lo, hi, backend)

    def _factored_mean(self, V, highest, z, k, lo, hi, backend) -> np.ndarray:
        inner = np.zeros((z.size, self.M))
        for m in range(self.M):
            at = np.flatnonzero(z == m)
            if not at.size:
                continue
            used, back = np.unique(k[at], return_inverse=True)
            for to in range(self.M):
                values = V[to * self.S : (to + 1) * self.S]
                inner[at, to] = self.landing(m, to).mean(values, highest, used, backend)[back]
        return _weight_mean(inner, lo, hi, highest)

    def _shared_mean(self, V, highest, z, k, lo, hi, backend) -> np.ndarray:
        W, out = V.reshape(self.M, self.S), np.empty(z.size)
        worst = np.maximum if highest else np.minimum
        for at, i in _groups(z, lo, hi):
            corners = _corners(lo[i], hi[i])
            if not corners:  # by rounding only
                args = (z[at], k[at], lo[at], hi[at], backend)
                out[at] = self._factored_mean(V, highest, *args)
                continue
            used, back = np.unique(k[at], return_inverse=True)
            part = self.parts[z[i]]
            values = [part.mean(t @ W, highest, used, backend) for t in corners]
            out[at] = worst.reduce(values)[back]
        return out

    # -------------------------------------------------------------- without a time limit
    def _by_landing(self, z, k):
        """``(positions, next mode, landing model, its pair numbers)`` for each mode of ``z`` and
        each next mode."""
        for m in np.unique(z):
            at = np.flatnonzero(z == m)
            for to in range(self.M):
                yield at, to, self.landing(m, to), k[at]

    def _check_listed(self, lo, hi) -> None:
        """For ``"shared"``: stop when the corners of the chances cannot be listed."""
        if self.product == "shared" and self.M > _MAX_LISTED and not np.array_equal(lo, hi):
            raise NotImplementedError(
                f"'shared' with more than {_MAX_LISTED} modes needs exactly known chances for "
                "goals without a time limit, and these differ a little: use 'factored'"
            )

    def extreme(self, V, highest: bool = False, pairs=None):
        """See :meth:`ddma.core.StochasticTransitions.extreme` (``R-0300``, item 1): the extreme
        landing of each next mode with the extreme chances (``"factored"``), or the best corner of
        the chances with the landing that is extreme for it (``"shared"``)."""
        return self._extreme_about(V, None, highest, pairs)

    def _extreme_about(self, V, centre, highest: bool, pairs):
        V, pairs = self._values(V), self._pairs(pairs)
        centre = V[pairs // self.n_inputs] if centre is None else centre
        z, _, k = self.split(pairs)
        lo, hi = self.chances(pairs)
        W = V.reshape(self.M, self.S)
        self._check_listed(lo, hi)
        # sums are compared relative to the centre: near 0.5 they would lose rare moves
        if self.product == "factored":
            inner, rows = np.zeros((z.size, self.M)), []
            for at, to, model, ask in self._by_landing(z, k):
                ptr, idx, prob = model._extreme_about(W[to], centre[at], highest, ask)
                row = at[_rows_of(ptr)]
                value = prob * (W[to][idx] - centre[row])
                inner[at, to] = np.bincount(row, value, z.size)[at]
                rows.append((row, to, idx, prob))
            t = _extreme_weights(inner, lo, hi, highest)
            return self._put_together([(r, to * self.S + i, t[r, to] * p) for r, to, i, p in rows])

        best, answers = np.full(z.size, -np.inf if highest else np.inf), []
        chosen, number = np.zeros(z.size, np.int64), 0
        for at, i in _groups(z, lo, hi):
            for t in _exact_corners(lo[i], hi[i]):
                ask = t @ W, centre[at], highest, k[at]
                ptr, idx, prob = self.parts[z[i]]._extreme_about(*ask)
                row, to = at[_rows_of(ptr)], np.flatnonzero(t > 0)
                value = prob * (t[to] @ (W[to][:, idx] - centre[row]))
                value = np.bincount(row, value, z.size)[at]
                better = value > best[at] if highest else value < best[at]
                best[at[better]], chosen[at[better]] = value[better], number
                answers.append((row, to, t[to], idx, prob))
                number += 1
        rows = []
        for j, (row, to, t, idx, prob) in enumerate(answers):
            keep = chosen[row] == j
            n, row = to.size, row[keep]
            rows.append((
                np.repeat(row, n), (to * self.S + idx[keep][:, None]).ravel(),
                (t * prob[keep][:, None]).ravel(),
            ))  # fmt: skip
        return self._put_together(rows)

    @staticmethod
    def _put_together(rows) -> tuple:
        """Entries ``(position, state, probability)`` as compressed rows. Every position has at
        least one entry."""
        if not rows:
            return np.zeros(1, np.int64), np.zeros(0, np.int64), np.zeros(0)
        at, idx, prob = (np.concatenate(v) for v in zip(*rows))
        by = np.argsort(at, kind="stable")
        return np.append(0, np.cumsum(np.bincount(at))), idx[by].astype(np.int64), prob[by]

    def excess(self, V, centre, pairs) -> np.ndarray:
        """See :meth:`ddma.core.StochasticTransitions.excess` (``R-0300``, item 4): built from the
        bounds of the landing models, so that no choice between sums is trusted."""
        V, pairs = self._values(V), self._pairs(pairs)
        centre = np.asarray(centre, float)
        z, _, k = self.split(pairs)
        lo, hi = self.chances(pairs)
        W = V.reshape(self.M, self.S)
        self._check_listed(lo, hi)
        if self.product == "factored":
            inner = np.zeros((z.size, self.M))
            for at, to, model, ask in self._by_landing(z, k):
                inner[at, to] = model.excess(W[to], centre[at], ask)
            return _highest_excess(inner, lo, hi)
        out, near = self._rough_excess(V, centre, pairs)
        if near.size:
            out[near] = -np.inf
        # the values differ per centre: one question per different centre
        lo, hi, c = lo[near], hi[near], centre[near]
        for at, i in _groups(z[near], np.column_stack([lo, c]), hi):
            D, at = W - c[i], near[at]
            for t in _exact_corners(lo[i], hi[i]):
                terms = product_above(t[:, None], D)
                values = terms.sum(axis=0) + _CORNER_ERROR * np.abs(terms).sum(axis=0)
                got = self.parts[z[at[0]]].excess(values, np.zeros(at.size), k[at])
                out[at] = np.maximum(out[at], got)
        return out

    def confined(self, label, pairs=None):
        """See :meth:`ddma.core.StochasticTransitions.confined` (``R-0300``, item 2). For
        ``"shared"`` the states listed are those that the mixtures of its distributions reach."""
        label, pairs = np.asarray(label), self._pairs(pairs)
        if label.shape != (self.n_states,):
            raise ValueError(f"label must have {self.n_states} entries")
        label = np.unique(label, return_inverse=True)[1].astype(np.int64)
        return self._confined_to(label, label[pairs // self.n_inputs], pairs)

    def _confined_to(self, label, want, pairs):
        label, want = np.asarray(label), np.asarray(want)
        z, _, k = self.split(pairs)
        lo, hi = self.chances(pairs)
        self._check_listed(lo, hi)
        L, must, may = label.reshape(self.M, self.S), lo > 0, hi > 0
        free = np.zeros(z.size) if not z.size else _weight_table(lo, hi)._free_mass()[0, : z.size]
        possible = may & (must | (free > 0)[:, None])  # modes that some chances allow
        can, keys = np.zeros(z.size, bool), []

        def found(at, to, ptr, idx):
            keys.append(at[_rows_of(ptr)] * self.n_states + to * self.S + idx)

        if self.product == "shared":
            if self.M <= _MAX_LISTED:
                sets = np.array(list(itertools.product((False, True), repeat=self.M)))[1:]
            else:
                sets = np.unique(may, axis=0)
            other = max(label.max(), want.max(initial=0)) + 1  # a label that nobody wants
            for J in sets:  # the next modes that get a positive chance
                fits = ~(must & ~J).any(axis=1) & ~(J & ~possible).any(axis=1)
                fits &= (hi * J).sum(axis=1) >= 1 - SUM_TOLERANCE
                same = np.where((L[J] == L[J][0]).all(axis=0), L[J][0], other)
                for m in np.unique(z[fits]):
                    at = np.flatnonzero(fits & (z == m))
                    ok, ptr, idx = self.parts[m]._confined_to(same, want[at], k[at])
                    can[at] |= ok
                    for to in np.flatnonzero(J):
                        found(at[ok], to, ptr, idx)
        else:
            stays, answers = np.zeros((z.size, self.M), bool), []
            for at, to, model, ask in self._by_landing(z, k):
                ok, ptr, idx = model._confined_to(L[to], want[at], ask)
                stays[at, to] = ok
                answers.append((at[ok], to, ptr, idx))
            can = ~(must & ~stays).any(axis=1) & ((hi * stays).sum(axis=1) >= 1 - SUM_TOLERANCE)
            for at, to, ptr, idx in answers:
                keep = (can & possible[:, to])[at][_rows_of(ptr)]
                keys.append(at[_rows_of(ptr)][keep] * self.n_states + to * self.S + idx[keep])
        key = np.unique(np.concatenate([np.zeros(0, np.int64), *keys]))
        count = np.bincount(key // self.n_states, minlength=z.size)[can]
        return can, np.append(0, np.cumsum(count)), key % self.n_states

    def embedded(self, n_inputs: int, at, pairs, stride: int, shift) -> ShiftedTransitions:
        """See :meth:`ddma.core.StochasticTransitions.embedded`. Nothing is copied."""
        return ShiftedTransitions(self, n_inputs, at, pairs, stride, shift)

    def row(self, pair: int) -> np.ndarray:
        """The distribution (|Q|,) of one pair, when there is only one (all 0 when disabled)."""
        if not self.one_law:
            raise TypeError("the pairs of this model have sets of distributions")
        if not self._mask.flat[pair]:
            return np.zeros(self.n_states)
        z, _, k = (int(v[0]) for v in self.split([pair]))
        t = self.chances([pair])[0][0]
        return np.concatenate([p * self.landing(z, to).row(k) for to, p in enumerate(t / t.sum())])

    def _contains(self, pair: int, gamma, tol: float) -> bool:
        z, _, k = (int(v[0]) for v in self.split([pair]))
        lo, hi = (v[0] for v in self.chances([pair]))
        gamma = gamma.reshape(self.M, self.S)
        t, room = gamma.sum(axis=1), self.S * tol
        if np.any(t < lo - room) or np.any(t > hi + room):
            return False
        if self.product == "shared":
            g = gamma.sum(axis=0)
            return bool(np.all(np.abs(gamma - np.outer(t, g)) <= max(room, tol))) and (
                self.parts[z].contains(k, g / g.sum(), max(tol, self.M * tol))
            )
        return all(
            self.landing(z, to).contains(k, g / m, max(tol, tol * self.S / m))
            for to, (g, m) in enumerate(zip(gamma, t))
            if m > room
        )

    def to_intervals(self) -> tuple[IntervalTransitions, bool]:
        """One interval per pair and next state, the products of the bounds: looser than the model
        itself. For small models only."""
        n, A = self.n_states, self.n_inputs
        tables = {
            (z, to): self.landing(z, to).to_intervals()[0].table()
            for z, to in itertools.product(range(self.M), repeat=2)
            if (z, to) in self.resets or z == to
        }
        count, out = np.zeros(n * A, np.int64), [[], [], []]
        pairs = np.flatnonzero(self._mask)
        lows, highs = self.chances(pairs)
        for pair, z, k, lo, hi in zip(pairs, *self.split(pairs)[::2], lows, highs):
            for to in np.flatnonzero(hi > 0):
                ptr, idx, lower, upper = tables.get((z, to)) or tables[z, z]
                at = slice(ptr[k], ptr[k + 1])
                out[0].append(to * self.S + idx[at])
                out[1].append(lo[to] * lower[at])
                out[2].append(hi[to] * upper[at])
                count[pair] += idx[at].size
        columns = (np.concatenate(o) for o in out)
        return IntervalTransitions(A, np.append(0, np.cumsum(count)), *columns), True

    def support(self) -> ExplicitTransitions:
        """The possible next states. Written out per pair: for small models only."""
        pairs = np.flatnonzero(self._mask)
        try:
            _, ptr, idx = self._confined_to(np.zeros(self.n_states, np.int64), pairs * 0, pairs)
        except NotImplementedError:  # a method without confined()
            return self.to_intervals()[0].support()
        count = np.zeros(self._mask.size, np.int64)
        count[pairs] = np.diff(ptr)
        return ExplicitTransitions(self._mask, np.append(0, np.cumsum(count)), idx)


class ModeVectorTransitions(StochasticModel):
    """The finite model of a system with random modes whose inputs are vectors :math:`(b, u)`: a
    number :math:`b` of a switching action and an input vector :math:`u` of the models ``parts``,
    one :class:`~ddma.core.VectorInputTransitions` per mode, all with the same box of inputs. States
    are numbered as in :class:`ModeTransitions`, and the sets of distributions for a given input are
    those of its ``product``, ``"shared"`` or ``"factored"``.

    - ``chances``: bounds ``(lo, hi)`` that broadcast to (M, actions, S, 1, M);
    - ``actions``: (M, actions) bool, which switching actions each mode has (default: all);
    - ``resets``: ``{(z, z'): model}`` of the steps with a reset; needs ``"factored"``.

    The best :math:`u` is searched for all next modes and all chances together: one number per piece
    of the box says what the worst chances and the worst landing leave for any input in it
    (``R-0343``)."""

    def __init__(
        self, parts: Sequence, chances, product: str = "shared", *, actions=None,
        resets: Mapping | None = None,
    ):  # fmt: skip
        parts, resets = tuple(parts), dict(resets or {})
        if product not in ModeTransitions.PRODUCTS:
            raise ValueError(f"product must be one of {ModeTransitions.PRODUCTS}")
        if resets and product == "shared":
            raise ValueError("with resets the landing depends on the next mode: use 'factored'")
        every = (*parts, *resets.values())
        if not all(hasattr(p, "on_pieces") for p in every):
            raise TypeError(
                "every mode needs a model that bounds its probabilities over pieces of the box of "
                "inputs, such as VectorInputTransitions"
            )
        self.M, self.S, self.product = len(parts), parts[0].n_states, product
        self._lo, self._hi = (np.asarray(c, float) for c in chances)
        self.B = self._lo.shape[1]
        if any(p.n_states != self.S for p in every):
            raise ValueError("needs one model per mode, all with the same states")
        U = parts[0].input_set
        if not all(type(p.input_set) is Box and _equal_sets(U, p.input_set) for p in every):
            raise ValueError("all modes need the same box of inputs")
        whole = (self.M, self.B, self.S, 1, self.M)
        if self._lo.shape != self._hi.shape or any(
            n not in ((1, full) if i == 2 else (full,))
            for i, (n, full) in enumerate(zip(self._lo.shape, whole))
        ):
            raise ValueError(
                "chances must have the shape (M, actions, S or 1, 1, M): their bounds must hold "
                "for every input vector"
            )
        on = np.ones((self.M, self.B), bool) if actions is None else np.asarray(actions, bool)
        if on.shape != (self.M, self.B) or not on.any(axis=1).all():
            raise ValueError("every mode needs an enabled switching action")
        self.actions = on
        uncertain = not np.array_equal(self._lo[on], self._hi[on])  # also by rounding only
        if product == "shared" and self.M > _MAX_LISTED and uncertain:
            raise ValueError(
                f"'shared' lists the corners of the chances, for at most {_MAX_LISTED} modes when "
                "these are uncertain: use 'factored'"
            )
        # one set of pieces for all models, so that one search serves them together
        pieces = _Pieces(U, np.max([p.grid for p in every], axis=0))
        self.parts = tuple(p.on_pieces(pieces) for p in parts)
        self.resets = {pair: p.on_pieces(pieces) for pair, p in resets.items()}
        self._pieces = pieces
        self._inputs = self._with_actions(np.arange(self.B))

    def _with_actions(self, numbers):
        U = self.parts[0].input_set
        if len(numbers) == 1:
            b = float(numbers[0])
            return Box(np.append(b, U.lo), np.append(b, U.hi))
        return ProductSet((FiniteSet(np.asarray(numbers, float)[:, None]), U), ("b", "u"))

    @property
    def n_states(self) -> int:
        """:math:`M S`."""
        return self.M * self.S

    @property
    def input_set(self):
        """The vectors :math:`(b, u)`, with all switching actions; see :meth:`inputs_at`."""
        return self._inputs

    def inputs_at(self, q: int):
        """The vectors :math:`(b, u)` with the switching actions of the mode of state ``q``."""
        return self._with_actions(np.flatnonzero(self.actions[int(q) // self.S]))

    def landing(self, z: int, to: int):
        """The model that gives the next cell in a step from mode ``z`` to mode ``to``."""
        return self.resets.get((z, to), self.parts[z])

    # -------------------------------------------------------------- means
    def _chances(self, z, b, s) -> tuple:
        at = z, b, s * (self._lo.shape[2] > 1), 0
        return self._lo[at], self._hi[at]

    def _corner_values(self, W, z, lo, hi):
        """For ``"shared"``: ``(entries, values)`` per group of entries with the same mode and
        chances, with the values :math:`\\sum_{z'} t(z') V(z', \\cdot)` for each corner
        :math:`t`."""
        for at, i in _groups(z, lo, hi):
            yield at, [t @ W for t in _exact_corners(lo[i], hi[i])]

    def _means(self, V, z, b, s, rows, highest: bool) -> np.ndarray:
        """The extreme mean of ``V`` per entry, where ``rows(model, entries)`` gives the bounds of
        the landing probabilities (``R-0343``, item 1). It grows with the lower and falls with the
        upper bounds for the lowest mean, and the other way round for the highest."""
        W, sign = V.reshape(self.M, self.S), -1.0 if highest else 1.0
        lo, hi = self._chances(z, b, s)
        worst, out = np.maximum if highest else np.minimum, np.empty(z.size)
        inner = np.empty((z.size, self.M))
        step = max(1, _CHUNK // self.S)  # not all rows at once as a dense table
        blocks = [
            (m, block)
            for m in np.unique(z)
            for at in [np.flatnonzero(z == m)]
            for block in np.split(at, range(step, at.size, step))
        ]
        for m, at in blocks:
            own = rows(self.parts[m], at)
            if self.product == "factored":
                for to in range(self.M):
                    reset = self.resets.get((m, to))
                    bounds = own if reset is None else rows(reset, at)
                    inner[at, to] = sign * lowest_mean(sign * W[to], *bounds)
                continue
            for k, values in self._corner_values(W, z[at], lo[at], hi[at]):
                bounds = own[0][k], own[1][k]
                means = [sign * lowest_mean(sign * v, *bounds) for v in values]
                out[at[k]] = worst.reduce(means)
        return _weight_mean(inner, lo, hi, highest) if self.product == "factored" else out

    def _range(self, V, z, b, s) -> tuple:
        """``(top, spread)`` per entry: no mean is larger than ``top``, and an input can change a
        mean by ``spread`` at most."""
        W = V.reshape(self.M, self.S)
        lo, hi = self._chances(z, b, s)
        if self.product == "factored":
            top = np.where(hi > 0, W.max(axis=1), -np.inf).max(axis=1)
            return top, top - np.where(hi > 0, W.min(axis=1), np.inf).min(axis=1)
        top, spread = np.empty((2, z.size))
        for at, values in self._corner_values(W, z, lo, hi):
            top[at] = max(v.max() for v in values)
            spread[at] = max(np.ptp(v) for v in values)
        return top, spread

    def _search(self, V, states, near, highest: bool) -> tuple:
        """``(inputs, mean, limit)`` per state, as for one mode."""
        V, states = self._values(V), np.asarray(states, np.int64)
        near = None if near is None else np.asarray(near, float)[:, 1:]
        k, U = states.size, self.parts[0]
        inputs = np.zeros((k, 1 + U.input_set.dim))
        mean, limit = np.full(k, -np.inf), np.full(k, -np.inf)
        zs, ss = np.divmod(states, self.S)
        tol, budget = (np.array([getattr(p, a) for p in self.parts])[zs] for a in ("tol", "budget"))
        for b in range(self.B):
            at = np.flatnonzero(self.actions[zs, b])
            if not at.size:
                continue
            z, s, action = zs[at], ss[at], np.full(at.size, b)
            u = U._start(None if near is None else near[at], at.size)

            def ask(kind, row, piece, z=z, s=s):
                def rows(model, i):
                    return model.piece_bounds(kind, s[row[i]], piece[i])

                return self._means(V, z[row], np.full(row.size, b), s[row], rows, highest)  # noqa: B023

            best = self._means(V, z, action, s, lambda m, i: m.bounds(s[i], u[i]), highest)  # noqa: B023
            top, spread = self._range(V, z, action, s)
            bound, looked = search_pieces(
                self._pieces, u, best,
                partial(ask, "range" if highest else "per_input"), partial(ask, "point"),
                top=top, room=tol[at] * spread, fixed=(s == self.S - 1) | (spread == 0),
                budget=budget[at], chunk=max(1, _CHUNK // self.S),
            )  # fmt: skip
            limit[at] = np.maximum(limit[at], bound)
            better = best > mean[at]
            mean[at[better]] = best[better]
            inputs[at[better], 0], inputs[at[better], 1:] = b, u[better]
        return inputs, mean, np.maximum(limit, mean)

    # -------------------------------------------------------------- the solvers' questions
    def best_input(self, V, states, near=None, backend: str = "auto") -> BestInput:
        """The best :math:`(b, u)` found, what it guarantees, and a bound for all of them."""
        return BestInput(*self._search(V, states, near, False))

    def highest_mean(self, V, states, near=None, backend: str = "auto") -> np.ndarray:
        """A number that no input, chance and landing law exceeds."""
        return self._search(V, states, near, True)[2]

    def high_input(self, V, states) -> np.ndarray:
        """The best input found by the search of :meth:`highest_mean`."""
        return self._search(V, states, None, True)[0]

    def _split(self, states, inputs) -> tuple:
        """``(z, b, s, u)`` of states and input vectors, checked."""
        states, inputs = np.asarray(states, np.int64), np.asarray(inputs, float)
        inputs = inputs.reshape(states.size, 1 + self.parts[0].input_set.dim)
        z, s = np.divmod(states, self.S)
        b, u = inputs[:, 0], inputs[:, 1:]
        if not np.all((b == np.round(b)) & (b >= 0) & (b < self.B)):
            raise ValueError("an input does not start with the number of a switching action")
        b = b.astype(np.int64)
        if not self.actions[z, b].all():
            raise ValueError("a switching action is not enabled in the mode of its state")
        if u.size and not np.all(self.parts[0].input_set.contains(u)):
            raise ValueError("an input is not in the input set")
        return z, b, s, u

    def input_mean(
        self, V, states, inputs, highest: bool = False, backend: str = "auto"
    ) -> np.ndarray:
        """The lowest (``highest``: the highest) mean under given inputs :math:`(b, u)`."""
        z, b, s, u = self._split(states, inputs)
        return self._means(
            self._values(V), z, b, s, lambda model, i: model.bounds(s[i], u[i]), highest
        )

    # -------------------------------------------------------------- goals without a time limit
    def numbered(self, states, inputs) -> ModeTransitions:
        """The model with these inputs only, numbered per state in the order given: the same product
        of chances and landing, so nothing is lost (``R-0343``, item 3)."""
        z, b, s, u = self._split(states, inputs)
        slot, count = np.zeros(z.size, np.int64), np.zeros(self.n_states, np.int64)
        for i, q in enumerate(z * self.S + s):
            slot[i], count[q] = count[q], count[q] + 1
        bounds = np.zeros((2, self.M, 1, self.S, max(int(count.max()), 1), self.M))
        bounds[:, z, 0, s, slot] = self._chances(z, b, s)
        mine = [np.flatnonzero(z == m) for m in range(self.M)]
        return ModeTransitions(
            None,
            [part.numbered(s[at], u[at]) for part, at in zip(self.parts, mine)],
            self.product,
            chances=tuple(bounds),
            actions=np.ones((self.M, 1), bool),
            resets={p: m.numbered(s[mine[p[0]]], u[mine[p[0]]]) for p, m in self.resets.items()},
        )

    def sharper(self) -> ModeVectorTransitions:
        """The same model with the more accurate searches of its parts."""
        other = copy.copy(self)
        other.parts = tuple(p.sharper() for p in self.parts)
        return other

    def tidy_inputs(self, inputs) -> np.ndarray:
        """As :meth:`ddma.core.VectorInputTransitions.tidy_inputs` for :math:`u`."""
        inputs = np.array(inputs, float)
        inputs[:, 1:] = self.parts[0].tidy_inputs(inputs[:, 1:])
        return inputs


# ------------------------------------------------------------------ witness and interface
@dataclass(frozen=True, eq=False)
class ModeAndCell:
    """The abstract state of :math:`(z, x)`: ``z * (K + 1) + q`` for the cell :math:`q` of
    :math:`x` (:math:`q = K` outside the grid), or only :math:`q` when ``see_mode`` is False."""

    partition: Any
    n_modes: int
    see_mode: bool = True
    name: str = field(default="mode_and_cell", init=False)

    @property
    def n_states(self) -> int:
        """The number of abstract states."""
        return (self.partition.n_cells + 1) * (self.n_modes if self.see_mode else 1)

    def abstract_state(self, x_c):
        """The abstract state of each row :math:`(z, x)` of ``x_c`` (an int for one state)."""
        x = np.asarray(x_c, float)
        rows = np.atleast_2d(x)
        z = rows[:, 0].astype(np.intp)
        if np.any(z != rows[:, 0]) or np.any((z < 0) | (z >= self.n_modes)):
            raise ValueError("the first entry of a state must be a mode number")
        q = np.asarray(CellOrOutside(self.partition).abstract_state(rows[:, 1:]))
        q = q + z * (self.partition.n_cells + 1) * self.see_mode
        return int(q[0]) if x.ndim <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_a`` is the abstract state of ``x_c`` (of every row)."""
        return bool(np.all(self.abstract_state(x_c) == np.asarray(x_a)))

    def lift(self, cells, modes=None) -> np.ndarray:
        """A mask over the abstract states from a mask over the cells: ``cells`` has one entry per
        cell and may have one more for the outside (default: False). ``modes`` lists the
        mode numbers in which it holds (default: all). Both
        :func:`ddma.core.probability_bounds` and :func:`ddma.synthesis.pctl.synthesize_formula`
        take such masks; :meth:`set_masks` says which sets they take."""
        cells = np.asarray(cells)
        K = self.partition.n_cells
        if cells.dtype != bool or cells.shape not in ((K,), (K + 1,)):
            raise ValueError(f"cells must hold {K} or {K + 1} booleans")
        cells = np.append(cells, False) if cells.size == K else cells.copy()
        if not self.see_mode:
            if modes is not None:
                raise ValueError("this model does not record the mode")
            return cells
        on = np.ones(self.n_modes, bool) if modes is None else np.zeros(self.n_modes, bool)
        if modes is not None:
            modes = np.asarray(modes)
            if modes.size and (
                modes.dtype.kind not in "iu" or not 0 <= modes.min() <= modes.max() < on.size
            ):
                raise ValueError(f"modes must list mode numbers from 0 to {on.size - 1}")
            on[modes.astype(int)] = True
        return (on[:, None] & cells).ravel()

    def set_masks(self, A) -> tuple:
        """``(inside, meeting)`` per abstract state for a set of states: whether every (some) state
        of it lies in ``A``; False (True) in doubt. ``A`` holds vectors :math:`x`, and then every
        mode, or vectors :math:`(z, x)`: a :class:`~ddma.core.ProductSet` of a set of mode numbers
        and a set of :math:`x`, or a :class:`~ddma.core.UnionSet` of such products."""
        X, n = self.partition, self.partition.ndim
        if not getattr(X, "cells_are_boxes", False):
            raise TypeError("sets need cells that are boxes; give masks instead")
        if A.dim == n:
            inside, meeting = box_tests(A, *X.cell_boxes(np.arange(X.n_cells)))
            inside, meeting = np.append(inside, False), np.append(meeting, True)
            meeting[-1] = not _inside_box(A, X.lo, X.hi)
            reps = self.n_modes if self.see_mode else 1
            return np.tile(inside, reps), np.tile(meeting, reps)
        if not self.see_mode:
            raise ValueError("this model does not record the mode")
        if isinstance(A, UnionSet) and A.dim == n + 1:
            masks = [self.set_masks(m) for m in A.members]
            return tuple(np.any([m[side] for m in masks], axis=0) for side in range(2))
        if not (isinstance(A, ProductSet) and [f.dim for f in A.factors] == [1, n]):
            raise TypeError(
                "give a set of x, a ProductSet of a set of mode numbers and a set of x, a UnionSet "
                "of such products, or a mask"
            )
        here = np.asarray(A.factors[0].contains(np.arange(self.n_modes, dtype=float)[:, None]))
        width = X.n_cells + 1
        return tuple(
            (here[:, None] & m.reshape(-1, width)).ravel() for m in self.set_masks(A.factors[1])
        )

    def next_law(self, system, x, u, w=None) -> np.ndarray:
        """The law of the abstract state after one step of the :class:`JumpSystem` ``system`` from
        :math:`(z, x)` under :math:`(b, u)`, from its true chances and the landing probabilities.
        :func:`ddma.core.check_relation` compares it with the model."""
        t = system.chances(x, u)
        z, x, _, u = system._parts_of(x, u)
        cells = CellOrOutside(self.partition)
        rows = [
            p * next_state_law(system.landing_system(z, to), cells, x, u, w)
            for to, p in enumerate(t)
        ]
        return np.concatenate(rows) if self.see_mode else np.sum(rows, axis=0)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_states": self.n_states}


def _with_action(b: int, answer):
    """The inputs :math:`(b, u)` with :math:`u` in the set ``answer``."""
    if isinstance(answer, FiniteSet):
        points = answer.points
        return FiniteSet(np.hstack([np.full((len(points), 1), float(b)), points]))
    if isinstance(answer, Box):
        return Box(np.append(float(b), answer.lo), np.append(float(b), answer.hi))
    return ProductSet((FiniteSet([[float(b)]]), answer), ("b", "u"))


@dataclass(frozen=True, eq=False)
class JumpInputs:
    """The inputs :math:`(b, u)` that answer an abstract input: the switching action, and the answer
    of the interface of the current mode ([rickard2023formal], Sec. 5.2)."""

    interfaces: tuple
    n_cells: int
    n_inputs: int
    see_mode: bool = True
    name: str = field(default="jump_inputs", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The set of inputs, or None when the mode's interface has no answer."""
        x = np.ravel(np.asarray(x_c, float))
        b, p = divmod(int(u_a), self.n_inputs)
        q = int(x_a) % (self.n_cells + 1)
        answer = self.interfaces[int(x[0])].concrete_inputs(x[1:], q, p)
        return None if answer is None else _with_action(b, answer)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface",
            "name": self.name,
            "interfaces": [i.to_dict() for i in self.interfaces],
        }


# ------------------------------------------------------------------ the abstraction
def _checked_parts(system, parts, resets=None) -> tuple:
    """``(parts, resets, cells)``: the abstractions of the modes and of the resets, checked."""
    if not isinstance(system, JumpSystem):
        raise TypeError("needs a JumpSystem")
    if callable(parts):
        if resets is not None:
            raise ValueError("give resets only together with a list of abstractions")
        method, parts = parts, [parts(s) for s in system.systems]
        resets = {pair: method(s) for pair, s in system.resets.items()}
    parts = tuple(parts)
    if len(parts) != system.n_modes:
        raise ValueError(f"needs one abstraction for each of the {system.n_modes} modes")
    given = {}
    for (z, to), part in dict(resets or {}).items():
        given[system.modes.index(z), system.modes.index(to)] = part
    if set(given) != set(system.resets):
        raise ValueError("needs one abstraction for each reset of the system")
    grid = getattr(getattr(parts[0].relation, "witness", None), "partition", None)
    kind = getattr(parts[0].relation, "kind", None)
    pairs = [*zip(parts, system.systems), *((p, system.resets[k]) for k, p in given.items())]
    for part, mode in pairs:
        r = part.relation
        if r is None or r.kind not in (KIND, APPROXIMATE) or not isinstance(
            r.witness, CellOrOutside
        ):  # fmt: skip
            raise ValueError(f"each mode needs a {KIND} on cells (CellOrOutside)")
        if r.kind != kind:
            raise ValueError("the abstractions of the modes must have the same kind of relation")
        X = r.witness.partition
        if X is not grid and not (type(X) is type(grid) and X.same_as(grid)):
            raise ValueError("the abstractions of the modes must have the same cells")
        if not _is_model_of(part, mode):
            raise ValueError("an abstraction belongs to another system than its mode")
        if not _equal_sets(part.concrete.input_space, mode.input_space):
            raise ValueError("an abstraction was built for another input set than its mode has")
    for (z, _), part in given.items():
        a, b = (p.relation.interface for p in (part, parts[z]))
        if isinstance(a, SameInput) and isinstance(b, SameInput):
            continue  # one input vector for both; the model compares the boxes
        if not (
            isinstance(a, CellInputs)
            and isinstance(b, CellInputs)
            and type(a.partition) is type(b.partition)
            and a.partition.same_as(b.partition)
        ):
            raise ValueError(
                "a reset and the mode it leaves need the same cells of inputs: the controller "
                "picks the input before the next mode is drawn"
            )
    for mode, enabled in zip(system.systems, system.switching.enabled_mask):
        for b in np.flatnonzero(enabled):
            if not _surely_holds(system.input_space, b, mode.input_space):
                raise ValueError(
                    "input_space of the jump system is not known to hold (b, u) for all actions b "
                    "and inputs u of every mode"
                )
    return parts, given, grid


def _input_cells(system, parts) -> list:
    """Per mode: boxes ``(lo, hi)`` that hold the answers to each abstract input, or one box for all
    of them. Per input only when every mode has cells of inputs, equally many."""
    faces = [p.relation.interface for p in parts]
    if all(isinstance(i, CellInputs) for i in faces):
        sizes = {i.partition.n_cells for i in faces}
        if len(sizes) == 1:
            every = np.arange(sizes.pop())
            return [tuple(map(np.atleast_2d, i.partition.cell_boxes(every))) for i in faces]
    out = []
    for mode in system.systems:
        try:
            out.append(tuple(np.atleast_2d(v) for v in _sure_hull(mode.input_space)))
        except TypeError:
            raise TypeError(
                "the chances depend on the input, and no box around the inputs of a mode is known"
            ) from None
    return out


def _cell_chances(system, X, parts, centre: bool) -> tuple:
    """``(lo, hi, middle)`` of shape (M, B, K + 1, P or 1, M): bounds of the chances over each cell
    and input cell and, with ``centre``, the chances at the centres. Outside the grid nothing is
    known."""
    law, M, K = system.switching, system.n_modes, X.n_cells
    if not law.has_bounds:
        law.over(0, 0, *([np.zeros((1, 1))] * 4))  # says what is missing
    x_lo, x_hi = X.cell_boxes(np.arange(K))
    if law.uses_input:
        cells = _input_cells(system, parts)
    else:
        cells = [(np.zeros((1, system.n_u - 1)),) * 2] * M
    P = len(cells[0][0])
    lo, hi = np.zeros((M, law.n_inputs, K + 1, P, M)), np.ones((M, law.n_inputs, K + 1, P, M))
    middle = np.full(lo.shape, 1.0 / M) if centre else None
    for z, b in zip(*np.nonzero(law.enabled_mask)):
        u_lo, u_hi = cells[z]
        for p in range(P):
            u = [np.repeat(v[p : p + 1], K, axis=0) for v in (u_lo, u_hi)]
            lo[z, b, :K, p], hi[z, b, :K, p] = law.over(z, b, x_lo, x_hi, *u)
            if centre:
                at = 0.5 * (x_lo + x_hi), 0.5 * (u[0] + u[1])
                middle[z, b, :K, p] = law.at(z, b, *at)
    return lo, hi, middle


def _chain_error(lo, hi, middle, on, deltas) -> float:
    """:math:`\\max 1 - (1 - \\delta_t)(1 - \\delta_z)` with :math:`\\delta_t` from
    :func:`~ddma.core.total_variation_bound` (``R-0285``)."""
    apart = total_variation_bound(middle, lo, hi)
    apart = apart[:, :, : max(1, apart.shape[2] - 1)]  # not the outside, which has no input
    joint = 1.0 - (1.0 - apart) * (1.0 - deltas[:, None, None, None])
    return float(np.max(joint[on]))


def _chance_assumptions(system) -> tuple:
    law = system.switching
    if not isinstance(law, ModeChances):
        return ()
    said = (
        "the chance of each next mode is monotone in every coordinate"
        if law.monotone
        else "the given bounds hold the chances of the next mode in every cell"
    )
    return (
        Assumption(
            "mode_chances",
            said + (" of x and u" if law.uses_input else " of x, and it does not depend on u"),
            parameters={"n_modes": law.n_modes, "monotone": law.monotone},
            source=Citation(_DTSHS, "Def. 1"),
        ),
    )


def _record(
    system, X, model, interface, see_mode, parts, note, method, *,
    kind=KIND, delta=0.0, sources=None, results=(_RESULT, "R-0096"),
) -> Abstraction:  # fmt: skip
    """The abstraction record of a finite model on pairs of a mode and a cell."""
    witness = ModeAndCell(X, system.n_modes, see_mode)
    labels = IndexSet(model.n_states)
    relation = Relation(kind, "abstract", Equal(), Precision(0.0, delta), witness, interface)
    held = [g for p in parts for g in p.guarantees if isinstance(g.claim, RelationHolds)]
    if sources is None:
        sources = (
            Citation(_DTSHS, "Def. 1 (the system)"),
            Citation("badings2025probabilistic", "Def. 7 (the relation)")
            if kind == KIND
            else Citation("haesaert2017verification", "Def. 9 (the relation)"),
        )
    guarantee = Guarantee(
        RelationHolds(relation),
        assumptions=_chance_assumptions(system),
        sources=sources,
        results=results,
        depends_on=tuple(held),
        note=note + "the failure probabilities of the modes are added up; jump and landing are "
        "independent given the current state and input"
        + (", or the landing is that of the reset" if system.resets else "")
        + "; the confidence is about the samples and "
        "is not multiplied with any probability; not rounded outward",
    )
    return Abstraction(
        with_output(system, labels, witness.abstract_state),
        FiniteStochasticSystem(model, output_space=labels),
        relation,
        (guarantee,),
        method,
    )


def random_mode_abstraction(
    system: JumpSystem, parts, *, resets: Mapping | None = None, product: str | None = None
) -> Abstraction:
    """One finite model of a system with random modes, by any method that abstracts a random system
    on cells (``R-0284``, ``R-0285``).

    - ``parts``: the method, a function from a :class:`~ddma.core.StochasticSystem` to its
      :class:`~ddma.core.Abstraction`, which is called for every mode and every reset. Or the list
      of the abstractions, one per mode, all on the same cells; then ``resets`` holds those of the
      resets, ``{(z, z'): abstraction}``. How they were made does not matter, and may differ between
      modes. They have the relation of :func:`~ddma.core.interval_abstraction`, with numbered inputs
      or input vectors, or all have that of :func:`~ddma.core.markov_abstraction`;
    - ``product``: how jump and landing are put together, see :class:`ModeTransitions`. Default:
      ``"shared"`` when there are no resets and the chances are the same everywhere, else
      ``"factored"``, which is faster then and may be a little looser. With input vectors:
      ``"shared"`` unless there are resets. ``"intervals"`` writes out
      one interval per next state (:meth:`ModeTransitions.to_intervals`): the loosest, for small
      models.

    Chances that depend on the state are bounded over each cell. With parts of
    :func:`~ddma.core.markov_abstraction` the chances at the centre of the cell are used, and the
    difference is added to the error :math:`\\delta` per step; they must then be known.

    Use the result with :func:`~ddma.core.probability_bounds` or :mod:`ddma.synthesis.pctl`. Sets
    are given as masks, which :meth:`ModeAndCell.lift` makes. With noise from samples the confidence
    (:meth:`~ddma.core.Guarantee.overall_confidence`) is 1 minus the sum of the failure
    probabilities of the parts, also when they share samples."""
    parts, given, X = _checked_parts(system, parts, resets)
    kind, varies = parts[0].relation.kind, isinstance(system.switching, ModeChances)
    asked = product
    if product is None:
        product = "factored" if given or varies else "shared"
        uncertain = not varies and not isinstance(system.switching, MarkovTransitions)
        if uncertain and system.n_modes > _MAX_LISTED:
            product = "factored"
    if product not in (*ModeTransitions.PRODUCTS, "intervals"):
        raise ValueError(f"product must be one of {(*ModeTransitions.PRODUCTS, 'intervals')}")
    every = parts + tuple(given.values())
    models = [p.abstract.stochastic_model() for p in parts]
    vectors = not all(isinstance(m, StochasticTransitions) for m in models)
    on, delta = system.switching.enabled_mask, 0.0
    if kind == APPROXIMATE:
        if not varies and not isinstance(system.switching, MarkovTransitions):
            raise ValueError(
                "a chain has one law per state and input: the chances of the next mode must be "
                "known"
            )
        if not all(getattr(m, "one_law", False) for m in models):
            raise ValueError("a chain needs a finite model with one law per pair in every mode")
        if varies and any(m.enabled_mask[-1].any() for m in models):
            raise ValueError("the outside of the grid may have no input: no chance is known there")
    if varies:
        lo, hi, middle = _cell_chances(system, X, parts, kind == APPROXIMATE)
    else:
        lo, hi = _table_chances(system.switching)
        middle = lo
    if kind == APPROXIMATE:
        deltas = np.array([p.relation.precision.delta for p in parts], float)
        for (z, _), p in given.items():
            deltas[z] = max(deltas[z], p.relation.precision.delta)
        delta = _chain_error(lo, hi, middle, on, deltas)
        lo = hi = middle
    if vectors:
        if asked == "intervals":
            raise ValueError("input vectors need product='shared' or 'factored'")
        after = {k: p.abstract.stochastic_model() for k, p in given.items()}
        if any(isinstance(m, StochasticTransitions) for m in (*models, *after.values())):
            raise ValueError("either all modes and resets have input vectors or none")
        if asked is None:  # one search serves all chances, so "shared" is cheap here
            listed = system.n_modes <= _MAX_LISTED or np.array_equal(lo[on], hi[on])
            product = "shared" if listed and not given else "factored"
        model = ModeVectorTransitions(models, (lo, hi), product, actions=on, resets=after)
        interface = SameInput()
    else:
        kept = "factored" if product == "intervals" else product
        model = ModeTransitions(
            None, models, kept, chances=(lo, hi), actions=on,
            resets={k: p.abstract.stochastic_transitions() for k, p in given.items()},
        )  # fmt: skip
        interface = JumpInputs(tuple(p.relation.interface for p in parts), X.n_cells, model.P)
        if product == "intervals":
            model = model.to_intervals()[0]
    method = Method(
        "ddma.core.random_mode_abstraction",
        parameters={
            "product": product,
            "modes": [None if p.method is None else p.method.to_dict() for p in every],
        },
    )
    results = (_RESULT, "R-0096") if kind == KIND else (_CHAIN, _RESULT, "R-0096")
    results = (*results, "R-0343") if vectors else results
    return _record(
        system, X, model, interface, True, every, f"{product} product; ", method,
        kind=kind, delta=delta, results=results,
    )  # fmt: skip
