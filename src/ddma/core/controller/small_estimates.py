"""Few sensors on a system with infinitely many states: estimate its small system.

**Example.** The heater of a rod may be wrong by 0.5 degrees, and nobody sees the whole profile. The
small system of the rod (:func:`~ddma.core.small_system`) has one unknown number, the size
:math:`a` of the slowest pattern; its last inputs are known, because the controller chose them.

- Without a thermometer the heater error moves :math:`a` by up to 0.139 per period, and 78 % of
  what was there stays: in total up to :math:`0.139 / (1 - 0.7813) = 0.637`.
- A thermometer at the insulated end, exact to 0.1, shows :math:`a` up to the reading error, the
  error 0.075 of the small system and the 0.137 that the heater adds through the fast patterns:
  :math:`0.312`.

**Construction.** With the slow patterns :math:`a` (n of them) and the last inputs :math:`v`,

.. math:: a^+ = F a + B u + w, \\qquad \\hat y - H v = V a + e, \\qquad
          |e_i| \\le \\bar e_i + \\varepsilon_i ,

where :math:`\\bar e` is the reading error and :math:`\\varepsilon` the error of the small system at
the thermometers. This is a linear system with bounded errors, so
:class:`~ddma.core.LinearEstimator` bounds the error of an estimate :math:`z` of :math:`a` (R-0349).

**A system for the estimate** (R-0389, elementary). The controller knows :math:`(z, v)`, which
moves by :math:`z^+ = F z + B u + r` with an unknown :math:`r` in a box
(:meth:`~ddma.core.LinearEstimator.next_estimates`). So :math:`(z, v)` is the state of an ordinary
:class:`~ddma.core.LinearSystem`, and the equation *together with its estimator* is related to it by
an approximate alternating simulation: same input, precision
:math:`\\max_i \\sum_k |V_{ik}| \\epsilon_k + \\varepsilon_i` at the outputs that matter.
A grid on this system (:func:`~ddma.methods.product_grid.product_grid`) gives a controller that
reads thermometers only.

**Which gain?** The gain with the smallest error of the estimate is the default. It is not always
the best one for control: an estimate that follows every reading also jumps with every reading
error. :func:`see_small_system` takes any gain; with ``gain=0`` the thermometers only find the
start, and from then on the known inputs predict :math:`a`.

**Sources.** The observer and its error: [apazaperez2021symbolic], [mickelin2014synthesis] (see
:mod:`ddma.core.controller.estimators`). Tightened limits for a small model, its observer and
bounded errors, for systems with finitely many states: [lorenzetti2022linear], Thm. 2. For the heat
equation with these parts no source was found.

**Limits.** Those of the small system and of the estimator: the equation and all error limits must
be true, the guarantee speaks of the sampling instants, starts when :attr:`RunningEstimate.ready` is
true, and rounding errors are not bounded. Every reading must arrive. The errors of two thermometers
are treated as independent, although both see the same fast patterns. Python only.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..bound.dynamics import PointDynamics
from ..geometry.products import ProductSet
from ..geometry.sets import Box
from ..guarantee.abstractions import Abstraction, Method
from ..guarantee.guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds
from ..relation.relations import Distance, Precision, Relation, SameInput
from ..system.statespace import LinearSystem
from ..system.systems import _SignatureMixin
from ..system.timedomain import Uncertainty
from .estimators import LinearEstimator

__all__ = [
    "EstimatedEquation",
    "EstimatedStates",
    "RunningEstimate",
    "SeenSmallSystem",
    "see_small_system",
]

#: what a disturbance record of the equation with its estimator consists of
SOURCES = (
    Citation("apazaperez2021symbolic", "Thm. 3 (grid on the estimate of an observer)"),
    Citation("mickelin2014synthesis", "Def. 5, Thm. 2 (how the estimate moves)"),
    Citation("tabuada2009verification", "Def. 9.6 (approximate alternating simulation)"),
    Citation("lorenzetti2022linear", "Thm. 2 (small model with observer, finitely many states)"),
)


@dataclass(frozen=True, eq=False)
class EstimatedStates:
    """The states :math:`(x, (z, v))` of an equation with its estimator: a state of the equation,
    an estimate of its slow patterns that is wrong by at most the proven error, and its true last
    inputs."""

    seen: Any

    def contains(self, state) -> bool:
        """Whether the pair is such a state."""
        x, z = state
        s = self.seen
        if not s.small.equation.initial.contains(x):
            return False
        gap = np.abs(s.small.state(x) - np.asarray(z, float))
        n = s.small.patterns
        return bool(np.all(gap[:n] <= s.estimator.sensor.error_hi) and np.all(gap[n:] == 0))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "estimated_states",
            "equation": self.seen.small.equation.initial.to_dict(),
            "error": self.seen.slow_error.tolist(),
        }


@dataclass(frozen=True, eq=False)
class EstimatedEquation(_SignatureMixin):
    """An equation together with its thermometers and its estimator, as one system: the state is
    :math:`(x, (z, v))` (:class:`EstimatedStates`), the output that of the equation, and the
    disturbance that of the equation followed by the reading errors, as far as there are any."""

    seen: Any
    name: str = ""
    state_space: Any = field(default=None, init=False)
    input_space: Any = field(default=None, init=False)
    output_space: Any = field(default=None, init=False)
    initial: Any = field(default=None, init=False)
    time: Any = field(default=None, init=False)
    disturbance: Any = field(default=None, init=False)
    measurement_noise: Any = field(default=None, init=False)
    derived_fields = ("state_space", "input_space", "output_space", "initial", "time")

    def __post_init__(self):
        eq, e = self.seen.small.equation, self.seen.reading_error
        own = getattr(eq, "disturbance", None)
        parts = [] if own is None else [own.support]
        parts += [Box(-e, e)] if e.size else []
        states = EstimatedStates(self.seen)
        for key, value in (
            ("name", self.name or f"{eq.name}, seen at {e.size} points"),
            ("state_space", states),
            ("input_space", eq.input_space),
            ("output_space", eq.output_space),
            ("initial", states),
            ("time", eq.time),
            ("disturbance", None if not parts else Uncertainty(ProductSet(tuple(parts)))),
        ):
            object.__setattr__(self, key, value)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics."""
        return (PointDynamics,)

    def step(self, state, u, w=None):
        """The equation moves, the thermometers are read, the estimate follows. ``w``: a point of
        the set in ``disturbance``, or a pair (disturbance of the equation, reading errors), where
        None stands for zero; None: both are zero."""
        x, z = state
        push, noise = self._parts(w)
        after = self.seen.small.equation.step(x, u, push)
        return after, self.seen.update(z, u, self.seen.read(after, noise))

    def _parts(self, w) -> tuple:
        """The disturbance of the equation and the reading errors in ``w`` (see :meth:`step`)."""
        if w is None:
            return None, None
        if isinstance(w, tuple) and len(w) == 2:
            return w
        if self.disturbance is None:
            raise ValueError("this system has no disturbance")
        parts = list(self.disturbance.support.split(w))
        noise = parts.pop() if self.seen.reading_error.size else None
        return (parts[0] if parts else None), noise

    def output_map(self, state) -> np.ndarray:
        """The output of the equation."""
        return self.seen.small.equation.output_map(state[0])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**self._signature_dict(), "estimator": self.seen.estimator.to_dict()}


@dataclass(frozen=True, eq=False)
class SeenSmallSystem:
    """A small system whose slow patterns are estimated from few sensors
    (:func:`see_small_system`).

    - ``small``: the :class:`~ddma.core.SmallSystem`; ``points``, ``reading_error``: the sensors;
    - ``values`` (p, n + N m), ``value_errors`` (p,): what the small system says a sensor should
      show, and how far the true value is from that at most;
    - ``estimator``: the :class:`~ddma.core.LinearEstimator` of the slow patterns;
    - ``system``: the :class:`~ddma.core.LinearSystem` of the estimate and the last inputs;
    - ``errors``: per output that matters, how far the true value is from the output of
      ``system``."""

    small: Any
    points: tuple
    reading_error: np.ndarray
    values: np.ndarray
    value_errors: np.ndarray
    estimator: LinearEstimator
    system: LinearSystem
    errors: np.ndarray

    @property
    def slow_error(self) -> np.ndarray:
        """The proven largest error of the estimate, per slow pattern."""
        return self.estimator.error

    @property
    def error(self) -> float:
        """The largest entry of ``errors``: the precision of the relation."""
        return float(np.max(self.errors))

    def read(self, x, noise=None) -> np.ndarray:
        """What the sensors show in the state ``x`` of the equation (for simulation)."""
        e = np.zeros(len(self.points)) if noise is None else np.ravel(np.asarray(noise, float))
        if e.shape != self.reading_error.shape or np.any(np.abs(e) > self.reading_error):
            raise ValueError("noise must hold one error per sensor, within its limit")
        if not self.points:
            return np.zeros(0)
        return self.small.equation.profile_at(x, self.points) + e

    def _slow_reading(self, y, v):
        """The readings minus what the known last inputs explain."""
        y = np.ravel(np.asarray(y, float))
        if y.size != len(self.points) or not np.all(np.isfinite(y)):
            raise ValueError(f"every sensor must be read: {len(self.points)} finite numbers")
        return y - self.values[:, self.small.patterns :] @ v

    def _shift(self, z, u):
        """The list of last inputs after ``u``."""
        n, u = self.small.patterns, np.ravel(np.asarray(u, float))
        v = np.asarray(z, float)[n:]
        return np.concatenate([u, v[: v.size - u.size]])

    def update(self, z, u, y) -> np.ndarray:
        """The next :math:`(z, v)` after the input ``u`` and the next readings ``y`` (in the units
        of the equation; for the rod measured from the middle)."""
        if not self.small.system.input_space.contains(np.ravel(np.asarray(u, float))):
            raise ValueError(f"{u} is not an input of this system (in the units of the equation)")
        n, v = self.small.patterns, self._shift(z, u)
        slow = self.estimator.update(np.asarray(z, float)[:n], u, self._slow_reading(y, v))
        return np.concatenate([slow, v])

    def start(self, past, y) -> RunningEstimate:
        """Start an estimate from the last inputs ``past``, newest first, and one reading."""
        return RunningEstimate(self, past, y)

    def as_abstraction(self) -> Abstraction:
        """The :class:`~ddma.core.Abstraction` from the equation with its estimator to
        ``system``: an approximate alternating simulation with the same input and precision
        :attr:`error` (R-0389)."""
        relation = Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(),
            precision=Precision(self.error),
            witness=None,
            interface=SameInput(),
        )
        shared = {
            "assumptions": (
                *self.small.assumptions,
                self.estimator.assumption(),
                Assumption(
                    "reading_error",
                    "every sensor is read at every sampling instant, within its error",
                    parameters={"radius": self.reading_error.tolist()},
                ),
            ),
            "sources": (*self.small.sources, *SOURCES),
            "results": tuple(dict.fromkeys((*self.small.results, "R-0349", "R-0257", "R-0389"))),
            "note": "holds from the instant at which the estimate is within its proven error; "
            "first states of the estimate are those that fit a state of the equation; "
            + self.small.note,
        }
        bound = ErrorBound(
            metric="|y_i - y_estimated,i| at the sampling instants, per output", value=self.errors
        )
        return Abstraction(
            EstimatedEquation(self),
            self.system,
            relation,
            (Guarantee(RelationHolds(relation), **shared), Guarantee(bound, **shared)),
            Method(
                "ddma.core.see_small_system",
                SOURCES,
                {
                    "points": list(self.points),
                    "reading_error": self.reading_error.tolist(),
                    "gain": self.estimator.gain.tolist(),
                },
            ),
        )


class RunningEstimate:
    """An estimate during a run. ``state``: :math:`(z, v)`; ``radius``: how wrong :math:`z` is at
    most; ``ready``: whether that is within the proven largest error, from when on the relation, and
    so every guarantee, holds.

    Before that, each reading is used in the way that leaves the smaller error: the gain of the
    estimator, or the reading alone."""

    def __init__(self, seen: SeenSmallSystem, past, y):
        self.seen = seen
        starts = seen.small.system.initial
        v = np.asarray(past, float).reshape(starts.memory, -1)
        if not all(bool(np.all(starts.inputs.contains(u))) for u in v):
            raise ValueError("past must hold the last inputs, newest first")
        self.radius = starts._room * (1 + 1e-9)
        self.state = np.concatenate([starts._made(v), v.ravel()])
        self._take(self.state, y)

    @property
    def ready(self) -> bool:
        """Whether the estimate is within its proven largest error."""
        return bool(np.all(self.radius <= self.seen.estimator.sensor.error_hi))

    def _take(self, state, y):
        """Correct ``state``, known up to ``radius``, by the reading alone if that helps."""
        e = self.seen.estimator
        n = self.seen.small.patterns
        L = _alone(e.C, e.v_rad)
        if L is None or self.ready:
            return
        K = np.eye(n) - L @ e.C
        radius = (np.abs(K) @ self.radius + np.abs(L) @ e.v_rad) * (1 + 1e-9)
        if np.max(radius / e.error) < np.max(self.radius / e.error):
            slow = self.seen._slow_reading(y, state[n:])
            self.radius = radius
            self.state = np.concatenate([state[:n] + L @ (slow - e.C @ state[:n]), state[n:]])

    def observe(self, u, y) -> np.ndarray:
        """After the input ``u`` was applied, take the next reading; returns ``state``."""
        s, e, n = self.seen, self.seen.estimator, self.seen.small.patterns
        if self.ready:
            self.state = s.update(self.state, u, y)
            self.radius = np.minimum(e.error_after(1, self.radius), e.sensor.error_hi)
            return self.state
        followed, r = s.update(self.state, u, y), e.error_after(1, self.radius)
        # the prediction without the reading, for the case that the reading alone is better
        v = s._shift(self.state, u)
        guess = e.A @ self.state[:n] + e.B @ np.ravel(np.asarray(u, float))
        self.radius = (np.abs(e.A) @ self.radius + e.w_rad) * (1 + 1e-9)
        self.state = np.concatenate([guess, v])
        self._take(self.state, y)
        if np.max(r / e.error) <= np.max(self.radius / e.error):
            self.state, self.radius = followed, r
        return self.state


def _alone(V, r):
    """A gain with which the readings alone give the slow patterns, or None when they can't."""
    p, n = V.shape
    if n == 0 or p < n or np.linalg.matrix_rank(V) < n:  # older NumPy: no rank without rows
        return None
    if n == 1:  # the one sensor that shows the pattern best
        with np.errstate(divide="ignore"):
            i = int(np.argmin(r / np.abs(V[:, 0])))
        L = np.zeros((1, p))
        L[0, i] = 1 / V[i, 0]
        return L
    return np.linalg.pinv(V)


def _gains(F, B, V, W, r):
    """Gains to try: none, readings alone, and those of :meth:`LinearEstimator.design`."""
    n, p = V.shape[1], V.shape[0]
    out = [np.zeros((n, p))]
    if p:
        alone = _alone(V, r)
        out += [] if alone is None else [alone]
        if n > 1:  # for one pattern the best gain is one of the two above
            try:
                out.append(LinearEstimator.design(F, B, V, W, r).gain)
            except ValueError:
                pass
    return out


def see_small_system(
    small, points=(), reading_error=0.0, *, gain=None, error=None
) -> SeenSmallSystem:
    """Estimate the slow patterns of a small system from sensors at ``points`` (module docstring).

    - ``small``: from :func:`~ddma.core.small_system`, with at least one slow pattern;
    - ``points``: where the sensors are, in the units of the equation; empty: no sensor, the known
      inputs alone predict the state;
    - ``reading_error``: how wrong a reading is at most, one number or one per sensor;
    - ``gain`` (n, p): how much a reading corrects the estimate; ``0``: not at all after the start.
      Default: of a few gains the one with the smallest proven error at the outputs;
    - ``error``: a larger error of the estimate than needed, one number or one per slow pattern, to
      be ready sooner. With ``gain=0``, or without a sensor, the smallest error is only
      approached, and being ready can take a hundred periods.

    **The default error.** When the default gain is 0 and one reading can show the slow patterns,
    the error of one reading is taken (never less than the smallest error), so the estimate is ready
    with its first reading. For a smaller error after a longer wait give ``error``. When nothing
    disturbs the equation, the smallest error is 0 and never reached; then the error is that of one
    reading, or what the known inputs leave open at the start, whichever is smaller, and the
    estimate is ready at once. When one reading can't show the slow patterns (fewer sensors than
    patterns), the wait remains.

    With one slow pattern the default is the best gain for the error: the largest error is then a
    ratio of two linear functions of the gain, so its minimum lies at no gain or at one sensor
    alone [elementary]."""
    n, N = small.patterns, small.memory
    if n < 1:
        raise ValueError("without a slow pattern there is nothing to estimate")
    points = tuple(float(x) for x in np.ravel(points))
    noise = np.broadcast_to(np.asarray(reading_error, float), (len(points),)).copy()
    if not np.all(np.isfinite(noise)) or np.any(noise < 0):
        raise ValueError("reading_error must be finite and not negative")
    T = small.system
    values, value_errors = np.zeros((0, T.n_x)), np.zeros(0)
    if points:
        values, value_errors = small.outputs_at(points)
    F, B, V = T.A[:n, :n], T.B[:n], values[:, :n]
    starts = T.initial
    room = starts._room
    # what disturbs the slow patterns, and room for the rounding errors of the estimate
    tiny = 1e-13 * (starts.size + (0.0 if starts.push is None else starts.push))
    W = (np.zeros(n) if T.disturbance is None else T._w_box()[1]) + (1 - np.diag(F)) * tiny
    r = noise + value_errors
    out = np.abs(T.C[:, :n])
    if gain is None:
        tried = []
        for L in _gains(F, B, V, W, r):
            try:
                tried.append(LinearEstimator(F, B, V, L, W, r))
            except ValueError:
                continue
        estimator = min(tried, key=lambda e: float(np.max(out @ e.error)))
    else:
        L = np.broadcast_to(np.asarray(gain, float), (n, len(points)))
        estimator = LinearEstimator(F, B, V, L, W, r)
    alone = _alone(V, r)
    # nearly nothing disturbs the equation
    still = np.max(out @ estimator.error) <= max(1e-6 * np.max(out @ room), 10 * np.max(out @ tiny))
    waits = gain is None and alone is not None and not np.any(estimator.gain)
    if error is None and (still or waits):
        # the smallest error is only approached: take what is known at the start
        known = [room]
        if alone is not None:  # the second part is 0 up to rounding
            known.append(np.abs(alone) @ r + np.abs(np.eye(n) - alone @ V) @ room)
        error, least = min(known, key=lambda v: float(np.max(out @ v))), estimator.error
        if np.any(estimator.gain):  # the patterns mix: only a multiple surely stays
            error = least * max(1.0, float(np.max(error / least)))
        error = np.maximum(error, least) * (1 + 3e-9)
    if error is not None:
        estimator = LinearEstimator(F, B, V, estimator.gain, W, r, error=error)
    eps = estimator.sensor.error_hi
    most = T.state_space.box_hull().hi[:n] + eps
    held = np.abs(T.input_space.box_hull().hi), np.abs(T.input_space.box_hull().lo)
    lo, hi = estimator.next_estimates(most, most, most, most, np.maximum(*held))
    jump = np.max((hi - lo) / 2, axis=0) * (1 + 1e-12)
    system = LinearSystem(
        T.A,
        T.B,
        state_space=ProductSet((Box(-most, most), *(T.input_space,) * N)),
        input_space=T.input_space,
        E=np.eye(T.n_x, n),
        disturbance=Box(-jump, jump),
        C=T.C,
        output_space=T.output_space,
        initial=replace(starts, push=eps if starts.push is None else starts.push + eps),
        time=T.time,
        name=f"{T.name}, estimated from {len(points)} sensors",
    )
    return SeenSmallSystem(
        small, points, noise, values, value_errors, estimator, system, out @ eps + small.errors
    )
