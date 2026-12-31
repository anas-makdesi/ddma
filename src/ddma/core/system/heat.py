"""A rod that is heated at one end, as a system whose state is a whole temperature profile.

**Example.** One end of a rod is held at 15 or 25 degrees, chosen once per period; no heat leaves
through the other end. The temperature :math:`y(t, x)` obeys the heat equation

.. math:: \\partial_t y = \\sigma\\, \\partial_{xx} y, \\qquad y(t, 0) = u_k \\ \\text{ for }
          k\\tau \\le t < (k + 1) \\tau, \\qquad \\partial_x y(t, L) = 0 .

A state is a temperature for every point :math:`x \\in (0, L]`, so there are infinitely many
numbers. :class:`HeatedRod` describes this system by its length, diffusivity, period, range of
temperatures and inputs. :func:`~ddma.core.small_system` then finds a small linear system for it,
with a proven error.

**Patterns.** With :math:`\\mu_k = (k + \\tfrac12) \\pi`, a profile is a sum of patterns
:math:`c_k \\sin(\\mu_k x / L)`, and a period changes each size on its own:

.. math:: c_k^+ = f_k c_k + (1 - f_k) \\tfrac{2}{\\mu_k} u, \\qquad
          f_k = e^{-\\sigma \\tau \\mu_k^2 / L^2} .

This is the separation of variables of every textbook on the heat equation [elementary].
:class:`PatternExpansion` holds these numbers and a bound on all patterns that are not listed. It is
what a rule for small systems reads, so another linear equation with such patterns (a plate, a rod
heated at both ends) only has to give its own expansion.

**A heater that is not exact.** With ``heater_error`` :math:`\\delta` the heated end has the
temperature :math:`u_k + w(t)` with an unknown :math:`|w(t)| \\le \\delta`, which may change at any
time, also within a period. The equation is linear, so a profile is the one without heater errors
plus what the errors have added. They push pattern :math:`k` by at most :math:`(1 - f_k)
\\tfrac{2}{\\mu_k} \\delta` per period, and by at most :math:`\\tfrac{2}{\\mu_k} \\delta` over all
periods together [elementary].

**Units.** The user gives temperatures in degrees. Inside, all of them are measured from the middle
of the range (:attr:`HeatedRod.middle`): with 15 to 25 degrees the inputs of the system are
:math:`\\pm 5`. :meth:`HeatedRod.degrees` translates back.

Rounding errors are not bounded. The class design is new (no published source). Python only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..bound.dynamics import PointDynamics
from ..geometry.sets import Box, FiniteSet
from .systems import _SignatureMixin
from .timedomain import DiscreteTime, Uncertainty

__all__ = ["HeatedRod", "PatternExpansion", "RodProfiles", "RodState"]

#: patterns that a rod lists at most (reached when a period is extremely short)
MAX_PATTERNS = 200_000
#: what the patterns that are not listed may still contribute, relative to the largest size
REST = 1e-17
#: largest size of a pattern of a profile with values up to 1: 4 / pi, and a little more, so that
#: rounding does not put a state with exactly this size outside
SIZE = 4 / np.pi * (1 + 1e-9)


@dataclass(frozen=True, eq=False)
class PatternExpansion:
    """A linear system with infinitely many states, written in patterns that do not mix:

    .. math:: c_k^+ = f_k c_k + (1 - f_k) g_k u, \\qquad y_i = \\sum_k V_{ik} c_k, \\qquad
              |c_k| \\le s_k, \\qquad k = 0, 1, \\dots

    for ``K`` listed patterns, slowest first, and a bound on the others.

    - ``decay`` (K,): :math:`f_k \\in [0, 1)`;
    - ``steady`` (K, m): :math:`g_k`, the size a pattern reaches when an input is held at 1;
    - ``values`` (p, K): :math:`V_{ik}`, pattern ``k`` at output ``i``;
    - ``size`` (K,): :math:`s_k`, with :math:`|f_k c + (1 - f_k) g_k u| \\le s_k` for every
      :math:`|c| \\le s_k` and every input :math:`u` of the system;
    - ``gain`` (p, m): :math:`G`, the output when an input is held at 1 for ever,
      :math:`G = \\sum_k V_{\\cdot k} g_k`;
    - ``push`` (K,), optional: :math:`q_k`. An unknown disturbance adds at most
      :math:`(1 - f_k) q_k` to pattern :math:`k` in a period, so at most :math:`q_k` in all periods
      together. The sizes :math:`s_k` are those without the disturbance;
    - ``pushed(n)``, optional, with ``push``: per output, a bound on what the disturbance of all
      periods together adds through the patterns :math:`k \\ge n`;
    - ``rest(j)``: a bound on :math:`\\sum_{k \\ge K} \\max_i |V_{ik}|\\, s_k f_k^j` for
      :math:`j \\ge 1`, where also :math:`|g_k u| \\le s_k` for every input :math:`u`.
    """

    decay: np.ndarray
    steady: np.ndarray
    values: np.ndarray
    size: np.ndarray
    gain: np.ndarray
    rest: Callable
    push: np.ndarray | None = None
    pushed: Callable | None = None

    def __post_init__(self):
        f = np.asarray(self.decay, float).reshape(-1)
        g, V, G = (
            np.atleast_2d(np.asarray(a, float)) for a in (self.steady, self.values, self.gain)
        )
        s = np.asarray(self.size, float).reshape(-1)
        K, (p, m) = f.size, G.shape
        if g.shape != (K, m) or V.shape != (p, K) or s.shape != (K,):
            raise ValueError(
                f"shapes do not fit: decay {f.shape}, steady {g.shape}, values {V.shape}, "
                f"size {s.shape}, gain {G.shape}"
            )
        if not (np.all(f >= 0) and np.all(f < 1) and np.all(np.diff(f) <= 0)):
            raise ValueError("decay must lie in [0, 1), the slowest pattern first")
        if not (np.all(np.isfinite(s)) and np.all(s >= 0)):
            raise ValueError("size must be finite and not negative")
        for name, v in zip(("decay", "steady", "values", "size", "gain"), (f, g, V, s, G)):
            object.__setattr__(self, name, v)
        if (self.push is None) != (self.pushed is None):
            raise ValueError("push and pushed go together")
        if self.push is not None:
            q = np.asarray(self.push, float).reshape(-1)
            if q.shape != (K,) or not (np.all(np.isfinite(q)) and np.all(q >= 0)):
                raise ValueError("push needs one finite number >= 0 per pattern")
            object.__setattr__(self, "push", q)

    @property
    def n_patterns(self) -> int:
        """The number K of listed patterns."""
        return int(self.decay.size)


@dataclass(frozen=True, eq=False)
class RodState:
    """A temperature profile, given by how it came about: ``start`` (P,), the profile some periods
    ago, constant on P equal pieces of the rod, and ``inputs`` (k,), the inputs of the k periods
    since then, oldest first. All values are measured from the middle of the range. The profile
    itself is exact; only its evaluation needs a sum (:meth:`HeatedRod.output`).

    ``pushes``: the errors of the heater, for every input a tuple of values, each held for an equal
    part of that period (``()``: none)."""

    start: np.ndarray
    inputs: tuple = ()
    pushes: tuple = ()

    def __post_init__(self):
        a = np.atleast_1d(np.asarray(self.start, float)).copy()
        if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
            raise ValueError("start must be a list of finite temperatures")
        a.setflags(write=False)
        object.__setattr__(self, "start", a)
        object.__setattr__(self, "inputs", tuple(float(u) for u in self.inputs))
        w = tuple(tuple(float(v) for v in np.ravel(p)) or (0.0,) for p in self.pushes)
        if w and len(w) != len(self.inputs):
            raise ValueError("pushes needs one entry per input")
        object.__setattr__(self, "pushes", w)

    @property
    def heater(self) -> list:
        """Per period, oldest first, the values that the heated end really had."""
        w = self.pushes or ((0.0,),) * len(self.inputs)
        return [tuple(u + v for v in p) for u, p in zip(self.inputs, w)]

    @property
    def steps(self) -> int:
        """The number of periods since ``start``."""
        return len(self.inputs)


@dataclass(frozen=True, eq=False)
class RodProfiles:
    """The profiles that can be there ``steps`` periods after a start, with inputs from ``inputs``.
    All values are measured from the middle.

    A start is a profile with values in ``[-half_range, half_range]``, or any other one whose
    patterns are not larger than such a profile can make them: :math:`|c_k| \\le 4 d / \\pi` for all
    :math:`k`, with :math:`d` the half range (a relative 1e-9 more, against rounding). This larger
    set is never left, whatever the inputs (:meth:`HeatedRod.patterns`), so ``steps = 0`` gives all
    states of the rod.

    The set holds more profiles than a :class:`RodState` can describe (its starts are constant on
    pieces). :meth:`contains` answers for a :class:`RodState`, from the way it came about; it says
    False for a start whose jumps are more than about 400,000 times the half range.

    ``heater_error``: errors of the heater up to this size may have been added in every period, also
    in all periods before the start."""

    half_range: float
    inputs: object
    steps: int = 0
    heater_error: float = 0.0

    def contains(self, x) -> bool:
        """Whether the start is allowed, only allowed inputs were used, and the state is at least
        ``steps`` periods old."""
        if not isinstance(x, RodState) or x.steps < self.steps:
            return False
        if not all(self.inputs.contains([u]) for u in x.inputs):
            return False
        if any(abs(v) > self.heater_error for p in x.pushes for v in p):
            return False
        d, p = self.half_range, x.start
        if np.all(np.abs(p) <= d * (1 + 1e-9)):
            return True
        # |c_k| <= 2 / mu_k (|p_1| + sum of the jumps), which is below 4 d / pi for large k
        jumps = abs(p[0]) + np.abs(np.diff(p)).sum()
        count = np.ceil(jumps / (2 * d)) + 1
        if count > MAX_PATTERNS:  # too many patterns to look at: not known to be allowed
            return False
        blocks = range(0, int(count), 1000)
        return all(
            np.all(np.abs(_sizes(p, np.arange(a, min(a + 1000, int(count))))) <= SIZE * d)
            for a in blocks
        )

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, RodProfiles)
            and other.half_range == self.half_range
            and other.steps == self.steps
            and other.heater_error == self.heater_error
            and other.inputs == self.inputs
        )

    def __hash__(self) -> int:
        return hash(("RodProfiles", self.half_range, self.steps))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "rod_profiles",
            "half_range": float(self.half_range),
            "inputs": self.inputs.to_dict(),
            "steps": int(self.steps),
            **({"heater_error": float(self.heater_error)} if self.heater_error else {}),
        }


@dataclass(frozen=True, eq=False)
class HeatedRod(_SignatureMixin):
    """A rod heated at the end :math:`x = 0` and insulated at :math:`x = L`, seen once per period
    (module docstring).

    - ``length`` :math:`L`, ``diffusivity`` :math:`\\sigma` and ``period`` :math:`\\tau`, in units
      that fit together (for example m, m²/s, s);
    - ``temperatures``: ``(lowest, highest)``, the range in which every start profile lies;
    - ``inputs``: the temperatures the heated end can take, a list of values, or a
      :class:`~ddma.core.Box` for a whole interval. They must lie in ``temperatures``;
    - ``points``: where the temperature matters, in :math:`(0, L]`; default the insulated end;
    - ``heater_error`` :math:`\\delta`: the heated end may be up to this much hotter or colder than
      its input at any time (module docstring). ``temperatures`` need not include it.

    A system with point dynamics, whose disturbance is the error of the heater: the state is a
    :class:`RodState`, the input and the outputs (one per point) are measured from :attr:`middle`.
    ``warm_up``: the number of periods that have passed at the first state
    (:func:`~ddma.core.small_system` sets it: its small system knows the last inputs, so they must
    exist)."""

    length: float
    diffusivity: float
    period: float
    temperatures: tuple
    inputs: object
    points: tuple | None = None
    warm_up: int = 0
    name: str = "heated rod"
    heater_error: float = 0.0
    state_space: object = field(default=None, init=False)
    input_space: object = field(default=None, init=False)
    output_space: object = field(default=None, init=False)
    initial: object = field(default=None, init=False)
    time: object = field(default=None, init=False)
    disturbance: object = field(default=None, init=False)
    measurement_noise: object = field(default=None, init=False)

    #: made from the other fields (:func:`ddma.core.compose` compares those)
    derived_fields = ("state_space", "input_space", "output_space", "initial", "time")

    def __post_init__(self):
        for key in ("length", "diffusivity", "period"):
            v = float(getattr(self, key))
            if not 0 < v < np.inf:
                raise ValueError(f"{key} must be positive and finite")
            object.__setattr__(self, key, v)
        lo, hi = (float(t) for t in self.temperatures)
        if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
            raise ValueError("temperatures must be (lowest, highest), finite and different")
        object.__setattr__(self, "temperatures", (lo, hi))
        U = self.inputs
        if not isinstance(U, (Box, FiniteSet)):
            U = FiniteSet(np.ravel(U))
        hull = U.box_hull()
        if hull.dim != 1:
            raise ValueError("the rod has one input, the temperature of the heated end")
        if hull.lo[0] < lo or hull.hi[0] > hi:
            raise ValueError(
                f"the inputs reach from {hull.lo[0]:g} to {hull.hi[0]:g}, outside of the range "
                f"{lo:g} to {hi:g}: widen temperatures, because the rod can get that hot or cold"
            )
        object.__setattr__(self, "inputs", U)
        pts = (self.length,) if self.points is None else np.ravel(self.points)
        pts = tuple(float(x) for x in pts)
        if not pts or not all(0 < x <= self.length for x in pts):
            raise ValueError(
                "points must lie in (0, length]; at 0 the temperature is the input itself"
            )
        object.__setattr__(self, "points", pts)
        if int(self.warm_up) != self.warm_up or self.warm_up < 0:
            raise ValueError("warm_up must be a number of periods")
        object.__setattr__(self, "warm_up", int(self.warm_up))
        delta = float(self.heater_error)
        if not 0 <= delta < np.inf:
            raise ValueError("heater_error must be finite and not negative")
        object.__setattr__(self, "heater_error", delta)
        m, d = self.middle, self.half_range
        V = Box(U.lo - m, U.hi - m) if isinstance(U, Box) else FiniteSet(U.points - m)
        n = len(pts)
        for key, value in (
            ("state_space", RodProfiles(d, V, 0, delta)),
            ("input_space", V),
            ("output_space", Box(np.full(n, -np.inf), np.full(n, np.inf))),
            ("initial", RodProfiles(d, V, self.warm_up, delta)),
            ("disturbance", Uncertainty(Box([-delta], [delta])) if delta else None),
            ("time", DiscreteTime(period=self.period)),
        ):
            object.__setattr__(self, key, value)

    # -- units --------------------------------------------------------------------------
    @property
    def middle(self) -> float:
        """The middle of the range of temperatures: 20 for 15 to 25 degrees."""
        return (self.temperatures[0] + self.temperatures[1]) / 2

    @property
    def half_range(self) -> float:
        """The largest distance :math:`d` from the middle: 5 for 15 to 25 degrees."""
        lo, hi = self.temperatures
        return max(hi - self.middle, self.middle - lo)

    def degrees(self, y):
        """Temperatures for values measured from the middle (inputs, outputs)."""
        return self.middle + np.asarray(y, float)

    def from_middle(self, temperature):
        """Values measured from the middle for temperatures in degrees."""
        return np.asarray(temperature, float) - self.middle

    # -- states -------------------------------------------------------------------------
    def profile(self, temperatures) -> RodState:
        """The state with these temperatures in degrees on equal pieces of the rod, heated end
        first (one number: the same temperature everywhere)."""
        x = RodState(self.from_middle(temperatures))
        given, (lo, hi) = np.asarray(temperatures, float), self.temperatures
        if np.any(given < lo) or np.any(given > hi):
            raise ValueError(f"a start profile must lie in the range {self.temperatures}")
        return x

    def at_rest(self, temperature: float, steps: int | None = None) -> RodState:
        """The state in which the whole rod has the temperature of one input for so long that the
        last ``steps`` inputs were this one too (default :attr:`warm_up`)."""
        u = float(self.from_middle(temperature))
        if not self.input_space.contains([u]):
            raise ValueError(f"{temperature:g} is not an input of this rod")
        return RodState([u], (u,) * (self.warm_up if steps is None else int(steps)))

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics."""
        return (PointDynamics,)

    def step(self, x: RodState, u, w=None) -> RodState:
        """The profile one period later with the heated end held at ``u``, exactly. ``w``: the error
        of the heater, one value, or several that are each held for an equal part of the period."""
        w = () if w is None else tuple(np.ravel(np.asarray(w, float)))
        if w and not self.heater_error:
            raise ValueError("this rod has no disturbance")
        if not all(abs(v) <= self.heater_error for v in w):
            raise ValueError(f"the heater is wrong by at most {self.heater_error:g}")
        u = np.ravel(np.asarray(u, float))
        if u.size != 1 or not self.input_space.contains(u):
            raise ValueError(f"{u} is not an input of this rod (values from the middle)")
        pushes = ()
        if w or x.pushes:
            pushes = (*(x.pushes or ((0.0,),) * x.steps), w or (0.0,))
        return RodState(x.start, (*x.inputs, float(u[0])), pushes)

    def output_map(self, x: RodState) -> np.ndarray:
        """:math:`H(x)`: the temperatures at :attr:`points`, measured from the middle."""
        return self.profile_at(x, self.points)

    def profile_at(self, x: RodState, points) -> np.ndarray:
        """The temperatures of the state at any ``points`` in :math:`(0, L]`, measured from the
        middle: from the pieces of the start, or from the sum of all patterns when at least one
        period has passed (what is left out is near the rounding error, at most about 1e-13 of the
        range)."""
        z = np.ravel(np.asarray(points, float)) / self.length
        if not np.all((z > 0) & (z <= 1)):
            raise ValueError("points must lie in (0, length]")
        P = x.start.size
        if not x.steps:
            return x.start[np.minimum((z * P).astype(int), P - 1)]
        parts = x.heater[-1]
        k, mu, f = self._modes(len(parts))
        last = parts[-1]
        # measured from the profile that the last value would lead to: every pattern then has a
        # factor f, and the sum converges fast
        before = RodState(x.start, x.inputs[:-1], x.pushes[:-1])
        c = self.pattern_sizes(before, k.size)
        for v in parts[:-1]:
            c = f * c + (1 - f) * 2 / mu * v
        c = c - 2 / mu * last
        return last + np.sin(np.outer(z, mu)) @ (f * c)

    def pattern_sizes(self, x: RodState, count: int) -> np.ndarray:
        """The sizes :math:`c_0, \\dots` of the slowest ``count`` patterns in the state."""
        k = np.arange(int(count))
        mu = _mu(k)
        c = _sizes(x.start, k)
        for parts in x.heater:
            f = np.exp(-self._q / len(parts) * (2 * k + 1.0) ** 2)
            for v in parts:
                c = f * c + (1 - f) * 2 / mu * v
        return c

    # -- patterns -----------------------------------------------------------------------
    @property
    def _q(self) -> float:
        """The slowest pattern shrinks by :math:`e^{-q}` per period, number k by
        :math:`e^{-(2k + 1)^2 q}`."""
        return self.diffusivity * self.period * np.pi**2 / (4 * self.length**2)

    def _rest(self, K: int, j: int) -> float:
        """A bound on :math:`\\sum_{k \\ge K} f_k^j`: the exponents :math:`(2k + 1)^2` grow by at
        least :math:`8 (K + 1)` per pattern, so a geometric series lies above."""
        a = self._q * j
        return float(np.exp(-a * (2 * K + 1.0) ** 2) / -np.expm1(-8 * a * (K + 1)))

    def _modes(self, parts: int = 1) -> tuple:
        """``(k, mu, f)`` of the listed patterns: as many as matter after one period, or after
        one of ``parts`` equal parts of it."""
        q = self._q / parts
        K = max(2, int(np.ceil((np.sqrt(-np.log(REST) / q) - 1) / 2)) + 1)
        if K > MAX_PATTERNS:
            raise ValueError(
                f"the period is so short that {K} patterns matter after one period "
                f"(the limit is {MAX_PATTERNS}); choose a longer period"
            )
        k = np.arange(K)
        return k, _mu(k), np.exp(-q * (2 * k + 1.0) ** 2)

    def patterns(self, at_least: int = 1) -> PatternExpansion:
        """The rod as a :class:`PatternExpansion`, with at least ``at_least`` listed patterns.

        Sizes: a profile in the range has :math:`|c_k| = 2 |\\int_0^1 y \\sin(\\mu_k z)\\,dz| \\le
        2 d \\cdot \\tfrac{2}{\\pi} = 4 d / \\pi`, because :math:`|\\sin(\\mu_k z)|` has the
        mean :math:`2 / \\pi` on :math:`[0, 1]`. The bound stays true, since
        :math:`c_k^+` lies between :math:`c_k` and :math:`\\tfrac{2}{\\mu_k} u`, and
        :math:`\\tfrac{2}{\\mu_k} |u| \\le \\tfrac{4}{\\pi} d` [elementary]. Held at 1, the heated
        end brings every point to 1. ``size`` is a relative 1e-9 larger, against rounding."""
        K = max(self._modes()[0].size, int(at_least))
        k = np.arange(K)
        mu, d = _mu(k), self.half_range
        size, delta = SIZE * d, self.heater_error
        return PatternExpansion(
            decay=np.exp(-self._q * (2 * k + 1.0) ** 2),
            steady=(2 / mu)[:, None],
            values=np.sin(np.outer(np.array(self.points) / self.length, mu)),
            size=np.full(K, size),
            gain=np.ones((len(self.points), 1)),
            rest=lambda j: size * self._rest(K, j),
            push=2 / mu * delta if delta else None,
            pushed=(lambda n: delta * self._fast_gain(n)) if delta else None,
        )

    def _fast_gain(self, n: int) -> np.ndarray:
        """Per point, a bound on :math:`\\int_0^\\infty |K_n(t)| dt`, where :math:`K_n` is what a
        unit pulse at the heated end does to the temperature through the patterns :math:`k \\ge n`:
        the most that an error of size 1 can add through them, whatever its course in time.

        :math:`K_n` is the pulse response of the temperature, which is never negative (heat only
        makes warmer), minus the patterns :math:`k < n`. So over any interval the integral is at
        most the growth of the step response plus the integral of what those patterns add up to. It
        is also at most the sum over the patterns :math:`k \\ge n` (both by :func:`_absolute`). At
        the insulated end with :math:`n = 1` it is :math:`4/\\pi - 1`. For about 10
        patterns and more the bound is true but far too large
        [elementary]."""
        out = np.empty(len(self.points))
        for i, x in enumerate(self.points):
            z = x / self.length  # times in units of length^2 / diffusivity
            first = max(z**2 / 200, 1e-6)
            K = max(n + 1, int(np.sqrt(-np.log(REST) / first) / np.pi) + 2)
            mu = _mu(np.arange(K))
            rate, gain = mu**2, 2 / mu * np.sin(mu * z)
            end = 45 / rate[n]
            t = np.geomspace(first, max(end, 2 * first), 1500)
            left = np.exp(-np.outer(t, rate))
            grown = np.maximum(np.diff(1 - left @ gain), 0)  # of the step response
            other = grown + _absolute(t, rate[:n], gain[:n])
            part = np.minimum(_absolute(t, rate[n:], gain[n:]), other)
            early = np.linspace(0, first, 51)  # before the first time
            start = 1 - left[0] @ gain + _absolute(early, rate[:n], gain[:n]).sum()
            rest = np.abs(gain[n:]) @ left[-1, n:]
            out[i] = (start + part.sum() + rest) * (1 + 1e-9)
        return out

    def seen_at(self, points) -> HeatedRod:
        """The same rod with other ``points``, for example those of thermometers."""
        return replace(self, points=points)

    def warmed_up(self, steps: int) -> HeatedRod:
        """The same rod with ``steps`` periods before the first state."""
        return replace(self, warm_up=steps)

    def pattern_state(self, x: RodState, patterns: int, memory: int) -> np.ndarray:
        """What a small system knows of the state: the sizes of its slowest ``patterns`` patterns
        and its last ``memory`` inputs, newest first."""
        if x.steps < memory:
            raise ValueError(f"the state is {x.steps} periods old, the small system needs {memory}")
        last = x.inputs[::-1][:memory]
        return np.concatenate([self.pattern_sizes(x, patterns), last])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            **self._signature_dict(),
            "length": self.length,
            "diffusivity": self.diffusivity,
            "period": self.period,
            "temperatures": list(self.temperatures),
            "points": list(self.points),
            "warm_up": self.warm_up,
            **({"heater_error": self.heater_error} if self.heater_error else {}),
        }


def _absolute(t, rate, gain):
    """Per interval between the times ``t``, a bound on the integral of
    :math:`|\\sum_k g_k \\lambda_k e^{-\\lambda_k t}|`. Where the sum has one sign, shown by its
    value in the middle of the interval and a bound on its slope, the integral is the change of
    :math:`\\sum_k g_k e^{-\\lambda_k t}`; elsewhere every term counts on its own."""
    fall = -np.diff(np.exp(-np.outer(t, rate)), axis=0)
    middle = np.exp(-np.outer((t[:-1] + t[1:]) / 2, rate)) @ (gain * rate)
    slope = np.exp(-np.outer(t[:-1], rate)) @ (np.abs(gain) * rate**2)
    one_sign = np.abs(middle) > slope * np.diff(t) / 2
    return np.where(one_sign, np.abs(fall @ gain), fall @ np.abs(gain))


def _mu(k):
    return (np.asarray(k, float) + 0.5) * np.pi


def _sizes(pieces, k):
    """Sizes of the patterns ``k`` in a profile that is constant on equal pieces: the integrals
    of :math:`2 y(z) \\sin(\\mu_k z)` over :math:`[0, 1]`."""
    mu = _mu(k)
    cos = np.cos(np.outer(mu, np.linspace(0, 1, pieces.size + 1)))
    cos[:, -1] = 0.0  # cos(mu_k) = 0
    return 2 * ((cos[:, :-1] - cos[:, 1:]) @ pieces) / mu
