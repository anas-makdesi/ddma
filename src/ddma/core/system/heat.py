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
from .timedomain import DiscreteTime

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
    - ``rest(j)``: a bound on :math:`\\sum_{k \\ge K} \\max_i |V_{ik}|\\, s_k f_k^j` for
      :math:`j \\ge 1`, where also :math:`|g_k u| \\le s_k` for every input :math:`u`.
    """

    decay: np.ndarray
    steady: np.ndarray
    values: np.ndarray
    size: np.ndarray
    gain: np.ndarray
    rest: Callable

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

    @property
    def n_patterns(self) -> int:
        """The number K of listed patterns."""
        return int(self.decay.size)


@dataclass(frozen=True, eq=False)
class RodState:
    """A temperature profile, given by how it came about: ``start`` (P,), the profile some periods
    ago, constant on P equal pieces of the rod, and ``inputs`` (k,), the inputs of the k periods
    since then, oldest first. All values are measured from the middle of the range. The profile
    itself is exact; only its evaluation needs a sum (:meth:`HeatedRod.output`)."""

    start: np.ndarray
    inputs: tuple = ()

    def __post_init__(self):
        a = np.atleast_1d(np.asarray(self.start, float)).copy()
        if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
            raise ValueError("start must be a list of finite temperatures")
        a.setflags(write=False)
        object.__setattr__(self, "start", a)
        object.__setattr__(self, "inputs", tuple(float(u) for u in self.inputs))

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
    False for a start whose jumps are more than about 400,000 times the half range."""

    half_range: float
    inputs: object
    steps: int = 0

    def contains(self, x) -> bool:
        """Whether the start is allowed, only allowed inputs were used, and the state is at least
        ``steps`` periods old."""
        if not isinstance(x, RodState) or x.steps < self.steps:
            return False
        if not all(self.inputs.contains([u]) for u in x.inputs):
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
    - ``points``: where the temperature matters, in :math:`(0, L]`; default the insulated end.

    A system with point dynamics and no disturbance: the state is a :class:`RodState`, the input
    and the outputs (one per point) are measured from :attr:`middle`. ``warm_up``: the number of
    periods that have passed at the first state (:func:`~ddma.core.small_system` sets it: its small
    system knows the last inputs, so they must exist)."""

    length: float
    diffusivity: float
    period: float
    temperatures: tuple
    inputs: object
    points: tuple | None = None
    warm_up: int = 0
    name: str = "heated rod"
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
        m, d = self.middle, self.half_range
        V = Box(U.lo - m, U.hi - m) if isinstance(U, Box) else FiniteSet(U.points - m)
        n = len(pts)
        for key, value in (
            ("state_space", RodProfiles(d, V)),
            ("input_space", V),
            ("output_space", Box(np.full(n, -np.inf), np.full(n, np.inf))),
            ("initial", RodProfiles(d, V, self.warm_up)),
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
        """The profile one period later with the heated end held at ``u``, exactly."""
        if w is not None and np.size(w):
            raise ValueError("this rod has no disturbance")
        u = np.ravel(np.asarray(u, float))
        if u.size != 1 or not self.input_space.contains(u):
            raise ValueError(f"{u} is not an input of this rod (values from the middle)")
        return RodState(x.start, (*x.inputs, float(u[0])))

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
        k, _, f = self._modes
        last = x.inputs[-1]
        # measured from the profile that the last input would lead to: every pattern then has a
        # factor f, and the sum converges fast
        c = self.pattern_sizes(RodState(x.start, x.inputs[:-1]), k.size) - 2 / _mu(k) * last
        return last + np.sin(np.outer(z, _mu(k))) @ (f * c)

    def pattern_sizes(self, x: RodState, count: int) -> np.ndarray:
        """The sizes :math:`c_0, \\dots` of the slowest ``count`` patterns in the state."""
        k = np.arange(int(count))
        mu = _mu(k)
        f = np.exp(-self._q * (2 * k + 1.0) ** 2)
        c = _sizes(x.start, k)
        for u in x.inputs:
            c = f * c + (1 - f) * 2 / mu * u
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

    @property
    def _modes(self) -> tuple:
        """``(k, mu, f)`` of the listed patterns: as many as matter after one period."""
        K = max(2, int(np.ceil((np.sqrt(-np.log(REST) / self._q) - 1) / 2)) + 1)
        if K > MAX_PATTERNS:
            raise ValueError(
                f"the period is so short that {K} patterns matter after one period "
                f"(the limit is {MAX_PATTERNS}); choose a longer period"
            )
        k = np.arange(K)
        return k, _mu(k), np.exp(-self._q * (2 * k + 1.0) ** 2)

    def patterns(self, at_least: int = 1) -> PatternExpansion:
        """The rod as a :class:`PatternExpansion`, with at least ``at_least`` listed patterns.

        Sizes: a profile in the range has :math:`|c_k| = 2 |\\int_0^1 y \\sin(\\mu_k z)\\,dz| \\le
        2 d \\cdot \\tfrac{2}{\\pi} = 4 d / \\pi`, because :math:`|\\sin(\\mu_k z)|` has the
        mean :math:`2 / \\pi` on :math:`[0, 1]`. The bound stays true, since
        :math:`c_k^+` lies between :math:`c_k` and :math:`\\tfrac{2}{\\mu_k} u`, and
        :math:`\\tfrac{2}{\\mu_k} |u| \\le \\tfrac{4}{\\pi} d` [elementary]. Held at 1, the heated
        end brings every point to 1. ``size`` is a relative 1e-9 larger, against rounding."""
        K = max(self._modes[0].size, int(at_least))
        k = np.arange(K)
        mu, d = _mu(k), self.half_range
        size = SIZE * d
        return PatternExpansion(
            decay=np.exp(-self._q * (2 * k + 1.0) ** 2),
            steady=(2 / mu)[:, None],
            values=np.sin(np.outer(np.array(self.points) / self.length, mu)),
            size=np.full(K, size),
            gain=np.ones((len(self.points), 1)),
            rest=lambda j: size * self._rest(K, j),
        )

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
        }


def _mu(k):
    return (np.asarray(k, float) + 0.5) * np.pi


def _sizes(pieces, k):
    """Sizes of the patterns ``k`` in a profile that is constant on equal pieces: the integrals
    of :math:`2 y(z) \\sin(\\mu_k z)` over :math:`[0, 1]`."""
    mu = _mu(k)
    cos = np.cos(np.outer(mu, np.linspace(0, 1, pieces.size + 1)))
    cos[:, -1] = 0.0  # cos(mu_k) = 0
    return 2 * ((cos[:, :-1] - cos[:, 1:]) @ pieces) / mu
