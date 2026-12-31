"""From which starts is a finished controller safe? A PID or a small state-space controller,
designed in any other tool, checked on a known system, or on one that is known from measurements
only (:mod:`ddma.methods.measured_controller`).

The controller reads :math:`y = H x` at every step, has a memory :math:`\\zeta` (the integral of
the error, a filter, the states of an H-infinity controller) and cuts its command off at the
limits of the motor:

.. math:: v = C\\zeta + D y + d, \\quad u = \\operatorname{sat}(v), \\quad
          \\zeta^+ = \\operatorname{sat}_\\zeta(A\\zeta + B y + b + L(u - v)).

The limits belong to the controller: without them another controller would be checked. ddma tunes
nothing. :func:`check_controller` joins controller and system :math:`x^+ = f(x, u, w)` into one
system without a choice of input, puts a grid on :math:`(x, \\zeta)`, bounds the successors of each
cell by discrete-time mixed monotonicity ([meyer2021interval] Prop. 4.2) and keeps the cells from
which the state stays in the safe set for ever. A finite model with one input is a feedback
refinement as any other ([reissig2017feedback] Def. V.2, Thm. VI.3), so this proves safety of the
real loop. Beside it stands the best controller found on the same cells of :math:`x`.

The slopes of the loop (R-0352, elementary): a cut-off has slope 1 where the command is inside
the limits, 0 where it is outside, and something between on a cell that has both, so

.. math:: \\frac{\\partial x^+}{\\partial (x, \\zeta)} \\in
          \\Big(\\frac{\\partial f}{\\partial x},\\, 0\\Big)
          + \\frac{\\partial f}{\\partial u}\\, [\\underline s, \\overline s]\\, (D H,\\ C).

Limits of the method: exact readings; safety at the instants at which the controller acts, not
between them; the number of cells grows with the states of system and controller together.
See docs/methods/given-controller.md.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import (
    Box,
    Citation,
    DirectOutput,
    DiscreteTime,
    DiscreteTimeSystem,
    Guarantee,
    LinearSystem,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import widen
from .interval_reachability import JacobianBounds, MixedMonotoneReachability

__all__ = [
    "ControlledLoop",
    "ControllerCheck",
    "FinishedController",
    "check_controller",
    "controller_from_control",
    "pid_controller",
]

RESULT = "R-0352"
SOURCES = (
    Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
    Citation("meyer2021interval", "Prop. 4.2, Sec. 10.1"),
)
#: evenly spaced inputs per axis for the best controller on the grid: with one input, with more
INPUT_POINTS = (25, 9)
#: rounding of a sum of products, relative to the sum of their sizes
_ROUNDING = 1e-15


def _matrix(M, rows: int, columns: int, name: str) -> np.ndarray:
    M = np.zeros((rows, columns)) if M is None else np.atleast_2d(np.asarray(M, float))
    if M.shape != (rows, columns):
        raise ValueError(f"{name} must have shape ({rows}, {columns}), got {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{name} must be finite")
    return M


def _vector(v, size: int, name: str) -> np.ndarray:
    v = np.zeros(size) if v is None else np.asarray(v, float).reshape(-1)
    if v.size == 1 and size > 1:
        v = np.full(size, v[0])
    if v.shape != (size,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must hold {size} finite numbers")
    return v


def _limits(limits, size: int, name: str) -> tuple:
    """``(lo, hi)`` of a Box, a pair, one number (symmetric) or None (no limit)."""
    if limits is None:
        return np.full(size, -np.inf), np.full(size, np.inf)
    if hasattr(limits, "lo"):
        lo, hi = limits.lo, limits.hi
    elif np.ndim(limits) == 0:
        lo, hi = -float(limits), float(limits)
    else:
        lo, hi = limits
    lo, hi = (np.broadcast_to(np.asarray(a, float), (size,)).copy() for a in (lo, hi))
    if not np.all(lo <= hi):  # also refuses nan
        raise ValueError(f"{name} needs lower limits that are not above the upper ones")
    return lo, hi


@dataclass(frozen=True, eq=False)
class FinishedController:
    """A controller that is given, not searched for (formulas in the module docstring).

    ``D`` (inputs, readings) is always needed; ``A``, ``B``, ``C`` only with a memory. ``limits``
    and ``memory_limits``: a :class:`~ddma.core.Box`, a pair ``(lo, hi)``, one number for
    :math:`\\pm`, or None for no limit. ``b``, ``d``: constant terms. ``L``: what is fed back to
    the memory while the command is cut off (anti-windup by back-calculation). ``start`` and
    ``start_gain``: the memory when the controller is switched on, ``start + start_gain y`` with
    the first reading ``y`` (default: empty, 0).

    :func:`pid_controller` and :func:`controller_from_control` make one."""

    D: Any
    A: Any = None
    B: Any = None
    C: Any = None
    limits: Any = None
    memory_limits: Any = None
    b: Any = None
    d: Any = None
    L: Any = None
    start: Any = None
    start_gain: Any = None
    name: str = "finished controller"

    def __post_init__(self):
        D = np.atleast_2d(np.asarray(self.D, float))
        n_u, n_y = D.shape
        n = 0 if self.A is None else np.atleast_2d(np.asarray(self.A, float)).shape[0]
        put = lambda name, value: object.__setattr__(self, name, value)  # noqa: E731
        put("D", _matrix(D, n_u, n_y, "D"))
        for name, shape in (
            ("A", (n, n)), ("B", (n, n_y)), ("C", (n_u, n)), ("L", (n, n_u)),
            ("start_gain", (n, n_y)),
        ):  # fmt: skip
            put(name, _matrix(getattr(self, name), *shape, name))
        for name, size in (("b", n), ("d", n_u), ("start", n)):
            put(name, _vector(getattr(self, name), size, name))
        for name, size in (("limits", n_u), ("memory_limits", n)):
            put(name, _limits(getattr(self, name), size, name))

    @property
    def n_u(self) -> int:
        """Number of commands."""
        return self.D.shape[0]

    @property
    def n_y(self) -> int:
        """Number of readings."""
        return self.D.shape[1]

    @property
    def n_memory(self) -> int:
        """Number of states of the controller."""
        return self.A.shape[0]

    def first_memory(self, y) -> np.ndarray:
        """The memory when the controller is switched on, for rows of first readings."""
        y = np.atleast_2d(np.asarray(y, float))
        return np.clip(self.start + y @ self.start_gain.T, *self.memory_limits)

    def answer(self, memory, y) -> tuple:
        """``(u, next memory)`` for rows of memories and readings."""
        memory, y = (np.atleast_2d(np.asarray(a, float)) for a in (memory, y))
        v = memory @ self.C.T + y @ self.D.T + self.d
        u = np.clip(v, *self.limits)
        new = memory @ self.A.T + y @ self.B.T + self.b + (u - v) @ self.L.T
        return u, np.clip(new, *self.memory_limits)

    def as_system(self, period: float | None = None, readings: Box | None = None):
        """The controller as one part of a network (:func:`ddma.core.interconnect`): the state is
        the memory, the input the reading and the output the command of the same instant.

        ``period``: the time between two actions, needed next to parts in continuous time.
        ``readings``: the set of the readings (default: all). Without limits and without a constant
        term ``d`` in the command the result is a :class:`~ddma.core.LinearSystem`. When the first
        memory depends on the first reading (``start_gain``), the start is not known to the part
        alone: every memory within the limits is then a start (:meth:`first_memory` has the rule).
        """
        first = None if self.start_gain.any() else self.first_memory(np.zeros((1, self.n_y)))[0]
        common = dict(
            state_space=Box(*self.memory_limits),
            input_space=Box(np.full(self.n_y, -np.inf), np.full(self.n_y, np.inf))
            if readings is None
            else readings,
            output_space=Box(*self.limits),
            initial=None if first is None else Box(first, first),
            time=DiscreteTime(None if period is None else float(period)),
            name=self.name,
        )
        free = all(np.all(np.isinf(a)) for a in (*self.limits, *self.memory_limits))
        if free and not self.d.any():
            return LinearSystem(self.A, self.B, C=self.C, D=self.D, c=self.b, **common)
        if self.D.any():
            command = DirectOutput(lambda memory, y: self.answer(memory, y)[0], self.D != 0)
        else:  # the command needs the memory only

            def command(memory):
                u = self.answer(memory, np.zeros((1, self.n_y)))[0]
                return u.reshape(*np.shape(memory)[:-1], self.n_u)

        return DiscreteTimeSystem(
            lambda memory, y, w: self.answer(memory, y)[1],
            output_map=command,
            **common,
        )

    def memory_box(self, y_lo, y_hi) -> Box:
        """A box for the memory while the readings stay in ``[y_lo, y_hi]``: the limits where a
        state has two, else what the state can reach from its start (it must forget, and get
        nothing from ``L``). It only says where to put the grid; no proof rests on it."""
        lo, hi = (a.copy() for a in self.memory_limits)
        free = ~(np.isfinite(lo) & np.isfinite(hi))
        if not free.any():
            return Box(lo, hi)
        why = "give memory_limits on both sides, or say with memory= where to put the grid"
        if np.any(np.isfinite(lo[free]) | np.isfinite(hi[free])):
            raise ValueError(f"the memory has a limit on one side only: {why}")
        if self.L[free].any():
            raise ValueError(f"the memory has no limits and its range is not known: {why}")
        A = self.A[np.ix_(free, free)]
        if np.max(np.abs(np.linalg.eigvals(A))) >= 1 - 1e-9:
            raise ValueError(f"the memory has no limits and can grow without end: {why}")
        y_lo, y_hi = np.asarray(y_lo, float), np.asarray(y_hi, float)
        mid, half = 0.5 * (y_lo + y_hi), 0.5 * (y_hi - y_lo)
        centre = (self.start + self.start_gain @ mid)[free]
        spread = (np.abs(self.start_gain) @ half)[free]
        # the states with limits drive the others like further readings
        mid = np.append(mid, 0.5 * (lo[~free] + hi[~free]))
        half = np.append(half, 0.5 * (hi[~free] - lo[~free]))
        B = np.hstack([self.B[free], self.A[np.ix_(free, ~free)]])
        steady = np.linalg.solve(np.eye(len(A)) - A, B @ mid + self.b[free])
        low, high = centre - spread, centre + spread
        power, reach = np.eye(len(A)), np.zeros(len(A))
        for _ in range(100_000):
            reach = reach + np.abs(power @ B) @ half
            power = A @ power
            at = steady + power @ (centre - steady)
            room = reach + np.abs(power) @ spread
            low, high = np.minimum(low, at - room), np.maximum(high, at + room)
            if np.max(np.abs(power)) < 1e-12:
                break
        else:
            raise ValueError(f"the memory forgets too slowly to find its range: {why}")
        little = 1e-9 * (1 + np.abs(low) + np.abs(high))
        lo[free], hi[free] = low - little, high + little
        return Box(lo, hi)

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = {"type": "finished_controller", "name": self.name}
        for name in ("A", "B", "C", "D", "L", "b", "d", "start", "start_gain"):
            out[name] = getattr(self, name).tolist()
        for name in ("limits", "memory_limits"):
            out[name] = [a.tolist() for a in getattr(self, name)]
        return out


def pid_controller(
    kp: float,
    ki: float = 0.0,
    kd: float = 0.0,
    *,
    tau: float,
    limits,
    target: float = 0.0,
    rest_input: float = 0.0,
    rate: bool = False,
    filter_time: float | None = None,
    integral_limits=None,
    tracking_time: float | None = None,
) -> FinishedController:
    """A PID with limits that acts every ``tau``: with the error :math:`e` = ``target`` - reading,

    .. math:: u = \\operatorname{sat}(u_0 + k_p e + k_i I + k_d \\dot e), \\qquad
              I^+ = \\operatorname{sat}(I + \\tau e).

    The integral used at a step holds the errors of the steps before it. ``rest_input`` is
    :math:`u_0`. For the derivative either ``rate=True``: the controller also reads the speed
    :math:`\\dot y` (second reading) and :math:`\\dot e = -\\dot y`; or ``filter_time``
    :math:`T_f \\ge 0`, the difference of the last two errors behind a filter,
    :math:`\\dot e_k = (T_f \\dot e_{k-1} + e_k - e_{k-1}) / (T_f + \\tau)`, which is 0 at the first
    reading. These are the usual formulas (Åström and Murray, Feedback Systems, 2nd ed., eqs.
    (11.16) to (11.18), there with the gain :math:`k_i` inside the integral).

    A PID with an integral needs ``integral_limits`` (on :math:`I`, before the gain), or
    ``tracking_time`` :math:`T_t`, which adds :math:`(\\tau/T_t)(u - v)/k_i` to :math:`I^+` while
    the command :math:`v` is cut off (back-calculation, eq. (11.17) there), or both. ``limits``
    are those of the command.
    """
    tau = float(tau)
    if not tau > 0:
        raise ValueError("tau must be positive")
    if limits is None:
        raise ValueError(
            "give the limits of the command: without them another controller would be checked"
        )
    if ki and integral_limits is None and tracking_time is None:
        raise ValueError("a PID with an integral needs integral_limits or tracking_time")
    if not ki and (integral_limits is not None or tracking_time is not None):
        raise ValueError("integral_limits and tracking_time belong to a PID with ki")
    if kd and rate == (filter_time is not None):
        raise ValueError("a derivative needs either rate=True or filter_time")
    if not kd and filter_time is not None:
        raise ValueError("filter_time belongs to a PID with kd")
    if filter_time is not None and not filter_time >= 0:
        raise ValueError("filter_time must not be negative")
    if tracking_time is not None and not tracking_time >= tau:
        raise ValueError("tracking_time must be at least tau")
    # rows of the memory as (own factor, factor of e, factor in the command, limits, L, start gain)
    memory = []
    gain = float(kp)
    if ki:
        back = 0.0 if tracking_time is None else tau / (float(tracking_time) * ki)
        memory.append((1.0, tau, ki, _limits(integral_limits, 1, "integral_limits"), back, 0.0))
    if filter_time is not None:
        # memory g, a mean of the earlier errors: derivative (e - g) / T, g+ = g + tau (e - g) / T
        T = float(filter_time) + tau
        r = tau / T
        no_limits = _limits(None, 1, "")
        memory.append((1.0 - r, r, -kd / T, no_limits, 0.0, 1.0))
        gain += kd / T
    n, n_y = len(memory), 2 if rate else 1
    own, of_e, out, bounds, back, first = zip(*memory) if n else ((), (), (), (), (), ())
    reads = np.zeros((1, n_y))
    reads[0, 0] = 1.0  # e = target - reads @ y
    of_e, first = np.reshape(of_e, (n, 1)), np.reshape(first, (n, 1))
    D = -gain * reads
    if rate:
        D[0, 1] = -kd
    return FinishedController(
        D,
        np.diag(own) if n else None,
        -of_e @ reads,
        np.reshape(out, (1, n)),
        limits=limits,
        memory_limits=([v[0][0] for v in bounds], [v[1][0] for v in bounds]),
        b=of_e[:, 0] * target,
        d=rest_input + gain * target,
        L=np.reshape(back, (n, 1)),
        start=first[:, 0] * target,
        start_gain=-first @ reads,
        name="PID" if ki and kd else "PI" if ki else "PD" if kd else "P",
    )


def controller_from_control(
    sys, *, limits, tau: float | None = None, target=None, rest_input=None, name: str = "", **kwargs
) -> FinishedController:
    """A controller from python-control: a ``StateSpace`` or ``TransferFunction`` from the reading
    to the command, :math:`u = K y` as ``control.hinfsyn`` returns it, or from the error to the
    command when ``target`` is given, :math:`u = K (\\text{target} - y)`.

    A controller in continuous time needs ``tau``: it then acts every ``tau`` and holds the reading
    in between (the exact solution of its equations for a held reading, which is a controller of
    its own and not the continuous one). One in discrete time has its own period (``dt=True``:
    not stated, ``tau`` is not checked); a gain without states needs none. ``kwargs``:
    ``memory_limits``, ``L``, ``start``, ``start_gain`` of :class:`FinishedController`."""
    import control

    if isinstance(sys, control.TransferFunction):
        sys = control.ss(sys)
    if not isinstance(sys, control.StateSpace):
        raise TypeError("expected a python-control StateSpace or TransferFunction")
    A, B, C, D = (np.asarray(M, float) for M in (sys.A, sys.B, sys.C, sys.D))
    if tau is not None and not float(tau) > 0:
        raise ValueError("tau must be positive")
    if sys.dt is None and A.size:
        raise ValueError("the controller does not say whether its time is continuous (dt=None)")
    if sys.dt == 0:
        if tau is None:
            raise ValueError(
                "a controller in continuous time needs the period tau at which it acts"
            )
        if A.size:
            from ..core.system.exponential import linear_flow

            A, _, B = linear_flow(A, float(tau), c=B)
    elif (
        A.size and tau is not None and sys.dt is not True and not np.isclose(tau, sys.dt, rtol=1e-9)
    ):
        raise ValueError(f"the controller acts every {sys.dt}, not every {tau}")
    n_y, n_u = B.shape[1], C.shape[0]
    b, d = None, _vector(rest_input, n_u, "rest_input")
    if target is not None:
        r = _vector(target, n_y, "target")
        b, d = B @ r, d + D @ r
        B, D = -B, -D
    n = A.shape[0]
    return FinishedController(
        D, A if n else None, B if n else None, C if n else None, limits=limits, b=b, d=d,
        name=name or "state-space controller", **kwargs,
    )  # fmt: skip


def _product(a_lo, a_hi, b_lo, b_hi) -> tuple:
    """Interval product of matrices (k, i, m) and (k, m, j)."""
    a_lo, a_hi = a_lo[..., None], a_hi[..., None]
    b_lo, b_hi = b_lo[:, None], b_hi[:, None]
    all_ = np.stack([a_lo * b_lo, a_lo * b_hi, a_hi * b_lo, a_hi * b_hi])
    return all_.min(axis=0).sum(axis=2), all_.max(axis=0).sum(axis=2)


def _range(M, offset, lo, hi) -> tuple:
    """Range of ``M z + offset`` over rows of boxes, with room for rounding."""
    up, down = np.maximum(M, 0), np.minimum(M, 0)
    room = np.maximum(np.abs(lo), np.abs(hi)) @ np.abs(M).T + np.abs(offset)
    room = _ROUNDING * (M.shape[1] + 2) * room
    return lo @ up.T + hi @ down.T + offset - room, hi @ up.T + lo @ down.T + offset + room


def _cut_slopes(lo, hi, limits) -> tuple:
    """Smallest and largest slope of the cut-off at ``limits`` on the intervals ``[lo, hi]``."""
    inside = (lo >= limits[0]) & (hi <= limits[1])
    outside = (hi < limits[0]) | (lo > limits[1])
    return inside.astype(float), (~outside).astype(float)


def _scaled(M, s_lo, s_hi) -> tuple:
    """Entries of ``diag(s) M`` for slopes ``s`` in [s_lo, s_hi] (k, m) >= 0."""
    a, b = s_lo[:, :, None] * M, s_hi[:, :, None] * M
    return np.minimum(a, b), np.maximum(a, b)


def _slopes_of(system, slopes) -> Callable:
    """``(lo, hi) -> (J_lo, J_hi)`` on boxes of (x, u, w), (k, n_x, n_x + n_u + n_w)."""
    shape = (system.n_x, system.n_x + system.n_u + int(system.n_w or 0))
    if slopes is None and isinstance(system, LinearSystem):
        E = system.E if system.n_w else np.zeros((system.n_x, 0))
        J = np.hstack([system.A, system.B, E])
        slopes = lambda lo, hi: (J, J)  # noqa: E731
    elif slopes is None:
        slopes = getattr(system, "slopes", None)
    if slopes is None:
        raise ValueError(
            "give slopes: limits of the partial derivatives of the system in (x, u, w), as two "
            "matrices or as a function of a box"
        )
    if not callable(slopes):
        J = tuple(np.asarray(a, float) for a in slopes)
        slopes = lambda lo, hi: J  # noqa: E731

    def on(lo, hi):
        out = tuple(
            np.broadcast_to(np.asarray(a, float), (len(lo), *shape)) for a in slopes(lo, hi)
        )
        if not np.all(out[0] <= out[1]):  # also refuses nan
            raise ValueError("the slopes need lower limits that are not above the upper ones")
        return out

    return on


def _pushes(system) -> tuple:
    """The box around the disturbances, ``(lo, hi)``."""
    n_w = int(system.n_w or 0)
    if not n_w:
        return np.zeros(0), np.zeros(0)
    W = None if system.disturbance is None else system.disturbance.support
    if W is None:
        raise ValueError("the disturbance needs a bounded set")
    W = W if hasattr(W, "lo") else W.box_hull()
    return np.asarray(W.lo, float), np.asarray(W.hi, float)


@dataclass(frozen=True, eq=False)
class ControlledLoop:
    """The system in discrete time together with its finished controller: one system with the
    state :math:`(x, \\zeta)` and no choice of input. ``reading``: the matrix :math:`H` (default:
    the whole state is read). ``slopes``: see :func:`check_controller`."""

    system: Any
    controller: FinishedController
    reading: Any = None
    slopes: Any = None
    _on: Callable = field(init=False, repr=False)

    def __post_init__(self):
        s, c = self.system, self.controller
        if not callable(getattr(s, "step", None)) or not getattr(s, "is_discrete_time", True):
            raise TypeError(
                "needs a system in discrete time, one step per action of the controller"
            )
        if getattr(s, "measurement_noise", None) is not None:
            raise ValueError("the system has readings with an error: only exact ones are covered")
        H = (
            np.eye(s.n_x)
            if self.reading is None
            else np.atleast_2d(np.asarray(self.reading, float))
        )
        if H.shape != (c.n_y, s.n_x):
            raise ValueError(
                f"the controller has {c.n_y} readings, so reading must have shape "
                f"({c.n_y}, {s.n_x}), got {H.shape}"
            )
        if c.n_u != s.n_u:
            raise ValueError(f"the controller has {c.n_u} commands, the system {s.n_u} inputs")
        object.__setattr__(self, "reading", H)
        object.__setattr__(self, "_on", _slopes_of(s, self.slopes))

    @property
    def certified(self) -> bool:
        """Whether the limits of the slopes are known to hold (False when the function ``slopes``
        says so with an attribute ``certified = False``)."""
        slopes = self.slopes if self.slopes is not None else getattr(self.system, "slopes", None)
        return bool(getattr(slopes, "certified", True))

    def step(self, z, w=None) -> np.ndarray:
        """The next :math:`(x, \\zeta)` for rows, ``w`` (rows, n_w) the disturbances."""
        z, n = np.atleast_2d(np.asarray(z, float)), self.system.n_x
        u, memory = self.controller.answer(z[:, n:], z[:, :n] @ self.reading.T)
        w = np.zeros((len(z), int(self.system.n_w or 0))) if w is None else w
        return np.hstack([np.asarray(self.system.step(z[:, :n], u, w), float), memory])

    def _commands(self, lo, hi) -> tuple:
        """``K`` and the range of the commands ``K z + d`` before the cut-off."""
        c = self.controller
        K = np.hstack([c.D @ self.reading, c.C])
        return K, *_range(K, c.d, lo, hi)

    def _system_slopes(self, lo, hi, v_lo, v_hi) -> tuple:
        """Limits of the slopes of the system where the commands are ``[v_lo, v_hi]``, cut off."""
        n, limits = self.system.n_x, self.controller.limits
        ends = (
            np.hstack([z[:, :n], np.clip(v, *limits), np.broadcast_to(w, (len(z), w.size))])
            for z, v, w in zip((lo, hi), (v_lo, v_hi), _pushes(self.system))
        )
        return self._on(*ends)

    def _rounding(self, lo, hi) -> np.ndarray:
        """What the rounding of the commands and of the next memory can change in :meth:`step`.
        It counts for large gains, where a small command is the difference of large numbers."""
        c, n = self.controller, self.system.n_x
        size = np.maximum(np.abs(lo), np.abs(hi))
        K, v_lo, v_hi = self._commands(lo, hi)
        v = _ROUNDING * (K.shape[1] + 2) * (size @ np.abs(K).T + np.abs(c.d))
        J = self._system_slopes(lo, hi, v_lo, v_hi)
        J = np.maximum(np.abs(J[0]), np.abs(J[1]))[:, :, n : n + c.n_u]
        moving = _cut_slopes(v_lo, v_hi, c.limits)[1]
        x = np.einsum("kij,kj->ki", J, v * moving)
        M = np.hstack([c.B @ self.reading, c.A])
        cut = np.abs(np.clip(v_lo, *c.limits) - v_lo)
        cut = np.maximum(cut, np.abs(np.clip(v_hi, *c.limits) - v_hi))
        terms = size @ np.abs(M).T + np.abs(c.b) + cut @ np.abs(c.L).T
        memory = _ROUNDING * (M.shape[1] + c.n_u + 2) * terms + v @ np.abs(c.L).T
        return np.hstack([x, memory])

    def slope_limits(self, lo, hi, _u=None) -> JacobianBounds:
        """Limits of the slopes of :meth:`step` on rows of boxes (R-0352)."""
        c, n = self.controller, self.system.n_x
        k, N = lo.shape
        K, v_lo, v_hi = self._commands(lo, hi)
        s_lo, s_hi = _cut_slopes(v_lo, v_hi, c.limits)
        w_lo, w_hi = _pushes(self.system)
        J_lo, J_hi = self._system_slopes(lo, hi, v_lo, v_hi)
        m = c.n_u
        out_lo, out_hi = np.zeros((k, N, N)), np.zeros((k, N, N))
        G = _scaled(K, s_lo, s_hi)
        P = _product(J_lo[:, :, n : n + m], J_hi[:, :, n : n + m], *G)
        out_lo[:, :n], out_hi[:, :n] = P
        out_lo[:, :n, :n] += J_lo[:, :, :n]
        out_hi[:, :n, :n] += J_hi[:, :, :n]
        if c.n_memory:
            M = np.hstack([c.B @ self.reading, c.A])  # M z + b + L (u - v)
            p_lo, p_hi = _range(M, c.b, lo, hi)
            m_lo = m_hi = np.broadcast_to(M, (k, *M.shape))
            if c.L.any():
                # u - v falls with v, with slope s - 1
                cut = [np.clip(v, *c.limits) - v for v in (v_hi, v_lo)]
                a, b = _range(c.L, np.zeros(c.n_memory), *cut)
                p_lo, p_hi = p_lo + a, p_hi + b
                L = np.broadcast_to(c.L, (k, *c.L.shape))
                a, b = _product(L, L, G[0] - K, G[1] - K)
                m_lo, m_hi = m_lo + a, m_hi + b
            t_lo, t_hi = (t[:, :, None] for t in _cut_slopes(p_lo, p_hi, c.memory_limits))
            out_lo[:, n:] = np.minimum(t_lo * m_lo, t_hi * m_lo)
            out_hi[:, n:] = np.maximum(t_lo * m_hi, t_hi * m_hi)
        if not w_lo.size:
            return JacobianBounds(out_lo, out_hi, certified=self.certified)
        zero = np.zeros((k, c.n_memory, w_lo.size))
        W_lo, W_hi = (np.concatenate([J[:, :, n + m :], zero], axis=1) for J in (J_lo, J_hi))
        return JacobianBounds(out_lo, out_hi, W_lo, W_hi, certified=self.certified)

    def leaves(self, starts, safe, *, steps: int = 300, rng=None, runs: int = 2) -> np.ndarray:
        """Which rows of ``starts`` leave the ``safe`` set in a simulated run of ``steps`` steps,
        with the memory as at switching on: under every constant extreme push (up to 64), the
        extreme pushes that follow the sign of a state, and ``runs`` random ones. True is a
        counterexample (up to rounding); False says nothing."""
        x = np.atleast_2d(np.asarray(starts, float))
        rng = np.random.default_rng(0) if rng is None else rng
        first = np.hstack([x, self.controller.first_memory(x @ self.reading.T)])
        lo, hi = _pushes(self.system)
        n, n_w, k = x.shape[1], lo.size, len(x)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        corners = itertools.islice(itertools.product((-1.0, 1.0), repeat=n_w), 64)
        plans = [lambda z, w=mid + half * s: np.tile(w, (k, 1)) for s in map(np.array, corners)]
        if n_w:
            for i, sign in itertools.product(range(n), (-1.0, 1.0)):
                plans.append(lambda z, i=i, g=sign: mid + g * half * np.sign(z[:, [i]]))
            plans += [lambda z: rng.uniform(lo, hi, (k, n_w))] * int(runs)
        out = ~np.asarray(safe.contains(x), bool)
        for push in plans:
            z, going = first, ~out
            for _ in range(int(steps)):
                if not going.any():
                    break
                z = np.where(going[:, None], self.step(z, push(z)), z)
                inside = np.asarray(safe.contains(z[:, :n]), bool)
                out |= going & ~inside
                going &= inside
        return out


@dataclass(eq=False)
class ControllerCheck:
    """The answer of :func:`check_controller`.

    ``starts``: per cell of ``cells`` (the grid on :math:`x`), whether the controller, switched on
    anywhere in this cell, is proven to stay in the safe set for ever. ``game``: the safe pairs of
    state and memory (:class:`ddma.Controller` with one input). ``best``: the controller found on
    the same cells of :math:`x` that may choose an input at every step, None when not asked for.
    It chooses one of finitely many inputs per cell, so it is not a limit: another controller,
    also the given one, can be safe from more starts."""

    loop: ControlledLoop
    cells: Any
    starts: np.ndarray
    game: Any
    best: Any = None

    @property
    def share(self) -> float:
        """Share of the volume of the grid from which the controller is proven safe."""
        return self._volume(self.starts)

    @property
    def best_share(self) -> float | None:
        """The same for the best controller found on the grid."""
        return None if self.best is None else self._volume(self.best.domain)

    def _volume(self, mask) -> float:
        lo, hi = self.cells.cell_boxes(np.arange(self.cells.n_cells))
        size = np.prod(hi - lo, axis=1)
        return float(size[np.asarray(mask, bool).reshape(-1)].sum() / size.sum())

    def _in(self, mask, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        out = np.asarray(self.cells.contains(x), bool).copy()
        if out.any():
            out[out] = np.asarray(mask, bool).reshape(-1)[self.cells.index_of(x[out])]
        return out

    def contains(self, x) -> np.ndarray:
        """Whether the controller, switched on at each row of ``x``, is proven safe."""
        return self._in(self.starts, x)

    def best_contains(self, x) -> np.ndarray:
        """Whether the best controller found on the grid is proven safe from each row of ``x``."""
        if self.best is None:
            raise ValueError("the best controller was not computed (inputs=None)")
        return self._in(self.best.domain, x)

    @property
    def guarantee(self) -> Guarantee:
        """What is proven: the safe set is never left at the instants at which the controller acts,
        from every start in ``starts``."""
        given = getattr(self.loop, "sources", SOURCES), getattr(self.loop, "results", (RESULT,))
        return self._guarantee(self.game, *given)

    @staticmethod
    def _guarantee(controller, sources, results) -> Guarantee:
        import dataclasses

        g = controller.guarantee
        note = "at the instants at which the controller acts, for exact readings"
        return dataclasses.replace(
            g,
            sources=tuple(dict.fromkeys((*g.sources, *sources))),
            results=tuple(dict.fromkeys((*g.results, *results))),
            note="; ".join(x for x in (g.note, note) if x),
        )


def _starting_cells(loop, X, Z, won) -> np.ndarray:
    """Per cell of ``X`` whether the pairs (x, first memory at x) all lie in cells that are won;
    ``won`` (cells of X, cells of Z)."""
    c = loop.controller
    lo, hi = X.cell_boxes(np.arange(X.n_cells))
    gain = c.start_gain @ loop.reading
    a, b = _range(gain, c.start, lo, hi)
    fixed = not gain.any()
    if fixed:
        a = b = np.broadcast_to(c.start, (len(lo), c.n_memory))
    a, b = np.clip(a, *c.memory_limits), np.clip(b, *c.memory_limits)
    z_lo, z_hi = Z.cell_boxes(np.arange(Z.n_cells))
    ok = np.all((a >= z_lo.min(axis=0)) & (b <= z_hi.max(axis=0)), axis=1)
    if fixed:  # one memory: one closed cell that holds it is enough
        holds = np.all((z_lo <= a[0]) & (a[0] <= z_hi), axis=1)
        return ok & won[:, holds].any(axis=1)
    for j in range(Z.n_cells):
        meets = np.all((a <= z_hi[j]) & (z_lo[j] <= b), axis=1)
        ok &= ~meets | won[:, j]
    return ok


def _input_points(inputs, limits, U) -> np.ndarray:
    n_u = limits[0].size
    if isinstance(inputs, str):
        if inputs != "auto":
            raise ValueError('inputs is "auto", a number per axis, points, or None')
        inputs = INPUT_POINTS[0] if n_u == 1 else INPUT_POINTS[1]
    if np.ndim(inputs) == 0:
        lo, hi = limits
        if hasattr(U, "lo"):
            lo, hi = np.maximum(lo, U.lo), np.minimum(hi, U.hi)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise ValueError("the inputs have no limits: give the input points of the comparison")
        axes = [np.linspace(a, b, int(inputs)) for a, b in zip(lo, hi)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, n_u)
    points = np.asarray(inputs, float).reshape(-1, n_u)
    allowed = np.all((points >= limits[0]) & (points <= limits[1]), axis=1) & U.contains(points)
    if not np.all(allowed):
        raise ValueError(
            "the input points of the comparison must lie in the system's inputs and within the "
            f"limits of the controller: {points[~allowed][0].tolist()} does not"
        )
    return points


def check_controller(
    system,
    controller: FinishedController,
    safe,
    cells=None,
    *,
    slopes=None,
    reading=None,
    X: Box | None = None,
    memory_cells=21,
    memory: Box | None = None,
    inputs="auto",
) -> ControllerCheck:
    """From which starts does the finished ``controller`` keep ``system`` in the set ``safe`` for
    ever, and from which would the best controller found on the same grid?

    ``system`` is known, or it is a model learned from measurements: then see
    :mod:`ddma.methods.measured_controller` for what changes.

    Parameters
    ----------
    system : :math:`x^+ = f(x, u, w)`, a :class:`~ddma.core.DiscreteTimeSystem` or
        :class:`~ddma.core.LinearSystem`; one step per action of the controller. Every disturbance
        in the box around its set is covered. Or a model of the next state from measurements of any
        states and inputs: a :class:`~ddma.BoundedDerivativeModel`, a
        :class:`~ddma.PartitionedSimulatingMap` of the whole next state, or any
        :class:`~ddma.core.BoxDynamics`.
    safe : the safe set of :math:`x`, a :class:`~ddma.core.Box` or, with ``X``, any set for which
        ddma can tell whether a cell lies inside.
    cells : cells per axis of the grid on :math:`x` (on ``X``, default ``safe``), or a
        :class:`~ddma.RectangularPartition` of ``X``. None, for a model from measurements only: the
        cells of the model.
    slopes : limits of the partial derivatives of :math:`f` in :math:`(x, u, w)`: a pair of
        matrices (states, states + inputs + disturbances) that hold everywhere, or a function
        ``(lo, hi) -> (J_lo, J_hi)`` from rows of boxes of :math:`(x, u, w)`. Not needed for a
        :class:`~ddma.core.LinearSystem`. They are taken as given, and the guarantee names them.
        For a model from measurements: of the whole next state in :math:`(x, u)`, default the limits
        the model was learned with, if any. They must hold for every fixed disturbance.
    reading : the matrix :math:`H` of the readings :math:`y = H x` (default: the whole state).
    memory_cells, memory : cells per axis and box of the grid on the controller's memory (default:
        its limits, else :meth:`FinishedController.memory_box`). A run that leaves this box is
        not proven safe. An odd number of cells puts an empty memory in the middle of a cell.
    inputs : inputs of the best controller: how many per axis, evenly spaced within the limits of
        the command (default 25, with several inputs 9), or points ``(p, inputs)``, or None to
        leave the comparison out.

    Safe means at the instants at which the controller acts."""
    from ..core.bound.oracles import build_oracle_abstraction
    from ..core.goal.labels import box_tests
    from ..synthesis.controllers import safety
    from . import measured_controller

    X = safe if X is None else X
    if not hasattr(X, "lo"):
        raise ValueError("the grid needs a box: give X around the safe set")
    X = Box(X.lo, X.hi)
    measured = measured_controller.is_model(system)
    if measured:
        loop = measured_controller.MeasuredLoop(system, controller, reading, slopes, X.dim)
        cells = loop.grid(X) if cells is None else cells
        system = loop.system
    else:
        loop = ControlledLoop(system, controller, reading, slopes)
        if cells is None:
            raise ValueError("give cells, the number of cells per axis")
    n, n_z = loop.n_x if measured else system.n_x, controller.n_memory
    if X.dim != n:
        raise ValueError(f"X has {X.dim} coordinates, the system {n} states")
    if n_z and memory is None:
        memory = controller.memory_box(*_range(loop.reading, np.zeros(controller.n_y), X.lo, X.hi))
    if n_z and memory.dim != n_z:
        raise ValueError(f"memory has {memory.dim} coordinates, the controller {n_z}")
    if n_z and not np.all(memory.lo < memory.hi):
        raise ValueError(
            "a state of the memory can take one value only: write it into the constant terms b, d"
        )
    both = Box(np.append(X.lo, memory.lo), np.append(X.hi, memory.hi)) if n_z else X
    _check_commands(loop._loop if measured else loop, both)

    from ..methods.symbolic import grid_partition

    x_grid = grid = cells if hasattr(cells, "edges") else grid_partition(X, cells)
    if not (np.array_equal(x_grid.lo, X.lo) and np.array_equal(x_grid.hi, X.hi)):
        raise ValueError("the cells must cover exactly the box X")
    if n_z:
        z_grid = grid_partition(memory, [int(v) for v in np.broadcast_to(memory_cells, (n_z,))])
        grid = RectangularPartition([*x_grid.edges, *z_grid.edges])

    if measured:
        images = (measured_controller.MeasuredImage(loop, free) for free in (False, True))
        record = loop.record(both)
    else:
        w = _pushes(system)
        images = (make(loop, w) for make in (_LoopImage, _free_inputs))
        record = DiscreteTimeSystem(
            lambda z, u, w: loop.step(z, w),
            both,
            Box([0.0], [0.0]),
            disturbance=system.disturbance if w[0].size else None,
            n_w=w[0].size,
            time=system.time,
            name=f"{system.name or 'system'} with {controller.name}",
        )
    oracle, free_inputs = images
    model = build_oracle_abstraction(
        oracle, both, np.zeros((1, 1)), grid, system=record, method_name="ddma.given_controller"
    )

    in_safe = box_tests(safe, *x_grid.cell_boxes(np.arange(x_grid.n_cells)))[0]
    best = None
    if inputs is not None:
        points = _input_points(inputs, controller.limits, system.input_space)
        best = safety(build_oracle_abstraction(free_inputs, X, points, x_grid), in_safe)
    per = model.n_states // x_grid.n_cells  # memory cells: the last axes run fastest
    game = safety(model, np.repeat(in_safe, per))
    won = np.asarray(game.domain, bool).reshape(x_grid.n_cells, per)
    if n_z:
        starts = _starting_cells(loop, x_grid, z_grid, won)
    else:
        starts = won[:, 0]
    return ControllerCheck(loop, x_grid, starts, game, best)


class _LoopImage(MixedMonotoneReachability):
    """Successor boxes of the loop. The new memory always lies within its limits, but the shifts
    of the decomposition function can put the box beyond them, so the box is cut there."""

    def __init__(self, loop: ControlledLoop, w):
        def bounds(lo, hi, u):
            return loop.slope_limits(lo, hi)

        bounds.certified = loop.certified
        bounds.origin = f"the given slopes of the system with those of the controller ({RESULT})"
        name = "mixed monotonicity of the controlled loop"
        super().__init__(lambda z, u, w: loop.step(z, w), bounds, w, n_w=w[0].size, name=name)
        self.loop = loop
        free = np.full(loop.system.n_x, np.inf)
        lo, hi = widen(*loop.controller.memory_limits, self.margin)
        self.cut = np.append(-free, lo), np.append(free, hi)

    def box_image(self, lo, hi, u=None):
        """As in the base class, cut at the limits of the memory."""
        a, b = super().box_image(lo, hi, u)
        # the base class has widened by its margin; more is needed for large gains only
        room = self.loop._rounding(lo, hi)
        a = a - np.maximum(0, room - 0.9 * self.margin * (1 + np.abs(a)))
        b = b + np.maximum(0, room - 0.9 * self.margin * (1 + np.abs(b)))
        return np.clip(a, *self.cut), np.clip(b, *self.cut)


def _free_inputs(loop, w) -> MixedMonotoneReachability:
    """The successors of cells of :math:`x` under a held input: the system without controller."""
    n, m = loop.system.n_x, loop.system.n_x + loop.system.n_u

    def bounds(lo, hi, u):
        a, b = (np.broadcast_to(v, (len(lo), v.size)) for v in w)
        J_lo, J_hi = loop._on(np.hstack([lo, u, a]), np.hstack([hi, u, b]))
        pushes = (J_lo[:, :, m:], J_hi[:, :, m:]) if w[0].size else ()
        return JacobianBounds(J_lo[:, :, :n], J_hi[:, :, :n], *pushes, certified=loop.certified)

    bounds.certified = loop.certified
    bounds.origin = "the given slopes of the system"
    return MixedMonotoneReachability(loop.system.step, bounds, w, n_w=w[0].size)


def _check_commands(loop, both) -> None:
    """The commands on the grid must be inputs of the system."""
    U, c = loop.system.input_space, loop.controller
    if not hasattr(U, "lo"):
        raise ValueError("the system needs a box of inputs")
    _, *ends = loop._commands(both.lo[None], both.hi[None])
    lo, hi = (np.clip(v[0], *c.limits) for v in ends)
    room = 1e-12 * (1 + np.maximum(np.abs(lo), np.abs(hi)))  # the ends are widened for rounding
    if np.any(lo < U.lo - room) or np.any(hi > U.hi + room):
        raise ValueError(
            f"the controller can send commands in {lo.tolist()} to {hi.tolist()}, the system takes "
            f"{U.lo.tolist()} to {U.hi.tolist()}: give the controller its limits"
        )
