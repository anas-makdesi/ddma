"""Real systems that are seen only through noisy readings, and finite models of them.

The system is a :class:`~ddma.core.StochasticSystem`, :math:`x^+ = f(x, u, w, \\varsigma)`. The
controller does not see :math:`x`. After every step it gets the reading

.. math:: y = h(x, u) + e + s(x, u) \\odot v, \\qquad e \\in E,

where :math:`x` is the state just entered, :math:`u` the input just used, :math:`v` random with a
known law, and :math:`e` an error with a hard limit and no probabilities (:class:`NoisySensor`).

:func:`sensed_abstraction` makes a finite model of the two together. The states are the cells of a
finite model of the system (such as :func:`~ddma.core.interval_abstraction` builds) and the readings
are intervals (boxes) of :math:`y`. For every cell it computes the lowest and the highest
probability of every reading box over *all* states of the cell (:func:`reading_ranges`), as the
finite model of the system does for the next cells. The result is a
:class:`~ddma.core.ReadingModel`, for which :mod:`ddma.synthesis.noisy_systems` finds
plans and proves what they achieve on the real system
(theory register R-0233).

**Outside the grid** nothing is known about the state, so every reading may come there with any
probability.

**Independence.** Given the state just entered and the input, the draw :math:`v` must not depend on
anything that happened before. An offset that stays the same for the whole run is covered by
:math:`E` when its size is known (the numbers then hold even if it changes at every step); to let
the controller learn it, make it part of the state.

Errors with a hard limit alone, and no probabilities, are in :mod:`ddma.core.measurement`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .abstractions import Abstraction
from .capability import has
from .finite_stochastic import IntervalTransitions
from .noise import BoxProbability, BoxProbabilityRange
from .random_abstraction import KIND, CellOrOutside, FiniteStochasticDynamics
from .readings import IntervalReadings, ReadingModel
from .rectangular import RectangularPartition
from .relations import CellInputs, InputPoints
from .sets import Box
from .statespace import _checked, _rows
from .stochastic import _as_noise

__all__ = ["NoisySensor", "SensedAbstraction", "reading_ranges", "sensed_abstraction"]


@dataclass(frozen=True, eq=False)
class NoisySensor:
    """:math:`y = h(x, u) + e + s(x, u) \\odot v`, one noise coordinate per reading coordinate.

    - ``noise``: the law of :math:`v` (:class:`~ddma.core.GaussianNoise`,
      :class:`~ddma.core.UniformNoise`, ...); its dimension is that of the reading;
    - ``reading_map``: :math:`h(X, U)` on rows; None: the whole state, :math:`h(x, u) = x`;
    - ``reading_box``: ``(x_lo, x_hi, u_lo, u_hi) -> (lo, hi)`` on rows, a box that contains
      :math:`h(x, u)` for all x and u of the boxes. Needed with ``reading_map``;
      :meth:`linear` writes both;
    - ``offset``: the box :math:`E`, or None (:math:`e = 0`). An adversary picks :math:`e` anew
      at every step;
    - ``scale``: None (:math:`s = 1`), a constant vector, or a function :math:`s(X, U) \\ge 0` on
      rows; ``scale_box`` its bounds over boxes, as ``reading_box``;
    - ``uses_input``: whether :math:`h` or :math:`s` depends on the input. Without it they are
      called with ``None`` in the place of the inputs."""

    noise: Any
    reading_map: Callable | None = None
    reading_box: Callable | None = None
    offset: Box | None = None
    scale: Any = None
    scale_box: Callable | None = None
    uses_input: bool = False

    def __post_init__(self):
        object.__setattr__(self, "noise", _as_noise(self.noise))
        if (self.reading_map is None) != (self.reading_box is None):
            raise ValueError("give reading_map together with reading_box, its bounds over a cell")
        if callable(self.scale) != (self.scale_box is not None):
            raise ValueError("a scale function goes with scale_box, its bounds over a cell")
        if self.scale is not None and not callable(self.scale):
            s = np.array(self.scale, float)
            if s.ndim > 1 or not np.all(np.isfinite(s)) or np.any(s < 0):
                raise ValueError("a constant noise scale is a finite vector with entries >= 0")
            object.__setattr__(self, "scale", np.broadcast_to(s, (self.n_y,)))
        if self.offset is not None and (
            not isinstance(self.offset, Box) or self.offset.dim != self.n_y
        ):
            raise ValueError(f"offset must be a Box of dimension {self.n_y}")
        if self.uses_input and self.reading_map is None and not callable(self.scale):
            raise ValueError("uses_input needs a reading_map or a scale function")

    @classmethod
    def linear(cls, C, noise, *, offset: Box | None = None, scale=None) -> NoisySensor:
        """The sensor :math:`y = C x + e + s \\odot v` with a matrix ``C`` (n_y, n_x). The box of
        :math:`C x` over a cell is the smallest one."""
        C = np.atleast_2d(np.array(C, float))
        if not np.all(np.isfinite(C)):
            raise ValueError("C must be finite")
        up, down = np.maximum(C, 0.0), np.minimum(C, 0.0)

        def box(x_lo, x_hi, u_lo, u_hi):
            return x_lo @ up.T + x_hi @ down.T, x_hi @ up.T + x_lo @ down.T

        return cls(noise, lambda X, U: X @ C.T, box, offset, scale)

    @property
    def law(self):
        """The law of :math:`v`."""
        return self.noise.distribution

    @property
    def n_y(self) -> int:
        """The dimension of a reading."""
        return int(self.law.dim)

    def _middle(self, X, U) -> np.ndarray:
        Y = X if self.reading_map is None else self.reading_map(X, U)
        return _checked(Y, X.shape[0], self.n_y)

    def _scale(self, X, U) -> np.ndarray:
        if not callable(self.scale):
            s = np.ones(self.n_y) if self.scale is None else self.scale
            return np.broadcast_to(s, (X.shape[0], self.n_y))
        s = _checked(self.scale(X, U), X.shape[0], self.n_y)
        if not np.all(s >= 0):
            raise ValueError("the noise scale must be >= 0 (it was negative or NaN)")
        return s

    def _given(self, x, u):
        X = np.atleast_2d(np.asarray(x, float))
        if not self.uses_input:
            return X, None
        if u is None:
            raise ValueError("this reading depends on the input: give u")
        U = np.atleast_2d(np.asarray(u, float))
        return X, np.broadcast_to(U, (X.shape[0], U.shape[1]))

    def sample(self, rng, x, u=None, offset=None) -> np.ndarray:
        """One random reading (n_y,) at the state ``x``, or one per row of ``x``. ``offset``: the
        value of :math:`e`, in :math:`E` (default: its centre)."""
        X, U = self._given(x, u)
        if self.offset is None:
            if offset is not None:
                raise ValueError("this sensor has no offset")
            e = 0.0
        elif offset is None:
            e = 0.5 * (self.offset.lo + self.offset.hi)
        else:
            e = np.asarray(offset, float)
            if np.any(e < self.offset.lo) or np.any(e > self.offset.hi):
                raise ValueError("the offset must lie in its box")
        v = np.asarray(self.law.sample(rng, X.shape[0]), float).reshape(X.shape[0], self.n_y)
        y = self._middle(X, U) + e + self._scale(X, U) * v
        return y[0] if np.ndim(x) < 2 else y

    def box_probability(self, x, lo, hi, u=None, offset=None) -> np.ndarray:
        """The probability (rows of ``x``, boxes) that the reading at ``x`` lies in each box with
        the corners ``lo``, ``hi`` (boxes, n_y), for one value of the offset (default: its
        centre)."""
        if not has(self.law, BoxProbability):
            raise TypeError(f"the law {type(self.law).__name__} gives no probabilities")
        X, U = self._given(x, u)
        m = self._middle(X, U)
        if self.offset is not None:
            middle = 0.5 * (self.offset.lo + self.offset.hi)
            m = m + (middle if offset is None else np.asarray(offset, float))
        return self.law.box_probability(lo, hi, m, self._scale(X, U))

    def box_range(self, x_lo, x_hi, lo, hi, u_lo=None, u_hi=None) -> tuple:
        """``(least, most)``, (cells, boxes) each: bounds of :meth:`box_probability` over all
        states of the cells ``[x_lo, x_hi]``, all inputs of ``[u_lo, u_hi]`` and all offsets. The
        middle of the reading and the size of the noise are enclosed in boxes, and the probability
        is minimised and maximised over those (``R-0090``)."""
        if not (has(self.law, BoxProbability) and has(self.law, BoxProbabilityRange)):
            raise TypeError(
                f"the law {type(self.law).__name__} gives no probabilities over a cell; a sensor "
                "known only from samples is not supported yet"
            )
        k = x_lo.shape[0]
        m_lo, m_hi = (
            (x_lo, x_hi) if self.reading_box is None else self.reading_box(x_lo, x_hi, u_lo, u_hi)
        )
        m_lo, m_hi = _checked(m_lo, k, self.n_y), _checked(m_hi, k, self.n_y)
        if self.offset is not None:
            m_lo, m_hi = m_lo + self.offset.lo, m_hi + self.offset.hi
        if callable(self.scale):
            s_lo, s_hi = (_checked(s, k, self.n_y) for s in self.scale_box(x_lo, x_hi, u_lo, u_hi))
        else:
            s_lo = s_hi = self._scale(x_lo, None)
        return self.law.box_range(lo, hi, m_lo, m_hi, s_lo, s_hi)


def _reading_boxes(Y: RectangularPartition) -> tuple:
    """``(lo, hi, inner_hi)`` of the reading boxes: those at the ends of the grid reach to
    infinity. The closed box up to ``hi`` contains the half-open cell, the one up to ``inner_hi``
    lies in it."""
    lo, hi = (np.array(a, float) for a in Y.cell_boxes(np.arange(Y.n_cells)))
    inner = np.nextafter(hi, -np.inf)
    last = hi >= Y.hi
    lo[lo <= Y.lo], hi[last], inner[last] = -np.inf, np.inf, np.inf
    return lo, hi, inner


def reading_ranges(sensor: NoisySensor, X, Y: RectangularPartition, inputs=None):
    """For every cell of ``X`` and, last, for the outside of the grid, a lower and an upper bound on
    the probability of each reading box: an :class:`~ddma.core.IntervalReadings`.

    ``Y`` is a grid of readings. A reading beyond its ends belongs to the nearest cell, so the
    cells at the ends reach to infinity and every reading has a cell. ``inputs``: ``(u_lo, u_hi)``,
    one row per abstract input, for a sensor that depends on the input."""
    if not isinstance(Y, RectangularPartition):
        raise TypeError("the readings need a RectangularPartition")
    if len(Y.edges) != sensor.n_y:
        raise ValueError(f"the readings have {sensor.n_y} coordinates, not {len(Y.edges)}")
    lo, hi, inner = _reading_boxes(Y)
    x_lo, x_hi = (np.atleast_2d(a) for a in X.cell_boxes(np.arange(X.n_cells)))

    def rows(u_lo=None, u_hi=None):
        least = sensor.box_range(x_lo, x_hi, lo, inner, u_lo, u_hi)[0]
        most = sensor.box_range(x_lo, x_hi, lo, hi, u_lo, u_hi)[1]
        least = np.clip(least, 0.0, 1.0)
        most = np.clip(np.maximum(least, most), 0.0, 1.0)
        n = Y.n_cells
        return np.vstack([least, np.zeros(n)]), np.vstack([most, np.ones(n)])

    if not sensor.uses_input:
        return IntervalReadings(*rows())
    if inputs is None:
        raise ValueError("this sensor depends on the input: give inputs")
    k = X.n_cells
    both = [
        rows(_rows(a, k, len(a), "u_lo"), _rows(b, k, len(b), "u_hi"))
        for a, b in zip(*(np.atleast_2d(np.asarray(v, float)) for v in inputs))
    ]
    return IntervalReadings(*(np.stack(side) for side in zip(*both)))


@dataclass(frozen=True, eq=False)
class SensedAbstraction:
    """A finite model of a system together with its sensor (:func:`sensed_abstraction`).

    - ``abstraction``: the finite model of the system, with the relation to it;
    - ``sensor``, ``readings``: the sensor and the grid of its readings;
    - ``model``: the :class:`~ddma.core.ReadingModel`; its last state is the outside of the grid of
      states."""

    abstraction: Abstraction
    sensor: NoisySensor
    readings: RectangularPartition
    model: ReadingModel

    @property
    def system(self):
        """The real system."""
        return self.abstraction.concrete

    @property
    def cells(self):
        """The partition of the states."""
        return self.abstraction.relation.witness.partition

    def cell(self, x):
        """The state of the finite model at ``x`` (or at each row)."""
        return self.abstraction.relation.witness.abstract_state(x)

    def reading(self, y):
        """The number of the reading box of ``y`` (or of each row); readings beyond the ends of the
        grid belong to the nearest box."""
        y = np.asarray(y, float)
        if np.any(np.isnan(y)):
            raise ValueError("a reading is NaN")
        rows = np.clip(np.atleast_2d(y), self.readings.lo, self.readings.hi)
        out = np.asarray(self.readings.index_of(rows)).reshape(-1)
        return int(out[0]) if y.ndim <= 1 else out


def sensed_abstraction(
    abstraction: Abstraction,
    sensor: NoisySensor,
    readings: RectangularPartition,
    *,
    first_reading: bool = False,
) -> SensedAbstraction:
    """The finite model of a system that the controller sees only through ``sensor``.

    ``abstraction``: a finite model of the system without its sensor, such as
    :func:`~ddma.core.interval_abstraction` builds. What answers an abstract input must not depend
    on the state, since the controller does not know it, and every input must be enabled in every
    cell. Bounds that are finer than intervals per next cell are replaced by intervals.
    ``readings``: the grid of the readings (:func:`reading_ranges`). ``first_reading``: whether
    there is also a reading before the first input.

    **More reading boxes** let a plan react to more, but the guarantee of one and the same plan can
    fall: the bounds of the parts of a box say less than the bounds of the box (R-0233, item 4). The
    true probability of the plan does not change."""
    r = abstraction.relation
    if r is None or r.kind != KIND or not isinstance(r.witness, CellOrOutside):
        raise TypeError(
            f"sensed_abstraction needs a {KIND} on a grid of states (interval_abstraction)"
        )
    if not isinstance(r.interface, (CellInputs, InputPoints)):
        raise TypeError("the input must not depend on the state, which the controller does not see")
    if not has(abstraction.abstract, FiniteStochasticDynamics):
        raise TypeError("the finite model needs numbered inputs")
    if sensor.uses_input and first_reading:
        raise ValueError("a reading before the first input cannot depend on an input")
    X, T = r.witness.partition, abstraction.abstract.stochastic_transitions()
    if not np.all(np.delete(T.enabled_mask, r.witness.outside, axis=0)):
        raise ValueError(
            "every input must be enabled in every cell: the controller does not see the cell"
        )
    inputs = None
    if sensor.uses_input:
        if isinstance(r.interface, InputPoints):
            inputs = r.interface.points, r.interface.points
        else:
            U = r.interface.partition
            inputs = U.cell_boxes(np.arange(U.n_cells))
    seen = reading_ranges(sensor, X, readings, inputs)
    model = ReadingModel(
        _any_input_outside(T, r.witness.outside), seen, seen if first_reading else None
    )
    return SensedAbstraction(abstraction, sensor, readings, model)


def _any_input_outside(T, outside: int) -> IntervalTransitions:
    """The interval form of ``T`` in which every input is enabled outside the grid, with every
    distribution allowed. (A controller that sees its state needs only one input there.)"""
    ptr, idx, lower, upper = T.to_intervals()[0].table()
    n, P = T.n_states, T.n_inputs
    if outside != n - 1:  # pragma: no cover - CellOrOutside puts it last
        raise ValueError("the outside of the grid must be the last state")
    end = ptr[outside * P]
    everything = np.tile(np.arange(n), P)
    return IntervalTransitions(
        P,
        np.append(ptr[: outside * P], end + n * np.arange(P + 1)),
        np.append(idx[:end], everything),
        np.append(lower[:end], np.zeros(everything.size)),
        np.append(upper[:end], np.ones(everything.size)),
    )
