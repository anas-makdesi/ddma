"""Controllers that see only measurements (core requirement 1, CR-6, step 1: no memory).

The controller does not read the state :math:`x` but a **reading**

.. math:: \\hat y = x_I + v, \\qquad v \\in V,

where :math:`x_I` are the measured coordinates :math:`I \\subseteq \\{1, \\dots, n\\}` (all of
them by default) and :math:`V = [\\underline v, \\overline v]` is a box of measurement errors.
A coordinate outside :math:`I` is not measured at all: the controller must act the same
way for every value it can take (Anas, CR-6, 2026-12-15: "unmeasured = full range").

**Construction** (theory register R-0075). The abstraction is built on a grid of *reading
cells* :math:`\\Omega` that covers the reading space :math:`\\hat Y = X_I + V`. Its state is the
cell the controller reads, and its relation to the concrete system is

.. math:: \\hat Q = \\{(x, \\Omega) : \\Omega \\cap (x_I + V) \\ne \\emptyset\\}
          \\quad (x \\text{ may be read in } \\Omega),

the composition :math:`Q \\circ P_2` of the measurement map :math:`P_2(x) = x_I + V` and the
quantizer :math:`Q(\\hat y) = \\{\\Omega : \\hat y \\in \\Omega\\}` of [reissig2017feedback],
Sec. VI-B. The states that may be read in :math:`\\Omega` are
:math:`\\hat Q^{-1}(\\Omega) = \\{x \\in X : x_I \\in \\Omega - V\\}`, a box (the cell widened by
the error on the measured axes, the whole range of :math:`X` on the others). Under input
:math:`u` the abstraction moves from :math:`\\Omega` to every reading cell that meets
:math:`P_2(F(\\hat Q^{-1}(\\Omega), u))`, the readings that may follow, and the pair is disabled
when :math:`F(\\hat Q^{-1}(\\Omega), u)` may leave :math:`X`. The error is therefore paid twice
per step, once at the start and once at the end. This is exactly condition (ii) of a feedback
refinement relation for :math:`\\hat Q` ([reissig2017feedback], Def. V.2), so
by Thm. VI.4 and Cor. VI.5 of that paper a controller of the abstraction, fed with the cell
that contains the reading, enforces the specification on the true state. The continuous-time
form with a delay is Liu and Ozay 2016 (Def. 3.1, Thm. 4.2: :math:`\\gamma_1, \\gamma_2 \\ge
\\varepsilon + \\eta` without delay). The box computations are [elementary].

Two pitfalls the source points out (Example VI.6): it is *not* enough to widen only the
successors (:math:`\\tilde F = P_2 \\circ F`) and keep the cells of the state; the start of
the step must be widened too. And labels must be robust: a reading cell is safe (or in the
target) only when every state that may be read there is (:func:`cells_inside`).

The pieces:

- :class:`BoxMeasurement`: the record of what the controller reads (measured coordinates and
  error box); the protocol :class:`Measurement` is what the builder needs from it, so other
  forms (a linear map :math:`C x`, an error polytope, a nonlinear :math:`h`, a coordinate
  change after which :math:`V` is no longer a box) can be added without changing the builder.
- :class:`MeasuredOracle`: turns any successor oracle (:mod:`ddma.core.bound.oracles`) on states
  into one on reading cells.
- :func:`build_measured_abstraction`: the grid abstraction on reading cells, with its
  relation :class:`ReadingConsistency`.
- :func:`cells_inside`, :func:`cells_meeting`: robust labels.
- :class:`MeasuredController`: the refined controller that takes readings, with a closed-loop
  simulation.

Late and lost readings are in :mod:`ddma.methods.late_readings`, delays shorter than a period
(Liu and Ozay 2016, Thm. 4.2) in :mod:`ddma.methods.short_delays`.

The record that joins a sensor with losses and delays is :class:`ddma.core.Observation`.

Room left on purpose: controllers with memory of the readings (Majumdar,
Ozay, Schmuck 2020) are in :mod:`ddma.core.controller.knowledge` (CR-6, step 2); readings with
probabilities, on finite random models, are in :mod:`ddma.core.controller.readings`. What the
controller knows is a record (:class:`Measurement`), not only a set, for that reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..geometry.sets import boxes_inside
from ..guarantee.guarantees import REACHED_AND_KNOWN, Citation

__all__ = [
    "Measurement",
    "BoxMeasurement",
    "MeasuredOracle",
    "ReadingConsistency",
    "build_measured_abstraction",
    "cells_inside",
    "cells_meeting",
    "label_readings",
    "MeasuredController",
    "MEASUREMENT_SOURCES",
]

#: the sources of the construction (discrete time, measurement errors)
MEASUREMENT_SOURCES = (
    Citation("reissig2017feedback", "Sec. VI-B, Thm. VI.4, Cor. VI.5 (measurement errors P2)"),
    Citation("reissig2017feedback", "Def. V.2 (feedback refinement relation)"),
)
#: the continuous-time counterpart with delays (related work; not used by the construction)
LIU_OZAY = Citation("liu2016finite", "Def. 3.1, Thm. 4.2 (robustness margins, continuous time)")


@runtime_checkable
class Measurement(Protocol):
    """A sensor: what one reading says about the state it was taken of. Errors with a hard limit
    (:class:`BoxMeasurement`) and with a known law (:class:`ddma.core.NoisySensor`) answer the
    same questions; :class:`ddma.core.Observation` adds losses and delays.

    - ``n_x``, ``n_y``: state and reading dimensions;
    - ``uses_input``: whether the reading depends on the input too;
    - ``unmeasured``: the coordinates that are not read on their own;
    - ``consistent_box(ylo, yhi, X)``: rows of boxes (k, n_x) containing every state of the
      box ``X`` that may be read in the reading boxes ``[ylo, yhi]`` (k, n_y), and a mask (k,)
      that is False when no state of ``X`` may be read there;
    - ``reading_box(xlo, xhi)``: rows of boxes (k, n_y) containing every reading of every state
      of the boxes ``[xlo, xhi]`` (k, n_x);
    - ``box_range(x_lo, x_hi, lo, hi, u_lo, u_hi)``: bounds ``(least, most)``, (cells, boxes)
      each, on the probability that a reading lies in the closed box ``[lo, hi]``, over all states
      of each cell;
    - ``read(x, rng, u=, error=)``: one reading per row of ``x`` (for simulation). ``error``: the
      part of the error with a hard limit;
    - ``describe()``, ``to_dict()``.
    """

    n_x: int
    n_y: int
    uses_input: bool

    @property
    def unmeasured(self) -> tuple:
        """The coordinates that are not read on their own."""
        ...

    def consistent_box(self, ylo, yhi, X):
        """States of ``X`` that may be read in the boxes ``[ylo, yhi]``."""
        ...

    def reading_box(self, xlo, xhi):
        """Readings of the states of the boxes ``[xlo, xhi]``."""
        ...

    def box_range(self, x_lo, x_hi, lo, hi, u_lo=None, u_hi=None):
        """Lowest and highest probability of the reading boxes ``[lo, hi]`` per cell."""
        ...

    def read(self, x, rng=None, *, u=None, error=None):
        """One reading per row of ``x``."""
        ...

    def describe(self) -> str:
        """One line in words."""
        ...

    def to_dict(self) -> dict:
        """Plain-data form."""
        ...


def _box_arrays(X):
    lo, hi = np.asarray(X.lo, float), np.asarray(X.hi, float)
    return lo, hi


def bounded_sensor(seen, X, method: str):
    """``(sensor, R)`` for a ``method`` that counts on the worst case: the sensor of ``seen``
    and the box ``R`` of all its readings of states of ``X``. ValueError when the readings have
    no hard limit or depend on the input."""
    from ..geometry.sets import Box

    sensor = seen.sensor_for(np.size(X.lo))
    if sensor.n_x != np.size(X.lo):
        raise ValueError(f"X has dimension {np.size(X.lo)}, the sensor reads {sensor.n_x}")
    if sensor.uses_input:
        raise ValueError(f"{method} cannot handle readings that depend on the input")
    lo, hi = sensor.reading_box(*_box_arrays(X))
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        raise ValueError(
            f"{method} needs readings with a hard limit; for noise without one use "
            "ddma.core.sensed_abstraction, which works with probabilities"
        )
    return sensor, Box(lo, hi)


@dataclass(frozen=True, eq=False)
class BoxMeasurement:
    """The reading :math:`\\hat y = x_I + v` with :math:`v \\in [\\underline v, \\overline v]`.

    - ``n_x``: state dimension;
    - ``error``: the error box :math:`V` (a :class:`ddma.core.Box` or a pair ``(lo, hi)``)
      on the measured coordinates (it need not contain 0: a biased sensor); a number ``e``
      means :math:`[-e, e]` on every measured coordinate, a list, tuple or array ``e`` means
      :math:`[-e_j, e_j]` per coordinate;
    - ``measured``: the measured coordinates :math:`I` (indices into the state, in the order
      of the reading); None means all of them, in order. The others are not measured: the
      controller must act the same way for each of their values.

    A coordinate measured with a huge error is the same, for a controller without memory, as
    one that is not measured [elementary]; leaving it out keeps the reading grid small.
    """

    n_x: int
    error: Any = 0.0
    measured: tuple | None = None
    name: str = field(default="box_measurement")
    uses_input = False  # not a field: no reading of this kind depends on the input

    def __post_init__(self):
        n = int(self.n_x)
        if n < 1:
            raise ValueError("n_x must be at least 1")
        object.__setattr__(self, "n_x", n)
        idx = tuple(range(n)) if self.measured is None else tuple(int(i) for i in self.measured)
        if len(idx) == 0:
            raise ValueError(
                "measure at least one coordinate (a controller that reads nothing "
                "is an open-loop controller, not built here)"
            )
        if len(set(idx)) != len(idx) or min(idx) < 0 or max(idx) >= n:
            raise ValueError(f"measured must be distinct indices in 0..{n - 1}, got {idx}")
        object.__setattr__(self, "measured", idx)
        e = self.error
        if hasattr(e, "lo") and hasattr(e, "hi"):
            lo, hi = _box_arrays(e)
        else:
            r = np.asarray(e, float)
            if np.any(r < 0):
                raise ValueError("an error radius must be >= 0")
            lo, hi = -r, r
        lo = np.broadcast_to(np.asarray(lo, float), (len(idx),)).copy()
        hi = np.broadcast_to(np.asarray(hi, float), (len(idx),)).copy()
        if np.any(~np.isfinite(lo)) or np.any(~np.isfinite(hi)) or np.any(lo > hi):
            raise ValueError(
                "the error box must be finite and non-empty (leave an unmeasured "
                "coordinate out of `measured` instead of giving it an infinite error)"
            )
        object.__setattr__(self, "_lo", lo)
        object.__setattr__(self, "_hi", hi)

    @property
    def n_y(self) -> int:
        """Number of read coordinates."""
        return len(self.measured)

    @property
    def error_lo(self) -> np.ndarray:
        """Lower corner of the error box :math:`V`."""
        return self._lo.copy()

    @property
    def error_hi(self) -> np.ndarray:
        """Upper corner of the error box :math:`V`."""
        return self._hi.copy()

    @property
    def unmeasured(self) -> tuple:
        """The coordinates that are not read."""
        return tuple(j for j in range(self.n_x) if j not in self.measured)

    def consistent_box(self, ylo, yhi, X):
        """``(xlo, xhi, ok)``: the box of states of ``X`` that may be read in each reading box
        ``[ylo, yhi]`` (k, n_y), :math:`\\{x \\in X : x_I \\in [ylo - \\overline v, yhi -
        \\underline v]\\}` (the whole range of ``X`` on unmeasured axes) [elementary]; ``ok``
        is False where that set is empty (then the row holds ``X``'s box, to be ignored)."""
        Xlo, Xhi = _box_arrays(X)
        ylo = np.atleast_2d(np.asarray(ylo, float))
        yhi = np.atleast_2d(np.asarray(yhi, float))
        k = ylo.shape[0]
        xlo = np.broadcast_to(Xlo, (k, self.n_x)).copy()
        xhi = np.broadcast_to(Xhi, (k, self.n_x)).copy()
        idx = list(self.measured)
        xlo[:, idx] = np.maximum(Xlo[idx], ylo - self._hi)
        xhi[:, idx] = np.minimum(Xhi[idx], yhi - self._lo)
        ok = np.all(xlo <= xhi, axis=1)
        xlo[~ok], xhi[~ok] = Xlo, Xhi
        return xlo, xhi, ok

    def reading_box(self, xlo, xhi):
        """``(ylo, yhi)``: every reading of every state of the boxes ``[xlo, xhi]`` (..., n_x)
        lies in ``[xlo_I + v_lo, xhi_I + v_hi]`` [elementary]."""
        xlo, xhi = np.asarray(xlo, float), np.asarray(xhi, float)
        idx = list(self.measured)
        return xlo[..., idx] + self._lo, xhi[..., idx] + self._hi

    def reading_space(self, X):
        """The box :math:`X_I + V` of all readings of states of ``X`` (a
        :class:`ddma.core.Box`)."""
        from ..geometry.sets import Box

        lo, hi = self.reading_box(*_box_arrays(X))
        return Box(lo, hi)

    def box_range(self, x_lo, x_hi, lo, hi, u_lo=None, u_hi=None):
        """``(least, most)``, (cells, boxes) each: bounds on the probability of a reading in the
        closed box ``[lo, hi]`` over the states of a cell, however the error in its box is
        chosen. ``least`` is 1 when every reading lies in the box, ``most`` is 0 when none
        does [elementary, R-0303]. Sums are rounded outward."""
        rlo, rhi = self.reading_box(np.atleast_2d(x_lo), np.atleast_2d(x_hi))
        rlo = np.nextafter(rlo, -np.inf)[:, None]
        rhi = np.nextafter(rhi, np.inf)[:, None]
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        least = np.all((rlo >= lo) & (rhi <= hi), axis=2)
        most = np.all((rlo <= hi) & (rhi >= lo), axis=2)
        return least.astype(float), most.astype(float)

    def read(self, x, rng=None, *, u=None, error=None):
        """Readings of the rows of ``x`` (k, n_x): ``x_I + v`` with ``v`` drawn uniformly from
        the error box (``rng``: a NumPy generator; None draws with a fresh default one), or
        the given ``error`` (k, n_y) (checked to lie in the box). ``u`` is not used."""
        x = np.atleast_2d(np.asarray(x, float))
        if error is None:
            rng = np.random.default_rng() if rng is None else rng
            v = rng.uniform(self._lo, self._hi, size=(x.shape[0], self.n_y))
        else:
            v = np.broadcast_to(np.asarray(error, float), (x.shape[0], self.n_y))
            if np.any(v < self._lo - 1e-12) or np.any(v > self._hi + 1e-12):
                raise ValueError("the given error lies outside the error box")
        return x[:, list(self.measured)] + v

    def describe(self) -> str:
        """One line in words."""
        names = ", ".join(
            f"x{j + 1} within [{lo:g}, {hi:g}]"
            for j, lo, hi in zip(self.measured, self._lo, self._hi)
        )
        un = self.unmeasured
        rest = f"; not measured: {', '.join(f'x{j + 1}' for j in un)}" if un else ""
        return f"reads {names}{rest}"

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "measurement",
            "name": self.name,
            "n_x": self.n_x,
            "measured": list(self.measured),
            "error_lo": self._lo.tolist(),
            "error_hi": self._hi.tolist(),
        }


class MeasuredOracle:
    """A successor oracle on reading cells, from a successor oracle on states.

    ``box_image(lo, hi, u)`` for reading boxes ``[lo, hi]`` (k, n_y): the readings that may
    follow, ``P2(oracle.box_image(Q^{-1}([lo, hi]), u))`` (see the module docstring). A row
    whose state successors may leave ``X``, or whose reading box no state of ``X`` can
    produce, is answered with a box outside the reading space, so that the grid builder
    disables the pair. ``assumption`` and ``sources`` are the oracle's, plus the sources of
    the construction.
    """

    def __init__(self, oracle, seen, X):
        from .observation import Observation

        self.oracle = oracle
        seen = Observation.of(seen).without("losses", "delay", method="an oracle on readings")
        self.measurement, self.reading_space = bounded_sensor(seen, X, "an oracle on readings")
        self.X = X
        self.name = f"measured({getattr(oracle, 'name', 'oracle')})"
        self.sources = tuple(
            dict.fromkeys(tuple(getattr(oracle, "sources", ())) + MEASUREMENT_SOURCES)
        )
        self.oracle_margin = getattr(oracle, "margin", 0.0)

    def assumption(self):
        """The assumption of the oracle on states."""
        return self.oracle.assumption()

    def box_image(self, lo, hi, u):
        """Reading boxes that may follow the reading boxes ``[lo, hi]`` under ``u``."""
        m = self.measurement
        xlo, xhi, ok = m.consistent_box(lo, hi, self.X)
        ylo, yhi = (np.asarray(a, float) for a in self.oracle.box_image(xlo, xhi, u))
        single = ylo.ndim == 2
        if single:
            ylo, yhi = ylo[None], yhi[None]
        Xlo, Xhi = _box_arrays(self.X)
        inside = boxes_inside(ylo, yhi, Xlo, Xhi, self.oracle_margin).all(axis=0)
        rlo, rhi = m.reading_box(ylo, yhi)
        bad = ~(ok & inside)
        R = self.reading_space
        # the successors of the other rows lie in X, so their readings lie in X_I + V
        rlo, rhi = np.maximum(rlo, R.lo), np.minimum(rhi, R.hi)
        if bad.any():
            out = np.asarray(R.lo, float) - (np.asarray(R.hi, float) - np.asarray(R.lo, float)) - 1
            rlo[:, bad], rhi[:, bad] = out, out
        return (rlo[0], rhi[0]) if single else (rlo, rhi)


@dataclass(frozen=True, eq=False)
class ReadingConsistency:
    """The relation :math:`\\hat Q = \\{(x, \\Omega) : \\Omega \\cap (x_I + V) \\ne \\emptyset\\}`
    between states and reading cells ("x may be read in the cell"; [reissig2017feedback],
    Sec. VI-B, :math:`\\hat Q = Q \\circ P_2`). Not functional: a state is related to every
    cell its reading may fall in; the refined controller picks the one that contains the
    actual reading (:class:`MeasuredController`), which Thm. VI.3 of the source allows."""

    measurement: Any
    partition: Any
    name: str = field(default="reading_consistency", init=False)

    def abstract_states(self, x_c) -> np.ndarray:
        """Flat indices of the reading cells related to the state ``x_c`` (n_x,)."""
        x = np.asarray(x_c, float).reshape(1, -1)
        ylo, yhi = self.measurement.reading_box(x, x)
        lo, hi = self.partition.cell_boxes(np.arange(self.partition.n_cells))
        tol = 1e-12 * (1 + np.abs(hi))
        meet = np.all((lo <= yhi + tol) & (hi >= ylo - tol), axis=1)
        return np.flatnonzero(meet)

    def contains(self, x_c, x_a) -> bool:
        """True when the state ``x_c`` may be read in the cell ``x_a``."""
        return bool(np.isin(int(x_a), self.abstract_states(x_c)))

    def reading_cell(self, y) -> int:
        """The flat index of the reading cell that contains the reading ``y`` (one cell, as
        the grid's ``index_of`` gives it); ValueError outside the reading grid."""
        y = np.atleast_2d(np.asarray(y, float))
        from ..relation.relations import _covers

        if not np.all(_covers(self.partition, y)):
            raise ValueError("the reading lies outside the reading grid")
        return int(np.asarray(self.partition.index_of(y)).reshape(-1)[0])

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "witness",
            "name": self.name,
            "measurement": self.measurement.to_dict(),
            "shape": [int(s) for s in getattr(self.partition, "shape", (self.partition.n_cells,))],
        }


def _measured_class():
    from ...methods.symbolic import GridAbstraction

    class MeasuredAbstraction(GridAbstraction):
        """A grid abstraction whose states are the cells the controller *reads*
        (:func:`build_measured_abstraction`). ``X`` is the reading grid, ``state_box`` the
        box :math:`X` of true states, ``measurement`` the :class:`Measurement`; the relation is
        :class:`ReadingConsistency`, a feedback refinement (R-0075)."""

        method_name = "ddma.measured"
        measurement = None
        seen = None
        state_box = None
        oracle_name = ""

        @property
        def guarantee(self):
            """The grid guarantee (the relation :class:`ReadingConsistency` holds, given the
            oracle's assumption), citing R-0075, with duplicate sources removed."""
            import dataclasses

            g = super().guarantee
            return dataclasses.replace(
                g, sources=tuple(dict.fromkeys(g.sources)), results=tuple(g.results) + ("R-0075",)
            )

        def cells_inside(self, box_lo, box_hi) -> np.ndarray:
            """Robust form (:func:`ddma.core.cells_inside`): reading cells whose every state
            that may be read there lies in the box of true states ``[box_lo, box_hi]``."""
            return cells_inside(self, box_lo, box_hi)

        def cell_of(self, x):
            """Not defined: a state may be read in several cells. Use the reading
            (:meth:`ReadingConsistency.reading_cell`) or the related cells
            (:meth:`ReadingConsistency.abstract_states`)."""
            raise TypeError(
                "a measured abstraction has no cell of a state: use the reading's cell "
                "(relation.witness.reading_cell) or relation.witness.abstract_states(x)"
            )

        def method_parameters(self) -> dict:
            """Grid, inputs and the measurement."""
            out = super().method_parameters()
            out["measurement"] = self.measurement.to_dict()
            return out

        def as_abstraction(self, system=None):
            """The record view, as :meth:`GridAbstraction.as_abstraction`, with the concrete
            state space the box ``state_box`` of true states (not the reading grid)."""
            from ..guarantee.abstractions import Abstraction, Method
            from ..system.systems import UnknownSystem
            from ..system.timedomain import DiscreteTime, is_continuous_time

            concrete = self.concrete if system is None else system
            box = self.state_box
            if concrete is None:
                concrete = UnknownSystem(
                    box,
                    self.U.set if self.input_set is None else self.input_set,
                    time=self.time if self.time is not None else DiscreteTime(),
                    name="T_sys",
                )
            elif is_continuous_time(concrete.time):
                raise ValueError("pass the sampled (discrete-time) system record")
            X1 = concrete.state_space
            lo, hi = getattr(X1, "lo", None), getattr(X1, "hi", None)
            if lo is None or not (np.array_equal(lo, box.lo) and np.array_equal(hi, box.hi)):
                raise ValueError(
                    "the concrete state space must be the box of true states on which pairs are "
                    f"enabled ([{box.lo.tolist()}, {box.hi.tolist()}])"
                )
            method = Method(
                self.method_name, tuple(self.guarantee.sources), self.method_parameters()
            )
            return Abstraction(
                concrete, self.finite_system(), self.relation, (self.guarantee,), method
            )

    return MeasuredAbstraction


def build_measured_abstraction(
    oracle,
    seen,
    X,
    inputs,
    cells,
    *,
    system=None,
    method_name: str | None = None,
    successor_sets: str = "union",
    _on_readings=None,
):
    """Grid abstraction on the cells the controller reads (R-0075; module docstring).

    - ``oracle``: a successor oracle on states (:class:`ddma.core.bound.oracles.SuccessorOracle`):
      ``box_image(lo, hi, u)`` contains every successor of every state of the box under ``u``
      and every disturbance; it is asked about boxes inside ``X`` (the states that may be read
      in a reading cell);
    - ``seen``: what the controller reads: a sensor whose readings have a hard limit
      (:class:`BoxMeasurement`, or a :class:`ddma.core.NoisySensor` with bounded noise, whose
      probabilities are then not used), or an :class:`ddma.core.Observation` without losses and
      delay;
    - ``X``: the box of true states (pairs whose successors may leave it are disabled);
    - ``inputs``: input points (p, m); ``cells``: reading cells per read axis, uniform on the
      reading space :math:`X_I + V` (or a :class:`ddma.RectangularPartition`,
      :class:`ddma.AdaptiveBoxPartition` or :class:`ddma.BoxPartition` of that box);
    - ``system``: the concrete discrete-time system record (for ``as_abstraction``).

    Returns a ``MeasuredAbstraction`` (a :class:`ddma.methods.symbolic.GridAbstraction` on the
    reading grid) that :func:`ddma.safety` and :func:`ddma.reach_avoid` accept; label its cells
    with :func:`cells_inside` / :func:`cells_meeting` and refine with
    :class:`MeasuredController`.
    """
    from ...methods.symbolic import build_box_abstraction
    from ..relation.relations import CellInputs, Relation
    from .observation import Observation

    seen = Observation.of(seen).without(
        "losses",
        "delay",
        method="a grid of reading cells",
        instead="build it without them and pass it to ddma.methods.late_readings "
        "(LostReadings, late_safety)",
    )
    # an estimator that also knows how its estimates move brings its own oracle on readings
    mo = (_on_readings or MeasuredOracle)(oracle, seen, X)
    measurement, R = mo.measurement, mo.reading_space
    base = build_box_abstraction(
        mo.box_image,
        R,
        inputs,
        cells,
        assumption=oracle.assumption(),
        how=f"reading cells of {measurement.describe()}; successor boxes from the oracle "
        f"{getattr(oracle, 'name', 'oracle')}",
        sources=mo.sources,
        note=(
            "The abstract state is the cell the controller reads; the states that may be read "
            "in a cell are widened by the error (unmeasured coordinates over the whole of X), "
            "and the successor readings are widened again. 'x may be read in the cell' is a "
            "feedback refinement relation (R-0075; reissig2017feedback Sec. VI-B, Thm. VI.4, "
            "Cor. VI.5 with Q-hat = Q o P2; box steps [elementary]); pairs whose state "
            "successors may leave X are disabled. The concrete system is restricted to X, as "
            "for every ddma grid, completed to a strict system by sending a step that would "
            "leave X anywhere in X, which changes no run of the loop since the controller only "
            "uses enabled pairs [elementary]; floating point: boxes are not outward-rounded "
            "beyond the oracle's own margin"
        ),
        system=None,
        method_name=method_name or "ddma.measured",
        successor_sets=successor_sets,
    )
    cls = _measured_class()
    out = cls.__new__(cls)
    out.__dict__.update(base.__dict__)
    out.measurement, out.seen = measurement, seen
    out.state_box = _as_box(X)
    out.oracle_name = getattr(oracle, "name", "oracle")
    out._relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=ReadingConsistency(measurement, out.X),
        interface=CellInputs(out.U),
    )
    if system is not None:
        from ...methods.symbolic import _with_record

        _with_record(out, system, out.method_name)
    return out


def _as_box(X):
    from ..geometry.sets import Box

    return Box(np.asarray(X.lo, float), np.asarray(X.hi, float))


def _cell_consistent(abst):
    Xp = abst.X
    lo, hi = Xp.cell_boxes(np.arange(Xp.n_cells))
    return abst.measurement.consistent_box(lo, hi, abst.state_box)


def _as_set(A, hi):
    if hi is None:
        return A
    from ..geometry.sets import Box

    return Box(np.asarray(A, float), np.asarray(hi, float))


def _consistent_tests(abst, A):
    from ..goal.labels import box_tests

    xlo, xhi, ok = _cell_consistent(abst)
    inside, meeting = box_tests(A, xlo, xhi)
    return inside & ok, meeting & ok


def cells_inside(abst, A, hi=None) -> np.ndarray:
    """Mask of the reading cells whose every state that may be read there lies in the set
    ``A`` of true states (robust label for a safe set or a target). ``A``: any set
    :func:`ddma.core.box_tests` accepts (a :class:`ddma.core.Box`, a union, a set with the
    :class:`ddma.core.BoxTests` capability), or two corners ``A, hi`` of a box. The test is
    made on the box of states that may be read in the cell, so it is conservative; cells no
    state can be read in are False. A run of reading cells inside the mask has every true
    state in ``A`` ([reissig2017feedback] Def. VI.2 [elementary])."""
    return _consistent_tests(abst, _as_set(A, hi))[0]


def cells_meeting(abst, A, hi=None) -> np.ndarray:
    """Mask of the reading cells where some state that may be read there may lie in ``A``
    (for an obstacle: avoid every cell where the mask is True); ``A`` as in
    :func:`cells_inside`."""
    return _consistent_tests(abst, _as_set(A, hi))[1]


def label_readings(abst, propositions, names=None):
    """Conservative labels (:class:`ddma.core.CellLabels`) of the reading cells by named sets
    of true states, for temporal-logic goals: literal ``"a"`` holds on a reading cell only if
    every state that may be read there lies in the set of ``a``, ``"!a"`` only if none does
    (labels of the states related by :class:`ReadingConsistency`, as
    :func:`ddma.core.label_balls` does for balls). Cells no state can be read in get ``"!a"``
    only."""
    from ..goal.labels import CellLabels

    names = tuple(propositions) if names is None else tuple(names)
    missing = [n for n in names if n not in propositions]
    if missing:
        raise KeyError(f"no set for the propositions {missing}")
    n_q = abst.X.n_cells
    inside = np.zeros((n_q, len(names)), bool)
    outside = np.zeros_like(inside)
    for j, n in enumerate(names):
        i, m = _consistent_tests(abst, propositions[n])
        inside[:, j] = i
        outside[:, j] = ~m
    return CellLabels(names, inside, outside)


class MeasuredController:
    """The refined controller that acts on readings: the abstract controller (from
    :func:`ddma.safety` or :func:`ddma.reach_avoid` on a measured abstraction) applied to the
    reading cell that contains the reading ([reissig2017feedback], Thm. VI.4 with
    :math:`\\hat Q = Q \\circ P_2`; R-0075).

    ``controller``: the abstract controller (without progress facts); ``target``: mask of
    reading cells where a reach-avoid run stops (default for a reach-avoid controller: the
    cells of value 0, its target).
    """

    _keeps_estimate = False  # a grid that follows an estimate needs a controller that keeps it

    def __init__(self, controller, target=None):
        abst = controller.abstraction
        if getattr(abst, "measurement", None) is None:
            raise TypeError("the controller was not synthesized on a measured abstraction")
        if getattr(abst, "follows", False) and not self._keeps_estimate:
            raise TypeError(
                "this grid follows how an estimate moves, so its cells are no independent "
                "readings: use EstimatingController"
            )
        if tuple(getattr(controller, "progress", ()) or ()):
            raise ValueError(
                "controllers that rest on progress facts are not supported yet: their value is "
                "a rank and their guarantee rests on the facts (R-0061)"
            )
        if target is None and controller.value is not None:  # reach-avoid: value 0 = target
            target = np.asarray(controller.value) == 0
        self.controller = controller
        self.abstraction = abst
        self.measurement = abst.measurement
        self.target = None if target is None else np.asarray(target, bool).ravel()

    @property
    def seen(self):
        """What the controller sees (:class:`ddma.core.Observation`)."""
        return self.abstraction.seen

    @property
    def guarantee(self):
        """``SpecificationSatisfied`` ("safety" for a controller without values, otherwise
        "reached and known", :data:`ddma.core.REACHED_AND_KNOWN`)
        for the loop in which the controller reads the state with the error of the
        measurement: [reissig2017feedback] Thm. VI.4 and Cor. VI.5 (the abstract controller
        fed with a cell of :math:`\\hat Q = Q \\circ P_2` solves the concrete problem), the
        fixed points of Tabuada 2009 (Thm. 6.6 safety, Thm. 6.10 reach), labels from
        :func:`cells_inside` (R-0075). Depends on the abstraction's guarantee."""
        from ..guarantee.guarantees import Guarantee, SpecificationSatisfied

        spec = "safety" if self.controller.value is None else REACHED_AND_KNOWN
        game = (
            Citation("tabuada2009verification", "Thm. 6.6")
            if spec == "safety"
            else Citation("tabuada2009verification", "Thm. 6.10, avoid states removed")
        )
        return Guarantee(
            SpecificationSatisfied(spec),
            sources=(MEASUREMENT_SOURCES[0], game),
            depends_on=(self.abstraction.guarantee,),
            results=("R-0075",),
            note=(
                "the controller reads x with the error of the measurement and applies an "
                "allowed input of the reading cell that contains the reading; 'x may be read "
                "in the cell' is a feedback refinement relation (R-0075), so Thm. VI.4 / "
                "Cor. VI.5 of reissig2017feedback apply when the safe or target cells were "
                "labelled by cells_inside (every state that may be read there lies in the "
                "set) [elementary]; holds at the sampling instants, from every state whose "
                "first reading falls in a winning cell (every later reading then falls in a "
                "successor cell, which is winning)"
            )
            + self.seen.caveat,
        )

    def cell(self, y) -> int:
        """The reading cell that contains the reading ``y``."""
        return self.abstraction.relation.witness.reading_cell(y)

    def in_domain(self, y) -> bool:
        """True when the reading's cell is in the controller's winning set."""
        return bool(self.controller.domain[self.cell(y)])

    def knows_reached(self, y) -> bool:
        """True when the reading's cell is in the target (reach-avoid): then the state is in it,
        and the controller knows it. The state can be there without this being True."""
        return self.target is not None and bool(self.target[self.cell(y)])

    def allowed_inputs(self, y) -> np.ndarray:
        """The input points (k, m) allowed for the reading ``y`` (empty outside the domain)."""
        idx = self.controller.allowed_inputs(self.cell(y))
        return self.abstraction.U.points[idx]

    def __call__(self, y, pick: str = "first", rng=None) -> np.ndarray:
        """One allowed input point for the reading ``y`` (``pick``: ``"first"`` or
        ``"random"``); ValueError when the reading's cell is outside the domain."""
        pts = self.allowed_inputs(y)
        if len(pts) == 0:
            raise ValueError("the reading's cell is not in the controller's domain")
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            return pts[rng.integers(len(pts))]
        return pts[0]

    def closed_loop(self, x0, step, n_steps: int, rng=None, pick: str = "first"):
        """Simulate the loop: read, choose, step. ``step(x, u) -> x_next`` (one state (n,),
        one input (m,)), ``rng`` draws the measurement errors
        (:meth:`Measurement.read`: uniform in the box; for a :class:`ddma.core.NoisySensor` its
        noise, with the offset at the centre of its box). Stops early
        when a reading falls in the target. Returns ``(xs, ys, us)``: states (T+1, n), readings
        (T+1 or T, n_y), inputs (T, m)."""
        rng = np.random.default_rng() if rng is None else rng
        x = np.asarray(x0, float)
        xs, ys, us = [x], [], []
        for _ in range(int(n_steps)):
            y = self.measurement.read(x[None], rng)[0]
            ys.append(y)
            if self.knows_reached(y):
                break
            u = self(y, pick=pick, rng=rng)
            us.append(u)
            x = np.asarray(step(x, u), float)
            xs.append(x)
        return np.array(xs), np.array(ys), np.array(us)
