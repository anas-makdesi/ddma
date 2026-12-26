"""What the controller sees: one class for every kind of reading.

The controller sees :math:`y` instead of the state :math:`x`. An :class:`Observation` says what
:math:`y` tells about :math:`x`. It has three parts:

- ``sensor``: what one reading says about the state it was taken of
  (:class:`~ddma.core.Measurement`). The error may have a hard limit
  (:class:`~ddma.core.BoxMeasurement`) or follow a known law
  (:class:`~ddma.core.NoisySensor`). None: the state itself is read;
- ``losses``: which readings never arrive (:class:`~ddma.core.ReadingLosses`);
- ``delay``: after how many sampling periods, at most, the others arrive. A reading that is used at
  instant :math:`k` then speaks of :math:`x_{k - \\text{delay}}`.

**Every sensor answers the same two questions**, whichever kind it is:

1. *What is possible?* :meth:`Observation.possible_states`, the states in which a reading may be
   taken, and :meth:`Observation.possible_readings`, the readings that a state may give. Methods
   that count on the worst case need only these.
2. *How likely is it?* :meth:`Observation.chances`, the lowest and the highest probability of a
   reading over a cell of states. For an error with a hard limit alone they are 0 or 1: the
   reading is ruled out, certain, or neither (then 0 and 1).

So a method asks the question it needs and works for both kinds of sensor (theory register R-0303).
For a thermometer with an error of at most 0.3 that shows 19.9, the states are
:math:`[19.6, 20.2]`. For one with a normal error every state stays possible, and only the
probabilities say more.

**Who uses it.** :func:`~ddma.core.build_measured_abstraction` (a controller without memory),
:func:`~ddma.core.build_knowledge_abstraction` (one that remembers, also with losses) and
:func:`~ddma.core.sensed_abstraction` (probabilities) take an :class:`Observation` or a bare
sensor. :class:`ddma.methods.late_readings.LostReadings` adds losses to a finite model, and
:func:`ddma.methods.late_readings.late_safety` delays. Every such model and controller says what is
seen in its attribute ``seen``. A method that cannot handle a part refuses it
(:meth:`Observation.without`), so that nothing is dropped silently.

**Room left.** New kinds of sensors are classes with the methods of
:class:`~ddma.core.Measurement`. An estimate of the state with a known largest error is one of
them. Losses and delays that follow a law are further values of ``losses`` and ``delay``; the
methods refuse them until they can use them. The class structure is a software design (new; no
published source).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .losses import ReadingLosses
from .measurement import BoxMeasurement, Measurement

__all__ = ["Observation", "seen_by"]


@dataclass(frozen=True, eq=False)
class Observation:
    """What the controller sees instead of the state (module docstring).

    - ``sensor``: a :class:`~ddma.core.Measurement`, or None when the state itself is read;
    - ``losses``: the :class:`~ddma.core.ReadingLosses`; None: every reading arrives;
    - ``delay``: the most sampling periods until a reading is used, an integer."""

    sensor: Any = None
    losses: ReadingLosses | None = None
    delay: int = 0

    def __post_init__(self):
        if self.sensor is not None and not isinstance(self.sensor, Measurement):
            raise TypeError(
                f"{type(self.sensor).__name__} is no sensor: it lacks a part of Measurement"
            )
        if self.losses is None:
            object.__setattr__(self, "losses", ReadingLosses.none())
        if not isinstance(self.losses, ReadingLosses):
            raise TypeError("losses must be a ReadingLosses")
        d = self.delay
        if not np.isscalar(d) or d != int(d) or d < 0:
            raise ValueError("delay must be a whole number of periods, 0 or more")
        object.__setattr__(self, "delay", int(d))

    @classmethod
    def of(cls, seen) -> Observation:
        """``seen`` itself, or a bare sensor (None: the state) whose readings all arrive at
        once."""
        return seen if isinstance(seen, cls) else cls(seen)

    @property
    def exact(self) -> bool:
        """The state itself is read (perhaps late, perhaps not always)."""
        return self.sensor is None

    @property
    def lossy(self) -> bool:
        """Whether a reading may get lost."""
        return max(self.losses.lost) >= 0

    def without(self, *parts: str, method: str, instead: str = "") -> Observation:
        """This record, when none of ``parts`` (``"losses"``, ``"delay"``) is in it; ValueError
        otherwise. For a ``method`` that cannot handle them; ``instead`` says what can."""
        found = {"losses": self.lossy, "delay": self.delay > 0}
        bad = [p for p in parts if found[p]]
        if bad:
            raise ValueError(
                f"{method} cannot handle {' and '.join(bad)} of readings"
                + (f"; {instead}" if instead else "")
            )
        return self

    def sensor_for(self, n_x: int):
        """The sensor as a record for ``n_x`` coordinates: exact reading is an error of 0."""
        return BoxMeasurement(n_x, 0.0) if self.sensor is None else self.sensor

    # ------------------------------------------------------- what a reading that arrives says
    def possible_states(self, ylo, yhi, X):
        """``(xlo, xhi, ok)``: per row a box that holds every state of the box ``X`` at which a
        reading in ``[ylo, yhi]`` (k, n_y) may be taken; ``ok`` is False where there is none.
        With a sensor whose noise has no hard limit this can be all of ``X``."""
        return self.sensor_for(np.size(X.lo)).consistent_box(ylo, yhi, X)

    def possible_readings(self, xlo, xhi):
        """``(ylo, yhi)``: per row a box that holds every reading that may be taken at the states
        of ``[xlo, xhi]`` (k, n_x). Its ends are infinite where the noise has no hard limit."""
        return self.sensor_for(np.shape(xlo)[-1]).reading_box(xlo, xhi)

    def chances(self, xlo, xhi, ylo, yhi, u_lo=None, u_hi=None):
        """``(least, most)``, (cells, boxes) each: bounds on the probability that a reading taken
        at a state of the cell ``[xlo, xhi]`` lies in the box ``[ylo, yhi]``, whatever the part
        of the error with a hard limit does. The boxes are closed, so two boxes that share an edge
        both count a reading on it; :func:`~ddma.core.reading_ranges` gives the numbers for boxes
        that split the readings. ``u_lo``, ``u_hi``: the inputs, for a sensor that
        depends on them."""
        sensor = self.sensor_for(np.shape(xlo)[-1])
        return sensor.box_range(xlo, xhi, ylo, yhi, u_lo, u_hi)

    def read(self, x, rng=None, u=None):
        """One reading per row of ``x`` (for simulation); it does not draw losses or delays. The
        state itself is copied, without using ``rng``."""
        if self.sensor is None:
            return np.array(np.atleast_2d(x), float)
        return self.sensor.read(x, rng, u=u)

    @property
    def caveat(self) -> str:
        """What a guarantee for the worst case has to add for this sensor: with random noise that
        has a hard limit it holds with probability 1 (R-0303, item 2). Otherwise empty."""
        if getattr(self.sensor, "law", None) is None:
            return ""
        return (
            "; the noise of the readings keeps its hard limit with probability 1, and so all of "
            "this holds with probability 1 (R-0303)"
        )

    # --------------------------------------------------------------------------------- records
    def describe(self) -> str:
        """One line in words."""
        text = "reads the state" if self.sensor is None else self.sensor.describe()
        if self.lossy:
            text += f"; readings: {self.losses.name}"
        if self.delay:
            text += f"; used {self.delay} period{'s' * (self.delay > 1)} later"
        return text

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "observation",
            "sensor": None if self.sensor is None else self.sensor.to_dict(),
            "losses": self.losses.to_dict(),
            "delay": self.delay,
        }


def seen_by(model) -> Observation:
    """What a controller of ``model`` sees: its attribute ``seen``; for other models on reading
    cells their sensor; otherwise the state itself."""
    seen = getattr(model, "seen", None)
    if seen is None:
        witness = getattr(getattr(model, "relation", None), "witness", None)
        seen = Observation(getattr(witness, "measurement", None))
    return seen


def with_losses(seen: Observation, losses: ReadingLosses) -> Observation:
    """``seen`` with the loss pattern ``losses`` in place of none."""
    return replace(seen.without("losses", method="a second loss pattern"), losses=losses)
