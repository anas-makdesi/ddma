"""Relations that hold on average (wave 6 #32, theory page ``R-0109``).

The states of a sampled random system can be read as random variables: a run is
:math:`x_0, x_1 = \\xi_{x_0 u_0}(\\tau), \\dots`, and an input moves one random variable to the
next. Two such states are compared by the distance

.. math:: d_q(x, x') = \\bigl(E\\,\\|x - x'\\|^q\\bigr)^{1/q},

and an approximate simulation relation for this distance (Zamani et al. 2014,
`zamani2014symbolic`, Def. 4.2 with the metric system :math:`S(\\Sigma)` of Sec. V) bounds the
*average* gap between the two systems at each sampling instant. The relation kind is
``"moment_simulation"``.

What it says and what it does not:

- An input of this system is one value for the whole random variable, so the relation speaks of
  inputs that do **not** react to the noise: a plan fixed in advance, for example the one a
  controller of an abstraction without noise makes when it is run on the abstraction. It does not
  cover a controller that measures the real state and picks another abstract state.
- At one instant :math:`\\Pr[\\|x_k - q_k\\| \\ge \\ell] \\le (\\varepsilon / \\ell)^q` (Markov's
  inequality, :func:`moment_tail`); for :math:`N` instants together the bounds add up. Nothing is
  said about the time between two instants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .metrics import metric as _metric
from .relations import (
    Precision,
    Relation,
    RelationError,
    _check_inputs_are_concrete,
    _generic_check,
    _is_random,
)

__all__ = ["MomentBall", "MomentDistance", "moment_tail"]

KIND = "moment_simulation"


def _order(q) -> float:
    q = float(q)
    if not (np.isfinite(q) and q >= 1):
        raise ValueError("the order q must be finite and >= 1")
    return q


def _samples(y) -> np.ndarray:
    """Rows of samples; one point is one sample."""
    return np.atleast_2d(np.asarray(y, dtype=float))


@dataclass(frozen=True, eq=False)
class MomentDistance:
    """Outputs that are random variables, compared by
    :math:`(E\\,\\rho(y, y')^q)^{1/q} \\le \\varepsilon` (`zamani2014symbolic`, Sec. V).

    ``metric`` is :math:`\\rho`, any :class:`~ddma.core.Metric` or a norm (``"inf"``, ``"2"``,
    ``"1"``, a number); ``order`` is :math:`q \\ge 1`. A bound of order :math:`q` is one for
    every smaller order (Jensen's inequality).
    """

    metric: Any = "inf"
    order: float = 2.0
    name: str = field(default="moment_distance", init=False)

    def __post_init__(self):
        object.__setattr__(self, "metric", _metric(self.metric))
        object.__setattr__(self, "order", _order(self.order))

    def distance(self, y_left, y_right) -> float:
        """The distance estimated from samples: rows of ``y_left`` and ``y_right`` drawn
        together (one row stands for a point without randomness)."""
        a, b = np.broadcast_arrays(_samples(y_left), _samples(y_right))
        d = np.asarray(self.metric.distance(a, b), dtype=float)
        return float(np.mean(d**self.order) ** (1.0 / self.order))

    def matches(self, y_left, y_right, precision: Precision | None = None) -> bool:
        """True when :meth:`distance` is at most ``precision.epsilon``. For samples this is an
        estimate, not a test with a confidence."""
        eps = 0.0 if precision is None else precision.epsilon
        return bool(self.distance(y_left, y_right) <= float(eps))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "output_match",
            "name": self.name,
            "metric": self.metric.to_dict(),
            "order": self.order,
        }


@dataclass(frozen=True, eq=False)
class MomentBall:
    """:math:`R = \\{(x, s) : (E\\,\\|x - c_s\\|_M^2)^{1/2} \\le r\\}` for a random variable
    :math:`x` and an abstract state ``s`` with the point ``centers[s]``,
    :math:`\\|e\\|_M^2 = e^\\top M e`. A point without randomness is related when it lies in the
    ellipsoid of radius ``radius`` around the centre."""

    centers: Any
    radius: float
    M: Any
    name: str = field(default="moment_ball", init=False)

    def __post_init__(self):
        c = np.atleast_2d(np.asarray(self.centers, dtype=float))
        M = np.atleast_2d(np.asarray(self.M, dtype=float))
        M = 0.5 * (M + M.T)
        if M.shape != (c.shape[1],) * 2 or not np.linalg.eigvalsh(M)[0] > 0:
            raise ValueError("M must be positive definite, of the dimension of the centres")
        r = float(self.radius)
        if not (np.isfinite(r) and r >= 0):
            raise ValueError("the radius must be finite and >= 0")
        for k, v in (("centers", c), ("M", M), ("radius", r)):
            object.__setattr__(self, k, v)

    def distance(self, x, s) -> float:
        """:math:`(E\\,\\|x - c_s\\|_M^2)^{1/2}` from the rows of ``x`` (samples, or one point)."""
        e = _samples(x) - self.centers[int(np.ravel(s)[0])]
        return float(np.sqrt(np.mean(np.sum((e @ self.M) * e, axis=1))))

    def contains(self, x_c, x_a) -> bool:
        """Whether the pair is related; for samples an estimate."""
        s = int(np.ravel(x_a)[0])
        return 0 <= s < len(self.centers) and self.distance(x_c, s) <= self.radius * (1 + 1e-12)

    def to_dict(self) -> dict:
        """Plain-data form, without the centres."""
        return {
            "type": "witness",
            "name": self.name,
            "n_states": len(self.centers),
            "radius": self.radius,
            "M": self.M.tolist(),
        }


def moment_tail(epsilon, level, order: float = 2.0, instants: int = 1):
    """A bound on the probability that the gap reaches ``level`` at one of ``instants``
    sampling instants, when its moment of order :math:`q` is at most ``epsilon`` at each:
    :math:`\\min(1, N (\\varepsilon / \\ell)^q)` (Markov's inequality, as in
    `zamani2014symbolic`, Prop. 5.11, which uses :math:`q = 1`; the sum over the instants is
    Boole's inequality). Arrays broadcast. Nothing is said between the instants."""
    q, N = _order(order), int(instants)
    eps, level = np.asarray(epsilon, dtype=float), np.asarray(level, dtype=float)
    if not np.all(eps >= 0) or not np.all(level > 0) or N < 1:
        raise ValueError("moment_tail needs epsilon >= 0, level > 0 and at least one instant")
    out = np.minimum(1.0, N * (eps / level) ** q)
    return out if np.ndim(out) else float(out)


def _check_moment(concrete, abstract, relation: Relation) -> None:
    """Approximate simulation on average (`zamani2014symbolic`, Def. 4.2 and Sec. V): the side
    conditions that do not depend on the dynamics.

    - The abstraction is on the left. ``two_sided`` states the bisimulation.
    - The concrete system is random, with the past-independent inputs of the source: no
      worst-case disturbance and no measurement noise. The abstraction has no noise.
    - Outputs are compared by a :class:`MomentDistance`.
    - Every abstract input is one concrete input, the same whatever the noise did.

    That the next states are related again is what the relation's guarantee asserts."""
    from ..capability import has
    from ..system.stochastic_ct import Generator

    _generic_check(concrete, abstract, relation)
    if relation.left != "abstract":
        raise RelationError(f"a {KIND} has the abstraction on the left")
    if not isinstance(relation.output_match, MomentDistance):
        raise RelationError(f"a {KIND} compares outputs by a MomentDistance")
    if not (has(concrete, Generator) or _is_random(concrete)):
        raise RelationError(f"a {KIND} needs a random concrete system")
    if has(abstract, Generator) or _is_random(abstract):
        raise RelationError(f"a {KIND} is defined here for an abstraction without noise")
    for what in ("disturbance", "measurement_noise"):
        if getattr(concrete, what, None) is not None or (
            what == "disturbance" and getattr(concrete, "n_w", 0)
        ):
            raise RelationError(f"a {KIND} is defined for a system without {what}")
    _check_inputs_are_concrete(concrete, abstract, relation, KIND, "Zamani et al. 2014, Sec. V")
