"""Estimators: controllers that act on an estimate of a state they cannot measure.

A sensor shows the gap to the car in front, but not how fast that car drives. An **estimator**
turns the readings so far into an estimate :math:`z` and says which true states still fit it. It
answers three questions (:class:`Estimator`):

1. *How does it start?* :meth:`Estimator.start`, from what is known before the run and the first
   reading;
2. *How does a reading change it?* :meth:`Estimator.update`,
   :math:`z^+ = g(z, u, \\hat y^+)`;
3. *Which true states fit?* :meth:`Estimator.fitting`, a box around a set :math:`S(z)`.

Everything rests on one property, called **the estimate stays right**:

.. math:: x \\in S(z) \\cap X,\\ x^+ \\in F(x, u),\\ \\hat y^+ \\text{ a reading of } x^+
          \\ \\Rightarrow\\ x^+ \\in S(g(z, u, \\hat y^+)).

**Estimators here**

- :class:`LastReading`: forgets everything but the last reading (R-0075);
- :class:`BoundedErrorEstimator`: any estimator from elsewhere, for example an observer in
  continuous time, whose error is known to stay in a box: :math:`S(z) = z - \\mathcal E`;
- :class:`LinearEstimator`: an observer for :math:`x^+ = A x + B u + c + w`,
  :math:`\\hat y = C x + v`; ddma computes and proves its largest error;
- :class:`KnowledgeEstimator`: the knowledge boxes of :mod:`ddma.core.controller.knowledge`
  (R-0076), whose estimate is the box of all states that fit the readings so far.

**Two ways to plan with an estimate** (:func:`build_estimate_abstraction`, a grid on :math:`z`)

- *The estimate as a sensor with an error* ([apazaperez2021symbolic], Thm. 3; [khaled2023framework],
  Sec. VII; [reissig2017feedback], Sec. VI-B). The next estimates are all those near a possible next
  state. This needs only the largest error, so it works for every estimator with a ``sensor``.
- *Follow the estimate.* The estimator also bounds its own next estimates
  (:meth:`LinearEstimator.next_estimates`), and only estimates that pass both tests are kept. For
  piecewise affine systems this is [mickelin2014synthesis], Def. 5 and Thm. 2; for any estimator
  that stays right it is R-0257 (new, reviewed). On the same cells its successors are never more
  than those of the first way.

Knowledge boxes bring their own finite model (:func:`~ddma.core.build_knowledge_abstraction`).

**Limits.** The model and the bounds on disturbance and reading error must be true. The rounding of
the observer itself while it runs (about 1e-15 of the numbers) is not counted. The guarantee
speaks of the sampling instants, and starts when the first estimate is right
(:meth:`LinearEstimator.settling_steps` counts the steps driven before that). The class structure is
a software design (new; no published source).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..geometry.sets import widen
from ..guarantee.guarantees import Citation
from .measurement import BoxMeasurement, MeasuredController, MeasuredOracle, _as_box, _box_arrays

__all__ = [
    "Estimator",
    "EstimateSensor",
    "LastReading",
    "BoundedErrorEstimator",
    "LinearEstimator",
    "KnowledgeEstimator",
    "build_estimate_abstraction",
    "EstimatingController",
]

#: the estimate as a sensor with an error
AS_SENSOR = (
    Citation("apazaperez2021symbolic", "Thm. 3 (grid on the estimate of an observer)"),
    Citation("khaled2023framework", "Sec. VII (observers with a largest error)"),
)
#: planning with the way the estimate moves
FOLLOWED = Citation(
    "mickelin2014synthesis", "Def. 5, Thm. 2 (piecewise affine systems; general form: R-0257)"
)


#: relative room for rounding when a box of possible first states is compared with the error
_ROOM = 1e-9


@runtime_checkable
class Estimator(Protocol):
    """What an estimator must offer (module docstring). ``z`` is a vector or, for estimators with a
    finite memory, an index.

    To plan on a grid of estimates (:func:`build_estimate_abstraction`) it also needs ``sensor``, a
    :class:`~ddma.core.Measurement` that reads the state :math:`x` as the estimate :math:`z`:
    its ``consistent_box`` contains :math:`S(z)`, and its ``reading_box`` every estimate that a
    state fits. Optional: ``next_estimates(zlo, zhi, xlo, xhi, u)``, rows of boxes (k, n_z), or
    (L, k, n_z) for unions, that contain every next estimate from an estimate in ``[zlo, zhi]`` and
    a fitting state in ``[xlo, xhi]``; ``sources``, ``results``: what these rest on."""

    name: str

    def start(self, y, guess=None):
        """The first estimate, from the first reading ``y`` and a box ``guess`` known to hold the
        state. ValueError when it cannot be promised to be right."""
        ...

    def update(self, z, u, y):
        """The next estimate, after the input ``u`` and the next reading ``y``."""
        ...

    def fitting(self, z, X):
        """``(lo, hi)``: a box that contains every state of ``X`` that fits ``z``. ValueError when
        there is none."""
        ...

    def describe(self) -> str:
        """One line in words."""
        ...

    def to_dict(self) -> dict:
        """Plain-data form."""
        ...


@dataclass(frozen=True, eq=False)
class EstimateSensor(BoxMeasurement):
    """An estimate read as a sensor: :math:`z = x + e` with :math:`e` in the box ``error``. With
    ``within`` (a box that contains every true state) the estimate is moved to the nearest point of
    that box, which takes it no further from any state in it [elementary]; the error box must then
    contain 0."""

    within: Any = None

    def __post_init__(self):
        super().__post_init__()
        if self.within is not None and (np.any(self.error_lo > 0) or np.any(self.error_hi < 0)):
            raise ValueError("estimates can be moved into a box only if the error may be 0")

    def reading_box(self, xlo, xhi):
        """Every estimate that a state of the boxes ``[xlo, xhi]`` fits."""
        lo, hi = super().reading_box(xlo, xhi)
        if self.within is None:
            return lo, hi
        a, b = (v[list(self.measured)] for v in _box_arrays(self.within))
        return np.clip(lo, a, b), np.clip(hi, a, b)

    def read(self, x, rng=None, *, u=None, error=None):
        """One estimate per row of ``x`` with an error drawn from its box (for simulation)."""
        z = super().read(x, rng, u=u, error=error)
        if self.within is None:
            return z
        a, b = (v[list(self.measured)] for v in _box_arrays(self.within))
        return np.clip(z, a, b)

    def to_dict(self) -> dict:
        """Plain-data form."""
        out = super().to_dict()
        if self.within is not None:
            out["within"] = [np.asarray(v, float).tolist() for v in _box_arrays(self.within)]
        return out


class _WithSensor:
    """Shared part of the estimators whose fitting set is a box around the estimate."""

    sources: tuple = AS_SENSOR
    results: tuple = ("R-0075", "R-0349")

    def fitting(self, z, X):
        """The box of states of ``X`` that fit ``z``."""
        z = np.asarray(z, float).reshape(1, -1)
        lo, hi, ok = self.sensor.consistent_box(z, z, X)
        if not ok[0]:
            raise ValueError("no state of X fits this estimate")
        return lo[0], hi[0]

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "estimator", "name": self.name, "sensor": self.sensor.to_dict()}


class LastReading(_WithSensor):
    """The estimator without memory: the estimate is the last reading of ``sensor``
    (:class:`~ddma.core.BoxMeasurement`)."""

    name = "last_reading"

    def __init__(self, sensor):
        self.sensor = sensor
        self.sources = (Citation("reissig2017feedback", "Sec. VI-B (measurement errors)"),)
        self.results = ("R-0075",)

    def start(self, y, guess=None):
        """The first reading."""
        return np.array(y, float).ravel()

    def update(self, z, u, y):
        """The new reading."""
        return np.array(y, float).ravel()

    def describe(self) -> str:
        """One line in words."""
        return f"the last reading ({self.sensor.describe()})"


class BoundedErrorEstimator(_WithSensor):
    """An estimator from elsewhere, with a promise about its error.

    - ``rule``: ``rule(z, u, y) -> z_next``. ``y`` is whatever the estimator needs, for an observer
      in continuous time all readings of one period;
    - ``n_x``, ``error``: the state dimension and the box of :math:`z - x`, a radius per coordinate
      or a box. The promise: an error in this box is in it again after every step. **ddma does not
      check it**; the guarantee lists it as an assumption. A bound from an ellipsoid
      :math:`e^\\top P e \\le c` promises less, only for runs that start inside the ellipsoid: check
      that the box around it leads into itself over one step;
    - ``within``: a box that contains all true states; estimates are moved into it;
    - ``why``: where the largest error comes from (text of the assumption);
    - ``certified``: whether that is proven."""

    name = "bounded_error"

    def __init__(self, rule, n_x: int, error, *, within=None, why: str = "", certified=False):
        self.rule = rule
        self.sensor = EstimateSensor(n_x, error, name="estimate", within=within)
        self.why, self.certified = why, bool(certified)

    def _inside(self, z):
        z = np.asarray(z, float).ravel()
        W = self.sensor.within
        return z if W is None else np.clip(z, *_box_arrays(W))

    def start(self, y, guess=None):
        """The middle of ``guess``, when every state of ``guess`` is within the largest error."""
        if guess is None:
            raise ValueError("give a box that holds the first state")
        lo, hi = _box_arrays(guess)
        s = self.sensor
        z = (lo + hi) / 2 + (s.error_lo + s.error_hi) / 2
        room = _ROOM * np.maximum(np.abs(s.error_lo), np.abs(s.error_hi))
        if np.any(z - hi < s.error_lo - room) or np.any(z - lo > s.error_hi + room):
            raise ValueError("the box is too large: a state in it is further away than the error")
        return self._inside(z)

    def update(self, z, u, y):
        """``rule(z, u, y)``, moved into ``within``."""
        return self._inside(self.rule(z, u, y))

    def assumption(self):
        """The promise about the error, as an :class:`~ddma.core.Assumption`."""
        from ..guarantee.guarantees import Assumption

        s = self.sensor
        text = (
            f"when estimate minus state is in [{s.error_lo.tolist()}, {s.error_hi.tolist()}], "
            "it is there again after every step"
        )
        return Assumption(
            "estimation_error",
            text + (f": {self.why}" if self.why else ""),
            certified=self.certified,
        )

    def describe(self) -> str:
        """One line in words."""
        return f"an estimate of known largest error ({self.sensor.describe()})"


def _finite_reading(y):
    y = None if y is None else np.asarray(y, float).ravel()
    if y is None or not np.all(np.isfinite(y)):
        raise ValueError("this estimator needs every reading; knowledge boxes allow lost ones")
    return y


def _box_or_radius(e, n: int, name: str):
    """``(middle, radius)`` of a box, or of ``[-e, e]`` for numbers."""
    if hasattr(e, "lo"):
        lo, hi = _box_arrays(e)
        mid = (lo + hi) / 2
        rad = np.nextafter(np.maximum(hi - mid, mid - lo), np.inf)
    else:
        rad = np.asarray(e, float)
        mid = np.zeros_like(rad)
    mid, rad = (np.broadcast_to(v, (n,)).astype(float) for v in (mid, rad))
    if np.any(~np.isfinite(rad)) or np.any(~np.isfinite(mid)) or np.any(rad < 0):
        raise ValueError(f"{name} must be a bounded box or radii >= 0")
    return mid, rad


class LinearEstimator(_WithSensor):
    """An observer for :math:`x^+ = A x + B u + c + w`, :math:`\\hat y = C x + v`, with
    :math:`w \\in W`, :math:`v \\in V`:

    .. math:: p = A z + B u + c + \\bar w,\\qquad z^+ = p + L (\\hat y^+ - \\bar v - C p),

    first a prediction, then a correction by the new reading (bars: middles of the boxes). The error
    :math:`e = x - z` obeys :math:`e^+ = (I - L C)(A e + w - \\bar w) - L (v - \\bar v)`. So
    :math:`|e| \\le \\varepsilon` stays true when

    .. math:: |(I - L C) A|\\, \\varepsilon + |I - L C|\\, r_w + |L|\\, r_v \\le \\varepsilon

    with the radii :math:`r_w, r_v` [elementary]. The smallest such :math:`\\varepsilon` exists when
    the matrix :math:`|(I - L C) A|` has spectral radius below 1; otherwise this box test proves no
    limit and the class refuses the gain.

    - ``A``, ``B``, ``C``, ``c``: the plant and what is read (mixtures of states are allowed);
    - ``gain``: :math:`L` (:meth:`design` finds one);
    - ``W``, ``V``: boxes, or radii;
    - ``error``: a larger :math:`\\varepsilon` than needed, to start sooner (checked);
    - ``within``: a box that contains all true states; estimates are moved into it."""

    name = "linear_observer"

    def __init__(self, A, B, C, gain, W, V, *, c=None, error=None, within=None):
        self.A = np.atleast_2d(np.asarray(A, float))
        n = self.A.shape[0]
        self.B = np.asarray(B, float).reshape(n, -1)
        self.C = np.atleast_2d(np.asarray(C, float))
        m = self.C.shape[0]
        self.gain = np.asarray(gain, float).reshape(n, m)
        if self.A.shape != (n, n) or self.C.shape[1] != n:
            raise ValueError("A must be square and C needs one column per state")
        self.c = np.zeros(n) if c is None else np.asarray(c, float).reshape(n)
        self.w_mid, self.w_rad = _box_or_radius(W, n, "W")
        self.v_mid, self.v_rad = _box_or_radius(V, m, "V")
        self._K = np.eye(n) - self.gain @ self.C
        self._M = self._up(self._K @ self.A, np.abs(self._K) @ np.abs(self.A))
        self._b = self._grow(
            self._up(self._K, np.eye(n) + np.abs(self.gain) @ np.abs(self.C)) @ self.w_rad
            + np.abs(self.gain) @ self.v_rad
        )
        eps = self._smallest() if error is None else np.broadcast_to(np.asarray(error, float), (n,))
        if np.any(self.error_after(1, eps) > eps):
            raise ValueError(
                f"an error of {np.round(eps, 6).tolist()} need not stay that small; the smallest "
                f"proven one is {np.round(self._smallest(), 6).tolist()}"
            )
        self.error = np.array(eps)
        # a limit that holds also holds when all its entries grow by the same factor (M e + b <= e)
        self._eps = self.error * (1 + 2 * _ROOM)
        self.sensor = EstimateSensor(n, self._eps, name="estimate", within=within)
        self.sources = (*AS_SENSOR, FOLLOWED)
        self.results = ("R-0075", "R-0349", "R-0257")

    @staticmethod
    def _up(value, terms):
        """Entrywise bound on the absolute value of a sum whose terms add up to ``terms``."""
        return np.abs(value) + 1e-14 * terms

    @staticmethod
    def _grow(v):
        return v * (1 + 1e-13)

    def _smallest(self):
        n = len(self._b)
        rho = float(np.abs(np.linalg.eigvals(self._M)).max())
        if rho >= 1 - 1e-9:
            raise ValueError(
                "no largest error can be proven for this gain: |(I - L C) A| has spectral radius "
                f"{rho:.4g}, it must be below 1. Is every state visible in the readings over time?"
            )
        b = self._b + 1e-12 * (self._b.max() + 1e-300)
        return np.linalg.solve(np.eye(n) - (1 + 1e-11) * self._M, (1 + 1e-11) * b)

    @classmethod
    def design(cls, A, B, C, W, V, *, scale=None, **options) -> LinearEstimator:
        """The estimator with the smallest proven error among steady Kalman gains for noise of
        relative sizes :math:`10^{-4}, \\dots, 10^{4}` (a heuristic for the gain; the error is
        proven for the gain it returns). "Smallest" is the largest ratio of the error to ``scale``
        (default: ones). ValueError when none of them has a proven error."""
        A, C = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(C, float))
        n, m = A.shape[0], C.shape[0]
        rw, rv = _box_or_radius(W, n, "W")[1], _box_or_radius(V, m, "V")[1]
        scale = np.ones(n) if scale is None else np.broadcast_to(np.asarray(scale, float), (n,))
        size = max(rw.max(), rv.max(), 1e-9)
        best, value = None, np.inf
        for ratio in 10.0 ** np.arange(-4, 4.5, 0.5):
            Q = np.diag((np.maximum(rw, 1e-3 * size) * ratio) ** 2)
            R = np.diag(np.maximum(rv, 1e-6 * size) ** 2)
            P = Q.copy()
            for _ in range(2000):
                S = C @ P @ C.T + R
                L = np.linalg.solve(S, C @ P).T
                new = A @ (P - L @ C @ P) @ A.T + Q
                new = (new + new.T) / 2
                done = np.abs(new - P).max() <= 1e-12 * np.abs(new).max()
                P = new
                if done or not np.isfinite(P).all():
                    break
            if not np.isfinite(P).all():
                continue
            L = np.linalg.solve(C @ P @ C.T + R, C @ P).T
            try:
                e = cls(A, B, C, L, W, V, **options)
            except ValueError:
                continue
            if (e.error / scale).max() < value:
                best, value = e, float((e.error / scale).max())
        if best is None:
            raise ValueError("no gain tried here has a proven largest error; pass your own gain")
        return best

    def assumption(self):
        """What the error bound rests on: the plant's equation and the sets :math:`W`, :math:`V`."""
        from ..guarantee.guarantees import Assumption

        return Assumption(
            "estimator_model",
            "x+ = A x + B u + c + w and y = C x + v with w in W, v in V, as given to the estimator",
            parameters={"w_radius": self.w_rad.tolist(), "v_radius": self.v_rad.tolist()},
        )

    # ---------------------------------------------------------------- the three questions
    def error_after(self, steps: int, radius) -> np.ndarray:
        """Bound on the error after ``steps`` steps when it is at most ``radius`` now."""
        r = np.broadcast_to(np.asarray(radius, float), self._b.shape)
        for _ in range(int(steps)):
            r = self._grow(self._M @ r + self._b)
        return r

    def settling_steps(self, radius, limit: int = 10_000) -> int | None:
        """After how many steps an error of at most ``radius`` is at most ``error`` (None: not
        proven within ``limit`` steps). These steps are driven without a guarantee."""
        r = np.broadcast_to(np.asarray(radius, float), self._b.shape)
        for k in range(limit + 1):
            if np.all(r <= self.error):
                return k
            r = self.error_after(1, r)
        return None

    def _inside(self, z):
        W = self.sensor.within
        return z if W is None else np.clip(z, *_box_arrays(W))

    def _correct(self, p, y):
        return p + self.gain @ (_finite_reading(y) - self.v_mid - self.C @ p)

    def start(self, y, guess=None):
        """The middle of ``guess``, corrected by the first reading ``y`` when that is needed.
        ValueError when neither is within the largest error for every state of ``guess``:
        then run the estimator for :meth:`settling_steps` steps first."""
        if guess is None:
            raise ValueError("give a box that holds the first state")
        p, r = _box_or_radius(guess, len(self.c), "guess")
        if np.all(r <= self.error * (1 + _ROOM)):
            return self._inside(p)
        after = self._up(self._K, np.eye(len(p)) + np.abs(self.gain) @ np.abs(self.C)) @ r
        if y is not None and np.all(
            self._grow(after + np.abs(self.gain) @ self.v_rad) <= self.error * (1 + _ROOM)
        ):
            return self._inside(self._correct(p, y))
        raise ValueError(
            f"the first state is not known well enough: error up to {r.tolist()}, needed "
            f"{self.error.tolist()}; proven after {self.settling_steps(r)} steps"
        )

    def update(self, z, u, y):
        """Prediction and correction (class docstring)."""
        z, u = np.asarray(z, float).ravel(), np.asarray(u, float).ravel()
        return self._inside(self._correct(self.A @ z + self.B @ u + self.c + self.w_mid, y))

    def next_estimates(self, zlo, zhi, xlo, xhi, u):
        """Every next estimate from an estimate in ``[zlo, zhi]`` (k, n) under ``u`` (k, m):
        :math:`p + L C (A e + w - \\bar w) + L (v - \\bar v)` with :math:`|e| \\le \\varepsilon`
        ([mickelin2014synthesis], Def. 5, for affine systems; box bounds [elementary])."""
        zlo, zhi = np.atleast_2d(zlo), np.atleast_2d(zhi)
        u = np.atleast_2d(np.asarray(u, float))
        Ap, An = np.maximum(self.A, 0), np.minimum(self.A, 0)
        shift = u @ self.B.T + self.c + self.w_mid
        LC = self.gain @ self.C
        terms = np.abs(self.gain) @ np.abs(self.C)
        r = self._grow(
            self._up(LC @ self.A, terms @ np.abs(self.A)) @ self._eps
            + self._up(LC, terms) @ self.w_rad
            + np.abs(self.gain) @ self.v_rad
        )
        size = np.abs(self.A) @ np.maximum(np.abs(zlo), np.abs(zhi)).T
        size = size.T + np.abs(u) @ np.abs(self.B).T + np.abs(self.c) + np.abs(self.w_mid)
        r = r + 1e-14 * (size + size @ terms.T)
        return (
            self._inside(zlo @ Ap.T + zhi @ An.T + shift - r),
            self._inside(zhi @ Ap.T + zlo @ An.T + shift + r),
        )

    def describe(self) -> str:
        """One line in words."""
        return f"a linear observer with error at most {np.round(self.error, 6).tolist()}"

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {**super().to_dict(), "gain": self.gain.tolist(), "error": self.error.tolist()}


class KnowledgeEstimator:
    """Knowledge boxes as an estimator (R-0076): the estimate is the index of a box of
    ``abstraction`` (:func:`~ddma.core.build_knowledge_abstraction`), and the box holds every state
    that fits all readings and inputs so far. The finite model for planning is ``abstraction``."""

    name = "knowledge_boxes"

    def __init__(self, abstraction):
        self.abstraction = abstraction

    def start(self, y, guess=None) -> int:
        """The box of the states that may be read as ``y``. ``guess`` is not used."""
        q = int(self.abstraction.start[self.abstraction.reading_cell(y)])
        if q < 0:
            raise ValueError("no state of X can be read in this reading's cell")
        return q

    def update(self, z, u, y) -> int:
        """The next box; ``y`` None: the reading was lost."""
        a = self.abstraction
        p = np.flatnonzero(np.all(a.inputs == np.asarray(u, float).ravel(), axis=1))
        if p.size == 0:
            raise ValueError("u is not an input point of the abstraction")
        if y is None:
            return a.update_lost(int(z), int(p[0]))
        return a.update(int(z), int(p[0]), a.reading_cell(y))

    def fitting(self, z, X):
        """The knowledge box, cut to ``X``."""
        lo, hi = self.abstraction.boxes(int(z))
        Xlo, Xhi = _box_arrays(X)
        lo, hi = np.maximum(lo[0], Xlo), np.minimum(hi[0], Xhi)
        if np.any(lo > hi):
            raise ValueError("no state of X fits this estimate")
        return lo, hi

    def describe(self) -> str:
        """One line in words."""
        return f"a knowledge box ({self.abstraction.n_states} boxes)"

    def to_dict(self) -> dict:
        """Plain-data form."""
        params = self.abstraction.method_parameters()
        return {"type": "estimator", "name": self.name, "abstraction": params}


# ---------------------------------------------------------------------------- planning
class _FollowingOracle(MeasuredOracle):
    """Next estimates that pass both tests: near a possible next state, and among the estimator's
    own next estimates (R-0257)."""

    def __init__(self, estimator, oracle, seen, X):
        super().__init__(oracle, seen, X)
        self.estimator = estimator

    def box_image(self, lo, hi, u):
        """Boxes of estimates that may follow the estimates ``[lo, hi]`` under ``u``."""
        alo, ahi = super().box_image(lo, hi, u)
        xlo, xhi, _ = self.measurement.consistent_box(lo, hi, self.X)
        blo, bhi = (
            np.asarray(v, float) for v in self.estimator.next_estimates(lo, hi, xlo, xhi, u)
        )
        blo, bhi = widen(blo, bhi, 1e-14)
        single = alo.ndim == 2 and blo.ndim == 2
        alo, ahi, blo, bhi = (v if v.ndim == 3 else v[None] for v in (alo, ahi, blo, bhi))
        refused = np.any(ahi < np.asarray(self.reading_space.lo, float), axis=(0, 2))
        shape = (len(alo) * len(blo), *alo.shape[1:])
        lo2 = np.maximum(alo[:, None], blo[None]).reshape(shape)
        hi2 = np.minimum(ahi[:, None], bhi[None]).reshape(shape)
        empty = np.any(lo2 > hi2, axis=2)
        # a pair of pieces without a common point holds no next estimate: put it on another piece
        first = np.argmin(empty, axis=0)
        rows = np.arange(shape[1])
        none = empty.all(axis=0)  # only by rounding: keep the first way
        flo, fhi = lo2[first, rows], hi2[first, rows]
        flo[none], fhi[none] = alo.min(0)[none], ahi.max(0)[none]
        lo2, hi2 = np.where(empty[..., None], flo, lo2), np.where(empty[..., None], fhi, hi2)
        lo2[:, refused], hi2[:, refused] = alo[0][refused], ahi[0][refused]
        return (lo2[0], hi2[0]) if single else (lo2, hi2)


@dataclass(frozen=True, eq=False)
class EstimateInCell:
    """The relation :math:`\\{((x, z), q) : z \\in q,\\ x \\in S(z) \\cap X\\}` between the plant
    together with its estimator and the cells of estimates ([apazaperez2021symbolic], eq. (12)).
    The state alone does not say which cell the controller is in."""

    measurement: Any
    partition: Any
    state_box: Any
    name: str = field(default="estimate_in_cell", init=False)

    def reading_cell(self, z) -> int:
        """The cell that contains the estimate ``z``; ValueError outside the grid."""
        from .measurement import ReadingConsistency

        return ReadingConsistency(self.measurement, self.partition).reading_cell(z)

    def contains(self, x_c, x_a) -> bool:
        """``x_c = (x, z)``: ``z`` lies in the cell ``x_a`` and ``x`` fits ``z``."""
        x, z = (np.asarray(v, float).reshape(1, -1) for v in x_c)
        lo, hi, ok = self.measurement.consistent_box(z, z, self.state_box)
        clo, chi = self.partition.cell_boxes(np.array([int(x_a)]))
        return bool(ok[0] and np.all((lo <= x) & (x <= hi)) and np.all((clo <= z) & (z <= chi)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        shape = getattr(self.partition, "shape", (self.partition.n_cells,))
        return {
            "type": "witness",
            "name": self.name,
            "measurement": self.measurement.to_dict(),
            "shape": [int(s) for s in shape],
        }


def _estimate_class():
    from .measurement import _measured_class

    class EstimateAbstraction(_measured_class()):
        """A grid of estimates (:func:`build_estimate_abstraction`). ``estimator``; ``follows``:
        whether the way the estimate moves was used; ``measurement``: the estimate as a sensor."""

        method_name = "ddma.estimate"
        estimator = None
        follows = False

        @property
        def guarantee(self):
            """The relation :class:`EstimateInCell` is a feedback refinement from the plant with
            its estimator to the grid, given the assumptions of the oracle and the estimator."""
            import dataclasses

            g, e = super().guarantee, self.estimator
            promise = (e.assumption(),) if hasattr(e, "assumption") else ()
            own = [s for s in getattr(e, "sources", ()) if self.follows or s != FOLLOWED]
            results = [r for r in getattr(e, "results", ()) if self.follows or r != "R-0257"]
            if self.follows:
                results.append("R-0257")
            return dataclasses.replace(
                g,
                status="new_unproven" if self.follows else g.status,
                assumptions=(*g.assumptions, *promise),
                sources=tuple(dict.fromkeys((*own, *g.sources))),
                results=tuple(dict.fromkeys((*g.results, *results))),
                note=f"the controller acts on {e.describe()}; "
                + ("its own next estimates are used; " if self.follows else "")
                + "holds from the instant at which the estimate is right. "
                + (g.note or ""),
            )

        def method_parameters(self) -> dict:
            """Grid, inputs and the estimator."""
            out = super().method_parameters()
            return {**out, "estimator": self.estimator.to_dict(), "follows": self.follows}

        def as_abstraction(self, system=None):
            """Not available: the concrete system is the plant together with its estimator, for
            which ddma builds no record yet."""
            raise TypeError(
                "a grid of estimates abstracts the plant together with its estimator, not the "
                "plant alone; use its guarantee and EstimatingController"
            )

    return EstimateAbstraction


def build_estimate_abstraction(
    oracle, estimator, X, inputs, cells, *, follow: bool | None = None, successor_sets="union"
):
    """Finite model on a grid of estimates (module docstring).

    - ``oracle``: a successor oracle on true states (:class:`~ddma.core.SuccessorOracle`), for the
      same plant as the estimator;
    - ``estimator``: an :class:`Estimator` with a ``sensor``;
    - ``X``: the box of true states; a pair whose next state may leave it is disabled;
    - ``inputs``, ``cells``: as in :func:`~ddma.core.build_measured_abstraction`;
    - ``follow``: use ``estimator.next_estimates`` too (default: when it has them).

    Label its cells with :func:`~ddma.core.cells_inside` (every state that fits an estimate of the
    cell lies in the set), solve with :func:`ddma.safety` or :func:`ddma.reach_avoid`, and run the
    result with :class:`EstimatingController`."""
    from functools import partial

    from ..relation.relations import CellInputs, Relation
    from .measurement import build_measured_abstraction

    if isinstance(estimator, KnowledgeEstimator):
        raise TypeError("knowledge boxes bring their own finite model: estimator.abstraction")
    if getattr(estimator, "sensor", None) is None:
        raise TypeError("a grid of estimates needs an estimator with a sensor")
    can = callable(getattr(estimator, "next_estimates", None))
    if follow and not can:
        raise ValueError(f"the estimator {estimator.name} does not say how its estimates move")
    follow = can if follow is None else bool(follow)
    within = getattr(estimator.sensor, "within", None)
    if within is not None:
        (a, b), (Xlo, Xhi) = _box_arrays(within), _box_arrays(X)
        if np.any(a > Xlo) or np.any(b < Xhi):
            raise ValueError("the estimator's box 'within' must contain X, all true states")
    base = build_measured_abstraction(
        oracle,
        estimator.sensor,
        X,
        inputs,
        cells,
        method_name="ddma.estimate",
        successor_sets=successor_sets,
        _on_readings=partial(_FollowingOracle, estimator) if follow else None,
    )
    cls = _estimate_class()
    out = cls.__new__(cls)
    out.__dict__.update(base.__dict__)
    out.estimator, out.follows = estimator, follow
    out._relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=EstimateInCell(estimator.sensor, out.X, _as_box(X)),
        interface=CellInputs(out.U),
    )
    return out


class _ByEstimate(MeasuredController):
    _keeps_estimate = True


class EstimatingController:
    """A controller that keeps an estimate and acts on it.

    ``controller``: from :func:`ddma.safety` or :func:`ddma.reach_avoid` on a grid of estimates or
    on knowledge boxes; ``estimator``: default the one of the grid. :meth:`start`, then in turn
    :meth:`choose` and :meth:`observe`."""

    def __init__(self, controller, estimator=None, target=None):
        abst = controller.abstraction
        mine = getattr(abst, "estimator", None)
        estimator = mine if estimator is None else estimator
        if estimator is None or (mine is not estimator and _model(estimator) is not abst):
            raise TypeError("the controller was not found for this estimator")
        if mine is None:
            from .knowledge import KnowledgeController

            self._inner = KnowledgeController(controller, target)
        else:
            self._inner = _ByEstimate(controller, target)
        self.controller, self.abstraction, self.estimator = controller, abst, estimator
        self.target = self._inner.target
        self.estimate = None

    @property
    def guarantee(self):
        """``SpecificationSatisfied`` ("safety", or "reached and known" for a target) at the
        sampling instants, for every true state in ``X`` that fits the first estimate, when that
        estimate lies in the domain; rests on the guarantee of the finite model."""
        import dataclasses

        g = self._inner.guarantee
        if self.abstraction is _model(self.estimator):
            return g
        model = self.abstraction.guarantee
        return dataclasses.replace(
            g,
            status="new_unproven" if model.status == "new_unproven" else g.status,
            results=tuple(dict.fromkeys((*g.results, *model.results))),
            note="holds at the sampling instants for every true state of X that fits the first "
            "estimate, when its cell is winning and the safe or target cells were labelled with "
            "cells_inside",
        )

    def _cell(self) -> int:
        if self.estimate is None:
            raise ValueError("call start() first")
        if self.abstraction is _model(self.estimator):
            return int(self.estimate)
        return self.abstraction.relation.witness.reading_cell(self.estimate)

    def start(self, y, guess=None):
        """Take the first reading (and a box that holds the first state); returns the estimate."""
        self.estimate = self.estimator.start(y, guess)
        return self.estimate

    def observe(self, u, y):
        """After the input ``u`` was applied, take the next reading; returns the estimate."""
        if self.estimate is None:
            raise ValueError("call start() first")
        self.estimate = self.estimator.update(self.estimate, u, y)
        return self.estimate

    def fitting(self):
        """``(lo, hi)``: a box around all states of ``X`` that fit the estimate."""
        return self.estimator.fitting(self.estimate, self.abstraction.state_box)

    def in_domain(self) -> bool:
        """Whether the guarantee holds from the present estimate."""
        return bool(self.controller.domain[self._cell()])

    def knows_reached(self) -> bool:
        """Whether every state that fits the estimate is in the target."""
        return self.target is not None and bool(self.target[self._cell()])

    def choose(self, pick: str = "first", rng=None) -> np.ndarray:
        """An allowed input (``pick``: ``"first"`` or ``"random"``); ValueError outside the
        domain."""
        idx = np.asarray(self.controller.allowed_inputs(self._cell()))
        if len(idx) == 0:
            raise ValueError("the estimate is not in the controller's domain")
        k = 0
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            k = int(rng.integers(len(idx)))
        return self._points()[int(idx[k])]

    def _points(self) -> np.ndarray:
        a = self.abstraction
        return np.asarray(a.inputs if self.abstraction is _model(self.estimator) else a.U.points)

    def closed_loop(self, x0, step, read, n_steps: int, *, guess=None, rng=None, pick="first"):
        """Simulate. ``step(x, u) -> x_next``; ``read(x) -> y``. Stops early in the target. Returns
        ``xs`` (T+1, n), ``us`` (T, m) and the list of estimates."""
        x = np.asarray(x0, float).ravel()
        xs, us, zs = [x], [], [self.start(read(x), guess)]
        for _ in range(int(n_steps)):
            if self.knows_reached():
                break
            u = self.choose(pick, rng)
            x = np.asarray(step(x, u), float).ravel()
            us.append(u)
            xs.append(x)
            zs.append(self.observe(u, read(x)))
        return np.array(xs), np.array(us), zs


def _model(estimator):
    """The finite model that an estimator brings itself, or None."""
    return getattr(estimator, "abstraction", None)
