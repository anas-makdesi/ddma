"""The benchmark record and the concrete types it holds (roadmap item M0.3).

The types are deliberately small and concrete (callables and boxes). Each field is an object
rather than a flag, so that entries with other kinds of sets, continuous time, stochastic noise
or temporal-logic specifications fit without changing the record: those add new set, noise or
specification objects, not new fields. In roadmap item M1.5 the system field switches to the
core system classes.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

TIME_DOMAINS = ("discrete", "continuous", "map")
SPEC_KINDS = ("none", "safety", "reach_avoid", "assume_guarantee", "ltl")
STATUSES = ("verified", "partial")


def _deep_freeze(value):
    """Return a read-only copy of ``value``: mappings become read-only proxies, lists and
    tuples become tuples, NumPy arrays become read-only copies (recursively)."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: _deep_freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_deep_freeze(v) for v in value)
    if isinstance(value, np.ndarray):
        arr = value.copy()
        arr.flags.writeable = False
        return arr
    return value


def _frozen(mapping):
    return _deep_freeze(dict(mapping or {}))


@dataclass(frozen=True)
class Box:
    """Axis-aligned box ``[lo, hi]`` in :math:`\\mathbb{R}^n` (closed, bounds may be infinite).

    The first set type of the benchmark suite. Other sets (zonotopes, polytopes, ellipsoids)
    will provide the same three members: ``dim``, ``contains`` and ``sample``.

    Provisional: this class may change without a deprecation period until roadmap item
    M1.5, when the benchmark records switch to the core set classes.
    """

    lo: np.ndarray
    hi: np.ndarray

    def __post_init__(self):
        lo = np.atleast_1d(np.asarray(self.lo, dtype=float)).copy()
        hi = np.atleast_1d(np.asarray(self.hi, dtype=float)).copy()
        if lo.shape != hi.shape or lo.ndim != 1:
            raise ValueError("lo and hi must be 1-D arrays of the same length")
        if np.any(lo > hi):
            raise ValueError("empty box: lo > hi")
        lo.flags.writeable = False
        hi.flags.writeable = False
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)

    @property
    def dim(self) -> int:
        """Dimension of the space the box lives in."""
        return self.lo.size

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` (shape ``(K, dim)`` or ``(dim,)``) lies in the box."""
        x = np.asarray(x, dtype=float)
        return np.all((x >= self.lo) & (x <= self.hi), axis=-1)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` points drawn uniformly in the box, shape ``(n, dim)`` (bounds must be finite)."""
        if not (np.all(np.isfinite(self.lo)) and np.all(np.isfinite(self.hi))):
            raise ValueError("cannot sample uniformly from an unbounded box")
        return rng.uniform(self.lo, self.hi, (n, self.dim))

    def __eq__(self, other):
        return (
            isinstance(other, Box)
            and np.array_equal(self.lo, other.lo)
            and np.array_equal(self.hi, other.hi)
        )

    __hash__ = None


@dataclass(frozen=True)
class FiniteSet:
    """Finite set of points in :math:`\\mathbb{R}^n`, one point per row of ``points``.

    For discrete inputs such as the modes of a switched system. Provides the same members as
    :class:`Box`: ``dim``, ``contains`` and ``sample``.

    Provisional: this class may change without a deprecation period until roadmap item
    M1.5, when the benchmark records switch to the core set classes.
    """

    points: np.ndarray

    def __post_init__(self):
        pts = np.asarray(self.points, dtype=float)
        pts = pts.reshape(-1, 1) if pts.ndim == 1 else pts.copy()
        if pts.ndim != 2 or pts.shape[0] == 0:
            raise ValueError("points must be a non-empty (k, dim) array")
        pts.flags.writeable = False
        object.__setattr__(self, "points", pts)

    @property
    def dim(self) -> int:
        """Dimension of the space the points live in."""
        return self.points.shape[1]

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` (shape ``(K, dim)`` or ``(dim,)``) is one of the points.

        For a one-dimensional set a scalar or a 1-D array of ``K`` values also works (one
        answer per value).
        """
        x = np.asarray(x, dtype=float)
        if x.ndim == 0 or (x.ndim == 1 and self.dim == 1):
            x = x.reshape(-1, 1)
        return np.any(np.all(x[..., None, :] == self.points, axis=-1), axis=-1)

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` points drawn uniformly among ``points``, shape ``(n, dim)``."""
        return self.points[rng.integers(0, len(self.points), n)]

    def __eq__(self, other):
        return isinstance(other, FiniteSet) and np.array_equal(self.points, other.points)

    __hash__ = None


@dataclass(frozen=True)
class System:
    """A system given by a vectorised callable.

    ``dynamics(x, u, w)`` takes arrays of shapes ``(K, n_x)``, ``(K, n_u)``, ``(K, n_w)`` and
    returns an array with one row per sample. Its meaning depends on ``time``:

    - ``"discrete"``: the successor :math:`x^+ = f(x, u, w)`; ``tau`` is the sampling period
      when the model was obtained from a continuous-time one (``None`` otherwise).
    - ``"continuous"``: the vector field :math:`\\dot x = f(x, u, w)`; ``tau`` is the sampling
      period the source used to obtain a discrete-time model (``None`` if it used none).
    - ``"map"``: a static set-valued map :math:`F(z) = f(z) + W` with no state
      (``n_x = 0``): ``u`` is the regressor :math:`z` and the value has ``n_r`` columns.

    ``known_part`` is the known part :math:`g(x, u)` when the source splits the dynamics into
    a known and an unknown part, :math:`x^+ \\in f(x, u) + g(x, u) + W` (thesis, Ch. 4).

    Provisional: this class may change without a deprecation period until roadmap item
    M1.5, when the benchmark records switch to the core system classes (with outputs, an
    initial set and a time-domain object).
    """

    dynamics: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
    time: str
    n_x: int
    n_u: int
    n_w: int
    n_r: int | None = None
    tau: float | None = None
    known_part: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
    state_names: tuple[str, ...] = ()
    input_names: tuple[str, ...] = ()
    disturbance_names: tuple[str, ...] = ()

    def __post_init__(self):
        if self.time not in TIME_DOMAINS:
            raise ValueError(f"time must be one of {TIME_DOMAINS}, got {self.time!r}")
        if self.time == "map" and self.n_x != 0:
            raise ValueError("a static map has no state (n_x = 0)")
        if self.n_r is None:
            object.__setattr__(self, "n_r", self.n_x)

    def __call__(self, x, u, w=None) -> np.ndarray:
        """Evaluate ``dynamics`` on a batch (2-D arrays) or one point (1-D arrays).

        ``w`` defaults to zero; a 1-D call returns a 1-D array.
        """
        single = np.ndim(u) == 1
        u = np.atleast_2d(np.asarray(u, dtype=float))
        K = u.shape[0]
        x = np.zeros((K, 0)) if self.n_x == 0 and x is None else x
        x = np.atleast_2d(np.asarray(x, dtype=float)).reshape(K, self.n_x)
        w = np.zeros((K, self.n_w)) if w is None else np.asarray(w, dtype=float)
        w = w.reshape(K, self.n_w)
        out = np.asarray(self.dynamics(x, u, w), dtype=float)
        return out[0] if single else out

    def simulate(self, x0, inputs, disturbances=None) -> np.ndarray:
        """Trajectory of a discrete-time system, shape ``(N + 1, n_x)``.

        ``inputs`` has shape ``(N, n_u)``; ``disturbances`` has shape ``(N, n_w)`` (zero if
        omitted). Row ``k`` of the result is :math:`x_k`, starting from ``x0``.
        """
        if self.time != "discrete":
            raise NotImplementedError("simulate is defined for discrete-time systems only")
        inputs = np.asarray(inputs, dtype=float).reshape(-1, self.n_u)
        N = inputs.shape[0]
        if disturbances is None:
            disturbances = np.zeros((N, self.n_w))
        disturbances = np.asarray(disturbances, dtype=float).reshape(N, self.n_w)
        xs = np.empty((N + 1, self.n_x))
        xs[0] = x0
        for k in range(N):
            xs[k + 1] = self(xs[k], inputs[k], disturbances[k])
        return xs


@dataclass(frozen=True)
class Noise:
    """Noise acting on a system and on its data.

    ``process`` is the set :math:`W` of the disturbance :math:`w` (``None`` if there is none);
    ``measurement`` the set of the measurement noise :math:`v` on the data (planned; no entry
    has one yet). ``distribution`` is the law of :math:`w` for a stochastic system: an object
    with a ``sample(rng, n)`` method. When it is ``None``, :math:`w` is only known to lie in
    ``process`` (worst case); ``data_law`` then records how the source drew :math:`w` to
    generate data (``"uniform"``, or ``None`` when the source does not say).
    """

    process: Box | None = None
    measurement: Box | None = None
    distribution: Any = None
    data_law: str | None = None

    @property
    def kind(self) -> str:
        """``"none"``, ``"bounded"`` (worst case over a set) or ``"stochastic"``."""
        if self.distribution is not None:
            return "stochastic"
        if self.process is None and self.measurement is None:
            return "none"
        return "bounded"

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` disturbance values: from ``distribution`` if given, else uniform on ``process``.

        Returns shape ``(n, 0)`` when there is no process noise.
        """
        if self.distribution is not None:
            return np.asarray(self.distribution.sample(rng, n), dtype=float)
        if self.process is None:
            return np.zeros((n, 0))
        return self.process.sample(rng, n)


@dataclass(frozen=True)
class Specification:
    """What is to be enforced or computed on the benchmark.

    ``kind`` is one of ``"none"`` (a model-fitting benchmark), ``"safety"`` (stay in
    ``sets["safe"]``; the maximal controlled invariant set is sought), ``"reach_avoid"``
    (reach ``sets["target"]`` avoiding ``sets["avoid"]``), ``"assume_guarantee"`` (if the
    environment stays in ``sets["assumption"]``, keep the state in ``sets["guarantee"]``) and
    ``"ltl"`` (``formula`` over the named ``sets``).
    """

    kind: str
    sets: Mapping[str, Box] = field(default_factory=dict)
    formula: str | None = None
    description: str = ""

    def __post_init__(self):
        if self.kind not in SPEC_KINDS:
            raise ValueError(f"kind must be one of {SPEC_KINDS}, got {self.kind!r}")
        object.__setattr__(self, "sets", _frozen(self.sets))


@dataclass(frozen=True)
class Source:
    """Where an entry comes from: a key of ``docs/references.bib`` and the place in it."""

    key: str
    location: str
    notes: str = ""


@dataclass(frozen=True)
class Benchmark:
    """One entry of the benchmark suite.

    Fields:

    - ``id``: the entry's name, also its module name (``ddma.benchmarks.<id>``);
      ``catalogue_id`` is the entry's label in the benchmark catalogue (e.g. ``"A3"``).
    - ``system``: the dynamics (:class:`System`).
    - ``sets``: named sets. ``"X"`` and ``"U"`` are the state and input sets of the source,
      ``"X_data"``, ``"U_data"`` the domains the source sampled its data from (a static map
      has ``"Z"`` only).
    - ``noise``: :class:`Noise`; ``spec``: :class:`Specification`.
    - ``tags``: structural properties (``"monotone"``, ``"bounded_derivatives"``,
      ``"polynomial"``, ``"known_part"``, ...), used to select subsets.
    - ``source``: :class:`Source` (citation key and equation).
    - ``setup``: the experiment of the source (number of samples, partition, ...).
    - ``reported``: numbers the source reports, to compare reproductions with.
    - ``status``: ``"verified"`` (every value read at the source) or ``"partial"``;
      ``notes``: open points and deviations from the printed source.
    """

    id: str
    catalogue_id: str
    title: str
    system: System
    sets: Mapping[str, Box]
    noise: Noise
    spec: Specification
    tags: frozenset[str]
    source: Source
    setup: Mapping[str, Any] = field(default_factory=dict)
    reported: Mapping[str, Any] = field(default_factory=dict)
    status: str = "verified"
    notes: tuple[str, ...] = ()

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        object.__setattr__(self, "sets", _frozen(self.sets))
        object.__setattr__(self, "tags", frozenset(self.tags))
        object.__setattr__(self, "setup", _frozen(self.setup))
        object.__setattr__(self, "reported", _frozen(self.reported))
        object.__setattr__(self, "notes", tuple(self.notes))

    def sample_transitions(self, rng: np.random.Generator, n: int):
        """:meth:`sample_data` as a :class:`ddma.core.TransitionData` (roadmap M1.4): the same
        draw, the same arrays (``data.arrays()`` equals ``sample_data`` for the same ``rng``
        state)."""
        from ..core.data import TransitionData

        return TransitionData(*self.sample_data(rng, n))

    def sample_data(self, rng: np.random.Generator, n: int):
        """Draw ``n`` transitions as the source did: uniform on the data domains and on W.

        Returns ``(X, U, Xnext)`` for a discrete-time system (``X`` has ``n_x = 0`` columns for
        a static map, and ``Xnext`` holds the map's values). The draw order is state, input,
        disturbance; it does not reproduce the random streams of the reproduction scripts.
        """
        s = self.system
        if self.noise.measurement is not None:
            raise NotImplementedError(
                "sample_data does not yet apply measurement noise (roadmap M4.1); "
                "it would return exact states for a noisy-data entry"
            )
        if s.time == "continuous":
            raise NotImplementedError(
                "sample_data needs a sampled-data model; continuous-time entries give the "
                "vector field only (sampling period in system.tau)"
            )
        if s.n_x:
            X = self.sets.get("X_data", self.sets["X"]).sample(rng, n)
            U = self.sets.get("U_data", self.sets["U"]).sample(rng, n)
        else:
            X = np.zeros((n, 0))
            U = self.sets["Z"].sample(rng, n)
        return X, U, s(X, U, self.noise.sample(rng, n))
