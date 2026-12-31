"""The benchmark record and the types it holds (roadmap item M0.3; on the core classes since
M1.5).

Each field is an object rather than a flag, so that entries with other kinds of sets,
continuous time, stochastic noise or temporal-logic specifications fit without changing the
record: those add new set, noise or specification objects, not new fields. Since roadmap M1.5
the system is a core record (:mod:`ddma.core.system.statespace`, :class:`ddma.core.SetValuedMap`),
:class:`Box` and :class:`FiniteSet` are aliases of the core sets, and :func:`System` is a
deprecated factory that returns the core class.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.geometry import sets as _core_sets
from ..core.guarantee.guarantees import Citation
from ..core.system.maps import SetValuedMap
from ..core.system.statespace import ContinuousTimeSystem, DiscreteTimeSystem, LinearSystem
from ..core.system.stochastic_ct import JumpDiffusionSystem
from ..core.system.systems import System as _CoreSystem
from ..core.system.timedomain import DiscreteTime, is_continuous_time

TIME_DOMAINS = ("discrete", "continuous", "map")
#: the built-in specification kinds; :func:`register_spec_kind` adds others
SPEC_KINDS = ("none", "safety", "reach_avoid", "assume_guarantee", "ltl")
STATUSES = ("verified", "partial")

_SPEC_KINDS: dict[str, str] = {
    "none": "a model-fitting benchmark (no specification)",
    "safety": 'stay in sets["safe"]; the maximal controlled invariant set is sought',
    "reach_avoid": 'reach sets["target"] while avoiding sets["avoid"]',
    "assume_guarantee": 'if the environment stays in sets["assumption"], keep the state in '
    'sets["guarantee"]',
    "ltl": "the formula over the named sets",
}


def register_spec_kind(kind: str, description: str) -> str:
    """Add a specification kind (open registry, M1 review D4), e.g. a PCTL formula for a
    stochastic entry. ``description`` says in one sentence what the kind asks and which
    named sets it reads. Re-registering a kind with another description raises. Returns
    ``kind``."""
    if not kind or not description:
        raise ValueError("a specification kind needs a name and a description")
    if kind in _SPEC_KINDS and _SPEC_KINDS[kind] != description:
        raise ValueError(f"specification kind {kind!r} is already registered")
    _SPEC_KINDS[kind] = description
    return kind


def spec_kinds() -> dict[str, str]:
    """All registered specification kinds with their description."""
    return dict(_SPEC_KINDS)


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


Box = _core_sets.Box
FiniteSet = _core_sets.FiniteSet

_SYSTEM_TYPES = (DiscreteTimeSystem, ContinuousTimeSystem, LinearSystem, SetValuedMap)


def _is_static_map(system) -> bool:
    """A static map (data pairs, no time): it has a ``domain`` and no state space."""
    return isinstance(system, SetValuedMap) or (
        hasattr(system, "domain") and not hasattr(system, "state_space")
    )


def _accepted(system) -> bool:
    """Any system of the core signature (:class:`ddma.core.System`) or a static map."""
    return isinstance(system, _CoreSystem) or _is_static_map(system)


def System(
    dynamics,
    time,
    n_x,
    n_u,
    n_w,
    n_r=None,
    tau=None,
    known_part=None,
    state_names=(),
    input_names=(),
    disturbance_names=(),
    *,
    state_space=None,
    input_space=None,
    disturbance=None,
):
    """Deprecated factory with the signature of the provisional benchmark ``System`` of
    roadmap M0.3; it returns the core class (roadmap M1.5).

    - ``time="discrete"``: a :class:`~ddma.core.DiscreteTimeSystem` with time
      ``DiscreteTime(period=tau)``;
    - ``time="continuous"``: a :class:`~ddma.core.ContinuousTimeSystem` (``tau``, the period
      the source sampled with, is not part of the system: put it in the benchmark's
      ``setup``);
    - ``time="map"`` (``n_x = 0``): a :class:`~ddma.core.SetValuedMap` with ``n_r`` values,
      the regressor :math:`z` in place of the input, and ``dynamics(x, z, w)`` called with
      an empty ``x``.

    The spaces default to the whole space (an unbounded :class:`Box`) when not given; a
    :class:`Benchmark` built from such a system takes ``sets["X"]``, ``sets["U"]`` (or
    ``sets["Z"]``) as the system's sets. ``disturbance`` is the set or
    :class:`~ddma.core.Uncertainty` of :math:`w`: give it here, since the record no longer
    takes ``noise=``. Emits a ``DeprecationWarning``: build the core classes directly. Kept
    for one minor release.
    """
    warnings.warn(
        "ddma.benchmarks.System is deprecated: build ddma.core.DiscreteTimeSystem, "
        "ContinuousTimeSystem or SetValuedMap directly (pass the disturbance set as "
        "disturbance=; Benchmark no longer takes noise=)",
        DeprecationWarning,
        stacklevel=2,
    )
    if time not in TIME_DOMAINS:
        raise ValueError(f"time must be one of {TIME_DOMAINS}, got {time!r}")
    if tau is not None and time != "discrete":
        warnings.warn(
            f"tau is not part of a {time} record: put it in the benchmark's setup['tau']",
            UserWarning,
            stacklevel=2,
        )

    def whole(n):
        return Box(np.full(n, -np.inf), np.full(n, np.inf))

    if time == "map":
        if n_x != 0:
            raise ValueError("a static map has no state (n_x = 0)")

        if known_part is not None:
            raise ValueError("known_part is defined for discrete-time systems only")

        def f(z, w):
            return dynamics(np.zeros((z.shape[0], 0)), z, w)

        return _whole(
            input_space is None,
            SetValuedMap(
                f,
                whole(n_u) if input_space is None else input_space,
                n_r=n_r if n_r is not None else 1,
                disturbance=disturbance,
                n_w=n_w,
                input_names=input_names,
                disturbance_names=disturbance_names,
            ),
        )
    common = {
        "disturbance": disturbance,
        "n_w": n_w,
        "state_names": state_names,
        "input_names": input_names,
        "disturbance_names": disturbance_names,
    }
    X = whole(n_x) if state_space is None else state_space
    U = whole(n_u) if input_space is None else input_space
    whole = state_space is None or input_space is None
    if time == "discrete":
        return _whole(
            whole,
            DiscreteTimeSystem(
                dynamics, X, U, known_part=known_part, time=DiscreteTime(period=tau), **common
            ),
        )
    if known_part is not None:
        raise ValueError("known_part is defined for discrete-time systems only")
    return _whole(whole, ContinuousTimeSystem(dynamics, X, U, **common))


def _whole(flag: bool, system):
    """Mark a system the deprecated factory built on the whole space, so that
    :class:`Benchmark` takes the entry's sets as its sets."""
    if flag:
        object.__setattr__(system, "_ddma_whole_space", True)
    return system


def _adopt_sets(system, sets):
    """A factory-built system (on the whole space) with the entry's sets as its sets."""
    if not getattr(system, "_ddma_whole_space", False):
        return system
    if isinstance(system, SetValuedMap):
        return dataclasses.replace(system, domain=sets.get("Z", system.domain))
    return dataclasses.replace(
        system,
        state_space=sets.get("X", system.state_space),
        input_space=sets.get("U", system.input_space),
        output_space=None,
        initial=sets.get("X0"),
    )


@dataclass(frozen=True)
class Noise:
    """Noise acting on a system and on its data.

    Since roadmap M1.5 this is a read-only view (:attr:`Benchmark.noise`): the system holds
    the disturbance as ``system.disturbance`` (an :class:`~ddma.core.Uncertainty` with
    support ``process`` and law ``distribution``) and the measurement noise as
    ``system.measurement_noise``; ``data_law`` comes from the benchmark's ``setup``.

    ``process`` is the set :math:`W` of the disturbance :math:`w` (``None`` if there is none);
    ``measurement`` the set of the measurement noise :math:`v` on the data (planned; no entry
    has one yet). ``distribution`` is the law of :math:`w` for a stochastic system: an object
    with a ``sample(rng, n)`` method. When it is ``None``, :math:`w` is only known to lie in
    ``process`` (worst case); ``data_law`` then records how the source drew :math:`w` to
    generate data (``"uniform"``, or ``None`` when the source does not say).

    ``random`` is the law of the random noise :math:`\\varsigma` of a
    :class:`~ddma.core.StochasticSystem` (``system.noise``), which acts beside :math:`w`; for a
    :class:`~ddma.core.JumpDiffusionSystem` it is the word ``"continuous_time"``, because
    Brownian motions and jump times are not drawn from one law per step.
    """

    process: Box | None = None
    measurement: Box | None = None
    distribution: Any = None
    data_law: str | None = None
    random: Any = None

    @property
    def kind(self) -> str:
        """``"none"``, ``"bounded"`` (worst case over a set) or ``"stochastic"``
        (:math:`w` has a law, or there is random noise beside it)."""
        if self.distribution is not None or self.random is not None:
            return "stochastic"
        if self.process is None and self.measurement is None:
            return "none"
        return "bounded"

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` values of the disturbance :math:`w`: from ``distribution`` if given, else
        uniform on ``process``.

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

    ``kind`` is a registered specification kind (:func:`spec_kinds`); built in are
    ``"none"`` (a model-fitting benchmark), ``"safety"`` (stay in ``sets["safe"]``; the
    maximal controlled invariant set is sought), ``"reach_avoid"`` (reach
    ``sets["target"]`` avoiding ``sets["avoid"]``), ``"assume_guarantee"`` (if the
    environment stays in ``sets["assumption"]``, keep the state in ``sets["guarantee"]``) and
    ``"ltl"`` (``formula`` over the named ``sets``); :func:`register_spec_kind` adds others.
    ``sets`` holds any sets (``SetLike``), boxes today. ``horizon`` is the time bound of the
    specification, ``None`` when it has none: a duration in the time unit of the source
    (seconds in continuous time, also after the harness samples the entry), or a number of
    steps for a discrete-time system without a sampling period.
    """

    kind: str
    sets: Mapping[str, Any] = field(default_factory=dict)
    formula: str | None = None
    description: str = ""
    horizon: float | None = None

    def __post_init__(self):
        if self.kind not in _SPEC_KINDS:
            raise ValueError(
                f"kind must be one of {sorted(_SPEC_KINDS)} (register_spec_kind adds one), "
                f"got {self.kind!r}"
            )
        object.__setattr__(self, "sets", _frozen(self.sets))
        if self.horizon is not None and not 0 < float(self.horizon) < float("inf"):
            raise ValueError("horizon must be positive and finite (or None)")

    def temporal(self):
        """This specification as a :class:`ddma.core.TemporalSpecification` over the named
        ``sets`` (roadmap MS.1): ``"safety"`` gives ``G safe``, ``"reach_avoid"`` gives
        ``!avoid U (target & !avoid)``, ``"ltl"`` gives ``formula``. Other kinds, and an
        entry without the sets or the formula it needs, raise ``ValueError``."""
        from ..core.goal.specifications import TemporalSpecification

        need = {"safety": ("safe",), "reach_avoid": ("target", "avoid")}.get(self.kind, ())
        if any(k not in self.sets for k in need):
            raise ValueError(f"a {self.kind!r} specification needs the sets {need}")
        if self.kind == "safety":
            return TemporalSpecification.safety(self.sets["safe"])
        if self.kind == "reach_avoid":
            return TemporalSpecification.reach_avoid(self.sets["target"], self.sets["avoid"])
        if self.kind == "ltl" and self.formula:
            return TemporalSpecification(
                self.sets, self.formula, name="ltl", description=self.description
            )
        raise ValueError(f"no temporal formula for a {self.kind!r} specification")


@dataclass(frozen=True)
class Source(Citation):
    """Where an entry comes from: a :class:`ddma.core.Citation` (a key of
    ``docs/references.bib`` and the place in it) with free-text ``notes`` (M1 review D10:
    one citation record for the core and the benchmarks)."""

    notes: str = ""

    def to_dict(self) -> dict:
        """Plain-data form: the citation's fields and the notes."""
        out = super().to_dict()
        out["notes"] = self.notes
        return out


@dataclass(frozen=True)
class Benchmark:
    """One entry of the benchmark suite.

    Fields:

    - ``id``: the entry's name, also its module name (``ddma.benchmarks.<id>``);
      ``catalogue_id`` is the entry's label in the benchmark catalogue (e.g. ``"A3"``).
    - ``system``: the dynamics, a core record (roadmap M1.5):
      :class:`~ddma.core.DiscreteTimeSystem`, :class:`~ddma.core.ContinuousTimeSystem`,
      :class:`~ddma.core.LinearSystem` or, for a static map, a
      :class:`~ddma.core.SetValuedMap`; since the M1 review (D4) any system of the core
      signature :class:`ddma.core.System` (for example a Markov system or a hybrid
      automaton of another package) or static map with a ``domain``. It holds the state and
      input spaces, the
      disturbance :math:`W` (``system.disturbance``) and any measurement noise.
    - ``sets``: named sets. ``"X"`` and ``"U"`` are the state and input sets of the source
      (views of ``system.state_space`` and ``system.input_space``; a static map has
      ``"Z"``, the view of ``system.domain``), ``"X0"`` the initial set (view of
      ``system.initial``; not for a static map), ``"X_data"``, ``"U_data"`` the domains the
      source sampled its data from, ``"X_eval"`` an optional bounded box on which the
      comparison harness measures an unbounded safe set (its infinite bounds are taken
      from it, else from ``"X_data"``; not passed to methods). The view keys are filled
      from the system; when given, they must be the same sets. ``"X0"`` is the initial
      set the source states; where it states none, it is ``X`` (the default of
      :class:`~ddma.core.System`, a convention of ddma), and ``setup["X0_source"]`` says
      where the source states it otherwise.
    - ``spec``: :class:`Specification`.
    - ``tags``: structural properties (``"monotone"``, ``"bounded_derivatives"``,
      ``"polynomial"``, ``"known_part"``, ...), used to select subsets.
    - ``source``: :class:`Source` (citation key and equation).
    - ``setup``: the experiment of the source (number of samples, partition, ...; and
      ``"data_law"``, how the source drew :math:`w` for its data, ``"tau"``, the sampling
      period a continuous-time source used).
    - ``reported``: numbers the source reports, to compare reproductions with.
    - ``status``: ``"verified"`` (every value read at the source) or ``"partial"``;
      ``notes``: open points and deviations from the printed source.

    :attr:`noise` is a read-only :class:`Noise` view of the system's uncertainties.
    """

    id: str
    catalogue_id: str
    title: str
    system: Any
    sets: Mapping[str, Any]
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
        if not _accepted(self.system):
            raise TypeError(
                "system must be a system of the core signature (state_space, input_space, "
                "output_space, initial, time, disturbance, measurement_noise, output) or be a "
                f"static map with a domain, got {type(self.system).__name__}"
            )
        sets = dict(self.sets or {})
        object.__setattr__(self, "system", _adopt_sets(self.system, sets))
        for key, space in self._views().items():
            if key in sets and not _core_sets.same_set(sets[key], space):
                raise ValueError(f'sets["{key}"] differs from the system\'s set')
            sets[key] = space
        object.__setattr__(self, "sets", _frozen(sets))
        object.__setattr__(self, "tags", frozenset(self.tags))
        object.__setattr__(self, "setup", _frozen(self.setup))
        object.__setattr__(self, "reported", _frozen(self.reported))
        object.__setattr__(self, "notes", tuple(self.notes))

    def _views(self) -> dict:
        s = self.system
        if _is_static_map(s):
            return {"Z": s.domain}
        return {"X": s.state_space, "U": s.input_space, "X0": s.initial}

    @property
    def noise(self) -> Noise:
        """The disturbance and measurement noise of :attr:`system` as a :class:`Noise`
        (read-only view; ``data_law`` comes from ``setup["data_law"]``)."""
        s = self.system
        d = s.disturbance
        m = getattr(s, "measurement_noise", None)
        r = getattr(s, "noise", None)
        random = None if r is None else r.distribution
        if isinstance(s, JumpDiffusionSystem):
            random = "continuous_time"
        return Noise(
            process=None if d is None else d.support,
            measurement=None if m is None else m.support,
            distribution=None if d is None else d.distribution,
            data_law=self.setup.get("data_law"),
            random=random,
        )

    def sample_transitions(self, rng: np.random.Generator, n: int):
        """:meth:`sample_data` as a :class:`ddma.core.TransitionData` (roadmap M1.4): the same
        draw, the same arrays (``data.arrays()`` equals ``sample_data`` for the same ``rng``
        state), with the record of how they were drawn (:class:`ddma.core.Sampling`,
        scheme ``"iid"``; its source names the entry, its note the source's data law). An entry
        with measurement noise gives readings (:meth:`ddma.core.TransitionData.readings`),
        which :meth:`sample_data` refuses."""
        return self._draw(rng, n).with_sampling(self.data_sampling())

    def data_sampling(self):
        """How :meth:`sample_data` draws, as a :class:`ddma.core.Sampling`, without drawing:
        i.i.d. points (scheme ``"iid"``), the product law of the data sets (``X_data`` or
        ``X``, ``U_data`` or ``U``; ``Z`` for a static map) and the disturbance's law, the
        entry as source and the source's data law in the note. Raises NotImplementedError
        where :meth:`sample_data` does."""
        from ..core.system.maps import _pairs_record
        from ..core.system.statespace import _iid_record

        s = self._data_system()
        if _is_static_map(s):
            rec = _pairs_record(s, self.sets["Z"])
        else:
            rec = _iid_record(
                s, self.sets.get("X_data", self.sets["X"]), self.sets.get("U_data", self.sets["U"])
            )
        law = self.setup.get("data_law")
        note = f"source's data law of w: {law}" if law else ""
        return rec.replace(source=f"benchmark {self.id}", note=note)

    def sample_data(self, rng: np.random.Generator, n: int):
        """Draw ``n`` transitions: uniform on the data domains and on W, as the source did where
        it states its data law (``setup["data_law"]``); elsewhere the uniform draw is a choice
        of ddma.

        Returns ``(X, U, Xnext)`` for a discrete-time system (``X`` has ``n_x = 0`` columns for
        a static map, ``U`` holds the regressors and ``Xnext`` the map's values). The draw
        order is state, input, disturbance; it does not reproduce the random streams of the
        reproduction scripts. Delegates to
        :meth:`ddma.core.DiscreteTimeSystem.sample_transitions` (with ``X_data``, ``U_data``
        when given) and :meth:`ddma.core.SetValuedMap.sample_pairs`.
        """
        if getattr(self.system, "measurement_noise", None) is not None:
            raise NotImplementedError(
                "sample_data returns exact states, but this entry's data are read with "
                "measurement noise; use sample_transitions, whose record says how"
            )
        return self._draw(rng, n).arrays()

    def _draw(self, rng: np.random.Generator, n: int):
        """The draw of :meth:`sample_data` as a :class:`ddma.core.TransitionData`."""
        s = self._data_system()
        if _is_static_map(s):
            return s.sample_pairs(rng, n, domain=self.sets["Z"])
        return s.sample_transitions(
            rng,
            n,
            states=self.sets.get("X_data", self.sets["X"]),
            inputs=self.sets.get("U_data", self.sets["U"]),
        )

    def _data_system(self):
        """The system that draws the data; raises NotImplementedError when it draws none."""
        s = self.system
        if is_continuous_time(s):
            raise NotImplementedError(
                "sample_data needs a sampled-data model; continuous-time entries give the "
                'vector field only (sampling period of the source in setup["tau"])'
            )
        if not _is_static_map(s) and not hasattr(s, "sample_transitions"):
            raise NotImplementedError(
                f"{type(s).__name__} does not produce data (no sample_transitions); the entry "
                "needs a system with point dynamics or its own data"
            )
        return s
