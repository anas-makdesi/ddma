"""Time domains and uncertainty objects of the core (roadmap M1.1).

Design (new, from the core interface spec): the time domain is an object, not a string, so
that hybrid time or per-system sampling periods can be added later as new objects without a
new field on :class:`~ddma.core.System`. The predicates :func:`is_discrete_time`,
:func:`is_continuous_time` and :func:`is_static_map` accept both these objects and the
strings ``"discrete"``, ``"continuous"`` and ``"map"`` of the provisional benchmark records
(the former ``ddma.benchmarks.System.time``), so code written against them kept working when
the benchmarks switched to the core classes in roadmap M1.5.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "TimeDomain",
    "DiscreteTime",
    "EventTime",
    "SampledFrom",
    "link_schemes",
    "register_link_scheme",
    "TimeScope",
    "time_scopes",
    "register_time_scope",
    "time_scope",
    "ContinuousTime",
    "StaticMap",
    "Uncertainty",
    "as_time_domain",
    "is_discrete_time",
    "is_continuous_time",
    "is_static_map",
]


class TimeDomain:
    """Base class of time-domain objects.

    A new kind of time (hybrid time, a per-system sampling period, ...) subclasses it;
    :func:`as_time_domain` then accepts it, and the predicates :func:`is_discrete_time`,
    :func:`is_continuous_time` and :func:`is_static_map` answer ``False`` for it instead of
    raising (M1 review, D3). A subclass should give a ``to_dict`` (plain-data form, MATLAB
    parity) and compare by value (a frozen dataclass does both of the latter), because
    :func:`~ddma.core.compose` checks that both steps have equal time domains.
    """

    __slots__ = ()


_SCHEMES: dict[str, tuple[bool, str]] = {
    "exact": (
        True,
        "the step is the flow of the continuous-time system over one period (closed form or "
        "exact matrix exponential)",
    ),
    "numerical": (
        True,
        "the step integrates the continuous-time system over one period numerically; the "
        "integration error is not bounded",
    ),
    "approximation": (
        False,
        "the step is a discretisation (e.g. one explicit Euler step) taken as the system "
        "itself; nothing is claimed about the continuous-time system",
    ),
}


def link_schemes() -> Mapping[str, tuple[bool, str]]:
    """The registered sampling-link schemes (read-only view): name -> (whether a guarantee
    on the discrete-time system speaks about the continuous-time system at the sampling
    instants, description). Extend with :func:`register_link_scheme`."""
    return MappingProxyType(_SCHEMES)


def register_link_scheme(
    name: str, at_instants: bool, description: str, *, replace_existing: bool = False
) -> str:
    """Add a sampling scheme (open registry, like the relation kinds): ``at_instants`` says
    whether a guarantee on the sampled system holds for the continuous-time system at the
    sampling instants. Returns ``name``."""
    if name in _SCHEMES and not replace_existing:
        raise ValueError(f"sampling scheme {name!r} is already registered")
    _SCHEMES[name] = (bool(at_instants), str(description))
    return name


@dataclass(frozen=True)
class SampledFrom:
    """How a discrete-time system was made from a continuous-time one (the sampling link).

    - ``scheme``: a key of :func:`link_schemes`: ``"exact"`` (the step is the flow over
      one period, the time-:math:`\\tau` sampled system of Reissig et al. 2017, Def. VIII.1),
      ``"numerical"`` (an integrator approximates that flow, error not bounded) or
      ``"approximation"`` (a discretisation such as one Euler step, taken as the system).
      With ``disturbance="constant"`` an ``"exact"`` step is a subset of Reissig's sampled
      system (only disturbances constant on each period), not the whole of it.
    - ``method``: free text, e.g. ``"classical Runge-Kutta, 10 steps per period"``.
    - ``input_hold``: how the input acts within a period; ``"zero_order"`` (held constant,
      the only form in ddma so far).
    - ``disturbance``: ``"constant"`` (held over the period, ddma's samplers),
      ``"varying"`` (any measurable signal with values in :math:`W`, as in Reissig et al.
      2017, eq. (22)) or ``"none"`` (the system has no disturbance).

    Design new (sampling link, core change 5, 2026-12-11). It records facts only; what they
    mean for a guarantee is :func:`time_scope`.
    """

    scheme: str = "numerical"
    method: str = ""
    input_hold: str = "zero_order"
    disturbance: str = "constant"

    def __post_init__(self):
        if self.scheme not in _SCHEMES:
            raise ValueError(
                f"unknown sampling scheme {self.scheme!r}; registered: {sorted(_SCHEMES)}"
            )
        if self.disturbance not in ("constant", "varying", "none"):
            raise ValueError("disturbance must be 'constant', 'varying' or 'none'")

    @property
    def at_instants(self) -> bool:
        """True if a guarantee on the sampled system holds for the continuous-time system
        at the sampling instants (exact or numerical sampling)."""
        return _SCHEMES[self.scheme][0]

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "sampled_from",
            "scheme": self.scheme,
            "method": self.method,
            "input_hold": self.input_hold,
            "disturbance": self.disturbance,
        }


@dataclass(frozen=True)
class DiscreteTime(TimeDomain):
    """Discrete time :math:`k = 0, 1, 2, \\dots`.

    ``period`` is the sampling period :math:`\\tau` when the system is the time-:math:`\\tau`
    sampled version of a continuous-time system (Pola and Tabuada 2009, Def. 3.2), else
    ``None``. ``sampled_from`` (a :class:`SampledFrom`, optional) records how the system was
    made from a continuous-time one; it does not take part in equality, the hash or the
    ``repr`` (two steps with the same period still chain, and stored run keys, which hash
    ``repr`` strings, stay the same), nor in ``to_dict`` (MATLAB parity).

    ``durations``: steps of different length (core change CR-7): the finite set
    :math:`T` of durations a step may take, sorted, when the controller chooses the
    duration of each step as part of its input (`janssens2025agile`, eqs. (6)-(7); see
    :mod:`ddma.core.system.durations`); then ``period`` is ``None`` and step :math:`k` ends at
    :math:`t_{k+1} = t_k + \tau_k`. ``None`` (the default): every step has the same
    length. It takes part in equality (a step with durations does not chain with one of
    fixed period) but not in the ``repr``, and ``to_dict`` lists it only when set.
    """

    period: float | None = None
    sampled_from: SampledFrom | None = field(default=None, compare=False, repr=False)
    durations: tuple | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.durations is not None:
            d = tuple(sorted(float(t) for t in self.durations))
            if not d or any(not (t > 0 and t < float("inf")) for t in d) or len(set(d)) < len(d):
                raise ValueError("durations must be distinct positive finite numbers")
            if self.period is not None:
                raise ValueError("a system with durations has no single period (period=None)")
            object.__setattr__(self, "durations", d)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity). ``sampled_from`` is left out (the MATLAB
        records have no such field yet); records that need it export it through
        :meth:`TimeScope.to_dict`. ``durations`` appears only when set."""
        out = {"type": "discrete_time", "period": self.period}
        if self.durations is not None:
            out["durations"] = list(self.durations)
        return out


@dataclass(frozen=True)
class EventTime(DiscreteTime):
    """Discrete time :math:`k = 0, 1, 2, \\dots` whose steps end when a condition on the state
    is met: the system, not the controller, decides how long a step lasts
    (:mod:`ddma.core.system.events`).

    Step :math:`k` lasts :math:`\\tau_k \\in [\\tau_{\\min}, \\tau_{\\max}]` (``shortest``,
    ``longest``); ``every``: the condition is looked at only every so often (periodic
    checks), None: all the time; ``condition``: the condition in words. All of them take part
    in equality (two conditions with the same words are told apart by the rule,
    :class:`~ddma.core.EventRule`, not here), so a step of this kind never chains with one of
    fixed length. ``period`` and ``durations`` stay None: no step has a length known in
    advance. It is a kind of :class:`DiscreteTime`, because moves are counted, so every
    solver for discrete time applies; what is lost is the clock.
    """

    shortest: float | None = None
    longest: float | None = None
    every: float | None = None
    condition: str = ""

    def __post_init__(self):
        if self.period is not None or self.durations is not None:
            raise ValueError("a step that ends at an event has no period and no list of durations")
        try:
            a, b = float(self.shortest), float(self.longest)
        except TypeError as e:
            raise ValueError("give the shortest and the longest duration of a step") from e
        if not 0 < a <= b < float("inf"):
            raise ValueError("durations need 0 < shortest <= longest < inf")
        object.__setattr__(self, "shortest", a)
        object.__setattr__(self, "longest", b)
        if self.every is not None:
            if not 0 < float(self.every) < float("inf"):
                raise ValueError("every must be a positive number")
            object.__setattr__(self, "every", float(self.every))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "event_time",
            "shortest": self.shortest,
            "longest": self.longest,
            "every": self.every,
            "condition": self.condition,
        }


@dataclass(frozen=True)
class ContinuousTime(TimeDomain):
    """Continuous time :math:`t \\ge 0`."""

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "continuous_time"}


@dataclass(frozen=True)
class StaticMap(TimeDomain):
    """Not a time domain: marks a static set-valued map :math:`F : Z \\rightrightarrows
    \\mathbb{R}^{n_r}` (the targets of the model task), which has no time.

    It is the ``time`` of a :class:`~ddma.core.SetValuedMap` (roadmap M1.5): the core spec
    makes such a map a record of its own, not a system (review M11), and this marker lets
    :func:`is_static_map` recognise it, as it recognises the string ``"map"`` of the M0.3
    benchmark records.
    """

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "static_map"}


_STRINGS = {"discrete": DiscreteTime, "continuous": ContinuousTime, "map": StaticMap}


def as_time_domain(time: Any, period: float | None = None):
    """The time-domain object for ``time`` (an object, or ``"discrete"``, ``"continuous"``,
    ``"map"``). ``period`` is used for ``"discrete"`` only. Raises ``ValueError`` for an
    unknown string, so a typo is never silently treated as "not applicable". Any
    :class:`TimeDomain` instance is returned as it is."""
    if isinstance(time, str):
        if time not in _STRINGS:
            raise ValueError(f"unknown time domain {time!r}; expected one of {sorted(_STRINGS)}")
        return DiscreteTime(period) if time == "discrete" else _STRINGS[time]()
    if isinstance(time, TimeDomain):
        return time
    raise TypeError(f"not a time domain: {time!r}")


def _time_of(obj: Any):
    """Accepts a time domain, a string, a system (``.time``) or a benchmark (``.system``)."""
    if hasattr(obj, "system") and not isinstance(obj, str):
        obj = obj.system
    if hasattr(obj, "time") and not isinstance(obj, (str, TimeDomain)):
        obj = obj.time
    return as_time_domain(obj)


def is_discrete_time(obj: Any) -> bool:
    """True for a discrete-time domain (given directly, as a string, or as the ``time`` of a
    system or of a benchmark's system)."""
    return isinstance(_time_of(obj), DiscreteTime)


def is_continuous_time(obj: Any) -> bool:
    """True for a continuous-time domain (same inputs as :func:`is_discrete_time`)."""
    return isinstance(_time_of(obj), ContinuousTime)


def is_static_map(obj: Any) -> bool:
    """True for a static map with no time (same inputs as :func:`is_discrete_time`)."""
    return isinstance(_time_of(obj), StaticMap)


_SCOPES: dict[str, str] = {
    "all_times": "every time t >= 0 of the continuous-time system",
    "sampling_instants": "the continuous-time system at the sampling instants t = k tau only; "
    "nothing is claimed between them",
    "chosen_instants": "the continuous-time system at the instants t_k = tau_0 + ... + "
    "tau_{k-1} only, where tau_i is the duration the controller chose for step i (steps of "
    "different length); nothing is claimed between them",
    "event_instants": "the continuous-time system at the instants t_k at which a condition on "
    "its state (or the longest wait) ended a step only; nothing is claimed between them",
    "steps": "every step k of the discrete-time system (no continuous-time claim)",
    "none": "no time (a static map)",
    "whole_runs": "a whole run of the continuous-time system, through the energy of its signals; "
    "single instants are bounded only through a storage (EnergyBound.peak)",
    "jump_sides": "the sampling instants (or steps) and the states just before and just after "
    "every jump of a hybrid system; nothing is claimed at the other times",
    "event_order": "the order of the events of a run only, not the times at which they happen",
}


def time_scopes() -> Mapping[str, str]:
    """The registered time scopes (read-only view): name -> what a guarantee with that
    scope covers. Extend with :func:`register_time_scope` (hybrid time, event-triggered
    sampling, ...)."""
    return MappingProxyType(_SCOPES)


def register_time_scope(name: str, description: str, *, replace_existing: bool = False) -> str:
    """Add a time scope (open registry). Returns ``name``."""
    if name in _SCOPES and not replace_existing:
        raise ValueError(f"time scope {name!r} is already registered")
    _SCOPES[name] = str(description)
    return name


@dataclass(frozen=True, eq=False)
class TimeScope:
    """Where in time a guarantee holds.

    - ``kind``: a key of :func:`time_scopes`: ``"all_times"`` (continuous time),
      ``"sampling_instants"`` (a sampled continuous-time system: the claim holds for the
      continuous-time system at :math:`t = k\\tau` only), ``"chosen_instants"`` (steps of
      different length chosen by the controller: at :math:`t_k = \\tau_0 + \\dots +
      \\tau_{k-1}` only, CR-7), ``"event_instants"`` (steps that a condition on the state ends,
      :mod:`ddma.core.system.events`), ``"steps"`` (discrete time by
      nature, or a discretisation taken as the system), ``"none"`` (static map),
      ``"whole_runs"`` (signals compared by their energy, :mod:`ddma.core.relation.energy`),
      ``"jump_sides"`` and ``"event_order"`` (hybrid systems, :mod:`ddma.core.system.hybrid`).
    - ``period``: :math:`\\tau`, when known.
    - ``sampled_from``: the :class:`SampledFrom` link, when there is one.
    - ``between_samples``: a guarantee (``ddma.core.Guarantee``) that the claim also holds
      between the sampling instants, from a published argument (a speed bound or a reach
      tube over the period); ``None`` when no such argument was made.
    - ``note``: free text.
    - ``durations``: the finite set :math:`T` of step durations for ``"chosen_instants"``
      (the controller picks one per step); ``None`` otherwise.
    - ``duration_range``: the shortest and longest step for ``"event_instants"``; ``None``
      otherwise.

    Design new (sampling link, core change 5). That a guarantee on the sampled system holds
    for the continuous-time system at the sampling instants is the definition of the
    sampled system (Reissig et al. 2017, Def. VIII.1: a transition is the value of a
    solution at :math:`\\tau`); that it says nothing between them is the inter-sample
    question of Tabuada 2009, Sec. 10.3 (p. 161). A disturbance held constant over each
    period, or a numerical integrator, restricts the claim further; :meth:`describe` says
    so.
    """

    kind: str
    period: float | None = None
    sampled_from: SampledFrom | None = None
    between_samples: Any = None
    note: str = ""
    durations: tuple | None = None
    duration_range: tuple | None = None

    def __post_init__(self):
        if self.kind not in _SCOPES:
            raise ValueError(f"unknown time scope {self.kind!r}; registered: {sorted(_SCOPES)}")
        if self.durations is not None:
            object.__setattr__(self, "durations", tuple(float(t) for t in self.durations))
        if self.duration_range is not None:
            a, b = (float(t) for t in self.duration_range)
            object.__setattr__(self, "duration_range", (a, b))

    @property
    def all_times(self) -> bool:
        """True if the claim holds at every time of the continuous-time system (directly,
        or between samples through ``between_samples``)."""
        return self.kind == "all_times" or (
            self.kind in ("sampling_instants", "chosen_instants", "event_instants")
            and self.between_samples is not None
        )

    def describe(self) -> str:
        """A few words, e.g. ``"at sampling instants (tau = 0.3; disturbance held constant
        over each period)"``. The qualifiers of the link are part of the statement: with a
        numerical scheme the claim is about the integrator's model (error not bounded), and
        with a disturbance held constant it covers only disturbances that are constant on
        each period."""
        if self.kind in ("sampling_instants", "chosen_instants", "event_instants"):
            parts = [] if self.period is None else [f"tau = {self.period:g}"]
            if self.durations is not None:
                parts.append("tau_k in {" + ", ".join(f"{t:g}" for t in self.durations) + "}")
            if self.duration_range is not None:
                parts.append("tau_k in [{:g}, {:g}]".format(*self.duration_range))
            link = self.sampled_from
            if link is not None and link.scheme == "numerical":
                parts.append("of the numerically integrated model, error not bounded")
            if link is not None and link.disturbance == "constant":
                parts.append("disturbance held constant over each period")
            q = f" ({'; '.join(parts)})" if parts else ""
            where = {
                "sampling_instants": "sampling instants",
                "chosen_instants": "chosen instants",
                "event_instants": "event instants",
            }[self.kind]
            if self.between_samples is not None:
                why = getattr(self.between_samples, "note", "")
                return f"at {where}{q} and between them" + (f" ({why})" if why else "")
            return f"at {where}{q}"
        tau = "" if self.period is None else f" (tau = {self.period:g})"
        if self.kind == "all_times":
            return "at all times"
        if self.kind == "steps":
            return "at every step" + (
                ""
                if self.sampled_from is None
                else f" of the discretised model{tau}, not of the continuous-time system"
            )
        if self.kind == "none":
            return "no time (static map)"
        if self.kind == "whole_runs":
            return "over whole runs, by energy, not at single instants" + (
                f" ({self.note})" if self.note else ""
            )
        if self.kind == "jump_sides":
            where = "at every step" if self.period is None else f"at sampling instants{tau}"
            return f"{where} and on both sides of every jump"
        if self.kind == "event_order":
            return "in the order of events, whatever their times"
        return f"{self.kind}{tau}"

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        b = self.between_samples
        return {
            "type": "time_scope",
            "kind": self.kind,
            "period": self.period,
            "sampled_from": None if self.sampled_from is None else self.sampled_from.to_dict(),
            "between_samples": None if b is None else b.to_dict(),
            "note": self.note,
            **({} if self.durations is None else {"durations": list(self.durations)}),
            **(
                {} if self.duration_range is None else {"duration_range": list(self.duration_range)}
            ),
        }


def time_scope(obj: Any) -> TimeScope | None:
    """The time scope of a guarantee about ``obj`` (a time domain, a string, a system, or a
    benchmark entry), or None for an object without a time domain.

    Continuous time: ``"all_times"``. Discrete time with a :class:`SampledFrom` link whose
    scheme speaks at the instants (exact or numerical): ``"sampling_instants"``, period
    :math:`\\tau`, or ``"chosen_instants"`` with the durations when the steps have
    different lengths chosen by the controller (CR-7), or ``"event_instants"`` with the range
    of durations when a condition on the state ends each step (:class:`EventTime`). Other
    discrete time (no link, or an approximation such as an Euler step):
    ``"steps"``. A static map: ``"none"``. Any other time domain: None (unknown).
    """
    try:
        t = _time_of(obj)
    except (TypeError, ValueError):
        return None
    if isinstance(t, ContinuousTime):
        return TimeScope("all_times")
    if isinstance(t, StaticMap):
        return TimeScope("none")
    if isinstance(t, DiscreteTime):
        link = t.sampled_from
        if isinstance(t, EventTime):
            kind = "event_instants" if link is not None and link.at_instants else "steps"
            return TimeScope(kind, None, link, duration_range=(t.shortest, t.longest))
        if link is not None and link.at_instants:
            if t.durations is not None:
                return TimeScope("chosen_instants", None, link, durations=t.durations)
            return TimeScope("sampling_instants", t.period, link)
        return TimeScope("steps", t.period, link, durations=t.durations)
    return None


@dataclass(frozen=True, eq=False)
class Uncertainty:
    """What is known about a disturbance :math:`w` or a measurement noise :math:`v`.

    ``support`` is a set containing every value (worst case, e.g. ``Box(w_lo, w_hi)``);
    ``distribution`` is the law, any object with ``sample(rng, n)``. Either or both may be
    given, so bounded process noise and sub-Gaussian measurement noise are two
    ``Uncertainty`` objects on one system. Design new (core interface spec).
    """

    support: Any = None
    distribution: Any = None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); a distribution is given by its class name."""
        s = self.support
        d = self.distribution
        return {
            "type": "uncertainty",
            "support": s.to_dict() if hasattr(s, "to_dict") else None,
            "distribution": None if d is None else type(d).__name__,
        }
