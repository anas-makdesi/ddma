"""System in, full record out: the contract every method builder follows (core change 2).

The architecture review before wave 6 (10 Dec 2026, change 3) asks that every method take a
system record and return the full record of concrete system, abstract system, relation,
guarantees and method (:class:`~ddma.core.Abstraction`). This module holds the three
pieces shared by all methods:

- :func:`as_system`: a builder's system argument. A system record is used as given; a bare
  step function stays a shortcut and is wrapped into a
  :class:`~ddma.core.DiscreteTimeSystem` with the sets the builder was given.
- :class:`Scope`: which systems a method covers (time domain, disturbance, measurement
  noise, output map, dynamics capabilities). :meth:`Scope.check` says why a system is not
  covered, so a method can refuse a system instead of ignoring part of it (for example a
  disturbance it does not account for).
- :class:`NoRecord` and :func:`record_of`: a result either gives its
  :class:`~ddma.core.Abstraction` (``as_abstraction``) or states why it has none, with a
  kind from an open registry (:func:`register_no_record_kind`). The comparison harness
  reads every method's record through :func:`summarize_record`, and a registry-wide test
  fails when a method gives neither.

Room left on purpose (requirement list of 11 Dec 2026, items not built here): a scope names
the coordinate frame and the order its assumptions use (``frame``, ``order``; ``None``
means the system's own coordinates and no order or the standard orthant order), so that
coordinate changes and general order cones can be added without changing the contract.
New kinds of time domain, disturbance handling and output handling are new strings, not
new fields. The design of this module is new (no source); it records what a method needs,
it does not prove anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..capability import has
from ..geometry.sets import same_set
from ..system.timedomain import DiscreteTime, is_continuous_time, is_discrete_time, is_static_map
from .abstractions import Abstraction

__all__ = [
    "Scope",
    "NoRecord",
    "as_system",
    "record_of",
    "summarize_record",
    "register_no_record_kind",
    "no_record_kinds",
    "is_system",
    "RecordSummary",
    "restrict",
]

_NO_RECORD_KINDS: dict[str, str] = {}


def register_no_record_kind(name: str, description: str, *, replace_existing: bool = False) -> str:
    """Add a reason kind for :class:`NoRecord` (an open list, like the relation kinds).

    ``description`` says when a result legitimately has no full record. Returns ``name``.
    """
    if not name or not isinstance(name, str):
        raise ValueError("a kind needs a non-empty name")
    if name in _NO_RECORD_KINDS and not replace_existing:
        raise ValueError(f"no-record kind {name!r} is already registered")
    _NO_RECORD_KINDS[name] = str(description)
    return name


def no_record_kinds() -> Mapping[str, str]:
    """The registered :class:`NoRecord` kinds, name to description (read-only)."""
    return MappingProxyType(dict(_NO_RECORD_KINDS))


register_no_record_kind(
    "pending",
    "the method is not yet moved onto the system-in, record-out contract (core change 2); "
    "temporary: the registry test keeps a list of these that may only shrink",
)
register_no_record_kind(
    "no_abstract_system",
    "the result is a set, a range or a bound computed directly for the concrete system, "
    "with no second system it is related to (for example an exact reachable range or an "
    "invariant set computed from data)",
)
register_no_record_kind(
    "history_relation",
    "the abstraction is related to the system of observation histories (a controller that "
    "remembers its readings), not to the state system; ddma has no record for that relation "
    "yet",
)
register_no_record_kind(
    "reading_error",
    "the controller reads the state with an error and the record of the relation with the "
    "reading in it is not built yet",
)
register_no_record_kind(
    "design_helper",
    "the method only chooses parameters of another method (for example a cell shape) and "
    "builds no system of its own",
)


@dataclass(frozen=True)
class NoRecord:
    """Why a result has no full :class:`~ddma.core.Abstraction` record.

    ``kind``: a registered kind (:func:`no_record_kinds`); ``reason``: one sentence about
    this method.
    """

    kind: str
    reason: str

    def __post_init__(self):
        if self.kind not in _NO_RECORD_KINDS:
            raise ValueError(
                f"unknown no-record kind {self.kind!r}; known: {sorted(_NO_RECORD_KINDS)} "
                "(add one with register_no_record_kind)"
            )
        if not str(self.reason).strip():
            raise ValueError("a NoRecord needs a reason")

    def describe(self) -> str:
        """One line: kind and reason."""
        return f"no record ({self.kind}): {self.reason}"


def is_system(obj: Any) -> bool:
    """True for a system record (anything with a ``state_space`` and a ``time``), False for
    a bare function."""
    return hasattr(obj, "state_space") and hasattr(obj, "time")


def _is_sampled(system) -> bool:
    """True for a discrete-time system linked to the continuous-time system whose flow it
    samples (its time domain records a :class:`~ddma.core.SampledFrom` whose scheme is not
    ``"approximation"``: an Euler step is a different map, not a sample of the flow)."""
    link = getattr(getattr(system, "time", None), "sampled_from", None)
    return (
        is_discrete_time(system)
        and link is not None
        and getattr(link, "scheme", None) != "approximation"
    )


_TIME_NAMES = {
    "discrete": is_discrete_time,
    "continuous": is_continuous_time,
    "static": is_static_map,
    "sampled": _is_sampled,
}


@dataclass(frozen=True)
class Scope:
    """Which systems a method covers.

    - ``time``: the time domains it works in (``"discrete"``, ``"continuous"``,
      ``"static"``, or ``"sampled"``: a discrete-time system linked to the
      continuous-time system whose flow it samples, exactly or numerically, for methods
      that read the continuous-time system itself; an Euler-step link does not count).
    - ``disturbance``: ``"none"`` (the method ignores disturbances, so a system with one is
      refused), ``"bounded"`` (it needs the disturbance's support set, or no disturbance)
      or ``"any"``.
    - ``measurement_noise``: ``"none"`` (the method uses the state or exact outputs, so a
      system with measurement noise is refused) or ``"any"``.
    - ``outputs``: ``"state"`` (the method's guarantee is about the state, so the output
      map must be the identity, which :class:`~ddma.core.System` records use by default)
      or ``"any"``.
    - ``needs``: capability protocols the system must offer (for example
      :class:`~ddma.core.PointDynamics`); checked with :func:`ddma.core.has`.
    - ``equations``: ``"explicit"`` (the method reads the system as :math:`x^+ = f(x, u,
      w)` or :math:`\\dot x = f(x, u, w)`, so a system given by implicit equations, such as
      :class:`~ddma.core.LinearDescriptorSystem` or :class:`~ddma.core.SemiExplicitSystem`, is
      refused) or ``"any"``.
    - ``constants``: ``"none"`` (the method reads one system, so a family with unknown
      constants, :class:`~ddma.core.ParametricSystem`, is refused: give it the family's
      ``as_disturbance``, ``at`` or ``augmented`` form) or ``"any"`` (CR-4).
    - ``random_noise``: ``"none"`` (the method's guarantee is worst case over a bounded
      disturbance, so a system with random noise, :class:`~ddma.core.StochasticSystem` or
      :class:`~ddma.core.JumpDiffusionSystem`, is refused rather than read without its
      noise) or ``"any"``.
    - ``frame``, ``order``: reserved for coordinate frames and order cones (requirement
      list of 11 Dec 2026). ``None``: the system's own coordinates; no order, or the
      standard orthant order. Not checked yet.

    The check is a contract between a method and its systems, not a proof: a method that
    declares ``disturbance="bounded"`` must account for the whole support in its
    guarantee. A system with disturbance inputs (``n_w > 0``) but no stated disturbance
    counts as disturbed, with no known bound. The scope states the kind of system; a
    method's ``applies`` may narrow it further (for example to a disturbance additive in
    state units, given in the entry's declared knowledge).
    """

    time: tuple = ("discrete",)
    disturbance: str = "bounded"
    measurement_noise: str = "none"
    outputs: str = "any"
    needs: tuple = ()
    equations: str = "explicit"
    constants: str = "none"
    frame: Any = None
    order: Any = None
    random_noise: str = "none"

    def __post_init__(self):
        object.__setattr__(self, "time", tuple(self.time))
        object.__setattr__(self, "needs", tuple(self.needs))
        unknown = [t for t in self.time if t not in _TIME_NAMES]
        if unknown or not self.time:
            raise ValueError(f"time must name some of {sorted(_TIME_NAMES)}, got {self.time}")
        if self.disturbance not in ("none", "bounded", "any"):
            raise ValueError("disturbance must be 'none', 'bounded' or 'any'")
        if self.measurement_noise not in ("none", "any"):
            raise ValueError("measurement_noise must be 'none' or 'any'")
        if self.outputs not in ("state", "any"):
            raise ValueError("outputs must be 'state' or 'any'")
        if self.equations not in ("explicit", "any"):
            raise ValueError("equations must be 'explicit' or 'any'")
        if self.constants not in ("none", "any"):
            raise ValueError("constants must be 'none' or 'any'")
        if self.random_noise not in ("none", "any"):
            raise ValueError("random_noise must be 'none' or 'any'")

    def check(self, system) -> str | None:
        """``None`` if the method covers ``system``, else why not (one sentence)."""
        from ..system.stochastic_ct import Generator

        if not any(_TIME_NAMES[t](system) for t in self.time):
            return (
                f"the method works on {_time_phrase(self.time)}, the system is "
                f"{_time_words(system)}"
            )
        if self.equations == "explicit" and getattr(system, "implicit", False):
            return (
                "the system is given by implicit equations, which the method does not read "
                "(give it the ordinary form of the system where one exists)"
            )
        if self.constants == "none" and getattr(system, "unknown_constants", False):
            return (
                "the system is a family with unknown constants, which the method does not read "
                "(give it the family with the constants as a disturbance, or one member)"
            )
        random = getattr(system, "noise", None) is not None or has(system, Generator)
        if self.random_noise == "none" and random:
            return (
                "the system has random noise, which the method does not account for (its "
                "guarantee is worst case over a bounded disturbance)"
            )
        w = getattr(system, "disturbance", None)
        # a disturbance input without a stated disturbance is a disturbance of unknown size
        disturbed = w is not None or _has_disturbance_input(system)
        if disturbed and self.disturbance == "none":
            return "the system has a disturbance, which the method does not account for"
        if disturbed and self.disturbance == "bounded":
            support = None if w is None else getattr(w, "support", None)
            if support is None:
                return "the method needs the support set of the disturbance (a worst-case bound)"
            lo, hi = getattr(support, "lo", None), getattr(support, "hi", None)
            if lo is not None and not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                return "the method needs a bounded disturbance set (the support is unbounded)"
        if getattr(system, "measurement_noise", None) is not None and (
            self.measurement_noise == "none"
        ):
            return "the system has measurement noise, which the method does not account for"
        if self.outputs == "state":
            from ..system.systems import identity_output

            if not _outputs_are_state(system, identity_output):
                return "the method's guarantee is about the state; the system has another output"
        for cap in self.needs:
            if not has(system, cap):
                return f"the system does not offer {getattr(cap, '__name__', cap)}"
        return None

    def describe(self) -> str:
        """One line in words, e.g. ``"discrete time; bounded disturbance; no measurement
        noise; any outputs"``."""
        parts = [_time_phrase(self.time)]
        parts.append(
            {
                "none": "no disturbance",
                "bounded": "bounded disturbance (needs its support)",
                "any": "any disturbance",
            }[self.disturbance]
        )
        parts.append(
            "no measurement noise" if self.measurement_noise == "none" else "any measurement noise"
        )
        parts.append("outputs = state" if self.outputs == "state" else "any outputs")
        if self.equations == "any":
            parts.append("implicit equations allowed")
        if self.constants == "any":
            parts.append("families with unknown constants allowed")
        if self.random_noise == "any":
            parts.append("random noise allowed")
        if self.needs:
            parts.append("needs " + ", ".join(getattr(c, "__name__", str(c)) for c in self.needs))
        return "; ".join(parts)

    def require(self, system) -> None:
        """Raise ValueError with :meth:`check`'s reason if the method does not cover
        ``system``."""
        reason = self.check(system)
        if reason is not None:
            raise ValueError(reason)


_TIME_PHRASES = {
    "discrete": "discrete-time systems",
    "continuous": "continuous-time systems",
    "static": "static maps",
    "sampled": "sampled continuous-time systems",
}


def _time_phrase(names) -> str:
    return " or ".join(_TIME_PHRASES[t] for t in names)


def _has_disturbance_input(system) -> bool:
    """True if the system has disturbance inputs that act on it (``n_w > 0``; for a linear
    system, a nonzero ``E``)."""
    if not int(getattr(system, "n_w", 0) or 0):
        return False
    E = getattr(system, "E", None)
    return E is None or bool(np.any(np.asarray(E, float)))


def _outputs_are_state(system, identity_output) -> bool:
    """True if the system's output is its state: the identity output map, or a linear
    output y = C x + D u with C the identity and D zero."""
    from ..system.statespace import _FeedthroughOutput, _LinearOutput

    f = getattr(system, "output_map", identity_output)
    if f is None or f is identity_output:
        return True
    C = getattr(system, "C", None)
    if C is None or not isinstance(f, (_LinearOutput, _FeedthroughOutput)):
        return False
    C = np.asarray(C, float)
    D = getattr(system, "D", None)
    return (
        C.ndim == 2
        and C.shape[0] == C.shape[1]
        and np.array_equal(C, np.eye(C.shape[0]))
        and (D is None or not np.any(np.asarray(D, float)))
    )


def _time_words(system) -> str:
    if _is_sampled(system):
        return "a sampled continuous-time system"
    for name in ("static", "discrete", "continuous"):
        if _TIME_NAMES[name](system):
            return {"static": "a static map"}.get(name, f"a {name}-time system")
    return type(getattr(system, "time", None)).__name__


def as_system(
    model,
    *,
    state_space=None,
    input_space=None,
    disturbance=None,
    n_w: int | None = None,
    time=None,
    name: str = "",
    scope: Scope | None = None,
):
    """A builder's system argument as a system record.

    ``model`` is a system record (used as given) or a bare step function ``f(x, u, w)`` on
    rows (wrapped into a :class:`~ddma.core.DiscreteTimeSystem` on ``state_space`` and
    ``input_space``, with ``disturbance``, ``n_w``, ``time`` (default discrete time) and
    ``name``). For a record, every argument that is given must agree with the record (the
    same sets by :func:`~ddma.core.same_set`, the disturbance by its support, the same
    ``n_w``, time domain and name), else ValueError, so a builder cannot silently use other
    data than the system's. ``scope``: checked with :meth:`Scope.require` before returning.

    Continuous-time wrapping is not offered: pass a
    :class:`~ddma.core.ContinuousTimeSystem` record (its vector field and its time domain
    are not guessable from a bare function).
    """
    if is_system(model):
        system = model
        own_w = getattr(system, "disturbance", None)
        for label, given, own in (
            ("state_space", state_space, getattr(system, "state_space", None)),
            ("input_space", input_space, getattr(system, "input_space", None)),
            ("disturbance", _support(disturbance), _support(own_w)),
        ):
            if given is not None and not (given is own or same_set(given, own)):
                raise ValueError(
                    f"{label} differs from the system record's {label}: pass the record "
                    "alone, or a record with these sets"
                )
        if n_w is not None and int(n_w) != int(getattr(system, "n_w", n_w) or 0):
            raise ValueError("n_w differs from the system record's n_w")
        if time is not None and time != getattr(system, "time", None):
            raise ValueError("time differs from the system record's time domain")
        if name and name != getattr(system, "name", name):
            raise ValueError("name differs from the system record's name")
    elif callable(model):
        if state_space is None or input_space is None:
            raise ValueError("a bare step function needs state_space and input_space")
        from ..system.statespace import DiscreteTimeSystem

        t = DiscreteTime() if time is None else time
        if not isinstance(t, DiscreteTime):
            raise ValueError(
                "a bare step function is wrapped as a discrete-time system; pass a "
                "ContinuousTimeSystem record for continuous time"
            )
        system = DiscreteTimeSystem(
            dynamics=model,
            state_space=state_space,
            input_space=input_space,
            disturbance=disturbance,
            n_w=n_w,
            time=t,
            name=name,
        )
    else:
        raise TypeError(f"expected a system record or a step function, got {type(model).__name__}")
    if scope is not None:
        scope.require(system)
    return system


def _support(w):
    """The support set of a disturbance (an Uncertainty or a set), or None."""
    return None if w is None else getattr(w, "support", w)


def _is_family(rec) -> bool:
    return isinstance(rec, tuple) and len(rec) > 0 and all(isinstance(r, Abstraction) for r in rec)


def record_of(result, *args, **kwargs):
    """The full record of a method's result: ``result.as_abstraction(*args, **kwargs)``,
    or ``result.no_record`` (a :class:`NoRecord`) when the result has no full record.

    A record is an :class:`~ddma.core.Abstraction`, a :class:`NoRecord`, or a non-empty
    tuple of abstractions: a family of abstractions used together (for example one per
    output, or a reduction step and a grid on the reduced system that do not compose into
    one relation; requirement 9 of the list of 11 Dec 2026). Raises TypeError when the
    result offers none of these."""
    if isinstance(result, (Abstraction, NoRecord)) or _is_family(result):
        return result
    make = getattr(result, "as_abstraction", None)
    if callable(make):
        rec = make(*args, **kwargs)
    else:
        rec = getattr(result, "no_record", None)
    if not (isinstance(rec, (Abstraction, NoRecord)) or _is_family(rec)):
        raise TypeError(
            f"{type(result).__name__} gives no Abstraction record and states no NoRecord reason"
        )
    return rec


@dataclass(frozen=True)
class RecordSummary:
    """Plain summary of a record for result tables (:func:`summarize_record`):
    ``full`` (abstraction records), ``relations`` (the relation kind of each abstraction,
    ``""`` for one without a relation; one entry per member of a family), ``claims`` (per
    member, the claim kind of its first guarantee when it has no relation and is not
    composed, for example ``"model_containment"``, else ``""``) and, for a
    :class:`NoRecord`, its kind and reason."""

    full: bool
    relations: tuple = ()
    kind: str = ""
    reason: str = ""
    methods: tuple = ()
    claims: tuple = ()

    def describe(self) -> str:
        """One line."""
        if self.full:
            claims = self.claims or ("",) * len(self.relations)
            kinds = ", ".join(
                r or (f"no relation, {c}" if c else "no single relation")
                for r, c in zip(self.relations, claims)
            )
            what = "abstraction record" if len(self.relations) == 1 else "family of records"
            return f"{what} ({kinds})"
        return f"no record ({self.kind}): {self.reason}"


def summarize_record(record) -> RecordSummary:
    """A :class:`RecordSummary` of a record (:func:`record_of`: an
    :class:`~ddma.core.Abstraction`, a family tuple of them or a :class:`NoRecord`), or of
    a zero-argument callable returning one (called here). Raises TypeError for anything
    else."""
    if callable(record) and not isinstance(record, (Abstraction, NoRecord)):
        record = record()
    if isinstance(record, Abstraction):
        record = (record,)
    if _is_family(record):
        kinds = tuple("" if a.relation is None else a.relation.kind for a in record)
        claims = tuple(
            a.guarantees[0].claim.kind if a.relation is None and not a.steps else "" for a in record
        )
        return RecordSummary(
            True, kinds, methods=tuple(a.method.name for a in record), claims=claims
        )
    if isinstance(record, NoRecord):
        return RecordSummary(False, kind=record.kind, reason=record.reason)
    raise TypeError(
        f"expected an Abstraction, a tuple of them or a NoRecord, got {type(record).__name__}"
    )


def restrict(system, state_space, *, allow_larger: bool = False):
    """``system`` with its state space replaced by ``state_space``, a subset of it: the
    system whose runs are those of ``system`` that stay in the set, as a grid abstraction's
    concrete side (successors outside the set dropped).

    The start set is kept when it is box-bounded and lies in the new set, else it becomes
    the new set; an identity output keeps the new state space as output space. Returns
    ``system`` itself when the sets are the same. Raises ValueError when ``state_space`` is
    not inside the system's state space (checked on box bounds: both sets need ``lo`` and
    ``hi``), and TypeError for records that are not dataclasses.

    ``allow_larger=True`` accepts a set that is not inside the state space: the result is
    then an extension, not a restriction (the same dynamics on that set), which is the
    caller's claim that the dynamics, and whatever bounds a method uses on them, hold
    there. A start set that only partly meets the new set becomes the whole new set (a
    feedback refinement ignores start sets; other uses should pass their own)."""
    import dataclasses

    import numpy as np

    own = getattr(system, "state_space", None)
    if own is state_space or same_set(own, state_space):
        return system
    if not dataclasses.is_dataclass(system):
        raise TypeError(f"cannot restrict a {type(system).__name__}")

    def bounds(S):
        lo, hi = getattr(S, "lo", None), getattr(S, "hi", None)
        return None if lo is None or hi is None else (np.asarray(lo), np.asarray(hi))

    b_new, b_own = bounds(state_space), bounds(own)
    if b_new is None or b_own is None:
        raise ValueError("restrict checks the subset on box bounds: both sets need lo and hi")
    if not allow_larger and (np.any(b_new[0] < b_own[0]) or np.any(b_new[1] > b_own[1])):
        raise ValueError("the new state set is not inside the system's state space")
    from ..system.systems import identity_output

    init = getattr(system, "initial", None)
    b_init = None if init is None or init is own else bounds(init)
    keep = b_init is not None and np.all(b_init[0] >= b_new[0]) and np.all(b_init[1] <= b_new[1])
    changes = {"state_space": state_space, "initial": init if keep else None}
    if getattr(system, "output_map", None) is identity_output:
        changes["output_space"] = None
    return dataclasses.replace(system, **changes)
