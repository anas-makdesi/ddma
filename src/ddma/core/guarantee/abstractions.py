"""The Abstraction record and the composition of abstractions (roadmap M1.1).

An :class:`Abstraction` is a concrete system, an abstract system, the relation between them
if the method proves one, the guarantees, and the method that built it. The relation is
optional and the guarantees are not, so a result that states no system relation (a
reach-set inclusion, value bounds) fits the same record. The record design is new (core
interface spec, 6 Dec 2026; provisional decision 1, awaiting Anas).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from functools import cached_property
from typing import Any

import numpy as np

from ..geometry.sets import same_set
from ..relation.relations import Relation, RelationError, chain_rule, refused_chain_reason
from ..system.systems import UnknownSystem
from ..system.timedomain import Uncertainty
from .guarantees import ChainTransfer, Citation, Guarantee, RelationHolds, _plain

__all__ = ["Method", "Abstraction", "ChainError", "compose"]


@dataclass(frozen=True, eq=False)
class Method:
    """The method that built a result: a name, its sources (empty for unpublished ddma
    methods) and its parameters."""

    name: str
    sources: tuple = ()
    parameters: Mapping = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "method",
            "name": self.name,
            "sources": [s.to_dict() for s in self.sources],
            "parameters": _plain(dict(self.parameters)),
        }


def _same_uncertainty(a, b) -> bool:
    """Two disturbance (or noise) records that are provably the same: the same object, both
    None, or the same support set (a bare set is its own support) and the same distribution
    object."""
    if a is b:
        return True
    if a is None or b is None:
        return False

    def parts(u):
        return (u.support, u.distribution) if isinstance(u, Uncertainty) else (u, None)

    (support_a, law_a), (support_b, law_b) = parts(a), parts(b)
    return _same_part(support_a, support_b) and law_a is law_b


#: labels: they name coordinates and do not change how a system moves
_LABELS = frozenset(
    f"{part}_names" for part in ("state", "input", "disturbance", "constant", "algebraic", "value")
)
#: compared as objects only: equal content of these is not looked for
_BY_OBJECT = frozenset({"model", "abstraction", "output_map"})
#: the parts that hold the dynamics of learned and finite systems
_MODELS = ("model", "abstraction")
_UNCERTAINTIES = frozenset({"disturbance", "measurement_noise", "noise"})


def _same_part(a, b) -> bool:
    """Two parts of system records that are provably the same: the same object, equal arrays
    (same shape, every entry equal), equal sets, numbers and names, or containers and records
    that agree part by part. Two functions are the same only as one object, because equality of
    formulas cannot be decided; when in doubt the answer is False."""
    if a is b:
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return type(a) is type(b) and bool(np.array_equal(a, b))
        except ValueError:  # an array of arrays: not provably equal
            return False
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same_part, a, b))
    if isinstance(a, Mapping):
        return (
            type(a) is type(b)
            and a.keys() == b.keys()
            and all(_same_part(v, b[k]) for k, v in a.items())
        )
    if not is_dataclass(a) or type(a) is not type(b):
        return same_set(a, b)
    # not by ==, which leaves out fields declared with compare=False and attributes of subclasses
    try:
        return not _differences(a, b)
    except RecursionError:  # a record that contains itself: not provably equal
        return False


def _differences(a, b) -> tuple:
    """The names of the parts in which two records are not provably the same; empty when they
    are one system.

    Every field and public attribute counts, so a new class of systems is covered without doing
    anything, except labels, values computed on demand (``cached_property``) and the names a
    class lists in ``derived_fields`` (built from its other fields). Private attributes of a
    dataclass are taken for caches: what its dynamics depend on belongs in a field. Of any
    other class the private attributes count too. A record that says nothing about its dynamics
    is known by its name only, so without a name of its own it is the same as itself only."""
    if a is b:
        return ()
    if type(a) is not type(b):
        return ("class",)
    declared = fields(a) if is_dataclass(a) else ()
    if not declared and not hasattr(a, "__dict__"):
        return () if same_set(a, b) else ("record",)
    names = [f.name for f in declared]
    for n in {**getattr(a, "__dict__", {}), **getattr(b, "__dict__", {})}:
        on_demand = isinstance(getattr(type(a), n, None), cached_property)
        if n not in names and not on_demand and not (declared and n.startswith("_")):
            names.append(n)
    skip = _LABELS | set(getattr(a, "derived_fields", ()))
    out = []
    for n in names:
        if n in skip:
            continue
        u, v = getattr(a, n, None), getattr(b, n, None)
        if n in _BY_OBJECT:
            same = u is v
        elif n in _UNCERTAINTIES:
            same = _same_uncertainty(u, v)
        elif n == "time":  # its own equality: where a sampled system comes from does not count
            same = same_set(u, v)
        else:
            same = _same_part(u, v)
        if not same:
            out.append(n)
    unknown = isinstance(a, UnknownSystem) or any(getattr(a, n, a) is None for n in _MODELS)
    given = {f.name: f.default for f in declared}.get("name", "")
    if unknown and getattr(a, "name", "") in ("", given) and "name" not in out:
        out.append("name")
    return tuple(out)


def _same_signature(a, b) -> bool:
    """The abstract system of one step is the concrete system of the next: the same object, or
    two records of one class whose parts are all provably the same (:func:`_differences`)."""
    return not _differences(a, b)


@dataclass(frozen=True, eq=False)
class Abstraction:
    """A concrete system, an abstract system, an optional relation and the guarantees.

    Invariants checked at construction:

    - ``guarantees`` is not empty;
    - if ``relation`` is set, one guarantee has the claim ``RelationHolds(relation)`` (the
      same relation object), and the relation meets the side conditions of its kind
      (``relation.kind_record.check``), which includes that the two systems have the output
      set its output match compares;
    - if ``relation`` is None, some guarantee has a claim other than ``RelationHolds``, or
      the abstraction is composed from ``steps`` (a chain that reports no single relation).

    ``steps`` holds the abstractions this one was composed from (:func:`compose`).
    """

    concrete: Any
    abstract: Any
    relation: Relation | None
    guarantees: tuple
    method: Method
    steps: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "guarantees", tuple(self.guarantees))
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.guarantees:
            raise ValueError("an abstraction needs at least one guarantee")
        if any(not isinstance(g, Guarantee) for g in self.guarantees):
            raise TypeError("guarantees must be Guarantee records")
        if self.relation is not None:
            if not any(
                isinstance(g.claim, RelationHolds) and g.claim.relation is self.relation
                for g in self.guarantees
            ):
                raise ValueError("a relation needs a guarantee with claim RelationHolds(relation)")
            self.relation.kind_record.check(self.concrete, self.abstract, self.relation)
        elif not self.steps and all(isinstance(g.claim, RelationHolds) for g in self.guarantees):
            raise ValueError("an abstraction without a relation needs a guarantee of another claim")

    @property
    def guarantee(self) -> Guarantee:
        """The first guarantee (the relation's, when there is a relation)."""
        return self.guarantees[0]

    @property
    def time_scope(self):
        """Where in time the guarantees hold (a :class:`~ddma.core.TimeScope`): the scope
        set on the first guarantee, else the one of the concrete system's time domain
        (:func:`ddma.core.time_scope`: "at sampling instants" for a sampled continuous-time
        system, "all times" for a continuous-time one, "at every step" for discrete time),
        or None when neither tells. A relation measured in energy (R-0164) holds over
        "whole runs". Sampling link, core change 5."""
        from ..relation.energy import EnergyBound
        from ..system.timedomain import TimeScope, time_scope

        g = self.guarantees[0].time_scope
        if g is not None:
            return g
        # the relation, or, for a chain without one, those of its steps' guarantees
        relations = [self.relation] + [getattr(x.claim, "relation", None) for x in self.guarantees]
        bounds = [r.precision.epsilon for r in relations if r is not None]
        bounds = [e for e in bounds if isinstance(e, EnergyBound)]
        if bounds:
            zero = any(e.storage is None for e in bounds)
            return TimeScope("whole_runs", note="from zero first states" if zero else "")
        return time_scope(self.concrete)

    def conditional(self) -> bool:
        """True if any guarantee of the abstraction is conditional."""
        return any(g.conditional() for g in self.guarantees)

    def overall_confidence(self) -> float | None:
        """Union bound over all guarantees (None when conditional)."""
        if self.conditional():
            return None
        if len(self.guarantees) == 1:
            return self.guarantees[0].overall_confidence()
        joint = Guarantee(
            claim=self.guarantees[0].claim,
            depends_on=self.guarantees,
            status="new_unproven",
        )
        return joint.overall_confidence()

    def all_assumptions(self) -> tuple:
        """Every assumption under every guarantee, each once."""
        seen, out = set(), []
        for g in self.guarantees:
            for a in g.all_assumptions():
                if id(a) not in seen:
                    seen.add(id(a))
                    out.append(a)
        return tuple(out)

    def _stated_time_scope(self):
        """The time scope when it says more than the time domains do: set on the first
        guarantee, or "at sampling instants" (a sampled continuous-time system); else None.
        Keeps ``to_dict`` of other records as it was (MATLAB parity)."""
        ts = self.time_scope
        if ts is None:
            return None
        if self.guarantees[0].time_scope is not None or ts.kind in (
            "sampling_instants",
            "whole_runs",
        ):
            return ts
        return None

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity); ``time_scope`` is added when stated (see
        :attr:`time_scope`): on the first guarantee, or for a sampled continuous-time
        system."""
        return {
            "type": "abstraction",
            "concrete": self.concrete.to_dict(),
            "abstract": self.abstract.to_dict(),
            "relation": None if self.relation is None else self.relation.to_dict(),
            "guarantees": [g.to_dict() for g in self.guarantees],
            "method": self.method.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "conditional": self.conditional(),
            "overall_confidence": self.overall_confidence(),
            **({"time_scope": ts.to_dict()} if (ts := self._stated_time_scope()) else {}),
        }

    def describe(self) -> str:
        """A short multi-line summary: relation (kind, direction, witness) and guarantees."""
        lines = []
        r = self.relation
        if r is None:
            lines.append("relation: none stated")
        else:
            w = None if r.witness is None else r.witness.name
            i = None if r.interface is None else r.interface.name
            lines.append(
                f"relation: {r.kind}, left={r.left}, witness={w}, interface={i}, "
                f"two_sided={r.two_sided}"
            )
        for g in self.guarantees:
            lines.append("guarantee: " + g.describe())
        ts = self.time_scope
        if ts is not None and self.guarantees[0].time_scope is None:
            lines.append("holds: " + ts.describe())
        names = [
            f"{a.name} ({a.origin}{'' if a.certified else ', uncertified'})"
            for a in self.all_assumptions()
        ]
        lines.append("assumptions: " + (", ".join(names) or "none"))
        return "\n".join(lines)


def _tightening(*relations) -> float | None:
    """Sum of scalar precisions (None if one is not a scalar)."""
    total = 0.0
    for r in relations:
        e = r.precision.epsilon
        if not isinstance(e, (int, float)):
            return None
        total += float(e)
    return total


class ChainError(RelationError):
    """Two steps that :func:`compose` refuses to chain: no cited rule says what transfers
    from the abstract system of the outer step to the concrete system of the inner step."""


def compose(inner: Abstraction, outer: Abstraction, *, strict: bool = True) -> Abstraction:
    """The abstraction from ``inner.concrete`` to ``outer.abstract``.

    Requires ``inner.abstract`` to be ``outer.concrete``: the same object, or two records of
    one class with equal sets, matrices and name and the same functions, models and noise laws. Two
    functions count as the same only when they are one object, also when their formulas agree,
    so use one record for both steps. When the two differ no record is built, also with
    ``strict=False``; the :class:`ChainError` names the parts that differ. A system whose
    dynamics are unknown is known by its name.
    Three outcomes (``docs/getting-started/chaining.md``):

    - **One relation.** Both steps have the same kind and that kind's composition rule
      applies (alternating simulation: Tabuada 2009, Prop. 4.23; simulation: Tabuada 2009,
      Sec. 9.1; feedback refinement: Reissig et al. 2017, Prop. V.3(b); see R-0003, R-0055).
      The record carries the composed relation and a guarantee that it holds.
    - **A chained guarantee.** The relations do not compose into one, but a cited chain rule
      (:func:`ddma.core.chain_rules`, e.g. a feedback refinement relation followed by an
      alternating simulation) says what transfers from ``outer.abstract`` to
      ``inner.concrete``. The record has no relation and one guarantee with a
      :class:`~ddma.core.ChainTransfer` claim and the rule's conditions.
    - **Refused.** Otherwise, or when a step states no relation, :class:`ChainError` is
      raised with the reason. With ``strict=False`` the steps are kept in a record without a
      relation and with only the guarantees of the two steps (nothing is claimed for the
      chain).

    The guarantee of the chain depends on the guarantees of both steps; ``steps`` keeps both.
    """
    different = _differences(inner.abstract, outer.concrete)
    if different:
        raise ChainError(
            "compose needs inner.abstract to be outer.concrete, but the middle systems of the two "
            f"steps differ in: {', '.join(different)} (functions and models are compared as "
            "objects: use one record for both steps)"
        )
    deps = tuple(inner.guarantees) + tuple(outer.guarantees)
    r1, r2 = inner.relation, outer.relation
    method = Method(
        "ddma.core.compose",
        parameters={"inner": inner.method.name, "outer": outer.method.name},
    )

    def refuse(reason: str) -> Abstraction:
        if strict:
            raise ChainError(
                f"compose refuses to chain {inner.method.name!r} and {outer.method.name!r}: "
                f"{reason} (pass strict=False to keep the steps without a claim for the chain)"
            )
        return Abstraction(inner.concrete, outer.abstract, None, deps, method, (inner, outer))

    if r1 is None or r2 is None:
        return refuse("a step states no relation, so nothing transfers along the chain")
    relation = None
    if r1.kind == r2.kind:
        rule = r1.kind_record.compose
        try:
            relation = None if rule is None else rule(inner, outer)
        except RelationError as e:
            return refuse(str(e))
    if relation is not None:
        sources = tuple(relation.kind_record.compose_sources)
        if not relation.precision.exact and relation.kind == "alternating_simulation":
            sources += (
                Citation(
                    "tabuada2009verification",
                    "Prop. 4.23 with the triangle inequality [elementary]; cf. Sec. 9.1 "
                    "(precisions add for approximate (bi)simulation)",
                ),
            )
        g = Guarantee(
            RelationHolds(relation),
            sources=sources,
            depends_on=deps,
            note="composition of the relations of the two steps",
            results=relation.kind_record.compose_results,
        )
        try:
            return Abstraction(
                inner.concrete, outer.abstract, relation, (g,), method, (inner, outer)
            )
        except RelationError as e:
            return refuse(f"the composed {relation.kind} relation fails its check: {e}")
    cr = chain_rule(r1, r2)
    if cr is None:
        if r1.kind == r2.kind == "alternating_simulation" and r1.left == r2.left == "concrete":
            return refuse(
                "ddma's composition rule for alternating simulations covers the abstraction on "
                "the left only (lower abstractions compose by Tabuada 2009, Prop. 4.23 with the "
                "roles swapped, not implemented)"
            )
        if r1.kind == r2.kind and r1.left == r2.left and r1.kind_record.compose is not None:
            return refuse(
                f"the composition rule of {r1.kind!r} does not apply (it needs the same side "
                "on the left, one common output set, precisions that add and composable "
                "interfaces and witnesses)"
            )
        return refuse(f"{r1.kind} ({r1.left} on the left) then {r2.kind} ({r2.left} on the "
                      f"left): " + refused_chain_reason(r1, r2))  # fmt: skip
    unmet = cr.unmet(inner, outer)
    if unmet:
        return refuse(f"chain rule {cr.key!r} does not apply: " + "; ".join(unmet))
    g = Guarantee(
        ChainTransfer(cr.key, tuple(sorted(cr.transfers)), cr.conditions, _tightening(r1, r2)),
        sources=cr.sources,
        depends_on=deps,
        note=f"chain rule {cr.key}: the two relations do not compose into one relation",
        results=cr.results,
    )
    return Abstraction(inner.concrete, outer.abstract, None, (g,), method, (inner, outer))
