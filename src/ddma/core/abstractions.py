"""The Abstraction record and the composition of abstractions (roadmap M1.1).

An :class:`Abstraction` is a concrete system, an abstract system, the relation between them
if the method proves one, the guarantees, and the method that built it. The relation is
optional and the guarantees are not, so a result that states no system relation (a
reach-set inclusion, value bounds) fits the same record. The record design is new (core
interface spec, 6 Dec 2026; provisional decision 1, awaiting Anas).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .guarantees import Citation, Guarantee, RelationHolds, _plain
from .relations import Relation
from .sets import same_set

__all__ = ["Method", "Abstraction", "compose"]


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
    None, or the same support set and the same distribution object."""
    if a is b:
        return True
    if a is None or b is None:
        return False
    return same_set(getattr(a, "support", a), getattr(b, "support", b)) and getattr(
        a, "distribution", None
    ) is getattr(b, "distribution", None)


def _same_signature(a, b) -> bool:
    """The abstract system of one step is the concrete system of the next: the same object,
    or two records of the same class and name with the same state, input, initial and output
    sets, time domain, disturbance, measurement noise, model and output map."""
    if a is b:
        return True
    return (
        type(a) is type(b)
        and getattr(a, "name", None) == getattr(b, "name", None)
        and same_set(a.state_space, b.state_space)
        and same_set(getattr(a, "input_space", None), getattr(b, "input_space", None))
        and same_set(getattr(a, "initial", None), getattr(b, "initial", None))
        and same_set(getattr(a, "time", None), getattr(b, "time", None))
        and _same_uncertainty(getattr(a, "disturbance", None), getattr(b, "disturbance", None))
        and _same_uncertainty(
            getattr(a, "measurement_noise", None), getattr(b, "measurement_noise", None)
        )
        and getattr(a, "model", None) is getattr(b, "model", None)
        and getattr(a, "abstraction", None) is getattr(b, "abstraction", None)
        and getattr(a, "output_map", None) is getattr(b, "output_map", None)
        and same_set(a.output_space, b.output_space)
    )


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
        or None when neither tells. Sampling link, core change 5."""
        from .timedomain import time_scope

        g = self.guarantees[0].time_scope
        return g if g is not None else time_scope(self.concrete)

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
        if self.guarantees[0].time_scope is not None or ts.kind == "sampling_instants":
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


def compose(inner: Abstraction, outer: Abstraction) -> Abstraction:
    """The abstraction from ``inner.concrete`` to ``outer.abstract``.

    Requires ``inner.abstract`` to be ``outer.concrete`` (the same signature with the same
    outputs). The relation comes from the composition rule registered for the kind when
    both steps have the same kind and the rule's side conditions hold; otherwise it is None
    (mixed kinds report no single relation: provisional decision 3 of the core spec). The
    guarantee of the composed relation depends on the guarantees of both steps; ``steps``
    keeps both.
    """
    if not _same_signature(inner.abstract, outer.concrete):
        raise ValueError("compose needs inner.abstract to be outer.concrete")
    deps = tuple(inner.guarantees) + tuple(outer.guarantees)
    relation = None
    r1, r2 = inner.relation, outer.relation
    if r1 is not None and r2 is not None and r1.kind == r2.kind:
        rule = r1.kind_record.compose
        relation = None if rule is None else rule(inner, outer)
    method = Method(
        "ddma.core.compose",
        parameters={"inner": inner.method.name, "outer": outer.method.name},
    )
    if relation is None:
        return Abstraction(inner.concrete, outer.abstract, None, deps, method, (inner, outer))
    sources = tuple(relation.kind_record.compose_sources)
    if not relation.precision.exact and relation.kind == "alternating_simulation":
        sources += (
            Citation(
                "tabuada2009verification",
                "Prop. 4.23 with the triangle inequality [elementary]; cf. Sec. 9.1 (precisions "
                "add for approximate (bi)simulation)",
            ),
        )
    g = Guarantee(
        RelationHolds(relation),
        sources=sources,
        depends_on=deps,
        note="composition of the relations of the two steps",
        results=relation.kind_record.compose_results,
    )
    return Abstraction(inner.concrete, outer.abstract, relation, (g,), method, (inner, outer))
