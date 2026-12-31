"""Checks between sampling instants for the comparison harness (option
``Budget.options["between_samples"]``).

A run on a sampled continuous-time entry certifies the specification at the sampling
instants only. With ``Budget.options["between_samples"] = "speed_margin"`` the harness
derives a second entry (its runs are reported under ``"<id>.all_times"``) whose
specification is strengthened by the speed margin :math:`m_j = v_j\\tau/2`
(:func:`ddma.core.guarantee.intersample.speed_margin`, R-0065, after Liu 2021, FORMATS, Prop. 3):
the avoid sets grown by :math:`m`, the safe sets eroded by :math:`m`, targets unchanged, and,
for an entry that must stay in a set at all times (:func:`register_stay_in`, e.g. the outer
walls of the vehicle maze), the slabs of the state set within :math:`m` of its faces avoided
too. A result on the derived entry, at the sampling instants, holds at all times on the
original one. :func:`ddma.comparison.compare` then reports both runs; off by default
(decision of Anas, 2026-12-14).

Applies only where the sampled result is about the true flow (a sampling link of scheme
``"exact"``): a numerical integrator's model has no error bound, and an Euler step is a
different system, so no margin carries their results to the continuous-time system.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

#: the option of :class:`~ddma.comparison.Budget` that turns a check on
OPTION = "between_samples"
#: suffix of the derived entry's ID
SUFFIX = ".all_times"

_CHECKS: dict[str, Callable] = {}
_STAY_IN: dict[str, object] = {}


def register_between_samples(name: str, make: Callable) -> Callable:
    """Register a check between sampling instants: ``make(original, sampled)`` returns the
    derived entry (its specification strengthened so that a result at the sampling
    instants holds at all times, with ``setup["between_samples"]`` saying how) or a string
    saying why the check does not apply. ``original`` is the continuous-time entry,
    ``sampled`` the entry as the harness runs it (:func:`ddma.comparison.sampled_entry`)."""
    if not callable(make):
        raise TypeError("make must be callable")
    _CHECKS[str(name)] = make
    return make


def between_samples_checks() -> dict[str, Callable]:
    """The registered checks between sampling instants (name -> function), a copy."""
    return dict(_CHECKS)


def register_stay_in(benchmark_id: str, region) -> None:
    """Declare that the state of entry ``benchmark_id`` must stay in the box ``region`` at
    all times (a wall the specification does not list, e.g. the outer walls of the vehicle
    maze). Used by the checks between sampling instants only: at the sampling instants the
    harness's tasks already fail a state that leaves the state set."""
    from ..core.geometry.sets import Box

    if not isinstance(region, Box):
        raise TypeError("region must be a Box")
    _STAY_IN[str(benchmark_id)] = region


def stay_in(benchmark_id: str):
    """The box registered with :func:`register_stay_in` for the entry, else ``None``."""
    return _STAY_IN.get(benchmark_id)


def _roles(spec) -> dict[str, str] | str:
    """How each named set of the specification is strengthened: ``"grow"`` (must be
    avoided at all times), ``"erode"`` (must be kept at all times) or ``"keep"`` (needs to
    be visited only: a sampled state in it is the continuous-time state at that instant).
    A string says why the specification's form is not covered."""
    if spec.kind == "reach_avoid":
        roles = {"target": "keep"}
        if "avoid" in spec.sets:
            roles["avoid"] = "grow"
        return roles
    if spec.kind == "safety":
        return {"safe": "erode"}
    if spec.kind == "ltl" and spec.formula:
        return _ltl_roles(spec.formula)
    return (
        f"the {spec.kind!r} specification is not covered (reach-avoid, safety, and LTL "
        "conjunctions of G !a, F p, G F p and !a U (p & !a) are)"
    )


def _ltl_roles(text: str) -> dict[str, str] | str:
    """Roles of the atoms of an LTL formula that is a conjunction of ``G !a`` (a avoided
    at all times), ``F p`` and ``G F p`` (p visited), and ``!a U (p & !a)`` (reach p
    avoiding a, also at the instant p is reached); other forms are not covered. A plain
    ``!a U p`` is refused: with p kept, the state that reaches p may lie within the margin
    of a, and the trajectory may cross a in the half period before (Liu 2021 strengthens p
    too, which ddma does not)."""
    from ..core.goal.ltl import parse_ltl

    f = parse_ltl(text)
    conj, stack = [], [f]
    while stack:
        g = stack.pop()
        if g.op == "and":
            stack.extend(g.args)
        else:
            conj.append(g)
    roles: dict[str, str] = {}

    def neg_atom(g):
        return g.op == "not" and g.args[0].op == "ap"

    def put(name, role):
        if roles.get(name, role) != role:
            raise ValueError(name)
        roles[name] = role

    try:
        for g in conj:
            if g.op == "G" and neg_atom(g.args[0]):
                put(g.args[0].args[0].name, "grow")
            elif g.op == "F" and g.args[0].op == "ap":
                put(g.args[0].name, "keep")
            elif g.op == "G" and g.args[0].op == "F" and g.args[0].args[0].op == "ap":
                put(g.args[0].args[0].name, "keep")
            elif g.op == "U" and neg_atom(g.args[0]):
                a = g.args[0].args[0].name
                rhs = g.args[1]
                # only !a U (p & !a): the instant that reaches p must avoid the grown a
                # too, since p is not shrunk (a plain !a U p is refused)
                if (
                    rhs.op == "and"
                    and rhs.args[0].op == "ap"
                    and neg_atom(rhs.args[1])
                    and rhs.args[1].args[0].name == a
                ):
                    p = rhs.args[0].name
                else:
                    return f"the LTL formula {text!r} has a form that is not covered"
                put(a, "grow")
                put(p, "keep")
            else:
                return f"the LTL formula {text!r} has a form that is not covered"
    except ValueError as e:
        return f"the proposition {e} is both avoided and visited in {text!r}"
    return roles


def speed_margin_entry(original, sampled):
    """The ``"speed_margin"`` check (:func:`register_between_samples`): the derived entry,
    or why the check does not apply."""
    from ..core import DiscreteTime
    from ..core.geometry.sets import Box, EmptySet, UnionSet
    from ..core.guarantee.intersample import erode, grow, speed_margin, walls

    t = getattr(sampled.system, "time", None)
    link = getattr(t, "sampled_from", None) if isinstance(t, DiscreteTime) else None
    if link is None:
        return "the entry is not a sampled continuous-time system: nothing lies between samples"
    if link.scheme != "exact":
        return (
            f"sampled with a {link.scheme!r} scheme: the sampled result is about "
            + (
                "the numerically integrated model"
                if link.scheme == "numerical"
                else "a discretised model"
            )
            + ", not the true flow, so no margin makes it hold at all times"
        )
    if sampled.spec is None:
        return "the entry has no specification"
    X = sampled.sets.get("X")
    if not isinstance(X, Box):
        return "needs a box state set X"
    m = speed_margin(original.system, X, t.period)
    if isinstance(m, str):
        return m
    roles = _roles(sampled.spec)
    if isinstance(roles, str):
        return roles
    sets = dict(sampled.spec.sets)
    missing = [n for n, r in roles.items() if r != "keep" and n not in sets]
    if missing:
        return f"the specification names no set for {', '.join(sorted(missing))}"
    try:
        for name, role in roles.items():
            if name not in sets:
                continue
            if role == "grow":
                sets[name] = grow(sets[name], m.margin)
            elif role == "erode":
                sets[name] = erode(sets[name], m.margin)
    except TypeError as e:
        return str(e)
    region = stay_in(original.id)
    if region is not None:
        slabs = walls(region, X, m.margin)
        if slabs:
            if sampled.spec.kind != "reach_avoid":
                return "walls of the state set are covered for reach-avoid entries only"
            avoid = sets.get("avoid")
            members = (
                []
                if avoid is None or isinstance(avoid, EmptySet)
                else (list(avoid.members) if isinstance(avoid, UnionSet) else [avoid])
            )
            sets["avoid"] = UnionSet([*members, *slabs])
    for name, role in roles.items():
        if role == "erode" and isinstance(sets.get(name), EmptySet):
            return f"the margin {m.describe()} leaves nothing of the set {name!r}"
    spec = replace(
        sampled.spec,
        sets=sets,
        description=(sampled.spec.description + "; " if sampled.spec.description else "")
        + f"strengthened by the {m.describe()} so that it holds between sampling instants",
    )
    setup = dict(sampled.setup)
    setup["between_samples"] = {
        "check": "speed_margin",
        "margin": m.margin.tolist(),
        "speed": m.speed.tolist(),
        "region": [m.region.lo.tolist(), m.region.hi.tolist()],
        "period": m.period,
        "stay_in": None if region is None else [region.lo.tolist(), region.hi.tolist()],
        "roles": dict(roles),
        "description": m.describe(),
    }
    return replace(
        sampled,
        spec=spec,
        setup=setup,
        tags=frozenset(sampled.tags) | {"all_times"},
    )


register_between_samples("speed_margin", speed_margin_entry)


def derived_entry(original, sampled, check: str):
    """``(entry, reason)``: the derived entry of ``check`` and ``None``, or, when the check
    does not apply, the sampled entry and the reason. The derived entry keeps the entry's
    ID (knowledge and lookups by ID find it); the harness reports its runs under
    ``"<id>.all_times"``."""
    make = _CHECKS.get(check)
    if make is None:
        raise ValueError(
            f"unknown check between sampling instants {check!r}; registered: {sorted(_CHECKS)}"
        )
    out = make(original, sampled)
    if isinstance(out, str):
        return sampled, out
    return out, None


def scope_between(summary, benchmark):
    """``summary`` (a :class:`~ddma.catalogue.GuaranteeSummary`) of a run on a derived
    entry, with the time scope "at sampling instants ... and between them (speed margin
    ...)", the speed bound among its assumptions, Liu 2021 among its sources and R-0065
    (new) among its results, so the summary reads "new, unproven"; unchanged for other
    entries."""
    from ..core import Guarantee, SpecificationSatisfied, TimeScope, time_scope
    from ..core.guarantee.intersample import SPEED_MARGIN_RESULT, SPEED_MARGIN_SOURCES

    info = benchmark.setup.get("between_samples")
    if summary is None or info is None or summary.claim == "none":
        return summary
    t = time_scope(benchmark.system)
    if summary.time_scope is not None and (t is None or summary.time_scope != t.describe()):
        # the method stated its own scope: a reach tube (at all times), or instants other
        # than every period (multi-layer held inputs); the margin v tau / 2 covers neither
        return summary
    note = (
        f"{info['description']}; Liu 2021 Prop. 3, {SPEED_MARGIN_RESULT}; "
        "the specification was strengthened by it"
    )
    g = Guarantee(
        SpecificationSatisfied(benchmark.spec.kind),
        sources=SPEED_MARGIN_SOURCES,
        results=(SPEED_MARGIN_RESULT,),
        note=note,
    )
    scope = TimeScope(
        "sampling_instants",
        None if t is None else t.period,
        None if t is None else t.sampled_from,
        between_samples=g,
    )
    sources = tuple(dict.fromkeys((*summary.sources, *SPEED_MARGIN_SOURCES)))
    return replace(
        summary,
        time_scope=scope.describe(),
        assumptions=tuple(dict.fromkeys((*summary.assumptions, "speed_bound"))),
        sources=sources,
        results=tuple(dict.fromkeys((*summary.results, SPEED_MARGIN_RESULT))),
        # R-0065 adapts Liu's proof (per coordinate, first exit, targets kept): new
        unproven=True,
    )
