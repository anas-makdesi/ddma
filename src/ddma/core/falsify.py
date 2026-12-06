"""A sampling falsifier for claimed relations (roadmap M1.1b).

:func:`check_relation` draws related pairs :math:`(x_c, x_a)` and inputs, plays the
conditions of the relation's kind against a simulator of the concrete system, and reports
every violated condition it meets. It can **refute** a relation, never prove one: a report
with no counterexample says only that none was found among the samples (core interface
spec, 6 Dec 2026, "One test tool comes with M1.1").

Conditions played (definitions on the Concepts page, Exact relations):

- output condition 2, for every kind that has one: ``output_match.matches`` on
  :math:`H_c(x_c)` and :math:`H_a(x_a)`;
- alternating simulation with the abstraction on the left, condition 3 (thesis Def. 11;
  Tabuada 2009, Def. 4.19): for an enabled abstract input :math:`u_a`, the concrete inputs
  the relation's interface returns are played, and every simulated successor
  :math:`x_c'` must be related to some :math:`x_a' \\in \\Delta_a(x_a, u_a)`. The interface
  is part of the record, so a violation refutes the relation *with that interface*;
- simulation with the concrete system on the left, conditions 1 (initial-state form,
  Tabuada 2009, Def. 4.7) and 3 (thesis Def. 10): a sampled concrete initial state must
  be related to an abstract initial state, and every simulated successor under a sampled
  concrete input must be related to a successor of :math:`x_a` under some enabled
  :math:`u_a`.

Conditions that need an existence over the concrete system (condition 1 of alternating
simulation, the inverse direction of a two-sided relation) cannot be refuted from samples of
one simulator and are not played. Other kinds and directions raise ``NotImplementedError``.

The abstract system needs finite dynamics (``enabled`` and ``successors``, as
:class:`~ddma.core.FiniteSystem` has); the concrete system is reached only through
``simulator(x_c, u_c, rng)``, which returns one successor (None when ``u_c`` is not enabled
at ``x_c``). The falsifier itself is new tooling with no published source.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .abstractions import Abstraction
from .relations import FunctionalWitness, functional_image
from .sets import Box, FiniteSet

__all__ = ["Counterexample", "FalsificationReport", "check_relation"]

_PLAYED = {("alternating_simulation", "abstract"), ("simulation", "concrete")}


@dataclass(frozen=True)
class Counterexample:
    """One violated condition: which one, at which pair, under which inputs, and the
    concrete successor that has no related abstract successor (when it is a move)."""

    condition: str
    x_c: object
    x_a: object
    u_a: object = None
    u_c: object = None
    x_c_next: object = None

    def to_dict(self) -> dict:
        """Plain-data form."""

        def p(v):
            return v.tolist() if isinstance(v, np.ndarray) else v

        return {
            "condition": self.condition,
            "x_c": p(self.x_c),
            "x_a": p(self.x_a),
            "u_a": p(self.u_a),
            "u_c": p(self.u_c),
            "x_c_next": p(self.x_c_next),
        }


@dataclass
class FalsificationReport:
    """What :func:`check_relation` tried and what it found.

    ``n_pairs``: related pairs drawn; ``n_moves``: (pair, input, successor) triples played;
    ``n_violations``: violated conditions by name (``"output"``, ``"start"``, ``"move"``,
    ``"not_enabled"``); ``counterexamples``: the first ``max_counterexamples`` of them;
    ``skipped``: drawn concrete states related to no abstract state (outside the
    relation's domain).
    """

    kind: str
    left: str
    n_pairs: int = 0
    n_moves: int = 0
    skipped: int = 0
    n_violations: dict = field(
        default_factory=lambda: {"output": 0, "start": 0, "move": 0, "not_enabled": 0}
    )
    counterexamples: list = field(default_factory=list)

    @property
    def refuted(self) -> bool:
        """True if any condition was violated: the relation record does not hold (as far
        as the simulator returns only true successors). For alternating simulation only
        the interface's answers are played, so a move or not-enabled violation refutes
        the relation together with its interface, not the set R alone."""
        return sum(self.n_violations.values()) > 0

    def describe(self) -> str:
        """One line: verdict and counts."""
        verdict = (
            "refuted (relation with its interface)"
            if self.refuted
            else "no counterexample found (not a proof)"
        )
        v = ", ".join(f"{k} {n}" for k, n in self.n_violations.items() if n)
        return (
            f"{self.kind} (left={self.left}): {verdict}; {self.n_pairs} pairs, "
            f"{self.n_moves} moves" + (f"; violations: {v}" if v else "")
        )


def _point(x):
    """One state as given, with a column or row of shape (n, 1) / (1, n) made flat."""
    a = np.asarray(x, dtype=float)
    return a.ravel() if a.ndim > 1 and 1 in a.shape else a


def _points(S, rng, n):
    if not hasattr(S, "sample"):
        raise TypeError("the set must be Sampleable, or give the states explicitly")
    return S.sample(rng, n)


def _related(witness, x_c, abstract_states):
    if isinstance(witness, FunctionalWitness):
        x_a = functional_image(witness, x_c)
        return [] if x_a is None else [x_a]
    return [x_a for x_a in abstract_states if witness.contains(x_c, x_a)]


def _concrete_inputs(answer, k, rng):
    """``k`` concrete inputs from an interface answer: its centre first, then uniform
    samples (a Box); all points of a FiniteSet with at most ``k`` of them; the point
    itself (a point)."""
    if isinstance(answer, Box):
        pts = [0.5 * (answer.lo + answer.hi)]
        if k > 1:
            pts += list(answer.sample(rng, k - 1))
        return pts
    if isinstance(answer, FiniteSet) and len(answer) <= k:  # a few points: all of them
        return list(answer.points)
    if hasattr(answer, "sample"):
        return list(answer.sample(rng, k))
    return [answer]


def _subset(items, k, rng):
    items = list(items)
    if k is None or k >= len(items):
        return items
    idx = rng.choice(len(items), size=k, replace=False)
    return [items[i] for i in sorted(idx)]


def check_relation(
    abstraction: Abstraction,
    simulator: Callable,
    rng=None,
    n: int = 100,
    states=None,
    abstract_inputs: int | None = None,
    concrete_inputs: int = 1,
    successors: int = 1,
    max_counterexamples: int = 10,
) -> FalsificationReport:
    """Try to refute the relation of ``abstraction`` by sampling (module docstring).

    - ``simulator(x_c, u_c, rng)``: one concrete successor, or None when ``u_c`` is not
      enabled at ``x_c`` (a model of the real system, disturbance included);
    - ``n`` concrete states are drawn from ``abstraction.concrete.state_space`` (for the
      start condition of simulation, from its ``initial`` set), unless ``states`` gives
      them;
    - ``abstract_inputs``: how many enabled abstract inputs to play per pair (None: all);
    - ``concrete_inputs``: concrete inputs per abstract input (alternating simulation: the
      centre of the interface's answer, then uniform samples) or per pair (simulation:
      uniform samples of the concrete input space);
    - ``successors``: simulator calls per (pair, input), for nondeterministic simulators.

    Returns a :class:`FalsificationReport`; ``report.refuted`` is True when a condition
    failed. With ``states`` given, ``abstract_inputs=None``, ``concrete_inputs=1`` and a
    deterministic simulator, the result does not depend on ``rng``.
    """
    r = abstraction.relation
    if r is None:
        raise ValueError("the abstraction states no relation to check")
    if (r.kind, r.left) not in _PLAYED:
        raise NotImplementedError(
            f"no falsifier for {r.kind!r} with left={r.left!r} yet; played: {sorted(_PLAYED)}"
        )
    if r.witness is None:
        raise ValueError("the relation has no witness to check against")
    if not r.precision.exact:
        raise NotImplementedError("approximate relations are not played yet")
    rng = np.random.default_rng() if rng is None else rng
    conc, abst = abstraction.concrete, abstraction.abstract
    for cap in ("enabled", "successors"):
        if not hasattr(abst, cap):
            raise TypeError(f"the abstract system needs finite dynamics ({cap})")
    w = r.witness
    functional = isinstance(w, FunctionalWitness)
    abstract_states = None
    if not functional:
        if not hasattr(abst.state_space, "elements"):
            raise TypeError("a non-functional witness needs an enumerable abstract space")
        abstract_states = list(abst.state_space.elements())
    rep = FalsificationReport(r.kind, r.left)

    def violate(cx):
        rep.n_violations[cx.condition] += 1
        if len(rep.counterexamples) < max_counterexamples:
            rep.counterexamples.append(cx)

    def related_next(x_next, x_a, u_as):
        for u_a in u_as:
            succ = abst.successors(x_a, u_a)
            if functional:
                q = functional_image(w, x_next)
                if q is not None and any(np.array_equal(s, q) for s in succ):
                    return True
            elif any(w.contains(x_next, s) for s in succ):
                return True
        return False

    X = np.asarray(states, dtype=float) if states is not None else None
    if X is None:
        X = _points(conc.state_space, rng, n)

    # start condition 1 of simulation, initial-state form
    if r.kind == "simulation":
        X0 = _points(conc.initial, rng, n) if states is None else X
        if states is not None and conc.initial is not None:
            X0 = [x for x in X if conc.initial.contains(x)]
        a0 = abst.initial
        for x in X0:
            rel = _related(w, x, abstract_states)
            if not any(a0.contains(x_a) for x_a in rel):
                violate(Counterexample("start", x, rel[0] if rel else None))

    out_match = r.output_match
    for x in X:
        rel = _related(w, x, abstract_states)
        if not rel:
            rep.skipped += 1
            continue
        x_a = rel[0] if functional else rel[int(rng.integers(len(rel)))]
        rep.n_pairs += 1
        if out_match is not None and not out_match.matches(
            conc.output(x), abst.output(x_a), r.precision
        ):
            violate(Counterexample("output", x, x_a))
        enabled = list(abst.enabled(x_a))
        if r.kind == "alternating_simulation":
            for u_a in _subset(enabled, abstract_inputs, rng):
                answer = r.interface.concrete_inputs(x, x_a, u_a)
                for u_c in _concrete_inputs(answer, concrete_inputs, rng):
                    for _ in range(successors):
                        x_next = simulator(x, u_c, rng)
                        rep.n_moves += 1
                        if x_next is None:
                            violate(Counterexample("not_enabled", x, x_a, u_a, u_c))
                            break
                        x_next = _point(x_next)
                        if not related_next(x_next, x_a, [u_a]):
                            violate(Counterexample("move", x, x_a, u_a, u_c, x_next))
        else:  # simulation, concrete on the left: any enabled u_a may answer
            for u_c in _points(conc.input_space, rng, concrete_inputs):
                for _ in range(successors):
                    x_next = simulator(x, u_c, rng)
                    if x_next is None:
                        break  # u_c not enabled at x: nothing to match
                    rep.n_moves += 1
                    x_next = _point(x_next)
                    if not related_next(x_next, x_a, enabled):
                        violate(Counterexample("move", x, x_a, None, u_c, x_next))
    return rep
