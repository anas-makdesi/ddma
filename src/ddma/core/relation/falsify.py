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
  :math:`u_a`;
- the two kinds for random systems, move condition
  (:mod:`ddma.core.finite_model.random_abstraction`, :mod:`ddma.core.relation.probability_errors`):
  the law of the next abstract state, computed at the sampled state, must lie in the model's set of
  distributions, respectively be close enough to its distribution.

Conditions that need an existence over the concrete system (condition 1 of alternating
simulation, the inverse direction of a two-sided relation) cannot be refuted from samples of
one simulator and are not played. Which conditions are played is a hook of the relation
kind (``RelationKind.play``, one :class:`~ddma.core.relation.relations.Player` per value of
``left``), so a registered kind brings its own; kinds and directions with none raise
``NotImplementedError``.

The abstract system needs the :class:`~ddma.core.FiniteDynamics` capability (``enabled``
and ``successors``, as :class:`~ddma.core.GridFiniteSystem` has); the concrete system is
reached only through ``simulator(x_c, u_c, rng)``, which returns one successor (None when
``u_c`` is not enabled at ``x_c``). The falsifier itself is new tooling with no published source.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..bound.dynamics import FiniteDynamics
from ..capability import has
from ..geometry.sets import Box, Enumerable, FiniteSet, Sampleable
from ..guarantee.abstractions import Abstraction
from .relations import FunctionalWitness, functional_image

__all__ = ["Counterexample", "FalsificationReport", "Game", "check_relation"]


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
    ``"not_enabled"``, for random systems ``"distribution"``);
    ``counterexamples``: the first ``max_counterexamples`` of them;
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
    if not has(S, Sampleable):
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
    if has(answer, Sampleable):
        return list(answer.sample(rng, k))
    return [answer]


def _subset(items, k, rng):
    items = list(items)
    if k is None or k >= len(items):
        return items
    idx = rng.choice(len(items), size=k, replace=False)
    return [items[i] for i in sorted(idx)]


@dataclass
class Game:
    """What a kind's :class:`~ddma.core.relation.relations.Player` sees: the abstraction, the
    simulator, the options of :func:`check_relation`, the random generator and the report,
    with helpers to find related abstract states and to record a violation."""

    abstraction: Abstraction
    simulator: Callable
    rng: object
    report: FalsificationReport
    states: object = None
    n: int = 100
    abstract_inputs: int | None = None
    concrete_inputs: int = 1
    successors: int = 1
    max_counterexamples: int = 10
    abstract_states: list | None = None

    @property
    def relation(self):
        """The relation being played."""
        return self.abstraction.relation

    @property
    def functional(self) -> bool:
        """Whether the witness is functional (one related abstract state per state)."""
        return isinstance(self.relation.witness, FunctionalWitness)

    def related(self, x_c) -> list:
        """The abstract states related to ``x_c`` (at most one for a functional witness; one
        random one for a witness that draws them with ``sample_related(rng, x_c)``)."""
        draw = getattr(self.relation.witness, "sample_related", None)
        if draw is not None:
            x_a = draw(self.rng, x_c)
            return [] if x_a is None else [x_a]
        return _related(self.relation.witness, x_c, self.abstract_states)

    def related_next(self, x_next, x_a, u_as) -> bool:
        """Whether ``x_next`` is related to a successor of ``x_a`` under one of ``u_as``."""
        w, abst = self.relation.witness, self.abstraction.abstract
        for u_a in u_as:
            succ = abst.successors(x_a, u_a)
            if self.functional:
                q = functional_image(w, x_next)
                if q is not None and any(np.array_equal(s, q) for s in succ):
                    return True
            elif any(w.contains(x_next, s) for s in succ):
                return True
        return False

    def violate(self, cx: Counterexample) -> None:
        """Count a violated condition and keep the counterexample (up to the maximum)."""
        rep = self.report
        rep.n_violations[cx.condition] = rep.n_violations.get(cx.condition, 0) + 1
        if len(rep.counterexamples) < self.max_counterexamples:
            rep.counterexamples.append(cx)


def _requires_exact_finite(abstraction) -> None:
    """Preconditions of the built-in players: an exact relation and an abstract system with
    finite dynamics."""
    if not abstraction.relation.precision.exact:
        raise NotImplementedError("approximate relations are not played yet")
    if not has(abstraction.abstract, FiniteDynamics):
        raise TypeError("the abstract system needs finite dynamics (enabled, successors)")


def _start_simulation_concrete(game: Game, X) -> None:
    """Simulation, concrete on the left, condition 1 (initial-state form, Tabuada 2009,
    Def. 4.7): a sampled concrete initial state must be related to an abstract initial
    state."""
    conc, abst = game.abstraction.concrete, game.abstraction.abstract
    if game.states is None:
        X0 = _points(conc.initial, game.rng, game.n)
    else:
        X0 = X if conc.initial is None else [x for x in X if conc.initial.contains(x)]
    a0 = abst.initial
    for x in X0:
        rel = game.related(x)
        if not any(a0.contains(x_a) for x_a in rel):
            game.violate(Counterexample("start", x, rel[0] if rel else None))


def _moves_alternating_abstract(game: Game, x, x_a) -> None:
    """Alternating simulation, abstraction on the left, condition 3 (thesis Def. 11;
    Tabuada 2009, Def. 4.19): the interface's answers to enabled abstract inputs are
    played, and every simulated successor must be related to an abstract successor."""
    r, abst, rng, rep = game.relation, game.abstraction.abstract, game.rng, game.report
    enabled = list(abst.enabled(x_a))
    for u_a in _subset(enabled, game.abstract_inputs, rng):
        answer = r.interface.concrete_inputs(x, x_a, u_a)
        for u_c in _concrete_inputs(answer, game.concrete_inputs, rng):
            for _ in range(game.successors):
                x_next = game.simulator(x, u_c, rng)
                rep.n_moves += 1
                if x_next is None:
                    game.violate(Counterexample("not_enabled", x, x_a, u_a, u_c))
                    break
                x_next = _point(x_next)
                if not game.related_next(x_next, x_a, [u_a]):
                    game.violate(Counterexample("move", x, x_a, u_a, u_c, x_next))


def _moves_simulation_concrete(game: Game, x, x_a) -> None:
    """Simulation, concrete on the left, condition 3 (thesis Def. 10): every simulated
    successor under a sampled concrete input must be related to a successor of ``x_a``
    under some enabled abstract input."""
    conc, abst, rng, rep = (
        game.abstraction.concrete,
        game.abstraction.abstract,
        game.rng,
        game.report,
    )
    enabled = list(abst.enabled(x_a))
    for u_c in _points(conc.input_space, rng, game.concrete_inputs):
        for _ in range(game.successors):
            x_next = game.simulator(x, u_c, rng)
            if x_next is None:
                break  # u_c not enabled at x: nothing to match
            rep.n_moves += 1
            x_next = _point(x_next)
            if not game.related_next(x_next, x_a, enabled):
                game.violate(Counterexample("move", x, x_a, None, u_c, x_next))


def check_relation(
    abstraction: Abstraction,
    simulator: Callable | None = None,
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
      enabled at ``x_c`` (a model of the real system, disturbance included). Not used by the
      kinds for random systems, which compare laws, not single successors;
    - ``n`` concrete states are drawn from ``abstraction.concrete.state_space`` (for the
      start condition of simulation, from its ``initial`` set), unless ``states`` gives
      them;
    - ``abstract_inputs``: how many enabled abstract inputs to play per pair (None: all);
    - ``concrete_inputs``: concrete inputs per abstract input (alternating simulation: the
      centre of the interface's answer, then uniform samples) or per pair (simulation:
      uniform samples of the concrete input space);
    - ``successors``: simulator calls per (pair, input), for nondeterministic simulators; for
      random systems the number of random disturbances per (pair, input), and for a relation
      with a joint law (:class:`~ddma.core.CoupledWitness`) the number of simulated steps per
      (pair, input): take a few thousand.

    The output condition is checked for every kind that has one; the start and move
    conditions are those of the kind's :class:`~ddma.core.relation.relations.Player` for the
    relation's ``left`` (``RelationKind.play``).

    Returns a :class:`FalsificationReport`; ``report.refuted`` is True when a condition
    failed. With ``states`` given, ``abstract_inputs=None``, ``concrete_inputs=1`` and a
    deterministic simulator, the result does not depend on ``rng``.
    """
    r = abstraction.relation
    if r is None:
        raise ValueError("the abstraction states no relation to check")
    player = r.kind_record.play.get(r.left)
    if player is None:
        from .relations import relation_kinds

        played = sorted((k, side) for k, v in relation_kinds().items() for side in v.play)
        raise NotImplementedError(
            f"no falsifier for {r.kind!r} with left={r.left!r} yet; played: {played}"
        )
    if r.witness is None:
        raise ValueError("the relation has no witness to check against")
    if player.needs_simulator and simulator is None:
        raise TypeError(f"the conditions of {r.kind!r} are played with a simulator: give one")
    if player.requires is not None:
        player.requires(abstraction)
    rng = np.random.default_rng() if rng is None else rng
    conc, abst = abstraction.concrete, abstraction.abstract
    game = Game(
        abstraction,
        simulator,
        rng,
        FalsificationReport(r.kind, r.left),
        states=states,
        n=n,
        abstract_inputs=abstract_inputs,
        concrete_inputs=concrete_inputs,
        successors=successors,
        max_counterexamples=max_counterexamples,
    )
    if not game.functional and not hasattr(r.witness, "sample_related"):
        if not has(abst.state_space, Enumerable):
            raise TypeError("a non-functional witness needs an enumerable abstract space")
        game.abstract_states = list(abst.state_space.elements())
    rep = game.report

    X = np.asarray(states, dtype=float) if states is not None else None
    if X is None:
        X = _points(conc.state_space, rng, n)
    if player.start is not None:
        player.start(game, X)

    out_match = r.output_match
    for x in X:
        rel = game.related(x)
        if not rel:
            rep.skipped += 1
            continue
        x_a = rel[0] if game.functional else rel[int(rng.integers(len(rel)))]
        rep.n_pairs += 1
        if out_match is not None and not out_match.matches(
            conc.output(x), abst.output(x_a), r.precision
        ):
            game.violate(Counterexample("output", x, x_a))
        player.moves(game, x, x_a)
    return rep
