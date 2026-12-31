"""Temporal-logic goals for a system with random noise, through a finite random model of it.

:func:`automaton_bounds` solves the goal on the finite model of an abstraction
(:func:`ddma.synthesis.stochastic.automaton_probability`, R-0103) and carries the bounds over to the
concrete system (R-0096, item 10; with input vectors R-0288). That works without a time limit only
when nothing is lost per step: for a ``probabilistic_alternating_simulation`` such as
:func:`ddma.core.interval_abstraction` builds, or a ``stochastic_simulation`` with
:math:`\\delta = 0`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.capability import has
from ..core.controller.refinement import _pick_point
from ..core.finite_model.random_abstraction import (
    APPROXIMATE,
    KIND,
    FiniteStochasticDynamics,
    FiniteStochasticModel,
    _abstract_input,
    _abstract_states,
    _ask_probability,
    _covers_inputs,
    _masks,
)
from ..core.goal.automata import Automaton
from ..core.goal.labels import CellLabels
from ..core.guarantee.abstractions import Abstraction
from ..core.guarantee.guarantees import Citation, Guarantee, ValueBounds
from ..core.relation.relations import Distance, _single_valued
from .stochastic import AutomatonProbability, automaton_probability

__all__ = ["AutomatonBounds", "AutomatonPolicy", "automaton_bounds"]


@dataclass(frozen=True, eq=False)
class AutomatonPolicy:
    """The controller for the concrete system. Its memory is a state of the automaton
    ``result.automaton``; it starts in 0 and is passed in and out, so one object serves any number
    of runs. ``sets``: the sets behind the propositions."""

    result: AutomatonProbability
    abstraction: Abstraction
    sets: dict
    guarantee: Guarantee

    def propositions(self, x) -> set:
        """The propositions that are true at the concrete state ``x``."""
        concrete, relation = self.abstraction.concrete, self.abstraction.relation
        q = _abstract_states(relation.witness, x)
        # the sets are sets of outputs when outputs are compared by a distance, as in _masks
        y = concrete.output(x) if isinstance(relation.output_match, Distance) else np.ravel(x)
        return {
            a
            for a, A in self.sets.items()
            if (q >= 0 and A[q] if isinstance(A, np.ndarray) else np.all(A.contains(y)))
        }

    def choose(self, x, memory: int, pick: str = "center", rng=None) -> tuple:
        """``(u, next memory)`` at the state ``x``; ``(None, memory)`` when nothing can be
        guaranteed from here, or when the letter at ``x`` violates the goal (a set can cut
        through the cell of ``x``)."""
        r = self.abstraction.relation
        q = _abstract_states(r.witness, x)
        p = None if q < 0 else _abstract_input(self.result.policy[:, memory], 0, q)
        if p is None:
            return None, memory
        try:
            after = self.result.next_memory(memory, self.propositions(x), p)
        except RuntimeError:
            return None, memory
        return np.atleast_1d(_pick_point(r.interface.concrete_inputs(x, q, p), pick, rng)), after

    def closed_loop(self, x0, rng, steps: int, disturbance=None, pick: str = "center") -> tuple:
        """One simulated run ``(states, memories, inputs)`` of at most ``steps`` steps."""
        xs, memory, us = [np.asarray(x0, float).ravel()], [0], []
        for t in range(steps):
            u, s = self.choose(xs[-1], memory[-1], pick, rng)
            if u is None:
                break
            w = None if disturbance is None else disturbance(t, xs[-1], u)
            xs.append(np.ravel(self.abstraction.concrete.sample_step(rng, xs[-1], u, w)))
            memory.append(s)
            us.append(u)
        return np.array(xs), np.array(memory), np.array(us)


@dataclass(frozen=True, eq=False)
class AutomatonBounds:
    """What :func:`automaton_bounds` returns, per abstract state (for a grid the last one is the
    outside).

    - ``lower``: from every state of the cell, ``controller`` meets the goal with at least this
      probability, whatever the disturbance does;
    - ``upper``: no controller of the class named in ``guarantee.claim.conditions`` meets it with a
      larger probability, for any disturbance;
    - ``model``: the bounds of the finite model. Its ``limit`` is about the model only: the
      concrete system may allow more, because its disturbance may do less than the adversary."""

    lower: np.ndarray
    upper: np.ndarray
    controller: AutomatonPolicy
    guarantee: Guarantee
    model: AutomatonProbability

    def at(self, x) -> tuple:
        """``(lower, upper)`` at the state ``x`` (or at each row of ``x``); (0, 1) when no
        abstract state is related to it."""
        q = np.asarray(_abstract_states(self.controller.abstraction.relation.witness, x))
        known = q >= 0
        return np.where(known, self.lower[q], 0.0)[()], np.where(known, self.upper[q], 1.0)[()]


def _state_labels(abstraction, sets: Mapping) -> CellLabels:
    """The propositions ``sets`` per abstract state; open where a cell lies only partly in a set."""
    n = abstraction.abstract.stochastic_model().n_states
    inside = np.zeros((n, len(sets)), bool)
    outside = inside.copy()
    for i, A in enumerate(sets.values()):
        inside[:, i], meeting = _masks(abstraction, A)
        outside[:, i] = ~meeting
    return CellLabels(tuple(sets), inside, outside)


def automaton_bounds(
    abstraction: Abstraction, automaton: Automaton, sets: Mapping, *, specification: str = "",
    solve=automaton_probability,
) -> AutomatonBounds:  # fmt: skip
    """Bounds on the probability that the run of the concrete system of ``abstraction`` is
    accepted by the deterministic ``automaton``, without a time limit, and the controller that
    reaches the lower one.

    ``sets`` maps each proposition to a set of concrete states (outputs, when the relation compares
    outputs by a distance), or to a mask over the abstract states that says exactly which ones
    belong to it. The word of a run says at each step which sets the concrete state is in. A cell
    that lies only partly in a set leaves the proposition open: the lower bound holds whichever
    way it turns out.

    The relation must have one abstract state per concrete state and no error per step; a
    ``stochastic_simulation`` with :math:`\\delta > 0` is refused.

    ``solve(model, automaton, labels)`` bounds the probability on the finite model; the other
    choice is :func:`ddma.synthesis.finite_traces.prefix_probability`, for goals that are reached
    after finitely many steps (numbered inputs only).

    A model with input vectors (:func:`ddma.core.vector_input_abstraction`) gives a controller that
    holds one vector per cell and memory state, and an upper bound for every input of the box
    (R-0288)."""
    r = abstraction.relation
    if r is None or r.kind not in (KIND, APPROXIMATE):
        raise ValueError(f"automaton_bounds needs a {KIND} or a {APPROXIMATE} relation")
    _ask_probability(automaton, abstraction)
    if not _single_valued(r.witness):
        raise NotImplementedError("the controller needs one abstract state per concrete state")
    if not has(abstraction.abstract, FiniteStochasticModel):
        raise ValueError("needs a finite random model as the abstract system")
    finite = abstraction.abstract.stochastic_model()
    result = solve(finite, automaton, _state_labels(abstraction, sets))
    conditions = "upper bound: for " + (
        "every controller"
        if _covers_inputs(abstraction)
        else "controllers whose input at each step answers an abstract input enabled in the cell"
    )
    if not np.all(finite.can_act):
        conditions += "; a run that reaches a state without an enabled abstract input has failed"
    guarantee = Guarantee(
        ValueBounds(specification or "automaton goal", None, conditions),
        sources=(Citation("badings2025probabilistic", "Def. 7 (the relation)"),)
        if r.kind == KIND
        else (Citation("haesaert2017verification", "Def. 9 (the relation)"),),
        depends_on=abstraction.guarantees,
        results=("R-0096", "R-0103")
        if has(abstraction.abstract, FiniteStochasticDynamics)
        else ("R-0096", "R-0103", "R-0269", "R-0288"),
        note="bounds elementary, proved in R-0096, item 10; the controller sees the exact state; "
        "noise independent over time; not rounded outward",
    )
    controller = AutomatonPolicy(result, abstraction, dict(sets), guarantee)
    return AutomatonBounds(result.lower, result.upper, controller, guarantee, result)
