"""Goals that are owed only while others keep a promise: ``always and (promises imply goal)``.

:func:`goal_given_promises` joins deterministic automata into one deterministic automaton. Its runs
follow all of them at once, and its acceptance condition says: the part that is always owed holds,
and one of the promises is broken or the goal holds [elementary: the product of deterministic
automata has one run per word, so the conditions of the parts can be combined freely; for the
condition on infinitely many visits `babiak2015hanoi`]. "Implies" alone would reward a controller
that makes the others break their promises; :mod:`ddma.synthesis.players` checks whether they can
always keep them.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass

from .automata import Acceptance, Automaton, Edge
from .ltl import Formula

__all__ = ["PromisedGoal", "goal_given_promises"]

_TRUE, _FALSE = Acceptance("t"), Acceptance("f")


def _join(op: str, parts) -> Acceptance:
    """``and`` / ``or`` of conditions without needless ``t`` and ``f``."""
    unit, zero = (_TRUE, _FALSE) if op == "and" else (_FALSE, _TRUE)
    out = unit
    for a in parts:
        if zero in (a, out):
            return zero
        out = a if out == unit else out if a == unit else Acceptance(op, (out, a))
    return out


def _satisfiable(guard: Formula) -> bool:
    names = sorted(guard.atoms())
    return any(
        guard.evaluate({a for a, b in zip(names, bits) if b})
        for bits in itertools.product((False, True), repeat=len(names))
    )


@dataclass(frozen=True)
class PromisedGoal:
    """``automaton``: the joined goal. ``promises``: per promise, the condition on the automaton's
    acceptance sets that says that this promise is kept; ``goal``: the one that says that the
    goal is met."""

    automaton: Automaton
    promises: tuple
    goal: Acceptance


def _check(A, what):
    if not isinstance(A, Automaton):
        raise TypeError(f"{what} must be an Automaton (ddma.core.read_hoa)")
    if len(A.initial) != 1 or not A.is_deterministic():
        raise ValueError(f"{what} must be deterministic with exactly one initial state")


def goal_given_promises(
    promises: Sequence[Automaton], goal: Automaton, always: Automaton | None = None
) -> PromisedGoal:
    """The goal "``always`` holds, and if all ``promises`` are kept, ``goal`` holds".

    All arguments are deterministic automata. A word without a run in ``promises[i]`` breaks this
    promise, one without a run in ``goal`` misses the goal, and one without a run in ``always``
    is lost at once (no edge)."""
    promises = tuple(promises)
    if not promises:
        raise ValueError("give at least one promise")
    for A in promises:
        _check(A, "a promise")
    _check(goal, "the goal")
    if always is not None:
        _check(always, "the part that is always owed")
    parts = [*promises, goal] + ([] if always is None else [always])
    n_lax = len(promises) + 1  # these go to a sink (-1) where they have no edge
    aps = tuple(dict.fromkeys(a for A in parts for a in A.aps))
    # colours of the parts side by side; a sink gets a colour of its own where a run without
    # colours would be accepted
    conditions, shift, sink, n_sets = [], [], [], 0
    for i, A in enumerate(parts):
        acc = A.acceptance.shifted(n_sets)
        shift.append(n_sets)
        n_sets += A.n_sets
        colour = frozenset()
        if i < n_lax and A.acceptance.accepts(()) and not A.is_complete():
            colour = frozenset({n_sets})
            acc = _join("and", (acc, Acceptance("Fin", set=n_sets)))
            n_sets += 1
        conditions.append(acc)
        sink.append(colour)

    def options(i, s):
        """``(guard, next state, colours)`` of part ``i`` in state ``s``."""
        if s < 0:
            return [(None, -1, sink[i])]
        out = [
            (e.guard, e.dst[0], frozenset(c + shift[i] for c in e.acc))
            for e in parts[i].out_edges(s)
        ]
        if i < n_lax:
            none = Formula.true()
            for g, _, _ in out:
                none = Formula.make("and", none, Formula.make("not", g))
            if _satisfiable(none):
                out.append((none, -1, sink[i]))
        return out

    start = tuple(A.initial[0][0] for A in parts)
    number, todo, edges = {start: 0}, [start], []
    for at in todo:
        for choice in itertools.product(*(options(i, s) for i, s in enumerate(at))):
            guard = Formula.true()
            for g, _, _ in choice:
                if g is not None:
                    guard = g if guard.op == "true" else Formula.make("and", guard, g)
            if not _satisfiable(guard):
                continue
            to = tuple(s for _, s, _ in choice)
            if to not in number:
                number[to] = len(number)
                todo.append(to)
            colours = frozenset().union(*(c for _, _, c in choice))
            edges.append(Edge(number[at], guard, (number[to],), colours))
    kept = tuple(conditions[: len(promises)])
    acc = _join("or", [*(a.negation() for a in kept), conditions[len(promises)]])
    if always is not None:
        acc = _join("and", (conditions[-1], acc))
    A = Automaton(len(number), ((0,),), aps, n_sets, acc, tuple(edges), name="promises imply goal")
    return PromisedGoal(A, kept, conditions[len(promises)])
