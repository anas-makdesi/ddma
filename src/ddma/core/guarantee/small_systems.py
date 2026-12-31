"""A small system for one with infinitely many states, with a proven error.

**Example** (:class:`~ddma.core.HeatedRod`). A rod has a temperature at every point. Its profile is
a sum of patterns. In one period the slowest pattern keeps 78 % of its size, the next one 11 %, the
one after that 0.2 %. So one number is kept for the slowest pattern, and the fast ones are replaced
by what the last two inputs make of them:

.. math:: y \\approx a + h_1 u_{-1} + h_2 u_{-2} .

What is ignored is what is left of the fast patterns from two periods ago, here at most 0.075
degrees. The result is a :class:`~ddma.core.LinearSystem` with three states, and a relation of
precision 0.075 between it and the rod. Grids, plans and certificates of ddma then work on the
small system.

**Parts**

- :func:`small_system` asks a rule for the small system. Every kind of equation has a default rule
  (:func:`register_small_system_rule`), and another one can be given.
- A rule (:class:`SmallSystemRule`) is any object with ``reduce(equation)`` that returns a
  :class:`SmallSystem`. :class:`SlowPatterns` is the rule of the example. It reads only the
  :class:`~ddma.core.PatternExpansion` of the equation, so it serves every equation that has one.
  :class:`LastInputs` is the rule for equations that only delay, such as the flow through a pipe
  (:class:`~ddma.core.PipeFlow`).
- :class:`SmallSystem` holds the system, its error at every output, and what proves it.
  :meth:`SmallSystem.as_abstraction` is the relation that :func:`~ddma.core.compose` joins with the
  next step.

**Why the relation holds** (R-0263, elementary). Two states with the same slow patterns and the same
last :math:`N` inputs differ only by what is left of their fast patterns from :math:`N` periods ago,
and each of these has shrunk :math:`N` times.

**With an unknown disturbance** (R-0388, elementary; a heater that is wrong by up to
:math:`\\delta`). What it does to the slow patterns becomes a disturbance of the small system. What
it does through the fast patterns, in all periods together, is added to the error. A run of the rod
is then no longer determined by its inputs, so the relation is an *alternating* simulation
([tabuada2009verification], Def. 9.6): for every input, whatever the heater does, some disturbance
of the small system keeps the two together.

**Sources.** Splitting into slow and fast patterns is standard for the control of such equations
([dubljevic2004predictive]). The last inputs as states of a finite model are known for systems that
forget their start ([zamani2015switched], Thm. 5.5; :mod:`ddma.methods.input_sequences`; for
equations with infinitely many states A. Girard, CDC 2014, doi 10.1109/cdc.2014.7039483, of which
only the abstract was read). The two together, with this error,
were not found in the literature.

**Limits.** The equation, its constants and the period must be true, and disturbances must be those
the equation describes. The guarantee speaks of the sampling instants, and of runs whose last
:math:`N` inputs are known: a run from an unknown profile has to be driven for :math:`N` periods
first. Rounding errors are not bounded. Python only.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..geometry.products import ProductSet
from ..geometry.sets import Box
from ..relation.relations import Distance, Precision, Relation, SameInput
from ..system.heat import HeatedRod
from ..system.pipe import PipeFlow
from ..system.statespace import LinearSystem
from .abstractions import Abstraction, Method
from .guarantees import Assumption, Citation, ErrorBound, Guarantee, RelationHolds

__all__ = [
    "LastInputs",
    "SlowPatterns",
    "SmallStarts",
    "SmallSystem",
    "SmallSystemRule",
    "register_small_system_rule",
    "small_system",
    "small_system_rules",
]

SOURCES = (
    Citation("dubljevic2004predictive", "slow and fast patterns of a parabolic equation"),
    Citation("zamani2015switched", "Thm. 5.5 (the last inputs as states)"),
)


@runtime_checkable
class SmallSystemRule(Protocol):
    """A way to find a small system and its error. ``name`` appears in the records."""

    name: str

    def reduce(self, equation) -> SmallSystem:
        """The small system of ``equation``."""
        ...


@dataclass(frozen=True, eq=False)
class SmallStarts:
    """First states :math:`(a, u_{-1}, \\dots, u_{-N})` of a small system: some slow patterns
    :math:`|a_k| \\le s_k` followed by :math:`N` inputs, that is

    .. math:: \\Big|a - \\sum_{j=1}^{N} F^{j-1} B u_{-j}\\Big| \\le F^N s , \\qquad u_{-j} \\in U,

    with :math:`F` the factors ``decay`` and :math:`B` the matrix ``gain`` of the slow part.
    ``push`` :math:`q`: with an unknown disturbance the right side is :math:`F^N s + q`. For two or
    more slow patterns this set is then a little too large: one disturbance moves all of them, so
    not every combination exists; the first states of the relation are those that belong to a real
    one."""

    decay: np.ndarray
    gain: np.ndarray
    size: np.ndarray
    inputs: Any
    memory: int
    push: np.ndarray | None = None

    @property
    def _room(self):
        """:math:`F^N s + q`."""
        old = self.decay**self.memory * self.size
        return old if self.push is None else old + self.push

    @property
    def dim(self) -> int:
        """The number of states."""
        return int(self.decay.size + self.memory * self.gain.shape[1])

    def _made(self, past):
        """What the inputs (N, m), newest first, have made of the slow patterns."""
        powers = self.decay[None, :] ** np.arange(self.memory)[:, None]
        return (powers * (past @ self.gain.T)).sum(axis=0)

    def contains(self, x, tol: float = 1e-12):
        """Whether each row of ``x`` is such a state; ``tol``: allowance for rounding, relative to
        the size of the patterns."""
        X = np.atleast_2d(np.asarray(x, float))
        if X.shape[1] != self.dim:
            raise ValueError(f"states have {self.dim} coordinates, got {X.shape[1]}")
        n, m, out = self.decay.size, self.gain.shape[1], []
        for row in X:
            past = row[n:].reshape(self.memory, m)
            left = np.abs(row[:n] - self._made(past)) - self._room
            ok = all(bool(np.all(self.inputs.contains(u))) for u in past)
            out.append(ok and bool(np.all(left <= tol * self.size)))
        return out[0] if np.ndim(x) <= 1 else np.array(out)

    def sample(self, rng, n: int) -> np.ndarray:
        """``n`` such states, from random patterns and inputs."""
        k, m = self.decay.size, self.gain.shape[1]
        first = rng.uniform(-1, 1, (int(n), k)) * self._room
        past = np.asarray(self.inputs.sample(rng, int(n) * self.memory), float)
        past = past.reshape(int(n), self.memory, m)
        made = np.array([self._made(p) for p in past]).reshape(int(n), k)
        return np.hstack([first + made, past.reshape(int(n), -1)])

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "small_starts",
            "decay": self.decay.tolist(),
            "gain": self.gain.tolist(),
            "size": self.size.tolist(),
            "inputs": self.inputs.to_dict(),
            "memory": int(self.memory),
            **({} if self.push is None else {"push": self.push.tolist()}),
        }


@dataclass(frozen=True, eq=False)
class SmallSystem:
    """A small linear system that stands for an equation, with its error.

    - ``equation``: the system it stands for, as the relation needs it (for
      :class:`SlowPatterns`: with as many periods before the first state as inputs are
      remembered);
    - ``system``: the :class:`~ddma.core.LinearSystem`. Its first ``patterns`` states are the slow
      patterns, the others the last ``memory`` inputs, newest first;
    - ``errors`` (p,): per output, how far the two are apart at most, under the same inputs, from
      related first states;
    - ``assumptions``, ``sources``, ``results``, ``note``: what the error rests on.
    """

    equation: Any
    system: LinearSystem
    patterns: int
    memory: int
    errors: np.ndarray
    rule: Any
    assumptions: tuple = ()
    sources: tuple = ()
    results: tuple = ()
    note: str = ""

    @property
    def error(self) -> float:
        """The largest error over the outputs: the precision of the relation."""
        return float(np.max(self.errors))

    def state(self, x) -> np.ndarray:
        """The state of the small system that belongs to a state of the equation."""
        return self.equation.pattern_state(x, self.patterns, self.memory)

    def outputs_at(self, points) -> tuple:
        """``(C, errors)``: the outputs of the small system for other ``points`` of the equation,
        and how far the true values are from them at most. The rule must offer ``outputs``."""
        if not callable(getattr(self.rule, "outputs", None)):
            raise TypeError(f"the rule {self.rule.name!r} can't give outputs at other points")
        there = self.equation.seen_at(points)
        return self.rule.outputs(there, self.patterns, self.memory)

    def as_abstraction(self) -> Abstraction:
        """The :class:`~ddma.core.Abstraction` from the equation to the small system, with the
        same input on both sides and precision :attr:`error` in the largest distance over the
        outputs: an approximate bisimulation, or, when the equation has a disturbance, an
        approximate alternating simulation of the small system by the equation."""
        disturbed = getattr(self.equation, "disturbance", None) is not None
        relation = Relation(
            "alternating_simulation" if disturbed else "simulation",
            left="abstract" if disturbed else "concrete",
            output_match=Distance(),
            precision=Precision(self.error),
            witness=None,
            interface=SameInput(),
            two_sided=not disturbed,
        )
        shared = {
            "assumptions": tuple(self.assumptions),
            "sources": tuple(self.sources),
            "results": tuple(self.results),
            "note": self.note,
        }
        bound = ErrorBound(
            metric="|y_i - y_small,i| at the sampling instants, per output", value=self.errors
        )
        method = Method(
            f"ddma.core.small_system ({self.rule.name})",
            tuple(self.sources),
            {"patterns": self.patterns, "memory": self.memory},
        )
        return Abstraction(
            self.equation,
            self.system,
            relation,
            (Guarantee(RelationHolds(relation), **shared), Guarantee(bound, **shared)),
            method,
        )


@dataclass(frozen=True)
class SlowPatterns:
    """Keep the slowest ``patterns`` patterns as numbers and replace all others by what the last
    ``memory`` inputs make of them (R-0263).

    With the :class:`~ddma.core.PatternExpansion` of the equation and :math:`n` = ``patterns``,
    :math:`N` = ``memory``:

    .. math:: a^+ = F a + B u, \\qquad y = V_{<n}\\, a + \\sum_{j=1}^{N} h_j u_{-j}, \\qquad
              h_j = \\sum_{k \\ge n} V_{\\cdot k} (1 - f_k) f_k^{j-1} g_k ,

    and the error at output :math:`i` is
    :math:`\\varepsilon_i = \\sum_{k \\ge n} |V_{ik}|\\, s_k f_k^N`. For the rod, seen at its
    insulated end, :math:`\\varepsilon = \\tfrac4\\pi d \\sum_{k \\ge n} f_k^N`. The sums are cut
    after the listed patterns, and what is cut is added to the error.

    An equation with an unknown disturbance (``push`` of its expansion, R-0388) gives
    :math:`a^+ = F a + B u + w` with :math:`|w_k| \\le (1 - f_k) q_k`, and ``pushed(n)`` is added to
    the error. For the rod with a heater error :math:`\\delta`, seen at its insulated end with
    :math:`n = 1`, that is :math:`(4 / \\pi - 1)\\, \\delta`.

    Give ``memory``, or ``precision``: then the shortest memory is taken with which the error is at
    most ``precision``. ``patterns = 0`` keeps the last inputs only."""

    patterns: int = 1
    memory: int | None = None
    precision: float | None = None
    max_memory: int = 1000
    name: str = "slow patterns and last inputs"

    def __post_init__(self):
        if (self.memory is None) == (self.precision is None):
            raise ValueError("give either memory (a number of inputs) or precision (an error)")
        if int(self.patterns) != self.patterns or self.patterns < 0:
            raise ValueError("patterns must be a number of patterns, at least 0")
        if self.memory is not None and (int(self.memory) != self.memory or self.memory < 1):
            raise ValueError("memory must be at least 1: without inputs the error has no bound")
        if self.precision is not None and not self.precision > 0:
            raise ValueError("precision must be positive")

    def _find_memory(self, E) -> int:
        """The shortest memory for ``precision``; the error falls with every further input, up to
        the part that comes from cutting the sums and the part of a disturbance, which no memory
        changes."""
        n, pushed = int(self.patterns), 0.0
        if E.pushed is not None:  # costly, so found once
            pushed = np.asarray(E.pushed(n), float)
            if np.max(pushed) > self.precision:
                raise ValueError(
                    f"the disturbance alone adds {np.max(pushed):.3g} to the error with {n} "
                    f"patterns, more than {self.precision:g}: no memory changes that. Allow a "
                    "larger error, or try another number of patterns"
                )
        for N in range(1, self.max_memory + 1):
            if np.max(_errors(E, n, N, pushed)) <= self.precision:
                return N
        raise ValueError(
            f"with {n} patterns no memory up to {self.max_memory} inputs gives an "
            f"error of {self.precision:g}: allow a larger error, or keep more patterns"
        )

    def reduce(self, equation) -> SmallSystem:
        """The small system of an equation that offers ``patterns(at_least)``,
        ``warmed_up(steps)`` and ``pattern_state(x, patterns, memory)``, as
        :class:`~ddma.core.HeatedRod` does."""
        n = int(self.patterns)
        E = equation.patterns(n + 1)
        N = self._find_memory(E) if self.memory is None else int(self.memory)
        f, m = E.decay, E.gain.shape[1]
        B_slow = (1 - f[:n, None]) * E.steady[:n]
        A, B = _remember(np.diag(f[:n]), B_slow, N)
        C, errors = _rows(E, n, N)
        U = equation.input_space
        size = E.size[:n]
        most = size if E.push is None else size + E.push[:n]
        slow = (Box(-most, most),) if n else ()
        moved = {}
        if E.push is not None and n:
            w = (1 - f[:n]) * E.push[:n]
            moved = {"E": np.eye(n + N * m, n), "disturbance": Box(-w, w)}
        system = LinearSystem(
            A,
            B,
            state_space=ProductSet((*slow, *(U,) * N)),
            input_space=U,
            C=C,
            output_space=equation.output_space,
            initial=SmallStarts(f[:n], B_slow, size, U, N, None if E.push is None else E.push[:n]),
            time=equation.time,
            name=f"{equation.name}: {n} slow patterns, last {N} inputs",
            **moved,
        )
        return SmallSystem(
            equation.warmed_up(N),
            system,
            n,
            N,
            errors,
            self,
            assumptions=(
                Assumption(
                    "equation",
                    "the equation, its constants and the period are exact, "
                    + (
                        "there is no disturbance, "
                        if E.push is None
                        else "the disturbance stays in its limits, "
                    )
                    + "and the start lies in the stated range",
                ),
                Assumption(
                    "known_inputs",
                    f"the last {N} inputs before the first state are known",
                    parameters={"memory": N},
                ),
                Assumption(
                    "floating_point",
                    "the factors and sums are computed in floating point; rounding errors are "
                    "not bounded",
                    certified=False,
                ),
            ),
            sources=SOURCES,
            results=("R-0263",) if E.push is None else ("R-0263", "R-0388"),
            note="same slow patterns and same last inputs: only what is left of older fast "
            "patterns differs (R-0263, elementary)"
            + (
                ""
                if E.push is None
                else ", and what the disturbance adds to the fast ones (R-0388); first states of "
                "the small system are those that belong to a state of the equation"
            ),
        )

    def outputs(self, equation, patterns: int, memory: int) -> tuple:
        """``(C, errors)`` for the outputs of ``equation`` (:meth:`SmallSystem.outputs_at`)."""
        return _rows(equation.patterns(patterns + 1), patterns, memory)


@dataclass(frozen=True)
class LastInputs:
    """Keep the last inputs and nothing else, for an equation that only delays its input: the rule
    of :class:`~ddma.core.PipeFlow` (R-0391, elementary). It reads ``equation.delays``: output
    :math:`i` shows the input from :math:`N_i` periods ago. With :math:`N` = ``memory``, by default
    the largest :math:`N_i`,

    .. math:: v_1^+ = u, \\qquad v_{j+1}^+ = v_j \\ (j < N), \\qquad y_i = v_{N_i} ,

    and the error is 0. With more memory, points farther away can be looked at later
    (:meth:`SmallSystem.outputs_at`)."""

    memory: int | None = None
    name: str = "last inputs"

    def __post_init__(self):
        if self.memory is not None and (int(self.memory) != self.memory or self.memory < 1):
            raise ValueError("memory must be a number of inputs, at least 1")

    def reduce(self, equation) -> SmallSystem:
        """The small system of an equation with one input that offers ``delays``,
        ``warmed_up(steps)`` and ``pattern_state(x, patterns, memory)``, as
        :class:`~ddma.core.PipeFlow` does."""
        N = max(equation.delays) if self.memory is None else int(self.memory)
        C, errors = self.outputs(equation, 0, N)
        A, B = _remember(np.zeros((0, 0)), np.zeros((0, 1)), N)
        U = equation.input_space
        system = LinearSystem(
            A,
            B,
            state_space=ProductSet((U,) * N),
            input_space=U,
            C=C,
            output_space=equation.output_space,
            time=equation.time,
            name=f"{equation.name}: last {N} inputs",
        )
        return SmallSystem(
            equation.warmed_up(N),
            system,
            0,
            N,
            errors,
            self,
            assumptions=(
                Assumption(
                    "equation",
                    "the equation, its constants and the period are exact, and there is no "
                    "disturbance; a travel time within a relative 1e-12 of a whole number of "
                    "periods is that number",
                ),
                Assumption(
                    "known_inputs",
                    f"the last {N} inputs before the first state are known",
                    parameters={"memory": N},
                ),
            ),
            sources=(
                Citation("karafyllis2014relation", "transport equations and delays"),
                Citation("zamani2018symbolic", "Sec. 4 (inputs on their way as states)"),
            ),
            results=("R-0391",),
            note="every output is one of the last inputs (R-0391, elementary); holds at the "
            "sampling instants",
        )

    def outputs(self, equation, patterns: int, memory: int) -> tuple:
        """``(C, errors)`` for the outputs of ``equation`` (:meth:`SmallSystem.outputs_at`)."""
        far = max(equation.delays)
        if far > memory:
            raise ValueError(
                f"a point shows the input from {far} periods ago, and only {memory} are "
                f"remembered: take memory={far}"
            )
        C = np.zeros((len(equation.delays), memory))
        C[np.arange(len(C)), np.array(equation.delays) - 1] = 1.0
        return C, np.zeros(len(C))


def _remember(F, G, N: int) -> tuple:
    """``(A, B)`` of :math:`a^+ = F a + G u` together with the last ``N`` inputs, newest first."""
    n, m = G.shape
    A = np.zeros((n + N * m, n + N * m))
    A[:n, :n] = F
    A[n + m :, n:-m] = np.eye((N - 1) * m)  # every input moves one place back
    return A, np.vstack([G, np.eye(m), np.zeros(((N - 1) * m, m))])


def _rows(E, n: int, N: int) -> tuple:
    """Output matrix of the small system, and the error per output."""
    return np.hstack([E.values[:, :n], *_responses(E, n, N)]), _errors(E, n, N)


def _responses(E, n: int, N: int) -> list:
    """:math:`h_1, \\dots, h_N` (p, m) from the listed patterns. In :math:`h_1` the part without a
    factor :math:`f_k` is the whole steady output minus the slow patterns, not a cut series."""
    f, g, V = E.decay[n:], E.steady[n:], E.values[:, n:]
    out = [E.gain - E.values[:, :n] @ E.steady[:n] - (V * f) @ g]
    for j in range(2, N + 1):
        out.append((V * ((1 - f) * f ** (j - 1))) @ g)
    return out


def _errors(E, n: int, N: int, pushed=None) -> np.ndarray:
    """Per output: the patterns that are left after N periods, those that are not listed, and what
    is cut from :math:`h_1, \\dots, h_N`; then what a disturbance adds through the patterns from
    ``n`` on (``pushed``, when it is known already); last, room for the rounding errors of the
    outputs, 1e-13 of the largest pattern, so that a tiny error is not exceeded by them."""
    left = np.abs(E.values[:, n:]) @ (E.size[n:] * E.decay[n:] ** N)
    old = left + E.rest(N) + sum(E.rest(max(j - 1, 1)) for j in range(1, N + 1))
    if pushed is None:
        pushed = 0.0 if E.pushed is None else np.asarray(E.pushed(n), float)
    largest = np.max(E.size) + (0.0 if E.push is None else np.max(E.push))
    return old + pushed + 1e-13 * largest


_RULES: dict[type, Callable] = {}


def register_small_system_rule(equation: type, rule: Callable, *, replace: bool = False) -> None:
    """Make ``rule(**options)`` the default rule for equations of this class. ``rule`` is a class
    or function that returns a :class:`SmallSystemRule`."""
    if equation in _RULES and not replace:
        raise ValueError(f"{equation.__name__} already has a default rule (replace=True)")
    _RULES[equation] = rule


def small_system_rules() -> dict:
    """The default rules by class of equation."""
    return dict(_RULES)


register_small_system_rule(HeatedRod, SlowPatterns)
register_small_system_rule(PipeFlow, LastInputs)


def small_system(equation, rule: SmallSystemRule | None = None, **options) -> SmallSystem:
    """The small system of an equation, with its proven error (module docstring).

    ``rule``: a :class:`SmallSystemRule`; without one, the default rule of the class of
    ``equation`` with ``options``. For a :class:`~ddma.core.HeatedRod` this is
    :class:`SlowPatterns`: ``small_system(rod, memory=2)`` keeps one pattern and two inputs,
    ``small_system(rod, precision=0.1)`` as many inputs as an error of 0.1 degrees needs. For a
    :class:`~ddma.core.PipeFlow` it is :class:`LastInputs`, which needs no options."""
    if rule is None:
        make = next((_RULES[c] for c in type(equation).__mro__ if c in _RULES), None)
        if make is None:
            known = ", ".join(sorted(c.__name__ for c in _RULES))
            raise TypeError(
                f"no default rule for {type(equation).__name__} (there is one for {known}): give "
                "a rule, or register one with register_small_system_rule"
            )
        rule = make(**options)
    elif options:
        raise ValueError("give either a rule or options of the default rule")
    out = rule.reduce(equation)
    if not (math.isfinite(out.error) and out.error >= 0):
        raise ValueError("the rule gave no finite error")
    return out
