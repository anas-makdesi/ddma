"""Controller refinement through a relation (roadmap M1.1b).

:func:`refine` turns a controller for the abstract system of an
:class:`~ddma.core.Abstraction` into one for its concrete system. How it does that is fixed
by the relation, not by the controller class (core interface spec, 6 Dec 2026, "Controller
refinement"):

- with a functional witness :math:`q` the refined controller is **static**: at
  :math:`x_c` it reads :math:`x_a = q(x_c)`, takes an allowed abstract input :math:`u_a` and
  applies an input the interface returns for it. This is what :class:`ddma.Controller` does
  today;
- otherwise it is **dynamic**: it carries an abstract state and updates it along the run,
  which is the refined controller :math:`S'_{cont} = S_{cont} \\times_{\\mathcal{F}} S_{abs}`
  of Tabuada 2009, Sec. 8.2 (feedback composition, Def. 6.1).

Soundness. The construction rests on Tabuada 2009, Prop. 8.7 (with Prop. 6.3): when
:math:`T_a \\preceq_{AS} T_c` and the abstract controller is feedback composable with
:math:`T_a`, the concrete closed loop is simulated by the abstract closed loop. So
:func:`refine` refuses every relation whose kind and direction do not transfer controllers
(the registry's ``transfers`` for the relation's ``left`` has no ``"control"``). In
particular a lower abstraction (concrete system on the left, Saoud et al. 2026, Thm. 2 and
the text after it) only transfers the negative answer and is refused. Approximate relations
(:math:`\\varepsilon > 0`, Tabuada 2009, Sec. 11.3) and kinds other than alternating
simulation have no refinement rule here yet and raise ``NotImplementedError``.

The static case with a functional witness is an elementary specialisation of the dynamic
one (condition 3 forces the next abstract state to be :math:`q(x_c')`, so it need not be
stored); that argument is **[new, not yet in a cited source]** (core spec review), and the
guarantee of a static refinement is marked ``new_unproven``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .abstractions import Abstraction
from .guarantees import Citation, ClosedLoopSimulated, Guarantee
from .relations import FunctionalWitness, RelationError, functional_image
from .sets import Box

__all__ = ["AbstractController", "RefinedController", "refine", "REFINABLE_KINDS"]

TABUADA = "tabuada2009verification"

#: relation kinds with a refinement rule in this module
REFINABLE_KINDS = ("alternating_simulation",)

_SOURCES = (
    Citation(TABUADA, "Prop. 8.7, Sec. 8.2"),
    Citation(TABUADA, "Def. 6.1, Prop. 6.3"),
)


@runtime_checkable
class AbstractController(Protocol):
    """A memoryless controller for the abstract system: the abstract inputs it allows at an
    abstract state (an empty sequence outside its domain).

    :class:`ddma.Controller` provides it through :meth:`ddma.Controller.allowed_inputs`.
    """

    def allowed_inputs(self, x_a):
        """The allowed abstract inputs at ``x_a`` (a sequence, possibly empty)."""
        ...


def _pick_point(answer, pick: str, rng):
    """One concrete input from an interface answer (a point, a Box, or a sampleable set)."""
    if isinstance(answer, Box):
        if pick == "random":
            return answer.sample(rng, 1)[0]
        return 0.5 * (answer.lo + answer.hi)
    if pick == "random" and hasattr(answer, "sample"):
        return np.asarray(answer.sample(rng, 1))[0]
    return answer


@dataclass(frozen=True, eq=False)
class RefinedController:
    """A controller for the concrete system of ``abstraction``, made by :func:`refine`.

    Memory: a dynamic controller keeps an abstract state; a static one keeps none. The
    methods take the memory explicitly, so one object serves any number of runs:

    - :meth:`start` gives the first memory for a concrete state (None when static);
    - :meth:`choose` gives ``(u_c, u_a)``, a concrete input and the abstract input it
      answers (``(None, None)`` outside the controller's domain);
    - :meth:`update` gives the next memory after the concrete successor is measured.

    ``guarantee`` is :class:`~ddma.core.ClosedLoopSimulated`, depending on the guarantees
    of the abstraction.
    """

    controller: Any
    abstraction: Abstraction
    static: bool
    guarantee: Guarantee

    @property
    def relation(self):
        """The relation the controller is refined through."""
        return self.abstraction.relation

    # ------------------------------------------------------------------ abstract state

    def _related(self, x_c, candidates):
        w = self.relation.witness
        return [x_a for x_a in candidates if w.contains(x_c, x_a)]

    def _choose_state(self, x_c, candidates):
        """A related abstract state, preferring one where the controller allows an input."""
        related = self._related(x_c, candidates)
        for x_a in related:
            if len(self.controller.allowed_inputs(x_a)) > 0:
                return x_a
        return related[0] if related else None

    def abstract_state(self, x_c, memory=None):
        """The abstract state the controller acts on at ``x_c``: :math:`q(x_c)` when static
        (None if ``x_c`` is outside the witness's domain), the memory when dynamic."""
        if not self.static:
            return memory
        return functional_image(self.relation.witness, x_c)

    def start(self, x_c):
        """First memory at the concrete state ``x_c``: None when static; when dynamic, an
        abstract state related to ``x_c`` (one with an allowed input if there is one), or
        None if none is related. Needs an enumerable abstract state space."""
        if self.static:
            return None
        X_a = self.abstraction.abstract.state_space
        if not hasattr(X_a, "elements"):
            raise TypeError("a dynamic refinement needs an enumerable abstract state space")
        return self._choose_state(x_c, X_a.elements())

    # ------------------------------------------------------------------ inputs

    def answers(self, x_c, memory=None) -> list:
        """``[(u_a, answer)]`` for every allowed abstract input at the current abstract
        state; ``answer`` is what the interface returns (a point, or a set every point of
        which answers ``u_a``). Empty outside the domain."""
        x_a = self.abstract_state(x_c, memory)
        if x_a is None:
            return []
        iface = self.relation.interface
        return [
            (u_a, iface.concrete_inputs(x_c, x_a, u_a))
            for u_a in self.controller.allowed_inputs(x_a)
        ]

    def choose(self, x_c, memory=None, pick: str = "center", rng=None):
        """A concrete input and the abstract input it answers, ``(u_c, u_a)``.

        ``pick``: ``"center"`` (first allowed abstract input; the centre of the interface's
        answer when it is a box) or ``"random"`` (a random allowed abstract input and a
        uniform point of its answer). Returns ``(None, None)`` outside the domain.
        """
        options = self.answers(x_c, memory)
        if not options:
            return None, None
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            u_a, answer = options[int(rng.integers(len(options)))]
        elif pick == "center":
            u_a, answer = options[0]
        else:
            raise ValueError("pick must be 'center' or 'random'")
        return _pick_point(answer, pick, rng), u_a

    def __call__(self, x_c, memory=None, pick: str = "center", rng=None):
        """The concrete input of :meth:`choose` (None outside the domain)."""
        return self.choose(x_c, memory, pick, rng)[0]

    def update(self, memory, u_a, x_c_next):
        """Next memory after the concrete successor ``x_c_next`` is measured.

        Static: None. Dynamic: an abstract successor :math:`x_a' \\in \\Delta_a(x_a, u_a)`
        related to ``x_c_next`` (one with an allowed input if there is one). Condition 3 of
        alternating simulation guarantees one exists; if none does, the relation does not
        hold at this pair and :class:`~ddma.core.RelationError` is raised.
        """
        if self.static:
            return None
        succ = self.abstraction.abstract.successors(memory, u_a)
        x_a = self._choose_state(x_c_next, list(succ))
        if x_a is None:
            raise RelationError(
                "no abstract successor is related to the measured concrete state: the "
                "relation does not hold here (a counterexample to condition 3)"
            )
        return x_a

    def closed_loop(
        self, x0, simulator: Callable, steps: int, pick: str = "center", rng=None
    ) -> tuple:
        """Run the concrete closed loop from ``x0`` for at most ``steps`` steps.

        ``simulator(x_c, u_c, rng)`` returns one concrete successor (the user's model of the
        real system, disturbance included). Stops early when the controller has no input.
        Returns ``(states, inputs)`` as arrays (``len(states) == len(inputs) + 1``).
        """
        rng = np.random.default_rng() if rng is None else rng
        x = np.asarray(x0, dtype=float)
        xs, us = [x], []
        memory = self.start(x)
        if not self.static and memory is None:
            return np.array(xs), np.array(us)
        for _ in range(int(steps)):
            u, u_a = self.choose(x, memory, pick, rng)
            if u is None:
                break
            x_next = np.asarray(simulator(x, u, rng), dtype=float)
            memory = self.update(memory, u_a, x_next)
            xs.append(x_next)
            us.append(np.asarray(u, dtype=float))
            x = x_next
        return np.array(xs), np.array(us)


def _as_abstract_controller(controller):
    if isinstance(controller, AbstractController):
        return controller
    raise TypeError("the controller must provide allowed_inputs(x_a) (AbstractController)")


def refine(controller, abstraction: Abstraction) -> RefinedController:
    """Refine a controller for ``abstraction.abstract`` to one for ``abstraction.concrete``.

    Raises ``ValueError`` when the abstraction has no relation or the relation, for its
    value of ``left``, does not transfer controllers (e.g. a lower abstraction, which only
    transfers the negative answer); ``NotImplementedError`` for kinds other than
    alternating simulation and for approximate relations, whose refinement rules are not
    implemented; ``ValueError`` when the relation has no witness or no interface.

    The result is static when the witness is functional and dynamic otherwise (module
    docstring). Its ``guarantee`` claims :class:`~ddma.core.ClosedLoopSimulated` (Tabuada
    2009, Prop. 8.7, Prop. 6.3, Sec. 8.2) and depends on the abstraction's guarantees;
    a static refinement is marked ``new_unproven`` (the specialisation is elementary and
    not in a cited source).
    """
    if not isinstance(abstraction, Abstraction):
        raise TypeError("refine needs a ddma.core.Abstraction")
    r = abstraction.relation
    if r is None:
        raise ValueError("the abstraction states no relation, so no controller refines")
    if "control" not in r.transfers:
        raise ValueError(
            f"a {r.kind!r} relation with left={r.left!r} does not transfer controllers "
            f"(it transfers {sorted(r.transfers) or 'nothing'}); a lower abstraction only "
            "transfers the negative answer"
        )
    if r.kind not in REFINABLE_KINDS:
        raise NotImplementedError(f"no refinement rule for {r.kind!r} yet")
    if not r.precision.exact:
        raise NotImplementedError(
            "approximate refinement (Tabuada 2009, Sec. 11.3) is not implemented"
        )
    if r.witness is None or r.interface is None:
        raise ValueError("refinement needs the relation's witness and interface")
    ctrl = _as_abstract_controller(controller)
    static = isinstance(r.witness, FunctionalWitness)
    if not static and not hasattr(abstraction.abstract, "successors"):
        raise TypeError("a dynamic refinement needs abstract successors (finite dynamics)")
    if static:
        g = Guarantee(
            ClosedLoopSimulated(),
            sources=_SOURCES,
            status="new_unproven",
            depends_on=abstraction.guarantees,
            note="static refinement through the functional witness q: condition 3 forces "
            "the next abstract state of Tabuada's refined controller to be q(x_c'), so it "
            "need not be stored [elementary, not yet in a cited source]; the interface "
            "must return only inputs that answer u_a",
        )
    else:
        g = Guarantee(
            ClosedLoopSimulated(),
            sources=_SOURCES,
            depends_on=abstraction.guarantees,
            note="refined controller S_cont x_F S_abs of Tabuada 2009, Sec. 8.2, with a "
            "memoryless abstract controller",
        )
    return RefinedController(ctrl, abstraction, static, g)
