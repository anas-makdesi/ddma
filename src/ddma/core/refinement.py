"""Controller refinement through a relation (roadmap M1.1b).

:func:`refine` turns a controller for the abstract system of an
:class:`~ddma.core.Abstraction` into one for its concrete system. How it does that is fixed
by the relation, not by the controller class (core interface spec, 6 Dec 2026, "Controller
refinement"):

- with a functional witness :math:`h` the refined controller is **static**: at
  :math:`x_c` it reads :math:`x_a = h(x_c)`, takes an allowed abstract input :math:`u_a` and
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
simulation have no refinement rule here yet and raise ``NotImplementedError``. Hypotheses
the construction needs and enforces: equal outputs on related pairs, and abstract inputs
that are enabled (the controller's other inputs are dropped; Tabuada 2009, Def. 6.1).

The static case with a functional witness :math:`h` is an elementary specialisation of the
dynamic one (condition 3 forces the next abstract state to be :math:`h(x_c')`, so it need
not be stored). It needs every input the interface returns to answer :math:`u_a` at
:math:`(x_c, h(x_c))`; a static controller in general cannot depend on :math:`x_c` only
through :math:`h(x_c)` (Reissig et al. 2017, Example IV.1), and for ddma's cells this holds
because every :math:`u \\in U_p` answers :math:`p` (proof of thesis Thm. 3). That argument is
**[new, not yet in a cited source]** (core spec review), and the guarantee of a static
refinement is marked ``new_unproven``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .abstractions import Abstraction
from .guarantees import Citation, ClosedLoopSimulated, Guarantee
from .relations import Equal, FunctionalWitness, RelationError, functional_image
from .sets import Box, FiniteSet

__all__ = ["AbstractController", "RefinedController", "refine", "REFINABLE_KINDS"]

TABUADA = "tabuada2009verification"

#: relation kinds with a refinement rule in this module
REFINABLE_KINDS = ("alternating_simulation",)

_SOURCES = (
    Citation(TABUADA, "Prop. 8.7, Sec. 8.2"),
    Citation(TABUADA, "Def. 6.1, Prop. 6.3"),
    Citation(TABUADA, "Prop. 4.9"),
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
    """One concrete input from an interface answer (a point, a Box, a finite set, or a
    sampleable set)."""
    if isinstance(answer, Box):
        if pick == "random":
            return answer.sample(rng, 1)[0]
        return 0.5 * (answer.lo + answer.hi)
    if pick != "random" and isinstance(answer, FiniteSet):  # finite set of points: the first
        return answer.points[0]
    if hasattr(answer, "contains"):  # a set other than a box
        if pick == "random" and hasattr(answer, "sample"):
            return np.asarray(answer.sample(rng, 1))[0]
        raise NotImplementedError("pick='center' needs a box answer; use pick='random'")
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

    def _allowed(self, x_a):
        """The controller's inputs at ``x_a`` that are enabled there (feedback
        composability, Tabuada 2009, Def. 6.1, needs them to be enabled)."""
        allowed = list(self.controller.allowed_inputs(x_a))
        abst = self.abstraction.abstract
        if hasattr(abst, "enabled") and allowed:
            en = list(abst.enabled(x_a))
            allowed = [u for u in allowed if any(np.array_equal(u, e) for e in en)]
        return allowed

    def _related(self, x_c, candidates):
        w = self.relation.witness
        return [x_a for x_a in candidates if w.contains(x_c, x_a)]

    def _choose_state(self, x_c, candidates):
        """A related abstract state, preferring one where the controller allows an input."""
        related = self._related(x_c, candidates)
        for x_a in related:
            if len(self._allowed(x_a)) > 0:
                return x_a
        return related[0] if related else None

    def abstract_state(self, x_c, memory=None):
        """The abstract state the controller acts on at ``x_c``: :math:`h(x_c)` when static
        (None if ``x_c`` is outside the witness's domain), the memory when dynamic."""
        if not self.static:
            return memory
        return functional_image(self.relation.witness, x_c)

    def start(self, x_c):
        """First memory at the concrete state ``x_c``: None when static; when dynamic, an
        abstract initial state related to ``x_c`` (one with an allowed input if there is
        one), or None if none is related. Needs an enumerable abstract state space.

        The closed loops start from related pairs of initial states (Tabuada 2009,
        Def. 6.1); a static controller does not check that ``x_c`` is initial."""
        if self.static:
            return None
        abst = self.abstraction.abstract
        X_a = abst.state_space
        if not hasattr(X_a, "elements"):
            raise TypeError("a dynamic refinement needs an enumerable abstract state space")
        init = getattr(abst, "initial", None)
        cands = [x for x in X_a.elements() if init is None or init.contains(x)]
        return self._choose_state(x_c, cands)

    # ------------------------------------------------------------------ inputs

    def answers(self, x_c, memory=None) -> list:
        """``[(u_a, answer)]`` for every allowed abstract input at the current abstract
        state that is also enabled there; ``answer`` is what the interface returns (a
        point, or a set every point of which answers ``u_a``). Empty outside the domain."""
        x_a = self.abstract_state(x_c, memory)
        if x_a is None:
            return []
        iface = self.relation.interface
        return [(u_a, iface.concrete_inputs(x_c, x_a, u_a)) for u_a in self._allowed(x_a)]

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

        Static: None (a static controller does not notice a failure of condition 3; use
        :func:`~ddma.core.check_relation` to test the relation). Dynamic: an abstract
        successor :math:`x_a' \\in \\Delta_a(x_a, u_a)`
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
        real system, disturbance included). Stops early when the controller has no input;
        raises :class:`~ddma.core.RelationError` when the simulator returns None. Returns
        ``(states, inputs)`` as arrays (``len(states) == len(inputs) + 1``).
        """
        rng = np.random.default_rng() if rng is None else rng
        x = np.asarray(x0, dtype=float)
        if x.ndim > 1 and 1 in x.shape:
            x = x.ravel()
        xs, us = [x], []
        memory = self.start(x)
        if not self.static and memory is None:
            return np.array(xs), np.array(us)
        for _ in range(int(steps)):
            u, u_a = self.choose(x, memory, pick, rng)
            if u is None:
                break
            x_next = simulator(x, u, rng)
            if x_next is None:  # the simulator says u is not enabled at x
                raise RelationError("the simulator refused the refined input (not enabled)")
            x_next = np.asarray(x_next, dtype=float)
            if x_next.ndim > 1 and 1 in x_next.shape:
                x_next = x_next.ravel()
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
    if not isinstance(r.output_match, Equal):
        raise NotImplementedError("refinement needs equal outputs (Tabuada 2009, Def. 4.19)")
    if r.witness is None or r.interface is None:
        raise ValueError("refinement needs the relation's witness and interface")
    ctrl = _as_abstract_controller(controller)
    own = getattr(controller, "abstraction", None)
    target = getattr(abstraction.abstract, "abstraction", None)
    if own is not None and target is not None and own is not target:
        raise ValueError("the controller was synthesised on another abstraction")
    static = isinstance(r.witness, FunctionalWitness)
    if not static and not hasattr(abstraction.abstract, "successors"):
        raise TypeError("a dynamic refinement needs abstract successors (finite dynamics)")
    if static:
        g = Guarantee(
            ClosedLoopSimulated(),
            sources=_SOURCES,
            status="new_unproven",
            depends_on=abstraction.guarantees,
            note="static refinement through a functional witness h: condition 3 forces "
            "the next abstract state of Tabuada's refined controller to be h(x_c'), so it "
            "need not be stored [elementary, not yet in a cited source]; needs every "
            "input the interface returns to answer u_a at (x_c, h(x_c)) (true for "
            "CellInputs by the proof of thesis Thm. 3); behaviours transfer by Prop. 4.9; "
            "maximal behaviours also need a non-blocking abstract closed loop",
        )
    else:
        g = Guarantee(
            ClosedLoopSimulated(),
            sources=_SOURCES,
            depends_on=abstraction.guarantees,
            note="refined controller S_cont x_F S_abs of Tabuada 2009, Sec. 8.2: the "
            "memoryless abstract controller is a system on X_a, restricted to enabled "
            "inputs; choosing one related successor only removes runs, and simulation "
            "is a pre-order; behaviours transfer by Prop. 4.9; maximal behaviours also "
            "need a non-blocking abstract closed loop",
        )
    return RefinedController(ctrl, abstraction, static, g)
