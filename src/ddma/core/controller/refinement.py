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

The static case (the controller reads :math:`h(x_c)` and keeps no copy of the
abstraction) needs every input the interface returns to answer :math:`u_a`; in general a
controller that sees :math:`x_c` only through :math:`h(x_c)` is not correct (Reissig et al.
2017, Example IV.1). For ddma's own cells (witness :class:`~ddma.core.CellMembership`,
interface :class:`~ddma.core.CellInputs`, on the partitions of the
:class:`ddma.SymbolicAbstraction` that built the abstract system, with the relation and its
thesis Thm. 3 guarantee from :meth:`ddma.SymbolicAbstraction.as_abstraction`) the proofs of
thesis Thm. 3 and Prop. 15 show that every :math:`u` in the half-open cell :math:`U_p`
answers :math:`p` [elementary step on published results, theory register R-0004], which is
also why :class:`ddma.Controller` is correct. For any other functional witness, or a
relation asserted by hand, the static case is new, unproven (R-0013), and its guarantee is
marked ``new_unproven``.

Through a feedback refinement relation (Reissig et al. 2017, Def. V.2) the controller reads one
related abstract state of the measured state and applies its input unchanged; this is correct for
every abstract controller (Thm. V.4, VI.3, R-0007). A controller with memory (an automaton state,
or the target it drives to) keeps that memory beside the cell and is a
:class:`TrackingController` whose abstract state is the cell itself; the same holds for ddma's
own cells (R-0029). Which goals then hold on the real system: :mod:`ddma.core.relation.goals`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..bound.dynamics import FiniteDynamics
from ..capability import has
from ..geometry.sets import Box, Enumerable, FiniteSet, Sampleable
from ..guarantee.abstractions import Abstraction
from ..guarantee.guarantees import Citation, ClosedLoopSimulated, Guarantee, RelationHolds
from ..relation.relations import (
    CellInputs,
    CellMembership,
    Equal,
    FunctionalWitness,
    RelationError,
    SameInput,
    functional_image,
)

__all__ = [
    "AbstractController",
    "RefinedController",
    "refine",
    "refinable_kinds",
    "REFINABLE_KINDS",
]

TABUADA = "tabuada2009verification"
THESIS = "makdesi2023thesis"

#: built-in relation kinds with a refinement rule (this module); a registered kind adds its
#: own through ``RelationKind.refine`` (:func:`refinable_kinds` lists all)
REFINABLE_KINDS = ("alternating_simulation", "feedback_refinement")


def refinable_kinds() -> tuple:
    """Keys of the registered relation kinds that have a refinement rule."""
    from ..relation.relations import relation_kinds

    return tuple(k for k, v in relation_kinds().items() if v.refine is not None)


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
        if pick == "random" and has(answer, Sampleable):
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
        if has(abst, FiniteDynamics) and allowed:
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
        if not has(X_a, Enumerable):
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
        iface = self.relation.interface or SameInput()  # a feedback refinement: u_c = u_a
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


def _ddma_cells(abstraction, relation) -> bool:
    """True when ``relation`` relates states to ddma's own cells as thesis Thm. 3 builds them:
    witness :class:`~ddma.core.CellMembership` and interface :class:`~ddma.core.CellInputs` on
    the state and input partitions of the :class:`ddma.SymbolicAbstraction` that built the
    abstract system, and the abstraction's guarantees contain the relation guarantee of thesis
    Thm. 3 (R-0002) for this witness, as :meth:`ddma.SymbolicAbstraction.as_abstraction`
    gives it. Only then does the proof of thesis Thm. 3 show that every input of the
    (half-open) cell :math:`U_p` answers :math:`p`; an alternating simulation asserted
    by hand gives only some answering input (Tabuada 2009, Def. 4.19)."""
    from ... import SymbolicAbstraction

    symb = getattr(abstraction.abstract, "abstraction", None)
    if not (
        isinstance(symb, SymbolicAbstraction)
        and isinstance(relation.witness, CellMembership)
        and isinstance(relation.interface, CellInputs)
        and relation.witness.partition is symb.X
        and relation.interface.partition is symb.U
    ):
        return False
    for top in abstraction.guarantees:
        for g in top.chain():
            rel = getattr(g.claim, "relation", None)
            if (
                isinstance(g.claim, RelationHolds)
                and rel is not None
                and rel.witness is relation.witness
                and "R-0002" in g.results
                and any(c.key == THESIS and c.location.startswith("Thm. 3") for c in g.sources)
            ):
                return True
    return False


def refine(controller, abstraction: Abstraction) -> RefinedController:
    """Refine a controller for ``abstraction.abstract`` to one for ``abstraction.concrete``.

    A dispatcher: it checks that the relation, for its value of ``left``, transfers
    controllers, then calls the refinement rule of the relation's kind
    (``RelationKind.refine``, so a registered kind brings its own). Raises ``ValueError``
    when the abstraction has no relation or the relation does not transfer controllers
    (e.g. a lower abstraction, which only transfers the negative answer, or a relation that
    holds for most states only, :mod:`ddma.core.relation.coverage`);
    ``NotImplementedError`` for a kind with no refinement rule. The built-in rule for
    alternating simulation also raises ``NotImplementedError`` for approximate relations,
    and ``ValueError`` when the relation has no witness or no interface.

    The result is static when the witness is functional and dynamic otherwise (module
    docstring). Its ``guarantee`` claims :class:`~ddma.core.ClosedLoopSimulated` (Tabuada
    2009, Prop. 8.7, Prop. 6.3, Sec. 8.2) and depends on the abstraction's guarantees;
    a static refinement is marked ``new_unproven`` (R-0013) unless it is through ddma's own
    cells (module docstring).
    """
    if not isinstance(abstraction, Abstraction):
        raise TypeError("refine needs a ddma.core.Abstraction")
    r = abstraction.relation
    if r is None:
        raise ValueError("the abstraction states no relation, so no controller refines")
    if r.coverage is not None:
        raise ValueError(
            f"a {r.kind!r} relation holds for most states of a cell only: a run can leave it, so "
            "no controller refines with a guarantee for every run (R-0097). What such a "
            "controller is worth: ddma.core.most_states_guarantee"
        )
    if "control_in_energy" in r.transfers:
        raise ValueError(
            f"a {r.kind!r} relation bounds the energy of the whole output signal, not the output "
            "at each instant by a number fixed in advance, so refine does not take it (R-0164; for "
            "a bound at each instant that depends on the energies see EnergyBound.peak). Its "
            "interface is the controller that keeps the bound"
        )
    if not r.transfers & {"control", "control_with_probability"}:
        raise ValueError(
            f"a {r.kind!r} relation with left={r.left!r} does not transfer controllers "
            f"(it transfers {sorted(r.transfers) or 'nothing'}); a lower abstraction only "
            "transfers the negative answer"
        )
    if getattr(controller, "progress", ()):
        raise ValueError(
            "the controller relies on progress facts; refine does not carry them (use the "
            "controller's own guarantee through the cells, R-0061)"
        )
    rule = r.kind_record.refine
    if rule is None:
        raise NotImplementedError(f"no refinement rule for {r.kind!r} yet")
    return rule(controller, abstraction)


class _CellOnly:
    """A functional witness as :class:`TrackingController` reads it: one related state."""

    def __init__(self, witness):
        self.witness = witness

    def contains(self, x_c, x_a) -> bool:
        return self.witness.contains(x_c, x_a)

    def related(self, x_c):
        q = functional_image(self.witness, x_c)
        return np.array([] if q is None else [q], np.int64)


def _has_memory(controller) -> bool:
    from ...synthesis.controllers import GeneralizedBuchiController
    from ...synthesis.omega import OmegaController

    return isinstance(controller, (GeneralizedBuchiController, OmegaController))


def _refine_memory(controller, abstraction: Abstraction) -> TrackingController:
    """A controller with memory, read through the cell of the measured state. Raises
    :class:`ddma.core.GoalRefused` when its goal does not carry over."""
    from ..finite_model.finite import as_finite
    from ..relation.goals import GoalRefused

    model = getattr(abstraction.abstract, "abstraction", abstraction.abstract)
    if controller.abstraction is not model:
        raise ValueError("the controller was synthesised on another abstraction")
    answer, g, reason = controller.transfer(abstraction)
    if answer is not None and not answer:
        raise GoalRefused(answer)
    if g is None:
        raise NotImplementedError(reason)
    r = abstraction.relation
    interface = SameInput() if r.interface is None else r.interface
    return TrackingController(as_finite(model), _CellOnly(r.witness), interface, controller, g)


def _refine_feedback(controller, abstraction: Abstraction):
    """The refinement rule of a feedback refinement relation with the concrete system on the
    left (Reissig et al. 2017, Thm. V.4), called by :func:`refine`: read the related abstract
    state of the measured state, apply the input the controller gives there. The relation must
    give one related state (a grid of cells that do not overlap)."""
    r = abstraction.relation
    if not isinstance(r.witness, FunctionalWitness):
        raise NotImplementedError(
            "refinement through a feedback refinement relation needs a witness that gives one "
            "related state (cells that do not overlap)"
        )
    if _has_memory(controller):
        return _refine_memory(controller, abstraction)
    ctrl = _as_abstract_controller(controller)
    own = getattr(controller, "abstraction", None)
    target = getattr(abstraction.abstract, "abstraction", None)
    if own is not None and target is not None and own is not target:
        raise ValueError("the controller was synthesised on another abstraction")
    g = Guarantee(
        ClosedLoopSimulated(),
        sources=(Citation("reissig2017feedback", "Def. V.2, Thm. V.4, Thm. VI.3"),),
        depends_on=abstraction.guarantees,
        note="the controller reads the related abstract state of the measured state (a "
        "quantizer) and its input is applied unchanged; every run of the closed loop, read "
        "through the quantizer, is a run of the abstract closed loop",
        results=("R-0007",),
    )
    return RefinedController(ctrl, abstraction, True, g)


def _refine_alternating(controller, abstraction: Abstraction) -> RefinedController:
    """The refinement rule of alternating simulation with the abstraction on the left
    (module docstring; Tabuada 2009, Prop. 8.7, Sec. 8.2), called by :func:`refine`."""
    r = abstraction.relation
    if _has_memory(controller) and _ddma_cells(abstraction, r):
        return _refine_memory(controller, abstraction)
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
    if not static and not has(abstraction.abstract, FiniteDynamics):
        raise TypeError("a dynamic refinement needs abstract successors (finite dynamics)")
    if static and _ddma_cells(abstraction, r):
        g = Guarantee(
            ClosedLoopSimulated(),
            sources=_SOURCES + (Citation(THESIS, "Thm. 3 and its proof"),),
            depends_on=abstraction.guarantees,
            note="static refinement through ddma's cells: the proof of thesis Thm. 3 holds for "
            "every u in U_p, so every input of an allowed input cell is enabled and its "
            "successors lie in cells of Delta_symb(q, p), and the copy of T_a is always in "
            "state q(x_c) [elementary]; behaviours transfer by Prop. 4.9; maximal behaviours "
            "also need a non-blocking abstract closed loop",
            results=("R-0002", "R-0004"),
        )
    elif static:
        g = Guarantee(
            ClosedLoopSimulated(),
            sources=_SOURCES,
            status="new_unproven",
            depends_on=abstraction.guarantees,
            note="static refinement through a functional witness h: new, unproven (R-0013); "
            "needs every input the interface returns to answer u_a at (x_c, h(x_c)) (true "
            "for CellInputs by the proof of thesis Thm. 3); behaviours transfer by "
            "Prop. 4.9; maximal behaviours also need a non-blocking abstract closed loop",
            results=("R-0004", "R-0013"),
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
            results=("R-0004",),
        )
    return RefinedController(ctrl, abstraction, static, g)


# ----------------------------------------------------------------------------- tracking


class _Memoryless:
    """Policy of a memoryless abstract controller (allowed inputs per abstract state); a
    reach-avoid controller (``value``) prefers related states with fewer steps to go."""

    def __init__(self, ctrl):
        self.ctrl = ctrl
        dom = getattr(ctrl, "domain", None)
        self.domain = None if dom is None else np.asarray(dom, bool).reshape(-1)
        val = getattr(ctrl, "value", None)
        self.value = None if val is None else np.asarray(val, float).reshape(-1)

    def start(self, q):
        if self.domain is not None and not self.domain[q]:
            return _NO
        return None

    def inputs(self, q, m):
        if self.domain is not None and not self.domain[q]:
            return np.zeros(0, np.int64)
        return np.asarray(self.ctrl.allowed_inputs(int(q)), np.int64).reshape(-1)

    def rank(self, q, m):
        return 0.0 if self.value is None else float(self.value[q])

    def next(self, m, q, p, x_c, q_next):
        return None


class _Buchi:
    """Policy of a :class:`ddma.GeneralizedBuchiController` (memory: next target index)."""

    def __init__(self, ctrl):
        self.ctrl = ctrl

    def start(self, q):
        return 0 if self.ctrl.domain[q] else _NO

    def inputs(self, q, m):
        return np.asarray(self.ctrl.step(q, m)[0], np.int64)

    def rank(self, q, m):
        ctrl = self.ctrl
        if ctrl.goal[m, q]:
            return 0.0
        v = getattr(ctrl.reach[m], "value", None)
        return 0.0 if v is None else float(v[q])

    def next(self, m, q, p, x_c, q_next):
        return self.ctrl.step(q, m)[1]


class _Omega:
    """Policy of a :class:`ddma.synthesis.omega.OmegaController` (memory: automaton state,
    updated with the letter of the concrete state, theory register R-0058, Theorem 1)."""

    def __init__(self, ctrl):
        self.ctrl = ctrl

    def start(self, q):
        s0 = self.ctrl.initial_state
        return s0 if self.ctrl.winning[q, s0] else _NO

    def inputs(self, q, m):
        p = int(self.ctrl.input[q, m])
        return np.array([p] if p >= 0 and self.ctrl.winning[q, m] else [], np.int64)

    def rank(self, q, m):
        return 0.0

    def next(self, m, q, p, x_c, q_next):
        return self.ctrl.next_memory(m, x_c, p)


_NO = object()


def _policy(controller):
    from ...synthesis.controllers import GeneralizedBuchiController
    from ...synthesis.omega import OmegaController

    if isinstance(controller, OmegaController):
        return _Omega(controller), "automaton"
    if isinstance(controller, GeneralizedBuchiController):
        return _Buchi(controller), "generalized_buchi"
    if not isinstance(controller, AbstractController):
        raise TypeError(
            "the controller must be a ddma.Controller, a GeneralizedBuchiController, an "
            "OmegaController or provide allowed_inputs(x_a)"
        )
    spec = "reach_avoid" if getattr(controller, "value", None) is not None else "safety"
    return _Memoryless(controller), spec


@dataclass(eq=False)
class TrackingController:
    """A controller for the concrete system that **tracks an abstract state**: the refined
    controller :math:`S_{cont} \\times_{\\mathcal F} S_{abs}` of an alternating simulation
    with the abstraction on the left (Tabuada 2009, Sec. 8.2 and, approximate, Def. 11.9,
    Prop. 11.10; with memory and stopping: theory register R-0057, Theorem 1; for automaton
    goals whose memory reads the concrete state: R-0058, Theorem 1).

    ``transitions``: the abstract system as a finite contract
    (:class:`~ddma.core.FiniteTransitions`); ``witness``: the relation, with
    ``contains(x_c, q)`` and ``related(x_c)`` (all related abstract states, e.g.
    :class:`~ddma.core.BallWitness`); ``interface``: ``concrete_inputs(x_c, q, p)`` (e.g.
    :class:`~ddma.core.InputPoints`); ``controller``: an abstract controller, a
    :class:`ddma.Controller` (safety, reach-avoid), a
    :class:`ddma.GeneralizedBuchiController` or an
    :class:`ddma.synthesis.omega.OmegaController`; ``guarantee``: what it is worth
    (see :func:`tracking_controller`).

    Memory is a pair ``(q, m)``: the tracked abstract state and the abstract controller's
    memory. :meth:`start` picks a related abstract state where the controller starts (the
    one with the fewest steps to go for reach-type controllers); :meth:`choose` applies the
    interface to an allowed abstract input; :meth:`update` moves the memory to an abstract
    successor related to the measured state (one exists when the relation holds, condition
    (M) of R-0057; otherwise :class:`~ddma.core.RelationError`). The controller stops
    (``choose`` returns ``(None, None)``) where the abstract controller stops, e.g. at the
    target of a reach-avoid controller.
    """

    transitions: Any
    witness: Any
    interface: Any
    controller: Any
    guarantee: Any = None
    initial: Any = None
    #: marks the :class:`ddma.catalogue.MemoryController` capability
    memory_controller = True

    def __post_init__(self):
        self._pol, self.specification = _policy(self.controller)
        if (
            self.specification == "automaton"
            and not getattr(self.interface, "inputs_follow_abstract_input", True)
            and set(self.controller.input_labels) & set(self.controller.automaton.aps)
        ):
            # the letter reads input propositions at the abstract input, but this interface
            # applies an input fixed by the abstract state: no exact input labels (R-0058,
            # hypothesis of Lemma 0), so the automaton guarantee would not hold
            raise ValueError(
                "this interface fixes the concrete input by the abstract state, so input "
                "propositions are not labelled exactly; state them as state propositions"
            )

    def _candidates(self, states, prefer=None):
        """(q, m) for the given abstract states where the controller starts, best first."""
        out = []
        for q in np.asarray(states, np.int64).reshape(-1):
            if self.initial is not None and not self.initial[q]:
                continue
            m = self._pol.start(int(q)) if prefer is None else prefer
            if m is _NO:
                continue
            out.append((self._pol.rank(int(q), m), int(q), m))
        out.sort(key=lambda t: t[0])
        return [(q, m) for _, q, m in out]

    def start(self, x_c):
        """First memory ``(q, m)`` at the concrete state ``x_c`` (None if no related
        abstract state is one where the controller starts)."""
        c = self._candidates(self.witness.related(x_c))
        return c[0] if c else None

    def contains(self, x) -> np.ndarray:
        """Whether the controller starts at each row of ``x`` (its domain)."""
        x = np.atleast_2d(np.asarray(x, float))
        return np.array([self.start(r) is not None for r in x], bool)

    def steps_bound(self, x) -> np.ndarray:
        """Proven worst-case number of steps to the target from each row of ``x`` (``inf``
        where the controller does not start or gives no step count): the abstract value of
        the abstract state :meth:`start` picks, for a reach-avoid abstract controller whose
        ``value`` counts steps (:attr:`ddma.Controller.proves_steps`). Every allowed abstract
        input leads to abstract states of smaller value and :meth:`update` follows one of
        them, so the tracked abstract state reaches the abstract target within that many
        steps, where the controller stops and the concrete state meets the target
        (R-0057, Theorem 1)."""
        x = np.atleast_2d(np.asarray(x, float))
        out = np.full(len(x), np.inf)
        c = self.controller
        if self.specification != "reach_avoid" or not getattr(c, "proves_steps", False):
            return out
        value = np.asarray(c.value, float).reshape(-1)
        for i, row in enumerate(x):
            mem = self.start(row)
            if mem is not None:
                out[i] = value[int(mem[0])]
        return out

    def choose(self, x_c, memory, pick: str = "center", rng=None):
        """``(u_c, p)``: a concrete input and the abstract input it answers, ``(None,
        None)`` where the abstract controller stops or ``memory`` is None."""
        if memory is None:
            return None, None
        q, m = memory
        ps = self._pol.inputs(q, m)
        T = self.transitions
        ps = [int(p) for p in ps if T.enabled_mask[q, p]]
        if not ps:
            return None, None
        if pick == "random":
            rng = np.random.default_rng() if rng is None else rng
            p = ps[int(rng.integers(len(ps)))]
        else:
            p = ps[0]
        answer = self.interface.concrete_inputs(x_c, q, p)
        return np.asarray(_pick_point(answer, pick, rng), float).reshape(-1), p

    def update(self, memory, p, x_c, x_c_next):
        """Next memory after the concrete successor ``x_c_next`` is measured."""
        q, m = memory
        m2 = self._pol.next(m, q, p, x_c, None)
        succ = np.asarray(self.transitions.successors(q, p), np.int64)
        succ = succ[succ >= 0]
        rel = [s for s in succ if self.witness.contains(x_c_next, s)]
        if not rel:
            raise RelationError(
                "no abstract successor is related to the measured concrete state: the "
                "relation does not hold here (a counterexample to condition (M))"
            )
        best = min(rel, key=lambda s: self._pol.rank(int(s), m2))
        return int(best), m2

    def closed_loop(self, x0, simulator: Callable, steps: int, pick: str = "center", rng=None):
        """Run the concrete closed loop from ``x0`` for at most ``steps`` steps (stops where
        the controller stops). ``simulator(x_c, u_c, rng)`` returns one successor. Returns
        ``(states, inputs, memories)``."""
        rng = np.random.default_rng() if rng is None else rng
        x = np.asarray(x0, float).reshape(-1)
        xs, us, ms = [x], [], []
        mem = self.start(x)
        for _ in range(int(steps)):
            u, p = self.choose(x, mem, pick, rng)
            if u is None:
                break
            ms.append(mem)
            x_next = np.asarray(simulator(x, u, rng), float).reshape(-1)
            mem = self.update(mem, p, x, x_next)
            xs.append(x_next)
            us.append(u)
            x = x_next
        return np.array(xs), np.array(us), ms


def tracking_controller(model, controller, *, sets=None) -> TrackingController:
    """The :class:`TrackingController` of a lattice model (or any finite model whose
    :meth:`relation` has a witness with ``related`` and an interface) for an abstract
    ``controller`` synthesised on ``model.finite_transitions()``.

    Its guarantee claims :class:`~ddma.core.SpecificationSatisfied` for the specification
    the controller was made for ("safety", "reach_avoid", "generalized_buchi" or
    "automaton"), from every concrete state where :meth:`TrackingController.start` finds a
    related winning abstract state, **provided** the specification's sets were put on the
    model conservatively for the related sets (:func:`ddma.core.label_balls`, or the
    model's own contraction of boxes by its balls); ``sets`` (optional, name -> set) is
    recorded in the guarantee's note. Status ``new_unproven`` (theory register R-0058, with
    R-0057 for the published one-step core: Tabuada 2009, Prop. 11.10; Calbert, Girard and
    Jungers 2026, Cor. 3.20), and it depends on the model's relation guarantee.
    """
    from ..finite_model.finite import as_finite
    from ..guarantee.guarantees import Assumption, SpecificationSatisfied
    from ..relation.goals import require_carry_over

    if getattr(controller, "progress", ()):
        raise ValueError(
            "the controller relies on progress facts, which transfer only through the cells "
            "of a feedback refinement relation (R-0061), not through a tracking controller"
        )
    rel = model.relation()
    if rel.witness is None or not hasattr(rel.witness, "related") or rel.interface is None:
        raise ValueError("the model's relation needs a witness with related() and an interface")
    T = as_finite(model)
    ctrl = TrackingController(T, rel.witness, rel.interface, controller)
    spec = ctrl.specification
    automaton = spec == "automaton"
    require_carry_over(
        controller.automaton if automaton else spec, rel, "control",
        inputs=controller.goal_inputs() if automaton else (),
    )  # fmt: skip
    thm = "Theorem 1" if automaton else "Corollary 2"
    note = (
        "controller that tracks a related abstract state (memory: abstract state and the "
        "abstract controller's memory) through the model's alternating simulation; the "
        f"specification holds when its sets were labelled conservatively on the related sets "
        f"(R-0058 {thm}; R-0057 Thm. 1)"
    )
    if sets:
        note += "; sets: " + ", ".join(sorted(sets))
    g = Guarantee(
        SpecificationSatisfied(spec),
        assumptions=(
            Assumption(
                "conservative_labels",
                "the specification's sets were put on the abstract states through the related "
                "sets (bounding boxes of the balls, ddma.core.label_balls)",
            ),
            Assumption(
                "relation_tests",
                "membership in the relation is tested in floating point",
                certified=False,
            ),
        ),
        sources=(
            Citation(TABUADA, "Def. 11.9, Prop. 11.10, Sec. 8.2"),
            Citation("calbert2026characterizing", "Cor. 3.20 (HTML numbering)"),
        ),
        depends_on=(model.guarantee,),
        results=("R-0057", "R-0058"),
        status="new_unproven",
        note=note,
    )
    ctrl.guarantee = g
    return ctrl
