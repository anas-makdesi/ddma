"""Records of the method catalogue: a method's entry, what its recipe returns, and the
capabilities of its result.

Moved out of the comparison harness (core change 7, 2026-12-11), so that a method is
described once, next to its code, and every user of the catalogue (the comparison harness,
documentation, a user running one method) reads the same entry. The design is ddma's own
(no published source): see :mod:`ddma.catalogue`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ..core.guarantee.guarantees import Citation

__all__ = [
    "ACCESS",
    "COMPLEXITY_SYMBOLS",
    "BatchController",
    "BoxBounds",
    "Citation",
    "Complexity",
    "ComplexityStep",
    "ControllerProvider",
    "GuaranteeSummary",
    "Membership",
    "MethodEntry",
    "NotApplicable",
    "Outcome",
    "StaticController",
    "MemoryController",
    "AnyOf",
    "ValueSet",
]


@dataclass(frozen=True)
class ComplexityStep:
    """The cost of one step of a method (building the model, one query, the abstraction,
    the synthesis, ...), in O-notation.

    - ``step``: what is counted (``"build"``, ``"query"``, ``"abstraction"``, ...).
    - ``cost``: the bound as text, in the symbols of :data:`COMPLEXITY_SYMBOLS` (e.g.
      ``"O(K log|Q| + |Q|)"``).
    - ``source``: where it is stated; ``None`` when ddma derived it (new, unproven).
    - ``note``: what the bound leaves out or assumes (e.g. a factor held fixed).
    """

    step: str
    cost: str
    source: Citation | None = None
    note: str = ""

    @property
    def unproven(self) -> bool:
        """True when the bound is ddma's own derivation (no published source)."""
        return self.source is None

    def describe(self) -> str:
        """One line: ``step cost [source]`` or ``step cost [derived, new, unproven]``."""
        where = str(self.source) if self.source is not None else "derived, new, unproven"
        return f"{self.step} {self.cost} [{where}]"


@dataclass(frozen=True)
class Complexity:
    """Computational complexity of a method: one :class:`ComplexityStep` per step.

    A non-numeric criterion of the cost family: shown with the scores, never ranked
    (bounds in O-notation of different methods are not comparable in general). Each step
    cites the source that states it; a step ddma derived itself has no source and is
    marked new and unproven (project rule 4).
    """

    steps: tuple[ComplexityStep, ...]

    def __post_init__(self):
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.steps:
            raise ValueError("Complexity needs at least one step")

    @property
    def unproven(self) -> bool:
        """True when some step has no published source."""
        return any(s.unproven for s in self.steps)

    def describe(self) -> str:
        """All steps with their sources, separated by ``"; "``."""
        return "; ".join(s.describe() for s in self.steps)

    def as_list(self) -> list[dict[str, Any]]:
        """The steps as plain dictionaries (JSON-ready)."""
        return [
            {
                "step": s.step,
                "cost": s.cost,
                "source": None if s.source is None else str(s.source),
                "note": s.note,
                "unproven": s.unproven,
            }
            for s in self.steps
        ]

    def short(self) -> str:
        """All steps without sources; a derived step is marked ``†``."""
        return "; ".join(f"{s.step} {s.cost}" + ("†" if s.unproven else "") for s in self.steps)


#: Symbols of the complexity bounds (ddma notation, Concepts page): ``K`` data points,
#: ``n`` dimension of the map's argument z (state and input), ``n_x`` state dimension,
#: ``m`` outputs, ``|Q|`` cells
#: of the state (or argument) partition, ``|P|`` input cells, ``K_j`` cells along axis j,
#: ``|V|`` grid vertices, ``|Delta|`` transitions of an abstraction.
COMPLEXITY_SYMBOLS = (
    "K: data points; n: dimension of z = (x, u); n_x: state dimension; m: outputs; "
    "|Q|: state (or argument) "
    "cells; |P|: input cells; K_j: cells along axis j; |V|: grid vertices; C_max: largest "
    "category of data points, M: candidate corners (monotone envelope); B: boxes kept "
    "(embedding envelope); N_lp, N_w: sampled pairs of the two estimation steps"
)


@dataclass(frozen=True)
class GuaranteeSummary:
    """What a method's result is worth, in a form every method can fill.

    A flat summary of the core ``Guarantee`` record of the interface spec (roadmap M1.1),
    enough to compare guarantees in a table:

    - ``claim``: what is asserted, e.g. ``"model_containment"`` (the model contains every
      value the system can take), ``"specification_satisfied"`` (every safety result,
      controlled invariance included), ``"relation_holds"``,
      ``"reach_set_inclusion"``, ``"value_bounds"``, or ``"none"`` (no guarantee).
    - ``relation``: the abstraction relation the result rests on, if any
      (e.g. ``"alternating_simulation"``); ``None`` when the method states none.
    - ``confidence``: :math:`1 - \\beta` over the draw of the data; ``1.0`` is
      deterministic, ``None`` means no number can be given (e.g. an uncertified estimate
      in the chain). It is not the violation level :math:`\\delta` of an
      :math:`(\\varepsilon, \\delta)` stochastic relation, which belongs to the relation
      (core ``Precision``, roadmap M1.1), not to the confidence.
    - ``conditional``: ``True`` if the claim rests on an assumption that is not certified
      (estimated without a formal bound).
    - ``assumptions``: names of the assumptions, e.g. ``("monotone", "disturbance_bounds")``.
    - ``sources``: where the claim and what it rests on are proven (for a summary of a
      core guarantee, the union over its chain); empty means new and unproven.
    - ``relation_left``: ``"abstract"`` or ``"concrete"``, the system written on the left of
      the relation symbol (core ``Relation.left``). A bare kind cannot tell an upper from a
      lower abstraction (Saoud et al. 2026, Thm. 2), so give it with every ``relation``.
    - ``epsilon``, ``delta``: the relation's precision (core ``Precision``); 0 is exact.
    - ``two_sided``: the inverse relation holds too (a bisimulation of the kind).
    - ``unproven``: the claim rests on a step with no published proof even though sources
      are given (e.g. an adaptation of a cited proof); :attr:`status` is then
      ``"new_unproven"``.
    - ``results``: theory-register IDs (``docs/theory/index.md``) the claim rests on, as
      in :attr:`ddma.core.Guarantee.results`.
    - ``probability``: the claim holds with this probability over the state inside its cell
      (:class:`ddma.core.SatisfiedForMostStates`; for a relation that holds for most states,
      1 minus its violation level); 1.0: for every state. It is not the confidence.
    - ``time_scope``: where in time the claim holds, in words (from
      :meth:`ddma.core.TimeScope.describe`), e.g. ``"at sampling instants (tau = 0.3)"``
      for a result on a sampled continuous-time system; ``None`` when not stated. The
      comparison harness fills it for entries linked to a continuous-time system.

    :meth:`from_guarantee` fills it from a core :class:`ddma.core.Guarantee`.
    """

    claim: str
    relation: str | None = None
    confidence: float | None = 1.0
    conditional: bool = False
    assumptions: tuple[str, ...] = ()
    sources: tuple[Citation, ...] = ()
    relation_left: str | None = None
    epsilon: Any = 0.0
    delta: float = 0.0
    two_sided: bool = False
    unproven: bool = False
    results: tuple[str, ...] = ()
    time_scope: str | None = None
    probability: float = 1.0

    def __post_init__(self):
        from ..core.guarantee.guarantees import _results

        object.__setattr__(self, "results", _results(self.results))
        if self.relation_left not in (None, "abstract", "concrete"):
            raise ValueError("relation_left must be None, 'abstract' or 'concrete'")
        if self.relation is None and self.relation_left is not None:
            raise ValueError("relation_left needs a relation")

    @classmethod
    def from_guarantee(cls, guarantee, relation=None) -> GuaranteeSummary:
        """The summary of a core :class:`ddma.core.Guarantee`.

        ``relation`` is the :class:`ddma.core.Relation` the result rests on, if any; by
        default the relation of the first ``RelationHolds`` claim in the chain
        (``guarantee.chain()``: the guarantee and those it depends on). ``assumptions``,
        ``confidence``, ``sources``, ``results`` and ``unproven`` cover the whole chain:
        ``sources`` and ``results`` are the unions (in chain order, each once) over the
        guarantees of the chain and their assumptions, and ``unproven`` says that some
        guarantee of the chain is new, unproven.
        """
        chain = guarantee.chain()
        if relation is None:
            for g in chain:
                relation = getattr(g.claim, "relation", None)
                if relation is not None:
                    break
        assumptions = guarantee.all_assumptions()
        sources = [c for g in chain for c in g.sources]
        sources += [a.source for a in assumptions if getattr(a, "source", None) is not None]
        prec = None if relation is None else relation.precision
        coverage = getattr(relation, "coverage", None)
        share = 1.0 if coverage is None else 1.0 - coverage.violation
        eps = 0.0 if prec is None else prec.epsilon
        chance = getattr(guarantee.claim, "probability", None)  # None: a claim without a chance
        return cls(
            claim=guarantee.claim.kind,
            relation=None if relation is None else relation.kind,
            confidence=guarantee.overall_confidence(),
            conditional=guarantee.conditional(),
            assumptions=tuple(a.name for a in assumptions),
            sources=tuple(dict.fromkeys(Citation(s.key, s.location) for s in sources)),
            relation_left=None if relation is None else relation.left,
            probability=float(share if chance is None else chance),
            epsilon=eps.tolist() if hasattr(eps, "tolist") else eps,
            delta=0.0 if prec is None else float(prec.delta),
            two_sided=False if relation is None else bool(relation.two_sided),
            unproven=any(g.status == "new_unproven" for g in chain),
            results=tuple(dict.fromkeys(r for x in (*chain, *assumptions) for r in x.results)),
            time_scope=None if guarantee.time_scope is None else guarantee.time_scope.describe(),
        )

    @property
    def status(self) -> str:
        """``"published"`` when a source is given and ``unproven`` is False,
        ``"new_unproven"`` otherwise."""
        return "published" if self.sources and not self.unproven else "new_unproven"

    @property
    def kind(self) -> str:
        """``"deterministic"``, ``"probabilistic"``, ``"conditional"`` or ``"none"``."""
        if self.claim == "none":
            return "none"
        if self.conditional or self.confidence is None:
            return "conditional"
        every = self.confidence == 1.0 and self.probability == 1.0
        return "deterministic" if every else "probabilistic"

    def describe(self) -> str:
        """One line for tables: claim, kind, confidence, whether it is unproven, and the
        time scope when stated."""
        if self.kind == "none":
            return "none"
        s = f"{self.claim} ({self.kind}"
        if self.kind == "probabilistic":
            s += f", 1-beta = {self.confidence:g}"
            if self.probability < 1.0:
                s += f", probability {self.probability:g} over the state"
        if self.status == "new_unproven":
            s += ", new, unproven"
        s += ")"
        return s if self.time_scope is None else f"{s} {self.time_scope}"


#: Information tracks of a method (:func:`register`): ``"data"`` sees the data, sets,
#: specification and declared knowledge; ``"simulator"`` may also query the true system at
#: states and inputs of its choice, with disturbances it neither chooses nor sees
#: (:attr:`ddma.comparison.MethodView.simulate`); ``"model"`` sees the true system itself.
ACCESS = ("data", "simulator", "model")


# ----------------------------------------------------------------------------- capabilities
# The result object of an Outcome is evaluated through optional capabilities, each its own
# Protocol (M0 review, finding M5). None is required; a task uses those it needs and a result
# that has none of them is reported without the task's metrics. Box-valued and static forms
# are fast paths, not the contract: the reserved general forms keep room for zonotope or GP
# models, controllers that carry the abstract state, and output feedback.


@runtime_checkable
class BoxBounds(Protocol):
    """Model capability, box form: ``bounds(z) -> (lo, hi)``, rows of ``z``, each (N, m)."""

    def bounds(self, z):
        """Lower and upper bounds (N, m) at the rows of z."""
        ...


@runtime_checkable
class ValueSet(Protocol):
    """Model capability, general form (reserved; no task uses it yet): ``value_set(z)`` is
    a set (``ddma.core.SetLike``) containing every value at the point ``z``."""

    def value_set(self, z):
        """A set containing every value at z."""
        ...


@runtime_checkable
class Membership(Protocol):
    """Set capability: ``contains(x)``, one boolean per row of ``x``."""

    def contains(self, x):
        """One boolean per row of x."""
        ...


@runtime_checkable
class Answering(Protocol):
    """Answer capability (CR-8): ``answer_at(x)`` gives, per row of ``x``, 1 (yes: a
    controller is proven to exist), -1 (no: proven that none exists, under the conditions of
    the result's no guarantee) or 0 (undecided), as :meth:`ddma.core.Answers.at`. Only a
    result that can prove a no needs it; the tasks read yes from :class:`Membership`."""

    def answer_at(self, x):
        """One answer (1, 0 or -1) per row of x."""
        ...


@runtime_checkable
class StaticController(Protocol):
    """Controller capability, static full-state fast path: ``safe_input(x)`` gives one
    certified input at the state ``x`` (or None outside the set)."""

    def safe_input(self, x):
        """One certified input at x, or None."""
        ...


@runtime_checkable
class BatchController(Protocol):
    """Optional fast path of :class:`StaticController`: ``safe_inputs(x)`` gives the
    certified inputs at all rows of ``x`` in one call, as ``(u, has)`` with ``u`` of shape
    (len(x), n_u) and ``has`` a boolean per row (``False`` where :meth:`safe_input` would
    give ``None`` or no input). Row ``i`` must equal ``safe_input(x[i])`` exactly where
    ``has[i]``; the comparison then checks all states at once
    (:func:`ddma.comparison.certified_inputs`)."""

    def safe_inputs(self, x):
        """``(u, has)`` for the rows of x."""
        ...


@runtime_checkable
class MemoryController(Protocol):
    """Controller capability with memory, one memory per closed-loop run:
    ``start(x)`` gives the first memory at the state ``x`` (None: not in the set),
    ``choose(x, memory)`` gives ``(u, a)``, a certified input and what it answers (``(None,
    None)``: the controller stops), and ``update(memory, a, x, x_next)`` the next memory
    after the successor is measured (:class:`ddma.core.RelationError` when the relation the
    controller rests on fails). E.g. :class:`ddma.core.TrackingController`, which tracks an
    abstract state (Tabuada 2009, Sec. 8.2). The class attribute ``memory_controller = True``
    marks it (other results have methods with these names and other signatures)."""

    memory_controller: bool

    def start(self, x):
        """First memory at x, or None."""
        ...

    def choose(self, x, memory):
        """``(u, a)`` at x with this memory."""
        ...

    def update(self, memory, a, x, x_next):
        """Next memory."""
        ...


class AnyOf:
    """A task capability met by a result that has **one** of ``capabilities`` (e.g. a
    static controller or a controller with memory)."""

    def __init__(self, *capabilities):
        self.capabilities = tuple(capabilities)
        self.__name__ = " or ".join(c.__name__ for c in capabilities)

    def __instancecheck__(self, obj) -> bool:
        return any(isinstance(obj, c) for c in self.capabilities)


@runtime_checkable
class ControllerProvider(Protocol):
    """Controller capability, general form (reserved; no task uses it yet):
    ``controller()`` returns a controller object that may carry its own state (e.g. the
    abstract state, Reissig et al. 2017, Sec. IV) or act on measured outputs."""

    def controller(self):
        """A controller object."""
        ...


@dataclass
class Outcome:
    """What a method's run function returns.

    - ``guarantee``: :class:`GuaranteeSummary` of the result.
    - ``result``: the method's result object; the task evaluates it through its optional
      capabilities (:class:`BoxBounds` for a model, :class:`Membership` and
      :class:`StaticController` for an invariant set; :class:`ValueSet` and
      :class:`ControllerProvider` are reserved general forms). ``None`` if the method gives
      none.
    - ``metrics``: what only the method knows: ``n_samples`` (data actually used),
      ``representation_size`` (cells, corners, boxes, ...), abstraction sizes, partial
      times, ...
    - ``representation``: what one unit of ``representation_size`` is (``"cells"``, ...).
    - ``notes``: free text shown with the run.
    - ``record``: the method's full record (core change 2): a
      :class:`ddma.core.Abstraction` (concrete system, abstract system, relation,
      guarantees, method), a :class:`ddma.core.NoRecord` stating why there is none, or a
      zero-argument callable returning one of them (called by the harness after the run
      time is measured, so building the record does not count as run time). Every
      registered method gives one (tests/test_method_records.py).
    """

    guarantee: GuaranteeSummary
    result: Any = None
    metrics: dict[str, Any] = field(default_factory=dict)
    representation: str = ""
    notes: tuple[str, ...] = ()
    record: Any = None


@dataclass(frozen=True)
class MethodEntry:
    """A method's entry in the catalogue (what :func:`register` stores).

    - ``name``: unique name, e.g. ``"ddma.partitioned_simulating_map"``.
    - ``task``: what it computes (a key of :func:`tasks`).
    - ``run``: ``run(view, context) -> Outcome`` (:class:`ddma.comparison.MethodView`,
      :class:`ddma.comparison.MethodContext`).
    - ``applies``: ``applies(view) -> str | None``: ``None`` if the method can run on
      the entry, else the reason it cannot (shown in the results).
    - ``sources``: where the method is published (empty: new, unpublished).
    - ``parameters``: fixed settings of this registration (shown in the results).
    - ``description``: one line.
    - ``access``: its information track (:data:`ACCESS`): ``"data"`` (default),
      ``"simulator"`` (may query the system at points of its choice, ``view.simulate``) or
      ``"model"`` (sees the true system, :class:`MethodView`).
    - ``complexity``: its :class:`Complexity` (``None``: not given yet).
    - ``version``: version of the method's behaviour (default ``"1"``); part of the key
      of stored runs (:class:`~ddma.comparison.ResultStore`), so raise it whenever a
      change can change the method's results, else stored runs are reused.
    - ``data_needs``: what the method needs of the shared data (a
      :class:`ddma.core.DataNeeds`, e.g. :data:`ddma.core.INDEPENDENT_DRAWS` for a
      confidence level over the draw); checked against :attr:`Context.sampling` before
      the method runs, and the run is not applicable when they are not met. None: the
      method states no need (it uses no shared data, or any true transitions will do).
    - ``scope``: which systems the method covers (a :class:`ddma.core.Scope`: time domain,
      disturbance, measurement noise, outputs). The comparison harness checks it against
      the entry's system (as the run sees it: a continuous-time entry sampled) after the
      task's own check and before ``applies``, so a method never runs on a system with a
      part its guarantee does not account for. Every built-in entry declares one (final
      pass FP-8); ``None``: not declared, not checked.
    """

    name: str
    task: str
    run: Callable[[Any, Any], Outcome]
    applies: Callable[[Any], str | None]
    sources: tuple[Citation, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)
    description: str = ""
    access: str = "data"
    complexity: Complexity | None = None
    version: str = "1"
    data_needs: Any = None
    scope: Any = None


class NotApplicable(Exception):
    """Raised by a method's ``run`` when it does not apply with this budget (e.g. a grid too
    large for a slow method in the quick preset); the run is reported as not applicable with
    the exception's message. Applicability that depends only on the entry belongs in the
    method's ``applies``."""
