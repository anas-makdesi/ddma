r"""Memoryless concretization relations (Calbert, Mattenet, Girard and Jungers, HSCC 2024).

A controller found on an abstraction is easy to run on the real system when it only has to
look at the measured state: take *any* cell that contains the state, and apply what the
abstract controller says there. With an alternating simulation relation this can fail as
soon as a state belongs to several cells: the controller must then remember which cell the
abstraction is in. The source names the relation that makes it work for every abstract
controller [calbert2024memoryless]:

.. math::

   \forall (x_c, x_a) \in R,\ \forall u_a \in U_a(x_a),\ \exists u_c \in U_c(x_c):
   \quad x_c' \in \Delta_c(x_c, u_c) \Rightarrow
   \emptyset \neq R(x_c') \subseteq \Delta_a(x_a, u_a)

(Def. 8, with :math:`R(x) \neq \emptyset` from the source's strict relations). The run of
the system, read cell by cell as the controller read it, is then a run of the abstraction.
(The source claims this for every other way to read the run too, Thm. 4; that is false, see
R-0147. No guarantee here uses it.) A feedback
refinement relation (Reissig et al. 2017) is the case :math:`u_c = u_a` (Prop. 3): one
constant input for a whole cell. Here the concrete input may depend on the state, so an
abstract input can stand for a local feedback :math:`u = \kappa(x)`, which can pull the
states of a cell together.

This module holds

- the relation as a kind of the registry, ``"memoryless_concretization"``: records,
  composition (Prop. 1), refinement without memory (Def. 7, :func:`ddma.core.refine`) and
  the falsifier (:func:`ddma.core.check_relation`);
- the tools of the source for finite systems: :func:`extended_relation`,
  :func:`relation_counterexample`, :func:`memoryless_inputs`,
  :func:`quantization_counterexample`, :func:`memoryless_extension`, and
  :func:`finite_abstraction`, which makes a record after checking every pair;
- an abstraction for systems with continuous states, which the source describes but does
  not build: :func:`feedback_abstraction`, cells that may overlap (:class:`BoxCover`) and
  abstract inputs :math:`\kappa(x) = u_i + K (x - c_q)` (:class:`CellFeedbacks`), with
  successors from bounds on the Jacobian. Its controllers (:class:`MemorylessController`)
  win from every state with one winning cell.

Corrections to the source and the short proofs of what ddma adds: theory page R-0147.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Box,
    Citation,
    FiniteTransitionSystem,
    Guarantee,
    Method,
    Relation,
    RelationError,
    RelationHolds,
    RelationKind,
    SameInput,
    SpecificationSatisfied,
    register_relation_kind,
)
from ..core.controller.refinement import RefinedController, _as_abstract_controller
from ..core.finite_model.finite import (
    ExplicitTransitions,
    FiniteTransitions,
    IndexBoxTransitions,
    as_finite,
)
from ..core.finite_model.rectangular import RectangularPartition
from ..core.geometry.sets import IndexSet
from ..core.guarantee.guarantees import ClosedLoopSimulated
from ..core.relation.falsify import Counterexample, _concrete_inputs, _point, _requires_exact_finite
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import (
    CellMembership,
    Player,
    _generic_check,
    _one_input,
    functional_image,
)
from .grid_reach import sampled_scope
from .jacobian_image import CONE_SOURCE, VERTEX_SOURCE, JacobianBoundImage

__all__ = [
    "KIND",
    "BoxCover",
    "CellFeedbacks",
    "FeedbackAbstraction",
    "MemorylessController",
    "cancelling_gains",
    "extended_relation",
    "feedback_abstraction",
    "finite_abstraction",
    "from_feedback_refinement",
    "memoryless_extension",
    "memoryless_inputs",
    "quantization_counterexample",
    "relation_counterexample",
]

#: key of the relation kind in the registry (:func:`ddma.core.relation_kinds`)
KIND = "memoryless_concretization"
CALBERT = "calbert2024memoryless"
THEORY = "R-0147"
_DEF = Citation(CALBERT, "Def. 8")
_SAFE = Citation("tabuada2009verification", "Thm. 6.6")
_REACH = Citation("tabuada2009verification", "Thm. 6.10")


# ----------------------------------------------------------------------- finite systems

#: relations of :func:`extended_relation`
FINITE_KINDS = ("alternating_simulation", KIND, "feedback_refinement")


def _table(T: FiniteTransitions) -> np.ndarray:
    """(|Q| |P|, |Q|) bool: which states follow each (state, input) pair."""
    ptr, idx = T.rows()
    out = np.zeros((T.n_states * T.n_inputs, T.n_states), bool)
    out[np.repeat(np.arange(len(out)), np.diff(ptr)), np.asarray(idx, np.int64)] = True
    return out


def _explicit(enabled, table) -> ExplicitTransitions:
    """The :class:`~ddma.core.ExplicitTransitions` of a table of :func:`_table`."""
    ptr = np.concatenate([[0], np.cumsum(table.sum(axis=1))]).astype(np.int64)
    return ExplicitTransitions(np.array(enabled, bool), ptr, np.nonzero(table)[1].astype(np.int64))


def _pairs(concrete, abstract, R):
    S1, S2 = as_finite(concrete), as_finite(abstract)
    R = np.asarray(R, bool)
    if R.shape != (S1.n_states, S2.n_states):
        raise ValueError(f"R must have shape {(S1.n_states, S2.n_states)}, got {R.shape}")
    return S1, S2, R


def extended_relation(concrete, abstract, R, kind: str = KIND) -> np.ndarray:
    """``E[x_c, x_a, u_c, u_a]`` (bool): the concrete input answers the abstract one at the
    pair, for a relation of ``kind`` between two finite systems (the extended relation
    :math:`R_e` of the source, after Def. 5 and Def. 8).

    ``R`` (|X_c|, |X_a|) is the relation as a table. ``kind``:

    - ``"alternating_simulation"``: every successor is related to *some* abstract successor
      (Def. 5; outputs and initial states play no role in the source);
    - ``"memoryless_concretization"``: every successor is related to abstract successors
      *only*, and to at least one (Def. 8);
    - ``"feedback_refinement"``: the same with one input for both systems (Def. 9; the
      inputs of both systems are numbered alike).

    Dense tables: for small systems. ``R`` is of the kind exactly when
    :func:`relation_counterexample` finds nothing."""
    S1, S2, R = _pairs(concrete, abstract, R)
    if kind not in FINITE_KINDS:
        raise ValueError(f"kind must be one of {FINITE_KINDS}, got {kind!r}")
    T1, T2 = _table(S1).astype(np.float32), _table(S2)
    r = R.astype(np.float32)
    if kind == "alternating_simulation":
        fails = (r @ T2.T.astype(np.float32)) == 0
    else:
        fails = ((r @ (~T2).T.astype(np.float32)) > 0) | ~R.any(axis=1)[:, None]
    ok = (T1 @ fails.astype(np.float32)) == 0  # (x_c, u_c) against (x_a, u_a)
    E = ok.reshape(S1.n_states, S1.n_inputs, S2.n_states, S2.n_inputs).transpose(0, 2, 1, 3)
    E = E & S1.enabled_mask[:, None, :, None] & S2.enabled_mask[None, :, None, :]
    E &= R[:, :, None, None]
    if kind == "feedback_refinement":
        E &= np.eye(S1.n_inputs, S2.n_inputs, dtype=bool)
    return E


def relation_counterexample(concrete, abstract, R, kind: str = KIND):
    """``None`` when ``R`` is a relation of ``kind`` from ``concrete`` to ``abstract`` (two
    finite systems, :func:`extended_relation`), else the first ``(x_c, x_a, u_a)`` for
    which no concrete input answers :math:`u_a`, or ``(x_c, None, None)`` for a concrete
    state related to nothing (the source's relations are strict)."""
    S1, S2, R = _pairs(concrete, abstract, R)
    alone = np.flatnonzero(~R.any(axis=1))
    if alone.size:
        return int(alone[0]), None, None
    E = extended_relation(S1, S2, R, kind)
    open_ = R[:, :, None] & S2.enabled_mask[None] & ~E.any(axis=2)
    bad = np.argwhere(open_)
    return tuple(int(i) for i in bad[0]) if len(bad) else None


def memoryless_inputs(extended, abstract_inputs) -> np.ndarray:
    """The memoryless concretized controller (Def. 7) as a table ``C_c[x_c, u_c]``: every
    answer to every input the abstract controller ``abstract_inputs`` (|X_a|, |U_a|) allows
    at every related state. ``extended``: :func:`extended_relation`."""
    return np.einsum("xaup,ap->xu", np.asarray(extended, np.int64),
                     np.asarray(abstract_inputs, np.int64)) > 0  # fmt: skip


def quantization_counterexample(
    concrete, abstract, abstract_inputs, R, answers=None, initial=None, reading="controller"
):
    """A step of the system under the memoryless controller (Def. 7) whose reading in the
    abstraction is not a step of the controlled abstraction, as ``(x_c, u_c, x_c', x_a,
    x_a')``; ``None`` when there is none.

    ``abstract_inputs`` (|X_a|, |U_a|): the abstract controller. ``answers``: the concrete
    inputs that may be used for each abstract one (default ``extended_relation(...)`` of a
    memoryless concretization relation). ``initial``: concrete states where runs start
    (default all); only states that runs reach are looked at. ``reading``:

    - ``"controller"``: a state is read as the abstract state from which its input was taken,
      whichever that is. For a memoryless concretization relation nothing is found, whatever
      the abstract controller; for any other strict relation and any choice of (nonempty)
      answers some abstract controller gives a counterexample (theory page R-0147; a successor
      that is related to nothing is not reported here, only by
      :func:`relation_counterexample`);
    - ``"any"``: a state may be read as any related abstract state, also when the input was
      taken from another one. This is Property 2 (eq. (9)) as printed. Thm. 4 of the source
      claims it for every memoryless concretization relation; that is not so when a state is
      related to several abstract states with different inputs (R-0147, with the source's own
      Fig. 5 as counterexample)."""
    if reading not in ("controller", "any"):
        raise ValueError("reading must be 'controller' or 'any'")
    S1, S2, R = _pairs(concrete, abstract, R)
    E = extended_relation(S1, S2, R) if answers is None else np.asarray(answers, bool)
    C2 = np.asarray(abstract_inputs, bool) & S2.enabled_mask
    T2 = _table(S2).reshape(S2.n_states, S2.n_inputs, S2.n_states)
    moves = np.einsum("apb,ap->ab", T2.astype(np.int64), C2.astype(np.int64)) > 0
    used = np.einsum("xaup,ap->xau", E.astype(np.int64), C2.astype(np.int64)) > 0
    used &= S1.enabled_mask[:, None, :]
    inputs = used.any(axis=1)
    if reading == "any":
        used = R[:, :, None] & inputs[:, None, :]
    todo = list(range(S1.n_states)) if initial is None else [int(x) for x in initial]
    seen = set(todo)
    while todo:
        x = todo.pop()
        for u in np.flatnonzero(inputs[x]):
            for y in S1.successors(x, u):
                for a in np.flatnonzero(used[x, :, u]):
                    lost = np.flatnonzero(R[y] & ~moves[a])
                    if lost.size:
                        return x, int(u), int(y), int(a), int(lost[0])
                if int(y) not in seen:
                    seen.add(int(y))
                    todo.append(int(y))
    return None


def memoryless_extension(concrete, abstract, R, answers=None) -> ExplicitTransitions:
    """The abstraction with just enough added transitions for the relation ``R`` to be a
    memoryless concretization relation (Prop. 2, the MCR-extension): :math:`R(x_c')` is
    added to :math:`\\Delta_a(x_a, u_a)` for every successor under every answer :math:`u_c`.

    ``R`` must be an alternating simulation relation (else ``RelationError``). ``answers``:
    a table like :func:`extended_relation` that keeps only some of the answers (at least one
    per abstract input), which adds fewer transitions (footnote 2 of the source); default
    all answers of the alternating simulation relation."""
    S1, S2, R = _pairs(concrete, abstract, R)
    cx = relation_counterexample(S1, S2, R, "alternating_simulation")
    if cx is not None:
        raise RelationError(f"R is not an alternating simulation relation: {cx}")
    E = extended_relation(S1, S2, R, "alternating_simulation")
    if answers is not None:
        E &= np.asarray(answers, bool)
        if np.any(R[:, :, None] & S2.enabled_mask[None] & ~E.any(axis=2)):
            raise ValueError("answers must keep an answer for every pair and abstract input")
    T1, T2 = _table(S1), _table(S2)
    read = (T1.astype(np.float32) @ R.astype(np.float32)) > 0  # R(Delta_c(x_c, u_c))
    read = read.reshape(S1.n_states, S1.n_inputs, S2.n_states)
    add = np.einsum("xaup,xub->apb", E.astype(np.int64), read.astype(np.int64)) > 0
    return _explicit(S2.enabled_mask, T2 | add.reshape(T2.shape))


@dataclass(frozen=True, eq=False)
class _PairTable:
    """Witness: a relation between two finite systems as a table."""

    table: np.ndarray
    name: str = field(default="table", init=False)

    def contains(self, x_c, x_a) -> bool:
        return bool(self.table[_number(x_c), _number(x_a)])

    def related(self, x_c) -> np.ndarray:
        return np.flatnonzero(self.table[_number(x_c)])

    def to_dict(self) -> dict:
        return {"type": "witness", "name": self.name, "shape": list(self.table.shape)}


@dataclass(frozen=True, eq=False)
class _AnswerTable:
    """Interface of two finite systems: the first answer in the extended relation."""

    table: np.ndarray
    name: str = field(default="first_answer", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        return int(np.flatnonzero(self.table[_number(x_c), _number(x_a), :, _number(u_a)])[0])

    def to_dict(self) -> dict:
        return {"type": "interface", "name": self.name}


def _number(x) -> int:
    return int(np.asarray(x).reshape(()) if np.size(x) == 1 else x)


def finite_abstraction(concrete, abstract, R) -> Abstraction:
    """The record of a memoryless concretization relation between two finite systems, after
    checking Def. 8 at every pair (``RelationError`` with the pair when it fails). It can be
    chained behind a record whose abstract system is ``concrete`` (:func:`ddma.core.compose`,
    Prop. 1), for example to make a grid coarser. ``concrete`` and ``abstract``: transition
    systems of :mod:`ddma.core` with finite dynamics, or objects of the finite contract."""

    def system(S, name):
        if hasattr(S, "state_space"):
            return S
        return FiniteTransitionSystem(model=S, name=name)

    c, a = system(concrete, "T_c"), system(abstract, "T_a")
    S1, S2, R = _pairs(c, a, R)
    cx = relation_counterexample(S1, S2, R)
    if cx is not None:
        raise RelationError(f"R is not a memoryless concretization relation: {cx}")
    relation = Relation(
        KIND,
        "concrete",
        witness=_PairTable(R.copy()),
        interface=_AnswerTable(extended_relation(S1, S2, R)),
    )
    g = Guarantee(RelationHolds(relation), sources=(_DEF,), note="checked at every related pair")
    return Abstraction(c, a, relation, (g,), Method("ddma.memoryless_concretization", (_DEF,)))


# ------------------------------------------------------------------------ relation kind


def _related_states(witness, x_c, states) -> list:
    """All abstract states related to ``x_c`` (``states``: the abstract state space, listed
    only when the witness cannot name them itself)."""
    if hasattr(witness, "related"):
        return [int(q) for q in witness.related(x_c)]
    if hasattr(witness, "abstract_state"):
        q = functional_image(witness, x_c)
        return [] if q is None else [q]
    return [q for q in states.elements() if witness.contains(x_c, q)]


def _check_memoryless(concrete, abstract, relation: Relation) -> None:
    """Side conditions of Def. 8 that do not depend on the dynamics: the concrete system on
    the left, an exact relation, an interface, and a strict relation (every concrete state is
    related to something; checked for cells and tables). Def. 8 itself is what the
    relation's guarantee asserts."""
    _generic_check(concrete, abstract, relation)
    if relation.left != "concrete" or relation.two_sided:
        raise RelationError(
            "a memoryless concretization relation has the concrete system on the left and no "
            "two-sided form"
        )
    if not relation.precision.exact:
        raise RelationError("a memoryless concretization relation is exact")
    w = relation.witness
    if isinstance(w, _PairTable):
        if not w.table.any(axis=1).all():
            raise RelationError("the relation is not strict: a state is related to nothing")
    elif isinstance(w, (BoxCover, CellMembership)):
        X = concrete.state_space
        lo, hi = getattr(X, "lo", None), getattr(X, "hi", None)
        if lo is None or hi is None:
            raise RelationError("cannot check that the cells cover the concrete state space")
        box = w.box if isinstance(w, BoxCover) else w.partition
        if np.any(np.asarray(lo) < box.lo) or np.any(np.asarray(hi) > box.hi):
            raise RelationError("the cells do not cover the concrete state space")


def _some_input(answer):
    """One input of an interface answer: every element of a set of answers is an answer."""
    pts = getattr(answer, "points", None)
    if pts is not None:
        return np.asarray(pts, float)[0]
    if isinstance(answer, IndexSet):
        return np.zeros(1)
    u = _one_input(answer)  # None: a box; its point closest to 0
    return np.clip(0.0, answer.lo, answer.hi) if u is None else u


@dataclass(frozen=True, eq=False)
class _ThroughMiddle:
    """Witness and interface of two chained relations: a concrete and an abstract state are
    related when a middle state is related to both; the concrete input answers the middle
    input that answers the abstract one, at the first such middle state (any would do, proof
    of Prop. 1 (2))."""

    inner: Relation
    outer: Relation
    middle: Any
    name: str = field(default="through_middle", init=False)

    def _middle(self, x_c, x_a):
        for q in _related_states(self.inner.witness, x_c, self.middle.state_space):
            if self.outer.witness.contains(q, x_a):
                return q
        return None

    def contains(self, x_c, x_a) -> bool:
        return self._middle(x_c, x_a) is not None

    def concrete_inputs(self, x_c, x_a, u_a):
        q = self._middle(x_c, x_a)
        if q is None:
            raise ValueError("the states are not related")
        u = self.outer.interface.concrete_inputs(q, x_a, u_a)
        u = _some_input(u)
        if isinstance(self.middle.input_space, IndexSet):
            u = _number(u)
        return self.inner.interface.concrete_inputs(x_c, q, u)

    def to_dict(self) -> dict:
        return {
            "type": "chained",
            "name": self.name,
            "inner": self.inner.to_dict(),
            "outer": self.outer.to_dict(),
        }


def _compose_memoryless(inner, outer):
    """Prop. 1 (2): memoryless concretization relations chain. ``None`` when a step has no
    witness or no interface."""
    r1, r2 = inner.relation, outer.relation
    if r1 is None or r2 is None or r1.kind != KIND or r2.kind != KIND:
        return None
    if any(x is None for r in (r1, r2) for x in (r.witness, r.interface)):
        return None
    chain = _ThroughMiddle(r1, r2, inner.abstract)
    return Relation(KIND, "concrete", witness=chain, interface=chain)


@dataclass(frozen=True, eq=False)
class _MemorylessRefinement(RefinedController):
    """Def. 7: at a state, every answer to every allowed input of every related abstract
    state. No memory."""

    def abstract_state(self, x_c, memory=None):
        """A related abstract state where the controller allows an input (the first)."""
        cands = _related_states(self.relation.witness, x_c, self.abstraction.abstract.state_space)
        for q in cands:
            if len(self._allowed(q)):
                return q
        return cands[0] if cands else None

    def answers(self, x_c, memory=None) -> list:
        """``[(u_a, answer)]`` over all related abstract states (Def. 7)."""
        r = self.relation
        return [
            (u_a, r.interface.concrete_inputs(x_c, q, u_a))
            for q in _related_states(r.witness, x_c, self.abstraction.abstract.state_space)
            for u_a in self._allowed(q)
        ]


def _check_same_abstraction(own, abstraction) -> None:
    """Raise unless ``own``, the abstraction a controller was computed on, has the same finite
    system as the record ``abstraction`` (compared by content, so an equal copy is fine)."""
    T, model = own.transitions, getattr(abstraction.abstract, "model", None)
    if T is None:
        raise ValueError(
            "a controller loaded from a stored set does not hold its abstraction; compute it "
            "again to refine it"
        )
    if T is model:
        return
    w, i = abstraction.relation.witness, abstraction.relation.interface
    same = isinstance(w, BoxCover) and isinstance(i, CellFeedbacks)
    if same:
        c, j = own.cover, own.interface
        pairs = [(c._lo, w._lo), (c._hi, w._hi), ((j.points,), (i.points,))]
        pairs += [((j.gains,), (i.gains,)), ((T.enabled_arr,), (model.enabled_arr,))]
        pairs += [((T.first, T.last), (model.first, model.last))]
        same = all(
            len(a) == len(b) and all(np.array_equal(x, y) for x, y in zip(a, b)) for a, b in pairs
        )
        # the input box moves the feedbacks (CellFeedbacks.offsets)
        same = same and (j.U is None) == (i.U is None)
        if same and j.U is not None:
            same = np.array_equal(j.U.lo, i.U.lo) and np.array_equal(j.U.hi, i.U.hi)
    if not same:
        raise ValueError("the controller was synthesised on another abstraction")


def _refine_memoryless(controller, abstraction) -> RefinedController:
    r = abstraction.relation
    if r.witness is None:
        raise ValueError("refinement needs the relation's witness")
    if isinstance(controller, MemorylessController):
        _check_same_abstraction(controller.abstraction, abstraction)
    g = Guarantee(
        ClosedLoopSimulated(),
        sources=(Citation(CALBERT, "Def. 7, Sec. IV"),),
        depends_on=abstraction.guarantees,
        note="memoryless concretized controller: at every step the input may be taken from any "
        "related abstract state; the states read this way are a run of the abstraction",
        results=(THEORY,),
    )
    return _MemorylessRefinement(_as_abstract_controller(controller), abstraction, True, g)


def _play_memoryless(game, x, x_a) -> None:
    """The condition of Def. 8 at one pair, with the interface's inputs: every abstract state
    related to the simulated successor must follow ``x_a``, and there must be one."""
    r, abst = game.relation, game.abstraction.abstract
    enabled = list(abst.enabled(x_a))
    if game.abstract_inputs is not None and game.abstract_inputs < len(enabled):
        pick = game.rng.choice(len(enabled), size=game.abstract_inputs, replace=False)
        enabled = [enabled[i] for i in sorted(pick)]
    for u_a in enabled:
        succ = {_number(q) for q in abst.successors(x_a, u_a)}
        answer = r.interface.concrete_inputs(x, x_a, u_a)
        for u_c in _concrete_inputs(answer, game.concrete_inputs, game.rng):
            for _ in range(game.successors):
                y = game.simulator(x, u_c, game.rng)
                game.report.n_moves += 1
                if y is None:
                    game.violate(Counterexample("not_enabled", x, x_a, u_a, u_c))
                    break
                y = _point(y)
                read = _related_states(r.witness, y, abst.state_space)
                if not read or any(_number(q) not in succ for q in read):
                    game.violate(Counterexample("move", x, x_a, u_a, u_c, y))


register_relation_kind(
    RelationKind(
        key=KIND,
        symbol="T_c \\preceq_{MCR} T_a",
        usual_left="concrete",
        transfers={"concrete": frozenset({"control"}), "abstract": frozenset()},
        start="strict",
        output_condition=False,
        needs_interface=True,
        sources=(_DEF,),
        check=_check_memoryless,
        compose=_compose_memoryless,
        compose_sources=(Citation(CALBERT, "Prop. 1 (2)"),),
        compose_results=(THEORY,),
        results=(THEORY,),
        goals={"concrete": {"control": {"order", "steps", "any_direction", "every_run"}}},
        goal_conditions={
            "control": "the sets of the goal are put on the abstract states so that every state "
            "related to an abstract state agrees with it; where the abstract controller stops, so "
            "does the real one"
        },
        goal_sources=(Citation(CALBERT, "Def. 7, Def. 8, Sec. IV"),),
        goal_results=(THEORY,),
        refine=_refine_memoryless,
        play={"concrete": Player(_play_memoryless, requires=_requires_exact_finite)},
    ),
    replace=True,  # the module may be reloaded
)


def from_feedback_refinement(abstraction: Abstraction) -> Abstraction:
    """The same abstraction read as a memoryless concretization relation (Prop. 3: every
    feedback refinement relation is one), so that it chains with others of this kind."""
    r = abstraction.relation
    if r is None or r.kind != "feedback_refinement" or r.left != "concrete":
        raise ValueError("needs an abstraction with a feedback refinement relation")
    relation = Relation(
        KIND,
        "concrete",
        witness=r.witness,
        interface=SameInput() if r.interface is None else r.interface,
    )
    g = Guarantee(
        RelationHolds(relation),
        sources=(Citation(CALBERT, "Prop. 3"),),
        depends_on=abstraction.guarantees,
    )
    return Abstraction(
        abstraction.concrete, abstraction.abstract, relation, (g,), abstraction.method
    )


# ----------------------------------------------------------------- cells that may overlap

#: outward tolerance on the faces of a cell, relative to its width, when the successors of a
#: box are looked up
_TOL = 1e-9


class BoxCover:
    """Closed boxes that cover a box ``X`` and may overlap: each cell of ``partition``, made
    wider by ``overlap`` times its width on every side and cut to ``X``. As a witness, a state
    is related to every cell that contains it (with ``overlap=0``: to several only on common
    faces). Cells keep the numbering of the partition."""

    name = "box_cover"

    def __init__(self, partition: RectangularPartition, overlap: float = 0.0, X=None):
        self.partition = partition
        self.overlap = float(overlap)
        if not 0.0 <= self.overlap <= 1.0:
            raise ValueError("overlap must lie in [0, 1]")
        lo = np.asarray(partition.lo if X is None else X.lo, float).ravel()
        hi = np.asarray(partition.hi if X is None else X.hi, float).ravel()
        if lo.size != partition.ndim or np.any(lo < partition.lo) or np.any(hi > partition.hi):
            raise ValueError("the partition must cover X")
        self.box = Box(lo, hi)
        self._lo, self._hi = [], []  # faces per axis, both increasing
        for j, e in enumerate(partition.edges):
            w = self.overlap * np.diff(e)
            a, b = np.maximum(e[:-1] - w, lo[j]), np.minimum(e[1:] + w, hi[j])
            if np.any(a > b):
                raise ValueError(f"axis {j}: a cell of the partition lies outside X")
            # a narrow cell beside a wide one could end before its neighbour does; the
            # lookups below need faces in order, and a larger cell is still a cover
            self._lo.append(np.minimum.accumulate(a[::-1])[::-1])
            self._hi.append(np.maximum.accumulate(b))

    @property
    def shape(self) -> tuple:
        """Cells per axis."""
        return self.partition.shape

    @property
    def n_cells(self) -> int:
        """Number of cells."""
        return self.partition.n_cells

    def cell_boxes(self, q=None) -> tuple:
        """Lower and upper corners (k, n) of the cells ``q`` (default all)."""
        q = np.arange(self.n_cells) if q is None else np.asarray(q, np.int64).reshape(-1)
        idx = np.unravel_index(q, self.shape)
        lo = np.stack([a[i] for a, i in zip(self._lo, idx)], axis=1)
        hi = np.stack([b[i] for b, i in zip(self._hi, idx)], axis=1)
        return lo, hi

    def _range(self, lo, hi):
        """First and last cell index per axis of the closed cells that meet ``[lo, hi]``."""
        first = [np.searchsorted(b, lo[:, j], "left") for j, b in enumerate(self._hi)]
        last = [np.searchsorted(a, hi[:, j], "right") - 1 for j, a in enumerate(self._lo)]
        return np.stack(first, axis=1), np.stack(last, axis=1)

    def index_boxes(self, lo, hi) -> tuple:
        """``(first, last)`` (k, n): the index boxes of all cells that meet the boxes
        ``[lo, hi]`` (k, n) inside ``X``, or come within a relative 1e-9 of them."""
        tol = _TOL * np.array([np.diff(e).min() for e in self.partition.edges])
        first, last = self._range(np.asarray(lo, float) - tol, np.asarray(hi, float) + tol)
        top = np.asarray(self.shape) - 1
        return np.clip(first, 0, top).astype(np.int32), np.clip(last, 0, top).astype(np.int32)

    def covers(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in ``X``."""
        x = np.atleast_2d(np.asarray(x, float))
        return np.all((x >= self.box.lo) & (x <= self.box.hi), axis=1)

    def related_ranges(self, x) -> tuple:
        """``(first, last, inside)``: the index box of the cells that contain each row of
        ``x``; ``inside`` is False outside ``X`` (no cell)."""
        x = np.atleast_2d(np.asarray(x, float))
        inside = self.covers(x)
        first, last = self._range(x, x)
        first[~inside], last[~inside] = 0, -1
        return first, last, inside

    def related(self, x) -> np.ndarray:
        """The cells that contain the state ``x``: :math:`R(x)`."""
        first, last, inside = self.related_ranges(np.asarray(x, float).reshape(1, -1))
        if not inside[0]:
            return np.zeros(0, np.int64)
        axes = [np.arange(a, b + 1) for a, b in zip(first[0], last[0])]
        grid = np.meshgrid(*axes, indexing="ij")
        return np.ravel_multi_index(tuple(g.ravel() for g in grid), self.shape)

    def sample_related(self, rng, x):
        """One random cell that contains ``x`` (``None`` outside ``X``)."""
        q = self.related(x)
        return int(rng.choice(q)) if q.size else None

    def contains(self, x_c, x_a) -> bool:
        """Whether the closed cell ``x_a`` contains ``x_c``."""
        lo, hi = self.cell_boxes([_number(x_a)])
        x = np.asarray(x_c, float).reshape(-1)
        return bool(np.all((x >= lo[0]) & (x <= hi[0])))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "witness",
            "name": self.name,
            "shape": [int(k) for k in self.shape],
            "overlap": self.overlap,
            "lo": self.box.lo.tolist(),
            "hi": self.box.hi.tolist(),
        }


class CellFeedbacks:
    r"""Interface: abstract input ``p`` in cell ``q`` is the local feedback
    :math:`\kappa(x) = v + K_g (x - c_q)`, with :math:`c_q` the centre of the cell,
    :math:`p = g\,n_i + i`, and :math:`v` the input point ``points[i]`` moved just enough for
    :math:`\kappa(x) \in U` on the whole cell. The gain :math:`K = 0` gives the constant
    inputs of a feedback refinement relation.

    ``U``: a box, or ``None`` when only :math:`K = 0` is used (any input set that contains
    the points)."""

    name = "cell_feedbacks"

    def __init__(self, cover: BoxCover, points, gains, U=None):
        self.cover = cover
        self.points = np.atleast_2d(np.asarray(points, float))
        m, n = self.points.shape[1], cover.partition.ndim
        self.gains = np.asarray(gains, float).reshape(-1, m, n)
        self.U = U
        if U is None and np.any(self.gains != 0):
            raise ValueError("a feedback needs the input box U")
        if not np.all(np.isfinite(self.gains)):
            raise ValueError("gains must be finite")

    @property
    def n_inputs(self) -> int:
        """Number of abstract inputs."""
        return len(self.gains) * len(self.points)

    def split(self, p):
        """``(g, i)``: the gain and the input point of the abstract inputs ``p``."""
        return np.divmod(np.asarray(p, np.int64), len(self.points))

    def fits(self, q, g: int) -> np.ndarray:
        """Whether the gain ``g`` moves the input by at most the size of ``U`` over each
        cell of ``q``, so that :math:`v` exists."""
        if not self.gains[g].any():
            return np.ones(len(np.atleast_1d(q)), bool)
        lo, hi = self.cover.cell_boxes(q)
        reach = (hi - lo) / 2 @ np.abs(self.gains[g]).T
        return np.all(2 * reach <= np.asarray(self.U.hi) - np.asarray(self.U.lo), axis=1)

    def offsets(self, q, p) -> np.ndarray:
        """(k, m): :math:`v - K c_q` for the pairs ``(q, p)``, so that
        :math:`\\kappa(x) = \\mathrm{offset} + K x`."""
        g, i = self.split(p)
        v = self.points[i]
        K = self.gains[g]
        moving = K.any(axis=(1, 2))
        if not moving.any():
            return v
        lo, hi = self.cover.cell_boxes(q)
        reach = np.einsum("kmn,kn->km", np.abs(K), (hi - lo) / 2)
        a, b = np.asarray(self.U.lo) + reach, np.asarray(self.U.hi) - reach
        c = np.einsum("kmn,kn->km", K, (lo + hi) / 2)
        return np.where(moving[:, None], np.minimum(np.maximum(v, a), b) - c, v)

    def evaluate(self, x, q, p) -> np.ndarray:
        """(k, m): :math:`\\kappa(x)` for rows of states, cells and abstract inputs."""
        x = np.atleast_2d(np.asarray(x, float))
        q, p = np.atleast_1d(q).astype(np.int64), np.atleast_1d(p).astype(np.int64)
        u = self.offsets(q, p)
        K = self.gains[self.split(p)[0]]
        if not K.any():
            return u
        # the exact value lies in U; the clip only removes rounding
        moved = np.clip(u + np.einsum("kmn,kn->km", K, x), self.U.lo, self.U.hi)
        return np.where(K.any(axis=(1, 2))[:, None], moved, u)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The input at the state ``x_c`` read as cell ``x_a``."""
        return self.evaluate(np.reshape(x_c, (1, -1)), _number(x_a), _number(u_a))[0]

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "interface",
            "name": self.name,
            "points": self.points.tolist(),
            "gains": self.gains.tolist(),
        }


def cancelling_gains(A, B, widths, U=None, scales: Sequence[float] = (0.5, 1.0)) -> np.ndarray:
    r"""Gains (k, m, n) that pull the states of a cell together (a heuristic of ddma; any
    gains give a sound abstraction). With :math:`D` the cell widths, the full gain is the
    least-squares solution of :math:`D^{-1} (A + B K) D = 0`; each entry of ``scales``
    multiplies it. With an input box ``U``, a row of the gain is made smaller so that the
    feedback uses at most half of the range of its input over a cell. The first gain is
    always 0; gains equal to an earlier one are left out."""
    A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float))
    D = np.asarray(widths, float).ravel()
    n, m = B.shape
    full = -np.linalg.pinv(B / D[:, None]) @ (A * D / D[:, None]) / D
    if U is not None:
        use = np.abs(full) @ D
        span = (np.asarray(U.hi, float) - np.asarray(U.lo, float)) / 2
        full = full * np.minimum(1.0, span / np.where(use > 0, use, 1.0))[:, None]
    out = [np.zeros((m, n))]
    for s in scales:
        K = float(s) * full
        if not any(np.allclose(K, L, rtol=1e-9, atol=0) for L in out):
            out.append(K)
    return np.array(out)


# --------------------------------------------------------------------------- abstraction


class FeedbackAbstraction:
    """A finite abstraction whose abstract inputs are local feedbacks, related to the system
    by a memoryless concretization relation (:func:`feedback_abstraction` builds it).

    ``cover`` (:class:`BoxCover`), ``interface`` (:class:`CellFeedbacks`), ``transitions``
    (:class:`~ddma.core.IndexBoxTransitions`), ``relation``, ``guarantee``."""

    method_name = "ddma.memoryless_concretization"

    def __init__(self, cover, interface, transitions, assumption, n_evaluations=0, time=None):
        self.cover, self.interface, self.transitions = cover, interface, transitions
        self.assumption, self.n_evaluations, self.time = assumption, int(n_evaluations), time
        self.relation = Relation(KIND, "concrete", witness=cover, interface=interface)

    @property
    def n_states(self) -> int:
        """Number of cells."""
        return self.transitions.n_states

    @property
    def n_inputs(self) -> int:
        """Number of abstract inputs (gains times input points)."""
        return self.transitions.n_inputs

    def finite_transitions(self):
        """The shared finite contract (:func:`ddma.core.as_finite`)."""
        return self.transitions

    @property
    def guarantee(self) -> Guarantee:
        """The relation holds, under the bounds on the Jacobian."""
        return Guarantee(
            RelationHolds(self.relation),
            assumptions=(self.assumption,),
            sources=(_DEF, CONE_SOURCE, VERTEX_SOURCE),
            note="the successors of a pair are all cells that meet a box around the image of "
            "the cell under the feedback, so they contain every cell related to a successor",
            results=(THEORY,),
        )

    def as_abstraction(self, system) -> Abstraction:
        """The record: from ``system`` (discrete time, on the covered box) to the finite
        system."""
        X, box = system.state_space, self.cover.box
        if not (np.array_equal(X.lo, box.lo) and np.array_equal(X.hi, box.hi)):
            raise ValueError("the concrete state space must be the covered box")
        g = self.guarantee
        finite = FiniteTransitionSystem(model=self.transitions, time=system.time)
        params = {
            "cells": [int(k) for k in self.cover.shape],
            "overlap": self.cover.overlap,
            "n_gains": len(self.interface.gains),
            "n_input_points": len(self.interface.points),
        }
        method = Method(self.method_name, g.sources, params)
        return Abstraction(system, finite, self.relation, (g,), method)

    # ------------------------------------------------------------------------ synthesis

    def cells_inside(self, S) -> np.ndarray:
        """(|Q|,) bool: the cells inside the box ``S``."""
        lo, hi = self.cover.cell_boxes()
        return np.all((lo >= S.lo) & (hi <= S.hi), axis=1)

    def cells_meeting(self, S) -> np.ndarray:
        """(|Q|,) bool: the cells that meet the box ``S``."""
        lo, hi = self.cover.cell_boxes()
        return np.all((lo <= S.hi) & (hi >= S.lo), axis=1)

    def safety(self, safe) -> MemorylessController:
        """The largest controller that keeps the state in the box ``safe`` for ever."""
        ask_carry_over("safety", self.relation)
        res = self.transitions.safety(self.cells_inside(safe))
        return MemorylessController(self, res.winning, res.allowed)

    def reach_avoid(self, target, avoid=()) -> MemorylessController:
        """The controller that reaches the box ``target`` in the fewest guaranteed steps and
        never enters one of the boxes ``avoid``."""
        ask_carry_over("reach_avoid", self.relation)
        bad = np.zeros(self.n_states, bool)
        for A in avoid:
            bad |= self.cells_meeting(A)
        res = self.transitions.reach_avoid(self.cells_inside(target) & ~bad, bad)
        return MemorylessController(self, res.winning, res.allowed, res.value)


def _feedback_jacobian(A_lo, A_hi, B_lo, B_hi, K):
    """Entrywise bounds of :math:`A + B K`, rounded outwards."""
    if not K.any():
        return A_lo, A_hi
    a, b = B_lo[:, :, None] * K[None], B_hi[:, :, None] * K[None]
    lo, hi = np.minimum(a, b).sum(axis=1), np.maximum(a, b).sum(axis=1)
    size = np.maximum(np.abs(a), np.abs(b)).sum(axis=1) + np.maximum(np.abs(A_lo), np.abs(A_hi))
    pad = 4 * (K.shape[0] + 2) * np.finfo(float).eps * size
    return A_lo + lo - pad, A_hi + hi + pad


def feedback_abstraction(
    f,
    jacobian,
    X,
    U,
    cells,
    inputs,
    *,
    overlap: float = 0.0,
    gains=None,
    w_lo=0.0,
    w_hi=0.0,
    points_per_axis: int = 3,
    origin: str = "",
    certified: bool = True,
    time=None,
) -> FeedbackAbstraction:
    r"""Finite abstraction of :math:`x^+ \in f(x, u) + [w^-, w^+]` on the box ``X`` with local
    feedbacks as abstract inputs, for a memoryless concretization relation.

    - ``f(x, u)``: the known map, for rows of states and inputs;
    - ``jacobian``: ``(A_lo, A_hi, B_lo, B_hi)``, bounds on :math:`\partial f/\partial x` and
      :math:`\partial f/\partial u` on :math:`X \times U`;
    - ``U``: the input box, or a finite input set (then constant inputs only);
    - ``cells``: cells per axis, or a :class:`~ddma.RectangularPartition` that covers ``X``;
    - ``inputs`` (k, m): the input points :math:`u_i` in ``U``;
    - ``overlap``: the share of its width by which every cell grows on each side
      (:class:`BoxCover`);
    - ``gains`` (g, m, n): the feedback gains; default :func:`cancelling_gains` of the middle
      of the Jacobian bounds, which starts with 0. With the gain 0 and no overlap the result
      is the abstraction of
      :func:`ddma.methods.jacobian_image.build_jacobian_bound_abstraction`, except at the
      border of ``X`` (below); more gains then only add winning states [elementary];
    - ``points_per_axis``, ``origin``, ``certified``: as for
      :class:`~ddma.methods.jacobian_image.JacobianBoundImage`.

    A pair is enabled when the feedback stays in ``U`` on the cell and the box around the
    image lies in ``X``; its successors are all cells that meet this box. The box includes
    margins for rounding (a relative 1e-12, enough when ``f`` is evaluated at least that
    accurately) and there is no tolerance at the border of ``X``:
    a state outside ``X`` lies in no cell, so a step that could leave ``X`` by the last digit
    is not enabled. The grids of :func:`ddma.core.build_oracle_abstraction`
    compare the box before it is widened, so they enable
    a pair whose image is computed to end exactly on the border where this one does not."""
    A_lo, A_hi, B_lo, B_hi = (np.atleast_2d(np.asarray(J, float)) for J in jacobian)
    X = Box(X.lo, X.hi)
    n, m = B_lo.shape
    partition = cells
    if not isinstance(cells, RectangularPartition):
        partition = RectangularPartition.uniform(X.lo, X.hi, np.broadcast_to(cells, (n,)))
    cover = BoxCover(partition, overlap, X)
    points = np.asarray(inputs, float).reshape(-1, m)
    if not np.all(U.contains(points)):
        raise ValueError("the input points must lie in U")
    box = U if isinstance(U, Box) else None
    if gains is None:
        gains = np.zeros((1, m, n))
        if box is not None:
            lo, hi = cover.cell_boxes()
            widths = (hi - lo).max(axis=0)
            gains = cancelling_gains((A_lo + A_hi) / 2, (B_lo + B_hi) / 2, widths, box)
    interface = CellFeedbacks(cover, points, gains, box)

    n_q, n_i = cover.n_cells, len(points)
    enabled = np.zeros((n_q, interface.n_inputs), bool)
    first = np.zeros((n_q, interface.n_inputs, n), np.int32)
    last = np.zeros((n_q, interface.n_inputs, n), np.int32)
    lo, hi = cover.cell_boxes()
    states = np.arange(n_q)
    x_max = np.maximum(np.abs(X.lo), np.abs(X.hi))
    count = 0
    for g, K in enumerate(interface.gains):
        moving = bool(K.any())
        pad = np.zeros(n)
        if moving:  # rounding of the feedback, seen in the next state
            # |v| is at most the largest input point plus half the range of K (x - c)
            size = np.abs(points).max(axis=0) + 4 * np.abs(K) @ x_max
            err = 4 * (n + 4) * np.finfo(float).eps * size
            pad = np.maximum(np.abs(B_lo), np.abs(B_hi)) @ err

        def step(x, v, K=K, moving=moving):
            return f(x, np.clip(v + x @ K.T, box.lo, box.hi) if moving else v)

        image = JacobianBoundImage(
            step,
            *_feedback_jacobian(A_lo, A_hi, B_lo, B_hi, K),
            w_lo=np.broadcast_to(w_lo, (n,)) - pad,
            w_hi=np.broadcast_to(w_hi, (n,)) + pad,
            points_per_axis=points_per_axis,
        )
        fits = interface.fits(states, g)
        for i in range(n_i):
            p = g * n_i + i
            q = states[fits]
            if not q.size:
                continue
            y_lo, y_hi = image.box_image(
                lo[q], hi[q], interface.offsets(q, np.full(q.size, p, np.int64))
            )
            if not (np.all(np.isfinite(y_lo)) and np.all(np.isfinite(y_hi))):
                raise ValueError("f gave a value that is not finite")
            enabled[q, p] = np.all((y_lo >= X.lo) & (y_hi <= X.hi), axis=1)
            first[q, p], last[q, p] = cover.index_boxes(y_lo, y_hi)
        count += image.n_evaluations
    assumption = Assumption(
        "jacobian_bounds",
        "x+ in f(x, u) + [w_lo, w_hi] with f known and differentiable, df/dx in [A_lo, A_hi] "
        "and df/du in [B_lo, B_hi] entrywise on X times U"
        + (f"; bounds from: {origin}" if origin else ""),
        parameters={"points_per_axis": int(points_per_axis), "n_x": n, "n_u": m},
        certified=certified,
        source=CONE_SOURCE,
    )
    T = IndexBoxTransitions(cover.shape, enabled, first, last)
    return FeedbackAbstraction(cover, interface, T, assumption, count, time)


class MemorylessController:
    """The controller of a :class:`FeedbackAbstraction` on the real system (Def. 7): at a
    state it reads any winning cell that contains the state, here the one with the fewest
    guaranteed steps, and applies the first allowed feedback of that cell. It keeps no memory
    of the abstraction.

    It wins from every state that lies in *one* winning cell, also when the state lies in
    other cells that do not win: after the first step every cell that contains the state wins
    (theory page R-0147). Usable as the result of a method in the comparison harness."""

    def __init__(self, abstraction: FeedbackAbstraction, winning, allowed, value=None):
        self.abstraction = abstraction
        self.domain = np.asarray(winning, bool)
        self.allowed = np.asarray(allowed, bool)
        self.value = None if value is None else np.asarray(value, float)

    def allowed_inputs(self, q) -> np.ndarray:
        """The allowed abstract inputs in cell ``q`` (for :func:`ddma.core.refine`)."""
        return np.flatnonzero(self.allowed[_number(q)])

    def cells(self, x) -> np.ndarray:
        """The winning cell used at each row of ``x``; -1 where there is none."""
        cover = self.abstraction.cover
        first, last, _ = cover.related_ranges(x)
        best = np.full(len(first), -1, np.int64)
        rank = np.full(len(first), np.inf)
        reach = np.maximum((last - first).max(axis=0, initial=0), 0)
        for step in np.ndindex(*(int(k) + 1 for k in reach)):
            idx = first + np.asarray(step)
            ok = np.flatnonzero(np.all(idx <= last, axis=1))
            q = np.ravel_multi_index(tuple(idx[ok].T), cover.shape)
            win = self.domain[q]
            ok, q = ok[win], q[win]
            r = np.zeros(len(q)) if self.value is None else self.value[q]
            better = (best[ok] < 0) | (r < rank[ok])
            best[ok[better]], rank[ok[better]] = q[better], r[better]
        return best

    def contains(self, x) -> np.ndarray:
        """Whether the controller wins from each row of ``x``."""
        return self.cells(x) >= 0

    def safe_inputs(self, x) -> tuple:
        """``(u, has)``: the input at every row of ``x`` (NaN where ``has`` is False)."""
        x = np.atleast_2d(np.asarray(x, float))
        q = self.cells(x)
        u = np.full((len(x), self.abstraction.interface.points.shape[1]), np.nan)
        has = q >= 0
        has[has] = self.allowed[q[has]].any(axis=1)
        if has.any():
            p = self.allowed[q[has]].argmax(axis=1)
            u[has] = self.abstraction.interface.evaluate(x[has], q[has], p)
        return u, has

    def safe_input(self, x):
        """The input at the state ``x``, or ``None``."""
        u, has = self.safe_inputs(np.asarray(x, float).reshape(1, -1))
        return u[0] if has[0] else None

    __call__ = safe_input

    def steps_bound(self, x) -> np.ndarray:
        """Guaranteed number of steps to the target from each row of ``x`` (``inf`` where the
        controller does not win, and for a safety controller)."""
        q = self.cells(x)
        out = np.full(len(q), np.inf)
        if self.value is not None:
            out[q >= 0] = self.value[q[q >= 0]]
        return out

    @property
    def guarantee(self) -> Guarantee:
        """The specification holds from every state of the domain."""
        safe = self.value is None
        return Guarantee(
            SpecificationSatisfied("safety" if safe else "reach_avoid"),
            sources=(_SAFE if safe else _REACH, Citation(CALBERT, "Def. 7, Sec. IV")),
            depends_on=(self.abstraction.guarantee,),
            note="memoryless controller: any winning cell that contains the state",
            results=(THEORY,),
            time_scope=sampled_scope(self.abstraction.time),
        )
