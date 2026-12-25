"""Families of abstractions used together, and one shared refine step (core requirement 9,
CR-8).

A **family** is a set of abstractions of one concrete system, each with its own cells,
relation, precision and period (:class:`FamilyMember`), together with the rule that says
which one is active (:class:`FamilyController`). Examples: the layers of the
multi-layered abstractions of [hsu2018lazy] (cells :math:`2^{l-1}\\underline\\eta`, periods
:math:`2^{l-1}\\underline\\tau`); an upper and a lower abstraction of the same cells, one
answering yes and the other no (as the pair of [saoud2026complete], Thm. 2 and the text
after it, does with its own order-based relations); a coarse grid in the open and a fine
grid near an obstacle. A member that holds its inputs for several base steps answers about
that held system: its yes counts for the base system, its no does not
(:mod:`ddma.core.answers`).

- :meth:`AbstractionFamily.answers` solves every member and combines their answers
  (:class:`~ddma.core.Answers`): yes from members whose relation transfers controllers, no
  only from members whose relation transfers the negative answer (Anas's rule,
  2026-12-15; see :mod:`ddma.core.answers`), undecided elsewhere.
- :class:`FamilyController` runs the members' controllers and switches between them.
  Safety: at a switching instant any member whose controller domain contains the state may
  take over, since the active member keeps the state in its own domain until its held
  input ends, so the state is always in the union of the domains [elementary; each member's
  controller is correct by its own guarantee]. This needs memoryless member controllers,
  each guaranteed from every state of its domain, inputs held for the member's steps, and
  it checks the specification only at the instants each member's guarantee states.
  Reach-avoid: switching can make the closed loop cycle (the coarsest-layer rule of
  [hsu2018lazy], literature erratum 89), so by default the member chosen at the start
  stays active until the target is reached, which is that member's own guarantee
  [elementary]. Switching by a rank (``switching="rank"``: the candidate whose
  controller reports the smallest rank) is allowed only together with a *joint*
  guarantee from the method that synthesised the members together and proves that the
  rank decreases along every run (e.g. :mod:`ddma.methods.multilayer`, R-0047); such a
  joint guarantee also replaces the members' own ones, which a joint synthesis need not
  give (a layer of [hsu2018lazy] keeps the state in the union of the layers' domains, not
  in its own).
- :func:`refine_until_decided` is the refine step: solve, take the undecided cells, cut
  them, solve again, until no cell is undecided or a budget (rounds, cells, seconds) is
  spent. Every round's answers are proven by their own guarantees, and answers are
  statements about concrete states, so the answers of all rounds are kept together
  [elementary]. Nothing is claimed about termination or about how many cells get decided.

The family record, the switching rule and the loop are software design (new; no published
source); what each member proves is the cited result of its own method. Stochastic layers
(van Huijgevoort et al. 2024) and stochastic refinement (Dutreix and Coogan) wait for wave
6: each member already carries its own guarantee, which is what they need.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .answers import NO, UNDECIDED, YES, Answers, _is_held, answer_finite, held_system
from .guarantees import Guarantee, SpecificationSatisfied
from .multiresolution import adjacent_cells

__all__ = [
    "FamilyMember",
    "AbstractionFamily",
    "FamilyController",
    "RefinementRound",
    "RefinementRun",
    "refine_until_decided",
    "split_cells",
    "split_grid",
    "split_near_decided",
]


@dataclass(frozen=True, eq=False)
class FamilyMember:
    """One abstraction of a family.

    - ``name``: unique within the family.
    - ``partition``: the cells (abstract states) in the concrete state space.
    - ``finite``: the abstraction's transitions (:class:`~ddma.core.FiniteTransitions`);
      None for a member that is solved elsewhere (its answers are then given to the family
      directly).
    - ``abstraction``: the :class:`~ddma.core.Abstraction` record (relation and
      guarantees), or ``relation`` with ``guarantee`` (its
      :class:`~ddma.core.RelationHolds` guarantee).
    - ``period``: time between two abstract steps (e.g. :math:`2^{l-1}\\underline\\tau`);
      ``steps``: the same as a number of base steps (an input is held that long).
    - ``system``: which concrete transition system the member's answers are about (default
      ``""``, the base system, when ``steps`` is 1, else ``"held for <steps> base steps"``);
      give another label when the member's input set differs from the base system's (its
      answers then never count for the base system).
    - ``parameters``: anything the method wants to keep (cell size, precision, ...).
    """

    name: str
    partition: Any
    finite: Any = None
    abstraction: Any = None
    relation: Any = None
    guarantee: Any = None
    period: float | None = None
    steps: int = 1
    system: str | None = None
    parameters: Mapping = field(default_factory=dict)

    def __post_init__(self):
        if not self.name:
            raise ValueError("a member needs a name")
        if self.relation is None and self.abstraction is not None:
            object.__setattr__(self, "relation", self.abstraction.relation)
        if int(self.steps) < 1:
            raise ValueError("steps must be a positive integer")
        if self.system is None:
            object.__setattr__(self, "system", held_system(self.steps))

    @property
    def gives(self) -> frozenset:
        """Which answers the member can give: ``"yes"`` if its relation transfers
        controllers, ``"no"`` if it transfers the negative answer and is exact."""
        r = self.relation
        if r is None:
            return frozenset()
        out = set()
        if "control" in r.transfers:
            out.add("yes")
        if "negative" in r.transfers and r.precision.exact:
            out.add("no")
        return frozenset(out)

    def answers(self, specification: str, **masks):
        """Solve this member and return ``(answers, result)`` (:func:`ddma.core.answer_finite`;
        ``masks``: ``safe`` or ``target``/``avoid`` on this member's cells, inner masks for
        a member that answers yes and outer masks for one that answers no; ``outer`` for a
        member that answers both)."""
        if self.finite is None:
            raise ValueError(f"member {self.name!r} has no finite transitions to solve")
        return answer_finite(
            self.finite,
            self.partition,
            specification,
            abstraction=self.abstraction,
            relation=self.relation,
            guarantee=self.guarantee,
            name=self.name,
            system=self.system,
            **masks,
        )


class AbstractionFamily:
    """Several abstractions of one concrete system (:class:`FamilyMember`), in priority
    order (the first one is preferred where several apply)."""

    def __init__(self, members=()):
        self.members = tuple(members)
        names = [m.name for m in self.members]
        if len(set(names)) != len(names):
            raise ValueError("member names must be unique")

    def __len__(self) -> int:
        return len(self.members)

    def __iter__(self):
        return iter(self.members)

    def __repr__(self) -> str:
        return f"AbstractionFamily({[m.name for m in self.members]})"

    def member(self, name: str) -> FamilyMember:
        """The member called ``name``."""
        for m in self.members:
            if m.name == name:
                return m
        raise KeyError(name)

    def add(self, member: FamilyMember) -> AbstractionFamily:
        """A new family with ``member`` appended."""
        return AbstractionFamily(self.members + (member,))

    def answers(self, specification: str, masks: Callable, extra=()) -> tuple:
        """Solve every member with ``masks(member) -> dict`` (``safe`` or
        ``target``/``avoid`` on that member's cells, inner or outer by what the member answers,
        see :func:`ddma.core.answer_finite`) and combine the answers, about the base system
        (a no from a member about another system is kept but not counted). ``extra``:
        answers computed elsewhere (members without ``finite``). Returns ``(answers,
        results)``, ``results`` a dict member name -> solver result."""
        out = Answers(specification)
        results = {}
        for m in self.members:
            if m.finite is None:
                continue
            a, res = m.answers(specification, **masks(m))
            out = out | a
            results[m.name] = res
        for a in extra:
            out = out | a
        return out, results


class FamilyController:
    """Run the controllers of a family's members and switch between them.

    ``controllers``: a mapping member name -> controller of that member. A member's
    controller needs ``domain`` (a mask on the member's cells) and ``__call__(x)`` (the
    input at a concrete state, None outside the domain), and a ``guarantee`` with claim
    :class:`~ddma.core.SpecificationSatisfied` for ``specification``
    (:class:`ddma.Controller` has all three). Members without a controller are skipped.
    Each member controller must be memoryless and guaranteed from every state of its
    domain, and the caller holds each returned input for the returned number of base steps
    and calls :meth:`step` only then.

    ``switching``: ``"any"`` (default for safety): at every switching instant the first
    member (family order) whose domain contains the state is used; ``"never"`` (default
    for other specifications): the member chosen at the start stays active as long as the
    state is in its domain; ``"rank"``: at every switching instant the candidate whose
    controller's ``rank(x)`` is smallest is used (ties: family order). See the module
    docstring for why.

    ``guarantee``: a *joint* guarantee (claim :class:`~ddma.core.SpecificationSatisfied`
    for ``specification``) from a method that synthesised the members' controllers
    together and proves the closed loop with this switching rule; it then replaces the
    members' own guarantees, which are not required. ``"rank"`` needs it, since only such a
    method can prove that the rank decreases along every run. Without it, every member
    controller needs its own guarantee for the specification.

    :meth:`step` returns ``(u, steps, member)``: the input, how many base steps to hold
    it (the member's ``steps``) and the member's name; ``(None, 0, None)`` when no member's
    domain contains the state. A member's domain is read through its controller's
    ``input_cells(x)`` when it has one (so periodic coordinates are reduced as the
    controller does), else through the member's partition. Controllers of members about
    another system than the base one (:attr:`FamilyMember.system`) are refused.
    """

    def __init__(self, family: AbstractionFamily, controllers: Mapping, specification: str,
                 switching: str | None = None, guarantee: Guarantee | None = None):  # fmt: skip
        self.family = family
        self.specification = str(specification)
        if switching is None:
            switching = "any" if self.specification == "safety" else "never"
        if switching not in ("any", "never", "rank"):
            raise ValueError("switching must be 'any', 'never' or 'rank'")
        if switching == "any" and self.specification != "safety":
            raise ValueError(
                "switching 'any' is proven for safety only; for other specifications the "
                "closed loop can cycle between members (use 'never', or 'rank' with a joint "
                "guarantee)"
            )
        if switching == "rank" and guarantee is None:
            raise ValueError(
                "switching 'rank' needs a joint guarantee from the method that proves the "
                "rank decreases along every run (guarantee=...)"
            )
        if guarantee is not None and not (
            isinstance(guarantee.claim, SpecificationSatisfied)
            and guarantee.claim.specification == self.specification
        ):
            raise ValueError(f"the joint guarantee must claim {self.specification!r}")
        self.switching = switching
        self.joint = guarantee
        self.controllers = {}
        for m in family.members:
            c = controllers.get(m.name)
            if c is None:
                continue
            if not (m.system == "" or _is_held(m.system)):
                raise ValueError(
                    f"member {m.name!r} is about another system ({m.system!r}); its "
                    "controller is not a controller of the base system"
                )
            dom = np.asarray(c.domain, dtype=bool).reshape(-1)
            if dom.size != m.partition.n_cells:
                raise ValueError(f"the controller of {m.name!r} needs one domain entry per cell")
            if switching == "rank" and not callable(getattr(c, "rank", None)):
                raise ValueError(f"switching 'rank' needs rank(x) on the controller of {m.name!r}")
            self.controllers[m.name] = c
        unknown = set(controllers) - {m.name for m in family.members}
        if unknown:
            raise ValueError(f"controllers for unknown members: {sorted(unknown)}")
        self.active = None

    def candidates(self, x) -> list:
        """Names of the members (family order) whose controller domain contains ``x``."""
        X = np.atleast_2d(np.asarray(x, dtype=float))
        out = []
        for m in self.family.members:
            c = self.controllers.get(m.name)
            if c is None:
                continue
            cells = getattr(c, "input_cells", None)
            if cells is not None:  # the controller finds its own cell (periodic axes)
                if np.asarray(cells(X.reshape(-1))).size:
                    out.append(m.name)
                continue
            f = getattr(m.partition, "covers", None)
            if f is not None and not bool(np.asarray(f(X)).reshape(-1)[0]):
                continue
            try:
                q = int(np.asarray(m.partition.index_of(X)).reshape(-1)[0])
            except ValueError:
                continue
            if bool(np.asarray(c.domain).reshape(-1)[q]):
                out.append(m.name)
        return out

    def domain_at(self, x) -> bool:
        """Whether some member's controller is defined at ``x``."""
        return bool(self.candidates(x))

    def reset(self) -> None:
        """Forget the active member (start of a new run)."""
        self.active = None

    def step(self, x):
        """``(u, steps, member)`` at ``x`` (see the class docstring)."""
        cand = self.candidates(x)
        if not cand:
            self.active = None
            return None, 0, None
        if self.switching == "never" and self.active in cand:
            name = self.active
        elif self.switching == "rank":
            xr = np.asarray(x, dtype=float).reshape(-1)
            ranks = [float(self.controllers[n].rank(xr)) for n in cand]
            name = cand[int(np.argmin(ranks))]  # first smallest: family order breaks ties
        else:  # start of a run, or the active member's domain was left (its target reached)
            name = cand[0]
        self.active = name
        u = self.controllers[name](np.asarray(x, dtype=float).reshape(-1))
        return u, int(self.family.member(name).steps), name

    def __call__(self, x):
        """The input at ``x`` (held for :meth:`step`'s number of base steps)."""
        return self.step(x)[0]

    @property
    def guarantee(self) -> Guarantee:
        """The closed loop satisfies the specification from every state in some member's
        domain, given the members' own guarantees (each depends on its member's
        relation), or the joint guarantee given to the constructor."""
        if self.joint is not None:
            return dataclasses.replace(
                self.joint,
                note=(self.joint.note + "; " if self.joint.note else "")
                + f"family controller with switching {self.switching!r}, the rule the "
                "method's joint guarantee is about",
            )
        deps = tuple(self.controllers[n].guarantee for n in self.controllers)
        for g in deps:
            if not (
                isinstance(g.claim, SpecificationSatisfied)
                and g.claim.specification == self.specification
            ):
                raise ValueError(
                    f"every member controller needs a guarantee for {self.specification!r}"
                )
        note = (
            "switching at the end of each held input to the first member whose domain "
            "contains the state: the active member keeps the state in its own domain, so it "
            "stays in the union of the domains [elementary]"
            if self.switching == "any"
            else "the member chosen at the start stays active: its own guarantee [elementary]"
        )
        steps = {m.steps for m in self.family.members if m.name in self.controllers}
        if len(steps) > 1:
            note += (
                "; members hold their inputs for different numbers of base steps, so the "
                "specification is checked at the instants each member's guarantee states"
            )
        sources = tuple(s for g in deps for s in g.sources)
        return Guarantee(
            SpecificationSatisfied(self.specification),
            sources=tuple(dict.fromkeys(sources)),
            depends_on=deps,
            note=note,
        )


# ----------------------------------------------------------------------------- refine step


@dataclass(frozen=True)
class RefinementRound:
    """Counts after one round of :func:`refine_until_decided`, on that round's partition."""

    round: int
    n_cells: int
    n_yes: int
    n_no: int
    n_undecided: int
    seconds: float


@dataclass(frozen=True, eq=False)
class RefinementRun:
    """Result of :func:`refine_until_decided`: the answers of all rounds together, the last
    partition, one :class:`RefinementRound` per round and why the loop stopped
    (``"decided"``, ``"max_rounds"``, ``"max_cells"``, ``"max_seconds"`` or
    ``"no_split"``)."""

    answers: Answers
    partition: Any
    rounds: tuple
    stopped: str
    results: tuple = ()

    def counts(self) -> dict:
        """Cells per answer on the last partition."""
        return self.answers.counts(self.partition)


def split_cells(partition, cells, axes=None):
    """Cut the cells ``cells`` (mask or indices) of an adaptive box partition in half along
    ``axes`` (default all; :meth:`ddma.core.AdaptiveBoxPartition.split`)."""
    split = getattr(partition, "split", None)
    if split is None:
        raise TypeError(
            "split_cells needs a partition with split() (ddma.core.AdaptiveBoxPartition); "
            "pass your own split= for other partitions"
        )
    return split(cells, axes=axes)


def split_near_decided(partition, undecided, axes=None):
    """Cut in half the undecided cells that touch a decided one (all undecided cells while
    nothing is decided), for :func:`refine_until_decided`: ``split=split_near_decided``.

    Small cells then appear only along the border of what is proven, and undecided cells far
    from it stay coarse until the border reaches them. This choice decides how much work a
    round is, never whether an answer is right. It can stop early where cutting the border
    decides nothing new although cells further away, cut in the same round, would have helped;
    :func:`split_cells` cuts them all. (Cutting only where the goal needs it is the idea of
    [li2021robustly], who subdivide "only the region in the state space where necessary"
    inside the fixed point; this rule itself is ddma's own, a heuristic.)"""
    und = np.asarray(undecided)
    if und.dtype != bool:
        und = np.isin(np.arange(partition.n_cells), und)
    near = und & adjacent_cells(partition, ~und)
    return split_cells(partition, near if near.any() else und, axes=axes)


def split_grid(partition, cells=None, axes=None, everywhere: bool = False):
    """Refine a product grid (:class:`ddma.core.RectangularPartition`) for
    :func:`refine_until_decided`, keeping it a product grid: along each axis in ``axes``
    (default all), halve every interval that some cell of ``cells`` (mask or indices) lies
    over (``cells``: a boolean mask, or integer cell indices), or every interval when
    ``everywhere`` (or ``cells`` is None). Methods that need a
    product grid (or a uniform one, ``everywhere=True``) refine this way: a product grid
    cannot cut single cells, so cells next to the undecided ones are cut too. Returns a new
    :class:`~ddma.core.RectangularPartition`; its cells are nested in the old ones."""
    from .rectangular import RectangularPartition

    edges = getattr(partition, "edges", None)
    if edges is None:
        raise TypeError("split_grid needs a product grid with edges (RectangularPartition)")
    n = len(edges)
    axes = range(n) if axes is None else [int(a) % n for a in np.atleast_1d(axes)]
    shape = tuple(len(e) - 1 for e in edges)
    if cells is None or everywhere:
        touched = [np.ones(s, bool) for s in shape]
    else:
        c = np.asarray(cells)
        q = np.flatnonzero(c.reshape(-1)) if c.dtype == bool else c.astype(np.intp).reshape(-1)
        idx = np.unravel_index(q, shape)
        touched = [np.bincount(idx[i], minlength=shape[i]) > 0 for i in range(n)]
    out = []
    for i, e in enumerate(edges):
        e = np.asarray(e, float)
        if i not in axes or not touched[i].any():
            out.append(e)
            continue
        mid = (e[:-1] + e[1:])[touched[i]] / 2
        out.append(np.sort(np.concatenate([e, mid])))
    return RectangularPartition(out)


def refine_until_decided(
    partition,
    solve: Callable,
    *,
    split: Callable | None = None,
    max_rounds: int = 10,
    max_cells: int | None = None,
    max_seconds: float | None = None,
    keep: bool = True,
) -> RefinementRun:
    """Solve, refine where undecided, solve again (core requirement 9).

    ``solve(partition) -> Answers`` (or ``(Answers, anything)``; the second item is kept
    in :attr:`RefinementRun.results`) builds and solves the abstraction(s) on the
    partition. ``split(partition, undecided_mask) -> partition`` refines (default
    :func:`split_cells`: halve every undecided cell along every axis). The loop stops when
    no cell is undecided, after ``max_rounds`` rounds, when the next partition would have
    more than ``max_cells`` cells, after ``max_seconds`` seconds, or when ``split`` returns
    a partition with no more cells or raises ValueError (a cell too small to cut).

    With ``keep`` (default) the answers of earlier rounds are kept: they are proven
    statements about concrete states, so a cell decided in one round stays decided
    [elementary]. Each round's counts are taken on that round's partition.
    """
    if max_rounds < 1:
        raise ValueError("max_rounds must be at least 1")
    split = split_cells if split is None else split
    t0 = time.perf_counter()
    total = None
    rounds, results = [], []
    stopped = "max_rounds"
    for k in range(1, max_rounds + 1):
        out = solve(partition)
        if isinstance(out, tuple):
            out, extra = out
            results.append(extra)
        if not isinstance(out, Answers):
            raise TypeError("solve must return Answers (or (Answers, anything))")
        total = out if (total is None or not keep) else total | out
        a = total.on(partition)
        und = a == UNDECIDED
        rounds.append(
            RefinementRound(
                k,
                int(partition.n_cells),
                int(np.sum(a == YES)),
                int(np.sum(a == NO)),
                int(und.sum()),
                time.perf_counter() - t0,
            )
        )
        if not und.any():
            stopped = "decided"
            break
        if k == max_rounds:
            break
        if max_seconds is not None and time.perf_counter() - t0 >= max_seconds:
            stopped = "max_seconds"
            break
        try:
            nxt = split(partition, und)
        except ValueError:  # a cell too small to cut (e.g. at floating-point resolution)
            stopped = "no_split"
            break
        if nxt.n_cells <= partition.n_cells:
            stopped = "no_split"
            break
        if max_cells is not None and nxt.n_cells > max_cells:
            stopped = "max_cells"
            break
        partition = nxt
    return RefinementRun(total, partition, tuple(rounds), stopped, tuple(results))
