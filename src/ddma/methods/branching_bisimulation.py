"""Finite bisimulations of integer programs with several possible next states, learned from states
and proven by a solver (Abate, Giacobbe, Micheletti and Schnitzer 2025).

Source: `abate2025branching` ("Branching Bisimulation Learning", CAV 2025, read in full as arXiv
2504.12246v2 on 2026-12-23). Theory register: R-0122. It extends
:mod:`ddma.methods.bisimulation_learning` (`abate2024bisimulation`).

**System.** A transition system with at most :math:`k` successors per state, :math:`s \\to
\\sigma_i(s)` for :math:`i = 1, \\dots, k` (eq. (4)), and propositions given by predicates:
:class:`~ddma.methods.integer_program.IntegerProgram` with several ``steps``.

**Abstraction.** A classifier :math:`f : S \\to C` whose classes form a *stutter-insensitive
bisimulation* (Def. 4): from related states start runs that pass through the same classes in the
same order, however many steps they spend in each. The quotient (Def. 3) has an edge from
:math:`c` to :math:`d \\ne c` when some state of :math:`c` has a successor in :math:`d`, and an
edge from :math:`c` to itself when every state of :math:`c` has a successor in :math:`c`. It
satisfies the same formulas of CTL* without the next operator (Thm. 1).

**Conditions.** The source asks for one function :math:`r(s, t)` of two states and checks pairs
of states (Thm. 3, (5) to (7)). ddma asks for one state at a time (R-0122, item 2: the two are
equivalent): with the edges as part of the candidate, for every state :math:`s` of class :math:`c`

- a successor of :math:`s` in :math:`d \\ne c` means that :math:`c \\to d` is an edge;
- for every edge :math:`c \\to d`, :math:`d \\ne c`: some successor lies in :math:`d`, or some
  successor lies in :math:`c` and has a smaller value of :math:`h_{cd}`;
- if :math:`c \\to c` is an edge, some successor lies in :math:`c`; if not, every successor in
  :math:`c` has a smaller value of :math:`h_{cc}`.

All :math:`h` are affine and must be :math:`\\ge 0` where the decrease is used (R-0122, item 4).
:meth:`BranchingBisimulation.check_pairs` proves the source's conditions for the result as well.

**Templates and loop** as in :mod:`ddma.methods.bisimulation_learning`: a decision tree with affine
tests per observation (Sec. 6), and Z3 as learner and as verifier (Sec. 5.1)."""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..core import Citation, Guarantee
from ..core.guarantee.guarantees import Assumption
from ..synthesis.ctl_star import CTLStarFormula, check_ctl_star, parse_ctl_star
from .bisimulation_learning import (
    BUDGETS,
    SIZES,
    ClassifiedStates,
    StutterBisimulation,
    _affine,
    _Learner,
    _renumbered,
    _Verifier,
    search_bisimulation,
)
from .integer_program import IntegerProgram, feature_values

__all__ = ["BranchingBisimulation", "CTLStarVerdict", "learn_branching_bisimulation"]

PAPER = "abate2025branching"


@dataclass(frozen=True)
class CTLStarVerdict:
    """Answer to a CTL* formula. ``holds``: every initial state satisfies it. ``classes``: for each
    class, whether its states satisfy it (all of them or none). ``counterexample``: an initial
    state that does not, or None."""

    formula: str
    holds: bool
    classes: tuple
    counterexample: tuple | None


@dataclass(frozen=True, eq=False)
class BranchingBisimulation(ClassifiedStates):
    """A proven finite bisimulation of a program with several successors per state.

    - ``trees``: one :class:`~ddma.methods.bisimulation_learning.ObservationTree` per observation
      that occurs in :math:`S`.
    - ``successor``: for each class the sorted tuple of its next classes in the quotient; ``c`` in
      ``successor[c]`` means that from every state of ``c`` some run stays in ``c`` for ever.
    - ``ranks``: ``{(c, d): (weights, offset)}``, the affine functions :math:`h_{cd}` of the
      module docstring (empty with ``strong``).
    - ``observations``, ``members``, ``initial_members``, ``samples``, ``rounds``, ``seconds``: as
      in :class:`~ddma.methods.bisimulation_learning.LearnedBisimulation`.
    - ``strong``: every single step is kept: each state of ``c`` has a successor in each class of
      ``successor[c]`` and in no other.
    """

    program: IntegerProgram
    features: Callable | None
    trees: tuple
    successor: tuple
    ranks: dict
    observations: tuple
    members: tuple
    initial_members: tuple
    strong: bool
    samples: tuple
    rounds: int
    seconds: float

    def rank(self, x, d: int) -> int:
        """:math:`h_{cd}(x)` with :math:`c = f(x)`."""
        x = self.program._state(x)
        return _affine(*self.ranks[self.class_of(x), int(d)], feature_values(self.features, x))

    def check(self, formula) -> CTLStarVerdict:
        """Decide a CTL* formula over the propositions of the program (a text for
        :func:`ddma.synthesis.ctl_star.parse_ctl_star` or a
        :class:`~ddma.synthesis.ctl_star.CTLStarFormula`). A formula of linear temporal logic is
        asked for all runs. The next operator ``X`` is refused unless the bisimulation is strong
        (Thm. 1)."""
        f: CTLStarFormula = parse_ctl_star(formula)
        unknown = f.atoms() - set(self.program.labels)
        if unknown:
            raise ValueError(f"unknown propositions {sorted(unknown)}")
        if not self.strong and f.uses_next():
            raise ValueError(
                "a stutter-insensitive bisimulation does not keep the next operator X "
                "(Thm. 1); learn one with strong=True"
            )
        sets = {k: np.array([k in o for o in self.observations]) for k in f.atoms()}
        ok = check_ctl_star(self.finite_transitions(), f, sets)
        bad = [m for m, o in zip(self.initial_members, ok) if m is not None and not o]
        return CTLStarVerdict(str(f), not bad, tuple(bool(o) for o in ok), bad[0] if bad else None)

    def verify(self, timeout: float = 60.0) -> None:
        """Prove the conditions again from the stored numbers only, together with the observations,
        one member state and one initial state per class. Raises ``ValueError`` with a violating
        state, :class:`~ddma.methods.integer_program.SolverUndecided` when Z3 cannot tell."""
        self._check_shape()
        self.program.check_domain(timeout)
        self.program.compare_readings(self.members, self.features)
        v = _BranchingVerifier(self.program, self.features, self.strong, timeout)
        self._prove_classes(v, self)

    def check_pairs(self, timeout: float = 60.0) -> None:
        """Prove the conditions (5) to (7) of the source (Thm. 3) as printed, for all pairs of
        states of one class, with :math:`r(u, t) = \\max(h_{cd}(t) + 1, 0)`, :math:`c = f(t)`,
        :math:`d = f(u)` (0 where no :math:`h_{cd}` is needed). They speak about the classes only,
        not about :attr:`successor`. Not needed for the guarantee (R-0122, item 2); same
        exceptions as :meth:`verify`."""
        self._check_shape()
        self.program.check_domain(timeout)
        v = _BranchingVerifier(self.program, self.features, self.strong, timeout)
        v.check_observations([t.observation for t in self.trees])
        z3, k = v.z3, len(self.program.steps)
        other = [z3.FreshInt(name) for name in self.program.variables]

        def swap(term):  # the same term about the second state t
            return z3.substitute(term, *zip(v.x, other))

        def r(c, d, phi):
            if (c, d) not in self.ranks:
                return z3.IntVal(0)
            h = _affine(*self.ranks[c, d], phi) + z3.IntVal(1)
            return z3.If(h >= 0, h, 0)

        domain = swap(self.program.terms()["domain"])
        for c in range(self.n_classes):
            here = [v.inside(self, c), domain, swap(v.inside(self, c))]
            into = [[v.inside(self, d, successor=i) for i in range(k)] for d in range(len(self))]
            for i in range(k):
                for d in range(self.n_classes):  # the class of sigma_i(s)
                    ok = [swap(into[d][j]) for j in range(k)]  # (5)
                    if d == c:
                        ok.append(r(c, c, v.after[i][0]) < r(c, c, v.phi))  # (6)
                    ok += [
                        z3.And(
                            swap(into[c][j]), swap(r(c, d, v.after[j][0])) < swap(r(c, d, v.phi))
                        )
                        for j in range(k)
                    ]  # (7)
                    bad = v.ask(*here, into[d][i], z3.Not(z3.Or(ok)))
                    if bad is not None:
                        raise ValueError(f"class {c} violates the pair conditions at s = {bad}")

    def __len__(self) -> int:
        """The number of classes."""
        return self.n_classes

    def _check_shape(self) -> None:
        rows = [(*w, o) for w, o in self.ranks.values()]
        rows += [v for t in self.trees for v in (t.offsets, *t.weights)]
        if not all(isinstance(v, (int, np.integer)) for row in rows for v in row):
            raise ValueError("the parameters of a record are integers")
        self._check_trees(())
        classes = set(range(self.n_classes))
        for c, following in enumerate(self.successor):
            if not following or not set(following) <= classes:
                raise ValueError(f"the next classes of {c} must be some of 0..{len(self) - 1}")
        if not self.strong and set(self.ranks) != _needed_ranks(self.successor):
            raise ValueError("the record needs one ranking function per edge or loop-free class")

    def guarantee(self) -> Guarantee:
        """The guarantee: :class:`~ddma.methods.bisimulation_learning.StutterBisimulation`, proven
        by the solver for every state of :math:`S` in unbounded integer arithmetic."""
        return Guarantee(
            StutterBisimulation(self.strong),
            assumptions=(
                Assumption(
                    "integer_program",
                    "the system is the given program on mathematical integers (no overflow), and "
                    "each of its successors can occur at every step",
                ),
                Assumption("solver", "the answers 'unsatisfiable' of the solver Z3 are correct"),
            ),
            sources=(Citation(PAPER, "Thm. 3 (conditions), Thm. 1 (temporal logic)"),),
            results=("R-0122",),
            note="the conditions are proven in the form with one state at a time (R-0122, item 2), "
            "with ranking functions bounded below (item 4)",
        )

    def finite_transitions(self):
        """The quotient as :class:`ddma.core.finite_model.finite.ExplicitTransitions` with one
        input."""
        from ..core.finite_model.finite import ExplicitTransitions

        ptr = np.cumsum([0, *(len(v) for v in self.successor)])
        idx = np.array([d for v in self.successor for d in v], np.intp)
        return ExplicitTransitions(np.ones((self.n_classes, 1), bool), ptr, idx)

    def _then(self, c) -> str:
        away = [str(d) for d in self.successor[c] if d != c]
        out = [f"can go to {', '.join(away)}"] if away else []
        out += ["can stay for ever"] if c in self.successor[c] else []
        return " or ".join(out) if away else "stays for ever"


def _needed_ranks(successor) -> set:
    """The pairs (c, d) with a function: every edge to another class, and (c, c) without a loop."""
    n = len(successor)
    return {(c, d) for c in range(n) for d in range(n) if (d in successor[c]) != (d == c)}


# ----------------------------------------------------------------------------- the solver side


@dataclass(frozen=True)
class _Candidate:
    trees: tuple
    successor: tuple
    ranks: dict


class _BranchingVerifier(_Verifier):
    """The conditions of the module docstring, as questions about one state."""

    def _violated(self, cand, c):
        z3, k = self.z3, len(self.after)
        following = cand.successor[c]
        into = {d: [self.inside(cand, d, i) for i in range(k)] for d in {c, *following}}

        def falls(d, i):
            weights, offset = cand.ranks[c, d]
            now, then = (
                _affine(weights, offset, self.phi),
                _affine(weights, offset, self.after[i][0]),
            )
            return z3.And(now >= 0, now > then)

        allowed = following if self.strong else into
        ok = [z3.Or([into[d][i] for d in allowed]) for i in range(k)]
        for d in following:
            ways = list(into[d])
            if d != c and not self.strong:
                ways += [z3.And(into[c][i], falls(d, i)) for i in range(k)]
            ok.append(z3.Or(ways))
        if c not in following and not self.strong:
            ok += [z3.Implies(into[c][i], falls(c, i)) for i in range(k)]
        return z3.And(self.inside(cand, c), z3.Not(z3.And(ok)))


class _BranchingLearner(_Learner):
    """The unknowns besides the trees: the edges of the quotient and :math:`h_{cd}`."""

    def _quotient_parameters(self, n, affine) -> None:
        z3 = self.z3
        self.edge = [[z3.Bool(f"edge_{c}_{d}") for d in range(n)] for c in range(n)]
        self.h = {}
        if not self.strong:
            self.h = {(c, d): affine(f"h_{c}_{d}") for c in range(n) for d in range(n)}

    def add(self, x, signature=None) -> None:
        """Ask for the conditions at the state ``x``, and for one signature (:class:`_Futures`)
        per class."""
        z3 = self.z3
        states = list(dict.fromkeys(self.program.successors(x)))
        into = [self._inside(y) for y in states]
        parts = []
        for c, here in self._inside(x).items():
            ok = []
            for there in into:
                ok += [
                    z3.Implies(t, self.edge[c][d])
                    for d, t in there.items()
                    if d != c or self.strong
                ]
            for d in range(len(self.classes)):
                ways = [there[d] for there in into if d in there]
                if d != c and not self.strong:
                    ways += [
                        z3.And(t[c], self._falls(*self.h[c, d], x, y))
                        for y, t in zip(states, into)
                        if c in t
                    ]
                ok.append(z3.Implies(self.edge[c][d], z3.Or(ways)))
            if not self.strong:
                stay = [
                    z3.Implies(t[c], self._falls(*self.h[c, c], x, y))
                    for y, t in zip(states, into)
                    if c in t
                ]
                ok.append(z3.Or(self.edge[c][c], z3.And(stay)))
            if signature is not None:
                ok.append(self.signature[c] == signature)
            parts.append(z3.Implies(here, z3.And(ok)))
        self._track(x, parts)

    def _candidate(self, trees, num, pick):
        z3, m = self.z3, self.solver.model()
        n = len(self.classes)
        successor = tuple(
            tuple(d for d in range(n) if z3.is_true(m.eval(self.edge[c][d], True)))
            for c in range(n)
        )
        ranks = {
            key: (tuple(num(w) for w in self.h[key][0]), num(self.h[key][1]))
            for key in (() if self.strong else _needed_ranks(successor))
        }
        return _Candidate(trees, successor, ranks)


# ------------------------------------------------------------------------- samples and futures


class _Futures:
    """States that can be reached from a sample, and *signatures*: numbers with the property that
    states with different numbers lie in different classes of every bisimulation.

    A state gets a number when the search from it ends within ``limit`` states. On these the
    coarsest bisimulation is computed by splitting blocks until all states of a block can leave to
    the same blocks and either all or none can stay for ever (the idea of
    `groote2016stuttering`; R-0122, item 6). ``library`` keeps the
    observation and the next numbers of each number."""

    left = staticmethod(lambda: None)  # called now and then; raises when the time is up

    def __init__(self, program, limit: int = 20_000, radius: int = 2**32):
        self.program, self.most, self.limit, self.radius = program, limit, limit, radius
        self.states: dict = {}
        self.numbers: dict = {}
        self.library: list = []  # (observation, set of next numbers) of each number

    def expected(self, most: int = 20_000) -> dict:
        """Observation -> number of classes that the states with small values seem to need: the
        coarsest bisimulation of the part explored from a box around zero, as if every state that
        was not explored stayed where it is. Only a guess, to begin with a template of the right
        size."""
        n = self.program.dim
        r = max(1, min(8, int(5000 ** (1 / n) - 1) // 2))
        near = sorted(range(-r, r + 1), key=abs)
        box = [
            x
            for x in itertools.islice(itertools.product(near, repeat=n), most)
            if self.program.in_domain(x)
        ]
        order, found, edges = list(box), set(box), {}
        for y in order:
            if len(edges) % 1000 == 0:
                self.left()
            if len(edges) >= most or max(abs(v) for v in y) > self.radius:
                edges[y] = (y,)
                continue
            edges[y] = tuple(dict.fromkeys(self.program.successors(y)))
            new = [z for z in edges[y] if z not in found]
            order += new
            found.update(new)
        obs = {y: self.program.observation(y) for y in order}
        block = _coarsest(order, edges, obs, self.left)
        if block is None:
            return {}
        classes: dict = {}
        for x in box:
            classes.setdefault(obs[x], set()).add(block[x])
        return {o: len(b) for o, b in classes.items()}

    def follow(self, x) -> tuple:
        """``(states, signature or None)``: some states that can be reached from ``x``."""
        if x not in self.states:
            order, found, edges = [x], {x}, {}
            limit = 50 if x in self.numbers else self.limit
            for y in order:
                if len(edges) % 1000 == 0:
                    self.left()
                if len(edges) >= limit or max(abs(v) for v in y) > self.radius:
                    break
                edges[y] = tuple(dict.fromkeys(self.program.successors(y)))
                new = [z for z in edges[y] if z not in found and (z not in self.numbers or y == x)]
                order += new
                found.update(new)
            obs = {y: self.program.observation(y) for y in edges}
            marks = [y for y in edges if any(z in obs and obs[z] != obs[y] for z in edges[y])]
            seen = list(edges) or [x]
            self.states[x] = [*edges.get(x, ()), seen[len(seen) // 2], *marks[:4], seen[-1]]
            if x not in self.numbers:  # look further after a success, less far otherwise
                closed = len(edges) == len(order) and self._number(edges, obs)
                self.limit = min(2 * limit, self.most) if closed else max(limit // 2, 400)
        return self.states[x], self.numbers.get(x)

    def _number(self, edges, obs) -> bool:
        """Numbers for the states of a closed part; states that have one stand for themselves.
        False when the part needs too many blocks."""
        old = len(self.library)
        fresh = {y: tuple(self.numbers.get(z, z) for z in zs) for y, zs in edges.items()
                 if y not in self.numbers}  # fmt: skip
        nodes = [*range(old), *fresh]
        following = {i: self.library[i][1] for i in range(old)} | fresh
        label = {i: self.library[i][0] for i in range(old)} | {y: obs[y] for y in fresh}
        block = _coarsest(nodes, following, label, self.left)
        if block is None:
            return False
        number = {block[i]: i for i in range(old)}
        for b in dict.fromkeys(block[y] for y in fresh):
            number.setdefault(b, len(number))
        inside: dict = {}
        for y in fresh:
            inside.setdefault(block[y], []).append(y)
        for b, ys in inside.items():
            if number[b] < old:
                continue
            away = {number[block[z]] for y in ys for z in fresh[y] if block[z] != b}
            if all(any(block[z] == b for z in fresh[y]) for y in ys):
                away.add(number[b])
            self.library.append((obs[ys[0]], frozenset(away)))
        self.numbers.update((y, number[block[y]]) for y in fresh)
        return True


ROUNDS = 60  #: refinement rounds; a part that needs more has too many classes to be a useful hint


def _coarsest(nodes, following, label, clock=lambda: None) -> dict | None:
    """Block number of every node in the coarsest stutter-insensitive bisimulation of a finite
    graph: ``following`` gives the successors, ``label`` the observation. None after
    ``ROUNDS`` rounds; ``clock`` is called in each."""
    names: dict = {}
    block = {v: names.setdefault(label[v], len(names)) for v in nodes}
    for _ in range(ROUNDS):
        clock()
        inner = {v: [w for w in following[v] if block[w] == block[v]] for v in nodes}
        back: dict = {v: [] for v in nodes}
        for v in nodes:
            for w in inner[v]:
                back[w].append(v)
        # who can stay for ever: drop, again and again, the nodes without an inner successor
        left = {v: len(inner[v]) for v in nodes}
        gone = [v for v in nodes if not left[v]]
        for v in gone:
            for u in back[v]:
                left[u] -= 1
                if not left[u]:
                    gone.append(u)
        # what can be left to: spread the exits backwards inside the blocks
        exits = {v: {block[w] for w in following[v] if block[w] != block[v]} for v in nodes}
        todo = [v for v in nodes if exits[v]]
        while todo:
            v = todo.pop()
            for u in back[v]:
                if not exits[v] <= exits[u]:
                    exits[u] |= exits[v]
                    todo.append(u)
        names = {}
        new = {
            v: names.setdefault((block[v], frozenset(exits[v]), left[v] > 0), len(names))
            for v in nodes
        }
        if len(names) == len(set(block.values())):
            return block
        block = new
    return None


def _compress(cand, program, verifier, strong):
    """Drop the classes without a state and renumber the others."""
    members = [verifier.member(cand, c) for c in range(len(cand.successor))]
    keep = [c for c, m in enumerate(members) if m is not None]
    new = {c: i for i, c in enumerate(keep)}
    successor = tuple(tuple(new[d] for d in cand.successor[c] if d in new) for c in keep)
    ranks = {(new[c], new[d]): v for (c, d), v in cand.ranks.items() if c in new and d in new}
    out = _Candidate(_renumbered(cand.trees, new, verifier), successor, ranks)
    return out, tuple(members[c] for c in keep)


def learn_branching_bisimulation(
    program: IntegerProgram,
    *,
    strong: bool = False,
    features: Callable | None = None,
    samples=(),
    n_samples: int = 40,
    sizes=SIZES,
    budgets=BUDGETS,
    seed: int = 0,
    time_limit: float = 300.0,
    query_timeout: float = 60.0,
    log: Callable | None = None,
) -> BranchingBisimulation:
    """Learn and prove a finite bisimulation of a program with one or several successors per state
    (Sec. 5.1, Fig. 3). The arguments and exceptions are those of
    :func:`~ddma.methods.bisimulation_learning.learn_bisimulation`; ``strong`` keeps every single
    step, so that the quotient also satisfies the same formulas with the next operator.

    Returns a proven :class:`BranchingBisimulation`. It need not be the coarsest one, and a program
    without a finite bisimulation makes the search give up at ``sizes`` or ``time_limit``."""
    cand, rest = search_bisimulation(
        program, _BranchingVerifier, _BranchingLearner, _Futures, _compress, strong=strong,
        features=features, samples=samples, n_samples=n_samples, sizes=sizes, budgets=budgets,
        seed=seed, time_limit=time_limit, query_timeout=query_timeout, log=log,
    )  # fmt: skip
    return BranchingBisimulation(program, features, cand.trees, cand.successor, cand.ranks, **rest)
