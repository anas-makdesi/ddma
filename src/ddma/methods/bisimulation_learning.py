"""Finite bisimulations of deterministic integer programs, learned from states and proven by a
solver (Abate, Giacobbe and Schnitzer 2024).

Source: `abate2024bisimulation` ("Bisimulation Learning", CAV 2024, read in full as arXiv
2405.15723v1 on 2026-12-23). Theory register: R-0117.

**System.** A deterministic transition system (Def. 1) with states :math:`S \\subseteq
\\mathbb{Z}^n`, successor function :math:`T` and atomic propositions given by predicates (eq.
(8)): :class:`~ddma.methods.integer_program.IntegerProgram`.

**Abstraction.** A classifier :math:`f : S \\to C` into finitely many classes, a function
:math:`g : C \\to C` and one ranking function :math:`h_c` per class such that for all
:math:`s \\in S` and :math:`c \\ne d` (Thm. 3, conditions (2) and (3))

.. math:: f(s) = c \\wedge g(c) = d \\Rightarrow f(T(s)) = d \\vee [f(T(s)) = c \\wedge h_c(s) >
   h_c(T(s))], \\qquad f(s) = c \\wedge f(T(s)) = d \\Rightarrow g(c) = d.

Then "same class" is a *stutter-insensitive bisimulation* (Def. 6): from every state of a class
with :math:`g(c) \\ne c` the run leaves to :math:`g(c)` after finitely many steps, and from every
state of a class with :math:`g(c) = c` it never leaves. The quotient has the classes as states
and :math:`g` as its only transition, and it satisfies the same formulas of linear temporal
logic without the next operator (Thm. 1). With ``strong=True`` the class of :math:`T(s)` is
:math:`g(f(s))` at every state (Remark 3: constant ranking functions), an ordinary bisimulation,
which also keeps the next operator.

**Templates** (Sec. 4.2). :math:`f` first reads the propositions of the state, then a binary
decision tree of that observation with affine tests :math:`w^\\top \\varphi(s) + w_0 \\ge 0`;
:math:`h_c(s) = \\eta^\\top \\varphi(s) + \\eta_0`. The features :math:`\\varphi(s)` are the
variables unless others are given (for nonlinear programs).

**Learning loop** (Sec. 4.1, Fig. 6). The learner asks the solver Z3 for parameters that meet
the two conditions at the sampled states; the verifier asks Z3 for a state of :math:`S` that
violates them; that state joins the samples. When the samples cannot be met, the template grows.

**What ddma does its own way** (R-0117, items 4 to 6; the method page says why).

- The paper's :math:`h_c` maps into :math:`\\mathbb{N}`; an affine function does not. ddma asks
  :math:`h_c(s) \\ge 0` where the run stays in the class, and proves it with the rest.
- One tree per observation, whose leaves choose their class, so two leaves can share a class.
- All parameters are integers in a finite box, which grows with the template. So every stage
  ends when the solver decides its questions; the whole search need not (paper, Sec. 5.2,
  Limitations: some systems have no finite bisimulation).
- Only the observations whose samples are in conflict get a larger template.
- Classes without a state are removed; each remaining class has a proven member state.

The verifier's answer "no violating state" is the proof. When Z3 answers "unknown" (it can with
products of variables), nothing is claimed."""

from __future__ import annotations

import contextlib
import gc
import itertools
import math
import operator
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from ..core import Citation, Guarantee
from ..core.goal.ltl import Formula, parse_ltl
from ..core.guarantee.guarantees import Assumption
from .integer_program import IntegerProgram, SolverUndecided, _z3, feature_values

__all__ = [
    "LTLVerdict",
    "LearnedBisimulation",
    "LearningFailed",
    "ObservationTree",
    "StutterBisimulation",
    "learn_bisimulation",
]

PAPER = "abate2024bisimulation"
#: (depth of the tree, number of classes) tried one after the other for one observation
SIZES = ((0, 1), (1, 2), (2, 2), (2, 3), (2, 4), (3, 4), (3, 6), (3, 8))
#: (largest weight, largest constant term) of the parameters, tried one after the other
BUDGETS = ((1, 16), (2, 256), (8, 65536), (8, 2**32))

#: The learner starts afresh with another seed after this many steps of Z3 (its "resource count",
#: about 5 to 25 seconds), then after twice as many, and so on, at most ``MOST_STARTS`` times.
PATIENCE = 25_000_000
MOST_STARTS = 7


class LearningFailed(RuntimeError):
    """No bisimulation was found within the limits (one may still exist)."""


# ----------------------------------------------------------------------------- the result


@dataclass(frozen=True)
class ObservationTree:
    """The decision tree of one observation: a full binary tree of ``depth`` levels.
    ``weights[k]`` (one integer per feature) and ``offsets[k]`` are the test :math:`w^\\top
    \\varphi(s) + w_0 \\ge 0` of node ``k`` (root 0; the children of ``k`` are ``2k + 1`` for yes
    and ``2k + 2`` for no); ``leaves`` gives the class of every leaf, yes-branches first.
    ``reached`` says which leaves have a state at all (used to shorten texts, empty when not
    computed)."""

    observation: frozenset
    depth: int
    weights: tuple
    offsets: tuple
    leaves: tuple
    reached: tuple = ()

    def leaf(self, phi) -> int:
        """The class of a state with feature values ``phi`` and this observation."""
        k = 0
        for _ in range(self.depth):
            yes = _affine(self.weights[k], self.offsets[k], phi) >= 0
            k = 2 * k + (1 if yes else 2)
        return self.leaves[k - (2**self.depth - 1)]


@dataclass(frozen=True, eq=False)
class StutterBisimulation:
    """Claim: "same class" is a stutter-insensitive bisimulation of the program
    (`abate2024bisimulation`, Def. 6), so program and quotient satisfy the same formulas of
    linear temporal logic without the next operator (Thm. 1); with ``strong`` it is a
    bisimulation, and the next operator is kept too. For programs with several successors
    (`abate2025branching`, Def. 4, Thm. 1) the formulas are those of CTL* without the next
    operator."""

    strong: bool = False
    kind: str = field(default="stutter_bisimulation", init=False)

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "claim", "kind": self.kind, "strong": bool(self.strong)}


@dataclass(frozen=True)
class LTLVerdict:
    """Answer to a temporal formula. ``holds``: every run from an initial state satisfies it.
    ``classes``: for each class, whether its states satisfy it (for all states of the class at
    once, in both directions). ``counterexample``: an initial state whose run violates the
    formula, or None."""

    formula: str
    holds: bool
    classes: tuple
    counterexample: tuple | None


class ClassifiedStates:
    """What records of learned classes share: the classifier :math:`f` as ``trees`` over the
    observations of ``program`` with ``features``, and one entry of ``successor`` per class."""

    @property
    def n_classes(self) -> int:
        """The number of classes."""
        return len(self.successor)

    def class_of(self, x) -> int:
        """:math:`f(x)`, computed in exact integer arithmetic."""
        x = self.program._state(x)
        if not self.program.in_domain(x):
            raise ValueError(f"{x} lies outside the state set of {self.program.name}")
        obs = self.program.observation(x)
        phi = feature_values(self.features, x)
        for tree in self.trees:
            if tree.observation == obs:
                return tree.leaf(phi)
        raise ValueError(f"no state has the observation {set(obs)}")  # pragma: no cover

    def region(self, classes):
        """The states of the given classes (numbers) as a Z3 term over the variables of the
        program (:meth:`IntegerProgram.terms`), valid inside :math:`S`."""
        v = _Verifier(self.program, self.features, False, 60.0)
        return v.z3.Or([v.inside(self, int(c)) for c in classes])

    def _check_trees(self, per_class) -> None:
        """Every leaf is a class of the record, a class has the observation of its only tree, and
        the lists ``per_class`` have one entry per class."""
        n = self.n_classes
        per_class = (*per_class, self.observations, self.members, self.initial_members)
        if any(len(v) != n for v in per_class):
            raise ValueError(f"the record does not have {n} entries for its {n} classes")
        if len({t.observation for t in self.trees}) != len(self.trees):
            raise ValueError("two trees have the same observation")
        owner = {}
        for t in self.trees:
            nodes, leaves = 2**t.depth - 1, 2**t.depth
            if (len(t.weights), len(t.offsets), len(t.leaves)) != (nodes, nodes, leaves):
                raise ValueError(f"a tree of depth {t.depth} needs {nodes} tests, {leaves} leaves")
            for c in t.leaves:
                if owner.setdefault(c, t.observation) != t.observation:
                    raise ValueError(f"class {c} has states with different observations")
        if set(owner) != set(range(n)):
            raise ValueError(f"the trees must name exactly the classes 0..{n - 1}")
        for c in range(n):
            if frozenset(self.observations[c]) != owner[c]:
                raise ValueError(f"class {c} does not have the observation of its tree")

    def _prove_classes(self, v, cand) -> None:
        """What :meth:`verify` asks the verifier ``v`` about the numbers ``cand``."""
        v.check_observations([t.observation for t in self.trees])
        for c in range(self.n_classes):
            bad = v.violation(cand, c)
            if bad is not None:
                raise ValueError(f"class {c} violates the conditions at {bad}")
            if self.class_of(self.members[c]) != c:
                raise ValueError(f"{self.members[c]} is not in class {c}")
            m = self.initial_members[c]
            if m is None:
                if v.member(cand, c, initial=True) is not None:
                    raise ValueError(f"class {c} has an initial state that is not recorded")
            elif not self.program.is_initial(m) or self.class_of(m) != c:
                raise ValueError(f"{m} is not an initial state of class {c}")

    def describe(self) -> str:
        """The classes as text: observation, tests on the way to each leaf, next class."""
        names = _feature_names(self.program, self.features)
        lines = []
        for c in range(self.n_classes):
            where = []
            for tree in self.trees:
                if c in tree.leaves:
                    where += [p for p in _paths(tree, c, names)]
            obs = ", ".join(sorted(self.observations[c])) or "none"
            lines.append(f"class {c} [{obs}]: {' or '.join(where)}; {self._then(c)}")
        return "\n".join(lines)


@dataclass(frozen=True, eq=False)
class LearnedBisimulation(ClassifiedStates):
    """A proven finite bisimulation of a program.

    - ``trees``: one :class:`ObservationTree` per observation that occurs in :math:`S`.
    - ``successor``: :math:`g`, the class that follows each class; ``successor[c] == c`` means
      that runs stay in ``c`` for ever.
    - ``rank_weights``, ``rank_offsets``: :math:`\\eta` and :math:`\\eta_0` of :math:`h_c` (zeros
      where not used).
    - ``observations``: the propositions that hold in each class.
    - ``members``: one state of each class; ``initial_members``: one initial state, or None when
      the class has none.
    - ``strong``: the bisimulation keeps every single step.
    - ``samples``: the states the parameters were learned from; ``rounds``: learner calls;
      ``seconds``: time of the whole search.
    """

    program: IntegerProgram
    features: Callable | None
    trees: tuple
    successor: tuple
    rank_weights: tuple
    rank_offsets: tuple
    observations: tuple
    members: tuple
    initial_members: tuple
    strong: bool
    samples: tuple
    rounds: int
    seconds: float

    def rank(self, x) -> int:
        """:math:`h_c(x)` with :math:`c = f(x)`."""
        x = self.program._state(x)
        c = self.class_of(x)
        return _affine(self.rank_weights[c], self.rank_offsets[c], feature_values(self.features, x))

    # ------------------------------------------------------------------ temporal logic
    def check(self, formula) -> LTLVerdict:
        """Decide a formula of linear temporal logic over the propositions of the program (text
        for :func:`ddma.core.parse_ltl` or a :class:`ddma.core.Formula`) for the program. The
        next operator ``X`` is refused unless the bisimulation is strong (Thm. 1). Each class has
        one run in the quotient, so the formula is evaluated by fixed points along :math:`g`."""
        f = parse_ltl(formula) if isinstance(formula, str) else formula
        unknown = f.atoms() - set(self.program.labels)
        if unknown:
            raise ValueError(f"unknown propositions {sorted(unknown)}")
        if not self.strong and _uses_next(f):
            raise ValueError(
                "a stutter-insensitive bisimulation does not keep the next operator X "
                "(Thm. 1); learn one with strong=True"
            )
        ok = _along_quotient(f, self.successor, self.observations)
        bad = [m for m, o in zip(self.initial_members, ok) if m is not None and not o]
        return LTLVerdict(str(f), not bad, tuple(bool(o) for o in ok), bad[0] if bad else None)

    # ------------------------------------------------------------------ proof and record
    def verify(self, timeout: float = 60.0) -> None:
        """Prove the conditions of Thm. 3 again, from the stored numbers only, together with the
        observations, one member state and one initial state per class. Raises ``ValueError``
        with a violating state, :class:`~ddma.methods.integer_program.SolverUndecided` when Z3
        cannot tell."""
        self._check_shape()
        self.program.check_domain(timeout)
        self.program.compare_readings(self.members, self.features)
        v = _Verifier(self.program, self.features, self.strong, timeout)
        cand = _Candidate(self.trees, self.successor, self.rank_weights, self.rank_offsets)
        self._prove_classes(v, cand)

    def _check_shape(self) -> None:
        """The premises of Thm. 3 that need no solver: every leaf and every next class is a class
        of the record, and a class has the observation of its only tree."""
        if not self.program.deterministic:
            raise ValueError(f"{self.program.name} has several successors per state")
        rows = [self.rank_offsets, *self.rank_weights]
        rows += [v for t in self.trees for v in (t.offsets, *t.weights)]
        if not all(isinstance(v, (int, np.integer)) for row in rows for v in row):
            raise ValueError("the parameters of a record are integers")
        self._check_trees((self.rank_weights, self.rank_offsets))
        if not set(self.successor) <= set(range(self.n_classes)):
            n = self.n_classes
            raise ValueError(f"the next classes must name exactly the classes 0..{n - 1}")

    def guarantee(self) -> Guarantee:
        """The guarantee: :class:`StutterBisimulation`, proven by the solver for every state of
        :math:`S` in unbounded integer arithmetic."""
        return Guarantee(
            StutterBisimulation(self.strong),
            assumptions=(
                Assumption(
                    "integer_program",
                    "the system is the given deterministic program on mathematical integers "
                    "(no overflow)",
                ),
                Assumption("solver", "the answers 'unsatisfiable' of the solver Z3 are correct"),
            ),
            sources=(Citation(PAPER, "Thm. 3 (conditions), Thm. 1 (temporal logic)"),),
            results=("R-0117",),
            note="ranking functions are bounded below where the run stays in the class, which "
            "gives the paper's functions into the natural numbers (R-0117, item 4)",
        )

    def finite_transitions(self):
        """The quotient as a :class:`ddma.core.DeterministicTransitions` with one input."""
        from ..core.finite_model.finite import DeterministicTransitions

        return DeterministicTransitions(np.array(self.successor, np.intp)[:, None])

    def _then(self, c) -> str:
        g = self.successor[c]
        return "stays for ever" if g == c else f"goes to class {g}"


def _affine(weights, offset, phi):
    exact = operator.index  # Python integers do not overflow; a fraction raises
    return sum((exact(w) * p for w, p in zip(weights, phi) if w), 0) + exact(offset)


def _feature_names(program, features) -> tuple:
    if features is None:
        return program.variables
    return tuple(str(v) for v in features(program.terms()["x"]))


def _paths(tree: ObservationTree, c: int, names) -> list:
    """The tests on the way to each leaf of class ``c`` that has a state. A test that every
    state answers in the same way is left out."""
    reached = tree.reached or (True,) * len(tree.leaves)
    out = []
    for i, k in enumerate(tree.leaves):
        if k != c or not reached[i]:
            continue
        tests, node = [], 0
        for level in reversed(range(tree.depth)):
            no = (i >> level) & 1
            other = ((i >> level) ^ 1) << level  # first leaf on the other side of this test
            if any(reached[other : other + 2**level]):
                text = " ".join(
                    f"{'+' if w > 0 else '-'} {'' if abs(w) == 1 else f'{abs(w)}*'}{n}"
                    for w, n in zip(tree.weights[node], names)
                    if w
                ).removeprefix("+ ")
                tests.append(f"{text} {'<' if no else '>='} {-tree.offsets[node]}")
            node = 2 * node + 1 + no
        out.append("(" + " and ".join(tests) + ")" if tests else "all")
    return list(dict.fromkeys(out))


def _uses_next(f: Formula) -> bool:
    return f.op == "X" or any(_uses_next(a) for a in f.args)


def _along_quotient(f: Formula, g, obs) -> list:
    """Truth of ``f`` on the only run from each class of the quotient."""
    n = len(g)
    if f.op in ("true", "false"):
        return [f.op == "true"] * n
    if f.op == "ap":
        return [f.name in o for o in obs]
    a = [_along_quotient(v, g, obs) for v in f.args]
    if f.op == "not":
        return [not v for v in a[0]]
    if f.op == "X":
        return [a[0][g[c]] for c in range(n)]
    two = {
        "and": lambda p, q: p and q,
        "or": lambda p, q: p or q,
        "implies": lambda p, q: (not p) or q,
        "equiv": lambda p, q: p == q,
        "xor": lambda p, q: p != q,
    }
    if f.op in two:
        return [two[f.op](p, q) for p, q in zip(*a)]

    def until(p, q, start):  # least (start False) or greatest fixed point of q or (p and next)
        z = [start] * n
        for _ in range(n + 1):
            z = [q[c] or (p[c] and z[g[c]]) for c in range(n)]
        return z

    yes = [True] * n
    if f.op == "F":
        return until(yes, a[0], False)
    if f.op == "G":
        return until(a[0], [False] * n, True)
    p, q = a
    if f.op == "U":
        return until(p, q, False)
    if f.op == "W":
        return until(p, q, True)
    release = [x and y for x, y in zip(p, q)]  # p R q = q W (p and q); p M q = q U (p and q)
    return until(q, release, f.op == "R")


# ----------------------------------------------------------------------------- the solver side


@dataclass(frozen=True)
class _Candidate:
    trees: tuple
    successor: tuple
    rank_weights: tuple
    rank_offsets: tuple


class _Verifier:
    """Questions to Z3 about a candidate, over all states of the program. ``timeout``: seconds
    per question, or a function that returns them (and may raise when no time is left)."""

    def __init__(self, program, features, strong, timeout):
        z3 = _z3()
        self.z3, self.program, self.strong = z3, program, strong
        t = program.terms()
        self.x = t["x"]
        self.phi, self.labels = feature_values(features, self.x), t["labels"]
        self.after = [  # features and labels of every successor
            (
                feature_values(features, y),
                {k: z3.substitute(v, *zip(self.x, y)) for k, v in t["labels"].items()},
            )
            for y in t["steps"]
        ]
        self.initial = t["initial"]
        self.solver = z3.Solver()
        self.seconds = timeout if callable(timeout) else lambda: timeout
        self.solver.add(t["domain"])

    def ask(self, *conditions):
        """A state with the conditions, None when there is none."""
        z3, s = self.z3, self.solver
        s.set("timeout", max(1, math.ceil(1000 * self.seconds())))
        s.push()
        try:
            s.add(*conditions)
            r = s.check()
            if r == z3.unsat:
                return None
            if r != z3.sat:
                self.seconds()  # says so when the whole search is out of time
                raise SolverUndecided(
                    f"{self.program.name}: Z3 cannot decide a question ({s.reason_unknown()})"
                )
            m = s.model()
            return tuple(m.eval(v, model_completion=True).as_long() for v in self.x)
        finally:
            s.pop()

    def observed(self, obs, labels=None):
        """The term "the propositions that hold are exactly ``obs``"."""
        labels = self.labels if labels is None else labels
        z3 = self.z3
        return z3.And([t if k in obs else z3.Not(t) for k, t in labels.items()])

    def observations(self) -> list:
        """All observations that occur in :math:`S`, each with one state."""
        out, seen = [], []
        while (x := self.ask(*seen)) is not None:
            obs = self.program.observation(x)
            if any(obs == o for o, _ in out):
                raise ValueError(
                    f"{self.program.name}: a proposition differs at {x} between numbers and solver "
                    "terms; use ite, both, either and negate in place of if, and, or, not"
                )
            out.append((obs, x))
            seen.append(self.z3.Not(self.observed(obs)))
        return out

    def check_observations(self, observations) -> None:
        x = self.ask(*(self.z3.Not(self.observed(o)) for o in observations))
        if x is not None:
            raise ValueError(f"the state {x} has an observation without a tree")

    def inside(self, cand, c: int, successor: int | None = None):
        """The term :math:`f(s) = c`, or :math:`f(\\sigma_i(s)) = c` with ``successor`` the
        number :math:`i` of a successor function (from 0)."""
        z3 = self.z3
        phi, labels = (self.phi, self.labels) if successor is None else self.after[successor]
        out = []
        for tree in cand.trees:
            if c not in tree.leaves:
                continue
            tests = [_affine(w, o, phi) for w, o in zip(tree.weights, tree.offsets)]
            tests = [t >= 0 if not isinstance(t, int) else z3.BoolVal(t >= 0) for t in tests]

            def reach(node, level, tree=tree, tests=tests):
                if level == tree.depth:
                    return z3.BoolVal(tree.leaves[node - (2**tree.depth - 1)] == c)
                yes = reach(2 * node + 1, level + 1)
                no = reach(2 * node + 2, level + 1)
                return z3.If(tests[node], yes, no)

            out.append(z3.And(self.observed(tree.observation, labels), reach(0, 0)))
        return z3.Or(out)

    def reached(self, tree) -> tuple:
        """For every leaf of a tree, whether some state ends there; empty when undecided (only
        texts use it)."""
        z3, out = self.z3, []
        tests = [_affine(w, o, self.phi) for w, o in zip(tree.weights, tree.offsets)]
        for i in range(len(tree.leaves)):
            way, node = [self.observed(tree.observation)], 0
            for level in reversed(range(tree.depth)):
                no = (i >> level) & 1
                way.append(tests[node] < 0 if no else tests[node] >= 0)
                node = 2 * node + 1 + no
            try:
                out.append(self.ask(z3.And(way)) is not None)
            except (SolverUndecided, LearningFailed):
                return ()
        return tuple(out)

    def _violated(self, cand, c):
        z3 = self.z3
        d = cand.successor[c]
        ok = [self.inside(cand, d, successor=0)]
        if d != c and not self.strong:
            now = _affine(cand.rank_weights[c], cand.rank_offsets[c], self.phi)
            then = _affine(cand.rank_weights[c], cand.rank_offsets[c], self.after[0][0])
            ok.append(z3.And(self.inside(cand, c, successor=0), now >= 0, now > then))
        return z3.And(self.inside(cand, c), z3.Not(z3.Or(ok)))

    def violation(self, cand, c, *where):
        """A state of class ``c`` that violates the conditions of Thm. 3, or None (proven)."""
        return self.ask(self._violated(cand, c), *where)

    def extremes(self, cand, c, bad, weights, limit):
        """Two violating states of class ``c``, about as far as possible from ``bad`` in the
        directions ``weights`` and ``-weights`` (at most ``limit`` away). They only speed up the
        search, so an undecided question ends it here."""
        violated, out = self._violated(cand, c), []
        for w in (weights, tuple(-v for v in weights)):
            value = _affine(w, 0, self.x)
            best, reach, gap = bad, int(_affine(w, 0, bad)), 1
            growing = True
            while gap and gap <= limit:
                try:
                    x = self.ask(violated, value >= reach + gap)
                except SolverUndecided:
                    break
                if x is None:
                    growing = False
                else:
                    best, reach = x, int(_affine(w, 0, x))
                gap = 2 * gap if growing else gap // 2
            out.append(best)
        return out

    def member(self, cand, c, initial=False):
        """A state (an initial state) of class ``c``, or None (proven)."""
        return self.ask(self.inside(cand, c), *([self.initial] if initial else []))

    def near(self, r):
        """All variables at most ``r`` in absolute value."""
        return self.z3.And([self.z3.And(v >= -r, v <= r) for v in self.x])

    def far(self, r):
        """Some variable larger than ``r`` in absolute value."""
        return self.z3.Or([self.z3.Or(v < -r, v > r) for v in self.x])


class _Learner:
    """Parameters that meet the conditions at the samples, for one template size and one box of
    parameters."""

    def __init__(self, program, features, strong, sizes, budget, seed, timeout):
        z3 = _z3()
        self.z3, self.program, self.features, self.strong = z3, program, features, strong
        self.sizes, self.budget = sizes, budget
        s = self.solver = z3.Solver()
        s.set("timeout", max(1, math.ceil(1000 * timeout)))
        s.set("random_seed", int(seed))
        s.set("core.minimize", True)
        self.bounded = z3.Bool("bounded")
        n_phi = len(feature_values(features, (0,) * program.dim))
        W, B = budget

        def parameter(name, bound):
            p = z3.Int(name)
            s.add(z3.Implies(self.bounded, z3.And(p >= -bound, p <= bound)))
            return p

        self.classes = []  # (observation, index inside it)
        self.w, self.w0, self.leaf, self.first = {}, {}, {}, {}
        for i, (obs, (depth, k)) in enumerate(sizes.items()):
            self.first[obs] = len(self.classes)
            self.classes += [(obs, j) for j in range(k)]
            nodes, leaves = 2**depth - 1, 2**depth
            self.w[obs] = [
                [parameter(f"w{i}_{a}_{j}", W) for j in range(n_phi)] for a in range(nodes)
            ]
            self.w0[obs] = [parameter(f"o{i}_{a}", B) for a in range(nodes)]
            L = [[z3.Bool(f"l{i}_{a}_{j}") for j in range(k)] for a in range(leaves)]
            for a, row in enumerate(L):
                s.add(z3.PbEq([(b, 1) for b in row], 1))
                for j in range(1, k):  # classes are numbered in the order of the leaves
                    s.add(z3.Implies(row[j], z3.Or([L[e][j - 1] for e in range(a)])))
            self.leaf[obs] = L
        self._quotient_parameters(
            len(self.classes),
            lambda name: (
                [parameter(f"{name}_{j}", 4 * W) for j in range(n_phi)],
                parameter(name, 4 * B),
            ),
        )
        self.signature = [z3.Int(f"signature_{c}") for c in range(len(self.classes))]
        self.tracked = {}

    def _quotient_parameters(self, n, affine) -> None:
        """The unknowns besides the trees, for ``n`` classes: the next class :math:`g` and the
        ranking functions. ``affine(name)`` makes the coefficients of an affine function."""
        z3 = self.z3
        self.g = [[z3.Bool(f"g_{c}_{d}") for d in range(n)] for c in range(n)]
        for row in self.g:
            self.solver.add(z3.PbEq([(b, 1) for b in row], 1))
        ranks = [affine(f"e_{c}") for c in range(n)]
        self.eta, self.eta0 = [e for e, _ in ranks], [o for _, o in ranks]

    def _inside(self, x):
        """Class index -> term "x lies in it", for the classes of the observation of x."""
        z3, obs = self.z3, self.program.observation(x)
        phi = feature_values(self.features, x)
        depth, k = self.sizes[obs]
        tests = [
            z3.Sum([p * w for p, w in zip(phi, ws)] + [o]) >= 0
            for ws, o in zip(self.w[obs], self.w0[obs])
        ]
        L = self.leaf[obs]

        def reach(node, level, j):
            if level == depth:
                return L[node - (2**depth - 1)][j]
            return z3.If(
                tests[node], reach(2 * node + 1, level + 1, j), reach(2 * node + 2, level + 1, j)
            )

        return {self.first[obs] + j: reach(0, 0, j) for j in range(k)}

    def add(self, x, signature=None) -> None:
        """Ask for the conditions of Thm. 3 at the state ``x``, and for one signature
        (:class:`_Runs`) per class. The second is a consequence of the conditions at all states;
        it shows earlier that a template is too small."""
        z3 = self.z3
        y = self.program.step(x)
        now, then = self._inside(x), self._inside(y)
        parts = []
        for c, here in now.items():
            ok = [z3.And(there, self.g[c][d]) for d, there in then.items()]
            if c in then and not self.strong:
                ok.append(z3.And(then[c], self._falls(self.eta[c], self.eta0[c], x, y)))
            parts.append(z3.Implies(here, z3.Or(ok)))
            if signature is not None:
                parts.append(z3.Implies(here, self.signature[c] == signature))
        self._track(x, parts)

    def _falls(self, weights, offset, x, y):
        """The term "the affine function is >= 0 at ``x`` and smaller at ``y``"."""
        z3 = self.z3
        px, py = feature_values(self.features, x), feature_values(self.features, y)
        h = z3.Sum([p * e for p, e in zip(px, weights)] + [offset])
        drop = z3.Sum([(p - q) * e for p, q, e in zip(px, py, weights)] + [0])
        return z3.And(h >= 0, drop >= 1)

    def _track(self, x, parts) -> None:
        """Ask for ``parts`` under a name that says which observation the sample ``x`` has."""
        z3 = self.z3
        name = z3.Bool(f"sample_{len(self.tracked)}")
        self.tracked[str(name)] = self.program.observation(x)
        self.solver.add(z3.Implies(name, z3.And(parts)))

    def solve(self):
        """A candidate, or ``(observations in conflict, whether the box of parameters is)``."""
        z3, s = self.z3, self.solver
        r = s.check(self.bounded, *(z3.Bool(k) for k in self.tracked))
        if r == z3.unsat:
            core = [str(b) for b in s.unsat_core()]
            conflict = {}
            for b in core:
                if b in self.tracked:
                    conflict[self.tracked[b]] = conflict.get(self.tracked[b], 0) + 1
            return conflict, "bounded" in core
        if r != z3.sat:
            raise SolverUndecided(f"{self.program.name}: the learner ran out of time")
        m = s.model()

        def num(p):
            return m.eval(p, model_completion=True).as_long()

        def pick(row):
            return next(j for j, b in enumerate(row) if z3.is_true(m.eval(b, True)))

        trees = tuple(
            ObservationTree(
                obs,
                depth,
                tuple(tuple(num(v) for v in ws) for ws in self.w[obs]),
                tuple(num(v) for v in self.w0[obs]),
                tuple(self.first[obs] + pick(row) for row in self.leaf[obs]),
            )
            for obs, (depth, _) in self.sizes.items()
        )
        return self._candidate(trees, num, pick)

    def _candidate(self, trees, num, pick):
        """The numbers of a solution; ``num`` reads a parameter, ``pick`` the true entry of a
        row."""
        return _Candidate(
            trees,
            tuple(pick(row) for row in self.g),
            tuple(tuple(num(v) for v in e) for e in self.eta),
            tuple(num(v) for v in self.eta0),
        )


# ----------------------------------------------------------------------------- the loop


def _start_samples(program, n: int, radius: int, rng) -> list:
    """The states of :math:`S` with small values, then random ones."""
    out = []
    grid = itertools.product(sorted(range(-3, 4), key=abs), repeat=min(program.dim, 4))
    rest = (0,) * max(0, program.dim - 4)
    for p in itertools.islice(grid, 3000):
        if len(out) >= n // 2:
            break
        if program.in_domain(p + rest):
            out.append(p + rest)
    for p in rng.integers(-radius, radius + 1, size=(40 * n, program.dim)).tolist():
        if len(out) >= n:
            break
        if program.in_domain(p):
            out.append(tuple(p))
    return list(dict.fromkeys(out))


class _Runs:
    """Runs of the program from given states, for more samples and for signatures.

    The *signature* of a state whose run comes to rest (reaches a state that repeats itself) is
    the list of its observations in order, repetitions left out. Related states have the same
    signature (Def. 6), so states with different signatures need different classes."""

    def __init__(self, program, radius: int = 2**32, steps: int = 20_000):
        self.program, self.radius, self.steps = program, radius, steps
        self.known: dict = {}
        self.numbers: dict = {}

    left = staticmethod(lambda: None)  # called now and then; raises when the time is up

    def expected(self) -> dict:
        """Observation -> number of classes to begin with (nothing known here: one each)."""
        return {}

    def follow(self, x) -> tuple:
        """``(states, signature)``: some states of the run (the next one, one half way, the last
        one, both sides of the first changes of the observation), and the number of the
        signature or None. After every run that does not come to rest, later ones are followed
        for fewer steps; after every other run for more."""
        if x in self.known:
            return self.known[x]
        step, observe = self.program.steps[0], self.program.observation
        run, seen, marks = [x], [observe(x)], []
        rests, anchor = False, x
        while len(run) <= self.steps:
            y = tuple(step(run[-1]))
            if y == run[-1]:
                rests = True
                break
            if y == anchor or max(abs(v) for v in y) > self.radius:  # a cycle, or too large
                break
            run.append(y)
            if len(run) & (len(run) - 1) == 0:
                anchor = y
            obs = observe(y)
            if obs != seen[-1]:
                seen.append(obs)
                marks += run[-2:] if len(marks) < 16 else []
        if rests:
            self.steps = min(2 * self.steps, 20_000)
        elif len(run) > self.steps:
            self.steps = max(self.steps // 2, 50)
        states = [run[min(1, len(run) - 1)], run[len(run) // 2], run[-1], *marks]
        number = self.numbers.setdefault(tuple(seen), len(self.numbers)) if rests else None
        self.known[x] = (states, number)
        return self.known[x]


def _renumbered(trees, new, verifier) -> tuple:
    """The trees with the class numbers ``new`` (old to new, without the empty classes)."""
    return tuple(
        ObservationTree(
            t.observation,
            t.depth,
            t.weights,
            t.offsets,
            # a leaf of an empty class is reached by no state: give it any class of the tree
            tuple(new.get(c, next(new[e] for e in t.leaves if e in new)) for c in t.leaves),
            verifier.reached(t),
        )
        for t in trees
    )


def _compress(cand: _Candidate, program, verifier, strong):
    """Drop the classes without a state and renumber the others."""
    members = [verifier.member(cand, c) for c in range(len(cand.successor))]
    keep = [c for c, m in enumerate(members) if m is not None]
    new = {c: i for i, c in enumerate(keep)}
    trees = _renumbered(cand.trees, new, verifier)
    uses_rank = [not strong and cand.successor[c] != c for c in keep]
    zero = (0,) * len(cand.rank_weights[0])
    return _Candidate(
        trees,
        tuple(new[cand.successor[c]] for c in keep),
        tuple(cand.rank_weights[c] if u else zero for c, u in zip(keep, uses_rank)),
        tuple(cand.rank_offsets[c] if u else 0 for c, u in zip(keep, uses_rank)),
    ), tuple(members[c] for c in keep)


def learn_bisimulation(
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
) -> LearnedBisimulation:
    """Learn and prove a finite bisimulation of a deterministic program (Sec. 4.1, Fig. 6).

    - ``strong``: keep every single step instead of forgetting repeated observations.
    - ``features``: function of the state that returns the terms the tests and ranking functions
      are affine in (default: the variables), e.g. ``lambda x: (x[0], x[1], x[0] * x[1])``;
      written by the rules of :class:`~ddma.methods.integer_program.IntegerProgram`.
    - ``samples``: states to start from, besides ``n_samples`` small and random ones.
    - ``sizes``: the pairs (depth, number of classes) an observation goes through;
      ``budgets``: the pairs (largest weight, largest constant term), tried in this order for
      each size.
    - ``seed``: for the random samples and Z3; ``time_limit``: seconds for the whole search;
      ``query_timeout``: seconds for one question to Z3; ``log``: called with progress lines.
      As long as neither limit is reached, the search does not depend on the machine's speed
      (Z3 keeps a state, so a second search in the same process can take another path).

    Returns a proven :class:`LearnedBisimulation`. Raises :class:`LearningFailed` when the sizes
    or the time run out, and :class:`~ddma.methods.integer_program.SolverUndecided` when Z3
    cannot decide whether a candidate is right. The bisimulation need not be the coarsest one."""
    if not program.deterministic:
        raise ValueError(
            "bisimulation learning of Abate et al. 2024 is for deterministic programs "
            f"({program.name} has {len(program.steps)} successors per state)"
        )
    cand, rest = search_bisimulation(
        program, _Verifier, _Learner, _Runs, _compress, strong=strong, features=features,
        samples=samples, n_samples=n_samples, sizes=sizes, budgets=budgets, seed=seed,
        time_limit=time_limit, query_timeout=query_timeout, log=log,
    )  # fmt: skip
    return LearnedBisimulation(
        program, features, cand.trees, cand.successor, cand.rank_weights, cand.rank_offsets, **rest
    )


@contextlib.contextmanager
def _collection_paused():
    """No cyclic garbage collection meanwhile. Z3 reuses the numbers of freed terms, and its path
    depends on them, so the moment at which Python frees terms must not change between two runs
    (it depends on Python's random hashes of strings)."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


@_collection_paused()
def search_bisimulation(
    program, verifier_class, learner_class, runs_class, compress, *, strong, features, samples,
    n_samples, sizes, budgets, seed, time_limit, query_timeout, log,
):  # fmt: skip
    """The loop of :func:`learn_bisimulation` (same arguments there), for any conditions: what a
    candidate must meet is in the learner and the verifier. Returns the proven candidate and the
    other fields of a record."""
    start = time.perf_counter()
    say = log or (lambda line: None)

    def left():
        rest = time_limit - (time.perf_counter() - start)
        if rest <= 0:
            raise LearningFailed(
                f"{program.name}: no bisimulation within {time_limit:g} s ({len(data)} samples)"
            )
        return min(rest, query_timeout)

    data: dict = {}
    try:
        program.check_domain(left())
    except SolverUndecided:
        left()  # out of time: LearningFailed
        raise
    verifier = verifier_class(program, features, strong, left)
    observed = verifier.observations()
    if not observed:
        raise ValueError(f"{program.name} has no state")
    level = {obs: 0 for obs, _ in observed}
    for x in itertools.chain((x for _, x in observed), samples):
        x = program._state(x)
        if not program.in_domain(x):
            raise ValueError(f"the sample {x} lies outside the state set")
        data[x] = None
    rng = np.random.default_rng(seed)
    for x in _start_samples(program, int(n_samples), 50, rng):
        data[x] = None
    runs = runs_class(program)
    runs.left = left
    for x in list(data)[:12]:
        data.update(dict.fromkeys(runs.follow(x)[0]))
    program.compare_readings(data, features)
    for obs, k in runs.expected().items():  # the first template that is large enough
        level[obs] = next((i for i, (_, most) in enumerate(sizes) if most >= k), len(sizes) - 1)
    stage, rounds, starts, tried = 0, 0, 0, 0.0
    while True:  # one template and one box of parameters
        sizes_now = {obs: sizes[k] for obs, k in level.items()}
        say(f"sizes {list(sizes_now.values())}, parameters up to {budgets[stage]}")
        learner = learner_class(program, features, strong, sizes_now, budgets[stage], seed, left())
        for x in data:
            left()
            learner.add(x, runs.follow(x)[1])
        while True:
            wait = min(left(), max(query_timeout - tried, 0.001))
            learner.solver.set("timeout", max(1, math.ceil(1000 * wait)))
            # when to start afresh is counted in Z3's own steps, not in seconds, so that the
            # search takes the same path on a slow machine; 0 means no limit
            learner.solver.set("rlimit", PATIENCE * 2**starts if starts < MOST_STARTS else 0)
            rounds += 1
            asked = time.perf_counter()
            try:
                cand = learner.solve()
            except SolverUndecided:
                left()
                tried += time.perf_counter() - asked
                if tried < query_timeout and starts < MOST_STARTS:  # a fresh start is often fast
                    starts, seed = starts + 1, seed + 1
                    cand = None
                    break
                if stage + 1 == len(budgets):
                    raise
                cand = {}, True  # try the next box of parameters
            if isinstance(cand, tuple):  # no candidate: the conflict
                break
            new = {}
            radius = 4 * budgets[stage][1]
            undecided = None
            for c in range(len(cand.successor)):
                for where in (verifier.near(8), None, verifier.far(radius)):
                    try:
                        bad = verifier.violation(cand, c, *(() if where is None else (where,)))
                    except SolverUndecided as e:
                        undecided = e if where is None else undecided
                        continue
                    if bad is not None:
                        new[bad] = None
                    elif where is None:  # proven
                        break
                    if bad is not None and where is None:
                        w = tuple(rng.integers(-1, 2, size=program.dim).tolist())
                        w = w if any(w) else (1,) * program.dim
                        new.update(dict.fromkeys(verifier.extremes(cand, c, bad, w, radius)))
            if undecided is not None and not new:
                raise undecided
            if not new:
                cand, members = compress(cand, program, verifier, strong)
                obs = tuple(program.observation(m) for m in members)
                initial = tuple(verifier.member(cand, c, initial=True) for c in range(len(members)))
                rest = {
                    "observations": obs,
                    "members": members,
                    "initial_members": initial,
                    "strong": strong,
                    "samples": tuple(data),
                    "rounds": rounds,
                    "seconds": time.perf_counter() - start,
                }
                return cand, rest
            if all(x in data for x in new):  # the learner met the conditions there
                raise ValueError(
                    f"{program.name}: numbers and solver terms differ near {next(iter(new))}"
                )
            for x in list(new)[:2]:
                new.update(dict.fromkeys(runs.follow(x)[0]))
            program.compare_readings(new, features)
            say(f"  round {rounds}: {len(new)} violating states, e.g. {next(iter(new))}")
            for x in new:
                left()
                data[x] = None
                learner.add(x, runs.follow(x)[1])
        if cand is None:
            continue
        conflict, bounded = cand
        starts, tried = 0, 0.0
        if bounded and stage + 1 < len(budgets):
            stage += 1
            continue
        stage = 0
        grow = [o for o in conflict if level[o] + 1 < len(sizes)]
        if not grow:
            raise LearningFailed(
                f"{program.name}: the {len(data)} samples need a larger template than {sizes[-1]} "
                f"or larger parameters than {budgets[-1]}"
            )
        obs = min(grow, key=lambda o: (level[o], -conflict[o]))
        level[obs] += 1
