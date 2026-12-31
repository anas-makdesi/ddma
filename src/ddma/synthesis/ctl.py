"""Formulas of computation tree logic (CTL) on finite transition systems.

A CTL formula speaks about the tree of all runs from a state: ``A [ a U b ]`` "every run gets to
``b``, and until then stays in ``a``", ``EF b`` "some run gets to ``b``", ``AG a`` "no run ever
leaves ``a``" ([baier2008principles], Defs. 6.1, 6.4). :func:`check_ctl` sorts the states of a
finite transition system, all inputs being branches of the tree.

**A graph that is the system** (``exact=True``): the usual fixed points ([baier2008principles],
Thm. 6.23), every state satisfies the formula or not.

**A graph that is an abstraction** (default): each edge says only that some state of one cell *may*
go to the other. Then "for all runs" can be proven and "for some run" cannot be read off the graph:
an edge may belong to other states of the cell than the one the run is in. So a state is in ``yes``
when every concrete state of its cell satisfies the formula, in ``no`` when none does, else
undecided (R-0118, item 3). ``E`` is proven only where ``A`` is, as every state has some run; this
also holds with several inputs, although there one input could be enough. In a
cell with two successors ``EX`` of one of them is undecided, and ``AX`` of the pair is proven.

**Progress.** An abstraction has loops that no run follows for ever. Progress facts
(:class:`ddma.core.ProgressFact`) rule them out in the until formulas.

**Syntax** (that of NuSMV): names (``obs`` or ``"obs"``), ``true``, ``false``, ``!``, ``&``, ``|``,
``=>`` or ``->`` (lowest), parentheses, ``AX a``, ``EX a``, ``AF a``, ``EF a``, ``AG a``, ``EG a``,
``A [ a U b ]``, ``E [ a U b ]``.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.finite_model.finite import ExplicitTransitions, as_finite
from ..core.goal.progress import ProgressFact
from ..core.guarantee.guarantees import Guarantee
from ..core.relation.goals import tree_goal_needs

__all__ = ["CTLCheck", "CTLFormula", "check_ctl", "parse_ctl"]

_ARITY = {
    "true": 0, "false": 0, "ap": 0, "not": 1, "and": 2, "or": 2,
    "AX": 1, "EX": 1, "AU": 2, "EU": 2,
}  # fmt: skip


@dataclass(frozen=True)
class CTLFormula:
    """A node of a formula. ``op``: ``true``, ``false``, ``ap`` (with ``name``), ``not``, ``and``,
    ``or``, ``AX``, ``EX``, ``AU``, ``EU``. The other operators are written with these:
    ``EF a = E [ true U a ]``, ``AG a = !EF !a``, ``EG a = !AF !a``."""

    op: str
    args: tuple = ()
    name: str | None = None

    def __post_init__(self):
        if len(self.args) != _ARITY.get(self.op, -1):
            raise ValueError(f"{self.op!r} is no operator with {len(self.args)} arguments")

    def propositions(self) -> tuple:
        """The names in the formula, in the order they appear."""
        own = (self.name,) if self.op == "ap" else ()
        return tuple(dict.fromkeys(own + tuple(n for a in self.args for n in a.propositions())))

    def goal_needs(self) -> frozenset:
        """What the formula speaks of (:mod:`ddma.core.relation.goals`): the tree of runs, "for all
        runs" and "for some run" (a negation swaps the two), and the next step if it is used."""
        return tree_goal_needs(self, {"AX", "AU"}, {"EX", "EU"}, {"AX", "EX"})

    def __str__(self) -> str:
        """The formula as text; :func:`parse_ctl` reads it back."""
        a = [str(x) for x in self.args]
        if self.op in ("true", "false"):
            return self.op
        if self.op == "ap":
            return f'"{self.name}"'
        if self.op == "not":
            return f"!{a[0]}"
        if self.op in ("and", "or"):
            return f"({a[0]} {'&' if self.op == 'and' else '|'} {a[1]})"
        if self.op in ("AX", "EX"):
            return f"{self.op} {a[0]}"
        return f"{self.op[0]} [ {a[0]} U {a[1]} ]"


_TOKEN = re.compile(r'\s*(?:"(?P<str>[^"]+)"|(?P<id>[A-Za-z_]\w*)|(?P<op>=>|->|[!&|()\[\]]))')
_UNARY = ("AX", "EX", "AF", "EF", "AG", "EG")
_WORDS = (*_UNARY, "A", "E", "U", "true", "false")


def _not(f):
    return CTLFormula("not", (f,))


class _Parser:
    def __init__(self, text):
        self.tokens, pos, text = [], 0, text.rstrip()
        while pos < len(text):
            m = _TOKEN.match(text, pos)
            if m is None:
                raise ValueError(f"cannot read the formula at {text[pos : pos + 12]!r}")
            pos = m.end()
            if m["str"] or (m["id"] and m["id"] not in _WORDS):
                self.tokens.append(("name", m["str"] or m["id"]))
            else:
                self.tokens.append((m["id"] or m["op"].replace("->", "=>"), None))
        self.tokens.append(("end", None))
        self.k = 0

    def take(self, *kinds):
        kind, value = self.tokens[self.k]
        if kind not in kinds:
            raise ValueError(f"expected {' or '.join(kinds)}, found {value or kind!r}")
        self.k += 1
        return kind, value

    def sees(self, kind) -> bool:
        return self.tokens[self.k][0] == kind

    def implication(self):
        left = self.binary("|", "or", lambda: self.binary("&", "and", self.unary))
        if not self.sees("=>"):
            return left
        self.take("=>")
        return CTLFormula("or", (_not(left), self.implication()))

    def binary(self, token, op, operand):
        left = operand()
        while self.sees(token):
            self.take(token)
            left = CTLFormula(op, (left, operand()))
        return left

    def unary(self):
        kind, value = self.take("!", "(", "name", "true", "false", "A", "E", *_UNARY)
        if kind == "!":
            return _not(self.unary())
        if kind == "(":
            f = self.implication()
            self.take(")")
            return f
        if kind == "name":
            return CTLFormula("ap", name=value)
        if kind in ("true", "false"):
            return CTLFormula(kind)
        if kind in ("A", "E"):
            self.take("[")
            a = self.implication()
            self.take("U")
            b = self.implication()
            self.take("]")
            return CTLFormula(kind + "U", (a, b))
        f = self.unary()
        yes = CTLFormula("true")
        if kind in ("AX", "EX"):
            return CTLFormula(kind, (f,))
        if kind in ("AF", "EF"):
            return CTLFormula(kind[0] + "U", (yes, f))
        return _not(CTLFormula(("E" if kind == "AG" else "A") + "U", (yes, _not(f))))


def parse_ctl(text) -> CTLFormula:
    """Read a formula (syntax: see the module). ``ValueError`` for text it cannot read.

    >>> str(parse_ctl("start => A [ start U goal ]"))
    '(!"start" | A [ "start" U "goal" ])'
    """
    if isinstance(text, CTLFormula):
        return text
    p = _Parser(text)
    f = p.implication()
    p.take("end")
    return f


@dataclass(frozen=True, eq=False)
class CTLCheck:
    """What :func:`check_ctl` finds, per state: ``yes`` (surely satisfied), ``no`` (surely not),
    neither: undecided. ``guarantee``: for a statement about a concrete system, None for one about
    the graph only."""

    formula: CTLFormula
    yes: np.ndarray
    no: np.ndarray
    guarantee: Guarantee | None = None

    @property
    def undecided(self) -> np.ndarray:
        """The states that are neither in ``yes`` nor in ``no``."""
        return ~self.yes & ~self.no

    def with_guarantee(self, guarantee) -> CTLCheck:
        """The same answer with a guarantee."""
        return dataclasses.replace(self, guarantee=guarantee)


class _Graph:
    """The graph with all inputs taken together: one input, every edge of any input."""

    def __init__(self, transitions, exact, progress):
        ft = as_finite(transitions)
        n, p = ft.n_states, ft.n_inputs
        ptr, idx = ft.rows()
        ptr, idx = np.asarray(ptr, np.int64), np.asarray(idx, np.int64)
        ptr = ptr[::p] if p else ptr
        if np.any(np.diff(ptr) == 0):
            raise ValueError(
                "a state without a successor: CTL speaks about runs that go on for ever; "
                "give such states an edge to themselves"
            )
        self.n, self.exact = n, exact
        self.ptr, self.idx = ptr, idx
        self.ft = ExplicitTransitions(np.ones((n, 1), bool), ptr, idx)
        facts = []
        for f in progress:
            f.check_sizes(n, p)
            if not f.inputs.all():
                raise ValueError("a progress fact must hold for all inputs: here all are branches")
            facts.append(
                ProgressFact(f.states, np.ones(1, bool), f.origin, f.certified, f.statement)
            )
        self.facts = tuple(facts)

    def all_next(self, W):
        """States whose successors all lie in ``W``."""
        bad = np.concatenate([[0], np.cumsum(~W[self.idx])])
        return bad[self.ptr[1:]] == bad[self.ptr[:-1]]

    def some_next(self, W):
        """States with a successor in ``W``."""
        return ~self.all_next(~W)

    # A step or an until that surely holds, and one that possibly holds. In an abstraction "some
    # successor" is sure only when it is "all successors", and "all successors" is possible as
    # soon as some successor will do.
    def step(self, W, every: bool, sure: bool):
        if not self.exact:
            every = sure
        return self.all_next(W) if every else self.some_next(W)

    def until(self, keep, goal, every: bool, sure: bool):
        if not self.exact:
            every = sure
        if every:
            return self.ft.reach_avoid(goal, ~keep & ~goal, progress=self.facts).winning
        Z = goal.copy()
        while True:
            new = Z | (keep & self.some_next(Z))
            if np.array_equal(new, Z):
                return Z
            Z = new


def _sat(g: _Graph, f: CTLFormula, labels) -> tuple:
    """Masks ``(surely, possibly)``."""
    if f.op in ("true", "false"):
        both = np.full(g.n, f.op == "true")
        return both, both
    if f.op == "ap":
        return labels[f.name]
    parts = [_sat(g, a, labels) for a in f.args]
    if f.op == "not":
        return ~parts[0][1], ~parts[0][0]
    if f.op in ("and", "or"):
        op = np.logical_and if f.op == "and" else np.logical_or
        return tuple(op(a, b) for a, b in zip(*parts))
    every = f.op[0] == "A"
    act = g.step if f.op[1] == "X" else g.until
    return tuple(act(*(p[k] for p in parts), every, k == 0) for k in (0, 1))


def check_ctl(
    transitions, formula, propositions: Mapping, *, exact: bool = False, progress=()
) -> CTLCheck:
    """Which states satisfy a CTL formula (a :class:`CTLFormula` or its text).

    - ``transitions``: anything :func:`ddma.core.as_finite` reads, with a successor for every state;
      all inputs are branches;
    - ``propositions``: per name a mask over the states, or two masks ``(surely, possibly)``;
    - ``exact``: True when the graph is the system itself, False (default) when it is an
      abstraction whose edges only say what may happen (module docstring). An abstraction is
      sound when every step of the concrete system is an edge between the cells and every
      concrete state has a successor;
    - ``progress``: progress facts (or an object with ``fact``) for all inputs."""
    formula = parse_ctl(formula)
    facts = tuple(getattr(f, "fact", f) for f in progress)
    g = _Graph(transitions, bool(exact), facts)
    labels = {}
    for name in formula.propositions():
        if name not in propositions:
            raise KeyError(f"no set for the proposition {name!r}")
        value = propositions[name]
        pair = value if isinstance(value, tuple) else (value, value)
        pair = tuple(np.asarray(v) for v in pair)
        if len(pair) != 2 or any(v.shape != (g.n,) or v.dtype != bool for v in pair):
            raise ValueError(f"{name!r} needs a mask with one boolean per state, or two of them")
        if np.any(pair[0] & ~pair[1]):
            raise ValueError(f"{name!r}: a state surely in the set is also possibly in it")
        labels[name] = pair
    surely, possibly = _sat(g, formula, labels)
    return CTLCheck(formula, surely, ~possibly)
