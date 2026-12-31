"""Formulas of the branching-time logic CTL* on finite graphs.

A *state formula* speaks about the tree of all runs from a state, a *path formula* about one run:
``E p`` "some run satisfies the path formula ``p``", ``A p`` "every run does". Inside ``p`` stand
the operators of linear temporal logic and further state formulas (`abate2025branching`,
Sec. 2, without the next operator). Linear temporal logic and CTL are parts
of it: ``G F a`` as a formula about states means ``A G F a``; ``AG EF a`` is a CTL formula.

**How** :func:`check_ctl_star` **works.** The state formulas inside a path formula are evaluated
first and become sets of states (bottom-up, as in `felli2022ctl`). For ``E p`` every state of
the graph is paired with a guess which ``U`` and ``X`` parts of ``p`` hold there; edges keep the
guesses consistent; a run that satisfies ``p`` is a run of these pairs on which no promised ``b``
of ``a U b`` is put off for ever (proof: R-0122, item 7). Such a run exists exactly from the
pairs that reach a strongly connected part where every promise is kept. The time grows with
:math:`4^m`, :math:`m` the number of different temporal parts of one path formula.

The answers are about the graph, with every edge a step that can really be taken. For an
abstraction they carry over only through a relation that keeps CTL* (a bisimulation).

**Syntax** (:func:`parse_ctl_star`): the operators, spellings and priorities of
:func:`ddma.core.parse_ltl`, and the prefix operators ``A`` and ``E``. A word that has only the
letters ``A E F G X`` is read letter by letter (``AG a``, ``EGF a``); every other word is a name
(``Fa`` is a name here, unlike in Spot). Square brackets can stand for parentheses
(``A [ a U b ]``)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..core.finite_model.finite import as_finite
from ..core.relation.goals import tree_goal_needs

__all__ = ["CTLStarFormula", "check_ctl_star", "parse_ctl_star"]

_ARITY = {
    "true": 0, "false": 0, "ap": 0, "not": 1, "and": 2, "or": 2, "implies": 2, "equiv": 2,
    "xor": 2, "X": 1, "F": 1, "G": 1, "U": 2, "R": 2, "W": 2, "M": 2, "A": 1, "E": 1,
}  # fmt: skip
_TEMPORAL = frozenset("XFGURWM")
_TEXT = {"and": "&", "or": "|", "implies": "->", "equiv": "<->", "xor": "xor"}
MAX_PARTS = 9  #: largest number of temporal parts of one path formula


@dataclass(frozen=True)
class CTLStarFormula:
    """A node of a formula: ``op`` is ``true``, ``false``, ``ap`` (with ``name``), ``not``,
    ``and``, ``or``, ``implies``, ``equiv``, ``xor``, a temporal operator ``X F G U R W M`` or a
    path quantifier ``A E``; ``args`` are the sub-formulas."""

    op: str
    args: tuple = ()
    name: str | None = None

    def __post_init__(self):
        if len(self.args) != _ARITY.get(self.op, -1):
            raise ValueError(f"{self.op!r} is no operator with {len(self.args)} arguments")
        if (self.op == "ap") != (self.name is not None):
            raise ValueError("exactly the 'ap' nodes carry a name")

    def atoms(self) -> frozenset:
        """The names in the formula."""
        own = frozenset({self.name}) if self.op == "ap" else frozenset()
        return own.union(*(a.atoms() for a in self.args))

    def is_state_formula(self) -> bool:
        """True when every temporal operator stands under an ``A`` or ``E``."""
        if self.op in "AE":
            return True
        return self.op not in _TEMPORAL and all(a.is_state_formula() for a in self.args)

    def uses_next(self) -> bool:
        """True when the next operator ``X`` occurs."""
        return self.op == "X" or any(a.uses_next() for a in self.args)

    def goal_needs(self) -> frozenset:
        """What the formula speaks of (:mod:`ddma.core.relation.goals`): the tree of runs, "for all
        runs" and "for some run" (a negation swaps the two), and the next step if it is used."""
        return tree_goal_needs(self, {"A"}, {"E"}, {"X"})

    def __str__(self) -> str:
        """The formula as text; :func:`parse_ctl_star` reads it back."""
        a = [str(x) for x in self.args]
        if self.op in ("true", "false"):
            return self.op
        if self.op == "ap":
            plain = re.fullmatch(r"[A-Za-z_]\w*", self.name) and not _reserved(self.name)
            return self.name if plain else f'"{self.name}"'
        if self.op == "not":
            return f"!{a[0]}"
        if len(a) == 1:
            return f"{self.op} {a[0]}"
        return f"({a[0]} {_TEXT.get(self.op, self.op)} {a[1]})"


def _reserved(word) -> bool:
    return word in ("true", "false", "xor", *"URWMV") or not set(word) - set("AEFGX")


_TOKEN = re.compile(
    r'\s*(?:"(?P<str>[^"]+)"|(?P<id>[A-Za-z_]\w*)'
    r"|(?P<op><->|<=>|->|=>|&&|\|\||<>|\[\]|[!~&|^()\[\]]))"
)
_SYMBOL = {
    "<->": "equiv", "<=>": "equiv", "->": "implies", "=>": "implies", "&&": "and", "&": "and",
    "||": "or", "|": "or", "^": "xor", "!": "not", "~": "not", "<>": "F", "[]": "G",
    "[": "(", "]": ")", "(": "(", ")": ")",
}  # fmt: skip


def _tokens(text) -> list:
    out, pos, text = [], 0, text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            raise ValueError(f"cannot read the formula at {text[pos : pos + 12]!r}")
        pos, word = m.end(), m["id"]
        if m["str"]:
            out.append(("ap", m["str"]))
        elif m["op"]:
            out.append((_SYMBOL[m["op"]], None))
        elif not _reserved(word):
            out.append(("ap", word))
        elif word in ("true", "false", "xor", *"URWMV"):
            out.append(("R" if word == "V" else word, None))
        else:
            out += [(letter, None) for letter in word]
    return [*out, ("end", None)]


class _Parser:
    def __init__(self, text):
        self.tokens, self.k = _tokens(text), 0

    def sees(self, *kinds) -> bool:
        return self.tokens[self.k][0] in kinds

    def take(self, *kinds):
        kind, value = self.tokens[self.k]
        if kinds and kind not in kinds:
            raise ValueError(f"expected {' or '.join(kinds)}, found {value or kind!r}")
        self.k += 1
        return kind, value

    def implication(self):
        left = self.left_binary(("xor", "or", "and"))
        if self.sees("implies", "equiv"):
            return CTLStarFormula(self.take()[0], (left, self.implication()))
        return left

    def left_binary(self, ops):
        if not ops:
            return self.temporal()
        left = self.left_binary(ops[1:])
        while self.sees(ops[0]):
            self.take()
            left = CTLStarFormula(ops[0], (left, self.left_binary(ops[1:])))
        return left

    def temporal(self):
        left = self.prefix()
        if self.sees(*"URWM"):
            return CTLStarFormula(self.take()[0], (left, self.temporal()))
        return left

    def prefix(self):
        if self.sees("not", *"AEFGX"):
            return CTLStarFormula(self.take()[0], (self.prefix(),))
        kind, value = self.take("ap", "true", "false", "(")
        if kind != "(":
            return CTLStarFormula(kind, (), value)
        f = self.implication()
        self.take(")")
        return f


def parse_ctl_star(text) -> CTLStarFormula:
    """Read a formula (syntax: see the module); ``ValueError`` for text it cannot read.

    >>> str(parse_ctl_star("AG (a -> EF b) | E (F G a)"))
    '(A G (a -> E F b) | E F G a)'
    """
    if isinstance(text, CTLStarFormula):
        return text
    p = _Parser(text)
    f = p.implication()
    p.take("end")
    return f


class _Graph:
    def __init__(self, transitions):
        ft = as_finite(transitions)
        ptr, idx = ft.rows()
        ptr = np.asarray(ptr, np.int64)[:: max(1, ft.n_inputs)]  # all inputs are branches
        self.n, self.target = ft.n_states, np.asarray(idx, np.int64)
        lengths = np.diff(ptr)
        if np.any(lengths == 0):
            raise ValueError(
                "a state without a successor: CTL* speaks about runs that go on for ever; "
                "give such states an edge to themselves"
            )
        self.source = np.repeat(np.arange(self.n), lengths)

    def some_run(self, path) -> np.ndarray:
        """States from which some run satisfies the path formula (nested tuples of
        :func:`_basic`)."""
        parts: list = []  # the temporal nodes, inner ones first

        def collect(f):
            for a in f[1:]:
                if isinstance(a, tuple):
                    collect(a)
            if f[0] in ("X", "U") and f not in parts:
                parts.append(f)

        collect(path)
        if len(parts) > MAX_PARTS:
            raise ValueError(f"{len(parts)} temporal parts under one A or E, at most {MAX_PARTS}")
        k = 2 ** len(parts)
        bit = (np.arange(k)[:, None] >> np.arange(len(parts))[None, :]) & 1 == 1

        def value(f):  # (states, guesses) truth of a formula at a pair
            if f[0] == "set":
                return np.repeat(np.frombuffer(f[1], bool)[:, None], k, axis=1)
            if f in parts:
                return np.repeat(bit[:, parts.index(f)][None, :], self.n, axis=0)
            if f[0] == "not":
                return ~value(f[1])
            return value(f[1]) & value(f[2])

        promised = [
            (value(f[1]), value(f[2]) if f[0] == "U" else None, bit[:, i], f[0])
            for i, f in enumerate(parts)
        ]
        s, t = self.source, self.target
        rows, cols = [], []
        for g in range(k):
            for h in range(k):
                ok = np.ones(s.size, bool)
                for a, b, on, op in promised:
                    if op == "X":
                        ok &= on[g] == a[t, h]
                    else:  # a U b holds now iff b does, or a does and a U b holds next
                        ok &= on[g] == (b[s, g] | (a[s, g] & on[h]))
                rows.append(s[ok] * k + g)
                cols.append(t[ok] * k + h)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        size = self.n * k
        graph = coo_matrix((np.ones(rows.size, bool), (rows, cols)), (size, size)).tocsr()
        count, part = connected_components(graph, directed=True, connection="strong")
        good = np.zeros(count, bool)
        good[part[rows[part[rows] == part[cols]]]] = True  # has a loop
        for _, b, on, op in promised:
            if op == "U":  # infinitely often: b, or nothing promised
                kept = np.zeros(count, bool)
                kept[part[(b | ~on[None, :]).ravel()]] = True
                good &= kept
        reach = good[part]
        while True:
            new = reach.copy()
            new[rows[reach[cols]]] = True
            if np.array_equal(new, reach):
                break
            reach = new
        return np.any(reach.reshape(self.n, k) & value(path), axis=1)


def _basic(f, evaluate):
    """The path formula ``f`` with ``not``, ``and``, ``X``, ``U`` only; state formulas become
    ``("set", bytes)``."""
    if f.is_state_formula():
        return ("set", evaluate(f).tobytes())
    a = [_basic(x, evaluate) for x in f.args]

    def no(x):
        return x[1] if x[0] == "not" else ("not", x)

    def disj(x, y):
        return no(("and", no(x), no(y)))

    if f.op == "not":
        return no(a[0])
    if f.op in ("X",):
        return ("X", a[0])
    if f.op in ("F", "G"):
        true = ("set", evaluate(CTLStarFormula("true")).tobytes())
        return ("U", true, a[0]) if f.op == "F" else no(("U", true, no(a[0])))
    p, q = a
    if f.op == "and":
        return ("and", p, q)
    if f.op == "or":
        return disj(p, q)
    if f.op == "implies":
        return disj(no(p), q)
    if f.op in ("equiv", "xor"):
        same = disj(("and", p, q), ("and", no(p), no(q)))
        return same if f.op == "equiv" else no(same)
    if f.op == "U":
        return ("U", p, q)
    if f.op == "R":
        return no(("U", no(p), no(q)))
    if f.op == "W":  # p W q = not (not q U (not p and not q))
        return no(("U", no(q), ("and", no(p), no(q))))
    return ("U", q, ("and", p, q))  # p M q


def check_ctl_star(transitions, formula, propositions: Mapping) -> np.ndarray:
    """The states of a finite graph that satisfy a CTL* formula, as a mask.

    - ``transitions``: anything :func:`ddma.core.as_finite` reads, with a successor for every
      state; all inputs are branches;
    - ``formula``: a :class:`CTLStarFormula` or its text. One that is not a state formula (for
      example an LTL formula) is asked for all runs, ``A formula``;
    - ``propositions``: per name a mask over the states."""
    formula = parse_ctl_star(formula)
    if not formula.is_state_formula():
        formula = CTLStarFormula("A", (formula,))
    g = _Graph(transitions)
    sets = {}
    for name in formula.atoms():
        if name not in propositions:
            raise ValueError(f"unknown proposition {name!r}")
        sets[name] = np.asarray(propositions[name])
        if sets[name].shape != (g.n,) or sets[name].dtype != bool:
            raise ValueError(f"{name!r} needs a mask with one boolean per state")

    def evaluate(f):
        if f.op in ("true", "false"):
            return np.full(g.n, f.op == "true")
        if f.op == "ap":
            return sets[f.name]
        if f.op == "E":
            return g.some_run(_basic(f.args[0], evaluate))
        if f.op == "A":
            return ~g.some_run(_basic(CTLStarFormula("not", f.args), evaluate))
        a = [evaluate(x) for x in f.args]
        if f.op == "not":
            return ~a[0]
        return {
            "and": lambda p, q: p & q,
            "or": lambda p, q: p | q,
            "implies": lambda p, q: ~p | q,
            "equiv": lambda p, q: p == q,
            "xor": lambda p, q: p != q,
        }[f.op](*a)

    return evaluate(formula)
