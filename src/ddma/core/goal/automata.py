"""Omega-automata and the HOA file format (roadmap MS.1).

Every synthesis solver of ddma works on an automaton (the specification layer of the
controller-synthesis design, 7 Dec 2026); a specification given as an LTL formula is first
translated into one by an outside tool (Spot, roadmap MS.4) and stored as a file in the
Hanoi Omega-Automata (HOA) format, version 1 (`babiak2015hanoi`; the format document at
https://adl.github.io/hoaf/). Python and MATLAB both read these files, so both languages see
the same automaton.

:class:`Automaton` holds what an HOA file says: the number of states, the initial states,
the atomic propositions (by name), the acceptance condition with its sets, and the edges.
As in the format, acceptance is *transition based*: a state's acceptance sets are moved to
its outgoing edges, and a state label is moved to its outgoing edges as well (format
document, "Body of the Automaton"). Implicit labels (``2^|AP|`` unlabelled edges) become
explicit guards. Guards are Boolean :class:`~ddma.core.Formula` trees over the proposition
*names*, so they can be evaluated on cell labels (:class:`~ddma.core.CellLabels`).

States and acceptance sets keep the 0-based numbers of the file (also in MATLAB, where
``ddma.hoa_read`` adds 1 to state numbers only; see its help).
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .ltl import Formula

__all__ = ["Acceptance", "Automaton", "Edge", "read_hoa"]


# ---------------------------------------------------------------------- acceptance


@dataclass(frozen=True)
class Acceptance:
    """A node of an HOA acceptance condition: ``op`` is ``"t"``, ``"f"``, ``"Inf"``,
    ``"Fin"`` (with acceptance set ``set`` and ``negated`` for ``Inf(!x)``, ``Fin(!x)``),
    ``"and"`` or ``"or"`` (with two ``args``). A run is accepting when the condition holds
    for the sets of edges it visits infinitely often (format document, "Acceptance:")."""

    op: str
    args: tuple = ()
    set: int | None = None
    negated: bool = False

    def __post_init__(self):
        if self.op not in ("t", "f", "Inf", "Fin", "and", "or"):
            raise ValueError(f"unknown acceptance operator {self.op!r}")
        if self.op in ("Inf", "Fin") and (self.set is None or self.set < 0):
            raise ValueError(f"{self.op} needs a non-negative acceptance set")
        if (self.op in ("and", "or")) != (len(self.args) == 2):
            raise ValueError("'and' and 'or' take two arguments, the others none")

    def sets(self) -> frozenset[int]:
        """The acceptance sets the condition uses."""
        if self.op in ("Inf", "Fin"):
            return frozenset({self.set})
        out: frozenset[int] = frozenset()
        for a in self.args:
            out |= a.sets()
        return out

    def accepts(self, inf_sets) -> bool:
        """Whether a run whose edges visited infinitely often belong exactly to the
        acceptance sets ``inf_sets`` (the union over those edges) is accepting. For a negated
        set ``!x``, ``Inf(!x)`` asks for an edge outside ``x`` among those edges, which needs
        the edges themselves, so this method refuses negated sets."""
        s = frozenset(inf_sets)
        if self.op == "t":
            return True
        if self.op == "f":
            return False
        if self.negated:
            raise ValueError("accepts() does not decide conditions on complemented sets")
        if self.op == "Inf":
            return self.set in s
        if self.op == "Fin":
            return self.set not in s
        x, y = self.args[0].accepts(s), self.args[1].accepts(s)
        return (x and y) if self.op == "and" else (x or y)

    def negation(self) -> Acceptance:
        """The condition that holds for exactly the runs this one rejects: ``Inf`` and ``Fin``,
        ``and`` and ``or``, ``t`` and ``f`` change places [elementary: ``Fin(x)`` is the
        negation of ``Inf(x)``, and De Morgan's laws]."""
        op = {"t": "f", "f": "t", "Inf": "Fin", "Fin": "Inf", "and": "or", "or": "and"}[self.op]
        return Acceptance(op, tuple(a.negation() for a in self.args), self.set, self.negated)

    def shifted(self, by: int) -> Acceptance:
        """The same condition with ``by`` added to the number of every acceptance set."""
        number = None if self.set is None else self.set + int(by)
        return Acceptance(self.op, tuple(a.shifted(by) for a in self.args), number, self.negated)

    def __str__(self) -> str:
        return _acc_text(self, top=True)

    def to_dict(self) -> dict:
        """Plain-data form: ``{"op", "set", "negated", "args"}``, nested."""
        d: dict[str, Any] = {"op": self.op}
        if self.op in ("Inf", "Fin"):
            d["set"] = self.set
            d["negated"] = self.negated
        d["args"] = [a.to_dict() for a in self.args]
        return d


def _acc_text(a: Acceptance, top: bool = False) -> str:
    if a.op in ("t", "f"):
        return a.op
    if a.op in ("Inf", "Fin"):
        return f"{a.op}({'!' if a.negated else ''}{a.set})"
    sym = "&" if a.op == "and" else "|"
    parts = []
    for b in a.args:
        t = _acc_text(b)
        if b.op in ("and", "or") and b.op != a.op:
            t = f"({t})"
        parts.append(t)
    return f"{parts[0]} {sym} {parts[1]}"


def _acc_kind(acc: Acceptance, n_sets: int) -> str:
    """Name of a recognised acceptance condition (see :attr:`Automaton.acceptance_kind`)."""
    if acc.op == "t":
        return "all"
    if acc.op == "f":
        return "none"

    def flat(a, op):
        return [x for b in a.args for x in flat(b, op)] if a.op == op else [a]

    for op, leaf, name in (("and", "Inf", "buchi"), ("or", "Fin", "co_buchi")):
        parts = flat(acc, op)
        if all(p.op == leaf and not p.negated for p in parts):
            if len({p.set for p in parts}) == len(parts):
                return name if len(parts) == 1 else f"generalized_{name}"
    for kind in ("parity min odd", "parity min even", "parity max odd", "parity max even"):
        if acc == _parity_condition(kind, n_sets):
            return kind.replace(" ", "_")
    return "generic"


def _parity_condition(kind: str, n: int) -> Acceptance | None:
    """The canonical parity condition of the format document ("Parity automata")."""
    if n == 0:
        good = kind in ("parity min even", "parity max odd")
        return Acceptance("t" if good else "f")
    _, order, parity = kind.split()
    even = parity == "even"
    # set i is "good" (Inf) when its parity matches; the most significant set comes first
    idx = list(range(n)) if order == "min" else list(range(n - 1, -1, -1))

    def good(i):
        return (i % 2 == 0) == even

    def build(k):
        i = idx[k]
        leaf = Acceptance("Inf", set=i) if good(i) else Acceptance("Fin", set=i)
        if k == n - 1:
            return leaf
        op = "or" if good(i) else "and"
        return Acceptance(op, (leaf, build(k + 1)))

    return build(0)


# ---------------------------------------------------------------------- automaton


@dataclass(frozen=True)
class Edge:
    """An edge of an :class:`Automaton`: from state ``src`` to the states ``dst`` (one
    state, or several for the universal branching of alternating automata), enabled when
    the Boolean ``guard`` holds, in the acceptance sets ``acc``."""

    src: int
    guard: Formula
    dst: tuple[int, ...]
    acc: frozenset[int] = frozenset()

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "src": self.src,
            "guard": self.guard.to_dict(),
            "dst": list(self.dst),
            "acc": sorted(self.acc),
        }


@dataclass(frozen=True)
class Automaton:
    """A transition-labelled omega-automaton with transition-based acceptance, as described
    by an HOA file (`babiak2015hanoi`).

    ``n_states``: states are ``0, ..., n_states - 1``. ``initial``: the initial states, each
    a tuple (several states for a universal initial conjunction). ``aps``: proposition names
    in file order. ``n_sets`` and ``acceptance``: the number of acceptance sets and the
    condition. ``edges``: all edges. ``acc_name``, ``name``, ``tool``, ``properties``,
    ``state_names`` and ``headers`` (other header items, text) carry the rest of the file.
    """

    n_states: int
    initial: tuple[tuple[int, ...], ...]
    aps: tuple[str, ...]
    n_sets: int
    acceptance: Acceptance
    edges: tuple[Edge, ...]
    acc_name: tuple[str, ...] = ()
    name: str | None = None
    tool: tuple[str, ...] = ()
    properties: tuple[str, ...] = ()
    state_names: tuple[str | None, ...] = ()
    headers: tuple[tuple[str, str], ...] = field(default=())

    def __post_init__(self):
        if self.n_states < 0:
            raise ValueError("n_states must be non-negative")
        if len(set(self.aps)) != len(self.aps):
            raise ValueError("proposition names must be distinct")
        for st in itertools.chain.from_iterable(self.initial):
            if not 0 <= st < self.n_states:
                raise ValueError(f"initial state {st} out of range")
        aps = set(self.aps)
        for e in self.edges:
            if not 0 <= e.src < self.n_states or any(not 0 <= d < self.n_states for d in e.dst):
                raise ValueError(f"edge {e.src} -> {e.dst} has a state out of range")
            if not e.dst:
                raise ValueError("an edge needs a destination")
            if not e.guard.is_boolean():
                raise ValueError("edge guards must be Boolean formulas")
            if not e.guard.atoms() <= aps:
                raise ValueError(f"guard uses propositions outside AP: {e.guard}")
            if any(not 0 <= s < self.n_sets for s in e.acc):
                raise ValueError(f"edge acceptance sets {sorted(e.acc)} out of range")
        if any(not 0 <= s < self.n_sets for s in self.acceptance.sets()):
            raise ValueError("the acceptance condition uses an undeclared set")
        if self.state_names and len(self.state_names) != self.n_states:
            raise ValueError("state_names needs one entry per state")

    # ------------------------------------------------------------------ structure
    def out_edges(self, state: int) -> tuple[Edge, ...]:
        """The edges leaving ``state``, in file order."""
        return tuple(e for e in self.edges if e.src == state)

    @property
    def acceptance_kind(self) -> str:
        """The acceptance condition recognised from its formula (not from ``acc-name``):
        ``"all"`` (``t``, every run accepted: safety automata), ``"none"``, ``"buchi"``
        (``Inf(i)``), ``"co_buchi"`` (``Fin(i)``), ``"generalized_buchi"`` (conjunction of
        ``Inf``), ``"generalized_co_buchi"``, ``"parity_min_odd"``, ... (the canonical
        parity conditions of the format document), else ``"generic"``."""
        return _acc_kind(self.acceptance, self.n_sets)

    @property
    def is_alternating(self) -> bool:
        """Whether some edge or initial state uses universal branching (several states)."""
        return any(len(e.dst) > 1 for e in self.edges) or any(len(i) > 1 for i in self.initial)

    def _valuations(self, limit: int = 16):
        if len(self.aps) > limit:
            raise ValueError(f"more than {limit} propositions: valuations not enumerated")
        for bits in range(2 ** len(self.aps)):
            yield frozenset(a for j, a in enumerate(self.aps) if bits >> j & 1)

    def is_deterministic(self) -> bool:
        """At most one initial state, no universal branching (stricter than the format
        document, whose ``deterministic`` allows it) and, from every state, at most
        one edge for each valuation of the propositions (checked by enumerating the
        ``2^|AP|`` valuations; up to 16 propositions)."""
        if len(self.initial) > 1 or self.is_alternating:
            return False
        for s in range(self.n_states):
            out = self.out_edges(s)
            for v in self._valuations():
                if sum(e.guard.evaluate(v) for e in out) > 1:
                    return False
        return True

    def is_complete(self) -> bool:
        """At least one state and an initial state, and from every state at least one edge
        for each valuation of the propositions (up to 16 propositions)."""
        if self.n_states == 0 or not self.initial:
            return False
        for s in range(self.n_states):
            out = self.out_edges(s)
            for v in self._valuations():
                if not any(e.guard.evaluate(v) for e in out):
                    return False
        return True

    # ------------------------------------------------------------------ moves
    def step(self, state: int, valuation) -> tuple[Edge, ...]:
        """The edges from ``state`` enabled by the total valuation ``valuation`` (the set
        of true proposition names; every other proposition is false)."""
        v = frozenset(valuation)
        return tuple(e for e in self.out_edges(state) if e.guard.evaluate(v))

    def step_conservative(self, state: int, true_literals) -> tuple[Edge, ...]:
        """The edges from ``state`` whose guard holds for *every* valuation that makes the
        literals ``true_literals`` (``"a"``, ``"!a"``) true: each guard is put in negation
        normal form and read as a positive formula over literals
        (:meth:`Formula.holds`). These are the moves an automaton may make on a cell with
        conservative labels; on a cell that only partly lies in a set, fewer edges (maybe
        none) are enabled. Sound for a guard in any form, exact for a guard that is a
        conjunction of literals (elementary, see the Specifications page)."""
        lits = frozenset(true_literals)
        return tuple(e for e in self.out_edges(state) if e.guard.nnf().holds(lits))

    # ------------------------------------------------------------------ files
    def to_hoa(self) -> str:
        """The automaton as HOA v1 text, with explicit transition labels and transition
        acceptance (guards use the proposition numbers of ``aps``). The properties that
        describe how a body is written (``state-labels``, ``implicit-labels``,
        ``state-acc``, ``colored``, ...) are replaced by ``trans-labels explicit-labels
        trans-acc``; the other properties are kept. :func:`read_hoa` reads the text back to
        an equal automaton, up to those properties."""
        out = ["HOA: v1"]
        if self.name:
            out.append(f"name: {_quote(self.name)}")
        if self.tool:
            out.append("tool: " + " ".join(_quote(t) for t in self.tool))
        out.append(f"States: {self.n_states}")
        for init in self.initial:
            out.append("Start: " + " & ".join(str(s) for s in init))
        out.append(f"AP: {len(self.aps)}" + "".join(" " + _quote(a) for a in self.aps))
        if self.acc_name:
            out.append("acc-name: " + " ".join(self.acc_name))
        out.append(f"Acceptance: {self.n_sets} {self.acceptance}")
        props = [p for p in self.properties if p not in _BODY_STYLE] + list(_WRITTEN_STYLE)
        out.append("properties: " + " ".join(props))
        for key, value in self.headers:
            out.append(f"{key}: {value}")
        out.append("--BODY--")
        index = {a: j for j, a in enumerate(self.aps)}
        for s in range(self.n_states):
            line = f"State: {s}"
            if self.state_names and self.state_names[s]:
                line += " " + _quote(self.state_names[s])
            out.append(line)
            for e in self.out_edges(s):
                acc = " {" + " ".join(str(i) for i in sorted(e.acc)) + "}" if e.acc else ""
                dst = " & ".join(str(d) for d in e.dst)
                out.append(f"  [{_guard_text(e.guard, index)}] {dst}{acc}")
        out.append("--END--")
        return "\n".join(out) + "\n"

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity; states stay 0-based here)."""
        return {
            "n_states": self.n_states,
            "initial": [list(i) for i in self.initial],
            "aps": list(self.aps),
            "n_sets": self.n_sets,
            "acceptance": str(self.acceptance),
            "acceptance_kind": self.acceptance_kind,
            "edges": [e.to_dict() for e in self.edges],
            "acc_name": list(self.acc_name),
            "name": self.name,
            "properties": list(self.properties),
        }


# properties that describe how the body is written; to_hoa always writes explicit transition
# labels and transition acceptance, so it replaces them by _WRITTEN_STYLE
_BODY_STYLE = frozenset(
    {"implicit-labels", "explicit-labels", "state-labels", "trans-labels", "state-acc",
     "trans-acc", "colored"}
)  # fmt: skip
_WRITTEN_STYLE = ("trans-labels", "explicit-labels", "trans-acc")


def _quote(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _guard_text(g: Formula, index: dict, parent: int = 0) -> str:
    op = g.op
    if op == "true":
        return "t"
    if op == "false":
        return "f"
    if op == "ap":
        return str(index[g.name])
    if op == "not":
        return "!" + _guard_text(g.args[0], index, 3)
    if op in ("and", "or"):
        # nested binary nodes are always bracketed, so the tree reads back unchanged
        sym = " & " if op == "and" else " | "
        t = _guard_text(g.args[0], index, 1) + sym + _guard_text(g.args[1], index, 1)
        return f"({t})" if parent > 0 else t
    # implies, equiv, xor: HOA labels have only !, &, |
    return _guard_text(_expand_boolean(g), index, parent)


def _expand_boolean(g: Formula) -> Formula:
    a, b = g.args
    if g.op == "implies":
        return Formula("or", (Formula("not", (a,)), b))
    both = Formula("and", (a, b))
    neither = Formula("and", (Formula("not", (a,)), Formula("not", (b,))))
    eq = Formula("or", (both, neither))
    return eq if g.op == "equiv" else Formula("not", (eq,))


# ---------------------------------------------------------------------- reader

_HOA_TOKEN = re.compile(
    r"""
      (?P<ws>\s+)
    | (?P<comment>/\*)
    | (?P<str>"(?:\\.|[^"\\])*")
    | (?P<head>[a-zA-Z_][0-9a-zA-Z_-]*:)
    | (?P<mark>--(?:BODY|END|ABORT)--)
    | (?P<int>0|[1-9][0-9]*)
    | (?P<ident>[a-zA-Z_][0-9a-zA-Z_-]*)
    | (?P<alias>@[0-9a-zA-Z_-]+)
    | (?P<punct>[!&|()\[\]{}])
    """,
    re.VERBOSE,
)


def _hoa_tokens(text: str) -> list[tuple[str, str]]:
    out = []
    pos = 0
    while pos < len(text):
        m = _HOA_TOKEN.match(text, pos)
        if m is None:
            raise ValueError(f"HOA: cannot read at position {pos}: {text[pos : pos + 20]!r}")
        kind = m.lastgroup
        if kind == "comment":  # nested /* ... */
            depth, i = 1, m.end()
            while depth:
                if i >= len(text):
                    raise ValueError("HOA: unterminated comment")
                if text.startswith("/*", i):
                    depth, i = depth + 1, i + 2
                elif text.startswith("*/", i):
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            pos = i
            continue
        pos = m.end()
        if kind == "ws":
            continue
        value = m.group(kind)
        if kind == "str":
            value = re.sub(r"\\(.)", r"\1", value[1:-1])
        elif kind == "head":
            value = value[:-1]
        elif kind == "ident" and value in ("t", "f"):
            kind = "bool"
        out.append((kind, value))
    return out


class _HoaParser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None)

    def take(self, kind=None, value=None):
        tok = self.peek()
        if tok[0] is None:
            raise ValueError("HOA: unexpected end of the file")
        if (kind is not None and tok[0] != kind) or (value is not None and tok[1] != value):
            raise ValueError(f"HOA: expected {value or kind}, got {tok[1]!r}")
        self.i += 1
        return tok[1]

    def at(self, kind, value=None):
        tok = self.peek()
        return tok[0] == kind and (value is None or tok[1] == value)

    def integer(self) -> int:
        return int(self.take("int"))

    # label-expr ::= BOOLEAN | INT | ANAME | "!" e | "(" e ")" | e "&" e | e "|" e
    def label_expr(self, aps, aliases) -> Formula:
        f = self._conj(aps, aliases)
        while self.at("punct", "|"):
            self.take()
            f = Formula("or", (f, self._conj(aps, aliases)))
        return f

    def _conj(self, aps, aliases) -> Formula:
        f = self._unary(aps, aliases)
        while self.at("punct", "&"):
            self.take()
            f = Formula("and", (f, self._unary(aps, aliases)))
        return f

    def _unary(self, aps, aliases) -> Formula:
        kind, value = self.peek()
        if kind == "punct" and value == "!":
            self.take()
            return Formula("not", (self._unary(aps, aliases),))
        if kind == "punct" and value == "(":
            self.take()
            f = self.label_expr(aps, aliases)
            self.take("punct", ")")
            return f
        if kind == "bool":
            self.take()
            return Formula.true() if value == "t" else Formula.false()
        if kind == "int":
            j = self.integer()
            if j >= len(aps):
                raise ValueError(f"HOA: proposition {j} is not declared on the AP: line")
            return Formula.ap(aps[j])
        if kind == "alias":
            self.take()
            if value not in aliases:
                raise ValueError(f"HOA: alias {value} used before its definition")
            return aliases[value]
        raise ValueError(f"HOA: unexpected {value!r} in a label")

    # acceptance-cond ::= IDENT "(" "!"? INT ")" | "(" c ")" | c "&" c | c "|" c | BOOLEAN
    def acceptance(self) -> Acceptance:
        f = self._acc_conj()
        while self.at("punct", "|"):
            self.take()
            f = Acceptance("or", (f, self._acc_conj()))
        return f

    def _acc_conj(self) -> Acceptance:
        f = self._acc_atom()
        while self.at("punct", "&"):
            self.take()
            f = Acceptance("and", (f, self._acc_atom()))
        return f

    def _acc_atom(self) -> Acceptance:
        kind, value = self.peek()
        if kind == "bool":
            self.take()
            return Acceptance(value)
        if kind == "punct" and value == "(":
            self.take()
            f = self.acceptance()
            self.take("punct", ")")
            return f
        if kind == "ident" and value in ("Inf", "Fin"):
            self.take()
            self.take("punct", "(")
            neg = self.at("punct", "!")
            if neg:
                self.take()
            s = self.integer()
            self.take("punct", ")")
            return Acceptance(value, set=s, negated=neg)
        raise ValueError(f"HOA: unexpected {value!r} in the acceptance condition")

    def state_conj(self) -> tuple[int, ...]:
        out = [self.integer()]
        while self.at("punct", "&"):
            self.take()
            out.append(self.integer())
        return tuple(out)

    def acc_sig(self) -> frozenset[int]:
        if not self.at("punct", "{"):
            return frozenset()
        self.take()
        out = set()
        while self.at("int"):
            out.add(self.integer())
        self.take("punct", "}")
        return frozenset(out)

    def header_values(self) -> list[str]:
        vals = []
        while self.peek()[0] in ("bool", "int", "str", "ident"):
            kind, v = self.t[self.i]
            self.i += 1
            vals.append(_quote(v) if kind == "str" else v)
        return vals

    def automaton(self) -> Automaton:
        self.take("head", "HOA")
        version = self.take("ident")
        if version != "v1":
            raise ValueError(f"HOA: version {version!r} not supported (only v1)")
        n_states = None
        initial: list[tuple[int, ...]] = []
        aps: tuple[str, ...] = ()
        aliases: dict[str, Formula] = {}
        n_sets, acceptance = None, None
        acc_name: tuple[str, ...] = ()
        name, tool = None, ()
        properties: list[str] = []
        headers: list[tuple[str, str]] = []
        seen: set[str] = set()
        while not self.at("mark", "--BODY--"):
            if self.at("mark", "--ABORT--"):
                raise ValueError("HOA: the automaton was aborted (--ABORT--)")
            key = self.take("head")
            if key in seen and key not in ("Start", "Alias", "properties"):
                raise ValueError(f"HOA: header {key}: given twice")
            seen.add(key)
            if key == "States":
                n_states = self.integer()
            elif key == "Start":
                initial.append(self.state_conj())
            elif key == "AP":
                k = self.integer()
                names = []
                while self.at("str"):
                    names.append(self.take("str"))
                if len(names) != k:
                    raise ValueError(f"HOA: AP: declares {k} propositions, lists {len(names)}")
                aps = tuple(names)
            elif key == "Alias":
                an = self.take("alias")
                if an in aliases:
                    raise ValueError(f"HOA: alias {an} defined twice")
                aliases[an] = self.label_expr(aps, aliases)
            elif key == "Acceptance":
                n_sets = self.integer()
                acceptance = self.acceptance()
            elif key == "acc-name":
                acc_name = tuple(self.header_values())
            elif key == "name":
                name = self.take("str")
            elif key == "tool":
                tool = tuple(self.take("str") for _ in range(2) if self.at("str"))
            elif key == "properties":
                properties.extend(self.header_values())
            else:
                if key[0].isupper():
                    raise ValueError(
                        f"HOA: header {key}: changes the meaning of the automaton and is "
                        "not supported"
                    )
                headers.append((key, " ".join(self.header_values())))
        self.take("mark", "--BODY--")
        if acceptance is None:
            raise ValueError("HOA: the Acceptance: header is missing")
        # body
        raw: list[tuple[int, Formula | None, tuple[int, ...], frozenset[int]]] = []
        state_names: dict[int, str] = {}
        declared: list[int] = []
        while not self.at("mark", "--END--"):
            if self.at("mark", "--ABORT--"):
                raise ValueError("HOA: the automaton was aborted (--ABORT--)")
            self.take("head", "State")
            state_label = None
            if self.at("punct", "["):
                self.take()
                state_label = self.label_expr(aps, aliases)
                self.take("punct", "]")
            s = self.integer()
            if s in declared:
                raise ValueError(f"HOA: state {s} listed twice")
            declared.append(s)
            if self.at("str"):
                state_names[s] = self.take("str")
            state_acc = self.acc_sig()
            edges = []
            while not (self.at("head", "State") or self.at("mark")):
                label = None
                if self.at("punct", "["):
                    if state_label is not None:
                        raise ValueError(f"HOA: state {s} has a label, so its edges may not")
                    self.take()
                    label = self.label_expr(aps, aliases)
                    self.take("punct", "]")
                dst = self.state_conj()
                edges.append((label, dst, self.acc_sig() | state_acc))
            labelled = [e[0] is not None for e in edges]
            if any(labelled) and not all(labelled):
                raise ValueError(f"HOA: state {s} mixes labelled and unlabelled edges")
            if edges and not any(labelled) and state_label is None:
                if len(edges) != 2 ** len(aps):
                    raise ValueError(
                        f"HOA: state {s} has {len(edges)} unlabelled edges; implicit labels "
                        f"need 2^{len(aps)}"
                    )
                edges = [(_implicit_label(i, aps), d, a) for i, (_, d, a) in enumerate(edges)]
            for label, dst, acc in edges:
                guard = state_label if state_label is not None else label
                raw.append((s, guard, dst, acc))
        self.take("mark", "--END--")
        if self.peek()[0] is not None:
            raise ValueError("HOA: text after --END-- (read one automaton per call)")
        highest = max(
            [-1, *declared, *(d for r in raw for d in r[2]), *(x for i in initial for x in i)]
        )
        if n_states is None:
            n_states = highest + 1
        elif highest >= n_states:
            raise ValueError(f"HOA: state {highest} used, but States: {n_states}")
        names = tuple(state_names.get(s) for s in range(n_states)) if state_names else ()
        return Automaton(
            n_states=n_states,
            initial=tuple(initial),
            aps=aps,
            n_sets=n_sets,
            acceptance=acceptance,
            edges=tuple(Edge(s, g, d, a) for s, g, d, a in raw),
            acc_name=acc_name,
            name=name,
            tool=tool,
            properties=tuple(properties),
            state_names=names,
            headers=tuple(headers),
        )


def _implicit_label(i: int, aps) -> Formula:
    """Label of the i-th implicit edge: proposition j is true iff bit j of i is 1."""
    lits = [
        Formula.ap(a) if i >> j & 1 else Formula("not", (Formula.ap(a),)) for j, a in enumerate(aps)
    ]
    if not lits:
        return Formula.true()
    f = lits[0]
    for lit in lits[1:]:
        f = Formula("and", (f, lit))
    return f


def read_hoa(source) -> Automaton:
    """Read one automaton in the HOA v1 format (`babiak2015hanoi`).

    ``source`` is the text itself (it starts with ``HOA:``) or a path
    (:class:`pathlib.Path`, or any other string); a missing file raises
    ``FileNotFoundError``. Reads every item of the format document's grammar:
    comments, aliases, implicit, state and transition labels, state and transition
    acceptance, universal branching. Unknown header items whose name starts with a lower-case
    letter are kept as text; unknown upper-case ones are refused, as the document asks.
    Raises ``ValueError`` for text that is not a valid automaton.
    """
    if isinstance(source, Path):
        source = source.read_text()
    elif not isinstance(source, str):
        raise TypeError("source must be HOA text or a path")
    elif not source.lstrip().startswith("HOA:"):
        # not HOA text: a file name
        try:
            source = Path(source).read_text()
        except OSError as err:
            raise FileNotFoundError(f"no HOA file {source!r} ({err.strerror})") from None
    return _HoaParser(_hoa_tokens(source)).automaton()
