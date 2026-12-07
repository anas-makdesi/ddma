"""Linear temporal logic formulas over named sets (roadmap MS.1).

A formula is a tree of :class:`Formula` nodes. Atomic propositions are names; a
:class:`~ddma.core.TemporalSpecification` maps each name to a set, and a proposition holds at
a state when the state lies in its set. :func:`parse_ltl` reads the syntax of Spot
(`duretlutz2026spot`, Sec. 2) for the LTL operators below, so that a formula written for
Spot means the same in ddma; :meth:`Formula.nnf` puts a formula in negation normal form
(release positive normal form, `baier2008principles`, Def. 5.23, Thm. 5.24), where
negation only stands in front of propositions.

Operators (``op``), with the spellings :func:`parse_ltl` accepts:

=============  ==============================  =============================================
``op``         spellings                       meaning
=============  ==============================  =============================================
``true``       ``true``, ``1``                 always holds
``false``      ``false``, ``0``                never holds
``ap``         ``a``, ``"any text"``           the state lies in the set named ``a``
``not``        ``!``, ``~``                    negation
``and``        ``&``, ``&&``, ``/\\``           conjunction
``or``         ``|``, ``||``, ``\\/``           disjunction
``implies``    ``->``, ``=>``, ``-->``         implication
``equiv``      ``<->``, ``<=>``, ``<-->``      equivalence
``xor``        ``xor``, ``^``                  exclusive or
``X``          ``X``                           next
``F``          ``F``, ``<>``                   eventually
``G``          ``G``, ``[]``                   always
``U``          ``U``                           (strong) until
``R``          ``R``, ``V``                    (weak) release
``W``          ``W``                           weak until
``M``          ``M``                           strong release
=============  ==============================  =============================================

Priorities, lowest first, as in Spot (`duretlutz2026spot`, Sec. 2.6): ``->`` and ``<->``
(right associative), ``xor``, ``|``, ``&`` (left associative), ``U W M R`` (right
associative), then the prefix operators ``F G``, ``X`` and ``!``. So ``!a U b & c`` reads
``((!a) U b) & c``. As in Spot, an identifier that starts with ``F``, ``G`` or ``X`` and is
not followed by a digit is that operator applied to the rest (``GFa`` is ``G F a``); quote a
name to avoid it (``"Fuel"``). Spot's ``X[!]``, SERE and PSL operators are not read.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

__all__ = ["Formula", "parse_ltl", "LTL_OPERATORS"]

#: operator -> number of arguments
LTL_OPERATORS = {
    "true": 0,
    "false": 0,
    "ap": 0,
    "not": 1,
    "X": 1,
    "F": 1,
    "G": 1,
    "and": 2,
    "or": 2,
    "implies": 2,
    "equiv": 2,
    "xor": 2,
    "U": 2,
    "R": 2,
    "W": 2,
    "M": 2,
}

_BOOLEAN = frozenset({"true", "false", "ap", "not", "and", "or", "implies", "equiv", "xor"})
_SPOT = {
    "and": "&",
    "or": "|",
    "implies": "->",
    "equiv": "<->",
    "xor": "xor",
    "U": "U",
    "R": "R",
    "W": "W",
    "M": "M",
}
# precedence used for printing with the fewest safe parentheses (higher binds tighter)
_PREC = {"implies": 1, "equiv": 1, "xor": 2, "or": 3, "and": 4, "U": 5, "R": 5, "W": 5, "M": 5}


@dataclass(frozen=True)
class Formula:
    """A node of an LTL formula: operator ``op`` (see :data:`LTL_OPERATORS`), the
    proposition ``name`` for ``op == "ap"``, and the sub-formulas ``args``.

    Build formulas with :func:`parse_ltl` or the constructors :meth:`ap`, :meth:`true`,
    :meth:`false`, :meth:`make`. Formulas are immutable and hashable; two formulas are equal
    when their trees are equal (not when they are merely equivalent).
    """

    op: str
    args: tuple = ()
    name: str | None = None

    def __post_init__(self):
        if self.op not in LTL_OPERATORS:
            raise ValueError(f"unknown LTL operator {self.op!r}")
        if len(self.args) != LTL_OPERATORS[self.op]:
            raise ValueError(f"{self.op} takes {LTL_OPERATORS[self.op]} arguments")
        if not all(isinstance(a, Formula) for a in self.args):
            raise TypeError("arguments must be Formula nodes")
        if (self.op == "ap") != (self.name is not None):
            raise ValueError("exactly the 'ap' nodes carry a name")
        if self.op == "ap" and (not isinstance(self.name, str) or not self.name):
            raise ValueError("a proposition needs a non-empty name")

    # ------------------------------------------------------------------ constructors
    @classmethod
    def ap(cls, name: str) -> Formula:
        """The atomic proposition ``name``."""
        return cls("ap", (), str(name))

    @classmethod
    def true(cls) -> Formula:
        """The constant true."""
        return cls("true")

    @classmethod
    def false(cls) -> Formula:
        """The constant false."""
        return cls("false")

    @classmethod
    def make(cls, op: str, *args: Formula) -> Formula:
        """The node ``op`` applied to ``args``."""
        return cls(op, tuple(args))

    # ------------------------------------------------------------------ queries
    def atoms(self) -> frozenset[str]:
        """Names of the atomic propositions that occur in the formula."""
        if self.op == "ap":
            return frozenset({self.name})
        out: frozenset[str] = frozenset()
        for a in self.args:
            out |= a.atoms()
        return out

    def is_boolean(self) -> bool:
        """Whether the formula has no temporal operator (a guard of an automaton edge)."""
        return self.op in _BOOLEAN and all(a.is_boolean() for a in self.args)

    def is_literal(self) -> bool:
        """Whether the formula is a proposition ``a`` or a negated proposition ``!a``."""
        return self.op == "ap" or (self.op == "not" and self.args[0].op == "ap")

    def is_nnf(self) -> bool:
        """Whether negation only stands in front of propositions and ``->``, ``<->`` and
        ``xor`` do not occur (release positive normal form, `baier2008principles`,
        Def. 5.23, here with the derived ``F``, ``G``, ``W`` and ``M`` kept)."""
        if self.op == "not":
            return self.args[0].op == "ap"
        if self.op in ("implies", "equiv", "xor"):
            return False
        return all(a.is_nnf() for a in self.args)

    def literals(self) -> frozenset[str]:
        """The literals of a formula in negation normal form, written ``"a"`` and ``"!a"``.

        Each literal is a proposition of its own on an abstraction (see
        :func:`~ddma.core.label_cells`): ``"a"`` holds on a cell inside the set of ``a``,
        ``"!a"`` on a cell disjoint from it. Raises ``ValueError`` if the formula is not in
        negation normal form (call :meth:`nnf` first).
        """
        if not self.is_nnf():
            raise ValueError("literals() needs a formula in negation normal form; call nnf()")
        return self._literals()

    def _literals(self) -> frozenset[str]:
        if self.op == "ap":
            return frozenset({self.name})
        if self.op == "not":
            return frozenset({"!" + self.args[0].name})
        out: frozenset[str] = frozenset()
        for a in self.args:
            out |= a._literals()
        return out

    # ------------------------------------------------------------------ negation normal form
    def nnf(self) -> Formula:
        """An equivalent formula in negation normal form.

        Negations are pushed to the propositions with the rules of `baier2008principles`,
        Sec. 5.1.5: :math:`\\neg\\neg\\varphi \\equiv \\varphi`, De Morgan,
        :math:`\\neg X\\varphi \\equiv X\\neg\\varphi`,
        :math:`\\neg F\\varphi \\equiv G\\neg\\varphi`,
        :math:`\\neg G\\varphi \\equiv F\\neg\\varphi` (Example 5.21),
        :math:`\\neg(\\varphi U \\psi) \\equiv \\neg\\varphi R \\neg\\psi` and
        :math:`\\neg(\\varphi R \\psi) \\equiv \\neg\\varphi U \\neg\\psi` (Def. 5.23 and
        the identity :math:`\\varphi U \\psi \\equiv \\neg(\\neg\\varphi R \\neg\\psi)`,
        p. 257), :math:`\\neg(\\varphi W \\psi) \\equiv (\\varphi \\wedge \\neg\\psi) U
        (\\neg\\varphi \\wedge \\neg\\psi)` (p. 253). For strong release the definition
        :math:`\\varphi M \\psi \\equiv \\psi U (\\varphi \\wedge \\psi)`
        (`duretlutz2026spot`, App. A) gives
        :math:`\\neg(\\varphi M \\psi) \\equiv \\neg\\psi R (\\neg\\varphi \\vee \\neg\\psi)`.
        Implication, equivalence and exclusive or are expanded:
        :math:`\\varphi \\to \\psi \\equiv \\neg\\varphi \\vee \\psi`,
        :math:`\\varphi \\leftrightarrow \\psi \\equiv (\\varphi \\wedge \\psi) \\vee
        (\\neg\\varphi \\wedge \\neg\\psi)`, and xor is the negated equivalence. The constants
        are kept (no simplification), so the result has the same propositions.
        """
        return _nnf(self, False)

    # ------------------------------------------------------------------ evaluation
    def holds(self, true_literals) -> bool:
        """Value of a Boolean formula in negation normal form when exactly the literals in
        ``true_literals`` (strings ``"a"``, ``"!a"``) are true and all others false.

        The formula is read as a *positive* formula over literals: ``"a"`` and ``"!a"`` are
        two independent propositions. On a cell where both are false (the cell meets the set
        of ``a`` without lying inside it) every literal of ``a`` is false, which makes the
        value conservative: if it is true, the formula holds at every point of the cell (see
        the Specifications page). Raises ``ValueError`` for a temporal or non-NNF formula.
        """
        if not self.is_boolean():
            raise ValueError("holds() evaluates Boolean formulas only")
        if not self.is_nnf():
            raise ValueError("holds() needs negation normal form; call nnf()")
        lits = frozenset(true_literals)
        return self._holds(lits)

    def _holds(self, lits) -> bool:
        op = self.op
        if op == "true":
            return True
        if op == "false":
            return False
        if op == "ap":
            return self.name in lits
        if op == "not":
            return "!" + self.args[0].name in lits
        if op == "and":
            return self.args[0]._holds(lits) and self.args[1]._holds(lits)
        return self.args[0]._holds(lits) or self.args[1]._holds(lits)  # "or"

    def evaluate(self, valuation) -> bool:
        """Value of a Boolean formula (any form) under a total valuation: ``valuation`` is
        the set of proposition names that are true; every other proposition is false."""
        if not self.is_boolean():
            raise ValueError("evaluate() evaluates Boolean formulas only")
        return _evaluate(self, frozenset(valuation))

    # ------------------------------------------------------------------ text and plain data
    def __str__(self) -> str:
        return _to_text(self)

    def to_spot(self) -> str:
        """The formula in Spot's syntax (:func:`parse_ltl` reads it back to an equal
        tree). Proposition names that are not plain identifiers are double-quoted."""
        return _to_text(self)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): ``{"op", "name", "args"}``, nested."""
        d: dict[str, Any] = {"op": self.op}
        if self.name is not None:
            d["name"] = self.name
        d["args"] = [a.to_dict() for a in self.args]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Formula:
        """Inverse of :meth:`to_dict`."""
        return cls(d["op"], tuple(cls.from_dict(a) for a in d.get("args", [])), d.get("name"))


def _neg(f: Formula) -> Formula:
    return Formula("not", (f,))


def _nnf(f: Formula, negate: bool) -> Formula:
    """Negation normal form of ``f`` (of ``!f`` when ``negate``)."""
    op, a = f.op, f.args
    if op == "true":
        return Formula.false() if negate else f
    if op == "false":
        return Formula.true() if negate else f
    if op == "ap":
        return _neg(f) if negate else f
    if op == "not":
        return _nnf(a[0], not negate)
    if op in ("X", "F", "G"):
        new = {"X": "X", "F": "G", "G": "F"}[op] if negate else op
        return Formula(new, (_nnf(a[0], negate),))
    if op in ("and", "or"):
        new = {"and": "or", "or": "and"}[op] if negate else op
        return Formula(new, (_nnf(a[0], negate), _nnf(a[1], negate)))
    if op == "implies":  # a -> b  ==  !a | b
        return _nnf(Formula("or", (_neg(a[0]), a[1])), negate)
    if op == "equiv":  # (a & b) | (!a & !b)
        e = Formula("or", (Formula("and", (a[0], a[1])), Formula("and", (_neg(a[0]), _neg(a[1])))))
        return _nnf(e, negate)
    if op == "xor":
        return _nnf(Formula("equiv", a), not negate)
    if not negate:
        return Formula(op, (_nnf(a[0], False), _nnf(a[1], False)))
    if op == "U":
        return Formula("R", (_nnf(a[0], True), _nnf(a[1], True)))
    if op == "R":
        return Formula("U", (_nnf(a[0], True), _nnf(a[1], True)))
    if op == "W":  # !(p W q) == (p & !q) U (!p & !q)
        left = Formula("and", (_nnf(a[0], False), _nnf(a[1], True)))
        right = Formula("and", (_nnf(a[0], True), _nnf(a[1], True)))
        return Formula("U", (left, right))
    # op == "M": p M q == q U (p & q), so !(p M q) == !q R (!p | !q)
    return Formula("R", (_nnf(a[1], True), Formula("or", (_nnf(a[0], True), _nnf(a[1], True)))))


def _evaluate(f: Formula, val: frozenset) -> bool:
    op, a = f.op, f.args
    if op == "true":
        return True
    if op == "false":
        return False
    if op == "ap":
        return f.name in val
    if op == "not":
        return not _evaluate(a[0], val)
    x, y = _evaluate(a[0], val), _evaluate(a[1], val)
    return {
        "and": x and y,
        "or": x or y,
        "implies": (not x) or y,
        "equiv": x == y,
        "xor": x != y,
    }[op]


_IDENT = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*\Z")
_RESERVED = {"true", "false", "xor", "F", "G", "M", "R", "U", "V", "W", "X"}


def _name_text(name: str) -> str:
    plain = (
        _IDENT.match(name)
        and name.lower() not in ("true", "false")
        and name not in _RESERVED
        and not (name[0] in "FGX" and not name[1:2].isdigit())
    )
    if plain:
        return name
    return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _to_text(f: Formula, parent: int = 0) -> str:
    op = f.op
    if op == "true":
        return "1"
    if op == "false":
        return "0"
    if op == "ap":
        return _name_text(f.name)
    if op in ("not", "X", "F", "G"):
        sym = "!" if op == "not" else op
        inner = _to_text(f.args[0], 10)
        sep = "" if op == "not" else " "
        return f"{sym}{sep}{inner}"
    p = _PREC[op]
    # always parenthesise nested binary operators: unambiguous for any reader
    text = f"{_to_text(f.args[0], p)} {_SPOT[op]} {_to_text(f.args[1], p)}"
    return f"({text})" if parent > 0 else text


# ---------------------------------------------------------------------- parser

_TOKEN = re.compile(
    r"""\s*(?:
        (?P<str>"(?:\\.|[^"\\])*")
      | (?P<op><-->|<->|<=>|-->|->|=>|&&|\|\||/\\|\\/|\[\]|<>|[!~&|()^])
      | (?P<id>[a-zA-Z_][a-zA-Z0-9_]*)
      | (?P<num>[01](?![0-9a-zA-Z_]))
    )""",
    re.VERBOSE,
)

_SYMBOL = {
    "!": "not",
    "~": "not",
    "&": "and",
    "&&": "and",
    "/\\": "and",
    "|": "or",
    "||": "or",
    "\\/": "or",
    "->": "implies",
    "=>": "implies",
    "-->": "implies",
    "<->": "equiv",
    "<=>": "equiv",
    "<-->": "equiv",
    "^": "xor",
    "[]": "G",
    "<>": "F",
    "(": "(",
    ")": ")",
}
_KEYWORD = {"xor": "xor", "U": "U", "R": "R", "V": "R", "W": "W", "M": "M"}
_PREFIX = {"not", "X", "F", "G"}
_BINARY_TEMPORAL = {"U", "R", "W", "M"}


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Tokens ``(kind, value)``: kind is ``"op"`` (value an operator name or a bracket),
    ``"ap"`` (value a proposition name) or ``"const"`` (``true``/``false``)."""
    out: list[tuple[str, str]] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None or m.end() == pos:
            raise ValueError(f"cannot read the formula at position {pos}: {text[pos : pos + 10]!r}")
        pos = m.end()
        if m.group("str") is not None:
            raw = m.group("str")[1:-1]
            out.append(("ap", re.sub(r"\\(.)", r"\1", raw)))
        elif m.group("op") is not None:
            out.append(("op", _SYMBOL[m.group("op")]))
        elif m.group("num") is not None:
            out.append(("const", "true" if m.group("num") == "1" else "false"))
        else:
            ident = m.group("id")
            if ident.lower() in ("true", "false"):
                out.append(("const", ident.lower()))
                continue
            # Spot: an identifier starting with F, G or X not followed by a digit is that
            # operator applied to the rest of the identifier ("GFa" = G F a)
            while ident[0] in "FGX" and len(ident) > 1 and not ident[1].isdigit():
                out.append(("op", ident[0]))
                ident = ident[1:]
            if ident.lower() in ("true", "false"):
                out.append(("const", ident.lower()))
            elif ident in ("F", "G", "X"):
                out.append(("op", ident))
            elif ident in _KEYWORD:
                out.append(("op", _KEYWORD[ident]))
            else:
                out.append(("ap", ident))
    return out


class _Parser:
    def __init__(self, tokens):
        self.t = tokens
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, value=None):
        tok = self.peek()
        if tok[0] is None:
            raise ValueError("unexpected end of the formula")
        if value is not None and tok != ("op", value):
            raise ValueError(f"expected {value!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self) -> Formula:
        f = self.implication()
        if self.peek()[0] is not None:
            raise ValueError(f"unexpected {self.peek()[1]!r} after a complete formula")
        return f

    def implication(self) -> Formula:  # right associative, lowest
        left = self.xor()
        tok = self.peek()
        if tok in (("op", "implies"), ("op", "equiv")):
            self.take()
            return Formula(tok[1], (left, self.implication()))
        return left

    def _left(self, op, sub) -> Formula:
        f = sub()
        while self.peek() == ("op", op):
            self.take()
            f = Formula(op, (f, sub()))
        return f

    def xor(self) -> Formula:
        return self._left("xor", self.disjunction)

    def disjunction(self) -> Formula:
        return self._left("or", self.conjunction)

    def conjunction(self) -> Formula:
        return self._left("and", self.temporal)

    def temporal(self) -> Formula:  # U W M R, right associative
        left = self.prefix()
        tok = self.peek()
        if tok[0] == "op" and tok[1] in _BINARY_TEMPORAL:
            self.take()
            return Formula(tok[1], (left, self.temporal()))
        return left

    def prefix(self) -> Formula:
        tok = self.peek()
        if tok[0] == "op" and tok[1] in _PREFIX:
            self.take()
            return Formula(tok[1], (self.prefix(),))
        return self.atom()

    def atom(self) -> Formula:
        kind, value = self.take()
        if kind == "ap":
            return Formula.ap(value)
        if kind == "const":
            return Formula(value)
        if value == "(":
            f = self.implication()
            self.take(")")
            return f
        raise ValueError(f"unexpected {value!r}")


def parse_ltl(text: str) -> Formula:
    """Read an LTL formula written in Spot's syntax (see the module docstring for the
    operators and their priorities, `duretlutz2026spot`, Sec. 2). Raises ``ValueError``
    for text it cannot read.

    >>> str(parse_ltl("G !avoid & G F target1"))
    'G !avoid & G F target1'
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("an LTL formula must be a non-empty string")
    return _Parser(_tokenize(text)).parse()
