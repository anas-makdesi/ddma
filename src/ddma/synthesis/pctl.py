"""Formulas of probabilistic computation tree logic (PCTL) on finite random models.

A formula such as ``P>=0.9 [ (!obs & P<0.05 [ X obs ]) U des ]`` speaks about the state a run starts
in: "with probability at least 0.9 the run gets to ``des``, and until then stays out of ``obs`` and
in states from which the next step hits ``obs`` with probability below 0.05". :func:`check_formula`
sorts the states of a finite model with sets of distributions into those that satisfy the formula
for certain, those that violate it for certain and the undecided rest, as in
`lahijanian2015formal`, Secs. III-B and V. :func:`formula_bounds` does this for a system with random
noise, through its finite model.

**Whom the formula speaks about.** ``P>=p [...]`` holds at a state if the probability is at least
``p`` for *every* controller and every choice of the adversary (Def. 7 of the source). To look for a
controller use :func:`synthesize_formula`.

**Formulas in formulas.** The source counts undecided states as violating the inner formula
(Sec. V). That is right for a lower bound, not for an upper one, nor under a negation. Here an inner
formula gives two sets of states, those that surely and those that possibly satisfy it; the lower
number uses the first and the upper number the second (`fecher2006dont`, Fig. 4; R-0108, item 1).

**Syntax** (that of PRISM, `kwiatkowska2011prism`, for these operators): names (``obs`` or
``"obs"``), ``true``, ``false``, ``!``, ``&``, ``|``, ``=>`` (lowest), parentheses, and
``P~p [ path ]`` with ``~`` one of ``<``, ``<=``, ``>``, ``>=`` and a path formula ``X a``,
``a U b``, ``a U<=k b``, ``F b``, ``F<=k b``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..core.capability import has
from ..core.finite_model.random_abstraction import (
    APPROXIMATE,
    KIND,
    FiniteStochasticDynamics,
    RefinedPolicy,
    _ask_probability,
    _covers_inputs,
    _masks,
)
from ..core.goal.unlimited import highest_reach, lowest_reach
from ..core.guarantee.abstractions import Abstraction
from ..core.guarantee.guarantees import Citation, Guarantee, ValueBounds
from ..core.relation.relations import _single_valued

__all__ = [
    "FormulaCheck",
    "FormulaSynthesis",
    "PCTLFormula",
    "check_formula",
    "formula_bounds",
    "parse_pctl",
    "synthesize_formula",
]

_RELATIONS = {
    "<": np.less,
    "<=": np.less_equal,
    ">": np.greater,
    ">=": np.greater_equal,
}
#: a computed probability closer than this to a threshold decides nothing (per step)
_ROUNDING = 1e-12
_ARITY = {"true": 0, "false": 0, "ap": 0, "not": 1, "and": 2, "or": 2, "P": 1, "X": 1, "U": 2}


@dataclass(frozen=True)
class PCTLFormula:
    """A node of a formula. ``op``: ``true``, ``false``, ``ap`` (with ``name``), ``not``, ``and``,
    ``or``, ``P`` (with ``relation`` and ``bound``; its argument is a path formula), and the path
    operators ``X`` and ``U`` (with ``steps``, None without a limit)."""

    op: str
    args: tuple = ()
    name: str | None = None
    relation: str | None = None
    bound: float | None = None
    steps: int | None = None

    def __post_init__(self):
        if len(self.args) != _ARITY.get(self.op, -1):
            raise ValueError(f"{self.op!r} is no operator with {len(self.args)} arguments")
        for a in self.args:
            if a.is_path != (self.op == "P"):
                raise ValueError(
                    "P needs a path formula (X, U, F) in its brackets, and only P can have one"
                )
        if self.op == "P" and (self.relation not in _RELATIONS or not 0 <= self.bound <= 1):
            raise ValueError("P needs a relation <, <=, >, >= and a bound between 0 and 1")
        if self.steps is not None and (self.steps < 0 or self.steps != int(self.steps)):
            raise ValueError("a number of steps must be a non-negative integer")

    @property
    def is_path(self) -> bool:
        """Whether this is a path formula (``X`` or ``U``)."""
        return self.op in ("X", "U")

    def propositions(self) -> tuple:
        """The names in the formula, in the order they appear."""
        own = (self.name,) if self.op == "ap" else ()
        return tuple(dict.fromkeys(own + tuple(n for a in self.args for n in a.propositions())))

    def goal_needs(self) -> frozenset:
        """The features a relation has to keep for this formula
        (:func:`ddma.core.goal_needs`)."""
        out = {"order", "any_direction", "probability"}
        if self.op == "X" or self.steps is not None:
            out.add("steps")
        return frozenset(out.union(*(a.goal_needs() for a in self.args)))

    def __str__(self) -> str:
        """The formula in PRISM's syntax; :func:`parse_pctl` reads it back."""
        a = [str(x) for x in self.args]
        if self.op in ("true", "false"):
            return self.op
        if self.op == "ap":
            return f'"{self.name}"'
        if self.op == "not":
            return f"!{a[0]}"
        if self.op in ("and", "or"):
            return f"({a[0]} {'&' if self.op == 'and' else '|'} {a[1]})"
        if self.op == "P":
            return f"P{self.relation}{self.bound!r} [ {a[0]} ]"
        if self.op == "X":
            return f"X {a[0]}"
        return f"{a[0]} U{'' if self.steps is None else f'<={self.steps}'} {a[1]}"


# ------------------------------------------------------------------ reading
_NUMBER = r"\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?"
_TOKEN = re.compile(
    rf"""\s*(?:
        (?P<prob>P\s*(?P<rel><=|>=|<|>)\s*(?P<bound>{_NUMBER}))
      | (?P<until>[UF]\s*<=\s*(?P<steps>\d+))
      | "(?P<str>[^"]+)"
      | (?P<id>[A-Za-z_]\w*)
      | (?P<op>=>|[!&|()\[\]])
    )""",
    re.VERBOSE,
)
_WORDS = ("true", "false", "X", "U", "F")


def _tokenize(text: str) -> list:
    out, pos, text = [], 0, text.rstrip()
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            raise ValueError(f"cannot read the formula at {text[pos : pos + 12]!r}")
        pos = m.end()
        if m["prob"]:
            out.append(("P", (m["rel"], float(m["bound"]))))
        elif m["until"]:
            out.append((m["until"][0], int(m["steps"])))
        elif m["str"]:
            out.append(("ap", m["str"]))
        elif m["id"]:
            word = m["id"]
            out.append((word, None) if word in _WORDS else ("ap", word))
        else:
            out.append((m["op"], None))
    return [*out, ("end", None)]


class _Parser:
    def __init__(self, text):
        self.tokens, self.k = _tokenize(text), 0

    def take(self, *kinds):
        """The value of the next token if it is of one of these kinds, else ValueError."""
        kind, value = self.tokens[self.k]
        if kinds and kind not in kinds:
            raise ValueError(f"expected {' or '.join(kinds)}, found {kind!r}")
        self.k += 1
        return kind, value

    def sees(self, *kinds) -> bool:
        return self.tokens[self.k][0] in kinds

    def implication(self):
        left = self.binary("|", "or", lambda: self.binary("&", "and", self.unary))
        if not self.sees("=>"):
            return left
        self.take()
        return PCTLFormula("or", (PCTLFormula("not", (left,)), self.implication()))

    def binary(self, token, op, operand):
        left = operand()
        while self.sees(token):
            self.take()
            left = PCTLFormula(op, (left, operand()))
        return left

    def unary(self):
        kind, value = self.take("!", "(", "ap", "true", "false", "P")
        if kind == "!":
            return PCTLFormula("not", (self.unary(),))
        if kind == "(":
            f = self.implication()
            self.take(")")
            return f
        if kind == "ap":
            return PCTLFormula("ap", name=value)
        if kind != "P":
            return PCTLFormula(kind)
        self.take("[")
        path = self.path()
        self.take("]")
        return PCTLFormula("P", (path,), relation=value[0], bound=value[1])

    def path(self):
        if self.sees("X"):
            self.take()
            return PCTLFormula("X", (self.implication(),))
        if self.sees("F"):
            left = PCTLFormula("true")
        else:
            left = self.implication()
            if self.sees("F"):
                raise ValueError("F takes no formula on its left; use U")
        steps = self.take("U", "F")[1]
        return PCTLFormula("U", (left, self.implication()), steps=steps)


def parse_pctl(text: str) -> PCTLFormula:
    """Read a formula (syntax: see the module). ``ValueError`` for text it cannot read.

    >>> str(parse_pctl("P>=0.9 [ (!obs & P<0.05 [X obs]) U des ]"))
    'P>=0.9 [ (!"obs" & P<0.05 [ X "obs" ]) U "des" ]'
    """
    if isinstance(text, PCTLFormula):
        return text
    p = _Parser(text)
    f = p.implication()
    p.take("end")
    return f


# ------------------------------------------------------------------ on a finite model
@dataclass(frozen=True, eq=False)
class FormulaCheck:
    """What :func:`check_formula` finds, per state of the model.

    - ``yes``: the formula surely holds; ``no``: it surely does not; neither: undecided. With
      several inputs ``P>=p [...]`` is in ``no`` only when *no* controller satisfies the bound, so a
      state in which one does and one does not stays undecided. A probability within rounding of
      ``p`` (1e-12 per step) leaves the state undecided too;
    - ``lower``, ``upper``: for a formula ``P~p [...]``, bounds on the probability of the path
      formula over all controllers and adversaries. None for other formulas.
    - ``guarantee``: from :func:`formula_bounds`; None for a statement about the model only."""

    formula: PCTLFormula
    yes: np.ndarray
    no: np.ndarray
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    guarantee: Guarantee | None = None

    @property
    def undecided(self) -> np.ndarray:
        """The states that are neither in ``yes`` nor in ``no``."""
        return ~self.yes & ~self.no


def _extreme(model, V, highest: bool, pairs) -> np.ndarray:
    """Smallest (largest) mean of ``V`` after one step over the inputs in ``pairs``; 0 in states
    without one."""
    state = pairs // model.n_inputs
    out = np.full(model.n_states, -np.inf if highest else np.inf)
    (np.maximum if highest else np.minimum).at(out, state, model.mean(V, highest, pairs))
    return np.where(np.isfinite(out), np.clip(out, 0.0, 1.0), 0.0)


def path_bound(model, path: PCTLFormula, sets, highest: bool, pairs=None) -> np.ndarray:
    """The smallest (largest, with ``highest``) probability of the path formula from each state
    over the inputs ``pairs`` (pair numbers; default every enabled pair) and the distributions.
    ``sets``: a mask per argument of ``path``. A run that comes to a state where it needs an input
    and has none fails. Without a limit on the steps these are checked bounds (R-0095), else the
    values of the recursion (R-0089, item 2)."""
    if pairs is None:
        pairs = np.flatnonzero(np.asarray(model.enabled_mask, bool))
    if path.op == "X":
        return _extreme(model, sets[0].astype(float), highest, pairs)
    keep, goal = sets
    pairs = pairs[(keep & ~goal)[pairs // model.n_inputs]]
    if path.steps is None:
        return (highest_reach if highest else lowest_reach)(model, pairs, goal)
    V = goal.astype(float)
    for _ in range(path.steps):
        V = np.where(goal, 1.0, _extreme(model, V, highest, pairs))
    return V


def _labels(model, propositions: Mapping, names) -> dict:
    """``name -> (surely, possibly)`` masks over the states."""
    out = {}
    for name in names:
        if name not in propositions:
            raise KeyError(f"no set for the proposition {name!r}")
        value = propositions[name]
        pair = value if isinstance(value, tuple) else (value, value)
        pair = tuple(np.asarray(v) for v in pair)
        if len(pair) != 2 or any(v.shape != (model.n_states,) or v.dtype != bool for v in pair):
            raise ValueError(f"{name!r} needs a mask with one boolean per state, or two of them")
        if np.any(pair[0] & ~pair[1]):
            raise ValueError(f"{name!r}: a state surely in the set is also possibly in it")
        out[name] = pair
    return out


def _clear(f: PCTLFormula, value) -> np.ndarray:
    """Where a computed probability is far enough from the threshold of ``P~p`` to compare them:
    more than rounding, or exactly 0 or 1, the numbers that come out of rows without rounding."""
    slack = _ROUNDING * (1 + (f.args[0].steps or 0))
    exact = (value == f.bound) & ((value == 0) | (value == 1))
    return (np.abs(value - f.bound) > slack) | exact


def _surely(f: PCTLFormula, value) -> np.ndarray:
    return _RELATIONS[f.relation](value, f.bound) & _clear(f, value)


def _surely_not(f: PCTLFormula, value) -> np.ndarray:
    return ~_RELATIONS[f.relation](value, f.bound) & _clear(f, value)


def _sat(model, f: PCTLFormula, labels) -> tuple:
    """``(surely, possibly, lower, upper)``; the last two are None unless ``f`` is ``P~p``."""
    n = model.n_states
    if f.op in ("true", "false"):
        both = np.full(n, f.op == "true")
        return both, both, None, None
    if f.op == "ap":
        return *labels[f.name], None, None
    if f.op == "P":
        path = f.args[0]
        inner = [_sat(model, a, labels)[:2] for a in path.args]
        lower = path_bound(model, path, [s for s, _ in inner], False)
        upper = path_bound(model, path, [m for _, m in inner], True)
        ends = (lower, upper) if f.relation[0] == ">" else (upper, lower)
        return _surely(f, ends[0]), ~_surely_not(f, ends[1]), lower, upper
    parts = [_sat(model, a, labels)[:2] for a in f.args]
    if f.op == "not":
        return ~parts[0][1], ~parts[0][0], None, None
    op = np.logical_and if f.op == "and" else np.logical_or
    return op(parts[0][0], parts[1][0]), op(parts[0][1], parts[1][1]), None, None


def check_formula(model, formula, propositions: Mapping) -> FormulaCheck:
    """Which states of the finite model ``model`` (:class:`~ddma.core.StochasticTransitions`)
    satisfy the formula (a :class:`PCTLFormula` or its text), for every controller and adversary.

    ``propositions`` maps each name to a mask over the states, or to two masks ``(surely,
    possibly)`` for labels that are not known exactly. For nested formulas the bounds use the
    states that surely, respectively possibly, satisfy the inner formula, so ``yes`` and ``no``
    are right for either (R-0108, item 1)."""
    formula = parse_pctl(formula)
    if formula.is_path:
        raise ValueError("give a state formula, such as P>=0.9 [ ... ]")
    labels = _labels(model, propositions, formula.propositions())
    surely, possibly, lower, upper = _sat(model, formula, labels)
    return FormulaCheck(formula, surely, ~possibly, lower, upper)


# ------------------------------------------------------------------ on the system
def _model_of(abstraction: Abstraction, formula: PCTLFormula):
    """The finite model, if its relation carries the formula over."""
    r = abstraction.relation
    if r is None or r.kind not in (KIND, APPROXIMATE):
        raise ValueError(f"needs an abstraction with a {KIND} or a {APPROXIMATE} relation")
    _ask_probability(formula, abstraction)
    if not _single_valued(r.witness):
        raise NotImplementedError("needs one abstract state per concrete state")
    if not has(abstraction.abstract, FiniteStochasticDynamics):
        raise ValueError(
            "needs a finite abstract system with numbered inputs (temporal goals with input "
            "vectors are not offered yet)"
        )
    return abstraction.abstract.stochastic_transitions()


def _guarantee(abstraction: Abstraction, f: PCTLFormula, conditions: str) -> Guarantee:
    return Guarantee(
        ValueBounds(str(f), f.args[0].steps if f.op == "P" else None, conditions),
        sources=(
            Citation("lahijanian2015formal", "Def. 7, Sec. V (the logic, sure and undecided)"),
            Citation("fecher2006dont", "Fig. 4, Thm. 4 (inner formulas)"),
        ),
        depends_on=abstraction.guarantees,
        results=("R-0096", "R-0108"),
        note="proved in R-0096, items 2, 10, and R-0108, item 1; noise independent over time; the "
        "sets of states that satisfy inner formulas are measurable; a run that reaches a state "
        "without an enabled input counts as one that fails its path formula, also in upper "
        "bounds; not rounded outward",
    )


def _system_labels(abstraction, model, formula, sets) -> dict:
    names = formula.propositions()
    missing = [a for a in names if a not in sets]
    if missing:
        raise KeyError(f"no set for the propositions {missing}")
    return _labels(model, {a: tuple(_masks(abstraction, sets[a])) for a in names}, names)


def _controllers(abstraction) -> str:
    if _covers_inputs(abstraction):
        return "every controller"
    return "controllers whose input at each step answers an abstract input enabled in the cell"


def formula_bounds(abstraction: Abstraction, formula, sets: Mapping) -> FormulaCheck:
    """Which states of the concrete random system of ``abstraction`` satisfy the formula, per
    abstract state: in ``yes`` every concrete state of the cell does, in ``no`` none does.

    ``sets`` maps each name to a set of concrete states, or to a mask over the abstract states that
    says exactly which cells make up the set (for a grid with one entry for the outside at the
    end). The relation must have no error per step (:func:`~ddma.core.interval_abstraction`)."""
    formula = parse_pctl(formula)
    model = _model_of(abstraction, formula)
    found = check_formula(model, formula, _system_labels(abstraction, model, formula, sets))
    guarantee = _guarantee(abstraction, formula, "for " + _controllers(abstraction))
    return FormulaCheck(found.formula, found.yes, found.no, found.lower, found.upper, guarantee)


@dataclass(frozen=True, eq=False)
class FormulaSynthesis:
    """What :func:`synthesize_formula` finds for ``P>=p [ path ]``, per abstract state.

    - ``lower``: with ``controller`` the path formula holds with at least this probability;
    - ``upper``: no controller of the class in the guarantee reaches a larger probability;
    - ``own_upper``: ``controller`` itself does not reach a larger one. The source reports
      ``lower`` and ``own_upper``;
    - ``yes``: ``controller`` satisfies the bound of the formula for certain; ``no``: no controller
      does; ``own_no``: this one does not."""

    formula: PCTLFormula
    yes: np.ndarray
    no: np.ndarray
    own_no: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    own_upper: np.ndarray
    controller: RefinedPolicy
    guarantee: Guarantee


def _own_upper(model, path, sets, policy) -> np.ndarray:
    """Largest probability of the path formula under ``policy``; where it has no input, any
    enabled input may be used."""
    enabled = np.asarray(model.enabled_mask, bool)

    def pairs(inputs):
        used = np.where((inputs < 0)[:, None], enabled, False)
        q = np.flatnonzero(inputs >= 0)
        used[q, inputs[q]] = True
        return np.flatnonzero(used)

    if path.op == "X" or path.steps is None:
        return path_bound(model, path, sets, True, pairs(policy if policy.ndim == 1 else policy[0]))
    keep, goal = sets
    V = goal.astype(float)
    for inputs in policy[::-1]:
        p = pairs(inputs)
        p = p[(keep & ~goal)[p // model.n_inputs]]
        V = np.where(goal, 1.0, _extreme(model, V, True, p))
    return V


def synthesize_formula(abstraction: Abstraction, formula, sets: Mapping) -> FormulaSynthesis:
    """A controller of the concrete random system that makes the probability in the formula
    ``P>=p [ path ]`` (or ``P>p``) as large as the finite model can guarantee, from every cell
    (`lahijanian2015formal`, Sec. VII).

    ``sets``: as in :func:`formula_bounds`. An inner formula speaks about all controllers, not only
    the one that is found (Def. 7 of the source)."""
    formula = parse_pctl(formula)
    if formula.op != "P" or formula.relation[0] != ">":
        raise ValueError("synthesis needs a formula P>=p [ ... ] or P>p [ ... ]")
    model, path = _model_of(abstraction, formula), formula.args[0]
    labels = _system_labels(abstraction, model, formula, sets)
    inner = [_sat(model, a, labels)[:2] for a in path.args]
    sure, possible = [s for s, _ in inner], [m for _, m in inner]
    enabled = np.asarray(model.enabled_mask, bool)
    if path.op == "X":
        mean = np.full(enabled.size, -np.inf)
        pairs = np.flatnonzero(enabled)
        mean[pairs] = model.mean(sure[0].astype(float), False, pairs)
        mean = mean.reshape(enabled.shape)
        choice = np.where(enabled.any(axis=1), mean.argmax(axis=1), -1)
        lower = np.clip(mean.max(axis=1), 0.0, 1.0)
        policy = choice[None].astype(np.int32)
    else:
        keep, goal = sure
        found = model.reach_avoid_probability(goal, ~keep & ~goal, path.steps)
        lower, policy = found.lower, found.policy
    upper = path_bound(model, path, possible, True)
    own = np.minimum(_own_upper(model, path, possible, policy), upper)
    guarantee = _guarantee(abstraction, formula, "upper bound: for " + _controllers(abstraction))
    return FormulaSynthesis(
        formula,
        _surely(formula, lower),
        _surely_not(formula, upper),
        _surely_not(formula, own),
        lower,
        upper,
        own,
        RefinedPolicy(policy, abstraction, guarantee),
        guarantee,
    )
