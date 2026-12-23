"""Transition systems on integer variables, written once and read both as numbers and as
formulas of a solver.

Source of the system class: `abate2024bisimulation` (Abate, Giacobbe, Schnitzer, CAV 2024),
Def. 1 (transition systems, deterministic when every state has one successor), Sec. 4.2 (states
:math:`S \\subseteq \\mathbb{Z}^n`, and eq. (8): the propositions of a state are given by
predicates). Several successor functions (:attr:`IntegerProgram.steps`) describe a system with
bounded branching, `abate2025branching` eq. (4); :mod:`ddma.methods.bisimulation_learning` takes
one. The class is a software design (new; no published source).

A program is given by Python functions of the state :math:`x = (x_1, \\dots, x_n)` that use
``+ - *``, comparisons, and the helpers :func:`ite`, :func:`both`, :func:`either`,
:func:`negate` in place of ``if``, ``and``, ``or``, ``not``. The same functions are called with
integers (one step of a run) and with variables of the solver Z3 (`demoura2008z3`), so the proof
speaks of the program that runs. Python's integers and Z3's integers are both unbounded: no
overflow is modelled.

Needs the optional package ``z3-solver`` (``pip install "ddma[smt]"``) for everything except
running the program on numbers."""

from __future__ import annotations

import itertools
import math
import numbers
import threading
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "IntegerProgram",
    "SolverUndecided",
    "both",
    "either",
    "ite",
    "negate",
]


class SolverUndecided(RuntimeError):
    """The solver answered neither yes nor no (time limit, or arithmetic it cannot decide)."""


def _z3():
    try:
        import z3
    except ImportError as e:  # pragma: no cover - CI installs it
        raise ImportError(
            'this function needs the solver Z3: pip install "ddma[smt]" (package z3-solver)'
        ) from e
    return z3


_GUARD = threading.RLock()


@contextmanager
def no_python_branches():
    """While a function is called with solver terms: ``if``, ``and``, ``or``, ``not`` and chained
    comparisons on a term, and looking up a term or a comparison in a table (a dictionary, a set,
    a cache of earlier results), raise ``TypeError`` in this thread.
    (By itself Z3 lets ``if x == 5`` pass and takes the second branch.) ``~`` on a
    condition raises too: in Python ``~True`` is -2, which counts as true. Not caught: ``is``
    and ``match`` with ``case True`` on a condition, and lookups by the text of a term."""
    z3, me = _z3(), threading.get_ident()

    def refuse(self):
        if threading.get_ident() != me:
            return z3.AstRef.__bool__(self)
        raise TypeError(
            f"'{self}' was used as a yes or no; write ite, both, either and negate in place of "
            "if, and, or, not (and of chained comparisons)"
        )

    def refuse_table(self):
        if threading.get_ident() != me:
            return z3.AstRef.__hash__(self)
        raise TypeError(
            f"'{self}' was looked up in a table (a dictionary, a set, or a cached function); "
            "write ite in place of the table and leave out the cache"
        )

    def refuse_invert(self):
        if threading.get_ident() != me:
            return z3.Not(self)
        raise TypeError(f"'~' was used on '{self}'; write negate, since ~True is -2 in Python")

    with _GUARD:
        old = [
            (c, k, c.__dict__.get(k))
            for c, k in [
                (z3.BoolRef, "__bool__"),
                (z3.BoolRef, "__hash__"),
                (z3.BoolRef, "__invert__"),
                (z3.ArithRef, "__hash__"),
            ]
        ]
        z3.BoolRef.__bool__, z3.BoolRef.__invert__ = refuse, refuse_invert
        z3.BoolRef.__hash__ = z3.ArithRef.__hash__ = refuse_table
        try:
            yield
        finally:
            for c, k, v in old:
                if v is None:
                    delattr(c, k)
                else:
                    setattr(c, k, v)


def _is_truth(v) -> bool:
    return isinstance(v, (bool, np.bool_))


def _integer_term(v):
    """A value returned by a program's function as an integer term (true is 1)."""
    z3 = _z3()
    if isinstance(v, z3.BoolRef):
        return z3.If(v, 1, 0)
    return z3.IntVal(int(v)) if _is_truth(v) or isinstance(v, numbers.Integral) else v


def feature_values(features, x) -> tuple:
    """The features of a state, as exact integers, or as integer terms when ``x`` are terms."""
    if features is None:
        return tuple(x)
    if _symbolic(*x):
        with no_python_branches():
            return tuple(_integer_term(v) for v in features(x))
    out = tuple(features(x))
    if not all(_is_truth(v) or isinstance(v, numbers.Integral) for v in out):
        raise ValueError(f"features must be integers, at {x} they are {out}")
    return tuple(int(v) for v in out)


def _symbolic(*values) -> bool:
    return any(hasattr(v, "sexpr") for v in values)


def ite(condition, then, otherwise):
    """``then`` where ``condition`` holds and ``otherwise`` elsewhere (numbers or solver
    terms)."""
    if _symbolic(condition):
        return _z3().If(condition, then, otherwise)
    return then if condition else otherwise


def both(*conditions):
    """All conditions hold (true for none)."""
    if _symbolic(*conditions):
        return _z3().And(*conditions)
    return all(conditions)


def either(*conditions):
    """At least one condition holds (false for none)."""
    if _symbolic(*conditions):
        return _z3().Or(*conditions)
    return any(conditions)


def negate(condition):
    """The condition does not hold."""
    return _z3().Not(condition) if _symbolic(condition) else not condition


@dataclass(frozen=True, eq=False)
class IntegerProgram:
    """A transition system on :math:`S \\subseteq \\mathbb{Z}^n` with finitely many successor
    functions.

    - ``variables``: the names of the :math:`n` integer variables.
    - ``steps``: the successor function :math:`T`, or a tuple of functions
      :math:`\\sigma_1, \\dots, \\sigma_k` (:math:`x \\to \\sigma_i(x)` for every :math:`i`). Each
      takes the tuple of the variables and returns the tuple of their next values.
    - ``labels``: name of each atomic proposition and the predicate that says where it holds.
    - ``domain``: predicate of :math:`S`; None for all of :math:`\\mathbb{Z}^n`. Every successor
      of a state of :math:`S` must lie in :math:`S` (:meth:`check_domain`).
    - ``initial``: predicate of the initial states; None for all of :math:`S`.
    - ``name``: a name for reports.

    Write the functions with :func:`ite`, :func:`both`, :func:`either`, :func:`negate`, never
    with ``if``, ``and``, ``or``, ``not``, ``~``, a table lookup or a cached function: on solver
    terms these raise an error. Never compare a condition with ``is`` or ``match`` it, and do not
    divide with ``/``: these pass without an error and can mean something else to the solver.
    Construction also compares the two readings of every function on small states and raises when
    they differ (:meth:`compare_readings`; a test, not a proof)."""

    variables: tuple
    steps: Callable | tuple
    labels: Mapping
    domain: Callable | None = None
    initial: Callable | None = None
    name: str = "program"
    _terms: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        names = tuple(str(v) for v in self.variables)
        if not names or len(set(names)) != len(names):
            raise ValueError("give at least one variable, and distinct names")
        object.__setattr__(self, "variables", names)
        steps = (self.steps,) if callable(self.steps) else tuple(self.steps)
        if not steps:
            raise ValueError("a program needs at least one successor function")
        object.__setattr__(self, "steps", steps)
        object.__setattr__(self, "labels", {str(k): v for k, v in self.labels.items()})
        self.compare_readings()

    @property
    def dim(self) -> int:
        """The number of variables."""
        return len(self.variables)

    @property
    def deterministic(self) -> bool:
        """True with one successor function."""
        return len(self.steps) == 1

    # ------------------------------------------------------------------ on numbers
    def _state(self, x) -> tuple:
        out = tuple(int(v) for v in x)
        if len(out) != self.dim or any(o != v for o, v in zip(out, x)):
            raise ValueError(f"a state is {self.dim} integers ({', '.join(self.variables)})")
        return out

    def successors(self, x) -> tuple:
        """The successors of the state ``x``, one per function of :attr:`steps`."""
        x = self._state(x)
        return tuple(self._state(f(x)) for f in self.steps)

    def step(self, x) -> tuple:
        """The successor of ``x`` in a deterministic program."""
        if not self.deterministic:
            raise ValueError(f"{self.name} has {len(self.steps)} successors per state")
        return self.successors(x)[0]

    def run(self, x, n: int) -> list:
        """The ``n + 1`` first states of the run from ``x`` (deterministic program)."""
        out = [self._state(x)]
        for _ in range(int(n)):
            out.append(self.step(out[-1]))
        return out

    def observation(self, x) -> frozenset:
        """The names of the propositions that hold at ``x``."""
        x = self._state(x)
        return frozenset(k for k, p in self.labels.items() if p(x))

    def in_domain(self, x) -> bool:
        """True when ``x`` lies in :math:`S`."""
        x = self._state(x)
        return True if self.domain is None else bool(self.domain(x))

    def is_initial(self, x) -> bool:
        """True when ``x`` is an initial state."""
        x = self._state(x)
        return self.in_domain(x) and (True if self.initial is None else bool(self.initial(x)))

    # ------------------------------------------------------------------ as solver terms
    def terms(self) -> dict:
        """The program as Z3 terms: ``x`` (the variables), ``steps`` (one tuple of terms per
        successor function), ``labels``, ``domain`` and ``initial`` (Boolean terms)."""
        if not self._terms:
            z3 = _z3()
            x = tuple(z3.Int(v) for v in self.variables)
            true = z3.BoolVal(True)

            def boolean(p, what):
                v = true if p is None else p(x)
                if isinstance(v, z3.BoolRef):
                    return v
                if not (_is_truth(v) or isinstance(v, numbers.Integral)):
                    raise TypeError(
                        f"{self.name}: {what} must return one condition, not {type(v).__name__}"
                    )
                return z3.BoolVal(bool(v))

            with no_python_branches():
                steps = []
                for f in self.steps:
                    y = tuple(_integer_term(v) for v in f(x))
                    if len(y) != self.dim:
                        raise ValueError(f"a successor function returned {len(y)} values")
                    steps.append(y)
                domain = boolean(self.domain, "the domain")
                labels = {k: boolean(p, f"the label '{k}'") for k, p in self.labels.items()}
                initial = z3.And(domain, boolean(self.initial, "the initial predicate"))
            self._terms.update(
                x=x, steps=tuple(steps), labels=labels, domain=domain, initial=initial
            )
        return self._terms

    def check_domain(self, timeout: float = 60.0) -> None:
        """Prove that every successor of a state of :math:`S` lies in :math:`S`; raises
        ``ValueError`` with a state that leaves it, :class:`SolverUndecided` when the solver
        cannot tell."""
        if self.domain is None:
            return
        z3 = _z3()
        t = self.terms()
        s = z3.Solver()
        s.set("timeout", max(1, math.ceil(1000 * timeout)))  # 0 would mean no limit
        s.add(t["domain"])
        s.add(z3.Or([z3.Not(z3.substitute(t["domain"], *zip(t["x"], y))) for y in t["steps"]]))
        r = s.check()
        if r == z3.sat:
            m = s.model()
            bad = tuple(m.eval(v, model_completion=True).as_long() for v in t["x"])
            raise ValueError(f"{self.name}: the state {bad} of the domain has a successor outside")
        if r != z3.unsat:
            raise SolverUndecided(f"{self.name}: the solver cannot tell whether the domain is kept")

    def compare_readings(self, points=None, features=None) -> None:
        """Evaluate the solver terms (and ``features``, a function of the state) at ``points``
        (default: about 60 small states) and compare them with the numbers. Raises
        ``ValueError`` when they differ."""
        try:
            z3 = _z3()
        except ImportError:  # numbers only
            return
        t = self.terms()
        if points is None:
            values = (0, 1, -1, 2, 3, -2, 7)
            grid = list(itertools.islice(itertools.product(values, repeat=self.dim), 20_000))
            points = grid[:: max(1, len(grid) // 60)] + [(v,) * self.dim for v in (0, 1, -1, 2)]
        terms = [t["domain"], *t["labels"].values(), t["initial"]]
        terms += [v for y in t["steps"] for v in y]
        if features is not None:
            terms += feature_values(features, t["x"])
        for p in points:
            p = self._state(p)
            sub = [(v, z3.IntVal(q)) for v, q in zip(t["x"], p)]
            inside, *read = [z3.simplify(z3.substitute(term, *sub)) for term in terms]
            pairs = [(inside, self.in_domain(p))]
            if self.in_domain(p):
                obs = self.observation(p)
                values = [k in obs for k in t["labels"]] + [self.is_initial(p)]
                values += [v for y in self.successors(p) for v in y]
                values += [] if features is None else feature_values(features, p)
                pairs += list(zip(read, values, strict=True))
            for a, b in pairs:
                same = z3.is_true(a) == b if isinstance(b, bool) else str(a) == str(b)
                if not same:
                    raise ValueError(
                        f"{self.name}: at {p} a function gives {b} on numbers and {a} on solver "
                        "terms; use ite, both, either and negate in place of if, and, or, not"
                    )
