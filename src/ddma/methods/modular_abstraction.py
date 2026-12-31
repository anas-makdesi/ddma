r"""Abstractions built from modules (Kim, Arcak and Zamani 2018; Kim and Arcak 2018).

Gridding all states and inputs of a system at once costs a number of cells that grows
exponentially with their number. Most systems are made of smaller pieces: a sum here, a
nonlinear function there, wired together. The sources abstract the pieces one by one and connect
the abstractions [kim2018constructing, kim2018abstractions].

A **module** :math:`(i, o, M)` has input wires :math:`i`, output wires :math:`o` and a predicate
:math:`M(i, o)`: which outputs are possible (`kim2018abstractions`, Def. 1). It *accepts* the
inputs :math:`NB_M(i) = \exists o\, M(i, o)` and blocks the others (Def. 3).

- **Abstraction** (Def. 4): :math:`\hat M` approximates :math:`M` when, for related values, inputs
  that :math:`\hat M` accepts are accepted by :math:`M`, and every value related to an output of
  :math:`M` is an output of :math:`\hat M`. For a control system this is a feedback refinement
  relation (Def. 5, `reissig2017feedback`, Def. V.2).
- **Composition** (Def. 6): wires with the same name are connected, and an input is accepted only
  if *no* possible output of the first module is refused by the second,

  .. math:: M_{12} = M_1 \wedge M_2 \wedge \forall o_1\,(M_1 \Rightarrow NB_{M_2}).

- **Hiding** (Def. 7): :math:`\exists w\, M` forgets the output :math:`w`.

Composition and hiding keep the relation between the abstract and the concrete modules
(Thms. 2 and 3), so the composed abstraction needs no new proof.

What is here:

- :class:`Wire` (a gridded quantity or a list of values), :class:`Module` (a concrete piece, given
  by a box around its outputs), :class:`FiniteModule` (Def. 1 on finite wires) with
  :func:`compose`, :meth:`FiniteModule.hide`, :meth:`FiniteModule.renamed`;
  :func:`abstract_module` (Algorithm 1), :func:`compose_all` (Algorithm 2) and
  :func:`is_approximation` (Def. 4 for finite modules);
- :func:`modular_abstraction`, the abstraction of a control system
  (:class:`ModularAbstraction`), with controllers for safety and reach-avoid goals
  (:class:`ModularController`). By default the full transition relation is never built: the
  controllable predecessor goes through the modules one by one, from the next states back to the
  states [kim2019flexible, Sec. 6].

The predicates are stored as decision diagrams (:mod:`ddma.numerics.decision_diagrams`), as in the
sources. Theory page: R-0160.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Citation,
    FiniteTransitionSystem,
    Guarantee,
    Method,
    Relation,
    RelationHolds,
    SpecificationSatisfied,
)
from ..core.finite_model.finite import ExplicitTransitions
from ..core.finite_model.partitions import FinitePointPartition
from ..core.finite_model.rectangular import RectangularPartition
from ..core.relation.goals import ask_carry_over
from ..core.relation.relations import CellInputs, CellMembership
from ..numerics.decision_diagrams import DecisionDiagrams, Diagram
from .grid_reach import sampled_scope

__all__ = [
    "FiniteModule",
    "ModularAbstraction",
    "ModularController",
    "Module",
    "Wire",
    "abstract_module",
    "compose",
    "compose_all",
    "is_approximation",
    "modular_abstraction",
]

KIM = "kim2018abstractions"
FLEXIBLE = "kim2019flexible"
THEORY = "R-0160"
_FRR = Citation("reissig2017feedback", "Def. V.2, Thm. VI.3")
_SAFE = Citation("tabuada2009verification", "Thm. 6.6")
_REACH = Citation("tabuada2009verification", "Thm. 6.10")
_CELL_RULES = ("closed", "half_open")
_TOL = 1e-9  # largest relative rounding; bounds how far a state on the border may miss it
_ROWS = 1 << 18  # input cells per vectorized step


# --------------------------------------------------------------------------------- wires


@dataclass(frozen=True, eq=False)
class Wire:
    """A scalar quantity that connects modules: an interval cut into cells (``edges``, one more
    than cells) or a finite list of numbers (``values``). ``periodic``: the ends of the interval
    are the same point (an angle)."""

    edges: Any = None
    values: Any = None
    periodic: bool = False

    def __post_init__(self):
        if (self.edges is None) == (self.values is None):
            raise ValueError("give either edges or values")
        a = np.array(self.values if self.edges is None else self.edges, float).ravel()
        if not np.all(np.isfinite(a)) or a.size < (1 if self.edges is None else 2):
            raise ValueError(
                "a wire needs finite numbers: two or more edges, or one or more values"
            )
        if self.edges is not None and np.any(np.diff(a) <= 0):
            raise ValueError("edges must increase")
        if self.edges is None and (self.periodic or np.unique(a).size != a.size):
            raise ValueError("values must differ from each other and cannot be periodic")
        a.setflags(write=False)
        object.__setattr__(self, "values" if self.edges is None else "edges", a)

    @classmethod
    def grid(cls, lo: float, hi: float, cells: int, periodic: bool = False) -> Wire:
        """The interval ``[lo, hi]`` in equal cells."""
        return cls(edges=np.linspace(lo, hi, int(cells) + 1), periodic=periodic)

    @property
    def n(self) -> int:
        """Number of cells, or of values."""
        return self.values.size if self.edges is None else self.edges.size - 1

    def cells(self) -> tuple[np.ndarray, np.ndarray]:
        """Lower and upper ends of all cells (equal for a list of values)."""
        if self.edges is None:
            return self.values, self.values
        return self.edges[:-1], self.edges[1:]

    def hit(self, lo, hi, rule: str = "closed", rounding: float = 1e-12):
        """``(hit, fits)``: which cells (k, n) meet the closed intervals ``[lo, hi]`` (k,), and
        whether each interval lies in the range of the wire. ``rule="closed"`` counts closed
        cells (a common end point is enough); ``"half_open"`` counts cells that own their lower
        end only (the last one both). For a list of values: the interval must be one of the
        values, up to ``rounding`` relative to that value (0 only by 0), since the modules that
        read the wire see the listed value instead. An interval must lie in the range as it was
        computed (one that ends exactly on the border fits), as in ddma's other grids. To find
        its cells it is made longer by the relative ``rounding`` plus 1e-12 (or ``rounding``, if
        smaller), for images computed in floating point; with 0 it is taken as exact. A map
        that passes through numbers much larger than 1 and than the range needs bounds
        that include its rounding errors. Around a circle the relative length is at
        least 1e-14, because subtracting full turns rounds too."""
        if rule not in _CELL_RULES:
            raise ValueError(f"rule must be one of {_CELL_RULES}")
        if not 0 <= rounding <= _TOL:
            raise ValueError(f"rounding must lie between 0 and {_TOL}: it is no safety margin")
        lo, hi = np.asarray(lo, float).ravel(), np.asarray(hi, float).ravel()
        ok = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
        lo, hi = np.where(ok, lo, 0.0)[:, None], np.where(ok, hi, 0.0)[:, None]
        ends = self.values if self.edges is None else self.edges
        size = np.maximum(np.maximum(np.abs(lo), np.abs(hi)), np.abs(ends).max())
        # never less than ddma.core.geometry.sets.widen adds: a map may pass through numbers of size
        # 1
        pad = rounding * size + min(rounding, 1e-12)
        if self.edges is None:
            pad = rounding * np.abs(self.values)
            hit = (np.abs(lo - self.values) <= pad) & (np.abs(hi - self.values) <= pad)
            return hit & ok[:, None], ok & hit.any(axis=1)
        a, b = self.edges[:-1], self.edges[1:]
        # beyond the range there is no cell: the interval as computed must not pass it
        fits = ok & (lo[:, 0] >= a[0]) & (hi[:, 0] <= b[-1])
        lo, hi = lo - pad, hi + pad
        if not self.periodic:
            above = lo <= b if rule == "closed" else lo < b
            if rule == "half_open":
                above[:, -1] = lo[:, 0] <= b[-1]
            return above & (hi >= a) & fits[:, None], fits
        # an angle is wrapped here and in `index` with different rounding
        lo, hi = lo - 1e-14 * size, hi + 1e-14 * size
        period = b[-1] - a[0]
        shift = np.floor((lo - a[0]) / period) * period
        lo, hi = lo - shift, hi - shift
        hit = hi - lo >= period
        for k in (0.0, period, 2 * period):  # copies of the cells to the right
            above = lo <= b + k if rule == "closed" else lo < b + k
            hit = hit | (above & (hi >= a + k))
        if rule == "closed":  # the first point is also the last one
            hit = hit | ((lo <= a[0]) & (b == b[-1]))
        return hit & ok[:, None], ok

    def index(self, x) -> np.ndarray:
        """The cell of each number of ``x`` (half-open cells, the last one closed); -1 outside
        the range. A number outside by rounding only (relative 1e-9, but at most 1e-6 of the
        width of the last cell) counts as the end point.
        For a list of values: the value equal to ``x`` up to a relative 1e-9."""
        x = np.asarray(x, float).ravel()
        if self.edges is None:
            near = np.abs(x[:, None] - self.values).argmin(axis=1)
            return np.where(np.isclose(x, self.values[near], rtol=_TOL, atol=0), near, -1)
        a, b = self.edges[0], self.edges[-1]
        if self.periodic:
            x = np.where((x >= a) & (x <= b), x, a + np.mod(x - a, b - a))
        i = np.searchsorted(self.edges, x, side="right") - 1
        size = max(abs(a), abs(b))
        below, above = (
            max(min(_TOL * size, 1e-6 * w), 4 * np.spacing(size))
            for w in (self.edges[1] - a, b - self.edges[-2])
        )
        return np.where((x >= a - below) & (x <= b + above), np.clip(i, 0, self.n - 1), -1)


# ------------------------------------------------------------------------------- modules


@dataclass(frozen=True, eq=False)
class Module:
    """A concrete piece of a system: ``outputs`` computed from ``inputs`` (names of wires).

    ``image(lo, hi) -> (ylo, yhi)`` bounds the outputs over boxes of inputs, rows (k, number of
    inputs) to rows (k, number of outputs), or (L, k, number of outputs) for a union of L boxes.
    A row with NaN means that some input of the box may be refused; the abstraction then refuses
    the whole box. A module without inputs stands for a quantity that is only bounded.
    ``assumption`` says what the bounds rest on.

    :meth:`monotone` and :meth:`lipschitz` make the image from a function (Examples 2 and 1 of
    the source) that is defined for every input in the range of the wires: they evaluate it at two
    corners or in the middle only, so a refusal elsewhere in the box would go unseen."""

    inputs: tuple
    outputs: tuple
    image: Callable
    assumption: Assumption | None = None

    def __post_init__(self):
        for key in ("inputs", "outputs"):
            v = getattr(self, key)
            object.__setattr__(self, key, (v,) if isinstance(v, str) else tuple(v))
        names = self.inputs + self.outputs
        if not self.outputs or len(set(names)) != len(names):
            raise ValueError("a module needs an output, and names that differ from each other")

    @classmethod
    def monotone(cls, inputs, outputs, f, signs=None) -> Module:
        """``f`` (rows of inputs to rows of outputs, or one value per row) with every output
        nondecreasing (sign ``1``) or nonincreasing (``-1``) in each input: ``signs`` is a list
        for all outputs or an array (outputs, inputs); default all 1. The image is exact
        for each output."""
        inputs = (inputs,) if isinstance(inputs, str) else tuple(inputs)
        outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
        s = np.ones((len(outputs), len(inputs))) if signs is None else np.asarray(signs, float)
        s = np.broadcast_to(s, (len(outputs), len(inputs)))
        if not np.all(np.abs(s) == 1):
            raise ValueError("signs must be 1 or -1")

        def image(lo, hi):
            y_lo, y_hi = np.empty((2, len(lo), len(outputs)))
            for j, up in enumerate(s > 0):
                y_lo[:, j] = _rows(f(np.where(up, lo, hi)), len(lo), len(outputs))[:, j]
                y_hi[:, j] = _rows(f(np.where(up, hi, lo)), len(lo), len(outputs))[:, j]
            return y_lo, y_hi

        text = f"({', '.join(outputs)}) monotone in each of ({', '.join(inputs)}), known signs"
        return cls(
            inputs, outputs, image, Assumption("monotone", text, source=Citation(KIM, "Example 2"))
        )

    @classmethod
    def lipschitz(cls, inputs, outputs, f, L) -> Module:
        """``f`` with :math:`|f(y) - f(x)| \\le L |y - x|` entry by entry, ``L`` an array
        (outputs, inputs) of numbers >= 0: the box around the value at the middle."""
        inputs = (inputs,) if isinstance(inputs, str) else tuple(inputs)
        outputs = (outputs,) if isinstance(outputs, str) else tuple(outputs)
        L = np.asarray(L, float).reshape(len(outputs), len(inputs))
        if not np.all(L >= 0):
            raise ValueError("L must be nonnegative")

        def image(lo, hi):
            y = _rows(f((lo + hi) / 2), len(lo), len(outputs))
            r = (hi - lo) / 2 @ L.T
            return y - r, y + r

        text = f"({', '.join(outputs)}) changes by at most L |change of ({', '.join(inputs)})|"
        return cls(
            inputs,
            outputs,
            image,
            Assumption("lipschitz_bounds", text, source=Citation(KIM, "Example 1")),
        )


def _rows(y, k, n) -> np.ndarray:
    y = np.asarray(y, float)
    if y.shape != (k, n) and not (n == 1 and y.shape == (k,)):
        raise ValueError(f"the function must return an array of shape {(k, n)}, got {y.shape}")
    return y.reshape(k, n)


@dataclass(frozen=True, eq=False)
class FiniteModule:
    """A module over finite wires: ``relation`` is a predicate
    (:class:`~ddma.numerics.decision_diagrams.Diagram`) over ``inputs`` and ``outputs``."""

    inputs: tuple
    outputs: tuple
    relation: Diagram

    def __post_init__(self):
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        names = self.inputs + self.outputs
        if len(set(names)) != len(names):
            raise ValueError("a name is used twice")
        extra = set(self.relation.variables) - set(names)
        if extra:
            raise ValueError(f"the relation depends on other wires: {sorted(extra)}")

    @cached_property
    def nonblocking(self) -> Diagram:
        """The inputs the module accepts, :math:`\\exists o\\, M(i, o)` (Def. 3)."""
        return self.relation.exists(self.outputs)

    def hide(self, names) -> FiniteModule:
        """The module without the outputs ``names``, :math:`\\exists w\\, M` (Def. 7)."""
        names = (names,) if isinstance(names, str) else tuple(names)
        if not set(names) <= set(self.outputs):
            raise ValueError("only outputs can be hidden")
        kept = tuple(k for k in self.outputs if k not in names)
        return FiniteModule(self.inputs, kept, self.relation.exists(names))

    def renamed(self, names: Mapping[str, str]) -> FiniteModule:
        """The same module on other wires of the same sizes, e.g. to use one abstraction in
        several places."""
        names = {k: v for k, v in names.items() if k in self.inputs + self.outputs}
        return FiniteModule(
            tuple(names.get(k, k) for k in self.inputs),
            tuple(names.get(k, k) for k in self.outputs),
            self.relation.rename(names),
        )

    def count(self) -> float:
        """Number of pairs (input, output) of the relation."""
        return self.relation.count(self.inputs + self.outputs)


def compose(first: FiniteModule, second: FiniteModule) -> FiniteModule:
    """The composition of two modules (Def. 6), in either order. An input is accepted only if
    the feeding module accepts it and none of its possible outputs is refused by the other
    module. Series and parallel composition are both this operation."""
    if set(first.outputs) & set(second.outputs):
        raise ValueError("two modules cannot have the same output")
    if set(first.inputs) & set(second.outputs):
        if set(second.inputs) & set(first.outputs):
            raise ValueError("the modules feed each other (algebraic loop)")
        first, second = second, first
    shared = set(first.outputs) & set(second.inputs)
    inputs = first.inputs + tuple(
        k for k in second.inputs if k not in shared and k not in first.inputs
    )
    relation = first.relation & second.relation
    if shared:
        # for all outputs of the first module: allowed by it => accepted by the second one
        relation = relation & ~first.relation.exists(first.outputs, also=~second.nonblocking)
    return FiniteModule(inputs, first.outputs + second.outputs, relation)


def _topological(modules) -> list:
    """The modules in an order in which each comes after those that feed it."""
    maker = {}
    for m in modules:
        for k in m.outputs:
            if k in maker:
                raise ValueError(f"two modules have the output {k!r}")
            maker[k] = m
    done, active, out = set(), set(), []

    def visit(m):
        if id(m) in done:
            return
        if id(m) in active:
            raise ValueError("the modules feed each other in a circle (algebraic loop)")
        active.add(id(m))
        for k in m.inputs:
            if k in maker:
                visit(maker[k])
        done.add(id(m))
        out.append(m)

    for m in modules:
        visit(m)
    return out


def compose_all(modules: Sequence[FiniteModule], hide=()) -> FiniteModule:
    """All modules composed into one, in an order without feedback (Algorithm 2), then the
    outputs ``hide`` hidden."""
    parts = _topological(modules)
    if not parts:
        raise ValueError("no modules")
    out = parts[0]
    for m in parts[1:]:
        out = compose(out, m)
    return out.hide(hide) if hide else out


def is_approximation(
    abstract: FiniteModule, concrete: FiniteModule, relate_inputs: Diagram, relate_outputs: Diagram
) -> bool:
    """Whether ``abstract`` approximates the finite module ``concrete`` (Def. 4): with
    :math:`Q_i`, :math:`Q_o` the predicates that relate concrete and abstract wires,
    eq. (5) :math:`Q_i \\wedge NB_{\\hat M} \\Rightarrow NB_M` and
    eq. (6) :math:`Q_i \\wedge NB_{\\hat M} \\wedge M \\wedge Q_o \\Rightarrow \\hat M`. It also
    checks that every output of :math:`M` in (6) is related to something, which the source
    asks of :math:`Q_o` for all values (strictness); without it Thm. 2 is false."""
    start = relate_inputs & abstract.nonblocking
    if not start <= concrete.nonblocking:
        return False
    moves = start & concrete.relation
    covered = relate_outputs.exists(tuple(set(abstract.outputs) - set(concrete.outputs)))
    return moves <= covered and (moves & relate_outputs) <= abstract.relation


def abstract_module(
    module: Module,
    wires: Mapping[str, Wire],
    store: DecisionDiagrams,
    *,
    rule: str = "closed",
    rounding: float = 1e-12,
) -> FiniteModule:
    """Algorithm 1: for every cell of the module's inputs, all cells of its outputs that meet
    the image box. If the box leaves the range of an output wire, or the image is not finite,
    the input cell is refused. ``rule``, ``rounding``: see :meth:`Wire.hit`."""
    missing = [k for k in module.inputs + module.outputs if k not in wires]
    if missing:
        raise ValueError(f"no wire given for {missing}")
    ends = [wires[k].cells() for k in module.inputs]
    shape = tuple(wires[k].n for k in module.inputs)
    # The tables hold all input wires but the leading ones, which are fixed one value at a time.
    # Tables are filled up to powers of two, so their size is counted in bits.
    lead = 0
    bits = [len(store.bits[k]) for k in module.inputs]
    out_bits = max(len(store.bits[k]) for k in module.outputs)
    while lead < len(shape) and sum(bits[lead:]) + out_bits > 25:
        lead += 1
    rest, rest_shape = module.inputs[lead:], shape[lead:]
    relation = store.false
    for head in itertools.product(*(range(k) for k in shape[:lead])):
        idx = np.indices(rest_shape, np.int32).reshape(
            len(rest), int(np.prod(rest_shape, dtype=int))
        )
        k = idx.shape[1]
        lo, hi = np.empty((2, k, len(shape)))
        for j in range(len(shape)):
            pick = head[j] if j < lead else idx[j - lead]
            lo[:, j], hi[:, j] = ends[j][0][pick], ends[j][1][pick]
        pieces = [
            [np.asarray(y, float) for y in module.image(lo[a : a + _ROWS], hi[a : a + _ROWS])]
            for a in range(0, k, _ROWS)
        ]
        y_lo, y_hi = (
            np.concatenate([np.atleast_2d(p[s]) for p in pieces], axis=-2) for s in (0, 1)
        )
        if (
            y_lo.shape != y_hi.shape
            or y_lo.ndim not in (2, 3)
            or y_lo.shape[-2:] != (k, len(module.outputs))
        ):
            raise ValueError(
                f"the image of {module.outputs} must have shape {(k, len(module.outputs))}"
            )
        accepted = np.ones(k, bool)
        part = store.false
        for box_lo, box_hi in zip(
            y_lo.reshape(-1, k, len(module.outputs)), y_hi.reshape(-1, k, len(module.outputs))
        ):
            box = store.true
            for j, name in enumerate(module.outputs):
                hit, fits = wires[name].hit(box_lo[:, j], box_hi[:, j], rule, rounding)
                accepted &= fits
                box = box & store.table((*rest, name), hit.reshape(*rest_shape, -1))
            part = part | box
        part = part & store.table(rest, accepted.reshape(rest_shape))
        for name, value in zip(module.inputs, head):
            part = part & store.value(name, value)
        relation = relation | part
    return FiniteModule(module.inputs, module.outputs, relation)


# ------------------------------------------------------------------------ control systems


@dataclass(eq=False)
class ModularAbstraction:
    """The finite abstraction of a control system made of modules
    (:func:`modular_abstraction` builds it).

    ``states`` and ``inputs``: names of the state and input wires; ``next_states[k]`` is the
    wire of the next value of ``states[k]``. ``modules``: the abstract modules, each after those
    that feed it. All other wires are inner wires. ``share_inner`` says how inner wires are
    treated (:func:`modular_abstraction`)."""

    store: DecisionDiagrams
    wires: dict
    states: tuple
    inputs: tuple
    next_states: tuple
    modules: tuple
    share_inner: bool = True
    assumptions: tuple = ()
    time: Any = None
    rule: str = "closed"
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def n_states(self) -> int:
        """Number of cells of the state grid."""
        return int(np.prod([self.wires[k].n for k in self.states], dtype=object))

    @property
    def n_inputs(self) -> int:
        """Number of abstract inputs."""
        return int(np.prod([self.wires[k].n for k in self.inputs], dtype=object))

    # ------------------------------------------------------------------------ relations

    @cached_property
    def parts(self) -> tuple:
        """One module per next state, from states and inputs alone: the modules it needs are
        composed and their inner wires hidden (the six modules of the source's example)."""
        maker = {k: m for m in self.modules for k in m.outputs}
        out = []
        for name in self.next_states:
            need, todo = [], [name]
            while todo:
                m = maker.get(todo.pop())
                if m is not None and m not in need:
                    need.append(m)
                    todo.extend(m.inputs)
            whole = compose_all([m for m in self.modules if m in need])
            out.append(whole.hide([k for k in whole.outputs if k != name]))
        return tuple(out)

    def relation(self) -> FiniteModule:
        """The full transition relation as one module (states and inputs to next states). With
        ``share_inner`` all modules are composed before the inner wires are hidden; without,
        the :attr:`parts` are composed in parallel, as in the source's example."""
        key = "relation"
        if key not in self._cache:
            if self.share_inner:
                whole = compose_all(self.modules)
                whole = whole.hide([k for k in whole.outputs if k not in self.next_states])
            else:
                whole = compose_all(self.parts)
            self._cache[key] = whole
        return self._cache[key]

    def n_transitions(self) -> float:
        """Number of transitions of :meth:`relation` (exact up to :math:`2^{53}`)."""
        return self.relation().relation.count(self.states + self.inputs + self.next_states)

    def enabled(self) -> Diagram:
        """The pairs of a state cell and an input that are not refused."""
        return self.allowed(self.store.true)

    def allowed(self, Z: Diagram) -> Diagram:
        """The pairs (state cell, input) that are accepted and whose successors all lie in the
        set ``Z`` of state cells, without building the transition relation: starting from
        :math:`W = Z(x')`, each module :math:`M` with outputs :math:`o` replaces :math:`W` by
        :math:`NB_M \\wedge \\forall o\\,(M \\Rightarrow W)`, the last modules first
        (`kim2019flexible`, Sec. 6, there for modules in parallel; for modules in series R-0160,
        item 5)."""
        W = Z.rename(dict(zip(self.states, self.next_states)))
        for m in reversed(self.modules if self.share_inner else self.parts):
            W = m.nonblocking & ~m.relation.exists(m.outputs, also=~W)
        return W

    def pre(self, Z: Diagram) -> Diagram:
        """The states from which some input surely leads into ``Z``."""
        return self.allowed(Z).exists(self.inputs)

    # ---------------------------------------------------------------------------- sets

    def _box(self, S, rule) -> Diagram:
        out = self.store.true
        lo, hi = np.asarray(S.lo, float).ravel(), np.asarray(S.hi, float).ravel()
        if lo.size != len(self.states):
            raise ValueError(f"the box must have {len(self.states)} coordinates")
        for name, a, b in zip(self.states, lo, hi):
            wire = self.wires[name]
            period = wire.edges[-1] - wire.edges[0] if wire.periodic else None
            out = out & self.store.table([name], rule(*wire.cells(), a, b, period))
        return out

    def cells_inside(self, S) -> Diagram:
        """The state cells inside the box ``S`` (up to 1e-9 of a cell; with infinite bounds a
        coordinate is free). On an angle the box may lie anywhere, for example from 3 to 3.5."""

        def inside(lo, hi, a, b, period):
            tol = 1e-9 * (hi - lo)
            if period is None:
                return (lo >= a - tol) & (hi <= b + tol)
            # some copy of the cell, moved by whole periods, lies in [a, b]
            some = np.ceil((a - tol - lo) / period) <= np.floor((b + tol - hi) / period)
            return some | (b - a >= period)

        return self._box(S, inside)

    def cells_meeting(self, S) -> Diagram:
        """The state cells whose closure meets the box ``S`` (on an angle, any copy of it)."""

        def meets(lo, hi, a, b, period):
            if period is None:
                return (lo <= b) & (hi >= a)
            tol = 1e-9 * (hi - lo)  # the copies are computed in floating point
            some = np.ceil((a - tol - hi) / period) <= np.floor((b + tol - lo) / period)
            return some & (a <= b)

        return self._box(S, meets)

    def _set(self, S, inside: bool) -> Diagram:
        if isinstance(S, Diagram):
            if set(S.variables) - set(self.states):
                raise ValueError("a set of states can only depend on the state wires")
            return S
        if hasattr(S, "lo"):
            return self.cells_inside(S) if inside else self.cells_meeting(S)
        out = self.store.false
        for box in S:
            out = out | self._set(box, inside)
        return out

    def cell_of(self, x) -> tuple[dict, np.ndarray]:
        """``(cells, inside)``: the cell number of each row of ``x`` (k, n) per state wire (0
        where outside), and whether the row lies in the grid."""
        x = np.atleast_2d(np.asarray(x, float))
        cells = {k: self.wires[k].index(x[:, j]) for j, k in enumerate(self.states)}
        inside = np.all([c >= 0 for c in cells.values()], axis=0)
        return {k: np.where(inside, c, 0) for k, c in cells.items()}, inside

    # ----------------------------------------------------------------------- synthesis

    def safety(self, safe, max_iter: int = 100_000) -> ModularController:
        """The largest controller that keeps the state in ``safe`` for ever: a box, a list of
        boxes, or a predicate over the state wires."""
        ask_carry_over("safety", self.guarantee.claim.relation)
        S = self._set(safe, inside=True) & self.store.valid(self.states)
        W = S
        for k in range(max_iter):
            allowed = self.allowed(W)
            new = W & allowed.exists(self.inputs)
            if new == W:
                return ModularController(self, W, allowed & W, None, k + 1)
            W = new
        raise RuntimeError("the safety fixed point did not converge")

    def reach_avoid(self, target, avoid=(), max_iter: int = 100_000) -> ModularController:
        """The controller that reaches ``target`` in the fewest guaranteed steps and never enters
        ``avoid`` (boxes, lists of boxes, or predicates over the state wires)."""
        ask_carry_over("reach_avoid", self.guarantee.claim.relation)
        valid = self.store.valid(self.states)
        bad = self._set(avoid, inside=False)
        layers = [self._set(target, inside=True) & ~bad & valid]
        W, policy = layers[0], self.store.false
        for k in range(max_iter):
            allowed = self.allowed(W) & ~W & ~bad & valid
            new = allowed.exists(self.inputs)
            if new.is_false():
                return ModularController(self, W, policy, tuple(layers), k + 1)
            policy, W = policy | allowed, W | new
            layers.append(new)
        raise RuntimeError("the reach-avoid fixed point did not converge")

    # -------------------------------------------------------------------------- records

    def finite_transitions(self) -> ExplicitTransitions:
        """The transitions as rows for ddma's other solvers (up to 5e7 of them). States and
        inputs are numbered in C order of their wires."""
        if "finite" not in self._cache:
            n_pairs = self.n_states * self.n_inputs
            if n_pairs > 5e7 or self.n_transitions() > 5e7:
                raise ValueError("too many states and inputs, or transitions, to list them all")
            row, col = self._list(self.relation().relation)
            ptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=n_pairs))])
            enabled = (np.diff(ptr) > 0).reshape(self.n_states, self.n_inputs)
            self._cache["finite"] = ExplicitTransitions(enabled, ptr.astype(np.int64), col)
        return self._cache["finite"]

    def _list(self, relation) -> tuple[np.ndarray, np.ndarray]:
        """The pairs (state and input, successor) of ``relation`` as numbers in C order, sorted.
        One wire after the other gets its value; only values that can be completed are kept."""
        names = self.states + self.inputs + self.next_states
        shape = [self.wires[k].n for k in self.states + self.inputs + self.states]
        begun = [relation]
        for k in reversed(names[1:]):
            begun.append(begun[-1].exists(k))
        found = np.zeros(1 if not relation.is_false() else 0, np.int64)
        for j, f in enumerate(reversed(begun)):
            n, parts = shape[j], []
            for s in range(0, found.size, max(1, _ROWS // n)):
                rows = np.repeat(found[s : s + max(1, _ROWS // n)], n) * n
                rows += np.tile(np.arange(n), rows.size // n)
                values = np.unravel_index(rows, shape[: j + 1])
                parts.append(rows[f(**dict(zip(names, values)))])
            found = np.concatenate(parts) if parts else found
        return np.divmod(found, self.n_states)

    @cached_property
    def partition(self) -> RectangularPartition:
        """The state grid (all state wires must be intervals)."""
        if any(self.wires[k].edges is None for k in self.states):
            raise ValueError("a state wire with a list of values has no cells")
        return RectangularPartition([self.wires[k].edges for k in self.states])

    @cached_property
    def input_points(self) -> np.ndarray:
        """The abstract inputs as rows, in C order of the input wires (small sets only)."""
        axes = [self.wires[k].values for k in self.inputs]
        if not axes:
            return np.empty((1, 0))
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, len(axes))

    @property
    def guarantee(self) -> Guarantee:
        """ "The state lies in the cell" is a feedback refinement relation, if the images of the
        modules are right."""
        return Guarantee(
            RelationHolds(Relation("feedback_refinement", "concrete")),
            assumptions=self.assumptions,
            sources=(Citation(KIM, "Defs. 4 to 7, Thms. 2 and 3"), _FRR),
            note=f"{len(self.modules)} modules abstracted one by one and connected; the concrete "
            "system is the composition of the concrete modules",
            results=(THEORY,),
        )

    def as_abstraction(self, system) -> Abstraction:
        """The record from ``system`` (discrete time, on the state grid's box) to the table of
        transitions (small abstractions, no periodic states)."""
        P = self.partition
        if not self.inputs:
            raise ValueError("records of systems without inputs are not supported")
        if any(self.wires[k].periodic for k in self.states):
            raise ValueError("records of abstractions with periodic states are not supported")
        X = system.state_space
        if not (np.array_equal(X.lo, P.lo) and np.array_equal(X.hi, P.hi)):
            raise ValueError("the concrete state space must be the box of the state grid")
        relation = Relation(
            "feedback_refinement",
            "concrete",
            witness=CellMembership(P),
            interface=CellInputs(FinitePointPartition(self.input_points)),
        )
        g = self.guarantee
        g = Guarantee(
            RelationHolds(relation),
            assumptions=g.assumptions,
            sources=g.sources,
            note=g.note,
            results=g.results,
        )
        finite = FiniteTransitionSystem(model=self.finite_transitions(), time=system.time)
        params = {"modules": len(self.modules), "share_inner": self.share_inner}
        return Abstraction(
            system, finite, relation, (g,), Method("ddma.modular_abstraction", g.sources, params)
        )


class ModularController:
    """A controller on a :class:`ModularAbstraction`: measure the state, take its cell, apply an
    allowed input. ``winning`` (states) and ``policy`` (states and inputs) are predicates;
    ``layers[k]`` holds the states that need at most ``k`` steps to the target (reach-avoid
    only); ``iterations`` counts the rounds."""

    def __init__(self, abstraction, winning, policy, layers=None, iterations=None):
        self.abstraction, self.winning, self.policy = abstraction, winning, policy
        self.layers, self.iterations = layers, iterations

    def n_winning(self) -> float:
        """Number of winning state cells."""
        return self.winning.count(self.abstraction.states)

    def contains(self, x) -> np.ndarray:
        """Whether the controller wins from each row of ``x``."""
        cells, inside = self.abstraction.cell_of(x)
        return inside & self.winning(**cells)

    @cached_property
    def _prefixes(self) -> list:
        # policy with the last inputs quantified away: the inputs are then chosen one by one
        names, out = self.abstraction.inputs, [self.policy]
        for k in reversed(names[1:]):
            out.append(out[-1].exists(k))
        return out[::-1]

    def safe_inputs(self, x) -> tuple[np.ndarray, np.ndarray]:
        """``(u, has)``: the first allowed input at each row of ``x`` (NaN where ``has`` is
        False; a reached target needs no input)."""
        A = self.abstraction
        cells, inside = A.cell_of(x)
        chosen = dict(cells)
        u = np.full((inside.size, len(A.inputs)), np.nan)
        has = inside.copy()
        for j, (name, f) in enumerate(zip(A.inputs, self._prefixes)):
            n = A.wires[name].n
            ok = np.stack([f(**chosen, **{name: np.full(has.size, v)}) for v in range(n)], axis=1)
            has &= ok.any(axis=1)
            chosen[name] = ok.argmax(axis=1)
            u[:, j] = np.mean(A.wires[name].cells(), axis=0)[chosen[name]]
        if not A.inputs:
            has &= self.policy(**cells)
        u[~has] = np.nan
        return u, has

    def safe_input(self, x):
        """The input at the state ``x``, or ``None``."""
        u, has = self.safe_inputs(np.asarray(x, float).reshape(1, -1))
        return u[0] if has[0] else None

    __call__ = safe_input

    def steps_bound(self, x) -> np.ndarray:
        """Guaranteed number of steps to the target from each row of ``x`` (``inf`` where the
        controller does not win, and for a safety controller)."""
        cells, inside = self.abstraction.cell_of(x)
        out = np.full(inside.size, np.inf)
        for k, layer in enumerate(self.layers or ()):
            out[inside & layer(**cells)] = k
        return out

    @property
    def guarantee(self) -> Guarantee:
        """The specification holds from every winning state. A controller read back from the
        comparison store has none: its modules were not stored."""
        if not self.abstraction.modules:
            raise AttributeError("a stored controller carries no guarantee; see the run's record")
        safe = self.layers is None
        return Guarantee(
            SpecificationSatisfied("safety" if safe else "reach_avoid"),
            sources=(_SAFE if safe else _REACH, _FRR),
            depends_on=(self.abstraction.guarantee,),
            note="controller of the abstraction, applied to the cell of the state",
            results=(THEORY,),
            time_scope=sampled_scope(self.abstraction.time),
        )


def modular_abstraction(
    modules: Sequence[Module],
    wires: Mapping[str, Wire],
    states: Sequence[str],
    inputs: Sequence[str],
    *,
    next_state: Mapping[str, str] | None = None,
    share_inner: bool = True,
    rule: str = "closed",
    rounding: float = 1e-12,
    order: Sequence[Sequence[str]] | None = None,
    time=None,
    max_nodes: int = 50_000_000,
    backend: str = "auto",
) -> ModularAbstraction:
    r"""Abstract the control system :math:`x^+ = F(x, u)` that the ``modules`` describe together.

    - ``modules``: the pieces, connected by the names of their wires. No circles.
    - ``wires``: the grid or the values of every state, input and inner wire. The wire of a next
      state is that of the state (no entry needed).
    - ``states``, ``inputs``: which wires the controller reads and sets. An input wire must be a
      list of values: the controller sets one of them exactly.
    - ``next_state``: name of the next value per state; default the name with ``'`` added.
    - ``share_inner``: an inner wire that feeds several modules has one value for all of them
      (default). ``False`` builds one module per next state and hides the inner wires there first,
      as the source does in its example: also right, but coarser, because two next states may then
      count on different values of the same inner wire (R-0160, item 6).
    - ``rule``: which cells a box meets (:meth:`Wire.hit`). ``"closed"`` is ddma's usual rule;
      ``"half_open"`` gives fewer transitions and is right because a state is read as one
      cell that owns its lower ends.
    - ``rounding``: how much longer every image is made (:meth:`Wire.hit`), at most 1e-9. With
      images that end on grid lines and ``"half_open"``, 0 saves cells, but is right only for
      exact images.
    - ``order``: the order of the variables of
      :class:`~ddma.numerics.decision_diagrams.DecisionDiagrams`; default: inner wires first,
      then one group per state with its next value, then the inputs with the first state they
      act on. It changes the speed, not the result.

    Modules that do not contribute to a next state are refused, because they would only restrict
    the inputs."""
    states, inputs = tuple(states), tuple(inputs)
    nxt = {k: f"{k}'" for k in states}
    nxt.update(next_state or {})
    if set(nxt) != set(states):
        raise ValueError("next_state names a wire that is no state")
    wires = dict(wires)
    for k in states:
        if k not in wires:
            raise ValueError(f"no wire given for the state {k!r}")
        wires[nxt[k]] = wires[k]
    if set(states) & set(inputs) or len(set(nxt.values())) != len(states):
        raise ValueError("states, inputs and next states need different names")
    modules = _topological(modules)
    made = {k for m in modules for k in m.outputs}
    used = {k for m in modules for k in m.inputs}
    outside = set(states) | set(inputs)
    if made & outside:
        raise ValueError(
            f"states and inputs cannot be outputs of modules: {sorted(made & outside)}"
        )
    if used & set(nxt.values()):
        raise ValueError("a next state cannot feed a module")
    unknown = (used - made - outside) | (set(nxt.values()) - made)
    if unknown:
        raise ValueError(f"no module computes {sorted(unknown)}")
    idle = [m.outputs for m in modules if not set(m.outputs) & (used | set(nxt.values()))]
    if idle:
        raise ValueError(f"the outputs {idle} are not used")
    for k in inputs:
        if k not in wires or wires[k].values is None:
            raise ValueError(f"the input {k!r} needs a wire with a list of values")
    names = [*states, *inputs, *(nxt[k] for k in states)]
    inner = [k for m in modules for k in m.outputs if k not in names]
    missing = [k for k in inner if k not in wires]
    if missing:
        raise ValueError(f"no wire given for {missing}")
    if order is None:
        order = _default_order(modules, states, inputs, nxt, inner)
    store = DecisionDiagrams(
        {k: wires[k].n for k in [*names, *inner]}, order, max_nodes=max_nodes, backend=backend
    )
    finite = tuple(abstract_module(m, wires, store, rule=rule, rounding=rounding) for m in modules)
    assumptions = tuple(
        m.assumption
        or Assumption(
            "module_images",
            f"the image boxes of ({', '.join(m.outputs)}) contain all outputs",
            certified=False,
        )
        for m in modules
    )
    return ModularAbstraction(
        store,
        {k: wires[k] for k in [*names, *inner]},
        states,
        inputs,
        tuple(nxt[k] for k in states),
        finite,
        share_inner,
        assumptions,
        time,
        rule,
    )


def _default_order(modules, states, inputs, nxt, inner) -> list:
    groups = [list(inner)] if inner else []
    left = list(inputs)
    for k in states:
        near = {i for m in modules if nxt[k] in m.outputs for i in m.inputs}
        mine = [i for i in left if i in near]
        left = [i for i in left if i not in near]
        groups += [mine, [k, nxt[k]]] if mine else [[k, nxt[k]]]
    return [*groups, left] if left else groups
