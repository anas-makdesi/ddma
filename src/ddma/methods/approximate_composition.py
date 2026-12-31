"""Networks of abstractions of different kinds, composed with a tolerance (Saoud, Jagtap, Zamani
and Girard 2021).

A component has states, external inputs :math:`u`, and internal inputs :math:`w` that stand for
the outputs of its neighbours. An abstract component lists only finitely many outputs, so its
neighbours cannot match their internal inputs exactly. The :math:`M`-**approximate composition**
(`saoud2021compositional`, Def. 3.1) lets component :math:`i` move with every internal input within
:math:`M_i` of the outputs of its neighbours. The components may be abstracted in different ways:
here by cells of the state set (:class:`CellComponent`), by sequences of inputs for a contracting
component (:func:`sequence_component`), or given as a table (:class:`TableComponent`).

**One change against the source.** Its Thm. 4.1 composes alternating relations in which the
concrete internal input is chosen (Def. 2.3). In the network nobody can choose it: it is the
output of the neighbours, and the theorem fails (R-0157, with a counterexample). ddma uses the
order of choices of a disturbance bisimulation (`mallik2019compositional`, Def. 1) instead: for
every abstract input there is a concrete one that works for every internal input. An abstract input
is enabled only when it is enabled for **all** internal inputs within the tolerance (``rule="all"``;
the source asks for one, ``rule="some"``, kept to show the difference).

**Bottom-up safety** (Sec. 5.3, :meth:`Composition.safety`): a game per component first removes the
states and inputs that no neighbour can make safe, and the game of the network is played on what is
left. With ``rule="all"`` the result is the one of the full game for every tolerance (R-0157); with
``rule="some"`` Thm. 5.6 of the source holds for :math:`M = 0` but not in general.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..core import (
    Abstraction,
    Assumption,
    Citation,
    Distance,
    FiniteTransitionSystem,
    Guarantee,
    IndexBoxTransitions,
    InputPoints,
    Method,
    OnDemandTransitions,
    PointOutput,
    Precision,
    Relation,
    RelationHolds,
    SpecificationSatisfied,
)
from .small_gain import _disturbance, network_parts

__all__ = [
    "SJZG21",
    "TableComponent",
    "CellComponent",
    "cell_component",
    "from_bounds",
    "sequence_component",
    "Composition",
    "ProductWitness",
    "NetworkGame",
    "local_counterexample",
    "network_counterexample",
]

SJZG21 = "saoud2021compositional"
MSSM19 = "mallik2019compositional"
_RULES = ("all", "some")
#: relative tolerance of comparisons with the tolerance of the composition
_EPS = 1e-9


_TABLE_CLAIM = Assumption(
    "component_relation",
    "the relation between a part given as a table and the real part (R-0157, item 7)",
    certified=False,
)
_IMAGE_CLAIM = Assumption(
    "cell_images", "the given image bounds the next states of a cell", certified=False
)


def _check_rule(rule):
    if rule not in _RULES:
        raise ValueError(f"rule must be one of {_RULES}")


@dataclass(frozen=True, eq=False)
class TableComponent:
    """A finite component (`saoud2021compositional`, Def. 2.1) given as a table.

    ``outputs`` (k, d): one point per state; ``neighbours``: the components whose outputs are its
    internal inputs, in the order of the columns of ``internal`` (l, sum of their d); ``table``
    (k, m, l, k) bool: ``table[x, u, w, x']`` says that :math:`x'` is a successor. A pair
    :math:`(u, w)` without successor is not enabled. ``error``: how far the output of a related
    concrete state may be. ``relates(x)``: for rows of concrete states a bool array (n, k), needed
    only to control the concrete network. ``inputs``: one row per input (default:
    the input numbers). ``internal_error``: how far a real internal input may be from the nearest
    row of ``internal`` (:math:`\\mu_i`). ``assumptions``: what the relation to the real component
    rests on; by default it is the caller's claim."""

    outputs: np.ndarray
    table: np.ndarray
    neighbours: tuple = ()
    internal: np.ndarray | None = None
    error: float = 0.0
    inputs: np.ndarray | None = None
    relates: Callable | None = None
    internal_error: float = 0.0
    assumptions: tuple = (_TABLE_CLAIM,)

    def __post_init__(self):
        Y = np.asarray(self.outputs, float)
        Y = Y[:, None] if Y.ndim == 1 else Y
        T = np.asarray(self.table, bool)
        nb = tuple(int(j) for j in self.neighbours)
        W = np.zeros((1, 0)) if self.internal is None else np.asarray(self.internal, float)
        W = W[:, None] if W.ndim == 1 else W
        if T.ndim != 4 or T.shape[0] != len(Y) or T.shape[3] != len(Y) or T.shape[2] != len(W):
            raise ValueError("table must have the shape (states, inputs, internal inputs, states)")
        if not nb and W.shape[1]:
            raise ValueError("a component with internal inputs needs neighbours")
        U = np.arange(T.shape[1]) if self.inputs is None else np.asarray(self.inputs, float)
        U = U[:, None] if U.ndim == 1 else U
        if len(U) != T.shape[1]:
            raise ValueError("inputs needs one row per input of the table")
        for k, v in (
            ("outputs", Y), ("table", T), ("neighbours", nb), ("internal", W), ("inputs", U),
        ):  # fmt: skip
            object.__setattr__(self, k, v)

    @property
    def n_states(self) -> int:
        """Number of states."""
        return len(self.outputs)

    @property
    def n_inputs(self) -> int:
        """Number of external inputs."""
        return self.table.shape[1]

    def near(self, outputs, radius) -> np.ndarray:
        """(k_1, ..., k_r, l) bool: which internal inputs lie within ``radius[j]`` of the outputs
        of neighbour ``j``, for every combination of the neighbours' states."""
        r, at = len(outputs), 0
        ok = np.ones((1,) * r + (len(self.internal),), bool)
        for j, Y in enumerate(outputs):
            block = self.internal[:, at : at + Y.shape[1]]
            at += Y.shape[1]
            d = np.abs(Y[:, None, :] - block[None]).max(axis=2, initial=0.0)
            shape = [1] * (r + 1)
            shape[j], shape[-1] = d.shape
            ok = ok & (d <= radius[j] * (1 + _EPS) + 1e-12).reshape(shape)
        if at != self.internal.shape[1]:
            raise ValueError("internal inputs and outputs of the neighbours differ in dimension")
        return ok

    def rows(self, outputs, radius, rule="all", ranges=None):
        """``(post, enabled)`` with ``post[x, u, x_1, ..., x_r, x']`` the successors when the
        neighbours are in the states :math:`x_1, \\dots, x_r`. ``ranges`` is used by
        :meth:`CellComponent.rows` only."""
        del ranges
        near = self.near(outputs, radius)
        T = self.table
        on = T.any(axis=3)  # (k, m, l)
        N = near.reshape(-1, near.shape[-1]).astype(np.float32)
        post = np.einsum("qw,xuwy->xuqy", N, T.astype(np.float32), optimize=True) > 0
        hits = np.einsum("qw,xuw->xuq", N, on.astype(np.float32), optimize=True)
        enabled = hits > 0
        if rule == "all":
            enabled &= hits == N.sum(axis=1)[None, None, :]
        shape = (self.n_states, self.n_inputs, *near.shape[:-1])
        return post.reshape(*shape, self.n_states), enabled.reshape(shape)

    def restrict(self, pairs) -> TableComponent:
        """The component with only the enabled pairs ``pairs[x, u, w]`` kept (the controlled
        component of the source, Sec. 5.1)."""
        T = self.table & np.asarray(pairs, bool)[..., None]
        return replace(self, table=T)

    def largest_controller(self, safe) -> np.ndarray:
        """(k, m, l) bool: the largest safety controller of the component alone, which may also
        choose the internal input (Def. 5.2 of the source)."""
        W, on = np.asarray(safe, bool).copy(), self.table.any(axis=3)
        while True:
            good = on & ~(self.table & ~W).any(axis=3) & W[:, None, None]
            new = good.any(axis=(1, 2))
            if np.array_equal(new, W):
                return good
            W = new


@dataclass(frozen=True, eq=False)
class CellComponent:
    """A component with one state, abstracted by equal cells of an interval.

    A concrete state is related to the cells that contain it, the output of a cell is its centre
    and the error half its width. The internal inputs are all real numbers (one per neighbour).
    ``image(x_lo, x_hi, u, w_lo, w_hi)`` bounds the next state for boxes of states and internal
    inputs (arrays, ``w_*`` with one column per neighbour) and the input index ``u``.
    ``assumptions``: what these bounds rest on (:func:`cell_component` fills it in)."""

    lo: float
    hi: float
    cells: int
    image: Callable
    inputs: np.ndarray
    neighbours: tuple = ()
    assumptions: tuple = (_IMAGE_CLAIM,)

    #: every real number is an internal input
    internal_error = 0.0

    def __post_init__(self):
        if not (self.hi > self.lo and int(self.cells) >= 1):
            raise ValueError("needs lo < hi and at least one cell")
        U = np.asarray(self.inputs, float)
        object.__setattr__(self, "inputs", U[:, None] if U.ndim == 1 else U)

    @property
    def n_states(self) -> int:
        """Number of cells."""
        return int(self.cells)

    @property
    def n_inputs(self) -> int:
        """Number of external inputs."""
        return len(self.inputs)

    @property
    def edges(self) -> np.ndarray:
        """The borders of the cells."""
        return np.linspace(self.lo, self.hi, self.n_states + 1)

    @property
    def outputs(self) -> np.ndarray:
        """The centres of the cells, (k, 1)."""
        e = self.edges
        return ((e[1:] + e[:-1]) / 2)[:, None]

    @property
    def error(self) -> float:
        """Half the width of a cell."""
        return (self.hi - self.lo) / self.n_states / 2

    def relates(self, x) -> np.ndarray:
        """(n, k) bool: the closed cells that contain the states ``x`` (n, 1)."""
        e, x = self.edges, np.asarray(x, float).reshape(-1, 1)
        return (x >= e[:-1]) & (x <= e[1:])

    def rows(self, outputs, radius, rule="all", ranges=None):
        """As :meth:`TableComponent.rows`. The image is taken for all internal inputs in the
        tolerance together, and the input is disabled when it leaves the interval. So this is
        always the rule ``"all"``; ``rule`` has no effect. ``ranges``: per neighbour an interval
        that contains its real output, or ``None``. Values outside it are left out."""
        del rule
        k, m = self.n_states, self.n_inputs
        sizes = [len(Y) for Y in outputs]
        idx = np.indices((k, m, *sizes)).reshape(2 + len(sizes), -1)
        e = self.edges
        n = idx.shape[1]
        w_lo, w_hi = np.empty((n, len(sizes))), np.empty((n, len(sizes)))
        for j, Y in enumerate(outputs):
            if Y.shape[1] != 1:
                raise ValueError("a neighbour of a cell component needs one output")
            w_lo[:, j] = Y[idx[2 + j], 0] - radius[j]
            w_hi[:, j] = Y[idx[2 + j], 0] + radius[j]
            if ranges is not None and ranges[j] is not None:
                w_lo[:, j] = np.clip(w_lo[:, j], *ranges[j])
                w_hi[:, j] = np.clip(w_hi[:, j], *ranges[j])
        lo, hi = self.image(e[idx[0]], e[idx[0] + 1], idx[1], w_lo, w_hi)
        width = (self.hi - self.lo) / k
        z_lo, z_hi = (lo - self.lo) / width, (hi - self.lo) / width
        enabled = (z_lo >= 0) & (z_hi <= k)
        first = np.clip(np.floor(z_lo - _EPS), 0, k - 1)
        last = np.clip(np.floor(z_hi + _EPS), 0, k - 1)
        c = np.arange(k)
        post = (c >= first[:, None]) & (c <= last[:, None]) & enabled[:, None]
        return post.reshape(k, m, *sizes, k), enabled.reshape(k, m, *sizes)


def _one_state_parts(net, J_lo, J_hi) -> tuple:
    """Per part of the network the inputs that it decides, when part ``i`` is state ``i``."""
    split = network_parts(net, J_lo, J_hi)
    if [s for s, _ in split] != [(i,) for i in range(len(split))]:
        raise ValueError("every part must have one state, and the parts the order of the states")
    return tuple(c for _, c in split)


def _base_point(net) -> tuple:
    """A state and an input of the network, taken from its sets."""
    from ..core.network.interconnection import _some_point

    sysm = net.system
    return _some_point(sysm.state_space, sysm.n_x), _some_point(sysm.input_space, sysm.n_u)


def cell_component(net, J_lo, J_hi, i, lo, hi, cells, inputs, *, w_lo=None, w_hi=None,
                   origin="given by the caller", certified=True, base=None):  # fmt: skip
    """Part ``i`` of a :class:`~ddma.core.Network` as a :class:`CellComponent`, for
    :math:`x^+ \\in f(x, u) + [w^-, w^+]` with :math:`f` the step map of the network without
    external disturbance. Every part has one state, and the parts have the order of the states.

    ``J_lo``, ``J_hi`` (n_x, n_x + n_u) bound the derivatives of :math:`f`; the neighbours are the
    parts on which row ``i`` depends. ``inputs`` (m, r) are the values of the r inputs that the
    part decides. ``w_lo``, ``w_hi`` may be left out only when the network has no disturbance. The
    image is :math:`f` at the corners given by the signs of the
    derivatives, exact for a linear :math:`f`; an axis whose derivative changes sign adds the size
    of the derivative times the width. ``origin``, ``certified``: where the bounds come from and
    whether they are known to hold (written into the guarantee). ``base``: a point ``(x, u)`` of the
    state box and the input set, whose values stand for the states and inputs that this state does
    not depend on (default: a point of the network's own sets)."""
    u_index = _one_state_parts(net, J_lo, J_hi)[i]
    f = net.system.step
    J_lo, J_hi = np.asarray(J_lo, float), np.asarray(J_hi, float)
    if not (np.all(np.isfinite(J_lo)) and np.all(np.isfinite(J_hi)) and np.all(J_lo <= J_hi)):
        raise ValueError("needs finite derivative bounds with J_lo <= J_hi")
    w_lo, w_hi = (float(w[0]) for w in _disturbance(net, w_lo, w_hi, 1, whole=False))
    n, n_u = J_lo.shape[0], J_lo.shape[1] - J_lo.shape[0]
    dep = np.flatnonzero((J_lo[i, :n] != 0) | (J_hi[i, :n] != 0))
    nb = tuple(int(j) for j in dep if j != i)
    cols = [i, *nb]
    up, down = J_lo[i, cols] >= 0, J_hi[i, cols] <= 0
    size = np.where(up | down, 0.0, np.maximum(-J_lo[i, cols], J_hi[i, cols]))
    inputs = np.asarray(inputs, float).reshape(len(inputs), -1)
    u_index = list(u_index)
    base_x, base_u = _base_point(net) if base is None else base
    base_x = np.asarray(base_x, float).reshape(n)
    base_u = np.asarray(base_u, float).reshape(n_u)

    def image(x_lo, x_hi, u, v_lo, v_hi):
        a, b = np.column_stack([x_lo, v_lo]), np.column_stack([x_hi, v_hi])
        slack = ((b - a) / 2) @ size
        U = np.tile(base_u, (len(a), 1))
        U[:, u_index] = inputs[u]
        out = []
        for low, high, sign, w in ((b, a, -1, w_lo), (a, b, 1, w_hi)):
            X = np.tile(base_x, (len(a), 1))
            X[:, cols] = np.where(up, high, np.where(down, low, (a + b) / 2))
            out.append(np.asarray(f(X, U), float)[:, i] + sign * slack + w)
        return out

    rests_on = [
        Assumption(
            "derivative_bounds",
            "the derivatives of the step map in the states lie in the given bounds for all states "
            "of the part, all input points and all values of the neighbours within the tolerance "
            "(inside the interval of a neighbour made of cells); the next state does not change "
            "with states and inputs whose bounds are zero, over the state box and the input set; "
            "the parts read their neighbours exactly",
            parameters={"origin": origin},
            certified=bool(certified),
        )
    ]
    if w_lo or w_hi:
        rests_on.append(
            Assumption(
                "disturbance",
                f"the additive disturbance of state {i} stays in [w_lo, w_hi]",
                parameters={"state": int(i), "w_lo": w_lo, "w_hi": w_hi},
            )
        )
    return CellComponent(
        float(lo), float(hi), int(cells), image, inputs, nb, tuple(rests_on)
    )  # fmt: skip


def sequence_component(rate, offsets, length, start, *, inputs=None) -> TableComponent:
    """The contracting component :math:`x^+ = a x + b_p` without neighbours, abstracted by the last
    ``length`` inputs instead of cells (the method for component 1 of `saoud2021compositional`,
    Sec. 6.2).

    A state is a sequence of :math:`N` inputs, its output the point reached with it from
    ``start``. After input :math:`p` the oldest entry is dropped. A concrete state is related to a
    sequence when their distance is at most

    .. math::

        \\varepsilon = \\frac{a^N}{1 - a}\\max_p |a x_s + b_p - x_s| ,

    which every step keeps: dropping the oldest input moves the point by at most
    :math:`a^N |a x_s + b_p - x_s|` [elementary]. ``rate`` :math:`a` in [0, 1), ``offsets``
    :math:`b_p`."""
    a, b, N = float(rate), np.asarray(offsets, float).reshape(-1), int(length)
    if not (0 <= a < 1 and N >= 1):
        raise ValueError("needs 0 <= rate < 1 and length >= 1")
    m = len(b)
    if m**N > 4096:
        raise ValueError("too many sequences (more than 4096)")
    y = np.full(m**N, float(start))
    digits = np.array(np.unravel_index(np.arange(m**N), (m,) * N))
    for d in digits:
        y = a * y + b[d]
    T = np.zeros((m**N, m, 1, m**N), bool)
    for p in range(m):
        after = (np.arange(m**N) * m + p) % m**N
        T[np.arange(m**N), p, 0, after] = True
    error = a**N / (1 - a) * np.abs(a * start + b - start).max() * (1 + _EPS)

    def relates(x):
        return np.abs(np.asarray(x, float).reshape(-1, 1) - y) <= error

    return TableComponent(
        y,
        T,
        error=float(error),
        relates=relates,
        inputs=np.arange(m) if inputs is None else inputs,
        assumptions=(
            Assumption(
                "contracting_part",
                "the part follows x+ = a x + b_p exactly",
                parameters={"rate": a, "offsets": b.tolist()},
            ),
        ),
    )


@dataclass(frozen=True, eq=False)
class ProductWitness:
    """The relation of a network: every component's concrete state is related to its abstract
    state. Abstract states are numbered in C order over the ``components``."""

    components: tuple
    name: str = field(default="product", init=False)

    def related(self, x_c) -> np.ndarray:
        """All abstract states related to the concrete state ``x_c``."""
        x = np.asarray(x_c, float).reshape(-1)
        near = [np.flatnonzero(c.relates([s])[0]) for c, s in zip(self.components, x, strict=True)]
        shape = tuple(c.n_states for c in self.components)
        return np.ravel_multi_index(np.meshgrid(*near, indexing="ij"), shape).ravel()

    def contains(self, x_c, x_a) -> bool:
        """Whether ``x_c`` is related to the abstract state ``x_a``."""
        return int(np.asarray(x_a).reshape(-1)[0]) in self.related(x_c)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {"type": "witness", "name": self.name,
                "states": [int(c.n_states) for c in self.components]}  # fmt: skip


@dataclass(frozen=True, eq=False)
class NetworkGame:
    """The largest safety controller of a composition (:meth:`Composition.safety`).

    ``kept``: per component the states on which the network's game was played; ``winning`` and
    ``allowed`` on their product (C order), with the joint inputs in C order; ``pairs``: the
    enabled (state, input) pairs of the game."""

    components: tuple
    kept: tuple
    winning: np.ndarray
    allowed: np.ndarray
    pairs: int
    u_index: tuple | None = None
    assumptions: tuple = ()

    @property
    def shape(self) -> tuple:
        """Kept states per component."""
        return tuple(len(k) for k in self.kept)

    @property
    def n_played(self) -> int:
        """States of the network on which the game was played."""
        return int(np.prod([float(s) for s in self.shape]))

    def full(self) -> tuple:
        """``(winning, allowed)`` on all states of the network."""
        shape = [c.n_states for c in self.components]
        W = np.zeros(int(np.prod(shape)), bool)
        A = np.zeros((len(W), self.allowed.shape[1]), bool)
        idx = np.unravel_index(np.arange(len(self.winning)), self.shape)
        at = np.ravel_multi_index([k[i] for k, i in zip(self.kept, idx)], shape)
        W[at], A[at] = self.winning, self.allowed
        return W, A

    def _state(self, x):
        """A winning abstract state related to the concrete state ``x``, or -1."""
        near = []
        for c, k, s in zip(self.components, self.kept, x):
            near.append(np.flatnonzero(c.relates(np.reshape(s, (1, -1)))[0, k]))
            if not len(near[-1]):
                return -1
        flat = np.ravel_multi_index(np.meshgrid(*near, indexing="ij"), self.shape).ravel()
        hit = np.flatnonzero(self.winning[flat])
        return int(flat[hit[len(hit) // 2]]) if len(hit) else -1

    def contains(self, x) -> np.ndarray:
        """Which rows of ``x`` (one concrete state per component) are related to a winning
        state."""
        x = np.atleast_2d(np.asarray(x, float))
        if not self.winning.any():
            return np.zeros(len(x), bool)
        return np.array([self._state(row) >= 0 for row in x])

    def safe_input(self, x):
        """The concrete input at ``x`` (the middle one of the allowed inputs), or ``None``."""
        q = self._state(np.asarray(x, float).reshape(-1)) if self.winning.any() else -1
        if q < 0:
            return None
        ok = np.flatnonzero(self.allowed[q])
        p = np.unravel_index(ok[len(ok) // 2], [c.n_inputs for c in self.components])
        values = [np.atleast_1d(c.inputs[k]) for c, k in zip(self.components, p)]
        if self.u_index is None:
            return np.concatenate(values)
        u = np.zeros(sum(len(c) for c in self.u_index))
        for cols, v in zip(self.u_index, values):
            u[list(cols)] = v
        return u

    def control(self, x) -> np.ndarray:
        """The inputs at the rows of ``x``, all in the controlled set."""
        rows = [self.safe_input(row) for row in np.atleast_2d(np.asarray(x, float))]
        if any(r is None for r in rows):
            raise ValueError("a state lies outside the controlled set")
        return np.array(rows)

    def safe_inputs(self, x):
        """``(u, has)`` for the rows of ``x``."""
        rows = [self.safe_input(row) for row in np.atleast_2d(np.asarray(x, float))]
        has = np.array([r is not None for r in rows], bool)
        m = sum(np.shape(c.inputs)[1] for c in self.components)
        u = np.full((len(rows), m), np.nan)
        for i in np.flatnonzero(has):
            u[i] = rows[i]
        return u, has

    @property
    def guarantee(self) -> Guarantee:
        """Every state of the controlled set stays in the safe set for ever."""
        return Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=self.assumptions,
            sources=(
                Citation(SJZG21, "Defs. 2.3, 3.1, Thm. 5.6"),
                Citation(MSSM19, "Def. 1, Thm. 1"),
                Citation("tabuada2009verification", "Thm. 6.6"),
            ),
            results=("R-0157",),
            note="Thm. 4.1 of the source with the order of choices corrected",
        )


@dataclass(frozen=True, eq=False)
class Composition:
    """The approximate composition of components (`saoud2021compositional`, Def. 3.1).

    ``tolerance[i]``: per neighbour of component ``i`` how far its internal input may be from the
    neighbour's output. The default is the neighbour's own ``error`` plus the component's
    ``internal_error``: enough when the concrete network is composed exactly (R-0157, item 7; the
    source takes the largest error of all components). With a smaller tolerance the result says
    nothing about the real network, and the guarantee lists that as an open assumption.
    A larger one is cut off at the interval of a neighbour made of cells, where the reading part
    is made of cells too. ``rule``: see the module."""

    components: tuple
    tolerance: tuple | None = None
    rule: str = "all"
    u_index: tuple | None = None
    _tables: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        _check_rule(self.rule)
        comps = tuple(self.components)
        object.__setattr__(self, "components", comps)
        for i, c in enumerate(comps):
            if any(not 0 <= j < len(comps) for j in c.neighbours):
                raise ValueError(f"component {i} names a neighbour that does not exist")
        tol = self.tolerance
        if tol is None:
            tol = self._needed()
        else:
            tol = [
                np.broadcast_to(np.asarray(t, float), (len(c.neighbours),)).tolist()
                for t, c in zip(tol, comps, strict=True)
            ]
        object.__setattr__(self, "tolerance", tuple(tuple(t) for t in tol))

    def _needed(self):
        """Per component and neighbour the smallest tolerance that covers the errors."""
        comps = self.components
        return [[comps[j].error + c.internal_error for j in c.neighbours] for c in comps]

    @property
    def shape(self) -> tuple:
        """States per component."""
        return tuple(c.n_states for c in self.components)

    def tables(self) -> list:
        """Per component ``(post, enabled)`` (:meth:`TableComponent.rows`), computed once."""
        if not self._tables:
            for c, t in zip(self.components, self.tolerance):
                others = [self.components[j] for j in c.neighbours]
                ranges = [(o.lo, o.hi) if isinstance(o, CellComponent) else None for o in others]
                self._tables.append(c.rows([o.outputs for o in others], t, self.rule, ranges))
        return self._tables

    def filters(self, safe) -> list:
        """Per component the largest set of safe states it can keep when it may also choose the
        states of its neighbours. The winning states of the network project into these sets."""
        out = []
        for (post, on), s in zip(self.tables(), safe):
            W = np.asarray(s, bool).copy()
            while True:
                good = on & ~(post & ~W).any(axis=-1)
                new = W & good.reshape(len(W), -1).any(axis=1)
                if np.array_equal(new, W):
                    break
                W = new
            out.append(W)
        return out

    def transitions(self, kept=None):
        """The finite transitions of the network on the product of the ``kept`` states (default:
        all) and the joint external inputs, both in C order. An input after which a component may
        leave its kept states is not enabled."""
        comps = self.components
        kept = [np.ones(c.n_states, bool) if k is None else np.asarray(k, bool)
                for c, k in zip(comps, kept or [None] * len(comps))]  # fmt: skip
        shape = [int(k.sum()) for k in kept]
        m = [c.n_inputs for c in comps]
        n_q, n_p = int(np.prod(shape)), int(np.prod(m))
        if float(np.prod([float(s) for s in shape])) * n_p * len(comps) > 4e8:
            raise ValueError("the network is too large to list: take fewer cells")
        if n_q == 0:
            none = np.zeros((0, n_p, len(comps)), np.int32)
            return IndexBoxTransitions(shape, np.zeros((0, n_p), bool), none, none)
        X = np.unravel_index(np.arange(n_q), shape)
        X = [np.flatnonzero(k)[x][:, None] for k, x in zip(kept, X)]
        P = [p[None, :] for p in np.unravel_index(np.arange(n_p), m)]
        enabled = np.ones((n_q, n_p), bool)
        first = np.zeros((n_q, n_p, len(comps)), np.int32)
        last = np.zeros_like(first)
        sets, boxes = [], True
        for i, (c, (post, on)) in enumerate(zip(comps, self.tables())):
            on = on & ~(post & ~kept[i]).any(axis=-1)
            post = post[..., kept[i]]
            a = np.argmax(post, axis=-1)
            b = post.shape[-1] - 1 - np.argmax(post[..., ::-1], axis=-1)
            boxes &= bool(np.all((post.sum(axis=-1) == b - a + 1) | ~on))
            at = (X[i], P[i], *(X[j] for j in c.neighbours))
            enabled &= on[at]
            first[..., i], last[..., i] = a[at], b[at]
            sets.append((post, at))
        if boxes:
            return IndexBoxTransitions(shape, enabled, first, last)

        def successors(q, p):
            if not enabled[q, p]:
                return np.zeros(0, np.intp)
            parts = []
            for post, (x, u, *near) in sets:
                parts.append(np.flatnonzero(post[(x[q, 0], u[0, p], *(w[q, 0] for w in near))]))
            return np.ravel_multi_index(np.meshgrid(*parts, indexing="ij"), shape).ravel()

        return OnDemandTransitions(n_q, n_p, successors, enabled)

    def safety(self, safe, *, bottom_up=True) -> NetworkGame:
        """The largest safety controller for the product of the per-component sets ``safe`` (bool
        arrays). ``bottom_up``: play the network's game only on the sets of :meth:`filters`
        (R-0157: with ``rule="all"`` the result is the same)."""
        kept = self.filters(safe) if bottom_up else [np.asarray(s, bool) for s in safe]
        T = self.transitions(kept)
        ids = tuple(np.flatnonzero(k) for k in kept)
        pairs = int(T.enabled_mask.sum())
        if T.n_states == 0:
            W, A = np.zeros(0, bool), np.zeros((0, T.n_inputs), bool)
        else:
            res = T.safety(np.ones(T.n_states, bool))
            W, A = res.winning, res.allowed
        return NetworkGame(self.components, ids, W, A, pairs, self.u_index, self.assumptions())

    def as_abstraction(self, system) -> Abstraction:
        """The record: the composed finite abstraction of ``system`` (one state per component),
        with an approximate alternating simulation from it to the network. The precision is the
        largest error of the components."""
        comps = self.components
        shape = self.shape
        idx = np.unravel_index(np.arange(int(np.prod(shape))), shape)
        points = np.column_stack([c.outputs[k] for c, k in zip(comps, idx)])
        m = [c.n_inputs for c in comps]
        pidx = np.unravel_index(np.arange(int(np.prod(m))), m)
        values = np.column_stack([np.asarray(c.inputs, float)[k] for c, k in zip(comps, pidx)])
        U = values
        if self.u_index is not None:
            U = np.empty_like(values)
            U[:, [j for cols in self.u_index for j in cols]] = values
        finite = FiniteTransitionSystem(
            model=self.transitions(),
            time=system.time,
            output_space=system.output_space,
            output_map=PointOutput(points),
        )
        relation = Relation(
            "alternating_simulation",
            left="abstract",
            output_match=Distance(norm="inf"),
            precision=Precision(max(c.error for c in comps)),
            witness=ProductWitness(comps),
            interface=InputPoints(U),
        )
        sources = (Citation(SJZG21, "Defs. 2.3, 3.1"), Citation(MSSM19, "Def. 1, Thm. 1"))
        g = Guarantee(
            RelationHolds(relation), assumptions=self.assumptions(), sources=sources,
            results=("R-0157",),
        )  # fmt: skip
        params = {"states": list(shape), "rule": self.rule}
        method = Method("approximate_composition", sources, params)
        return Abstraction(system, finite, relation, (g,), method)

    def assumptions(self) -> tuple:
        """What a controller made from the composition rests on."""
        chooses = [isinstance(c, TableComponent) and len(c.internal) > 1 for c in self.components]
        if self.rule != "all" and any(chooses):
            out = [
                Assumption(
                    "order_of_choices",
                    "a concrete component may choose its internal input (false in a network)",
                    certified=False,
                )
            ]
        else:
            out = [
                Assumption(
                    "order_of_choices",
                    "an input is enabled only when it is for all internal inputs in the tolerance",
                )
            ]
        have, need = self.tolerance, self._needed()
        if any(a < b * (1 - _EPS) for t, n in zip(have, need) for a, b in zip(t, n)):
            out.append(
                Assumption(
                    "tolerance",
                    "the outputs of the neighbours are known up to the given tolerance, which is "
                    "smaller than their errors",
                    parameters={"tolerance": [list(t) for t in have], "errors": need},
                    certified=False,
                )
            )
        seen = []  # assumptions are compared by their content
        for a in (a for c in self.components for a in c.assumptions):
            if a.to_dict() not in seen:
                seen.append(a.to_dict())
                out.append(a)
        out.append(
            Assumption(
                "rounding",
                "the images of the cells are computed in double precision without outward rounding",
                certified=False,
            )
        )
        return tuple(out)


# ------------------------------------------------------------------ checks on finite examples


def _close(S, S_hat, mu):
    d = np.abs(S.internal[:, None, :] - S_hat.internal[None]).max(axis=2, initial=0.0)
    return d <= mu * (1 + _EPS) + 1e-12


def local_counterexample(S, S_hat, R, *, eps=0.0, mu=None, rule="all"):
    """Why ``R`` (bool, concrete by abstract states) is no approximate alternating simulation from
    the component ``S_hat`` to ``S``: a tuple ``(reason, x, x_hat, ...)``, or ``None`` when it is
    one. External inputs may be answered by any concrete one. ``mu``: default
    ``S_hat.internal_error``. ``eps`` (default 0) is the allowed difference of the outputs, for
    example ``S_hat.error``.

    ``rule="some"``: Def. 2.3 of `saoud2021compositional`: every enabled :math:`(\\hat u, \\hat
    w)` is answered by some :math:`(u, w)` with :math:`|w - \\hat w| \\le \\mu`.
    ``rule="all"``: the corrected order: every :math:`\\hat u` has a :math:`u` such that for every
    :math:`w` for which all :math:`\\hat w` within :math:`\\mu` (at least one) are enabled,
    :math:`(u, w)` is enabled and every successor is related to a successor for one of them."""
    _check_rule(rule)
    R = np.asarray(R, bool)
    near = _close(S, S_hat, S_hat.internal_error if mu is None else mu)
    on, on_hat = S.table.any(axis=3), S_hat.table.any(axis=3)
    if rule == "all" and not near.any(axis=1).all():
        return ("internal", int(np.argmin(near.any(axis=1))))
    for x, xh in np.argwhere(R):
        if np.abs(S.outputs[x] - S_hat.outputs[xh]).max() > eps * (1 + _EPS) + 1e-12:
            return ("outputs", int(x), int(xh))
        for uh in range(S_hat.n_inputs):
            if rule == "some":
                for wh in np.flatnonzero(on_hat[xh, uh]):
                    target = R[:, S_hat.table[xh, uh, wh]].any(axis=1)
                    fine = near[:, wh] & on[x] & ~(S.table[x] & ~target).any(axis=2)
                    if not fine.any():
                        return ("move", int(x), int(xh), int(uh), int(wh))
                continue
            asked = ~(near & ~on_hat[xh, uh]).any(axis=1)
            reach = near.astype(int) @ S_hat.table[xh, uh].astype(int) > 0  # (l, k_hat)
            target = (reach.astype(int) @ R.T.astype(int)) > 0  # (l, k)
            fine = on[x] & ~(S.table[x] & ~target).any(axis=2)  # (m, l)
            if not (fine | ~asked).all(axis=1).any():
                return ("move", int(x), int(xh), int(uh))
    return None


def network_counterexample(concrete: Composition, abstract: Composition, relations, eps=0.0):
    """Why the product of the component ``relations`` is no approximate alternating simulation from
    the network ``abstract`` to the network ``concrete``: ``(reason, x, x_hat, ...)`` with one
    state per component, or ``None``. Lists all related pairs: for small examples."""
    T, T_hat = concrete.transitions(), abstract.transitions()
    pairs = [np.argwhere(np.asarray(R, bool)) for R in relations]
    related = np.ones((1, 1), bool)
    for R in relations:
        related = np.kron(related, np.asarray(R, bool))
    for combo in itertools.product(*pairs):
        x, xh = tuple(int(p[0]) for p in combo), tuple(int(p[1]) for p in combo)
        for c, d, a, b in zip(concrete.components, abstract.components, x, xh):
            if np.abs(c.outputs[a] - d.outputs[b]).max() > eps * (1 + _EPS) + 1e-12:
                return ("outputs", x, xh)
        q, qh = np.ravel_multi_index(x, concrete.shape), np.ravel_multi_index(xh, abstract.shape)
        for uh in T_hat.enabled(qh):
            target = related[:, T_hat.successors(qh, uh)].any(axis=1)
            if not any(target[T.successors(q, u)].all() for u in T.enabled(q)):
                return ("move", x, xh, int(uh))
    return None


def from_bounds(net, J_lo, J_hi, X, cells, U, *, w_lo=None, w_hi=None,
                origin="given by the caller", certified=True) -> Composition:  # fmt: skip
    """Every part of a :class:`~ddma.core.Network` as a :class:`CellComponent`
    (:func:`cell_component`; :func:`~ddma.core.split_system` takes one system apart). ``cells`` per
    axis of the box ``X`` (a number or one per state), ``U`` the input points per part (list of
    arrays). Every input may move only one state. ``origin``, ``certified``: as in
    :func:`cell_component`."""
    n = len(X.lo)
    split = _one_state_parts(net, J_lo, J_hi)
    if len(split) != n:
        raise ValueError(f"X has {n} axes, the network {len(split)} states")
    cells = np.broadcast_to(cells, (n,))
    w_lo, w_hi = _disturbance(net, w_lo, w_hi, n)
    base_u = np.zeros(net.system.n_u)
    for c, values in zip(split, U, strict=True):  # one input of the network
        base_u[list(c)] = np.asarray(values, float).reshape(len(values), -1)[0]
    base = ((np.asarray(X.lo, float) + np.asarray(X.hi, float)) / 2, base_u)
    comps = tuple(
        cell_component(
            net,
            J_lo,
            J_hi,
            i,
            X.lo[i],
            X.hi[i],
            cells[i],
            U[i],
            w_lo=w_lo[i],
            w_hi=w_hi[i],
            origin=origin,
            certified=certified,
            base=base,
        )
        for i in range(n)
    )
    return Composition(comps, u_index=split)
