"""Search for assume-guarantee contracts between the parts of a linear network
(Ghasemi, Sadraddini and Belta 2020, ``ghasemi2020compositional``, with the corrections of the
longer version ``ghasemi2024compositional``; theory register R-0167).

The network is in discrete time, part :math:`i` being

.. math::

    x_i^+ = A_{ii} x_i + B_{ii} u_i + \\sum_{j \\ne i} (A_{ij} x_j + B_{ij} u_j) + d_i,
    \\qquad d_i \\in D_i,

with constraints :math:`x_i \\in X_i`, :math:`u_i \\in U_i` (all sets zonotopes; matrices and sets
may change with time over a finite horizon). The contract of part :math:`i` guarantees

.. math::

    x_i \\in \\mathcal X_i(\\alpha) = \\langle c^x_i, C^x_i \\mathrm{Diag}(\\alpha^x_i) \\rangle,
    \\qquad u_i \\in \\mathcal U_i(\\alpha) = \\langle c^u_i, C^u_i \\mathrm{Diag}(\\alpha^u_i)
    \\rangle

and assumes that what it receives, :math:`\\sum_{j \\ne i} (A_{ij} x_j + B_{ij} u_j) + d_i`, lies in
:math:`W_i(\\alpha)`, the set that the guarantees of the others produce. The base sets are fixed and
the **weights** :math:`\\alpha \\ge 0` are searched. For given weights each part looks, by one
linear program, for a set :math:`\\Omega_i = \\langle \\bar x_i, T_i \\rangle` and a controller of
its own state that keep it in :math:`\\Omega_i` whatever happens in :math:`W_i(\\alpha)`. The
weights are **correct** when every part finds sets inside its guarantee. Then the network keeps all
of them, by induction over the steps.

:func:`find_contracts` offers both ways of the source:

- ``"single"``: one linear program for all parts, with the weights as unknowns (Sec. 6.1);
- ``"compositional"``: descent on the **potential** :math:`V(\\alpha) = \\sum_i V_i(\\alpha)`, where
  :math:`V_i` measures by how much part :math:`i` misses its guarantee. :math:`V` is convex and its
  gradient comes from the dual solutions of one small program per part (Sec. 6.2).

A result is never taken from the solver: :func:`verify_contracts` proves it again from the stored
numbers, with bounds on every rounding error, and only then a :class:`~ddma.core.Guarantee` is
given. "Not found" proves nothing, because the programs search sets and controllers of one form
only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core import Assumption, Citation, Guarantee
from ..core.geometry.products import ProductSet
from ..core.geometry.sets import Box
from ..core.geometry.zonotope import Zonotope
from ..core.guarantee.guarantees import SpecificationSatisfied
from ..core.network.interconnection import LinearCoupling, Network
from ..core.system.statespace import LinearSystem, _LinearOutput, identity_output
from ..core.system.timedomain import DiscreteTime, Uncertainty

__all__ = [
    "ContractSearchResult",
    "LinearNetwork",
    "PartContract",
    "evaluate_potential",
    "find_contracts",
    "verify_contracts",
]

SOURCE = "ghasemi2020compositional"
LONG = "ghasemi2024compositional"
_EPS = np.finfo(float).eps
#: relative room the programs leave, so that solver tolerances do not spoil the proof
MARGIN = 1e-6
#: factor of the descent step, in (0, 2). With 1 the descent creeps along the edges of the region of
#: correct weights (1003 steps against 32 in Case Study 1 with d = 0.02)
RELAXATION = 1.8
#: weights of a set scaled inside itself stay this much below 1
_TOP = 1e-9
METHODS = ("single", "compositional")
ASSUMED = ("box", "full")
SIZES = ("small", "large")


# ------------------------------------------------------------------- rounding-safe algebra


def _up(a, terms: int):
    """An upper bound of the exact sum of ``terms`` nonnegative numbers whose float sum is ``a``."""
    return np.asarray(a) * (1 + 4 * (terms + 2) * _EPS) + 1e-300


def _abs_sum(*blocks) -> np.ndarray:
    """An upper bound of :math:`\\sum_c |M_{rc}|` per row, over all columns of the blocks."""
    n = blocks[0].shape[0]
    tot, cols = np.zeros(n), 0
    for M in blocks:
        tot = tot + np.abs(M).sum(axis=1)
        cols += M.shape[1]
    return _up(tot, cols)


def _residual(terms, shape) -> np.ndarray:
    """An upper bound of :math:`|\\sum_i s_i L_i R_i|`, entry by entry, for terms ``(s, L, R)`` with
    ``s = +-1`` (``R`` None: the matrix ``L`` itself). A float inner product of length K differs
    from the exact one by at most :math:`K \\epsilon |L| |R|` to first order; the factors used here
    are about twice as large."""
    val, mag, k = np.zeros(shape), np.zeros(shape), 2
    for s, L, R in terms:
        if R is None:
            val, mag, k = val + s * L, mag + np.abs(L), k + 1
        else:
            val, mag, k = val + s * (L @ R), mag + np.abs(L) @ np.abs(R), k + L.shape[1] + 1
    return _up(np.abs(val) + 2 * k * _EPS * mag, k)


def _inclusion_weights(inner, outer, witness, P=None) -> np.ndarray:
    """Weights :math:`a` with a proof that :math:`\\langle 0, G_1 \\rangle \\subseteq
    \\langle 0, G_2 \\mathrm{Diag}(a) \\rangle` for the float matrices ``inner`` :math:`= G_1` and
    ``outer`` :math:`= G_2` (Lemma 2 of the source: :math:`G_1 = G_2 \\Gamma` and
    :math:`a \\ge \\sum_c |\\Gamma_{\\cdot c}|`).

    ``witness`` is an approximate :math:`\\Gamma`. Its error :math:`\\delta = G_1 - G_2 \\Gamma` is
    corrected exactly by a right inverse: with ``P`` an approximate one and
    :math:`\\eta = \\|G_2 P - I\\|_\\infty < 1/2`, the exact :math:`P (G_2 P)^{-1} \\delta` has
    absolute row sums at most :math:`|P| (r + 2 \\eta \\max r)`, :math:`r` those of :math:`\\delta`.
    Infinite when no right inverse is found."""
    n, p = outer.shape
    delta = _residual([(1, inner, None), (-1, outer, witness)], inner.shape)
    r = _abs_sum(delta)
    if P is None:
        P = np.linalg.pinv(outer)
    eta = float(np.max(_abs_sum(_residual([(1, outer, P), (-1, np.eye(n), None)], (n, n)))))
    if p < n or not eta < 0.5:
        return np.full(max(p, 1), np.inf)  # never empty: an empty array would pass every test
    fix = _up(np.abs(P) @ (r + 2 * eta * np.max(r, initial=0.0)), n)
    return _up(_abs_sum(witness) + fix, 2)


def _witness(inner, outer, weights=None) -> np.ndarray | None:
    """An approximate :math:`\\Gamma` with ``inner = outer @ Gamma`` whose absolute row sums,
    divided by ``weights``, are as small as possible. Only a proposal: :func:`_inclusion_weights`
    checks it."""
    n, p = outer.shape
    q = inner.shape[1]
    if n == p:
        try:
            return np.linalg.solve(outer, inner)
        except np.linalg.LinAlgError:
            return None
    lp = _Program()
    G = lp.variables((p, q))
    t = lp.variables((), lower=0.0)
    rows = lp.equal(inner)
    lp.add(rows, outer, G)
    w = np.ones(p) if weights is None else np.asarray(weights, float)
    r = lp.at_most(np.zeros(p))
    lp.abs_rows(r, G)
    lp.entries("ub", r, np.full(p, int(t)), -w)
    lp.cost(t, 1.0)
    out = lp.solve()
    return None if out is None else out.value(G)


# --------------------------------------------------------------------- the network


def _zonotope(S, what: str) -> Zonotope:
    if isinstance(S, Uncertainty):
        S = S.support
    if isinstance(S, Box):
        if not (np.all(np.isfinite(S.lo)) and np.all(np.isfinite(S.hi))):
            raise ValueError(f"{what} must be bounded")
        return Zonotope.from_box(S)
    if isinstance(S, Zonotope):
        return S
    raise TypeError(f"{what} must be a zonotope or a box, got {type(S).__name__}")


def _is_sequence(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) > 0 and not np.isscalar(v[0])


def _times(L, R, what: str) -> np.ndarray:
    """``L @ R`` without any rounding: one of the two only picks entries, up to their sign."""

    def picks(M):
        return np.all((M == 0) | (np.abs(M) == 1)) and np.all((M != 0).sum(axis=1) <= 1)

    if not (picks(L) or picks(R.T)):
        raise ValueError(
            f"{what}: the product of two full matrices would be rounded, and the proof is about "
            "exact numbers. Put the product into the coupling (and take E = I or B = I)"
        )
    return L @ R


class _Joint:
    """A set for signals side by side (a box, or a product with one factor per block), of which
    single blocks are asked for as zonotopes. ``outwards``: boxes are rounded outwards."""

    def __init__(self, S, what: str, outwards: bool = False):
        S = S.support if isinstance(S, Uncertainty) else S
        self.S, self.what, self.outwards = S, what, outwards
        self.product = isinstance(S, ProductSet) and S.flat and len(S.factors) > 1
        if isinstance(S, ProductSet) and S.flat and len(S.factors) == 1:
            self.S = S.factors[0]
        if self.product:
            self.owner = np.repeat(range(len(S.factors)), [a.stop - a.start for a in S.slices])

    def _zonotope(self, S) -> Zonotope:
        if isinstance(S, Box):
            return _box_zonotope(S, self.what, self.outwards)
        return _zonotope(S, self.what)

    def block(self, idx) -> Zonotope:
        """The set of the coordinates ``idx``, which must not cut through a factor that is no
        box."""
        idx = np.asarray(idx, dtype=np.intp)
        if not self.product:
            if isinstance(self.S, Box):
                return self._zonotope(Box(self.S.lo[idx], self.S.hi[idx]))
            Z = self._zonotope(self.S)
            if not np.array_equal(idx, np.arange(Z.dim)):
                raise TypeError(f"{self.what} must be a box, or a product with one factor per part")
            return Z
        touched = list(dict.fromkeys(self.owner[idx].tolist()))
        if not touched:
            return Zonotope(np.zeros(0))
        at = [self.S.slices[f] for f in touched]
        if np.array_equal(idx, np.concatenate([np.arange(a.start, a.stop) for a in at])):
            return self.whole(touched)
        lo, hi = np.empty(len(idx)), np.empty(len(idx))
        for f, a in zip(touched, at):
            B = self.S.factors[f]
            if not isinstance(B, Box):
                raise TypeError(f"{self.what} must be a box, or a product with one factor per part")
            here = self.owner[idx] == f
            lo[here], hi[here] = B.lo[idx[here] - a.start], B.hi[idx[here] - a.start]
        return self._zonotope(Box(lo, hi))

    def whole(self, factors) -> Zonotope:
        """The product of the factors with these numbers."""
        Z = self._zonotope(self.S.factors[factors[0]])
        for f in factors[1:]:
            Z = Z.cartesian_product(self._zonotope(self.S.factors[f]))
        return Z

    def image(self, M, c) -> Zonotope:
        """A zonotope around :math:`M S + c`. Factors of a product that ``M`` does not use are left
        out."""
        if not self.product:
            return _mapped(M, self._zonotope(self.S), c)
        cols = np.flatnonzero(np.any(M != 0, axis=0))
        touched = np.unique(self.owner[cols]).tolist()
        if not touched:
            return Zonotope(c)
        at = np.concatenate([np.arange(*self.S.slices[f].indices(M.shape[1])) for f in touched])
        return _mapped(M[:, at], self.whole(touched), c)


def _blocks(M, owner, places) -> dict:
    """``{j: columns of M that belong to part j}`` for the parts with an entry that is not zero.
    ``owner``: the part of every column; ``places[j]``: the columns of part ``j``, in its order."""
    used = np.unique(owner[np.any(M != 0, axis=0)])
    return {int(j): M[:, places[j]] for j in used}


def _read(net: Network, state_set=None) -> list:
    """The matrices and sets of every part of a network of :class:`~ddma.core.LinearSystem`."""
    net.require_plain("the search for contracts")
    for part, name in zip(net.components, net.names):
        if not isinstance(part, LinearSystem) or not isinstance(part.time, DiscreteTime):
            raise TypeError(f"part {name!r} is not a LinearSystem in discrete time")
    alpha, beta, N = net.input_coupling, net.disturbance_coupling, len(net.components)
    if not isinstance(alpha, LinearCoupling) or not isinstance(beta, LinearCoupling):
        raise TypeError("the couplings must be linear (ddma.core.LinearCoupling)")
    if np.any(alpha.F_y):
        raise ValueError("an input that depends on the states of the parts is not supported")
    if net.input_index is None:
        raise ValueError("the network does not say which part decides which input (input_index)")
    s, sysm = net.sizes, net.system
    W = sysm.disturbance
    if W is None and np.any(beta.F_v):
        raise ValueError("the network has a disturbance input but no disturbance set")
    W = None if W is None else _Joint(W, "the disturbance set", outwards=True)
    U = _Joint(sysm.input_space, "the input set")
    X = None if state_set is None else _Joint(state_set, "the state set")
    n_y = [int(p.n_x) for p in net.components] if net.reads == "state" else list(s["n_ys"])
    ends = np.cumsum([0, *n_y])
    y_at = [np.arange(a, b) for a, b in zip(ends[:-1], ends[1:])]
    y_owner = np.repeat(np.arange(N), n_y)
    u_owner = np.empty(s["n_v"], np.intp)
    for i, a in enumerate(net.input_index):
        u_owner[a] = i
    at_u, at_w = np.cumsum([0, *s["n_u"]]), np.cumsum([0, *s["n_w"]])
    out = []
    for i, part in enumerate(net.components):
        rows_u, rows_w = slice(at_u[i], at_u[i + 1]), slice(at_w[i], at_w[i + 1])
        what = f"part {net.names[i]!r}"
        n, B, E = int(part.n_x), np.asarray(part.B), np.asarray(part.E)
        from_x = {}
        for j, F in _blocks(beta.F_y[rows_w], y_owner, y_at).items():
            if j == i:
                raise ValueError(f"{what} reads itself: put this into its own matrix A")
            if net.reads == "output":
                other = net.components[j]
                if not isinstance(other.output_map, _LinearOutput) and (
                    other.output_map is not identity_output
                ):
                    raise TypeError(f"part {net.names[j]!r} has an output that is not y = C x")
                F = _times(F, np.asarray(other.C), f"output of part {net.names[j]!r}")
            from_x[j] = _times(E, F, f"couplings of {what}")
        from_u, own = {}, np.zeros((n, len(net.input_index[i])))
        for j, F in _blocks(alpha.F_v[rows_u], u_owner, net.input_index).items():
            M = _times(B, F, f"inputs of {what}")
            if j == i:
                own = M
            elif np.any(M):
                from_u[j] = M
        if state_set is None:
            state = _Joint(part.state_space, f"the state set of {what}").block(np.arange(n))
        else:
            state = X.block(net.state_index[i])
        c = np.asarray(part.c, float)
        if W is None:
            D = Zonotope(c)
        else:
            D = W.image(_times(E, beta.F_v[rows_w], f"disturbance of {what}"), c)
        out.append(
            {
                "A": _matrix(part.A, n, f"A of {what}"),
                "B": _matrix(own, n, f"B of {what}"),
                "X": state,
                "U": U.block(net.input_index[i]),
                "D": D,
                "Ax": {j: _matrix(M, n, f"coupling of {what}") for j, M in from_x.items()},
                "Bu": {j: _matrix(M, n, f"coupling of {what}") for j, M in from_u.items()},
            }
        )
    return out


def _matrix(M, rows, what):
    M = np.array(M, dtype=float)
    if M.ndim != 2 or M.shape[0] != rows:
        raise ValueError(f"{what} must be a matrix with {rows} rows, got shape {M.shape}")
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{what} must be finite")
    M.setflags(write=False)
    return M


class LinearNetwork:
    """The matrices and sets of a network of linear parts, read from ddma's description of networks.

    ``network``: a :class:`~ddma.core.Network` whose parts are
    :class:`~ddma.core.LinearSystem` in discrete time, wired from its parts
    (:func:`~ddma.core.interconnect`) or one system taken apart (:func:`~ddma.core.split_system`).
    A sequence of :math:`h + 1` such networks stands for a network that changes with time, over
    :math:`h` steps: step ``t`` goes by ``network[t]``, and the state sets at time ``t`` are those
    of ``network[t]``; of the last one only the state sets count.

    What is read: with :math:`x_i^+ = A_i x_i + B_i u_i + E_i w_i + c_i` and linear couplings
    :math:`u = F^u_v v`, :math:`w = F^w_y y + F^w_v d`, part :math:`i` has :math:`A_{ij} = E_i
    F^w_{y, ij}` (times the output matrix of :math:`j` when the couplings read outputs),
    :math:`B_{ij} = B_i F^u_{v, ij}` for the inputs :math:`v_j` that part :math:`j` decides
    (``input_index``), and :math:`D_i \\supseteq E_i F^w_{v, i} W + c_i`. The products must be
    exact: in each of them one matrix only picks entries. State sets: those of the parts, or
    ``state_set`` for the whole state; input set and disturbance set: those of
    ``network.system``. All are bounded boxes, or products with a zonotope or bounded box per part
    (one zonotope is accepted as the whole disturbance set). A disturbance that acts on several
    parts is given to each of them separately, which can only enlarge the set of runs."""

    def __init__(self, network, state_set=None):
        if isinstance(network, Network):
            horizon, nets = None, [network]
        else:
            nets = list(network)
            horizon = len(nets) - 1
            if horizon < 1:
                raise ValueError("a network over h steps needs h + 1 descriptions, h >= 1")
        for n in nets:
            if not isinstance(n, Network):
                raise TypeError(f"needs a ddma.core.Network, got {type(n).__name__}")
        index = [[a.tolist() for a in (*n.state_index, *(n.input_index or ()))] for n in nets]
        if any(i != index[0] for i in index):
            raise ValueError("the parts must have the same states and inputs at all times")
        read = [_read(n, state_set) for n in nets]
        parts = read[0]
        if horizon is not None:
            parts = []
            for i in range(len(read[0])):
                now = [r[i] for r in read]
                part = {"X": tuple(p["X"] for p in now)}
                now = now[:-1]
                for key in "ABUD":
                    part[key] = tuple(p[key] for p in now)
                for key in ("Ax", "Bu"):
                    met = {j: M for p in now for j, M in p[key].items()}
                    part[key] = {
                        j: tuple(p[key].get(j, np.zeros(met[j].shape)) for p in now)
                        for j in sorted(met)
                    }
                parts.append(part)
        self._set(parts, horizon, nets[0].state_index, nets[0].input_index)

    def _set(self, parts, horizon, state_index, input_index):
        self.horizon = horizon
        self.steps = 1 if horizon is None else horizon
        self._parts = parts
        #: per part where its states and inputs stand in those of the whole network
        self.state_index, self.input_index = tuple(state_index), tuple(input_index)
        self.n_x = [len(i) for i in self.state_index]
        self.n_u = [len(i) for i in self.input_index]
        #: the parts whose input another part reads
        self.input_read = frozenset(j for q in parts for j in q["Bu"])

    def __len__(self) -> int:
        return len(self._parts)

    def get(self, i: int, what: str, t: int = 0):
        """``"A"``, ``"B"``, ``"X"``, ``"U"`` or ``"D"`` of part ``i`` at time ``t``."""
        v = self._parts[i][what]
        return v[t] if isinstance(v, tuple) else v

    def couplings(self, i: int, t: int = 0):
        """``(kind, j, matrix)`` for everything part ``i`` reads at time ``t``; ``kind`` is ``"x"``
        or ``"u"``."""
        for kind, key in (("x", "Ax"), ("u", "Bu")):
            for j, M in self._parts[i][key].items():
                yield kind, j, (M[t] if isinstance(M, tuple) else M)

    def merged(self) -> LinearNetwork:
        """The same network as one part (for a controller that reads every state)."""
        off_x, off_u = np.cumsum([0, *self.n_x]), np.cumsum([0, *self.n_u])

        def whole(what, t):
            n = off_x[-1]
            M = np.zeros((n, n if what == "A" else off_u[-1]))
            off = off_x if what == "A" else off_u
            for i in range(len(self)):
                r = slice(off_x[i], off_x[i + 1])
                M[r, off[i] : off[i + 1]] = self.get(i, what, t)
                for kind, j, C in self.couplings(i, t):
                    if kind == ("x" if what == "A" else "u"):
                        M[r, off[j] : off[j + 1]] = C
            return M

        def product(what, t):
            Z = self.get(0, what, t)
            for i in range(1, len(self)):
                Z = Z.cartesian_product(self.get(i, what, t))
            return Z

        part = {"Ax": {}, "Bu": {}}
        for w in "ABXUD":
            make = whole if w in "AB" else product
            if self.horizon is None:
                part[w] = make(w, 0)
            else:
                part[w] = tuple(make(w, t) for t in range(self.horizon + (w == "X")))
        out = object.__new__(LinearNetwork)
        states, inputs = np.concatenate(self.state_index), np.concatenate(self.input_index)
        out._set([part], self.horizon, [states], [inputs])
        return out


def _as_linear(network) -> LinearNetwork:
    return network if isinstance(network, LinearNetwork) else LinearNetwork(network)


def _box_zonotope(B: Box, what: str, outwards: bool = False) -> Zonotope:
    """A zonotope inside the box (or around it, ``outwards``), equal to it up to rounding."""
    if not (np.all(np.isfinite(B.lo)) and np.all(np.isfinite(B.hi))):
        raise ValueError(f"{what} must be bounded")
    c = 0.5 * B.lo + 0.5 * B.hi
    room = np.where(B.lo == -B.hi, 0.0, 4 * _EPS * (np.abs(B.lo) + np.abs(B.hi)))
    if outwards:
        r = np.maximum(B.hi - c, c - B.lo) + room
    else:
        r = np.maximum(np.minimum(B.hi - c, c - B.lo) - room, 0.0)
    return Zonotope(c, np.diag(r))


def _mapped(E, W: Zonotope | None, c) -> Zonotope:
    """A zonotope that contains :math:`E W + c`, equal to it up to rounding."""
    n = len(c)
    if W is None:
        return Zonotope(c)
    G, centre = E @ W.generators, E @ W.center + c
    err = _abs_sum(
        _residual([(1, E, W.generators), (-1, G, None)], G.shape),
        _residual(
            [(1, E, W.center[:, None]), (1, c[:, None], None), (-1, centre[:, None], None)], (n, 1)
        ),
    )
    exact = np.all((E == 0) | (np.abs(E) == 1)) and np.all((E != 0).sum(axis=1) <= 1)
    if exact and not np.any(c):
        return Zonotope(centre, G)
    return Zonotope(centre, np.hstack([G, np.diag(err)]))


# ------------------------------------------------------------------ linear programs


class _Solution:
    """A solution; ``gradient`` (or ``weights``) belongs to the weights numbered ``cols``."""

    def __init__(self, x, cost, cols):
        self.x, self.cost, self.cols = x, cost, cols
        self.gradient = self.weights = None

    def value(self, V):
        return self.x[V]


class _Program:
    """A sparse linear program assembled from matrix equations. Variables are arrays of indices.
    ``weight_entries`` are coefficients of the contract weights: extra columns that are either
    fixed (``solve(weights)``, with a gradient) or unknowns (``free_weights``)."""

    def __init__(self):
        self.n = 0
        self._lo, self._hi, self._c = [], [], []
        self._t = {"eq": [], "ub": [], "eq_w": [], "ub_w": []}
        self._rhs = {"eq": [], "ub": []}
        self._m = {"eq": 0, "ub": 0}
        self._ready = None

    def variables(self, shape, lower=-np.inf):
        size = int(np.prod(shape, dtype=int))
        idx = np.arange(self.n, self.n + size).reshape(shape)
        self.n += size
        self._lo.append(np.full(size, lower))
        return idx

    def _rows(self, kind, rhs):
        rhs = np.asarray(rhs, float)
        idx = np.arange(self._m[kind], self._m[kind] + rhs.size).reshape(rhs.shape)
        self._m[kind] += rhs.size
        self._rhs[kind].append(rhs.reshape(-1))
        return idx

    def equal(self, rhs):
        """New rows ``... = rhs``."""
        return self._rows("eq", rhs)

    def at_most(self, rhs):
        """New rows ``... <= rhs``."""
        return self._rows("ub", rhs)

    def entries(self, kind, rows, cols, vals):
        """Single coefficients (arrays of equal shape, or broadcast)."""
        r, c, v = np.broadcast_arrays(rows, cols, np.asarray(vals, float))
        keep = v != 0
        self._t[kind].append((r[keep], c[keep], v[keep]))

    def add(self, rows, L, V, sign=1.0):
        """``sign * L @ V`` (V an index array, (a, b)) on equality rows (r, b); L None: V."""
        if L is None:
            self.entries("eq", rows, V, np.full(V.shape, sign))
            return
        r, a = np.nonzero(L)
        self.entries("eq", rows[r], V[a], sign * L[r, a][:, None])

    def abs_rows(self, rows, V):
        """:math:`\\sum_c |V_{rc}|` on the inequality rows (one per row of V)."""
        P, N = self.variables(V.shape, 0.0), self.variables(V.shape, 0.0)
        eq = self.equal(np.zeros(V.shape))
        self.add(eq, None, V)
        self.add(eq, None, P, -1.0)
        self.add(eq, None, N)
        self.entries("ub", rows[:, None], P, np.ones(V.shape))
        self.entries("ub", rows[:, None], N, np.ones(V.shape))

    def cost(self, idx, coef):
        i, c = np.broadcast_arrays(idx, np.asarray(coef, float))
        self._c.append((i.reshape(-1), c.reshape(-1)))

    def _matrix(self, kind, m, n):
        from scipy.sparse import csr_array

        t = self._t[kind]
        if not t:
            return csr_array((m, n))
        r, c, v = (np.concatenate([x[k].reshape(-1) for x in t]) for k in range(3))
        return csr_array((v, (r, c)), shape=(m, n))

    def _assemble(self):
        """``(A, W, cols, b, c, lo)``: the matrices, the weights that occur (``cols``) with their
        coefficients ``W``, right-hand sides, costs and lower bounds. Kept until the program
        grows."""
        size = (self.n, self._m["eq"], self._m["ub"], len(self._c))
        if self._ready is not None and self._ready[0] == size:
            return self._ready[1]
        A = {s: self._matrix(s, self._m[s], self.n) for s in ("eq", "ub")}
        used = [x[1].reshape(-1) for s in ("eq_w", "ub_w") for x in self._t[s]]
        cols = np.unique(np.concatenate(used)) if used else np.zeros(0, int)
        k = int(cols[-1]) + 1 if len(cols) else 0
        W = {s: self._matrix(s + "_w", self._m[s], k)[:, cols] for s in ("eq", "ub")}
        b = {s: np.concatenate(self._rhs[s]) if self._rhs[s] else np.zeros(0) for s in ("eq", "ub")}
        c = np.zeros(self.n)
        for i, v in self._c:
            np.add.at(c, i, v)
        lo = np.concatenate(self._lo) if self._lo else np.zeros(0)
        self._ready = (size, (A, W, cols, b, c, lo))
        return self._ready[1]

    def solve(self, weights=None, *, free=None, weight_cost=None):
        """Solve for fixed ``weights``, or with the weights as unknowns between the bounds
        ``free = (lo, hi)``; None when infeasible or when the solver fails."""
        from scipy.optimize import linprog
        from scipy.sparse import hstack

        A, W, cols, b, c, lo = self._assemble()
        hi = np.full(self.n, np.inf)
        if free is None:
            if weights is not None and len(cols):
                b = {s: b[s] - W[s] @ weights[cols] for s in b}
        else:
            A = {s: hstack([A[s], W[s]], format="csr") for s in A}
            c = np.concatenate([c, weight_cost[cols]])
            lo, hi = np.concatenate([lo, free[0][cols]]), np.concatenate([hi, free[1][cols]])
        r = linprog(
            c,
            A["ub"] if self._m["ub"] else None,
            b["ub"] if self._m["ub"] else None,
            A["eq"] if self._m["eq"] else None,
            b["eq"] if self._m["eq"] else None,
            np.column_stack([lo, hi]),
            method="highs",
            options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
        )
        if r.status != 0:
            return None
        out = _Solution(r.x, float(r.fun), cols)
        if free is None:
            y_ub = r.ineqlin.marginals if self._m["ub"] else np.zeros(0)
            y_eq = r.eqlin.marginals if self._m["eq"] else np.zeros(0)
            # d cost / d weight = - (dual of a row) * (coefficient of the weight in it)
            out.gradient = -(W["ub"].T @ y_ub + W["eq"].T @ y_eq)
        else:
            out.weights = r.x[self.n :]
        return out


# ---------------------------------------------------------------------- the search


class _Weights:
    """Which entry of the vector of weights belongs to which generator, and the base sets. The
    input of a part gets weights only if another part reads it; otherwise its guarantee is
    :math:`U_i` itself."""

    def __init__(self, net: LinearNetwork, base_states=None, base_inputs=None):
        for given in (base_states, base_inputs):
            if given is not None and len(given) != len(net):
                raise ValueError(f"give one base set per part ({len(net)}), None for the default")
        self.net = net
        self.index, self.base, upper = {}, {}, []
        h = net.horizon
        k = 0
        for i in range(len(net)):
            for kind, sets, given, count in (
                ("x", "X", base_states, 1 if h is None else h + 1),
                ("u", "U", base_inputs, net.steps),
            ):
                for t in range(count):
                    S = net.get(i, sets, t)
                    C, top = S, 1.0 - _TOP
                    if given is not None and given[i] is not None:
                        C = given[i][t] if _is_sequence(given[i]) else given[i]
                        C = _zonotope(C, "a base set")
                        if C.dim != S.dim:
                            raise ValueError(f"a base set of part {i} must have dimension {S.dim}")
                        top = _largest_scale(C, S)
                    self.base[kind, i, t] = C
                    if kind == "x" or i in net.input_read:
                        p = C.n_generators
                        self.index[kind, i, t] = np.arange(k, k + p)
                        upper.append(np.full(p, top))
                        k += p
                    else:
                        self.base[kind, i, t] = S
        self.size = k
        self.upper = np.concatenate(upper) if upper else np.zeros(0)

    def of(self, alpha, kind, i, t) -> np.ndarray:
        idx = self.index.get((kind, i, t))
        return np.ones(self.base[kind, i, t].n_generators) if idx is None else alpha[idx]

    def guarantee(self, alpha, kind, i, t) -> Zonotope:
        C = self.base[kind, i, t]
        idx = self.index.get((kind, i, t))
        return C if idx is None else Zonotope(C.center, C.generators * alpha[idx])


def _largest_scale(C: Zonotope, S: Zonotope) -> float:
    """The largest number :math:`s` for which the programs can show that the base set, scaled by
    :math:`s` about its centre, lies in ``S``; made a little smaller."""
    lp = _Program()
    p, q = S.n_generators, C.n_generators
    G, g = lp.variables((p, q)), lp.variables((p, 1))
    s = lp.variables((), lower=0.0)
    rows = lp.equal(np.zeros((S.dim, q)))
    lp.add(rows, S.generators, G)
    lp.entries("eq", rows, np.full(rows.shape, int(s)), -C.generators)
    lp.add(lp.equal((C.center - S.center)[:, None]), S.generators, g)
    lp.abs_rows(lp.at_most(np.ones(p)), np.hstack([G, g]))
    lp.cost(s, -1.0)
    out = lp.solve()
    if out is None:
        raise ValueError("a base set has its centre outside the state or input set")
    return max(float(out.value(s)) * (1 - 2 * MARGIN) - 2 * MARGIN, 0.0)


class _PartProgram:
    """The linear program of one part (eqs. (15) and (37) of the source, Thm. 1 for a horizon,
    Thm. 2 for unlimited time)."""

    def __init__(self, lp, weights: _Weights, i, k, beta, assumed, slack, extra=False):
        net = weights.net
        self.lp, self.w, self.net, self.i, self.k = lp, weights, net, i, k
        self.beta, self.assumed = beta, assumed
        n, m, h = net.n_x[i], net.n_u[i], net.horizon
        self.n = n
        self.T, self.M, self.x, self.u = [], [], [], []
        self.room = MARGIN * np.maximum(net.get(i, "X", 0).radius(), 1e-12)
        self.d = []
        #: half widths of a disturbance that is added to the real one, to get large sets
        self.extra = lp.variables((n,), 0.0) if extra else None
        cols = k
        for t in range(net.steps):
            self.x.append(lp.variables((n, 1)))
            self.u.append(lp.variables((m, 1)))
            self.T.append(lp.variables((n, cols)))
            self.M.append(lp.variables((m, cols)))
            cols += self._assumed_columns(t)
        if h is not None:
            self.x.append(lp.variables((n, 1)))
            self.T.append(lp.variables((n, cols)))
        s = 1.0 / (1.0 - beta)
        for t in range(net.steps):
            self._step(t)
        for t in range(len(self.T)):
            self._inside(self.T[t], self.x[t], "x", t, s, slack)
        for t in range(net.steps):
            self._inside(self.M[t], self.u[t], "u", t, s, slack)

    def _assumed_columns(self, t) -> int:
        """Number of generators of the assumed set :math:`W_i(\\alpha)`."""
        if self.assumed == "box":
            return self.n
        p = sum(
            self.w.base[kind, j, t].n_generators for kind, j, _ in self.net.couplings(self.i, t)
        )
        return p + _own_generators(self.net.get(self.i, "D", t), self.room).shape[1]

    def _step(self, t):
        """:math:`[A T + B M,\\ G] = [E,\\ T^+]`, with :math:`G` the generators of
        :math:`W_i(\\alpha)`."""
        lp, net, i, n = self.lp, self.net, self.i, self.n
        A, B, D = (net.get(i, w, t) for w in "ABD")
        T, M = self.T[t], self.M[t]
        last = net.horizon is None
        T_next = T if last else self.T[t + 1]
        x_next = self.x[t] if last else self.x[t + 1]
        p, k = self._assumed_columns(t), T.shape[1]
        if last and k < p:
            raise ValueError(
                f"k = {k} columns are fewer than the {p} generators of the assumed set"
            )
        lead = p if last else 0  # columns of A T + B M that must vanish (or stay in beta W)
        rows = lp.equal(np.zeros((n, k)))
        lp.add(rows, A, T)
        lp.add(rows, B, M)
        lp.add(rows[:, lead:], None, T_next[:, : k - lead], -1.0)
        c = D.center.copy()
        for kind, j, C in net.couplings(i, t):
            c = c + C @ self.w.base[kind, j, t].center
        row = lp.equal(-c[:, None])
        lp.add(row, A, self.x[t])
        lp.add(row, B, self.u[t])
        lp.add(row, None, x_next, -1.0)
        E = None
        if last and self.beta > 0:
            E = lp.variables((n, p))
            lp.add(rows[:, :lead], None, E, -1.0)
        G = T_next[:, T_next.shape[1] - p :]
        if self.assumed == "box":
            half = _abs_sum(D.generators) * (1 + MARGIN) + self.room
            eq = lp.equal(np.diag(half))
            lp.add(eq, None, G)
            diag = np.arange(n)
            if self.extra is not None:
                lp.entries("eq", eq[diag, diag], self.extra, -1.0)
            lim = None
            if E is not None:
                lim = lp.at_most(self.beta * half)
                lp.abs_rows(lim, E)
                if self.extra is not None:
                    lp.entries("ub", lim, self.extra, -self.beta)
            for kind, j, C in net.couplings(i, t):
                S = np.abs(C @ self.w.base[kind, j, t].generators)
                idx = self.w.index[kind, j, t]
                lp.entries("eq_w", eq[diag, diag][:, None], idx[None, :], -S)
                if lim is not None:
                    lp.entries("ub_w", lim[:, None], idx[None, :], -self.beta * S)
            return
        own = _own_generators(D, self.room)
        at = 0
        Gamma = None if E is None else lp.variables((p, p))
        lim = (
            None
            if E is None
            else lp.at_most(np.r_[np.zeros(p - own.shape[1]), np.full(own.shape[1], self.beta)])
        )
        if E is not None:
            lp.abs_rows(lim, Gamma)
            eqE = lp.equal(np.zeros((n, p)))
            lp.add(eqE, None, E)
        for kind, j, C in net.couplings(i, t):
            S = C @ self.w.base[kind, j, t].generators
            q = S.shape[1]
            idx = self.w.index[kind, j, t]
            eq = lp.equal(np.zeros((n, q)))
            lp.add(eq, None, G[:, at : at + q])
            lp.entries("eq_w", eq, idx[None, :], -S)
            if E is not None:
                lp.add(eqE, S, Gamma[at : at + q], -1.0)
                lp.entries("ub_w", lim[at : at + q], idx, -self.beta)
            at += q
        eq = lp.equal(own)
        lp.add(eq, None, G[:, at:])
        if E is not None:
            lp.add(eqE, own, Gamma[at:], -1.0)

    def _inside(self, T, x, kind, t, s, slack):
        """:math:`\\langle \\bar x, s T \\rangle \\subseteq \\langle c, C \\mathrm{Diag}(\\alpha)
        \\rangle` (+ a cube of half width d when ``slack``): Lemma 2 and eqs. (37d), (37e) of the
        source."""
        lp = self.lp
        base = self.w.base[kind, self.i, t]
        C, c = base.generators, base.center[:, None]
        idx = self.w.index.get((kind, self.i, t))
        n, p = C.shape
        V = lp.variables((n, T.shape[1] + 1))  # [s T, x - c]
        eq = lp.equal(np.hstack([np.zeros(T.shape), c]))
        lp.add(eq[:, :-1], None, T, s)
        lp.add(eq[:, -1:], None, x)
        lp.add(eq, None, V, -1.0)
        d = None
        if slack:
            d = lp.variables((), lower=0.0)
            lp.cost(d, 1.0)
            self.d.append(d)
        if n == p and np.count_nonzero(C - np.diag(np.diagonal(C))) == 0 and np.all(np.diagonal(C)):
            # a box: the row sums of [s T, x - c] against its half widths, exact
            half = np.abs(np.diagonal(C))
            lim = lp.at_most(np.full(n, -MARGIN) * half + (half if idx is None else 0.0))
            lp.abs_rows(lim, V)
            if idx is not None:
                lp.entries("ub_w", lim, idx, -half)
            if d is not None:
                lp.entries("ub", lim, np.full(n, int(d)), -1.0)
            return
        Gamma = lp.variables((p, T.shape[1] + 1))
        eq = lp.equal(np.zeros(V.shape))
        lp.add(eq, None, V)
        lp.add(eq, C, Gamma, -1.0)
        lim = lp.at_most(np.full(p, (1.0 if idx is None else 0.0) - MARGIN))
        lp.abs_rows(lim, Gamma)
        if idx is not None:
            lp.entries("ub_w", lim, idx, -1.0)
        if d is not None:
            # a weight below the margin must cost something and not make the program infeasible
            e = lp.variables((p,), lower=0.0)
            lp.entries("ub", lp.at_most(np.full(p, MARGIN)), e, 1.0)
            lp.entries("ub", lim, e, -1.0)
            lp.cost(e, np.max(np.abs(C), axis=0))
            R = lp.variables(V.shape)
            lp.add(eq, None, R, -1.0)
            lim = lp.at_most(np.zeros(n))
            lp.abs_rows(lim, R)
            lp.entries("ub", lim, np.full(n, int(d)), -1.0)

    def prefer(self, size):
        """The objective among admissible sets: the least sum of half widths, or (``"large"``,
        ddma's choice) the largest extra disturbance, relative to the state set. The sets contain
        all that a part may receive, so they grow with it."""
        lp = self.lp
        if size == "large":
            lp.cost(self.extra, -1.0 / np.maximum(self.net.get(self.i, "X", 0).radius(), 1e-12))
            return
        for T in self.T:
            b = lp.variables((self.n,), 0.0)
            lim = lp.at_most(np.zeros(self.n))
            lp.abs_rows(lim, T)
            lp.entries("ub", lim, b, -1.0)
            lp.cost(b, 1.0)

    def tubes(self, sol):
        s = 1.0 / (1.0 - self.beta)
        val = sol.value
        return (
            tuple(Zonotope(val(x)[:, 0], s * val(T)) for x, T in zip(self.x, self.T)),
            tuple(Zonotope(val(u)[:, 0], s * val(M)) for u, M in zip(self.u, self.M)),
        )


def _own_generators(D: Zonotope, room) -> np.ndarray:
    """The generators of the own disturbance in the assumed set, with some room: scaled up when they
    span the state space, else with a small box added."""
    G, n = D.generators, D.dim
    if G.shape[1] >= n and np.linalg.cond(G @ G.T) < 1e8:
        return G * (1 + MARGIN)
    return np.hstack([G, np.diag(room)])


@dataclass(frozen=True, eq=False)
class PartContract:
    """The contract found for one part, with the sets that prove it. Each field is a tuple over
    time: one entry for unlimited time, one per instant over a horizon.

    - ``states`` :math:`\\mathcal X_i`, ``inputs`` :math:`\\mathcal U_i`: what the part guarantees;
    - ``assumed``: a set around everything it may receive, as a zonotope in state units: the box
      around :math:`W_i` (or :math:`W_i` itself), enlarged by :math:`1 / (1 - \\beta)` for
      :math:`\\beta > 0`, since it also has to hold the remainder :math:`E`;
    - ``viable`` :math:`\\Omega_i`, ``actions`` :math:`\\Theta_i`: the sets its controller keeps.
      They share their factors: :math:`x = \\bar x + T \\zeta`, :math:`u = \\bar u + M \\zeta` with
      :math:`\\|\\zeta\\|_\\infty \\le 1`.
    """

    states: tuple
    inputs: tuple
    assumed: tuple
    viable: tuple
    actions: tuple

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "part_contract",
            **{
                k: [z.to_dict() for z in getattr(self, k)]
                for k in ("states", "inputs", "assumed", "viable", "actions")
            },
        }


@dataclass(frozen=True, eq=False)
class ContractSearchResult:
    """What :func:`find_contracts` returns.

    - ``found``: contracts were found **and proven** (:func:`verify_contracts`);
    - ``contracts``: one :class:`PartContract` per part (empty when nothing was found);
    - ``weights``: the vector :math:`\\alpha`, part by part, states then inputs, time by time;
    - ``potential``: :math:`V(\\alpha)` before each descent step (empty for ``"single"``);
    - ``path``: the weights before each descent step, when asked for;
    - ``k``, ``beta``, ``assumed``: the settings that succeeded (or the last ones tried);
    - ``guarantee``: safety from every state of the sets :math:`\\Omega_i` (at time 0), or None;
    - ``failures``: why the proof failed, when a candidate was found but not proven.
    """

    network: LinearNetwork
    found: bool
    contracts: tuple
    weights: np.ndarray
    potential: tuple
    path: tuple
    k: int
    beta: float
    assumed: str
    guarantee: Any = None
    failures: tuple = ()

    @property
    def iterations(self) -> int:
        """Number of evaluations of the potential."""
        return len(self.potential)

    def __bool__(self) -> bool:
        return self.found

    def factors(self, i: int, x, t: int = 0) -> np.ndarray | None:
        """Factors :math:`\\zeta` in the unit box with :math:`x_i = \\bar x + T \\zeta`; None when
        :math:`x_i` is not in :math:`\\Omega_i(t)` (up to about 1e-7 of its largest radius). In
        the plane they have the least maximum norm, from the vertices of the set. Otherwise they
        are the least-squares solution when that fits, else one of least maximum norm (a linear
        program)."""
        z, has = self._factors(i, np.asarray(x, float).reshape(1, -1), t)
        return z[0] if has[0] else None

    def _factors(self, i, X, t):
        """:meth:`factors` for all rows of ``X``: ``(factors, has)``."""
        from scipy.optimize import linprog

        Z = self.contracts[i].viable[0 if self.network.horizon is None else t]
        n, p = Z.dim, Z.n_generators
        if X.shape[1] != n:
            raise ValueError(f"part {i} has {n} states, got {X.shape[1]} values")
        Y = X - Z.center
        out, has = np.zeros((len(Y), p)), np.all(np.abs(Y) <= 1e-12, axis=1)
        scale = float(np.max(Z.radius(), initial=0.0))
        if p == 0 or scale == 0.0:
            return out, has
        T = Z.generators / scale
        rest = ~has & np.all(np.abs(Y) <= Z.radius() * (1 + 1e-7) + 1e-12, axis=1)
        if n == 2:
            z, size = _planar_factors(T, Y / scale)
            ok = ~has & (size <= 1.0 + 1e-9)
            out[ok], has = z[ok], has | ok
            rest &= np.isinf(size)
        else:  # least squares first: a linear program per row is slow
            z = Y / scale @ np.linalg.pinv(T).T
            exact = np.all(np.abs(z @ T.T - Y / scale) <= 1e-12, axis=1)
            size = np.max(np.abs(z), axis=1)
            ok = ~has & exact & (size <= 1.0 + 1e-9)
            out[ok], has = np.clip(z[ok], -1.0, 1.0), has | ok
            rest &= ~ok
            if p == n and np.linalg.cond(T) < 1e8:  # the solution is unique
                rest &= ~exact
        one = np.ones((p, 1))
        for j in np.flatnonzero(rest):
            r = linprog(
                np.r_[np.zeros(p), 1.0],
                np.block([[np.eye(p), -one], [-np.eye(p), -one]]),
                np.zeros(2 * p),
                np.hstack([T, np.zeros((n, 1))]),
                Y[j] / scale,
                [(None, None)] * p + [(0, None)],
                method="highs",
            )
            if r.status == 0 and r.x[-1] <= 1 + 1e-7:
                out[j], has[j] = np.clip(r.x[:p], -1.0, 1.0), True
        return out, has

    def local_input(self, i: int, x, t: int = 0) -> np.ndarray | None:
        """The input of part ``i`` in its own state ``x``: :math:`\\bar u + M \\zeta(x)`."""
        z = self.factors(i, x, t)
        if z is None:
            return None
        A = self.contracts[i].actions[0 if self.network.horizon is None else t]
        return A.center + A.generators @ z

    def safe_input(self, x, t: int = 0) -> np.ndarray | None:
        """The input of the network for its state, or None outside the sets."""
        u, has = self.safe_inputs(np.asarray(x, float).reshape(1, -1), t)
        return u[0] if has[0] else None

    def safe_inputs(self, x, t: int = 0):
        """``(u, has)``: :meth:`safe_input` for every row of ``x``; ``has`` is False (and the row of
        ``u`` zero) outside the sets (up to the tolerance of :meth:`contains`)."""
        X = self._rows(x)
        net = self.network
        has, out = np.ones(len(X), bool), np.zeros((len(X), sum(net.n_u)))
        for i, (states, inputs, c) in enumerate(
            zip(net.state_index, net.input_index, self.contracts)
        ):
            A = c.actions[0 if net.horizon is None else t]
            z, inside = self._factors(i, X[:, states], t)
            out[:, inputs] = A.center + z @ A.generators.T
            has &= inside
        return np.where(has[:, None], out, 0.0), has

    def contains(self, x, t: int = 0):
        """Whether each row of ``x`` (states of the network) lies in :math:`\\Omega_1 \\times \\dots
        \\times \\Omega_N` at time ``t``, up to about 1e-7 of the largest radius. The guarantee
        covers the points inside only."""
        X = self._rows(x)
        out = np.ones(X.shape[0], bool)
        for i, states in enumerate(self.network.state_index):
            out &= self._factors(i, X[:, states], t)[1]
        return bool(out[0]) if np.ndim(x) == 1 else out

    def _rows(self, x):
        """States of the network as rows, their number of entries checked."""
        self._needs_contracts()
        X = np.atleast_2d(np.asarray(x, float))
        if X.shape[1] != sum(self.network.n_x):
            raise ValueError(f"states have {sum(self.network.n_x)} entries, got {X.shape[1]}")
        return X

    def _needs_contracts(self):
        if not self.contracts:
            raise ValueError("no contracts were found")


def _planar_factors(T, Y):
    """``(factors, size)`` for the rows ``y`` of ``Y``: a solution of ``y = T zeta`` of least
    maximum norm, for ``T`` with two rows, and that norm (factors above 1 are cut to 1).

    The vertices of :math:`\\langle 0, T \\rangle`, in order of angle, are the sums of the
    generators with signs that change one at a time (the generators sorted by angle). A point
    :math:`y = a v + b v'` between neighbouring vertices with signs :math:`s, s'` has the factors
    :math:`a s + b s'`, of norm at most :math:`a + b`, which is the factor by which the set must be
    scaled to reach :math:`y`. Rows for which the arithmetic is not accurate to 1e-12 get the size
    ``inf``."""
    p = T.shape[1]
    out, size = np.zeros((len(Y), p)), np.full(len(Y), np.inf)
    up = np.where((T[1] < 0) | ((T[1] == 0) & (T[0] < 0)), -1.0, 1.0)
    order = np.argsort(np.arctan2(T[1] * up, T[0] * up))
    signs = np.tile(up, (p + 1, 1))
    for q, j in enumerate(order):
        signs[q + 1 :, j] *= -1
    signs = np.vstack([signs, -signs[1:]])  # once around; the last row repeats the first
    V = signs @ T.T
    turn = np.cross(np.c_[V[:-1], np.zeros(2 * p)], np.c_[V[1:], np.zeros(2 * p)])[:, 2]
    if np.any(turn < -1e-14) or not np.any(turn > 1e-12):
        return out, size
    for q in np.flatnonzero(turn > 1e-12):
        v, w = V[q], V[q + 1]
        a = (Y[:, 0] * w[1] - Y[:, 1] * w[0]) / turn[q]
        b = (v[0] * Y[:, 1] - v[1] * Y[:, 0]) / turn[q]
        here = (a >= 0) & (b >= 0) & np.isinf(size)
        z = a[here, None] * signs[q] + b[here, None] * signs[q + 1]
        good = np.all(np.abs(z @ T.T - Y[here]) <= 1e-12 * (1 + a[here] + b[here])[:, None], axis=1)
        rows = np.flatnonzero(here)[good]
        out[rows], size[rows] = np.clip(z[good], -1.0, 1.0), (a + b)[rows]
    return out, size


def _program(weights, i, k, beta, assumed, slack, extra=False):
    return _PartProgram(_Program(), weights, i, k, beta, assumed, slack, extra)


def _check_settings(network, assumed, beta):
    if assumed not in ASSUMED:
        raise ValueError(f"assumed must be one of {ASSUMED}, got {assumed!r}")
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must lie in [0, 1)")
    if beta > 0 and network.horizon is not None:
        raise ValueError("beta is for unlimited time only")


def evaluate_potential(
    network,
    alpha,
    *,
    k: int | None = None,
    beta: float = 0.0,
    assumed: str = "box",
    base_states=None,
    base_inputs=None,
):
    """``(values, gradients)``: the potential :math:`V_i(\\alpha)` of every part and its gradient,
    one row per part (eqs. (31), (37) of the source; the gradient from the dual solution, Sec. 6.2).
    A part without any solution has the value ``inf`` and a gradient of NaN. The potential includes
    the last instant of a horizon, as in the longer version, and a relative room
    of 1e-6 in every inclusion. ``network``: as in :func:`find_contracts`."""
    network = _as_linear(network)
    _check_settings(network, assumed, beta)
    w = _Weights(network, base_states, base_inputs)
    alpha = np.asarray(alpha, float).reshape(-1)
    if alpha.size != w.size or not np.all(np.isfinite(alpha)) or np.any(alpha < 0):
        raise ValueError(f"alpha must have {w.size} finite entries, none negative")
    k = _default_k(network, w, assumed) if k is None else int(k)
    if k < _least_k(network, w, assumed):
        raise ValueError(f"needs k >= {_least_k(network, w, assumed)}")
    progs = [_program(w, i, k, beta, assumed, True) for i in range(len(network))]
    V, G = np.full(len(progs), np.inf), np.full((len(progs), w.size), np.nan)
    for i, r in enumerate(_potential(progs, alpha)):
        if r is not None:
            V[i], G[i] = r[0], 0.0
            G[i, r[1]] = r[2]
    return V, G


def _potential(progs, alpha):
    """``(value, columns, gradient)`` of every part (None for a part without a solution)."""
    out = []
    for p in progs:
        s = p.lp.solve(alpha)
        out.append(None if s is None else (s.cost, s.cols, s.gradient))
    return out


def _least_k(net, w, assumed) -> int:
    """The most generators of an assumed set: fewer columns are impossible for unlimited time."""
    if net.horizon is not None:
        return 1
    if assumed == "box":
        return max(net.n_x)
    most = 0
    for i in range(len(net)):
        p = _own_generators(net.get(i, "D"), np.ones(net.n_x[i])).shape[1]
        most = max(most, p + sum(w.base[q, j, 0].n_generators for q, j, _ in net.couplings(i)))
    return most


def _default_k(net, w, assumed) -> int:
    """Three times the least number (unlimited time), or the largest state dimension (horizon)."""
    return max(net.n_x) if net.horizon is not None else 3 * _least_k(net, w, assumed)


def find_contracts(
    network,
    method: str = "compositional",
    *,
    k: int | None = None,
    k_max: int | None = None,
    beta: float = 0.0,
    assumed: str = "box",
    base_states=None,
    base_inputs=None,
    alpha0=None,
    size: str = "small",
    weight_cost=None,
    max_iterations: int = 500,
    patience: int = 50,
    tolerance: float = 1e-7,
    keep_path: bool = False,
) -> ContractSearchResult:
    """Search for contracts that fit together, sets that satisfy them and one controller per part.

    Parameters
    ----------
    network : a :class:`~ddma.core.Network` of :class:`~ddma.core.LinearSystem` parts, a sequence
        of :math:`h + 1` of them for a network that changes over :math:`h` steps, or the
        :class:`LinearNetwork` read from either.
    method : ``"single"`` (one program for all parts) or ``"compositional"`` (descent on the
        potential, one program per part and step).
    k, k_max : number of generators of the sets :math:`\\Omega_i` (at time 0 over a horizon).
        Without success it is raised by one, up to ``k_max``. For unlimited time it starts
        at least at the most generators of an assumed set. Default for ``k``: three times the
        most generators of an assumed set for unlimited time, the largest state dimension over a
        horizon; for ``k_max``: ``k`` when ``k`` is given, else twice the default.
    beta : :math:`\\beta \\in [0, 1)` of Thm. 2 (unlimited time only). With 0 the controller must
        bring the effect of a disturbance to zero in finitely many steps (Remark 2), which is
        impossible when, for example, a state decays by itself and no input reaches it: take
        :math:`\\beta > 0` then.
    assumed : ``"box"``: :math:`W_i(\\alpha)` is replaced by its smallest box, as in the source's
        compositional method; ``"full"``: all generators are kept, as in its single program. Both
        give a linear program (R-0167, item 4).
    base_states, base_inputs : one base set per part (or None), a list over time if it changes;
        default the sets :math:`X_i`, :math:`U_i` themselves.
    alpha0 : first weights of the descent (default: half of the largest admissible ones).
    size : ``"small"`` (the source's aim) or ``"large"`` sets :math:`\\Omega_i`. For large sets
        (ddma's choice, ``assumed="box"`` only) each part is asked to tolerate the largest possible
        extra disturbance.
    weight_cost : cost per weight in the single program (default: 1 for state weights, 0 for inputs,
        as in the source, with ``size="small"``).
    max_iterations, patience, tolerance : the descent stops at :math:`V \\le` ``tolerance``. For one
        value of ``k`` it gives up after ``max_iterations`` steps, or ``patience`` steps in which
        the best value fell by less than a thousandth. The step is :math:`1.8 (V + \\varepsilon) g /
        \\|g\\|^2` (Polyak's rule for the known minimum 0, whose factor may lie between 0 and 2; the
        source gives no rule), followed by cutting the weights to their bounds.
    keep_path : keep the weights of every step.
    """
    network = _as_linear(network)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if size not in SIZES:
        raise ValueError(f"size must be one of {SIZES}, got {size!r}")
    if size == "large" and assumed != "box":
        raise ValueError('size="large" needs assumed="box"')
    _check_settings(network, assumed, beta)
    w = _Weights(network, base_states, base_inputs)
    if k_max is None and k is None:
        k_max = 2 * _default_k(network, w, assumed)
    k = _default_k(network, w, assumed) if k is None else int(k)
    k_max = k if k_max is None else int(k_max)
    if not 1 <= k <= k_max:
        raise ValueError("needs 1 <= k <= k_max")
    least = _least_k(network, w, assumed)
    if k_max < least:
        raise ValueError(f"needs k >= {least}, the most generators of an assumed set")
    k = max(k, least)
    alpha = 0.5 * w.upper if alpha0 is None else np.asarray(alpha0, float).reshape(-1)
    if alpha.size != w.size or not np.all(np.isfinite(alpha)):
        raise ValueError(f"alpha0 must have {w.size} finite entries, got {alpha.size}")
    alpha = np.clip(alpha, 0.0, w.upper)
    history, path, failures = [], [] if keep_path else None, ()
    for kk in range(k, k_max + 1):
        if method == "single":
            tubes, alpha_new = _single(w, kk, beta, assumed, size, weight_cost)
            if tubes is not None:
                alpha = alpha_new
        else:
            tubes, alpha = _descend(
                w,
                kk,
                beta,
                assumed,
                size,
                alpha,
                max_iterations,
                patience,
                tolerance,
                history,
                path,
            )
        if tubes is not None:
            contracts = _contracts(w, alpha, tubes, assumed)
            guarantee, failures = verify_contracts(network, contracts)
            if guarantee is not None:
                break
            tubes = None
    ok = tubes is not None
    return ContractSearchResult(
        network,
        ok,
        contracts if ok else (),
        alpha,
        tuple(history),
        tuple(path or ()),
        kk,
        float(beta),
        assumed,
        guarantee if ok else None,
        () if ok else tuple(failures),
    )


def _single(w, k, beta, assumed, size, weight_cost):
    """The single program of Sec. 6.1 (unknown weights)."""
    net, lp = w.net, _Program()
    large = size == "large"
    progs = [_PartProgram(lp, w, i, k, beta, assumed, False, large) for i in range(len(net))]
    if size == "large":
        for p in progs:
            p.prefer("large")
    if weight_cost is None:
        cost = np.zeros(w.size)
        if size == "small":
            for (kind, _, _), idx in w.index.items():
                cost[idx] = 1.0 if kind == "x" else 0.0
    else:
        if np.size(weight_cost) not in (1, w.size):
            raise ValueError(f"weight_cost must be a number or have {w.size} entries")
        cost = np.broadcast_to(np.asarray(weight_cost, float), (w.size,)).copy()
    sol = lp.solve(free=(np.zeros(w.size), w.upper), weight_cost=cost)
    if sol is None:
        return None, None
    return [p.tubes(sol) for p in progs], np.clip(_spread(sol, w), 0.0, w.upper)


def _spread(sol, w):
    """All weights; one that occurs in no constraint is zero."""
    alpha = np.zeros(w.size)
    alpha[sol.cols] = sol.weights
    return alpha


def _descend(w, k, beta, assumed, size, alpha, max_iterations, patience, tolerance, history, path):
    """Projected descent on the potential (Sec. 6.2)."""
    net = w.net
    progs = [_program(w, i, k, beta, assumed, True) for i in range(len(net))]
    room = 1e-3 * len(net) * MARGIN
    best, best_alpha, since = np.inf, alpha, 0
    for _ in range(max_iterations):
        parts = _potential(progs, alpha)
        total = np.inf if any(r is None for r in parts) else float(sum(r[0] for r in parts))
        history.append(total)
        if path is not None:
            path.append(alpha.copy())
        if not np.isfinite(total):
            return None, best_alpha
        since = 0 if total < best * (1 - 1e-3) else since + 1
        if total < best:
            best, best_alpha = total, alpha
        if since > patience:
            return None, best_alpha
        if total <= tolerance:
            tubes = []
            for i in range(len(net)):
                p = _program(w, i, k, beta, assumed, False, size == "large")
                p.prefer(size)
                sol = p.lp.solve(alpha)
                if sol is None:
                    break
                tubes.append(p.tubes(sol))
            else:
                return tubes, alpha
        g = np.zeros(w.size)
        for _, cols, grad in parts:
            np.add.at(g, cols, grad)
        # what the bounds would cut off again does not count as descent
        g = np.where((alpha <= 0) & (g > 0) | (alpha >= w.upper) & (g < 0), 0.0, g)
        norm = float(g @ g)
        if norm <= 1e-24:
            return None, best_alpha
        alpha = np.clip(
            alpha - RELAXATION * (total + max(room, 1e-3 * total)) / norm * g, 0.0, w.upper
        )
    return None, best_alpha


# ------------------------------------------------------------------------- the proof


def _received(net, contracts, i, t):
    """Centre and generator blocks of :math:`W_i`, from the guarantees of the others."""
    D = net.get(i, "D", t)
    centre, blocks = [(1, D.center[:, None], None)], []
    for kind, j, C in net.couplings(i, t):
        Z = (contracts[j].states if kind == "x" else contracts[j].inputs)[t]
        centre.append((1, C, Z.center[:, None]))
        blocks.append((C, Z.generators))
    return centre, blocks, D.generators


def _contracts(w, alpha, tubes, assumed):
    net, out = w.net, []
    times = range(net.steps)
    X = [
        tuple(
            w.guarantee(alpha, "x", i, t)
            for t in range(1 if net.horizon is None else net.horizon + 1)
        )
        for i in range(len(net))
    ]
    U = [tuple(w.guarantee(alpha, "u", i, t) for t in times) for i in range(len(net))]
    for i, (viable, actions) in enumerate(tubes):
        W = []
        for t in times:
            T_next = viable[0 if net.horizon is None else t + 1].generators
            c = net.get(i, "D", t).center.copy()
            p = net.n_x[i]
            if assumed == "full":
                p = _own_generators(net.get(i, "D", t), np.ones(net.n_x[i])).shape[1]
            for kind, j, C in net.couplings(i, t):
                Z = (X if kind == "x" else U)[j][t]
                c = c + C @ Z.center
                p += Z.n_generators if assumed == "full" else 0
            W.append(Zonotope(c, T_next[:, T_next.shape[1] - p :]))
        out.append(PartContract(X[i], U[i], tuple(W), viable, actions))
    return tuple(out)


def _inside_error(inner: Zonotope, outer: Zonotope) -> str | None:
    """None when ``inner`` is proven to lie in ``outer``, else what went wrong."""
    shift = inner.center - outer.center
    err = _residual(
        [(1, inner.center, None), (-1, outer.center, None), (-1, shift, None)], shift.shape
    )
    G1 = np.column_stack([inner.generators, shift, np.diag(err)])
    G2 = outer.generators
    if inner.dim == 0:
        return None
    if np.array_equal(inner.center, outer.center) and np.array_equal(inner.generators, G2):
        return None
    if G2.shape == (inner.dim, inner.dim) and not np.any(G2 - np.diag(np.diagonal(G2))):
        # a box: exact comparison (not "<=" also catches overflow, inf - inf)
        bad = ~(_abs_sum(G1) <= np.abs(np.diagonal(G2)))
        return None if not bad.any() else f"coordinate {int(np.argmax(bad))} sticks out"
    used = np.flatnonzero(np.any(G2 != 0, axis=0))
    G2 = G2[:, used]
    if len(used) < inner.dim:
        return "the outer set has no interior"
    # the columns that agree up to a factor of at most 1 are their own witness
    if inner.generators.shape == outer.generators.shape and not np.any(shift):
        norm = np.einsum("ij,ij->j", outer.generators, outer.generators)
        ratio = np.divide(
            np.einsum("ij,ij->j", inner.generators, outer.generators),
            norm,
            out=np.zeros_like(norm),
            where=norm > 0,
        )
        same = outer.generators * ratio
        if np.allclose(same, inner.generators, rtol=1e-12, atol=0.0):
            extra = np.zeros((len(used), 1 + inner.dim))
            a = _inclusion_weights(G1, G2, np.hstack([np.diag(ratio)[used], extra]))
            if np.all(a <= 1.0):
                return None
    G = _witness(G1, G2)
    if G is None:
        return "no witness found"
    a = _inclusion_weights(G1, G2, G)
    return None if np.all(a <= 1.0) else f"needs the generators scaled by {float(a.max()):.9g}"


def verify_contracts(network, contracts) -> tuple:
    """``(guarantee, failures)``: prove from the stored numbers alone that the contracts are
    satisfied and fit together. The guarantee is None unless everything is proven.

    For every part and instant (R-0167, items 1 and 2):

    1. :math:`\\mathcal X_i \\subseteq X_i`, :math:`\\mathcal U_i \\subseteq U_i`, :math:`\\Omega_i
       \\subseteq \\mathcal X_i`, :math:`\\Theta_i \\subseteq \\mathcal U_i`;
    2. with :math:`p` the number of generators of the assumed set :math:`\\langle c, G \\rangle` and
       :math:`G` the last :math:`p` columns of :math:`T^+`: the columns of :math:`A T + B M` equal
       the other columns of :math:`T^+`, up to an error with row sums :math:`r` and, for unlimited
       time, up to :math:`p` first columns :math:`E`; and
       :math:`\\langle 0, [E, \\mathrm{Diag}(r)] \\rangle \\oplus \\bigoplus_{j \\ne i} (A_{ij}
       \\mathcal X_j \\oplus B_{ij} \\mathcal U_j) \\oplus D_i \\subseteq \\langle c, G \\rangle`,
       where the error of the centres is counted in :math:`r`.

    Rounding errors are bounded and counted. The statement is about the network with the stored
    matrices and sets and exact arithmetic in the controller. The centre of the assumed set is not
    used: the centre of what a part receives is computed again from the contracts of the others.
    ``network``: as in :func:`find_contracts`."""
    network = _as_linear(network)
    contracts = tuple(contracts)
    if len(contracts) != len(network):
        raise ValueError("give one contract per part")
    bad = []
    unlimited = network.horizon is None

    def need(i, t, what, inner, outer):
        why = _inside_error(inner, outer)
        if why is not None:
            bad.append(f"part {i}, time {t}: {what} not proven ({why})")

    for i, c in enumerate(contracts):
        for t, (Z, S) in enumerate(zip(c.viable, c.states, strict=True)):
            need(i, t, "viable set in the guaranteed set", Z, S)
            need(i, t, "guaranteed set in the state set", S, network.get(i, "X", t))
        for t, (Z, S) in enumerate(zip(c.actions, c.inputs, strict=True)):
            need(i, t, "inputs in the guaranteed inputs", Z, S)
            need(i, t, "guaranteed inputs in the input set", S, network.get(i, "U", t))
        for t in range(network.steps):
            why = _step_error(network, contracts, i, t, unlimited)
            if why is not None:
                bad.append(f"part {i}, time {t}: the step is not proven ({why})")
    if bad:
        return None, tuple(bad)
    where = "Thm. 2, Sec. 5" if unlimited else "Thm. 1, Sec. 5"
    return (
        Guarantee(
            SpecificationSatisfied("safety"),
            assumptions=(
                Assumption(
                    "linear_network",
                    "the network has the stored matrices, and d_i stays in D_i",
                    source=Citation(SOURCE, "eq. (6)"),
                ),
                Assumption(
                    "exact_controller",
                    "u_i = ubar_i + M_i zeta with x_i = xbar_i + T_i zeta, |zeta| <= 1, is applied "
                    "without rounding",
                    source=Citation(SOURCE, "eqs. (12), (16)"),
                ),
            ),
            sources=(
                Citation(SOURCE, where),
                Citation(LONG, "Thms. 1, 2 (corrected centre and controller)"),
            ),
            results=("R-0167",),
            note="from every state of the product of the viable sets"
            + ("" if unlimited else f" at time 0, for {network.horizon} steps"),
        ),
        (),
    )


def _step_error(net, contracts, i, t, unlimited) -> str | None:
    c = contracts[i]
    n = net.n_x[i]
    A, B = net.get(i, "A", t), net.get(i, "B", t)
    now, act = c.viable[t], c.actions[t]
    nxt = c.viable[0 if unlimited else t + 1]
    if now.n_generators != act.n_generators:
        return "states and inputs have different factors"
    T, M, T_next = now.generators, act.generators, nxt.generators
    W = c.assumed[t]
    p, k = W.n_generators, T.shape[1]
    lead = k + p - T_next.shape[1]
    if p < n:
        return "the assumed set has fewer generators than states"
    if not 0 <= lead <= k:
        return "the numbers of generators do not fit"
    if not np.array_equal(T_next[:, T_next.shape[1] - p :], W.generators):
        return "the assumed set is not part of the next set"
    E = A @ T[:, :lead] + B @ M[:, :lead]
    R = _residual([(1, A, T[:, :lead]), (1, B, M[:, :lead]), (-1, E, None)], E.shape)
    S = _residual(
        [(1, A, T[:, lead:]), (1, B, M[:, lead:]), (-1, T_next[:, : k - lead], None)], (n, k - lead)
    )
    centre, blocks, own = _received(net, contracts, i, t)
    m = _residual(
        [
            (1, A, now.center[:, None]),
            (1, B, act.center[:, None]),
            *centre,
            (-1, nxt.center[:, None], None),
        ],
        (n, 1),
    )
    gens = [E, own]
    errs = [R, S, m]
    for C, G in blocks:
        CG = C @ G
        gens.append(CG)
        errs.append(_residual([(1, C, G), (-1, CG, None)], CG.shape))
    r = _abs_sum(*errs)
    G = W.generators
    if G.shape == (n, n) and not np.any(G - np.diag(np.diagonal(G))):
        total = _up(_abs_sum(*gens) + r, 2)
        over = ~(total <= np.abs(np.diagonal(G)))
        return None if not over.any() else f"coordinate {int(np.argmax(over))} of what it receives"
    # the assumed set lists the blocks in the order of the couplings, then the own disturbance,
    # and only the own part has room: correct the errors with it
    inner = np.hstack([E, *gens[2:], own, np.diag(r)])
    q_own = p - sum(b.shape[1] for b in gens[2:])
    if q_own >= own.shape[1] and _own_spans(G, q_own, n):
        P = np.zeros((p, n))
        P[p - q_own :] = np.linalg.pinv(G[:, p - q_own :])
        wit = np.zeros((p, inner.shape[1]))
        if np.any(E):
            g = _witness(E, G)
            if g is None:
                return "no witness for the remainder"
            wit[:, :lead] = g
        cols = np.arange(p - q_own + own.shape[1])
        for j in cols:
            a, b = G[:, j], inner[:, lead + j]
            aa = float(a @ a)
            wit[j, lead + j] = min(float(a @ b) / aa, 1.0) if aa > 0 else 0.0
        a = _inclusion_weights(inner, G, wit, P)
        if np.all(a <= 1.0):
            return None
    g = _witness(inner, G)
    if g is None:
        return "no witness found"
    a = _inclusion_weights(inner, G, g)
    return None if np.all(a <= 1.0) else f"needs the assumed set scaled by {float(a.max()):.9g}"


def _own_spans(G, q, n) -> bool:
    """Whether the last ``q`` columns span the space."""
    return q >= n and np.linalg.matrix_rank(G[:, G.shape[1] - q :]) == n
