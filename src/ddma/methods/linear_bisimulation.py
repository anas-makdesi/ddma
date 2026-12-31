"""Finite bisimulation quotients of controllable discrete-time linear systems and their
temporal-logic control (Tabuada and Pappas 2006).

Sources: `tabuada2006linear` (IEEE TAC 51(12), 2006; author's copy read through a text
extraction on 2026-12-21: Secs. II-V, Defs. 2.7, 4.1, 5.1-5.2, Thm. 2.8, Alg. 2.10, Cor. 2.12,
Props. 4.2-4.3, Thm. 5.3, Examples 2.13, 2.14, 3.7, 4.4, 5.4) and its textbook version
`tabuada2009verification`, Sec. 8.3 (Def. 8.8, Thm. 8.10 with its proof, Alg. 8.1, the
construction (8.13)-(8.18), Examples 8.9, 8.11-8.13), read in full on 2026-12-21. Theory
register: R-0085.

**System.** :math:`x(t+1) = A x(t) + B u(t)` with :math:`x \\in \\mathbb{R}^n`, inputs :math:`u
\\in \\mathbb{R}^m` **unconstrained**, and :math:`B` of full column rank (the paper's assumption
A.II).

**Adapted coordinates** (book Def. 8.8; the paper's flat outputs). Vectors :math:`\\upsilon_1,
\\dots, \\upsilon_m` (the rows of the paper's observation map :math:`\\Upsilon`; the book writes
:math:`c_r`) with numbers :math:`\\nu_1, \\dots, \\nu_m \\ge 1` such that
:math:`\\upsilon_r^\\top A^l B = 0` for :math:`l < \\nu_r - 1` and the decoupling matrix
:math:`D_\\Upsilon` with rows :math:`\\upsilon_r^\\top A^{\\nu_r - 1} B` is invertible. ddma
checks this form for all columns of :math:`B` at once, which is what the proof of Thm. 8.10 uses
((8.10)); the printed Def. 8.8 asks condition 1 only for the column :math:`b_r` and writes
condition 2 with :math:`A^{\\nu_r}` (see the method page, Known issues). The *flat coordinates*
(the paper's flat outputs and their shifts) are :math:`\\chi_{r,l} = \\upsilon_r^\\top A^l x`,
:math:`l = 0, \\dots, \\nu_r - 1`; in them the system is the shift :math:`\\chi_{r,l}^+ =
\\chi_{r,l+1}` (:math:`l < \\nu_r - 1`) and :math:`\\chi_{r,\\nu_r-1}^+ = (G_\\Upsilon x)_r +
(D_\\Upsilon u)_r` with :math:`G_\\Upsilon` the matrix of rows :math:`\\upsilon_r^\\top
A^{\\nu_r}`: the last coordinate of each chain is free. :func:`adapted_vectors` builds such
vectors for a controllable pair by the construction (8.13)-(8.18) (the controllability indices).

**Observations** (:class:`AdaptedSet`). Finite unions of boxes in the flat coordinates: each
condition bounds one :math:`\\chi_{r,l}` by an interval with open or closed ends (the sets
"adapted to" :math:`\\Sigma`, book Def. 8.8: conjunctions of :math:`\\pm \\upsilon_r^\\top A^l x
\\pm e \\sim 0` with :math:`\\sim \\in \\{=, >\\}`). The observation sets of a partition are
given by name; one of them may be :data:`REST`, the complement of the others.

**Quotient** (:func:`bisimulation_quotient`). Let :math:`E_r` be the finite set of all constants
:math:`e` used on chain :math:`r` (at any :math:`l`). Cutting every :math:`\\chi_{r,l}` at the
points of :math:`E_r` into open intervals and single points gives a finite grid of the flat
coordinates; its cells are the classes of the equivalence "same sign of every :math:`\\pm
\\upsilon_r^\\top A^l x \\pm e`" of the proof of Thm. 8.10, which is a bisimulation of
:math:`S_Q(\\Sigma)` with itself (book Thm. 8.10). On that grid the transitions are exact: cell
:math:`g` reaches cell :math:`g'` iff :math:`g'` agrees with :math:`g` shifted by one in every
chain (the last index of each chain is free), and then every state of :math:`g` reaches
:math:`g'`. ddma then merges cells by Alg. 2.10 / Alg. 8.1 (split a block by
:math:`\\mathrm{Pre}` of another until stable), run on the grid's finite graph, starting from
the observation partition; the stable partition is a bisimulation (book, text after Thm. 8.10)
and the coarsest one respecting the observations (R-0085, elementary step).

**Control** (:func:`synthesize`, :class:`QuotientController`; paper Secs. III-V). The abstract
system has the classes as states and as inputs: input :math:`p` at class :math:`q` is enabled
when :math:`q \\to p` and leads to :math:`p` exactly. The specification is a deterministic
automaton (:class:`ddma.core.Automaton`) over the observation names; the game is solved by
:func:`ddma.synthesis.omega.synthesize_omega`. The paper translates LTL to a Büchi automaton and
composes it with the quotient (Def. 4.1, Props. 4.2-4.3); ddma has no LTL translator in its
dependencies, so the automaton is given (deterministic, any Emerson-Lei acceptance with
positional strategies). The concrete input that realises abstract input :math:`p` at state
:math:`x` is any :math:`u` with :math:`Ax + Bu \\in p` (paper Sec. V, the input sets :math:`U(q,
x)` of the hybrid implementation, (5.1)-(5.6)): in flat coordinates :math:`G_\\Upsilon x +
D_\\Upsilon u` must lie in one of finitely many boxes
(:meth:`BisimulationQuotient.input_boxes`).

The class structure is a software design (new; no published source); the mathematics is the
cited one."""

# ruff: noqa: E741  (l is the power index, as in the sources)

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np

from ..core import Citation, Guarantee
from ..core.guarantee.guarantees import Assumption, SpecificationSatisfied

__all__ = [
    "REST",
    "AdaptedBox",
    "AdaptedSet",
    "BisimulationQuotient",
    "ClassInputs",
    "ClassMembership",
    "FlatCoordinates",
    "Interval",
    "QuotientController",
    "adapted_vectors",
    "bisimulation_quotient",
    "synthesize",
]

PAPER = "tabuada2006linear"
BOOK = "tabuada2009verification"
MAX_GRID_CELLS = 2_000_000


# ----------------------------------------------------------------------------- intervals


@dataclass(frozen=True)
class Interval:
    """An interval of the real line with open or closed ends (``lo = -inf`` / ``hi = inf``
    for an unbounded side; an infinite end is always open). ``Interval.eq(a)`` is the point
    :math:`\\{a\\}`."""

    lo: float = -np.inf
    hi: float = np.inf
    lo_closed: bool = False
    hi_closed: bool = False

    def __post_init__(self):
        lo, hi = float(self.lo), float(self.hi)
        if np.isnan(lo) or np.isnan(hi):
            raise ValueError("interval ends must not be NaN")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "lo_closed", bool(self.lo_closed) and np.isfinite(lo))
        object.__setattr__(self, "hi_closed", bool(self.hi_closed) and np.isfinite(hi))
        if lo > hi or (lo == hi and not (self.lo_closed and self.hi_closed)):
            raise ValueError(f"empty interval {self}")

    @classmethod
    def gt(cls, a: float) -> Interval:
        """:math:`(a, \\infty)`."""
        return cls(a, np.inf)

    @classmethod
    def ge(cls, a: float) -> Interval:
        """:math:`[a, \\infty)`."""
        return cls(a, np.inf, lo_closed=True)

    @classmethod
    def lt(cls, a: float) -> Interval:
        """:math:`(-\\infty, a)`."""
        return cls(-np.inf, a)

    @classmethod
    def le(cls, a: float) -> Interval:
        """:math:`(-\\infty, a]`."""
        return cls(-np.inf, a, hi_closed=True)

    @classmethod
    def eq(cls, a: float) -> Interval:
        """The point :math:`\\{a\\}`."""
        return cls(a, a, True, True)

    @classmethod
    def open(cls, a: float, b: float) -> Interval:
        """:math:`(a, b)`."""
        return cls(a, b)

    @classmethod
    def closed(cls, a: float, b: float) -> Interval:
        """:math:`[a, b]`."""
        return cls(a, b, True, True)

    def endpoints(self) -> tuple:
        """The finite ends (the constants :math:`e` of the conditions)."""
        return tuple(v for v in (self.lo, self.hi) if np.isfinite(v))

    def contains(self, v) -> np.ndarray:
        """Whether each entry of ``v`` lies in the interval (exact comparison)."""
        v = np.asarray(v, float)
        lo = v >= self.lo if self.lo_closed else v > self.lo
        hi = v <= self.hi if self.hi_closed else v < self.hi
        return lo & hi

    def __str__(self) -> str:
        a = ("[" if self.lo_closed else "(") + f"{self.lo:g}"
        return a + f", {self.hi:g}" + ("]" if self.hi_closed else ")")


def _coord(key) -> tuple[int, int]:
    r, l = key  # noqa: E741
    r, l = int(r), int(l)  # noqa: E741
    if r < 0 or l < 0:
        raise ValueError(f"flat coordinate {key} must have r >= 0 and l >= 0")
    return r, l


@dataclass(frozen=True)
class AdaptedBox:
    """A conjunction of conditions :math:`\\chi_{r,l} \\in I_{r,l}`, one interval per named flat
    coordinate :math:`(r, l)` (0-based); a coordinate not named is unconstrained."""

    conditions: tuple

    def __init__(self, conditions: Mapping | tuple = ()):
        items = conditions.items() if isinstance(conditions, Mapping) else conditions
        seen = {}
        for key, iv in items:
            key = _coord(key)
            if not isinstance(iv, Interval):
                raise TypeError("conditions map (r, l) to an Interval")
            if key in seen:
                raise ValueError(f"coordinate {key} named twice")
            seen[key] = iv
        object.__setattr__(self, "conditions", tuple(sorted(seen.items())))

    def __str__(self) -> str:
        if not self.conditions:
            return "everything"
        return " and ".join(f"chi[{r},{l}] in {iv}" for (r, l), iv in self.conditions)


@dataclass(frozen=True)
class AdaptedSet:
    """A finite union of :class:`AdaptedBox` (a set adapted to the system, book Def. 8.8).
    Build one with :meth:`box` and join with ``|``."""

    boxes: tuple

    def __init__(self, boxes=()):
        bs = tuple(b if isinstance(b, AdaptedBox) else AdaptedBox(b) for b in boxes)
        object.__setattr__(self, "boxes", bs)

    @classmethod
    def box(cls, conditions: Mapping) -> AdaptedSet:
        """The set of one box."""
        return cls((AdaptedBox(conditions),))

    def __or__(self, other: AdaptedSet) -> AdaptedSet:
        return AdaptedSet(self.boxes + other.boxes)

    def coordinates(self) -> set:
        """The flat coordinates named by some condition."""
        return {k for b in self.boxes for k, _ in b.conditions}

    def contains_flat(self, z, coords) -> np.ndarray:
        """Whether each row of ``z`` (flat coordinates in the order ``coords``) lies in the
        set."""
        z = np.atleast_2d(np.asarray(z, float))
        col = {c: i for i, c in enumerate(coords)}
        out = np.zeros(z.shape[0], bool)
        for b in self.boxes:
            ok = np.ones(z.shape[0], bool)
            for key, iv in b.conditions:
                ok &= iv.contains(z[:, col[key]])
            out |= ok
        return out

    def __str__(self) -> str:
        return " or ".join(f"({b})" for b in self.boxes) if self.boxes else "empty"


class _Rest:
    """The complement of the other observation sets of a partition."""

    def __repr__(self) -> str:
        return "REST"


REST = _Rest()
"""Marks the observation set that is the complement of all the others."""


# ----------------------------------------------------------------------------- coordinates


def adapted_vectors(A, B, tol: float = 1e-9) -> tuple[np.ndarray, tuple[int, ...]]:
    """Vectors :math:`\\upsilon_r` and numbers :math:`\\nu_r` for a controllable pair :math:`(A, B)`
    by the construction (8.13)-(8.18) of `tabuada2009verification` (Sec. 8.3): sweep the
    columns of :math:`[B, AB, A^2B, \\dots]` left to right keeping the linearly independent
    ones (column :math:`A^k b_j` is kept only while :math:`A^{k-1} b_j` was kept), reorder
    them as :math:`\\bar C = [b_1, \\dots, A^{\\nu_1-1} b_1, \\dots, b_m, \\dots,
    A^{\\nu_m-1} b_m]` and take :math:`\\upsilon_r^\\top` = row :math:`\\nu_1 + \\dots + \\nu_r` of
    :math:`\\bar C^{-1}`. Returns ``(Upsilon, nu)``, ``Upsilon`` of shape (m, n) with rows
    :math:`\\upsilon_r^\\top` (the book's :math:`c_r^\\top`). Raises ValueError when
    :math:`(A, B)` is not controllable or :math:`B` has dependent columns."""
    A = np.atleast_2d(np.asarray(A, float))
    B = np.asarray(B, float).reshape(A.shape[0], -1)
    n, m = B.shape
    kept: list[tuple[int, int]] = []  # (column j, power k)
    cols: list[np.ndarray] = []
    basis: list[np.ndarray] = []  # orthonormal basis of the kept columns
    alive = [True] * m

    def independent(v) -> np.ndarray | None:
        nv = np.linalg.norm(v)
        if nv == 0:
            return None
        res = v / nv
        for _ in range(2):  # re-orthogonalise once for accuracy
            for q in basis:
                res = res - (q @ res) * q
        nr = np.linalg.norm(res)
        return res / nr if nr > tol else None

    for j in range(m):
        e = independent(B[:, j])
        if e is None:
            raise ValueError("B must have linearly independent columns (assumption A.II)")
        basis.append(e)
    basis = []
    for k in range(n):
        for j in range(m):
            if not alive[j] or len(cols) == n:
                continue
            v = np.linalg.matrix_power(A, k) @ B[:, j]
            e = independent(v)
            if e is not None:
                basis.append(e)
                cols.append(v)
                kept.append((j, k))
            else:
                alive[j] = False  # Luenberger: once A^k b_j depends, so do higher powers
    if len(cols) < n:
        raise ValueError("(A, B) is not controllable: no n independent columns")
    nu = tuple(sum(1 for (j, _) in kept if j == jj) for jj in range(m))
    order = sorted(range(n), key=lambda i: (kept[i][0], kept[i][1]))
    Cbar = np.column_stack([cols[i] for i in order])
    Q = np.linalg.inv(Cbar)
    ends = np.cumsum(nu) - 1
    return Q[ends, :], nu


@dataclass(frozen=True, eq=False)
class FlatCoordinates:
    """The flat coordinates :math:`\\chi_{r,l} = \\upsilon_r^\\top A^l x` of :math:`(A, B)` for
    the vectors ``Upsilon`` (rows :math:`\\upsilon_r^\\top`; default :func:`adapted_vectors`).
    Checks that :math:`\\upsilon_r^\\top A^l B = 0` for :math:`l < \\nu_r - 1` and that the
    decoupling matrix :math:`D_\\Upsilon` (rows :math:`\\upsilon_r^\\top A^{\\nu_r-1} B`) is
    invertible (the property (8.10) the proof of Thm. 8.10 of `tabuada2009verification` uses),
    with :math:`\\nu_r` the first power with :math:`\\upsilon_r^\\top A^{\\nu_r-1} B \\ne 0`
    (both tests relative, tolerance ``tol``: scaling a row of ``Upsilon`` changes nothing).

    Attributes: ``A``, ``B``, ``Upsilon``, ``nu``; ``coords`` (the list of :math:`(r, l)`, chain
    by chain); ``Phi`` (:math:`\\Phi_\\Upsilon`, rows :math:`\\upsilon_r^\\top A^l`, so
    :math:`\\chi = \\Phi_\\Upsilon x`); ``decoupling`` (:math:`D_\\Upsilon`); ``drift``
    (:math:`G_\\Upsilon`, rows :math:`\\upsilon_r^\\top A^{\\nu_r}`)."""

    A: np.ndarray
    B: np.ndarray
    Upsilon: np.ndarray | None = None
    tol: float = 1e-9
    nu: tuple = field(init=False)
    coords: tuple = field(init=False)
    Phi: np.ndarray = field(init=False)
    decoupling: np.ndarray = field(init=False)
    drift: np.ndarray = field(init=False)

    def __post_init__(self):
        A = np.atleast_2d(np.asarray(self.A, float))
        n = A.shape[0]
        if A.shape != (n, n):
            raise ValueError("A must be square")
        B = np.asarray(self.B, float).reshape(n, -1)
        m = B.shape[1]
        if self.Upsilon is None:
            C, _ = adapted_vectors(A, B, self.tol)
        else:
            C = np.atleast_2d(np.asarray(self.Upsilon, float))
        if C.shape != (m, n):
            raise ValueError(f"Upsilon must have one row upsilon_r per input: shape ({m}, {n})")
        nB = np.linalg.norm(B, 2)
        nu, phi, D, G = [], [], [], []
        for r in range(m):
            row = C[r].copy()
            for l in range(n):  # noqa: E741
                phi.append(row.copy())
                cb = row @ B
                if np.linalg.norm(row) == 0:
                    break
                if np.linalg.norm(cb) > self.tol * np.linalg.norm(row) * nB:
                    nu.append(l + 1)
                    D.append(cb)
                    G.append(row @ A)
                    break
                row = row @ A
            if len(nu) <= r:
                raise ValueError(
                    f"upsilon_{r + 1}^T A^l B = 0 for every l < n: upsilon_{r + 1} is not adapted"
                )
        D = np.array(D)
        Dn = D / np.linalg.norm(D, axis=1, keepdims=True)  # row scaling does not matter
        sv = np.linalg.svd(Dn, compute_uv=False)
        if sv[-1] <= self.tol * sv[0]:
            raise ValueError(
                "the decoupling matrix D (rows upsilon_r^T A^(nu_r - 1) B) is singular"
            )
        for k, v in (("A", A), ("B", B), ("Upsilon", C)):
            object.__setattr__(self, k, v)
        object.__setattr__(self, "nu", tuple(nu))
        object.__setattr__(self, "coords", tuple((r, l) for r in range(m) for l in range(nu[r])))
        object.__setattr__(self, "Phi", np.array(phi))
        object.__setattr__(self, "decoupling", D)
        object.__setattr__(self, "drift", np.array(G))

    @property
    def n_x(self) -> int:
        """State dimension :math:`n`."""
        return self.A.shape[0]

    @property
    def n_u(self) -> int:
        """Input dimension :math:`m`."""
        return self.B.shape[1]

    def chi(self, x) -> np.ndarray:
        """The flat coordinates :math:`\\Phi_\\Upsilon x` of each row of ``x``."""
        return np.atleast_2d(np.asarray(x, float)) @ self.Phi.T


# ----------------------------------------------------------------------------- 1-D cells


def _rep(t: np.ndarray, i: int) -> float:
    """A point of 1-D cell ``i`` of the cut points ``t`` (even: open interval, odd: point)."""
    k = len(t)
    if i % 2:
        return float(t[i // 2])
    j = i // 2
    if k == 0:
        return 0.0
    if j == 0:
        return float(t[0] - 1.0)
    if j == k:
        return float(t[-1] + 1.0)
    return float(0.5 * (t[j - 1] + t[j]))


def _cell_1d(t: np.ndarray, v: np.ndarray, tol: float) -> np.ndarray:
    v = np.asarray(v, float)
    if len(t) == 0:
        return np.zeros(v.shape, np.int64)
    j = np.searchsorted(t, v, side="left")
    near = np.zeros(v.shape, bool)
    jj = np.minimum(j, len(t) - 1)
    near |= np.abs(v - t[jj]) <= tol
    jm = np.maximum(j - 1, 0)
    near_m = (np.abs(v - t[jm]) <= tol) & ~near
    out = 2 * j
    out = np.where(near, 2 * jj + 1, out)
    out = np.where(near_m, 2 * jm + 1, out)
    return out.astype(np.int64)


def _interval_of(t: np.ndarray, i: int) -> Interval:
    k = len(t)
    if i % 2:
        return Interval.eq(t[i // 2])
    j = i // 2
    lo = -np.inf if j == 0 else t[j - 1]
    hi = np.inf if j == k else t[j]
    return Interval(lo, hi)


# ----------------------------------------------------------------------------- quotient


@dataclass(frozen=True, eq=False)
class BisimulationQuotient:
    """The finite bisimulation quotient of :func:`bisimulation_quotient`.

    ``flat``: the :class:`FlatCoordinates`; ``names``: observation names (in the order
    given); ``cuts``: per chain :math:`r` the sorted constants :math:`E_r`; ``shape``: the
    number of 1-D cells per flat coordinate (``2 |E_r| + 1``); ``cell_class``: the class of
    every grid cell (C order of ``shape``); ``class_obs``: the observation index of every
    class; ``post``: (n_classes, n_classes) bool, class :math:`q` reaches class :math:`p`;
    ``rounds``: refinement rounds of Alg. 2.10; ``sets``: the observation sets as given
    (:data:`REST` for the complement)."""

    flat: FlatCoordinates
    names: tuple
    sets: tuple
    cuts: tuple
    shape: tuple
    cell_class: np.ndarray
    class_obs: np.ndarray
    post: np.ndarray
    rounds: int
    tol: float = 0.0

    @property
    def n_classes(self) -> int:
        """Number of states of the quotient."""
        return int(self.class_obs.size)

    @property
    def n_grid_cells(self) -> int:
        """Number of cells of the grid of Thm. 8.10 (before merging)."""
        return int(self.cell_class.size)

    @property
    def n_transitions(self) -> int:
        """Number of edges of the quotient."""
        return int(self.post.sum())

    # -- grid helpers
    def _chain_of_col(self) -> list[int]:
        return [r for (r, _) in self.flat.coords]

    def grid_cell(self, x) -> np.ndarray:
        """The grid cell (flat index) of each row of ``x``; a coordinate within ``tol`` of a
        cut point counts as on it."""
        z = self.flat.chi(x)
        idx = [
            _cell_1d(self.cuts[r], z[:, i], self.tol) for i, r in enumerate(self._chain_of_col())
        ]
        return np.ravel_multi_index(tuple(idx), self.shape)

    def class_of(self, x) -> np.ndarray:
        """The class (quotient state) of each row of ``x``."""
        return self.cell_class[self.grid_cell(x)]

    def observation_of(self, x) -> np.ndarray:
        """The observation index of each row of ``x``."""
        return self.class_obs[self.class_of(x)]

    def representatives(self) -> np.ndarray:
        """One point per grid cell in flat coordinates (n_grid_cells, len(coords)):
        midpoints of the bounded open cells, the cut point of a point cell, one beyond the
        last cut on unbounded sides."""
        chains = self._chain_of_col()
        axes = [np.array([_rep(self.cuts[r], i) for i in range(self.shape[c])])
                for c, r in enumerate(chains)]  # fmt: skip
        grids = np.meshgrid(*axes, indexing="ij")
        return np.stack([g.reshape(-1) for g in grids], axis=1)

    def describe_class(self, q: int) -> list[str]:
        """The grid cells of class ``q`` as conditions on the flat coordinates."""
        out = []
        chains = self._chain_of_col()
        for g in np.flatnonzero(self.cell_class == q):
            mi = np.unravel_index(g, self.shape)
            out.append(" and ".join(
                f"chi[{r},{l}] in {_interval_of(self.cuts[r], int(mi[c]))}"
                for c, (r, l) in enumerate(self.flat.coords)
            ))  # fmt: skip
        del chains
        return out

    def classes_in(self, name: str) -> np.ndarray:
        """The classes whose observation is ``name``."""
        return np.flatnonzero(self.class_obs == self.names.index(name))

    def pre_cells(self, cells: np.ndarray) -> np.ndarray:
        """:math:`\\mathrm{Pre}` of a set of grid cells (bool mask over the grid), exact:
        the grid cells from which some input leads into the set (book (8.12))."""
        pre_key, shift_key, n_key = _keys(self.flat, self.shape)
        has = np.zeros(n_key, bool)
        has[pre_key[np.asarray(cells, bool)]] = True
        return has[shift_key]

    # -- control
    def finite_transitions(self):
        """The quotient as a :class:`ddma.core.ExplicitTransitions`: states and inputs are
        the classes; input :math:`p` is enabled at :math:`q` iff :math:`q \\to p`, and leads
        to :math:`p`."""
        from ..core.finite_model.finite import ExplicitTransitions

        Q = self.n_classes
        enabled = self.post.copy()
        rows = [[p] if enabled[q, p] else [] for q in range(Q) for p in range(Q)]
        lens = np.array([len(r) for r in rows], np.int64)
        ptr = np.concatenate([[0], np.cumsum(lens)])
        idx = np.array([v for r in rows for v in r], np.int64)
        return ExplicitTransitions(enabled, ptr, idx)

    def labels(self):
        """Exact labels of the classes by the observation names
        (:class:`ddma.core.CellLabels`; each class lies inside one observation set and
        outside the others)."""
        from ..core.goal.labels import CellLabels

        inside = np.zeros((self.n_classes, len(self.names)), bool)
        inside[np.arange(self.n_classes), self.class_obs] = True
        return CellLabels(tuple(self.names), inside, ~inside)

    def region(self, name: str) -> _Region:
        """The observation set ``name`` as a set of states (``contains(x)``)."""
        return _Region(self, self.names.index(name))

    def input_boxes(self, x, p: int) -> list[tuple[Interval, ...]]:
        """The concrete inputs that take ``x`` into class ``p``: :math:`u` works iff
        :math:`G_\\Upsilon x + D_\\Upsilon u` lies in one of the returned boxes (one interval
        per input coordinate :math:`r`, the last flat coordinate of chain :math:`r`); empty when
        :math:`p` is not a successor of the class of ``x`` (paper Sec. V, the sets :math:`U(q,
        x)`)."""
        g = int(self.grid_cell(np.atleast_2d(x))[0])
        pre_key, shift_key, _ = _keys(self.flat, self.shape)
        target = np.flatnonzero((self.cell_class == int(p)) & (pre_key == shift_key[g]))
        last_cols = _last_columns(self.flat)
        out = []
        for g2 in target:
            mi = np.unravel_index(g2, self.shape)
            out.append(tuple(_interval_of(self.cuts[r], int(mi[c]))
                             for r, c in enumerate(last_cols)))  # fmt: skip
        return out

    def pick_input(self, x, p: int) -> np.ndarray:
        """One concrete input taking ``x`` into class ``p``: the representative point of a box
        of :meth:`input_boxes` (open boxes first, so that the next state is off every cut
        point), :math:`u = D_\\Upsilon^{-1}(w - G_\\Upsilon x)`. ValueError when ``p`` is not a
        successor."""
        boxes = self.input_boxes(x, p)
        if not boxes:
            raise ValueError(f"class {p} is not a successor of the class of x")
        boxes.sort(key=lambda b: sum(iv.lo == iv.hi for iv in b))
        b = boxes[0]
        w = np.array([_rep_interval(iv) for iv in b])
        x = np.asarray(x, float).reshape(-1)
        return np.linalg.solve(self.flat.decoupling, w - self.flat.drift @ x)

    def step(self, x, u) -> np.ndarray:
        """:math:`A x + B u`."""
        return self.flat.A @ np.asarray(x, float).reshape(-1) + self.flat.B @ np.asarray(
            u, float
        ).reshape(-1)

    @property
    def guarantee(self) -> Guarantee:
        """The quotient is bisimilar to :math:`S_Q(\\Sigma)` (outputs: the observation sets).
        Published: `tabuada2006linear` Thm. 2.8 and Alg. 2.10; `tabuada2009verification`
        Thm. 8.10 (the grid) and the text after it (a stable partition is a bisimulation);
        coarsest: R-0085 step 2 [elementary]."""
        return self._guarantee(self.relation())

    def _guarantee(self, relation) -> Guarantee:
        from ..core.guarantee.guarantees import RelationHolds

        return Guarantee(
            RelationHolds(relation),
            assumptions=_assumptions(self),
            sources=(
                Citation(PAPER, "Thm. 2.8, Alg. 2.10, Cor. 2.12"),
                Citation(BOOK, "Def. 8.8, Thm. 8.10 and the text after it, Alg. 8.1"),
            ),
            results=("R-0085",),
            note="finite bisimulation quotient on sets adapted to the system",
        )

    def relation(self):
        """The relation as a :class:`ddma.core.Relation`: an exact alternating simulation
        with the quotient on the left, two-sided (an alternating bisimulation: the system is
        deterministic: `tabuada2009verification` Def. 4.24 and Sec. 8.3, text after the
        proof of Thm. 8.10, and Example 8.13), outputs equal (the observation index), witness
        :class:`ClassMembership`, interface :class:`ClassInputs`."""
        from ..core.relation.relations import Equal, Relation

        return Relation(
            "alternating_simulation",
            "abstract",
            Equal(),
            witness=ClassMembership(self),
            interface=ClassInputs(self),
            two_sided=True,
        )

    def as_abstraction(self, system=None):
        """The record: a :class:`ddma.core.Abstraction` from the linear system (default
        :math:`x^+ = Ax + Bu` on :math:`\\mathbb{R}^n` with :math:`U = \\mathbb{R}^m`, initial
        set :math:`\\mathbb{R}^n`, output the observation index) to the quotient as a finite
        transition system (outputs: the class's observation index), related by
        :meth:`relation`."""
        from ..core import Abstraction, Box, IndexSet, Method
        from ..core.system.statespace import LinearSystem
        from ..core.system.systems import FiniteTransitionSystem, with_output

        n, m = self.flat.n_x, self.flat.n_u
        if system is None:
            system = LinearSystem(
                A=self.flat.A, B=self.flat.B,
                state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
                input_space=Box(np.full(m, -np.inf), np.full(m, np.inf)),
                initial=Box(np.full(n, -np.inf), np.full(n, np.inf)),
                name="Sigma",
            )  # fmt: skip
        Y = IndexSet(len(self.names))
        concrete = with_output(system, Y, _ObsOutput(self))
        abstract = FiniteTransitionSystem(
            self.finite_transitions(), output_space=Y, output_map=_ClassObs(self),
            time=system.time, name="T_quotient",
        )  # fmt: skip
        method = Method(
            "ddma.methods.linear_bisimulation",
            (Citation(PAPER, "Alg. 2.10"), Citation(BOOK, "Thm. 8.10, Alg. 8.1")),
            {"n_classes": self.n_classes, "n_grid_cells": self.n_grid_cells,
             "nu": list(self.flat.nu)},
        )  # fmt: skip
        rel = self.relation()
        return Abstraction(concrete, abstract, rel, (self._guarantee(rel),), method)


def _rep_interval(iv: Interval) -> float:
    if iv.lo == iv.hi:
        return iv.lo
    if np.isfinite(iv.lo) and np.isfinite(iv.hi):
        return 0.5 * (iv.lo + iv.hi)
    if np.isfinite(iv.lo):
        return iv.lo + 1.0
    if np.isfinite(iv.hi):
        return iv.hi - 1.0
    return 0.0


def _assumptions(Qt: BisimulationQuotient) -> tuple:
    return (
        Assumption(
            "linear_model",
            "the concrete system is x+ = A x + B u with unconstrained inputs u in R^m",
            certified=False,
        ),
        Assumption(
            "rounding",
            "floating-point rounding in the flat coordinates, the input choice and the "
            f"cell tests (tolerance {Qt.tol:g} at cut points) is not certified",
            certified=False,
        ),
    )


@dataclass(frozen=True, eq=False)
class _Region:
    quotient: BisimulationQuotient
    index: int

    def contains(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        return self.quotient.observation_of(x) == self.index


@dataclass(frozen=True, eq=False)
class _ObsOutput:
    quotient: BisimulationQuotient

    def __call__(self, x):
        x = np.asarray(x, float)
        o = self.quotient.observation_of(np.atleast_2d(x))
        return int(o[0]) if x.ndim <= 1 else o


@dataclass(frozen=True, eq=False)
class _ClassObs:
    quotient: BisimulationQuotient

    def __call__(self, q):
        return self.quotient.class_obs[q]


@dataclass(frozen=True, eq=False)
class ClassMembership:
    """:math:`R = \\{(x, q) : x \\in q\\}`: a state and the quotient class containing it."""

    quotient: BisimulationQuotient
    name: str = field(default="class_membership", init=False)

    def abstract_state(self, x_c):
        """The class of each row of ``x_c`` (an int for one point)."""
        x = np.asarray(x_c, float)
        q = self.quotient.class_of(np.atleast_2d(x))
        return int(q[0]) if x.ndim <= 1 else q

    def contains(self, x_c, x_a) -> bool:
        """True when ``x_c`` lies in class ``x_a``."""
        q = self.quotient.class_of(np.atleast_2d(np.asarray(x_c, float)))
        return bool(np.all(q == np.asarray(x_a)))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "witness", "name": self.name, "n_classes": self.quotient.n_classes}


@dataclass(frozen=True, eq=False)
class _InputSet:
    quotient: BisimulationQuotient
    x: np.ndarray
    boxes: tuple

    @property
    def dim(self) -> int:
        return self.quotient.flat.n_u

    def contains(self, u) -> np.ndarray:
        u = np.atleast_2d(np.asarray(u, float))
        w = (self.quotient.flat.drift @ self.x)[None, :] + u @ self.quotient.flat.decoupling.T
        out = np.zeros(u.shape[0], bool)
        for b in self.boxes:
            ok = np.ones(u.shape[0], bool)
            for r, iv in enumerate(b):
                ok &= iv.contains(w[:, r])
            out |= ok
        return out

    def to_dict(self) -> dict:
        return {"type": "input_set", "n_boxes": len(self.boxes)}


@dataclass(frozen=True, eq=False)
class ClassInputs:
    """Abstract input :math:`p` (a target class) at concrete state :math:`x` is answered by
    every :math:`u` with :math:`Ax + Bu \\in p` (:meth:`BisimulationQuotient.input_boxes`)."""

    quotient: BisimulationQuotient
    name: str = field(default="class_inputs", init=False)

    def concrete_inputs(self, x_c, x_a, u_a):
        """The set of inputs (``contains(u)``) that take ``x_c`` into class ``u_a``."""
        x = np.asarray(x_c, float).reshape(-1)
        return _InputSet(self.quotient, x, tuple(self.quotient.input_boxes(x, int(u_a))))

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {"type": "interface", "name": self.name, "n_inputs": self.quotient.n_classes}


def _last_columns(flat: FlatCoordinates) -> list[int]:
    out, c = [], -1
    for nu in flat.nu:
        c += nu
        out.append(c)
    return out


def _keys(flat: FlatCoordinates, shape: tuple):
    """For every grid cell: the key of its first ``nu_r - 1`` indices per chain (``pre``)
    and of its last ``nu_r - 1`` (``shift``). Cell ``g`` reaches ``g'`` iff
    ``shift[g] == pre[g']``."""
    N = int(np.prod(shape))
    mi = np.unravel_index(np.arange(N), shape)
    pre_cols, shift_cols, dims = [], [], []
    c = 0
    for nu in flat.nu:
        for l in range(nu - 1):  # noqa: E741
            pre_cols.append(c + l)
            shift_cols.append(c + l + 1)
            dims.append(shape[c + l])
        c += nu
    if not dims:
        z = np.zeros(N, np.int64)
        return z, z, 1
    pre = np.ravel_multi_index(tuple(mi[i] for i in pre_cols), dims)
    shift = np.ravel_multi_index(tuple(mi[i] for i in shift_cols), dims)
    return pre.astype(np.int64), shift.astype(np.int64), int(np.prod(dims))


def _reach_sets(pre_key: np.ndarray, block: np.ndarray, n_key: int):
    """For every prefix key: the id of the set of blocks of the cells with that key (cells
    reached from a cell whose shift key it is). Returns ``(ids, n_sets, sets)``, ``sets[i]``
    the sorted blocks of set ``i``. Sparse: memory linear in the number of cells."""
    nb = int(block.max()) + 1
    pairs = np.unique(pre_key.astype(np.int64) * nb + block)
    keys, bl = pairs // nb, pairs % nb
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    ends = np.r_[starts[1:], keys.size]
    ids = np.full(n_key, -1, np.int64)
    seen: dict = {}
    sets: list = []
    for a, b in zip(starts, ends):
        t = bl[a:b]
        k = t.tobytes()
        if k not in seen:
            seen[k] = len(sets)
            sets.append(t)
        ids[keys[a]] = seen[k]
    return ids, len(sets), sets


def bisimulation_quotient(
    flat: FlatCoordinates, observations: Mapping, tol: float | None = None
) -> BisimulationQuotient:
    """The coarsest bisimulation quotient of :math:`S_Q(\\Sigma)` that respects the
    observation partition (paper Thm. 2.8 with Alg. 2.10; book Thm. 8.10 with Alg. 8.1).

    ``flat``: :class:`FlatCoordinates` of the system. ``observations``: name ->
    :class:`AdaptedSet` (or :data:`REST`, at most once); the sets must be disjoint and,
    without :data:`REST`, cover the state space. ``tol``: a flat coordinate within ``tol``
    of a cut point is read as on it; default ``1e-9`` times the largest cut point in absolute
    value (at least 1), so that states put on a cut point by the controller are read there
    despite rounding; ``0`` reads exactly.

    Steps (module docstring): the grid of all cut points per chain (proof of Thm. 8.10),
    exact grid transitions, then the partition refinement of Alg. 2.10 on the grid's graph
    (signature rounds: a cell's block and the set of blocks it can reach, until the number
    of blocks stops growing). Raises ValueError for overlapping or missing observations or
    a grid above ``MAX_GRID_CELLS`` cells."""
    names = tuple(observations)
    sets = tuple(observations[k] for k in names)
    if sum(s is REST for s in sets) > 1:
        raise ValueError("at most one observation set may be REST")
    valid = set(flat.coords)
    cuts: list[set] = [set() for _ in flat.nu]
    for name, s in zip(names, sets):
        if s is REST:
            continue
        if not isinstance(s, AdaptedSet):
            raise TypeError(f"observation {name!r} must be an AdaptedSet or REST")
        bad = s.coordinates() - valid
        if bad:
            raise ValueError(
                f"observation {name!r} names flat coordinates {sorted(bad)} outside "
                f"{sorted(valid)} (nu = {flat.nu}); only chi[r, l] with l < nu_r are adapted"
            )
        for b in s.boxes:
            for (r, _), iv in b.conditions:
                cuts[r].update(iv.endpoints())
    cuts_t = tuple(np.array(sorted(c), float) for c in cuts)
    if tol is None:
        tol = 1e-9 * max([1.0] + [float(np.abs(t).max()) for t in cuts_t if len(t)])
    shape = tuple(2 * len(cuts_t[r]) + 1 for (r, _) in flat.coords)
    N = int(np.prod(shape))
    if N > MAX_GRID_CELLS:
        raise ValueError(f"the grid has {N} cells (> {MAX_GRID_CELLS})")
    tmp = BisimulationQuotient(flat, names, sets, cuts_t, shape, np.zeros(N, np.int64),
                               np.zeros(1, np.int64), np.zeros((1, 1), bool), 0, tol)  # fmt: skip
    reps = tmp.representatives()
    obs = np.full(N, -1, np.int64)
    rest = None
    for i, s in enumerate(sets):
        if s is REST:
            rest = i
            continue
        inside = s.contains_flat(reps, flat.coords)
        if np.any(inside & (obs >= 0)):
            raise ValueError(f"observation {names[i]!r} overlaps another observation set")
        obs[inside] = i
    if rest is not None:
        obs[obs < 0] = rest
    if np.any(obs < 0):
        raise ValueError("the observation sets do not cover the state space (add REST)")

    pre_key, shift_key, n_key = _keys(flat, shape)
    block = np.unique(obs, return_inverse=True)[1].reshape(-1).astype(np.int64)
    rounds = 0
    while True:
        rounds += 1
        nb = int(block.max()) + 1
        ids, n_sets, _ = _reach_sets(pre_key, block, n_key)
        _, new = np.unique(block * n_sets + ids[shift_key], return_inverse=True)
        new = new.reshape(-1).astype(np.int64)
        if int(new.max()) + 1 == nb:
            break
        block = new
    # number classes by first grid cell (stable, readable order)
    _, first_cell = np.unique(block, return_index=True)
    order = np.argsort(first_cell)
    relabel = np.empty_like(order)
    relabel[order] = np.arange(order.size)
    cell_class = relabel[block]
    Qn = int(order.size)
    class_obs = np.zeros(Qn, np.int64)
    class_obs[cell_class] = obs
    ids, _, sets_of = _reach_sets(pre_key, cell_class, n_key)
    post = np.zeros((Qn, Qn), bool)
    for q, g in enumerate(np.sort(first_cell)):  # every cell of a class reaches the same set
        post[q, sets_of[ids[shift_key[g]]]] = True
    return BisimulationQuotient(flat, names, sets, cuts_t, shape, cell_class, class_obs,
                                post, rounds, float(tol))  # fmt: skip


# ----------------------------------------------------------------------------- control


@dataclass(frozen=True, eq=False)
class QuotientController:
    """The refined controller (paper Sec. V): reads the class of the state,
    keeps the automaton state as memory, takes the positional strategy's target class and
    applies an input that leads there (:meth:`BisimulationQuotient.pick_input`).
    ``quotient``; ``omega``: the :class:`ddma.synthesis.omega.OmegaController`."""

    quotient: BisimulationQuotient
    omega: object

    @property
    def winning(self) -> np.ndarray:
        """Classes from which the specification is enforced (initial automaton state)."""
        return self.omega.winning_cells()

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in a winning class."""
        return self.winning[self.quotient.class_of(x)]

    def start(self) -> int:
        """The initial memory (automaton state)."""
        return self.omega.initial_state

    def input(self, memory: int, x) -> tuple[np.ndarray, int]:
        """``(u, next_memory)`` at state ``x`` with memory ``memory``."""
        q = int(self.quotient.class_of(np.atleast_2d(x))[0])
        p = int(self.omega.input[q, memory])
        if p < 0:
            raise ValueError("the state is not in the winning region for this memory")
        u = self.quotient.pick_input(x, p)
        return u, self.omega.next_memory(memory, np.asarray(x, float), p)

    def simulate(self, x0, steps: int):
        """Closed loop from ``x0`` for ``steps`` steps: ``(X, U, words)`` with the states,
        inputs and observation names visited."""
        x = np.asarray(x0, float).reshape(-1)
        s = self.start()
        X, U, W = [x], [], []
        for _ in range(int(steps)):
            W.append(self.quotient.names[int(self.quotient.observation_of(x)[0])])
            u, s = self.input(s, x)
            x = self.quotient.step(x, u)
            X.append(x)
            U.append(u)
        return np.array(X), np.array(U), W

    @property
    def guarantee(self) -> Guarantee:
        """Every closed-loop trajectory from a winning class satisfies the automaton's
        specification (paper Prop. 4.3, Sec. V and Thm. 5.3; the product argument of
        :mod:`ddma.synthesis.omega`; R-0085 step 3)."""
        return Guarantee(
            SpecificationSatisfied("automaton"),
            assumptions=_assumptions(self.quotient),
            sources=(
                Citation(PAPER, "Prop. 4.3, Sec. V, Thm. 5.3"),
                Citation(BOOK, "Def. 4.24, Sec. 8.3"),
            ),
            depends_on=(self.quotient.guarantee,),
            results=("R-0085",),
            note="LTL control of a controllable linear system through its finite "
            "bisimulation quotient",
        )


def synthesize(quotient: BisimulationQuotient, automaton) -> QuotientController:
    """Controller for a deterministic automaton over the observation names (any of
    ``quotient.names`` used as atomic propositions; the letter at a state is the name of its
    observation set) by :func:`ddma.synthesis.omega.synthesize_omega` on the quotient
    (paper Sec. IV, Prop. 4.3)."""
    from ..synthesis.omega import synthesize_omega

    unknown = set(automaton.aps) - set(quotient.names)
    if unknown:
        raise ValueError(f"the automaton reads {sorted(unknown)}, not observation names")
    props = {a: quotient.region(a) for a in quotient.names}
    omega = synthesize_omega(
        quotient.finite_transitions(), automaton, props, labels=quotient.labels()
    )
    return QuotientController(quotient, omega)
