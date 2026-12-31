"""Temporal-logic control of continuous-time affine systems on a polytope by control to facets
(Kloetzer and Belta 2008).

Source: `kloetzer2008fully` (IEEE TAC 53(1), 2008), read in full (author's copy) on
2026-12-21: Secs. II-VIII, Thms. 1-3, Cors. 1-2, Defs. 4-10, Prop. 2, eqs. (7)-(8), (10),
Example of Sec. VIII. Thm. 1 is Thm. 4.7 with Remark 4.8 of `habets2004control`.

**System** (eq. (3)): :math:`\\dot x = A x + b + B u`, :math:`x \\in P`, :math:`u \\in U`,
with :math:`P` a bounded full-dimensional polytope and :math:`U` a polytope. The atomic
propositions are open half-spaces :math:`[[\\pi_i]] = \\{x : c_i^\\top x + d_i < 0\\}`
(eq. (5)).

**Generator transition system** :math:`T_g` (Def. 6, :func:`generator_transition_system`).
States are the full-dimensional cells cut out of :math:`P` by the hyperplanes
:math:`c_i^\\top x + d_i = 0` (Sec. IV-B; :func:`ddma.core.geometry.polytope.arrangement_cells`); a
cell is labelled with the propositions true inside it. A cell has a self-loop when a
continuous feedback makes its interior invariant (Cor. 2 of Thm. 2), and an edge to a cell
with which it shares a facet when a continuous feedback drives every state of it out through
the interior of that facet in finite time (Cor. 1 of Thm. 1). Both are linear feasibility
problems in the inputs :math:`u_j \\in U` at the vertices :math:`v_j` of the cell, with
outward unit facet normals :math:`n_i` and :math:`W_j` the facets at :math:`v_j`:

- invariance: :math:`n_i^\\top(A v_j + B u_j + b) < 0` for all :math:`j` and :math:`i \\in
  W_j`;
- exit through facet 1: :math:`n_1^\\top(A v_j + B u_j + b) > 0` for all :math:`j`, and
  :math:`n_i^\\top(A v_j + B u_j + b) < 0` for all :math:`j` and :math:`i \\in W_j
  \\setminus \\{1\\}`.

ddma decides the strict inequalities by one linear program per test: maximize a margin
:math:`t \\le 1` with every left side :math:`\\ge t` (resp. :math:`\\le -t`); strict
feasibility is :math:`t^* > \\tau` with :math:`\\tau` a small tolerance (floating point, not
certified). The vertex inputs are then chosen as in Sec. VI: maximize the sum over vertices
of the projection of :math:`u_j` on the unit vector from the cell's centre to the
neighbour's centre (exit) or from :math:`v_j` to the cell's centre (invariance), keeping
margin :math:`t^*/2`. The feedback inside a cell interpolates the vertex inputs affinely on
each simplex of a triangulation on the cell's own vertices (eqs. (7)-(8);
:meth:`ddma.core.Polytope.triangulation`).

**Runs** (Sec. V, Alg. 1, :func:`find_runs`). The specification is a Büchi automaton
(:class:`ddma.core.Automaton`, acceptance ``Inf(i)`` on edges, or ``t``; possibly
nondeterministic) over the propositions; ddma has no LTL translator in its dependencies, so
the automaton is given (the source uses LTL2BA). The product follows Def. 9 (the automaton
reads the label of the cell entered, starting from a dummy state). From every cell the
shortest accepting run in prefix-suffix form is searched (Dijkstra with unit costs, i.e.
breadth-first search: fewest traversed cells), as in Alg. 1.

ddma's product differs from Alg. 1 in two points (theory register R-0084):

- **Self-loops** [elementary]. A self-loop of :math:`T_g` is never used as an intermediate
  step, only as the end of a run ("stay in this cell forever"), accepted when the automaton
  accepts the label of that cell repeated forever from the automaton state reached. The
  source gets the same runs from its shortest-path search with an *optimal* Büchi automaton
  (Prop. 2 and its footnote), and otherwise collapses repeated symbols; ddma's rule needs no
  optimal automaton.
- **Reversals** [elementary, new: not found in the source or in the works checked]. A run
  never goes from cell :math:`j` straight back to the cell :math:`i` it came from. Such a
  step would enter :math:`j` through the facet :math:`F` it shares with :math:`i` and leave
  through the same facet; but the exit feedback of :math:`j` (Cor. 1) has :math:`n_F^\top
  \\dot x > 0` on all of :math:`F`, so the state reaching :math:`F` is pushed straight back
  and never enters the interior of :math:`j`: the trajectory's word (Def. 4) misses the
  label of :math:`j`. Thm. 3's proof does not cover this case; the source's own run in its
  Example (Sec. VIII) contains two such steps (:math:`q_3 q_1 q_3` and :math:`q_{23} q_{20}
  q_{23}`). For every other step the entry facet is one of the facets where Cor. 1 asks
  :math:`n^\top \\dot x < 0`, so the state enters the interior of the cell, and Thm. 3's
  proof goes through. ``find_runs(..., allow_reversals=True)`` gives the source's runs.

**Control strategy** (Def. 10, :class:`FacetController`) and guarantee (Thm. 3): from every
state in the interior of a cell with a run (set (10)), the strategy applies the feedback of
the current location until the state leaves the cell, then moves to the next location; every
trajectory stays in :math:`P` and satisfies the formula. As the source, ddma takes the
initial states in the interior of the cells (on the hyperplanes the word is not defined,
Remark 1).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..core import Citation, Guarantee
from ..core.geometry.polytope import arrangement_cells, as_polytope
from ..core.goal.automata import Automaton
from ..core.guarantee.builders import _NO_RECORD_KINDS, register_no_record_kind
from ..core.guarantee.guarantees import Assumption, SpecificationSatisfied

__all__ = [
    "AffinePolytopeSystem",
    "CellFeedback",
    "GeneratorTransitionSystem",
    "Run",
    "FacetController",
    "generator_transition_system",
    "find_runs",
    "control_strategy",
]

SOURCE = "kloetzer2008fully"
HABETS = "habets2004control"

if "time_abstract_relation" not in _NO_RECORD_KINDS:
    register_no_record_kind(
        "time_abstract_relation",
        "the finite system is related to a continuous-time system through the order in which "
        "trajectories cross cell facets (no sampling period, no time); ddma has no relation "
        "kind for that yet",
    )


# ----------------------------------------------------------------------------- system


class AffinePolytopeSystem:
    """:math:`\\dot x = A x + b + B u` on the polytope :math:`P`, :math:`u \\in U`
    (`kloetzer2008fully`, eq. (3)).

    - ``A`` (n, n), ``B`` (n, m), ``b`` (n,) (default zero);
    - ``P``: a bounded full-dimensional polytope (or box), the state domain;
    - ``U``: a bounded polytope (or box) of inputs.

    Build it from a continuous-time :class:`ddma.core.LinearSystem` with
    :meth:`from_system` (``c`` is the source's ``b``; no disturbance input).
    """

    def __init__(self, A, B, b=None, P=None, U=None):
        self.A = np.atleast_2d(np.asarray(A, float))
        n = self.A.shape[0]
        if self.A.shape != (n, n):
            raise ValueError(f"A must be square, got {self.A.shape}")
        self.B = np.asarray(B, float).reshape(n, -1)
        self.b = np.zeros(n) if b is None else np.asarray(b, float).reshape(n)
        if P is None or U is None:
            raise ValueError("P (states) and U (inputs) are needed")
        self.P = as_polytope(P, n)
        self.U = as_polytope(U, self.B.shape[1])
        if not self.P.is_bounded() or self.P.chebyshev_ball()[1] <= 0:
            raise ValueError("P must be a bounded full-dimensional polytope")
        if self.U.is_empty() or not self.U.is_bounded():
            raise ValueError("U must be a non-empty bounded polytope")

    @classmethod
    def from_system(cls, system) -> AffinePolytopeSystem:
        """From a continuous-time :class:`ddma.core.LinearSystem` with a polytope (or box)
        state space and input space and no disturbance input."""
        from ..core import ContinuousTime
        from ..core.system.statespace import LinearSystem

        if not isinstance(system, LinearSystem) or not isinstance(system.time, ContinuousTime):
            raise TypeError("needs a continuous-time ddma.core.LinearSystem")
        if system.E is not None and np.size(system.E) and np.any(system.E):
            raise ValueError("the source's system (3) has no disturbance input")
        return cls(system.A, system.B, system.c, system.state_space, system.input_space)

    def to_system(self, name: str = ""):
        """The system as a continuous-time :class:`ddma.core.LinearSystem`."""
        from ..core import ContinuousTime
        from ..core.system.statespace import LinearSystem

        return LinearSystem(
            A=self.A, B=self.B, c=self.b, state_space=self.P, input_space=self.U,
            time=ContinuousTime(), name=name,
        )  # fmt: skip

    @property
    def n_x(self) -> int:
        """State dimension."""
        return self.A.shape[0]

    @property
    def n_u(self) -> int:
        """Input dimension."""
        return self.B.shape[1]

    def rhs(self, x, u) -> np.ndarray:
        """:math:`A x + b + B u`."""
        return self.A @ np.asarray(x, float) + self.b + self.B @ np.asarray(u, float)


# ----------------------------------------------------------------------------- feedback


@dataclass
class CellFeedback:
    """The continuous feedback of one cell: inputs ``u_vertices`` (M, m) at the cell's
    ``vertices`` (M, n), interpolated affinely on each simplex of ``simplices`` (eqs.
    (7)-(8)). ``exit_facet`` is the facet ``(h, k)`` it leaves through, or ``None`` for an
    invariance feedback; ``margin`` is the margin :math:`t` of the strict inequalities that
    the vertex inputs satisfy."""

    vertices: np.ndarray
    u_vertices: np.ndarray
    simplices: np.ndarray
    exit_facet: tuple[np.ndarray, float] | None
    margin: float
    _inv: list = field(default_factory=list, repr=False)

    def __post_init__(self):
        n = self.vertices.shape[1]
        for S in self.simplices:
            M = np.vstack([self.vertices[S].T, np.ones(n + 1)])
            self._inv.append(np.linalg.inv(M))

    def __call__(self, x) -> np.ndarray:
        """The input at ``x`` (a point of the cell): eq. (8) on the simplex containing it
        (the one with the largest smallest barycentric coordinate, so points on shared faces
        and round-off get the same value as the source's continuous feedback)."""
        z = np.append(np.asarray(x, float), 1.0)
        best, lam_best = -np.inf, None
        for S, Minv in zip(self.simplices, self._inv):
            lam = Minv @ z
            if lam.min() > best:
                best, lam_best, S_best = lam.min(), lam, S
        return lam_best @ self.u_vertices[S_best]


def _incidence(V, facets, tol):
    """Boolean (n_facets, n_vertices): vertex j lies on facet i."""
    H = np.array([h for h, _ in facets])
    k = np.array([kk for _, kk in facets])
    return np.abs(V @ H.T - k).T <= tol


def _vertex_lp(sysm, V, H, inc, exit_i, direction, scale):
    """Margin LP and input choice for one cell (see the module docstring). ``H`` (K, n):
    unit outward normals; ``inc`` (K, M) incidences; ``exit_i``: facet index or None.
    ``direction`` (M, m): cost vector per vertex for the second LP. Returns
    ``(u_vertices, margin)`` or ``None`` when the strict inequalities are infeasible.

    The solver may miss a row by 1e-7 whatever the units, so tiny velocities are scaled, and the
    margin that is returned is computed from the inputs."""
    from scipy.optimize import linprog

    M, m = V.shape[0], sysm.n_u
    B, unit = sysm.B, 1.0
    F = V @ sysm.A.T + sysm.b  # drift at the vertices
    top = float(np.abs(F).max() + np.abs(sysm.U.vertices() @ B.T).max())
    if 0 < top < 1e-3:
        F, B, unit, scale = F / top, B / top, top, 1.0
    rows, rhs = [], []
    nv = M * m + 1  # u_1..u_M, then t
    for j in range(M):
        for i in np.flatnonzero(inc[:, j]):
            if exit_i is not None and i == exit_i:
                continue
            r = np.zeros(nv)  # n_i^T (F_j + B u_j) + t <= 0
            r[j * m : (j + 1) * m] = H[i] @ B
            r[-1] = 1.0
            rows.append(r)
            rhs.append(-H[i] @ F[j])
        if exit_i is not None:
            r = np.zeros(nv)  # -n_1^T (F_j + B u_j) + t <= 0
            r[j * m : (j + 1) * m] = -H[exit_i] @ B
            r[-1] = 1.0
            rows.append(r)
            rhs.append(H[exit_i] @ F[j])
    n_dyn = len(rows)
    G, g = sysm.U.H, sysm.U.k
    for j in range(M):
        for gi, gk in zip(G, g):
            r = np.zeros(nv)
            r[j * m : (j + 1) * m] = gi
            rows.append(r)
            rhs.append(gk)
    if sysm.U.H_eq.shape[0]:
        raise ValueError("U with equality rows is not supported")
    A_ub, b_ub = np.array(rows), np.array(rhs)
    bounds = [(None, None)] * (M * m) + [(None, scale)]
    c = np.zeros(nv)
    c[-1] = -1.0
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0:
        return None
    t = float(res.x[-1])
    tol = 1e-9 * scale
    if t <= tol:
        return None
    # second stage (Sec. VI): maximize the projections, keep margin t/2
    c2 = np.append(-np.asarray(direction, float).reshape(-1), 0.0)
    bounds2 = [(None, None)] * (M * m) + [(t / 2, scale)]
    res2 = linprog(c2, A_ub=A_ub, b_ub=b_ub, bounds=bounds2, method="highs")
    for x in (res2.x if res2.status == 0 else res.x, res.x):
        margin = float((b_ub[:n_dyn] - A_ub[:n_dyn, :-1] @ x[:-1]).min(initial=scale))
        if margin > tol:
            return x[:-1].reshape(M, m), min(float(x[-1]), margin) * unit
    return None


# ----------------------------------------------------------------------------- T_g


@dataclass
class GeneratorTransitionSystem:
    """The generator transition system :math:`T_g` of Def. 6.

    - ``system``: the :class:`AffinePolytopeSystem`;
    - ``C``, ``d``: the propositions' half-spaces :math:`c_i^\\top x + d_i < 0`;
    - ``names``: proposition names (default ``p1``, ..., ``pn``);
    - ``cells``: list of :class:`ddma.core.Polytope`; ``signs`` (cells, n): proposition
      ``i`` holds in cell ``g`` (Def. 6 item 5);
    - ``self_loop`` (cells,): Cor. 2 holds (with ``feedback[(g, g)]``);
    - ``edges``: dict cell -> sorted list of cells it can be driven to (Cor. 1, with
      ``feedback[(g, h)]``);
    - ``neighbours``: dict cell -> {neighbour: facet index} for every shared facet.
    """

    system: AffinePolytopeSystem
    C: np.ndarray
    d: np.ndarray
    names: tuple[str, ...]
    cells: list
    signs: np.ndarray
    self_loop: np.ndarray
    edges: dict
    neighbours: dict
    feedback: dict
    _index: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self._index = {tuple(s): g for g, s in enumerate(self.signs)}

    @property
    def n_cells(self) -> int:
        """Number of states of :math:`T_g`."""
        return len(self.cells)

    @property
    def n_edges(self) -> int:
        """Number of edges between different cells."""
        return sum(len(v) for v in self.edges.values())

    def label(self, g: int) -> frozenset:
        """The propositions (names) true in cell ``g``."""
        return frozenset(n for n, s in zip(self.names, self.signs[g]) if s)

    def cell_of(self, x) -> int:
        """The cell whose interior contains ``x`` (-1 on a hyperplane or outside
        int(P))."""
        x = np.asarray(x, float)
        P = self.system.P
        if np.any(P.H @ x - P.k >= 0):
            return -1
        v = self.C @ x + self.d
        if np.any(v == 0):
            return -1
        return self._index.get(tuple(v < 0), -1)

    def cells_with(self, formula) -> list[int]:
        """The cells whose label satisfies the Boolean ``formula`` (a
        :class:`ddma.core.Formula` or text) over the proposition names."""
        from ..core.goal.ltl import parse_ltl

        f = parse_ltl(formula) if isinstance(formula, str) else formula
        return [g for g in range(self.n_cells) if f.evaluate(self.label(g))]


def generator_transition_system(system, C, d, names=None) -> GeneratorTransitionSystem:
    """Build :math:`T_g` (`kloetzer2008fully`, Def. 6) for ``system`` (an
    :class:`AffinePolytopeSystem` or a continuous-time :class:`ddma.core.LinearSystem`) and
    the propositions :math:`c_i^\\top x + d_i < 0` (rows of ``C``, entries of ``d``).

    Cells: :func:`ddma.core.geometry.polytope.arrangement_cells`. Shared facets: the neighbour
    across a facet has the signs of the cell with those of the propositions whose hyperplane
    contains the facet flipped (no neighbour when the facet lies on the boundary of
    :math:`P`). Self-loops and edges: the margin LPs of Cors. 1-2 (module docstring), with
    the vertex inputs of Sec. VI kept in ``feedback``."""
    sysm = system if isinstance(system, AffinePolytopeSystem) else (
        AffinePolytopeSystem.from_system(system))  # fmt: skip
    C = np.atleast_2d(np.asarray(C, float))
    d = np.atleast_1d(np.asarray(d, float)).reshape(-1)
    names = tuple(names) if names is not None else tuple(f"p{i + 1}" for i in range(d.size))
    if len(names) != d.size:
        raise ValueError("one name per proposition")
    cells, signs = arrangement_cells(sysm.P, C, d)
    index = {tuple(s): g for g, s in enumerate(signs)}
    Vall = sysm.P.vertices()
    size = max(1.0, float(np.abs(Vall).max()))
    # scale of the velocities: cap of the margin and base of its tolerance
    Uv = sysm.U.vertices()
    vel = np.abs(Vall @ sysm.A.T + sysm.b).max() + np.abs(Uv @ sysm.B.T).max()
    scale = max(1.0, float(vel))
    Cn = C / np.linalg.norm(C, axis=1)[:, None]
    dn = d / np.linalg.norm(C, axis=1)
    self_loop = np.zeros(len(cells), bool)
    edges, neighbours, feedback = {}, {}, {}
    geo = []
    for g, Q in enumerate(cells):
        Qm = Q.minimal()
        V = np.asarray(Q.vertices(), float)
        facets = list(zip(Qm.H, Qm.k))
        inc = _incidence(V, facets, 1e-7 * size)
        H = np.array([h for h, _ in facets])
        geo.append((V, H, inc, facets, Q.triangulation(), V.mean(axis=0)))
        nb = {}
        for i in range(len(facets)):
            Fv = V[inc[i]]
            on = np.all(np.abs(Fv @ Cn.T + dn) <= 1e-7 * size, axis=0)
            if not on.any():
                continue  # facet on the boundary of P
            s = signs[g].copy()
            s[on] = ~s[on]
            h = index.get(tuple(s))
            if h is not None and h != g:
                nb[h] = i
        neighbours[g] = nb
    for g in range(len(cells)):
        V, H, inc, facets, simp, cen = geo[g]
        dirs = cen - V
        nrm = np.linalg.norm(dirs, axis=1, keepdims=True)
        dirs = dirs / np.where(nrm > 0, nrm, 1.0)
        res = _vertex_lp(sysm, V, H, inc, None, _proj(dirs, sysm), scale)
        if res is not None:
            self_loop[g] = True
            feedback[(g, g)] = CellFeedback(V, res[0], simp, None, res[1])
        out = []
        for h, i in sorted(neighbours[g].items()):
            w = geo[h][5] - cen
            w = w / np.linalg.norm(w)
            dirv = np.tile(w, (V.shape[0], 1))
            res = _vertex_lp(sysm, V, H, inc, i, _proj(dirv, sysm), scale)
            if res is not None:
                out.append(h)
                feedback[(g, h)] = CellFeedback(V, res[0], simp, facets[i], res[1])
        edges[g] = out
    return GeneratorTransitionSystem(
        sysm, C, d, names, cells, signs, self_loop, edges, neighbours, feedback
    )


def _proj(dirs, sysm):
    """Cost vectors in input space for state-space directions: the least-squares input
    whose effect :math:`B u` is closest to the direction (:math:`B^+` times it; the source
    projects the input itself, which is the same when :math:`B = I` as in its example)."""
    Bp = np.linalg.pinv(sysm.B)
    return dirs @ Bp.T


# ----------------------------------------------------------------------------- runs


@dataclass(frozen=True)
class Run:
    """A run of :math:`T_g` in prefix-suffix form: ``prefix`` then ``suffix`` repeated
    forever (cell indices). ``stay``: the suffix is one cell kept forever by its invariance
    feedback (a self-loop of :math:`T_g`)."""

    prefix: tuple[int, ...]
    suffix: tuple[int, ...]
    stay: bool

    @property
    def length(self) -> int:
        """Number of locations: len(prefix) + len(suffix) (Sec. VI)."""
        return len(self.prefix) + len(self.suffix)

    def cells(self, n: int) -> list[int]:
        """The first ``n`` cells of the run."""
        out = list(self.prefix)
        while len(out) < n:
            out.extend(self.suffix)
        return out[:n]


def _accepting_edges(aut: Automaton):
    kind = aut.acceptance_kind
    if kind == "all":
        return None  # every infinite run accepted
    if kind != "buchi":
        raise ValueError(
            f"find_runs needs a Büchi automaton (acceptance Inf(i) or t), got {kind!r}"
        )
    (s,) = tuple(aut.acceptance.sets())
    return s


def find_runs(
    T: GeneratorTransitionSystem, automaton: Automaton, allow_reversals: bool = False
) -> dict[int, Run]:
    """The shortest accepting run of :math:`T_g` from every cell from which one exists
    (`kloetzer2008fully`, Sec. V, Alg. 1, with ddma's two changes: module docstring).
    ``automaton``: a Büchi automaton (no universal branching) whose propositions are among
    ``T.names``. Length = number of cells in prefix plus suffix; ties are broken by the
    lowest cell and automaton indices. Returns {cell: Run}.

    Product states are (previous cell, cell, automaton state). A move from cell ``j`` to
    ``k`` follows an edge of :math:`T_g` and is refused when ``k`` is the cell the run came
    from: entering ``j`` through the facet it shares with ``i`` and leaving through the same
    facet does not reach the interior of ``j`` (module docstring, "Reversals").
    ``allow_reversals=True`` drops that check (the source's Alg. 1 as printed; for
    comparison with its runs only: such runs need not be realised by the closed loop)."""
    if automaton.is_alternating:
        raise ValueError("universal branching is not supported")
    if not set(automaton.aps) <= set(T.names):
        raise ValueError("the automaton uses propositions that are not T.names")
    acc = _accepting_edges(automaton)
    nq, ns = T.n_cells, automaton.n_states
    labels = [frozenset(a for a in automaton.aps if a in T.label(g)) for g in range(nq)]
    moves = {}  # (automaton state, cell entered) -> [(next state, accepting)]
    for st in range(ns):
        for g in range(nq):
            moves[st, g] = sorted(
                {(e.dst[0], acc is None or acc in e.acc) for e in automaton.step(st, labels[g])}
            )

    def succ(v):
        i, j, st = v
        for k in T.edges[j]:
            if k == i and not allow_reversals:
                continue  # reversal through the facet just crossed
            for s2, a in moves[st, k]:
                yield (-1 if allow_reversals else j, k, s2), a

    def bfs(sources, nxt):
        dist, par = {}, {}
        dq = deque()
        for v in sources:
            if v not in dist:
                dist[v], par[v] = 0, None
                dq.append(v)
        while dq:
            v = dq.popleft()
            for w in nxt(v):
                if w not in dist:
                    dist[w], par[w] = dist[v] + 1, v
                    dq.append(w)
        return dist, par

    def forward(v):
        return sorted(w for w, _ in succ(v))

    # every product state reachable from some initial state
    init = {
        g: sorted({(-1, g, s2) for s0 in automaton.initial for s2, _ in moves[s0[0], g]})
        for g in range(nq)
    }
    reach, _ = bfs([v for g in range(nq) for v in init[g]], forward)
    # shortest accepting cycle through each state w that an accepting edge enters
    acc_edges = sorted((v, w) for v in reach for w, a in succ(v) if a)
    cycle = {}  # w -> list of product states w ... v (then back to w)
    for v, w in acc_edges:
        dist, par = bfs([w], forward)
        if v not in dist or len(cycle.get(w, ())) and dist[v] + 1 >= len(cycle[w]):
            continue
        path, x = [], v
        while x is not None:
            path.append(x)
            x = par[x]
        cycle[w] = path[::-1]
    # stay forever at cell g from automaton state s: the automaton accepts label(g)^omega
    stay = set()
    for g in np.flatnonzero(T.self_loop):
        g = int(g)
        loop_acc = {}
        for st in range(ns):
            ok = False
            seen, _ = bfs([st], lambda x, g=g: [d for d, _ in moves[x, g]])
            for x in seen:
                for y, a in moves[x, g]:
                    back, _ = bfs([y], lambda z, g=g: [d for d, _ in moves[z, g]])
                    if a and x in back:
                        ok = True
            loop_acc[st] = ok
        stay.update((g, st) for st in range(ns) if loop_acc[st])
    runs = {}
    for g in range(nq):
        if not init[g]:
            continue
        dist, par = bfs(init[g], forward)
        best = None
        for w in sorted(dist):
            if w in cycle:
                cand = (dist[w] + len(cycle[w]), 0, w)
                best = cand if best is None or cand < best else best
            if (w[1], w[2]) in stay:
                cand = (dist[w] + 1, 1, w)
                best = cand if best is None or cand < best else best
        if best is None:
            continue
        _, kind, w = best
        path, x = [], w
        while x is not None:
            path.append(x)
            x = par[x]
        path.reverse()
        if kind == 1:
            cells = tuple(x[1] for x in path)
            runs[g] = Run(cells[:-1], cells[-1:], True)
        else:
            runs[g] = Run(tuple(x[1] for x in path[:-1]), tuple(x[1] for x in cycle[w]), False)
    return runs


# ----------------------------------------------------------------------------- strategy


def _suffix_meets(T, run: Run) -> bool:
    """Whether the closures of the suffix cells of a cycling run have a common point (then
    R-0084 step 3 does not exclude infinitely many switches in finite time)."""
    if run.stay:
        return False
    Q = T.cells[run.suffix[0]]
    for g in run.suffix[1:]:
        Q = Q.intersection(T.cells[g])
    return not Q.is_empty()


def _has_reversal(run: Run) -> bool:
    seq = run.cells(len(run.prefix) + 2 * len(run.suffix) + 2)
    if run.stay:
        seq = list(run.prefix) + list(run.suffix)
    return any(a == c for a, c in zip(seq, seq[2:]))


class FacetController:
    """The control strategy of Def. 10 for the runs ``runs`` of ``T``: from a state in the
    interior of a cell with a run, apply the feedback of the current location until the state
    leaves the cell, then go to the next location (Thm. 3).

    ``initial_cells``: the cells of set (10). :meth:`simulate` integrates the closed loop."""

    def __init__(self, T: GeneratorTransitionSystem, runs: dict[int, Run], formula: str = ""):
        self.T = T
        self.runs = dict(runs)
        self.formula = formula
        self.reversals = any(_has_reversal(r) for r in self.runs.values())
        self.zeno_unexcluded = any(_suffix_meets(T, r) for r in self.runs.values())

    @property
    def initial_cells(self) -> list[int]:
        """Cells of set (10)."""
        return sorted(self.runs)

    def contains(self, x) -> np.ndarray:
        """Whether each row of ``x`` lies in the interior of a cell of set (10)."""
        X = np.atleast_2d(np.asarray(x, float))
        return np.array([self.T.cell_of(r) in self.runs for r in X])

    def simulate(self, x0, t_max: float = 100.0, max_switches: int = 200):
        """Closed-loop trajectory from ``x0`` (in a cell of set (10)) with SciPy's
        ``solve_ivp`` (RK45, rtol 1e-9); each location runs until the state reaches a facet of
        its cell (events on every facet). Returns ``(t, x, cells)``: times, states and the
        cells visited; it stops after ``max_switches`` exits, at ``t_max``, or in a terminal
        "stay" location at ``t_max``. Raises ``RuntimeError`` when the state leaves its cell
        through another facet than the planned exit, or when, just after an exit, the
        feedback of the next location points out of the cell the run names (the state would
        not enter it: a reversal, R-0084)."""
        from scipy.integrate import solve_ivp

        T = self.T
        x0 = np.asarray(x0, float)
        g0 = T.cell_of(x0)
        if g0 not in self.runs:
            raise ValueError("x0 is not in the interior of a cell with a run")
        run = self.runs[g0]
        seq = run.cells(max_switches + 2)
        p = len(run.prefix)

        def feedback(j):  # feedback of location j
            stay = run.stay and j >= p
            return T.feedback[(seq[j], seq[j])] if stay else T.feedback[(seq[j], seq[j + 1])]

        ts, xs, visited = [np.array([0.0])], [x0[None, :]], [g0]
        t0, x = 0.0, x0
        for j in range(max_switches):
            g, h = seq[j], seq[j + 1]
            fb = feedback(j)
            fun = lambda t, z, fb=fb: T.system.rhs(z, fb(z))  # noqa: E731
            Q = T.cells[g].minimal()
            events = []
            for hh, kk in zip(Q.H, Q.k):

                def ev(t, z, hh=hh, kk=kk):
                    return hh @ z - kk

                ev.terminal, ev.direction = True, 1.0
                events.append(ev)
            sol = solve_ivp(fun, (t0, t_max), x, events=events, rtol=1e-9, atol=1e-12,
                            max_step=t_max / 50)  # fmt: skip
            ts.append(sol.t[1:])
            xs.append(sol.y[:, 1:].T)
            if sol.status != 1:
                break  # t_max reached (always so in a "stay" location) or solver failure
            hit = [i for i, te in enumerate(sol.t_events) if len(te)]
            if fb.exit_facet is None or not any(np.allclose(Q.H[i], fb.exit_facet[0]) for i in hit):
                raise RuntimeError(f"left cell {g} through a facet that is not its exit")
            t0, x = float(sol.t[-1]), sol.y[:, -1]
            v = T.system.rhs(x, feedback(j + 1)(x))
            probe = x + 1e-7 * v / max(np.linalg.norm(v), 1e-12)
            got = T.cell_of(probe)
            if got != h:
                raise RuntimeError(f"left cell {g} into {got}, the run says {h}")
            visited.append(h)
        return np.concatenate(ts), np.vstack(xs), visited

    @property
    def guarantee(self) -> Guarantee:
        """Thm. 3: every trajectory from the interior of a cell of set (10) satisfies the
        formula and stays in P (published). Floating-point LPs and facet tests are not
        certified."""
        return Guarantee(
            SpecificationSatisfied(self.formula or "automaton"),
            status="new_unproven" if self.reversals or self.zeno_unexcluded else None,
            assumptions=(
                Assumption(
                    "interior_start",
                    "x(0) in the interior of a cell of set (10), off every proposition "
                    "hyperplane (Remark 1)",
                ),
                Assumption(
                    "floating_point",
                    "the strict inequalities of Cors. 1-2 decided by linear programs in "
                    "floating point (margin above 1e-9 of the velocity scale); not certified",
                    certified=False,
                ),
            ),
            sources=(
                Citation(SOURCE, "Thm. 3, Defs. 4-6, 10, Cors. 1-2, Alg. 1"),
                Citation(HABETS, "Thm. 4.7, Remark 4.8"),
            ),
            results=("R-0084",),
            note="runs without intermediate self-loops and without reversals, suffix cells "
            "without a common point (R-0084, elementary steps): Thm. 3 for these runs"
            + ("; runs with reversals were allowed: not covered" if self.reversals else "")
            + (
                "; the suffix cells of some run share a point: infinitely many switches in "
                "finite time are not excluded"
                if self.zeno_unexcluded
                else ""
            ),
        )


def control_strategy(T: GeneratorTransitionSystem, automaton: Automaton,
                     formula: str = "") -> FacetController:  # fmt: skip
    """Runs of ``T`` for ``automaton`` (:func:`find_runs`) and the control strategy of
    Def. 10 built on them."""
    return FacetController(T, find_runs(T, automaton), formula)
